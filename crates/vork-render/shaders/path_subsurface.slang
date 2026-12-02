import orthonormal_basis;
import bsdf_microfacet;
// Same-object spatial BSSRDF sampling. Homogeneous coefficients are frozen at
// entry, following OpenPBR's MFP/albedo contract; no world-medium state is used.
// Entry refracts through a visible GGX facet. Exit redistributes directions diffusely.
// Albedo inversion: OpenPBR 1.1.1, subsurface, van de Hulst approximation.
import vork_constants;
import vork_prelude;
import vork_sampling;
import closure;
import path_sampler;
float subsurface_single_albedo(float color,float g) {
    if (color<=0.) {return 0.;}
    if (color>=1.) {return 1.;}
    // Solve .139*s^2-(1.139+1.17*C)*s+1-C=0 using its
    // cancellation-free small root rather than rounded inverse-fit constants.
    let b=1.139+1.17*color;
    let s=2.*(1.-color)/(b+sqrt(b*b-4.*.139*(1.-color)));
    let square=s*s;
    return clamp((1.-square)/(1.-g*square),0.,1.);
}
float3 subsurface_phase(float3 axis,float g,float2 u) {
    // Algebraically cancel g from the HG inverse. This retains the exact
    // isotropic limit without an arbitrary near-zero anisotropy threshold.
    let h=2.*u.x-1.;let square=g*g;let denominator=1.+g*h;
    let cosine=clamp((h*(1.+square)+.5*g*(3.-square+h*h*(1.+square)))
        /(denominator*denominator),-1.,1.);
    let sine=sqrt(max(1.-cosine*cosine,0.));let phi=REG_TAU*u.y;
    return basis_direction(axis,float3(sine*cos(phi),sine*sin(phi),cosine));
}
struct SubsurfaceBoundary {
    float t;uint object;uint instance;uint primitive;float2 barycentrics;float3x4 world_to_object;
};
SubsurfaceBoundary subsurface_boundary(RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,uint offset,uint identity,float3 p,float3 d,float limit,bool propagated=false) {
    RayDesc ray;ray.Origin=p;ray.Direction=d;ray.TMin=0.;ray.TMax=limit;
    // Adjacent segments own their shared endpoint. Native triangle queries
    // may exclude TMax and reject a zero-distance hit in the following segment.
    if(propagated && limit<REG_FP32_MAX) ray.TMax=asfloat(asuint(limit)+1u);
    // Most flights encounter their own boundary first. Let traversal find that
    // triangle without reporting every candidate to the shader. Overlapping
    // meshes and two-sided instances can require the identity-filtered search.
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES> nearest;
    nearest.TraceRayInline(scene,RAY_FLAG_NONE,0xffu,ray);
    while (nearest.Proceed()) {}
    SubsurfaceBoundary result={};result.t=-1.;
    if (nearest.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) return result;
    let nearest_t=nearest.CommittedRayT();
    if (nearest_t>limit) return result;
    if (!nearest.CommittedTriangleFrontFace() && nearest_t>0.
        && words[offset+nearest.CommittedInstanceIndex()]==identity) {
        result.t=nearest_t;result.object=nearest.CommittedInstanceID();result.instance=nearest.CommittedInstanceIndex();
        result.primitive=nearest.CommittedPrimitiveIndex();result.barycentrics=nearest.CommittedTriangleBarycentrics();
        result.world_to_object=nearest.CommittedWorldToObject3x4();
        return result;
    }
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES> query;
    query.TraceRayInline(scene,RAY_FLAG_NONE,0xffu,ray);
    while (query.Proceed()) {
        if (query.CandidateType()==CANDIDATE_NON_OPAQUE_TRIANGLE
            && words[offset+query.CandidateInstanceIndex()]==identity && !query.CandidateTriangleFrontFace()
            && query.CandidateTriangleRayT()>0. && query.CandidateTriangleRayT()<=limit) {query.CommitNonOpaqueTriangleHit();}
    }
    if (query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        result.t=query.CommittedRayT();result.object=query.CommittedInstanceID();result.instance=query.CommittedInstanceIndex();
        result.primitive=query.CommittedPrimitiveIndex();result.barycentrics=query.CommittedTriangleBarycentrics();
        result.world_to_object=query.CommittedWorldToObject3x4();
    }
    return result;
}
struct SubsurfaceWalk {SubsurfaceBoundary boundary;float3 direction;float3 weight;float length;bool local;bool consequential_cap;};
interface ISubsurfaceSegments {
    static const bool propagated;
    static bool segment(float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float limit,out float3 transfer);
};
SubsurfaceWalk subsurface_walk<S:ISubsurfaceSegments>(RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,uint offset,uint identity,float3 p,float3 normal,Closure c,float3 incident,float entry_ratio,bool arrival_sensor,inout uint rng) {
    SubsurfaceWalk result={};result.boundary.t=-1.;
    let color=clamp(c.subsurface_color,float3(0.),float3(1.));
    let radius=c.subsurface_radius*c.subsurface_radius_scale;
    let active=select(radius>float3(0.),float3(1.),float3(0.));
    let count=active.x+active.y+active.z;
    // Exact zero-MFP limits form a local spectral component. Sample that
    // component separately; never replace tiny authored lengths by a floor.
    let local_probability=(3.-count)/3.;
    if (path_random(rng)<local_probability) {
        result.local=true;result.weight=(float3(1.)-active)*color/local_probability;return result;
    }
    let safe_radius=select(radius>float3(0.),radius,float3(1.));
    var weight=active/(1.-local_probability);
    let log_radius=log(safe_radius);
    let g=clamp(c.subsurface_scatter_anisotropy,-1.+REG_FP32_EPSILON,1.-REG_FP32_EPSILON);
    let albedo=float3(subsurface_single_albedo(color.x,g),subsurface_single_albedo(color.y,g),subsurface_single_albedo(color.z,g));
    if (dot(-incident,c.geometry_normal)<=0.) return result;
    c.specular_roughness_anisotropy=0.;
    let u=path_random(rng);let v=path_random(rng);
    let facet=transport_visible_normal(c,-incident,float2(u,v));
    var direction=refract(incident,facet,1./entry_ratio);
    if (dot(direction,normal)>=0.) return result;
    var escaped=false;var previous_distance=0.;
    // Count segments as well as collisions, including steps that round back to p.
    for (uint step=0u;step<4096u;++step) {
        float limit;float3 transfer;
        if(!S.segment(p,direction,escaped,previous_distance,limit,transfer)) return result;
        weight*=transfer;
        let boundary=subsurface_boundary(scene,words,offset,identity,p,direction,limit,S.propagated);
        if (boundary.t<0. && limit==REG_FP32_MAX) {return result;} // open meshes have no interior walk
        // A mixture of exponential free-flight laws has support for every
        // channel with current throughput. All RGB components follow the same geometric path, with
        // their exact spectral likelihood ratio instead of a hero-channel mask.
        let total=weight.x+weight.y+weight.z;
        if (total==0.) return result;
        let probabilities=weight/total;
        let choice=path_random(rng);
        // Two normalized probabilities can round to slightly less than one.
        // The last interval must still choose a channel with positive weight.
        let channel=choice<probabilities.x ? 0u : (choice<probabilities.x+probabilities.y || weight.z==0. ? 1u : 2u);
        let sampled=-log(path_random(rng))*safe_radius[channel];
        let exiting=boundary.t>=0. && boundary.t<=sampled;let distance=exiting ? boundary.t : min(sampled,limit);
        let scattering=!exiting && sampled<limit;
        result.length+=distance;
        var log_density=-distance/safe_radius;
        if (scattering) {log_density-=log_radius;}
        // Log-sum-exp normalization preserves arbitrary positive authored MFPs
        // without overflow in 1/r or underflow in the sampled flight's PDF.
        let positive=weight>float3(0.);
        let log_joint=select(positive,log_density+log(select(positive,weight,float3(1.))),float3(-REG_FP32_MAX));
        let maximum=max(log_joint.x,max(log_joint.y,log_joint.z));
        let density=exp(log_joint-float3(maximum))*select(positive,float3(1.),float3(0.));
        weight=density*(total/(density.x+density.y+density.z));
        if (exiting) {
            result.boundary=boundary;result.direction=direction;result.weight=weight;return result;
        }
        p+=direction*distance;
        if(!scattering) continue;
        escaped=false;previous_distance=0.;weight*=albedo;
        let survive=min(max(weight.x,max(weight.y,weight.z)),1.);
        if (path_random(rng)>=survive) {return result;}
        weight/=survive;
        let a=path_random(rng);let b=path_random(rng);
        direction=subsurface_phase(direction,g,float2(a,b));
    }
    // A straight segment either exits or scatters. Surviving the last
    // scattering roulette leaves at least one channel at unit weight.
    // An authored propagation segment can end without scattering.
    result.consequential_cap=!S.propagated || any(weight>float3(1e-4));
    // Lossless channels must eventually leave a closed homogeneous object.
    // At the work limit, project them onto a real exit along the final chord.
    // Barycentric endpoint probabilities preserve constant and linear boundary
    // radiance on that chord. The remaining spatial and path-length law is approximate.
#ifndef VORK_PROPAGATION
    let lossless=select(albedo==float3(1.),weight,float3(0.));
    if (!arrival_sensor && any(lossless>float3(0.))) {
        let forward=subsurface_boundary(scene,words,offset,identity,p,direction,REG_FP32_MAX);
        let back=subsurface_boundary(scene,words,offset,identity,p,-direction,REG_FP32_MAX);
        if (forward.t>0. || back.t>0.) {
            bool use_back=forward.t<=0.;
            if (forward.t>0. && back.t>0.) {
                let scale=max(forward.t,back.t);
                let f=forward.t/scale;let b=back.t/scale;
                use_back=path_random(rng)*(f+b)<f;
            }
            if (use_back) {result.boundary=back;result.direction=-direction;}
            else {result.boundary=forward;result.direction=direction;}
            result.weight=lossless;result.length+=result.boundary.t;
        }
    }
#endif
    // Absorbing channels and transport needing authored segments or arrival
    // lengths have no lossless steady-state completion at this limit.
    return result;
}
