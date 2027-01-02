// How bright a lamp or a group of lamps is likely to look to a receiver. Path
// tracing chooses among many lamps by this score. It needs a tree built with
// Splits::Cheapest (lights/tree.rs), whose pair records it reads.
import vork_constants;
import vork_prelude;
import variant;
import frame;
import emitter;
import material;
import closure;
import light_tree;
// Transmissive interfaces and translucent sheets admit incident light on either
// side of the face.
float lamp_incidence(float4 receiver,float3 direction) {
    if(all(receiver.xyz==float3(0.))) return 1.;
    let cosine=dot(receiver.xyz,direction);
    return max(.1,receiver.w>0. ? abs(cosine) : cosine);
}
#ifdef VORK_FACE_IMAGES
float lamp_power_record(Light l) { return lamp_profile_guide(l,max(dot(l.radiance.rgb,REG_LUMINANCE),0.)); }
#else
float lamp_power_record(Light l) { return max(dot(l.radiance.rgb,REG_LUMINANCE),0.); }
#endif
// A lamp hidden from reflections or refractions is chosen without that lobe.
FamilyLobes lobes_showing(FamilyLobes lobes,bool2 mirrored) {
    lobes.weights.yz=select(mirrored,lobes.weights.yz,float2(0.));
    return lobes;
}
float lamp_score_record(Light l,float3 world,float power,float4 receiver,FamilyLobes lobes) {
    // The lamp center approximates its extent. Keep grazing and straddling
    // emitters in the guided proposal. A zero normal disables projection.

    let directional=lobes.directional();
    if(l.position.w==0.) {
        let axis=normalize(-l.direction.xyz);
        return power*lamp_incidence(receiver,axis)*(directional ? lobes.response(axis,0.) : 1.);
    }
    let delta=world-l.position.xyz;
    let attenuation=asuint(l.falloff.z);
    if(attenuation!=0u) {
        // Maximise the window over a sphere enclosing the whole emitter.
        // The end of the near fade is on the plateau, even for far-only lights.
        let radius=l.position.w==3. ? .5*(length(l.emitter_u.xyz)+length(l.emitter_v.xyz)) : l.params.y;
        let distance=length(delta);
        let peak=clamp(asfloat(material_words[attenuation+1u]),max(0.,distance-radius),distance+radius);
        power*=emitter_attenuation(attenuation,peak,material_words);
    }
    let squared=max(dot(delta,delta),1e-12);
    let direction=delta*rsqrt(squared);
    if(l.position.w==3.) {
        let facing=dot(l.direction.xyz,delta);
        let area=l.direction.w;
        if(facing<=0. || area<=0.) return 0.;
#ifndef VORK_NO_AREA_SPREAD
        if(l.emitter_v.w!=0.) {
            if(!spread_reaches(spread_frame(specialized_light<Unspecialized>(l),world))) return 0.;
        }
#endif
        if(directional) power*=lobes.response(-direction,area/(REG_PI*squared));
        // Each quadrant lies in the emitter plane, so the numerator of
        // its emission cosine is the same signed distance for all four.
        // For a distant emitter its angular radius bounds the variation.
        if(squared>64.*l.params.y*l.params.y)
            return power*lamp_incidence(receiver,-direction)*facing*rsqrt(squared)/(REG_PI*squared);
        let qu=.25*l.emitter_u.xyz;
        let qv=.25*l.emitter_v.xyz;
        let min_d2=area/(8.*REG_PI);
        let has_normal=any(receiver.xyz!=float3(0.));
        let rd=dot(receiver.xyz,delta);
        let ru=dot(receiver.xyz,qu);
        let rv=dot(receiver.xyz,qv);
        float sum=0.;
        [unroll] for(uint quadrant=0u;quadrant<4u;++quadrant) {
            let su=(quadrant&1u)!=0u ? 1. : -1.;
            let sv=(quadrant&2u)!=0u ? 1. : -1.;
            let ray=delta-(su*qu+sv*qv);
            let d2=max(dot(ray,ray),1e-12);
            let inv=rsqrt(d2);
            float inc=1.;
            if(has_normal) {
                let cosine=-(rd-(su*ru+sv*rv))*inv;
                inc=max(.1,receiver.w>0. ? abs(cosine) : cosine);
            }
            sum+=inc*inv/max(d2,min_d2);
        }
        return (power*facing/(4.*REG_PI))*sum;
    }
    power*=lamp_incidence(receiver,-direction);
    if(directional) power*=lobes.response(-direction,l.params.y*l.params.y/squared);
    let cone=l.position.w==2. ? float(dot(direction,l.direction.xyz)>=l.direction.w) : 1.;
    return power*cone/(4.*REG_PI*max(squared,l.params.y*l.params.y));
}
float lamp_score(uint i,float3 world,float power,float4 receiver,FamilyLobes lobes) {
    return lamp_score_record(lights[i],world,power,receiver,lobes);
}
struct LampGuide : ILightTreePairImportance {
    float3 world;
    float4 receiver;
    FamilyLobes lobes; // zero weights: the receiver reflects no way in particular
    __init(float3 world,float4 receiver,FamilyLobes lobes) { this.world=world;this.receiver=receiver;this.lobes=lobes; }
    // Near and far limits of a subtree's illumination.
    float2 bounds(LightTreeNode node) {
        let power=node.lower_power.w;
        if(node.links.w==1u) return float2(lamp_score(node.source.y,world,power,receiver,(FamilyLobes)0));
        if(light_tree_infinite(node)) return float2(power);
        let lo=node.lower_power.xyz-world;let hi=node.upper_infinite.xyz-world;
        let near=max(max(lo,-hi),float3(0.));
        let far=max(abs(lo),abs(hi));
        let distances=max(float2(dot(near,near),dot(far,far)),float2(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED));
        let projected_lo=dot(min(receiver.xyz*lo,receiver.xyz*hi),float3(1.));
        let projected_hi=dot(max(receiver.xyz*lo,receiver.xyz*hi),float3(1.));
        let projected=receiver.w>0. ? float2(max(-projected_lo,projected_hi),max(projected_lo,-projected_hi))
            : float2(projected_hi,projected_lo);
        let incidence=any(receiver.xyz!=0.) ? clamp(projected*rsqrt(distances),.1,1.) : float2(1.);
        // A spotlight subtree stores the axis of its enclosing cone. Test the
        // whole receiver-facing box against it before assigning upper mass.
        if(node.source.x!=0u) {
            let axis=lights[node.source.x-1u].direction.xyz;
            let cosine=asfloat(node.source.y);
            let center=.5*(lo+hi);
            let radius=length(.5*(hi-lo));
            let axial=dot(-center,axis);
            let radial=length(center+axial*axis);
            if(radial*cosine-axial*sqrt(max(0.,1.-cosine*cosine))>radius) return float2(0.);
        }
        return (power/(4.*REG_PI))*incidence/distances;
    }
    // A child's nearest and average illumination, for one branch decision.
    // Both use the lamps' mean facing: one-sided lamps give 4*cosine of what a
    // round lamp of equal power gives, and lamps facing apart cancel to round.
    float2 estimate(LightTreeChild child) {
        var power=child.center_power.w;
        // Only the tree uses per-lobe visibility. Keep the flat CDF and both
        // linked scans on the same score as their original replay density.
        if(child.leaf) {
            let lamp=lights[child.packed.x];
            let flags=lamp.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
            let visible=lobes_showing(lobes,(flags&uint2(REG_RAY_SPECULAR,REG_RAY_TRANSMISSION))!=0u);
            return float2(lamp_score_record(lamp,world,power,receiver,visible));
        }
        if(child.infinite) return float2(power);
        let center=child.center_power.xyz-world;let half=child.extent;
        var facing=child.axis;
        let cosine=child.cone_cosine;
        if(cosine>0.) {
            // Lamps in a spotlight group reach nothing outside their cone.
            let axial=-dot(center,facing);
            let radial=length(center+axial*facing);
            if(radial*cosine-axial*sqrt(max(0.,1.-cosine*cosine))>length(half)) return float2(0.);
            facing=0.;
        }
        return finite_group_estimate(center,half,facing,power,receiver,lobes_showing(lobes,child.mirrored));
    }
    // Half follows the average, half the nearest point, which the average
    // misses when a long group passes the receiver.
    // Each pair is normalized alone so a near point cannot erase the average.
    float branch(LightTreeChild a, LightTreeChild b, float fallback) {
        let x=estimate(a);let y=estimate(b);return group_branch(x,y,fallback);
    }
};
#ifdef VORK_FACE_IMAGES
float lamp_power(uint i) { return lamp_power_record(lights[i]); }
#else
float lamp_power(uint i) { return max(dot(lights[i].radiance.rgb,REG_LUMINANCE),0.); }
#endif
// What a receiver reflects and transmits, for its lamp choice. `weights` are
// the shares of the diffuse, reflected and transmitted lobes. GGX falls to a
// quarter where the half vector's squared slope is alpha^2, which is 2 alpha^2
// in one minus the cosine to the reflected direction; alpha is roughness^2.
// The clear coat is not counted: see "Lamp choice" in docs/design/lighting.md.
FamilyLobes lamp_lobes(Closure c,float3 view,float3 normal,float3 transmitted,float3 weights) {
    FamilyLobes lobes={reflect(-view,normal),transmitted,1.4142135*c.specular_roughness*c.specular_roughness,weights};
    return lobes;
}
// One lamp of the whole tree. A function of its own: inlined, the walk's state
// slows every surface, even in scenes with too few lamps for a tree.
[noinline]
LightTreePick lamp_pick(StructuredBuffer<LightTreeNode> nodes,float3 world,float4 receiver,FamilyLobes lobes,float2 u) {
    return light_tree_pair_pick<LampGuide>(nodes,LampGuide(world,receiver,lobes),u,.01);
}
