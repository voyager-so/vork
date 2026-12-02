#ifdef VORK_PATH_CONTEXT
#ifdef VORK_PATH_MEDIA
import path_medium;
import vork_medium_point;
import vork_medium_domain;
export Frame medium_frame() {return frame;}
#endif
#if defined(VORK_PATH_MEDIA) || defined(VORK_PROPAGATION) || defined(VORK_QUEUED_PATH)
// This measures only radiance already evaluated and then discarded. The
// untraced continuation is unknowable without finishing the path; report it
// as unknown, never as zero. Include absolute signed-spectral contributions.
void record_medium_discarded_radiance(float3 value) {
    if(!all(isfinite(value))) {return;}
    let amount=dot(abs(value),REG_LUMINANCE);
    if(amount<=0.) {return;}
    var expected=shader_errors[REG_DISCARDED_MEDIUM_RADIANCE_WORD];
    for(;;) {
        let sum=min(asfloat(expected)+amount,REG_FP32_MAX);
        uint observed;
        InterlockedCompareExchange(shader_errors[REG_DISCARDED_MEDIUM_RADIANCE_WORD],expected,asuint(sum),observed);
        if(observed==expected) {break;}
        expected=observed;
    }
}
#endif
#ifdef VORK_PATH_MEDIA
#ifdef VORK_MEDIUM_WORK_LIMIT
static uint medium_boundary_steps=0u;
static bool medium_boundary_capped=false;
export bool medium_boundary_step() {
    if(medium_boundary_steps>=VORK_MEDIUM_WORK_LIMIT) {medium_boundary_capped=true;return false;}
    medium_boundary_steps++;return true;
}
#endif
#if !defined(VORK_MEDIUM_CONVEX) && !VORK_MEDIUM_WORLD_ONLY
float2 path_carrier_ray_bounds(uint object,uint root,float3 origin,float3 direction,float after) {
    let lo=volume_vec3(root);let hi=volume_vec3(root+4u);
    let model=object_model(object);
    let center=lo*.5+hi*.5;
    let extent=hi*.5-lo*.5;
    let relative=mul(float4(center,1.),model).xyz-origin;
    let magnitude=mul(float4(max(abs(lo),abs(hi)),1.),abs(model)).xyz+abs(origin);
    let radius=mul(float4(extent,0.),abs(model)).xyz+16.*REG_FP32_EPSILON*magnitude;
    var near=after;var far=REG_FP32_MAX;
    if(!all(isfinite(relative)) || !all(isfinite(radius))) {return float2(near,far);}
    for(uint axis=0u;axis<3u;axis++) {
        if(direction[axis]==0.) {
            if(abs(relative[axis])>radius[axis]) {return float2(REG_FP32_MAX,0.);}
        } else {
            let a=(relative[axis]-radius[axis])/direction[axis];
            let b=(relative[axis]+radius[axis])/direction[axis];
            near=max(near,min(a,b)*(1.-6.*REG_FP32_EPSILON));
            far=min(far,max(a,b)*(1.+6.*REG_FP32_EPSILON));
        }
    }
    return float2(near,far);
}
// Medium-only triangles already have a BLAS with unique any-hit candidates.
// Count signed crossings without committing a hit: faces beyond the transport
// endpoint still determine occupancy, including for overlapping closed shells.
export bool path_carrier_crossings(uint object,uint root,float3 origin,float3 direction,float after,float limit,out float2 boundary) {
    boundary=float2(limit,0.);
    if((material_records[material_record(object)].tag.z&REG_FLAG_MEDIUM_BOUNDARY)==0u) {return false;}
    // The root box encloses all possible crossings, including when the
    // integration endpoint cuts an occupied interval short.
    let bounds=path_carrier_ray_bounds(object,root,origin,direction,after);
    if(bounds.x>bounds.y || bounds.x>limit) {return true;}
    RayDesc ray;ray.Origin=origin;ray.Direction=direction;ray.TMin=after;ray.TMax=bounds.y;
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(path_scene,RAY_FLAG_NONE,REG_RAY_VOLUME,ray);
    while(query.Proceed()) {
#ifdef VORK_MEDIUM_WORK_LIMIT
        if(!medium_boundary_step()) {return true;}
#endif
        if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE || query.CandidateInstanceID()!=object) {continue;}
        let t=query.CandidateTriangleRayT();
        if(t<=after) {continue;}
        let uv=query.CandidateTriangleBarycentrics();
        // Hardware edge ownership can differ between backends. The software
        // crossing predicate resolves exact edge/vertex hits consistently.
        if(uv.x==0. || uv.y==0. || 1.-uv.x-uv.y==0.) {return false;}
        boundary.x=min(boundary.x,t);
        boundary.y+=query.CandidateTriangleFrontFace() ? 1. : -1.;
    }
    return true;
}
#endif
export uint medium_word(uint index) {return material_words[index];}
import path_medium_scene;
// The interval is a per-path occupancy snapshot. Additive participating media
// stay independent of the exclusive dielectric owner in PathOccupancy.
uint path_medium_bounds() {
    return volume_domain_count();
}
uint cached_medium_bounds() { return min(path_medium_bounds(),uint(VORK_PATH_MEDIUM_BOUNDS)); }
// Connection tracing can launch several rays per path slot. The dispatch index
// owns one scratch row until this stage finishes reading its current interval.
static uint medium_dispatch_index;
uint medium_mask_address(uint carrier) {
    return path_settings.queue_layout.w+medium_dispatch_index
        +((carrier>>5u)-1u)*path_settings.queue_layout.x;
}
// Each camera slot owns snapshots for the collision, the selected light point
// across legs, and the current leg's reservoir. Live traversal scratch is
// indexed by dispatch invocation and can be reused as soon as a leg returns.
static const uint scatter_membership=0u, light_membership=1u, leg_membership=2u;
uint membership_address(uint slot,uint kind,uint word) {
    let words=(path_medium_bounds()+31u)>>5u;
    return path_settings.queue_layout.w+(words-1u)*path_settings.queue_layout.x
        +(3u*word+kind)*path_settings.propagation.y+slot;
}
void save_membership(uint slot,uint kind,uint first) {
    for(uint carrier=0u;carrier<path_medium_bounds();carrier+=32u) {
        let bits=carrier==0u ? first : path_pixels[medium_mask_address(carrier)];
        path_pixels[membership_address(slot,kind,carrier>>5u)]=bits;
    }
}
static uint medium_path_slot;
// Stage 35 revisits the same scattering coefficients for several proposal
// directions. Its slot owns the overflow samples until both records finish.
static bool cache_phase_samples;
uint phase_sample_address(uint component) {
    let words=(path_medium_bounds()+31u)>>5u;
    return membership_address(medium_path_slot,0u,words)
        +4u*(component-VORK_PATH_MEDIUM_BOUNDS-1u)*path_settings.propagation.y;
}

// LLPC needs constant-index accesses to preserve anisotropy in a small fog
// cache. For a large scene kernel, index the array at the caller: passing the
// interval through a mutating accessor makes NVIDIA's compiler fail at 257.
#if VORK_PATH_MEDIUM_BOUNDS <= 2
#define VORK_MEDIUM_READ(interval,slot) interval.cached(slot)
#define VORK_MEDIUM_WRITE(interval,slot,value) interval.cache(slot,value)
#define VORK_MEDIUM_WRITE_WORLD(interval,slot,value) interval.components[0]=value
#else
#define VORK_MEDIUM_READ(interval,slot) interval.components[slot]
#define VORK_MEDIUM_WRITE(interval,slot,value) interval.components[slot]=value
#define VORK_MEDIUM_WRITE_WORLD(interval,slot,value) interval.components[slot]=value
#endif
struct PathMediumInterval {
    MediumSample components[VORK_PATH_MEDIUM_BOUNDS+1];
    float end;
    float3 extinction;
    float3 emission;
    float scattering_power;
    uint component_groups[VORK_PATH_MEDIUM_BOUNDS+1];
    uint receiver_groups;
#if VORK_PATH_HETEROGENEOUS
    uint programs[VORK_PATH_MEDIUM_BOUNDS+1];
    uint input_bases[VORK_PATH_MEDIUM_BOUNDS+1];
    uint component_objects[VORK_PATH_MEDIUM_BOUNDS+1];
    float majorant;
    bool varying;
    bool exponential;
    bool valid;
#endif
    // The installed descriptor table backs carriers beyond the local cache.
    // Keep one membership bit for each and the sample point for density.
    // Membership is never traced again from here: this accessor is inlined at
    // every reader, and a boundary traversal beside each density call multiplies
    // the stage past what a driver that splits it at every call can compile.
    float3 sample_position;
    float3 finite_extinction;
    uint occupied_mask,last_occupied;
    MediumInstance streamed_instance(uint slot) {
        let carrier=slot-1u;
        var mask=occupied_mask;
        if(carrier>=32u) mask=path_pixels[medium_mask_address(carrier)];
        return volume_instance_binding(carrier,(mask&(1u<<(carrier&31u)))!=0u);
    }
    uint bounds() {
        return max(cached_medium_bounds(),last_occupied);
    }
    MediumSample component(uint slot,out uint groups) {
        if(slot>VORK_PATH_MEDIUM_BOUNDS) {
            let instance=streamed_instance(slot);
            groups=0u;
            if(instance.program==0xffffffffu || !catcher_keeps(instance.object)) return MediumSample();
            groups=objects[instance.object].metadata.x;
            if(cache_phase_samples) {
                let at=phase_sample_address(slot);
                let stride=path_settings.propagation.y;
                MediumSample cached=MediumSample();
                cached.scattering=float3(asfloat(path_pixels[at]),asfloat(path_pixels[at+stride]),asfloat(path_pixels[at+2u*stride]));
                cached.anisotropy=asfloat(path_pixels[at+3u*stride]);
                return cached;
            }
            var m=path_medium_coefficients(instance.program,sample_position,instance.context);
            if(!valid_medium_point(m)) {path_boundary_error(REG_PATH_MEDIUM_INVALID,instance.program);return MediumSample();}
            m.absorption=path_spectrum(m.absorption);m.scattering=path_spectrum(m.scattering);m.emission=path_spectrum(m.emission,true);
            return m;
        }
        groups=component_groups[slot];return VORK_MEDIUM_READ(this,slot);
    }
#if VORK_PATH_MEDIUM_BOUNDS <= 2
    MediumSample cached(uint slot) {
        var m=components[0];
        [ForceUnroll] for(uint k=1u;k<=VORK_PATH_MEDIUM_BOUNDS;k++) if(slot==k) m=components[k];
        return m;
    }
    [mutating] void cache(uint slot,MediumSample m) {
        [ForceUnroll] for(uint k=0u;k<=VORK_PATH_MEDIUM_BOUNDS;k++) if(slot==k) components[k]=m;
    }
#endif
    MediumSample component(uint slot) { uint groups;return component(slot,groups); }
    float3 linked_phase(float cosine,uint contribution,uint groups,bool delta=false) {
        var value=float3(0.);
        for(var i=0u;i<=bounds();i++) {
            uint receiver;let m=component(i,receiver);
            if(light_receives(contribution,groups,receiver)) {
                value+=m.scattering*(delta ? (m.anisotropy==cosine ? 1. : 0.) : medium_phase(m.anisotropy,cosine));
            }
        }
        return value;
    }
    float3 phase(float cosine) {
        var value=float3(0.);
        for (var i=0u;i<=bounds();i++) {
            let m=component(i);value+=m.scattering*medium_phase(m.anisotropy,cosine);
        }
        return value;
    }
    float pdf(float cosine) {return scattering_power>0. ? dot(phase(cosine),REG_LUMINANCE)/scattering_power : 0.;}
};
bool valid_medium_point(MediumSample m) {
    return all(isfinite(m.absorption)) && all(isfinite(m.scattering)) && all(isfinite(m.emission)) && isfinite(m.anisotropy) && all(m.absorption>=float3(0.)) && all(m.scattering>=float3(0.)) && all(m.emission>=float3(0.)) && abs(m.anisotropy)<1.;
}
void medium_component(inout PathMediumInterval interval,uint slot,uint id,uint object,float3 position,MediumTransportContext context) {
    var m=path_medium_coefficients(id,position,context);
    if(!valid_medium_point(m)) {
        path_boundary_error(REG_PATH_MEDIUM_INVALID,id);m=MediumSample();
    }
    m.absorption=path_spectrum(m.absorption);m.scattering=path_spectrum(m.scattering);m.emission=path_spectrum(m.emission,true);VORK_MEDIUM_WRITE(interval,slot,m);
#if VORK_PATH_HETEROGENEOUS
    interval.programs[slot]=id;interval.input_bases[slot]=context.input_base;interval.component_objects[slot]=object;
    if(slot==0u) {
        float3 a,b,g;interval.exponential=path_world_exponential(a,b,g);
        if(interval.exponential) {
            m.absorption=medium_exponential_coefficient(path_spectrum(a),dot(g,position));
            m.scattering=medium_exponential_coefficient(path_spectrum(b),dot(g,position));
            VORK_MEDIUM_WRITE_WORLD(interval,slot,m);interval.varying=true;return;
        }
    }
    let sigma=m.absorption+m.scattering;let constant=path_medium_homogeneous(id);
    let bound=constant ? medium_sample_majorant(m.absorption,m.scattering) : asfloat(material_words[context.input_base-1u]);
    interval.varying|=!constant;
    if(!isfinite(bound) || bound<0. || !all(isfinite(sigma)) || !all(isfinite(m.emission)) || any(m.absorption<float3(0.)) || any(m.scattering<float3(0.))) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,medium_range_payload(m.absorption,m.scattering,m.emission,bound>=0. && (!isfinite(bound) || !all(isfinite(sigma)))));interval.valid=false;}
    else if(any(sigma>float3(bound))) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(max(sigma.x,max(sigma.y,sigma.z))));interval.valid=false;}
#endif
}
void medium_sum(inout PathMediumInterval interval,bool derive_bound=false) {
    MediumAggregate sum={};
    interval.finite_extinction=0.;
#if VORK_PATH_HETEROGENEOUS
    if(derive_bound) {interval.majorant=0.;}
#endif
    for(var i=0u;i<=interval.bounds();i++) {
        // Cached and streamed carriers use one coefficient dispatch. A streamed
        // sample contributes to the sum without displacing a cached carrier.
        let streamed=i>VORK_PATH_MEDIUM_BOUNDS;
        let slot=streamed ? 1u : i;
        MediumInstance instance={};
        if(streamed) {
            instance=interval.streamed_instance(i);
            if(instance.program==~0u || !catcher_keeps(instance.object)) continue;
        } else {
            instance.program=interval.programs[slot];
            if(instance.program==~0u) continue;
            instance.object=interval.component_objects[slot];
            instance.context.input_base=interval.input_bases[slot];
            instance.context.inverse=instance.object==~0u ? float4x4(float4(1.,0.,0.,0.),float4(0.,1.,0.,0.),float4(0.,0.,1.,0.),float4(0.,0.,0.,1.)) : transpose(object_normal(instance.object));
        }
        var m=VORK_MEDIUM_READ(interval,slot);
        if(streamed || derive_bound || !path_medium_homogeneous(instance.program)) {
            PathMediumInterval single={};single.valid=true;
            medium_component(single,slot,instance.program,instance.object,interval.sample_position,instance.context);
            m=VORK_MEDIUM_READ(single,slot);
            interval.valid=interval.valid && single.valid;
            interval.varying=interval.varying || single.varying;
            if(slot==0u) interval.exponential=single.exponential;
            if(!streamed) {VORK_MEDIUM_WRITE(interval,slot,m);}
        }
        if(streamed) {
            interval.receiver_groups|=objects[instance.object].metadata.x;
            if(cache_phase_samples) {
                let at=phase_sample_address(i);
                let stride=path_settings.propagation.y;
                path_pixels[at]=asuint(m.scattering.x);
                path_pixels[at+stride]=asuint(m.scattering.y);
                path_pixels[at+2u*stride]=asuint(m.scattering.z);
                path_pixels[at+3u*stride]=asuint(m.anisotropy);
            }
        }
        medium_add(sum,m);
        if(!(slot==0u && interval.exponential)) interval.finite_extinction+=m.absorption+m.scattering;
        if(derive_bound && !(slot==0u && interval.exponential)) {
            let bound=path_medium_homogeneous(instance.program) ? medium_sample_majorant(m.absorption,m.scattering) : asfloat(material_words[instance.context.input_base-1u]);
            interval.majorant=medium_majorant_add(interval.majorant,bound);
        }
    }
    interval.extinction=sum.extinction;interval.emission=sum.emission;interval.scattering_power=sum.scattering_power;
}
#if VORK_PATH_HETEROGENEOUS
PathMediumInterval medium_at(PathMediumInterval interval,float3 position VORK_WORK_PARAMETER) {
#ifdef VORK_MEDIUM_WORK_LIMIT
    if(!medium_work_step(medium_work)) {interval.valid=false;return interval;}
#endif
    interval.sample_position=position;
    medium_sum(interval);return interval;
}
float medium_candidate(float cursor,float majorant,inout uint rng VORK_WORK_PARAMETER) {
#ifdef VORK_MEDIUM_WORK_LIMIT
    if(!medium_work_step(medium_work)) {return REG_FP32_MAX;}
#endif
    let step=-log(1.-path_random(rng))/majorant;
    // IEEE progress when a free-flight step is below the accumulated distance's
    // representable spacing; no density threshold or collision-count cutoff.
    return max(cursor+step,asfloat(asuint(cursor)+1u));
}
#endif
#if VORK_PATH_HETEROGENEOUS
float medium_interval_candidate(PathMediumInterval medium,float3 origin,float3 direction,float cursor,inout uint rng VORK_WORK_PARAMETER) {
    if(!medium.exponential) {return medium_candidate(cursor,medium.majorant,rng VORK_WORK_ARGUMENT);}
#ifdef VORK_MEDIUM_WORK_LIMIT
    // One free-flight event, independent of optical depth. The summed
    // constant/exponential inverse converges to adjacent FP32 endpoints;
    // its numerical subdivisions are not transport steps.
    if(!medium_work_step(medium_work)) {return REG_FP32_MAX;}
#endif
    float3 a,b,g;path_world_exponential(a,b,g);
    let amplitude=medium_sample_majorant(path_spectrum(a),path_spectrum(b));
    let optical=-log(1.-path_random(rng));
    let step=medium_exponential_candidate(medium.majorant,amplitude,dot(g,origin+direction*cursor),dot(g,direction),optical,medium.end-cursor);
    if(step>=medium.end-cursor) {return medium.end;}
    return max(cursor+step,asfloat(asuint(cursor)+1u));
}
float medium_interval_rate(PathMediumInterval medium,float3 position) {
    if(!medium.exponential) {return medium.majorant;}
    float3 a,b,g;path_world_exponential(a,b,g);
    return medium.majorant+medium_exponential_coefficient(float3(medium_sample_majorant(path_spectrum(a),path_spectrum(b))),dot(g,position)).x;
}
float3 medium_finite_extinction(PathMediumInterval medium) {
    return medium.finite_extinction;
}
#endif
PathMediumInterval medium_interval(float3 origin,float3 direction,float after,float limit,bool camera_ray VORK_WORK_PARAMETER
    ,uint saved_membership=~0u,bool defer_samples=false
) {
    PathMediumInterval result={};result.end=limit;
#ifdef VORK_MEDIUM_WORK_LIMIT
    // Count the interval actually visited. Boundary traversal has its own
    // per-iteration watchdog; never precharge hypothetical carrier/triangle
    // or coefficient instruction maxima against path continuation.
    if(!medium_work_step(medium_work)) {return result;}
#endif
#if VORK_PATH_HETEROGENEOUS
    result.valid=true;
    for(var i=0u;i<=cached_medium_bounds();i++) {result.programs[i]=0xffffffffu;result.component_objects[i]=0xffffffffu;}
#endif
    result.sample_position=origin+direction*after;
    uint overflow_mask=0u;
    for(uint i=0u;i<=path_medium_bounds();i++) {
        let world=i==path_medium_bounds();
        MediumInstance instance;
        if(saved_membership!=~0u) {
            bool occupied=world;
            if(!world) occupied=(path_pixels[membership_address(medium_path_slot,saved_membership,i>>5u)]&(1u<<(i&31u)))!=0u;
            instance=volume_instance_binding(i,occupied);
        } else instance=volume_instance(i,origin,direction,after,limit,0xffffffffu,camera_ray,result.end);
        if(!world && i<32u && instance.program!=~0u) result.occupied_mask|=1u<<(i&31u);
        if(!world && i>=VORK_PATH_MEDIUM_BOUNDS) {
            let bit=1u<<(i&31u);
            if(instance.program!=~0u) {
                if(i>=32u) overflow_mask|=bit;
                result.last_occupied=i+1u;
            }
            if(i>=32u && ((i&31u)==31u || i+1u==path_medium_bounds())) {
                path_pixels[medium_mask_address(i)]=overflow_mask;
                overflow_mask=0u;
            }
            continue;
        }
        if(instance.program==0xffffffffu || (instance.object!=0xffffffffu && !catcher_keeps(instance.object))) {continue;}
        let slot=world ? 0u : i+1u;
        if(instance.object!=0xffffffffu) {
            result.component_groups[slot]=objects[instance.object].metadata.x;
            result.receiver_groups|=result.component_groups[slot];
        }
        result.programs[slot]=instance.program;
        result.input_bases[slot]=instance.context.input_base;
        result.component_objects[slot]=instance.object;
    }
    // Every caller is walking a nonempty ray interval. Repeating its
    // endpoint would leave both the camera and shadow loops at this cursor.
    if(!(result.end>after) && after<limit) {
        transport_stalled=true;
        result.end=limit;
    }
    if(defer_samples) return result;
    medium_sum(result,true);
#if VORK_PATH_HETEROGENEOUS
    // Finite bounds of overlapping components can sum past the float range:
    // report the sum itself, which the host reads as the scene's numeric range
    // and not as a broken certificate.
    if(!isfinite(result.majorant)) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(result.majorant));result.valid=false;}
#endif
    return result;
}
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
float3 interval_transmittance(PathMediumInterval segment,float3 origin,float3 direction,float cursor,float end,float3 attenuation,inout uint rng VORK_WORK_PARAMETER) {
    segment.end=end;
#include "path_interval_transmittance.slang"
    return attenuation;
}
#endif
float3 straight_participating_transmittance(float3 origin,float3 direction,float distance,inout uint rng VORK_WORK_PARAMETER) {
    var attenuation=float3(1.);var cursor=0.;
    PathMediumInterval segment={};
    bool initial=true;
    float candidate=0.;
    while(cursor<distance) {
        if(initial) {
            segment=medium_interval(origin,direction,cursor,distance,false VORK_WORK_ARGUMENT,~0u,true);
        } else {
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(!medium_work_step(medium_work)) return float3(0.);
#endif
            segment.sample_position=origin+direction*candidate;
        }
        // Initial and ratio-tracking samples share a coefficient instruction.
        medium_sum(segment,initial);
        if(initial && !isfinite(segment.majorant)) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(segment.majorant));segment.valid=false;}
        if(!segment.valid) return float3(0.);
        if(initial && segment.exponential) {
            float3 a,b,g;path_world_exponential(a,b,g);
            let tau=medium_exponential_tau(path_spectrum(a)+path_spectrum(b),dot(g,origin+direction*cursor),dot(g,direction),segment.end-cursor,segment.end==REG_FP32_MAX);
            attenuation*=exp(-tau);
            if(!any(attenuation>float3(0.))) return float3(0.);
        }
        if(!segment.varying) {
            attenuation*=segment.end==REG_FP32_MAX ? medium_infinite_transmittance(segment.extinction) : exp(-segment.extinction*(segment.end-cursor));
        } else if(segment.majorant>0.) {
            if(!initial) attenuation*=float3(1.)-medium_finite_extinction(segment)/segment.majorant;
            if(!any(attenuation>float3(0.))) return float3(0.);
            candidate=medium_candidate(initial ? cursor : candidate,segment.majorant,rng VORK_WORK_ARGUMENT);
            if(candidate<segment.end) {initial=false;continue;}
        } else if(initial && !segment.exponential) {
            candidate=lerp(cursor,segment.end,path_random(rng));
            initial=false;continue;
        }
        cursor=segment.end;initial=true;
    }
    return attenuation;
}
struct PathPhaseDirection {float3 direction;float3 weight;float pdf;float measure;float cosine;};
// u: x the phase cosine, y the azimuth, z the component pick (path_scatter's convention).
PathPhaseDirection phase_direction(PathMediumInterval medium,float3 incident,float3 u) {
    PathPhaseDirection result={};if(medium.scattering_power<=0.) {return result;}
    var select=u.z*medium.scattering_power;var selected=0u;
    for (var i=0u;i<=medium.bounds();i++) {
        let power=dot(medium.component(i).scattering,REG_LUMINANCE);
        if(power>0.) {selected=i;}if (select<power) {break;}select-=power;
    }
    let phase=medium_phase_sample(medium.component(selected).anisotropy,u.x);result.cosine=phase.cosine;
    if(phase.delta) {
        result.direction=incident*phase.cosine;var mass=0.;var value=float3(0.);
        for (var i=0u;i<=medium.bounds();i++) {
            let m=medium.component(i);if(m.anisotropy==phase.cosine) {mass+=dot(m.scattering,REG_LUMINANCE);value+=m.scattering;}
        }
        result.measure=mass/medium.scattering_power;result.weight=value/result.measure;return result;
    }
    let tangent=normalize(cross(abs(incident.z)<abs(incident.x) ? float3(0.,0.,1.) : float3(1.,0.,0.),incident));
    let bitangent=cross(incident,tangent);let radius=sqrt(max(1.-phase.cosine*phase.cosine,0.));let phi=REG_TAU*u.y;
    result.direction=incident*phase.cosine+radius*(tangent*cos(phi)+bitangent*sin(phi));
    let response=medium.phase(phase.cosine);
    result.pdf=medium.scattering_power>0. ? dot(response,REG_LUMINANCE)/medium.scattering_power : 0.;result.measure=result.pdf;result.weight=response/result.pdf;return result;
}
// Return a real scattering vertex, or finish the complete segment. True null
// boundaries never spend a surface/volume bounce or an alpha crossing budget.
// The payload of a refused medium component. Finite, nonnegative coefficients
// whose extinction adds past the float range are the scene's numeric range:
// report infinity, as an overflowing sum of components does. A coefficient that
// is itself invalid reports zero. The error record keeps the least payload, so
// an overflow must never report zero.
uint medium_range_payload(float3 absorption,float3 scattering,float3 emission,bool overflow) {
    let physical=all(isfinite(absorption)) && all(isfinite(scattering)) && all(isfinite(emission))
        && !any(absorption<float3(0.)) && !any(scattering<float3(0.));
    return physical && overflow ? 0x7f800000u : 0u;
}
// Opaque installed views do not estimate medium coverage. Remove its live
// state and arithmetic before compilation, including the null-loop exception.
#ifdef VORK_OPAQUE_MEDIA_VIEWS
#define VORK_COVERAGE_PARAMETER
#define VORK_COVERAGE_ARGUMENT
#define VORK_COVERAGE_ATTENUATE(weight)
#else
#define VORK_COVERAGE_PARAMETER , inout float3 transmitted
#define VORK_COVERAGE_ARGUMENT , camera_transmittance
#define VORK_COVERAGE_ATTENUATE(weight) if(camera_ray && frame.flags.z>0.) transmitted*=weight;
#endif
// `transmitted` takes every attenuation the media apply to `throughput` and
// nothing else: what they alone passed along this ray. A camera ray is
// integrated to the end of its media or a real collision whatever radiance it
// carries, so its coverage does not depend on the throughput it arrived with.
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
// The direction from the emitter point to the ray sweeps an arc on a great
// circle. A uniform angle on this arc has density proportional to 1/r^2.
struct EquiangularDistance {
    float projection, height, lower, upper;
    float pdf(float distance) {
        if(upper<=lower) return 0.;
        let along=distance-projection;
        let angle=atan2(along,height);
        if(angle<lower || angle>upper) return 0.;
        let radius=length(float2(height,along));
        return (height/radius)/((upper-lower)*radius);
    }
};
EquiangularDistance medium_light_arc<V:IVariant>(float3 origin,float3 direction,float limit,uint guide_light,inout uint rng) {
    EquiangularDistance arc={};
    let count=path_light_nodes[0].links.w;
    if(count==0u) return arc;
    var i=0u;
    if(guide_light!=0xffffffffu) {i=guide_light;}
    else if(count>1u) {
        let u=path_random(rng);let v=path_random(rng);
        float probability;i=pick_light(float2(u,v),origin,probability);
        if(probability<=0.) return arc;
    } else {i=path_light_nodes[0].source.y;}
    let light=light_values<V>(i);
    if(light.position.w<=0. || (lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_VOLUME)==0u) return arc;
    var point=light.position.xyz;
    if(light.position.w==3.) {
        let u=path_random(rng);let v=path_random(rng);
        float distance;let axis=emitter_direction(light,origin,float2(u,v),distance);
        point=origin+axis*distance;
    }
    let offset=origin-point;
    arc.projection=-dot(offset,direction);
    let normal=offset+arc.projection*direction;
    arc.height=length(normal);
    if(arc.height<=0. || !isfinite(arc.height)) return arc;
    arc.lower=atan2(-arc.projection,arc.height);
    arc.upper=atan2(limit-arc.projection,arc.height);
    if(light.position.w==2. && light.direction.w>=0.) {
        let axis=normalize(light.direction.xyz);
        let a=dot(axis,normal/arc.height);let b=dot(axis,direction);
        let amplitude=length(float2(a,b));
        if(amplitude<=light.direction.w) {arc.upper=arc.lower;return arc;}
        let center=atan2(b,a);let width=acos(light.direction.w/amplitude);
        arc.lower=max(arc.lower,center-width);
        arc.upper=min(arc.upper,center+width);
    }
    return arc;
}
// For a scattering vertex at distance R from a light, the next ray
// misses by R*sin(theta). Uniform polar angle supplies the matching
// 1/sin(theta) solid-angle density. Retain the original physical phase
// PDF for the complementary emitter/phase MIS weights on other terms.
PathPhaseDirection medium_guided_continuation<V:IVariant>(PathMediumInterval medium,PathPhaseDirection phase,float3 incident,float3 world,inout uint rng,out uint guide_light) {
    guide_light=0xffffffffu;
    let count=path_light_nodes[0].links.w;if(count==0u) return phase;
    var i=path_light_nodes[0].source.y;
    if(count>1u) {
        let u=path_random(rng);let v=path_random(rng);
        float probability;i=pick_light(float2(u,v),world,probability);
        if(probability<=0.) return phase;
    }
    let l=light_values<V>(i);
    if((l.position.w!=1. && l.position.w!=2.) || l.params.y!=0.
        || (lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_VOLUME)==0u) return phase;
    let delta=l.position.xyz-world;let distance=length(delta);
    if(distance<=0.) return phase;
    let axis=delta/distance;
    guide_light=i;
    if(path_random(rng)<.5) {
        let theta=REG_PI*path_random(rng);let phi=REG_TAU*path_random(rng);
        let tangent=normalize(cross(abs(axis.z)<abs(axis.x) ? float3(0.,0.,1.) : float3(1.,0.,0.),axis));
        phase.direction=cos(theta)*axis+sin(theta)*(cos(phi)*tangent+sin(phi)*cross(axis,tangent));
        phase.cosine=dot(incident,phase.direction);
        phase.pdf=medium.pdf(phase.cosine);
        phase.measure=phase.pdf;
        phase.weight=phase.pdf>0. ? medium.phase(phase.cosine)/phase.pdf : float3(0.);
    } else if(phase.pdf==0.) {
        phase.weight*=2.;phase.measure*=.5;return phase;
    }
    let sine=length(cross(axis,phase.direction));
    let ratio=REG_TAU*REG_PI*sine*phase.pdf;
    phase.weight*=2.*ratio/(1.+ratio);
    return phase;
}
float medium_distance_density(PathMediumInterval medium,float distance) {
#if VORK_PATH_HETEROGENEOUS
    // A pointwise proxy gives complementary weights without putting a noisy
    // estimate of optical depth in the denominator of an MIS weight.
    if(medium.varying) return medium_channel_mean(medium.extinction);
#endif
    return medium_channel_mean(medium.extinction*exp(-medium.extinction*distance));
}
// One independently selected interval represents the sum of all proposals on
// this segment. The selected spectral weight is multiplied by the visit count.
enum MediumRequest { Initial, Transmission, Guide, GuidePoint, Collision }
struct MediumLightPoint {
    float optical_length;
    float3 world;
    float3 weight;
    uint count;
    // Independent per-channel weighted samples of all emission on this segment.
    float3 emission;
    float3 arrival_length;
};
void accumulate_segment_emission(inout MediumLightPoint point,inout uint selection_rng,inout float3 radiance,float3 value,float3 lengths) {
#if defined(VORK_LIGHT_PATHS) && defined(VORK_STAGED_CAMERA)
    if(!path_has_arrival_sensor()) {
        radiance+=value*((frame.camera_program.z&1u)!=0u ? spectral_factors(4u) : float3(1.));
        return;
    }
    if(!any(value>0.)) return;
    let sum=point.emission+value;
    let u=path_random(selection_rng);
    point.arrival_length=select(value>u*sum,lengths,point.arrival_length);
    point.emission=sum;
#else
    radiance+=value;
#endif
}
#define VORK_SEGMENT_EMISSION(value, distance) accumulate_segment_emission(light_point,emission_rng,radiance,(value),float3(distance))
bool advance_medium<V:IVariant,P:IProgram>(PathSampler sampler,uint groups,uint transparent,bool guide,uint guide_light,out float analytic_weight,float3 origin,float3 direction,float limit,PathBoundary optical,bool camera_ray,float optical_length,inout float3 throughput VORK_COVERAGE_PARAMETER,inout float3 radiance,inout uint rng,out float distance,out PathMediumInterval vertex,out MediumLightPoint light_point,inout bool noisy_medium VORK_WORK_PARAMETER) {
#else
bool advance_medium(float3 origin,float3 direction,float limit,PathBoundary optical,bool camera_ray,float optical_length,inout float3 throughput VORK_COVERAGE_PARAMETER,inout float3 radiance,inout uint rng,out float distance,out PathMediumInterval vertex,inout bool noisy_medium VORK_WORK_PARAMETER) {
#endif
    var cursor=0.;vertex={};distance=limit;
    light_point={};
    uint selection_rng=pixel_hash(rng^0xee2a3c71u);
    uint emission_rng=pixel_hash(rng^0x9a358cafU);
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
    analytic_weight=1.;
#endif
    while(cursor<limit) {
#if defined(VORK_MEDIUM_LOCAL_LIGHTS) && VORK_PATH_HETEROGENEOUS
        var medium=medium_interval(origin,direction,cursor,limit,camera_ray VORK_WORK_ARGUMENT,~0u,true);
        let interval_start=cursor;
        let length=medium.end-cursor;
        EquiangularDistance arc={};
        float guide_t=0.,guide_pdf=0.,candidate=cursor,sample=0.;
        float3 transmission=1.,initial_finite=0.,initial_world_emission=0.;
        bool emission_only=false;
        var request=MediumRequest.Initial;
        for(;;) {
            // All densities for this leg go through one dispatch. The request
            // identifies which estimator consumes the returned coefficients.
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(request!=MediumRequest.Initial && !medium_work_step(medium_work)) {throughput=float3(0.);return false;}
#endif
            medium.sample_position=origin+direction*candidate;
            medium_sum(medium,request==MediumRequest.Initial);
            if(request==MediumRequest.Initial && !isfinite(medium.majorant)) {
                path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(medium.majorant));medium.valid=false;
            }
            if(!medium.valid) {throughput=float3(0.);return false;}
            if(request==MediumRequest.Initial) {
                initial_finite=medium.finite_extinction;
                initial_world_emission=medium.components[0].emission;
                noisy_medium|=length>0. && (medium.scattering_power>0. || medium.varying);
                if(guide && (medium.scattering_power>0. || medium.varying)) {
                    arc=medium_light_arc<V>(origin+direction*cursor,direction,length,guide_light,rng);
                    if(arc.upper>arc.lower) {
                        guide_t=arc.projection+arc.height*tan(lerp(arc.lower,arc.upper,path_random(rng)));
                        guide_pdf=arc.pdf(guide_t);
                        if(guide_t>=0. && guide_t<length && guide_pdf>0.) {
                            let guide_length=(cursor+guide_t)-cursor;
                            if(medium.exponential) {
                                float3 a,b,g;path_world_exponential(a,b,g);
                                transmission=exp(-medium_exponential_tau(path_spectrum(a)+path_spectrum(b),dot(g,origin+direction*cursor),dot(g,direction),guide_length,cursor+guide_t==REG_FP32_MAX));
                            }
                            if(!medium.varying) transmission*=cursor+guide_t==REG_FP32_MAX ? medium_infinite_transmittance(medium.extinction) : exp(-medium.extinction*guide_length);
                            if(any(transmission>0.)) {
                                if(medium.varying) {
                                    if(medium.majorant>0.) candidate=medium_candidate(cursor,medium.majorant,rng VORK_WORK_ARGUMENT);
                                    else if(!medium.exponential) candidate=lerp(cursor,cursor+guide_t,path_random(rng));
                                    if((medium.majorant>0. && candidate<cursor+guide_t) || (medium.majorant<=0. && !medium.exponential)) {
                                        request=MediumRequest.Transmission;continue;
                                    }
                                }
                                request=MediumRequest.Guide;
                            }
                        }
                    }
                }
            } else if(request==MediumRequest.Transmission) {
                if(medium.majorant>0.) {
                    transmission*=float3(1.)-medium.finite_extinction/medium.majorant;
                    if(any(transmission>0.)) {
                        candidate=medium_candidate(candidate,medium.majorant,rng VORK_WORK_ARGUMENT);
                        if(candidate<cursor+guide_t) continue;
                    }
                }
                request=MediumRequest.Guide;
            } else if(request==MediumRequest.Collision) {
                if(emission_only) {
                    VORK_SEGMENT_EMISSION(throughput*medium.emission*boundary_attenuation(optical,sample)*length,optical_length+candidate*boundary_ior(optical));
                    throughput*=boundary_attenuation(optical,length);
                    VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,length))
                    cursor=medium.end;
                    break;
                }
                let rate=medium_interval_rate(medium,origin+direction*candidate);
                if(!isfinite(rate) || rate<=0.) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(rate));throughput=float3(0.);return false;}
                VORK_SEGMENT_EMISSION(throughput*medium.emission/rate,optical_length+candidate*boundary_ior(optical));
                let extinction=medium_channel_mean(medium.extinction);
                let real=extinction/rate;
                if(path_random(rng)<real) {
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
                    if(arc.upper>arc.lower) analytic_weight=extinction/(extinction+arc.pdf(candidate-interval_start));
#endif
                    throughput/=extinction;distance=candidate;vertex=medium;return true;}
                throughput*=(float3(1.)-medium.extinction/rate)/(1.-real);
                VORK_COVERAGE_ATTENUATE((float3(1.)-medium.extinction/rate)/(1.-real))

                // A ray that carries no radiance has nothing more to trace, but a
                // camera ray's coverage is still being estimated: finish its media.
#ifndef VORK_OPAQUE_MEDIA_VIEWS
                if(!(camera_ray && frame.flags.z>0.) && !any(throughput>float3(0.))) {return false;}
#else
                if(!any(throughput>float3(0.))) {return false;}
#endif

            }
            if(request==MediumRequest.Guide) {
                transmission*=boundary_attenuation(optical,guide_t);
                if(any(transmission!=float3(0.)) && medium.varying) {
                    candidate=cursor+guide_t;request=MediumRequest.GuidePoint;continue;
                }
                request=MediumRequest.GuidePoint;
            }
            if(request==MediumRequest.GuidePoint && any(transmission!=float3(0.)) && medium.scattering_power>0.) {
                light_point.count++;
                if(light_point.count==1u || path_random(selection_rng)*float(light_point.count)<1.) {
                    save_membership(medium_path_slot,leg_membership,medium.occupied_mask);
                    light_point.optical_length=optical_length+(cursor+guide_t)*boundary_ior(optical);
                    light_point.world=origin+direction*(cursor+guide_t);
                    light_point.weight=throughput*transmission/(guide_pdf+medium_distance_density(medium,guide_t));
                }
            }
            if(request!=MediumRequest.Collision) {
                let analytic_absorption=(material_words[frame.medium.x+4u]&2u)!=0u;
                if(medium.exponential && analytic_absorption) {
                    float3 a,b,g;path_world_exponential(a,b,g);
                    let tau=medium_exponential_tau(path_spectrum(a),dot(g,origin+direction*cursor),dot(g,direction),length,medium.end==REG_FP32_MAX);
                    let transmission=exp(-tau-initial_finite*length)*boundary_attenuation(optical,length);
                    throughput*=transmission;
                    VORK_COVERAGE_ATTENUATE(transmission)

                    cursor=medium.end;break;
                }
                if(medium.varying) {
                    if(medium.exponential && medium.end==REG_FP32_MAX) {
                        float3 a,b,g;path_world_exponential(a,b,g);
                        let unattenuated=dot(g,direction)<0. ? initial_world_emission : select((a+b)==float3(0.),initial_world_emission,float3(0.));
                        if(any(unattenuated>float3(0.))) {path_boundary_error(REG_PATH_MEDIUM_DIVERGENT,0xffffffffu);throughput=float3(0.);return false;}
                    }
                    emission_only=medium.majorant==0. && !medium.exponential;
#ifdef VORK_MEDIUM_EMISSION
                    if(!emission_only && medium.end!=REG_FP32_MAX) {
                        // Source sampling must not vanish with extinction. One expected
                        // proposal per normal-length interval bounds thin-emitter variance;
                        // normal-float limits keep the reciprocal representable.
                        let minimum_normal=1.17549435e-38;
                        let source_rate=max(minimum_normal,1./max(length,minimum_normal));
                        medium.majorant=max(medium.majorant,source_rate);
                    }
#endif
                } else break;
            }
            if(emission_only) {
                sample=length*path_random(rng);
                candidate=cursor+sample;
            } else {
                candidate=medium_interval_candidate(medium,origin,direction,cursor,rng VORK_WORK_ARGUMENT);
                let stop=min(candidate,medium.end);
                throughput*=boundary_attenuation(optical,stop-cursor);
                VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,stop-cursor))
                cursor=stop;
                if(candidate>=medium.end) break;
            }
            request=MediumRequest.Collision;
        }
        if(cursor>=medium.end) continue;
#else
        var medium=medium_interval(origin,direction,cursor,limit,camera_ray VORK_WORK_ARGUMENT);
        let length=medium.end-cursor;
        // A camera segment through a sampled medium needs filtering even if
        // this realization reaches the environment without a collision.
        noisy_medium |= length>0. && (medium.scattering_power>0.
#if VORK_PATH_HETEROGENEOUS
            || medium.varying
#endif
        );
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
        EquiangularDistance arc={};
        if(guide && (medium.scattering_power>0.
#if VORK_PATH_HETEROGENEOUS
            || medium.varying
#endif
        )) {
            arc=medium_light_arc<V>(origin+direction*cursor,direction,length,guide_light,rng);
            if(arc.upper>arc.lower) {
                let t=arc.projection+arc.height*tan(lerp(arc.lower,arc.upper,path_random(rng)));
                let q=arc.pdf(t);
                if(t>=0. && t<length && q>0.) {
                    // A guide can propose a point far beyond an opaque exponential tail.
                    // Test its transmission before evaluating coefficients at that point.
                    let transmission=interval_transmittance(medium,origin,direction,cursor,cursor+t,float3(1.),rng VORK_WORK_ARGUMENT)*boundary_attenuation(optical,t);
                    if(any(transmission!=float3(0.))) {
                        let world=origin+direction*(cursor+t);
                        var point=medium;
#if VORK_PATH_HETEROGENEOUS
                        if(medium.varying) point=medium_at(medium,world VORK_WORK_ARGUMENT);
#endif
                        if(point.scattering_power>0.) {
                            light_point.count++;
                            if(light_point.count==1u || path_random(selection_rng)*float(light_point.count)<1.) {
                                save_membership(medium_path_slot,leg_membership,point.occupied_mask);
                                light_point.optical_length=optical_length+(cursor+t)*boundary_ior(optical);
                                light_point.world=world;
                                light_point.weight=throughput*transmission/(q+medium_distance_density(point,t));
                            }
                        }
                    }
                }
            }
        }
        let interval_start=cursor;
#endif
#if VORK_PATH_HETEROGENEOUS
        if(!medium.valid) {throughput=float3(0.);return false;}
#ifdef VORK_MEDIUM_ABSORPTION_ONLY
        const bool analytic_absorption=true;
#else
        let analytic_absorption=(material_words[frame.medium.x+4u]&2u)!=0u;
#endif
        if(medium.exponential && analytic_absorption) {
            float3 a,b,g;path_world_exponential(a,b,g);
            let tau=medium_exponential_tau(path_spectrum(a),dot(g,origin+direction*cursor),dot(g,direction),length,medium.end==REG_FP32_MAX);
            let transmission=exp(-tau-medium_finite_extinction(medium)*length)*boundary_attenuation(optical,length);
            throughput*=transmission;
            VORK_COVERAGE_ATTENUATE(transmission)

            cursor=medium.end;continue;
        }
        if(medium.varying) {
            if(medium.exponential && medium.end==REG_FP32_MAX) {
                float3 a,b,g;path_world_exponential(a,b,g);
                let unattenuated=dot(g,direction)<0. ? medium.components[0].emission : select((a+b)==float3(0.),medium.components[0].emission,float3(0.));
                if(any(unattenuated>float3(0.))) {path_boundary_error(REG_PATH_MEDIUM_DIVERGENT,0xffffffffu);throughput=float3(0.);return false;}
            }
            let emission_only=medium.majorant==0. && !medium.exponential;
#ifdef VORK_MEDIUM_EMISSION
            if(!emission_only && medium.end!=REG_FP32_MAX) {
                // Source sampling must not vanish with extinction. One expected
                // proposal per normal-length interval bounds thin-emitter variance;
                // normal-float limits keep the reciprocal representable.
                let minimum_normal=1.17549435e-38;
                let source_rate=max(minimum_normal,1./max(length,minimum_normal));
                medium.majorant=max(medium.majorant,source_rate);
            }
#endif
            while(cursor<medium.end) {
                float sample=0.;
                float candidate;
                if(emission_only) {
                    sample=length*path_random(rng);
                    candidate=cursor+sample;
                } else {
                    candidate=medium_interval_candidate(medium,origin,direction,cursor,rng VORK_WORK_ARGUMENT);
                    let stop=min(candidate,medium.end);
                    throughput*=boundary_attenuation(optical,stop-cursor);
                    VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,stop-cursor))
                    cursor=stop;
                    if(candidate>=medium.end) break;
                }
                let point=medium_at(medium,origin+direction*candidate VORK_WORK_ARGUMENT);
                if(!point.valid) {throughput=float3(0.);return false;}
                if(emission_only) {
                    VORK_SEGMENT_EMISSION(throughput*point.emission*boundary_attenuation(optical,sample)*length,optical_length+candidate*boundary_ior(optical));
                    throughput*=boundary_attenuation(optical,length);
                    VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,length))
                    cursor=medium.end;
                    break;
                }
                let rate=medium_interval_rate(medium,origin+direction*candidate);
                if(!isfinite(rate) || rate<=0.) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(rate));throughput=float3(0.);return false;}
                VORK_SEGMENT_EMISSION(throughput*point.emission/rate,optical_length+candidate*boundary_ior(optical));
                let extinction=medium_channel_mean(point.extinction);
                let real=extinction/rate;
                if(path_random(rng)<real) {
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
                    if(arc.upper>arc.lower) analytic_weight=extinction/(extinction+arc.pdf(candidate-interval_start));
#endif
                    throughput/=extinction;distance=candidate;vertex=point;return true;}
                throughput*=(float3(1.)-point.extinction/rate)/(1.-real);
                VORK_COVERAGE_ATTENUATE((float3(1.)-point.extinction/rate)/(1.-real))

                // A ray that carries no radiance has nothing more to trace, but a
                // camera ray's coverage is still being estimated: finish its media.
#ifndef VORK_OPAQUE_MEDIA_VIEWS
                if(!(camera_ray && frame.flags.z>0.) && !any(throughput>float3(0.))) {return false;}
#else
                if(!any(throughput>float3(0.))) {return false;}
#endif
            }
            continue;
        }
#endif
#endif
        let infinite=medium.end==REG_FP32_MAX;
        let attenuation=infinite ? medium_infinite_transmittance(medium.extinction) : exp(-medium.extinction*length);
        var emission_extinction=medium.extinction;
        if(optical.attenuation.depth>0.) {emission_extinction+=-log(select(optical.attenuation.color>float3(0.),optical.attenuation.color,float3(1.)))/optical.attenuation.depth;}
        var unattenuated_emission=medium.emission;
        if(optical.attenuation.depth>0.) {unattenuated_emission=select(optical.attenuation.color>float3(0.),unattenuated_emission,float3(0.));}
        if(medium.end==REG_FP32_MAX && any(select(emission_extinction==float3(0.),unattenuated_emission,float3(0.))>float3(0.))) {
            path_boundary_error(REG_PATH_MEDIUM_DIVERGENT,0xffffffffu);throughput=float3(0.);return false;
        }
        var emission=infinite ? medium_equilibrium(medium.emission,MediumExtinction(float3(1.),emission_extinction))
            : medium_integrated_coefficient(medium.emission,emission_extinction,length,exp(-emission_extinction*length));
        if(optical.attenuation.depth>0.) {emission=select(optical.attenuation.color>float3(0.),emission,float3(0.));}
#ifdef VORK_LIGHT_PATHS
        // Only detector programs need a sampled arrival distance. Ordinary
        // camera programs retain the exact homogeneous emission integral.
        if(path_has_arrival_sensor() && any(medium.emission!=float3(0.))) {
            let u=path_random(rng);
            if(infinite) {
                // Sample each channel from its normalized transmittance.
                let lengths=optical_length+(cursor-log(1.-u)/select(emission!=0.,emission_extinction,float3(1.)))*boundary_ior(optical);
                accumulate_segment_emission(light_point,emission_rng,radiance,throughput*emission,lengths);
            } else {
                let t=length*u;
                VORK_SEGMENT_EMISSION(throughput*unattenuated_emission*exp(-emission_extinction*t)*length,optical_length+(cursor+t)*boundary_ior(optical));
            }
        } else {
            VORK_SEGMENT_EMISSION(throughput*emission,REG_FP32_MAX);
        }
#else
        radiance+=throughput*emission;
#endif

        if(medium.scattering_power>0.) {
            let ux=path_random(rng);let uy=path_random(rng);
            let flight=medium_free_flight(medium.extinction,length,float2(ux,uy),infinite);
            if(flight.event && !isfinite(flight.distance)) {path_sample_nonfinite=true;throughput=float3(0.);return false;}
            throughput*=flight.weight*boundary_attenuation(optical,flight.distance);
            VORK_COVERAGE_ATTENUATE(flight.weight*boundary_attenuation(optical,flight.distance))

            if(flight.event) {
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
                if(arc.upper>arc.lower) {
                    let p=medium_distance_density(medium,flight.distance);
                    let q=arc.pdf(flight.distance);
                    if(q>0.) analytic_weight=p/(p+q);
                }
#endif
                distance=cursor+flight.distance;vertex=medium;return true;}
        }else{
            throughput*=attenuation*boundary_attenuation(optical,length);
            VORK_COVERAGE_ATTENUATE(attenuation*boundary_attenuation(optical,length))
        }
        cursor=medium.end;
    }
    return false;
}
#else
float3 straight_participating_transmittance(float3 origin,float3 direction,float distance,inout uint rng VORK_WORK_PARAMETER) {return float3(1.);}
#endif

float3 participating_transmittance(float3 origin,float3 direction,float distance,inout uint rng VORK_WORK_PARAMETER) {
#ifndef VORK_PROPAGATION
    return straight_participating_transmittance(origin,direction,distance,rng VORK_WORK_ARGUMENT);
#else
    var escaped=false;var previous_distance=0.;var result=float3(1.);var remaining=distance;
    PropagationCycle cycle={};
    for(;;) {
        if(!escaped && flight_repeats(cycle,origin,direction,previous_distance,remaining,result,rng)) return float3(0.);
        float limit;float3 transfer;
        if(!propagation_segment(origin,direction,escaped,previous_distance,limit,transfer)) return float3(0.);
        limit=min(limit,remaining);
        result*=straight_participating_transmittance(origin,direction,limit,rng VORK_WORK_ARGUMENT);
        if(limit==REG_FP32_MAX || limit>=remaining) return result;
        origin+=direction*limit;remaining-=limit;
    }
#endif
}

#endif
