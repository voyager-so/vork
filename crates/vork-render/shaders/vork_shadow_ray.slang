import vork_visibility;
import hit_geometry;
import vork_constants;
import vork_prelude;
import vork_sampling;
import vork_ray_sampling;
import vork_ray_alpha;
import emitter;
import variant;
#if defined(VORK_FIBRE) && defined(VORK_PROGRAM_COVERAGE)
import vork_fibre_ray;
#endif
internal extern uint shadow_ray_groups(uint index);
internal extern uint shadow_ray_material(uint index);
#ifdef VORK_PROGRAM_COVERAGE
internal extern float3 shadow_ray_fields(RaytracingAccelerationStructure scene,RayGeometry geometry,RayDesc ray,uint groups,bool all_casters,uint sample_index);
internal extern float3 shadow_ray_contained(RaytracingAccelerationStructure scene,RayGeometry geometry,RayDesc ray,bool all_casters,uint groups,uint sample_index);
internal extern float3 shadow_ray_candidate(RaytracingAccelerationStructure scene,RayGeometry geometry,RayIntersection hit,float3x4 world_to_object,RayDesc ray,float distance,uint sample_index,uint sample_count);
#endif
import vork_ray_visibility;
// Triangle representation consumes the connection without resampling its source.
public float3 ray_connection_transmittance(RaytracingAccelerationStructure scene,RayGeometry geometry,Receiver receiver,LightConnection connection,ConnectionPolicy policy,out float blocker,bool fibre=false) {
    blocker=-1.;
    let world=receiver.world;let normal=receiver.normal;let position_error=receiver.position_error;
    let direction=connection.direction;let distance=connection.distance;let sample_index=receiver.sample_index;
    let origin=ray_origin(world,normal,direction,position_error);
    let all_casters=policy.all_casters;
    // Visit every eligible crossing, including null sheets in otherwise opaque
    // geometry. Only zero RGB throughput ends the connection early.
    let ray_flags=RAY_FLAG_FORCE_NON_OPAQUE;
    RayDesc ray;ray.Origin=origin;ray.TMin=0.;ray.Direction=direction;ray.TMax=max(distance-length(origin-world),0.);
    // Candidate coverage decisions index the exposure's samples: its scene-time
    // strata times the visibility samples each integrates in decoupled colour
    // (sampling.w, 0 elsewhere), as sample_index does.
    let budget=receiver.sample_count;
#if defined(VORK_FIBRE) && defined(VORK_PROGRAM_COVERAGE)
    if (fibre) {return fibre_ray_visibility(scene,geometry,ray,all_casters,policy.groups,sample_index,budget)*shadow_ray_contained(scene,geometry,ray,all_casters,policy.groups,sample_index);}
#endif
    var fields=float3(1.);
#ifdef VORK_PROGRAM_COVERAGE
    fields=shadow_ray_fields(scene,geometry,ray,policy.groups,all_casters,sample_index);
#endif
    if(!any(fields>float3(0.))) return float3(0.);
    if (policy.proven_opaque) {
        blocker=opaque_shadow_distance(scene,origin,direction,ray.TMax,REG_RAY_SHADOW);
        return fields*select(blocker>=0.,0.,1.);
    }
    var result=ConnectionVisibility(fields,0u);
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene,ray_flags,policy.ray_mask,ray);
    while (query.Proceed()) {
        let hit=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
        if (!all_casters && !links_intersect(shadow_ray_groups(hit.instance_custom_data),policy.groups)) {continue;}
#ifdef VORK_PROGRAM_COVERAGE
        let transmission=shadow_ray_candidate(scene,geometry,hit,query.CandidateWorldToObject3x4(),ray,query.CandidateTriangleRayT(),sample_index,budget);
#else
        let transmission=float3(1.-ray_candidate_opacity(geometry.words,hit,shadow_ray_material(hit.instance_custom_data)));
#endif
        if(any(transmission<float3(1.))) {
            let t=query.CandidateTriangleRayT();
            blocker=blocker<0. ? t : min(blocker,t);
        }
        result.transmittance*=transmission;
        if (!any(result.transmittance>float3(0.))) {return float3(0.);}
    }
#ifdef VORK_PROGRAM_COVERAGE
    result.transmittance*=shadow_ray_contained(scene,geometry,ray,all_casters,policy.groups,sample_index);
#endif
    return result.transmittance;
}
