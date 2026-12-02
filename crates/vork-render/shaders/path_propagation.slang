#ifdef VORK_PATH_CONTEXT
// One authored segment, clipped at the box. No numerical physics lives here.
#ifdef VORK_PROPAGATION
#if !defined(VORK_STAGED_FLIGHT) || defined(VORK_INLINE_FLIGHT)
import propagation_program;
#endif
import propagation_call;
bool flight_repeats(inout PropagationCycle cycle,float3 p,float3 d,float previous,float remaining,float3 gain,uint rng) {
    if(!cycle.repeats(p,d,previous,remaining,gain,rng)) return false;
    transport_stalled=true;
    return true;
}
#if !defined(VORK_STAGED_FLIGHT) || defined(VORK_INLINE_FLIGHT)
#include "authored_segment.slang"
#endif
#endif
bool propagation_segment(float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float distance,out float3 radiance) {
#if defined(VORK_INLINE_FLIGHT)
    let status=authored_segment(path_settings.authored_flight.x,frame.scene.x,p,d,escaped,previous_distance,distance,radiance);
    if(status==segment_stalled) transport_stalled=true;
    if(status==segment_invalid) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
    return status==segment_advanced;
#elif defined(VORK_STAGED_FLIGHT)
    if(escaped) { distance=REG_FP32_MAX;radiance=float3(1.);return true; }
    PropagationCall flight={};
    flight.position=p;
    flight.direction=d;
    flight.time=frame.scene.x;
    flight.base=path_settings.authored_flight.x;
    flight.previous_distance=previous_distance;
#ifdef VORK_METAL
    flight=metal_path_call(path_settings.authored_flight.y,flight,vork_table_args);
#else
    CallShader(path_settings.authored_flight.y,flight);
#endif
    d=flight.direction;
    escaped=flight.escaped;
    previous_distance=flight.previous_distance;
    distance=flight.distance;
    radiance=flight.radiance;
    if(flight.status==2u) transport_stalled=true;
    if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
    return flight.status==0u;
#elif defined(VORK_PROPAGATION)
    let status=authored_segment(path_settings.propagation.x,frame.scene.x,p,d,escaped,previous_distance,distance,radiance);
    if(status==segment_stalled) transport_stalled=true;
    if(status==segment_invalid) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
    return status==segment_advanced;
#else
    distance=REG_FP32_MAX;radiance=float3(1.);
    return true;
#endif
}
struct SubsurfaceSegments : ISubsurfaceSegments {
#ifdef VORK_PROPAGATION
    static const bool propagated=true;
#else
    static const bool propagated=false;
#endif
    static bool segment(float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float limit,out float3 transfer) {
        return propagation_segment(p,d,escaped,previous_distance,limit,transfer);
    }
};

#endif
