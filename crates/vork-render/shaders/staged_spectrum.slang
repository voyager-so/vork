#ifdef VORK_PATH_SAMPLING_CONTEXT
#ifdef VORK_LIGHT_PATHS
import camera_dispatch;
import vork_spectrum;
static PathSensorContext path_sensor_context;
static float path_wavelength_scale;
#ifdef VORK_STAGED_CAMERA
// Keep one column address across material calls. Load the factors only in
// branches that actually evaluate a spectral color or publish an arrival.
static uint path_basis_word;
static uint path_camera_callable_base;
float spectral_factor(uint index) {
    return asfloat(path_pixels[path_basis_word-index*path_settings.propagation.y]);
}
float3 spectral_factors(uint first) {
    return float3(spectral_factor(first),spectral_factor(first+1u),spectral_factor(first+2u));
}
#endif
bool path_has_arrival_sensor() {
#if defined(VORK_PATH_MEDIA) && defined(VORK_STAGED_CAMERA)
    // A fog stage with no appended detector units can fold every sensor call away.
    if(path_camera_callable_base==0u) return false;
#endif
    return (frame.camera_program.z&4u)!=0u;
}
float3 path_arrival(float optical_length) {
    var ctx=path_sensor_context;ctx.path_length=optical_length;
#ifdef VORK_STAGED_CAMERA
    let response=(frame.camera_program.z&1u)!=0u ? spectral_factors(4u) : float3(1.);
#ifdef VORK_STAGED_FLIGHT
    // Resolve applies the common spectral conversion when there is no authored sensor.
    if (!path_has_arrival_sensor()) return float3(1.);
#else
    if (!path_has_arrival_sensor()) return response;
#endif
    CameraCall call={};
    call.sensing=true;
    call.sensor=ctx;
    call.base=frame.camera_program.y;

#ifdef VORK_METAL
    call=metal_path_call(path_camera_callable_base+frame.camera_program.x-1u,call,vork_table_args);
#else
    CallShader(path_camera_callable_base+frame.camera_program.x-1u,call);
#endif
    return response*call.ray.weight;
#else
    let response=(frame.camera_program.z&1u)!=0u ? spectral_response(ctx.wavelength) : float3(1.);
    return response*sensor_dispatch(frame.camera_program.x,frame.camera_program.y,ctx);
#endif
}
float3 path_spectrum(float3 rgb,bool emission=false) {
    if ((frame.camera_program.z&1u)==0u) return rgb;
#ifdef VORK_STAGED_CAMERA
    return float3(dot(max(rgb,float3(0.)),spectral_factors(0u))*(emission ? spectral_factor(3u) : 1.));
#else
    return spectral_value(rgb,path_sensor_context.wavelength*path_wavelength_scale,emission);
#endif
}
#else
float3 path_spectrum(float3 rgb,bool emission=false) {return rgb;}
float3 path_arrival(float optical_length) {return float3(1.);}
#endif
float3 connection_arrival(float prefix,float distance,float ior) {
    return path_arrival(distance>=REG_FP32_MAX ? REG_FP32_MAX : prefix+distance*ior);
}
#endif
