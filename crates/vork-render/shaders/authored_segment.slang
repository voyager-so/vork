#ifdef VORK_PROPAGATION
// Included by the authored unit and the scene kernel.
static const uint segment_advanced=0u, segment_absorbed=1u, segment_stalled=2u, segment_invalid=3u;
float3 propagation_bound(uint base) {
    return asfloat(uint3(material_words[base],material_words[base+1u],material_words[base+2u]));
}
bool propagation_box(float3 p,float3 d,float3 lower,float3 upper,out float entry,out float exit) {
    entry=0.;exit=REG_FP32_MAX;
    for(uint axis=0u;axis<3u;axis++) {
        if(d[axis]==0.) {
            if(p[axis]<lower[axis] || p[axis]>upper[axis]) return false;
        } else {
            let a=(lower[axis]-p[axis])/d[axis];
            let b=(upper[axis]-p[axis])/d[axis];
            entry=max(entry,min(a,b));exit=min(exit,max(a,b));
        }
    }
    return exit>entry;
}
// radiance is applied at the segment's start, including when a hit truncates it.
// Once the box is left, the remainder of this free flight stays straight.
uint authored_segment(uint base,float time,float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float distance,out float3 radiance) {
    distance=REG_FP32_MAX;radiance=float3(1.);
    if(escaped) return segment_advanced;
    let lower=propagation_bound(base);
    let upper=propagation_bound(base+3u);
    float entry,exit;
    if(!propagation_box(p,d,lower,upper,entry,exit)) {escaped=true;return segment_advanced;}
    let tolerance=REG_FP32_GAMMA7*max(1.,max(abs(p.x),max(abs(p.y),abs(p.z))));
    if(entry>tolerance) {
        distance=entry;
        if(all(p+d*distance==p)) {return segment_stalled;}
        return segment_advanced;
    }
    let s=propagation_dispatch(clamp(p,lower,upper),d,time,previous_distance,base+6u);
    if(s.absorbed) return segment_absorbed;
    if(!all(isfinite(s.direction)) || dot(s.direction,s.direction)<=0. || !isfinite(s.distance) || s.distance<0. || !all(isfinite(s.radiance)) || any(s.radiance<float3(0.))) {
        return segment_invalid;
    }
    if(s.distance==0.) {return segment_stalled;}
    d=normalize(s.direction);radiance=s.radiance;
    // The program may turn outward at the boundary.
    if(!propagation_box(p,d,lower,upper,entry,exit)) {escaped=true;return segment_advanced;}
    distance=min(s.distance,exit);escaped=s.distance>=exit;
    previous_distance=distance;
    if(all(p+d*distance==p)) {return segment_stalled;}
    return segment_advanced;
}
#endif
