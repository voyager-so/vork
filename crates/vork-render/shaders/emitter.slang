import frame;
import material;
import variant;
import vork_constants;
__exported import light_connection;
__exported import emitter_geometry;

EmitterEvaluation emitter_eval_li<V:IVariant>(LightValues l,float3 world,float3 direction) {
    return emitter_eval_li<V>(l,world,direction,material_words);
}

// Conditional source measure. Discrete source-selection probability remains in
// the consumer, never folded into these shape PDFs. Delta radiance is the
// integrated connection weight (a unit probability mass, no sr^-1 density).
LightConnection emitter_sample_li<V:IVariant>(LightValues l,uint identity,float3 world,float2 u,uint sample_index=0u) {
    LightConnection sample={};sample.identity=identity;sample.sample_index=sample_index;sample.delta=emitter_delta(l);
    sample.direction=emitter_direction(l,world,u,sample.distance);
    if(l.position.w>0.) {sample.endpoint=world+sample.direction*sample.distance;}
    if(sample.delta) {
        sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,material_words);
        if(l.position.w>0.) {
            let squared=sample.distance*sample.distance;
            let denominator=4.*REG_PI*squared;
            sample.radiance=denominator>0. ? sample.radiance/denominator*emitter_window(l,world,sample.direction) : float3(0.);
        }
    } else {
        let value=emitter_eval_li<V>(l,world,sample.direction);
        sample.radiance=value.radiance;sample.pdf=value.pdf;
    }
    return sample;
}

// Analytic secondary-response approximation: one central source connection.
// Shape construction still belongs to the physical sampler (including the
// first sphere surface), independently of this consumer's quadrature policy.
LightConnection emitter_center_li<V:IVariant>(LightValues light,uint identity,float3 world,uint sample_index=0u) {
    let u=light.position.w==3. && light.emitter_u.w==0. ? float2(.5) : float2(0.);
    return emitter_sample_li<V>(light,identity,world,u,sample_index);
}

// Distant declared emitters have no finite surface in the ray hierarchy.
// Camera escapes see their ordinary shape and radiance, including bent exits.
float3 camera_distant_lights(Frame f,StructuredBuffer<Light> source_lights,float3 direction) {
    var radiance=float3(0.);
    for(uint i=0u;i<uint(frame_light_count(f));i++) {
        let l=specialized_light<Unspecialized>(source_lights[i]);
        if(l.position.w!=0. || (source_lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_CAMERA)==0u) {continue;}
        radiance+=emitter_eval_li<Unspecialized>(l,float3(0.),direction).radiance;
    }
    return radiance;
}

EmitterEvaluation camera_local_emitter(float3 origin,float3 direction,float minimum,float maximum,out uint source) {
    return camera_local_emitter(frame,lights,material_words,origin,direction,minimum,maximum,source);
}
