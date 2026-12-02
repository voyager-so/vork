// Resolve, lens/shutter filtering and exact output controls. Native slots follow resolve_native.rs.
import radiance_terms;
import vork_constants;
import output_diagnostics;
import vork_prelude;
import vork_sampling;
import vork_visibility;
[[vk::binding(67,0)]] StructuredBuffer<uint> sampling;

uint2 dimensions(Texture2D<float4> t) { uint w,h;t.GetDimensions(w,h);return uint2(w,h); }
uint2 dimensions(Texture2D<uint4> t) { uint w,h;t.GetDimensions(w,h);return uint2(w,h); }
uint3 dimensions(Texture3D<float4> t) { uint w,h,d;t.GetDimensions(w,h,d);return uint3(w,h,d); }
uint pack_unorm(float4 v) {uint4 q=uint4(round(saturate(v)*255.));return q.x|(q.y<<8u)|(q.z<<16u)|(q.w<<24u);}

[[vk::binding(0,0)]] Texture2D<float4> color;
[[vk::binding(1,0)]] Texture2D<float4> depth;
[[vk::binding(2,0)]] Texture2D<uint4> ids;
[[vk::binding(11,0)]] StructuredBuffer<float> diffuse_response;
[[vk::binding(0,1)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> output;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> pixels;
[[vk::binding(47,0)]] RWStructuredBuffer<uint> nonfinite;
[[vk::binding(70,0)]] RWStructuredBuffer<uint> output_errors;
[[vk::binding(5,0)]] ConstantBuffer<Frame> frame;
[[vk::binding(6,0)]] Texture2D<float4> normals;
[[vk::binding(7,0)]] Texture2D<float4> ambient;
[[vk::binding(8,0)]] Texture2D<float4> ao_texture;
[[vk::binding(58,0)]] Texture2D<float4> ao_cell_receivers;
[[vk::binding(68,0)]] Texture2D<float4> ao_receivers;
[[vk::binding(69,0)]] Texture2D<float4> ao_normals;

[[vk::binding(9,0)]] Texture2D<float4> motion;
[[vk::binding(10,0)]] RWStructuredBuffer<float4> accumulation;
[[vk::binding(12,0)]] SamplerState env_sampler;
// The forward BRDF's prefiltered environment remains the miss radiance.
// Split-sum response follows the split-sum F0*energy.x + F90*energy.y approximation;
// screen marching is local to vork, with no imported scene/framegraph machinery.
[[vk::binding(16,0)]] Texture2D<float4> env_specular;

[[vk::binding(41,0)]] Texture2D<float4> indirect;
import vork_control_sample;
[[vk::binding(43,0)]] StructuredBuffer<uint> control_material_words;
[[vk::binding(44,0)]] StructuredBuffer<Light> control_lights;
#ifdef VORK_RESOLVE_SINGLE
[[vk::binding(51,0)]] Texture2D<float> raster_depth;
[[vk::binding(52,0)]] Texture2D<uint4> raster_ids;
[[vk::binding(53,0)]] Texture2D<float4> raster_normals;
[[vk::binding(54,0)]] Texture2D<float4> raster_ambient;
[[vk::binding(55,0)]] Texture2D<float4> raster_motion;
static const uint raster_samples=1;
#else
[[vk::binding(51,0)]] Texture2DMS<float> raster_depth;
[[vk::binding(52,0)]] Texture2DMS<uint4> raster_ids;
[[vk::binding(53,0)]] Texture2DMS<float4> raster_normals;
[[vk::binding(54,0)]] Texture2DMS<float4> raster_ambient;
[[vk::binding(55,0)]] Texture2DMS<float4> raster_motion;
static const uint raster_samples=4;
#endif
// EffectPlan::fuse_controls excludes GI, traced reflections, denoising and
// compositing. Keep that contract static so unused filters cannot inflate it.
#ifdef VORK_RESOLVE_FUSED
static const bool fused_controls=true;
#else
static const bool fused_controls=false;
#endif
static RasterControls raster_controls;
float4 control_depth(int2 p) {if(fused_controls) return raster_controls.depth;return depth.Load(int3(p,0));}
uint4 control_ids(int2 p) {if(fused_controls) return raster_controls.ids;return ids.Load(int3(p,0));}
float4 control_normals(int2 p) {if(fused_controls) return raster_controls.normals;return normals.Load(int3(p,0));}
float4 control_ambient(int2 p) {if(fused_controls) return raster_controls.ambient;return ambient.Load(int3(p,0));}
float4 control_motion(int2 p) {if(fused_controls) return raster_controls.motion;return motion.Load(int3(p,0));}
float4 receiver_hemisphere(int2 p,float3 position,float3 n,bool match_object,uint object) {
    let coord=(float2(p)+.5)/frame.ao.w-.5;let base=int2(floor(coord));
    let view_depth=-(mul(float4(position,1.),frame.view)).z;
    let thickness=max(REG_AO_FILTER_MIN_THICKNESS,view_depth*REG_AO_FILTER_DEPTH_SCALE);
    var sum=0.;var weights=0.;var incident=float3(0.);
    for(var y=1-REG_AO_UPSAMPLE_RADIUS;y<=REG_AO_UPSAMPLE_RADIUS;y++) {for(var x=1-REG_AO_UPSAMPLE_RADIUS;x<=REG_AO_UPSAMPLE_RADIUS;x++) {
        let q=clamp(base+int2(x,y),int2(0),int2(dimensions(ao_texture))-1);
        let tap=ao_texture.Load(int3(q,0));if (tap.y<=0.) {continue;}
        let site=ao_cell_receivers.Load(int3(q,0));
        if(match_object && asuint(site.w)!=object) {continue;}
        let other=site.xyz;
        let other_normal=decode_octahedron(tap.zw);
        let dz=dot(other-position,n)/thickness;
        let spatial=max(float2(0.),float2(1.)-abs(float2(base+int2(x,y))-coord)/float(REG_AO_UPSAMPLE_RADIUS));
        let weight=spatial.x*spatial.y*exp(-dz*dz)*pow(max(dot(n,other_normal),0.),REG_AO_BLUR_NORMAL_POWER);
        sum+=tap.x*weight;weights+=weight;
        if (frame.flags.w>0.) {incident+=indirect.Load(int3(q,0)).rgb*weight;}
    }}
    if (weights<=REG_POSITIVE_EPSILON) {return float4(0.,0.,0.,1.);}
    return float4(incident/weights,sum/weights);
}

float4 hemisphere(int2 p) {
    if(fused_controls || (frame.ao.y<=0. && frame.flags.w==0.)) {return float4(0.,0.,0.,1.);}
    let receiver=ao_receivers.Load(int3(p,0));
    if(receiver.w>=1.) {return float4(0.,0.,0.,1.);}
    if(frame.ao.w==1.) {
        var incident=float3(0.);
        if(frame.flags.w>0.) {incident=indirect.Load(int3(p,0)).rgb;}
        return float4(incident,ao_texture.Load(int3(p,0)).x);
    }
    return receiver_hemisphere(p,receiver.xyz,normalize(ao_normals.Load(int3(p,0)).xyz),false,0u);
}

[[vk::binding(24,0)]] Texture2DArray<float4> reflections;
// Preserve per-pixel Monte Carlo estimates for the final denoiser. Filtering
// signed replacement terms here both moves the retained environment baseline
// across receivers and turns sampling noise into spatially coherent features.
float3 screen_reflection(int2 p) {
    if (fused_controls || frame.projection.z!=REG_REFLECTIONS_RAY || frame.sampling.w==0u) {return float3(0.);}
    var sum=float3(0.);
    for (uint c=0u;c<REG_REFLECTION_CLASSES;c++) {sum+=reflections.Load(int4(p,int(c),0)).rgb;}
    return sum;
}
bool colour_requires_controls() {
    return !fused_controls && (frame.flags.w>0. || (frame.projection.z==REG_REFLECTIONS_RAY && frame.sampling.w>0u));
}
float3 linear_color(int2 p) {
    // Spectral matching functions have signed RGB samples. Retain the signs
    // until exposure integration; clipping each sample biases their mean.
    if (!colour_requires_controls()) {return color.Load(int3(p,0)).rgb;}
    if(frame.flags.w==float(REG_CAMERA_INDIRECT_PER_SLOT)) {
        let size=dimensions(color);let pixels=size.x*size.y;
        let index=uint(p.y)*size.x+uint(p.x);
        let count=uint(diffuse_response[3u*pixels+index]);
        var resolved=color.Load(int3(p,0)).rgb+screen_reflection(p);
        for(uint slot=0u;slot<count;slot++) {
            let dst=4u*pixels+(index*frame.sampling.w+slot)*REG_CAMERA_HEMISPHERE_WORDS;
            let world=float3(diffuse_response[dst],diffuse_response[dst+1u],diffuse_response[dst+2u]);
            let normal=decode_octahedron(unpackHalf2x16ToFloat(asuint(diffuse_response[dst+3u])));
            let object=asuint(diffuse_response[dst+4u]);
            let r=unpackHalf2x16ToFloat(asuint(diffuse_response[dst+5u]));
            let g=unpackHalf2x16ToFloat(asuint(diffuse_response[dst+6u]));
            let b=unpackHalf2x16ToFloat(asuint(diffuse_response[dst+7u]));
            let baseline=float3(r.x,g.x,b.x);
            let response=float3(r.y,g.y,b.y);
            let estimate=receiver_hemisphere(p,world,normal,true,object);
            resolved+=response*estimate.rgb-baseline*(1.-estimate.a);
        }
        return resolved;
    }
    let estimate=hemisphere(p);let visibility=estimate.a;
    // This attachment carries only the exact diffuse baseline. Glossy,
    // emission and direct light belong to independent providers.
    let fill=control_ambient(p).rgb;
    var response=float3(0.);
    // The decoupled receiver gates the estimate (hemisphere); pixels without opaque slots carry a zero response.
    if (!fused_controls && frame.flags.w>0.) {
        let at=(uint(p.y)*dimensions(color).x+uint(p.x))*3u;
        response=float3(diffuse_response[at],diffuse_response[at+1u],diffuse_response[at+2u]);
        // The shade's coverage- and transmittance-weighted response (decoupled.slang).

    }
    return compose_indirect(color.Load(int3(p,0)).rgb,fill,visibility,screen_reflection(p),response,estimate.rgb);
}
// One exposure sample as associated colour, the authority through
// accumulation, denoising and composition. Forward colour is premultiplied
// over transparent black, so a sample may carry radiance with no coverage (a
// glow in front of a transparent background). Its coverage is an estimate
// whose samples may lie outside [0,1]; it is clamped once, on the mean. An
// opaque film is fully covered.
float4 sample_associated(int2 p) {
    return float4(linear_color(p),select(frame.flags.z>0.,color.Load(int3(p,0)).a,1.));
}
// Display colour, derived once from the completed mean: straight colour under
// coverage. Without coverage there is no straight colour and the display takes
// the associated colour as it is, which alpha hides in a format that has it.
float3 display_color(float4 associated) {
    var color=associated.rgb;
    if (associated.a>0.) {color/=associated.a;}
    return color;
}
[[vk::binding(45,0)]] StructuredBuffer<float4> post_color;
uint2 output_size() {uint w,h;output.GetDimensions(w,h);return uint2(w,h);}
void store_color(float4 associated,float3 unassociated,float alpha,uint2 pixel,uint i,uint count,uint flags) {
    if (!all(isfinite(associated)) || !all(isfinite(unassociated)) || !isfinite(alpha)) {InterlockedMax(output_errors[0],REG_RADIANCE_NONFINITE);}
    check_nonfinite(nonfinite,REG_NONFINITE_RESOLVE,associated);
    if ((flags&REG_OUTPUT_FLOAT_COLOR)!=0u) {
        for(var channel=0u;channel<4u;channel++) {
            pixels[(REG_FLOAT_COLOR_PLANE+channel)*count+i]=asuint(associated[channel]);
        }
    }
    if ((flags&(REG_OUTPUT_GPU_COLOR|REG_OUTPUT_COLOR_PLANE))!=0u) {
        let base=uint(frame.display.w);let value=float4(unassociated,alpha);
        for(uint channel=0u;channel<4u;channel++) {pixels[(base+channel)*count+i]=asuint(value[channel]);}
    }
}

void resolve_pixel(uint3 gid) {
    let size=uint2(frame.display.yz);if (gid.x>=size.x || gid.y>=size.y) {return;}
    let p=int2(gid.xy);let i=gid.y*size.x+gid.x;let count=size.x*size.y;
    let full_i=gid.y*size.x+gid.x;
    let flags=uint(frame.projection.w);let final_sample=frame.temporal.x+1.>=frame.temporal.y;
    let controls=REG_OUTPUT_DEPTH_IDS|REG_OUTPUT_NORMALS|REG_OUTPUT_MOTION|REG_OUTPUT_FLOAT_DEPTH|REG_OUTPUT_FLOAT_NORMALS|REG_OUTPUT_FLOAT_MOTION;
    // Colour without post filters needs no surface guides. Output controls are
    // already published only on the final sample; acquire their inputs then.
    if(fused_controls && (colour_requires_controls() || (final_sample && (flags&controls)!=0u))) {
        raster_controls=sample_controls(p,raster_depth,raster_ids,raster_normals,raster_ambient,raster_motion,raster_samples);
        resolve_emitter_controls(raster_controls,gid.xy,size,frame,control_lights,control_material_words);
    }
    if ((flags&(REG_OUTPUT_GPU_COLOR|REG_OUTPUT_COLOR_PLANE|REG_OUTPUT_FLOAT_COLOR))!=0u) {
        float3 linear;float alpha;float4 associated;
        if (!fused_controls && frame.post.x>0.) {
            if (!final_sample) {return;}
            associated=post_color[full_i];
            if (frame.post.x==2.) {associated/=frame.temporal.y;}
            alpha=associated.a;
            linear=display_color(associated);
        } else {
        associated=sample_associated(p);
        if (frame.temporal.y>1.) {
            var total=associated;
            if (frame.temporal.x>0.) {total+=accumulation[full_i];}
            accumulation[full_i]=total;
            associated=total/(frame.temporal.x+1.);
        }
        associated.a=clamp(associated.a,0.,1.);
        alpha=associated.a;linear=display_color(associated);
        }
        if (!final_sample) {return;}
        store_color(associated,linear,alpha,gid.xy,i,count,flags);
    }
    if (!final_sample || (flags&controls)==0u) {return;}
    // Analytic camera emitters have a finite depth without a mesh object ID.
    let z=control_depth(p).x;let has_depth=z<1.;var id=0u;if (has_depth) {id=control_ids(p).x&REG_INDIRECT_ID_MASK;}
    let perspective=frame.params.x*frame.params.y/(frame.params.y-z*(frame.params.y-frame.params.x));
    let metric=select((frame.camera_program.z&2u)!=0u,z/(1.-z),select(frame.flags.x>0.5,lerp(frame.params.x,frame.params.y,z),perspective));
    var normal=float3(0.);var velocity=float2(0.);
    if (id!=0u && (flags&(REG_OUTPUT_NORMALS|REG_OUTPUT_FLOAT_NORMALS))!=0u) {
        normal=normalize((mul(float4(control_normals(p).xyz,0.),frame.view)).xyz);
    }
    if ((frame.camera_program.z&2u)==0u && id!=0u && (flags&(REG_OUTPUT_MOTION|REG_OUTPUT_FLOAT_MOTION))!=0u) {velocity=control_motion(p).xy;}
    if ((flags&REG_OUTPUT_FLOAT_DEPTH)!=0u) {pixels[REG_FLOAT_DEPTH_PLANE*count+i]=asuint(select(has_depth,metric,REG_EXR_BACKGROUND_DEPTH));}
    if ((flags&REG_OUTPUT_FLOAT_NORMALS)!=0u) {
        for(var channel=0u;channel<3u;channel++) {pixels[(REG_FLOAT_NORMAL_PLANE+channel)*count+i]=asuint(normal[channel]);}
    }
    if ((flags&REG_OUTPUT_FLOAT_MOTION)!=0u) {
        let pixel_motion=velocity*float2(size);
        for(var channel=0u;channel<2u;channel++) {pixels[(REG_FLOAT_MOTION_PLANE+channel)*count+i]=asuint(pixel_motion[channel]);}
    }
    if ((flags&REG_OUTPUT_DEPTH_IDS)!=0u) {
        let quantized=select(has_depth,uint(clamp(round(metric/frame.params.y*REG_UNORM16_MAX),1.,REG_UNORM16_MAX)),0u);
        pixels[count+i]=(min(id,REG_UNORM16_MAX_U32)<<16u)|quantized;
    }
    if ((flags&REG_OUTPUT_NORMALS)!=0u) {
        let encoded=select(id!=0u,normal*.5+.5,float3(0.));
        pixels[count*2u+i]=pack_unorm(float4(encoded,select(id!=0u,1.,0.)));
    }
    if ((flags&REG_OUTPUT_MOTION)!=0u) {
        let encoded=uint2(round(clamp(velocity*.5+.5,float2(0.),float2(1.))*REG_UNORM16_MAX));
        pixels[count*3u+i]=encoded.x|(encoded.y<<16u);
    }
}

// Resolve filtering and all shutter samples before any nonlinear highlight extraction.
[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void post_source(uint3 gid : SV_DispatchThreadID) {
    let size=dimensions(color);
    if (any(gid.xy>=size)) {return;}
    let p=int2(gid.xy);let i=gid.y*size.x+gid.x;
    var associated=sample_associated(p);
    if (frame.temporal.x>0.) {associated+=accumulation[i];}
    // The completed sum is what the denoiser, the reconstruction and every
    // compositor read: its coverage is finalised here, once, on the mean.
    if (frame.temporal.x+1.>=frame.temporal.y) {associated.a=clamp(associated.a,0.,frame.temporal.y);}
    if (!all(isfinite(associated))) {InterlockedMax(output_errors[0],REG_RADIANCE_NONFINITE);}
    accumulation[i]=associated;
}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_color(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_fused(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_fused_single(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}
