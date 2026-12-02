// Shared path resources and transport used by the fixed stages.
import vork_constants;
import frame;
import catcher;
#ifdef VORK_CAMERA_ENVIRONMENT
import camera_environment;
#endif
import light_tree;
import closure;
import material_layout;
import variant;
import shadows;
import material;
import openpbr_inputs;
import bsdf;
import emitter;
import emitter_mesh;
import emitter_implicit;
import openpbr_core;
import vork_ray_alpha;
import vork_shadow_coverage;
import surface;
import hair_lighting;
import hit;
import stream;
#ifndef VORK_NO_GAUSSIANS
import gaussian_geometry;
static uint gaussian_sample_identity;
// Fixed launch identity excludes only the originating point. No candidate
// updates it; kernels without Gaussians retain their original signatures.
#define VORK_GAUSSIAN_SOURCE_PARAMETER ,uint2 launch_point
#define VORK_GAUSSIAN_SOURCE_ARGUMENT(point) ,point
#else
#define VORK_GAUSSIAN_SOURCE_PARAMETER
#define VORK_GAUSSIAN_SOURCE_ARGUMENT(point)
#endif
import ray_coverage;
import forward;
import subsurface_transport;
import path_boundary;
import sample_clamp;
// Invocation-local: all main/catcher transport belongs to this camera sample.
static bool path_sample_nonfinite=false;
import dielectric_scene;
import implicit_scene;
import path_subsurface;
import environment_proposal;
import path_sampler;
#include "path_work_arguments.slang"

// boundaries.xy are descriptor offsets; .z is the first logical sample plane; .w is the
// ray-table offset of the per-solid object-space occupancy bounds.
// propagation.x is the table offset. sampling.z bit 31 proves the camera is outside solids.
struct PathSettings { uint4 bounces; uint4 limits; float4 clamp; uint4 sampling; float4 adaptive; uint4 boundaries; uint4 environment; uint4 implicit; uint4 matte; uint4 propagation; uint4 pool; uint4 tile;
#if defined(VORK_METAL) && defined(VORK_QUEUED_PATH)
    uint4 metal_dispatch;
#endif
    uint4 queue_layout;
#ifdef VORK_STAGED_PROPAGATION
    uint4 authored_flight;
#else
    property uint4 authored_flight {get {return uint4(0u);}}
#endif
};
import path_moment;
[[vk::binding(11,0)]] RaytracingAccelerationStructure path_scene : register(t6);
[[vk::binding(12,0)]] StructuredBuffer<uint> path_words : register(t7);
[[vk::binding(13,0)]] ConstantBuffer<PathSettings> path_settings : register(b8);
[[vk::binding(14,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> path_output : register(u4);
// Raster geometry buffers ray hits read in place (rt::hit_record, rt::hits_layout).
#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
#define path_hit_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> path_hit_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> path_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif

typedef RayGeometry PathGeometry;
#ifdef VORK_PROGRAM_TRACE
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<PathGeometry>(PathGeometry(path_words,path_hit_buffers),path_scene,origin,direction,minimum,maximum,mask,object);
}
#endif

uint2 path_image_size() {uint width,height;path_output.GetDimensions(width,height);return uint2(width,height);}
[[vk::binding(15,0)]] StructuredBuffer<LightTreeNode> path_light_nodes : register(t9);
[[vk::binding(16,0)]] Texture2DArray<uint4> path_environment_source : register(t5);
[[vk::binding(17,0)]] StructuredBuffer<float2> path_environment_distribution : register(t10);
[[vk::binding(18,0)]] StructuredBuffer<float> path_emitter_weights : register(t11);
[[vk::binding(19,0)]] RWStructuredBuffer<float4> path_aovs : register(u12);
[[vk::binding(20,0)]] RWStructuredBuffer<float4> path_guides : register(u13);
[[vk::binding(21,0)]] [[vk::image_format("rg32f")]] RWTexture2D<float2> field_depth : register(u6);
[[vk::binding(22,0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> field_normals : register(u7);
[[vk::binding(23,0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> field_ids : register(u8);
#ifndef VORK_CATCHER_REGISTER
#define VORK_CATCHER_REGISTER u14
#define VORK_CATCHER_PIXELS_REGISTER u15
#endif
[[vk::binding(24,0)]] RWStructuredBuffer<float4> path_catcher : register(VORK_CATCHER_REGISTER);
[[vk::binding(25,0)]] RWStructuredBuffer<uint> path_pixels : register(VORK_CATCHER_PIXELS_REGISTER);
#ifndef VORK_PATH_ENVIRONMENT_REGISTER
#define VORK_PATH_ENVIRONMENT_REGISTER t16
#endif
// The one evaluated value of a camera environment proven constant.
[[vk::binding(26,0)]] StructuredBuffer<float4> path_environment_constant : register(VORK_PATH_ENVIRONMENT_REGISTER);
static uint2 path_camera_pixel=uint2(0u);
#ifdef VORK_STAGED_CAMERA
static float3 escaped_environment=float3(0.);
#endif
uint output_address(uint sample, uint pixel, uint channel) {
    uint2 size = path_image_size();
    uint start = path_settings.pool.z;
    uint stride = 4u*(1u+path_settings.environment.z) + (asuint(path_settings.adaptive.w)&1u);
    return start + (sample * size.x * size.y + pixel)*stride + 4u*channel;
}
static uint path_environment_plane = 0u;
// The staged layout binds moments even for fixed sampling.
#ifdef VORK_METAL
[[vk::binding(28,0)]] RWStructuredBuffer<PathMoment> path_moments : register(u18);
#else
[[vk::binding(28,0)]] RWStructuredBuffer<PathMoment> path_moments;
#endif

#define VORK_PATH_SAMPLING_CONTEXT
#include "staged_spectrum.slang"

// Bound Slang's optimization graph; SPIR-V handoff restores driver inlining freedom.
#if defined(VORK_PATH_SLANG_OUTLINE)
#define VORK_PATH_HELPER [noinline]
#else
#define VORK_PATH_HELPER
#endif

#define VORK_PATH_CONTEXT
#if defined(VORK_PATH_MEDIA) || defined(VORK_PROPAGATION)
static bool transport_stalled=false;
#endif
#include "path_propagation.slang"
#include "staged_hit.slang"
#include "staged_medium.slang"
#include "staged_light.slang"
#include "staged_camera.slang"
#include "staged_film.slang"
#include "staged_environment.slang"
