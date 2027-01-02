// Shared Group 4 bindings and layout helpers for secondary-hit wavefront
// material evaluation (GI and reflections).
//
// hit_eval_config (uint4):
//   x = bin_id (1..bin_count-1 for hit_program_eval, 0 for trace/shade/resolve)
//   y = max_hits (capacity of hit_eval_requests and transfer SoA stride)
//   z = bin_count (1 + authored material tags: bin 0 = built-in, 1..=B = authored)
//   w = pixel_slots (count of per-tile/chunk pixel_head entries)
//
// hit_eval_bins (uint[]):
//   [0]                                         = total_hits (clamped to max_hits)
//   [1]                                         = continue_count (reflections null-connection)
//   [2 .. 2 + B)                                = bin_count[b]
//   [2 + B .. 2 + 2*B)                          = bin_offset[b]
//   [2 + 2*B .. 2 + 3*B)                        = bin_cursor[b]
//   [2 + 3*B .. 2 + 3*B + max_hits)             = sorted_hit_id[pos]
//   [2 + 3*B + max_hits .. + pixel_slots)       = pixel_head[local_pixel]
//   [2 + 3*B + max_hits + pixel_slots .. + max) = continue_ids[c]

#ifdef VORK_METAL
[[vk::binding(0,4)]] ConstantBuffer<uint4> hit_eval_config : register(VORK_WF_CONFIG_REGISTER);
[[vk::binding(1,4)]] RWStructuredBuffer<float4> hit_eval_requests : register(VORK_WF_REQUESTS_REGISTER);
[[vk::binding(2,4)]] RWStructuredBuffer<uint> hit_eval_bins : register(VORK_WF_BINS_REGISTER);
[[vk::binding(3,4)]] RWStructuredBuffer<float4> hit_eval_transfer : register(VORK_WF_TRANSFER_REGISTER);
[[vk::binding(4,4)]] RWStructuredBuffer<float4> hit_eval_pending : register(VORK_WF_PENDING_REGISTER);
#else
[[vk::binding(0,4)]] ConstantBuffer<uint4> hit_eval_config;
[[vk::binding(1,4)]] RWStructuredBuffer<float4> hit_eval_requests;
[[vk::binding(2,4)]] RWStructuredBuffer<uint> hit_eval_bins;
[[vk::binding(3,4)]] RWStructuredBuffer<float4> hit_eval_transfer;
[[vk::binding(4,4)]] RWStructuredBuffer<float4> hit_eval_pending;
#endif

import implicit_scene;

// Keep the four common words at their original offsets for scatter and
// resolve. Only field scenes have the three extra planes after the tile.
static const uint HIT_REQ_FLAG_FIELD = 1u << 25u;
FieldHit hit_wf_field(uint slot,uint flags) {
    FieldHit root={};
#ifndef VORK_NO_IMPLICIT
    if((flags & HIT_REQ_FLAG_FIELD)!=0u) {
        let at=4u*hit_eval_config.y+slot;
        let local_t=hit_eval_requests[at];
        root=FieldHit(true,local_t.w,local_t.xyz,hit_eval_requests[at+hit_eval_config.y].xyz,
            hit_eval_requests[at+2u*hit_eval_config.y].xyz);
    }
#endif
    return root;
}

static const uint HIT_REQ_FLAG_LOBE_PICK = 1u << 24u;
static const uint HIT_REQ_TAG_MASK = 0x00ffffffu;

static const uint HIT_TRANSFER_DISCARDED = 1u;
static const uint HIT_TRANSFER_IS_HAIR = 2u;
static const uint HIT_TRANSFER_HAS_EMISSION = 4u;
static const uint HIT_TRANSFER_CLOSURE_BASE = 2u;

static const uint GI_PEND_WORDS = 3u;
static const uint GI_PEND_FLAG_CONNECTION = 1u;
static const uint GI_PEND_FLAG_LIGHT_PILOT = 2u;
static const uint GI_PEND_FLAG_PILOT = 4u;
static const uint GI_PEND_FLAG_HAS_HIT = 8u;
static const uint GI_PEND_FLAG_DEFERRED = 16u;

static const uint REFL_PEND_WORDS = 7u;
static const uint REFL_PEND_FLAG_CONNECTION = 1u;
static const uint REFL_PEND_FLAG_WORLD_SPECULAR = 2u;
static const uint REFL_PEND_FLAG_TARGET = 4u;

uint hit_wf_bin_count_at(uint b) { return 3u + b; }
uint hit_wf_bin_offset_at(uint b) { return 3u + hit_eval_config.z + b; }
uint hit_wf_sorted_at(uint pos) { return 3u + 3u * hit_eval_config.z + pos; }
uint hit_wf_pixel_head_at(uint local_pixel) { return 3u + 3u * hit_eval_config.z + hit_eval_config.y + local_pixel; }
uint hit_wf_continue_at(uint index) { return 3u + 3u * hit_eval_config.z + hit_eval_config.y + hit_eval_config.w + index; }

static const uint HIT_REQ_FLAG_MISS = 1u << 26u;

void hit_wf_store(uint slot,
    uint instance,
    uint primitive,
    uint object,
    uint tag,
    bool use_lobe_pick,
    float2 barycentrics,
    float2 footprint,
    float3 direction,
    float lobe_u,
    float3 hit_world,
    uint orig_hit_id_override,
    bool use_override,
    FieldHit root
) {
    uint dummy;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(tag)], 1u, dummy);
    var tag_word = (tag & HIT_REQ_TAG_MASK) | (use_lobe_pick ? HIT_REQ_FLAG_LOBE_PICK : 0u);
#ifndef VORK_NO_IMPLICIT
    if(root.found) {
        tag_word |= HIT_REQ_FLAG_FIELD;
        let at=4u*hit_eval_config.y+slot;
        hit_eval_requests[at]=float4(root.local,root.t);
        hit_eval_requests[at+hit_eval_config.y]=float4(root.normal,0.);
        hit_eval_requests[at+2u*hit_eval_config.y]=float4(root.shading_normal,0.);
    }
#endif
    hit_eval_requests[slot * 4u + 0u] = asfloat(uint4(instance, primitive, object, tag_word));
    hit_eval_requests[slot * 4u + 1u] = float4(barycentrics, footprint);
    hit_eval_requests[slot * 4u + 2u] = float4(direction, lobe_u);
    let orig = use_override ? orig_hit_id_override : slot;
    hit_eval_requests[slot * 4u + 3u] = float4(hit_world, asfloat(orig));
}

// Append one secondary hit request (bin 0 = built-in, 1..=B = authored).
// Returns the allocated request slot, or 0xffffffffu if capacity is reached.
uint hit_wf_enqueue(
    uint instance,
    uint primitive,
    uint object,
    uint tag,
    bool use_lobe_pick,
    float2 barycentrics,
    float2 footprint,
    float3 direction,
    float lobe_u,
    float3 hit_world,
    uint orig_hit_id_override,
    bool use_override,
    FieldHit root
) {
    uint slot;
    InterlockedAdd(hit_eval_bins[0u], 1u, slot);
    if (slot >= hit_eval_config.y) { return 0xffffffffu; }
    hit_wf_store(slot,instance,primitive,object,tag,use_lobe_pick,barycentrics,footprint,
        direction,lobe_u,hit_world,orig_hit_id_override,use_override,root);
    return slot;
}

#ifndef VORK_NO_IMPLICIT
// The worker copies each compact ID to the reply list before shading
// appends the next generation. Sorted positions still index live closures.
uint shadow_at(uint plane,uint pos) { return plane*hit_eval_config.y+pos; }
uint shadow_parent(uint lane,uint plane) {
    if(lane>=hit_eval_bins[hit_wf_bin_offset_at(hit_eval_config.z-1u)]) return ~0u;
    return asuint(hit_eval_requests[shadow_at(plane,lane)].x);
}
#ifdef VORK_HIT_PREPARED
static uint shadow_pos=0u;
static bool shadow_waiting=false;
static bool shadow_reply=false;
static bool shadow_back=false;
// Secondary World visibility is binary. Remember the completed prefix of
// the two 64-tap glossy integrals, two eight-corner probes, three environment
// directions and the optional GI emitter endpoint. One rotation per hit.
static uint visibility_index=0u;
static uint visibility_count=0u;
static bool visibility_reply=false;
static bool visibility_world=false;
static uint4 visibility_bits[2];
void remember_visibility(bool blocked) {
    let i=visibility_count++;
    if(blocked) visibility_bits[i/128u][(i/32u)%4u]|=1u<<(i%32u);
}
bool saved_visibility(uint i) {
    return (visibility_bits[i/128u][(i/32u)%4u]&(1u<<(i%32u)))!=0u;
}
uint begin_shadow_parent(uint lane) {
    shadow_reply=hit_eval_config.x==~0u;
    shadow_waiting=false;
    shadow_pos=shadow_reply ? shadow_parent(lane,8u) : lane;
    shadow_back=false;
    visibility_bits[0]=uint4(0u);
    visibility_bits[1]=uint4(0u);
    if(shadow_reply && shadow_pos!=~0u) {
        let mode=asuint(hit_eval_requests[shadow_at(11u,shadow_pos)].w);
        shadow_back=mode==1u;
        visibility_reply=mode>=2u;
        visibility_world=mode==3u;
        shadow_reply=!visibility_reply;
        visibility_bits[0]=asuint(hit_eval_requests[shadow_at(14u,shadow_pos)]);
        visibility_bits[1]=asuint(hit_eval_requests[shadow_at(15u,shadow_pos)]);
        visibility_count=asuint(hit_eval_requests[shadow_at(9u,shadow_pos)].w);
    }
    return shadow_pos;
}
void enqueue_shadow_parent() {
    hit_eval_requests[shadow_at(14u,shadow_pos)]=asfloat(visibility_bits[0]);
    hit_eval_requests[shadow_at(15u,shadow_pos)]=asfloat(visibility_bits[1]);
    hit_eval_requests[shadow_at(9u,shadow_pos)].w=asfloat(visibility_count);
    uint lane;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(hit_eval_config.z-1u)],1u,lane);
    hit_eval_requests[shadow_at(7u,lane)]=asfloat(uint4(shadow_pos,0u,0u,0u));
}
void save_shadow_lighting(uint source,uint tap,float3 direct,float3 scattering) {
    hit_eval_requests[shadow_at(12u,shadow_pos)]=float4(direct,asfloat(source));
    hit_eval_requests[shadow_at(13u,shadow_pos)]=float4(scattering,asfloat(tap));
}
void suspend_shadow_parent(uint source,uint tap,float3 direct,float3 scattering,bool back) {
    save_shadow_lighting(source,tap,direct,scattering);
    hit_eval_requests[shadow_at(11u,shadow_pos)].w=asfloat(uint(back));
    enqueue_shadow_parent();
}
#endif
#endif
