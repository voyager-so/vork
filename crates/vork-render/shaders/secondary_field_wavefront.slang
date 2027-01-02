import hit_eval_wavefront;
import secondary_field_candidates;
import secondary_field_query;
import field_queue;
import dielectric_scene;
import loop_bound;
import vork_constants;
import hit_geometry;
import surface;

// A request reserves its final list node before the worker runs. The last
// bin counts overlaps. Its IDs alias sorted IDs until scatter, and the
// unoccupied closure planes hold the interval and the miss contribution.
bool secondary_field_overlap<G:IHitGeometry>(G g,uint2 fields,RayDesc desc,DielectricHit triangle,uint mask,bool gi) {
#ifndef VORK_NO_IMPLICIT
    let ray=FieldRequest(desc.Origin,desc.TMin,desc.Direction,
        triangle.t<0. ? desc.TMax : triangle.t,mask,~0u);
    return overlaps_secondary_field(g,fields,gi,ray);
#else
    return false;
#endif
}
uint queue_secondary_field(RayDesc desc,DielectricHit triangle,float2 footprint,float4 miss,uint original) {
    uint slot;
    InterlockedAdd(hit_eval_bins[0],1u,slot);
    if(slot>=hit_eval_config.y) { loop_report(REG_LOOP_SITE_MERGE_FIELD); return ~0u; }
    uint pos;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(hit_eval_config.z-1u)],1u,pos);
    hit_eval_bins[hit_wf_sorted_at(pos)]=slot;
    hit_eval_requests[4u*slot]=asfloat(uint4(triangle.instance,triangle.primitive,triangle.object,original==~0u ? slot : original));
    hit_eval_requests[4u*slot+1u]=float4(triangle.barycentrics,footprint);
    hit_eval_requests[4u*slot+2u]=float4(desc.Direction,triangle.t);
    hit_eval_requests[4u*slot+3u]=float4(desc.Origin,desc.TMax);
    hit_eval_transfer[slot]=miss;
    return slot;
}

uint secondary_field_slot(uint lane) {
    let bin=hit_eval_config.z-1u;
    // Prefix leaves immutable offsets. Clear only the transient count.
    if(lane==0u) hit_eval_bins[hit_wf_bin_count_at(bin)]=0u;
    if(lane>=hit_eval_bins[0]-hit_eval_bins[hit_wf_bin_offset_at(bin)]) return ~0u;
    let slot=hit_eval_bins[hit_wf_sorted_at(lane)];
    return slot;
}

DielectricHit secondary_field_result<C:IProgram,G:IHitGeometry>(G g,uint2 fields,uint slot,uint mask,bool gi,
    out uint original,out float2 footprint,out float3 direction,out float3 point) {
    let ids=asuint(hit_eval_requests[4u*slot]);
    let bary=hit_eval_requests[4u*slot+1u];
    let ray=hit_eval_requests[4u*slot+2u];
    let origin=hit_eval_requests[4u*slot+3u];
    DielectricHit triangle={};
    triangle.instance=ids.x;triangle.primitive=ids.y;triangle.object=ids.z;
    triangle.t=ray.w;triangle.barycentrics=bary.xy;
    let query=FieldRequest(origin.xyz,0.,ray.xyz,triangle.t<0. ? origin.w : triangle.t,mask,~0u);
    let closest=resolve_field_hit<C,G>(g,fields,query,gi,triangle,hit_eval_transfer,hit_eval_config.y,slot);
    original=ids.w;
    footprint=bary.zw;
    direction=ray.xyz;
    point=origin.xyz+ray.xyz*closest.t;
    return closest;
}

void secondary_field_skip(uint slot) {
    hit_eval_requests[4u*slot]=asfloat(uint4(0u,0u,0u,HIT_REQ_FLAG_MISS));
    uint unused;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(0u)],1u,unused);
}

#ifndef VORK_NO_IMPLICIT
import shadow_coverage;
import variant;
import frame;
import field_crossings;
import implicit_scene;
import vork_ray_alpha;
import material;
import hit;
bool ordered_field_occlusion<C:IProgram,G:IHitGeometry>(G g,StructuredBuffer<uint> words,RayDesc ray,uint mask,float2 pixel,uint pos) {
    let fields=ray_fields(words);
    let segment=FieldRequest(ray.Origin,ray.TMin,ray.Direction,ray.TMax,mask,~0u);
    let source=SecondaryFieldQuery<G,true>(g,fields,segment,mask==REG_RAY_DIFFUSE);
    TransferCursors cursors={hit_eval_requests,hit_eval_config.y,shadow_at(15u,pos)};
    var previous=crossing_miss().key();
    let limit=field_visit_limit(g,fields);
    for(uint trips=0u;;trips++) {
        let reply=next_crossing(source,previous,cursors);
        if(!reply.found()) return false;
        if(loop_exhausted(trips,limit,REG_LOOP_SITE_DIFFUSE_FIELD)) return true;
        previous=reply.key();
        let h=field_surface<Unspecialized,C>(reply.geometric.w,unpack_field_hit(reply),ray.Direction,pixel,Lobe(0u,0.));
        if(!h.s.discarded && h.s.closure.geometry_opacity>=1. && material_covers_side<Unspecialized>(h.v,h.entering)) return true;
    }
    return false;
}
void secondary_shadow_worker<V:IVariant,C:IProgram,S:IProgram,G:IHitGeometry>(G g,StructuredBuffer<uint> words,uint lane) {
    let pos=shadow_parent(lane,7u);
    if(pos==~0u) return;
    let a=hit_eval_requests[shadow_at(9u,pos)];
    let b=hit_eval_requests[shadow_at(10u,pos)];
    let info=asuint(hit_eval_requests[shadow_at(11u,pos)]);
    RayDesc ray;
    ray.Origin=a.xyz;ray.TMin=0.;ray.Direction=b.xyz;ray.TMax=b.w;
    hit_eval_requests[shadow_at(8u,lane)]=asfloat(uint4(pos,0u,0u,0u));
    if(info.w>=2u) {
        let blocked=ordered_field_occlusion<C,G>(g,words,ray,info.x,asfloat(info.yz),pos);
        hit_eval_requests[shadow_at(9u,pos)]=float4(float(blocked),0.,0.,a.w);
        return;
    }
    // TransferCursors skips its first plane. The private cursors start at 16.
    let visibility=ordered_field_shadow<S,G,V>(g,words,ray,info.x,info.y!=0u,info.z,
        hit_eval_requests,hit_eval_config.y,shadow_at(15u,pos));
    hit_eval_requests[shadow_at(9u,pos)]=float4(visibility.diffuse,a.w);
    hit_eval_requests[shadow_at(10u,pos)]=float4(visibility.glossy,0.);
}
#endif
