// One outstanding request per live ray. The caller retains its ray interval,
// triangle and material state until it consumes the reply.
struct CrossingKey { float t; uint index; };
struct CrossingReply {
    uint4 point;       // local.xyz, distance
    uint4 geometric;   // normal.xyz, object
    uint4 shading;     // smooth normal.xyz, descriptor ordinal or ~0u
    CrossingKey key() { return CrossingKey(asfloat(point.w),shading.w); }
    bool found() { return shading.w!=~0u; }
};
CrossingReply crossing_miss() {
    CrossingReply r={}; r.shading.w=~0u; return r;
}
CrossingReply crossing_reply(uint index,uint object,float t,float3 local,float3 normal,float3 smooth_normal) {
    CrossingReply r;
    r.point=asuint(float4(local,t));
    r.geometric=uint4(asuint(normal),object);
    r.shading=uint4(asuint(smooth_normal),index);
    return r;
}
bool crossing_before(CrossingKey a,CrossingKey b) {
    return a.t<b.t || (a.t==b.t && a.index<b.index);
}
// Each source owns its eligibility filters, progress rule and diagnostics.
// Each outstanding ray owns one independent cursor per descriptor.
interface ICrossingSource {
    uint count();
    bool eligible(uint index);
    float minimum();
    CrossingReply first(uint index,float start);
    bool advance(uint index,uint consumed,float t,out float start);
};
// Material transfer is idle until traversal finishes. Plane zero holds
// the miss contribution. Each remaining float4 holds two stream cursors.
// A single worker owns both halves for the lifetime of the query.
struct TransferCursors {
    RWStructuredBuffer<float4> planes;
    uint capacity;
    uint slot;
    uint at(uint i) { return (1u+i/2u)*capacity+slot; }
    uint2 load_cursor(uint i) {
        let state=asuint(planes[at(i)]);
        return (i&1u)==0u ? state.xy : state.zw;
    }
    void save_cursor(uint i,uint2 state) {
        if((i&1u)==0u) planes[at(i)].xy=asfloat(state);
        else planes[at(i)].zw=asfloat(state);
    }
};

// Descriptor-major planes keep adjacent slots together. Only the stream
// whose reply was consumed advances. In particular, an equal-distance
// root from another descriptor remains available on the next dispatch.
CrossingReply next_crossing<S:ICrossingSource>(S source,CrossingKey previous,
    TransferCursors cursors) {
    var best=crossing_miss();
    for(uint i=0u;i<source.count();i++) {
        if(!source.eligible(i)) continue;
        uint2 state=uint2(asuint(source.minimum()),0u);
        if(previous.index!=~0u) state=cursors.load_cursor(i);
        if(state.y==~0u) continue;
        // Retain the exact consumed distance for attenuation. Reconstruct
        // the next lower bound only for streams that already returned a hit.
        if(i==previous.index) state=uint2(asuint(previous.t),state.y+1u);
        float start=source.minimum();
        if(state.y!=0u && !source.advance(i,state.y-1u,asfloat(state.x),start)) {
            cursors.save_cursor(i,uint2(0u,~0u));
            continue;
        }
        let candidate=source.first(i,start);
        if(!candidate.found()) state.y=~0u;
        else if(!best.found() || crossing_before(candidate.key(),best.key())) best=candidate;
        cursors.save_cursor(i,state);
    }
    return best;
}
