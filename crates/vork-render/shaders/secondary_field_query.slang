// Secondary field worker. Only the march dispatch imports this module.
import field_crossings;
import implicit_scene;
import field_queue;
import hit_geometry;
import frame;
import secondary_field_candidates;
import loop_bound;
import vork_constants;

struct SecondaryFieldQuery<G:IHitGeometry,let visibility:bool=false> : ICrossingSource {
    G geometry;
    uint2 fields;
    FieldRequest ray;
    bool gi_occluders;
    __init(G geometry,uint2 fields,FieldRequest ray,bool gi_occluders) {
        this.geometry=geometry;this.fields=fields;this.ray=ray;this.gi_occluders=gi_occluders;
    }

    uint count() { return fields.y; }
    float minimum() { return ray.lower; }
    uint object_at(uint i) { return geometry.word(fields.x+3u*i+1u); }
    uint descriptor_at(uint i) { return geometry.word(fields.x+3u*i+2u); }
    bool eligible(uint i) {
        if(visibility) {
            let object=object_at(i);
            return (objects[object].metadata.y&ray.mask)!=0u && !collapsed_endpoint(objects[object].model)
                && (!gi_occluders || field_gi_occluder(geometry,descriptor_at(i)));
        }
        return field_eligible(geometry,fields,i,ray,gi_occluders);
    }
    CrossingReply first(uint i,float start) {
        let object=object_at(i);
        let root=field_intersection<G>(geometry,descriptor_at(i),object,ray.origin,ray.direction,start,ray.upper);
        if(!root.found) return crossing_miss();
        return crossing_reply(i,object,root.t,root.local,root.normal,root.shading_normal);
    }
    bool advance(uint i,uint consumed,float t,out float start) {
        start=t+REG_FP32_GAMMA7*max(1.,abs(t));
        if(loop_exhausted(consumed,field_root_limit(geometry,descriptor_at(i)),visibility ? REG_LOOP_SITE_DIFFUSE_FIELD : REG_LOOP_SITE_MERGE_FIELD)) return false;
        return start<ray.upper;
    }
};

import dielectric_scene;
import surface;
import variant;

DielectricHit resolve_field_hit<P:IProgram,G:IHitGeometry>(G geometry,uint2 fields,FieldRequest ray,
    bool gi_occluders,DielectricHit triangle,RWStructuredBuffer<float4> planes,uint capacity,uint slot) {
    let source=SecondaryFieldQuery<G>(geometry,fields,ray,gi_occluders);
    TransferCursors cursors={planes,capacity,slot};
    var previous=crossing_miss().key();
    // A sampled emitter passes a single row, possibly in the middle of
    // the table. Only the full table has an aggregate limit before it.
    let limit=fields.y==1u ? field_root_limit(geometry,source.descriptor_at(0u))
        : field_visit_limit(geometry,fields);
    for(uint trips=0u;;trips++) {
        let reply=next_crossing(source,previous,cursors);
        if(!reply.found()) break;
        if(loop_exhausted(trips,limit,REG_LOOP_SITE_MERGE_FIELD)) break;
        previous=reply.key();
        if(!field_candidate_wins(reply,ray,triangle.object,triangle.t)) continue;
        let object=reply.geometric.w;
        let root=unpack_field_hit(reply);
        let surface=field_surface<Unspecialized,P>(object,root,ray.direction,float2(0.),Lobe(0u,0.));
        if(surface.s.discarded || !(surface.s.closure.geometry_opacity>0.)) continue;
        DielectricHit hit={};
        hit.field=true;hit.field_hit=root;hit.t=root.t;
        hit.instance=geometry.word(fields.x+previous.index*3u);
        hit.object=object;hit.world_to_object=(float3x4)object_normal(object);
        return hit;
    }
    return triangle;
}
