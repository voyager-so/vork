import vork_prelude;
import frame;
import hit;
import hit_geometry;
import variant;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import material;
import vork_constants;
import vork_material_table;
import vork_shadow_coverage;
import vork_ray_alpha;
[[vk::binding(12,0)]] StructuredBuffer<uint> path_words : register(t7);
#ifdef VORK_PROGRAM_TRACE
[[vk::binding(11,0)]] RaytracingAccelerationStructure path_scene : register(t6);
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<RayGeometry>(RayGeometry(path_words,staged_hit_buffers),path_scene,origin,direction,minimum,maximum,mask,object);
}
#endif
#ifdef VORK_NATIVE_POINT_CLOSEST
import gaussian_geometry;
#endif
// The Metal candidate wrapper supplies the instance and ray in this order.
[[vk::binding(29,0)]] RWStructuredBuffer<uint> coverage_io : register(u29);
#ifdef VORK_NATIVE_POINT_CLOSEST
bool point_covers(RayGeometry g,RayIntersection hit,float3x4 inverse,float3 direction,float3 position) {
    let r=objects[hit.instance_custom_data].material_index;
    let tri=gaussian_triangle<RayGeometry>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse,position);
    var point=triangle_point(tri,hit.primitive_index,float2(0.),direction,float2(0.),ClosestCoverage.gradient_material(hit.instance_custom_data));
    point.k.is_camera_ray=coverage_io[38]!=0u;
    point.k.material_filter=float3(0.);
    if(!material_covers_side<Unspecialized>(point.v,point.entering)) return false;
    let alpha=material_records[r].tag.x==0u ? table_hit_opacity(point.v,point.k) :
        ClosestCoverage.coverage_opacity(point.v,point.entering,point.k);
    return candidate_scalar_opacity(r,alpha)>0.;
}
#endif
[shader("compute")][numthreads(1,1,1)]
void path_coverage() {
    let hit=RayIntersection(coverage_io[0],coverage_io[1],coverage_io[2],float2(asfloat(coverage_io[3]),asfloat(coverage_io[4])));
    let direction=float3(asfloat(coverage_io[5]),asfloat(coverage_io[6]),asfloat(coverage_io[7]));
    let pixel=float2(asfloat(coverage_io[8]),asfloat(coverage_io[9]));
    float3x4 inverse;
    [unroll] for(uint row=0;row<3;++row)
        [unroll] for(uint col=0;col<4;++col) inverse[row][col]=asfloat(coverage_io[10+4*row+col]);
    vork_path_wavelength=asfloat(coverage_io[22]);
    let g=RayGeometry(path_words,staged_hit_buffers);
#ifdef VORK_CLOSEST_VISIBILITY
    // Triangle sidedness and solid exits are encoded by the TLAS cull flags.
    let object=hit.instance_custom_data;
    let flags=coverage_io[37];
    if(((flags&1u)!=0u && (objects[object].metadata.y&REG_OBJECT_CATCHER)==0u)
        || (hit.barycentrics.x>=0. && (flags&2u)!=0u &&
            (material_records[material_record(object)].tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u)) {
        coverage_io[0]=0u;
        coverage_io[1]=0u;
        return;
    }
#endif
#ifdef VORK_NATIVE_POINT_CLOSEST
    if(hit.barycentrics.x==-1.) {
        let origin=float3(asfloat(coverage_io[23]),asfloat(coverage_io[24]),asfloat(coverage_io[25]));
        let localOrigin=float3(asfloat(coverage_io[26]),asfloat(coverage_io[27]),asfloat(coverage_io[28]));
        let localDirection=float3(asfloat(coverage_io[29]),asfloat(coverage_io[30]),asfloat(coverage_io[31]));
        float pending=-1.,t;
        bool accepted=next_point_hit(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,
            localOrigin,localDirection,asfloat(coverage_io[32]),asfloat(coverage_io[33]),origin,direction,
            coverage_io[34],uint2(coverage_io[35],coverage_io[36]),pending,t);
        if(accepted) {
            accepted=point_covers(g,hit,inverse,direction,origin+t*direction);
            if(!accepted && pending>=0. && pending<=asfloat(coverage_io[33])) {
                t=pending;
                accepted=point_covers(g,hit,inverse,direction,origin+t*direction);
            }
        }
        coverage_io[0]=uint(accepted);
        coverage_io[1]=asuint(accepted ? t : 0.);
        return;
    }
#endif
    if (path_words[hit.instance_index*REG_RAY_SLOT_WORDS]==REG_RAY_NO_ALPHA) {
        coverage_io[0]=1u;
        return;
    }
    let r=objects[hit.instance_custom_data].material_index;
    if (material_blocks_connection(r)) {
        coverage_io[0]=1u;
        return;
    }
#ifdef VORK_NATIVE_CURVES
    if(hit.barycentrics.x==-2.) {
        let position=float3(asfloat(coverage_io[23]),asfloat(coverage_io[24]),asfloat(coverage_io[25]));
        float2 weights;
        let plane=curve_surface_plane<RayGeometry>(g,hit.instance_index,hit.instance_custom_data,hit.primitive_index,
            hit.barycentrics.y,mul(inverse,float4(position,1.)),direction,inverse,weights);
        var point=triangle_point(plane,hit.primitive_index,weights,direction,float2(0.),ClosestCoverage.gradient_material(hit.instance_custom_data));
        point.k.is_camera_ray=coverage_io[38]!=0u;
        if(!material_covers_side<Unspecialized>(point.v,point.entering)) { coverage_io[0]=0u; return; }
        point.k.material_filter=float3(0.);
        let alpha=material_records[r].tag.x==0u ? table_hit_opacity(point.v,point.k) :
            ClosestCoverage.coverage_opacity(point.v,point.entering,point.k);
        coverage_io[0]=uint(candidate_scalar_opacity(r,alpha)>0.);
        return;
    }
#endif
    let record=material_records[r];
#ifdef VORK_ATTRIBUTE_COVERAGE
    if (material_coverage(record).partial() && ((ClosestCoverage.coverage && record.tag.x!=0u) || material_alpha_attribute(r))) {
#else
    if (ClosestCoverage.coverage && record.tag.x!=0u && material_coverage(record).partial()) {
#endif
        let texture_scale=material_texture_scale;
        material_texture_scale=0.;
        let tri=hit_triangle<RayGeometry>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse);
        var point=triangle_point<false>(tri,hit.primitive_index,hit.barycentrics,direction,pixel,ClosestCoverage.gradient_material(hit.instance_custom_data));
        point.k.is_camera_ray=coverage_io[38]!=0u;
        float alpha;
        if (record.tag.x==0u) {
            alpha=table_hit_opacity(point.v,point.k);
        } else {
            alpha=ClosestCoverage.coverage_opacity(point.v,point.entering,point.k);
        }
        material_texture_scale=texture_scale;
        coverage_io[0]=uint(candidate_scalar_opacity(r,alpha)>0.);
        return;
    }
    coverage_io[0]=uint(ray_candidate_opacity<RayGeometry>(g,path_words,hit,r)>0.);
}
