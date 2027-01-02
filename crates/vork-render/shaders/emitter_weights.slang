// Derived current-pose area/emission guides, using the existing hit geometry.
import frame;
import vork_constants;
import hit_geometry;
import emitter_mesh_proposal;
[[vk::binding(11,0)]] StructuredBuffer<uint> source_words : register(t6);
[[vk::binding(12,0)]] RWStructuredBuffer<float> source_weights : register(u7);
import material_layout;
[[vk::binding(14,0)]] StructuredBuffer<MaterialRecord> source_materials : register(t9);
[[vk::binding(16,0)]] StructuredBuffer<uint> source_taps : register(t11);
struct AreaStep {uint4 value;uint4 emission;uint4 tree;uint4 support;}; // support base, first node, count, dispatch width
[[vk::binding(13,0)]] ConstantBuffer<AreaStep> area_step : register(b8);
// wgpu Metal binding arrays are one argument buffer of resource handles.
#ifdef VORK_METAL
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> source_hit_buffers : register(b12);

#else
[[vk::binding(0,3)]] StructuredBuffer<uint> source_hit_buffers[REG_RAY_HIT_BUFFERS] : register(t12);

#endif
typedef RayGeometry AreaGeometry;
uint area_index(uint3 group,uint lane) {return (group.y*area_step.value.w+group.x)*REG_EMITTER_WEIGHT_GROUP+lane;}
// Approximate sphere area under a nonuniform transform for row selection.
float sphere_selection_area(float radius, float4x4 model) {
    let stretch=(length(cross(model[0].xyz,model[1].xyz))+length(cross(model[0].xyz,model[2].xyz))+length(cross(model[1].xyz,model[2].xyz)))/3.;
    return 4.*REG_PI*radius*radius*stretch;
}
// Direct attribute taps interpolate linearly, so the centroid gives the
// triangle mean. Products of two varying inputs are only a guide. Preserve
// the constant-factor proposal for inputs without a vertex stream.
float3 attribute_factor(AreaGeometry g, uint instance, uint primitive, uint taps, uint binding) {
    let tap=binding&REG_MATERIAL_TAP_INDEX_MASK;
    if(tap==0u) return float3(1.);
    let flags=source_taps[taps+(tap-1u)*REG_MATERIAL_TAP_WORDS+1u];
    if((flags&REG_MATERIAL_ATTRIBUTE_FLAG)==0u) return float3(1.);
    let r=instance_hit_record<AreaGeometry>(g,instance);
    if(hit_geometry_kind<AreaGeometry>(g,r)!=0u) return float3(1.);
    let tr=hit_triangle_record<AreaGeometry>(g,r);
    let start=g.word(r+9u)>>24u;
    let slot=(flags>>REG_MATERIAL_ATTRIBUTE_SLOT_SHIFT)&REG_MATERIAL_ATTRIBUTE_SLOT_MASK;
    let offset=start+4u*slot;
    if(start==0xffu || offset+4u>tr.attribute_stride) return float3(1.);
    var mean=float4(0.);
    [ForceUnroll] for(uint k=0u;k<3u;k++) {
        let corner=hit_ordinary_corner_address<AreaGeometry>(g,r,tr,primitive,k);
        mean+=hit_vec4<AreaGeometry>(g,tr.attributes,corner.attribute+offset)/3.;
    }
    let channel=binding>>28u;
    return channel==4u ? mean.xyz : float3(mean[min(channel,3u)]);
}
[shader("compute")][numthreads(REG_EMITTER_WEIGHT_GROUP,1,1)]
void areas(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    let i=area_index(group,lane);if(i>=area_step.value.z) {return;}
    let base=area_step.value.x;
    let geometry=AreaGeometry(source_words,source_hit_buffers);
    let local=area_step.tree.x!=0u;
    let count=local ? area_step.support.x : mesh_top_count<AreaGeometry>(geometry,base);
    var extent=float3(0.);
    var area=0.;var center=float3(0.);var flux=0.;var original=0.;
    if(i<count && local) {
        let primitive=mesh_permute<AreaGeometry>(geometry,base,area_step.tree.z,i,false);
        let corners=hit_positions<AreaGeometry>(geometry,area_step.tree.z,primitive,area_step.tree.w,(float3x4)object_normal(area_step.tree.w));
        area=.5*length(cross(corners[1]-corners[0],corners[2]-corners[0]));
        center=(corners[0]+corners[1]+corners[2])/3.;
        // The leaf proposal scores a point at the triangle centroid. Bound those points.
        flux=area; original=area;
    } else if(i<count) {
        let p=mesh_top_placement<AreaGeometry>(geometry,base,i);
        let object=source_words[p.record+1u];
        let primitive=p.subtree==0u ? mesh_permute<AreaGeometry>(geometry,base,source_words[p.record],i-p.topStart,false) : 0u;
        if(p.point_row()) {
            let instance=source_words[p.record];
            let record=instance_hit_record<AreaGeometry>(geometry,instance);
            let pose=hit_vec4<AreaGeometry>(geometry,source_words[record],source_words[record+1u]);
            let attributes=source_words[record+5u];
            let normal=hit_vec3<AreaGeometry>(geometry,attributes,source_words[record+6u]+4u);
            let model=object_model(object);
            center=mul(float4(pose.xyz,1.),model).xyz;
            let radius=pose.w*.5;
            if(any(normal!=float3(0.))) {
                area=disc_emitter_area(radius,normal,(float3x3)model,(float3x3)object_normal(object));
            } else {
                // Mean axis area stretch is only the row's selection weight.
                // The conditional PDF always uses the selected triangle's area.
                area=sphere_selection_area(radius,model);
            }
        } else if(p.point_source()) {
            // Authored point placements already include the point's radius and frame.
            let model=object_model(object);
            center=model[3].xyz;
            area=p.point_disc() ? REG_PI*length(cross(model[0].xyz,model[1].xyz)) : sphere_selection_area(1.,model);
        } else if(p.shared_guide()) {
            let stride=2u*emitter_mesh_leaves(p.count);
            let root=p.subtree+1u;
            let localCenter=float3(source_weights[root+stride],source_weights[root+2u*stride],source_weights[root+3u*stride]);
            let model=object_model(object);
            center=mul(float4(localCenter,1.),model).xyz;
            // Mean area stretch of the three coordinate planes. Exact for
            // similarity transforms. Hit PDFs always use the actual world area.
            let stretch=(length(cross(model[0].xyz,model[1].xyz))+length(cross(model[1].xyz,model[2].xyz))+length(cross(model[2].xyz,model[0].xyz)))/3.;
            area=source_weights[root+4u*stride]*stretch;
            let localHalf=float3(source_weights[root+6u*stride],source_weights[root+7u*stride],source_weights[root+8u*stride]);
            extent=abs(model[0].xyz)*localHalf.x+abs(model[1].xyz)*localHalf.y+abs(model[2].xyz)*localHalf.z;
        } else {
            let instance=source_words[p.record];
            let kind=hit_geometry_kind<AreaGeometry>(geometry,instance_hit_record<AreaGeometry>(geometry,instance));
            if(kind==0u) {
                let edges=hit_triangle_world_edges<AreaGeometry>(geometry,instance,primitive,object,(float3x4)object_normal(object));
                let offset=(edges.edge1+edges.edge2)/3.;
                center=edges.origin+offset;
                area=edges.area();

            } else {
            let geom=hit_emitter<AreaGeometry>(geometry,source_words[p.record],primitive,object,(float3x4)object_normal(object),float2(1./3.));
            area=geom.area;center=geom.point;
            }
        }
        if(objects[object].metadata.y==0u) area=0.;
        flux=area;
        let record=source_materials[objects[object].material_index];
        if(record.tag.x==0u || (record.tag.z&REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u) {
            let c=MATERIAL_EMISSION_COLOR_WORD;let l=MATERIAL_EMISSION_LUMINANCE_WORD;
            let color=float3(record.values[c/4u][c%4u],record.values[(c+1u)/4u][(c+1u)%4u],record.values[(c+2u)/4u][(c+2u)%4u]);
            flux=area*dot(max(color,float3(0.)),REG_LUMINANCE)*max(record.values[l/4u][l%4u],0.);
            if(record.tag.x==0u && p.subtree==0u && flux>0.) {
                let ci=area_step.emission.x;let li=area_step.emission.y;
                let cb=record.inputs[ci/4u][ci%4u];let lb=record.inputs[li/4u][li%4u];
                if(((cb|lb)&REG_MATERIAL_TAP_INDEX_MASK)!=0u) {
                    let instance=source_words[p.record];
                    let tint=attribute_factor(geometry,instance,primitive,record.tag.y,cb);
                    let strength=attribute_factor(geometry,instance,primitive,record.tag.y,lb).x;
                    let estimate=dot(max(color*tint,float3(0.)),REG_LUMINANCE)*max(record.values[l/4u][l%4u]*strength,0.);
                    flux=max(flux*1e-5,area*estimate);
                }
            }
            // Non-spatial consumers use the same attribute power for draws
            // and hit replay. Custom programs retain area support.
            original=record.tag.x==0u && isfinite(flux) ? flux : area;
        } else {
            original=area;
            let guide=area_step.emission.z;
            let scale=record.values[guide/4u][guide%4u];
            // glTF unlit can supply emission outside the authored closure.
            flux=area*(scale>0. ? scale : 1.);
        }
    }
    let stride=2u*area_step.tree.y;let node=area_step.value.y+i;
    for(uint k=0u;k<3u;k++) source_weights[area_step.tree.x+(1u+k)*stride+node]=center[k];
    for(uint k=0u;k<3u;k++) source_weights[area_step.tree.x+(6u+k)*stride+node]=extent[k];
    source_weights[area_step.tree.x+4u*stride+node]=area;
    source_weights[area_step.tree.x+5u*stride+node]=isfinite(flux) ? flux : area;
    source_weights[area_step.tree.x+node]=original;
}
[shader("compute")][numthreads(REG_EMITTER_WEIGHT_GROUP,1,1)]
void reduce(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    let i=area_index(group,lane);if(i>=area_step.value.z) {return;}
    let node=area_step.value.y+i;
    // Every sibling covers the same padded leaf count. Store mean mass to
    // avoid overflowing the sum of individually finite source guides.
    let stride=2u*area_step.tree.y;
    let left=source_weights[area_step.tree.x+5u*stride+2u*node];let right=source_weights[area_step.tree.x+5u*stride+2u*node+1u];
    source_weights[area_step.tree.x+5u*stride+node]=.5*left+.5*right;
    for(uint k=1u;k<=3u;k++) {
        let base=area_step.tree.x+k*stride;
        let a=source_weights[base+2u*node];let b=source_weights[base+2u*node+1u];
        let ha=source_weights[base+5u*stride+2u*node];let hb=source_weights[base+5u*stride+2u*node+1u];
        let lo=min(a-ha,b-hb);let hi=max(a+ha,b+hb);
        source_weights[base+node]=left<=0. ? b : right<=0. ? a : .5*lo+.5*hi;
        source_weights[base+5u*stride+node]=left<=0. ? hb : right<=0. ? ha : .5*hi-.5*lo;
    }
    source_weights[area_step.tree.x+stride*4u+node]=source_weights[area_step.tree.x+stride*4u+node*2u]+source_weights[area_step.tree.x+stride*4u+node*2u+1u];
    source_weights[area_step.tree.x+node]=.5*source_weights[area_step.tree.x+2u*node]+.5*source_weights[area_step.tree.x+2u*node+1u];
}
