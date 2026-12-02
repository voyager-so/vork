// Source-domain radiance over the shared geometric proposal.
import hit;
import material;
import vork_constants;
import stream;
import variant;
import bsdf;
__exported import emitter_mesh_proposal;
import surface;

// The surface closure is the sole physical emission definition. Light samples
// carry zero differentials; hits retain their footprint. Lit is never queried.
float3 emitter_mesh_sum<V:IVariant,P:IProgram>(HitSurface source) {
    let first=source.s;
    if(first.discarded || first.is_hair) {return float3(0.);}
    var radiance=surface_emission(first.closure,layers<V>(first.closure,first.view))*first.weight;
    for(uint i=1u;i<first.lobes;i++) {
        let s=surface_at<V,P>(source.v,source.entering,first.view,source.k,Lobe(i,0.));
        radiance+=surface_emission(s.closure,layers<V>(s.closure,first.view))*s.weight;
    }
    return radiance;
}

float3 emitter_mesh_radiance<V:IVariant,P:IProgram>(HitSurface source) {
#if defined(VORK_MESH_SURFACE_CALLS) && !defined(VORK_PROGRAM_TRACE)
    // The callable installer already omits the emission slot for a dark
    // program. glTF unlit records can still turn its base colour into light.
    let record=material_records[material_record(source.v.object)];
    if(record.tag.x!=0u && (record.tag.z&REG_FLAG_GLTF_UNLIT)==0u) {
        if(material_words[record.tag.w-1u]==0xffffffffu) return float3(0.);
    }
#endif
    if(P.lobes && (material_records[material_record(source.v.object)].tag.z
        &(REG_FLAG_NO_PROGRAM_EMISSION|REG_FLAG_GLTF_UNLIT))==REG_FLAG_NO_PROGRAM_EMISSION) {return float3(0.);}
    if(P.lobes || (P.lit && P.lit_material(source.v))) {
        source.s=surface_at<V,P>(source.v,source.entering,source.s.view,source.k,Lobe(0u,0.));
    }
    return emitter_mesh_sum<V,P>(source);
}

float3 emitter_mesh_first_radiance<V:IVariant,P:IProgram>(HitSurface source) {
#ifdef VORK_PROGRAM_TRACE
    // Authored traces charge the global ray budget on each material evaluation.
    return emitter_mesh_radiance<V,P>(source);
#else
    return emitter_mesh_sum<V,P>(source);
#endif
}

// A picked single lobe already contains the complete surface emission. A lit
// replacement and a multi-lobe pick still need the original indexed closures.
float3 hit_radiance<V:IVariant,P:IProgram>(HitSurface source) {
#if defined(VORK_NO_GAUSSIANS) && !defined(VORK_PROGRAM_TRACE)
    if (V.has_scattering && source.s.lobes==1u && !(P.lit && P.lit_material(source.v))) {
        return emitter_mesh_sum<V,P>(source);
    }
#endif
    return emitter_mesh_radiance<V,P>(source);
}
