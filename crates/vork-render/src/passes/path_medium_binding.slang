import medium_call;
import vork;
import vork_medium_point;
import material;
[noinline]
public MediumSample path_medium_coefficients(uint id,float3 p,MediumTransportContext context) {
    MediumCall data={};
    data.position=p;
    data.local_position=mul(float4(p,1.),context.inverse).xyz;
    data.base=context.input_base;
    data.wavelength=vork_path_wavelength;

#ifdef VORK_METAL
    data=metal_path_call(material_words[frame.medium.x+14u]+id,data,vork_table_args);
#else
    CallShader(material_words[frame.medium.x+14u]+id,data);
#endif
    return data.sample;
}
public bool path_world_exponential(out float3 a,out float3 b,out float3 g) {
    uint base=frame.medium.x+4u;
    a=asfloat(uint3(material_words[base+1],material_words[base+2],material_words[base+3]));
    b=asfloat(uint3(material_words[base+4],material_words[base+5],material_words[base+6]));
    g=asfloat(uint3(material_words[base+7],material_words[base+8],material_words[base+9]));
    return material_words[base]!=0u;
}
public bool path_medium_homogeneous(uint id) { let base=frame.medium.x; return material_words[base+material_words[base+16u]+id]!=0u; }
