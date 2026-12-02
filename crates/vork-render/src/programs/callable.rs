//! The callable bank is input until the selected surface finishes evaluating.
//! Returning the closure reuses the same storage, including the AOV tail.
use super::*;

impl Programs {
    fn callable_variants(&self) -> (Vec<usize>, Vec<usize>) {
        let coverage = self.compiled.iter().any(|p| p.capabilities.opacity);
        let coverage_units = self.compiled.iter().enumerate()
            .filter_map(|(i, p)| (coverage && (p.capabilities.opacity || p.capabilities.hair)).then_some(i))
            .collect();
        // One callable serves every installed instance of this program. Tracked
        // inputs are unknown in the proof; an edit changing these facts reinstalls.
        let mut emits = vec![false; self.compiled.len()];
        for (instance, &index) in &self.instances {
            let facts = self.bound.get(instance).map_or(&self.compiled[index].capabilities, |bound| &bound.facts.capabilities);
            emits[index] |= facts.emission;
        }
        let emission_units = emits.into_iter().enumerate()
            .filter_map(|(i, emits)| emits.then_some(i)).collect();
        (coverage_units, emission_units)
    }

    fn lit_units(&self) -> impl Iterator<Item = usize> + '_ {
        self.compiled.iter().enumerate()
            .filter_map(|(index, program)| program.capabilities.lit.then_some(index))
    }

    pub(crate) fn callable_count(&self) -> u32 {
        let (coverage, emission) = self.callable_variants();
        (self.compiled.len() + coverage.len() + emission.len() + self.lit_units().count()) as u32
    }

    /// Coverage, emission and lit callable indices preceding the reflected input block.
    pub(crate) fn callable_slots(&self) -> Vec<[u32; 3]> {
        let mut slots = vec![[u32::MAX; 3]; self.compiled.len()];
        let (coverage, emission) = self.callable_variants();
        let mut next = self.compiled.len() as u32;
        for (column, programs) in [coverage, emission, self.lit_units().collect()].into_iter().enumerate() {
            for program in programs {
                slots[program][column] = next;
                next += 1;
            }
        }
        slots
    }

    pub(crate) fn path_stages(&self, slots: Option<&[usize]>) -> Result<(Native, Vec<Option<Native>>)> {
        let mut abi = abi();
        abi.aov_count = 0;
        let c = abi.context_vec4s();
        let k = abi.closure_vec4s();
        let a = abi.aov_count.max(1);
        let aov_count = abi.aov_count;
        let answer = k + aov_count;
        let mesh_bank = answer.max(9);
        let scale = abi.context_components();
        let input = (scale + 1).div_ceil(4);
        let scale_slot = format!("bank[{}][{}]", scale / 4, scale % 4);
        let payload = format!("#ifndef VORK_ATTRIBUTES
            #define VORK_ATTRIBUTES 0
            #endif
            public struct SurfaceCall {{
            public uint4 request;
            // The callee consumes the scale, context and attributes before writing the closure.
            #ifdef VORK_MESH_SURFACE_CALLS
            public float4 bank[{mesh_bank}];
            #elif {input}+3*VORK_ATTRIBUTES > {answer}
            public float4 bank[{input}+3*VORK_ATTRIBUTES];
            #else
            public float4 bank[{answer}];
            #endif
        }};
        public struct MeshEmissionCall {{
            public float local_z;
            public uint4 hit;
            public float4 point;
            public float4 ray;
        }};
        public struct MeshCoverageCall {{
            public MeshEmissionCall sample;
            public float4 rows[3];
        }};");
        let lit_bank = (c + 2).max(k);
        // AMD's Vulkan compiler returns a raygen's largest callable payload in registers
        // at every call. The lit request therefore matches SurfaceCall: the surface
        // request and two lighting vectors go in, and the closure comes back.
        let lit_mesh_bank = k.max(11);
        let lit_payload = format!("public struct LitCall {{
            // One vector in both thread-local and structured-buffer payload layouts.
            public uint4 header;
            #ifdef VORK_MESH_SURFACE_CALLS
            public float4 bank[{lit_mesh_bank}];
            #else
            #ifdef VORK_HIT_ATTRIBUTE_TABLE
            public uint buffer, count, instance_row;
            public uint3 corner;
            public float3 weights;
            public float4 db;
            public uint surface_gradient;
            #elif VORK_ATTRIBUTES > 0
            public float4 attributes[3*VORK_ATTRIBUTES];
            #endif
            // The input context and lighting have been consumed when the closure returns.
            public float4 bank[{lit_bank}];
            #endif
        }};");
        let geometry = r#"[[vk::binding(12,0)]] StructuredBuffer<uint> mesh_words : register(t7);
#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
#define mesh_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> mesh_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> mesh_buffers[REG_RAY_HIT_BUFFERS];
#endif"#;
        let mut shell = native(&abi, &[], self.physical_hair, false)?;
        let pack = pack_surface_context(&abi);
        let lit_pack = pack.replace("s.closure.geometry_normal", "s.normal");
        let lit_unpack = abi.unpack_closure_slang("o.closure");
        let unpack = abi.unpack_closure_slang("o.closure") + CLAMPS;
        let (coverage_units, emission_units) = self.callable_variants();
        shell.modules.push(("surface_call".into(),payload.clone()));
        shell.modules.push(("lit_call".into(), lit_payload.clone()));
        shell.code = format!(r#"import vork_constants;
import material;
import frame;
import stream;
import closure;
import surface;
import surface_call;
import lit_call;
#ifdef VORK_METAL
#define CallShader(slot,data) data=metal_path_call(slot,data,vork_table_args)
#endif
struct Programs : IProgram {{
    static const bool surface = true;
    static const bool coverage = true;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 normal_matrix,bool emission,out float4 result) {{
        result=float4(0.);
        if(program==0u) return false;
        #ifdef VORK_PROGRAM_TRACE
        return false;
        #endif
        MeshEmissionCall q;
        q.hit=uint4(instance,primitive,object,asuint(vork_path_wavelength));
        q.point=float4(location.xy,pixel);
        q.local_z=location.z;
        q.ray=float4(direction,material_texture_scale);
        if(emission) {{
            let slot=material_words[material_records[material_record(object)].tag.w-1u];
            if(slot==0xffffffffu) {{
                // A glTF unlit record transfers base color to emission after surface evaluation.
                return (material_records[material_record(object)].tag.z&REG_FLAG_GLTF_UNLIT)==0u;
            }}
            CallShader(slot,q);
            result=q.ray;
            return true;
        }}
        if(!coverage) return false;
        let slot=material_words[material_records[material_record(object)].tag.w-2u];
        if(slot==0xffffffffu) {{result.w=1.;return true;}}
        MeshCoverageCall cov;
        cov.sample=q;
        [ForceUnroll] for(uint i=0;i<3u;i++) cov.rows[i]=float4(normal_matrix[i],0.);
        CallShader(slot,cov);
        result.w=cov.sample.ray.w;
        return true;
    }}
    static const bool lobes = true;
    static const bool lit = false;
    static const bool lit_reflects = false;
    static bool gradient_material(uint object) {{ return (material_records[material_record(object)].tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u; }}
    static bool lit_material(Varying v) {{
        let record=material_records[material_record(v.object)];
        return (record.tag.z&REG_FLAG_LIT_HOOK)!=0u;
    }}
    static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {{
        let record=material_records[material_record(v.object)];
        #ifdef VORK_MESH_SURFACE_CALLS
        // The lit unit rebuilds this hit exactly as its surface unit does.
        LitCall data = {{}};
        data.header=uint4(record.tag.w,0u,0u,0u);
        data.bank[0]=asfloat(uint4(k.triangle_id,v.object,asuint(vork_path_wavelength)));
        data.bank[1]=k.bary_pixel;
        data.bank[2]=float4(-k.incoming,material_texture_scale);
        [ForceUnroll] for(uint i=0;i<3;i++) data.bank[3+i]=float4(k.normal_matrix[i],v.rest[i]);
        data.bank[6]=float4(s.normal,0.);
        data.bank[7]=float4(k.material_filter,0.);
        data.bank[8]=float4(v.world,float(s.front_facing));
        data.bank[9]=float4(lighting.color,lighting.alpha);
        data.bank[10]=float4(lighting.direct,0.);
        #else
        surface_material_context(v,k);
        let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
        float4 a[{c}]={{}};
        {lit_pack}
        LitCall data;
        data.header=uint4(record.tag.w,asuint(material_texture_scale),0u,0u);
        [ForceUnroll] for(uint i=0;i<{c};++i) data.bank[i]=a[i];
        #ifdef VORK_HIT_ATTRIBUTE_TABLE
        data.buffer=attribute_buffer;
        data.count=attribute_count;
        data.instance_row=attribute_instance_row;
        data.corner=attribute_corner;
        data.weights=attribute_weights;
        data.db=attribute_db;
        data.surface_gradient=uint(attribute_surface_gradient);
        #elif VORK_ATTRIBUTES > 0
        data.header.z=material_instance_mask;
        [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;i++) {{
            data.attributes[i]=material_attributes[i];
            data.attributes[i+VORK_ATTRIBUTES]=material_attribute_dx[i];
            data.attributes[i+2*VORK_ATTRIBUTES]=material_attribute_dy[i];
        }}
        #endif
        data.bank[{c}]=float4(lighting.color,lighting.alpha);
        data.bank[{c}+1]=float4(lighting.direct,0.);
        #endif
        let packed=(record.tag.z&REG_FLAG_CONSTANT_SURFACE)!=0u ? 4u*{k}u : 0u;
        let optical=(record.tag.z&REG_FLAG_CONSTANT_BOUNDARY)!=0u ? 8u : 0u;
        CallShader(material_words[record.tag.w-3u-packed-optical],data);
        float4 r[{k}];
        [ForceUnroll] for(uint i=0;i<{k};++i) r[i]=data.bank[i];
        var o=s;
        o.weight=1.;o.lobes=1u;
        o.closure=closure_defaults(s.normal,v.TANGENT.xyz);
        {lit_unpack}
        o.closure.geometry_opacity=s.closure.geometry_opacity;
        o.closure.transmission_weight=0.;
        return o;
    }}
    static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {{
        let record = material_records[material_record(v.object)];
        if (record.tag.x == 0u) return s;
        if ((record.tag.z & REG_FLAG_CONSTANT_SURFACE) != 0u) {{
            float4 r[{k}];
            let optical=(record.tag.z & REG_FLAG_CONSTANT_BOUNDARY) != 0u ? 8u : 0u;
            let base=record.tag.w-2u-optical-4u*{k}u;
            [unroll] for(uint i=0;i<{k}u;++i) {{
                let w=base+4u*i;
                r[i]=asfloat(uint4(material_words[w],material_words[w+1u],material_words[w+2u],material_words[w+3u]));
            }}
            var o=s;
            for (uint i=0; i<{aov_count}; ++i) o.aovs[i]=float4(0.);
            o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
            {unpack}
            return o;
        }}
        SurfaceCall data = {{}};
        #ifdef VORK_MESH_SURFACE_CALLS
        data.bank[0]=asfloat(uint4(k.triangle_id,v.object,asuint(vork_path_wavelength)));
        data.bank[1]=k.bary_pixel;
        data.bank[2]=float4(-k.incoming,material_texture_scale);
        [ForceUnroll] for(uint i=0;i<3;i++) data.bank[3+i]=float4(k.normal_matrix[i],v.rest[i]);
        data.bank[6]=float4(s.closure.geometry_normal,0.);
        data.bank[7]=float4(k.material_filter,0.);
        data.bank[8]=float4(v.world,float(s.front_facing));
        data.request=uint4(record.tag.w,lobe.index,asuint(lobe.u),material_output_offset);
        #else
        let true_normal = coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
        float4 a[{c}] = {{}};
        {pack}
        [ForceUnroll] for (uint i=0; i<{c}; ++i) data.bank[i] = a[i];
        data.request = uint4(record.tag.w,lobe.index,asuint(lobe.u),0);
        data.{scale_slot} = material_texture_scale;
        #if VORK_ATTRIBUTES > 0
        data.request.w = material_instance_mask;
        [ForceUnroll] for (uint i=0; i<VORK_ATTRIBUTES; ++i) {{
            data.bank[{input}+i] = material_attributes[i];
            data.bank[{input}+i+VORK_ATTRIBUTES] = material_attribute_dx[i];
            data.bank[{input}+i+2*VORK_ATTRIBUTES] = material_attribute_dy[i];
        }}
        #endif
        #endif
        CallShader(record.tag.x-1u,data);
        var o = s;
        [ForceUnroll] for (uint i=0; i<{aov_count}; ++i) o.aovs[i] = data.bank[{k}+i];
        if (data.request.x == 3u) {{
            o.hair0=data.bank[0]; o.hair1=data.bank[1];
            o.is_hair=true && data.bank[2].w!=0.; o.strand=v.TANGENT.xyz;
            o.closure.specular_weight=0.; o.closure.coat_weight=0.; o.closure.fuzz_weight=0.;
            o.closure.base_color=data.bank[2].xyz; o.closure.base_weight=select(o.is_hair,0.,1.);
            o.closure.base_metalness=0.; o.closure.transmission_weight=0.;
            return o;
        }}
        float4 r[{k}];
        [ForceUnroll] for (uint i=0; i<{k}; ++i) r[i]=data.bank[i];
        o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
        {unpack}
        if ((data.request.x & 3u)==2u) {{
            o.picked_leaf=asint(data.request.x)>>2;
            o.weight=asfloat(data.request.y);o.lobes=data.request.z;o.picked_weight=asfloat(data.request.w);
        }}
        return o;
    }}
}};
"#);
        let mut units = Vec::with_capacity(self.compiled.len());
        let requested = |index: usize| slots.is_none_or(|slots| slots.contains(&(index + 1)));
        for program in &self.compiled {
            if !requested(units.len()) { units.push(None); continue; }
            let mut unit_abi=super::abi();
            unit_abi.aov_count=self.aovs.len();
            let mut unit = native(&unit_abi, std::slice::from_ref(program), self.physical_hair, false)?;
            let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                .split("_0_").next().context("surface tag")?;
            let mut eval = String::new();
            if program.aov.is_some() {
                    let channels=self.aovs.len();
                    let slots=channels.max(1);
                    writeln!(eval,"if(data.request.w!=0u) {{ float4 outputs[{slots}]; vork_aov_{tag}(a,base,outputs); for(uint i=0u;i<{channels}u;++i) {{
                            if ((data.request.w&0x80000000u)==0u) film_aovs[data.request.w-1u+i]=outputs[i];
                            else {{ uint at=(data.request.w&0x7fffffffu)+4u*i; for(uint c=0u;c<4u;++c) batch_fields[at+c]=asuint(outputs[i][c]); }}
                        }} }}")?;
            }
            let kind = if program.capabilities.hair {
                writeln!(eval,"float4 h[{}]; vork_surface_{tag}(a,base,h); for(uint i=0;i<{};++i) r[i]=h[i];",
                    vork_slang::HAIR_VEC4S,vork_slang::HAIR_VEC4S)?;
                3
            } else if program.capabilities.lobes {
                writeln!(eval, "vork_surface_{tag}(a,base,data.request.y,asfloat(data.request.z),r,lobes);")?;
                2
            } else {
                writeln!(eval, "vork_surface_{tag}(a,base,r);")?;
                1
            };
            unit.modules.push(("surface_call".into(), payload.clone()));
            let gradient = program.capabilities.dependencies.surface_differentials;
            let uses_trace = u8::from(program.capabilities.dependencies.trace);
            unit.code = format!(r#"import surface_call;
import program_{tag};
import material;
import frame;
import vork;
#ifdef VORK_MESH_SURFACE_CALLS
import implicit_scene;
import gaussian_geometry;
import surface;
import stream;
[[vk::binding(19,0)]] RWStructuredBuffer<float4> film_aovs : register(u12);
[[vk::binding(25,0)]] RWStructuredBuffer<uint> batch_fields : register(u15);
#endif
#if defined(VORK_MESH_SURFACE_CALLS) || {uses_trace}
import hit;
import vork_constants;
{geometry}
#endif
[shader("callable")] void path_material(inout SurfaceCall data) {{
    float4 a[{c}] = {{}};
    uint base=data.request.x;
    #ifdef VORK_MESH_SURFACE_CALLS
    let id=asuint(data.bank[0]);
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let inverse=float3x4(data.bank[3],data.bank[4],data.bank[5]);
    HitSurface point;
    if (id.x==~0u) {{
        FieldHit field={{}};
        field.local=data.bank[3].xyz;
        field.normal=data.bank[4].xyz;
        field.shading_normal=data.bank[5].xyz;
        point=field_point(id.z,field,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }} else {{
    HitTriangle triangle;
    if((id.x&0x80000000u)!=0u)
        triangle=gaussian_local_triangle<RayGeometry>(geom,id.x&0x7fffffffu,id.y,id.z,inverse,float3(inverse[0].w,inverse[1].w,inverse[2].w));
    else triangle=hit_triangle<RayGeometry>(geom,id.x,id.y,id.z,inverse);
    point=triangle_point(triangle,id.y,data.bank[1].xy,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }}
    // These values are already present at the caller for every geometry type.
    // A unit using only these inputs needs no second hit reconstruction.
    var v=point.v;
    v.world=data.bank[8].xyz;
    v.rest=float3(data.bank[3].w,data.bank[4].w,data.bank[5].w);
    v.object=id.z;
    var k=point.k;
    k.incoming=-data.bank[2].xyz;
    k.material_filter=data.bank[7].xyz;
    material_texture_scale=data.bank[2].w;
    vork_path_wavelength=asfloat(id.w);
    surface_material_context(v,k);
    Surface s={{}};
    s.front_facing=data.bank[8].w!=0.;
    s.geometric=surface_geometric(v,s.front_facing);
    s.closure.geometry_normal=data.bank[6].xyz;
    let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
    {pack}
    #else
    [ForceUnroll] for(uint i=0;i<{c};++i) a[i]=data.bank[i];
    material_texture_scale=data.{scale_slot};
    vork_path_wavelength=vork_shading_context(a).wavelength;
    #if VORK_ATTRIBUTES > 0
    material_instance_mask=data.request.w;
    [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;++i) {{
        material_attributes[i]=data.bank[{input}+i];
        material_attribute_dx[i]=data.bank[{input}+i+VORK_ATTRIBUTES];
        material_attribute_dy[i]=data.bank[{input}+i+2*VORK_ATTRIBUTES];
    }}
    #endif
    #endif
    float4 aovs[{a}]={{}};
    float4 r[{k}]={{}};
    float4 lobes=float4(1.,1.,-1.,1.);
    {eval}
    uint reply_tag={kind}u;
    if ({kind}u==2u) reply_tag|=uint(int(lobes.z))<<2u;
    data.request=uint4(reply_tag,asuint(lobes.x),uint(lobes.y),asuint(lobes.w));
    [ForceUnroll] for(uint i=0;i<{k};++i) data.bank[i]=r[i];
    #if {aov_count} > 0
    [ForceUnroll] for(uint i=0;i<{aov_count};++i) data.bank[{k}+i]=aovs[i];
    #endif
}}
"#);
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        // Reconstruct the same hit inside the selected material unit. Layer weights and
        // attenuation are evaluated here, so even a Blend returns only radiance and coverage.
        for (index, emission) in coverage_units.into_iter().map(|i|(i,false))
            .chain(emission_units.into_iter().map(|i|(i,true))) {
            if !requested(units.len()) { units.push(None); continue; }
            let program = &self.compiled[index];
            let mut unit_abi=super::abi();
            unit_abi.aov_count=self.aovs.len();
            let mut unit = native(&unit_abi, std::slice::from_ref(program), self.physical_hair, false)?;
            unit.modules.push(("surface_call".into(), payload.clone()));
            // This unit owns exactly one program. Its ordinary switch uses local tag one.
            unit.code = unit.code.replace("record.tag.x", "1u");
            let (ty,sample,matrix,answer) = if emission {
                ("MeshEmissionCall","data","(float3x3)object_normal(q.hit.z)",
                 "data.ray=float4(h.s.discarded ? float3(0.) : emitter_mesh_sum<Key,Programs>(h),h.s.closure.geometry_opacity);")
            } else {
                ("MeshCoverageCall","data.sample","float3x3(data.rows[0].xyz,data.rows[1].xyz,data.rows[2].xyz)",
                 "data.sample.ray.w=h.s.closure.geometry_opacity;")
            };
            let hit_context = if emission {
                r#"HitSurface h;
    if(q.hit.x==~0u) {
        FieldHit field={};
        uint at=q.hit.y;
        field.local=asfloat(uint3(hit_state[at],hit_state[at+1u],hit_state[at+2u]));
        field.normal=asfloat(uint3(hit_state[at+3u],hit_state[at+4u],hit_state[at+5u]));
        field.shading_normal=asfloat(uint3(hit_state[at+6u],hit_state[at+7u],hit_state[at+8u]));
        h=field_surface<Key,Programs>(q.hit.z,field,q.ray.xyz,q.point.zw,Lobe(0u,0.));
    } else {
        HitTriangle triangle;
        var bary=q.point.xy;
        if((q.hit.x&0x80000000u)!=0u) {
            triangle=gaussian_local_triangle<RayGeometry>(geom,q.hit.x&0x7fffffffu,q.hit.y,q.hit.z,inverse,float3(bary,q.local_z));
            bary=float2(0.);
        } else {
            triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
        }
        h=triangle_surface<Key,Programs>(triangle,q.hit.y,bary,q.ray.xyz,q.point.zw,Lobe(0u,0.));
    }"#
            } else {
                "let h=hit_surface<Unspecialized,Programs,RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse,q.point.xy,q.ray.xyz,q.point.zw,Lobe(0u,0.));"
            };
            writeln!(unit.code,r#"import hit;
import gaussian_geometry;
import implicit_scene;
import vork_constants;
import emitter_mesh;
import surface_call;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> hit_state : register(u15);
{geometry}
[shader("callable")] void path_material(inout {ty} data) {{
    let q={sample};
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale={scale};
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m={matrix};
    let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));
    {hit_context}
    {answer}
}}"#, scale=if emission {"q.ray.w"} else {"0."})?;
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        // Lit units receive the original receiver context and resolved local lighting.
        // The caller preserves coverage and applies the returned closure.
        for index in self.lit_units() {
            if !requested(units.len()) { units.push(None); continue; }
            let program = &self.compiled[index];
            let mut unit = native(&abi, std::slice::from_ref(program), self.physical_hair, false)?;
            let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                .split("_0_").next().context("surface tag")?;
            unit.modules.push(("lit_call".into(), lit_payload.clone()));
            let gradient = program.capabilities.dependencies.surface_differentials;
            let uses_trace = u8::from(program.capabilities.dependencies.trace);
            unit.code = format!(r#"import lit_call;
import vork_prelude;
import program_{tag};
import material;
import vork;
#ifdef VORK_MESH_SURFACE_CALLS
import frame;
import implicit_scene;
import gaussian_geometry;
import surface;
import stream;
#endif
#if defined(VORK_MESH_SURFACE_CALLS) || {uses_trace}
import hit;
import vork_constants;
{geometry}
#endif
[shader("callable")] void path_material(inout LitCall data) {{
    #ifdef VORK_MESH_SURFACE_CALLS
    // The same hit reconstruction as this program's surface unit.
    float4 a[{c}] = {{}};
    let id=asuint(data.bank[0]);
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let inverse=float3x4(data.bank[3],data.bank[4],data.bank[5]);
    HitSurface point;
    if (id.x==~0u) {{
        FieldHit field={{}};
        field.local=data.bank[3].xyz;
        field.normal=data.bank[4].xyz;
        field.shading_normal=data.bank[5].xyz;
        point=field_point(id.z,field,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }} else {{
    HitTriangle triangle;
    if((id.x&0x80000000u)!=0u)
        triangle=gaussian_local_triangle<RayGeometry>(geom,id.x&0x7fffffffu,id.y,id.z,inverse,float3(inverse[0].w,inverse[1].w,inverse[2].w));
    else triangle=hit_triangle<RayGeometry>(geom,id.x,id.y,id.z,inverse);
    point=triangle_point(triangle,id.y,data.bank[1].xy,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }}
    var v=point.v;
    v.world=data.bank[8].xyz;
    v.rest=float3(data.bank[3].w,data.bank[4].w,data.bank[5].w);
    v.object=id.z;
    var k=point.k;
    k.incoming=-data.bank[2].xyz;
    k.material_filter=data.bank[7].xyz;
    material_texture_scale=data.bank[2].w;
    vork_path_wavelength=asfloat(id.w);
    surface_material_context(v,k);
    Surface s={{}};
    s.front_facing=data.bank[8].w!=0.;
    s.geometric=surface_geometric(v,s.front_facing);
    s.normal=data.bank[6].xyz;
    let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
    {lit_pack}
    float4 light[2]={{data.bank[9],data.bank[10]}};
    float4 result[{k}];
    vork_lit_{tag}(a,data.header.x,light,result);
    #else
    #ifdef VORK_HIT_ATTRIBUTE_TABLE
    attribute_buffer=data.buffer;
    attribute_count=data.count;
    attribute_instance_row=data.instance_row;
    attribute_corner=data.corner;
    attribute_weights=data.weights;
    attribute_db=data.db;
    attribute_surface_gradient=data.surface_gradient!=0u;
    #elif VORK_ATTRIBUTES > 0
    material_instance_mask=data.header.z;
    [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;i++) {{
        material_attributes[i]=data.attributes[i];
        material_attribute_dx[i]=data.attributes[i+VORK_ATTRIBUTES];
        material_attribute_dy[i]=data.attributes[i+2*VORK_ATTRIBUTES];
    }}
    #endif
    material_texture_scale=asfloat(data.header.y);
    float4 context[{c}];
    [ForceUnroll] for(uint i=0u;i<{c}u;i++) context[i]=data.bank[i];
    float4 light[2]={{data.bank[{c}],data.bank[{c}+1]}};
    float4 result[{k}];
    vork_path_wavelength=vork_shading_context(context).wavelength;
    vork_lit_{tag}(context,data.header.x,light,result);
    #endif
    [ForceUnroll] for(uint i=0u;i<{k}u;i++) data.bank[i]=result[i];
}}
"#);
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        Ok((shell,units))
    }
}

const QUERY_PROVIDER: &str = r#"
import geometric_trace;
[[vk::binding(11,0)]] RaytracingAccelerationStructure query_scene : register(t6);
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<RayGeometry>(RayGeometry(mesh_words,mesh_buffers),query_scene,origin,direction,minimum,maximum,mask,object);
}
"#;
