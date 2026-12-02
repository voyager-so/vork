// Slang emits each unit independently. Convert its transport entry to a Metal
// visible function. Material resource slots are the same ones bound to the stage.
use anyhow::{Context, Result, ensure};
use std::fmt::Write;

const RESOURCES: &[(u32,&str)] = &[(0,"constant"),(1,"device"),(7,"device"),
    (12,"device"),(15,"device"),(17,"device"),(22,"device"),(23,"constant"),(24,"constant"),(25,"device"),(26,"device"),(27,"constant")];

fn bindings() -> String {
    let mut text=String::from("struct VorkBindings {\n");
    for (slot,space) in RESOURCES {writeln!(text,"    {space} void* b{slot};").unwrap();}
    text.push_str("    metal::raytracing::acceleration_structure<metal::raytracing::instancing> scene;\n};\nusing VorkFunction = void(thread void*, thread const VorkBindings*);\n");
    text
}

fn parameters(signature:&str) -> impl Iterator<Item=&str> {
    signature.split("]], ").map(|piece|piece.trim_end_matches("]]"))
}

fn buffer(parameter:&str) -> Option<(&str,&str,u32)> {
    let (parameter,slot)=parameter.split_once(" [[buffer(")?;
    let (ty,name)=parameter.rsplit_once(' ')?;
    Some((ty,name,slot.strip_suffix(')')?.parse().ok()?))
}

pub(crate) fn caller(source:&str) -> Result<String> {
    if !source.contains("vork_metal_call(") {return Ok(source.to_owned());}
    let mut code=source.to_owned();
    let declaration="    uint device* vork_table_args_0;";
    ensure!(code.contains(declaration),"missing Slang table context");
    code=code.replace(declaration,"    thread VorkDispatch* vork_table_args_0;");
    let entry="[[kernel]] void path_raygen(";
    let (before,tail)=code.split_once(entry).context("missing Metal stage entry")?;
    let (signature,body)=tail.split_once(")\n{").context("malformed Metal stage entry")?;
    let mut signature=signature.to_owned();
    let mut setup=String::from("\n    VorkDispatch invocation={};\n    invocation.table=table;\n");
    for &(slot,space) in RESOURCES {
        let name=parameters(&signature).filter_map(buffer).find(|&(_,_,index)|index==slot)
            .map(|(_,name,_)|name.to_owned()).unwrap_or_else(||{
                format!("vork_resource_{slot}")
            });
        if name.starts_with("vork_resource_") {write!(signature,", {space} void* {name} [[buffer({slot})]]")?;}
        writeln!(setup,"    invocation.bindings.b{slot}={name};")?;
    }
    let scene=parameters(&signature).filter_map(buffer).find(|&(_,_,index)|index==6)
        .map(|(_,name,_)|name.to_owned()).unwrap_or_else(||"vork_scene".into());
    if scene=="vork_scene" {write!(signature,", metal::raytracing::acceleration_structure<metal::raytracing::instancing> {scene} [[buffer(6)]]")?;}
    writeln!(setup,"    invocation.bindings.scene={scene};")?;
    let old="uint device* vork_table_args_1 [[buffer(30)]]";
    ensure!(signature.contains(old),"missing Metal table binding");
    let signature=signature.replace(old,"visible_function_table<VorkFunction> table [[buffer(30)]]");
    let prefix=format!("{}\nstruct VorkDispatch {{ visible_function_table<VorkFunction> table; VorkBindings bindings; }};\ntemplate<typename T> T vork_metal_call(uint slot,T value,thread VorkDispatch* d) {{ d->table[slot](&value,&d->bindings);return value; }}\n",bindings());
    let before=before.replacen("struct KernelContext_0\n{",&format!("{prefix}struct KernelContext_0\n{{"),1);
    Ok(format!("{before}{entry}{signature})\n{{{setup}{}",body.replace("= vork_table_args_1;","= &invocation;")))
}

pub(crate) fn material(source:&str,name:&str,(textures,samplers):(u32,u32)) -> Result<String> {
    let (prefix,tail)=source.split_once("[[kernel]] void path_material(").context("missing Metal material entry")?;
    let (signature,body)=tail.split_once(")\n{").context("malformed Metal material entry")?;
    let mut setup=String::new();
    let mut payload=None;
    for parameter in parameters(signature) {
        let (ty,variable,slot)=buffer(parameter).context("unexpected Metal material parameter")?;
        if slot==29 {
            let ty=ty.strip_suffix(" device*").context("unexpected material payload")?;
            payload=Some(ty);
            writeln!(setup,"    {ty} thread* {variable}=static_cast<{ty} thread*>(payload);")?;
        } else if slot==6 {
            writeln!(setup,"    {ty} {variable}=bindings->scene;")?;
        } else {
            ensure!(RESOURCES.iter().any(|&(s,_)|s==slot),"unknown Metal material resource {slot}");
            writeln!(setup,"    {ty} {variable}=static_cast<{ty}>(bindings->b{slot});")?;
        }
    }
    let ty=payload.context("Metal material has no payload")?;
    let prefix=prefix.replacen("using namespace metal;", r#"using namespace metal;
template<typename T, typename P> T vork_load_payload(T, thread P* p) { return *reinterpret_cast<thread T*>(p); }
template<typename T, typename P> void vork_store_payload(T v, thread P* p) { *reinterpret_cast<thread T*>(p)=v; }
"#,1);
    let code=format!("{prefix}\n{}[[visible]] void {name}(thread void* payload, thread const VorkBindings* bindings)\n{{\n{setup}{body}",bindings());
    let code=code.replace(&format!("{ty} device*"),&format!("{ty} thread*"));
    let texture_size = format!("[{textures}];");
    let sampler_size = format!("[{samplers}];");
    let mut sized=String::new();
    for line in code.lines() {
        if line.trim_start().starts_with("texture") {writeln!(sized,"{}",line.replace("[];",&texture_size))?;}
        else if line.trim_start().starts_with("sampler ") {writeln!(sized,"{}",line.replace("[];",&sampler_size))?;}
        else {writeln!(sized,"{line}")?;}
    }
    Ok(sized)
}

#[cfg(target_os="macos")]
pub(super) fn pipeline(r:&crate::Renderer, layout:&wgpu::PipelineLayout,mode:u32,code:&[super::StageCode],capacity:(u32,u32))->Result<crate::graph::TraceVariant> {
        let source=std::str::from_utf8(&code[0].bytes)?;
        let driver_start = std::env::var_os("VORK_TRACE_OPEN").map(|_| std::time::Instant::now());
        let caller=caller(source)?;
        let module=crate::native::module(&r.device,"path stage",None,Some(&caller),(super::GROUP_WIDTH,1,1));
        let create = || r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some("path stage"), layout:Some(layout), module:&module, entry_point:Some("path_raygen"),
            compilation_options:Default::default(),cache:r.cache.as_ref()
        });
        let pipeline = if source.contains("vork_metal_call(") {
            let mut units=Vec::new();
            for unit in &code[1..] {
                let name=format!("material_{}_{}_{}",unit.digest.to_hex(),capacity.0,capacity.1);
                let native=material(std::str::from_utf8(&unit.bytes)?, &name,capacity)?;
                units.push((name,native));
            }
            unsafe {r.device.as_hal::<wgpu::hal::api::Metal>()}.unwrap().with_stage_materials(units, create)
        } else { create() };
        if let Some(start) = driver_start {
            eprintln!("Metal stage {mode} pipeline and materials {:.3}s", start.elapsed().as_secs_f64());
        }
        Ok(crate::pipelines::Drawn::inline(pipeline))
}

// Metal consumes group counts while path stages consume item counts. Transfer
// the final queue size into threadgroup dimensions in the same serial encoder as
// its consumer. A separate indirect buffer keeps wgpu resource usages disjoint.
#[cfg(target_os="macos")]
pub(super) struct Indirect {
    pipeline: wgpu::ComputePipeline,
    args: wgpu::Buffer,
}

#[cfg(target_os="macos")]
impl Indirect {
    pub(super) fn new(r: &crate::Renderer) -> Self {
        use crate::pipelines::buffer_entry;
        use wgpu::BufferBindingType::{Storage, Uniform};
        let d = &r.device;
        let compute = wgpu::ShaderStages::COMPUTE;
        let mut settings = buffer_entry(2, compute, Uniform);
        if let wgpu::BindingType::Buffer { has_dynamic_offset, .. } = &mut settings.ty {
            *has_dynamic_offset = true;
        }
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("path indirect dimensions"),
            entries: &[buffer_entry(0, compute, Storage { read_only: true }),
                       buffer_entry(1, compute, Storage { read_only: false }), settings],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        let group_width = super::GROUP_WIDTH;
        let group_row = wgpu::Limits::default().max_compute_workgroups_per_dimension
            .min(d.limits().max_compute_workgroups_per_dimension);
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("path indirect dimensions"),
            source: wgpu::ShaderSource::Wgsl(format!(r#"
                @group(0) @binding(0) var<storage,read> state: array<u32>;
                @group(0) @binding(1) var<storage,read_write> args: array<u32,3>;
                @group(0) @binding(2) var<uniform> settings: array<vec4<u32>,13>;
                @compute @workgroup_size(1) fn main() {{
                    let items = state[settings[12].x];
                    let groups = items / {group_width}u + u32(items % {group_width}u != 0u);
                    args[0] = min(groups, {group_row}u);
                    args[1] = max(1u, groups / {group_row}u + u32(groups % {group_row}u != 0u));
                    args[2] = 1u;
                }}"#).into()),
        });
        let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("path indirect dimensions"), layout: Some(&layout), module: &shader,
            entry_point: Some("main"), compilation_options: Default::default(), cache: r.cache.as_ref(),
        });
        let args = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path indirect threadgroups"), size: 12,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        Self {pipeline,args}
    }

    pub(super) fn bind(&self,d:&wgpu::Device,state:&wgpu::Buffer,settings:&wgpu::Buffer)
        -> (wgpu::ComputePipeline,wgpu::BindGroup,wgpu::Buffer) {
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path indirect dimensions"), layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[crate::entry(0,state.as_entire_binding()),crate::entry(1,self.args.as_entire_binding()),
                crate::entry(2,wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer:settings,offset:0,size:std::num::NonZeroU64::new(std::mem::size_of::<super::PathUniform>() as u64)
                }))],
        });
        (self.pipeline.clone(),bind,self.args.clone())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal ray-query GPU, pinned Slang and VORK_GPU_TESTS=1"]
    fn metal_contract_callable_reads_the_stage_image_buffer() -> Result<()> {
        use crate::pipelines::buffer_entry;
        use wgpu::{BufferBindingType, BufferUsages, ShaderStages};

        let r = crate::test_renderer()?;
        let d = &r.device;
        let headers =
            "#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal;\n";
        let unit = format!(
            "{headers}{}",
            r#"
struct Payload { uint value; };
[[kernel]] void path_material(device uint* images [[buffer(17)]], Payload device* value [[buffer(29)]])
{
    value->value = images[1];
}"#
        );
        let unit = super::super::StageCode::from(unit.into_bytes());

        // Supply the native slots used by the callable ABI in order. The
        // fixture needs only the image input and the output. An empty TLAS and
        // buffer fill the other resource arguments passed to the visible function.
        let slots: Vec<_> = (0..=27)
            .map(|slot| {
                let ty = match slot {
                    0 | 23 | 24 | 27 => BufferBindingType::Uniform,
                    _ => BufferBindingType::Storage {
                        read_only: slot != 1,
                    },
                };
                if slot == 6 {
                    wgpu::BindGroupLayoutEntry {
                        binding: slot,
                        visibility: ShaderStages::COMPUTE,
                        count: None,
                        ty: wgpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                    }
                } else {
                    buffer_entry(slot, ShaderStages::COMPUTE, ty)
                }
            })
            .collect();
        let resources = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &slots,
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&resources)],
            immediate_size: 0,
        });
        let buffer = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let padding = buffer(256, BufferUsages::UNIFORM | BufferUsages::STORAGE);
        let pixels = crate::init(
            d,
            "two packed image words",
            bytemuck::cast_slice(&[17_u32, 93]),
            BufferUsages::STORAGE,
        );
        let output = buffer(8, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let readback = buffer(8, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let tlas = d.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: 1,
            flags: wgpu::AccelerationStructureFlags::empty(),
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let entries: Vec<_> = slots
            .iter()
            .map(|slot| {
                let resource = match slot.binding {
                    1 => output.as_entire_binding(),
                    6 => wgpu::BindingResource::AccelerationStructure(&tlas),
                    17 => pixels.as_entire_binding(),
                    _ => padding.as_entire_binding(),
                };
                crate::entry(slot.binding, resource)
            })
            .collect();
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &resources,
            entries: &entries,
        });

        for caller_reads_image in [false, true] {
            let argument = if caller_reads_image {
                "device uint* images [[buffer(17)]], "
            } else {
                ""
            };
            let first = if caller_reads_image { "images[0]" } else { "0" };
            let stage = format!(
                r#"{headers}
struct Payload {{ uint value; }};
struct KernelContext_0
{{
    uint device* vork_table_args_0;
}};
[[kernel]] void path_raygen(device uint* out [[buffer(1)]], {argument}uint device* vork_table_args_1 [[buffer(30)]], uint lane [[thread_position_in_grid]])
{{
    if (lane != 0) return;
    KernelContext_0 ctx;
    ctx.vork_table_args_0 = vork_table_args_1;
    Payload p = {{0}};
    out[0] = {first};
    out[1] = vork_metal_call(0, p, ctx.vork_table_args_0).value;
}}"#
            );
            let variant = pipeline(
                &r,
                &layout,
                0,
                &[stage.into_bytes().into(), unit.clone()],
                (1, 1),
            )?;
            let mut encoder = d.create_command_encoder(&Default::default());
            encoder.build_acceleration_structures(std::iter::empty(), [&tlas]);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(variant.current(true));
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 8);
            let (tx, rx) = std::sync::mpsc::channel();
            let submission = r.queue.submit([encoder.finish()]);
            readback.map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
            r.wait(Some(submission))?;
            rx.recv()??;
            let view = readback.get_mapped_range(..);
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&view),
                &[if caller_reads_image { 17 } else { 0 }, 93],
                "caller_reads_image={caller_reads_image}"
            );
            drop(view);
            readback.unmap();
        }
        Ok(())
    }
}
