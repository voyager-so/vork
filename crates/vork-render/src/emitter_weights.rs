//! Frame-private current-area/emission proposal; geometry stays in the shared hit table.
use crate::*;

pub(crate) fn entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let stages=wgpu::ShaderStages::COMPUTE;
    let mut entries=pipelines::global_entries();
    entries.extend([
        pipelines::buffer_entry(11,stages,wgpu::BufferBindingType::Storage {read_only:true}),
        pipelines::buffer_entry(12,stages,wgpu::BufferBindingType::Storage {read_only:false}),
        pipelines::buffer_entry(13,stages,wgpu::BufferBindingType::Uniform),
        pipelines::buffer_entry(14,stages,wgpu::BufferBindingType::Storage {read_only:true}),
        pipelines::buffer_entry(16,stages,wgpu::BufferBindingType::Storage {read_only:true}),
        pipelines::buffer_entry(15,stages,wgpu::BufferBindingType::Storage {read_only:false}),
    ]);
    for e in &mut entries {e.visibility=stages;}
    entries
}
#[derive(Clone)]
pub(crate) struct Plan {
    layout: wgpu::BindGroupLayout,
    areas: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    base: u32,
    leaves: u32,
    bytes: u64,
    pub(crate) has_directory: bool,
    pub(crate) subtrees: Vec<crate::emitters::Subtree>,
}
impl Plan {
    pub(crate) fn resized(&self, r: &Renderer, count: u32) -> Result<Option<Self>> {
        let layout = crate::emitters::AreaLayout::new(&r.device.limits(), count, Vec::new())?;
        Ok((layout.leaves != self.leaves).then(|| Self {
            leaves: layout.leaves, bytes: layout.bytes, ..self.clone()
        }))
    }
    pub(crate) fn new(r: &Renderer, base: u32, tree: crate::emitters::AreaLayout) -> Result<Self> {
        let d=&r.device;
        let layout=d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("mesh-source areas"),entries:&entries()});
        let hits=rt::hits_layout(d);
        let pipeline_layout=d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:Some("mesh-source areas"),
            bind_group_layouts:&[Some(&layout),None,None,Some(&hits)],immediate_size:0});
        let make=|compiled:&native::Compiled,entry| {
            let module=native::shader_module(d,compiled);
            r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some("mesh-source areas"),layout:Some(&pipeline_layout),
                module:&module,entry_point:Some(entry),compilation_options:Default::default(),cache:r.compiler.cache()})
        };
        Ok(Self {layout,areas:make(&native::EMITTER_WEIGHTS_AREAS,"areas"),reduce:make(&native::EMITTER_WEIGHTS_REDUCE,"reduce"),base,leaves:tree.leaves,bytes:tree.bytes,subtrees:tree.subtrees,has_directory:tree.has_directory})
    }
}
struct Step {areas:bool,bind:wgpu::BindGroup,dispatch:[u32;3]}
pub(crate) struct Slot {
    pub(crate) buffer:wgpu::Buffer,
    steps:Vec<Step>,
    hits:Option<wgpu::BindGroup>,
}
impl Slot {
    pub(crate) fn new(plan:&Plan,d:&wgpu::Device)->Self {
        Self {buffer:crate::gpu_memory::buffer(d, &wgpu::BufferDescriptor {label:Some("current mesh-source areas"),size:plan.bytes,
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false}),steps:Vec::new(),hits:None}
    }
    pub(crate) fn prepare(&mut self,plan:&Plan,s:&InstalledScene,d:&wgpu::Device,lighting:&crate::view::ViewLighting,
        objects:&wgpu::Buffer,materials:&crate::materials::FrameMaterials,hits:wgpu::BindGroup) {
        self.steps.clear();
        let max=d.limits().max_compute_workgroups_per_dimension;
        for tree in plan.subtrees.iter().map(Some).chain(std::iter::once(None)) {
        let leaves = tree.map_or(plan.leaves, |t| t.leaves);
        let mut first=leaves;
        loop {
            let groups=first.div_ceil(vork_slang::registry::EMITTER_WEIGHT_GROUP);let width=groups.min(max);let height=groups.div_ceil(width);
            // The storage admission bounds the tree well below a two-dimensional dispatch's capacity.
            assert!(height<=max,"mesh-source tree dispatch exceeds device dimensions");
            let input = |name: &str| vork_scene::v2::OPENPBR_TABLE.iter().position(|p|p.name==name).unwrap() as u32;
            let config=init(d,"mesh-source area level",bytemuck::cast_slice(&[plan.base,first,first,width,
                input("emission_color"),input("emission_luminance"),crate::materials::PROGRAM_EMISSION_GUIDE_WORD as u32,0, tree.map_or(0,|t| t.offset), leaves, tree.map_or(0,|t| t.instance), tree.map_or(0,|t| t.object), tree.map_or(0,|t| t.count),0,0,0]),wgpu::BufferUsages::UNIFORM);
            let mut entries=pipelines::ray_globals(s,&lighting.uniform,objects,&lighting.lights,&lighting.cluster_config,&lighting.cluster_lights, &lighting.analytic_light_tree);
            entries.extend([entry(11,s.rays.as_ref().unwrap().alpha.as_entire_binding()),entry(12,self.buffer.as_entire_binding()),entry(13,config.as_entire_binding()),entry(14,materials.records.as_entire_binding()),entry(16,materials.records.as_entire_binding()),entry(15,materials.shader_errors.as_entire_binding())]);
            self.steps.push(Step {areas:first==leaves,bind:d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("mesh-source area level"),layout:&plan.layout,entries:&entries}),dispatch:[width,height,1]});
            if first==1 {break;} first/=2;
        }
        }
        self.hits=Some(hits);
    }
    pub(crate) fn encode(&self,plan:&Plan,encoder:&mut wgpu::CommandEncoder) {
        for step in &self.steps {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("current mesh-source areas"),..Default::default()});
            pass.set_pipeline(if step.areas {&plan.areas} else {&plan.reduce});
            pass.set_bind_group(0,&step.bind,&[]);pass.set_bind_group(3,self.hits.as_ref().unwrap(),&[]);
            pass.dispatch_workgroups(step.dispatch[0],step.dispatch[1],1);
        }
    }
}
#[cfg(test)]
#[test]
fn native_layout() {
    let hits=[rt::hit_buffers_entry(0,wgpu::ShaderStages::COMPUTE)];
    for shader in [&native::EMITTER_WEIGHTS_AREAS,&native::EMITTER_WEIGHTS_REDUCE] {native::tests::check(shader,&[&entries(),&[],&[],&hits]);}
}

#[cfg(test)]
#[path="emitter_weights_tests.rs"]
pub(crate) mod tests;
