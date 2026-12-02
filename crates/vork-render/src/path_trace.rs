//! The path tracer runs on the frame encoder's Vulkan device. wgpu-core keeps
//! descriptor resources and this executable alive until the submission retires.
use crate::{
    disk_cache::{PipelineFamily, Store},
    passes::path::StageCode,
    pipelines::{Compiler, NativeCache},
};
use anyhow::{Context, Result, ensure};
use ash::{khr, vk};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LayoutKey {
    pub adaptive: bool,
    pub separate_blockers: bool,
    pub textures: u32,
    pub samplers: u32,
}
impl LayoutKey {
    fn library_recipe(self, raygen: bool, stage: blake3::Hash) -> blake3::Hash {
        blake3::Hasher::new()
            .update(b"queued path library")
            .update(&[self.adaptive.into(), self.separate_blockers.into(), raygen.into()])
            .update(&self.textures.to_le_bytes())
            .update(&self.samplers.to_le_bytes())
            .update(stage.as_bytes())
            .finalize()
    }
}
type LibraryKey = (LayoutKey, bool, blake3::Hash);
type LibrarySlot = Arc<std::sync::Mutex<Option<Arc<Library>>>>;
type LinkedSlot = Arc<std::sync::OnceLock<(crate::graph::TraceVariant, u32)>>;
type StageLinks = std::collections::VecDeque<((LayoutKey, blake3::Hash), LinkedSlot)>;
#[derive(Default)]
pub(crate) struct LibraryCache {
    libraries: std::sync::Mutex<std::collections::HashMap<LibraryKey, LibrarySlot>>,
    links: std::sync::Mutex<std::collections::HashMap<u32, StageLinks>>,
    identity: Option<(Store, wgpu::AdapterInfo)>,
    native_enabled: bool,
    native: std::sync::OnceLock<Option<OpenedCache>>,
}

pub(crate) struct OpenedCache {
    pub(crate) compiler: Compiler,
    pub(crate) path: std::path::PathBuf,
    // Keeps the native writer alive for background saves.
    _store: Store,
}
impl LibraryCache {
    pub(crate) fn new(store: Store, adapter: wgpu::AdapterInfo, native_enabled: bool) -> Self {
        Self { identity: Some((store, adapter)), native_enabled, ..Self::default() }
    }

    fn compiler(&self, device: &wgpu::Device) -> Option<&Compiler> {
        if !self.native_enabled { return None; }
        let (store, adapter) = self.identity.as_ref()?;
        self.native.get_or_init(|| {
            let mut store = store.clone();
            let native = NativeCache::open(&mut store, device, adapter, PipelineFamily::QueuedPath)?;
            Some(OpenedCache {
                compiler: native.compiler(device),
                path: native.path,
                _store: store,
            })
        }).as_ref().map(|opened| &opened.compiler)
    }

    pub(crate) fn opened_cache(&self) -> Option<&OpenedCache> {
        self.native.get()?.as_ref()
    }

    pub(crate) fn link_slot(&self, mode: u32, layout: LayoutKey, code: &[StageCode]) -> LinkedSlot {
        let mut hash = blake3::Hasher::new();
        for stage in code {
            hash.update(stage.digest.as_bytes());
        }
        let key = (layout, hash.finalize());
        // Consecutive installs walk the stage list in order. Keep the current
        // and previous link per stage so unrelated stages cannot evict them.
        let mut cache = self.links.lock().unwrap();
        let links = cache.entry(mode).or_default();
        let slot = links
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|i| links.remove(i))
            .map(|(_, slot)| slot)
            .unwrap_or_default();
        links.push_front((key, slot.clone()));
        links.truncate(2);
        slot
    }
}
struct Library {
    device: ash::Device,
    _owner: wgpu::Device,
    handle: vk::Pipeline,
    recipe: blake3::Hash,
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.handle, None) }
    }
}

/// All bindings in a trace layout are visible to both native stages. Vulkan
/// applies the ordinary limits to sets without binding arrays and the
/// update-after-bind limits to the sum over every set.
pub(crate) fn material_headroom(
    device: &wgpu::Device,
    groups: &[&[wgpu::BindGroupLayoutEntry]],
) -> Result<(u32, u32, u32), String> {
    let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return Err("a Vulkan device".into());
    };
    let instance = hal.shared_instance().raw_instance();
    let mut rt = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
    let mut indexing = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut accel = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let properties = unsafe {
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut rt)
            .push_next(&mut indexing)
            .push_next(&mut accel);
        instance.get_physical_device_properties2(hal.raw_physical_device(), &mut props);
        props.properties
    };
    if rt.max_ray_dispatch_invocation_count < 1 { return Err("one ray per dispatch (maxRayDispatchInvocationCount)".into()); }
    if rt.max_ray_recursion_depth < 1 {
        return Err("one ray-tracing level (maxRayRecursionDepth)".into());
    }
    let stride = rt
        .shader_group_handle_size
        .next_multiple_of(rt.shader_group_handle_alignment)
        .next_multiple_of(rt.shader_group_base_alignment);
    if stride > rt.max_shader_group_stride {
        return Err(format!("a {stride}-byte shader group stride (maxShaderGroupStride)"));
    }
    let limits = properties.limits;
    let ordinary = [
        limits.max_per_stage_descriptor_uniform_buffers,
        limits.max_per_stage_descriptor_storage_buffers,
        limits.max_per_stage_descriptor_sampled_images,
        limits.max_per_stage_descriptor_storage_images,
        limits.max_per_stage_descriptor_samplers,
        accel.max_per_stage_descriptor_acceleration_structures,
    ];
    let indexed = [
        indexing.max_per_stage_descriptor_update_after_bind_uniform_buffers,
        indexing.max_per_stage_descriptor_update_after_bind_storage_buffers,
        indexing.max_per_stage_descriptor_update_after_bind_sampled_images,
        indexing.max_per_stage_descriptor_update_after_bind_storage_images,
        indexing.max_per_stage_descriptor_update_after_bind_samplers,
        accel.max_per_stage_descriptor_update_after_bind_acceleration_structures,
    ];
    let mut headroom = (0, 0, 0);
    for (include_indexed, maxima, total) in [
        (false, ordinary, limits.max_per_stage_resources),
        (
            true,
            indexed,
            indexing.max_per_stage_update_after_bind_resources,
        ),
    ] {
        let mut counts = [0u64; 6];
        for entries in groups {
            if !include_indexed && entries.iter().any(|e| e.count.is_some()) {
                continue;
            }
            for entry in *entries {
                let index = match entry.ty {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        ..
                    } => 0,
                    wgpu::BindingType::Buffer { .. } => 1,
                    wgpu::BindingType::Texture { .. } => 2,
                    wgpu::BindingType::StorageTexture { .. } => 3,
                    wgpu::BindingType::Sampler(_) => 4,
                    wgpu::BindingType::AccelerationStructure { .. } => 5,
                    _ => unreachable!("unexpected path layout binding"),
                };
                counts[index] += u64::from(entry.count.map_or(1, |n| n.get()));
            }
        }
        let kind = if include_indexed { "update-after-bind" } else { "ordinary" };
        let names = ["uniform buffers", "storage buffers", "sampled images", "storage images", "samplers", "acceleration structures"];
        for ((count, max), name) in counts.into_iter().zip(maxima).zip(names) {
            if count > u64::from(max) {
                return Err(format!("{count} {kind} {name} per shader stage (limit {max})"));
            }
        }
        let count: u64 = counts.iter().sum();
        if count > u64::from(total) {
            return Err(format!("{count} {kind} resources per shader stage (limit {total})"));
        }
        if include_indexed {
            headroom = (maxima[2] - counts[2] as u32, maxima[4] - counts[4] as u32, total - count as u32);
        }
    }
    Ok(headroom)
}

pub(crate) struct Executable {
    libraries: Vec<Arc<Library>>,
    _owner: wgpu::Device,
    device: ash::Device,
    trace: khr::ray_tracing_pipeline::Device,
    _layout: wgpu::PipelineLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    table: vk::Buffer,
    memory: vk::DeviceMemory,
    ray: vk::StridedDeviceAddressRegionKHR,
    calls: vk::StridedDeviceAddressRegionKHR,
    stack_size: u32,
    pub(crate) max_invocations: u32,
}
impl std::fmt::Debug for Executable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PathTrace").field(&self.pipeline).finish()
    }
}
impl Drop for Executable {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_buffer(self.table, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prepare {
    Library,
    Link,
    Executable,
}

impl Executable {
    pub(crate) fn new(
        d: &wgpu::Device,
        compiler: &crate::pipelines::Compiler,
        layout: wgpu::PipelineLayout,
        code: &[StageCode],
        mode: u32,
        libraries: Option<(&LibraryCache, LayoutKey)>,
    ) -> Result<Arc<Self>> {
        Self::prepare(d,compiler,layout,code,mode,libraries,Prepare::Executable)?.context("missing linked path executable")
    }

    pub(crate) fn warm_stage(d:&wgpu::Device,compiler:&crate::pipelines::Compiler,
        layout:wgpu::PipelineLayout,code:&[StageCode],cache:&LibraryCache,key:LayoutKey, mode:u32, link:bool) -> Result<()> {
        ensure!(code.len()==1,"setup requires exactly one engine stage");
        let target = if link { Prepare::Link } else { Prepare::Library };
        Self::prepare(d,compiler,layout,code,mode,Some((cache,key)),target)?;
        Ok(())
    }

    fn prepare(d:&wgpu::Device,compiler:&crate::pipelines::Compiler,layout:wgpu::PipelineLayout,
        code:&[StageCode],mode:u32,libraries:Option<(&LibraryCache,LayoutKey)>,target: Prepare) -> Result<Option<Arc<Self>>> {
        let path_compiler = libraries.and_then(|(libraries, _)| libraries.compiler(d));
        let compiler = path_compiler.unwrap_or(compiler);
        type Vk = wgpu::hal::api::Vulkan;
        let hal = unsafe { d.as_hal::<Vk>() }.context("path trace requires Vulkan")?;
        let device = hal.raw_device();
        let instance = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        let mut props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        unsafe {
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
            );
        }
        let stride = u64::from(props.shader_group_handle_size)
            .next_multiple_of(u64::from(props.shader_group_handle_alignment))
            .next_multiple_of(u64::from(props.shader_group_base_alignment));
        ensure!(
            stride <= u64::from(props.max_shader_group_stride),
            crate::gpu_memory::device_limit("path shader binding table", format_args!("{stride} byte stride"),
                format_args!("maxShaderGroupStride={} bytes", props.max_shader_group_stride),
                "use a device with a larger shader group stride limit")
        );
        let raw_layout = layout
            .with_path_layout::<Vk, _>(|l| l.raw_handle())
            .context("Vulkan path pipeline layout unavailable")?;
        let mut result = Self {
            libraries: Vec::new(),
            _owner: d.clone(),
            device: device.clone(),
            trace: khr::ray_tracing_pipeline::Device::new(instance, device),
            _layout: layout,
            layout: raw_layout,
            pipeline: vk::Pipeline::null(),
            table: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            ray: Default::default(),
            calls: Default::default(),
            stack_size: 0,
            max_invocations: props.max_ray_dispatch_invocation_count,
        };
        let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
        let mut modules = Vec::new();
        let mut groups = Vec::new();
        let mut stages = Vec::new();
        let mut sbt_groups: Vec<usize> = (0..code.len()).collect();
        let creation = (|| -> Result<Option<vk::Pipeline>> {
            let interface = vk::RayTracingPipelineInterfaceCreateInfoKHR::default()
                .max_pipeline_ray_hit_attribute_size(8);
            let dynamic_states = [vk::DynamicState::RAY_TRACING_PIPELINE_STACK_SIZE_KHR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let create = |info: vk::RayTracingPipelineCreateInfoKHR, code_bytes: usize, label: &str, recipe| -> Result<_> {
                let _permit = vork_slang::compile_memory::driver(code_bytes, None);
                let _driver = vork_slang::progress::driver_guard();
                let identity = libraries.and_then(|(libraries, _)| libraries.identity.as_ref());
                let failure = identity.zip(recipe).map(|((store, _), recipe)| store.path("pipeline-failure", 1, recipe));
                if let Some(message) = failure.as_deref().and_then(crate::disk_cache::read)
                    .and_then(|bytes| String::from_utf8(bytes).ok())
                {
                    return Err(crate::failure::PipelineFailure::error(message));
                }
                let label = format!("path stage {mode} {label}");
                compiler.path_pipeline(if path_compiler.is_some() { recipe } else { None }, |cache| {
                    let raw_cache = cache
                        .and_then(|cache| cache.with_hal_cache::<Vk, _>(|cache| cache.raw_handle()))
                        .unwrap_or_default();
                    let _progress = vork_slang::progress::Job::pipeline(&label);
                    let driver_start = std::time::Instant::now();
                    let pipelines = unsafe {
                        result.trace.create_ray_tracing_pipelines(
                            Default::default(),
                            raw_cache,
                            &[info],
                            None,
                        )
                    }
                    .map_err(|(partial, error)| {
                        for pipeline in partial {
                            unsafe { device.destroy_pipeline(pipeline, None) }
                        }
                        error
                    }).map_err(|error| {
                        let adapter = identity.map(|(_, adapter)| crate::compile_adapter(adapter))
                            .unwrap_or_else(|| "unknown adapter (driver unavailable)".into());
                        let message = format!("Pipeline {label:?} failed on {adapter} ({error}). Completed cache entries are retained.");
                        // Allocation and device-loss failures can be transient.
                        if error == vk::Result::ERROR_INVALID_SHADER_NV && let Some(path) = &failure {
                            crate::record_pipeline_failure(path, &message);
                        }
                        crate::failure::PipelineFailure::error(message)
                    })?;
                    Ok((pipelines[0], driver_start..std::time::Instant::now()))
                })
            };
            let mut misses = 0;
            let mut engine_compiles = 0;
            let mut engine_feedback = false;
            let feedback_supported = unsafe { instance.get_physical_device_properties(physical) }.api_version >= vk::API_VERSION_1_3;
            let mut compile_time = [std::time::Duration::ZERO; 2];
            if let Some((cache, key)) = libraries {
                // Reserve slots before dispatch so equal units share a creation and the
                // ordered results retain the shader binding table's original indices.
                let slots: Vec<_> = {
                    let mut entries = cache.libraries.lock().unwrap();
                    if entries.len() >= 256 {
                        entries.retain(|_, slot| Arc::strong_count(slot) > 1 ||
                            slot.lock().unwrap().as_ref().is_some_and(|lib| Arc::strong_count(lib) > 1));
                    }
                    code.iter().enumerate().map(|(index, stage)| {
                        let slot = entries.entry((key, index == 0, stage.digest)).or_default().clone();
                        (index, stage, slot)
                    }).collect()
                };
                let batch = std::time::Instant::now();
                let build = |(index, stage, slot): &(usize, &StageCode, LibrarySlot)| {
                    let mut cached = slot.lock().unwrap();
                    if let Some(library) = cached.as_ref() {
                        return Ok((library.clone(), None));
                    }
                    let words = ash::util::read_spv(&mut std::io::Cursor::new(stage.bytes.as_ref()))?;
                    let module = unsafe {
                        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    }?;
                    let (kind, name) = if *index == 0 {
                        (vk::ShaderStageFlags::RAYGEN_KHR, c"path_raygen")
                    } else {
                        (vk::ShaderStageFlags::CALLABLE_KHR, c"path_material")
                    };
                    let shader = vk::PipelineShaderStageCreateInfo::default().stage(kind).module(module).name(name);
                    let group = vk::RayTracingShaderGroupCreateInfoKHR::default()
                        .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                        .general_shader(0)
                        .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                        .any_hit_shader(vk::SHADER_UNUSED_KHR)
                        .intersection_shader(vk::SHADER_UNUSED_KHR);
                    let interface = vk::RayTracingPipelineInterfaceCreateInfoKHR::default()
                        .max_pipeline_ray_hit_attribute_size(8);
                    let info = vk::RayTracingPipelineCreateInfoKHR::default()
                        .stages(std::slice::from_ref(&shader))
                        .groups(std::slice::from_ref(&group))
                        .library_interface(&interface)
                        .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                        .layout(raw_layout)
                        .max_pipeline_ray_recursion_depth(1);
                    let mut feedback = vk::PipelineCreationFeedback::default();
                    let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
                    let info = if feedback_supported { info.push_next(&mut feedback_info) } else { info };
                    let started = std::time::Instant::now();
                    let label = if *index == 0 { "path raygen library" } else { "path material library" };
                    let recipe = key.library_recipe(*index == 0, stage.digest);
                    let handle = create(info, stage.bytes.len(), label, Some(recipe));
                    let elapsed = started.elapsed();
                    unsafe { device.destroy_shader_module(module, None) };
                    let (handle, driver) = handle?;
                    let library = Arc::new(Library { device: device.clone(), _owner: d.clone(), handle, recipe });
                    *cached = Some(library.clone());
                    if trace_libraries {
                        eprintln!("path library {index} {} bytes={} start={:.6} end={:.6} driver_start={:.6} driver_end={:.6} feedback={:?}",
                            stage.digest, stage.bytes.len(), started.duration_since(batch).as_secs_f64(),
                            (started.duration_since(batch) + elapsed).as_secs_f64(),
                            driver.start.duration_since(batch).as_secs_f64(), driver.end.duration_since(batch).as_secs_f64(),
                            feedback.flags);
                    }
                    Ok((library, Some((elapsed, feedback.flags))))
                };
                let independent_misses = slots.iter().filter(|(_, _, slot)| {
                    slot.try_lock().is_ok_and(|cached| cached.is_none())
                }).take(2).count();
                let results = if independent_misses == 2 {
                    crate::programs::parallel_map(&slots, build)?
                } else {
                    slots.iter().map(build).collect::<Result<Vec<_>>>()?
                };
                // Lavapipe 25.2.8 executes a callable once per matching imported
                // group handle. Link each library once and reuse its group in the SBT.
                // Repeated imports are safe once lvp_execute_callable dispatches once.
                let mut linked_groups = std::collections::HashMap::new();
                for (index, (library, timing)) in results.into_iter().enumerate() {
                    sbt_groups[index] = *linked_groups.entry(library.handle).or_insert_with(|| {
                        let group = result.libraries.len();
                        result.libraries.push(library);
                        group
                    });
                    if let Some((elapsed, flags)) = timing {
                        misses += 1;
                        compile_time[usize::from(index != 0)] += elapsed;
                        if index == 0 {
                            engine_feedback = flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
                            engine_compiles = usize::from(!flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT));
                        }
                    }
                }
                let handles: Vec<_> = result.libraries.iter().map(|lib| lib.handle).collect();
                let imports = vk::PipelineLibraryCreateInfoKHR::default().libraries(&handles);
                let info = vk::RayTracingPipelineCreateInfoKHR::default()
                    .layout(raw_layout)
                    .max_pipeline_ray_recursion_depth(1)
                    .library_interface(&interface)
                    .library_info(&imports)
                    .dynamic_state(&dynamic);
                if trace_libraries {
                    eprintln!(
                        "path trace libraries: {} hits, {misses} misses; raygen {:.3}s, material units {:.3}s",
                        code.len() - misses,
                        compile_time[0].as_secs_f64(),
                        compile_time[1].as_secs_f64()
                    );
                    eprintln!("path library batch wall: {:.3}s", batch.elapsed().as_secs_f64());
                    if engine_feedback {
                        eprintln!("path trace: {engine_compiles} engine compilations (Vulkan application-cache feedback)");
                    }
                }
                if target == Prepare::Library { return Ok(None); }
                let started = std::time::Instant::now();
                let mut feedback = vk::PipelineCreationFeedback::default();
                let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
                    .pipeline_creation_feedback(&mut feedback);
                let info = if trace_libraries && feedback_supported {
                    info.push_next(&mut feedback_info)
                } else {
                    info
                };
                let mut recipe = blake3::Hasher::new();
                recipe.update(b"queued path executable");
                for library in &result.libraries {
                    recipe.update(library.recipe.as_bytes());
                }
                let (pipeline, driver) = create(info, code.iter().map(|stage| stage.bytes.len()).sum(),
                    "path library link", Some(recipe.finalize()))?;
                if trace_libraries {
                    eprintln!(
                        "path trace library link: {:.3}s driver={:.6}s feedback={:?}",
                        started.elapsed().as_secs_f64(),
                        driver.end.duration_since(driver.start).as_secs_f64(),
                        feedback.flags
                    );
                }
                return Ok(Some(pipeline));
            }
            for (index, stage) in code.iter().enumerate() {
                let words = ash::util::read_spv(&mut std::io::Cursor::new(stage.bytes.as_ref()))?;
                let module = unsafe {
                    device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&words),
                        None,
                    )
                }?;
                modules.push(module);
                let (stage, name) = if index == 0 {
                    (vk::ShaderStageFlags::RAYGEN_KHR, c"path_raygen")
                } else {
                    (vk::ShaderStageFlags::CALLABLE_KHR, c"path_material")
                };
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(module)
                        .name(name),
                );
                groups.push(
                    vk::RayTracingShaderGroupCreateInfoKHR::default()
                        .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                        .general_shader(index as u32)
                        .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                        .any_hit_shader(vk::SHADER_UNUSED_KHR)
                        .intersection_shader(vk::SHADER_UNUSED_KHR),
                );
            }
            let info = vk::RayTracingPipelineCreateInfoKHR::default()
                .stages(&stages)
                .groups(&groups)
                .layout(raw_layout)
                .max_pipeline_ray_recursion_depth(1)
                .dynamic_state(&dynamic);
            let started = std::time::Instant::now();
            let (pipeline, _) = create(info, code.iter().map(|stage| stage.bytes.len()).sum(), "path whole link", None)?;
            if trace_libraries {
                eprintln!(
                    "path trace whole link: {:.3}s",
                    started.elapsed().as_secs_f64()
                );
            }
            Ok(Some(pipeline))
        })();
        for module in modules {
            unsafe { device.destroy_shader_module(module, None) }
        }
        let Some(pipeline)=creation.context("preparing path raygen and surface stages")? else {return Ok(None)};
        result.pipeline=pipeline;
        if target == Prepare::Link { return Ok(None); }
        let count = u32::try_from(code.len())?;
        // Vulkan's default stack for one raygen calling callables at recursion
        // depth 1, set explicitly and never zero: Mesa RADV 25.x enables scratch
        // for a trace only when the stack is nonzero, so a raygen that spills
        // registers but calls nothing reads address 0 and loses the device.
        // Remove the 16-byte floor once the oldest supported Mesa sets scratch for
        // ray-tracing dispatches from the shaders' scratch size rather than the
        // pipeline stack size (radv_emit_rt_stack_size, reworked on Mesa main after 25.2).
        let group_stack = |group| unsafe {
            result.trace.get_ray_tracing_shader_group_stack_size(
                result.pipeline,
                group,
                vk::ShaderGroupShaderKHR::GENERAL,
            )
        };
        let group_count = if libraries.is_some() { result.libraries.len() } else { code.len() };
        let raygen_stack = group_stack(0);
        let callable_stack = (1..u32::try_from(group_count)?).map(group_stack).max().unwrap_or(0);
        result.stack_size = u32::try_from(raygen_stack + 2 * callable_stack)?.max(16);
        let size = stride * (u64::from(count) + 1);
        unsafe {
            result.table = device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let needs = device.get_buffer_memory_requirements(result.table);
            let memory_props = instance.get_physical_device_memory_properties(physical);
            let index = (0..memory_props.memory_type_count)
                .find(|&i| {
                    needs.memory_type_bits & (1 << i) != 0
                        && memory_props.memory_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                })
                .context("host-visible SBT memory")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            result.memory = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(index)
                    .push_next(&mut flags),
                None,
            )?;
            device.bind_buffer_memory(result.table, result.memory, 0)?;
            let address = device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(result.table),
            );
            ensure!(address != 0, "missing path SBT device address");
            let start = address.next_multiple_of(u64::from(props.shader_group_base_alignment));
            let h = props.shader_group_handle_size as usize;
            let handles = result.trace.get_ray_tracing_shader_group_handles(
                result.pipeline,
                0,
                u32::try_from(group_count)?,
                h * group_count,
            )?;
            if trace_libraries {
                eprintln!(
                    "path trace group stack bytes: raygen {raygen_stack}, largest callable {callable_stack}"
                );
            }
            let mem = device
                .map_memory(result.memory, 0, vk::WHOLE_SIZE, Default::default())?
                .cast::<u8>();
            for (index, group) in sbt_groups.into_iter().enumerate() {
                let handle = &handles[group * h..][..h];
                mem.add((start - address) as usize + index * stride as usize)
                    .copy_from_nonoverlapping(handle.as_ptr(), h);
            }
            let flushed = device.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                .memory(result.memory)
                .size(vk::WHOLE_SIZE)]);
            device.unmap_memory(result.memory);
            flushed?;
            result.ray = vk::StridedDeviceAddressRegionKHR {
                device_address: start,
                stride,
                size: stride,
            };
            if count > 1 {
                result.calls = vk::StridedDeviceAddressRegionKHR {
                    device_address: start + stride,
                    stride,
                    size: u64::from(count - 1) * stride,
                };
            }
        }
        Ok(Some(Arc::new(result)))
    }
}
impl wgpu::hal::PathTraceExecutable for Executable {
    unsafe fn record(
        &self,
        encoder: &mut dyn wgpu::hal::DynCommandEncoder,
        groups: [&dyn wgpu::hal::DynBindGroup; 3],
        offset: u32,
        [w, h, d]: [u32; 3],
    ) {
        let encoder = encoder
            .as_any()
            .downcast_ref::<wgpu::hal::vulkan::CommandEncoder>()
            .expect("Vulkan path encoder");
        let sets = groups.map(|g| {
            g.as_any()
                .downcast_ref::<wgpu::hal::vulkan::BindGroup>()
                .expect("Vulkan path group")
                .raw_descriptor_set()
        });
        unsafe {
            let cmd = encoder.raw_handle();
            let point = vk::PipelineBindPoint::RAY_TRACING_KHR;
            self.device.cmd_bind_pipeline(cmd, point, self.pipeline);
            self.trace.cmd_set_ray_tracing_pipeline_stack_size(cmd, self.stack_size);
            self.device
                .cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &sets[..2], &[offset]);
            self.device
                .cmd_bind_descriptor_sets(cmd, point, self.layout, 3, &sets[2..], &[]);
            let stage=vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR;
            self.device.cmd_pipeline_barrier(cmd,stage | vk::PipelineStageFlags::DRAW_INDIRECT,stage | vk::PipelineStageFlags::DRAW_INDIRECT,vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ)],&[],&[]);
            if d==0 {
                self.trace.cmd_trace_rays_indirect(cmd,&self.ray,&Default::default(),&Default::default(),&self.calls,(u64::from(h)<<32)|u64::from(w));
                return;
            }
            self.trace.cmd_trace_rays(
                cmd,
                &self.ray,
                &Default::default(),
                &Default::default(),
                &self.calls,
                w,
                h,
                d,
            );
        }
    }
}
