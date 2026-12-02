//! The Slang shader backend for built-in and programmed scenes (docs/design/shaders.md).
//! Geometry pipelines use the shader stages and specialization constants selected
//! for their role. Slang stages generated at install retain their native code in
//! the disk cache. Media link the same transport as resolve.
use crate::{
    disk_cache,
    forward_variant::{ForwardKey, METAL_TARGET, NATIVE_OPTIMIZATION, SLANG_FLAGS, SPIRV_TARGET, Stage},
    native, programs,
    pipelines::{GeometryKey, ProgramKernel, Role, try_init},
};
use anyhow::Context;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

/// Authored stage inputs selected by the installed camera bin plan. A single
/// primary uses its prebuilt program module. A group dispatches on the draw tag.
#[derive(Clone, Default)]
pub(crate) struct CameraConsumers {
    pub(crate) table: Option<Arc<programs::Native>>,
    pub(crate) primary: Option<Arc<programs::Native>>,
    pub(crate) casters: Option<Arc<programs::Native>>,
}

/// What a scene adds to the Slang modules: its material programs and its named
/// geometry attributes (VORK_ATTRIBUTES; then the stages carrying full varyings
/// compile at install too), and the shared mesh-medium transport.
#[derive(Clone, Default)]
pub(crate) struct SlangScene {
    pub(crate) queued: bool,
    pub(crate) batch_shadow_domains:bool,
    pub(crate) revision_files: vork_slang::RevisionFiles,
    pub(crate) installed_inputs: Option<Arc<Mutex<vork_slang::InstalledInputs>>>,
    pub(crate) program_trace: bool,
    pub(crate) propagation: Option<crate::propagation::Native>,
    pub(crate) camera: Option<Arc<crate::camera_program::Native>>,
    pub(crate) environment: Option<crate::environment_program::Primary>,
    pub(crate) programs: Option<Arc<programs::Native>>,
    pub(crate) camera_consumers: std::collections::HashMap<crate::pipelines::ShadeStage, CameraConsumers>,
    pub(crate) attributes: u32,
    pub(crate) hit_attribute_table: bool,
    pub(crate) textures: u32,
    pub(crate) samplers: u32,
    pub(crate) aov_count: usize,
    pub(crate) ray_refraction: bool,
    pub(crate) connection_transmission: bool,
    /// Installed coverage proof, shared by table, imported and program materials.
    pub(crate) surface_coverage: bool,
    pub(crate) attribute_coverage: bool,
    pub(crate) shadow_capacity: u32,
    pub(crate) no_shadow_containment: bool,
    /// Installed geometry contains no point domains; omit compact hit decoding.
    pub(crate) no_points: bool,
    pub(crate) gaussians: bool,
    pub(crate) mesh_surface_calls: bool,
    pub(crate) no_boundary_transactions: bool,
    /// All installed closures have specular_weight == 1, including program outputs.
    pub(crate) unit_ior: bool,
    /// All possible transmitting closures have unit weight; opaque weights do not occupy media.
    pub(crate) unit_boundary_ior: bool,
    /// No installed record uses glTF boundary tint semantics.
    pub(crate) no_gltf_tint: bool,
    /// No installed material can produce film, including secondary ray hits.
    pub(crate) no_film: bool,
    /// The irradiance volume (probes.slang) replaces world diffuse light.
    pub(crate) probes: bool,
    /// Raster physical-fibre resources participate in pipeline layout identity.
    pub(crate) fibre: bool,
    pub(crate) denoise: bool,
    pub(crate) no_spatial_lighting: bool,
    pub(crate) centroid_composition: bool,
    pub(crate) field_controls: bool,
    /// Software raster interpolation must use the retained surface point before depth tests.
    pub(crate) software_raster: bool,
    pub(crate) bounded_secondary_compilation: bool,
    pub(crate) approximate_field_boundaries: bool,
    pub(crate) medium: Option<Arc<crate::medium::Native>>,
}

/// Input selection for shader compilation. Only the general compute kernels
/// also select a pipeline recipe.
#[derive(Clone, Copy)]
enum ShaderInputs {
    General(Option<ProgramKernel>),
    StagedPath { medium_bounds: Option<u32> },
    PathEnvironment,
}

#[derive(Clone, Copy)]
struct EntryPrograms<'a> {
    table: Option<&'a programs::Native>,
    primary: Option<&'a programs::Native>,
    casters: Option<&'a programs::Native>,
}

impl<'a> EntryPrograms<'a> {
    fn camera(self) -> Option<&'a programs::Native> {
        self.primary.or(self.table.filter(|_| self.casters.is_none()))
    }
}

impl SlangScene {
    /// Straight camera escapes keep their original direction and observer through
    /// null coverage. Evaluate that radiance separately from reusable transport.
    /// Authored propagation can bend the escape and evaluates it in transport.
    pub(crate) fn path_environment_prepass(&self)->bool {
        self.environment.as_ref().is_some_and(|e|e.constant_camera.is_none()) && self.propagation.is_none()
    }

    /// Kernels that see the environment program along camera rays: raster
    /// composition, the straight-ray prepass, and propagated path escapes. Material
    /// evaluation keeps its shipped executables; its world-unlinked glass
    /// estimate reads the retained camera layer (environment.md).
    fn camera_environment(&self, inputs: ShaderInputs) -> Option<&crate::environment_program::Primary> {
        self.environment.as_ref().filter(|_| match inputs {
            ShaderInputs::StagedPath { .. } => self.propagation.is_some(),
            ShaderInputs::PathEnvironment => true,
            ShaderInputs::General(Some(ProgramKernel::Decoupled { stage, .. })) =>
                stage == crate::pipelines::ShadeStage::Compose,
            _ => false,
        })
    }

    /// Owning-cell admission only changes kernels that can encounter implicit fields.
    pub(crate) fn approximate_field_admission(&self) -> bool {
        self.field_controls && self.approximate_field_boundaries
    }

    #[cfg(test)]
    pub(crate) fn test_entry_inputs(&self,main:&str,entry:(&str,&str),kernel:Option<crate::pipelines::ProgramKernel>)->(Vec<String>,blake3::Hash) {
        self.test_shader_inputs(main, entry, ShaderInputs::General(kernel))
    }

    #[cfg(test)]
    fn test_shader_inputs(&self, main: &str, entry: (&str, &str), inputs: ShaderInputs) -> (Vec<String>, blake3::Hash) {
        self.with_entry_inputs(false,false,false,main,None,entry,inputs,None,|modules,args,_,_,transforms| {
            let mut hash=transforms.prefix((0,0,0));
            // This test fingerprint observes the actual assembled request. Runtime
            // keys use Slang's validated import closure rather than the full module list.
            for part in modules.iter().flat_map(|(name,source)|[*name,*source]).chain(args.iter().copied()) {
                hash.update(&(part.len() as u64).to_le_bytes());hash.update(part.as_bytes());
            }
            (args.iter().map(|arg|(*arg).to_owned()).collect(),hash.finalize())
        })
    }

    /// Assemble the exact request consumed by native compilation and cache lookup.
    /// Keep policy decisions here; pipeline identities must not reinterpret scene flags.
    #[allow(clippy::too_many_arguments)]
    fn with_entry_inputs<T>(
        &self, metal:bool, ray_shadows:bool, msaa:bool,
        main:&str, text:Option<&str>, entry:(&str,&str),
        inputs:ShaderInputs, program:Option<u32>,
        consume:impl FnOnce(&[(&str,&str)],&[&str],&std::collections::BTreeMap<String,Vec<u8>>,&[vork_slang::InputIdentity],EntryTransforms)->T,
    )->T {
        let _revision = self.revision_files.enter();
        let _host = self.installed_inputs.as_ref().and_then(|inputs| inputs.lock().unwrap().host.enter_worker());
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let (_, target, flags) = if metal {
            METAL_TARGET
        } else {
            SPIRV_TARGET
        };
        let kernel = match inputs { ShaderInputs::General(kernel) => kernel, _ => None };
        let staged_path = matches!(inputs, ShaderInputs::StagedPath { .. });
        let path_environment = matches!(inputs, ShaderInputs::PathEnvironment);
        let path_inputs = staged_path || path_environment;
        let selection = if path_environment {
            EntryPrograms { table: None, primary: None, casters: None }
        } else {
            self.entry_programs(kernel, program, ray_shadows)
        };
        let EntryPrograms {table: all_programs, primary, casters} = selection;
        let programs = selection.camera();
        let medium_bounds = match inputs { ShaderInputs::StagedPath { medium_bounds } => medium_bounds, _ => None };
        let path_medium = medium_bounds.map(|_| self.medium.as_ref().expect("installed path medium"));
        let mut kernel_defines=vec![format!("-DVORK_AOV_COUNT={}",self.aov_count),format!("-DVORK_SHADOW_CAPACITY={}",self.shadow_capacity)];
        if self.approximate_field_admission() && !staged_path {
            kernel_defines.push("-DVORK_APPROXIMATE_FIELD_ADMISSION".into());
        }
        if self.batch_shadow_domains {kernel_defines.push("-DVORK_BATCH_SHADOW_DOMAINS".into());}
        if main == "path_raygen" && self.queued && self.batch_shadow_domains {
            kernel_defines.push("-DVORK_STAGED_CAMERA".into());
        }
        if self.queued {
            kernel_defines.push("-DVORK_QUEUED_PATH".into());
        }
        if self.hit_attribute_table {kernel_defines.push("-DVORK_HIT_ATTRIBUTE_TABLE".into());}
        if self.mesh_surface_calls {kernel_defines.push("-DVORK_MESH_SURFACE_CALLS".into());}
        if self.no_spatial_lighting && matches!(kernel,Some(ProgramKernel::Decoupled {..} | ProgramKernel::Reflections {..})) {
            kernel_defines.push("-DVORK_NO_SPATIAL_LIGHTING".into());
        }
        if self.software_raster {kernel_defines.push("-DVORK_SOFTWARE_RASTER".into());}
        if self.program_trace {kernel_defines.push("-DVORK_PROGRAM_TRACE".into());}
        if self.program_trace && ((main=="program_depth" && entry.0=="masked_fs") || (self.software_raster && (matches!(main,"depth"|"decoupled_visibility"|"program_depth") || matches!(entry.0,"controls_fs"|"transparent_controls_fs")))) {
            kernel_defines.push("-DVORK_RAY_BINDING_GROUP=4".into());
            if metal {
                // Global/material buffers, fragment storage, and four fragment
                // geometry buffers precede visibility's retained shadow group.
                kernel_defines.extend(["-DVORK_RAY_SCENE_REGISTER=t17","-DVORK_RAY_ALPHA_REGISTER=t18","-DVORK_RAY_HITS_REGISTER=b19"].map(str::to_owned));
            }
        }
        if !self.field_controls && !staged_path {kernel_defines.push("-DVORK_NO_IMPLICIT".into());}
        if self.queued {kernel_defines.push("-DVORK_FIELD_OUTLINE".into());}
        if self.unit_ior {kernel_defines.push("-DVORK_UNIT_IOR".into());}
        if self.unit_boundary_ior {kernel_defines.push("-DVORK_UNIT_BOUNDARY_IOR".into());}
        if self.no_gltf_tint {kernel_defines.push("-DVORK_NO_GLTF_TINT".into());}
        if self.no_points {kernel_defines.push("-DVORK_NO_POINTS".into());}
        if !self.gaussians {kernel_defines.push("-DVORK_NO_GAUSSIANS".into());}
        if self.no_shadow_containment {kernel_defines.push("-DVORK_NO_SHADOW_CONTAINMENT".into());}
        if self.no_boundary_transactions && staged_path {kernel_defines.push("-DVORK_NO_BOUNDARY_TRANSACTIONS".into());}
        if !self.connection_transmission {kernel_defines.push("-DVORK_NO_CONNECTION_TRANSMISSION".into());}
        // Medium kernels already have their own outlining policy. Combining it
        // with field outlining makes the NVIDIA driver expand nested closures.
        if self.field_controls && self.medium.is_none() {kernel_defines.push("-DVORK_FIELD_OUTLINE".into());}
        if self.field_controls && matches!(entry.0,"controls_fs"|"transparent_controls_fs") {kernel_defines.push("-DVORK_IMPLICIT_CONTROLS".into());}
        #[cfg(any(test, feature="test-support"))]
        if staged_path {
            if let Ok(mode)=std::env::var("VORK_TEST_POISON_PATH_SAMPLE") {
                kernel_defines.push(format!("-DVORK_TEST_POISON_PATH_SAMPLE={}",if mode=="all" {2}else{1}));
            }
        }
        if let Some((count, native)) = medium_bounds.zip(path_medium) {
            if native.local_lights {kernel_defines.push("-DVORK_MEDIUM_LOCAL_LIGHTS".into());}
            if native.punctual_lights {kernel_defines.push("-DVORK_MEDIUM_PUNCTUAL_LIGHTS".into());}
            if native.opaque_views {kernel_defines.push("-DVORK_OPAQUE_MEDIA_VIEWS".to_owned());}
            if native.convex {
                kernel_defines.push("-DVORK_MEDIUM_CONVEX".to_owned());
            }
            if let Some(limit)=native.work_limit {kernel_defines.push(format!("-DVORK_MEDIUM_WORK_LIMIT={limit}"));}
            if native.dense_grids_only {kernel_defines.push("-DVORK_DENSE_GRIDS_ONLY=1".to_owned());}
            if !native.homogeneous && !native.emission_free {kernel_defines.push("-DVORK_MEDIUM_EMISSION".to_owned());}
            if !native.homogeneous && native.finite_homogeneous && native.scattering_free && native.emission_free {kernel_defines.push("-DVORK_MEDIUM_ABSORPTION_ONLY".to_owned());}
            kernel_defines.extend(["-DVORK_PATH_MEDIA".to_owned(),format!("-DVORK_PATH_MEDIUM_BOUNDS={count}"),format!("-DVORK_PATH_HETEROGENEOUS={}",u8::from(!native.homogeneous))]);
        }
        // Secondary hits can reach every installed material. The same union
        // used by camera evaluators proves the shared film response absent.
        if self.no_film && matches!(kernel,Some(ProgramKernel::Gi {..})) {
            kernel_defines.push("-DVORK_NO_FILM".into());
        }
        if let Some(ProgramKernel::Decoupled {stage,features,boundaries,..})=kernel {
            if self.no_film && (stage.table() || matches!(stage,ShadeStage::EvaluateProgram(_))) {
                kernel_defines.push("-DVORK_NO_FILM".into());
            }
            kernel_defines.extend(crate::camera_native::COMPILER_FLAGS.iter().map(|flag|(*flag).to_owned()));
            kernel_defines.push(format!("-DVORK_REFRACTION_BOUNDARIES={boundaries}"));
            kernel_defines.push("-DVORK_CAMERA_SPLIT".into());
            if stage==ShadeStage::Compose {kernel_defines.push("-DVORK_COMPOSE_STORED".into());}
            if features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION!=0 {kernel_defines.push("-DVORK_RECEIVER_DIFFUSION".into());}
            if matches!(stage,ShadeStage::Index|ShadeStage::Classify|ShadeStage::Prefix|ShadeStage::Scatter) {kernel_defines.push("-DVORK_CAMERA_CLASSIFY".into());}
            if stage==ShadeStage::Compose {kernel_defines.push(NATIVE_OPTIMIZATION.to_owned());}
            if stage==ShadeStage::Compose && msaa {kernel_defines.push("-DVORK_RASTER_MSAA".into());}
        }

        // Bound secondary material graphs at every quality. Keep O2 draft-only:
        // changing optimization changes final secondary sample results.
        let surface_outlining = !metal && !self.field_controls && self.medium.is_none()
            && matches!(kernel, Some(ProgramKernel::Gi {..} | ProgramKernel::Reflections {..}));
        // Camera kernels otherwise duplicate the implicit grid walk at every
        // classify/evaluate call site. Keep their existing Slang boundaries.
        let camera_outlining = !metal && matches!(kernel, Some(ProgramKernel::Decoupled {..}));
        let camera_dispatch_outlining = camera_outlining && self.medium.is_none()
            && self.ray_refraction && casters.is_none()
            && matches!(kernel,Some(ProgramKernel::Decoupled {
                stage:ShadeStage::Evaluate | ShadeStage::EvaluateProgram(_), boundaries:1.., ..
            }));
        // Retain one surface-lighting body through Slang for camera receivers
        // too. For implicit refraction, keep that boundary through native
        // compilation like the field walk and material dispatch.
        let camera_surface_outlining = camera_outlining && self.medium.is_none()
            && (!self.field_controls || camera_dispatch_outlining)
            && matches!(kernel, Some(ProgramKernel::Decoupled {stage,..}) if stage.table() || matches!(stage,ShadeStage::EvaluateProgram(_)));
        if surface_outlining || camera_surface_outlining {kernel_defines.push("-DVORK_SURFACE_SLANG_OUTLINE".into());}
        let transport_outlining = path_inputs
            || surface_outlining;
        if transport_outlining {
            if !metal && staged_path {
                // Slang 2026.21 only appends -Xspirv-opt flags to its preset.
                // Select the empty preset to omit O2's early local promotion
                // and keep its later ssa-rewrite. SPIRV-Tools has no such preset.
                kernel_defines.push("-O0".into());
                for pass in include_str!("path_spirv_opt.txt").split_whitespace() {
                    kernel_defines.push("-Xspirv-opt".into());
                    kernel_defines.push(pass.into());
                }
            } else if path_inputs || self.bounded_secondary_compilation {
                kernel_defines.push(NATIVE_OPTIMIZATION.to_owned());
            }
            kernel_defines.push("-DVORK_PATH_SLANG_OUTLINE".into());
        }
        if path_medium.is_some() {
            kernel_defines.extend(vork_slang::MEDIUM_FP_FLAGS.map(str::to_owned));
        }
        let mut program_modules = programs.map_or_else(Vec::new, |p| p.modules.clone());
        if staged_path {
            if let Some(p)=&self.propagation {
                kernel_defines.push("-DVORK_PROPAGATION".into());
                for module in &p.modules {
                    if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
                }
            }
        }
        let camera = self.camera.as_ref().filter(|_| path_inputs);
        if let Some(camera) = camera {
            kernel_defines.push("-DVORK_LIGHT_PATHS".into());
            for module in &camera.modules {
                if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
            }
        }

        if let Some(environment)=self.camera_environment(inputs) {
            kernel_defines.push("-DVORK_CAMERA_ENVIRONMENT".into());
            for module in &environment.modules {
                if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
            }
        }
        let full_candidates = self.full_candidate_inputs(all_programs.is_some_and(|p|p.capabilities.coverage || self.fibre));
        let secondary=entry.1=="compute" && (self.ray_refraction || ray_shadows && full_candidates);
        if let Some(extra) = casters.or(all_programs.filter(|_| primary.is_some() && secondary)) {
            for module in &extra.modules {
                if let Some(existing)=program_modules.iter_mut().find(|(name,_)|name==&module.0) {*existing=module.clone();} else {program_modules.push(module.clone());}
            }
        }
        if camera_dispatch_outlining {
            // Lighting and the dielectric walk call the same tag switches.
            // Use their existing value ABI to keep one copy through Slang.
            // Implicit field kernels also keep those calls outlined for the driver.
            for (name, source) in &mut program_modules {
                if matches!(name.as_str(), "program_dispatch" | "lobe_dispatch" | "hair_dispatch"
                    | "primary_program_dispatch" | "primary_lobe_dispatch" | "primary_hair_dispatch") {
                    source.insert_str(0, "#define VORK_PATH_SLANG_OUTLINE\n");
                }
            }
        }
        // Secondary camera transport already receives CameraPrograms as P.
        // Shadow/probe candidate callbacks still import their shared dispatcher.
        let medium_sources=self.medium.as_ref().is_some_and(|m|m.mesh_sources);
        let program_coverage=secondary && ray_shadows && (medium_sources || full_candidates);
        if let Some(p)=all_programs.filter(|_|program_coverage) {
            let p=casters.unwrap_or_else(|| if !self.connection_transmission && !medium_sources {p.for_coverage()} else {p});
            program_modules.push(("scene_programs".into(),p.code.replace("struct Programs :","struct ScenePrograms :")));
        }
        if program_coverage && all_programs.is_none() {
            program_modules.push(("scene_programs".into(), "import surface; typedef NoPrograms ScenePrograms;".into()));
        }
        if let Some(native)=path_medium {
            if programs.is_none() {program_modules.extend(programs::abi().native_modules());}
            program_modules.extend(native.modules.clone());
            program_modules.push(("path_medium_scene".into(),format!("import frame;\n{}",native.point)));
        }
        let attributes=if main=="decoupled_visibility" && matches!(entry.0,"fs"|"single_fs") {0} else {self.attributes};
        let define = format!("-DVORK_ATTRIBUTES={attributes}");
        // Controls do not produce lighting; only compute consumers read probes.
        let probes = self.probes && entry.1 == "compute";
        // Secondary compute kernels own group 2; decoupled colour shares the
        // raster shadow group and reads the volume after its shadow entries.
        let fibre = self.fibre && main == "decoupled_programs";
        let fibre_binding="-DVORK_FIBRE_BINDING=4";
        let probe_binding = format!("-DVORK_PROBE_BINDING={}", if main == "decoupled_programs" { 9 } else { 0 });
        // Decoupled frame, sampling and record buffers precede probes.
        let probe_register: Option<u32> = if metal && probes {
            match main { "decoupled_programs" => Some(16), _ => None }
        } else {None};
        let denoise=self.denoise && matches!(entry.0,"controls_fs"|"transparent_controls_fs");
        let mut modules = native::SOURCES.to_vec();
        for (name, source) in &program_modules {
            if let Some(module)=modules.iter_mut().find(|(n,_)|*n==name) {*module=(name,source);} else {modules.push((name,source));}
        }
        if let Some(text) = text {
            modules.push((main, text));
        }
        let dependencies = if casters.is_some() {primary} else if secondary {all_programs} else {programs};
        let mut include: Vec<String> = dependencies
            .map_or(&[][..], |p| &p.include[..])
            .iter()
            .map(|d| d.display().to_string())
            .collect();
        if let Some(casters) = casters {
            include.extend(casters.include.iter().map(|p|p.display().to_string()));
            include.sort();
            include.dedup();
        }
        if let Some(environment)=self.camera_environment(inputs) {include.extend(environment.include.iter().map(|p|p.display().to_string()));}
        if let Some(p)=&self.propagation {include.extend(p.include.iter().map(|p|p.display().to_string()));}
        if let Some(camera)=&self.camera {include.extend(camera.include.iter().map(|p|p.display().to_string()));}
        if let Some(native)=path_medium {include.extend(native.includes.iter().map(|p|p.display().to_string()));}
        let query_defines:Vec<_> = if metal && entry.1=="vertex" {
            vec!["-DVORK_MATERIAL_WORDS_REGISTER=t3","-DVORK_FRAME_LIGHTS_REGISTER=t30","-DVORK_FRAME_CLUSTERS_REGISTER=b29","-DVORK_POINT_WORDS_REGISTER=t2"]
        }else{Vec::new()};
        let kernel_module = match main {
            "gi_programs" => "gi_ray",
            "reflections_programs" => "reflections_hits", "probe_programs" => "probe_update",
            _ => "",
        };
        let mut native_registers = if metal {
            crate::forward_variant::hit_kernel_registers(kernel_module,
                main == "probe_programs" || (self.probes && matches!(main,"gi_programs"|"reflections_programs")))
        } else {Vec::new()};
        if metal && matches!(main, "path_raygen"|"path_material"|"path_camera_unit"|"path_environment_unit"|"path_propagation_unit") {
            native_registers=crate::forward_variant::hit_kernel_registers("path",false);
            native_registers.retain(|s| !s.starts_with("-DVORK_MATERIAL_") && !s.starts_with("-DVORK_SHADER_ERRORS_REGISTER="));
            native_registers.extend(crate::forward_variant::material_registers(22));
            native_registers.retain(|s| !s.starts_with("-DVORK_HIT_REGISTER="));
            native_registers.push("-DVORK_HIT_REGISTER=b27".into());
        }
        if let Some(first) = probe_register {
            native_registers.extend(crate::forward_variant::probe_registers(first));
        }
        let args: Vec<&str> = ["-target", target]
            .into_iter()
            .chain(SLANG_FLAGS.iter().copied())
            .chain(flags.iter().copied())
            .chain(native_registers.iter().map(String::as_str))
            .chain(program_coverage.then_some("-DVORK_PROGRAM_COVERAGE"))
            .chain(self.attribute_coverage.then_some("-DVORK_ATTRIBUTE_COVERAGE"))
            .chain(kernel_defines.iter().map(String::as_str))
            .chain(query_defines.iter().copied())

            .chain((ray_shadows || (main=="decoupled_programs" && self.ray_refraction && casters.is_none())).then_some("-DVORK_RAY_BINDINGS"))
            .chain((main=="decoupled_programs" && self.ray_refraction && casters.is_none()).then_some("-DVORK_RAY_REFRACTION"))
            .chain(denoise.then_some("-DVORK_DENOISE"))
            .chain(probes.then_some("-DVORK_PROBES"))
            .chain(fibre.then_some("-DVORK_FIBRE"))
            .chain(fibre.then_some(fibre_binding))
            .chain(probes.then_some(probe_binding.as_str()))
            .chain((self.attributes > 0).then_some(define.as_str()))
            // Metal takes no array as a stage input: stream.slang then declares
            // the attributes after the eighth as separate members.
            .chain((metal && attributes > 8).then_some("-DVORK_STAGE_SCALARS"))
            .chain(include.iter().flat_map(|d| ["-I", d.as_str()]))
            .collect();
        let mut identities=dependencies.map(|p|p.identities.clone()).unwrap_or_default();
        let inputs=dependencies.map(|p|p.inputs.as_slice()).unwrap_or(&[]);
        let selected_inputs;
        let inputs = if let Some(casters) = casters {
            identities.extend(casters.identities.clone());
            selected_inputs = [inputs, casters.inputs.as_slice()].concat();
            selected_inputs.as_slice()
        } else { inputs };
        let combined;
        let inputs = if let Some(camera) = camera.filter(|camera| !camera.inputs.is_empty()) {
            combined = [inputs, camera.inputs.as_slice()].concat();
            combined.as_slice()
        } else { inputs };
        consume(&modules,&args,&identities,inputs,EntryTransforms {
            localize_blends:transport_outlining && !metal,
            // Callable material helpers can otherwise retain a driver call that faults
            // on the first dense-grid lookup (the water table on an L4).
            driver_inline:(entry.1=="callable" || self.field_controls || surface_outlining || transport_outlining || camera_surface_outlining)
                && !metal && (!camera_outlining || camera_surface_outlining && !self.field_controls),
        })
    }

    fn entry_programs(&self, kernel: Option<crate::pipelines::ProgramKernel>, program: Option<u32>, ray_shadows: bool) -> EntryPrograms<'_> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let table = self.table_programs(kernel,ray_shadows);
        let consumers = match kernel {
            Some(ProgramKernel::Decoupled { stage, .. }) => self.camera_consumers.get(&stage),
            _ => None,
        };
        let tag = program.or_else(|| match kernel {
            Some(ProgramKernel::Decoupled {stage: ShadeStage::EvaluateProgram(id), ..}) => Some(id),
            _ => None,
        });
        let primary = consumers.and_then(|c| c.primary.as_deref())
            .or_else(|| tag.and_then(|id| table.map(|p| &p.camera[id as usize - 1])));
        EntryPrograms {table, primary, casters: consumers.and_then(|c| c.casters.as_deref())}
    }

    fn table_programs(&self,kernel:Option<crate::pipelines::ProgramKernel>,ray_shadows:bool)->Option<&programs::Native> {
        // Composition consumes stored closures and explicitly calls NoPrograms.
        // Do not import the scene dispatcher merely to define an unused type.
        if matches!(kernel,Some(crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..})) {return None;}
        if let Some(crate::pipelines::ProgramKernel::Decoupled {stage, ..}) = kernel {
            if let Some(table) = self.camera_consumers.get(&stage).and_then(|c| c.table.as_deref()) { return Some(table); }
        }
        let table=matches!(kernel,Some(crate::pipelines::ProgramKernel::Decoupled {stage,..}) if stage.table());
        self.programs.as_deref().filter(|_|!table || self.transport_programs(ray_shadows))
    }
    fn transport_programs(&self,ray_shadows:bool)->bool {
        self.programs.as_ref().is_some_and(|p|self.ray_refraction || ray_shadows && (p.capabilities.coverage || self.connection_transmission) || self.fibre)
    }


    #[allow(clippy::too_many_arguments)]
    fn entry_key(&self,metal:bool,ray_shadows:bool,msaa:bool,request:&Entry,lookup_only:bool,cache:&dyn Fn(blake3::Hash)->PathBuf,prepared:&PreparedEntries)->anyhow::Result<blake3::Hash> {
        self.with_entry_inputs(metal,ray_shadows,msaa,&request.main,request.text.as_deref(),request.entry,ShaderInputs::General(request.kernel),request.program,|modules,args,identities,inputs,transforms| {
            let compiler=vork_slang::Compiler::discover();
            let identity=if lookup_only {
                // A scheduling lookup never compiles or prepares inputs; it admits the compiler,
                // which runs it only when the store has not seen this toolchain pass.
                // Unknown receipts are cold.
                programs::cached_native_input_identity(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?
                    .context("native entry inputs have not been captured")?
            } else {
                // Registry lookup must validate external imports, too. Reuse the
                // existing resolver receipt; on a cold request capture inputs
                // without generating code or publishing a remembered pipeline.
                let (identity, snapshot)=programs::native_input_identity(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?;
                let artifact = request.artifact_key(metal, transforms, &identity.identity);
                if let Some(snapshot)=snapshot.filter(|_|disk_cache::read(&cache(artifact)).is_none()) {
                    let path=programs::native_input_receipt_path(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?;
                    prepared.lock().unwrap().insert(path,snapshot);
                }
                identity
            };
            if !lookup_only && let Some(inputs) = &self.installed_inputs {
                inputs.lock().unwrap().record(&identity)?;
            }
            Ok(request.artifact_key(metal, transforms, &identity.identity))
        })
    }


}

/// A generated entry is shared by code generation and remembered-key lookup.
struct Entry {
    main:String,
    text:Option<String>,
    entry:(&'static str,&'static str),
    threads:(u32,u32,u32),
    kernel:Option<crate::pipelines::ProgramKernel>,
    program:Option<u32>,
}

impl Entry {
    fn artifact_key(&self, metal: bool, transforms: EntryTransforms, inputs: &[u8]) -> blake3::Hash {
        let threads = if metal { self.threads } else { (0, 0, 0) };
        let mut hash = transforms.prefix(threads);
        hash.update(inputs);
        hash.finalize()
    }
}

enum ComputeModule<'a> {
    Shipped(&'static native::Compiled),
    Surface(&'static native::Compiled, Vec<(&'static str, crate::forward_variant::Capability)>),
    Generated(&'a SlangForward, Entry),
}

fn finish_path_unit(compiler: &vork_slang::Compiler, metal: bool, main: &str, code: Vec<u8>) -> anyhow::Result<Vec<u8>> {
    if !metal && main == "path_material" {
        compiler.compact_large_callable(code)
    } else {
        Ok(code)
    }
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct EntryTransforms {
    pub(crate) localize_blends:bool,
    pub(crate) driver_inline:bool,
}
impl EntryTransforms {
    pub(crate) fn prefix(self,threads:(u32,u32,u32))->blake3::Hasher {
        let mut hash=blake3::Hasher::new();
        hash.update(b"native-entry-transforms-v2");
        hash.update(&[u8::from(self.localize_blends),u8::from(self.driver_inline)]);
        for size in [threads.0,threads.1,threads.2] {hash.update(&size.to_le_bytes());}
        hash
    }
}

type PreparedEntries = Mutex<std::collections::HashMap<PathBuf,vork_slang::PreparedModules>>;

/// A retained capture has the same resolver validation as a disk receipt. It
/// remains usable when persistence is disabled or its receipt was evicted.
fn take_prepared(
    prepared:&PreparedEntries,
    path:&std::path::Path,inputs:&[vork_slang::InputIdentity],
)->Option<vork_slang::PreparedModules> {
    let snapshot=prepared.lock().unwrap().remove(path);
    snapshot.filter(|snapshot| {
        let identity=snapshot.receipt();
        identity.valid() && inputs.iter().all(|input|identity.verify(input).is_ok())
    })
}

impl SlangScene {
    /// Scalar table candidates use the compact UV/alpha record. These inputs
    /// need the full hit resources, including an authored caster off camera.
    pub(crate) fn full_candidate_inputs(&self, program_coverage: bool) -> bool {
        self.connection_transmission || self.attribute_coverage || program_coverage
    }

    /// Match the installed hit and camera payloads to the resource interface of
    /// a shipped surface. Feature specialization happens after this succeeds.
    fn shipped_surface_interface(&self, kernel: crate::pipelines::ProgramKernel, metal: bool, ray_shadows: bool) -> Option<(u32, bool)> {
        use crate::pipelines::ProgramKernel;
        if self.software_raster && matches!(kernel,ProgramKernel::Decoupled {..}) {return None;}
        if self.surface_coverage && matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {..}) {return None;}
        if metal || self.field_controls || self.attributes!=0 || self.aov_count!=0
            || self.camera_environment(ShaderInputs::General(Some(kernel))).is_some() || self.fibre
            || !self.no_shadow_containment || self.connection_transmission && (self.programs.is_some() || !ray_shadows)
            || self.table_programs(Some(kernel),ray_shadows).is_some() {return None;}
        let boundaries=match kernel {ProgramKernel::Decoupled {boundaries,..}=>boundaries,_=>0};
        // Shared transport has no authored medium continuation. Keep those links
        // on their existing runtime path even when the active set fits one slot.
        if boundaries>1 || self.ray_refraction && self.medium.is_some() {return None;}
        // Setup warms refraction with probes. Keep non-probe refraction on its
        // established runtime executable: late-specialized native arithmetic can
        // perturb narrow glass highlights before denoising in that configuration.
        if self.ray_refraction && !self.probes {return None;}
        // Full candidate evaluation reads hit records installed for transmission.
        // No containment alone does not provide those records: an opaque scene
        // can have only compact alpha entries, whose hit address is NO_ALPHA.
        // Caster links force even opaque geometry through the candidate reader.
        let coverage=self.connection_transmission && self.no_shadow_containment && ray_shadows;
        Some((boundaries, coverage))
    }
}

pub(crate) struct SlangForward {
    // Transfer cold registry captures to code generation; dropping a candidate
    // also drops snapshots for entries that will never be built.
    prepared: PreparedEntries,
    device: wgpu::Device,
    metal: bool,
    check_only: bool,
    ray_shadows: bool,
    msaa: bool,
    /// The camera vertex stage, shared by depth and forward (bit-identical depth).
    camera: wgpu::ShaderModule,
    single_depth: [wgpu::ShaderModule; 2],
    masked_depth: OnceLock<wgpu::ShaderModule>,
    hashed_depth: OnceLock<wgpu::ShaderModule>,
    /// Decoupled visibility keys (decoupled_visibility.slang): vertex, double- and
    /// single-sided fragment, the alpha-tested vertex, then transparent draws' fragment lists.
    visibility: [wgpu::ShaderModule; 5],
    masked_visibility: OnceLock<wgpu::ShaderModule>,
    /// Shared geometry vertex stage for fibre captures.
    fibre_vertex: wgpu::ShaderModule,

    authored_coverage: Mutex<std::collections::HashMap<(u32,crate::pipelines::CoverageStage),Arc<OnceLock<wgpu::ShaderModule>>>>,
    fibre: [OnceLock<wgpu::ShaderModule>;crate::fibre_transport::Stage::ALL.len()],
    scene: SlangScene,
    authored_controls: Mutex<std::collections::HashMap<(ForwardKey,u32),Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// The precompiled generic per fragment Stage (Stage::ALL), without and
    /// with hashed coverage (ForwardKey::generic).
    generic: [[OnceLock<wgpu::ShaderModule>; 2]; Stage::ALL.len()],
    /// Disk-cache path for a variant's native code, by its module text.
    cache: Box<dyn Fn(blake3::Hash) -> PathBuf + Send + Sync>,
}

#[derive(Clone, Copy)]
enum ControlFragment {
    Generic(ForwardKey, Option<&'static native::Compiled>),
    Program(ForwardKey, u32),
}

enum GeometryStage<'a> {
    Stream(StreamStage<'a>),
    Shipped(&'static native::Compiled, &'a wgpu::ShaderModule),
    Generated(&'static str, &'static str, &'a OnceLock<wgpu::ShaderModule>),
    Software(&'static str, &'static str, Option<&'a wgpu::ShaderModule>),
    Coverage {program:u32, stage:crate::pipelines::CoverageStage, entry:&'static str},
    Fibre(crate::fibre_transport::Stage),
    Control(ControlFragment),
}

struct StreamStage<'a> {
    main: &'static str,
    entry: &'static str,
    base: &'static native::Compiled,
    module: &'a wgpu::ShaderModule,
}

impl SlangForward {
    pub(crate) fn new(
        r: &crate::Renderer,
        ray_shadows: bool,
        msaa: bool,
        scene: SlangScene,
    ) -> Self {
        let store = r.disk_cache.clone();
        let mut this = Self {
            prepared: Default::default(),
            device: r.device.clone(),
            check_only: r.check_only,
            metal: r.adapter_info.backend == wgpu::Backend::Metal,
            ray_shadows,
            msaa,
            camera: native::shader_module(&r.device, &native::DEPTH_MAIN_VS),
            single_depth: [
                native::shader_module(&r.device, &native::DEPTH_OPAQUE_SINGLE_DEPTH_VS),
                native::shader_module(&r.device, &native::DEPTH_OPAQUE_SINGLE_DEPTH_FS),
            ],
            masked_depth: OnceLock::new(),
            hashed_depth: OnceLock::new(),
            visibility: [
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_VS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_FS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_SINGLE_FS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_MASKED_VS),
                native::shader_module(&r.device, if scene.field_controls {&native::DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS} else {&native::DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS}),
            ],
            masked_visibility: OnceLock::new(),
            fibre_vertex: native::shader_module(&r.device,&native::DEPTH_SHADOW_VS),
            authored_coverage:Default::default(),
            fibre:Default::default(),
            scene,
            authored_controls:Default::default(),
            generic: Default::default(),
            cache: Box::new(move |hash| store.path("slang-variant", 1, hash)),
        };
        let attributes=this.scene.attributes;
        if this.scene.software_raster {
            let compile=|module,entry| this.build_entry(&this.stream_entry(module,entry),false).expect("compile software raster surface").built();
            let camera=compile("depth","main_vs");
            let opaque=compile("depth","software_depth_vs");
            let single=[opaque,compile("depth","software_single_depth_fs")];
            let visibility=[compile("decoupled_visibility","vs"),compile("decoupled_visibility","fs"),compile("decoupled_visibility","single_fs"),compile("decoupled_visibility","masked_vs"),compile("decoupled_visibility","transparent_fragments_fs")];
            this.camera=camera;this.single_depth=single;this.visibility=visibility;
        }
        if attributes > 0 && !this.scene.software_raster {
            let stream = |module, entry| {
                if let Some(shader)=this.stream_shader(module,entry) {
                    native::shader_module(&this.device,shader)
                } else {
                    this.build_entry(&this.stream_entry(module,entry),false).expect("compile scene attribute stream").built()
                }
            };
            let camera=stream("depth","main_vs");
            let fibre_vertex=stream("depth","shadow_vs");
            let masked_vs=stream("decoupled_visibility","masked_vs");
            let transparent_fs=stream("decoupled_visibility",if this.scene.field_controls {"transparent_fragments_fs"} else {"transparent_triangles_fs"});
            this.camera=camera;this.fibre_vertex=fibre_vertex;
            this.visibility[3]=masked_vs;this.visibility[4]=transparent_fs;
        }
        this
    }
    fn generic(&self,key:ForwardKey,shipped:Option<&'static native::Compiled>)->wgpu::ShaderModule {
        self.generic[key.stage as usize][usize::from(key.hashed())].get_or_init(|| {
            if let Some(shader)=shipped {
                native::shader_module(&self.device,shader)
            } else {
                let request=self.control_entry(key,None);
                self.build_entry(&request,false).expect("compile scene attribute controls").built()
            }
        }).clone()
    }

    /// A coverage stage with the scene's programs: masked depth, masked shadow, or
    /// alpha-tested visibility keys (surface.slang program_covers).
    fn coverage_entry(&self, entry: &'static str, program:u32) -> Entry {
        let programs=&self.scene.programs.as_ref().unwrap().camera[program as usize-1];
        let (visibility,ret,body)=match entry {
            "depth_fs" => ("","void","v.primitive=primitive;let s=surface<Unspecialized,Programs>(v,front);if(s.discarded){discard;}"),
            "masked_fs" => ("import decoupled_fragments;","VisibilityOutput","return masked_visibility<Programs>(v,front,primitive);"),
            _ => unreachable!("unsupported coverage entry"),
        };
        let software_depth=self.scene.software_raster && entry=="depth_fs";
        let (visibility,ret,body)=if software_depth {("import software_surface;","float","v=software_surface(v.object,primitive,v.position,floor(v.position.xy)+sample_position,float2(0.));v.primitive=primitive;let s=surface<Unspecialized,Programs>(v,front);if(s.discarded){discard;}return v.position.z;")} else {(visibility,ret,body)};
        let sample=if software_depth {",float2 sample_position:SV_VulkanSamplePosition"} else {""};
        let target=if software_depth {" : SV_Depth"} else if matches!(ret,"void"|"VisibilityOutput") {""} else {" : SV_Target0"};
        let text=format!("import vork_constants;import frame;import stream;import material;import surface;import variant;import vork_shadow_coverage;{visibility}\n{}\n[shader(\"fragment\")] {ret} {entry}(Varying v,bool front:SV_IsFrontFace,uint primitive:SV_PrimitiveID{sample}){target} {{{body}}}",programs.code);
        let text=if self.scene.program_trace {format!("import vork_rays;\n{text}")} else {text};
        Entry {main:"program_depth".into(),text:Some(text),entry:(entry,"fragment"),threads:(0,0,0),kernel:None,program:Some(program)}
    }

    /// Build or probe the same request used by registry and remembered identities.
    fn build_entry(&self,request:&Entry,probe:bool)->anyhow::Result<Lookup<wgpu::ShaderModule>> {
        let (main,text,entry,threads,kernel,program)=(&*request.main,request.text.as_deref(),request.entry,request.threads,request.kernel,request.program);
        let label=entry.0;
        // Authored stages and their effect proofs were validated before this
        // backend link. The check-only renderer cannot execute this module and
        // never writes a native artifact or marks a cache entry as compiled.
        if self.check_only {
            return Ok(if probe { Lookup::Stored } else {
                Lookup::Built(native::module(&self.device, label, None, Some(""), threads))
            });
        }
        let diagnostic=kernel.and_then(crate::pipelines::ProgramKernel::camera_label);
        let label=diagnostic.as_deref().unwrap_or(label);
        self.scene.with_entry_inputs(self.metal,self.ray_shadows,self.msaa,main,text,entry,ShaderInputs::General(kernel),program,|modules,args,identities,inputs,transforms| {
        let compiler=vork_slang::Compiler::discover();
        // Embedded renderer modules and compiler inputs have a shader-only
        // content identity in the store, independent of host builds/devices.
        let artifact = |identity: &[u8]| (self.cache)(request.artifact_key(self.metal, transforms, identity));
        if probe {
            let Some(identity)=programs::cached_native_input_identity(self.cache.as_ref(),&compiler,&modules,main,&[entry],&args,&identities,inputs)? else {return Ok(Lookup::Absent);};
            return Ok(if disk_cache::read(&artifact(&identity.identity)).is_some() {Lookup::Stored} else {Lookup::Absent});
        }
        let receipt_path = programs::native_input_receipt_path(self.cache.as_ref(), &compiler, &modules, main, &[entry], &args, &identities, inputs)?;
        let (identity,prepared)=if let Some(snapshot)=take_prepared(&self.prepared,&receipt_path,inputs) {
            (snapshot.receipt(),Some(snapshot))
        } else {
            programs::native_input_identity(self.cache.as_ref(),&compiler,&modules,main,&[entry],&args,&identities,inputs)?
        };
        let expected = self.scene.installed_inputs.as_ref().map(|_| identity.identity.clone());
        let (code, installed_identity) = programs::native_code(identity, prepared, inputs, &receipt_path, artifact, || compiler.prepare_identified_modules(&modules, main, &[entry], &args, &identities), |prepared| {
            let start = std::time::Instant::now();
            let mut code = prepared.compile()?;
            crate::timing::creation(&self.device,label,"Slang",start.elapsed().as_secs_f64()*1000.,0.);
            if transforms.localize_blends {
                let start = std::time::Instant::now();
                let _event = vork_slang::progress::announce("SPIR-V optimization", label);
                code=compiler.localize_native_blends(&code)?;
                crate::timing::creation(&self.device,label,"SPIR-V optimization",start.elapsed().as_secs_f64()*1000.,0.);
            }
            if transforms.driver_inline {
                vork_slang::spirv::allow_driver_inlining(&mut code)?;
            }
            Ok(code)
        })?;
        if let Some(inputs) = &self.scene.installed_inputs {
            anyhow::ensure!(expected.as_deref() == Some(&installed_identity.identity),
                "native inputs for {label} changed after pipeline lookup; retry the command");
            inputs.lock().unwrap().record(&installed_identity)?;
        }
        Ok(Lookup::Built(if self.metal {
            let source=String::from_utf8(code)?;
            vork_slang::metal_source::validate(&source)?;
            native::module(&self.device, label, None, Some(&source), threads)
        } else {
            native::module(&self.device, label, Some(&code), None, (0, 0, 0))
        }))
        })
    }

    fn camera_shipped(&self,kernel:crate::pipelines::ProgramKernel,table:bool)->Option<&'static native::Compiled> {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        let ProgramKernel::Decoupled {stage,features,boundaries,..}=kernel else {return None;};
        if stage.table()!=table {return None;}
        // Shipped table evaluators cannot walk a transmitting shadow connection
        // or link scene transport. Classification and composition do neither.
        if table && (self.scene.transport_programs(self.ray_shadows) || self.scene.connection_transmission || boundaries>0) {return None;}
        // Shipped camera kernels specialize for triangle-only scenes.
        if self.scene.software_raster || self.scene.field_controls {return None;}
        if self.scene.attributes>crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS as u32
            && !matches!(stage,ShadeStage::Index|ShadeStage::Classify|ShadeStage::Prefix|ShadeStage::Scatter) {return None;}
        // Composition evaluates an environment program along camera rays.
        if self.scene.environment.is_some() && stage==ShadeStage::Compose {return None;}
        // Shipped evaluators read proven World profiles through the retained words.
        // Other domains and coefficient programs still link their transport.
        // Coverage needs the runtime camera payload contract for every producer
        // and consumer, including native specialized evaluators and composition.
        // Shipped camera records carry no AOVs. Classification has no surface
        // payload; every evaluator and consumer of that payload must agree on N.
        if (self.scene.aov_count!=0 || self.scene.surface_coverage) && matches!(stage,ShadeStage::EvaluateOpaque|ShadeStage::Evaluate|ShadeStage::Compose) {return None;}
        let name=match stage {
            ShadeStage::Index=>"index",ShadeStage::Classify=>"classify",ShadeStage::Prefix=>"prefix",ShadeStage::Scatter=>"scatter",
            ShadeStage::EvaluateOpaque=>"evaluate_opaque",ShadeStage::Evaluate=>"evaluate",ShadeStage::EvaluateProgram(_)|ShadeStage::Occupancy|ShadeStage::Indirect=>return None,
            ShadeStage::Compose if features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION!=0=>"combine_diffusion",
            ShadeStage::Compose if self.scene.centroid_composition=>"combine_centroid",
            ShadeStage::Compose if self.scene.no_spatial_lighting=>"combine_unfiltered",
            ShadeStage::Compose=>"combine",
        };
        Some(native::CAMERAS.iter().find(|(m,r,n,_)|*m==u8::from(self.msaa && stage==ShadeStage::Compose) && *r==u8::from(self.ray_shadows) && *n==name).unwrap().3)
    }
    /// Classification/composition are embedded; material evaluation specializes at install.
    fn camera_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<&'static native::Compiled> {
        self.camera_shipped(kernel,false)
    }

    fn surface_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<(&'static native::Compiled,Vec<(&'static str,crate::forward_variant::Capability)>)> {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        use crate::surface_native::SurfaceKernel;
        let (boundaries, coverage) = self.scene.shipped_surface_interface(kernel, self.metal, self.ray_shadows)?;
        let (family,features,ray_shadows,subsurface,emitter_profiles)=match kernel {
            // The existing fixed probe entry owns the unspecialized zero key.
            ProgramKernel::Probes {features:0,..}=>return None,
            ProgramKernel::Gi {features} if self.scene.medium.is_none()=>(SurfaceKernel::Gi,features,false,false,false),
            ProgramKernel::Reflections {features} if self.scene.medium.is_none()=>(SurfaceKernel::Reflections,features,false,false,false),
            ProgramKernel::Probes {features,directional:true} if self.scene.medium.is_none()=>(SurfaceKernel::Directional,features,false,false,false),
            ProgramKernel::Probes {features,directional:false} if self.scene.medium.is_none()=>(SurfaceKernel::Probes,features,false,false,false),
            ProgramKernel::Decoupled {stage:ShadeStage::Evaluate|ShadeStage::EvaluateOpaque,features,subsurface,emitter_profiles,..}=>(SurfaceKernel::Evaluate,features,self.ray_shadows,subsurface,emitter_profiles),
            ProgramKernel::Decoupled {stage:ShadeStage::Indirect,features,subsurface,emitter_profiles,..}
                if self.scene.medium.is_none() && self.scene.probes && self.ray_shadows=>(SurfaceKernel::Indirect,features,self.ray_shadows,subsurface,emitter_profiles),
            ProgramKernel::Decoupled {stage:ShadeStage::Occupancy,features,subsurface,emitter_profiles,boundaries:1}
                if coverage=>(SurfaceKernel::Occupancy,features,self.ray_shadows,subsurface,emitter_profiles),
            _=>return None,
        };
        if subsurface && !self.ray_shadows {return None;}
        let shader=native::SURFACES.iter().find(|(f,r,p,c,b,_)|*f==family && *r==(family.camera() && self.ray_shadows) && *p==self.scene.probes && *c==coverage && *b==boundaries).expect("shipped surface resource interface").5;
        Some((shader,crate::forward_variant::variant_capabilities(features,ray_shadows,subsurface,emitter_profiles)))
    }


    /// Each program owns its evaluation bin, so table slots hold only built-in
    /// materials: table camera stages take the scene's programs only when secondary
    /// transport (ray refraction, program shadow coverage, fibres) can reach one.
    /// Then no table kernel grows with the scene's program count.
    fn camera_entry(&self,kernel:crate::pipelines::ProgramKernel)->Entry {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        if let ProgramKernel::Decoupled {stage,..}=kernel {
            let fixed=match stage {
                ShadeStage::Index=>Some(("index","camera_index")),
                ShadeStage::Classify=>Some(("classify","camera_classify")),
                ShadeStage::Prefix=>Some(("prefix","camera_prefix")),
                ShadeStage::Scatter=>Some(("scatter","camera_scatter")),
                _=>None,
            };
            if let Some((stage,entry))=fixed {
                let source=crate::camera_native::entry_source(stage);
                return Entry {main:"camera_field_classification".into(),text:Some(source),entry:(entry,"compute"),threads:(8,8,1),kernel:Some(kernel),program:None};
            }
        }
        let selection = self.scene.entry_programs(Some(kernel), None, self.ray_shadows);
        let narrow = selection.casters.is_some();
        let camera = selection.camera();
        let code=camera.map_or_else(String::new,|source|source.code.replace("struct Programs :","struct CameraPrograms :"));
        let secondary=selection.table.filter(|_|selection.primary.is_some() && self.scene.ray_refraction && !narrow).map_or_else(String::new,|source|source.code.clone());
        let program=if camera.is_some() {"CameraPrograms"} else {"NoPrograms"};
        let transport=if narrow {"NoPrograms"} else if secondary.is_empty() {program} else {"Programs"};
        let decode_table=!matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::EvaluateProgram(_),..});
        let compose=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..});
        let occupancy=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Occupancy,..});
        let indirect=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Indirect,..});
        let (threads,call)=if occupancy {
            ((8,8,1),format!("prepare_refraction_occupancy<Key,{transport}>(gid);"))
        } else if indirect {
            ((vork_slang::registry::CAMERA_INDIRECT_GROUP,1,1),format!("indirect_material<Key,{program}>(gid);"))
        } else if compose {
            ((8,8,1),"if(camera_config.screen!=0u && camera_config.lit!=0u) {composite_pixel<Key,NoPrograms,CameraTransmittance,3>(gid);} else {shade_pixel<Key,NoPrograms,CameraTransmittance,CameraDiffusion,3>(gid);}".to_owned())
        } else {
            ((vork_slang::registry::CAMERA_BIN_GROUP_WIDTH,1,1),format!("evaluate_material<Key,{program},{decode_table},{transport}>(gid);"))
        };
        let text=format!("import camera_config;import decoupled;import surface;import frame;\n{secondary}\n{code}\n[shader(\"compute\")][numthreads({},{},{})] void decoupled_programs(uint3 gid:SV_DispatchThreadID) {{{call}}}",threads.0,threads.1,threads.2);
        let text={
            let crate::pipelines::ProgramKernel::Decoupled {features,subsurface,emitter_profiles,..}=kernel else {unreachable!("camera program key")};
            crate::forward_variant::variant_module(features,self.ray_shadows,subsurface,emitter_profiles,None,&text)
        };
        Entry {main:"decoupled_programs".into(),text:Some(text),entry:("decoupled_programs","compute"),threads,kernel:Some(kernel),program:None}
    }

    fn fibre_entry(&self,stage:crate::fibre_transport::Stage)->Entry {
        let programs=self.scene.programs.as_ref().expect("fibre entry needs compiled hair programs");
        let entry=stage.entry();
        let body:String=match stage {
            crate::fibre_transport::Stage::Accumulate=>"return fibre_accumulate<Programs>(v,front);".into(),
            crate::fibre_transport::Stage::Near=>"fibre_depth<Programs>(v,front);return uint2(v.object,uint(v.tangent_metadata.y));".into(),
            crate::fibre_transport::Stage::Far=>"fibre_depth<Programs>(v,front);".into(),
        };
        let result=match stage {
            crate::fibre_transport::Stage::Accumulate=>"float4",
            crate::fibre_transport::Stage::Near=>"uint2", _=>"void"};
        let semantic=if result!="void" {":SV_Target0"} else {""};
        let text=format!("import fibre_capture;\n{}\n[shader(\"fragment\")] {result} {entry}(Varying v,bool front:SV_IsFrontFace,uint primitive:SV_PrimitiveID,out float depth:SV_Depth) {semantic} {{v.primitive=primitive;depth=fibre_capture_depth(v);{body}}}",programs.code);
        Entry {main:"fibre_programs".into(),text:Some(text),entry:(entry,"fragment"),threads:(0,0,0),kernel:None,program:None}
    }

    fn control_entry(&self,key:ForwardKey,program:Option<u32>)->Entry {
        let source=program.map(|program|&self.scene.programs.as_ref().unwrap().camera[program as usize-1]);
        Entry {main:if program.is_some() {key.name()} else {"scene_controls".into()},text:Some(key.module_with(source.map(|p|p.code.as_str()))),entry:key.entry(),threads:(0,0,0),kernel:None,program}
    }

    fn generic_shader(&self,stage:Stage,hashed:bool)->Option<&'static native::Compiled> {
        native::CONTROL_GENERICS.iter().find(|&&(a,d,s,h,_)|!self.scene.software_raster && !self.scene.field_controls && a==self.scene.attributes && d==self.scene.denoise && s==stage as usize && h==hashed).map(|v|v.4)
    }

    fn stream_key(&self,main:&str,entry:&'static str,base:&native::Compiled,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        if self.scene.software_raster {
            if entry=="shadow_vs" {Ok(base.input_key(self.metal))}
            else {self.entry_key(&self.stream_entry(main,entry),lookup_only)}
        }
        else if self.scene.attributes==0 {Ok(base.input_key(self.metal))}
        else if let Some(shader)=self.stream_shader(main,entry) {Ok(shader.input_key(self.metal))}
        else {self.entry_key(&self.stream_entry(main,entry),lookup_only)}
    }
    fn camera_vertex(&self) -> StreamStage<'_> {
        StreamStage {main:"depth",entry:"main_vs",base:&native::DEPTH_MAIN_VS,module:&self.camera}
    }
    fn masked_vertex(&self) -> StreamStage<'_> {
        StreamStage {main:"decoupled_visibility",entry:"masked_vs",base:&native::DECOUPLED_VISIBILITY_MASKED_VS,module:&self.visibility[3]}
    }
    fn coverage_stages(&self,stage:crate::pipelines::CoverageStage)->(StreamStage<'_>, &'static str) {
        use crate::pipelines::CoverageStage;
        match stage {
            CoverageStage::Depth=>(self.camera_vertex(),"depth_fs"),
            CoverageStage::Visibility=>(self.masked_vertex(),"masked_fs"),
        }
    }
    fn transparent_fragment(&self)->StreamStage<'_> {
        let (entry,base)=if self.scene.field_controls || self.scene.software_raster {
            ("transparent_fragments_fs",&native::DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS)
        } else {
            ("transparent_triangles_fs",&native::DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS)
        };
        StreamStage {main:"decoupled_visibility",entry,base,module:&self.visibility[4]}
    }
    fn stream_shader(&self,main:&str,entry:&str)->Option<&'static native::Compiled> {
        native::STREAMS.iter().find(|&&(a,m,e,_)|a==self.scene.attributes && m==main && e==entry).map(|v|v.3)
    }

    fn stream_entry(&self,main:&str,entry:&'static str)->Entry {
        Entry {main:main.into(),text:None,entry:(entry,if entry.ends_with("vs") {"vertex"} else {"fragment"}),threads:(0,0,0),kernel:None,program:None}
    }

    fn control_stages(&self,role:Role)->(StreamStage<'_>,ControlFragment) {
        let (stage,features,program)=match role {
            Role::Controls(features)=>(Stage::OpaqueControls,features,None),
            Role::TransparentControls(features)=>(Stage::Controls,features,None),
            Role::ProgramControls {program,features,transparent}=>
                (if transparent {Stage::Controls} else {Stage::OpaqueControls},features,Some(program)),
            _=>unreachable!("expected a controls role"),
        };
        let key=ForwardKey::new(stage,features);
        let fragment=match program {
            Some(program)=>ControlFragment::Program(key,program),
            None=>ControlFragment::Generic(ForwardKey::generic(stage,key.hashed()),self.generic_shader(stage,key.hashed())),
        };
        (self.camera_vertex(),fragment)
    }
    fn control_module(&self,fragment:ControlFragment)->anyhow::Result<wgpu::ShaderModule> {
        match fragment {
            ControlFragment::Generic(key,shipped)=>Ok(self.generic(key,shipped)),
            ControlFragment::Program(key,program)=> {
                let slot=self.authored_controls.lock().unwrap().entry((key,program)).or_default().clone();
                try_init(&slot,||self.build_entry(&self.control_entry(key,Some(program)),false).map(Lookup::built)).cloned()
            }
        }
    }
    fn control_key(&self,fragment:ControlFragment,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        match fragment {
            ControlFragment::Generic(_,Some(shader))=>Ok(shader.input_key(self.metal)),
            ControlFragment::Generic(key,None)=>self.entry_key(&self.control_entry(key,None),lookup_only),
            ControlFragment::Program(key,program)=>self.entry_key(&self.control_entry(key,Some(program)),lookup_only),
        }
    }

    fn geometry_stages(&self,role:Role)->(GeometryStage<'_>,Option<GeometryStage<'_>>) {
        use GeometryStage::*;
        match role {
            Role::OpaqueDepth if self.scene.software_raster=>(
                Software("depth","software_depth_vs",Some(&self.single_depth[0])),Some(Software("depth","software_depth_fs",None))),
            Role::OpaqueDepth=>(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_VS,&self.single_depth[0]),None),
            Role::OpaqueSingleDepth if self.scene.software_raster=>(
                Software("depth","software_depth_vs",Some(&self.single_depth[0])),
                Some(Software("depth","software_single_depth_fs",Some(&self.single_depth[1])))),
            Role::OpaqueSingleDepth=>(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_VS,&self.single_depth[0]),
                Some(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_FS,&self.single_depth[1]))),
            Role::Visibility|Role::VisibilitySingle=> {
                let (entry,shader,module)=if role==Role::Visibility {("fs",&native::DECOUPLED_VISIBILITY_FS,&self.visibility[1])}
                    else {("single_fs",&native::DECOUPLED_VISIBILITY_SINGLE_FS,&self.visibility[2])};
                if self.scene.software_raster {
                    (Software("decoupled_visibility","vs",Some(&self.visibility[0])),Some(Software("decoupled_visibility",entry,Some(module))))
                } else {
                    (Shipped(&native::DECOUPLED_VISIBILITY_VS,&self.visibility[0]),Some(Shipped(shader,module)))
                }
            }
            Role::MaskedDepth {hashed}=>{
                let (entry,module)=if hashed {("hashed_depth_fs",&self.hashed_depth)} else {("depth_fs",&self.masked_depth)};
                (Stream(self.camera_vertex()),Some(Generated("depth",entry,module)))
            }
            Role::VisibilityMasked=>(Stream(self.masked_vertex()),Some(Generated("decoupled_visibility","masked_fs",&self.masked_visibility))),
            Role::TransparentFragments=>(Stream(self.masked_vertex()),Some(Stream(self.transparent_fragment()))),
            Role::ProgramCoverage {program,stage}=> {
                let (vertex,entry)=self.coverage_stages(stage);
                (Stream(vertex),Some(Coverage {program,stage,entry}))
            }
            Role::Fibre(stage)=>(Stream(StreamStage {main:"depth",entry:"shadow_vs",base:&native::DEPTH_SHADOW_VS,module:&self.fibre_vertex}),Some(Fibre(stage))),
            Role::Controls(_)|Role::TransparentControls(_)|Role::ProgramControls {..}=> {
                let (vertex,fragment)=self.control_stages(role);
                (Stream(vertex),Some(Control(fragment)))
            }
        }
    }
    fn geometry_stage_key(&self,stage:GeometryStage<'_>,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        use GeometryStage::*;
        match stage {
            Stream(s)=>self.stream_key(s.main,s.entry,s.base,lookup_only),
            Shipped(shader,_)=>Ok(shader.input_key(self.metal)),
            Generated(main,entry,_)|Software(main,entry,_)=>self.entry_key(&self.stream_entry(main,entry),lookup_only),
            Coverage {program,entry,..}=>self.entry_key(&self.coverage_entry(entry,program),lookup_only),
            Fibre(stage)=>self.entry_key(&self.fibre_entry(stage),lookup_only),
            Control(fragment)=>self.control_key(fragment,lookup_only),
        }
    }
    fn geometry_module(&self,stage:GeometryStage<'_>)->anyhow::Result<wgpu::ShaderModule> {
        use GeometryStage::*;
        match stage {
            Stream(s)=>Ok(s.module.clone()),
            Shipped(_,module)|Software(_,_,Some(module))=>Ok(module.clone()),
            Generated(main,entry,module)=>try_init(module,||self.build_entry(&self.stream_entry(main,entry),false).map(Lookup::built)).cloned(),
            Software(main,entry,None)=>self.build_entry(&self.stream_entry(main,entry),false).map(Lookup::built),
            Coverage {program,stage,entry}=> {
                let slot=self.authored_coverage.lock().unwrap().entry((program,stage)).or_default().clone();
                try_init(&slot,||self.build_entry(&self.coverage_entry(entry,program),false).map(Lookup::built)).cloned()
            }
            Fibre(stage)=>try_init(&self.fibre[stage.index()],||self.build_entry(&self.fibre_entry(stage),false).map(Lookup::built)).cloned(),
            Control(fragment)=>self.control_module(fragment),
        }
    }

}

impl SlangForward {
    pub(crate) fn geometry_input_key(&self,key:GeometryKey,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        let (vertex,fragment)=self.geometry_stages(key.1);
        let mut hash=blake3::Hasher::new();
        hash.update(self.geometry_stage_key(vertex,lookup_only)?.as_bytes());
        if let Some(fragment)=fragment {hash.update(self.geometry_stage_key(fragment,lookup_only)?.as_bytes());}
        Ok(hash.finalize())
    }
    #[cfg(test)]
    pub(crate) fn kernel_input_key(&self,kernel:crate::pipelines::ProgramKernel,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        self.compute_program(kernel).input_key(lookup_only)
    }
    pub(crate) fn modules(&self, key: GeometryKey) -> anyhow::Result<[wgpu::ShaderModule; 2]> {
        let (vertex,fragment)=self.geometry_stages(key.1);
        let vertex=self.geometry_module(vertex)?;
        // The pipeline builder ignores the second slot for position-only depth.
        let fragment=match fragment {Some(stage)=>self.geometry_module(stage)?,None=>vertex.clone()};
        Ok([vertex,fragment])
    }
    pub(crate) fn camera_generic(&self, kernel: crate::pipelines::ProgramKernel) -> Option<&'static native::Compiled> {
        self.camera_shipped(kernel,true)
    }
    pub(crate) fn kernel_stored(&self, kernel: crate::pipelines::ProgramKernel) -> anyhow::Result<bool> {
        Ok(!matches!(self.compute_program(kernel).lookup(true)?, Lookup::Absent))
    }
    pub(crate) fn constants(&self, key: GeometryKey) -> Vec<(&'static str, f64)> {
        match key.1 {
            Role::Fibre(_) | Role::ProgramCoverage {..} => Vec::new(),

            Role::OpaqueDepth
            | Role::OpaqueSingleDepth
            | Role::Visibility
            | Role::VisibilitySingle
            | Role::VisibilityMasked
            | Role::TransparentFragments
            | Role::MaskedDepth {..}
            | Role::ProgramControls {..}
            | Role::Controls(_)
            | Role::TransparentControls(_) => Vec::new(),
        }
    }
}

impl SlangForward {
    fn probe_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<&'static native::Compiled> {
        if let crate::pipelines::ProgramKernel::Probes {features:0,directional}=kernel
            && self.scene.programs.is_none() && self.scene.medium.is_none() && self.scene.attributes==0 {
            Some(if directional {&native::PROBE_UPDATE_DIRECTIONAL_TRACE} else {&native::PROBE_UPDATE_TRACE})
        } else {None}
    }

    fn hit_entry(&self,kernel:crate::pipelines::ProgramKernel)->Entry {
        use crate::pipelines::ProgramKernel;
        let (native, module, entry, kernel_call) = match kernel {
            ProgramKernel::Gi { .. } => (Some(&native::GI_RAY_COMPUTE), "gi_ray", "gi_programs", "gi_pixel<Key,"),
            ProgramKernel::Reflections { .. } => (Some(&native::REFLECTIONS_HITS_COMPUTE), "reflections_hits", "reflections_programs", "reflections_pixel<Key,"),
            ProgramKernel::Probes {directional,..} => if directional {
                (Some(&native::PROBE_UPDATE_DIRECTIONAL_TRACE),"probe_update","probe_programs","probe_directional_trace<Key,")
            } else {(Some(&native::PROBE_UPDATE_TRACE),"probe_update","probe_programs","probe_trace<Key,")},
            ProgramKernel::Decoupled {..} => unreachable!("camera kernel handled above"),
        };
        // Programs or named attributes (VORK_ATTRIBUTES) need a per-scene compile;
        // every other kernel but the probe update (precompiled with VORK_PROBES)
        // is specialized to the scene's features.
        let (program, code) = self.scene.programs.as_deref().map_or(("NoPrograms", ""), |p| ("Programs", p.code.as_str()));
        // The registered kernel's threadgroup, on both native targets.
        let threads = native.map_or((8,8,1),|n|n.threads);
        let (parameters, arguments) = match kernel {
            ProgramKernel::Probes { .. } => ("uint3 group:SV_GroupID,uint thread:SV_GroupIndex", "group,thread"),
            _ => ("uint3 gid:SV_DispatchThreadID", "gid"),
        };
        let type_arguments = program;
        let text = format!(
            "// Generated by slang_forward.rs: {module} with the scene's programs and attributes at ray hits.\n\
             import vork_constants;\nimport {module};\nimport surface;\nimport frame;\n{code}\
             [shader(\"compute\")]\n[numthreads({},{},{})]\n\
             void {entry}({parameters}) {{{kernel_call}{type_arguments}>({arguments});}}\n",
            threads.0, threads.1, threads.2
        );
        let specialization = match kernel {
            ProgramKernel::Reflections { features } | ProgramKernel::Gi { features } | ProgramKernel::Probes {features,..} => Some((features, false, false)),

            _ => None,
        };
        let text = if let Some((features, emitter_profiles, ray_shadows)) = specialization {
            crate::forward_variant::variant_module(features, ray_shadows, false, emitter_profiles, None, &text)
        } else { text };
        Entry {main:entry.into(),text:Some(text),entry:(entry,"compute"),threads,kernel:Some(kernel),program:None}
    }

    fn entry_key(&self,request:&Entry,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        self.scene.entry_key(self.metal,self.ray_shadows,self.msaa,request,lookup_only,self.cache.as_ref(),&self.prepared)
    }

    pub(crate) fn compute_program(&self, kernel: crate::pipelines::ProgramKernel) -> ComputeProgram<'_> {
        use crate::pipelines::ProgramKernel;
        let module = if let Some((shader, capabilities)) = self.surface_fixed(kernel) {
            ComputeModule::Surface(shader, capabilities)
        } else if let Some(shader) = self.camera_fixed(kernel)
            .or_else(|| self.probe_fixed(kernel)) {
            ComputeModule::Shipped(shader)
        } else {
            ComputeModule::Generated(self, match kernel {
                ProgramKernel::Decoupled { .. } => self.camera_entry(kernel),
                _ => self.hit_entry(kernel),
            })
        };
        ComputeProgram { metal: self.metal, device: &self.device, module }
    }
}

pub(crate) struct ComputeProgram<'a> {
    metal: bool,
    device: &'a wgpu::Device,
    module: ComputeModule<'a>,
}

impl<'a> ComputeProgram<'a> {
    pub(crate) fn shipped(r: &'a crate::Renderer, shader: &'static native::Compiled) -> Self {
        Self { metal: r.adapter_info.backend == wgpu::Backend::Metal, device: &r.device,
            module: ComputeModule::Shipped(shader) }
    }
    pub(crate) fn input_key(&self, lookup_only: bool) -> anyhow::Result<blake3::Hash> {
        match &self.module {
            ComputeModule::Shipped(shader) => Ok(shader.input_key(self.metal)),
            ComputeModule::Surface(shader, capabilities) => {
                let mut hash = blake3::Hasher::new();
                hash.update(shader.input_key(self.metal).as_bytes());
                hash.update(format!("{capabilities:?}").as_bytes());
                hash.update(b"surface-specialization-driver-inline-v1");
                Ok(hash.finalize())
            }
            ComputeModule::Generated(shader, request) => shader.entry_key(request, lookup_only),
        }
    }

    pub(crate) fn build(&self) -> anyhow::Result<(wgpu::ShaderModule, &'static str)> {
        Ok(self.lookup(false)?.built())
    }

    fn lookup(&self, probe: bool) -> anyhow::Result<Lookup<(wgpu::ShaderModule, &'static str)>> {
        Ok(match &self.module {
            ComputeModule::Generated(shader, request) => shader.build_entry(request, probe)?.map(|module| (module, request.entry.0)),
            _ if probe => Lookup::Stored,
            ComputeModule::Shipped(shader) => Lookup::Built((native::shader_module(self.device, shader), shader.entry)),
            ComputeModule::Surface(shader, capabilities) => {
                Lookup::Built((native::surface_module(self.device, shader, capabilities)?, shader.entry))
            }
        })
    }
}

/// A module request's result: built, or (probing) whether the store holds it.
pub(crate) enum Lookup<T> { Absent, Stored, Built(T) }
impl<T> Lookup<T> {
    fn built(self) -> T {
        match self { Self::Built(value) => value, _ => unreachable!("a compile request builds") }
    }
    fn map<U>(self, f: impl FnOnce(T) -> U) -> Lookup<U> {
        match self { Self::Built(value) => Lookup::Built(f(value)), Self::Stored => Lookup::Stored, Self::Absent => Lookup::Absent }
    }
}

pub(crate) use vork_slang::spirv::allow_driver_inlining;

#[cfg(test)]
mod tests {
    use super::*;

    /// Install-only measurement on wgpu's no-op backend: no GPU or frame work.
    #[test]
    #[ignore = "CPU shader install benchmark; set VORK_INSTALL_SCENES to a JSON array of scene paths"]
    fn cpu_shader_install_measurement() -> anyhow::Result<()> {
        let paths:Vec<PathBuf>=serde_json::from_str(&std::env::var("VORK_INSTALL_SCENES")?)?;
        let profile=std::env::var("VORK_INSTALL_PROFILE").unwrap_or_else(|_|"std/draft".into());
        let settings=vork_scene::Profile::load(&profile)?.resolve(&Default::default())?;
        let kind=std::env::var("VORK_INSTALL_KIND").unwrap_or_else(|_|"still".into());
        let renderer=pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, true))?;
        for path in paths {
            let mut scene=crate::load_with_settings(&path,settings.clone(),&profile,None)?;
            let options=match kind.as_str() {
                "still"=>crate::shot::install_plan(&renderer,&mut scene,None,
                    crate::ReadbackOutputs {color:true,..Default::default()},true,false,&[],vork_time::Request::Numeric(2.5),Default::default())?.options,
                "check"=>crate::InstallOptions {variants:crate::pipelines::VariantCompile::Setup,..Default::default()},
                _=>anyhow::bail!("VORK_INSTALL_KIND must be still or check"),
            };
            let creations=crate::timing::creations(&renderer.device).len();
            let start=std::time::Instant::now();
            let installed=renderer.install_with_options(scene,path.parent().unwrap_or(std::path::Path::new(".")),
                options)?;
            let (passes,truncated)=vork_slang::progress::passes(start,std::time::Instant::now());
            anyhow::ensure!(!truncated,"install compiler timeline truncated");
            let frontend=passes.iter().filter(|(kind,_,_)|*kind==vork_slang::progress::Pass::FrontEnd).count();
            let codegen=passes.len()-frontend;
            let busy=|pass|passes.iter().filter(|(kind,_,_)|*kind==pass).map(|(_,start,end)|(*end-*start).as_secs_f64()*1000.).sum::<f64>();
            println!("CPU_INSTALL {}",serde_json::json!({"scene":path,"kind":kind,"install_ms":installed.install_time.as_secs_f64()*1000.,"pipeline_ms":installed.pipeline_ms,"frontend_passes":frontend,"codegen_passes":codegen,"frontend_busy_ms":busy(vork_slang::progress::Pass::FrontEnd),"codegen_busy_ms":busy(vork_slang::progress::Pass::CodeGeneration),"shader_creation":crate::timing::creations(&renderer.device).into_iter().skip(creations).collect::<Vec<_>>()}));
        }
        Ok(())
    }

    /// Metal refuses an array as a vertex attribute or a fragment varying. A
    /// scene with more than eight named attributes (a Gaussian capture with SH
    /// degree 2 or 3 binds 9 or 16) failed to create its raster stream modules.
    #[test]
    fn metal_stage_inputs_past_eight_attributes_are_not_arrays() -> anyhow::Result<()> {
        for attributes in [9,16,19] {
            let scene=SlangScene {attributes,..Default::default()};
            for entry in [("main_vs","vertex"),("shadow_vs","vertex"),("depth_fs","fragment")] {
                let code=scene.with_entry_inputs(true,false,false,"depth",None,entry,ShaderInputs::General(None),None,|modules,args,_,_,_| {
                    assert!(args.contains(&"-DVORK_STAGE_SCALARS"),"{args:?}");
                    vork_slang::Compiler::discover().compile_modules(modules,"depth",&[entry],args)
                })?;
                let source=String::from_utf8(code)?;
                vork_slang::metal_source::validate(&source)?;
                for line in source.lines().filter(|line|line.contains("[[attribute(") || line.contains("[[user(")) {
                    assert!(!line.contains("array<"),"{attributes} attributes, {}: {line}",entry.0);
                }
                if entry.0=="main_vs" {
                    let varyings=source.lines().filter(|line|line.contains("[[user(VARYING_ATTRIBUTE")).count();
                    assert_eq!(varyings,attributes as usize,"one varying per named attribute");
                }
            }
            let (vulkan,_)=scene.test_entry_inputs("depth",("main_vs","vertex"),None);
            assert!(!vulkan.iter().any(|arg|arg=="-DVORK_STAGE_SCALARS"),"{vulkan:?}");
        }
        let (eight,_)=SlangScene {attributes:8,..Default::default()}.test_entry_inputs("depth",("main_vs","vertex"),None);
        assert!(!eight.iter().any(|arg|arg=="-DVORK_STAGE_SCALARS"));
        Ok(())
    }

    #[test]
    fn emitted_material_callables_have_no_dynamic_payload_chains() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/fixtures/path-callables.json");
        let scene = crate::load_scene_document(&path)?;
        let instance = programs::instance(&scene, "probe")?.context("fixture material")?;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, true))?;
        let programs = programs::install(&renderer, &scene,
            std::iter::once(("probe", &instance)), path.parent().unwrap())?
            .context("fixture programs")?;
        assert_eq!(programs.callable_slots(), vec![[1, 2, 3]],
            "surface plus coverage, emission and lit");
        let compiler = vork_slang::Compiler::discover();
        let (_, units) = programs.path_stages(None)?;
        for unit in units {
            let unit = unit.context("generated callable")?;
            let source = crate::forward_variant::variant_module(0, false, false, true, None, &unit.code);
            let material = SlangScene {
                programs: Some(Arc::new(unit)),
                hit_attribute_table: true,
                gaussians: true,
                mesh_surface_calls: true,
                ..Default::default()
            };
            let entry = ("path_material", "callable");
            let bytes = material.with_entry_inputs(false, true, false, "path_material",
                Some(&source), entry, ShaderInputs::General(None), None, |modules, args, _, _, _| {
                    let mut args = args.to_vec();
                    args.extend(["-profile", "spirv_1_5"]);
                    compiler.compile_modules(modules, "path_material", &[entry], &args)
                })?;
            let bytes = compiler.compact_large_callable(bytes)?;
            vork_slang::spirv::check_shader_shape(&bytes)?;
        }
        let scene = SlangScene::queued_mesh();
        // Release preparation uses a no-op device. Select the compiler target
        // explicitly so both shader interfaces are exercised on either host.
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        for mode in [8, 26] {
            let stages = scene.path_stage_code(&renderer, &programs, mode, false, None)?;
            let raygen = stages.first().context("missing lit raygen")?;
            vork_slang::spirv::check_shader_shape(&raygen.bytes)
                .with_context(|| format!("lit raygen mode {mode}"))?;
        }
        // Metal dispatches through a visible-function table with whole-value
        // payloads. The emitted hooks describe that callable interface.
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        for mode in [8, 26] {
            let stages = scene.path_stage_code(&renderer, &programs, mode, false, None)
                .with_context(|| format!("Metal lit stage mode {mode}"))?;
            let (caller, units) = stages.split_first().context("missing Metal lit stage")?;
            let source = std::str::from_utf8(&caller.bytes)?;
            vork_slang::metal_source::validate(source)?;
            for hook in ["[[kernel]] void path_raygen(", "[[buffer(30)]]", "vork_metal_call("] {
                assert!(source.contains(hook), "Metal lit stage mode {mode} missing {hook}");
            }
            assert_eq!(units.len(), programs.callable_count() as usize);
            for (slot, unit) in units.iter().enumerate() {
                let source = std::str::from_utf8(&unit.bytes)?;
                vork_slang::metal_source::validate(source)?;
                for hook in ["[[kernel]] void path_material(", "[[buffer(29)]]",
                    "vork_load_payload(", "vork_store_payload("] {
                    assert!(source.contains(hook), "Metal lit stage mode {mode}, callable {slot} missing {hook}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn driver_inlining_clears_only_dont_inline() {
        let words = [0x07230203u32, 0x00010500, 0, 32, 0,
            (5 << 16) | 54, 1, 2, 0xe, 3, (1 << 16) | 56,
            (3 << 16) | 71, 2, 42]; // Preserve NoContraction decorations.
        let mut code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        allow_driver_inlining(&mut code).unwrap();
        let mut expected = words;
        expected[8] = 0xc; // Preserve Pure and Const; remove only DontInline.
        assert_eq!(code, expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        for tail in [vec![0u32], vec![(5 << 16) | 54, 1]] {
            let mut bad: Vec<u8> = words[..5].iter().copied().chain(tail).flat_map(u32::to_le_bytes).collect();
            assert!(allow_driver_inlining(&mut bad).is_err());
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn camera_profile_follows_installed_transport() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let kernel=crate::pipelines::ProgramKernel::Decoupled {
            stage:crate::pipelines::ShadeStage::Classify, features:0,
            subsurface:false, emitter_profiles:false, boundaries:0,
        };
        for rays in [false,true] {
            let shader=SlangForward::new(&r,rays,false,SlangScene::default());
            assert_eq!(shader.camera_fixed(kernel).unwrap().name,
                format!("camera_0_{}_classify",u8::from(rays)));
        }
        Ok(())
    }

}


impl SlangScene {
    pub(crate) fn queued_mesh() -> Self {
        static CAMERA: std::sync::LazyLock<Arc<crate::camera_program::Native>> = std::sync::LazyLock::new(|| {
            let (_, modules): (String, Vec<(String,String)>) = serde_json::from_str(
                include_str!(concat!(env!("OUT_DIR"), "/camera-modules.json"))
            ).expect("build-generated standard camera modules");
            Arc::new(crate::camera_program::Native {modules,standard_camera:true,..Default::default()})
        });
        Self { mesh_surface_calls:true, gaussians:true, no_points:false, attributes:0, hit_attribute_table:true, aov_count:0,
            surface_coverage:true, attribute_coverage:true, connection_transmission:true,
            batch_shadow_domains:true, shadow_capacity:4, camera:Some(CAMERA.clone()),..Default::default() }
    }

    /// A fixed stage with this prefix indexes ordinary material units in
    /// Programs order. Additional callables belong to the stage itself.
    pub(crate) fn stage_has_material_table(mode: u32) -> bool {
        matches!(mode,0|2|3|8|12|13|14|22|26|27|30|32|34|35|37..=39|46|47|49..=54|crate::passes::path::MEDIUM_FIRST_OUTPUTS)
    }

    pub(crate) fn stage_specializes_film(mode: u32) -> bool {
        matches!(mode, 0 | 12)
    }

    /// Build the path stages from the same installed proofs and resource ABI as compute.
    pub(crate) fn path_stage_code(&self, r: &crate::Renderer, programs: &programs::Programs, mode:u32, flight:bool, retained: Option<(&[crate::passes::path::StageCode], &[usize])>) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        // A resumed lit hook supplies its own closure after the surface proof.
        let no_film = Self::stage_specializes_film(mode) && self.no_film && !programs.has_lit();
        let medium_first_outputs = mode == crate::passes::path::MEDIUM_FIRST_OUTPUTS;
        let mode = if medium_first_outputs { 30 } else { mode };
        let material_stage = Self::stage_has_material_table(mode);
        let mut scene=Self::queued_mesh();
        let mut medium_bounds = None;
        let units={
            scene.mesh_surface_calls = true;
            let requested = if material_stage {retained.map(|(_, slots)| slots)} else {Some(&[][..])};
            let (mut shell,mut units)=programs.path_stages(requested)?;
            if matches!(mode,25|30) {
                shell.modules.push(("hair_lighting".into(), include_str!("../shaders/programs/hair_lighting.slang").into()));
            }
            if matches!(mode,32|34|35|49|50|53|54) {
                medium_bounds = Some(1); // One bounded component is cached locally.
                let payload="import vork_medium_point; public struct MediumCall { public float3 position; public float3 local_position; public uint base; public float wavelength; public MediumSample sample; };";
                shell.modules.push(("medium_call".into(),payload.into()));
                if let Some(native)=&self.medium {
                    for ((name,source),entry) in native.modules.iter().zip(&native.point_entries) {
                        let mut unit=shell.clone();
                        unit.include.extend(native.includes.clone());
                        unit.modules.push((name.clone(),source.clone()));
                        unit.code=format!("import medium_call; import vork_medium_point; import frame; import vork; import material; import {name}; [shader(\"callable\")] void path_material(inout MediumCall data) {{let m={entry}(data.local_position,frame.scene.x,data.base,data.position,data.wavelength);data.sample=MediumSample(m.absorption,m.scattering,m.emission,m.anisotropy);}}");
                        units.push(Some(unit));
                    }
                }
                scene.medium=Some(Arc::new(crate::medium::Native {
                    point:include_str!("passes/path_medium_binding.slang").into(),world_only:true,opaque_views:false,local_lights:true,punctual_lights:true,..Default::default()
                }));
            }
            scene.programs=Some(Arc::new(shell));
            units
        };
        let inline_flight = matches!(mode, 46 | 52) && self.propagation.is_some();
        if inline_flight {
            scene.propagation = self.propagation.clone();
            scene.revision_files = self.revision_files.clone();
            scene.installed_inputs = self.installed_inputs.clone();
        }
        scene.queued=true;
        let entry={
            match mode {
                0=>"shade_opaque<Programs>(DispatchRaysIndex())", 1=>"admit_camera(DispatchRaysIndex())", 2=>"closest_hit<Programs,false>(DispatchRaysIndex())", 46|49=>"closest_hit<Programs,true>(DispatchRaysIndex())",
                3=>"shadow_trace<Programs>(DispatchRaysIndex())", 47|50=>"propagated_shadow<Programs>(DispatchRaysIndex())",
                51|53=>"propagated_light<Programs,true>(DispatchRaysIndex())", 52|54=>"propagated_light<Programs,false>(DispatchRaysIndex())", 4=>"shade_miss(DispatchRaysIndex())", 5=>"finish_opaque(DispatchRaysIndex())",
                6=>"reset_all(DispatchRaysIndex(), DispatchRaysDimensions().x)",
                9=>"resolve_vertex(DispatchRaysIndex())", 10=>"prefix_regions(DispatchRaysIndex())", 11=>"scatter_material_ids(DispatchRaysIndex())", 12=>"shade_shadow<Programs>(DispatchRaysIndex())", 13=>"camera_boundary<Programs>(DispatchRaysIndex())",
                14=>"prepare_boundary<Programs>(DispatchRaysIndex())",15=>"commit_boundary(DispatchRaysIndex())",16=>"attenuate_connection(DispatchRaysIndex())",17=>"walk_subsurface<SubsurfaceSegments>(DispatchRaysIndex())",48=>"walk_subsurface<StagedSubsurfaceSegments>(DispatchRaysIndex())", 22=>"shade_sampled_source<Programs>(DispatchRaysIndex())",
                23=>"adaptive_admission(DispatchRaysIndex())", 24=>"adaptive_moments(DispatchRaysIndex())", 25=>"hair_response(DispatchRaysIndex())", 7=>"publish_sample(DispatchRaysIndex())", 8|26=>"resolve_lit<Programs>(DispatchRaysIndex())", 27=>"shade_opaque_endpoint<Programs>(DispatchRaysIndex())",30 if medium_first_outputs=>"first_hit_outputs<Programs,true>(DispatchRaysIndex())",30=>"first_hit_outputs<Programs,false>(DispatchRaysIndex())",31=>"admit_catcher_reference(DispatchRaysIndex())",18=>"resolve_catcher_film(DispatchRaysIndex())", 32=>"integrate_medium<Programs>(DispatchRaysIndex())",34=>"medium_connection(DispatchRaysIndex())",35=>"medium_light_sources<Programs>(DispatchRaysIndex())",36=>"resolve_segment_light(DispatchRaysIndex())", 37=>"merge_field_crossings<Programs>(DispatchRaysIndex())",38=>"sample_field_source<Programs>(DispatchRaysIndex())",39=>"trace_field_blockers<Programs>(DispatchRaysIndex())",41=>"measure_slab(DispatchRaysIndex())",42=>"weight_vertex_arrivals(DispatchRaysIndex())",43=>"weight_miss_arrivals(DispatchRaysIndex())",44=>"measure_surface_optics(DispatchRaysIndex())", _=>unreachable!(),
            }.to_string()
        };
        let stage_source = include_str!("passes/path_stages.slang");
        let medium_sensor=mode==32 && self.camera.as_ref().is_some_and(|camera| camera.sensor);
        let mut invocation="catcher_without_cg=catcher_pass(); catcher_enabled=has_catcher_film();".to_owned();
        if matches!(mode,49|51..=54) && self.camera.as_ref().is_some_and(|camera| camera.sensor) {
            invocation.push_str("path_camera_callable_base=path_settings.authored_flight.y+1u;");
        } else if medium_sensor {
            invocation.push_str("path_camera_callable_base=material_words[frame.medium.x+17u];");
        }
        let metal=r.adapter_info.backend==wgpu::Backend::Metal;
        let group_width = crate::passes::path::GROUP_WIDTH;
        // The indirect dimension kernel and stage entry use the same grid. Keep the source
        // portable between release preparation and real Metal devices.
        let group_row = if metal {
            wgpu::Limits::default().max_compute_workgroups_per_dimension
                .min(r.device.limits().max_compute_workgroups_per_dimension)
        } else { 1 };
        let wrapper=if metal {
            let entry=entry.replace("DispatchRaysIndex()", "id").replace("DispatchRaysDimensions().x", "path_settings.metal_dispatch.y");
            let bound=match mode {
                1=>"((asuint(path_settings.adaptive.w)&1u)!=0u && path_settings.pool.y==1u ? path_pixels[header(path_settings.pool.w*round_words+3u)] : path_settings.metal_dispatch.z)".to_owned(),7=>"path_image_size().x".to_owned(),23=>"path_settings.metal_dispatch.z".to_owned(),31=>"path_pixels[45]".to_owned(),6=>"path_settings.metal_dispatch.y".to_owned(),
                _=>{
                    use crate::passes::path::queue_word;
                    let alternate=match mode {0=>Some(19),38=>Some(40),44=>Some(45),_=>None};
                    let word=alternate.map_or_else(||queue_word(mode).to_string(),|other|format!("(path_settings.propagation.z=={other}u ? {}u : {}u)",queue_word(other),queue_word(mode)));
                    format!("path_pixels[header({word})]")
                }
            };
            let flatten = if matches!(mode, 1 | 31) { "if(id.x>=path_settings.metal_dispatch.z) return; if(path_settings.propagation.z==31u || ((asuint(path_settings.adaptive.w)&1u)!=0u && path_settings.pool.y==1u)) id.x+=id.y*path_settings.metal_dispatch.z;" } else if matches!(mode, 6 | 7 | 23) { "" } else { "id.x += id.y * group_row * group_width;" };
            format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ {flatten} if(id.x < {bound}) {{ {invocation} {entry}; }} }}")
        } else { format!("[shader(\"raygeneration\")] void path_raygen() {{ {invocation} {entry}; }}") };
        let body=format!("import vork_constants; import staged_transport; import frame; import variant;\n{}\nstatic const uint group_width = {group_width}u, group_row = {group_row}u;\n{stage_source}\n{wrapper}",scene.programs.as_ref().context("missing surface programs")?.code);
        let raygen=body;
        let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
        let compile=|scene:&Self, inputs, main:&str, entry, source:&str| {
            let code = scene.with_entry_inputs(metal, true,false,main,Some(source),entry,inputs,None,|modules,args,ids,inputs,transforms| {
                let compiler=vork_slang::Compiler::discover();
                let cache=|hash|r.disk_cache.path("path-stage",if main=="path_material" {2} else {1},hash);
                let mut args=args.to_vec();
                if !metal {args.extend(["-profile","spirv_1_5"]);}
                if main=="path_raygen" && no_film {
                    args.push("-DVORK_NO_FILM");
                }
                if main=="path_raygen" && inline_flight {
                    args.push("-DVORK_INLINE_FLIGHT");
                }
                if main=="path_raygen" && flight {
                    args.push("-DVORK_STAGED_PROPAGATION");
                }
                if main=="path_raygen" && (inline_flight || matches!(mode,51..=54)) {
                    args.extend(["-DVORK_STAGED_FLIGHT","-DVORK_PROPAGATION"]);
                }
                let mut staged_modules;
                let modules = if !metal {
                    static BINDINGS: std::sync::LazyLock<String> = std::sync::LazyLock::new(||
                        crate::binding_abi::material_source_for(true));
                    staged_modules = modules.to_vec();
                    let bindings = staged_modules.iter_mut().find(|(name, _)| *name == "material_bindings")
                        .context("missing staged material binding declarations")?;
                    bindings.1 = BINDINGS.as_str();
                    staged_modules.as_slice()
                } else { modules };
                let entries=[entry];
                // Fixed stages with exclusively embedded imports can ship in the
                // release bundle. The target flags and full module graph are the key.
                if main == "path_raygen" && !args.contains(&"-I") && inputs.is_empty() {
                    let mut hash = transforms.prefix((0,0,0));
                    for part in args.iter().copied().chain(modules.iter().flat_map(|&(name, text)| [name, text])) {
                        hash.update(&(part.len() as u64).to_le_bytes());
                        hash.update(part.as_bytes());
                    }
                    let path = r.disk_cache.path("path-engine", 1, hash.finalize());
                    if let Some(bytes) = crate::disk_cache::read(&path) { return Ok(bytes.into()); }
                    let start = std::time::Instant::now();
                    let mut bytes = compiler.compile_modules(modules, main, &entries, &args)?;
                    if transforms.localize_blends { bytes = compiler.localize_native_blends(&bytes)?; }
                    if transforms.driver_inline {
                        vork_slang::spirv::allow_driver_inlining(&mut bytes)?;
                    }
                    let _ = crate::disk_cache::write(&path, &bytes);
                    if trace_libraries {
                        eprintln!("path stage build {main} {:.3}s", start.elapsed().as_secs_f64());
                    }
                    return Ok(bytes.into());
                }
                let receipt=programs::native_input_receipt_path(&cache,&compiler,modules,main,&entries,&args,ids,inputs)?;
                // A receipt names one input request. Concurrent scene installs may share it.
                static FLIGHTS:std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<std::path::PathBuf,std::sync::Weak<std::sync::Mutex<()>>>>>=std::sync::LazyLock::new(Default::default);
                let flight={
                    let mut flights=FLIGHTS.lock().unwrap();
                    flights.retain(|_,slot|slot.strong_count()>0);
                    if let Some(slot)=flights.get(&receipt).and_then(|slot|slot.upgrade()) {slot} else {
                        let slot=Arc::new(std::sync::Mutex::new(()));
                        flights.insert(receipt.clone(),Arc::downgrade(&slot));
                        slot
                    }
                };
                let _flight=flight.lock().unwrap();
                let started=std::time::Instant::now();
                let (identity,prepared)=programs::native_input_identity(&cache,&compiler,modules,main,&entries,&args,ids,inputs)?;
                let (bytes,input)=programs::native_code(identity,prepared,inputs,&receipt,|identity| {
                    let mut hash=transforms.prefix((0,0,0)); hash.update(identity); cache(hash.finalize())
                },||compiler.prepare_identified_modules(modules,main,&entries,&args,ids),|p|{
                    let mut bytes=p.compile()?;
                    if trace_libraries {
                        eprintln!("path stage build {main} {:.3}s", started.elapsed().as_secs_f64());
                    }
                    if transforms.localize_blends {bytes=compiler.localize_native_blends(&bytes)?;}
                    if transforms.driver_inline {vork_slang::spirv::allow_driver_inlining(&mut bytes)?;}
                    finish_path_unit(&compiler, metal, main, bytes)
                })?;
                if let Some(installed)=&scene.installed_inputs {installed.lock().unwrap().record(&input)?;}
                anyhow::Ok(crate::passes::path::StageCode::from(bytes))
            })?;
            if r.release_preparation && !metal {
                vork_slang::spirv::check_shader_shape(&code.bytes)
                    .with_context(|| format!("stage {mode} {main} {}", code.digest))?;
            }
            anyhow::Ok(code)
        };
        let slots: Vec<_> = (0..=if material_stage {units.len()} else {0}).collect();
        let compile_unit = |material:&Self,inputs,main:&str,source:&str| {
            if metal {
                let begin=source.find("[shader(\"callable\")] void path_material(inout ").context("missing material entry")?;
                let signature=&source[begin..];
                let ty=signature.split_once("inout ").unwrap().1.split_whitespace().next().unwrap();
                // A visible function receives a thread-local value. A structured
                // buffer of the actual type would impose packed buffer layout.
                let evaluator=signature.replacen("[shader(\"callable\")] void path_material", "void evaluate_unit",1);
                let source=format!(r#"{prefix}{evaluator}
struct VorkPayloadRef {{ uint unused; }};
RWStructuredBuffer<VorkPayloadRef> vork_payload : register(u29);
T load_payload<T>(T witness,RWStructuredBuffer<VorkPayloadRef> p) {{ __intrinsic_asm "vork_load_payload($0,$1)"; }}
void store_payload<T>(T value,RWStructuredBuffer<VorkPayloadRef> p) {{ __intrinsic_asm "vork_store_payload($0,$1)"; }}
[shader("compute")][numthreads(1,1,1)] void path_material() {{
    {ty} witness={{}}; var data=load_payload(witness,vork_payload);
    evaluate_unit(data);
    store_payload(data,vork_payload);
}}"#,prefix=&source[..begin]);
                return compile(material,inputs,main,("path_material","compute"),&source);
            }
            compile(material,inputs,main,("path_material","callable"),source)
        };
        let build_slot = |&slot: &usize| {
            if let Some((code, changed)) = retained && !changed.contains(&slot) { return Ok(code[slot].clone()); }
            if slot==0 {return compile(&scene,ShaderInputs::StagedPath { medium_bounds },"path_raygen",("path_raygen",if metal {"compute"} else {"raygeneration"}),&raygen);}
            let unit=units[slot-1].as_ref().expect("requested callable stage");
            let material=Self { revision_files:self.revision_files.clone(),installed_inputs:self.installed_inputs.clone(),
                programs:Some(Arc::new(unit.clone())),aov_count:self.aov_count,attributes:0,hit_attribute_table:true,
                program_trace:self.program_trace,textures:self.textures,samplers:self.samplers,
                gaussians:true,mesh_surface_calls:scene.mesh_surface_calls,no_points:self.no_points,no_gltf_tint:self.no_gltf_tint,..Default::default() };
            let source=crate::forward_variant::variant_module(0,false,false,true,None,&unit.code);
            let started = std::time::Instant::now();
            let code = compile_unit(&material,ShaderInputs::General(None),"path_material",&source)?;
            if trace_libraries {
                eprintln!("path material input {slot} {} {:.6}s", code.digest, started.elapsed().as_secs_f64());
            }
            Ok(code)
        };
        let compile_environment=|| {
            let env_scene=Self {camera:scene.camera.clone(), environment:self.environment.clone(),
                revision_files:self.revision_files.clone(),installed_inputs:self.installed_inputs.clone(),..Default::default()};
            let source=r#"import staged_transport; import frame; import camera_dispatch; import camera_environment;
                [shader("callable")] void path_material(inout PathCameraRay ray) {
                    ray.weight=primary_environment(frame.medium.z,mul(float4(ray.origin,0.),frame.environment_rotation).xyz,
                        normalize(mul(float4(ray.direction,0.),frame.environment_rotation).xyz),frame.scene.x);
                }"#;
            compile_unit(&env_scene,ShaderInputs::PathEnvironment,
                "path_environment_unit",source)
        };
        if mode==4 && self.propagation.is_some() && self.environment.as_ref().is_some_and(|env|env.constant_camera.is_none()) {
            return Ok(vec![build_slot(&0)?,compile_environment()?]);
        }
        if matches!(mode,46..=54) && let Some(propagation)=&self.propagation {
            let mut code=programs::parallel_map_with_limit(&slots,4,build_slot)?;
            // Sensor tables use the slot immediately after the propagation unit.
            if !inline_flight || (mode == 52 && self.camera.as_ref().is_some_and(|c| c.sensor)) {
                let propagation_scene=Self { propagation:Some(propagation.clone()),revision_files:self.revision_files.clone(),
                    installed_inputs:self.installed_inputs.clone(),..Default::default() };
                code.push(compile_unit(&propagation_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_propagation_unit",
                    include_str!("passes/path_propagation_unit.slang"))?);
            }
            if matches!(mode,49|51..=54) && let Some(camera)=&self.camera && camera.sensor {
                for unit in &camera.units {
                    let sensor_scene=Self { camera:Some(unit.clone()),revision_files:self.revision_files.clone(),
                        installed_inputs:self.installed_inputs.clone(),..Default::default() };
                    code.push(compile_unit(&sensor_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_camera_unit",
                        "import camera_dispatch; [shader(\"callable\")] void path_material(inout CameraCall call) {call.ray.weight=sensor_dispatch(1u,call.base,call.sensor);}")?);
                }
            }
            return Ok(code);
        }
        let admission_environment=mode==1 && self.path_environment_prepass()
            || mode==31 && self.propagation.is_some() && self.environment.as_ref().is_some_and(|env|env.constant_camera.is_none());
        if admission_environment && self.camera.as_ref().is_none_or(|camera|camera.units.is_empty()) {
            return Ok(vec![build_slot(&0)?,compile_environment()?]);
        }
        if let Some(camera) = &self.camera && !camera.units.is_empty()
            && (matches!(mode,1|31) || camera.sensor && matches!(mode,32|36|42|43)) {
            let mut code = programs::parallel_map(&slots, build_slot)?;
            if let Some((previous,_)) = retained {
                code.extend_from_slice(&previous[slots.len()..]);
                return Ok(code);
            }
            for unit in &camera.units {
                let camera_scene = Self { camera:Some(unit.clone()), revision_files:self.revision_files.clone(),
                    installed_inputs:self.installed_inputs.clone(), ..Default::default() };
                code.push(compile_unit(&camera_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_camera_unit",
                    "import camera_dispatch; [shader(\"callable\")] void path_material(inout CameraCall call) {if (call.sensing) call.ray.weight=sensor_dispatch(1u,call.base,call.sensor); else call.ray=camera_dispatch(1u,call.base,call.context);}")?);
            }
            if admission_environment {
                code.push(compile_environment()?);
            }
            return Ok(code);
        }
        if slots.len() == 1 {
            // Release preparation keeps each worker's checked imports for the next stage.
            return Ok(vec![build_slot(&0)?]);
        }
        programs::parallel_map(&slots, build_slot)

    }
}
