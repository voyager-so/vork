//! Camera programs use the retained material-word buffer and its animation plan.
use super::*;
use vork_scene::v2;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone)]
pub(crate) struct State {
    pub node: std::sync::Arc<str>,
    pub program: std::sync::Arc<vork_slang::CameraProgram>,
    /// Enables the standard camera's thin-lens input envelope for curve bounds.
    pub standard_camera: bool,
    pub words: Vec<u32>,
    pub offset: usize,
    pub focus: f32,
    pub time: Option<f32>,
    pub evaluated: Evaluated,
}
type Certificate=Option<[[f32;4];4]>;
#[derive(Clone,Default)]
struct SampleCalibration {
    words:Vec<u32>, focus:u32, time:u32, aspects:Vec<(u32,Certificate)>,
}
/// Evaluated optics belong to this sampled node, alongside its evaluated words.
#[derive(Default)]
pub(crate) struct Evaluated(std::sync::Mutex<SampleCalibration>);
impl Clone for Evaluated {
    fn clone(&self)->Self {Self(std::sync::Mutex::new(self.0.lock().unwrap().clone()))}
}
impl State {
    /// Bound thin-lens rays with the widest aperture and nearest focus together.
    /// These inputs leave the film projection and clipping planes fixed.
    pub(crate) fn aperture_envelope(
        &self,
        animation: &animation::Plan,
        material: &str,
        inputs: &[&str],
        object_focus: bool,
    ) -> Option<Self> {
        if !self.standard_camera
            || inputs.iter().any(|&input| !matches!(input, "focus_distance" | "aperture_fstop"))
        {
            return None;
        }
        let mut bound = self.clone();
        for &input in inputs {
            if input == "focus_distance" && object_focus {
                continue;
            }
            let (index, field) = self.program.inputs.fields.iter().enumerate()
                .find(|(_, field)| field.name == input)?;
            // Camera tracks use the packed baseline, including zero for an
            // omitted animated input (programs::bind_input_words).
            let base = f32::from_bits(self.words[field.offset]);
            let [lower, _] = animation.material_scalar_envelope(material, input, base);
            bound.words[index / 32] |= 1 << (index % 32);
            bound.words[field.offset] = lower.to_bits();
        }
        Some(bound)
    }

    pub fn calibration(&self, aspect: f32) -> Result<Option<[[f32;4];4]>> {
        let mut evaluated=self.evaluated.0.lock().unwrap();
        let time=self.time.unwrap_or_default().to_bits();
        if evaluated.words!=self.words || evaluated.focus!=self.focus.to_bits() || evaluated.time!=time {
            *evaluated=SampleCalibration {words:self.words.clone(),focus:self.focus.to_bits(),time,aspects:Vec::new()};
        }
        if let Some((_,certificate))=evaluated.aspects.iter().find(|(a,_)|*a==aspect.to_bits()) {return Ok(*certificate);}
        let certificate=self.evaluate_calibration(aspect).map_err(|error| self.diagnostic(error))?;
        evaluated.aspects.push((aspect.to_bits(),certificate));
        Ok(certificate)
    }
    pub(crate) fn diagnostic(&self, error: anyhow::Error) -> anyhow::Error {
        let node = if self.node.is_empty() { "<unnamed camera>".into() } else { format!("camera {:?}", self.node) };
        match self.time {
            Some(time) => anyhow::anyhow!("{node} at sample time {time} s: {error:#}"),
            None => anyhow::anyhow!("{node}: {error:#}"),
        }
    }

    fn evaluate_calibration(&self,aspect:f32)->Result<Certificate> {
        let Some(certificate) = self.program.calibration(
            &programs::abi(), &self.words, aspect, self.focus, self.time.unwrap_or_default(),
        )? else {
            return Ok(None);
        };
        validate_certificate(certificate)
    }
}

fn validate_certificate(c: [[f32; 4]; 4]) -> Result<Certificate> {
    if c[1][3] == 0. {
        return Ok(None);
    }
    let [screen, clip, aperture, shape] = c;
    let fields = vork_slang::CAMERA_CALIBRATION_FIELDS;
    let check = |field: &str, value: f32, valid, limit: &str| -> Result<()> {
        ensure!(valid, "invalid projective camera calibration: {field} = {value}, expected {limit}");
        Ok(())
    };
    for (field, value) in fields.iter().flatten().zip(c.iter().flatten()) {
        check(field, *value, value.is_finite(), "a finite value")?;
    }
    check(fields[1][3], clip[3], clip[3] == 1., "1 for an enabled certificate")?;
    check(fields[0][0], screen[0], screen[0] > 0., "> 0")?;
    check(fields[0][1], screen[1], screen[1] > 0., "> 0")?;
    check(fields[1][0], clip[0], clip[0] > 0., "> 0 m")?;
    ensure!(clip[1] > clip[0], "invalid projective camera calibration: {} = {}, expected > {} m ({})",
        fields[1][1], clip[1], clip[0], fields[1][0]);
    check(fields[1][2], clip[2], clip[2] == 0. || clip[2] == 1., "0 (persp) or 1 (ortho)")?;
    check(fields[2][0], aperture[0], aperture[0] >= 0., ">= 0 m")?;
    if aperture[0] > 0. {
        check(fields[2][1], aperture[1], aperture[1] > 0., "> 0 m")?;
        check(fields[3][0], shape[0], shape[0] > 0., "> 0")?;
        check(fields[2][2], aperture[2], aperture[2] >= 0. && aperture[2].fract() == 0., "a nonnegative integer")?;
    }
    Ok(Some(c))
}

pub(crate) struct Instance {
    pub standard_camera: bool,
    pub install_identity: vork_slang::InputIdentity,
    pub node: usize,
    pub material: String,
    pub id: u32,
    pub offset: usize,
    pub spectral: bool,
    pub unit_weight: bool,
    pub uses_time: bool,
    pub words: Vec<u32>,
    pub program: std::sync::Arc<vork_slang::CameraProgram>,
}
pub(crate) use crate::camera_dispatch_native::Native;

/// Resolve all possible view cameras once with the same default and cut semantics.
/// Aspects belong to views, not to the camera's position in the node list.
pub(crate) fn views(scene: &v2::Scene, nodes: &[EvalNode], animation: &animation::Plan, initial_time: impl Into<vork_time::Request>, image_order: &[String]) -> BTreeMap<String,Vec<[u32;2]>> {
    let default=nodes.iter().find(|n|matches!(n.node.kind,NodeKind::Camera {..})).map(|n|n.node.name.as_str());
    let start=scene.render.camera.clone().or_else(||animation.start_camera(&scene.render,initial_time));
    let fallback=start.as_deref().or(default);
    let primary:Vec<_>=animation.camera_names().chain(fallback).collect();
    let mut views:BTreeMap<String,Vec<[u32;2]>>=BTreeMap::new();
    for name in &primary {views.entry((*name).into()).or_default().push(scene.render.resolution);}
    for image in image_order.iter().filter_map(|name|scene.images[name].render.as_ref()) {
        let names=image.camera.as_deref().or(fallback).into_iter().collect::<Vec<_>>();
        for name in names {views.entry(name.into()).or_default().push(image.resolution);}
    }
    for resolutions in views.values_mut() {resolutions.sort_unstable();resolutions.dedup();}
    views
}

pub(crate) fn install(r: &Renderer, scene: &v2::Scene, nodes: &mut [EvalNode], base: &Path, views: &BTreeMap<String,Vec<[u32;2]>>) -> Result<Vec<Instance>> {
    install_with_analysis(r, scene, nodes, base, views, |_, _, _, _, _| Ok(()))
}

fn install_with_analysis(r: &Renderer, scene: &v2::Scene, nodes: &mut [EvalNode], base: &Path, views: &BTreeMap<String,Vec<[u32;2]>>, mut analyze: impl FnMut(&EvalNode, &Instance, &[Option<u32>], f32, bool) -> Result<()>) -> Result<Vec<Instance>> {
    let dynamic=materials::animated_inputs(scene)?;
    let abi=programs::abi();
    let mut result=Vec::new();
    for (node,n) in nodes.iter_mut().enumerate() {
        if n.camera.is_some() || !views.contains_key(&n.node.name) {continue;}
        let NodeKind::Camera {material:name,focus_object}=&n.node.kind else {continue;};
        let default: v2::Material=serde_json::from_value(serde_json::json!({"program":"std/camera"}))?;
        let material=name.as_ref().map_or(&default,|name|&scene.materials[name]);
        let name=name.clone().unwrap_or_default();
        let (source,origin)=if let Some(source)=vork_slang::module_source(&material.program) {
            (source.to_owned(),PathBuf::from(format!("{}.slang",material.program)))
        } else {programs::program_source(base,&material.program,scene.programs.get(&material.program).context("unknown camera program")?)?};
        let mut hash=blake3::Hasher::new();
        hash.update(b"camera-optics-v4");hash.update(abi.cache_identity()?.as_bytes());hash.update(source.as_bytes());hash.update(origin.to_string_lossy().as_bytes());
        let key=hash.finalize();let tag=key.to_hex();
        let compiler = vork_slang::Compiler::discover();
        let install_identity = programs::program_identity(&r.disk_cache, &compiler, &abi, &source, &origin)?;
        let program=programs::cached(r,key,&compiler.with_identity(&install_identity),
        &abi, &source, &origin,
            |compiler|compiler.compile_camera(&abi,&source,&origin,&tag[..12]))?;
        let values=material.inputs.iter().map(|(k,v)|Ok((k.clone(),serde_json::to_value(v)?))).collect::<Result<BTreeMap<_,_>>>()?;
        let words=program.inputs.pack(&values,|name,_|bail!("camera input {name} must be numeric"))?;
        let varying=program.inputs.varying_words(&words,dynamic.get(&name).unwrap_or(&BTreeSet::new()));
        let spectral=program.needs_spectral(&abi,&varying)?;
        let unit_weight=program.unit_weight(&abi,&varying)?;
        let uses_time=program.uses_time(&abi)?;
        let standard_camera = material.program == "std/camera" || vork_slang::module_source("std/camera").is_some_and(|stock| stock == source)
            && program.dependencies.is_empty();
        let program=std::sync::Arc::new(program);
        let stock_calibration=material.program=="std/camera";
        n.camera=Some(State {node:n.node.name.as_str().into(),program:program.clone(),standard_camera:stock_calibration,words:words.clone(),offset:0,focus:if focus_object.is_some() {f32::MAX} else {-1.},time:None,evaluated:Default::default()});
        n.dynamic=true;
        let instance = Instance {install_identity,standard_camera,node,material:name.clone(),id:result.len() as u32+1,offset:0,spectral,unit_weight,uses_time,words,program};
        // Sampled clones inherit certificates for their actual view aspects.
        for &[w,h] in &views[&n.node.name] {
            let aspect = w as f32/h as f32;
            let calibrated = n.camera.as_ref().unwrap().calibration(aspect)?.is_some();
            analyze(n, &instance, &varying, aspect, calibrated)?;
        }
        result.push(instance);
    }
    vork_slang::InputIdentity::verify_all(result.iter().map(|camera| &camera.install_identity))?;
    Ok(result)
}

/// Check nominal output samples for optics that can differ from their installed
/// certificates. Use the frame evaluator for cuts, presence, capture aspects,
/// material tracks and object focus.
pub(crate) fn check_samples(scene: &InstalledScene) -> Result<()> {
    let animated = scene.animation.material_inputs();
    let needs_sampling = scene.camera_programs.iter().any(|camera| {
        camera.program.calibration_entry.is_some()
            && (camera.uses_time
                || animated.iter().any(|(material, _)| material == &camera.material)
                || matches!(scene.nodes[camera.node].node.kind, NodeKind::Camera { focus_object: Some(_), .. }))
    });
    if !needs_sampling {
        return Ok(());
    }
    let mut samples = scene.animation.samples();
    let mut nodes = crate::values::sample_storage(&scene.nodes);
    let mut worlds = scene.nodes.iter().map(|node| node.world).collect::<Vec<_>>();
    for index in 0..crate::shot::clip_frame_count(&scene.render)? {
        let request = vork_time::Request::Frame(index as u32, scene.render.fps);
        crate::values::sample_frame(scene, request, &mut samples, &mut nodes, &mut worlds)?;
    }
    Ok(())
}

/// The radius about the camera position that holds every ray origin std/camera
/// (libraries/std/camera.slang) produces under certificate `c` at `resolution`,
/// in camera-axis units. A ray starts at its near-plane point: the position,
/// plus the lens point, plus clip_start times (forward + aim); an orthographic
/// ray starts at the film point pushed clip_start forward. Film coordinates
/// reach the screen edge plus the path film filter's 1.5 pixel support.
/// Propagated rays start at the lens or film point itself, inside the same ball.
fn origin_radius(c: &[[f32;4];4], resolution: [u32;2]) -> f32 {
    let [screen, clip, aperture, _] = c;
    let film = |axis: usize| (1. + 3. / resolution[axis] as f32 + screen[2 + axis].abs()) / screen[axis];
    let film = film(0).hypot(film(1));
    // The shared raster lens point and this sample's own are each within the aperture.
    let lens = 2. * aperture[0];
    if clip[2] != 0. {lens + film + clip[0]} else {lens + clip[0] * (1. + film + if aperture[0] > 0. {aperture[0] / aperture[1]} else {0.})}
}
/// Balls holding every origin that any sample of any reachable camera can
/// start from, for the life of the install; None when some camera's are not
/// known. A camera is known when it is std/camera with constant inputs, its
/// position is at rest, and an open aperture does not focus on an object (the
/// aim then scales with a distance evaluated each frame). `resolutions` are
/// all view sizes: every camera is bounded at each.
pub(crate) fn origin_balls(instances: &[Instance], nodes: &[EvalNode], animated: &BTreeMap<String,BTreeSet<String>>, resolutions: &[[u32;2]], at_rest: impl Fn(usize)->bool) -> Result<Option<Vec<(Vec3,f32)>>> {
    if instances.is_empty() || resolutions.is_empty() {return Ok(None);}
    let mut balls=Vec::new();
    for p in instances {
        let node=&nodes[p.node];
        if !p.standard_camera || animated.contains_key(&p.material) || !at_rest(p.node) {return Ok(None);}
        let state=node.camera.as_ref().context("camera program installed")?;
        let focus_object=matches!(node.node.kind,NodeKind::Camera {focus_object:Some(_),..});
        let mut radius=0_f32;
        for &[w,h] in resolutions {
            let Some(c)=state.calibration(w as f32/h as f32)? else {return Ok(None);};
            if c[2][0]>0. && focus_object {return Ok(None);}
            radius=radius.max(origin_radius(&c,[w,h]));
        }
        // The view frame is orthonormal about the node's world position
        // (values::node_view), so camera-axis units are world units.
        let centre=node.world.w_axis.truncate();
        // f32 evaluation of the origin in the kernel stays far inside this slack.
        let radius=radius*1.001+1e-5*(centre.abs().max_element()+radius);
        if !centre.is_finite() || !radius.is_finite() {return Ok(None);}
        balls.push((centre,radius));
    }
    Ok(Some(balls))
}

pub(crate) fn native(instances: &mut [Instance]) -> Native {
    let standard_camera = !instances.is_empty() && instances.iter().all(|camera| camera.standard_camera);
    // Imported cameras join the table after the first install. Assign IDs from
    // the complete set before generating either dispatch representation.
    for (index, camera) in instances.iter_mut().enumerate() {
        camera.id = if standard_camera { 1 } else { index as u32+1 };
    }
    let programs = if standard_camera { &instances[..1] } else { &instances[..] };
    let mut native=crate::camera_dispatch_native::generate(&programs::abi(),programs.iter().map(|i|(i.id,i.program.as_ref())));
    native.inputs = instances.iter().map(|camera| camera.install_identity.clone()).collect();
    native.standard_camera=standard_camera;
    if !standard_camera {
        native.units = instances.iter().map(|camera| {
            let mut unit = crate::camera_dispatch_native::generate(&programs::abi(), [(1, camera.program.as_ref())]);
            unit.inputs.push(camera.install_identity.clone());
            std::sync::Arc::new(unit)
        }).collect();
    }
    native
}

pub(crate) fn selection(scene: &InstalledScene, node: usize, state: &EvalNode, aspect: f32) -> [u32;4] {
    let state=state.camera.as_ref().expect("camera program installed");
    let uncalibrated=state.calibration(aspect).expect("validated calibration").is_none();
    scene.camera_programs.iter().find(|p|p.node==node).map_or([0;4],|p|[p.id,p.offset as u32,u32::from(p.spectral || scene.spectral)|(u32::from(uncalibrated)<<1)|(u32::from(p.program.sensor_entry.is_some())<<2)|(u32::from(!p.standard_camera)<<3)|(u32::from(!p.unit_weight)<<4),state.focus.to_bits()])
}

pub(crate) struct CameraTransport {
    pub uncalibrated: bool,
    pub reasons: Vec<(&'static str, String)>,
}

/// Views inherit transport settings. Check every reachable aspect before choosing transport.
pub(crate) fn transport(r: &Renderer, scene: &v2::Scene, base: &Path, initial_time: impl Into<vork_time::Request>, opened: &crate::footage::Opened, image_order: &[String]) -> Result<CameraTransport> {
    fn collect(nodes: &[v2::Node], out: &mut Vec<EvalNode>) {
        for node in nodes {
            if matches!(node.kind,NodeKind::Camera {..}) {out.push(EvalNode {node:node.without_children(),camera:None,parent:None,world:Mat4::IDENTITY,dynamic:false,embedded:None});}
            collect(&node.children,out);
        }
    }
    let mut nodes=Vec::new();collect(&scene.nodes,&mut nodes);
    let animation=animation::Plan::compile_in(scene,base,None,opened)?;
    let views=views(scene,&nodes,&animation,initial_time,image_order);
    let mut uncalibrated=false;
    let check_aperture = !scene.render.settings.integrator.is_path() && !scene.render.settings.previs;
    let mut reasons=Vec::new();
    install_with_analysis(r,scene,&mut nodes,base,&views,|node,p,varying,aspect,calibrated| {
        let name=crate::raster_admission::node_label("",&node.node);
        if p.spectral || !p.unit_weight || p.program.sensor_entry.is_some() {
            reasons.push(("camera sensor, spectral or ray-weight programs", name.clone()));
        }
        let state=node.camera.as_ref().unwrap();
        if !calibrated {
            uncalibrated=true;
            reasons.push(("cameras without a projective calibration", name));
        } else if check_aperture {
            let focus=if matches!(node.node.kind,NodeKind::Camera {focus_object:Some(_),..}) {None} else {Some(state.focus)};
            if p.program.aperture_possible(&programs::abi(),varying,aspect,focus)? {
                reasons.push(("a physical aperture outside previs", name));
            }
        }
        Ok(())
    })?;
    Ok(CameraTransport { uncalibrated, reasons })
}

/// Only material instances reachable from geometry enter transport. An unused
/// program declaration cannot select spectra. Inputs use the same varying-word
/// mask as the material compiler; unknown values conservatively retain effects.
pub(crate) fn spectral_materials(r: &Renderer, scene: &v2::Scene, base: &Path, stages: &BTreeMap<String, programs::Stages>, bindings: &BTreeSet<String>) -> Result<Vec<String>> {
    let dynamic=materials::animated_inputs(scene)?;
    let mut abi=programs::abi();abi.aov_count=scene.render.aovs.len();
    let names: Vec<_> = bindings.iter().cloned().collect();
    // Keep nested results in key order: speculative workers must not change
    // serial error precedence or the first positive spectral proof.
    let analyzed = programs::parallel_map_with_limit(&names, 4, |name| Ok((|| -> Result<bool> {
        let medium=stages.get(name).is_none_or(|s|s.medium);
        let surface=stages.get(name).is_some_and(|s|s.surface);
        let material=&scene.materials[name];
        let varying=dynamic.get(name).cloned().unwrap_or_default();
        if material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
            return Ok(materials::openpbr_spectral(material, &varying));
        }
        let (source,origin)=programs::material_source(scene,base,&material.program)?;
        if medium {
            let mut hash=blake3::Hasher::new();hash.update(b"spectral-surface-v1");hash.update(abi.cache_identity()?.as_bytes());hash.update(source.as_bytes());hash.update(origin.to_string_lossy().as_bytes());
            let tag=hash.finalize().to_hex();
            let mut medium_key=hash.clone();medium_key.update(b"medium");
            let program=programs::cached(r,medium_key.finalize(),&vork_slang::Compiler::discover(),
            &abi, &source, &origin,
                |compiler|compiler.compile_medium(&abi,&source,&origin,&tag[..12]))?;
            let values=material.inputs.iter().map(|(k,v)|Ok((k.clone(),serde_json::to_value(v)?))).collect::<Result<BTreeMap<_,_>>>()?;
            if program.needs_spectral(&abi,&program.inputs.effect_words(&values,&varying)?)? {return Ok(true);}
            if !surface {return Ok(false);}
        }
        let program=programs::compile(r,&vork_slang::Compiler::discover(),&abi,&source,&origin)?;
        let values=material.inputs.iter().map(|(k,v)|Ok((k.clone(),serde_json::to_value(v)?))).collect::<Result<BTreeMap<_,_>>>()?;
        if program.needs_spectral(&abi,&program.inputs.effect_words(&values,&varying)?)? {return Ok(true);}
        Ok(false)
    })()))?;
    names.into_iter().zip(analyzed).filter_map(|(name, spectral)| spectral.map(|yes| yes.then_some(name)).transpose()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn read_image(name: &str) -> Value {
        json!({"material":{"program":{"source":"struct Inputs { Image src; }; float4 composite(CompositeContext c, Inputs i) { return compositor_sample(i.src,c.uv); }"},
            "inputs":{"src":{"image":name}}}})
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn aperture_admission_across_session_devices_and_check() -> Result<()> {
        let dir=tempfile::tempdir()?;
        let path=dir.path().join("camera.json");
        let mut doc=json!({"version":2,"render":{"camera":"main","resolution":[8,8]},
            "images":{"lens_view":{"render":{"camera":"lens","resolution":[8,8]}}},
            "nodes":[{"type":"camera","name":"main"},{"type":"camera","name":"lens",
                "material":{"program":"std/camera","inputs":{"use_dof":true}}}]});
        let profile=vork_scene::Profile::load("std/draft")?;
        let load=|doc:&Value,profile:&vork_scene::Profile| -> Result<v2::Scene> {
            std::fs::write(&path,serde_json::to_vec(doc)?)?;
            load_with_settings_in(&path,profile.resolve(&Default::default())?,&profile.name,None,&Default::default())
        };
        let minimal=Renderer::providing(None,DeviceNeeds::default())?;
        assert!(!minimal.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        minimal.install(load(&doc,&profile)?,dir.path())?;
        let refusal=|err:anyhow::Error| {
            assert!(failure::raster_refused(&err),"{err:#}");
            let cause=failure::cause::<failure::RasterRefused>(&err).unwrap().to_string();
            assert!(cause.contains("a physical aperture outside previs (`lens`)") && cause.contains("render with path transport"),"{cause}");
            cause
        };
        doc["composition"]=json!({"space":"3d","compositor":[read_image("lens_view")]});
        let direct=load(&doc,&profile)?;
        let expected=refusal(minimal.install(direct.clone(),dir.path()).err().context("minimal accepted lens")?);
        let retained=Renderer::providing(Some(minimal),DeviceNeeds::ALL)?;
        let retained=Renderer::providing(Some(retained),DeviceNeeds::default())?;
        assert!(retained.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        assert_eq!(refusal(retained.install(direct,dir.path()).err().context("retained accepted lens")?),expected);
        assert_eq!(refusal(Renderer::check(&path,&profile,false).unwrap_err()),expected);
        doc["images"]["relay"]=json!({"render":{"camera":"main","resolution":[8,8]},
            "composition":{"compositor":[read_image("lens_view")]}});
        doc["composition"]["compositor"]=json!([read_image("relay")]);
        let transitive=load(&doc,&vork_scene::Profile::load("std/final")?)?;
        assert_eq!(refusal(retained.install(transitive,dir.path()).err().context("accepted transitive lens")?),expected);
        let previs=retained.install(load(&doc,&vork_scene::Profile::load("std/previs")?)?,dir.path())?;
        assert!(!previs.plan.effects.path);
        Ok(())
    }

    fn camera_needs_path(r: &Renderer, scene: &v2::Scene) -> Result<bool> {
        let options=InstallOptions::default();
        let outputs=compositor::output_plan(r,scene,Path::new("."),&options)?;
        let findings=transport(r,scene,Path::new("."),0.,&options.opened,&outputs.image_order)?;
        Ok(!findings.reasons.is_empty())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn aperture_refinement_respects_views_and_world_transport() -> Result<()> {
        let r = crate::test_renderer()?;
        let base:v2::Scene=v2::from_test_value(json!({"version":2,
            "render":{"camera":"main","resolution":[8,8]},
            "materials":{"fog":{"program":{"source":include_str!("../../vork-scene/tests/fixtures/medium.slang")},"inputs":{"height_falloff":0.05}}},
            "nodes":[{"type":"camera","name":"main"},
                {"type":"camera","name":"lens","material":{"program":"std/camera","inputs":{"use_dof":true}}}]}))?;
        assert!(!camera_needs_path(&r,&base)?);
        let mut active=base.clone();active.render.camera=Some("lens".into());
        assert!(camera_needs_path(&r,&active)?);
        let mut world=base.clone();world.render.camera=Some("lens".into());
        world.nodes.push(v2::from_test_value(json!({"type":"light","shape":"environment","medium":"fog"}))?);
        assert!(camera_needs_path(&r,&world)?);
        let mut capture=base.clone();capture.images.insert("view".into(),v2::from_test_value(json!({"render":{"camera":"lens"}}))?);
        assert!(!camera_needs_path(&r,&capture)?);
        let mut cuts=base;cuts.animation=v2::from_test_value(json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"main"],[1,"lens"]]}]}]))?;
        assert!(camera_needs_path(&r,&cuts)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn aperture_refinement_covers_clock_and_capture_aspect() -> Result<()> {
        let r = crate::test_renderer()?;
        for (condition,capture,expected) in [("time>0.5",false,true),("aspect<1.",false,false),("aspect<1.",true,true),("false",true,false)] {
            let source=include_str!("../../../libraries/std/camera.slang")
                .replace("i.use_dof && !ortho",condition);
            let mut doc=json!({"version":2,
                "render":{"resolution":[16,8],"camera":"lens"},
                "programs":{"lens":{"source":source}},
                "nodes":[{"type":"camera","name":"lens","material":{"program":"lens"}}]});
            if capture {
                doc["images"]=json!({"portrait":{"render":{"camera":"lens","resolution":[8,16]}}});
                doc["composition"]=json!({"space":"3d","compositor":[read_image("portrait")]});
            }
            let scene=v2::from_test_value(doc)?;
            assert_eq!(camera_needs_path(&r,&scene)?,expected,"{condition}, capture={capture}");
        }
        Ok(())
    }

    fn scene(source: &str, medium: bool) -> Value {
        let mut value=json!({"version":2,
            "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}}},"render":{"dither":false,"resolution":[16,16],"background":[0,0,0]},
            "programs":{"test":{"source":source}},
            "materials":{"test":{"program":"test"},"black":{"inputs":{"base_weight":0,"specular_weight":0}}},
            "buffers":{"p":{"type":"vec3","data":[[-10,-10,-2],[10,-10,-2],[0,10,-2]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":1,"clip_start":0.01}}},
                {"type":"mesh","geometry":"g","materials":["test"]}]});
        if medium {
            value["nodes"][1]["materials"]=json!(["black"]);
            value["nodes"].as_array_mut().unwrap().push(json!({"type":"light","shape":"environment","energy":0,"medium":"test"}));
        }
        value
    }

    fn render(r: &Renderer, value: Value, spectral: bool, path: bool) -> Result<[f32;3]> {
        let mut scene: v2::Scene=vork_scene::v2::from_test_value(value)?;
        scene.render.settings=vork_scene::v2::from_test_value(json!({"integrator":if path {"path"} else {"raster"},"samples":32,"denoiser":null}))?;
        let installed=r.install(scene,Path::new("."))?;
        assert_eq!(installed.spectral,spectral,"wavelength output dependency must select transport");
        let mut slot=installed.create_frame_slot(r,ReadbackPrecision::Float)?;
        slot.submit_outputs(&installed,r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        let pixels=slot.collect(r)?.linear_rgba.context("linear readback")?;
        let mut mean=[0.;3];
        for p in &pixels {for c in 0..3 {assert!(p[c].is_finite(),"nonfinite radiance: {p:?}");mean[c]+=p[c]/pixels.len() as f32;}}
        Ok(mean)
    }

    #[test]
    fn sampled_calibration_retains_only_its_true_input_values()->Result<()> {
        let program=std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(&programs::abi(),
            "struct Inputs {float gain=2.;}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;} CameraCalibration camera_calibration(float aspect,float focus,float time,Inputs i){CameraCalibration c;c.screen=float4(i.gain/aspect,i.gain,time,0.);c.clip=float4(.1,1000.,0.,1.);c.aperture=float4(.1,focus,0.,0.);return c;}",
            Path::new("sampled-calibration.slang"),"sampledcalibration")?);
        let words=program.inputs.pack(&Default::default(),|_,_|unreachable!())?;
        let mut state=State {node:"test_camera".into(),program,standard_camera:false,words,offset:0,focus:10.,time:None,evaluated:Default::default()};
        let first=state.calibration(1.)?.unwrap();
        assert_eq!(first[0],[2.,2.,0.,0.]);
        assert_eq!(state.calibration(1.)?,Some(first));
        assert_eq!(state.evaluated.0.lock().unwrap().aspects.len(),1);
        assert_eq!(state.calibration(2.)?.unwrap()[0],[1.,2.,0.,0.]);
        assert_eq!(state.evaluated.0.lock().unwrap().aspects.len(),2);
        let original=state.clone();
        state.time=Some(3.);state.focus=20.;
        state.words=state.program.inputs.pack(&BTreeMap::from([("gain".into(),json!(4.))]),|_,_|unreachable!())?;
        let changed=state.calibration(2.)?.unwrap();
        assert_eq!(changed[0],[2.,4.,3.,0.]);assert_eq!(changed[2][1],20.);
        assert_eq!(state.evaluated.0.lock().unwrap().aspects.len(),1);
        assert_eq!(original.calibration(1.)?,Some(first));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn only_reachable_camera_programs_need_path_transport() -> Result<()> {
        let r = crate::test_renderer()?;
        let source="struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;}";
        let base=json!({"version":2,"render":{"resolution":[8,8],"camera":"ordinary"},
            "programs":{"custom":{"source":source}},"materials":{"custom":{"program":"custom"}},
            "nodes":[{"type":"camera","name":"ordinary"},{"type":"camera","name":"custom","material":"custom"}]});
        for (selected,cut,capture,calibrated,path) in [("ordinary",false,false,false,false),("custom",false,false,false,true),("ordinary",true,false,false,true),("ordinary",false,true,false,true),("custom",false,false,true,false)] {
            let mut value=base.clone();value["render"]["camera"]=json!(selected);
            if calibrated {value["programs"]["custom"]["source"]=json!(vork_slang::module_source("std/camera").unwrap());}
            if cut {value["animation"]=json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"ordinary"],[1,"custom"]]}]}]);}
            if capture {value["composition"]=json!({"space":"3d","compositor":[read_image("capture")]});value["images"]=json!({"capture":{"render":{"camera":"custom","resolution":[8,8]}}});}
            // A reachable uncalibrated camera makes a raster request refuse; path renders it.
            let scene:v2::Scene=v2::from_test_value(value)?;
            let installed=match r.install(scene.clone(),Path::new(".")) {
                Ok(installed) => {assert!(!path,"selected={selected},cut={cut},capture={capture}: raster must refuse");installed}
                Err(error) => {
                    assert!(path && crate::failure::raster_refused(&error),"selected={selected},cut={cut},capture={capture}: {error:#}");
                    let mut scene=scene;
                    scene.render.settings=vork_scene::v2::from_test_value(json!({"integrator":"path","denoiser":null}))?;
                    r.install(scene,Path::new("."))?
                }
            };
            assert_eq!(installed.plan.effects.implicit,path);
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            assert!(slot.collect(&r)?.linear_rgba.unwrap().iter().flatten().all(|v|v.is_finite()));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn installation_validates_only_reachable_camera_aspects() -> Result<()> {
        let r = crate::test_renderer()?;
        let source="struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;} CameraCalibration camera_calibration(float aspect,float focus,float time,Inputs i){CameraCalibration c;c.screen=float4(aspect==2. && time<1.?1.:-1.,1.,0.,0.);c.clip=float4(.1,1000.,0.,1.);return c;}";
        let base=json!({"version":2,"render":{"resolution":[8,8],"camera":"main"},
            "programs":{"aspect":{"source":source}},"materials":{"aspect":{"program":"aspect"}},
            "buffers":{"p":{"type":"vec3","data":[[0,0,-2],[0,1,-2]]},"w":{"type":"f32","data":[0.2,0.2]},"c":{"type":"u32","data":[2]}},
            "geometry":{"hair":{"topology":"curves","curve_vertex_counts":"c","widths":"w","attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera","name":"main"},{"type":"camera","name":"capture","material":"aspect"},{"type":"mesh","geometry":"hair"}]});
        let unused=r.install(v2::from_test_value(base.clone())?,Path::new("."))?;
        assert_eq!(unused.camera_programs.len(),1);
        assert!(unused.nodes.iter().find(|n|n.node.name=="capture").unwrap().camera.is_none());
        let mut capture=base.clone();
        capture["images"]=json!({"view":{"render":{"camera":"capture","resolution":[16,8]}}});
        capture["composition"]=json!({"space":"3d","compositor":[read_image("view")]});
        // Exercise installation directly, before curve sizing or any sampled view
        // can populate the retained certificate. No primary-aspect prerequisite.
        let input:v2::Scene=v2::from_test_value(capture.clone())?;
        let mut nodes=input.nodes.iter().map(|node|EvalNode {node:node.clone(),camera:None,parent:None,world:Mat4::IDENTITY,dynamic:false,embedded:None}).collect::<Vec<_>>();
        let animation=animation::Plan::compile(&input,Path::new("."))?;
        let selected=views(&input,&nodes,&animation,0.,&["view".into()]);
        install(&r,&input,&mut nodes,Path::new("."),&selected)?;
        assert_eq!(nodes[1].camera.as_ref().unwrap().evaluated.0.lock().unwrap().aspects.iter().map(|(aspect,_)|*aspect).collect::<Vec<_>>(),vec![2f32.to_bits()]);
        let installed=r.install(v2::from_test_value(capture.clone())?,Path::new("."))?;
        assert_eq!(installed.camera_programs.len(),2);
        let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        assert!(slot.collect(&r)?.linear_rgba.unwrap().iter().flatten().all(|v|v.is_finite()));
        assert!(slot.submit_outputs(&installed,&r,1.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()}).is_err(),"a later selected sample must still reject invalid calibration");
        capture["images"]["view"]["render"]["resolution"]=json!([8,8]);
        assert!(r.install(v2::from_test_value(capture)?,Path::new(".")).err().context("selected invalid capture accepted")?.to_string().contains("invalid projective camera calibration"));
        let mut inherited=base.clone();
        inherited["render"]["resolution"]=json!([16,8]);
        inherited["images"]=json!({"view":{"render":{"resolution":[8,8]}}});
        inherited["composition"]=json!({"space":"3d","compositor":[read_image("view")]});
        inherited["animation"]=json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"main"],[1,"capture"]]}]}]);
        r.install(v2::from_test_value(inherited)?,Path::new("."))?;
        let mut selected=base;selected["render"]["camera"]=json!("capture");
        assert!(r.install(v2::from_test_value(selected)?,Path::new(".")).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn signed_spectral_samples_preserve_a_white_environment() -> Result<()> {
        let r = crate::test_renderer()?;
        for composite in [false,true] {
            let mut input:crate::Scene=serde_json::from_value(json!({"version":2,
                "render":{"resolution":[8,8]},
                "programs":{
                    "sensor":{"source":"struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;} float3 sensor(SensorContext c,Inputs i){return float3(c.wavelength>0.?1.:0.);}"},
                    "copy":{"source":"struct Inputs {Image source;}; float4 composite(CompositeContext c,Inputs i){return compositor_load(i.source,int2(c.uv*c.size));}"}},
                "materials":{"sensor":{"program":"sensor"},"copy":{"program":"copy","inputs":{"source":{"channel":"color"}}}},
                "nodes":[{"type":"camera","material":"sensor"},
                    {"type":"light","shape":"environment","energy":1,"color":[1,1,1]}]}))?;
            if composite {*input.compositor_mut()=serde_json::from_value(json!(["copy"]))?;}
            input.render.settings=serde_json::from_value(json!({"integrator":"path","samples":4096,"denoiser":null}))?;
            let installed=r.install(input,Path::new("."))?;
            assert!(installed.camera_programs[0].spectral);
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let pixels=slot.collect(&r)?.linear_rgba.context("white spectral readback")?;
            let mean:Vec<_>=(0..3).map(|c|pixels.iter().map(|p|p[c]).sum::<f32>()/pixels.len() as f32).collect();
            for c in 0..3 {assert!((mean[c]-1.).abs()<0.01,"signed spectral white, composite={composite}: {mean:?}");}
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn spectral_emitter_surface_and_medium_receive_path_wavelength() -> Result<()> {
        let r = crate::test_renderer()?;
        // A zero/unset context makes these black. No camera/sensor program is
        // present: the authored output dependency must select spectral path transport.
        let sources=[
            ("struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {return unlit(float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.));}",false),
            ("struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {return unlit(float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.));}",false),
            ("struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;m.emission=float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.);return m;}",true),
        ];
        for (source,medium) in sources {
            let mean=render(&r,scene(source,medium),true,true)?;
            // Select the same spectral path for a wavelength-independent
            // reference through its sensor, without assuming a white calibration.
            let mut reference=scene(&source.replace("c.wavelength>=380. && c.wavelength<=780. ? 1.:0.","1."),medium);
            reference["programs"]["sensor"]=json!({"source":"struct Inputs {}; CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin+(c.uv.x-.5)*c.right+(.5-c.uv.y)*c.up;r.direction=c.forward;r.t_min=.01;r.t_max=1000.;return r;} float3 sensor(SensorContext c,Inputs i) {return float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.);}"});
            reference["materials"]["sensor"]=json!({"program":"sensor"});
            reference["nodes"][0]["material"]=json!("sensor");
            let reference=render(&r,reference,false,true)?;
            eprintln!("spectral medium={medium}: {mean:?}, reference {reference:?}");
            for c in 0..3 {assert!(mean[c]>0.1 && (mean[c]-reference[c]).abs()<0.02*reference[c],"missing scene wavelength: {mean:?}, reference {reference:?}");}
        }
        // A short-wave emitter must also retain its spectral shape rather than
        // receiving one fixed representative wavelength for the whole image.
        let blue="struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {return unlit(float3(c.wavelength<500. ? 1.:0.));}";
        let mean=render(&r,scene(blue,false),true,true)?;
        assert!(mean[2]>0.3 && mean[2]>3.*mean[0] && mean[2]>3.*mean[1],"spectral emission lost its band: {mean:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn unused_emitter_wavelength_keeps_rgb_in_raster_and_path() -> Result<()> {
        let r = crate::test_renderer()?;
        // Both surface and source are constant RGB even though the source reads
        // wavelength. This also compiles emission dispatch outside path kernels.
        let source="struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {float unused=c.wavelength;return unlit(float3(.25));}";
        for path in [false,true] {
            let mean=render(&r,scene(source,false),false,path)?;
            for channel in mean {assert!((channel-0.25).abs()<0.001,"RGB radiance changed: {mean:?}");}
        }
        Ok(())
    }
}

#[cfg(test)]
mod calibration_validation_tests {
    use super::*;
    #[test]
    fn invalid_projective_camera_calibration_is_refused() -> Result<()> {
        use serde_json::json;
        // Compile the standard optics as an authored camera with an unrelated name.
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &programs::abi(),
            include_str!("../../../libraries/std/camera.slang"),
            Path::new("authored-lens.slang"),
            "authoredlens",
        )?);
        for (inputs, focus, message) in [
            (json!({"lens": -1}), -1., "lens = -1, expected > 0 mm"),
            (json!({"sensor_width": 0}), -1., "sensor_width = 0, expected > 0 mm"),
            (json!({"sensor_height": 0}), -1., "sensor_height = 0, expected > 0 mm"),
            (json!({"ortho_scale": 0}), -1., "ortho_scale = 0, expected > 0 m"),
            (json!({"use_dof": true, "projection": "ortho"}), -1.,
                "projection = 1, expected 0 (persp) when use_dof is true"),
            (json!({"use_dof": true, "focus_distance": -2}), -1.,
                "focus_distance = -2, expected > 0 m"),
            (json!({"use_dof": true}), 0., "focus_object depth = 0, expected > 0 m"),
            (json!({"use_dof": true, "aperture_fstop": 0}), -1.,
                "aperture_fstop = 0, expected > 0"),
            (json!({"use_dof": true, "aperture_blades": 2}), -1.,
                "aperture_blades = 2, expected 0 or 3 through 16"),
            (json!({"use_dof": true, "aperture_ratio": 101}), -1.,
                "aperture_ratio = 101, expected 0.01 through 100"),
            (json!({"clip_start": -1}), -1., "clip_start = -1, expected > 0 m"),
            (json!({"clip_end": 0}), -1., "clip_end = 0, expected > 0.1 m (clip_start)"),
        ] {
            let words = program.inputs.pack(&serde_json::from_value(inputs)?, |_, _| unreachable!())?;
            let state = State {node: "hero".into(), program: program.clone(), standard_camera: false, words, offset: 0, focus, time: None, evaluated: Default::default()};
            assert_eq!(
                state.calibration(1.).unwrap_err().to_string(),
                format!("camera \"hero\": invalid projective camera calibration: {message}"),
            );
        }
        // 1 mm is below both the default focal length and the near clip plane.
        for (inputs, focus) in [
            (json!({"use_dof": true, "focus_distance": 0.001}), -1.),
            (json!({"use_dof": true}), 0.001),
        ] {
            let words = program.inputs.pack(&serde_json::from_value(inputs)?, |_, _| unreachable!())?;
            let state = State {node: "hero".into(), program: program.clone(), standard_camera: false, words, offset: 0, focus, time: None, evaluated: Default::default()};
            let calibration = state.calibration(1.)?.context("macro calibration missing")?;
            assert!(calibration[2][0] > 0.);
            assert_eq!(calibration[2][1], 0.001);
        }
        Ok(())
    }

    #[test]
    fn nonfinite_certificate_refusal_names_the_field() {
        let mut certificate = [[0.; 4]; 4];
        certificate[1][3] = 1.;
        certificate[0][2] = f32::INFINITY;
        assert_eq!(validate_certificate(certificate).unwrap_err().to_string(),
            "invalid projective camera calibration: screen.z = inf, expected a finite value");
    }

    #[test]
    fn authored_certificate_refusals_name_the_field_and_limit() -> Result<()> {
        let source = r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay ray;
                ray.origin = ctx.origin;
                ray.direction = ctx.forward;
                return ray;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c;
                c.screen = float4(1., 1., 0., 0.);
                c.clip = float4(0.1, 1000., 0., 1.);
                c.aperture = float4(0.01, 10., 0., 0.);
                if (time == 1.) c.clip.w = -1.;
                if (time == 2.) c.screen.x = 0.;
                if (time == 3.) c.screen.y = -1.;
                if (time == 4.) c.clip.z = 2.;
                if (time == 5.) c.aperture.x = -1.;
                if (time == 6.) c.aperture.y = 0.;
                if (time == 7.) c.shape.x = -1.;
                if (time == 8.) c.aperture.z = 0.5;
                if (time == 9.) c.status = CameraCalibrationStatus(99);
                return c;
            }
        "#;
        let abi = programs::abi();
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &abi, source, Path::new("authored-certificate.slang"), "authoredcertificate",
        )?);
        let words = program.inputs.pack(&Default::default(), |_, _| unreachable!())?;
        let mut state = State {node: "rig".into(), program, standard_camera: false, words, offset: 0, focus: -1., time: None, evaluated: Default::default()};
        assert!(state.calibration(1.)?.is_some());
        for (index, message) in [
            "clip.w = -1, expected 1 for an enabled certificate",
            "screen.x = 0, expected > 0",
            "screen.y = -1, expected > 0",
            "projection = 2, expected 0 (persp) or 1 (ortho)",
            "aperture radius = -1, expected >= 0 m",
            "focus depth = 0, expected > 0 m",
            "aperture_ratio = -1, expected > 0",
            "aperture_blades = 0.5, expected a nonnegative integer",
            "status = 99, expected a known CameraCalibrationStatus",
        ].iter().enumerate() {
            let time = (index + 1) as f32;
            state.time = Some(time);
            assert_eq!(state.calibration(1.).unwrap_err().to_string(),
                format!("camera \"rig\" at sample time {time} s: invalid projective camera calibration: {message}"));
        }
        Ok(())
    }

    #[test]
    fn scene_check_validates_static_and_sampled_calibration() -> Result<()> {
        use serde_json::json;
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("focus.json");
        let profile = vork_scene::Profile::load("std/previs")?;
        let check = |doc: &serde_json::Value| -> Result<()> {
            std::fs::write(&path, serde_json::to_vec(doc)?)?;
            Renderer::check(&path, &profile, false)
        };
        let mut scene = json!({
            "version": 2,
            "render": {"resolution": [8, 8], "fps": 4, "duration": 1},
            "materials": {"optics": {"program": "std/camera", "inputs": {
                "lens": 45, "use_dof": true, "focus_distance": 0.034
            }}},
            "nodes": [{"type": "camera", "name": "firefly", "material": "optics"}]
        });
        check(&scene)?;
        scene["materials"]["optics"]["inputs"]["focus_distance"] = json!(-0.034);
        let err = check(&scene).unwrap_err();
        assert!(format!("{err:#}").contains(
            "camera \"firefly\": invalid projective camera calibration: focus_distance = -0.034, expected > 0 m"
        ), "{err:#}");

        scene["materials"]["optics"]["inputs"]["focus_distance"] = json!(0.1);
        scene["animation"] = json!([{"tracks": [{
            "path": ["materials", "optics", "inputs", "focus_distance"], "keys": [[0, 0.1], [0.5, 0.034]]
        }]}]);
        check(&scene)?;
        scene["animation"][0]["tracks"][0]["keys"][1][1] = json!(-0.034);
        let err = check(&scene).unwrap_err();
        assert!(format!("{err:#}").contains(
            "camera \"firefly\" at sample time 0.5 s: invalid projective camera calibration: focus_distance = -0.034, expected > 0 m"
        ), "{err:#}");
        scene.as_object_mut().unwrap().remove("animation");
        scene["programs"] = json!({"custom": {"source": r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay ray;
                ray.origin = ctx.origin;
                ray.direction = ctx.forward;
                ray.t_min = 0.1;
                ray.t_max = 1000.;
                return ray;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c;
                c.screen = float4(1., 1., 0., 0.);
                c.clip = float4(0.1, 1000., 0., time < 0.5 ? 1. : 0.);
                return c;
            }
        "#}});
        scene["materials"]["optics"] = json!({"program": "custom"});
        let err = check(&scene).unwrap_err();
        assert!(format!("{err:#}").contains(
            "camera \"firefly\" at sample time 0.5 s: invalid projective camera calibration: clip.w = 0 (disabled), expected 1 for raster transport"
        ), "{err:#}");
        Ok(())
    }

    #[test]
    fn sampled_calibration_status_can_depend_on_time() -> Result<()> {
        let source = r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay ray;
                ray.origin = ctx.origin;
                ray.direction = ctx.forward;
                return ray;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c;
                if (time > 0.) c.status = CameraCalibrationStatus.Lens;
                c.invalid_value = -1.;
                return c;
            }
        "#;
        let abi = programs::abi();
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &abi, source, Path::new("timed-lens.slang"), "timedlens",
        )?);
        assert!(program.uses_time(&abi)?);
        let words = program.inputs.pack(&Default::default(), |_, _| unreachable!())?;
        let mut state = State {node: "hero".into(), program, standard_camera: false, words, offset: 0, focus: -1., time: None, evaluated: Default::default()};
        assert!(state.calibration(1.)?.is_none());
        state.time = Some(1.);
        assert_eq!(state.calibration(1.).unwrap_err().to_string(),
            "camera \"hero\" at sample time 1 s: invalid projective camera calibration: lens = -1, expected > 0 mm");
        Ok(())
    }
}
