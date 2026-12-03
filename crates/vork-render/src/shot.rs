//! Complete ordered shot rendering, encoding and CPU output delivery.
pub(crate) mod export_identity;
pub mod worker;
pub use crate::png_output::Output;
use crate::png_output::{FrameOutputWriter, Outputs};
use crate::{FRAMES_IN_FLIGHT, FrameSlot, InstalledScene, Renderer, constants};
use anyhow::{Context, Result};
use vork_limits::{EXR_FRAME_FIELD, OUTPUT_FRAME_DIGITS};
use crate::failure::{FailureKind, device, panicked, scene as scene_error, setup};

macro_rules! ensure_usage {
    ($condition:expr, $($message:tt)*) => {
        if !$condition { return Err(anyhow::anyhow!($($message)*).context(FailureKind::Usage)); }
    };
}
use std::{
    path::{Path, PathBuf},
    time::Instant,
    sync::Arc,
};
use vork_encode::{Backend, EncodeSettings, Encoder};
use vork_scene::Scene;
/// A still has two coordinates: the instant to sample and the integer used to
/// identify that picture in every destination.
pub(crate) struct Still {
    pub request: vork_time::Request,
    pub index: u32,
    pub time: f32,
}

/// A caller-owned stop flag, also usable through the supervisor's shared mapping.
pub trait StopSignal: Send + Sync {
    fn requested(&self) -> bool;
    /// Session replacement may retire a still before publishing its file.
    fn superseding(&self) -> bool { false }
}
impl StopSignal for std::sync::atomic::AtomicBool {
    fn requested(&self) -> bool { self.load(std::sync::atomic::Ordering::Relaxed) }
}

/// Half-open range in one declared, fixed-seed exposure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleWindow {
    pub first: usize,
    pub end: usize,
    pub budget: usize,
}

/// Output and scheduling values for a shot; structural GPU resources stay installed.
#[derive(Clone)]
pub struct Shot {
    /// Finish submitted frames and close output files when requested by the caller.
    pub stop: Option<Arc<dyn StopSignal>>,
    /// Destination for a single display-referred RGBA8 still.
    pub sample_window: Option<SampleWindow>,
    pub reply_pixels: Option<Arc<std::sync::OnceLock<Vec<u8>>>>,
    pub scene: PathBuf,
    /// Empty selects the built-in control set and every scene-declared AOV.
    pub outputs: Vec<Output>,
    pub out: Vec<vork_scene::v2::OutputDestination>,
    pub at: Option<vork_time::Clock>,
    /// First and last frame index to render (inclusive, absolute; Blender's
    /// frame start/end). None selects the clip's first or last frame.
    pub frame_start: Option<usize>,
    pub frame_end: Option<usize>,
    pub resolution: Option<[u32; 2]>,
    /// Render settings: the profile (None = `std/final`) and explicit values above
    /// it (`settings`), replacing the profile's seed, samples and denoise intent.
    pub profile: Option<vork_scene::Profile>,
    /// Call fields: resolution, fps, seed, samples and denoise.
    pub settings: serde_json::Map<String, serde_json::Value>,
    #[cfg(any(test, feature = "test-support"))]
    pub test_techniques: serde_json::Map<String, serde_json::Value>,
    /// Skip the movie soundtrack while keeping scene audio available to animation.
    pub no_audio: bool,
    /// Write a chunk export identity even when no frame range was supplied.
    pub export_identity: bool,
    /// Build version embedded by the executable driving this render.
    pub build_version: Option<&'static str>,
    pub no_write: bool,
    pub gpu_only: bool,
    pub diagnostics: bool,
    /// Blender ImageFormatSettings.exr_codec; defaults to lossless ZIP (16 scanlines).
    pub exr_codec: crate::ExrCodec,
    /// Bits per component of PNG colour (still and directory frames); defaults to 8.
    pub png_depth: crate::PngDepth,
    /// A kept-alive session's first picture: one sample, no denoise, labelled in the
    /// receipt and the sidecar; never a final output. A one-shot render never sets it.
    pub provisional: bool,
    /// Rewrites loaded content with resolved settings (and the scene file's directory)
    /// before renderer-support validation and the resolution override.
    pub edit: Option<SceneEdit>,
    /// The authored scene document, when a caller holds it in memory (a kept-alive
    /// worker's patched document); `scene` then only names the file for paths and
    /// diagnostics and is not read.
    pub document: Option<Vec<u8>>,
}
/// A caller's scene rewrite, such as a caller-provided content transform.
pub type SceneEdit = fn(&mut vork_scene::Scene, &Path) -> Result<()>;

/// Finished files and their timings, retaining GPU ownership until dropped.
/// Library callers reclaim resources normally. A one-shot process can exit with
/// this value alive after flushing its output, avoiding redundant driver teardown.
/// External video decoders are reaped before a process exit can close their pipes.
/// With hardware video, drop this before std::process::exit/libc exit; only _exit
/// may skip the drop without running driver exit hooks.
pub struct RenderedShot {
    pub report: serde_json::Value,
    installation: Installation,
    // Drop dependent frame and scene resources before the device for library use.
    _encoders: Vec<Encoder>,
    _slots: Vec<FrameSlot>,
    /// None for a 2D canvas: it installs no 3D scene.
    _scene: Option<Box<InstalledScene>>,
    /// A 2D canvas's document and GPU side.
    _canvas: Option<Box<crate::canvas::Kept>>,
    _renderer: Option<Arc<Renderer>>,
    /// The install identity this shot rendered under (delivery shape and resolved settings).
    delivery: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Installation {
    None,
    New,
    Reused,
}

impl Installation {
    fn picture(reused: bool) -> Self {
        if reused { Self::Reused } else { Self::New }
    }
}

/// A world after profile and ordered call overrides, before device-specific
/// denoise selection. Scoped to a single worker publication.
struct AdmittedLook {
    scene: Arc<Scene>,
    call: crate::canvas::LookOverrides,
    notices: crate::warnings::Notices,
    /// Source admission can reflect a material. A new delivery installation
    /// inherits those lookups even when the matching CPU look skips reflection.
    compiler: Option<vork_slang::InstalledInputs>,
}
impl AdmittedLook {
    fn new(scene: Arc<Scene>, call: crate::canvas::LookOverrides, notices: crate::warnings::Notices) -> Self {
        let compiler = crate::programs::session_inputs::current().map(|capture| capture.lock().unwrap().clone());
        Self { scene, call, notices, compiler }
    }

    fn replay(&self) -> Result<(Arc<Scene>, crate::warnings::Notices)> {
        if let Some(inputs) = &self.compiler && let Some(capture) = crate::programs::session_inputs::current() {
            capture.lock().unwrap().include(inputs)?;
        }
        self.notices.replay();
        Ok((self.scene.clone(), self.notices.clone()))
    }
}

/// GPU owners a kept-alive worker lends to a shot and takes back afterwards
/// (`RenderedShot::into_retained`). The worker proves the document current; the
/// shot checks the delivery shape and resolved settings, and reinstalls on the
/// retained device when they differ.
pub struct Retained {
    pub renderer: Renderer,
    /// An installation with the delivery identity it was installed under.
    pub installed: Option<(InstalledScene, String)>,
    /// A 2D canvas's document and GPU side, reused when the next render resolves to the same scene.
    pub(crate) canvas: Option<crate::canvas::Kept>,
}

/// Pass ownership through the worker and nested render scopes without putting
/// each installation result and its intermediate moves on the caller's stack.
struct RetainedState {
    progressive_slot: Option<Box<FrameSlot>>,
    renderer: Arc<Renderer>,
    installed: Option<(Box<InstalledScene>, String)>,
    canvas: Option<Box<crate::canvas::Kept>>,
}

impl RenderedShot {
    /// Keep the device and installation for another shot. Output delivery has
    /// completed, so frame rings and finished encoders are released here.
    pub fn into_retained(self) -> Option<Retained> {
        self.into_retained_state().map(|RetainedState { renderer, installed, canvas, .. }| Retained {
            renderer: Arc::into_inner(renderer).expect("public shot owns its renderer"),
            installed: installed.map(|(scene, delivery)| (*scene, delivery)),
            canvas: canvas.map(|canvas| *canvas),
        })
    }

    fn into_retained_state(self) -> Option<RetainedState> {
        let Self { _encoders, mut _slots, mut _scene, _canvas, _renderer, delivery, .. } = self;
        drop(_encoders);
        if let Some(scene) = &mut _scene && crate::frame::RayHistory::supports(scene) {
            scene.ray_history = _slots.pop().and_then(FrameSlot::into_ray_history).map(Box::new);
        }
        drop(_slots);
        _renderer.map(|renderer| RetainedState { renderer, progressive_slot: None, installed: _scene.map(|scene| (scene, delivery)), canvas: _canvas })
    }
    /// A 2D canvas's result: no 3D installation.
    pub(crate) fn canvas(report: serde_json::Value, install_reused: bool, encoders: Vec<Encoder>, renderer: Arc<Renderer>, canvas: crate::canvas::Kept) -> Self {
        Self { report, installation: Installation::picture(install_reused), _encoders: encoders, _slots: Vec::new(), _scene: None, _canvas: Some(Box::new(canvas)), _renderer: Some(renderer), delivery: String::new() }
    }
    /// End a successful one-shot process after its caller has flushed reports.
    /// File writers and encoders have finished. Reap any live video decoders
    /// at the process boundary. Library callers reclaim owners by dropping this value.
    #[doc(hidden)]
    pub fn exit_process(mut self) -> ! {
        let code = if self.report["interrupted"] == true { 130 } else { 0 };
        // Stop workers here, once the caller has chosen to exit. A completed
        // shot can otherwise transfer its installation to a retained render.
        if let Some(installed) = &mut self._scene {
            for footage in installed.footage.values_mut() { footage.finish(); }
        }
        // The output is delivered; what this process compiled reaches the disk before it ends.
        if let Some(renderer) = &self._renderer {
            renderer.finish_pipeline_save();
            if let Err(error) = renderer.errors.health().session.check() {
                eprintln!("Error: {error:#}");
                exit_gpu_lost();
            }
        }
        if code == 0 {
            crate::slang_forward::finish_path_stage_trace();
        }
        exit_process(code)
    }
}
/// End a process that keeps GPU owners alive, after every output is delivered
/// and every Rust stream is flushed (one-shot renders and kept-alive workers).
/// The caller has finished its pipeline-cache save (`Renderer::finish_pipeline_save`);
/// a save still running here is abandoned, and the store keeps its previous entries.
#[doc(hidden)]
pub fn exit_process(code: i32) -> ! {
    // An installation can own live compositor and paint decoders. Reap them
    // before process exit bypasses their drops and closes their readers.
    crate::footage::stop_decoders_for_exit();
    // This boundary skips Rust drops; deliver queued diagnostics before exiting.
    vork_slang::progress::finish_events();
    // _exit skips the pipeline cache's destructor. Its Metal binary archive
    // backs onto temporary files (read lazily while the process runs);
    // remove them here, after every output is delivered. Live owners and
    // any unfinished background compiles keep the in-memory archive. A
    // serialization in flight finishes first, so its file is removed too;
    // nothing is serialized or published afterwards.
    #[cfg(target_os = "macos")]
    wgpu::hal::metal::release_archive_files_for_exit();
    immediate_exit(code)
}

/// After a terminal loss the archive may be in a driver call. Reap the decoder
/// children, but never acquire the archive lock or run driver exit handlers.
pub fn exit_gpu_lost() -> ! {
    crate::footage::stop_decoders_for_exit();
    vork_slang::progress::finish_events();
    immediate_exit(4)
}

fn immediate_exit(code: i32) -> ! {
    // libc exit can run CUDA/NVENC atexit hooks against intentionally live
    // owners. On Unix, the OS reclaims completed resources and discards
    // unfinished optional compiler work without driver teardown. Windows
    // process exit still runs main-thread TLS destructors; their GPU owners
    // must tolerate other thread-local registries already being destroyed.
    #[cfg(unix)]
    // SAFETY: Shot::render joined file writers, reaped muxers and finished
    // outputs; the caller flushed Rust streams before consuming this value.
    unsafe { libc::_exit(code) }
    #[cfg(not(unix))]
    std::process::exit(code)
}
impl Default for Shot {
    fn default() -> Self {
        Self {
            reply_pixels: None,
            stop: None,
            sample_window: None,
            scene: PathBuf::new(),
            outputs: vec![Output::Color],
            out: Vec::new(),
            at: None,
            frame_start: None,
            frame_end: None,
            resolution: None,
            profile: None,
            settings: Default::default(),
            #[cfg(any(test, feature = "test-support"))]
            test_techniques: Default::default(),
            no_audio: false,
            export_identity: false,
            build_version: None,
            no_write: false,
            gpu_only: false,
            diagnostics: false,
            exr_codec: Default::default(),
            png_depth: Default::default(),
            provisional: false,
            edit: None,
            document: None,
        }
    }
}
// Thread CPU time excludes time blocked on GPU completion or encoder backpressure.
#[cfg(unix)]
fn thread_cpu_ms() -> Option<f64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid writable timespec and the current thread's clock ID.
    let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    (result == 0).then_some(t.tv_sec as f64 * 1000. + t.tv_nsec as f64 / 1e6)
}
#[cfg(not(unix))]
fn thread_cpu_ms() -> Option<f64> {
    None
}
fn cpu_elapsed(start: Option<f64>) -> Option<f64> {
    start.zip(thread_cpu_ms()).map(|(a, b)| (b - a).max(0.))
}
// Deliver only accepted frames; native surfaces and portable copies belong to
// the output ring until their consumers release them.
/// The frames a sequence of per-frame files refused and skipped, for the 3D and the canvas
/// frame loops alike. A refused frame (`FrameRefused`: its values were rejected, non-finite
/// radiance or a view's non-finite colour, say) writes nothing; later frames do not depend on
/// it, so the rest of the range renders, and the render then fails with the refusals,
/// leaving its output without meta.json.
#[derive(Default)]
pub(crate) struct Refusals {
    frames: Vec<(u32, String)>,
    /// Whether any refusal was not the scene's (an authored program's): then the summary is not either.
    device: bool,
}
impl Refusals {
    /// Record `error` as output frame `index`'s refusal and warn; false when it is no refusal,
    /// and the caller's error stands.
    pub(crate) fn skip(&mut self, index: u32, error: &anyhow::Error) -> bool {
        let Some(refusal) = crate::failure::cause::<crate::FrameRefused>(error) else { return false };
        eprintln!("warning: frame {index} refused and not written: {refusal}");
        self.frames.push((index, refusal.0.clone()));
        self.device |= crate::failure::kind(error) != Some(FailureKind::Scene);
        true
    }
    pub(crate) fn count(&self) -> usize { self.frames.len() }
    /// The render's result once the other frames are written: the refusals, when there were any.
    /// Withholding meta.json leaves the output marked incomplete, and the exit status reports them.
    pub(crate) fn finish(&self, frames: usize) -> Result<()> {
        if self.frames.is_empty() { return Ok(()); }
        let mut reasons: Vec<&str> = self.frames.iter().map(|(_, reason)| reason.as_str()).collect();
        reasons.sort_unstable();
        reasons.dedup();
        let list = self.frames.iter().map(|(index, _)| index.to_string()).collect::<Vec<_>>().join(", ");
        let summary = anyhow::anyhow!("{} of {frames} frames refused and not written ({}): {list}; the other frames were written, without meta.json",
            self.frames.len(), reasons.join("; "));
        Err(if self.device { device(summary) } else { scene_error(summary) })
    }
}
fn push_encoders(encoders: &mut [Encoder], slot: &mut FrameSlot, frame: usize, submission: &wgpu::SubmissionIndex) -> Result<f64> {
    if encoders.is_empty() {
        slot.ring.frame = Some(frame);
        return Ok(0.);
    }
    let start = Instant::now();
    let output = slot.view.output.clone();
    for (encoder, surface) in encoders.iter_mut().zip(&mut slot.ring.encoder_surfaces) {
        encoder.push(frame as u64, output.clone(), surface, submission).map_err(device)?;
    }
    slot.ring.frame = Some(frame);
    crate::timing::encoded(start);
    Ok(start.elapsed().as_secs_f64() * 1000.)
}
/// File sidecars retain the destination name, including its format, without an
/// EXR frame placeholder: `x.%06d.exr` → `x.exr.meta.json`, `exr/%06d.exr` →
/// `exr/meta.json` (as a directory destination).
pub(crate) fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    use std::ffi::{OsStr, OsString};
    let original = path.file_name().unwrap_or_default();
    let mut name = if let Some((before, after)) = crate::output_run::split_field(original) {
        let bytes = before.as_encoded_bytes();
        let end = bytes.iter().rposition(|b| !matches!(b, b'.' | b'_' | b'-')).map_or(0, |i| i + 1);
        // SAFETY: trimming only trailing ASCII bytes preserves an OsStr boundary.
        let mut name = OsString::from(unsafe { OsStr::from_encoded_bytes_unchecked(&bytes[..end]) });
        name.push(after);
        name
    } else {
        original.to_owned()
    };
    let bytes = name.as_encoded_bytes();
    if bytes.starts_with(b".") && !bytes[1..].contains(&b'.') {
        name.clear();
    } else {
        name.push(".");
    }
    name.push(suffix);
    path.with_file_name(name)
}

pub(crate) fn report_adapter(info: &wgpu::AdapterInfo) {
    let identity = serde_json::json!({
        "name": info.name,
        "driver": info.driver,
        "driver_info": info.driver_info,
        "backend": format!("{:?}", info.backend),
    });
    vork_slang::progress::line(format!("adapter: {identity}"));
}

/// A trailing separator (`frames.v2/`) marks a directory destination.
pub(crate) fn directory_marked(path: &Path) -> bool {
    path.as_os_str().to_string_lossy().ends_with(std::path::is_separator)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Destination { Directory, Png, Exr, Video, Audio, Unknown }
impl Destination {
    pub(crate) fn of(path: &Path) -> Self {
        if directory_marked(path) { return Self::Directory; }
        match path.extension() {
            None => Self::Directory,
            Some(e) if e.eq_ignore_ascii_case("png") => Self::Png,
            Some(e) if e.eq_ignore_ascii_case("exr") => Self::Exr,
            Some(e) if e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("mov") => Self::Video,
            Some(e) if e.eq_ignore_ascii_case("wav") => Self::Audio,
            _ => Self::Unknown,
        }
    }
}
pub(crate) fn video_destination(path: &Path) -> bool { Destination::of(path) == Destination::Video }
pub(crate) fn mp4_destination(path: &Path) -> bool {
    video_destination(path) && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
}
pub(crate) fn recognized_destination(path: &Path) -> bool { Destination::of(path) != Destination::Unknown }
pub(crate) fn png_destination(path: &Path) -> bool { Destination::of(path) == Destination::Png }
pub(crate) fn exr_destination(path: &Path) -> bool { Destination::of(path) == Destination::Exr }

fn validate_still_time(at: Option<&vork_time::Clock>, frame_start: Option<usize>, frame_end: Option<usize>) -> Result<()> {
    ensure_usage!(at.is_none_or(|t| t.exact() >= Default::default()), "--at must be nonnegative and finite");
    ensure_usage!(at.is_none() || (frame_start.is_none() && frame_end.is_none()),
        "--at selects one still; it cannot be combined with --frame-start or --frame-end");
    Ok(())
}

fn selected_range(render: &DeliveryScene, start: Option<usize>, end: Option<usize>) -> Result<(usize, usize, usize)> {
    let frames = frame_count(&render.duration, render.fps).map_err(scene_error)?;
    let first = start.unwrap_or(0);
    let last = end.unwrap_or(frames - 1);
    ensure_usage!(first <= last && last < frames,
        "frame range {first}..{last} must lie within the clip's frames 0..{} (render.fps x render.duration) with start <= end",
        frames - 1);
    Ok((frames, first, last))
}

fn validate_png_count(path: &Path, multiple: bool) -> Result<()> {
    ensure_usage!(!png_destination(path) || !multiple,
        "--out {}: a PNG file is one still; add --at SECONDS, or use a directory for every frame",
        path.display());
    Ok(())
}

fn validate_world_outputs(outputs: &[Output], aovs: &[vork_scene::v2::Aov]) -> Result<()> {
    for output in outputs {
        if let Output::Aov(name) = output {
            ensure_usage!(name == "shadow_catcher" || aovs.iter().any(|a| &a.name == name), "unknown AOV output {name}");
        }
    }
    Ok(())
}

/// Delivery facts published by the worker for read-ahead admission.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct DeliveryScene {
    fps: vork_scene::Time,
    duration: vork_time::Clock,
    resolution: [u32; 2],
    aovs: Vec<vork_scene::v2::Aov>,
    omitted_delivery: vork_scene::v2::DeliveryOmissions,
    canvas: bool,
    // The largest relative stage suffices: each extent is monotone in the scale.
    relative_stage: Option<vork_scene::v2::CompositeResolution>,
}

impl DeliveryScene {
    fn from_scene(scene: &Scene) -> Self {
        Self { fps: scene.render.fps, duration: scene.render.duration.clone(),
            resolution: scene.render.resolution, aovs: scene.render.aovs.clone(),
            omitted_delivery: scene.omitted_delivery(), canvas: scene.is_canvas(), relative_stage: None }
    }

    fn for_read_ahead(scene: &Scene) -> Self {
        use vork_scene::v2::{CompositeEntry, CompositeResolution};
        let largest = |entries: &[CompositeEntry]| entries.iter().filter_map(|entry| match entry {
            CompositeEntry::Node(node) => match node.resolution {
                Some(CompositeResolution::Relative(scale)) => Some(scale),
                _ => None,
            },
            _ => None,
        }).fold(1.0, f64::max);
        let mut scale = largest(scene.compositor());
        // Canvas groups draw on the output grid. Embedded pictures have their own grid.
        if scene.is_canvas() {
            scene.visit_space_nodes(|node, boundary| {
                if !boundary && let Some(group) = &node.composition {
                    scale = scale.max(largest(&group.compositor));
                }
            });
        }
        Self { relative_stage: (scale > 1.).then_some(CompositeResolution::Relative(scale)),
            ..Self::from_scene(scene) }
    }
}

struct DeliveryPlan {
    first: usize,
    last: usize,
    still: Option<Still>,
    implicit_still: bool,
    exr_rate: (i32, u32),
    fps: vork_scene::Time,
}

fn exr_rate(fps: vork_scene::Time) -> Result<(i32, u32)> {
    let convert = || {
        let numerator = i32::try_from(fps.numerator()).context("EXR rate numerator exceeds i32")?;
        let denominator = u32::try_from(fps.denominator()).context("EXR rate denominator exceeds u32")?;
        Ok((numerator, denominator))
    };
    convert().map_err(scene_error)
}

fn plan_delivery(render: &DeliveryScene, paths: &[PathBuf], outputs: &[Output],
    at: Option<&vork_time::Clock>, start: Option<usize>, end: Option<usize>, reply_pixels: bool,
    depth: crate::PngDepth) -> Result<DeliveryPlan> {
    let (frames, first, last) = selected_range(render, start, end)?;
    if paths.iter().any(|path| Destination::of(path) == Destination::Audio) {
        return Ok(DeliveryPlan {first, last, still: None, implicit_still: false, exr_rate: (1, 1), fps: render.fps});
    }
    let mut pictures = paths.iter().filter(|path| !video_destination(path)).peekable();
    let implicit = at.is_none() && start.is_none() && end.is_none() && frames > 1
        && (reply_pixels || (pictures.peek().is_some() && pictures.all(|path| png_destination(path))));
    validate_still_time(at, start, end)?;
    let still = at.cloned().map(vork_time::Request::Authored)
        .or_else(|| implicit.then_some(vork_time::Request::Frame(0, render.fps)))
        .map(|request| -> Result<Still> {
            Ok(Still { time: request.numeric()?, index: request.nearest_frame(render.fps)?, request })
        }).transpose().context(FailureKind::Usage)?;
    let video = paths.iter().any(|path| video_destination(path));
    if render.canvas {
        ensure_usage!(outputs.iter().all(|o| *o == Output::Color), "a 2D canvas has one channel, color; depth, motion, object IDs and AOVs are 3D outputs");
        ensure_usage!(depth == crate::PngDepth::Eight, "--png-depth 16: a 2D canvas is 8-bit");
        ensure_usage!(!video || still.is_none(), "--at selects one still; a video renders every frame");
    } else {
        validate_world_outputs(outputs, &render.aovs)?;
    }
    let mut rate = (1, 1);
    for path in paths {
        validate_png_count(path, first != last && still.is_none())?;
        if exr_destination(path) {
            rate = exr_rate(render.fps)?;
        }
        if video_destination(path) {
            let [w, h] = render.resolution;
            ensure_usage!(w % 2 == 0 && h % 2 == 0, "video output requires even dimensions");
            ensure_usage!(!path.is_dir(), "video output path is a directory: {}", path.display());
        }
    }
    for path in paths.iter().filter(|path| video_destination(path)) {
        vork_encode::validate_video_rate(render.fps, path).context(FailureKind::Usage)?;
        vork_encode::validate_video_clock(render.fps, (last + 1 - first) as u64, path).map_err(device)?;
    }
    Ok(DeliveryPlan {first, last, still, implicit_still: implicit, exr_rate: rate, fps: render.fps})
}

fn validate_video_options(at: bool, has_picture: bool, no_write: bool, gpu_only: bool) -> Result<()> {
    ensure_usage!(!at || has_picture, "--at with video requires a .png, directory or EXR still destination");
    ensure_usage!(!no_write && !gpu_only, "video output cannot be combined with --no-write or --gpu-only");
    Ok(())
}

fn validate_audio_options(all_audio: bool, at: bool, gpu_only: bool, outputs: &[Output], provisional: bool, depth: crate::PngDepth) -> Result<()> {
    ensure_usage!(all_audio, "mixed WAV and picture destinations are not built yet; render them in separate calls");
    ensure_usage!(!at && !gpu_only, "WAV renders a frame range; omit --at and --gpu-only");
    ensure_usage!(outputs.is_empty() && !provisional && depth != crate::PngDepth::Sixteen,
        "WAV does not accept picture outputs, provisional output or PNG depth");
    Ok(())
}

fn validate_png_depth(depth: crate::PngDepth, no_write: bool, gpu_only: bool, paths: &[PathBuf], outputs: &[Output]) -> Result<()> {
    ensure_usage!(depth != crate::PngDepth::Sixteen
        || (!no_write && !gpu_only && paths.iter().any(|p| !video_destination(p) && !exr_destination(p))
            && (outputs.is_empty() || outputs.contains(&Output::Color))),
        "--png-depth 16 requires PNG colour output");
    Ok(())
}

fn validate_picture_name(path: &Path) -> Result<()> {
    ensure_usage!(recognized_destination(path),
        "--out {}: unrecognized extension; use .png (one still), .exr (with {EXR_FRAME_FIELD}), .mp4, .mov, or a directory (no extension, or end the path with /)",
        path.display());
    ensure_usage!(!png_destination(path) || !has_frame_pattern(path),
        "--out {}: PNG frame patterns are unsupported; use a directory (every frame as {}.png) or {EXR_FRAME_FIELD}.exr",
        path.display(), "N".repeat(OUTPUT_FRAME_DIGITS));
    ensure_usage!(!exr_destination(path) || path.file_name().is_some_and(|n| n.to_string_lossy().contains(EXR_FRAME_FIELD)),
        "EXR destination requires a {EXR_FRAME_FIELD} frame placeholder");
    Ok(())
}

pub(crate) fn validate_unique_destinations(out: &[PathBuf]) -> Result<()> {
    for (i, path) in out.iter().enumerate() {
        ensure_usage!(
            !out[..i].contains(path),
            "duplicate output path: {}",
            path.display()
        );
    }
    Ok(())
}

/// `chunk` is the run's frame range (None for a whole clip or a still); a chunk of a sequence names its own sidecars.
pub(crate) fn sidecar_path(path: &Path, suffix: &str, chunk: Option<&std::ops::RangeInclusive<u32>>) -> PathBuf {
    match Destination::of(path) {
        Destination::Directory | Destination::Exr => crate::output_run::sidecar(path, suffix, chunk),
        Destination::Png | Destination::Video => sidecar(path, suffix),
        _ => path.join(suffix),
    }
}
pub(crate) fn write_sidecar(path: &Path, suffix: &str, chunk: Option<&std::ops::RangeInclusive<u32>>, bytes: &[u8]) -> Result<PathBuf> {
    let path = sidecar_path(path, suffix, chunk);
    crate::output_run::write_atomic(&path, bytes)?;
    Ok(path)
}

/// Frame placeholders belong to the basename; parent directories are literal.
pub(crate) fn has_frame_pattern(path: &Path) -> bool {
    let Some(name) = path.file_name() else { return false; };
    let name = name.to_string_lossy();
    if name.contains("##") {
        return true;
    }
    let bytes = name.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        // A doubled percent is a literal percent in printf syntax.
        if bytes.get(i) == Some(&b'%') {
            i += 1;
            continue;
        }
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if bytes.get(i) == Some(&b'd') {
            return true;
        }
    }
    false
}

fn resolve_outputs(outputs: Vec<Output>, aovs: &[vork_scene::v2::Aov]) -> Vec<Output> {
    if !outputs.is_empty() {
        return outputs;
    }
    Output::builtins()
        .chain(aovs.iter().map(|aov| Output::Aov(aov.name.clone())))
        .collect()
}

impl Shot {
    /// Check options that do not need an open scene, a device or an encoder.
    /// The session also uses this before letting a replacement stop pending work.
    pub fn validate_request_options(&self) -> Result<()> {
        vork_scene::CallOverrides::resolve(self.settings.clone()).context(FailureKind::Usage)?;
        let paths: Vec<_> = self.out.iter().map(|d| d.file.clone()).collect();
        ensure_usage!(!paths.is_empty() || self.reply_pixels.is_some(), "at least one output destination is required");
        crate::output_device::target(&self.out)?;
        validate_png_depth(self.png_depth, self.no_write, self.gpu_only, &paths, &self.outputs)?;
        let audio = |path: &PathBuf| Destination::of(path) == Destination::Audio;
        if paths.iter().any(audio) {
            return validate_audio_options(paths.iter().all(audio), self.at.is_some(), self.gpu_only,
                &self.outputs, self.provisional, self.png_depth);
        }
        for path in &paths { validate_picture_name(path)?; }
        validate_unique_destinations(&paths)?;
        if paths.iter().any(|p| video_destination(p)) {
            validate_video_options(self.at.is_some(), paths.iter().any(|p| !video_destination(p)), self.no_write, self.gpu_only)?;
        }
        Ok(())
    }

    /// Only a plain color still can interrupt without consulting the worker's
    /// scene, installed camera and encoder. Other requests run in arrival order.
    pub fn admits_eager_replacement(&self, scene: &DeliveryScene) -> bool {
        !self.settings.contains_key("camera")
            && self.outputs == [Output::Color]
            && self.png_depth == crate::PngDepth::Eight
            && self.out.iter().all(|d| png_destination(&d.file)
                && d.display.is_none() && d.color_space.is_none())
            && self.validate_request_options().is_ok() && self.validate_scene_options(scene.clone(), None).is_ok()
    }

    /// Validate the requested delivery against the decoded publication, before
    /// the worker gives the shot ownership of its installation and sample prefix.
    fn validate_scene_options(&self, mut scene: DeliveryScene, decoded: Option<&worker::Decoded>) -> Result<()> {
        let default_profile;
        let profile = match &self.profile {
            Some(profile) => profile,
            None => {
                default_profile = vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?;
                &default_profile
            }
        };
        let call = vork_scene::CallOverrides::resolve(self.settings.clone()).context(FailureKind::Usage)?;
        profile.resolve(&call.settings).context(FailureKind::Usage)?;
        let defaults = profile.delivery_defaults();
        let effective = defaults.resolve(&call, scene.omitted_delivery);
        scene.fps = effective.fps.unwrap_or(scene.fps);
        scene.resolution = self.resolution.or(effective.resolution).unwrap_or(scene.resolution);
        let paths = self.out.iter().map(|d| d.file.clone()).collect::<Vec<_>>();
        plan_delivery(&scene, &paths, &self.outputs, self.at.as_ref(), self.frame_start,
            self.frame_end, self.reply_pixels.is_some(), self.png_depth)?;
        if let Some(decoded) = decoded {
            let audio_only = !paths.is_empty() && paths.iter().all(|p| Destination::of(p) == Destination::Audio);
            decoded.validate_overrides(&call, defaults, self.resolution, audio_only)?;
        } else if let (Some(size), Some(stage)) = (effective.resolution, scene.relative_stage) {
            stage.extent(size).map_err(scene_error)?;
        }
        Ok(())
    }

    pub fn render(self) -> Result<RenderedShot> {
        // Device startup follows source admission and must finish before any error can
        // return to the caller and tear down the process or GPU runtime.
        let loss = crate::failure::SessionLoss::default();
        let result = std::thread::scope(|scope| self.render_scoped_with(scope, None, None, None, None, loss.clone(), Default::default()));
        crate::failure::after_gpu(&loss, result)
    }

    /// Render with a kept-alive worker's device and, when its delivery identity
    /// matches, its installation. Both come back in the result; on an error they
    /// are dropped with it, so a failed request cannot leave a half-updated install.
    /// A device that lacks what the scene needs is replaced by one that provides it
    /// (`Renderer::providing`), and the installation is built again on that one.
    pub fn render_retained(self, retained: Retained) -> Result<RenderedShot> {
        let loss = retained.renderer.errors.health().session.clone();
        let Retained { renderer, installed, canvas } = retained;
        let retained = RetainedState {
            progressive_slot: None, renderer: Arc::new(renderer),
            installed: installed.map(|(scene, delivery)| (Box::new(scene), delivery)),
            canvas: canvas.map(Box::new),
        };
        let result = std::thread::scope(|scope| self.render_scoped_with(scope, Some(retained), None, None, None, loss.clone(), Default::default()));
        crate::failure::after_gpu(&loss, result)
    }

    /// Render the exact expansion against which the worker established identity,
    /// with what the worker holds: nothing before its first device.
    fn render_retained_decoded(self, retained: Option<RetainedState>, decoded: worker::SessionInput<'_>, pages: crate::install::StaticResources, opened: crate::footage::Opened, loss: crate::failure::SessionLoss) -> Result<RenderedShot> {
        std::thread::scope(|scope| self.render_scoped_with(scope, retained, Some(decoded), Some(pages), Some(opened), loss, Default::default()))
    }

    fn render_scoped_with<'scope>(self, scope: &'scope std::thread::Scope<'scope, '_>, retained: Option<RetainedState>, mut decoded: Option<worker::SessionInput<'_>>, pages: Option<crate::install::StaticResources>, opened: Option<crate::footage::Opened>, loss: crate::failure::SessionLoss, warnings: crate::warnings::Collector) -> Result<RenderedShot> {
        let _warning_scope = warnings.enter();
        let wall = Instant::now();
        let kept = retained.is_some() || decoded.is_some();
        let (previous_renderer, mut previous_install, mut previous_canvas, progressive_slot) = match retained {
            Some(RetainedState { renderer, installed, canvas, progressive_slot }) => (Some(renderer), installed, canvas, progressive_slot),
            None => (None, None, None, None),
        };
        let Self {
            scene: scene_path,
            outputs,
            out,
            at,
            frame_start,
            frame_end,
            resolution,
            profile,
            settings,
            #[cfg(any(test, feature = "test-support"))]
            test_techniques,
            no_audio,
            export_identity: requested_identity,
            build_version,
            no_write,
            gpu_only,
            diagnostics,
            exr_codec,
            png_depth,
            provisional,
            edit,
            stop,
            document,
            reply_pixels, sample_window,
        } = self;
        let destinations = out;
        let out: Vec<PathBuf> = destinations.iter().map(|d| d.file.clone()).collect();
        ensure_usage!(
            !out.is_empty() || reply_pixels.is_some(),
            "at least one output destination is required"
        );
        // What a destination asks for is refused before any encoder is probed.
        let target = crate::output_device::target(&destinations)?;

        validate_png_depth(png_depth, no_write, gpu_only, &out, &outputs)?;
        if !no_write && !gpu_only {
            for path in &out {
                if video_destination(path) {
                    let dependency = vork_encode::validate_video_output(path).map_err(device)?;
                    vork_encode::validate_video_clock_capabilities(|| {
                        crate::ffmpeg_cache::clock_help(&dependency)
                    }).map_err(device)?;
                }
            }
        }
        let audio_only = !out.is_empty() && out.iter().all(|p| !directory_marked(p) && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")));
        let parse_start = Instant::now();
        let profile = match profile { Some(profile) => profile, None => vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)? };
        let profile_record = serde_json::json!({"name": profile.name, "version": profile.version, "base": profile.base, "path": profile.path, "clay": profile.clay});
        let overrides = vork_scene::CallOverrides::resolve(settings)
            .map_err(|error| error.context(FailureKind::Usage))?;
        let settings = profile.resolve(&overrides.settings).map_err(|error| error.context(FailureKind::Usage))?;
        let default_denoise = profile.default_denoise_fallback(&settings, &overrides)
            .map(|samples| (profile.name.clone(), samples, profile.keeps_sample_budget_on_fallback(&overrides)));
        #[cfg(any(test, feature = "test-support"))]
        let settings = vork_scene::test_settings(&settings, &test_techniques)?;
        // Until the device is asked for, everything that fails is the document, its files or
        // the call: each refusal below is the scene's unless it says otherwise.
        let base = decoded.as_ref().map_or_else(|| scene_path.parent().unwrap_or(Path::new(".")), |input| input.base);
        // Session revisions can read private snapshots and carry live state.
        // Chunk manifests are for independent, one-shot renders.
        let writable_export = !kept && !no_write && !gpu_only
            && (audio_only || out.iter().any(|path| mp4_destination(path)));
        ensure_usage!(!requested_identity || writable_export,
            "--export-identity requires a one-shot render that writes MP4 or WAV");
        let identify_export = writable_export
            && (requested_identity || frame_start.is_some() || frame_end.is_some());
        let export_inputs = identify_export.then(crate::programs::session_inputs::Capture::default);
        let _export_inputs = export_inputs.as_ref().map(|inputs| crate::programs::session_inputs::enter(Some(inputs.clone())));
        let opened = opened.or_else(|| previous_canvas.as_ref().map(|kept| kept.opened().clone()))
            .or_else(|| previous_install.as_ref().map(|(scene, _)| scene.opened.clone())).unwrap_or_default();
        let warnings = warnings.with_sources(&opened.files);
        let _warning_scope = warnings.enter();
        let identity = if identify_export { crate::InputIdentity::Export } else { crate::InputIdentity::Reuse };
        // Picture admission validates the edited scene. Audio admission validates before an edit.
        // Only a subsequent change can invalidate the content checks for this render.
        let edited_audio = audio_only && edit.is_some();
        let defaults = profile.delivery_defaults();
        let call = crate::canvas::LookOverrides::new(&overrides, defaults, resolution);
        let camera = overrides.camera.as_deref();
        let camera_validated = decoded.as_ref().is_some_and(|input| input.camera_validated);
        let select_camera = |scene: &mut Arc<Scene>, validated: bool| -> Result<()> {
            if let Some(camera) = crate::camera_program::camera_change(scene, base, camera, validated)? {
                Arc::make_mut(scene).render.camera = Some(camera.to_owned());
            }
            Ok(())
        };
        let published_canvas = decoded.as_ref().is_some_and(|input| input.published_canvas) && edit.is_none();
        let world_look = decoded.as_mut().and_then(|input| input.world_look.take()).filter(|_| !audio_only);
        let admitted = if let Some(look) = world_look.as_deref().and_then(Option::as_ref)
            .filter(|look| look.call == call && look.scene.render.settings == settings)
        {
            let (mut scene, notices) = look.replay()?;
            // The worker validated the selector against the same source revision.
            // When it is omitted, restore the open document's authored choice.
            let selected = camera.or_else(|| decoded.as_ref().and_then(|input| input.authored_camera()));
            if scene.render.camera.as_deref() != selected {
                Arc::make_mut(&mut scene).render.camera = selected.map(str::to_owned);
            }
            Some((scene, notices))
        } else {
            decoded.as_ref().filter(|input| input.published_canvas && !audio_only && camera.is_none())
                .and_then(|_| previous_canvas.as_ref()?.admitted(base, &settings, call))
        };
        let ((scene, files), admission_warnings) = if let Some((scene, notices)) = admitted {
            ((scene, None), notices)
        } else {
            let admitted = crate::warnings::Notices::capture(|| {
                let (scene, files) = if audio_only {
                    let mut scene = match (decoded, &document) {
                        (Some(input), _) => input.scene()?,
                        (None, Some(bytes)) => Arc::new(crate::decode_scene_document(bytes, &scene_path)?),
                        (None, None) => Arc::new(crate::load_scene_document(&scene_path)?),
                    };
                    if scene.render.settings != settings { Arc::make_mut(&mut scene).render.settings = settings; }
                    scene.validate_content(false).map_err(scene_error)?;
                    if let Some(edit) = edit { edit(Arc::make_mut(&mut scene), base).map_err(scene_error)?; }
                    select_camera(&mut scene, camera_validated)?;
                    let files = if identify_export {
                        crate::inspect_files(&scene, base, identity, &opened)
                            .context("cannot establish export identity")?
                    } else { None };
                    (scene, files)
                } else {
                    let picture_edit = edit.map(|edit| move |scene: &mut Scene, base: &Path| {
                        edit(scene, base)?;
                        crate::camera_program::apply_selection(scene, base, camera)
                    });
                    match (decoded, &document) {
                        (Some(input), _) => {
                            let mut scene = input.scene()?;
                            if edit.is_none() { select_camera(&mut scene, camera_validated)?; }
                            admit_validated_with_settings(scene, &scene_path, settings, &profile.name, picture_edit, identity, &opened).map_err(scene_error)?
                        }
                        (_, Some(bytes)) => {
                            let mut scene = Arc::new(crate::decode_scene_document(bytes, &scene_path)
                                .with_context(|| format!("load scene {}", scene_path.display())).map_err(scene_error)?);
                            if edit.is_none() { select_camera(&mut scene, false)?; }
                            admit_decoded_with_settings(scene, &scene_path, settings, &profile.name, picture_edit, identity, &opened).map_err(scene_error)?
                        }
                        (None, None) => {
                            let mut scene = Arc::new(crate::load_scene_document(&scene_path).with_context(|| format!("load scene {}", scene_path.display()))?);
                            if edit.is_none() { select_camera(&mut scene, false)?; }
                            Arc::make_mut(&mut scene).render.settings = settings;
                            crate::admit_scene(scene, &scene_path, &profile.name, picture_edit, identity, &opened, crate::validate)?
                        }
                    }
                };
                let scene = effective_scene(scene, &overrides, defaults, resolution, audio_only, edited_audio)?;
                Ok((scene, files))
            })?;
            if let Some(slot) = world_look {
                let ((scene, _), notices) = &admitted;
                *slot = Some(AdmittedLook::new(scene.clone(), call, notices.clone()));
            }
            admitted
        };
        // What the scene can encode for the display is refused with the scene's other errors, before device work.
        crate::output_device::admit(&scene, &destinations, target).map_err(scene_error)?;
        let raw_colors: std::collections::BTreeMap<_, _> = destinations.iter()
            .map(|destination| (destination.file.clone(), crate::output_device::RawColor::of(&scene, destination))).collect();
        let DeliveryPlan {first: first_frame, last: last_frame, still, implicit_still, exr_rate, fps} = plan_delivery(
            &DeliveryScene::from_scene(&scene), &out, &outputs, at.as_ref(), frame_start, frame_end,
            reply_pixels.is_some(), png_depth)?;
        let export_identity = if let Some(inputs) = &export_inputs {
            let keep_samples = default_denoise.as_ref().map(|(_, _, keep_samples)| *keep_samples);
            let proof = || export_identity::identify(&scene, base,
                files.context("scene input enumeration is incomplete")?,
                &profile, keep_samples, build_version, &opened, inputs);
            Some(proof().context("cannot establish export identity").map_err(scene_error)?)
        } else {
            None
        };
        let wav = |p: &PathBuf| {
            !directory_marked(p) && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        };
        if out.iter().any(wav) {
            validate_audio_options(out.iter().all(wav), at.is_some(), gpu_only, &outputs, provisional, png_depth)?;
            let mix = crate::audio::Mix::new_in(&scene, base, &opened).map_err(scene_error)?;
            let root = scene
                .render
                .root
                .as_deref()
                .map(|n| mix.node(n))
                .transpose().map_err(scene_error)?;
            let frames = mix.render_range(first_frame, last_frame, scene.render.fps, root).map_err(scene_error)?;
            let render_settings = serde_json::json!({
                "profile": profile_record, "samples": null, "adaptive": false, "denoise": false, "seed": null,
            });
            let mut sidecars = Vec::new();
            if !no_write {
                for path in &out {
                    std::fs::create_dir_all(
                        path.parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .unwrap_or(Path::new(".")),
                    )?;
                }
                // The owner picture delivery uses: lock the destinations, withdraw the previous
                // completion record before replacing any data, publish the new one last.
                let run = crate::output_run::OutputRun::begin(&out, None, false)?;
                for path in &out {
                    crate::output_run::write_wav(path, &frames)?;
                }
                let mut metadata = Vec::new();
                for path in &out {
                    let meta = sidecar(path, "meta.json");
                    let timings = sidecar(path, "timings.json");
                    let mut record = serde_json::json!({"version":1,"kind":"audio","fps":scene.render.fps,"frame_start":first_frame,"frame_end":last_frame,"warnings":[],"render_settings":render_settings,"audio":{"sample_rate":vork_audio::SAMPLE_RATE,"channels":["L","R"],"samples":frames.len()}});
                    if let Some(identity) = &export_identity {
                        export_identity::record(&mut record, identity, path)?;
                    }
                    metadata.push((meta.clone(), serde_json::to_vec(&record)?));
                    crate::output_run::write_atomic(
                        &timings,
                        &serde_json::to_vec(
                            &serde_json::json!({"version":1,"audio":true,"wall_ms":wall.elapsed().as_secs_f64()*1000.}),
                        )?,
                    )?;
                    sidecars.extend([meta, timings]);
                }
                run.complete(&metadata)?;
            }
            return Ok(RenderedShot {
                report: serde_json::json!({"audio":true,"sample_rate":vork_audio::SAMPLE_RATE,"samples":frames.len(),"frames":last_frame+1-first_frame,"wall_ms":wall.elapsed().as_secs_f64()*1000.,"render_settings":render_settings,"warnings":[],"sidecars":sidecars,"interrupted":false}),
                installation: Installation::None,
                _encoders: Vec::new(),
                _slots: Vec::new(),
                _scene: None,
                _canvas: None,
                _renderer: previous_renderer,
                delivery: String::new(),
            });
        }
        // Explicit selections replace only their numbered files. A still alongside video has its own index.
        let still_index = still.as_ref().map(|still| still.index);
        let selected = if let Some(index) = still_index {
            Some(index..=index)
        } else if frame_start.is_some() || frame_end.is_some() {
            Some(first_frame as u32..=last_frame as u32)
        } else {
            None
        };
        // A range of a sequence is a chunk: it names its own sidecars. A still keeps the output's.
        let chunk = selected.clone().filter(|_| still_index.is_none());
        let sound = if !no_audio && !no_write && !gpu_only && out.iter().any(|p| video_destination(p)) {
            crate::audio::MovieSound::prepare(
                &scene,
                base,
                first_frame,
                last_frame,
                &out, &opened,
            ).map_err(scene_error)?
        } else {
            None
        };
        // Reject scene/file problems before native adapter, device or encoder work.
        // The device is opened for what this scene needs. A retained device that provides
        // it is used as it is. One that does not is replaced, and what was installed on it
        // goes first: an installation never meets a device other than the one that made it.
        let needs = crate::rt::device_needs(&scene).map_err(scene_error)?;
        let device_reused = previous_renderer.as_ref().is_some_and(|renderer| renderer.provides(needs));
        if !device_reused {
            previous_install = None;
            previous_canvas = None;
        }
        // Receipts describe this request: creations and timings from earlier shots
        // on a retained device are excluded.
        let pipeline_timings_before: std::collections::BTreeMap<_, _> = previous_renderer.as_ref().filter(|_| device_reused)
            .map(|r| r.pipeline_timings().into_iter().collect()).unwrap_or_default();
        let shader_creation_start = previous_renderer.as_ref().filter(|_| device_reused).map_or(0, |r| crate::timing::creations(&r.device).len());
        let device_worker = scope.spawn(move || {
            loss.check()?;
            let held = match previous_renderer {
                Some(renderer) if renderer.provides(needs) => return Ok(renderer),
                Some(renderer) => match Arc::try_unwrap(renderer) {
                    Ok(renderer) => Some(renderer),
                    Err(renderer) => return renderer.beside(needs).map(Arc::new).map_err(setup),
                },
                None => None,
            };
            Renderer::providing_in(held, needs, loss).map(Arc::new).map_err(setup)
        });

        // A 2D canvas (composition: {space: "2d"}) renders through the canvas stage.
        if scene.is_canvas() {
            return crate::canvas::render(crate::canvas::Request {
                base: base.to_path_buf(),
                reply_pixels, sample_window, scene, call, out, outputs, still, first_frame, last_frame, selected, png_depth, exr_codec, raw_colors, display: target, no_write, gpu_only, diagnostics, stop, profile_record, export_identity, device_reused,
                sound, opened, kept: previous_canvas, published_canvas, admission_warnings,
            }, device_worker, &warnings, wall);
        }
        // HDR code values are written in 16 bits, whatever depth was asked for.
        let png_depth = target.png_depth(png_depth);
        let outputs = resolve_outputs(outputs, &scene.render.aovs);
        let scene_parse_ms = parse_start.elapsed().as_secs_f64() * 1000.;
        let at = still.as_ref().map(|still| still.time);
        let [w, h] = scene.render.resolution;
        // A trailing separator always names a directory, whatever its extension.
        let is_video = |path: &PathBuf| video_destination(path);
        let is_exr = |path: &PathBuf| exr_destination(path);
        let is_png = |path: &PathBuf| png_destination(path);
        for path in &out {
            validate_picture_name(path)?;
        }
        let video_paths: Vec<_> = out.iter().filter(|p| is_video(p)).collect();
        let directory_paths: Vec<_> = out.iter().filter(|p| !is_video(p)).collect();
        let video = !video_paths.is_empty();
        let frames = if at.is_some() && !video {
            1
        } else {
            last_frame + 1 - first_frame
        };
        let in_flight = FRAMES_IN_FLIGHT.min(frames);
        let ring_depth = constants::OUTPUT_RING_DEPTH;
        let ring_entries = (in_flight * ring_depth).min(frames);
        let still_pass = video && at.is_some() && !directory_paths.is_empty();
        // Loop positions count from the range's first frame; files, sidecars and
        // times use absolute frame indices.
        let loop_still = still.as_ref().filter(|_| !video);
        let cancellable_still = reply_pixels.is_some() || (loop_still.is_some() && stop.as_ref().is_some_and(|s| s.superseding()));
        let output_index = |frame: usize| loop_still.map_or((first_frame + frame) as u32, |still| still.index);
        let frame_request = |frame: usize| loop_still.map_or_else(
            || vork_time::Request::Frame(output_index(frame), fps), |still| still.request.clone());
        let frame_time = |frame: usize| frame_request(frame).numeric().expect("validated output time");
        validate_unique_destinations(&out)?;
        if video {
            validate_video_options(at.is_some(), !directory_paths.is_empty(), no_write, gpu_only)?;
        }
        if video {
            i64::try_from(last_frame - first_frame).ok().and_then(|frames| frames.checked_mul(fps.denominator())).context("video timestamp overflow").map_err(scene_error)?;
        }
        for path in &video_paths {
            std::fs::create_dir_all(
                path.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
            )?;
        }
        for path in &directory_paths {
            if is_png(path) {
                std::fs::create_dir_all(
                    path.parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new(".")),
                )?;
            } else if is_exr(path) {
                std::fs::create_dir_all(
                    path.parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new(".")),
                )?;
            } else {
                std::fs::create_dir_all(path)?;
            }
        }
        let outputs = Outputs::new(outputs);
        let readback = outputs.readback(
            reply_pixels.is_some() || directory_paths.iter().any(|p| !is_exr(p)),
            directory_paths.iter().any(|p| is_exr(p)),
            png_depth,
        );
        // GPU-only frames and directory-less video read nothing back, except a still pass.
        let install_readback = if still_pass || !(gpu_only || (video && directory_paths.is_empty()))
        {
            readback
        } else {
            crate::ReadbackOutputs::default()
        };
        // A failed recording invalidates the installation, including its retained
        // simulation and image producers. Replay from the admitted source exactly once.
        let recovery_source = default_denoise.as_ref().map(|_| scene.clone());
        let (renderer, installed, mut encoders, encoder_prepare_ms, encoder_attach_ms, output_run) =
            std::thread::scope(|prepare_scope| -> Result<_> {
                // Device-independent encoder preparation can begin
                // before joining device creation; stills spawn no worker.
                let prepare = video.then(|| {
                    prepare_scope.spawn(|| -> Result<_> {
                        let start = Instant::now();
                        let prepared = video_paths
                            .iter()
                            .map(|path| {
                                Encoder::prepare(
                                    Backend::Auto,
                                    w,
                                    h,
                                    fps,
                                    EncodeSettings { diagnostics, primaries: target.video_primaries(), ..EncodeSettings::default() },
                                    path,
                                ).map_err(device)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Ok((prepared, start.elapsed().as_secs_f64() * 1000.))
                    })
                });
                vork_slang::progress::phase("Render: preparing scene, shaders and encoder", 0);
                let renderer = match device_worker
                    .join()
                    .map_err(|panic| panicked("device creation worker", panic))
                    .and_then(|result| result)
                {
                    Ok(renderer) => renderer,
                    Err(error) => {
                        // Consume the scoped handle even on device failure so a
                        // preparation panic cannot replace the original error.
                        if let Some(worker) = prepare {
                            let _ = worker.join();
                        }
                        return Err(error);
                    }
                };
                if diagnostics {
                    report_adapter(&renderer.adapter_info);
                }
                let revision = vork_slang::RevisionFiles::current();
                let (installed, encoders, encoder_prepare_ms, encoder_attach_ms, output_run) =
                    std::thread::scope(|scope| -> Result<_> {
                        // The install worker owns the scene: it walks its nodes and drops it, so it has the stack
                        // a scene nested to its limit needs.
                        let compiler_inputs = crate::programs::session_inputs::current();
                        let install = vork_scene::scene_thread().spawn_scoped(scope, || {
                            let _revision = revision.enter();
                            let _inputs = crate::programs::session_inputs::enter(compiler_inputs);
                            let _warning_scope = warnings.enter();
                            let mut plan = install_plan(&renderer, &scene, default_denoise.as_ref(), install_readback, frames == 1, video || gpu_only, frame_request(0), target)?;
                            plan.options.keep_camera_diagnostics = kept;
                            // Short standalone path clips can finish before even the Slang front end
                            // produces a direct-dispatch variant. Use the still's generic pipeline
                            // policy when the entire clip has only a few million primary samples.
                            if !kept && frames > 1 && scene.render.settings.integrator.is_path()
                                && small_path_clip(scene.render.resolution, frames, plan.samples)
                            {
                                plan.options.variants = crate::pipelines::VariantCompile::Fallback;
                                plan.delivery.push_str("|generic-path-clip");
                            }
                            if let Some((mut installed, key)) = previous_install.take() {
                                let changed_view = installed.scene().render.camera != scene.render.camera;
                                let diagnostic = plan.options.diagnose_camera.then_some(&plan.options.initial_time);
                                // Multi-frame variants can also draw a still. Keep the
                                // multi-frame installation available for the next clip.
                                if key == plan.delivery && (!plan.options.variants.pinned() || installed.pinned_variants)
                                    && installed.select_camera(scene.render.camera.as_deref(), diagnostic)
                                    && installed.resize_view(&renderer, &scene)?
                                    && installed.set_request_denoise(&renderer, &plan.options.render.as_ref().unwrap_or(&scene.render).settings)? {
                                    installed.warnings.replay();
                                    installed.set_sampling(&renderer, plan.samples, scene.render.settings.seed)
                                        .with_context(|| format!("update samples for {}", scene_path.display()))?;
                                    return Ok((installed, plan.delivery, true, changed_view));
                                }
                                // Release the stale installation before the new one allocates.
                                drop(installed);
                            }
                            plan.options.request_denoise = kept;
                            plan.options.previous_resources = pages;
                            plan.options.opened = opened;
                            install_world(&renderer, Arc::unwrap_or_clone(scene), base, plan.options)
                            .with_context(|| format!("install scene {}", scene_path.display()))
                            .map(|installed| (installed, plan.delivery, false, true))
                        }).expect("start the scene install worker");
                        let (prepared, preparation_ms) = match prepare {
                            Some(worker) => worker.join().map_err(|panic| panicked("encoder preparation worker", panic))??,
                            None => (Vec::new(), 0.),
                        };
                        for prepared in &prepared {
                            prepared.validate_fallback_with_health(frames as u64, Some(&renderer.device), renderer.errors.health()).map_err(device)?;
                        }
                        let output_run = if no_write || gpu_only { None } else {
                            Some(crate::output_run::OutputRun::begin(&out, selected.clone(), chunk.is_some())?)
                        };
                        let attach_start = Instant::now();
                        // Attach is the longer branch; keep pipeline creation from contending.
                        renderer.compiler.set_critical(!prepared.is_empty());
                        let encoders = prepared
                            .into_iter()
                            .map(|prepared| {
                                prepared.open_with_health(
                                    renderer.errors.health().clone(),
                                    renderer.device.clone(),
                                    renderer.queue.clone(),
                                    frames as u64,
                                    ring_entries,
                                ).map_err(device)
                            })
                            .collect::<Result<Vec<_>>>();
                        renderer.compiler.set_critical(false);
                        let encoders = encoders?;
                        let encoder_attach_ms = attach_start.elapsed().as_secs_f64() * 1000.;
                        let installed = install
                            .join()
                            .map_err(|panic| panicked("scene install worker", panic))??;
                        validate_clock_requests(&installed.0,(0..frames).map(&frame_request)
                            .chain(still.as_ref().filter(|_| still_pass).map(|still| still.request.clone()))).map_err(scene_error)?;
                        Ok((installed, encoders, preparation_ms, encoder_attach_ms, output_run))
                    })?;
                if diagnostics {
                    vork_slang::progress::line(format!(
                        "pipeline cache supported: {}",
                        renderer.pipeline_cache_supported()
                    ));
                }
                Ok((
                    renderer,
                    installed,
                    encoders,
                    encoder_prepare_ms,
                    encoder_attach_ms,
                    output_run,
                ))
            })?;
        let (mut installed, mut delivery, install_reused, diagnose_view) = installed;
        let effective = &installed.render().settings;
        let adaptive = installed.path.as_ref().is_some_and(|path| path.adaptive());
        let mut render_settings = world_render_settings(effective, adaptive, [w, h], &profile_record, frames);
        vork_slang::progress::line(format!("render: {}; {}; {} frames",
            profile.name, world_settings_summary(&render_settings), frames));
        let encoder_readback = video.then(|| encoders.iter().any(|e| e.uses_pixel_readback()));
        let precision = if directory_paths.iter().any(|p| is_exr(p)) {
            crate::ReadbackPrecision::Float
        } else {
            crate::ReadbackPrecision::Packed
        };
        // One slot can render the whole shot. Measure its actual allocations,
        // including the driver's BLAS sizes, before admitting overlapping frames.
        // Admission measures a fresh slot's full cost for overlapping frames.
        let history = installed.ray_history.take().filter(|_| in_flight == 1);
        let budget_before = (in_flight > 1).then(|| crate::residency::camera_usage_headroom(&renderer.device)).flatten();
        let first_slot = if sample_window.is_some_and(|window| window.first != 0) {
            *progressive_slot.context("previous sample accumulation expired")?
        } else { match history {
            Some(history) => FrameSlot::resume_ray_history(&installed, &renderer, precision, Some(*history)),
            None => installed.create_frame_slot(&renderer, precision),
        }.map_err(device)? };
        let in_flight = match budget_before.zip(crate::residency::camera_usage_headroom(&renderer.device)) {
            Some(((before,_),(after,free))) if after.saturating_sub(before)
                .saturating_mul((in_flight - 1) as u64) > free => 1,
            _ => in_flight,
        };
        let mut slots = Vec::with_capacity(in_flight);
        slots.push(first_slot);
        for _ in 1..in_flight {
            slots.push(installed.create_frame_slot(&renderer, precision).map_err(device)?);
        }
        // Encoder entries are attached before installation. A serialized shot
        // cycles through the same output ring with its one geometry slot.
        for phase in 0..ring_entries.div_ceil(in_flight) {
            for (index, slot) in slots.iter_mut().enumerate() {
                if phase * in_flight + index >= ring_entries {
                    continue;
                }
                if phase != 0 {
                    let spare = crate::ring::Entry::new(
                        &renderer.device,
                        &slot.view.post.pixels,
                        u64::from(w) * u64::from(h) * 4,
                        slot.view.float_output,
                        installed.readback,
                        slot.view.aovs.len(),
                        slot.view.post.display_base,
                    );
                    let previous = std::mem::replace(&mut slot.ring, spare);
                    slot.spare_ring.push_back(previous);
                }
                for encoder in &mut encoders {
                    slot.ring.encoder_surfaces.push(encoder.create_surface().map_err(setup)?);
                }
                if let Some(output) = slot
                    .ring
                    .encoder_surfaces
                    .first()
                    .and_then(|s| s.texture.as_ref())
                {
                    if output.format() == renderer.output_format() {
                        slot.set_output(&installed, &renderer, output.clone()).map_err(device)?;
                        slot.ring.output =
                            Some((slot.view.output.clone(), slot.view.output_bind.clone()));
                    }
                }
            }
        }
        for slot in &mut slots {
            slot.advance_ring();
        }
        let png_outputs: Vec<_> = if no_write || gpu_only {
            Vec::new()
        } else {
            directory_paths
                .iter()
                .map(|path| {
                    FrameOutputWriter::new(
                        (*path).clone(),
                        w,
                        h,
                        outputs.clone(),
                        is_exr(path),
                        exr_codec,
                        png_depth,
                        ring_entries,
                        still_index.map_or(first_frame, |index| index as usize),
                        if is_exr(path) {exr_rate} else {(1,1)},
                        target.display,
                        raw_colors[*path],
                    )
                })
                .collect()
        };
        let png_workers: usize = png_outputs.iter().map(|p| p.worker_count).sum();
        // Frames whose display image is delivered report its exposure.
        if video || gpu_only || readback.color || readback.color16 {
            crate::display_stats::prepare(&renderer);
        }
        installed.warn_enclosing_lights(&frame_request(0));
        if still_pass && let Some(still) = &still {
            installed.warn_enclosing_lights(&still.request);
        }
        // Preparation is complete: install's and the frame slots' pipelines all exist, and a cold 3D
        // install has spent seconds in the driver for them. Save them now, in the background, so a
        // render that is killed before it ends does not cost the next process that compile again.
        renderer.save_pipelines_soon();
        let ready_ms = wall.elapsed().as_secs_f64() * 1000.;
        vork_slang::progress::phase("Rendering frames", frames);
        let loop_start = Instant::now();
        let mut samples = Vec::new();
        let mut metadata_frames = Vec::new();
        let mut camera_frames = Vec::new();
        let mut still_camera = None;
        let mut still_exposure = None;
        let mut still_dropped_light_samples = 0;
        let mut still_dropped_path_samples = 0;
        let mut still_invalid_pixels = std::collections::BTreeMap::<String, crate::frame::InvalidPixels>::new();
        let mut still_invalid_count = 0u64;
        let mut invalid_pixel_count = 0u64;
        let mut first_invalid_pixel: Option<(u32, String, [u32; 2])> = None;
        let mut still_terminated_medium_paths = 0;
        let mut still_discarded_medium_radiance = 0.;
        let mut frame_exposures = Vec::new();
        let mut warned_camera = false;
        let obstruction = diagnose_view.then(|| installed.obstruction_at(&frame_request(0))).flatten();
        let mut first_frame_ms = 0.;
        // Stage totals over every collected exposure, including a selected still.
        let mut gpu_spans_total = vec![Some(0.); constants::GPU_SPANS.len()];
        let (mut denoise_busy_ms, mut denoise_wait_ms) = (0., 0.);
        let (mut subsurface_walks, mut capped_walks) = (0u64, 0u64);
        let mut stage_totals = |timing: &crate::frame::FrameTiming| {
            let mut spans = timing.gpu_spans_ms.iter().peekable();
            for (&name, total) in constants::GPU_SPANS.iter().zip(&mut gpu_spans_total) {
                let measured = spans.next_if(|(span, _)| *span == name);
                *total = total.zip(measured).map(|(sum, (_, ms))| sum + ms);
            }
            denoise_busy_ms += timing.denoise_pack_ms + timing.denoise_filter_ms + timing.denoise_upload_ms;
            denoise_wait_ms += timing.denoise_wait_ms;
            subsurface_walks += timing.subsurface_walks;
            capped_walks += timing.capped_subsurface_walks;
        };
        let mut submit_cpu = vec![None; slots.len()];
        let mut output_release_ms = vec![0.; slots.len()];
        // A video cannot skip a frame; per-frame files can, so the rest of the range renders.
        let mut refused = Refusals::default();
        let mut redos = 0u32;
        let mut redo_ms = 0.;
        for slot in &mut slots {
            slot.sample_window = sample_window;
            if sample_window.is_some() { slot.advance_ring(); }
            slot.profile = diagnostics;
            if cancellable_still { slot.stop_still = stop.clone(); }
            slot.write_color = video || gpu_only;
        }
        let mut recovery_source = recovery_source.filter(|_| installed.render().settings.integrator.denoiser().is_some());
        let mut recover = |installed: &mut Box<InstalledScene>, slots: &mut [FrameSlot], time: vork_time::Request| -> Result<()> {
            renderer.errors.check()?;
            let source = recovery_source.take().context("GPU denoiser fallback already used")?;
            renderer.device.poll(wgpu::PollType::wait_indefinitely())?;
            let mut plan = install_plan(&renderer, &source, default_denoise.as_ref(), install_readback,
                frames == 1, video || gpu_only, time, target)?;
            plan.options.opened = installed.opened.clone();
            plan.options.request_denoise = kept;
            plan.options.keep_camera_diagnostics = kept;
            let revision = vork_slang::RevisionFiles::current();
            let inputs = crate::programs::session_inputs::current();
            let replacement = std::thread::scope(|scope| -> Result<_> {
                vork_scene::scene_thread().spawn_scoped(scope, || {
                    let _revision = revision.enter();
                    let _inputs = crate::programs::session_inputs::enter(inputs);
                    let _warnings = warnings.enter();
                    install_world(&renderer, Arc::unwrap_or_clone(source), base, plan.options)
                })?.join().map_err(|panic| panicked("fallback install worker", panic))?
            })?;
            *installed = replacement;
            delivery = plan.delivery;
            render_settings = world_render_settings(&installed.render().settings, adaptive, [w, h], &profile_record, frames);
            for slot in slots {
                // The entire old queue was fenced above. Drop the invalid recording
                // and keep only its delivery ring when constructing the replacement.
                slot.pending = false;
                slot.completed = None;
                let stop = slot.stop_still.clone();
                installed.refresh_frame_slot(&renderer, slot)?;
                slot.stop_still = stop;
                slot.sample_window = sample_window;
            }
            Ok(())
        };
        let mut can_recover = default_denoise.is_some() && renderer.failed_gpu_denoiser.get().is_none();
        let mut fallback_first_frame = None;
        let mut interrupted = false;
        let rendered = (|| -> Result<_> {
        let mut memory_frames = Vec::new();
        let mut frame = 0;
        let mut next_submit = 0;
        let mut redo_started = None;
        while frame < frames {
            let stopping = stop.as_ref().is_some_and(|stop| stop.requested());
            if stopping && frame == next_submit && (frame > 0 || cancellable_still) { interrupted = true; break; }
            let attempt = (|| -> Result<_> {
                // Deliver the first accepted frame before recording successors:
                // advancing their simulations can take minutes on the host.
                // Once output has started, restore the normal overlap window.
                let submit_limit = frame + if samples.is_empty() { 1 } else { in_flight };
                while next_submit < frames && next_submit < submit_limit {
                    if stopping && next_submit > 0 { break; }
                    let i = next_submit % slots.len();
                    let slot = &mut slots[i];
                    let cpu_start = thread_cpu_ms();
                    // `ring.frame` is a delivered frame the entry still holds. Advance
                    // past it once, and free the next entry's frame before reuse; a
                    // redone frame's entry was never delivered, so resubmission keeps
                    // it and frame f stays on encoder entry f % ring_entries.
                    let release_start = Instant::now();
                    if slot.ring.frame.is_some() {
                        slot.advance_ring();
                        if let Some(previous) = slot.ring.frame.take() {
                            for (encoder, surface) in encoders.iter_mut().zip(&mut slot.ring.encoder_surfaces) {
                                encoder.release(previous as u64, surface).map_err(device)?;
                            }
                        }
                    }
                    output_release_ms[i] = release_start.elapsed().as_secs_f64() * 1000.;
                    let frame_outputs = if gpu_only || (video && (directory_paths.is_empty() || still_pass)) {
                        crate::ReadbackOutputs::default()
                    } else { readback };
                    if let Err(error) = slot.submit_indexed_outputs(&installed, &renderer, output_index(next_submit), frame_request(next_submit), frame_outputs) {
                        if !can_recover || renderer.failed_gpu_denoiser.get().is_none() { return Err(device(error)); }
                        can_recover = false;
                        // The failed recording invalidated all unpublished outputs, including
                        // earlier slots. Their encoder entries have not been delivered.
                        fallback_first_frame = Some(output_index(frame));
                        recover(&mut installed, &mut slots, frame_request(frame))?;
                        next_submit = frame;
                        continue;
                    }
                    submit_cpu[i] = cpu_elapsed(cpu_start);
                    next_submit += 1;
                }
                let slot = &mut slots[frame % in_flight];
                let submission = slot.submission.as_ref().expect("submitted frame").clone();
                let cpu_start = thread_cpu_ms();
                let collect_start = Instant::now();
                let p = slot.collect_readback(&renderer).map_err(device)?;
                Ok((p, submission, cpu_start, collect_start))
            })();
            let (p, submission, cpu_start, collect_start) = match attempt {
                Ok(result) => result,
                Err(error) => {
                    // Only an installation whose publications remain valid can
                    // skip an isolated refusal. Failed retained producers require
                    // reinstallation, so their queued successors cannot be delivered.
                    if !video && installed.transients.check_recording().is_ok() && refused.skip(output_index(frame), &error) {
                        if !still_pass {
                            for writer in &png_outputs { writer.skip(output_index(frame) as usize)?; }
                        }
                        frame += 1;
                        vork_slang::progress::completed(frame);
                        continue;
                    }
                    let Some(redo) = error.downcast_ref::<crate::FrameRedo>() else { return Err(error); };
                    redo_started.get_or_insert_with(Instant::now);
                    // The exposure's own frame keys its shadow requests: a
                    // still at `at` is not loop frame `index(frame)`.
                    let exposure = output_index(frame) as usize;
                    redos += installed.redo_frame(&renderer, &mut slots, redo.0, exposure).map_err(device)?;
                    next_submit = frame;
                    continue;
                }
            };
            if let Some(started) = redo_started.take() { redo_ms += started.elapsed().as_secs_f64() * 1000.; }
            // Collection retired and validated the submission. Discard its output before delivery.
            if cancellable_still && stop.as_ref().is_some_and(|flag| flag.requested()) { interrupted = true; break; }
            if let Some(sink) = &reply_pixels {
                sink.set(p.clone().unpack()?.rgba).map_err(|_| anyhow::anyhow!("pixel destination received multiple stills"))?;
            }
            let invalid_count = p.timing.invalid_pixels.values().map(|pixels| pixels.count).sum::<u64>();
            invalid_pixel_count += invalid_count;
            stage_totals(&p.timing);
            if first_invalid_pixel.is_none() {
                first_invalid_pixel = p.timing.invalid_pixels.iter().find_map(|(view, pixels)|
                    pixels.coordinates.first().map(|&xy| (output_index(frame), view.clone(), xy)));
            }
            let i = frame % slots.len();
            let slot = &mut slots[i];
            let collect_wall_ms = collect_start.elapsed().as_secs_f64() * 1000.;
            // Retain main's CPU/GPU overlap decision; measured sample-group
            // limits still apply independently to every queue submission.
            slot.stream_samples = frame >= in_flight && collect_wall_ms < p.timing.cpu_submit_ms;
            // Portable encoders map the copy already recorded in this ring entry.
            // Deliver after collection, with later frames already queued; wait only
            // for this frame rather than draining unrelated work.
            // The existing final display reduction observes the exact RGBA8
            // image delivered to the encoder, after every compositor entry.
            // Check each accepted frame, including animated alpha, before push.
            if video_paths.iter().any(|path|mp4_destination(path)) {
                ensure_usage!(p.exposure.is_some_and(|e|e.coverage==1.),
                    "MP4 requires an opaque final image; transparency requires .mov (ProRes 4444)");
            }
            let encode_push_ms = push_encoders(&mut encoders, slot, frame, &submission)?;
            if diagnostics && (frame == 0 || frame + 1 == frames) {
                if let Some(memory) = renderer.device.generate_allocator_report() {
                    memory_frames.push(serde_json::json!({"frame": output_index(frame),
                        "allocated_bytes": memory.total_allocated_bytes,
                        "reserved_bytes": memory.total_reserved_bytes}));
                }
            }
            if video || outputs.has(Output::Camera) {
                camera_frames.push(p.camera);
            }
            let cpu_thread_ms = submit_cpu[i]
                .zip(cpu_elapsed(cpu_start))
                .map(|(a, b)| a + b);
            if samples.is_empty() {
                first_frame_ms = loop_start.elapsed().as_secs_f64() * 1000.;
            }
            metadata_frames.push(serde_json::json!({"index":output_index(frame),"time":frame_time(frame),"camera":installed.camera_name_at_request(&frame_request(frame))?,"depth_unit_m":p.camera.depth_unit_m,"terminated_medium_paths":p.timing.terminated_medium_paths,"discarded_medium_radiance":p.timing.discarded_medium_radiance,"dropped_path_samples":p.timing.dropped_path_samples,"dropped_light_samples":p.timing.dropped_light_samples,"invalid_pixel_count":invalid_count,"invalid_pixels":&p.timing.invalid_pixels,"exposure":p.exposure.map(|e|e.json())}));
            if let Some(e) = p.exposure { frame_exposures.push((output_index(frame) as usize, e)); }
            if !warned_camera {
                warned_camera = crate::camera_obstruction::warn_frame(p.exposure, output_index(frame), &frame_request(frame), obstruction.as_ref());
            }
            samples.push(serde_json::json!({"frame":output_index(frame),"time":frame_time(frame),"cpu_thread_ms":cpu_thread_ms,"encode_push_wall_ms":encode_push_ms,"output_release_wall_ms":output_release_ms[i],"encode_pipe_wait_wall_ms":slot.ring.encoder_surfaces.iter().map(|s|s.pipe_wait_ms()).sum::<f64>(),"collect_wall_ms":collect_wall_ms,"cpu_prepare_ms":p.timing.cpu_prepare_ms,"cpu_submit_ms":p.timing.cpu_submit_ms,"cpu_finish_ms":p.timing.cpu_finish_ms,"denoise_wait_ms":p.timing.denoise_wait_ms,"denoise_pack_ms":p.timing.denoise_pack_ms,"denoise_filter_ms":p.timing.denoise_filter_ms,"denoise_upload_ms":p.timing.denoise_upload_ms,"timing_source":p.timing.timing_source,"gpu_ms":p.timing.gpu_work_ms(),"gpu_elapsed_ms":p.timing.gpu_elapsed_ms,"gpu_spans_ms":&p.timing.gpu_spans_ms,"nonfinite":p.timing.nonfinite,"terminated_medium_paths":p.timing.terminated_medium_paths,"discarded_medium_radiance":p.timing.discarded_medium_radiance,"dropped_path_samples":p.timing.dropped_path_samples,"dropped_light_samples":p.timing.dropped_light_samples,"invalid_pixel_count":invalid_count,"invalid_pixels":&p.timing.invalid_pixels,"sample_count":p.timing.sample_count,"variants_pending":p.timing.variants_pending,"path_kernel":p.timing.path_kernel}));
            if !still_pass {
                for writer in &png_outputs { writer.push(output_index(frame) as usize, p.clone())?; }
            }
            frame += 1;
            vork_slang::progress::completed(frame);
        }
        vork_slang::progress::phase("Render: finishing encoders and writing files", 0);
        let finish_start = Instant::now();
        for encoder in &mut encoders {
            encoder.finish_with(|path| {
                match &sound {
                    Some(sound) => sound.mux(path, metadata_frames.len() as u64),
                    None => Ok(()),
                }
            }).map_err(device)?;
        }
        if !encoders.is_empty() { crate::timing::encoded(finish_start); }
        let encoder_finish_ms = if video {
            finish_start.elapsed().as_secs_f64() * 1000.
        } else {
            0.
        };
        if still_pass {
            vork_slang::progress::phase("Rendering selected still", 1);
            let still = still.as_ref().expect("mixed video and still");
            let still_frame = still.index as usize;
            let pixels = loop {
                let slot = &mut slots[0];
                slot.write_color = false;
                let attempt = slot.submit_indexed_outputs(&installed, &renderer, still.index, still.request.clone(), readback)
                    .and_then(|()| slot.collect_readback(&renderer)).map_err(device);
                match attempt {
                    Ok(pixels) => break pixels,
                    Err(error) => {
                        if can_recover && renderer.failed_gpu_denoiser.get().is_some() {
                            can_recover = false;
                            fallback_first_frame = Some(still.index);
                            recover(&mut installed, &mut slots, still.request.clone())?;
                            continue;
                        }
                        let Some(redo) = error.downcast_ref::<crate::FrameRedo>() else { return Err(error); };
                        let started = Instant::now();
                        redos += installed.redo_frame(&renderer, &mut slots, redo.0, still_frame).map_err(device)?;
                        redo_ms += started.elapsed().as_secs_f64() * 1000.;
                    }
                }
            };
            vork_slang::progress::completed(1);
            stage_totals(&pixels.timing);
            still_dropped_light_samples = pixels.timing.dropped_light_samples;
            still_dropped_path_samples = pixels.timing.dropped_path_samples;
            still_invalid_pixels = pixels.timing.invalid_pixels.clone();
            still_invalid_count = still_invalid_pixels.values().map(|pixels| pixels.count).sum::<u64>();
            invalid_pixel_count += still_invalid_count;
            if first_invalid_pixel.is_none() {
                first_invalid_pixel = still_invalid_pixels.iter().find_map(|(view, pixels)|
                    pixels.coordinates.first().map(|&xy| (still.index, view.clone(), xy)));
            }
            still_terminated_medium_paths = pixels.timing.terminated_medium_paths;
            still_discarded_medium_radiance = pixels.timing.discarded_medium_radiance;
            still_exposure = pixels.exposure;
            if !warned_camera {
                crate::camera_obstruction::warn_frame(still_exposure, still.index, &still.request, obstruction.as_ref());
            }
            still_camera = Some(pixels.camera);
            for writer in &png_outputs {
                writer.push(still_frame, pixels.clone())?;
            }
        }
        Ok((encoder_finish_ms, memory_frames))
        })();
        let mut output_result = Ok(());
        vork_slang::progress::phase("Render: writing files and reports", 0);
        for writer in png_outputs {
            let result = writer.finish();
            if output_result.is_ok() { output_result = result; }
        }
        let (encoder_finish_ms, memory_frames) = rendered?;
        output_result?;
        renderer.errors.check().map_err(device)?;
        // Save completed pipelines without waiting for optional variants. The
        // one-shot exit finishes this save after all outputs have been delivered.
        renderer.save_pipelines_soon();
        // The other frames are written; withholding meta.json leaves the output
        // marked incomplete, and the exit status reports the refusal.
        refused.finish(frames)?;
        let frames = if interrupted { metadata_frames.len() } else { frames };
        let mut sidecars = Vec::new();
        for path in &video_paths {
            let camera_path = sidecar(path, "camera.json");
            crate::output_run::write_atomic(
                &camera_path,
                &serde_json::to_vec_pretty(&crate::camera::clip(&camera_frames, fps, Some(first_frame))?)?,
            )?;
            sidecars.push(camera_path);
        }
        if outputs.has(Output::Camera) && !no_write && !gpu_only {
            let frames = still_camera
                .as_ref()
                .map(std::slice::from_ref)
                .unwrap_or(&camera_frames);
            let bytes = serde_json::to_vec_pretty(&crate::camera::clip(frames, fps, at.is_none().then_some(first_frame))?)?;
            for path in &directory_paths {
                let camera_path = sidecar_path(path, "camera.json", chunk.as_ref());
                if let Some(parent) = camera_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                crate::output_run::write_atomic(&camera_path, &bytes)?;
                sidecars.push(camera_path);
            }
        }
        if implicit_still && !no_write && !gpu_only {
            eprintln!("rendered t=0; use --at SECONDS for another time, or a directory for every frame");
        }
        let pipeline_creation_ms: Vec<_> = renderer.pipeline_timings().into_iter().filter_map(|(name, ms)| {
            let delta = ms - pipeline_timings_before.get(&name).copied().unwrap_or(0.);
            (delta > 0.).then_some((name, delta))
        }).collect();
        let stages_end = Instant::now();
        let mut report = serde_json::json!({"version":4,"device":renderer.adapter_info.name,"backend":format!("{:?}",renderer.adapter_info.backend),"pipeline_cache_supported":renderer.pipeline_cache_supported(),"pipeline_cache_status":renderer.compiler.cache_report().status,"pipeline_cache_input_bytes":renderer.compiler.cache_report().input_bytes,"pipeline_cache_rejection":renderer.compiler.cache_report().rejection,"frames":frames,"frame_start":at.is_none().then_some(first_frame),"still_time":at,"resolution":[w,h],"png_write":!no_write && !gpu_only && !directory_paths.is_empty(),"video_write":video,"output":out,"renderer_pixel_readback":readback.any() && !gpu_only && (reply_pixels.is_some() || !directory_paths.is_empty()),"encoder_pixel_readback":encoder_readback,"encoder_open_ms":encoder_prepare_ms+encoder_attach_ms,"encoder_prepare_ms":encoder_prepare_ms,"encoder_attach_ms":encoder_attach_ms,"encoder_finish_ms":encoder_finish_ms,"scene_parse_ms":scene_parse_ms,"pipeline_ms":installed.pipeline_ms,"pipeline_creation_ms":pipeline_creation_ms,"environment_install_ms":installed.environment_install_ms,"material_bind_ms":installed.material_bind_ms,"asset_decode_ms":installed.asset_decode_ms,"texture_upload_ms":installed.texture_upload_ms,"texture_cache_hits":installed.texture_cache_hits,"first_frame_ms":first_frame_ms,"device_ms":if device_reused { 0. } else { renderer.startup.as_secs_f64()*1000. },"device_stages_ms":if device_reused { serde_json::json!([]) } else { serde_json::json!(renderer.startup_stages_ms) },"geometry_vertex_bytes":installed.geometry_vertex_bytes,"install_ms":installed.install_time.as_secs_f64()*1000.,"ready_ms":ready_ms,"loop_wall_ms":(stages_end-loop_start).as_secs_f64()*1000.,"wall_ms":(stages_end-wall).as_secs_f64()*1000.,"frames_in_flight":in_flight,"transient_bytes":installed.transient_bytes(),"gpu_timing_readback":true,"png_workers":png_workers,"samples":samples});
        let (stages, pipeline_cache_saves) = crate::timing::stages(&renderer.device, wall, stages_end, crate::timing::StageTotals {
            setup_ms: ready_ms, first_frame_ms, frames_ms: (stages_end - loop_start).as_secs_f64() * 1000.,
            gpu_spans_ms: constants::GPU_SPANS.iter().zip(gpu_spans_total)
                .filter_map(|(&name, ms)| Some((name, ms?))).collect(), denoise_busy_ms, denoise_wait_ms,
        });
        report["stages"] = stages;
        report["pipeline_cache_saves"] = serde_json::to_value(pipeline_cache_saves)?;
        report["pipeline_cache_save_pending"] = renderer.compiler.save_pending().into();
        // Background feature variants that initially drew with a superset fallback.
        report["render_settings"] = render_settings.clone();
        report["shader_creation"] = serde_json::to_value(crate::timing::creations(&renderer.device).into_iter().skip(shader_creation_start).collect::<Vec<_>>())?;
        report["device_reused"] = device_reused.into();
        report["install_reused"] = install_reused.into();
        report["install_stages_ms"] = if install_reused { serde_json::json!([]) } else { serde_json::to_value(&installed.install_stages_ms)? };
        if install_reused {
            for key in ["install_ms", "pipeline_ms", "environment_install_ms", "material_bind_ms", "asset_decode_ms", "texture_upload_ms"] { report[key] = 0.into(); }
        }
        if let Some(index) = fallback_first_frame { report["denoiser_fallback_frame"] = index.into(); }
        report["frame_redos"] = redos.into();
        report["frame_redo_ms"] = redo_ms.into();
        report["deferred_variants"] = installed.deferred_variants().into();
        if diagnostics {
            report["memory_frames"] = memory_frames.into();
            report["retained_gpu_bytes"] = renderer.residency.retained_bytes().into();
            if renderer.camera_memory != u64::MAX {
                report["camera_memory_bytes"] = renderer.camera_memory.into();
                report["camera_record_budget_bytes"] =
                    (renderer.camera_memory / constants::CAMERA_RECORD_MEMORY_SHARE).into();
            }
            report["camera_memory_override_lowered"] = renderer.camera_memory_override_lowered.into();
            let bands = slots.iter()
                .filter_map(|slot| slot.view.decoupled.as_ref())
                .map(|view| view.bands)
                .max();
            if let Some(bands) = bands {
                report["camera_shading_bands"] = bands.into();
            }
            report["probe_field"] = installed.probes.as_ref().map(|p| p.diagnostics()).into();
            report["compiled_pipeline_count"] = renderer.pipeline_timings().len().into();
            report["program_pipeline_count"] = renderer.program_pipelines.lock().unwrap().len().into();
        }
        report["invalid_pixel_count"] = invalid_pixel_count.into();
        if let Some((frame, view, pixel)) = first_invalid_pixel {
            let diagnostic = out.first().filter(|_| output_run.is_some()).map(|path| {
                let path = sidecar_path(path, "meta.json", chunk.as_ref());
                format!("{} frames[].invalid_pixels", path.to_string_lossy().escape_debug())
            }).unwrap_or_else(|| "render report samples[].invalid_pixels".into());
            let witness = format!("first frame {frame} {} ({},{}); see {diagnostic}", view.escape_debug(), pixel[0], pixel[1]);
            if let Some(warning) = invalid_samples_warning(invalid_pixel_count, &witness) {
                crate::warnings::dropped("nonfinite_samples", serde_json::json!({
                    "invalid_pixel_count":invalid_pixel_count,"first":{"frame":frame,"view":view,"pixel":pixel}
                }), warning);
            }
        }
        if capped_walks > 0 {
            let fraction = capped_walks as f64 / subsurface_walks as f64;
            crate::warnings::dropped("subsurface_walk_cap", serde_json::json!({
                "affected_walks": capped_walks, "total_walks": subsurface_walks, "fraction": fraction,
            }), format!("{capped_walks} of {subsurface_walks} subsurface walks ({:.4}%) reached the 4096-segment limit with residual weight. Their remaining transport was approximated or discarded.", fraction * 100.));
        }
        // The profile asked for intent; `settings` records the techniques this
        // device actually ran (automatic choices resolved at install).
        let metadata = |frames: &[serde_json::Value]| serde_json::json!({
            "version": 3, "fps": fps, "frames": frames,
            "object_ids": &*installed.object_ids,
            "warnings": warnings.snapshot(),
            "profile": profile_record, "_internal": {"settings": installed.render().settings},
            "render_settings": render_settings,
            "denoiser": installed.render().settings.integrator.denoiser().and_then(|_| crate::denoise::device_kind(&renderer)),
        });
        let mut exposures = Vec::new();
        let mut pending_metadata = Vec::new();
        for path in out.iter().filter(|_| output_run.is_some()) {
            let file_path = |suffix: &str| sidecar_path(path, suffix, chunk.as_ref());
            let mut frames = if !is_video(path) && still_pass {
                let still = still.as_ref().expect("mixed video and still");
                vec![serde_json::json!({"index":still.index,"time":still.time,"camera":installed.camera_name_at_request(&still.request)?,
                    "depth_unit_m":still_camera.as_ref().unwrap().depth_unit_m,"terminated_medium_paths":still_terminated_medium_paths,"discarded_medium_radiance":still_discarded_medium_radiance,"dropped_path_samples":still_dropped_path_samples,"dropped_light_samples":still_dropped_light_samples,"invalid_pixel_count":still_invalid_count,"invalid_pixels":&still_invalid_pixels,"exposure":still_exposure.map(|e: crate::Exposure|e.json())})]
            } else { metadata_frames.clone() };
            let still_rows: Vec<_> = still_exposure.zip(still_index).map(|(e, index)| (index as usize, e)).into_iter().collect();
            let mut rows = if !is_video(path) && still_pass { &still_rows[..] } else { &frame_exposures[..] };
            // Only a destination that writes the display image gets its report: video, or PNG
            // colour. EXR holds scene-linear values; control-only directories hold no colour.
            // The report reads SDR code values (clipping at one, luma); PQ and HLG signals are not those.
            if target.display.is_hdr() || !(is_video(path) || (!is_exr(path) && outputs.has(Output::Color))) {
                rows = &[];
                for frame in &mut frames { frame["exposure"] = serde_json::Value::Null; }
            }
            let meta_path = file_path("meta.json");
            if let Some(parent) = meta_path.parent() { std::fs::create_dir_all(parent)?; }
            let mut meta = metadata(&frames);
            if mp4_destination(path) && let Some(identity) = &export_identity {
                export_identity::record(&mut meta, identity, path)?;
            }
            // Every viewed picture's sidecar names the display it is encoded for, sRGB included, as its PNG's
            // colour chunk or its video stream does.
            if is_video(path) || (!is_exr(path) && outputs.has(Output::Color)) {
                meta["output_display"] = serde_json::to_value(target.display)?;
                if !is_video(path) { meta["output_png_depth"] = if png_depth == crate::PngDepth::Sixteen { 16 } else { 8 }.into(); }
                if target.display.is_hdr() {
                    meta["output_peak_luminance"] = target.peak.into();
                    meta["output_reference_white"] = target.white.into();
                }
            }
            if provisional { meta["provisional"] = true.into(); }
            if let Some(summary) = exposure_summary(rows) {
                meta["exposure"] = summary.clone();
                exposures.push(serde_json::json!({"output": path, "exposure": summary}));
            }
            pending_metadata.push((meta_path.clone(), serde_json::value_to_vec_pretty(&meta)?));
            sidecars.push(meta_path);
        }
        report["interrupted"] = interrupted.into();
        report["warnings"] = serde_json::to_value(warnings.snapshot())?;
        report["sidecars"] = serde_json::to_value(sidecars)?;
        report["exposure"] = exposures.into();
        if let Some(run) = &output_run {
            write_picture_timings(&out, chunk.as_ref(), &mut report)?;
            run.complete(&pending_metadata)?;
        }
        #[cfg(feature = "frame-profile")]
        crate::frame_profile::report(&report);
        Ok(RenderedShot {
            report,
            installation: Installation::picture(install_reused),
            _encoders: encoders,
            _slots: slots,
            _scene: Some(installed),
            _canvas: None,
            _renderer: Some(renderer),
            delivery,
        })
    }
}

/// Publish the same timing receipt for each destination before marking the run complete.
pub(crate) fn write_picture_timings(out: &[PathBuf], chunk: Option<&std::ops::RangeInclusive<u32>>, report: &mut serde_json::Value) -> Result<()> {
    let bytes = serde_json::value_to_vec_pretty(report)?;
    let sidecars = report["sidecars"].as_array_mut().expect("picture sidecars");
    for path in out {
        let timing = write_sidecar(path, "timings.json", chunk, &bytes)?;
        sidecars.push(serde_json::json!(timing));
    }
    Ok(())
}

fn small_path_clip([width, height]: [u32; 2], frames: usize, samples: u32) -> bool {
    const MAX_PRIMARY_SAMPLES: u128 = 4 * 1024 * 1024;
    u128::from(width) * u128::from(height) * u128::from(samples) <= MAX_PRIMARY_SAMPLES / frames.max(1) as u128
}

pub(crate) fn world_render_settings(settings: &vork_scene::Settings, adaptive: bool, resolution: [u32; 2], profile: &serde_json::Value, frames: usize) -> serde_json::Value {
    let adaptive = adaptive && crate::passes::path::adaptive_pilot(settings.samples as usize).is_some();
    serde_json::json!({
        "profile": profile, "samples": settings.samples,
        "adaptive": adaptive, "denoise": settings.integrator.denoiser().is_some(), "seed": settings.seed,
        "resolution": resolution, "frames": frames,
    })
}

pub(crate) fn world_settings_summary(settings: &serde_json::Value) -> String {
    let adaptive = settings["adaptive"] == true;
    format!("{}{} samples ({}); denoise {}; {}x{}",
        if adaptive { "up to " } else { "" }, settings["samples"],
        if adaptive { "adaptive" } else { "fixed" },
        if settings["denoise"] == true { "on" } else { "off" },
        settings["resolution"][0], settings["resolution"][1])
}

/// The warnings belong to the installation produced here. Delivery planning
/// and frame work run in the request's own warning scope.
pub(crate) fn install_world(renderer: &Renderer, scene: Scene, base: &Path, options: crate::InstallOptions) -> Result<Box<InstalledScene>> {
    let (mut installed, warnings) = crate::warnings::Notices::capture(|| renderer.install_with_options(scene, base, options))?;
    installed.warnings = warnings;
    Ok(Box::new(installed))
}

/// Everything below the document that an installation depends on, and how to
/// install it. Request-time camera, extent, denoise and sample changes are checked
/// against the retained installation. The shot and worker share this plan so they
/// cannot drift.
pub(crate) struct InstallPlan {
    pub(crate) delivery: String,
    pub(crate) samples: u32,
    pub(crate) options: crate::InstallOptions,
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn install_plan(renderer: &Renderer, scene: &vork_scene::Scene, default_denoise: Option<&(String, u32, bool)>,
    install_readback: crate::ReadbackOutputs, single_frame: bool, gpu_color: bool, initial_time: vork_time::Request,
    display: crate::output_device::Target) -> Result<InstallPlan> {
    let render = if let Some((profile, samples, keep_samples)) = default_denoise {
        let mut render = scene.render.clone();
        crate::denoise::resolve_default(renderer, &mut render.settings, profile, *samples, *keep_samples)?;
        Some(render)
    } else { None };
    let effective = render.as_ref().unwrap_or(&scene.render);
    let camera_cut = scene.render.camera.is_none() && scene.animation.iter()
        .flat_map(|layer| layer.tracks.iter().flatten())
        .any(|track| track.path == ["render", "camera"]);
    let start = camera_cut.then_some(&initial_time);
    let settings = &effective.settings;
    let mut denoise_policy = settings.explicit_denoise;
    let samples = settings.samples;
    let mut identity = effective.clone();
    identity.settings.samples = 1;
    identity.camera = None;
    identity.resolution = [1, 1];
    if !scene.has_composition_parts() && !scene.images.values().any(|image| image.render.is_some()) {
        identity.settings.seed = 0;
        match &mut identity.settings.integrator {
            vork_scene::Integrator::Path(path) => path.denoiser = None,
            vork_scene::Integrator::Raster(raster) => raster.denoiser = None,
        }
        identity.settings.reconstruct = false;
        denoise_policy = None;
    }
    let policy = (denoise_policy, settings.bounded_secondary_compilation, settings.approximate_field_boundaries);
    let delivery = format!("{policy:?}|{start:?}|{install_readback:?}|{gpu_color}|{display:?}|{}|{}", serde_json::to_string(&identity)?,
        serde_json::to_string(scene.compositor())?);
    Ok(InstallPlan { delivery, samples, options: crate::InstallOptions {
        render, initial_time,
        diagnose_camera: gpu_color || install_readback.color || install_readback.color16 || install_readback.float.color,
        readback: install_readback,
        gpu_color,
        display,
        variants: crate::pipelines::VariantCompile::delivery(single_frame),
        ..Default::default()
    } })
}

fn effective_scene(mut scene: Arc<Scene>, call: &vork_scene::CallOverrides, defaults: vork_scene::v2::DeliveryDefaults,
    delivery: Option<[u32; 2]>, audio_only: bool, edited_audio: bool) -> Result<Arc<Scene>> {
    let effective = defaults.resolve(call, scene.omitted_delivery());
    if let Some(size) = effective.resolution { set_output_resolution(Arc::make_mut(&mut scene), size); }
    if let Some(fps) = effective.fps { Arc::make_mut(&mut scene).render.fps = fps; }
    if effective.resolution.is_some() || effective.fps.is_some() || edited_audio {
        scene.validate_content(!audio_only).map_err(scene_error)?;
    }
    if !audio_only && let Some(size) = delivery {
        ensure_usage!(size.iter().all(|&v| v > 0), "resolution must be positive");
        set_output_resolution(Arc::make_mut(&mut scene), size);
    }
    Ok(scene)
}

/// A delivery size changes pixel density. Preserve the authored coordinate
/// system when the canvas implicitly takes its view box from its resolution.
pub(super) fn set_output_resolution(scene: &mut Scene, resolution: [u32; 2]) {
    if scene.render.resolution != resolution && scene.is_canvas() {
        let authored = scene.canvas_view_box();
        scene.composition.as_mut().expect("canvas composition").view_box.get_or_insert(authored);
    }
    scene.render.resolution = resolution;
}

fn admit_decoded_with_settings(scene: Arc<Scene>, path: &Path, settings: vork_scene::Settings, profile: &str,
    edit: Option<impl FnOnce(&mut Scene, &Path) -> Result<()>>, identity: crate::InputIdentity, opened: &crate::footage::Opened) -> Result<(Arc<Scene>, Option<std::collections::BTreeSet<PathBuf>>)> {
    scene.validate().map_err(|error| scene.authored_error(error))
        .with_context(|| format!("load scene {}", path.display()))?;
    admit_validated_with_settings(scene, path, settings, profile, edit, identity, opened)
}

/// The input has passed structural validation with its authored settings.
fn admit_validated_with_settings(mut scene: Arc<Scene>, path: &Path, settings: vork_scene::Settings, profile: &str,
    edit: Option<impl FnOnce(&mut Scene, &Path) -> Result<()>>, identity: crate::InputIdentity, opened: &crate::footage::Opened) -> Result<(Arc<Scene>, Option<std::collections::BTreeSet<PathBuf>>)> {
    if scene.render.settings != settings {
        Arc::make_mut(&mut scene).apply_settings(settings, profile)
            .with_context(|| format!("load scene {} with profile {profile}", path.display()))?;
    }
    crate::admit_scene(scene, path, profile, edit, identity, opened, crate::validate_renderer_support)
}

fn invalid_samples_warning(count: u64, diagnostic: &str) -> Option<String> {
    (count != 0).then(|| format!("{count} pixel{} had non-finite camera/light samples; marked magenta; {diagnostic}", if count == 1 { "" } else { "s" }))
}

/// An output's exposure over its frames: mean shares and luma, and the worst frame for
/// clipping and near-black. None when no frame wrote colour. Clipping is null for a picture
/// no view made (`Exposure::clipped`); one output's frames are all of one kind.
pub(crate) fn exposure_summary(rows: &[(usize, crate::Exposure)]) -> Option<serde_json::Value> {
    if rows.is_empty() { return None; }
    let coverage = rows.iter().map(|(_, e)| e.coverage).sum::<f64>() / rows.len() as f64;
    let frames = rows.len();
    let rows: Vec<_> = rows.iter().filter(|(_, e)| e.coverage > 0.).copied().collect();
    if rows.is_empty() {
        return Some(serde_json::json!({"frames": frames, "coverage": 0., "clipped": null, "near_black": null, "mean": null, "worst_clipped": null, "worst_near_black": null}));
    }
    let n = rows.len() as f64;
    let mean = |f: fn(&crate::Exposure) -> f64| rows.iter().map(|(_, e)| f(e)).sum::<f64>() / n;
    let worst = |f: fn(&crate::Exposure) -> f64| {
        let (frame, e) = rows.iter().max_by(|a, b| f(&a.1).total_cmp(&f(&b.1))).unwrap();
        serde_json::json!({"share": f(e), "frame": frame})
    };
    let viewed = rows.iter().all(|(_, e)| e.clipped.is_some());
    let clipped = viewed.then(|| mean(|e| e.clipped.unwrap_or(f64::NAN)));
    let worst_clipped = viewed.then(|| worst(|e| e.clipped.unwrap_or(f64::NAN)));
    Some(serde_json::json!({
        "frames": frames, "coverage": coverage,
        "clipped": clipped, "near_black": mean(|e| e.near_black), "mean": mean(|e| e.mean),
        "worst_clipped": worst_clipped, "worst_near_black": worst(|e| e.near_black),
    }))
}

#[cfg(test)]
mod refusal_tests {
    use super::*;
    use crate::failure::exit_code;

    #[test]
    fn previs_delivery_preserves_authored_fields_and_fills_omissions() -> Result<()> {
        let profile = vork_scene::Profile::load("std/previs")?;
        let defaults = profile.delivery_defaults();
        let cases = [
            (serde_json::json!({"resolution": [1080, 1920], "fps": 30}), [1080, 1920], 30),
            (serde_json::json!({}), [1280, 720], 24),
            (serde_json::json!({"fps": 30}), [1280, 720], 30),
            (serde_json::json!({"resolution": [1920, 1080]}), [1920, 1080], 24),
        ];
        for (render, size, fps) in cases {
            let scene = Arc::new(Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version": 2, "render": render, "nodes": [{"type": "camera"}]
            }))?)?);
            let effective = effective_scene(scene.clone(), &Default::default(), defaults, None, false, false)?;
            assert_eq!(effective.render.resolution, size);
            assert_eq!(effective.render.fps, vork_scene::Time::integer(fps));
            let call = vork_scene::CallOverrides {
                resolution: Some([640, 360]), fps: Some(vork_scene::Time::integer(60)), ..Default::default()
            };
            let effective = effective_scene(scene, &call, defaults, None, false, false)?;
            assert_eq!(effective.render.resolution, [640, 360]);
            assert_eq!(effective.render.fps, vork_scene::Time::integer(60));
        }
        for name in ["std/final", "std/path"] {
            assert_eq!(vork_scene::Profile::load(name)?.delivery_defaults(), Default::default());
        }
        Ok(())
    }

    #[test]
    fn picture_selects_camera_added_by_edit() -> Result<()> {
        if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return Ok(()); }
        let dir = tempfile::tempdir()?;
        Shot {
            at: Some(0f32.into()),
            scene: dir.path().join("scene.json"),
            document: Some(br#"{"version":2,"render":{"resolution":[16,16]},"nodes":[{"type":"camera","name":"first"}]}"#.to_vec()),
            out: vec![dir.path().join("frame.png").into()],
            settings: [("camera".into(), serde_json::json!("second"))].into_iter().collect(),
            edit: Some(|scene, _| {
                let mut second = scene.nodes[0].clone();
                second.name = "second".into();
                scene.nodes.push(second);
                Ok(())
            }),
            ..Default::default()
        }.render()?;
        assert!(dir.path().join("frame.png").is_file());
        Ok(())
    }

    #[test]
    fn audio_export_validates_the_result_of_a_scene_edit() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let destination = dir.path().join("mix.wav");
        let error = Shot {
            scene: dir.path().join("scene.json"),
            document: Some(br#"{"version":2,"nodes":[]}"#.to_vec()),
            out: vec![destination.clone().into()],
            edit: Some(|scene, _| { scene.version = 1; Ok(()) }),
            ..Default::default()
        }.render().err().expect("edited scene is invalid");

        assert!(format!("{error:#}").contains("only scene version 2"), "{error:#}");
        assert_eq!(exit_code(&error), 3);
        assert!(!destination.exists());
        Ok(())
    }

    #[test]
    fn a_sequence_skips_refused_frames_and_reports_them_with_their_category() {
        let scene = |message: &str| scene_error(anyhow::Error::new(crate::FrameRefused(message.into())));
        let mut refused = Refusals::default();
        refused.finish(8).unwrap();
        // Only a refusal is skipped: any other error stands.
        assert!(!refused.skip(0, &device(anyhow::anyhow!("GPU device lost"))));
        assert!(!refused.skip(0, &scene_error(anyhow::anyhow!("view returned code values for another display"))));
        refused.finish(8).unwrap();
        // The scene's refusals, through a frame boundary as the loops see them: the summary is the scene's.
        assert!(refused.skip(2, &device(scene("view returned a non-finite colour"))));
        assert!(refused.skip(5, &scene("view returned a non-finite colour").context("frame 5")));
        assert_eq!(refused.count(), 2);
        let error = refused.finish(8).unwrap_err();
        assert_eq!(exit_code(&error), 3);
        assert_eq!(error.to_string(), "2 of 8 frames refused and not written (view returned a non-finite colour): 2, 5; the other frames were written, without meta.json");
        // One refusal that is not the scene's makes the summary a device failure.
        assert!(refused.skip(6, &device(anyhow::Error::new(crate::FrameRefused("non-finite scene-linear radiance; frame refused".into())))));
        assert_eq!(exit_code(&refused.finish(8).unwrap_err()), 4);
    }
}
#[cfg(test)]
mod sidecar_tests {
    use super::*;

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn clip_pins_medium_and_surface_stages_before_frame_one() -> Result<()> {
        drop(crate::test_renderer()?);
        let dir = tempfile::tempdir()?;
        for authored_surface in [false, true] {
            let mut scene: serde_json::Value = serde_json::from_str(include_str!("fixtures/path-callables.json"))?;
            scene["render"]["resolution"] = serde_json::json!([16, 16]);
            scene["render"]["duration"] = serde_json::json!(1);
            let nodes = scene["nodes"].as_array_mut().unwrap();
            // The camera and environment callables are unrelated to the stages
            // under test. Keep the medium and optionally the authored triangle.
            nodes[0].as_object_mut().unwrap().remove("material");
            nodes[2].as_object_mut().unwrap().remove("material");
            if !authored_surface {
                nodes.remove(1);
            }
            let shot = Shot {
                scene: dir.path().join("deferred-stages.json"),
                document: Some(serde_json::to_vec(&scene)?),
                out: vec![dir.path().join(if authored_surface { "surface" } else { "medium" }).into()],
                profile: Some(vork_scene::Profile::load("std/path")?),
                settings: serde_json::from_value(serde_json::json!({"samples":1,"denoise":false}))?,
                frame_start: Some(0),
                frame_end: Some(1),
                no_write: true,
                ..Default::default()
            }.render()?;
            assert_eq!(shot.report["deferred_variants"], 0, "authored_surface={authored_surface}");
            for frame in shot.report["samples"].as_array().unwrap() {
                assert_eq!(frame["variants_pending"], false, "authored_surface={authored_surface}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a supported GPU, pinned Slang and ffmpeg; scheduled explicitly in main CI"]
    fn cancellation_closes_a_partial_sequence_and_records_only_saved_frames() -> Result<()> {
        crate::test_renderer()?;
        let root = std::env::temp_dir().join(format!("vork-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let scene = root.join("scene.json");
        std::fs::write(&scene, vork_scene::STARTER_SCENE)?;
        let destination = root.join("frames");
        let rendered = Shot {
            stop: Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true))),
            scene, out: vec![destination.clone().into(), root.join("clip.mov").into()], resolution: Some([32, 24]),
            frame_start: Some(0), frame_end: Some(3),
            settings: [("samples".into(), serde_json::json!(1)), ("denoise".into(), serde_json::json!(false))].into_iter().collect(),
            ..Default::default()
        }.render()?;
        assert_eq!(rendered.report["interrupted"], true);
        assert_eq!(rendered.report["frames"], 1);
        let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(destination.join("000000-000003.meta.json"))?)?;
        assert_eq!(metadata["frames"].as_array().unwrap().len(), 1);
        assert_eq!(metadata["render_settings"], rendered.report["render_settings"]);
        let settings = &rendered.report["render_settings"];
        assert_eq!(settings["samples"], 1);
        assert_eq!(settings["denoise"], false);
        assert_eq!(settings["resolution"], serde_json::json!([32,24]));
        assert_eq!(settings["frames"], 4); // Requested budget, including on interruption.
        assert_eq!(settings["profile"], metadata["profile"]);

        let probe = std::process::Command::new("ffprobe").args([
            "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
            "-of", "default=noprint_wrappers=1:nokey=1",
        ]).arg(root.join("clip.mov")).output()?;
        assert!(probe.status.success(), "{}", String::from_utf8_lossy(&probe.stderr));
        assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "1");
        // Match the CLI ownership contract: files are finished before GPU owners
        // are discarded by process exit. Dropping here would also wait for optional
        // pipeline preparation, which is separate from cancellation/file closure.
        std::mem::forget(rendered);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn invalid_sample_warning_is_one_line_with_count_and_pixel_diagnostic() {
        let diagnostic = "frame.png.meta.json frames[].invalid_pixels";
        assert_eq!(invalid_samples_warning(0, diagnostic), None);
        let warning = invalid_samples_warning(4294967299, diagnostic).unwrap();
        assert_eq!(warning.lines().count(), 1);
        assert!(warning.contains("4294967299 pixels"));
        assert!(warning.contains(diagnostic));
    }

    #[test]
    fn exposure_summary_excludes_empty_frames() {
        let empty = crate::Exposure { coverage: 0., clipped: Some(f64::NAN), near_black: f64::NAN, mean: f64::NAN };
        let covered = crate::Exposure { coverage: 0.5, clipped: Some(0.2), near_black: 0.1, mean: 0.6 };
        let e = exposure_summary(&[(1, empty), (2, covered)]).unwrap();
        assert_eq!(e["frames"], 2);
        assert_eq!(e["coverage"], 0.25);
        assert_eq!(e["mean"], 0.6);
        assert_eq!(e["worst_clipped"]["frame"], 2);
        assert!(exposure_summary(&[(1, empty)]).unwrap()["mean"].is_null());
        assert!(exposure_summary(&[]).is_none());
        // A picture no view made reports no clipping; its other statistics stand.
        let authored = exposure_summary(&[(3, crate::Exposure { clipped: None, ..covered })]).unwrap();
        assert!(authored["clipped"].is_null() && authored["worst_clipped"].is_null());
        assert_eq!((&authored["near_black"], &authored["worst_near_black"]["frame"]), (&serde_json::json!(0.1), &serde_json::json!(3)));
    }

    #[test]
    fn frame_patterns_only_match_filename_placeholders() {
        for path in ["renders/review#2/still.png", "renders/100%/still.png",
            "renders/####/still.png", "renders/%04d/still.png", "part#1.png",
            "100%.png", "frame_%%04d.png"] {
            assert!(!has_frame_pattern(Path::new(path)), "{path}");
        }
        for path in ["frame_####.png", "frame_%04d.png", "frame_##.png", "frame_%d.png"] {
            assert!(has_frame_pattern(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn output_formats_have_distinct_sidecars() {
        for suffix in ["camera.json", "meta.json", "timings.json"] {
            let mp4 = sidecar(Path::new("out/x.mp4"), suffix);
            let mov = sidecar(Path::new("out/x.mov"), suffix);
            let exr = sidecar(Path::new("out/x.%06d.exr"), suffix);
            assert_eq!(mp4, PathBuf::from(format!("out/x.mp4.{suffix}")));
            assert_eq!(mov, PathBuf::from(format!("out/x.mov.{suffix}")));
            assert_eq!(exr, PathBuf::from(format!("out/x.exr.{suffix}")));
            assert_eq!(sidecar(Path::new("exr/%06d.exr"), suffix), PathBuf::from(format!("exr/{suffix}")));
            assert_eq!(sidecar(Path::new("shot_%06d.exr"), suffix), PathBuf::from(format!("shot.exr.{suffix}")));
            assert_eq!(sidecar(Path::new("out/still.png"), suffix), PathBuf::from(format!("out/still.png.{suffix}")));
            assert_ne!(mp4, mov);
        }
    }

    #[test]
    fn unknown_extensions_are_not_directories() {
        for ok in ["out", "out/frames", "out/still.PNG", "x.%06d.exr", "a.mp4", "a.MOV", "frames.v2/", ".", "..", "out/.hidden"] {
            assert!(recognized_destination(Path::new(ok)), "{ok}");
        }
        for bad in ["still.jpg", "frames.v2", "clip.mp5", "out/x.webp", "shot.json"] {
            assert!(!recognized_destination(Path::new(bad)), "{bad}");
        }
        assert!(directory_marked(Path::new("frames.png/")) && !directory_marked(Path::new("frames.png")));
        for directory in ["frames.mp4/", "frames.MOV/", "frames"] {
            assert!(!video_destination(Path::new(directory)), "{directory}");
        }
        assert!(video_destination(Path::new("clip.MP4")) && video_destination(Path::new("clip.mov")));
    }
}

#[cfg(test)]
mod channel_tests {
    use super::*;
    #[test]
    fn default_is_color_and_all_includes_declared_aovs() {
        let aovs = vec![
            vork_scene::v2::Aov { name: "heat".into(), kind: vork_scene::v2::AovType::Value },
            vork_scene::v2::Aov { name: "tint".into(), kind: vork_scene::v2::AovType::Color },
        ];
        let mut expected: Vec<Output> = Output::builtins().collect();
        assert_eq!(resolve_outputs(Shot::default().outputs, &aovs), vec![Output::Color]);
        expected.extend([Output::Aov("heat".into()), Output::Aov("tint".into())]);
        assert_eq!(resolve_outputs(Vec::new(), &aovs), expected);
        for explicit in [vec![Output::Color], vec![Output::Aov("heat".into())]] {
            assert_eq!(resolve_outputs(explicit.clone(), &aovs), explicit);
        }
    }
}

/// Admission of the finite output request set, before any replay or exposure.
/// Simulation and shutter consumers need this traversal; ordinary animation
/// does not get an extra evaluation. Each shutter envelope is derived independently from its
/// nominal integer identity and existing numeric shutter controls.
fn validate_clock_requests(scene:&InstalledScene,requests:impl Iterator<Item=vork_time::Request>)->Result<()> {
    let compute=scene.compute.as_ref().filter(|compute|compute.has_simulation());
    let shutter = crate::plan::effective_shutter(&scene.render);
    let animated_shutter = !scene.render.settings.pinhole_instant && scene.animation.has_shutter_animation();
    let has_exposure = animated_shutter || shutter.is_some_and(|m| m.shutter > 0.);
    if compute.is_none() && !has_exposure {return Ok(())}
    use vork_time::exact::{Germ,decimal,ieee};
    let mut samples=scene.animation.samples();
    let rate=decimal(&scene.render.fps.to_string())?;
    for request in requests {
        request.numeric()?;
        if let Some(compute)=compute {compute.validate_request(&request)?;}
        if scene.render.settings.pinhole_instant { continue; }
        let nominal=request.exact()?;
        let cut=scene.exposure_has_cut(&request)?;
        if animated_shutter {scene.animation.sample_shutter(request.numeric()?,&mut samples,&scene.render);}
        let shutter=if animated_shutter {samples.render.as_ref().unwrap().motion_blur.as_ref()}else{shutter};
        let span=ieee(shutter.map_or(0.,|s|s.shutter))?/&rate;
        anyhow::ensure!(span>=Default::default(),"animated shutter must be nonnegative");
        let offset=ieee(shutter.map_or(0.,|s|s.position.offset()))?;
        for position in [decimal("-1/2")?,decimal("1/2")?] {
            let endpoint=nominal.add(&Germ::point((&position+&offset)*&span));
            let endpoint=scene.shutter_request(&nominal,endpoint,cut)?;
            endpoint.numeric()?;
            if let Some(compute)=compute {compute.validate_request(&endpoint)?;}
        }
    }
    Ok(())
}

/// Check every nominal frame and its shutter endpoints using render's clock admission.
/// The installed scene's clocks over its whole clip: CPU arithmetic on authored times.
pub(crate) fn check_timeline(scene: &InstalledScene) -> Result<()> {
    let frames = clip_frame_count(&scene.render)?;
    validate_clock_requests(scene, (0..frames).map(|index| vork_time::Request::Frame(index as u32, scene.render.fps))).map_err(scene_error)
}

pub(crate) fn clip_frame_count(render: &vork_scene::Render) -> Result<usize> {
    frame_count(&render.duration, render.fps)
}

fn frame_count(duration: &vork_time::Clock, fps: vork_scene::Time) -> Result<usize> {
    let count = duration.exact() * vork_time::exact::decimal(&fps.to_string()).map_err(scene_error)?;
    let frames: usize = count.ceil().to_integer().try_into().context("output frame count exceeds usize").map_err(scene_error)?;
    ensure_usage!(frames > 0 && frames <= u32::MAX as usize, "output frame count exceeds u32");
    Ok(frames)
}
