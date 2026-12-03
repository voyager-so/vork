//! `vork session`: a kept-alive worker driven by JSON lines on stdin and stdout.
//!
//! One request per line, one reply per line, in order; renderer progress and
//! warnings keep going to stderr. The device, pipeline caches and the installed
//! scene live for the whole session; editing is `open` again with the whole
//! document. Same-build private: the SDK `Session` objects speak it; the framing
//! is not a public contract.
use anyhow::{Context, Result};
use serde::Deserialize;
use std::io::{BufRead, BufReader, Read, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use vork_render::shot::Shot;
use vork_render::shot::worker::{REUSE_KEY, Reuse, Source, Worker};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// A scene file, or the whole document as JSON with the directory its relative files resolve against.
    Open {
        #[serde(default)]
        scene: Option<PathBuf>,
        #[serde(default)]
        document: Option<serde_json::Value>,
        #[serde(default)]
        base: Option<PathBuf>,
    },
    Render(RenderRequest),
    Ask { questions: serde_json::Value },
    Close,
}
/// Today's `render` options, as JSON.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderRequest {
    #[serde(default)]
    supersedes: Option<serde_json::Value>,
    #[serde(default)]
    sample_budget: Option<u32>,
    #[serde(default)]
    continue_from: Option<serde_json::Value>,
    #[serde(deserialize_with = "one_or_many")]
    out: Vec<serde_json::Value>,
    #[serde(default)]
    at: Option<vork_time::Clock>,
    #[serde(default)]
    frame_start: Option<usize>,
    #[serde(default)]
    frame_end: Option<usize>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    set: serde_json::Map<String, serde_json::Value>,
    /// Default colour; ["all"] selects controls and every declared AOV.
    #[serde(default)]
    channels: Vec<String>,
    #[serde(default)]
    exr_codec: Option<String>,
    #[serde(default)]
    png_depth: Option<String>,
    #[serde(default)]
    no_write: bool,
    #[serde(default)]
    gpu_only: bool,
    #[serde(default)]
    diagnostics: bool,
    /// The first picture available instead of the final one: one sample, no
    /// denoise, labelled `provisional: true`; render again for the final.
    #[serde(default)]
    provisional: bool,
}
fn one_or_many<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<serde_json::Value>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value { serde_json::Value::Array(values) => values, value => vec![value] })
}
fn usage(error: anyhow::Error) -> anyhow::Error { error.context(vork_render::failure::FailureKind::Usage) }
impl RenderRequest {
    fn shot(self) -> Result<Shot> {
        if self.sample_budget == Some(0) || (self.sample_budget.is_some() && self.continue_from.is_some()) {
            return Err(usage(anyhow::anyhow!("declare a positive sample_budget on the first render only")));
        }
        // Exactly what `--set KEY=VALUE` accepts: a string value is read as the
        // CLI reads it (resolution also as WxH or W,H), so the messages hold.
        let mut settings = serde_json::Map::new();
        let provisional = self.provisional;
        for (key, value) in self.set {
            anyhow::ensure!(vork_scene::CallOverrides::KEYS.contains(&key.as_str()),
                "{}", usage(anyhow::anyhow!("unknown render-call field {key}; fields: {}", vork_scene::CallOverrides::KEYS.join(", "))));
            let value = match value {
                serde_json::Value::String(text) if key != "camera" => vork_scene::CallOverrides::parse(&format!("{key}={text}")).map_err(usage)?.1,
                value => value,
            };
            settings.insert(key, value);
        }
        if provisional {
            settings.insert("samples".into(), 1.into());
            settings.insert("denoise".into(), false.into());
        }
        let pixels = self.out == [serde_json::json!({"reply":"rgba8"})];
        if pixels && (self.frame_start.is_some() || self.frame_end.is_some() || self.gpu_only || self.png_depth.is_some() || !self.channels.is_empty()) {
            return Err(usage(anyhow::anyhow!("RGBA8 reply requires a single color still")));
        }
        let out = self.out.into_iter().filter(|_| !pixels).map(|value| match value.as_str() {
            Some(path) => path.parse().map_err(anyhow::Error::msg),
            None => serde_json::from_value(value).map_err(|e| anyhow::anyhow!("output descriptor: {e}")),
        }).collect::<Result<Vec<_>>>().map_err(usage)?;
        Ok(Shot {
            outputs: if pixels { vec![vork_render::shot::Output::Color] } else { super::render_channels(self.channels, &out)? },
            reply_pixels: pixels.then(Default::default),
            out,
            profile: Some(vork_scene::Profile::load(self.profile.as_deref().unwrap_or(vork_scene::DEFAULT_PROFILE)).map_err(usage)?),
            settings,
            at: self.at,
            frame_start: self.frame_start,
            frame_end: self.frame_end,
            exr_codec: match self.exr_codec { Some(codec) => codec.parse().map_err(|e: String| usage(anyhow::anyhow!(e)))?, None => Default::default() },
            png_depth: match self.png_depth { Some(depth) => depth.parse().map_err(|e: String| usage(anyhow::anyhow!(e)))?, None => Default::default() },
            no_write: self.no_write || pixels,
            gpu_only: self.gpu_only,
            diagnostics: self.diagnostics,
            provisional,
            ..Default::default()
        })
    }
}

struct Exposure {
    id: serde_json::Value,
    options: serde_json::Value,
    window: vork_render::shot::SampleWindow,
}

impl Exposure {
    fn prepare(previous: Option<&Self>, id: &serde_json::Value, value: &mut serde_json::Value) -> Result<Option<Self>> {
        let continuation = value.get("continue_from");
        let Some(budget) = value.get("sample_budget").or(continuation) else { return Ok(None) };
        anyhow::ensure!(!id.is_null(), "progressive render requires a request id");
        let prior = continuation.map(|source| {
            previous.filter(|p| &p.id == source && source != id).context("continue_from requires the last delivered exposure id")
        }).transpose()?;
        let budget = if let Some(prior) = prior {
            anyhow::ensure!(value.get("sample_budget").is_none(), "the initial render declares sample_budget");
            prior.window.budget
        } else {
            let n = budget.as_u64().context("sample_budget must be a positive integer")?;
            usize::try_from(n)?
        };
        let count = value["set"]["samples"].as_u64().context("progressive render requires integer set.samples")?;
        let first = prior.map_or(0, |p| p.window.end);
        let end = first.checked_add(usize::try_from(count)?).context("sample range overflow")?;
        anyhow::ensure!(count > 0 && end <= budget, "requested samples exceed the declared budget or are zero");

        let mut options = value.clone();
        let obj = options.as_object_mut().context("expected render options")?;
        for key in ["out","op","supersedes","continue_from","sample_budget"] { obj.remove(key); }
        if let Some(set) = obj.get_mut("set").and_then(|v| v.as_object_mut()) {
            set.remove("samples");
            if set.is_empty() { obj.remove("set"); }
        }
        if let Some(prior) = prior {
            // A continuation can repeat its initial options or inherit them.
            for (key, field) in obj.iter() {
                if key == "set" {
                    for (k, v) in field.as_object().context("expected settings object")? {
                        anyhow::ensure!(prior.options["set"].get(k) == Some(v), "continuation setting {k} changed");
                    }
                } else {
                    anyhow::ensure!(prior.options.get(key) == Some(field), "continuation option {key} changed");
                }
            }
            options = prior.options.clone();
            for (key, field) in options.as_object().unwrap() { value[key] = field.clone(); }
        }
        let destination = serde_json::json!({"reply":"rgba8"});
        let reply_pixels = value["out"] == destination || value["out"].as_array().is_some_and(|items| items.as_slice() == std::slice::from_ref(&destination));
        anyhow::ensure!(reply_pixels && value["provisional"] != true,
            "a progressive exposure requires a single RGBA8 still and an explicit sample count");
        value["set"]["samples"] = u32::try_from(budget)?.into();
        Ok(Some(Self { id:id.clone(), options, window:vork_render::shot::SampleWindow {first,end,budget} }))
    }
}

fn failure(id: &serde_json::Value, error: &anyhow::Error) -> serde_json::Value {
    let kind = match vork_render::failure::exit_code(error) { 2 => "usage", 3 => "scene", 5 => "io", _ => "device" };
    let mut reply = serde_json::json!({"id": id, "ok": false, "kind": kind, "error": crate::output::diagnostic(error, "profile \"std/path\"")});
    if let Some(loss) = error.downcast_ref::<vork_render::failure::GpuLost>() {
        reply["terminal_error"] = loss.to_string().into();
    }
    reply
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod scratch {
    use std::os::fd::RawFd;
    use std::sync::{Mutex, MutexGuard, OnceLock, mpsc::{sync_channel, SyncSender}};
    use std::time::{Duration, Instant};

    const IDLE_GRACE: Duration = Duration::from_millis(25);

    struct Activity {
        last_reply: Option<Instant>,
        buffered_input: bool,
    }

    static SESSION: Mutex<Activity> = Mutex::new(Activity { last_reply: None, buffered_input: false });

    pub(super) struct RequestGuard(MutexGuard<'static, Activity>);

    impl Drop for RequestGuard {
        fn drop(&mut self) {
            self.0.last_reply = Some(Instant::now());
        }
    }

    impl RequestGuard {
        pub(super) fn buffered_input(&mut self, buffered: bool) {
            self.0.buffered_input = buffered;
        }
    }

    pub(super) fn request() -> RequestGuard {
        RequestGuard(SESSION.lock().unwrap())
    }

    pub(super) fn can_wait_for_input(fd: RawFd) -> bool {
        // SAFETY: F_GETFL takes no argument beyond the descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || flags & libc::O_ACCMODE == libc::O_WRONLY || flags & libc::O_NONBLOCK != 0 {
            return false;
        }

        // A noncanonical terminal with VMIN=0 can return zero on an idle
        // read. Its VTIME timer starts at read, which poll would postpone.
        let mut termios = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: tcgetattr initializes termios on success. Nonterminals fail.
        if unsafe { libc::tcgetattr(fd, termios.as_mut_ptr()) } != 0 {
            return true;
        }
        let termios = unsafe { termios.assume_init() };
        termios.c_lflag & libc::ICANON != 0 || termios.c_cc[libc::VMIN] != 0
    }

    fn input_idle(fd: RawFd) -> bool {
        let mut input = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        // SAFETY: poll receives one valid entry and returns immediately.
        // EOF and poll errors also take precedence over maintenance.
        (unsafe { libc::poll(&mut input, 1, 0) }) == 0
    }

    fn wait_until_idle(session: &Mutex<Activity>, fd: RawFd) -> MutexGuard<'_, Activity> {
        loop {
            let activity = session.lock().unwrap();
            let since_reply = activity.last_reply.map_or(Duration::ZERO, |at| at.elapsed());
            let remaining = IDLE_GRACE.saturating_sub(since_reply);
            if remaining.is_zero() && !activity.buffered_input && input_idle(fd) {
                return activity;
            }
            drop(activity);
            std::thread::sleep(if remaining.is_zero() { IDLE_GRACE } else { remaining });
        }
    }

    fn worth_trimming(free: usize) -> bool {
        // Cold Classroom retained 1.6 GiB of scratch, Water over 20 GiB.
        free >= 1 << 30
    }

    pub(super) fn schedule() {
        static QUEUE: OnceLock<Option<SyncSender<()>>> = OnceLock::new();
        let queue = QUEUE.get_or_init(|| {
            let (tx, rx) = sync_channel(1);
            let started = std::thread::Builder::new().spawn(move || {
                while rx.recv().is_ok() {
                    loop {
                        let _idle = wait_until_idle(&SESSION, libc::STDIN_FILENO);
                        let _ = rx.try_recv();
                        // SAFETY: glibc synchronizes both the arena summary and trim.
                        if !worth_trimming(unsafe { libc::mallinfo2().fordblks }) {
                            break;
                        }
                        // Input can arrive while glibc is summing the arenas.
                        // In that case keep the same check pending.
                        if input_idle(libc::STDIN_FILENO) {
                            unsafe { libc::malloc_trim(0); }
                            break;
                        }
                    }
                }
            });
            // The session can keep serving requests if the OS refused the thread.
            started.ok().map(|_| tx)
        });
        // One pending check covers all retirements before it starts.
        if let Some(queue) = queue {
            let _ = queue.try_send(());
        }
    }

    #[test]
    fn threshold_is_one_gibibyte() {
        assert!(!worth_trimming((1 << 30) - 1));
        assert!(worth_trimming(1 << 30));
    }

    #[test]
    fn readable_input_and_eof_defer_maintenance() {
        use std::io::Write;
        use std::os::{fd::AsRawFd, unix::net::UnixStream};
        let (reader, mut writer) = UnixStream::pair().unwrap();
        assert!(input_idle(reader.as_raw_fd()));
        writer.write_all(b"\n").unwrap();
        assert!(!input_idle(reader.as_raw_fd()));

        let (reader, writer) = UnixStream::pair().unwrap();
        drop(writer);
        assert!(!input_idle(reader.as_raw_fd()));
    }

    #[test]
    fn pending_check_waits_for_the_reply_and_prefetched_input() {
        use std::os::{fd::AsRawFd, unix::net::UnixStream};
        let (reader, _writer) = UnixStream::pair().unwrap();
        let session = Mutex::new(Activity { last_reply: None, buffered_input: false });
        let mut request = session.lock().unwrap();
        std::thread::scope(|scope| {
            let (started, waiting) = sync_channel(0);
            let (checked, completed) = sync_channel(1);
            let session = &session;
            scope.spawn(move || {
                started.send(()).unwrap();
                let _idle = wait_until_idle(session, reader.as_raw_fd());
                checked.send(Instant::now()).unwrap();
            });
            waiting.recv().unwrap();
            assert!(completed.try_recv().is_err());
            request.last_reply = Some(Instant::now());
            request.buffered_input = true;
            drop(request);
            assert!(completed.recv_timeout(2 * IDLE_GRACE).is_err());

            let replied = Instant::now();
            let mut follow_up = session.lock().unwrap();
            follow_up.buffered_input = false;
            follow_up.last_reply = Some(replied);
            drop(follow_up);
            assert!(completed.recv_timeout(Duration::from_secs(2)).unwrap() >= replied + IDLE_GRACE);
        });
    }
}

fn open(worker: &mut Worker, scene: Option<PathBuf>, document: Option<serde_json::Value>, base: Option<PathBuf>) -> Result<serde_json::Value> {
    let opened = match (scene, document) {
        (Some(path), None) if base.is_none() => worker.open(Source::File(&path))?,
        (None, Some(document)) => worker.open(Source::Document { document, base: base.as_deref().unwrap_or(Path::new(".")) })?,
        _ => return Err(usage(anyhow::anyhow!(
            "open takes scene (a file path) or document (the whole scene as JSON, with base naming the directory for its relative files), not both"))),
    };
    Ok(serde_json::json!({"revision": opened.revision, REUSE_KEY: opened.reuse.name(), "changed": opened.changed, "_internal": opened.preparation}))
}

struct PendingLine {
    line: String,
    render_id: Option<serde_json::Value>,
    supersedes: Option<serde_json::Value>,
    superseded_by: Option<serde_json::Value>,
}

impl PendingLine {
    fn new(line: String, scene: Option<&vork_render::shot::DeliveryScene>) -> Self {
        let mut pending = Self { line, render_id: None, supersedes: None, superseded_by: None };
        // Skip the scene body of an open. Parse the full render only when it
        // asks to interrupt another request before the worker can validate it.
        #[derive(Deserialize)]
        struct Envelope {
            op: String,
            id: Option<serde_json::Value>,
            supersedes: Option<serde_json::Value>,
        }
        if let Ok(Envelope { op, id: Some(id), supersedes }) = serde_json::from_str(&pending.line)
            && op == "render"
        {
            if let Some(target) = supersedes && target != id
                && vork_scene::diagnostics::too_deep(pending.line.as_bytes(), vork_scene::MAX_JSON_DEPTH + 1, "request").is_none()
                && let Ok(mut value) = vork_scene::diagnostics::read_value(pending.line.as_bytes())
                && let Some(fields) = value.as_object_mut()
            {
                fields.remove("id");
                // A refused render must preserve the active render, retained exposure ID
                // and sample prefix, installation count and revision.
                // Admission can request a stop only after the execution checks
                // pass. A continuation needs the worker's delivered prefix, so
                // leave it queued until that state is known.
                if Exposure::prepare(None, &id, &mut value).is_ok()
                    && let Ok(Request::Render(render)) = serde_json::from_value(value)
                    && let Ok(shot) = render.shot()
                    && scene.is_some_and(|scene| shot.admits_eager_replacement(scene)) {
                    pending.supersedes = Some(target);
                }
            }
            pending.render_id = Some(id);
        }
        pending
    }

    // Only the worker can acknowledge the stop at publication. An admission
    // racing a completed exchange leaves the entire packet (including pixels)
    // intact. Only requests removed from the queue can skip that handshake.
    fn complete(&self, reply: &mut serde_json::Value) -> Result<()> {
        if reply["kind"] == "superseded" {
            *reply = self.superseded_reply().context("worker stopped without a superseder")?;
        }
        Ok(())
    }

    fn superseded_reply(&self) -> Option<serde_json::Value> {
        self.superseded_by.as_ref().map(|by| serde_json::json!({
            "id":self.render_id, "ok":false, "kind":"superseded", "superseded_by":by,
            "error":"render superseded by a later request"
        }))
    }
}

#[derive(Default)]
struct ReadAhead {
    pending: std::collections::VecDeque<PendingLine>,
    partial: Vec<u8>,
    scene: Option<vork_render::shot::DeliveryScene>,
}

impl ReadAhead {
    fn admit(&mut self, line: PendingLine, active: &mut PendingLine, stop: &crate::supervise::SessionStop) {
        if let Some(target) = &line.supersedes {
            if active.render_id.as_ref() == Some(target) && active.superseded_by.is_none() {
                active.superseded_by = line.render_id.clone();
                stop.set(true);
            } else if let Some(queued) = self.pending.iter_mut().find(|r| r.render_id.as_ref() == Some(target) && r.superseded_by.is_none()) {
                queued.superseded_by = line.render_id.clone();
            }
        }
        self.pending.push_back(line);
    }

    fn poll(&mut self, input: &mut BufReader<std::fs::File>, active: &mut PendingLine,
        stop: &crate::supervise::SessionStop) -> Result<()> {
        let available = queued_bytes(input.get_mut()).saturating_add(input.buffer().len() as u64).min(65536);
        if available == 0 { return Ok(()); }
        let mut chunk = Vec::new();
        input.take(available).read_to_end(&mut chunk)?;
        for part in chunk.split_inclusive(|c| *c == b'\n') {
            self.partial.extend_from_slice(part);
            if part.last() == Some(&b'\n') {
                let line = String::from_utf8(std::mem::take(&mut self.partial)).context("read session request")?;
                if !line.trim().is_empty() { let scene = self.scene.as_ref().filter(|_| !self.pending.iter().any(|line| is_open_request(&line.line)));
                    self.admit(PendingLine::new(line, scene), active, stop); }
            }
        }
        Ok(())
    }

    fn next(&mut self, input: &mut BufReader<std::fs::File>) -> Result<Option<PendingLine>> {
        if let Some(line) = self.pending.pop_front() { return Ok(Some(line)); }
        let mut bytes = std::mem::take(&mut self.partial);
        match input.read_until(b'\n', &mut bytes) {
            #[cfg(unix)]
            Err(error) if error.raw_os_error() == Some(libc::EBADF) => {},
            other => { other.context("read session request")?; }
        }
        if bytes.is_empty() { return Ok(None); }
        let mut line = String::from_utf8(bytes).context("read session request")?;
        if !line.ends_with('\n') { line.push('\n'); }
        Ok(Some(PendingLine::new(line, self.scene.as_ref())))
    }
}

/// The parent speaks the public protocol. One worker owns the hot device and
/// installation across requests. Only an explicit open can publish a revision after worker loss.
fn supervised(camera_memory_mib: Option<NonZeroU32>) -> Result<()> {
    let mut stdin = session_input()?;
    let mut stdout = std::io::stdout().lock();
    let mut worker: Option<crate::supervise::SessionWorker> = None;
    let mut revision = 0;
    let mut installs = 0;
    let mut revision_offset = 0;
    let mut installs_offset = 0;
    let mut incoming = ReadAhead::default();
    let mut latest_edit_refused = false;
    loop {
        if let Some(active) = &worker {
            let reason = if incoming.pending.is_empty() {
                idle_loss(&stdin, || active.terminal_reason())?
            } else { active.terminal_reason() };
            if let Some(reason) = reason {
                finish_terminal(&mut stdin, &mut stdout, worker.take(), None, &reason, &mut incoming);
            }
        }
        let Some(mut request) = incoming.next(&mut stdin)? else { break };
        if request.line.trim().is_empty() { continue; }
        if let Some(reply) = request.superseded_reply() { write_reply(&mut stdout, &reply)?; continue; }
        if worker.is_none() {
            let next = crate::supervise::SessionWorker::spawn(camera_memory_mib)?;
            revision_offset = revision;
            installs_offset = installs;
            worker = Some(next);
        }
        let active = worker.as_mut().unwrap();
        let stop = active.stop.clone();
        stop.set(false);
        let response = if request.render_id.is_some() {
            // The exchange still owns the entire reply, including binary data.
            // Input monitoring never blocks on an unfinished line.
            let line = request.line.clone();
            std::thread::scope(|scope| -> Result<_> {
                use std::sync::mpsc::{sync_channel, RecvTimeoutError};
                let (send, receive) = sync_channel(1);
                scope.spawn(move || { let _ = send.send(active.exchange(&line)); });
                loop {
                    incoming.poll(&mut stdin, &mut request, &stop)?;
                    match receive.recv_timeout(std::time::Duration::from_millis(2)) {
                        Ok(reply) => return Ok(reply),
                        Err(RecvTimeoutError::Timeout) => {},
                        Err(RecvTimeoutError::Disconnected) => anyhow::bail!("session worker exchange stopped"),
                    }
                }
            })?
        } else { active.exchange(&request.line) };
        let line = &request.line;
        let (mut reply, pixels) = match response {
            Ok(packet) => packet,
            Err(error) => {
                let request = vork_scene::diagnostics::read_value(line.as_bytes()).unwrap_or_default();
                if let Some(active) = &worker && let Some(reason) = active.terminal_reason() {
                    let reply = terminal_refusal(&request["id"], &reason);
                    finish_terminal(&mut stdin, &mut stdout, worker.take(), Some(reply), &reason, &mut incoming);
                }
                worker = None;
                let mut reply = failure(&request["id"], &error);
                reply["error"] = format!("{}. Open the scene again to start a new revision.", reply["error"].as_str().unwrap()).into();
                (reply, Vec::new())
            }
        };
        if let Some(reason) = reply["terminal_error"].as_str().map(str::to_owned) {
            finish_terminal(&mut stdin, &mut stdout, worker.take(), Some(reply), &reason, &mut incoming);
        }
        if let Some(facts) = reply.as_object_mut().and_then(|fields| fields.remove("_delivery_scene")) {
            incoming.scene = serde_json::from_value(facts)?;
        }
        if worker.is_none() { incoming.scene = None; }
        request.complete(&mut reply)?;
        if reply["ok"] == true {
            if let Some(local) = reply["revision"].as_u64() {
                revision = local + revision_offset;
                reply["revision"] = revision.into();
                if let Some(receipt) = reply.get_mut("_internal") {
                    receipt["revision"] = revision.into();
                }
            }
            if let Some(local) = reply["installs"].as_u64() {
                installs = local + installs_offset;
                reply["installs"] = installs.into();
            }
            if reply.get("changed").is_some() {
                // A successful open publishes a revision, even for an identical document.
                latest_edit_refused = false;
            } else if latest_edit_refused && let Some(rendered) = reply.get_mut("result") {
                let message = format!("Rendered revision {revision}. The latest session edit was refused.");
                rendered["warnings"].as_array_mut().expect("render reply warnings").push(serde_json::json!(
                    vork_render::RenderWarning {
                        code: "session_edit_refused",
                        requested: serde_json::json!({"operation": "open"}),
                        dropped: message.clone(),
                    }
                ));
                eprintln!("WARNING: {message}");
            }
        } else if is_open_request(&line) {
            latest_edit_refused = true;
        }
        write_reply(&mut stdout, &reply)?;
        if !pixels.is_empty() { stdout.write_all(&pixels)?; stdout.flush()?; }
        let closed = reply["ok"] == true && reply.get("revision").is_none();
        if closed { break; }
    }
    if let Some(worker) = worker { worker.finish()?; }
    Ok(())
}

fn is_open_request(line: &str) -> bool {
    #[derive(Deserialize)]
    struct Operation { op: String }
    // Skip the document so even a request refused at the scene depth limit can be identified.
    line.trim_start().starts_with('{')
        && serde_json::from_str::<Operation>(line).is_ok_and(|request| request.op == "open")
}

fn finish_terminal(stdin: &mut BufReader<std::fs::File>, stdout: &mut impl Write,
    worker: Option<crate::supervise::SessionWorker>, failed: Option<serde_json::Value>, reason: &str, incoming: &mut ReadAhead) -> ! {
    let result = (|| -> Result<()> {
        if let Some(failed) = failed { write_reply(stdout, &failed)?; }
        for line in incoming.pending.drain(..) {
            let request = vork_scene::diagnostics::read_value(line.line.as_bytes()).unwrap_or_default();
            write_reply(stdout, &terminal_refusal(&request["id"], reason))?;
        }
        deliver_loss_prefixed(stdin, |value| write_reply(stdout, &value), None, reason, std::mem::take(&mut incoming.partial))
    })();
    if let Err(error) = result {
        eprintln!("could not deliver GPU loss to session client: {error:#}");
    }
    if let Some(worker) = worker && let Err(error) = worker.reap_terminal() {
        eprintln!("{error:#}");
    }
    std::process::exit(4);
}

/// Bytes already waiting beyond the reader's own buffer. The terminal path must
/// not wait for another request or for a writer to finish a partial line.
fn queued_bytes(file: &mut std::fs::File) -> u64 {
    use std::io::Seek;
    if let Ok(meta) = file.metadata() && meta.is_file() {
        return meta.len().saturating_sub(file.stream_position().unwrap_or(meta.len()));
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut available: libc::c_int = 0;
        // SAFETY: FIONREAD writes a single int and does not consume input.
        if unsafe { libc::ioctl(file.as_raw_fd(), libc::FIONREAD, &mut available) } == 0 {
            return available.max(0) as u64;
        }
    }
    #[cfg(windows)]
    if let Some(available) = pipe_bytes(file) { return available; }
    0
}

#[cfg(windows)]
fn pipe_bytes(file: &std::fs::File) -> Option<u64> {
    use std::{ffi::c_void, os::windows::io::AsRawHandle, ptr};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn PeekNamedPipe(pipe: *mut c_void, buf: *mut c_void, size: u32, read: *mut u32,
            available: *mut u32, left: *mut u32) -> i32;
    }
    let mut available = 0;
    // SAFETY: query only the byte count of the SDK's stdin pipe.
    let ok = unsafe { PeekNamedPipe(file.as_raw_handle(), ptr::null_mut(), 0, ptr::null_mut(),
        &mut available, ptr::null_mut()) };
    (ok != 0).then_some(u64::from(available))
}

/// Pipes can stay open indefinitely. Recheck terminal state while waiting for input.
fn idle_loss<T>(stdin: &BufReader<std::fs::File>, mut loss: impl FnMut() -> Option<T>) -> std::io::Result<Option<T>> {
    loop {
        if let Some(reason) = loss() { return Ok(Some(reason)); }
        if !stdin.buffer().is_empty() { return Ok(None); }
        #[cfg(unix)]
        {
            use std::io::IsTerminal;
            use std::os::fd::AsRawFd;
            let fd = stdin.get_ref().as_raw_fd();
            // Preserve read-driven terminal timeouts and nonblocking input.
            if stdin.get_ref().is_terminal() { return Ok(None); }
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            if !scratch::can_wait_for_input(fd) { return Ok(None); }
            let mut input = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: poll receives one valid entry.
            match unsafe { libc::poll(&mut input, 1, 100) } {
                n if n > 0 => return Ok(None),
                0 => {},
                _ => {
                    let error = std::io::Error::last_os_error();
                    if error.kind() != std::io::ErrorKind::Interrupted { return Err(error); }
                }
            }
        }
        #[cfg(windows)]
        match pipe_bytes(stdin.get_ref()) {
            Some(0) => std::thread::sleep(std::time::Duration::from_millis(50)),
            _ => return Ok(None),
        }
    }
}

fn write_reply(out: &mut impl Write, value: &serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *out, value).map_err(|e| crate::output::error(e.into()))?;
    out.write_all(b"\n").map_err(crate::output::error)?;
    out.flush().map_err(crate::output::error)
}

fn terminal_refusal(id: &serde_json::Value, reason: &str) -> serde_json::Value {
    serde_json::json!({"id": id, "ok": false, "kind": "device",
        "error": reason, "terminal_error": reason})
}

fn deliver_loss(stdin: &mut BufReader<std::fs::File>, reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>, reason: &str) -> Result<()> {
    deliver_loss_prefixed(stdin, reply, failed, reason, Vec::new())
}

fn deliver_loss_prefixed(stdin: &mut BufReader<std::fs::File>, mut reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>, reason: &str, mut line: Vec<u8>) -> Result<()> {
    if let Some(failed) = failed { reply(failed)?; }
    #[derive(Deserialize)]
    struct Envelope { #[serde(default)] id: serde_json::Value }
    let available = queued_bytes(stdin.get_mut()) + stdin.buffer().len() as u64;
    let mut queued = stdin.take(available);
    loop {
        queued.read_until(b'\n', &mut line)?;
        if line.is_empty() { break; }
        if !line.iter().all(u8::is_ascii_whitespace) {
            match serde_json::from_slice::<Envelope>(&line) {
                Ok(request) => reply(terminal_refusal(&request.id, reason))?,
                Err(_) if line.ends_with(b"\n") => reply(terminal_refusal(&serde_json::Value::Null, reason))?,
                Err(_) => break, // Incomplete line from a writer that still holds stdin.
            }
        }
        line.clear();
    }
    Ok(())
}

fn exit_lost(stdin: &mut BufReader<std::fs::File>, mut reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>) -> ! {
    let reason = vork_render::failure::GpuLost.to_string();
    crate::supervise::record_terminal(&reason);
    if let Err(error) = deliver_loss(stdin, &mut reply, failed, &reason) {
        eprintln!("could not deliver GPU loss to session client: {error:#}");
    }
    vork_render::shot::exit_gpu_lost()
}

/// Serve requests until close, EOF or a reported device loss.
pub fn run(gpu: Option<vork_render::GpuSelection>, camera_memory_mib: Option<NonZeroU32>) -> Result<()> {
    if !crate::supervise::worker() { return supervised(camera_memory_mib); }
    let _journal = crate::supervise::events(false)?;
    if let Some(index) = gpu { vork_render::select_gpu(index); }
    serve(Worker::render)
}

fn session_input() -> Result<BufReader<std::fs::File>> {
    #[cfg(unix)]
    let input = std::os::fd::AsFd::as_fd(&std::io::stdin()).try_clone_to_owned();
    #[cfg(windows)]
    let input = std::os::windows::io::AsHandle::as_handle(&std::io::stdin()).try_clone_to_owned();
    // Own the only read buffer so both shutdown and idle maintenance see prefetched input.
    Ok(BufReader::new(std::fs::File::from(input.context("duplicate session input")?)))
}

fn serve(mut render: impl FnMut(&mut Worker, Shot) -> Result<(serde_json::Value, Reuse)>) -> Result<()> {
    let mut stdin = session_input()?;
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    let mut worker = Worker::new();
    let loss = worker.gpu_loss().clone();
    let stop = crate::supervise::SessionStop::for_worker()?;
    let mut exposure: Option<Exposure> = None;
    loop {
        let mut reply = |value| write_reply(&mut stdout, &value);
        // Leave ready input visible to maintenance until we hold the guard.
        if idle_loss(&stdin, || loss.is_lost().then_some(()))?.is_some() {
            exit_lost(&mut stdin, &mut reply, None);
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        let mut request_guard = scratch::request();
        let mut line = String::new();
        let read = stdin.read_line(&mut line);
        // Rust's Stdin treats EBADF (including write-only stdin) as EOF.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        let read = match read {
            Err(error) if error.raw_os_error() == Some(libc::EBADF) => Ok(0),
            other => other,
        };
        if read.context("read session request")? == 0 { break; }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        request_guard.buffered_input(!stdin.buffer().is_empty());
        if line.trim().is_empty() { continue; }
        // Match BufRead::lines, including for the request depth diagnostic.
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') { line.pop(); }
        }
        // An inline document is one level inside the request.
        // A request nested past the limit carries a document nested past it: that is the scene's refusal, not a
        // malformed request, and the session goes on to the next request.
        let read = match vork_scene::diagnostics::too_deep(line.as_bytes(), vork_scene::MAX_JSON_DEPTH + 1, "request") {
            Some(refusal) => Err(refusal.context(vork_render::failure::FailureKind::Scene)),
            None => vork_scene::diagnostics::read_value(line.as_bytes()).map_err(|error| usage(anyhow::anyhow!("request is not a JSON object: {error}"))),
        };
        let mut value: serde_json::Value = match read {
            Ok(value) => value,
            Err(error) => {
                reply(failure(&serde_json::Value::Null, &error))?;
                continue;
            }
        };
        let id = value.as_object_mut().and_then(|object| object.remove("id")).unwrap_or(serde_json::Value::Null);
        if loss.is_lost() {
            exit_lost(&mut stdin, &mut reply, Some(failure(&id, &vork_render::failure::GpuLost.into())));
        }
        let pending_exposure = if value["op"] == "render" {
            match Exposure::prepare(exposure.as_ref(), &id, &mut value) {
                Ok(pending) => pending,
                Err(error) => { reply(failure(&id, &usage(error)))?; continue; }
            }
        } else { None };
        let request: Request = match serde_json::from_value(value) {
            Ok(request) => request,
            Err(error) => { reply(failure(&id, &usage(anyhow::anyhow!("{error}; requests are open {{scene | document, base}}, render {{out, at, profile, set, channels, provisional}}, ask {{questions}} and close"))))?; continue; }
        };
        if let Request::Render(render) = &request && let Some(target) = &render.supersedes
            && (id.is_null() || target == &id) {
            reply(failure(&id, &usage(anyhow::anyhow!("supersedes requires a distinct render id"))))?;
            continue;
        }
        let previous_generation = worker.exposure_generation();
        let closing = matches!(&request, Request::Close);
        let mut pixel_sink = None;
        let result = match request {
            Request::Ask { questions } => worker.ask(&questions).map_err(crate::ask::single_line).map(|answers|serde_json::json!({
                "id":id,"ok":true,"revision":worker.revision(),"answers":answers,
            })),
            Request::Open { scene, document, base } => open(&mut worker, scene, document, base).and_then(|mut opened| {
                opened["_delivery_scene"] = serde_json::to_value(worker.delivery_scene())?;
                opened["id"] = id.clone();
                opened["ok"] = true.into();
                Ok(opened)
            }),
            Request::Render(request) => { let provisional = request.provisional; request.shot().and_then(|mut shot| {
                shot.sample_window = pending_exposure.as_ref().map(|p| p.window);
                if let Some(stop) = &stop { shot.stop = Some(stop.clone()); }
                pixel_sink = shot.reply_pixels.clone();
                render(&mut worker, shot)
            }).and_then(|(report, reuse)| {
                if report["interrupted"] == true {
                    pixel_sink = None;
                    return Ok(serde_json::json!({"id":id,"ok":false,"kind":"superseded"}));
                }
                let mut rendered = serde_json::json!({
                    "id": id, "ok": true, "revision": worker.revision(), REUSE_KEY: reuse.name(), "installs": worker.installs(),
                    "provisional": provisional, "_internal": report["_internal"],
                    "device_reused": report["device_reused"], "install_reused": report["install_reused"],
                    "result": {"warnings": report["warnings"], "exposure": report["exposure"], "sidecars": report["sidecars"], "frames": report["frames"]},
                    "timing": {"wall_ms": report["wall_ms"], "device_ms": report["device_ms"], "install_ms": report["install_ms"],
                        "ready_ms": report["ready_ms"], "first_frame_ms": report["first_frame_ms"], "loop_wall_ms": report["loop_wall_ms"]},
                    "report": if report["render_settings"].is_null() { serde_json::Value::Null } else { serde_json::json!({"render_settings": report["render_settings"]}) },
                });
                if let Some(p) = &pending_exposure { rendered["result"]["samples"] = p.window.end.into(); }
                if let Some(sink) = &pixel_sink {
                    let bytes = sink.get().context("still completed without pixels")?;
                    let [width, height]: [u32; 2] = serde_json::from_value(report["resolution"].clone())?;
                    anyhow::ensure!(u64::from(width) * u64::from(height) == (bytes.len() / 4) as u64 && bytes.len() % 4 == 0,
                        "RGBA8 readback size disagrees with render resolution");
                    rendered["result"]["pixels"] = serde_json::json!({"format":"rgba8","width":width,"height":height,"bytes":bytes.len()});
                }
                Ok(rendered)
            }) }
            Request::Close => {
                worker.close();
                Ok(serde_json::json!({"id": id, "ok": true}))
            }
        };
        // Follow the worker's publication of a new output or opened revision,
        // and its ownership of a prefix taken for in-place continuation.
        if worker.exposure_generation() != previous_generation {
            exposure = pending_exposure.filter(|_| result.as_ref().is_ok_and(|reply| reply["ok"] == true));
        }
        match vork_render::failure::after_gpu(&loss, result) {
            Ok(value) => {
                reply(value)?;
                if let Some(bytes) = pixel_sink.as_ref().and_then(|sink| sink.get()) {
                    stdout.write_all(bytes)?;
                    stdout.flush()?;
                }
            }
            Err(error) if error.is::<vork_render::failure::GpuLost>() => {
                exit_lost(&mut stdin, &mut reply, Some(failure(&id, &error)))
            }
            Err(error) => reply(failure(&id, &error))?,
        }
        if closing { break; }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            drop(request_guard);
            vork_render::after_compile_reply(scratch::schedule);
        }
    }
    // Every output is delivered and every reply flushed; skip driver teardown like one-shot renders.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _shutdown_guard = scratch::request();
    let mut reply = |value| write_reply(&mut stdout, &value);
    if loss.is_lost() { exit_lost(&mut stdin, &mut reply, None); }
    std::io::stderr().flush()?;
    worker.finish_pipeline_save();
    worker.close();
    if loss.is_lost() { exit_lost(&mut stdin, &mut reply, None); }
    drop(stdout);
    vork_render::shot::exit_process(0)
}

#[cfg(test)]
#[path = "../tests/support/render_refusals.rs"]
mod render_refusals;

#[cfg(test)]
mod loss_tests {
    use super::*;
    use std::{process::{Command, Stdio}, time::{Duration, Instant}};

    #[test]
    fn reply_destination_selects_color_readback_without_a_file() -> Result<()> {
        let request: RenderRequest = serde_json::from_value(serde_json::json!({
            "out":{"reply":"rgba8"}, "at":0, "provisional":true
        }))?;
        let shot = request.shot()?;
        assert!(shot.reply_pixels.is_some() && shot.no_write && shot.out.is_empty());
        assert_eq!(shot.outputs, [vork_render::shot::Output::Color]);
        assert_eq!(shot.settings["samples"], 1);
        assert_eq!(shot.settings["denoise"], false);
        Ok(())
    }

    fn test_delivery_scene() -> vork_render::shot::DeliveryScene {
        serde_json::from_value(serde_json::json!({"duration":1,"fps":2,"resolution":[64,48],"aovs":[],"omitted_delivery":{"fps":false,"resolution":false},"canvas":false,"relative_stage":2})).unwrap()
    }

    #[test]
    fn refused_replacement_leaves_stop_and_queue_unchanged() -> Result<()> {
        use serde_json::json;
        let scene = test_delivery_scene();
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        for options in super::render_refusals::cases(&dir.path().join("look.png")) {
            let mut request = json!({"op":"render","id":2,"supersedes":1});
            request.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
            let mut active = PendingLine::new(json!({"id":1,"op":"render","out":{"reply":"rgba8"}}).to_string(), Some(&scene));
            let mut incoming = ReadAhead::default();
            incoming.admit(PendingLine::new(request.to_string(), Some(&scene)), &mut active, &stop);
            assert!(!vork_render::shot::StopSignal::requested(&stop), "{request}");
            assert!(active.superseded_reply().is_none(), "{request}");
            assert_eq!(incoming.pending.len(), 1, "{request}");
        }
        Ok(())
    }

    #[test]
    fn late_admission_preserves_the_workers_published_reply() -> Result<()> {
        use serde_json::json;
        let scene = test_delivery_scene();
        let mut active = PendingLine::new(json!({"id":1,"op":"render","out":"still.png"}).to_string(), Some(&scene));
        let mut incoming = ReadAhead::default();
        let dir = tempfile::tempdir()?;
        let stop = crate::supervise::SessionStop::map(dir.path(), true)?;
        // The worker has sent its publication acknowledgement; the supervisor
        // drains a replacement from stdin before consuming that packet.
        let published = json!({"id":1,"ok":true,"revision":1,"result":{"frames":1}});
        let mut packet = published.clone();
        let replacement = json!({"id":2,"op":"render","out":{"reply":"rgba8"},"supersedes":1});
        incoming.admit(PendingLine::new(replacement.to_string(), Some(&scene)), &mut active, &stop);
        assert!(vork_render::shot::StopSignal::requested(&stop));
        active.complete(&mut packet)?;
        assert_eq!(packet, published);
        Ok(())
    }

    #[test]
    fn continuation_inherits_options_and_rejects_an_incompatible_range() -> Result<()> {
        use serde_json::json;
        let mut initial = json!({"op":"render","out":[{"reply":"rgba8"}], "profile":"std/path",
            "at":0.5, "sample_budget":8, "set":{"samples":1,"seed":17,"resolution":[32,24]}});
        let first = Exposure::prepare(None, &json!(10), &mut initial)?.unwrap();
        assert_eq!(initial["set"]["samples"], 8);
        for change in [json!({"at":0.75}), json!({"set":{"samples":8}}), json!({"continue_from":3}),
            json!({"set":{"samples":1,"seed":2}}), json!({"set":{"samples":1,"resolution":[48,24]}})] {
            let mut request = json!({"op":"render","out":{"reply":"rgba8"},"continue_from":10,"set":{"samples":7}});
            request.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
            assert!(Exposure::prepare(Some(&first), &json!(11), &mut request).is_err());
        }
        let mut next = json!({"op":"render","out":{"reply":"rgba8"},"continue_from":10,"set":{"samples":7}});
        let last = Exposure::prepare(Some(&first), &json!(11), &mut next)?.unwrap();
        assert_eq!(last.window, vork_render::shot::SampleWindow { first:1, end:8, budget:8 });
        assert_eq!(next["at"], 0.5);
        assert_eq!(next["set"], initial["set"]);
        Ok(())
    }

    #[test]
    fn loss_child() {
        let Ok(mode) = std::env::var("VORK_TEST_SESSION_LOSS") else { return };
        let mut calls = 0;
        serve(|worker, _| {
            calls += 1;
            assert_eq!(calls, 1, "render dispatched again after loss");
            // Simulate a callback outliving the request-local renderer. The early
            // return itself has no typed marker: dispatch must consult its owner.
            if mode == "idle" {
                let loss = worker.gpu_loss().clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(500));
                    loss.record("injected idle timeout".into());
                });
                return Ok((serde_json::Value::Null, Reuse::Reused));
            }
            worker.gpu_loss().record("injected command buffer timeout".into());
            Err(anyhow::anyhow!("encoder returned before the frame check"))
        }).unwrap();
        panic!("session returned from terminal exit");
    }

    // Terse output keeps the libtest name prefix off the reply stream when CI uses one test thread.
    #[test]
    fn loss_replies_to_queued_requests_and_exits_with_stdin_open() -> Result<()> {
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--exact", "session::loss_tests::loss_child", "--nocapture", "--format=terse"])
            .env("VORK_TEST_SESSION_LOSS", "1")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let mut writer = child.stdin.take().unwrap();
        writer.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n{\"id\":2,\"op\":\"render\",\"out\":\"2.png\"}\n{\"id\":3,\"op\":\"close\"}\n{\"id\":")?;
        let output = wait_for_exit(child)?;
        let replies: Vec<serde_json::Value> = output.stdout.split(|&b| b == b'\n')
            .filter_map(|line| serde_json::from_slice(line).ok()).collect();
        assert_eq!(replies.len(), 3, "{replies:?}");
        for (index, reply) in replies.iter().enumerate() {
            assert_eq!(reply["id"], index + 1);
            assert_eq!(reply["ok"], false);
            assert_eq!(reply["kind"], "device");
            let message = reply["error"].as_str().unwrap();
            assert!(message.contains("the GPU stopped responding; this vork process cannot use it again"));
            assert!(message.contains("Mac GPU unresponsive"));
            assert_eq!(message.contains("injected command buffer timeout"), index == 0);
        }
        Ok(())
    }

    fn wait_for_exit(mut child: std::process::Child) -> Result<std::process::Output> {
        let deadline = Instant::now() + Duration::from_secs(15);
        while child.try_wait()?.is_none() {
            if Instant::now() >= deadline {
                child.kill()?;
                child.wait()?;
                anyhow::bail!("session waited for more input after loss");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output()?;
        assert_eq!(output.status.code(), Some(4));
        Ok(output)
    }

    #[test]
    fn a_late_report_ends_an_idle_worker_with_stdin_open() -> Result<()> {
        let journal = crate::supervise::Journal::new()?;
        let mut child = journal.command()?
            .args(["--exact", "session::loss_tests::loss_child", "--nocapture", "--format=terse"])
            .env("VORK_TEST_SESSION_LOSS", "idle")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let mut writer = child.stdin.take().unwrap();
        writer.write_all(b"{\"id\":1,\"op\":\"render\",\"out\":\"1.png\"}\n")?;
        let output = wait_for_exit(child)?;
        assert!(output.stdout.split(|&b| b == b'\n').any(|line|
            serde_json::from_slice::<serde_json::Value>(line).is_ok_and(|reply| reply["id"] == 1 && reply["ok"] == true)));
        assert!(journal.path().join("session-gpu-lost").is_file());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn refusal_reads_both_prefetched_and_kernel_queued_bytes() -> Result<()> {
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        let (reader, mut writer) = UnixStream::pair()?;
        writer.write_all(b"{\"id\":4}\n{\"id\":5}\n")?;
        let mut input = BufReader::with_capacity(3, std::fs::File::from(OwnedFd::from(reader)));
        assert_eq!(input.fill_buf()?.len(), 3);
        let mut ids = Vec::new();
        deliver_loss(&mut input, |reply| { ids.push(reply["id"].clone()); Ok(()) }, None, "injected loss")?;
        assert_eq!(ids, [4, 5]);
        Ok(())
    }
}
