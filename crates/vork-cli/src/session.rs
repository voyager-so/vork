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
        // Exactly what `--set KEY=VALUE` accepts: a string value is read as the
        // CLI reads it (resolution also as WxH or W,H), so the messages hold.
        let mut settings = serde_json::Map::new();
        let provisional = self.provisional;
        for (key, value) in self.set {
            anyhow::ensure!(vork_scene::CallOverrides::KEYS.contains(&key.as_str()),
                "{}", usage(anyhow::anyhow!("unknown render-call field {key}; fields: {}", vork_scene::CallOverrides::KEYS.join(", "))));
            let value = match value {
                serde_json::Value::String(text) => vork_scene::CallOverrides::parse(&format!("{key}={text}")).map_err(usage)?.1,
                value => value,
            };
            settings.insert(key, value);
        }
        if provisional {
            settings.insert("samples".into(), 1.into());
            settings.insert("denoise".into(), false.into());
        }
        let out = self.out.into_iter().map(|value| match value.as_str() {
            Some(path) => path.parse().map_err(anyhow::Error::msg),
            None => serde_json::from_value(value).map_err(|e| anyhow::anyhow!("output descriptor: {e}")),
        }).collect::<Result<Vec<_>>>().map_err(usage)?;
        Ok(Shot {
            outputs: super::render_channels(self.channels, &out)?,
            out,
            profile: Some(vork_scene::Profile::load(self.profile.as_deref().unwrap_or(vork_scene::DEFAULT_PROFILE)).map_err(usage)?),
            settings,
            at: self.at,
            frame_start: self.frame_start,
            frame_end: self.frame_end,
            exr_codec: match self.exr_codec { Some(codec) => codec.parse().map_err(|e: String| usage(anyhow::anyhow!(e)))?, None => Default::default() },
            png_depth: match self.png_depth { Some(depth) => depth.parse().map_err(|e: String| usage(anyhow::anyhow!(e)))?, None => Default::default() },
            no_write: self.no_write,
            gpu_only: self.gpu_only,
            diagnostics: self.diagnostics,
            provisional,
            ..Default::default()
        })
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
    Ok(serde_json::json!({"revision": opened.revision, REUSE_KEY: opened.reuse.name(), "changed": opened.changed}))
}

/// The parent speaks the public protocol. One worker owns the hot device and
/// installation across requests. Only an explicit open can publish a revision after worker loss.
fn supervised() -> Result<()> {
    let mut stdin = session_input()?;
    let mut stdout = std::io::stdout().lock();
    let mut worker: Option<crate::supervise::SessionWorker> = None;
    let mut revision = 0;
    let mut installs = 0;
    let mut revision_offset = 0;
    let mut installs_offset = 0;
    let mut line = String::new();
    loop {
        if let Some(active) = &worker
            && let Some(reason) = idle_loss(&stdin, || active.terminal_reason())?
        {
            finish_terminal(&mut stdin, &mut stdout, worker.take(), None, &reason);
        }
        let read = match stdin.read_line(&mut line) {
            #[cfg(unix)]
            Err(error) if error.raw_os_error() == Some(libc::EBADF) => Ok(0),
            other => other,
        };
        if read.context("read session request")? == 0 { break; }
        if line.trim().is_empty() {
            line.clear();
            continue;
        }
        if !line.ends_with('\n') { line.push('\n'); }
        if worker.is_none() {
            let next = crate::supervise::SessionWorker::spawn()?;
            revision_offset = revision;
            installs_offset = installs;
            worker = Some(next);
        }
        let response = worker.as_mut().unwrap().exchange(&line);
        let mut reply = match response {
            Ok(reply) => reply,
            Err(error) => {
                let request = vork_scene::diagnostics::read_value(line.as_bytes()).unwrap_or_default();
                if let Some(active) = &worker && let Some(reason) = active.terminal_reason() {
                    let reply = terminal_refusal(&request["id"], &reason);
                    finish_terminal(&mut stdin, &mut stdout, worker.take(), Some(reply), &reason);
                }
                worker = None;
                let mut reply = failure(&request["id"], &error);
                reply["error"] = format!("{}. Open the scene again to start a new revision.", reply["error"].as_str().unwrap()).into();
                reply
            }
        };
        if let Some(reason) = reply["terminal_error"].as_str().map(str::to_owned) {
            finish_terminal(&mut stdin, &mut stdout, worker.take(), Some(reply), &reason);
        }
        if reply["ok"] == true {
            if let Some(local) = reply["revision"].as_u64() {
                revision = local + revision_offset;
                reply["revision"] = revision.into();
            }
            if let Some(local) = reply["installs"].as_u64() {
                installs = local + installs_offset;
                reply["installs"] = installs.into();
            }
        }
        write_reply(&mut stdout, &reply)?;
        let closed = reply["ok"] == true && reply.get("revision").is_none();
        if closed { break; }
        line.clear();
    }
    if let Some(worker) = worker { worker.finish()?; }
    Ok(())
}

fn finish_terminal(stdin: &mut BufReader<std::fs::File>, stdout: &mut impl Write,
    worker: Option<crate::supervise::SessionWorker>, failed: Option<serde_json::Value>, reason: &str) -> ! {
    if let Err(error) = deliver_loss(stdin, |value| write_reply(stdout, &value), failed, reason) {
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

fn deliver_loss(stdin: &mut BufReader<std::fs::File>, mut reply: impl FnMut(serde_json::Value) -> Result<()>,
    failed: Option<serde_json::Value>, reason: &str) -> Result<()> {
    if let Some(failed) = failed { reply(failed)?; }
    #[derive(Deserialize)]
    struct Envelope { #[serde(default)] id: serde_json::Value }
    let available = queued_bytes(stdin.get_mut()) + stdin.buffer().len() as u64;
    let mut queued = stdin.take(available);
    let mut line = Vec::new();
    while queued.read_until(b'\n', &mut line)? != 0 {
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
pub fn run(gpu: Option<vork_render::GpuSelection>) -> Result<()> {
    if !crate::supervise::worker() { return supervised(); }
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
    let mut reply = |value| write_reply(&mut stdout, &value);
    let mut worker = Worker::new();
    let loss = worker.gpu_loss().clone();
    loop {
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
        let request: Request = match serde_json::from_value(value) {
            Ok(request) => request,
            Err(error) => { reply(failure(&id, &usage(anyhow::anyhow!("{error}; requests are open {{scene | document, base}}, render {{out, at, profile, set, channels, provisional}}, ask {{questions}} and close"))))?; continue; }
        };
        let closing = matches!(&request, Request::Close);
        let result = match request {
            Request::Ask { questions } => worker.ask(&questions).map_err(crate::ask::single_line).map(|answers|serde_json::json!({
                "id":id,"ok":true,"revision":worker.revision(),"answers":answers,
            })),
            Request::Open { scene, document, base } => open(&mut worker, scene, document, base).map(|mut opened| {
                opened["id"] = id.clone();
                opened["ok"] = true.into();
                opened
            }),
            Request::Render(request) => { let provisional = request.provisional; request.shot().and_then(|shot| render(&mut worker, shot)).map(|(report, reuse)| {
                serde_json::json!({
                    "id": id, "ok": true, "revision": worker.revision(), REUSE_KEY: reuse.name(), "installs": worker.installs(),
                    "provisional": provisional,
                    "device_reused": report["device_reused"], "install_reused": report["install_reused"],
                    "result": {"warnings": report["warnings"], "exposure": report["exposure"], "sidecars": report["sidecars"], "frames": report["frames"]},
                    "timing": {"wall_ms": report["wall_ms"], "device_ms": report["device_ms"], "install_ms": report["install_ms"],
                        "ready_ms": report["ready_ms"], "first_frame_ms": report["first_frame_ms"], "loop_wall_ms": report["loop_wall_ms"]},
                    "report": if report["render_settings"].is_null() { serde_json::Value::Null } else { serde_json::json!({"render_settings": report["render_settings"]}) },
                })
            }) }
            Request::Close => {
                worker.close();
                Ok(serde_json::json!({"id": id, "ok": true}))
            }
        };
        match vork_render::failure::after_gpu(&loss, result) {
            Ok(value) => reply(value)?,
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
    if loss.is_lost() { exit_lost(&mut stdin, &mut reply, None); }
    std::io::stderr().flush()?;
    worker.finish_pipeline_save();
    worker.close();
    if loss.is_lost() { exit_lost(&mut stdin, &mut reply, None); }
    drop(stdout);
    vork_render::shot::exit_process(0)
}

#[cfg(test)]
mod loss_tests {
    use super::*;
    use std::{process::{Command, Stdio}, time::{Duration, Instant}};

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

    #[test]
    fn loss_replies_to_queued_requests_and_exits_with_stdin_open() -> Result<()> {
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--exact", "session::loss_tests::loss_child", "--nocapture"])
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
            assert!(message.contains("the GPU was lost; restart the session"));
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
            .args(["--exact", "session::loss_tests::loss_child", "--nocapture"])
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
