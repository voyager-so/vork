//! The CLI parent owns the journal and classifies native worker exits.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod lifetime;
use anyhow::{Context, Result};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio},
};
use vork_render::failure::PipelineFailure;

pub const JOURNAL: &str = "VORK_COMPILE_JOURNAL";

pub struct Journal {
    dir: tempfile::TempDir,
    #[cfg(windows)]
    _job: std::os::windows::io::OwnedHandle,
}

impl Journal {
    pub fn new() -> Result<Self> {
        let dir = tempfile::Builder::new().prefix("vork-compile-").tempdir()?;
        Ok(Self {
            #[cfg(windows)]
            _job: lifetime::create(dir.path())?,
            dir,
        })
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn command(&self) -> Result<Command> {
        let mut command = Command::new(std::env::current_exe()?);
        command.env(JOURNAL, self.path());
        #[cfg(target_os = "macos")]
        command.env("VORK_SUPERVISOR_PID", std::process::id().to_string());
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            let parent = std::process::id() as libc::pid_t;
            // The worker must release the device if the client kills
            // its supervisor, including between fork and prctl.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::getppid() != parent {
                        libc::_exit(1);
                    }
                    Ok(())
                });
            }
        }
        Ok(command)
    }
}

pub fn events(diagnostics: bool) -> Result<vork_slang::progress::Events> {
    let Some(path) = std::env::var_os(JOURNAL) else {
        return Ok(vork_slang::progress::events(diagnostics));
    };
    Ok(vork_slang::progress::journal(path.into(), diagnostics))
}

fn abnormal_exit(status: ExitStatus) -> bool {
    #[cfg(windows)]
    {
        // Native exceptions return an NTSTATUS rather than a CLI exit code.
        status
            .code()
            .is_some_and(|code| crate::setup::windows_abnormal_status(code as u32))
    }
    #[cfg(not(windows))]
    {
        status.code().is_none()
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Operation {
    Setup,
    Render,
    Session,
}

impl Operation {
    fn description(self) -> &'static str {
        match self {
            Self::Setup => "Shader warmup",
            Self::Render => "Render worker",
            Self::Session => "Session worker",
        }
    }
}

/// Return the native compile error while leaving ordinary CLI status codes alone.
pub fn check(status: ExitStatus, path: &Path, operation: Operation) -> Result<ExitStatus> {
    if !abnormal_exit(status) {
        return Ok(status);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if matches!(
            status.signal(),
            Some(libc::SIGINT | libc::SIGTERM | libc::SIGHUP)
        ) {
            return Ok(status);
        }
    }
    let mut active = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with("active-")
            && let Ok(bytes) = std::fs::read(entry.path())
            && let Ok(event) = serde_json::from_slice::<CreationEvent>(&bytes)
        {
            active.push(event);
        }
    }
    if active.iter().any(|event| event.kind == "pipeline") {
        active.retain(|event| event.kind == "pipeline");
    }
    let mut in_flight: Vec<_> = active
        .iter()
        .map(|event| format!("{} {:?}", event.kind, event.label))
        .collect();
    in_flight.sort();
    let adapter = std::fs::read_to_string(path.join("adapter"))
        .unwrap_or_else(|_| "unknown adapter (driver unavailable)".into());
    if in_flight.is_empty() && operation == Operation::Render {
        return Ok(status);
    }
    let stage = if in_flight.is_empty() {
        String::new()
    } else {
        format!(
            " In flight when the worker stopped: {}.",
            in_flight.join(", ")
        )
    };
    let operation = operation.description();
    let message = format!(
        "{operation} failed on {adapter} ({status}).{stage} Completed cache entries are retained."
    );
    // Exit status identifies no deterministic recipe failure. A later render may retry.
    Err(PipelineFailure::error(message))
}

#[derive(serde::Deserialize)]
struct CreationEvent {
    kind: String,
    label: String,
}

/// Exit 4 is shared by several errors. Only the explicit terminal marker
/// can prevent the session supervisor from replacing a disappeared worker.
const TERMINAL: &str = "session-gpu-lost";

pub fn record_terminal(reason: &str) {
    if let Some(journal) = std::env::var_os(JOURNAL) {
        let path = std::path::PathBuf::from(journal);
        let pending = path.join("session-gpu-lost.pending");
        if let Err(error) = std::fs::write(&pending, reason)
            .and_then(|_| std::fs::rename(pending, path.join(TERMINAL)))
        {
            eprintln!("could not record terminal GPU loss: {error}");
        }
    }
}

pub fn worker() -> bool {
    std::env::var_os(JOURNAL).is_some()
}

pub fn render() -> Result<()> {
    let journal = Journal::new()?;
    let mut command = journal.command()?;
    command.args(std::env::args_os().skip(1));
    #[cfg(windows)]
    crate::interrupt::install()?;
    let status = command.status().context("run render worker")?;
    let status = check(status, journal.path(), Operation::Render)?;
    if !status.success() {
        drop(journal);
        std::process::exit(exit_code(status));
    }
    Ok(())
}

pub fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status
            .code()
            .unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
    }
    #[cfg(not(unix))]
    status.code().unwrap_or(4)
}

pub struct SessionWorker {
    journal: Journal,
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    reply: String,
}

impl SessionWorker {
    pub fn spawn() -> Result<Self> {
        let journal = Journal::new()?;
        let mut command = journal.command()?;
        command.args(std::env::args_os().skip(1));
        command.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = command.spawn().context("start session worker")?;
        let input = child.stdin.take();
        let output = BufReader::new(child.stdout.take().unwrap());
        Ok(Self {
            journal,
            child,
            input,
            output,
            reply: String::new(),
        })
    }

    pub fn exchange(&mut self, request: &str) -> Result<serde_json::Value> {
        let sent = self.input.as_mut().unwrap().write_all(request.as_bytes());
        if let Err(error) = sent
            && error.kind() != std::io::ErrorKind::BrokenPipe
        {
            return Err(error).context("send session request to worker");
        }
        self.reply.clear();
        if self
            .output
            .read_line(&mut self.reply)
            .context("read worker reply")?
            != 0
        {
            return vork_scene::diagnostics::read_value(self.reply.as_bytes())
                .context("decode worker reply");
        }
        let status = self.child.wait().context("reap session worker")?;
        check(status, self.journal.path(), Operation::Session)?;
        Err(anyhow::anyhow!(
            "Session worker exited before replying ({status})"
        ))
    }

    pub fn terminal_reason(&self) -> Option<String> {
        std::fs::read_to_string(self.journal.path().join(TERMINAL)).ok()
    }

    pub fn reap_terminal(mut self) -> Result<()> {
        drop(self.input.take());
        self.child.wait().context("reap session worker after GPU loss")?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.input.take());
        let status = self.child.wait().context("reap session worker")?;
        let status = check(status, self.journal.path(), Operation::Session)?;
        if self.terminal_reason().is_some() {
            return Err(vork_render::failure::GpuLost.into());
        }
        anyhow::ensure!(status.success(), "Session worker exited with {status}");
        Ok(())
    }
}

impl Drop for SessionWorker {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn failed_warmup_is_a_device_error_with_driver_and_active_pipeline() -> Result<()> {
        let journal = Journal::new()?;
        let path = journal.path();
        std::fs::write(
            path.join("adapter"),
            "Test adapter (Vulkan, vendor 0x1002, driver Test driver, version 25.2.8)",
        )?;
        std::fs::write(
            path.join("active-1"),
            r#"{"kind":"pipeline","label":"path raygen"}"#,
        )?;
        for (stop, expected_code) in [
            ("kill -SEGV $$", None),
            ("exit 5", Some(5)),
            ("exit 7", Some(7)),
        ] {
            let mut worker = Command::new("sh");
            worker.args(["-c", &format!("ulimit -c 0; {stop}")]);
            let result = check(worker.status()?, path, Operation::Setup);
            if let Some(code) = expected_code {
                assert_eq!(result?.code(), Some(code));
                continue;
            }
            let error = result.unwrap_err();
            assert_eq!(vork_render::failure::exit_code(&error), 4);
            let message = format!("{error:#}");
            for detail in [
                "Test adapter",
                "0x1002",
                "Test driver",
                "25.2.8",
                "path raygen",
            ] {
                assert!(message.contains(detail), "{message}");
            }
            assert!(!message.contains("finished stage"), "{message}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn killing_supervisor_releases_worker() -> Result<()> {
        const NAME: &str = "supervise::lifecycle_tests::killing_supervisor_releases_worker";
        const ROLE: &str = "VORK_TEST_SUPERVISOR_ROLE";
        match std::env::var(ROLE).as_deref() {
            Ok("parent") => {
                let journal = Journal::new()?;
                journal
                    .command()?
                    .args(["--exact", NAME, "--nocapture"])
                    .env(ROLE, "worker")
                    .status()?;
                return Ok(());
            }
            Ok("worker") => {
                #[cfg(any(windows, target_os = "macos"))]
                lifetime::bind()?;
                println!("worker ready");
                // The supervisor and worker both hold stdout. Only worker death can
                // deliver EOF to the test once the supervisor has been reaped.
                std::thread::sleep(Duration::from_secs(20));
                return Ok(());
            }
            _ => {}
        }
        let temp = tempfile::tempdir()?;
        let mut parent = Command::new(std::env::current_exe()?)
            .args(["--exact", NAME, "--nocapture"])
            .env(ROLE, "parent")
            .env("TMPDIR", temp.path())
            .env("TMP", temp.path())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut output = BufReader::new(parent.stdout.take().unwrap());
        let mut line = String::new();
        while !line.contains("worker ready") {
            line.clear();
            anyhow::ensure!(
                output.read_line(&mut line)? > 0,
                "worker exited before startup"
            );
        }
        parent.kill()?;
        parent.wait()?;
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = std::io::copy(&mut output, &mut std::io::sink());
            let _ = send.send(result);
        });
        receive.recv_timeout(Duration::from_secs(5))??;
        Ok(())
    }

}
