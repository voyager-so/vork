//! Native driver calls cannot be cancelled in-process. Supervise required checks
//! separately from the shader warmup time limit; cache entries publish atomically.
use anyhow::{Context, Result};
use std::{fs::File, io::{BufRead, BufReader}, path::Path, process::{Child, ExitStatus}, thread, time::{Duration, Instant}};
use crate::supervise::{self, JOURNAL, Operation};

const WARMING: &str = "warming shaders";

pub fn stage(name: &str) -> Result<()> {
    if let Some(path) = std::env::var_os(JOURNAL) {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(std::path::PathBuf::from(path).join("setup"))?;
        writeln!(file, "setup: {name}").context("report setup stage")?;
    }
    Ok(())
}

pub fn bounded(all: bool, skip_warmup: bool, verbose: bool, gpu: Option<vork_render::GpuSelection>, stages: &[u32]) -> Result<()> {
    let unbounded = all || vork_render::selected_gpu().context(vork_render::failure::FailureKind::Device)? == Some(vork_render::GpuSelection::Cpu);
    let journal = supervise::Journal::new()?;
    let mut command = journal.command()?;
    command.args(["setup", "--warmup-worker"]);
    if let Some(index) = gpu { command.args(["--gpu", &index.to_string()]); }
    if all { command.arg("--all"); }
    if verbose { command.arg("--verbose"); }
    if skip_warmup { command.arg("--skip-warmup"); }
    for mode in stages { command.args(["--path-stage", &mode.to_string()]); }
    let mut child = command.spawn().context("start setup checks")?;
    let status = wait_bounded(&mut child, &journal.path().join("setup"), Duration::from_secs(600), unbounded)?;
    let result = status.map(|status| supervise::check(status, journal.path(), Operation::Setup)).transpose()?;
    if result.is_none() {
        output!("Shader warmup stopped at the 600 s limit; completed cache entries are retained. Rendering will compile remaining pipelines on demand. Run `vork setup` again to continue.");
    }
    if let Some(status) = result.filter(|status| !status.success()) {
        // Preserve the worker’s diagnostic and typed CLI failure code.
        drop(journal);
        std::process::exit(supervise::exit_code(status));
    }
    Ok(())
}

fn wait_bounded(child: &mut Child, path: &Path, budget: Duration, all: bool) -> Result<Option<ExitStatus>> {
    let mut start = Instant::now();
    let mut stage = "starting setup checks".to_owned();
    loop {
        if let Some(status) = child.try_wait()? { return Ok(Some(status)); }
        // The journal is small until warmup starts. Stop reading after that phase begins.
        if stage != WARMING && let Ok(file) = File::open(path) {
            let mut next = None;
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Some(phase) = line.strip_prefix("setup: ") {
                    next = Some(phase.to_owned());
                    if phase == WARMING { break; }
                }
            }
            if let Some(next) = next.filter(|next| *next != stage) {
                stage = next;
                start = Instant::now();
            }
        }
        if !(all && stage == WARMING) && start.elapsed() >= budget {
            if let Some(status) = stop_at_deadline(child).context("stop setup at its time limit")? {
                return Ok(Some(status));
            }
            if stage != WARMING { anyhow::bail!("setup timed out while {stage} ({} s limit)", budget.as_secs_f64()); }
            return Ok(None);
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(unix)]
fn stop_at_deadline(child: &mut Child) -> std::io::Result<Option<ExitStatus>> {
    use std::os::unix::process::ExitStatusExt;

    child.kill()?;
    let status = child.wait()?;
    // The worker may have exited between try_wait and kill.
    Ok((status.signal() != Some(9)).then_some(status))
}

// CLI exits are u8. Reserve an out-of-band code for supervisor termination.
#[cfg(any(windows, test))]
const WINDOWS_TIMEOUT_EXIT: u32 = 0x2000_0001;

#[cfg(any(windows, test))]
fn windows_deadline_status(code: u32) -> bool {
    code == WINDOWS_TIMEOUT_EXIT
}

#[cfg(any(windows, test))]
pub(crate) fn windows_abnormal_status(code: u32) -> bool {
    !windows_deadline_status(code) && code > u32::from(u8::MAX)
}

#[cfg(windows)]
fn stop_at_deadline(child: &mut Child) -> std::io::Result<Option<ExitStatus>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::Threading::TerminateProcess;

    // SAFETY: Child owns the process handle throughout the call.
    if unsafe { TerminateProcess(child.as_raw_handle(), WINDOWS_TIMEOUT_EXIT) } == 0 {
        let error = std::io::Error::last_os_error();
        return child.try_wait()?.map(Some).ok_or(error);
    }
    let status = child.wait()?;
    Ok((!status.code().is_some_and(|code| windows_deadline_status(code as u32))).then_some(status))
}

#[cfg(test)]
#[test]
fn only_supervisor_termination_is_a_windows_deferral() {
    assert!(windows_deadline_status(WINDOWS_TIMEOUT_EXIT));
    for code in [0, 4, 5, 7, 255, WINDOWS_TIMEOUT_EXIT] {
        assert!(!windows_abnormal_status(code));
    }
    for code in [256, 0x8000_0003, 0xc000_0005] {
        assert!(windows_abnormal_status(code));
    }
    for code in [0, 4, 5, 7, 0x8000_0003, 0xc000_0005] {
        assert!(!windows_deadline_status(code));
    }
}

#[cfg(all(test,unix))]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn required_checks_fail_but_shader_timeout_is_optional() -> Result<()> {
        let path = std::env::temp_dir().join(format!("vork-setup-test-{}",std::process::id()));
        for stage in ["checking FFmpeg", "opening GPU", "checking tools", WARMING] {
            std::fs::write(&path,format!("setup: {stage}\n"))?;
            let mut slow = Command::new("sh").args(["-c","exec sleep 30"]).spawn()?;
            let result = wait_bounded(&mut slow,&path,Duration::from_millis(5),false);
            if stage == WARMING { assert!(result?.is_none()); }
            else { assert!(result.unwrap_err().to_string().contains(stage)); }
            assert!(slow.try_wait()?.is_some());
        }
        let mut failed = Command::new("sh").args(["-c","exit 7"]).spawn()?;
        assert_eq!(wait_bounded(&mut failed,&path,Duration::from_secs(5),false)?.unwrap().code(),Some(7));
        std::fs::remove_file(path)?;
        Ok(())
    }
}
