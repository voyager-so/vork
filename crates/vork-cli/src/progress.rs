//! A single low-frequency observer for terminal and durable redirected progress.
use std::{io::Write, sync::mpsc, thread, time::{Duration, Instant}};
use vork_slang::progress;

pub struct Monitor {
    stop: mpsc::Sender<bool>,
    worker: Option<thread::JoinHandle<()>>,
}
pub(crate) fn preparation_stage(s: &progress::State, stage: Option<&str>) -> Option<String> {
    if let Some((label, age)) = &s.active_compile && age.as_secs() >= 1 {
        let mut text = format!("Preparing {label} ({}s elapsed)", age.as_secs());
        if age.as_secs() >= 5 {
            text.push_str(" — first use can take tens of seconds");
        }
        return Some(text);
    }
    stage.map(str::to_owned)
}
fn line(start: Instant) -> String {
    let (s, done, install_stage) = progress::snapshot_with_install_stage();
    format_line(start.elapsed(), &s, done, install_stage)
}
fn format_line(elapsed: Duration, s: &progress::State, done: usize, install_stage: Option<&str>) -> String {
    let mut line = format!("[{:.0}s] {}", elapsed.as_secs_f64(), s.phase);
    if s.total > 0 {
        line.push_str(&format!(" {done}/{} ({:.0}%)", s.total, 100. * done as f64 / s.total as f64));
    }
    if let Some((current, target)) = s.simulation {
        line.push_str(&format!(" — simulating t={current:.3} of {target:.3} s"));
    }
    if let Some(stage) = preparation_stage(s, install_stage) {
        line.push_str(" — ");
        line.push_str(&stage);
    }
    let rendering = s.samples_total > 0 && matches!(s.phase, progress::Phase::Render(_));
    let waiting = if s.samples_recorded == s.samples_total { "; waiting for GPU/output" } else { "" };
    // A one-pass frame (raster) resets its counter every frame, so in a frame range the counts
    // would read 0/1 throughout; the frame tally reports that progress. A single frame keeps them.
    if rendering && (s.samples_total > 1 || s.total <= 1) {
        line.push_str(&format!("; sample passes recorded {}/{}, GPU completed {}/{}{waiting}", s.samples_recorded, s.samples_total, s.samples_done.load(std::sync::atomic::Ordering::Relaxed).min(s.samples_total), s.samples_total));
    } else if rendering {
        line.push_str(waiting);
    }
    if rendering && !s.medium_majorants.is_empty() {
        let mut media = s.medium_majorants.iter().collect::<Vec<_>>();
        media.sort_by(|a, b| b.1.total_cmp(a.1));
        let listed = media.iter().take(3).map(|(name, value)| format!("{name:?} {}", progress::significant(**value)))
            .collect::<Vec<_>>().join(", ");
        let more = if media.len() > 3 { format!(" and {} more", media.len() - 3) } else { String::new() };
        line.push_str(&format!("; medium extinction majorant per world metre: {listed}{more}"));
    }
    let compiling = s.shaders_started > s.shaders_done || s.pipelines_started > s.pipelines_done;
    if (s.shaders_started > 0 || s.pipelines_started > 0) && (compiling || s.total == 0) {
        line.push_str(&format!("; shader jobs {}/{}; driver pipelines {}/{} complete (discovered so far)",
            s.shaders_done, s.shaders_started, s.pipelines_done, s.pipelines_started));
    }
    line
}
impl Monitor {
    pub fn start(phase: progress::Phase) -> Self {
        let collection = progress::enable(phase);
        let (stop, receive) = mpsc::channel();
        let start = Instant::now();
        // Print before spawning so even initialization is visibly underway.
        let _ = writeln!(std::io::stderr(), "{}", line(start));
        let worker = thread::spawn(move || {
            let _collection = collection;
            let interval = Duration::from_secs(5);
            loop {
                let finished = match receive.recv_timeout(interval) {
                    Ok(success) => Some(success),
                    Err(mpsc::RecvTimeoutError::Disconnected) => Some(false),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                };
                let mut stderr = std::io::stderr().lock();
                let suffix = if let Some(success) = finished {
                    if success { "; done" } else { "; failed" }
                } else { "" };
                let _ = writeln!(stderr, "{}{suffix}", line(start));
                let _ = stderr.flush();
                if finished.is_some() { break; }
            }
        });
        Self { stop, worker: Some(worker) }
    }
    pub fn finish(mut self) { self.join(true); }
    fn join(&mut self, success: bool) {
        if let Some(worker) = self.worker.take() {
            let _ = self.stop.send(success);
            let _ = worker.join();
        }
    }
}
impl Drop for Monitor { fn drop(&mut self) { self.join(false); } }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_shows_the_slow_pipeline_then_returns_to_the_install_stage() {
        let mut state = progress::State::default();
        let stage = Some("loading");
        state.active_compile = Some(("lighting".into(), Duration::from_millis(10)));
        assert_eq!(preparation_stage(&state, stage).as_deref(), stage);
        state.active_compile = Some(("lighting".into(), Duration::from_secs(8)));
        let slow = preparation_stage(&state, stage).unwrap();
        assert!(slow.contains("lighting") && slow.contains("8s"));
        state.active_compile = None;
        assert_eq!(preparation_stage(&state, stage).as_deref(), stage);
    }

    fn rendering(frames: usize, done: usize, recorded: usize, passes: usize) -> String {
        let state = progress::State {
            phase: progress::Phase::Render("Render"), total: frames, samples_recorded: recorded, samples_total: passes,
            ..Default::default()
        };
        format_line(Duration::from_secs(12), &state, done, None)
    }

    #[test]
    fn one_pass_frames_in_a_range_report_the_frame_tally_and_gpu_waits() {
        assert_eq!(rendering(2300, 253, 0, 1), "[12s] Render 253/2300 (11%)");
        // Recording is done and the frame waits on the GPU: a stall stays visible.
        assert_eq!(rendering(2300, 253, 1, 1), "[12s] Render 253/2300 (11%); waiting for GPU/output");
    }

    #[test]
    fn a_single_one_pass_frame_keeps_its_gpu_progress() {
        assert_eq!(rendering(1, 0, 0, 1), "[12s] Render 0/1 (0%); sample passes recorded 0/1, GPU completed 0/1");
        assert_eq!(rendering(1, 0, 1, 1),
            "[12s] Render 0/1 (0%); sample passes recorded 1/1, GPU completed 0/1; waiting for GPU/output");
    }

    #[test]
    fn multi_pass_frames_report_sample_passes() {
        assert_eq!(rendering(10, 2, 3, 64), "[12s] Render 2/10 (20%); sample passes recorded 3/64, GPU completed 0/64");
    }

    #[test]
    fn phases_without_sample_passes_show_none() {
        assert_eq!(rendering(0, 0, 0, 0), "[12s] Render");
        assert_eq!(rendering(3, 1, 0, 0), "[12s] Render 1/3 (33%)");
    }
}
