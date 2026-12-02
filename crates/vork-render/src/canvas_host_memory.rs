//! Host memory admission for canvas frame workers.

const MIB: u64 = 1024 * 1024;

use vork_slang::host_memory::{Monitor, Sample};

pub(crate) fn reserve(sample: Sample) -> u64 {
    // Leave room for in-flight frame growth and native allocations.
    (sample.available / 8).max(512 * MIB).saturating_add(32 * MIB)
}

/// Capacity promised to constructors which can run concurrently. Make the whole
/// batch's claim before starting any of its constructors; RSS need not have moved.
#[derive(Default)]
pub(crate) struct Reservations {
    held: u64,
}

impl Reservations {
    pub(crate) fn claim(&mut self, available: u64, floor: u64, bytes: u64) -> bool {
        let Some(total) = self.held.checked_add(bytes) else { return false };
        if total > available.saturating_sub(floor) { return false; }
        self.held = total;
        true
    }
}

// Some transitions replace a complete retained history. Its replacement can
// contain a different set of drawing nodes, batches and tessellations. The
// current history's reservation cannot authorize that second working set.
std::thread_local! {
    static SERIAL_GROWTH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static WORKERS_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn with_workers<T>(work: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { WORKERS_ACTIVE.set(self.0); }
    }
    let _restore = Restore(WORKERS_ACTIVE.replace(true));
    work()
}

/// A producer checkpoint, distinct from a failed native allocation. Once
/// optional draw histories have been released the same output frame can proceed.
#[derive(Debug)]
pub(crate) struct SerialGrowth;

impl std::fmt::Display for SerialGrowth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("canvas plan needs the serial working set")
    }
}

impl std::error::Error for SerialGrowth {}

pub(crate) fn require_serial_growth() -> Result<(), SerialGrowth> {
    if WORKERS_ACTIVE.get() { return Err(SerialGrowth); }
    SERIAL_GROWTH.set(true);
    Ok(())
}

/// Whether the serial producer reached a growth checkpoint since the last observation.
pub(crate) fn take_serial_growth() -> bool {
    SERIAL_GROWTH.replace(false)
}

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The native high-water mark catches transients between samples, but only a
/// new record belongs to this export. Below the old record, retain the largest
/// live RSS seen since the start of this job, including its initial residency.
struct JobPeak {
    initial_high_water: u64,
    output_growth: u64,
    observed: AtomicU64,
}

impl JobPeak {
    fn new(initial: Sample) -> Self {
        Self { initial_high_water: initial.peak, output_growth: 0, observed: AtomicU64::new(initial.rss) }
    }

    fn observe(&self, sample: Sample) -> u64 {
        let rss = if sample.peak > self.initial_high_water { sample.peak.max(sample.rss) } else { sample.rss };
        let replica = rss.saturating_sub(self.output_growth);
        self.observed.fetch_max(replica, Ordering::Relaxed).max(replica)
    }

    // The ordered encoders open synchronously, before any worker starts, and
    // stay on the export thread. Keep the pre-open peak and charge subsequent
    // drawing growth above the post-open baseline. Actual headroom still sees
    // the complete process, including the encoders.
    fn output_opened(&mut self, before: Sample, after: Sample) {
        self.output_growth = after.rss.saturating_sub(before.rss);
        self.initial_high_water = self.initial_high_water.max(after.peak);
    }
}

pub(crate) struct Guard {
    monitor: Monitor,
    job_peak: JobPeak,
    diagnostics: bool,
    pressure: Mutex<Pressure>,
}

#[derive(Default)]
struct Pressure {
    watch: Option<(Sample, u64)>,
    checked: Option<Instant>,
    stopped: bool,
    reservations: Reservations,
}

impl Guard {
    pub(crate) fn new(diagnostics: bool) -> Option<Self> {
        let monitor = Monitor::new()?;
        let job_peak = JobPeak::new(monitor.sample()?);
        Some(Self {
            monitor,
            job_peak,
            diagnostics,
            pressure: Mutex::default(),
        })
    }

    pub(crate) fn sample(&self, baseline: Option<Sample>) -> Option<Sample> {
        let mut sample = self.monitor.sample()?;
        self.job_peak.observe(sample);
        if let Some(baseline) = baseline.filter(|_| cfg!(target_os = "macos")) {
            // XNU can return cached VM statistics. Debit new RSS immediately.
            sample.available = sample.available.min(
                baseline
                    .available
                    .saturating_sub(sample.rss.saturating_sub(baseline.rss)),
            );
        }
        Some(sample)
    }

    pub(crate) fn output_opened(&mut self, before: Sample) {
        if let Some(after) = self.monitor.sample() {
            self.job_peak.output_opened(before, after);
        }
    }

    pub(crate) fn replica_residency(&self) -> u64 {
        self.job_peak.observed.load(Ordering::Relaxed)
    }

    pub(crate) fn claim_workers(&self, sample: Sample, floor: u64, worker_bytes: u64, slots: u64) -> bool {
        // Slot resources will take their own byte leases at their actual backend
        // constructors. Require room for both so the selected pool fits its ring.
        self.pressure.lock().unwrap().reservations.claim(sample.available.saturating_sub(slots), floor, worker_bytes)
    }

    pub(crate) fn release_workers(&self, bytes: u64) {
        self.pressure.lock().unwrap().reservations.held -= bytes;
    }

    /// Host credit for the same byte leases that protect GPU buffers, textures
    /// and queue upload staging. Native placement can use host memory even when
    /// a discrete device also reports space on a local heap.
    pub(crate) fn allocation_room(&self) -> Option<u64> {
        let state = self.pressure.lock().unwrap();
        if state.stopped { return None; }
        let sample = self.sample(state.watch.map(|(baseline, _)| baseline))?;
        let floor = state.watch.map_or_else(|| reserve(sample), |(_, floor)| floor);
        Some(sample.available.saturating_sub(floor).saturating_sub(state.reservations.held))
    }

    pub(crate) fn watch(&self, baseline: Sample, floor: u64) {
        let mut state = self.pressure.lock().unwrap();
        state.watch = Some((baseline, floor));
        state.checked = None;
    }

    pub(crate) fn check(&self, frame: usize) -> Result<(), wgpu::optional_allocations::Refused> {
        let mut state = self.pressure.lock().unwrap();
        if state.stopped {
            return Err(wgpu::optional_allocations::Refused);
        }
        if let Some((baseline, floor)) = state.watch {
            let now = Instant::now();
            if state
                .checked
                .is_none_or(|last| now.duration_since(last) >= Duration::from_millis(50))
            {
                state.checked = Some(now);
                let sample = self.sample(Some(baseline));
                if sample.is_none_or(|sample| sample.available < floor) {
                    state.stopped = true;
                    if self.diagnostics {
                        eprintln!(
                            "canvas concurrency: host pressure at frame {frame}; sample={sample:?}, reserve={floor}"
                        );
                    }
                    return Err(wgpu::optional_allocations::Refused);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_claim_tracks_only_this_exports_peak() {
        let sample = |rss, peak| Sample { rss, peak, available: 4096, source: "test" };
        let job = JobPeak::new(sample(500, 900));
        assert_eq!(job.observe(sample(450, 900)), 500);
        assert_eq!(job.observe(sample(640, 900)), 640);
        assert_eq!(job.observe(sample(520, 900)), 640);
        // The OS saw a new peak between two samples.
        assert_eq!(job.observe(sample(600, 950)), 950);
        let next_job = JobPeak::new(sample(520, 950));
        assert_eq!(next_job.observe(sample(550, 950)), 550);
    }

    #[test]
    fn a_single_encoder_does_not_multiply_with_the_draw_lanes() {
        let sample = |rss, peak| Sample { rss, peak, available: 4096, source: "test" };
        let mut job = JobPeak::new(sample(500, 900));
        assert_eq!(job.observe(sample(650, 900)), 650);
        let before = sample(600, 900);
        job.observe(before);
        job.output_opened(before, sample(800, 1000));
        assert_eq!(job.observe(sample(820, 1000)), 650);
        assert_eq!(job.observe(sample(910, 1000)), 710);
        // Retain a transient drawing peak recorded between samples.
        assert_eq!(job.observe(sample(940, 1100)), 900);
    }

    #[test]
    fn concurrent_constructors_cannot_spend_the_same_headroom() {
        let mut reserved = Reservations::default();
        assert!(reserved.claim(1000, 200, 300));
        assert!(!reserved.claim(1000, 200, 600));
        assert!(reserved.claim(1000, 200, 500));
        assert!(!reserved.claim(1000, 200, 1));
        assert!(!reserved.claim(u64::MAX, 0, u64::MAX));
    }

}
