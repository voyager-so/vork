//! One process-wide admission budget for Slang children and native driver calls.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Condvar, Mutex, OnceLock},
    time::Duration,
};

use crate::{
    filesystem::Observations,
    host_memory::{Monitor, child_rss},
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
fn reserve(available: u64) -> u64 {
    (available / 8).clamp(256 * MIB, 2 * GIB)
}
const RETAIN_AT_MOST: u64 = 512 * MIB;
const POLL: Duration = Duration::from_millis(50);

struct Admission {
    monitor: Option<Monitor>,
    state: Mutex<State>,
    changed: Condvar,
    watchdog: OnceLock<()>,
}

#[derive(Default)]
struct State {
    next: u64,
    running: BTreeMap<u64, Request>,
    idle: BTreeSet<u32>,
    waiting_alone: usize,
}

struct Request {
    bytes: u64,
    alone: bool,
    floor: u64,
    pid: Option<u32>,
    stopped: Option<Pressure>,
}

impl State {
    fn fits(&self, bytes: u64, alone: bool, available: Option<u64>) -> bool {
        if alone {
            return self.running.is_empty();
        }
        if self.waiting_alone != 0
            || self
                .running
                .values()
                .any(|r| r.alone || r.stopped.is_some())
        {
            return false;
        }
        let reserved = self.running.values().map(|r| r.bytes).sum::<u64>();
        // Forecasts cannot veto a solitary request, including on small machines.
        // The watchdog observes what a Slang request actually needs to finish.
        self.running.is_empty()
            || available.is_none_or(|room| {
                reserved.saturating_add(bytes) <= room.saturating_sub(reserve(room))
            })
    }

    fn retire_idle(&mut self) -> bool {
        let mut retired = false;
        for pid in std::mem::take(&mut self.idle) {
            retired |= stop(pid);
        }
        retired
    }

    /// Whether host headroom has fallen below the floor of any running request.
    fn starved(&self, available: u64) -> bool {
        self.running.values().any(|r| available < r.floor)
    }

    fn can_stop_active(&self) -> bool {
        // On macOS the free-page estimate can stay low while the OS reclaims
        // memory. Keep one request running so the queue can make progress.
        (!cfg!(target_os = "macos") || self.running.len() > 1)
            && !self.running.values().any(|r| r.stopped.is_some())
    }
}

fn admission() -> &'static Admission {
    static ADMISSION: OnceLock<Admission> = OnceLock::new();
    ADMISSION.get_or_init(|| Admission {
        monitor: Monitor::new(),
        state: Mutex::default(),
        changed: Condvar::new(),
        watchdog: OnceLock::new(),
    })
}

pub struct Permit {
    id: u64,
    admission: &'static Admission,
    driver: bool,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if self.driver {
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            if self
                .admission
                .monitor
                .as_ref()
                .and_then(Monitor::sample)
                .is_some_and(|sample| sample.available < 4 * GIB)
            {
                // A driver can return gigabytes to its allocator while leaving
                // those pages resident. Reclaim free arenas before waking Slang.
                // SAFETY: glibc synchronizes the arena summary and trim.
                unsafe {
                    if libc::mallinfo2().fordblks >= GIB as usize {
                        libc::malloc_trim(0);
                    }
                }
            }
        }
        self.admission
            .state
            .lock()
            .unwrap()
            .running
            .remove(&self.id);
        self.admission.changed.notify_all();
    }
}

fn admit(bytes: u64, alone: bool) -> Permit {
    let admission = admission();
    let mut state = admission.state.lock().unwrap();
    if alone {
        state.waiting_alone += 1;
    }
    let available = loop {
        let available = admission
            .monitor
            .as_ref()
            .and_then(Monitor::sample)
            .map(|s| s.available);
        if state.fits(bytes, alone, available) {
            break available;
        }
        state = admission.changed.wait_timeout(state, POLL).unwrap().0;
    };
    if alone {
        state.waiting_alone -= 1;
    }
    let id = state.next;
    state.next += 1;
    state.running.insert(
        id,
        Request {
            bytes,
            alone,
            floor: reserve(available.unwrap_or(0)),
            pid: None,
            stopped: None,
        },
    );
    admission.changed.notify_all();
    Permit {
        id,
        admission,
        driver: false,
    }
}

fn slang_working_set(command: &std::process::Command) -> u64 {
    let mut args = command.get_args();
    let mut entry = None;
    let mut frontend = false;
    let mut refraction = false;
    while let Some(arg) = args.next() {
        if arg == "-entry" {
            entry = args.next().and_then(|arg| arg.to_str());
        }
        frontend |= arg == "-no-codegen";
        refraction |= arg == "-DVORK_RAY_REFRACTION";
    }
    if frontend {
        return 512 * MIB;
    }
    match entry {
        // Racing Car's refractive evaluator reached 15 GiB of anonymous RSS
        // in Slang codegen. Preserve margin even when the source is compact.
        Some("decoupled_programs") if refraction => 18 * GIB,
        Some("gi_programs" | "reflections_programs") => 6 * GIB,
        _ => 512 * MIB,
    }
}

pub(crate) fn slang(
    command: &std::process::Command,
    _observations: Option<&Observations>,
    alone: bool,
) -> Permit {
    admit(slang_working_set(command), alone)
}

/// The pinned optimizer peaked at about 1 GiB on a Barbershop callable.
/// Both optimizer uses share the admission gate with Slang and the driver.
pub(crate) fn spirv_optimizer() -> Permit {
    admit(2 * GIB, false)
}

fn driver_working_set(entry: Option<&str>) -> u64 {
    match entry {
        // Water Draft peaked at 13.19 GiB process RSS after refraction
        // outlining. Reserve enough to keep two evaluators apart on a 32 GiB
        // host regardless of their encoded input sizes.
        Some("decoupled_programs") => 16 * GIB,
        Some("gi_programs" | "reflections_programs") => 6 * GIB,
        // Native path creates are passed without an entry name. The cold
        // fog install reached 3.1 GB in the renderer while building stages;
        // leave room for heavier material libraries and whole-stage links.
        None => 6 * GIB,
        // Classroom's control shaders were part of a 4.4 GiB process-tree
        // peak. Use that envelope for the material-evaluating control passes.
        Some("controls_fs" | "transparent_controls_fs") => 4 * GIB,
        _ => 512 * MIB,
    }
}

/// Reserve for the compiler stage before calling the driver.
pub fn driver(_code_bytes: usize, entry: Option<&str>) -> Permit {
    let mut permit = admit(driver_working_set(entry), false);
    permit.driver = true;
    permit
}

/// Keeps a parked compiler eligible for reclamation until its owner resumes
/// it or reaps it. Only the owner waits on the process handle.
pub(crate) struct Idle {
    pid: Option<u32>,
    admission: &'static Admission,
}

impl Idle {
    pub(crate) fn resume(mut self) -> bool {
        self.unregister()
    }

    fn unregister(&mut self) -> bool {
        self.pid
            .take()
            .is_some_and(|pid| self.admission.state.lock().unwrap().idle.remove(&pid))
    }
}

impl Drop for Idle {
    fn drop(&mut self) {
        self.unregister();
    }
}

pub(crate) fn retain(pid: u32) -> Option<Idle> {
    if child_rss(pid)? >= RETAIN_AT_MOST {
        return None;
    }
    let admission = admission();
    admission.state.lock().unwrap().idle.insert(pid);
    admission.changed.notify_all();
    Some(Idle {
        pid: Some(pid),
        admission,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pressure {
    pub concurrent: bool,
    pub limit: u64,
    pub source: &'static str,
}

impl std::fmt::Display for Pressure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Slang compilation exceeded the available host memory limit ({} MiB for this compiler, measured using {})",
            self.limit / MIB,
            self.source
        )
    }
}

impl std::error::Error for Pressure {}

pub(crate) struct ChildWatch<'a>(&'a Permit);

impl ChildWatch<'_> {
    pub(crate) fn pressure(&self) -> Option<Pressure> {
        self.0.unwatch_child()
    }
}

impl Drop for ChildWatch<'_> {
    fn drop(&mut self) {
        self.0.unwatch_child();
    }
}

impl Permit {
    pub(crate) fn watch_child(&self, pid: u32) -> ChildWatch<'_> {
        let admission = self.admission;
        if admission.monitor.is_some() {
            admission.watchdog.get_or_init(|| {
                std::thread::spawn(|| watch(admission));
            });
            admission
                .state
                .lock()
                .unwrap()
                .running
                .get_mut(&self.id)
                .unwrap()
                .pid = Some(pid);
            admission.changed.notify_all();
        }
        ChildWatch(self)
    }

    // Always unregister before reaping the child, so its PID cannot be reused
    // while the watchdog can still address it.
    pub(crate) fn unwatch_child(&self) -> Option<Pressure> {
        let mut state = self.admission.state.lock().unwrap();
        let request = state.running.get_mut(&self.id).unwrap();
        request.pid = None;
        request.stopped
    }
}

fn watch(admission: &'static Admission) {
    let monitor = admission.monitor.as_ref().unwrap();
    let mut state = admission.state.lock().unwrap();
    loop {
        state = admission
            .changed
            .wait_while(state, |state| {
                (state.idle.is_empty() || state.running.is_empty())
                    && state
                        .running
                        .values()
                        .all(|r| r.pid.is_none() || r.stopped.is_some())
            })
            .unwrap();
        if let Some(sample) = monitor.sample()
            && state.starved(sample.available)
        {
            // Several small parked workers together can consume the margin a
            // driver needs. Free them first so no active compiler loses work.
            if !state.retire_idle() && state.can_stop_active() {
                let largest = state
                    .running
                    .iter()
                    .filter_map(|(&id, r)| {
                        let pid = r.pid.filter(|_| sample.available < r.floor)?;
                        Some((child_rss(pid)?, id, pid, r.floor))
                    })
                    .max();
                if let Some((rss, id, pid, floor)) = largest
                    && stop(pid)
                {
                    let concurrent = state.running.len() > 1;
                    state.running.get_mut(&id).unwrap().stopped = Some(Pressure {
                        concurrent,
                        limit: rss.saturating_add(sample.available).saturating_sub(floor),
                        source: sample.source,
                    });
                }
            }
        }
        state = admission.changed.wait_timeout(state, POLL).unwrap().0;
    }
}

#[cfg(unix)]
fn stop(pid: u32) -> bool {
    // SAFETY: the owner cannot reap this registered child under the state lock.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) == 0 }
}

#[cfg(windows)]
fn stop(pid: u32) -> bool {
    use windows_sys::Win32::{
        Foundation::CloseHandle,
        System::Threading::{OpenProcess, PROCESS_TERMINATE, TerminateProcess},
    };
    // SAFETY: the owner still holds the child, and this temporary handle is closed here.
    unsafe {
        let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
        if handle.is_null() {
            return false;
        }
        let stopped = TerminateProcess(handle, 1) != 0;
        CloseHandle(handle);
        stopped
    }
}

#[cfg(not(any(unix, windows)))]
fn stop(_pid: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_headroom_and_preserves_small_job_concurrency() {
        let mut state = State::default();
        for i in 0..8 {
            assert!(state.fits(512 * MIB, false, Some(25 * GIB)));
            state.running.insert(
                i,
                Request {
                    bytes: 512 * MIB,
                    alone: false,
                    floor: 2 * GIB,
                    pid: None,
                    stopped: None,
                },
            );
        }
        assert!(!state.fits(24 * GIB, false, Some(25 * GIB)));
        assert!(state.fits(24 * GIB, false, Some(64 * GIB)));
        assert!(!state.fits(0, true, Some(64 * GIB)));
    }

    #[test]
    fn drains_before_retrying_a_request_alone() {
        let mut state = State {
            waiting_alone: 1,
            ..State::default()
        };
        assert!(!state.fits(512 * MIB, false, Some(64 * GIB)));
        assert!(state.fits(24 * GIB, true, Some(8 * GIB)));
        state.waiting_alone = 0;
        assert!(state.fits(24 * GIB, false, Some(8 * GIB)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn low_macos_headroom_allows_one_request_to_finish() {
        let mut state = State::default();
        let request = || Request {
            bytes: 512 * MIB,
            alone: false,
            floor: reserve(0),
            pid: None,
            stopped: None,
        };
        assert!(state.fits(512 * MIB, false, Some(0)));
        state.running.insert(0, request());
        assert!(!state.fits(512 * MIB, false, Some(0)));
        assert!(!state.can_stop_active());
        state.running.insert(1, request());
        assert!(state.can_stop_active());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn clean_cgroup_cache_keeps_a_solitary_compiler_running() {
        use crate::host_memory::Version;
        use std::fs;
        // A 4 GiB limit with 3968 MiB charged, 1 GiB of it clean file cache
        // charged in a child group. Only the subtree counters at the limited
        // group see that cache.
        let root = std::env::temp_dir().join(format!("vork-solitary-{}", std::process::id()));
        for version in [Version::V1, Version::V2] {
            let limited = root.join("limited");
            let leaf = limited.join("job");
            fs::create_dir_all(&leaf).unwrap();
            let (limit, usage, unlimited, stat) = match version {
                Version::V1 => (
                    "memory.limit_in_bytes",
                    "memory.usage_in_bytes",
                    "9223372036854771712".to_owned(),
                    format!(
                        "cache 0\ninactive_file 0\nactive_file 0\ndirty 0\nwriteback 0\n\
                         total_cache {gib}\ntotal_inactive_file {gib}\ntotal_active_file 0\n\
                         total_dirty 0\ntotal_writeback 0\n",
                        gib = GIB
                    ),
                ),
                Version::V2 => (
                    "memory.max",
                    "memory.current",
                    "max".to_owned(),
                    format!(
                        "file {GIB}\nactive_file 0\ninactive_file {GIB}\nfile_dirty 0\nfile_writeback 0\n"
                    ),
                ),
            };
            fs::write(leaf.join(limit), unlimited).unwrap();
            fs::write(leaf.join(usage), (3968 * MIB).to_string()).unwrap();
            fs::write(limited.join(limit), (4 * GIB).to_string()).unwrap();
            fs::write(limited.join(usage), (3968 * MIB).to_string()).unwrap();
            fs::write(limited.join("memory.stat"), stat).unwrap();
            let monitor = Monitor::fixture([(leaf, version), (limited, version)]);
            let available = monitor.cgroup_available();
            fs::remove_dir_all(&root).unwrap();

            assert_eq!(available, Some(1152 * MIB));
            let mut state = State::default();
            state.running.insert(
                0,
                Request {
                    bytes: 512 * MIB,
                    alone: false,
                    floor: reserve(available.unwrap()),
                    pid: Some(1),
                    stopped: None,
                },
            );
            // Linux may stop a solitary compiler, so only real pressure may do so.
            assert!(state.can_stop_active());
            assert!(!state.starved(available.unwrap()));
            assert!(state.starved(4 * GIB - 3968 * MIB));
        }
    }
}
