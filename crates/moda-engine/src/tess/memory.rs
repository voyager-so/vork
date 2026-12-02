//! Host allocations for geometry that grows with the authored outline.
use std::mem::size_of;

pub(super) const EXHAUSTED: &str = "insufficient host memory for path geometry";

/// Below this size the allocator is cheaper than sampling OS counters. The
/// threshold only decides when to measure, never which geometry is admitted.
fn fits(bytes: usize) -> bool {
    if bytes < 8 * 1024 * 1024 || !sysinfo::IS_SUPPORTED_SYSTEM {
        return true;
    }
    use sysinfo::{MemoryRefreshKind, System};
    let mut system = System::new();
    system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
    let mut available = system.available_memory();
    if system.total_memory() == 0 {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate};
        let pid = Pid::from_u32(std::process::id());
        system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[pid]),
            false,
            ProcessRefreshKind::nothing(),
        );
        if let Some(group) = system
            .process(pid)
            .and_then(|process| process.cgroup_limits())
        {
            available = available.min(group.free_memory);
        }
    }
    bytes as u64 <= available
}

pub(super) fn check(bytes: usize) -> Result<(), &'static str> {
    fits(bytes).then_some(()).ok_or(EXHAUSTED)
}

/// Check the peak new allocation while the allocator can still hold the old
/// buffer. Near the limit request only the required capacity.
#[inline]
pub(super) fn reserve<T>(out: &mut Vec<T>, extra: usize) -> Result<(), &'static str> {
    if extra <= out.capacity() - out.len() {
        return Ok(());
    }
    grow(out, extra)
}

#[cold]
fn grow<T>(out: &mut Vec<T>, extra: usize) -> Result<(), &'static str> {
    let needed = out.len().checked_add(extra).ok_or(EXHAUSTED)?;
    let amortized = needed.max(out.capacity().saturating_mul(2)).max(4);
    let bytes = |n: usize| n.checked_mul(size_of::<T>()).ok_or(EXHAUSTED);
    if fits(bytes(amortized)?) && out.try_reserve_exact(amortized - out.len()).is_ok() {
        return Ok(());
    }
    check(bytes(needed)?)?;
    out.try_reserve_exact(extra).map_err(|_| EXHAUSTED)
}

#[inline]
pub(super) fn push<T>(out: &mut Vec<T>, value: T) -> Result<(), &'static str> {
    reserve(out, 1)?;
    out.push(value);
    Ok(())
}
