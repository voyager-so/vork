//! A client keeps each mapping alive and exclusively writable until the reply.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Slot {
    pub name: String,
    capacity: usize,
}

impl Slot {
    pub fn parse(value: &serde_json::Value) -> Result<Self> {
        let slot: Self = serde_json::from_value(value.clone())?;
        ensure!(slot.name.starts_with("vork_") && (6..=30).contains(&slot.name.len())
            && slot.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
            "shared name must be vork_ followed by 1 to 25 letters, digits or underscores");
        ensure!(slot.capacity > 0, "shared capacity must be positive");
        Ok(slot)
    }

    pub fn publish(&self, pixels: &[u8]) -> Result<()> {
        ensure!(self.capacity >= pixels.len(), "shared slot too small for {} bytes", pixels.len());
        write(&self.name, pixels).context("write client shared memory")
    }
}

#[cfg(unix)]
fn write(name: &str, pixels: &[u8]) -> Result<()> {
    use std::os::fd::FromRawFd;
    let name = std::ffi::CString::new(format!("/{name}"))?;
    // Only open an existing POSIX shared memory object. The client owns unlink.
    let fd = unsafe { libc::shm_open(name.as_ptr(), libc::O_RDWR, 0) };
    if fd < 0 { return Err(std::io::Error::last_os_error().into()); }
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    ensure!(file.metadata()?.len() >= pixels.len() as u64, "shared mapping too small");
    // The protocol requires exclusive ownership until completion.
    let mut mapping = unsafe { memmap2::MmapOptions::new().len(pixels.len()).map_mut(&file)? };
    mapping.copy_from_slice(pixels);
    Ok(())
}

#[cfg(windows)]
fn write(name: &str, pixels: &[u8]) -> Result<()> {
    use windows_sys::Win32::{Foundation::CloseHandle, System::Memory::*};
    let name: Vec<_> = name.encode_utf16().chain([0]).collect();
    // MapViewOfFile validates the requested range against the section size.
    unsafe {
        let handle = OpenFileMappingW(FILE_MAP_WRITE, 0, name.as_ptr());
        if handle.is_null() { return Err(std::io::Error::last_os_error().into()); }
        let view = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, pixels.len());
        let error = std::io::Error::last_os_error();
        CloseHandle(handle);
        if view.Value.is_null() { return Err(error.into()); }
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), view.Value.cast(), pixels.len());
        UnmapViewOfFile(view);
    }
    Ok(())
}
