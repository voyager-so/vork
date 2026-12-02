// Worker startup must succeed before the worker may open any output or device.
#[cfg(target_os = "macos")]
pub fn bind() -> anyhow::Result<()> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let parent: libc::pid_t = std::env::var("VORK_SUPERVISOR_PID")?.parse()?;
    let fd = unsafe { libc::kqueue() };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let queue = unsafe { OwnedFd::from_raw_fd(fd) };
    let change = libc::kevent {
        ident: parent as _,
        filter: libc::EVFILT_PROC,
        flags: libc::EV_ADD,
        fflags: libc::NOTE_EXIT,
        data: 0,
        udata: std::ptr::null_mut(),
    };
    if unsafe { libc::kevent(fd, &change, 1, std::ptr::null_mut(), 0, std::ptr::null()) } < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    anyhow::ensure!(
        unsafe { libc::getppid() } == parent,
        "supervisor exited during startup"
    );
    std::thread::Builder::new()
        .name("supervisor lifetime".into())
        .spawn(move || {
            let mut event = std::mem::MaybeUninit::uninit();
            loop {
                let n = unsafe {
                    libc::kevent(
                        queue.as_raw_fd(),
                        std::ptr::null(),
                        0,
                        event.as_mut_ptr(),
                        1,
                        std::ptr::null(),
                    )
                };
                if n < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                {
                    continue;
                }
                unsafe { libc::_exit(1) }
            }
        })?;
    Ok(())
}

#[cfg(windows)]
pub use windows::{bind, create};
#[cfg(windows)]
mod windows {
    use std::{
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
        path::Path,
    };
    use windows_sys::Win32::System::{
        JobObjects::*, SystemServices::JOB_OBJECT_ASSIGN_PROCESS, Threading::GetCurrentProcess,
    };

    fn name(dir: &Path) -> Vec<u16> {
        format!("Local\\{}", dir.file_name().unwrap().to_string_lossy())
            .encode_utf16()
            .chain([0])
            .collect()
    }
    fn owned(raw: windows_sys::Win32::Foundation::HANDLE) -> std::io::Result<OwnedHandle> {
        if raw.is_null() {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
        }
    }
    pub fn create(dir: &Path) -> anyhow::Result<OwnedHandle> {
        let job = owned(unsafe { CreateJobObjectW(std::ptr::null(), name(dir).as_ptr()) })?;
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of_val(&limits) as u32,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(job)
    }
    pub fn bind() -> anyhow::Result<()> {
        let dir = std::env::var_os(super::super::JOURNAL).unwrap();
        let job = owned(unsafe {
            OpenJobObjectW(JOB_OBJECT_ASSIGN_PROCESS, 0, name(Path::new(&dir)).as_ptr())
        })?;
        if unsafe { AssignProcessToJobObject(job.as_raw_handle(), GetCurrentProcess()) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // If the supervisor died during assignment, dropping our handle kills us now.
        Ok(())
    }
}
