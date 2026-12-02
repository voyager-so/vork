//! Shared resource admission diagnostic for renderer and encoder.
/// The refusal every device-limit check returns: a typed device failure of a working device,
/// wherever it surfaces.
pub fn device_limit(
    label: impl std::fmt::Display,
    requested: impl std::fmt::Display,
    limit: impl std::fmt::Display,
    remedy: &str,
) -> crate::DeviceLimit {
    crate::DeviceLimit(
        format!("{label} exceeds device limit: requested {requested}; limit {limit}; {remedy}; see vork help limits")
    )
}

/// The first terminal GPU failure, retained by the session across device replacements.
#[derive(Clone, Default)]
pub struct SessionLoss(std::sync::Arc<std::sync::OnceLock<TerminalCause>>);

#[derive(Debug)]
pub struct GpuLost;
impl std::fmt::Display for GpuLost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the GPU was lost; restart the session. Quit vork before trying again. Repeated attempts can leave a Mac GPU unresponsive")
    }
}
impl std::error::Error for GpuLost {}

impl SessionLoss {
    pub fn record(&self, message: String) {
        let _ = self.0.set(TerminalCause::Wgpu(message));
    }

    pub fn is_lost(&self) -> bool {
        self.0.get().is_some()
    }

    pub fn check(&self) -> anyhow::Result<()> {
        match self.0.get() {
            Some(cause) => Err(anyhow::Error::new(cause.clone()).context(GpuLost)),
            None => Ok(()),
        }
    }
}

/// wgpu can invalidate a logical device specifically because a fence wait ran out
/// of memory. Its callback names the HAL error; poll names the wgpu-core error.
#[derive(Clone, Default)]
pub struct DeviceHealth {
    pub session: SessionLoss,
    invalidated: std::sync::Arc<std::sync::OnceLock<String>>,
}

impl DeviceHealth {
    pub fn new(session: SessionLoss) -> Self {
        Self {
            session,
            ..Self::default()
        }
    }

    pub fn check(&self) -> anyhow::Result<()> {
        self.session.check()?;
        if let Some(cause) = self.invalidated.get() {
            anyhow::bail!("GPU logical device invalidated: {cause}");
        }
        Ok(())
    }

    pub fn observe_poll(&self, error: &wgpu::PollError) {
        self.observe(Report::Poll(error));
    }

    pub fn report_loss(&self, reason: wgpu::DeviceLostReason, message: &str) -> bool {
        self.observe(Report::WgpuLoss(reason, message))
    }

    fn observe(&self, report: Report<'_>) -> bool {
        match report.classify() {
            Decision::Terminal(cause) => {
                let _ = self.session.0.set(cause);
                true
            }
            Decision::ParentLost if self.invalidated.get().is_none() => {
                self.session
                    .record("GPU device lost: Parent device is lost".into());
                true
            }
            Decision::Invalidated(message) => {
                let _ = self.invalidated.set(message);
                false
            }
            Decision::Recoverable | Decision::ParentLost => false,
        }
    }

    pub fn observe_source(&self, error: &(dyn std::error::Error + 'static)) {
        let mut source = Some(error);
        while let Some(error) = source {
            if let Some(report) = Report::from_source(error) {
                self.observe(report);
            }
            source = error.source();
        }
    }

    pub fn api<T, E: std::error::Error + 'static>(&self, result: Result<T, E>) -> Result<T, E> {
        result.inspect_err(|error| self.observe_source(error))
    }

    pub fn observe_error(&self, error: &anyhow::Error) {
        self.observe_source(error.as_ref());
    }

    /// Observe the typed cause before a caller can dispose an owner or choose a fallback.
    pub fn checked<T>(&self, result: anyhow::Result<T>) -> anyhow::Result<T> {
        if let Err(error) = &result {
            self.observe_error(error);
        }
        self.check()?;
        result
    }
}

#[cfg(target_os = "macos")]
#[derive(Debug)]
pub(crate) struct AppleError {
    pub domain: String,
    pub code: i64,
}
#[cfg(target_os = "macos")]
impl std::fmt::Display for AppleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} code {}", self.domain, self.code)
    }
}
#[cfg(target_os = "macos")]
impl std::error::Error for AppleError {}

/// Equal integers from different APIs have different meanings.
#[derive(Debug, Clone, Copy)]
pub enum NativeStatus {
    Cuda(i32),
    Nvenc(i32),
    Metal(i64),
    Vulkan(i32),
    VideoToolbox(i32),
    LibAv(i32),
    Oidn(i32),
}

impl std::fmt::Display for NativeStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(code) => write!(f, "CUDA status {code}"),
            Self::Nvenc(code) => write!(f, "NVENC status {code}"),
            Self::Metal(code) => write!(f, "MTLCommandBufferErrorDomain code {code}"),
            Self::Vulkan(code) => write!(f, "VkResult {code}"),
            Self::LibAv(code) => write!(f, "FFmpeg AVERROR {code}"),
            Self::Oidn(code) => write!(f, "OIDN status {code}"),
            Self::VideoToolbox(code) => write!(f, "VideoToolbox status {code}"),
        }
    }
}
impl std::error::Error for NativeStatus {}

#[derive(Debug, Clone)]
enum TerminalCause {
    Wgpu(String),
    Native(&'static str, NativeStatus),
}
impl std::fmt::Display for TerminalCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Wgpu(message) => f.write_str(message),
            Self::Native(reason, status) => write!(f, "{reason} ({status})"),
        }
    }
}
impl std::error::Error for TerminalCause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(_, status) => Some(status),
            _ => None,
        }
    }
}

enum Report<'a> {
    WgpuLoss(wgpu::DeviceLostReason, &'a str),
    Poll(&'a wgpu::PollError),
    #[cfg(not(target_arch = "wasm32"))]
    Hal(&'a wgpu::hal::DeviceError),
    #[cfg(not(target_arch = "wasm32"))]
    Core(&'a wgpu::wgc::device::DeviceError),
    Native(NativeStatus),
}

enum Decision {
    Terminal(TerminalCause),
    Invalidated(String),
    ParentLost,
    Recoverable,
}

impl<'a> Report<'a> {
    fn from_source(source: &'a (dyn std::error::Error + 'static)) -> Option<Self> {
        if let Some(error) = source.downcast_ref::<wgpu::PollError>() {
            return Some(Self::Poll(error));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(hal) = source.downcast_ref::<wgpu::hal::DeviceError>() {
                return Some(Self::Hal(hal));
            }
            if let Some(core) = source.downcast_ref::<wgpu::wgc::device::DeviceError>() {
                return Some(Self::Core(core));
            }
            let request = source
                .downcast_ref::<wgpu::RequestDeviceError>()
                .and_then(wgpu::RequestDeviceError::core_error)
                .or_else(|| source.downcast_ref::<wgpu::wgc::instance::RequestDeviceError>());
            if let Some(wgpu::wgc::instance::RequestDeviceError::Device(core)) = request {
                return Some(Self::Core(core));
            }
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(code) = source.downcast_ref::<ash::vk::Result>() {
            return Some(Self::Native(NativeStatus::Vulkan(code.as_raw())));
        }
        #[cfg(target_os = "macos")]
        if let Some(error) = source.downcast_ref::<AppleError>() {
            if error.domain == "MTLCommandBufferErrorDomain" {
                return Some(Self::Native(NativeStatus::Metal(error.code)));
            }
        }
        source
            .downcast_ref::<NativeStatus>()
            .copied()
            .map(Self::Native)
    }

    // The policy for all producers. Poll slice expiry and Vulkan VK_TIMEOUT
    // report a host wait budget. Only a driver execution timeout is terminal.
    fn classify(self) -> Decision {
        use Decision::*;
        use NativeStatus::*;
        match self {
            Self::Poll(wgpu::PollError::DeviceLost(reason, message)) => Self::WgpuLoss(*reason, message).classify(),
            Self::WgpuLoss(wgpu::DeviceLostReason::OutOfMemory, message) => Invalidated(message.into()),
            Self::WgpuLoss(wgpu::DeviceLostReason::Parent, _) => ParentLost,
            Self::WgpuLoss(wgpu::DeviceLostReason::Destroyed, _) => Recoverable,
            Self::WgpuLoss(wgpu::DeviceLostReason::MetalCommandBuffer(code), message) => {
                match Self::Native(Metal(code)).classify() {
                    Recoverable => Invalidated(message.into()),
                    decision => decision,
                }
            }
            Self::WgpuLoss(wgpu::DeviceLostReason::Unknown, reason) => {
                Terminal(TerminalCause::Wgpu(format!("GPU device lost: {reason}")))
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Hal(wgpu::hal::DeviceError::MetalCommandBuffer(code, message))
            | Self::Core(wgpu::wgc::device::DeviceError::MetalCommandBuffer(code, message)) => {
                Self::WgpuLoss(wgpu::DeviceLostReason::MetalCommandBuffer(*code), message).classify()
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Core(wgpu::wgc::device::DeviceError::Lost) => ParentLost,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Hal(
                error @ (wgpu::hal::DeviceError::Lost | wgpu::hal::DeviceError::LostWithReason(_)),
            ) => Terminal(TerminalCause::Wgpu(format!("GPU device lost: {error}"))),
            Self::Native(status @ (Metal(2) | Cuda(702))) => {
                Terminal(TerminalCause::Native("GPU timeout", status))
            }
            // VK_ERROR_DEVICE_LOST, NV_ENC_ERR_DEVICE_NOT_EXIST, Metal DeviceRemoved,
            // CUDA context destruction and fatal device execution errors.
            Self::Native(
                status @ (Vulkan(-4)
                | Nvenc(5)
                | Metal(11)
                | Cuda(214 | 700 | 709 | 710 | 714..=719)),
            ) => Terminal(TerminalCause::Native("GPU device lost", status)),
            _ => Recoverable,
        }
    }
}

impl SessionLoss {
    pub fn observe_native(&self, status: NativeStatus) {
        if let Decision::Terminal(cause) = Report::Native(status).classify() {
            let _ = self.0.set(cause);
        }
    }
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
extern "C" fn vork_encoder_metal_error(loss: &SessionLoss, code: i64) {
    loss.observe_native(NativeStatus::Metal(code));
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
extern "C" fn vork_encoder_lost(loss: &SessionLoss) -> bool {
    loss.is_lost()
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
unsafe extern "C" fn vork_encoder_release_loss(loss: *mut SessionLoss) {
    drop(unsafe { Box::from_raw(loss) });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn classifies_the_api_domain_before_fallback() {
        for (status, terminal) in [
            (NativeStatus::Nvenc(5), true),
            (NativeStatus::Cuda(5), false),
            (NativeStatus::Cuda(702), true),
            (NativeStatus::Cuda(2), false),
            (NativeStatus::Metal(2), true),
            (NativeStatus::Metal(8), false),
            (NativeStatus::Vulkan(-4), true),
            (NativeStatus::Vulkan(2), false),
        ] {
            let health = DeviceHealth::default();
            let error = health
                .checked::<()>(Err(anyhow::Error::new(status).context("open device")))
                .unwrap_err();
            assert_eq!(error.is::<GpuLost>(), terminal, "{error:#}");
            assert_eq!(health.session.is_lost(), terminal);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_later_native_timeout_survives_logical_device_oom() {
        let session = SessionLoss::default();
        let callback = DeviceHealth::new(session.clone());
        callback.observe_source(&wgpu::hal::DeviceError::MetalCommandBuffer(8, "allocation failed".into()));
        assert!(callback.check().is_err());
        session.check().unwrap();
        callback.observe_source(&wgpu::hal::DeviceError::MetalCommandBuffer(2, "execution timed out".into()));
        drop(callback);
        let error = session.check().unwrap_err();
        assert!(error.is::<GpuLost>());
        assert!(format!("{error:#}").contains("MTLCommandBufferErrorDomain code 2"));
    }

    #[test]
    fn native_callback_records_loss_before_cleanup_returns() {
        let loss = SessionLoss::default();
        let error = loss
            .native::<()>(|| {
                vork_gpu_report(2, 5);
                assert!(vork_gpu_stopped());
                anyhow::bail!("native setup failed")
            })
            .unwrap_err();
        assert!(format!("{error:#}").contains("NVENC status 5"));
        assert!(!vork_gpu_stopped());
        assert!(loss.native::<()>(|| panic!("fallback ran")).is_err());
    }

    #[test]
    fn encoder_timeout_survives_encoder_disposal() {
        let session = SessionLoss::default();
        let encoder = session.clone();
        encoder.observe_native(NativeStatus::Metal(2));
        drop(encoder);
        let error = session.check().unwrap_err();
        assert!(error.is::<GpuLost>());
        assert!(format!("{error:#}").contains("GPU timeout (MTLCommandBufferErrorDomain code 2)"));
    }
}

/// A native entry point can call several APIs, including synchronous parser
/// callbacks and error cleanup. Capture failures as they happen, before the
/// native library can reduce their status to a null handle or a generic error.
struct NativeCall {
    session: SessionLoss,
    error: Option<NativeStatus>,
}
thread_local! {
    static NATIVE: std::cell::RefCell<Option<NativeCall>> = const { std::cell::RefCell::new(None) };
}

impl SessionLoss {
    pub fn native<T>(&self, run: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        self.check()?;
        struct Restore(Option<NativeCall>);
        impl Drop for Restore {
            fn drop(&mut self) {
                NATIVE.set(self.0.take());
            }
        }
        let _restore = Restore(NATIVE.replace(Some(NativeCall {
            session: self.clone(),
            error: None,
        })));
        let result = run();
        self.check()?;
        result.map_err(|error| {
            match NATIVE.with_borrow(|call| call.as_ref().and_then(|call| call.error)) {
                Some(status) => error.context(status),
                None => error,
            }
        })
    }
}

#[unsafe(no_mangle)]
extern "C" fn vork_gpu_stopped() -> bool {
    NATIVE.with_borrow(|call| call.as_ref().is_some_and(|call| call.session.is_lost()))
}

#[unsafe(no_mangle)]
extern "C" fn vork_gpu_report(domain: i32, code: i64) {
    let status = match domain {
        1 => NativeStatus::Cuda(code as i32),
        2 => NativeStatus::Nvenc(code as i32),
        3 => NativeStatus::Metal(code),
        4 => NativeStatus::VideoToolbox(code as i32),
        5 => NativeStatus::LibAv(code as i32),
        _ => return,
    };
    NATIVE.with_borrow_mut(|call| {
        if let Some(call) = call {
            call.session.observe_native(status);
            call.error = Some(status);
        }
    });
}
