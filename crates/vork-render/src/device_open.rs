use anyhow::{Error, Result};

pub(crate) fn adapter_label(
    info: &wgpu::AdapterInfo,
    vulkan_driver_version: Option<u32>,
) -> String {
    let driver = [info.driver.trim(), info.driver_info.trim()]
        .into_iter()
        .filter(|s| !s.is_empty() && *s != "?")
        .collect::<Vec<_>>()
        .join(" ");
    let driver = if driver.is_empty() {
        "not reported"
    } else {
        &driver
    };
    if let Some(version) = vulkan_driver_version {
        format!(
            "{} (driver {driver}, Vulkan driverVersion {version:#010x})",
            info.name
        )
    } else {
        format!("{} (driver {driver})", info.name)
    }
}

pub(crate) fn path_unavailable(adapter: &str, reason: &str, missing_support: bool) -> String {
    let advice = if missing_support {
        " Update the GPU driver; if it is already current, this GPU cannot run path rendering."
    } else {
        ""
    };
    let reason = reason.trim_end_matches('.');
    format!(
        "Path rendering is unavailable on {adapter}: {reason}.{advice} Raster profiles still work."
    )
}

fn missing_path_support(error: &Error) -> bool {
    matches!(
        error.downcast_ref::<wgpu::hal::DeviceError>(),
        Some(wgpu::hal::DeviceError::MissingPathSupport(_))
    ) || error
        .downcast_ref::<wgpu::RequestDeviceError>()
        .is_some_and(wgpu::RequestDeviceError::is_missing_path_support)
}

pub(crate) async fn open<'a, T>(
    adapter: &str,
    descriptor: wgpu::DeviceDescriptor<'a>,
    raster: Option<wgpu::DeviceDescriptor<'a>>,
    open: impl AsyncFn(wgpu::DeviceDescriptor<'a>) -> Result<T>,
) -> Result<(T, Option<String>)> {
    let first = match open(descriptor).await {
        Ok(device) => return Ok((device, None)),
        Err(error) => error,
    };
    if first.is::<crate::failure::GpuLost>() {
        return Err(first.context(format!("Failed to open GPU device on {adapter}")));
    }
    let Some(raster) = raster else {
        return Err(first.context(format!("Failed to open GPU device on {adapter}")));
    };
    let first_message = format!("{first:#}");
    let first_message = first_message.trim_end_matches('.');
    let reason =
        format!("opening the GPU device with ray-tracing pipelines failed: {first_message}");
    let device = open(raster).await.map_err(|error| {
        error.context(format!("Failed to open GPU device on {adapter}: {reason}; retry without ray-tracing pipelines also failed"))
    })?;
    let warning = path_unavailable(adapter, &reason, missing_path_support(&first));
    Ok((device, Some(warning)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use wgpu::hal::DeviceError;

    const ADAPTER: &str = "Test GPU (driver Test driver 1.2.3, Vulkan driverVersion 0x00000001)";
    const ADVICE: &str =
        " Update the GPU driver; if it is already current, this GPU cannot run path rendering.";

    fn request_error(error: DeviceError) -> Error {
        let core_error = wgpu::wgc::device::DeviceError::from_hal(error);
        wgpu::RequestDeviceError::from(wgpu::wgc::instance::RequestDeviceError::Device(core_error))
            .into()
    }

    fn assert_raster_recovery(
        first: DeviceError,
        native_reason: &str,
        request_reason: &str,
        advice: &str,
    ) {
        for (error, reason) in [
            (Error::from(first.clone()), native_reason),
            (request_error(first), request_reason),
        ] {
            let first = Cell::new(Some(error));
            let callable = wgpu::DeviceDescriptor {
                required_features: wgpu::Features::EXPERIMENTAL_PATH_CALLABLES,
                ..Default::default()
            };
            let (device, warning) = pollster::block_on(open(
                ADAPTER,
                callable,
                Some(wgpu::DeviceDescriptor::default()),
                async |descriptor| match first.take() {
                    Some(error) => {
                        assert!(
                            descriptor
                                .required_features
                                .contains(wgpu::Features::EXPERIMENTAL_PATH_CALLABLES)
                        );
                        Err(error)
                    }
                    None => {
                        assert!(descriptor.required_features.is_empty());
                        Ok("raster device")
                    }
                },
            ))
            .unwrap();
            assert_eq!(device, "raster device");
            assert_eq!(
                warning.unwrap(),
                format!(
                    "Path rendering is unavailable on {ADAPTER}: opening the GPU device with ray-tracing pipelines failed: {reason}.{advice} Raster profiles still work."
                )
            );
        }
    }

    #[test]
    fn missing_callable_feature_advises_driver_update() {
        let reason = "vkCreateDevice returned ERROR_FEATURE_NOT_PRESENT";
        assert_raster_recovery(
            DeviceError::MissingPathSupport(reason.into()),
            reason,
            reason,
            ADVICE,
        );
    }

    #[test]
    fn missing_callable_extension_advises_driver_update() {
        let reason = "vkCreateDevice returned ERROR_EXTENSION_NOT_PRESENT";
        assert_raster_recovery(
            DeviceError::MissingPathSupport(reason.into()),
            reason,
            reason,
            ADVICE,
        );
    }

    #[test]
    fn out_of_memory_reports_memory_failure() {
        assert_raster_recovery(
            DeviceError::OutOfMemory,
            "Out of memory",
            "Not enough memory left",
            "",
        );
    }

    #[test]
    fn device_lost_stops_before_the_raster_retry() {
        let health = vork_encode::gpu_memory::DeviceHealth::default();
        let calls = Cell::new(0);
        let error = pollster::block_on(open::<()>(
            ADAPTER,
            wgpu::DeviceDescriptor::default(),
            Some(wgpu::DeviceDescriptor::default()),
            async |_| {
                calls.set(calls.get() + 1);
                health.checked(Err(request_error(DeviceError::Lost)))
            },
        ))
        .unwrap_err();
        assert_eq!(calls.get(), 1);
        assert!(error.is::<crate::failure::GpuLost>());
    }

    #[test]
    fn initialization_failed_reports_initialization_failure() {
        let reason = "vkCreateDevice returned ERROR_INITIALIZATION_FAILED";
        assert_raster_recovery(
            DeviceError::CreationFailed(reason.into()),
            reason,
            reason,
            "",
        );
    }

    #[test]
    fn too_many_objects_reports_object_limit() {
        let reason = "vkCreateDevice returned ERROR_TOO_MANY_OBJECTS";
        assert_raster_recovery(
            DeviceError::CreationFailed(reason.into()),
            reason,
            reason,
            "",
        );
    }

    #[test]
    fn unexpected_creation_error_reports_native_result() {
        let reason = "vkCreateDevice returned ERROR_UNKNOWN";
        assert_raster_recovery(
            DeviceError::CreationFailed(reason.into()),
            reason,
            reason,
            "",
        );
    }

    #[test]
    fn failed_raster_retry_reports_both_causes() {
        let first = Cell::new(Some(DeviceError::MissingPathSupport(
            "vkCreateDevice returned ERROR_FEATURE_NOT_PRESENT".into(),
        )));
        let error = pollster::block_on(open::<()>(
            ADAPTER,
            wgpu::DeviceDescriptor::default(),
            Some(wgpu::DeviceDescriptor::default()),
            async |_| Err(first.take().unwrap_or(DeviceError::Lost).into()),
        ))
        .unwrap_err();
        assert_eq!(
            format!("{error:#}"),
            format!(
                "Failed to open GPU device on {ADAPTER}: opening the GPU device with ray-tracing pipelines failed: vkCreateDevice returned ERROR_FEATURE_NOT_PRESENT; retry without ray-tracing pipelines also failed: Device is lost"
            )
        );
    }

    #[test]
    fn raster_only_failure_reports_the_cause() {
        let error = pollster::block_on(open::<()>(
            ADAPTER,
            wgpu::DeviceDescriptor::default(),
            None,
            async |_| Err(DeviceError::OutOfMemory.into()),
        ))
        .unwrap_err();
        assert_eq!(
            format!("{error:#}"),
            format!("Failed to open GPU device on {ADAPTER}: Out of memory")
        );
    }
}
