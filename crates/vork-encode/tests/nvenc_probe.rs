//! A compiled-in encoder can still be incompatible with the installed driver.
#![cfg(unix)]
#[cfg(unix)]
#[path = "../../test_support.rs"]
mod test_support;

use std::process::Command;

#[test]
fn nvenc_probe_preserves_driver_diagnosis() {
    const CHILD: &str = "VORK_TEST_NVENC_PROBE";
    if std::env::var_os(CHILD).is_some() {
        let error = vork_encode::probe_ffmpeg_nvenc(7680, 4320).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("Driver does not support the required nvenc API version"), "{message}");
        assert!(message.contains("Required: 13.0 Found: 12.2"), "{message}");
        return;
    }
    let root = std::env::temp_dir().join(format!("vork-probe-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let ffmpeg = root.join("ffmpeg");
    test_support::write_executable(&ffmpeg, b"#!/bin/sh\nfor arg do [ \"$arg\" = color=size=7680x4320 ] && break; done\n[ \"$arg\" = color=size=7680x4320 ] || exit 0\nprintf '%s\\n' 'Driver does not support the required nvenc API version. Required: 13.0 Found: 12.2' >&2\nexit 1\n").unwrap();
    let result = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "nvenc_probe_preserves_driver_diagnosis", "--nocapture"])
        .env(CHILD, "1").env("PATH", &root).output().unwrap();
    std::fs::remove_dir_all(root).unwrap();
    assert!(result.status.success(), "{}\n{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
}

#[test]
fn later_probe_success_preserves_an_earlier_device_disappearance() {
    const CHILD: &str = "VORK_TEST_NVENC_MULTIPLE_ADAPTERS";
    if std::env::var_os(CHILD).is_some() {
        let error = vork_encode::probe_ffmpeg_nvenc(320, 192).unwrap_err();
        assert!(error.is::<vork_encode::gpu_memory::GpuLost>());
        assert!(format!("{error:#}").contains("NVENC status 5"));
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    test_support::write_executable(&dir.path().join("ffmpeg"), br#"#!/bin/sh
echo '[h264_nvenc @ a] OpenEncodeSessionEx failed: unsupported device (2)' >&2
echo '[h264_nvenc @ b] InitializeEncoder failed: device does not exist (5): (no details)' >&2
exit 0
"#).unwrap();
    let result = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "later_probe_success_preserves_an_earlier_device_disappearance", "--nocapture"])
        .env(CHILD, "1").env("PATH", dir.path()).output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
}
