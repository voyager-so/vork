// The standalone CPU fixture supplies the Metal completion and the session-loss callback.
#[cfg(target_os = "macos")]
#[test]
fn native_timeout_stops_handoff_and_shutdown_with_a_pending_command() {
    use std::{path::Path, process::Command};
    let scratch = tempfile::tempdir().unwrap();
    let executable = scratch.path().join("metal-timeout");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/metal_timeout.m");
    let compiled = Command::new("xcrun").args(["clang", "-fobjc-arc"]).arg(source)
        .args(["-framework", "Foundation", "-framework", "Metal", "-framework", "VideoToolbox",
            "-framework", "AVFoundation", "-framework", "CoreVideo", "-framework", "CoreMedia",
            "-o"]).arg(&executable).status().unwrap();
    assert!(compiled.success());
    assert!(Command::new(executable).status().unwrap().success());
}
