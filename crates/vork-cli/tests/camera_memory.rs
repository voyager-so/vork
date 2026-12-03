mod support;

use std::{fs, path::Path, process::Command};

#[test]
#[ignore = "requires a render-capable GPU and Slang"]
fn explicit_camera_budget_reaches_the_worker_and_reports_bands() {
    let dir = tempfile::tempdir().unwrap();
    let scene = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/product-orbit.json");
    let output = Command::new(support::binary())
        .current_dir(dir.path())
        .env("VORK_CAMERA_MEMORY_BYTES", "invalid")
        .arg("render")
        .arg(scene)
        .args([
            "--out",
            "frame.png",
            "--at",
            "0",
            "--profile",
            "std/final",
            "--camera-memory-mib",
            "256",
            "--diagnostics",
            "--set",
            "denoise=false",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let timings: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.path().join("frame.png.timings.json")).unwrap())
            .unwrap();
    assert!(timings["camera_memory_bytes"].as_u64().unwrap() <= 256 << 20);
    assert!(timings["camera_shading_bands"].as_u64().unwrap() >= 1);
    assert_eq!(timings["invalid_pixel_count"], 0);
}
