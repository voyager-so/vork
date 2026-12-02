#![cfg(feature = "packing-oracle")]

use serde_json::{Value, json};
use std::{fmt::Write, fs, process::Command};

fn path(d: &str) -> Value {
    json!({"type":"path","d":d,"fill":"#f57842"})
}

fn separated_paths(separator: &str) -> Vec<Value> {
    let mut paths = vec![path("M0 0h4v4h-4Z"); 65];
    paths[32] = path(separator);
    paths
}

#[test]
#[ignore = "requires a real GPU and the packing-oracle feature"]
fn mesh_rejection_and_budget_split_preserve_neighboring_draws() {
    let root = std::env::temp_dir().join(format!("vork-mesh-partition-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();

    // The final curve needs more flattening segments than the fill allows.
    let mut dropped = String::from("M0 0");
    for i in 1..=10_000 {
        write!(dropped, "L{i} {}", i % 2).unwrap();
    }
    dropped.push_str("Q15 5 10 10L0 12Z");

    // Each distinct mesh has 168 disjoint rectangles. Together they exceed
    // the real vertex budget. Repeat the final mesh so the suffix can pack
    // without adding any more vertices to its table.
    let mut common = String::new();
    for i in 0..167 {
        write!(common, "M{} 1h1v1h-1Z", 3 * i).unwrap();
    }
    let mut budget = (0..1041)
        .map(|i| path(&format!("{common}M{} 2h1v1h-1Z", 600 + i)))
        .collect::<Vec<_>>();
    budget.extend(vec![budget.last().unwrap().clone(); 32]);

    for (name, mut nodes, marker, unpacked_count) in [
        ("line", separated_paths("M0 0L4 0"), 32, 66),
        ("dropped", separated_paths(&dropped), 32, 66),
        ("budget", budget, 1040, 1075),
    ] {
        let last = nodes.len() - 1;
        for (i, label) in [(0, "first"), (marker, "marker"), (last, "last")] {
            nodes[i]["name"] = json!(label);
            nodes[i]["translation"] = json!([i % 31, 3, 0]);
        }
        let scene = json!({"version":2,"composition":{"space":"2d"},
            "render":{"resolution":[96,48],"background":"#243854"},
            "nodes":[{"name":"parent","children":nodes}]});
        fs::write(root.join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
        let query =
            ["parent", "first", "marker", "last"].map(|node| json!({"read":"bounds","node":node}));
        let query = serde_json::to_string(&query).unwrap();
        let compare = |packed: bool| {
            let invoke = |args: &[&str]| {
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_vork"));
                cmd.current_dir(&root).env("MODA_RENDER_PROFILE", "1");
                if packed {
                    cmd.env_remove("VORK_TEST_DISABLE_PATH_PACKING");
                } else {
                    cmd.env("VORK_TEST_DISABLE_PATH_PACKING", "1");
                }
                cmd.args(args).output().unwrap()
            };
            let bounds = invoke(&["ask", "scene.json", &query]);
            let log = String::from_utf8(bounds.stderr).unwrap();
            let items = log.lines().find_map(|line| {
                line.strip_prefix("coverage plan: ")?
                    .split_once(" items,")?
                    .0
                    .parse::<usize>()
                    .ok()
            });
            assert_eq!(
                items,
                Some(if packed { 4 } else { unpacked_count }),
                "{name}: {log}"
            );
            let image = format!("{name}-{packed}.png");
            let frame = invoke(&["render", "scene.json", "--at", "0", "--out", &image]);
            let draw_log = String::from_utf8(frame.stderr).unwrap();
            let error = |text: &str| {
                text.lines()
                    .filter(|l| l.starts_with("Error:"))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let success = name != "dropped";
            assert_eq!(bounds.status.success(), success, "{name}: {log}");
            assert_eq!(frame.status.success(), success, "{name}: {draw_log}");
            let png = root.join(image);
            assert_eq!(png.exists(), success);
            if !success {
                for diagnostic in [&log, &draw_log] {
                    assert!(
                        error(diagnostic).contains("n33 (path): fill dropped:"),
                        "{diagnostic}"
                    );
                }
            }
            (
                bounds.stdout,
                error(&log),
                error(&draw_log),
                fs::read(png).ok(),
            )
        };
        assert!(
            compare(false) == compare(true),
            "{name} changed query, diagnostic or PNG"
        );
    }
    fs::remove_dir_all(root).unwrap();
}
