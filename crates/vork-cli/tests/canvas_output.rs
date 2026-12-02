use std::{fs, process::Command};

// A 1x1 opaque #20ff20 RGB PNG.
const GREEN_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x50, 0xf8, 0xaf, 0x00,
    0x00, 0x02, 0x82, 0x01, 0x40, 0x49, 0x67, 0x57, 0x5f, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82, 0x41,
];

#[test]
#[ignore = "requires a supported GPU and VORK_GPU_TESTS=1"]
fn refused_canvas_picture_preserves_completed_still() {
    assert_eq!(std::env::var("VORK_GPU_TESTS").as_deref(), Ok("1"));
    let root = std::env::temp_dir().join(format!("vork-canvas-output-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let write_scene = |fill: &str| {
        fs::write(
            root.join("scene.json"),
            format!(
                r#"{{"version":2,"composition":{{"space":"2d"}},
                    "render":{{"resolution":[32,32],"duration":1,"fps":1}},
                    "images":{{"source":{{"file":"source.png"}}}},
                    "nodes":[{{"type":"path","d":"M0 0H32V32H0Z","fill":{fill}}}]}}"#
            ),
        )
        .unwrap();
    };
    let render = |success: bool| {
        let result = Command::new(env!("CARGO_BIN_EXE_vork"))
            .current_dir(&root)
            .args(["render", "scene.json", "--out", "still.png"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.success(), success, "{stderr}");
        if !success {
            assert!(
                stderr.contains("image decode") && stderr.contains("source.png"),
                "{stderr}"
            );
        }
    };
    let read = |name| fs::read(root.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));

    fs::write(root.join("source.png"), GREEN_PNG).unwrap();
    write_scene(r#""red""#);
    render(true);
    let pixels = read("still.png");
    let receipt = read("still.png.meta.json");

    // Retain IHDR and the start of IDAT, so the image has dimensions but cannot decode.
    fs::write(root.join("source.png"), &GREEN_PNG[..42]).unwrap();
    write_scene(r#"{"image":"source"}"#);
    render(false);
    assert_eq!(read("still.png"), pixels);
    assert_eq!(read("still.png.meta.json"), receipt);

    fs::write(root.join("source.png"), GREEN_PNG).unwrap();
    render(true);
    assert_ne!(read("still.png"), pixels);
    assert_ne!(read("still.png.meta.json"), receipt);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a supported GPU, pinned Slang and VORK_GPU_TESTS=1"]
fn scaled_path_matte_and_visible_paint_sample_the_same_pixel_neighbors() {
    use serde_json::json;
    assert_eq!(std::env::var("VORK_GPU_TESTS").as_deref(), Ok("1"));
    let root = std::env::temp_dir().join(format!("vork-matte-derivative-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let rect = json!({"type":"path", "name":"matte", "d":"M8 8H72V56H8Z",
                      "scale":[1.5,1.25,1], "fill":"red"});
    let mut scene = json!({
        "version":2, "composition":{"space":"2d", "viewBox":[0,0,128,96]},
        "render":{"resolution":[128,96], "background":"black"}, "nodes":[rect]
    });
    let render = |scene: &serde_json::Value| {
        fs::write(root.join("scene.json"), serde_json::to_vec(scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork"))
            .current_dir(&root)
            .args(["render", "scene.json", "--out", "still.png"])
            .output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        fs::read(root.join("still.png")).unwrap()
    };
    let css = render(&scene);
    scene["programs"] = json!({"ink":{"source":
        "struct Inputs {}; float4 paint(PaintContext c, Inputs i) { float a = saturate(fwidth(floor(c.position.x * 1.5))); return float4(a,0,0,a); }"
    }});
    scene["materials"] = json!({"red":{"program":"ink"}});
    scene["nodes"][0]["fill"] = json!({"material":"red"});
    assert!(render(&scene) == css, "visible derivative differs from CSS");
    scene["nodes"][0]["mask-type"] = json!("alpha");
    scene["nodes"].as_array_mut().unwrap().push(json!({
        "type":"path", "d":"M0 0H128V96H0Z", "fill":"red", "mask":"matte"
    }));
    assert!(render(&scene) == css, "matte derivative differs from visible paint");
    fs::remove_dir_all(root).unwrap();
}

/// Compare the actual recorder with both switch settings on either side of a
/// pass boundary. The comparison stays valid if the gradient decoder changes.
#[cfg(feature = "packing-oracle")]
#[test]
#[ignore = "requires a real GPU and the packing-oracle feature"]
fn path_run_preserves_ordinary_depth_bands() {
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("vork-depth-bands-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let scene = root.join("scene.json");
    for fillers in [335_541, 335_542] {
        let mut source = std::io::BufWriter::new(fs::File::create(&scene).unwrap());
        source.write_all(br##"{"version":2,"composition":{"space":"2d","color_space":"Linear Rec.709"},"render":{"resolution":[4,4],"background":"#000000"},"nodes":["##).unwrap();
        for _ in 0..fillers {
            source.write_all(br##"{"type":"path","d":"M256 0h1v1h-1Z","fill":"#e62918"},"##).unwrap();
        }
        source.write_all(br##"{"type":"path","d":"M0 0h4v4H0Z","fill":"#ff000080"},{"type":"path","d":"M0 0h4v4H0Z","fill":"linear-gradient(90deg, blue, blue)"}]}"##).unwrap();
        source.flush().unwrap();
        let picture = |packed| {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_vork"));
            cmd.current_dir(&root).args(["render", "scene.json", "--at", "0", "--out", "still.png"]);
            if packed { cmd.env_remove("VORK_TEST_DISABLE_PATH_PACKING"); }
            else { cmd.env("VORK_TEST_DISABLE_PATH_PACKING", "1"); }
            let run = cmd.output().unwrap();
            assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
            fs::read(root.join("still.png")).unwrap()
        };
        assert_eq!(picture(false), picture(true), "{fillers} offscreen paths");
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a supported GPU, pinned Slang and VORK_GPU_TESTS=1"]
fn group_compositor_draws_one_local_picture_between_siblings() {
    use serde_json::json;
    assert_eq!(std::env::var("VORK_GPU_TESTS").as_deref(), Ok("1"));
    let root = std::env::temp_dir().join(format!("vork-group-compositor-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let mut scene = json!({
        "version":2, "composition":{"space":"2d"}, "render":{"resolution":[48,32]},
        "programs":{"copy":{"source":"struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { return compositor_sample(c.uv); }"}},
        "materials":{"copy":{"program":"copy"}},
        "nodes":[
            {"type":"path", "d":"M0 0H48V32H0Z","fill":"blue"},
            {"name":"group","translation":[4,2,0],"children":[
                {"type":"path","d":"M4 4H24V20H4Z","fill":"red"},
                {"type":"path","d":"M12 8H32V24H12Z","fill":"green"}
            ]},
            {"type":"path","d":"M0 12H48V16H0Z","fill":"white"}
        ]
    });
    let draw = |scene: &serde_json::Value| {
        fs::write(root.join("scene.json"), serde_json::to_vec(scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork"))
            .current_dir(&root).args(["render", "scene.json", "--at", "0", "--out", "still.png"])
            .output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        fs::read(root.join("still.png")).unwrap()
    };
    let inline = draw(&scene);
    scene["nodes"][1]["composition"] = json!({"space":"2d","compositor":["copy"]});
    assert!(draw(&scene) == inline, "identity changed the layered picture");

    // These programs have the same result at time zero. The rotated picture
    // used to depend on whether the program could generate pixels elsewhere.
    let mut rotated = scene.clone();
    rotated["render"]["resolution"] = json!([64, 48]);
    rotated["nodes"] = json!([{
        "name":"actor", "rotation":[0,0,0.20845989984609956,0.9780309147241483],
        "translation":[13,-3,0], "composition":{"space":"2d","compositor":["copy"]},
        "children":[
            {"type":"path","d":"M9 12h28v25h-28Z","fill":"#ffaa00"},
            {"type":"path","d":"M20 6h19v19h-19Z","fill":"#ffaa00"}
        ]
    }]);
    let rotated_copy = draw(&rotated);
    rotated["programs"]["copy"]["source"] = json!(
        "struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { if(c.time < -10000.) return float4(1.,0.,1.,1.); return compositor_sample(c.uv); }"
    );
    assert!(draw(&rotated) == rotated_copy, "equivalent graphs changed rotated coverage");

    let mut matte = scene.clone();
    matte["nodes"] = json!([
        {"name":"bank","scale":[0,1,1],"children":[{"name":"matte","children":[
            {"type":"path","d":"M4 4h8v8h-8Z","fill":"white"}]}]},
        {"type":"path","d":"M4 4h8v8h-8Z","fill":"blue","mask":"matte"}
    ]);
    let masked = draw(&matte);
    matte["nodes"][0]["children"][0]["composition"] = json!({"space":"2d","compositor":["copy"]});
    assert!(draw(&matte) == masked, "a named matte must use the consuming occurrence and its pixel grid");

    let mut chain = scene.clone();
    chain["render"]["resolution"] = json!([3840,2160]);
    let mut ink = json!({"type":"path","d":"M4 4h8v8h-8Z","fill":"red"});
    chain["nodes"] = json!([ink]);
    let aligned = draw(&chain);
    for depth in 0..32 {
        ink = json!({"name":format!("layer{depth}"), "composition":{"space":"2d","compositor":["copy"]}, "children":[ink]});
    }
    chain["nodes"] = json!([ink]);
    assert!(draw(&chain) == aligned, "repeated identity reads must preserve integer-aligned coverage");

    scene["nodes"][1].as_object_mut().unwrap().remove("composition");
    for child in scene["nodes"][1]["children"].as_array_mut().unwrap() {
        child["fill"] = json!("red");
    }
    let red = draw(&scene);
    assert!(red != inline);
    scene["nodes"][1]["children"][1]["fill"] = json!("green");
    scene["nodes"][1]["composition"] = json!({"space":"2d","compositor":["copy"]});
    scene["programs"]["copy"]["source"] = json!(
        "struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { float a=compositor_sample(c.uv).a; return float4(a,0.,0.,a); }"
    );
    assert!(draw(&scene) == red, "group graph changed sibling coverage or lost placement");
    fs::remove_dir_all(root).unwrap();
}

fn worker_group_scene() -> tempfile::TempDir {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let scene = json!({
        "version":2, "composition":{"space":"2d"}, "render":{"resolution":[64,48], "fps":12, "duration":1},
        "programs":{"tint":{"source":"struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { float a=compositor_sample(c.uv).a; return float4(a*c.time,0.,0.,a); }"}},
        "materials":{"tint":{"program":"tint"}},
        "nodes":[{"name":"a","composition":{"space":"2d","compositor":["tint"]},
                  "children":[{"type":"path","d":"M8 8H36V32H8Z","fill":"red"}]}]
    });
    fs::write(root.path().join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
    root
}

fn render_worker_group(root: &std::path::Path, output: &str, workers: &str, limit_memory: bool) -> (Vec<Vec<u8>>, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vork"));
    command.current_dir(root).env("VORK_CANVAS_WORKERS", workers).env_remove("VORK_CANVAS_MEMORY_BUDGET");
    if limit_memory { command.env("VORK_CANVAS_MEMORY_BUDGET", "0"); }
    let run = command.args(["render", "scene.json", "--out", output, "--diagnostics"]).output().unwrap();
    let log = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(run.status.success(), "{log}");
    let frames = (0..12).map(|frame| fs::read(root.join(output).join(format!("{frame:06}.png"))).unwrap()).collect();
    (frames, log)
}

#[test]
#[ignore = "requires a supported GPU, pinned Slang and VORK_GPU_TESTS=1"]
fn worker_group_slots_read_this_frames_publication() {
    assert_eq!(std::env::var("VORK_GPU_TESTS").as_deref(), Ok("1"));
    let root = worker_group_scene();
    let (worker, log) = render_worker_group(root.path(), "workers", "3", false);
    if !log.contains("worker completed frame") {
        let unavailable = log.contains("optional output ring unavailable")
            || log.contains("memory counters unavailable")
            || log.contains("memory reservation refused")
            || log.contains("thread unavailable")
            || log.lines().any(|line| line.contains("canvas concurrency: host admission") && line.ends_with("admitted=1"));
        assert!(unavailable, "the run never completed a replica frame or reported unavailable resources: {log}");
        eprintln!("SKIP optional worker coverage: replica resources unavailable\n{log}");
        return;
    }
    assert!(!log.contains("plan refresh"), "a new texture forced a coverage rebuild: {log}");
    let (serial, _) = render_worker_group(root.path(), "serial", "1", false);
    assert!(serial.windows(2).all(|frames| frames[0] != frames[1]));
    assert!(worker == serial, "a worker sampled a different frame's group");
}

#[test]
#[ignore = "requires a supported GPU, pinned Slang and VORK_GPU_TESTS=1"]
fn worker_group_slots_fall_back_with_no_replica_memory() {
    assert_eq!(std::env::var("VORK_GPU_TESTS").as_deref(), Ok("1"));
    let root = worker_group_scene();
    let (serial, _) = render_worker_group(root.path(), "serial", "1", false);
    let (constrained, log) = render_worker_group(root.path(), "constrained", "3", true);
    assert!(!log.contains("worker completed frame"), "{log}");
    assert!(serial.windows(2).all(|frames| frames[0] != frames[1]));
    assert!(constrained == serial, "serial fallback changed frame order or pixels");
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn file_image_paint_matches_solid_path_and_both_text_shapers() {
    use serde_json::json;
    let root = std::env::temp_dir().join(format!("vork-text-image-paint-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("green.png"), GREEN_PNG).unwrap();
    let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/world-type/fonts/Lato-Regular.ttf").canonicalize().unwrap();
    let mut scene = json!({
        "version":2, "composition":{"space":"2d"}, "render":{"resolution":[360,170],"background":"black"},
        "nodes":[
            {"type":"text","font":font,"font-size":48,"content":"office","fill":"#20ff20"},
            {"type":"text","font":font,"font-size":48,"content":"A\u{0301} e\u{0323}","translation":[0,55,0],"fill":"#20ff20"},
            {"type":"path","d":"M20 120H160V150H20Z","fill":"#20ff20"}
        ]
    });
    let render = |scene: &serde_json::Value| {
        fs::write(root.join("scene.json"), serde_json::to_vec(scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&root)
            .args(["render","scene.json","--out","still.png"]).output().unwrap();
        assert!(run.status.success(), "{}",String::from_utf8_lossy(&run.stderr));
        fs::read(root.join("still.png")).unwrap()
    };
    let solid = render(&scene);
    scene["images"] = json!({"plate":{"file":"green.png"}});
    scene["programs"] = json!({"sampled":{"source":"struct Inputs { Image image; }; float4 paint(PaintContext c, Inputs i) { return sample(i.image, c.uv, c); }"}});
    scene["materials"] = json!({"green":{"program":"sampled","inputs":{"image":{"image":"plate"}}}});
    for node in scene["nodes"].as_array_mut().unwrap() { node["fill"] = json!({"material":"green"}); }
    assert!(solid == render(&scene), "spatial image paint changed solid coverage");
    scene["programs"]["sampled"]["source"] = json!("struct Inputs { Image image; }; float4 paint(PaintContext c, Inputs i) { return sample(i.image, float2(0.5), c); }");
    assert!(solid == render(&scene), "run-uniform image paint changed solid coverage");
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn constant_paints_preserve_bitmap_overlap_edges_and_unaddressed_ligatures() {
    use serde_json::json;
    let root = std::env::temp_dir().join(format!("vork-bitmap-parity-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let fonts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/world-type/fonts");
    let latin = fonts.join("Lato-Regular.ttf");
    let mut scene = json!({
        "version": 2, "composition": {"space": "2d"},
        "render": {"resolution": [300, 260], "background": "transparent"},
        "nodes": [
            {"type": "text", "font": latin, "font-size": 54, "letter-spacing": -25,
             "translation": [12.3, 4.3, 0], "scale": [1.23, 1.33, 1],
             "content": [{"content": "A\u{301}", "fill": "#ff000080"},
                         {"content": "A\u{301}", "fill": "#0000ff80"},
                         {"content": "A\u{301}", "fill": "#ff000080"}]},
            {"type": "text", "font": latin, "font-size": 54, "translation": [12, 80, 0],
             "content": [{"content": "A\u{301}", "fill": "red"}, {"content": " MMM", "fill": "blue"}]},
            {"type": "text", "font": latin, "font-size": 54, "translation": [12, 140, 0],
             "fill": "red", "content": [{"content": "ffi"}, {"content": "X", "fill": "blue"}]},
            {"type": "text", "font": fonts.join("NotoSansDevanagari-Regular.ttf"), "font-size": 54,
             "translation": [12, 200, 0], "content": "हिन्दी", "fill": "red"}
        ]
    });
    let render = |scene: &serde_json::Value| {
        fs::write(root.join("scene.json"), serde_json::to_vec(scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&root)
            .args(["render", "scene.json", "--out", "still.png"]).output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        fs::read(root.join("still.png")).unwrap()
    };
    let solid = render(&scene);
    for (name, expr) in [
        ("halfRed", "float4(128,0,0,128)/255."),
        ("halfBlue", "float4(0,0,128,128)/255."),
        ("ink", "c.glyph_box.z-c.glyph_box.x < 50. ? float4(1,0,0,1) : float4(0,1,0,1)"),
        ("blue", "c.glyph_index < 32 ? float4(0,0,1,1) : float4(1,0,0,1)"),
        ("red", "float4(1,0,0,1)"),
    ] {
        let source = format!("struct Inputs {{}}; float4 paint(PaintContext c, Inputs i) {{ return {expr}; }}");
        scene["programs"][name] = json!({"source": source});
        scene["materials"][name] = json!({"program": name});
    }
    for (run, name) in ["halfRed", "halfBlue", "halfRed"].into_iter().enumerate() {
        scene["nodes"][0]["content"][run]["fill"] = json!({"material": name});
    }
    scene["nodes"][1]["content"][0]["fill"] = json!({"material": "ink"});
    scene["nodes"][2]["content"][1]["fill"] = json!({"material": "blue"});
    scene["nodes"][2]["stroke"] = json!({"material": "blue"});
    scene["nodes"][2]["stroke-width"] = json!(0);
    scene["nodes"][3]["fill"] = json!({"material": "red"});
    assert!(solid == render(&scene), "painted text diverged from its native coverage");
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn bitmap_paint_errors_precede_mask_clip_filter_and_opacity() {
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("vork-text-clip-error-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/world-type/fonts/Lato-Regular.ttf");
    let mut scene = json!({
        "version": 2, "composition": {"space":"2d"},
        "render": {"resolution":[540,145],"background":"transparent"},
        "nodes":[{"type":"path","name":"area","d":"M0 0H14V120H0Z","fill":"white"},
                 {"type":"text","name":"title","font":font,"font-size":54,"translation":[12.3,4.3,0],
                  "content":[{"content":"A\u{301}","fill":{"material":"ink"}},{"content":"MM","fill":"blue"}]}],
        "programs":{"test":{"source":"struct Inputs {}; float4 paint(PaintContext c, Inputs i) { float dx=abs(ddx_fine(c.position.x)); float a=c.position.x<25. ? 1. : sqrt(24.-c.position.x); return float4(dx*a,0,0,a); }"}},
        "materials":{"ink":{"program":"test"}}
    });
    for (reference, kind) in [("clip-path","alpha"), ("mask","alpha"), ("mask","luminance")] {
        scene["nodes"][0]["mask-type"] = json!(kind);
        scene["nodes"][1][reference] = json!("area");
        for (edge, filter, opacity) in [
            (14, "none", 0.), (32, "none", 1.), (14, "blur(8px)", 1.),
            (14, "drop-shadow(-25px 0px 0px red)", 1.),
            (14, "drop-shadow(60px 0px 0px red)", 1.),
        ] {
            scene["nodes"][1]["opacity"] = json!(opacity);
            scene["nodes"][1]["filter"] = json!(filter);
            scene["nodes"][0]["d"] = json!(format!("M0 0H{edge}V120H0Z"));
            fs::write(dir.join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
            let run = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&dir)
                .args(["render","scene.json","--out","frame.png"]).output().unwrap();
            let stderr = String::from_utf8_lossy(&run.stderr);
            assert_eq!(run.status.code(), Some(3), "{reference} {kind} {edge} {filter}: {stderr}");
            assert!(stderr.contains("non-finite") && stderr.contains("title") && stderr.contains("test"), "{stderr}");
        }
        scene["nodes"][1].as_object_mut().unwrap().remove(reference);
    }
    for field in ["fill", "stroke"] {
        let mut path = json!({"type":"path", "name":"ink-region", "d":"M0 0H110V110H0Z", "fill":"none"});
        path[field] = json!({"material":"ink"});
        path[format!("{field}-opacity")] = json!(0);
        if field == "stroke" { path["stroke-width"] = json!(5); }
        // All non-finite samples lie under the later opaque path.
        scene["nodes"] = json!([path, {"type":"path","d":"M25 0H120V120H25Z","fill":"blue"}]);
        fs::write(dir.join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&dir)
            .args(["render","scene.json","--out","frame.png"]).output().unwrap();
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(3), "{field} at zero opacity: {stderr}");
        assert!(stderr.contains("non-finite") && stderr.contains("ink-region") && stderr.contains("test"), "{stderr}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn text_retains_finite_associated_light_at_tiny_alpha() {
    use serde_json::json;
    let root = std::env::temp_dir().join(format!("vork-text-light-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let fonts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/world-type/fonts");
    for (text, font) in [("M", "Lato-Regular.ttf"), ("א", "NotoSansHebrew-Regular.ttf")] {
        let mut scene = json!({"version":2,"composition":{"space":"2d","color_space":"Linear Rec.709"},
            "render":{"resolution":[120,100],"background":"black"},
            "nodes":[{"type":"text","content":text,"font":fonts.join(font),"font-size":78,
                      "translation":[20,0,0],"fill":{"material":"mat"}}],
            "programs":{"ink":{"source":"struct Inputs {float a;};float4 paint(PaintContext c, Inputs i){return float4(1,0,0,i.a);}"}},
            "materials":{"mat":{"program":"ink","inputs":{"a":1}}}});
        for space in ["sRGB", "Linear Rec.709"] {
            scene["composition"]["color_space"] = json!(space);
            let mut frames = Vec::new();
            for alpha in [1., 0.000001, 0.] {
                scene["materials"]["mat"]["inputs"]["a"] = json!(alpha);
                fs::write(root.join("scene.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
                let result = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&root)
                    .args(["render", "scene.json", "--out", "picture.png"]).output().unwrap();
                assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
                frames.push(fs::read(root.join("picture.png")).unwrap());
            }
            assert!(frames.iter().all(|frame| frame == &frames[0]), "finite light changed with alpha on {text} in {space}");
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn bitmap_source_over_uses_the_canvas_encoding_for_every_brush() {
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("vork-working-text-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/world-type/fonts/Lato-Regular.ttf");
    let render = |scene: &serde_json::Value| {
        fs::write(dir.join("scene.json"), serde_json::to_vec(scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&dir)
            .args(["render", "scene.json", "--out", "frame.png"]).output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        fs::read(dir.join("frame.png")).unwrap()
    };
    // Shared source vectors for both native Swash and the span compositor.
    // The same three primaries in linear Rec.709 also have the same codes in sRGB.
    let colors = [("#ff000068", [255,0,0,104]), ("#00ff0080", [0,255,0,128]), ("#0000ffaa", [0,0,255,170])];
    for space in ["sRGB", "Linear Rec.709"] {
        let mut scene = json!({
            "version":2, "composition":{"space":"2d","color_space":space},
            "render":{"resolution":[256,110],"background":"transparent"},
            "nodes":[{"type":"text","font":font,"font-size":54,"letter-spacing":-37,
                      "translation":[12.3,4.3,0],"scale":[1.23,1.33,1],"opacity":0.6,
                      "content":colors.map(|(css,_)| json!({"content":"A\u{301}","fill":css}))}]
        });
        let solid = render(&scene);
        scene["programs"] = json!({"ink":{"source":"struct Inputs { float4 c; }; float4 paint(PaintContext ctx, Inputs i) { return float4(i.c.rgb*i.c.a,i.c.a); }"}});
        for (i, (_, values)) in colors.into_iter().enumerate() {
            let name = format!("m{i}");
            scene["materials"][&name] = json!({"program":"ink","inputs":{"c":values.map(|v| f64::from(v)/255.)}});
            scene["nodes"][0]["content"][i]["fill"] = json!({"material":name});
        }
        assert!(solid == render(&scene), "different native and painted source-over in {space}");

        scene["nodes"][0]["content"][2]["fill"] = json!({"material":"m0"});
        let repeated = render(&scene);
        for i in 0..3 {
            scene["nodes"][0]["content"][i]["fill"] = json!(colors[i % 2].0);
        }
        assert!(repeated == render(&scene), "repeated CPU/GPU run in {space}");

        // The fixed brush shares the native bitmap with the surrounding runs.
        scene["nodes"][0]["content"][0]["fill"] = json!({"material":"m0"});
        scene["nodes"][0]["content"][1]["fill"] = json!("linear-gradient(#00ff0080, #00ff0080)");
        scene["nodes"][0]["content"][2]["fill"] = json!({"material":"m0"});
        let shared = render(&scene);
        assert!(shared == repeated, "fixed brush changed the filtered run overlap in {space}");
        scene["materials"]["alias"] = scene["materials"]["m0"].clone();
        scene["nodes"][0]["content"][2]["fill"] = json!({"material":"alias"});
        assert!(shared == render(&scene), "gradient reordered a repeated material in {space}");
        for outer in [0, 2] {
            scene["nodes"][0]["content"][outer]["fill"] = json!(colors[0].0);
        }
        assert!(shared == render(&scene), "gradient changed native solid glyph coverage in {space}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn paint_samples_use_picture_coverage_and_bitmap_source_centres() {
    use serde_json::json;
    let root = std::env::temp_dir().join(format!("vork-paint-grids-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let render = |scene: &serde_json::Value, expected| {
        fs::write(root.join("scene.json"), serde_json::to_vec(scene).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&root)
            .args(["render", "scene.json", "--out", "still.png"]).output().unwrap();
        let log = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(expected), "{log}");
        if expected == 3 {
            assert!(log.contains("non-finite") && log.contains("tested") && log.contains(r#"path "g""#) && log.contains(").fill"), "{log}");
            return Vec::new();
        }
        fs::read(root.join("still.png")).unwrap()
    };
    let mut doc = json!({
        "version":2,"composition":{"space":"2d","color_space":"sRGB"},
        "render":{"resolution":[120,100],"background":"transparent"},
        "nodes":[{"type":"path","name":"g","d":"M8 8H75V85H8Z","fill":{"material":"ink"},
                  "translation":[0.375,0.375,0],"scale":[1.25,1.25,1]}],
        "programs":{"tested":{"source":"struct Inputs {float x;}; float4 paint(PaintContext c, Inputs i) {
            return abs(frac(c.position.x*1.25+0.375)-0.5)<0.015 ? float4(sqrt(i.x),0,0,1) : float4(0,1,0,1); }"}},
        "materials":{"ink":{"program":"tested","inputs":{"x":-1}}}
    });
    render(&doc, 3);
    doc["nodes"].as_array_mut().unwrap().push(json!({"type":"path","d":"M0 0H115V96H0Z","fill":"blue","mask":"g"}));
    render(&doc, 3);
    let fonts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/world-type/fonts");
    doc["render"]["resolution"] = json!([256,110]);
    doc["nodes"] = json!([{"type":"text","name":"g","width":84,"direction":"ltr","font-size":96,"content":"א",
        "font":[fonts.join("Lato-Regular.ttf"),fonts.join("NotoSansHebrew-Regular.ttf")]}]);
    for offset in [0.25, 0.5] {
        doc["nodes"][0]["translation"] = json!([20.+offset,5,0]);
        doc["nodes"][0]["fill"] = json!("linear-gradient(90deg,red 25%,blue 25%)");
        let fixed = render(&doc, 0);
        doc["nodes"][0]["fill"] = json!({"material":"ink"});
        for check in ["", "if (abs(ddx_fine(c.position.x)-1.)>0.001) return float4(0,1,0,1);"] {
            doc["programs"]["tested"]["source"] = json!(format!(
                "struct Inputs {{float x;}}; float4 paint(PaintContext c, Inputs i) {{
                    {check} return c.uv.x<=0.25 ? float4(1,0,0,1) : float4(0,0,1,1); }}"
            ));
            assert!(render(&doc, 0) == fixed, "bitmap brush at offset {offset} with {check}");
        }
    }
    // Source texels can enter a branch skipped by every picture centre.
    // Repeat a derivative instruction dynamically on that branch.
    doc["nodes"][0]["translation"] = json!([20,0,0]);
    doc["materials"]["ink"]["inputs"]["x"] = json!(2);
    let source = |operand: &str| format!("struct Inputs {{float x;}}; float4 paint(PaintContext c, Inputs i) {{
        float green=0.; if (abs(frac(c.position.x+.125)-.625)>=.22) {{
            for (int k=1; k<=int(i.x); ++k) {{ green+={operand}; }}
        }} return float4(1.-green/3.,green/3.,0,1); }}");
    doc["programs"]["tested"]["source"] = json!(source("float(k)"));
    let explicit = render(&doc, 0);
    doc["programs"]["tested"]["source"] = json!(source("ddx_fine(c.position.x*float(k))"));
    assert!(render(&doc, 0) == explicit, "derivative inside a texel-only branch and loop");
    doc["programs"]["tested"]["source"] = json!("struct Inputs {float x;}; float4 paint(PaintContext c, Inputs i) {return float4(100.,0.,0.,1e-37);}");
    render(&doc, 0);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a GPU and the pinned Slang compiler"]
fn bitmap_filters_associated_channels_and_preserves_an_affine_derivative() {
    use serde_json::json;

    let root = std::env::temp_dir().join(format!("vork-bitmap-sampling-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/world-type/fonts/NotoSansHebrew-Regular.ttf");
    let mut scene = json!({
        "version": 2, "composition": {"space": "2d", "color_space": "sRGB"},
        "render": {"resolution": [120,100], "background": "black"},
        "nodes": [{"name": "parent", "translation": [20.5,0,0], "children": [
            {"name": "letter", "type": "text", "font": font, "content": "א", "font-size": 78,
             "width": 84, "fill": {"material": "ink"}}
        ]}],
        "materials": {"ink": {"program": "tested", "inputs": {"x": 1}}}
    });
    let render = |doc: &mut serde_json::Value, result: &str| {
        doc["programs"]["tested"]["source"] = json!(format!(
            "struct Inputs {{float x;}}; float4 paint(PaintContext c, Inputs i) {{ {result} }}"
        ));
        fs::write(root.join("scene.json"), serde_json::to_vec(doc).unwrap()).unwrap();
        let frame = Command::new(env!("CARGO_BIN_EXE_vork")).current_dir(&root)
            .args(["render", "scene.json", "--out", "picture.png"]).output().unwrap();
        assert!(frame.status.success(), "{}", String::from_utf8_lossy(&frame.stderr));
        let pixels = Command::new("ffmpeg").current_dir(&root)
            .args(["-v", "error", "-i", "picture.png", "-threads", "1", "-f", "rawvideo",
                   "-pix_fmt", "rgba", "pipe:1"]).output().unwrap();
        assert!(pixels.status.success(), "{}", String::from_utf8_lossy(&pixels.stderr));
        assert_eq!(pixels.stdout.len(), 120 * 100 * 4);
        pixels.stdout
    };
    let uniform = render(&mut scene, "return float4(.25,0,0,.125);");
    let striped = render(&mut scene, "return float4(.25,step(.5,frac(c.position.x*.5)),0,.125);");
    let mut pairs = uniform.chunks_exact(4).zip(striped.chunks_exact(4));
    assert!(pairs.clone().any(|(a,b)| a[1] != b[1]));
    assert!(pairs.all(|(a,b)| a[0] == b[0] && a[3] == b[3]),
        "changing green changed filtered red or opacity");

    scene["render"]["background"] = json!("transparent");
    scene["nodes"][0]["translation"] = json!([16,0,0]);
    scene["nodes"][0]["scale"] = json!([1.5,1,1]);
    let reference = render(&mut scene, "float g=2./3.; return float4(g,1.-g,0,1);");
    let derived = render(&mut scene, "float g=ddx_fine(c.position.x); return float4(g,1.-g,0,1);");
    assert!(reference == derived, "an affine brush's derivative varied across the source grid");
    fs::remove_dir_all(root).unwrap();
}
