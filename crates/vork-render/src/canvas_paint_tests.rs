    use super::*;

    #[test]
    fn partial_word_paint_uses_each_runs_fill_and_stroke() -> Result<()> {
        use serde_json::json;
        let scene = Scene::from_json(&serde_json::to_vec(&json!({
            "version":2, "composition":{"space":"2d"},
            "nodes":[{"name":"title","type":"text","font-size":80,"stroke-width":4,
                "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                "content":[{"content":"H","fill":"red","stroke":"blue"},
                           {"content":"H","fill":"blue","stroke":"red"}]}]
        }))?)?;
        let doc = Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))?;
        let text = doc.text_item(&doc.items[0]).unwrap();
        let red = [1., 0., 0., 1.];
        let blue = [0., 0., 1., 1.];
        for (weight, expected) in [
            (0., [red, blue]),
            (0.5, [[1., 0.5, 0.5, 1.], [0.5, 0.5, 1., 1.]]),
            (1., [[1.; 4]; 2]),
        ] {
            let mut units = UnitValues::default();
            let piece = units.write((TextUnit::Words, 0));
            let white = Arc::new(crate::animation::style::StyleValue::Paint(
                crate::animation::style::Paint::Color([1.; 4])));
            piece.fill.push(UnitPaint::Css(white.clone(), weight));
            piece.stroke.push(UnitPaint::Css(white, weight));
            let (fills, strokes) = doc.unit_paints(text, &units)?;
            assert_eq!(fills.iter().map(|p| p.colour().unwrap()).collect::<Vec<_>>(), expected);
            assert_eq!(strokes.iter().map(|p| p.colour().unwrap()).collect::<Vec<_>>(), [expected[1], expected[0]]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn tapered_stroke_has_no_line_across_its_butt_end() -> Result<()> {
        let root = tempfile::tempdir()?;
        let scene = root.path().join("scene.json");
        let output = root.path().join("output.png");
        std::fs::write(&scene, serde_json::to_vec(&serde_json::json!({
            "version": 2,
            "composition": {"space": "2d"},
            "render": {"resolution": [400, 300], "background": "#ffffff"},
            "programs": {"taper": {"source": r#"
                struct Inputs { float k = 1.0; };
                float4 paint(PaintContext c, Inputs i) {
                    float s = saturate(c.stroke_uv.x);
                    float w = 1.0 - s;
                    float d = abs(c.stroke_uv.y - 0.5) * 2.0 - w;
                    float a = 1.0 - smoothstep(-0.02, 0.02, d);
                    return float4(0, 0, 0, a);
                }"#}},
            "nodes": [{
                "type": "path", "d": "M260 30 L300 250",
                "fill": "none", "stroke-width": 80,
                "stroke": {"material": {"program": "taper"}}
            }]
        }))?)?;
        crate::shot::Shot {
            scene,
            out: vec![output.clone().into()],
            ..Default::default()
        }.render()?;
        let image = image::open(output)?.to_rgb8();
        assert!(image.get_pixel(285, 130)[0] < 8, "the stroke body must render");
        // Sample a patch across the end several pixels away from the tip.
        // If covering samples wrap to zero, they paint outside the taper.
        for y in 237..253 {
            for x in 312..345 {
                assert!(image.get_pixel(x, y)[0] > 250, "stray ink at ({x}, {y})");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn image_material_reads_the_drawing_scopes_working_space() -> Result<()> {
        use serde_json::json;

        let temp = tempfile::tempdir()?;
        let scene = temp.path().join("scene.json");
        let output = temp.path().join("frame.png");
        let font = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vork-std/tests/fonts/LiberationSans-Regular.ttf");
        std::fs::copy(font, temp.path().join("font.ttf"))?;
        let arabic = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vork-std/tests/fonts/NotoSansArabic-Regular.ttf");
        std::fs::copy(arabic, temp.path().join("arabic.ttf"))?;
        image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 128, 255]))
            .save(temp.path().join("plate.png"))?;

        for (root, child) in [("sRGB", "Linear Rec.709"), ("Linear Rec.709", "sRGB")] {
            std::fs::write(&scene, serde_json::to_vec(&json!({
                "version": 2, "composition": {"space": "2d", "color_space": root},
                "render": {"resolution": [400, 110], "background": "black"},
                "images": {"plate": {"file": "plate.png", "color_space": "sRGB"}},
                "programs": {
                    "paint": {"source": "struct Inputs { Image plate; }; float4 paint(PaintContext c, Inputs i) { return sample(i.plate, c.uv, c); }"},
                    "copy": {"source": "struct Inputs {}; float4 composite(CompositeContext c, Inputs i) { return compositor_sample(c.uv); }"}
                },
                "materials": {
                    "sample": {"program": "paint", "inputs": {"plate": {"image": "plate"}}},
                    "copy": {"program": "copy"}
                },
                "nodes": [
                    {"name": "child", "composition": {"space": "2d", "color_space": child, "compositor": ["copy"]},
                     "children": [
                        {"type": "path", "d": "M0 0H16V16H0Z", "fill": {"material": "sample"}},
                        {"type": "path", "d": "M16 0H32V16H16Z", "fill": {"image": "plate", "fit": "fill"}},
                        {"type": "path", "d": "M0 36H32", "fill": "none", "stroke": {"material": "sample"}, "stroke-width": 8},
                        {"type": "text", "font": "font.ttf", "font-size": 36, "content": "H",
                         "translation": [32, 0, 0], "fill": {"material": "sample"}},
                        {"type": "text", "font": "arabic.ttf", "font-size": 80, "content": "مرحبا", "direction": "rtl",
                         "translation": [96, 0, 0], "fill": {"image": "plate", "fit": "fill"}}
                    ]},
                    {"type": "path", "d": "M64 0H96V16H64Z", "fill": {"material": "sample"}}
                ]
            }))?)?;
            crate::shot::Shot { scene: scene.clone(), out: vec![output.clone().into()], ..Default::default() }.render()?;
            let pixels = image::open(&output)?.to_rgb8();
            for (x, y) in [(8, 8), (24, 8), (16, 36), (80, 8)] {
                let pixel = pixels.get_pixel(x, y);
                assert!(pixel.0.iter().all(|v| v.abs_diff(128) <= 1), "{root} / {child} at ({x}, {y}): {pixel:?}");
            }
            for (range, kind) in [(32..64, "programmed"), (96..400, "bitmap brush")] {
                let glyph = pixels.enumerate_pixels().filter(|(x, _, _)| range.contains(x))
                    .map(|(_, _, pixel)| pixel[0]).max().unwrap();
                assert!(glyph.abs_diff(128) <= 1, "{root} / {child} {kind} glyph reached {glyph}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn kept_material_edit_adopts_reordered_image_slots() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let root = tempfile::tempdir()?;
        let base = root.path();
        let red = base.join("red.png");
        let blue = base.join("blue.png");
        image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 0, 0, 255])).save(&red)?;
        image::RgbaImage::from_pixel(8, 4, image::Rgba([0, 0, 255, 255])).save(&blue)?;
        let scene = |first, second| -> Result<Arc<Scene>> {
            Ok(Arc::new(Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version": 2, "composition": {"space": "2d"}, "render": {"resolution": [16, 8]},
                "images": {"red": {"file": "red.png"}, "blue": {"file": "blue.png"}},
                "programs": {"p": {"source": "struct Inputs { Image plate; }; float4 paint(PaintContext c, Inputs i) { return sample(i.plate, float2(0.5,0.5), c); }"}},
                "materials": {
                    "left": {"program": "p", "inputs": {"plate": {"image": first}}},
                    "right": {"program": "p", "inputs": {"plate": {"image": second}}}
                },
                "nodes": [
                    {"name":"l", "type":"path", "d":"M0 0H8V8H0Z", "fill":{"material":"left"}},
                    {"name":"r", "type":"path", "d":"M8 0H16V8H8Z", "fill":{"material":"right"}}
                ]
            }))?)?))
        };
        let opened = crate::footage::Opened::default();
        let call = LookOverrides::new(&Default::default(), None);
        let mut kept = Kept::prepare(&renderer, scene("red", "blue")?, base, call, Default::default(), &opened)?;
        let widths = |document: &Document| -> Result<Vec<u32>> {
            document.frame(&vork_time::Request::Numeric(0.))?.paint_images.slots(document.working()).iter()
                .map(|slot| Ok(slot.frame.view(&renderer.device, &renderer.queue)?.texture().width())).collect()
        };
        assert_eq!(widths(&kept.document)?, [4, 8]);
        let id = kept.document.id;
        let paths = ["left", "right"].map(|name| serde_json::json!(["materials", name, "inputs", "plate", "image"]));
        assert!(kept.revise(&renderer, scene("blue", "red")?, base, call, &opened.next(),
            &BTreeSet::from([red.as_path(), blue.as_path()]), &paths, None)?);
        assert_eq!(kept.document.id, id, "material-only shortcut keeps the evaluated document");
        assert_eq!(widths(&kept.document)?, [8, 4]);
        assert_eq!(widths(&kept.document)?, [8, 4]);
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn retained_material_sees_the_new_image_frame() -> Result<()> {
        let root = tempfile::tempdir()?;
        let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        for (ordinal, color) in colors.iter().enumerate() {
            image::RgbaImage::from_pixel(8, 8, image::Rgba(*color))
                .save(root.path().join(format!("source{ordinal:02}.png")))?;
        }
        let scene = root.path().join("scene.json");
        let output = root.path().join("pictures");
        std::fs::write(&scene, serde_json::to_vec(&serde_json::json!({
            "version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [16, 16], "fps": 3, "duration": 1},
            "images": {"plate": {"file": "source%02d.png"}},
            "programs": {"paint": {"source": "struct Inputs { Image plate; }; float4 paint(PaintContext c, Inputs i) { return sample(i.plate, float2(0.5, 0.5), c); }"}},
            "materials": {"ink": {"program": "paint", "inputs": {"plate": {"image": "plate"}}}},
            "nodes": [{"type": "path", "d": "M0 0H16V16H0Z", "fill": {"material": "ink"}}]
        }))?)?;
        crate::shot::Shot {
            scene, out: vec![output.clone().into()], frame_start: Some(0), frame_end: Some(2),
            ..Default::default()
        }.render()?;
        for (ordinal, color) in colors.iter().enumerate() {
            let picture = image::open(output.join(format!("{ordinal:06}.png")))?.to_rgba8();
            assert_eq!(picture.get_pixel(8, 8).0, *color, "material frame {ordinal}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn canvas_image_sampler_uses_source_texels() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-canvas-sampler-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let palette = [
            image::Rgba([255, 0, 0, 255]), image::Rgba([0, 255, 255, 255]),
            image::Rgba([0, 0, 255, 255]), image::Rgba([255, 255, 0, 255]),
        ];
        let source = image::RgbaImage::from_fn(7, 5, |x, y| palette[((x + 3 * y) % 4) as usize]);
        source.save(root.join("source.png"))?;
        // One frame shares a decoded still among four different sampler states. The
        // small source exercises the renderer's normal still-image preparation.
        let scene = root.join("scene.json");
        let png = root.join("output.png");
        std::fs::write(&scene, serde_json::to_vec(&serde_json::json!({
            "version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [29, 27]},
            "images": {
                "nearest": {"file": "source.png", "mag_filter": "nearest"},
                "wrap": {"file": "source.png", "mag_filter": "nearest",
                    "wrap_s": "mirrored_repeat", "wrap_t": "clamp_to_edge"},
                "mip": {"file": "source.png", "mag_filter": "nearest", "min_filter": "linear_mipmap_nearest"},
                "base": {"file": "source.png", "mag_filter": "nearest", "min_filter": "nearest"}
            },
            "nodes": [
                {"type": "path", "d": "M3 2H10V7H3Z", "fill": {"image": "nearest", "fit": "fill"}},
                {"type": "path", "d": "M12 2H26V12H12Z", "fill": {"image": "nearest", "fit": "fill"}},
                {"type": "path", "d": "M3 13H17V23H3Z", "fill": {"image": "wrap"}},
                {"type": "path", "d": "M3 25H4V26H3Z", "fill": {"image": "mip", "fit": "fill"}},
                {"type": "path", "d": "M5 25H6V26H5Z", "fill": {"image": "base", "fit": "fill"}}
            ]
        }))?)?;
        drop(crate::shot::Shot {
            scene, out: vec![png.clone().into()], at: Some("0".parse()?), ..Default::default()
        }.render()?);
        let picture = image::open(png)?.to_rgba8();
        for (origin, scale) in [([3, 2], 1), ([12, 2], 2)] {
            for y in 0..source.height() * scale {
                for x in 0..source.width() * scale {
                    assert_eq!(picture.get_pixel(origin[0] + x, origin[1] + y),
                        source.get_pixel(x / scale, y / scale), "scale {scale}, pixel {x},{y}");
                }
            }
        }
        for y in 0..10 {
            for x in 0..14 {
                let u = x.min(13 - x);
                assert_eq!(picture.get_pixel(3 + x, 13 + y), source.get_pixel(u, y.min(4)),
                    "mirrored S and clamped T at {x},{y}");
            }
        }
        assert!(!palette.contains(picture.get_pixel(3, 25)), "mip blends the palette");
        assert_eq!(picture.get_pixel(5, 25), source.get_pixel(3, 2), "base mip centre");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn scrolling_rich_text_through_path_clips_plans_without_refusal() -> Result<()> {
        // Reduced from the author-trial feed: nested scrolling rows, rich
        // spans, and an SVG clip whose bounds do not begin at the origin.
        for path in ["M0 80 h960 v460 h-960 Z", "M0 80 H960 L0 540 Z"] {
            let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version":2, "composition":{"space":"2d"},
                "render":{"resolution":[960,540], "duration":4},
                "nodes":[
                    {"type":"path", "name":"feed-clip", "d":path, "fill":"white"},
                    {"name":"feed", "clip-path":"feed-clip", "children":[
                        {"name":"scroll", "children":[
                            {"name":"row", "children":[
                                {"type":"text", "content":[{"content":"starred "}, {"content":"codehike"}],
                                    "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                                    "font-size":16, "translation":[108,49,0], "fill":"black"}
                            ]}
                        ]}
                    ]}
                ],
                "animation":[{"tracks":[{"path":["nodes","scroll","translation"],
                    "keys":[[0,[0,-100,0]],[1,[0,50,0]],[2.9,[0,490,0]],[3,[0,50,0]]]}]}]
            }))?)?;
            let doc = Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))?;
            for time in [2.9, 1., 0., 3., 2.9] {
                let frame = doc.snapshot(&vork_time::Request::Numeric(time))?;
                doc.plan_snapshot(&frame, &[]).with_context(|| format!("clip {path}, time {time}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn text_paints_and_geometry_clips_use_the_host_layout() -> Result<()> {
        for fill in ["none", "linear-gradient(to right, red, blue)", "conic-gradient(red, blue)"] {
            let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version": 2, "composition": {"space": "2d"},
                "render": {"resolution": [512, 256]},
                "nodes": [
                    {"type": "path", "d": "M0 0H512V256H0Z", "fill": "lime", "clip-path": "title"},
                    {"type": "text", "name": "title", "content": "AB", "font-size": 80,
                        "font": "../vork-std/tests/fonts/LiberationSans-Regular.ttf", "fill": fill,
                        "stroke": "red", "stroke-width": 8, "opacity": 0.2},
                    {"type":"text", "name":"other", "content":"AB", "font-size":80,
                        "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf", "fill":"blue"}
                ],
                "animation": [{"tracks": [
                    {"path": ["nodes", "title", "glyphs", 1, "translation"], "keys": [[0, [300, 0, 0]]]},
                    {"path": ["nodes", "title", "glyphs", 1, "opacity"], "keys": [[0, 0.4]]},
                    {"path": ["nodes", "other", "glyphs", 1, "translation"], "keys": [[0, [-50, 0, 0]]]},
                    {"path": ["nodes", "other", "glyphs", 1, "fill"], "keys": [[0, "green"]]}
                ]}]
            }))?)?;
            let document = Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))?;
            let frame = document.snapshot(&vork_time::Request::Numeric(0.))?;
            let clip = &frame.draws[1][frame.values[1].texts];
            assert_eq!(clip.spec.unit_transforms[1].off, [300., 0.]);
            assert_eq!(clip.spec.fill_override.as_deref(), Some("white"));
            assert!(clip.spec.stroke_color.is_none());
            assert!(clip.spec.unit_transforms.iter().all(|x| x.opacity == 1.));
            let plan = document.plan_snapshot(&frame, &[])?;
            assert!(plan.masks.iter().any(|mask| mask.size[0] > 300.), "moved glyphs must extend the capture beyond the layout box");
        }
        Ok(())
    }

    #[test]
    fn fractional_text_unit_opacity_composes_fill_and_stroke() -> Result<()> {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"));
        for level in ["glyphs", "words", "lines"] {
            for content in [serde_json::json!("I"), serde_json::json!([
                {"content":"A", "stroke":"red"}, {"content":"B", "stroke":"blue"}
            ])] {
                for opacity in [0., 0.5, 1.] {
                    let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                        "version":2, "composition":{"space":"2d"},
                        "nodes":[{"type":"text", "name":"title", "content":content,
                            "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                            "fill":"black", "stroke":"black", "stroke-width":10}],
                        "animation":[{"tracks":[{"path":["nodes","title",level,0,"opacity"],
                            "keys":[[0,opacity]]}]}]
                    }))?)?;
                    let doc = Document::new(&scene, base)?;
                    let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
                    assert_eq!(!frame.values[0].text_composition.is_empty(), opacity == 0.5);
                    if opacity == 0.5 {
                        use crate::canvas_draw::TextPart;
                        let TextPart::Group { opacity, children } = &frame.values[0].text_composition[0] else {
                            panic!("the faded {level} must compose as a group");
                        };
                        assert_eq!(*opacity, 0.5);
                        assert!(!children.is_empty());
                        assert!(frame.batches().flat_map(|d| d.spec.unit_transforms.iter())
                            .all(|x| x.opacity == 0. || x.opacity == 1.));
                        let nodes: Vec<_> = doc.items.iter().map(|item| &item.node).collect();
                        let document = crate::canvas_draw::document(&doc.page, &nodes, &frame.values)?;
                        assert!(document["nodes"].as_array().unwrap().iter().any(|node|
                            node["type"] == "group" && node["opacity"] == 0.5));
                        doc.plan_snapshot(&frame, &[])?;
                    }
                }
            }
        }
        for (fill, stroke, width) in [("black", "none", 10), ("none", "black", 10), ("black", "black", 0),
            ("transparent", "black", 10), ("black", "transparent", 10)] {
            let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version":2, "composition":{"space":"2d"},
                "nodes":[{"type":"text", "name":"title", "content":"I",
                    "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                    "fill":fill, "stroke":stroke, "stroke-width":width}],
                "animation":[{"tracks":[{"path":["nodes","title","glyphs",0,"opacity"],"keys":[[0,0.5]]}]}]
            }))?)?;
            assert!(Document::new(&scene, base)?.snapshot(&vork_time::Request::Numeric(0.))?.values[0].text_composition.is_empty());
        }
        Ok(())
    }

    #[test]
    fn equal_text_unit_opacities_keep_independent_pictures() -> Result<()> {
        use crate::canvas_draw::TextPart;
        for (level, content) in [("glyphs", "HH"), ("words", "H H"), ("lines", "H H")] {
            let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version":2, "composition":{"space":"2d"},
                "nodes":[{"type":"text", "name":"title", "content":content,
                    "white-space":"pre-line", "font-size":100,
                    "width":if level == "lines" { Some(100) } else { None::<u32> },
                    "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                    "fill":"white", "stroke":"white", "stroke-width":4}],
                "animation":[{"tracks":[
                    {"path":["nodes","title",level,0,"opacity"], "keys":[[0,0.5]]},
                    {"path":["nodes","title",level,1,"opacity"], "keys":[[0,0.5]]},
                    {"path":["nodes","title",level,1,"translation"],
                        "keys":[[0,if level == "lines" { [0,-115,0] } else { [-70,0,0] }]]}
                ]}]
            }))?)?;
            let doc = Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))?;
            let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
            let groups: Vec<_> = frame.values[0].text_composition.iter().filter_map(|part| {
                if let TextPart::Group { opacity, children } = part { Some((*opacity, children)) } else { None }
            }).collect();
            // Two overlapping solid pictures at 0.5 must source-over to 0.75, not 0.5.
            assert_eq!(groups.len(), 2, "separately faded {level} need independent pictures");
            for (opacity, children) in groups {
                assert_eq!(opacity, 0.5);
                assert!(!children.is_empty());
            }
            doc.plan_snapshot(&frame, &[])?;
        }
        Ok(())
    }

    #[test]
    fn nested_text_opacity_and_seeks_keep_composition() -> Result<()> {
        use crate::canvas_draw::TextPart;
        let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version":2, "composition":{"space":"2d"},
            "nodes":[{"type":"text", "name":"title", "content":"AB CD", "font-size":80,
                "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                "fill":"white", "stroke":"black", "stroke-width":8},
                {"type":"text", "name":"steady", "content":"AB CD", "font-size":80,
                    "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
                    "fill":"blue", "stroke":"red", "stroke-width":4}],
            "animation":[{"tracks":[
                {"path":["nodes","steady","glyphs",0,"translation"], "keys":[[0,[25,0,0]]]},
                {"path":["nodes","steady","words",0,"opacity"], "keys":[[0,0.8]]},
                {"path":["nodes","title","glyphs",0,"translation"], "keys":[[0,[0,0,0]],[1,[10,0,0]]]},
                {"path":["nodes","title","lines",0,"opacity"], "keys":[[0,0.5],[1,1]]},
                {"path":["nodes","title","words",0,"opacity"], "keys":[[0,0.4],[1,1]]},
                {"path":["nodes","title","glyphs",0,"opacity"], "keys":[[0,0.3],[1,1]]},
                {"path":["nodes","title","glyphs",1,"fill"], "keys":[[0,"red"]]},
                {"path":["nodes","title","glyphs",1,"stroke"], "keys":[[0,"blue"]]}
            ]}]
        }))?)?;
        let doc = Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))?;
        let nodes: Vec<_> = doc.items.iter().map(|item| &item.node).collect();
        let mut steady_spec = None;
        for time in [0., 0., 0.5, 1., 0.5, 0.] {
            let frame = doc.snapshot(&vork_time::Request::Numeric(time))?;
            let steady = &frame.draws[1][0];
            if let Some(previous) = &steady_spec { assert!(Arc::ptr_eq(previous, &steady.spec)); }
            steady_spec = Some(steady.spec.clone());
            assert_eq!(frame.values[1].text_revision, 1);
            assert_eq!(steady.spec.unit_transforms[0].off, [25., 0.]);
            let title = &frame.draws[0][0];
            assert!((title.spec.unit_transforms[0].off[0] - time as f32 * 10.).abs() < 1e-5);
            if time == 0. {
                let TextPart::Group { opacity: line, children } = &frame.values[0].text_composition[0] else { panic!("line") };
                let TextPart::Group { opacity: word, children } = &children[0] else { panic!("word") };
                let TextPart::Group { opacity: glyph, .. } = &children[0] else { panic!("glyph") };
                for (actual, expected) in [(*line, 0.5), (*word, 0.4), (*glyph, 0.3)] {
                    assert!((actual - expected).abs() < 1e-6);
                }
            }
            assert_eq!(frame.values[0].text_composition.is_empty(), time == 1.);
            doc.plan_snapshot(&frame, &[])?;
            doc.retained.borrow().as_ref().unwrap().assert_fresh(&doc.page, &nodes, &frame.values);
        }
        Ok(())
    }

    #[test]
    fn css_text_paints_reach_moda_as_rgba() -> Result<()> {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vork-std/tests");
        for paint in ["rgb(100%, 0%, 0%)", "rgb(255 0 0)", "RGB(255 0 0 / 100%)",
            "hsl(1turn 100% 50%)", "hwb(0 0% 0%)", "red", "#f00"] {
            for content in [serde_json::json!("Hello"), serde_json::json!([{"content":"Hello", "fill":paint,"stroke":paint}])] {
                let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                    "version": 2, "composition": {"space": "2d"}, "nodes": [{
                        "type": "text", "name":"title", "content": content, "font": "fonts/LiberationSans-Regular.ttf",
                        "fill": paint, "stroke": paint
                    }], "animation":[{"tracks":[{"path":["nodes","title","glyphs",0,"fill"],"keys":[[0,paint]]}]}]
                }))?)?;
                let document = Document::new(&scene, &base)?;
                let text = document.text_item(&document.items[0]).unwrap();
                assert!(text.fill.iter().all(|p| *p == PaintSource::Color([1., 0., 0., 1.])), "{paint}");
                assert_eq!(text.stroke, text.fill, "{paint}");
                // The colours reach Moda with the draw, not in the layout's HTML.
                assert!(text.spec.run_colors.iter().all(|colour| *colour == [1., 0., 0., 1.]), "{paint}: {:?}", text.spec.run_colors);
                assert!(!text.spec.html.contains("color:"), "{paint}: {}", text.spec.html);
                assert!(document.snapshot(&vork_time::Request::Numeric(0.))?.batches().next().is_some());
            }
        }
        Ok(())
    }

    #[test]
    fn missing_canvas_still_loads_magenta_but_corrupt_still_refuses() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let scene = Scene::from_json(br#"{
            "version":2, "composition":{"space":"2d"}, "render":{"resolution":[16,16]},
            "images":{"photo":{"file":"missing.png"}},
            "nodes":[{"type":"path","d":"M0 0H16V16H0Z","fill":{"image":"photo","fit":"fill"}}]
        }"#)?;
        let warning = crate::warnings::Collector::quiet();
        let _scope = warning.enter();
        let document = Document::new(&scene, dir.path())?;
        document.install_images()?;
        let frame = document.snapshot(&vork_time::Request::Numeric(0.))?;
        let nodes: Vec<_> = document.items.iter().map(|item| &item.node).collect();
        let drawing = crate::canvas_draw::document(&document.page, &nodes, &frame.values)?;
        let source = drawing["nodes"][0]["fills"][0]["paint"]["src"].as_str()
            .context("expected an image paint")?;
        let asset = moda_assets::engine_seam::resolve(source).context("expected an installed texture")?;
        let moda_assets::engine_seam::ResolvedPixels::Heap(pixels) = asset.pixels else {
            panic!("expected decoded image pixels");
        };
        assert_eq!(&pixels[..4], &[255, 0, 255, 255]);
        assert_eq!(warning.snapshot()[0].code, "missing_image");
        std::fs::write(dir.path().join("missing.png"), b"corrupt image")?;
        let error = Document::new(&scene, dir.path()).err().expect("corrupt image must refuse");
        assert!(format!("{error:#}").contains("Invalid PNG signature"), "{error:#}");
        Ok(())
    }
