use super::*;
use moda_scene::path_instances::PathInstances;
use moda_scene::value::{json, Value};

fn mixed_scene(fillers: usize, partial: bool) -> Scene {
    let path = |id: &str| {
        json!({
            "type": "path", "id": id, "closed": true,
            "points": [{"type":"move","x":0,"y":0},{"type":"line","x":4,"y":0},{"type":"line","x":0,"y":4}],
            "fills": [{"id":"f","paint":{"type":"solid","color":"#ea370aff"}}]
        })
    };
    let mut nodes = Vec::new();
    let mut roots = Vec::new();
    for i in 0..fillers {
        let name = format!("p{i}");
        nodes.push(path(&name));
        roots.push(name);
    }
    nodes.push(json!({"id":"range","type":"path"}));
    if fillers == 0 {
        nodes.push(json!({"id":"group","type":"group","children":["range"]}));
        roots.push("group".into());
    } else {
        roots.insert(fillers / 2, "range".into());
    }
    nodes.push(path("later"));
    roots.push("later".into());
    let mut scene = Scene::load_owned(json!({
        "nodes":Value::Array(nodes),"pages":[{"id":"page","nodeIds":roots,"width":32,"height":32}],
        "canvasRootNodeIds":[],"config":{},"variables":[],"layoutMode":"vertical"
    }))
    .unwrap();
    let records = (0..32)
        .map(|i| {
            let x: f32 = if partial && i == 17 { 8. } else { 120. };
            [x.to_bits(), 0, 0, 0]
        })
        .collect();
    let bounds = if partial {
        [8., 0., 116., 4.]
    } else {
        [120., 0., 4., 4.]
    };
    let run = PathInstances::new(
        vec![[0., 0.], [4., 0.], [0., 4.]],
        vec![[0, 3]],
        vec![[1.; 4]],
        records,
        bounds,
        None,
    );
    scene.set_path_instances(scene.row_of("range").unwrap(), run);
    scene
}

#[test]
fn workers_emit_a_mixed_page_at_authored_depths() {
    let scene = mixed_scene(4096, true);
    let dl = moda_scene::build_display_list(&scene, "page");
    let opts = RenderOptions::default();
    let start = depth::MAX_RENDER_Z - 2060;
    let chunks = worker_chunks(&scene, &dl, &opts, false, start).expect("independent path sources");
    let mut items = Vec::new();
    let mut spans = Vec::new();
    let end = emit_worker_chunks(
        &scene,
        &dl,
        &opts,
        false,
        [0., 0., 32., 32.],
        None,
        chunks,
        &mut items,
        &mut PlanWarnings::default(),
        Some(&mut spans),
        None,
    )
    .unwrap();
    let depth = |name: &str| {
        items
            .iter()
            .find_map(|item| match item {
                DrawItem::Body { node_id, z, .. } if node_id == name => Some(*z as u64),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(depth("p2048") - depth("range"), 32);
    assert_eq!(depth("later") - depth("p2048"), 2048);
    assert_eq!(end, depth("later") + 1);
    assert!(items.iter().any(|item| matches!(
        item,
        DrawItem::Body {
            paint: BodyPaint::Instances { .. },
            ..
        }
    )));
}

#[test]
fn packing_across_the_worker_threshold_keeps_parallel_emission() {
    let scene = mixed_scene(4092, true);
    let dl = moda_scene::build_display_list(&scene, "page");
    assert!(dl.items.len() < 4096 && dl.items.len() + 31 >= 4096);
    let mut caches = crate::residency::PlanCaches::default();
    let hashes = crate::residency::node_hashes_for_scene(&scene);
    let (plan, warnings, _) = build_coverage_plan_indexed(
        &scene, 0, &RenderOptions::default(), Some((&mut caches, &hashes)),
    ).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(caches.tess_misses, 0, "serial emission consults the per-node tessellation cache");
    let z = |id| plan.items.iter().find_map(|item| match item {
        DrawItem::Body { node_id, z, .. } if node_id == id => Some(*z),
        _ => None,
    }).unwrap();
    assert_eq!(z("p2046") - z("range"), 32.0);
}

#[test]
fn cull_uses_member_extents_and_preserves_the_following_depth() {
    let window = [0., 0., 32., 32.];
    for partial in [false, true] {
        let scene = mixed_scene(0, partial);
        let mut depths = Vec::new();
        for cull in [false, true] {
            let mut out = CullOut::default();
            let (plan, _, end, _) = build_coverage_plan_inner(
                &scene,
                0,
                &RenderOptions::default(),
                None,
                None,
                None,
                depth::MAX_RENDER_Z - 15,
                None,
                None,
                cull.then_some((&window, &mut out)),
                None,
                None,
            )
            .unwrap();
            assert_eq!(
                plan.items.iter().any(|item| matches!(
                    item,
                    DrawItem::Body {
                        paint: BodyPaint::Instances { .. },
                        ..
                    }
                )),
                !cull || partial
            );
            if cull && !partial {
                assert!(out.roots.iter().any(|id| id == "group"));
            }
            let later = plan
                .items
                .iter()
                .find_map(|item| match item {
                    DrawItem::Body { node_id, z, .. } if node_id == "later" => Some(*z as u64),
                    _ => None,
                })
                .unwrap();
            depths.push((later, end));
        }
        assert_eq!(depths[0], depths[1]);
    }
}
