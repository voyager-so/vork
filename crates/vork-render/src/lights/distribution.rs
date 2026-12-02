//! Retained spatial proposal derived from the evaluated analytic light buffer.
use super::{Light, tree::{Tree, Node, analytic_sources}};

pub(crate) fn node_count(lights: usize) -> usize { lights.saturating_mul(2).saturating_sub(1).max(1) }

pub(crate) fn nodes(lights: &[Light]) -> anyhow::Result<Vec<Node>> {
    // path_sampler.sample_unit supplies 23-bit midpoint source coordinates.
    anyhow::ensure!(lights.len() <= (1 << 23), "analytic light tree exceeds the path sampler source-coordinate capacity");
    // Membership is evaluated on every light upload, including animation and
    // shutter samples. Keep installed identities for shadow links and RNG keys.
    // Test RGB directly: a quantized/underflowed power guide is not proof of zero.
    let sources: Vec<_> = analytic_sources(lights).into_iter()
        .filter(|source| lights[source.identity as usize].radiance[..3].iter().any(|&v| v != 0.))
        .collect();
    let mut tree = Tree::build(&sources)?;
    // Selection scans active lamps in installed order. Map its selected rank
    // directly to the spatial leaf used for the original MIS probability.
    for (node, &leaf) in tree.nodes.iter_mut().zip(&tree.leaves) {
        node.source[3] = leaf;
    }
    Ok(if tree.nodes.is_empty() { vec![bytemuck::Zeroable::zeroed()] } else { tree.nodes })
}

// Each consecutive run with the same score geometry has a single geometric
// factor at every receiver. Keep installed identities, including black gaps.
pub(crate) fn prepare_score_runs(lights: &mut [Light]) {
    let active = |l: &Light| l.radiance[..3].iter().any(|&v| v != 0.);
    let power = |l: &Light| l.radiance[..3].iter().zip(crate::constants::LUMINANCE_REC709)
        .map(|(&v, c)| f64::from(v) * f64::from(c)).sum::<f64>().max(0.);
    let mut start = 0;
    while start < lights.len() {
        let mut end = start + 1;
        let mut sum = power(&lights[start]);
        lights[start].params[2] = sum as f32;
        while end < lights.len() && active(&lights[start]) && active(&lights[end])
            && same_score_geometry(&lights[start], &lights[end]) {
            let next = sum + power(&lights[end]);
            if next > f64::from(f32::MAX) { break; }
            sum = next;
            lights[end].params[2] = sum as f32;
            end += 1;
        }
        lights[start].params[0] = end as f32;
        lights[start].params[3] = sum as f32;
        start = end;
    }
}

fn same_score_geometry(a: &Light, b: &Light) -> bool {
    let kind = a.position[3];
    if kind != b.position[3] { return false; }
    if kind == 0. { return true; }
    a.position == b.position && if kind == 3. {
        a.direction[..3] == b.direction[..3] && a.emitter_u[..3] == b.emitter_u[..3]
            && a.emitter_v[..3] == b.emitter_v[..3]
    } else {
        a.params[1] == b.params[1] && (kind != 2. || a.direction == b.direction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn guide_runs_preserve_membership_and_individual_power() -> anyhow::Result<()> {
        let mut lamps = vec![Light::zeroed(); 6];
        for (i, lamp) in lamps.iter_mut().enumerate() {
            lamp.position[3] = 2.;
            lamp.radiance = [i as f32 + 1.; 4];
        }
        lamps[2].radiance = [0.; 4];
        lamps[5].direction[3] = 0.5;
        prepare_score_runs(&mut lamps);
        assert_eq!(lamps[0].params[0], 2.);
        assert_eq!(lamps[2].params[0], 3.);
        assert_eq!(lamps[3].params[0], 5.);
        assert!((lamps[3].params[3] - 9.).abs() < 1e-5);
        assert!((lamps[4].params[2] - 9.).abs() < 1e-5);
        let tree = nodes(&lamps)?;
        for (rank, identity) in [0, 1, 3, 4, 5].into_iter().enumerate() {
            let leaf = &tree[tree[rank].source[3] as usize];
            assert_eq!(leaf.links[0], u32::MAX);
            assert_eq!(leaf.source[1], identity);
        }
        Ok(())
    }

    /// Splitting an emitter into coincident equal-power sources must preserve
    /// radiance on both sides of the exhaustive/sampled budget boundary. Delta
    /// sources remove emitter-direction variance, exposing normalization errors.
    #[test]
    #[ignore = "requires a ray-query GPU"]
    fn source_splitting_preserves_surface_energy() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        use serde_json::json;
        let document = json!({
            "version":2,
            "render":{"resolution":[16,16],"background":[0,0,0]},
            "buffers":{
                "p":{"type":"vec3","data":[[-3,-3,0],[3,-3,0],[3,3,0],[-3,-3,0],[3,3,0],[-3,3,0]]},
                "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]]}
            },
            "geometry":{"plane":{"attributes":{"POSITION":"p","NORMAL":"n"}}},
            "materials":{"receiver":{"inputs":{"base_color":[0.8,0.5,0.2],"specular_weight":0}}},
            "nodes":[
                {"type":"camera","translation":[0,0,4]},
                {"type":"mesh","geometry":"plane","materials":["receiver"]}
            ]
        });
        for shape in ["sun", "point"] {
            let mut reference: Option<Vec<[f32;4]>> = None;
            for count in [1, 4, 5, 65] {
                let mut source = document.clone();
                for _ in 0..count {
                    let mut light = json!({
                        "type":"light","shape":shape,"translation":[0,0,2],
                        "target":[0,0,0],"energy":8. / f64::from(count)
                    });
                    light[if shape=="sun" {"angle"} else {"radius"}] = 0.into();
                    source["nodes"].as_array_mut().unwrap().push(light);
                }
                let input = vork_scene::v2::with_test_settings(&source.to_string(),
                    r#"{"samples":8,"fast_gi":null,"shadow_method":"ray"}"#)?;
                let scene = crate::test_scene(input, std::path::Path::new("."))?;
                let mut installed = r.install(scene, std::path::Path::new("."))?;
                let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
                assert!(image.iter().flatten().all(|x| x.is_finite()));
                if let Some(reference) = &reference {
                    let error = image.iter().zip(reference).flat_map(|(a,b)|
                        (0..3).map(move |c| (a[c]-b[c]).abs())).fold(0f32,f32::max);
                    assert!(error < 2e-5, "{shape}, {count} split sources: max error {error}");
                } else {
                    assert!(image.iter().any(|p| p[0] > 0.01), "positive control must be lit");
                    reference = Some(image);
                }
            }
        }
        // Coloured delta lights over an orthographic flat receiver have no
        // emitter or camera variance. Above the budget, colour variance proves
        // source selection is actually active (not an unbound-tree fallback).
        let budget = vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES;
        let mut sampled_image: Option<Vec<[f32;4]>> = None;
        for (count, seed) in [(budget, 11), (budget+1, 11), (budget+1, 29)] {
            let mut source = document.clone();
            source["nodes"][0]["material"] = json!({"program":"std/camera",
                "inputs":{"projection":"ortho","ortho_scale":4}});
            source["materials"]["receiver"]["inputs"]["base_color"] = json!([1,1,1]);
            for i in 0..count {
                source["nodes"].as_array_mut().unwrap().push(json!({
                    "type":"light","shape":"sun","translation":[0,0,2],"target":[0,0,0],
                    "angle":0,"energy":8. / f64::from(count),
                    "color":if i%2==0 {json!([1,0,0])} else {json!([0,0,1])}
                }));
            }
            let profile = json!({"samples":8,"fast_gi":null,"shadow_method":"ray"}).to_string();
            let input = vork_scene::v2::with_test_settings(&source.to_string(), &profile)?;
            let mut scene = crate::test_scene(input, std::path::Path::new("."))?;
            scene.render.settings.seed = seed;
            scene.render.settings.disable_denoiser();
            let mut installed = r.install(scene, std::path::Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            let patch: Vec<f32> = (4..12).flat_map(|y| (4..12).map(move |x| y*16+x))
                .map(|i| image[i][0]).collect();
            let lo = patch.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = patch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(lo.is_finite() && hi.is_finite());
            if count <= budget {
                assert!(hi-lo < 1e-5, "exact delta-light sum must be uniform: {lo}..{hi}");
            } else {
                assert!(hi-lo > 1e-3, "sampled source selection must be active: {lo}..{hi}");
                if let Some(previous) = &sampled_image {
                    assert!(image.iter().zip(previous).any(|(a,b)| (a[0]-b[0]).abs()>1e-3),
                        "render seed must scramble source selection");
                }
                sampled_image = Some(image);
            }
        }
        // A retained install must cross the exact/sampled boundary in both
        // directions as the ninth emitter animates, matching static frames.
        for profile in ["std/final", "std/path"] {
            let mut source = document.clone();
            for i in 0..budget {
                source["nodes"].as_array_mut().unwrap().push(json!({
                    "type":"light","shape":"sun","angle":0,"energy":1,
                    "color":if i%2==0 {json!([1,0,0])} else {json!([0,0,1])}
                }));
            }
            let install = |value: &serde_json::Value| -> anyhow::Result<crate::InstalledScene> {
                let mut scene = crate::test_scene(value.clone(), std::path::Path::new("."))?;
                let settings = vork_scene::Profile::load(profile)?.resolve(&serde_json::Map::new())?;
                scene.apply_settings(settings, profile)?;
                scene.render.settings.samples = 8;
                scene.render.settings.disable_denoiser();
                r.install(scene, std::path::Path::new("."))
            };
            let mut baseline = install(&source)?;
            let mut slot = baseline.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let baseline = baseline.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            source["nodes"].as_array_mut().unwrap().push(json!({
                "type":"light","name":"animated","shape":"sun","angle":0,"energy":0,"color":[0,1,0]
            }));
            source["animation"] = json!([{"tracks":[{"path":["nodes","animated","energy"],"keys":[[0,0],[1,8]]}]}]);
            let mut animated = install(&source)?;
            let mut a = animated.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let mut b = animated.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let dark = animated.render_frame(&r, &mut a, 0.)?.linear_rgba.unwrap();
            assert_eq!(baseline, dark, "{profile}: inert ninth emitter changed the frame");
            let bright = animated.render_frame(&r, &mut b, 1.)?.linear_rgba.unwrap();
            assert!(bright.iter().zip(&dark).any(|(a,b)| a[1]>b[1]+0.01));
            assert_eq!(dark, animated.render_frame(&r, &mut a, 0.)?.linear_rgba.unwrap());
            source.as_object_mut().unwrap().remove("animation");
            source["nodes"].as_array_mut().unwrap().last_mut().unwrap()["energy"] = json!(8);
            let mut reference = install(&source)?;
            let mut slot = reference.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            assert_eq!(bright, reference.render_frame(&r, &mut slot, 1.)?.linear_rgba.unwrap());
        }
        Ok(())
    }

    /// A 16-bit rotation selects only even ranks in a balanced 2^17-leaf
    /// hierarchy. Alternating colours must both retain positive support.
    #[test]
    #[ignore = "requires a ray-query GPU and a large analytic source set"]
    fn source_selection_retains_support_above_rotation_grid() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        use serde_json::json;
        let mut reference = None;
        for count in [2u32, 1u32 << 17] {
            let mut nodes = vec![
                json!({"type":"camera","translation":[0,0,4],"material":{"program":"std/camera",
                    "inputs":{"projection":"ortho","ortho_scale":4}}}),
                json!({"type":"mesh","geometry":"plane","materials":["receiver"]})
            ];
            for i in 0..count {
                nodes.push(json!({"type":"light","shape":"sun","translation":[0,0,2],
                    "target":[0,0,0],"angle":0,"energy":8. / f64::from(count),
                    "color":if i%2==0 {json!([1,0,0])} else {json!([0,1,0])}}));
            }
            let source = json!({"version":2,"render":{"resolution":[16,16],"background":[0,0,0]},
                "buffers":{"p":{"type":"vec3","data":[[-3,-3,0],[3,-3,0],[3,3,0],[-3,-3,0],[3,3,0],[-3,3,0]]},
                    "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]]}},
                "geometry":{"plane":{"attributes":{"POSITION":"p","NORMAL":"n"}}},
                "materials":{"receiver":{"inputs":{"base_color":[1,1,1],"specular_weight":0}}},"nodes":nodes});
            let input = vork_scene::v2::with_test_settings(&source.to_string(),
                r#"{"samples":8,"fast_gi":null,"shadow_method":"ray"}"#)?;
            let mut scene = crate::test_scene(input, std::path::Path::new("."))?;
            scene.render.settings.disable_denoiser();
            let mut installed = r.install(scene, std::path::Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            let means = [0,1].map(|c| image.iter().map(|p| p[c] as f64).sum::<f64>() / image.len() as f64);
            if let Some(reference) = reference {
                let reference: [f64;2] = reference;
                for c in 0..2 {assert!(means[c] > 0.5 * reference[c],
                    "channel {c} lost source support: {} versus {}",means[c],reference[c]);}
            } else {assert!(means.iter().all(|x| *x>0.01));reference=Some(means);}
        }
        Ok(())
    }

    #[test]
    fn active_membership_tracks_zero_crossings_without_renumbering() -> anyhow::Result<()> {
        let mut lights = vec![Light::zeroed(); 10];
        for light in &mut lights[..8] { light.radiance = [1.; 4]; }
        let original = nodes(&lights[..8])?;
        assert_eq!(bytemuck::cast_slice::<_, u8>(&original), bytemuck::cast_slice::<_, u8>(&nodes(&lights)?));
        lights[9].radiance[2] = f32::MIN_POSITIVE;
        let active = nodes(&lights)?;
        assert_eq!(active[0].links[3], 9);
        assert!(active.iter().any(|n| n.links[0] == u32::MAX && n.source[1] == 9));
        lights[9].radiance[2] = 0.;
        assert_eq!(bytemuck::cast_slice::<_, u8>(&original), bytemuck::cast_slice::<_, u8>(&nodes(&lights)?));
        lights.fill(Light::zeroed());
        assert_eq!(nodes(&lights)?[0].links[3], 0);
        lights[9].radiance[0] = 1.;
        let singleton = nodes(&lights)?;
        assert_eq!(singleton[0].links[3], 1);
        assert_eq!(singleton[0].source[1], 9);
        Ok(())
    }

    #[test]
    fn spatial_nodes_handle_empty_dark_and_hdr_guides() -> anyhow::Result<()> {
        assert_eq!(nodes(&[])?.len(), node_count(0));
        let mut lights = vec![Light::zeroed(); 5];
        for (i, light) in lights.iter_mut().enumerate() {
            light.position = [i as f32, 0., 0., 1.];
            light.radiance = [if i == 0 { f32::MAX } else { 0. }; 4];
        }
        let tree = nodes(&lights)?;
        assert_eq!(tree.len(), node_count(1));
        assert!(tree.iter().all(|n| n.lower_power.iter().chain(n.upper_infinite.iter()).all(|p| p.is_finite())));
        assert_eq!(tree.iter().filter(|n| n.links[0] == u32::MAX).count(), 1);
        Ok(())
    }
}
