use anyhow::{Context, Result};
use std::collections::BTreeMap;
use vork_scene::v2::{
    self,
    material_graph::{NumericType, Program, Resource},
};

impl super::Instance {
    /// The shared evaluator can return a transparent closure for another graph.
    /// Lowering checks both leaves of a mix, and an edit that changes either
    /// coverage or transmission invalidates the retained transport binding.
    pub(crate) fn graph_blocks_shadows(&self) -> bool {
        self.graph.as_ref().is_some_and(|graph| !graph.opacity && !graph.transmission)
    }
}

/// Descriptor addresses are relative to the shared surface input base. The
/// evaluator's source and input ABI are independent of graph and resource counts.
pub(super) fn pack(
    graph: &Program,
    images: &BTreeMap<String, u64>,
    scene: &v2::Scene,
) -> Result<Vec<u32>> {
    let directory = graph.words.len() + 1;
    let mut words = vec![u32::try_from(directory)?];
    words.extend_from_slice(&graph.words);
    words.resize(directory + graph.resources.len(), 0);
    let mut names = None;
    for (index, resource) in graph.resources.iter().enumerate() {
        words[directory + index] = u32::try_from(words.len())?;
        match resource {
            Resource::Image(name) => {
                let image = *images
                    .get(&index.to_string())
                    .with_context(|| format!("graph image {name} is not installed"))?;
                words.extend([image as u32, (image >> 32) as u32]);
            }
            Resource::Attribute(name, ty) => {
                if names.is_none() {
                    names = Some(crate::attributes::names(scene)?);
                }
                let slot = names
                    .as_ref()
                    .unwrap()
                    .iter()
                    .position(|n| n == name)
                    .with_context(|| format!("graph attribute {name} is not installed"))?;
                let channel = if *ty == NumericType::Float { 0 } else { 4 };
                words.push(u32::try_from(slot)? | channel << 8);
                words.extend([1f32.to_bits(); 4]);
            }
        }
    }
    Ok(words)
}

pub(crate) fn validate_attributes(
    name: &str,
    graph: &v2::material_graph::Graph,
    source_width: impl Fn(&str) -> Result<u32>,
) -> Result<()> {
    for (id, op) in &graph.nodes {
        if op.op != "geompropvalue" {
            continue;
        }
        let path = format!("materials.{name}.graph.nodes.{id}");
        let token = |field: &str| match op.ports.get(field) {
            Some(v2::material_graph::Port::Literal(v2::Input::Token(s))) => Ok(s.as_str()),
            _ => anyhow::bail!("{path}.{field}: expected name"),
        };
        let attribute = token("geomprop")?;
        let width = source_width(attribute).with_context(|| format!("{path}.geomprop"))?;
        let expected = match token("type")? {
            "float" => 1,
            "vector2" => 2,
            _ => 3,
        };
        let binding = v2::AttributeBinding {
            attribute: attribute.to_owned(),
            channel: None,
            factor: None,
        };
        crate::attributes::validate(&binding, expected, width)
            .with_context(|| format!("{path}.type"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn retained_edits_distinguish_opaque_filtered_and_transmitting_bindings() -> Result<()> {
        use super::super::ProgramFacts;
        let scene = v2::Scene::from_json(
            br#"{
            "version":2, "nodes":[{"type":"camera"}],
            "images":{"wall":{"file":"wall.png"}},
            "materials":{
                "even":{"graph":{"nodes":{"brick":{"op":"image","image":"wall"},"red":{"op":"extract","in":{"node":"brick"},"index":0},
                    "bg":{"op":"open_pbr_surface","geometry_opacity":0.5},"fg":{"op":"open_pbr_surface","geometry_opacity":0.5}},
                    "surface":{"op":"mix_surfaces","bg":{"node":"bg"},"fg":{"node":"fg"},"mix":{"node":"red"}}}},
                "uneven":{"graph":{"nodes":{"brick":{"op":"image","image":"wall"},"red":{"op":"extract","in":{"node":"brick"},"index":0},
                    "bg":{"op":"open_pbr_surface","geometry_opacity":0.25},"fg":{"op":"open_pbr_surface","geometry_opacity":0.5}},
                    "surface":{"op":"mix_surfaces","bg":{"node":"bg"},"fg":{"node":"fg"},"mix":{"node":"red"}}}},
                "solid":{"graph":{"surface":{"op":"open_pbr_surface","geometry_opacity":1}}},
                "partial":{"graph":{"surface":{"op":"open_pbr_surface","geometry_opacity":0.5}}},
                "glass":{"graph":{"surface":{"op":"open_pbr_surface","transmission_weight":1}}},
                "paint":{"graph":{"surface":{"op":"open_pbr_surface","base_metalness":1}}}
            }
        }"#,
        )?;
        let facts = |name| -> Result<_> {
            let graph = super::super::instance(&scene, name)?
                .unwrap()
                .graph
                .unwrap();
            Ok(ProgramFacts::from_graph(
                &graph,
                vork_slang::ProgramCapabilities {
                    opacity: true,
                    transmission: true,
                    ..Default::default()
                },
            ))
        };
        for name in ["solid", "paint", "partial", "glass", "even", "uneven"] {
            let binding = super::super::instance(&scene, name)?.unwrap();
            assert_eq!(binding.graph_blocks_shadows(), matches!(name, "solid" | "paint"), "{name}");
        }
        let solid = facts("solid")?;
        assert!(solid.same_transport(&facts("paint")?));
        assert!(!solid.same_transport(&facts("partial")?));
        assert!(!solid.same_transport(&facts("glass")?));
        // The mixing picture reaches the opacity of only one of them, which its installed handle says.
        assert!(!facts("even")?.same_transport(&facts("uneven")?));
        Ok(())
    }

    #[test]
    fn another_opacity_image_is_another_binding_however_many_there_are() -> Result<()> {
        let facts = |mask: usize, weight: f32| -> Result<_> {
            let mut images = serde_json::Map::new();
            let mut nodes = serde_json::Map::new();
            for i in 0..70 {
                images.insert(format!("i{i:02}"), serde_json::json!({"file":format!("{i}.png")}));
                nodes.insert(format!("p{i:02}"), serde_json::json!({"op":"image","image":format!("i{i:02}")}));
                let sum = if i == 0 { serde_json::json!([0, 0, 0]) } else { serde_json::json!({"node":format!("s{:02}", i - 1)}) };
                nodes.insert(format!("s{i:02}"), serde_json::json!({"op":"add","in1":sum,"in2":{"node":format!("p{i:02}")}}));
            }
            nodes.insert("mask".into(), serde_json::json!({"op":"extract","in":{"node":format!("p{mask:02}")},"index":0}));
            let scene = v2::Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version":2,"nodes":[{"type":"camera"}],"images":images,"materials":{"leaf":{"graph":{"nodes":nodes,
                    "surface":{"op":"open_pbr_surface","base_color":{"node":"s69"},"base_weight":weight,"geometry_opacity":{"node":"mask"}}}}}
            }))?)?;
            let graph = super::super::instance(&scene, "leaf")?.unwrap().graph.unwrap();
            Ok(super::super::ProgramFacts::from_graph(&graph, vork_slang::ProgramCapabilities { opacity: true, ..Default::default() }))
        };
        let installed = facts(66, 1.)?;
        assert!(installed.same_transport(&facts(66, 0.5)?));
        for mask in [2, 65, 68] {
            assert!(!installed.same_transport(&facts(mask, 1.)?), "opacity from image {mask}");
        }
        Ok(())
    }

    #[test]
    fn topology_changes_binding_words_without_changing_shader_inputs() -> Result<()> {
        let scene = v2::Scene::from_json(
            br#"{
            "version":2, "nodes":[{"type":"camera"}],
            "images":{"wall":{"file":"wall.png"}},
            "materials":{
                "plain":{"graph":{"surface":{"op":"open_pbr_surface","base_metalness":1}}},
                "paint":{"graph":{"nodes":{"brick":{"op":"image","image":"wall"}},
                    "surface":{"op":"open_pbr_surface","base_color":{"node":"brick"}}}}
            }
        }"#,
        )?;
        let shader = |name: &str| -> Result<_> {
            let binding = super::super::SurfaceSource::material(&scene.materials[name]);
            Ok((
                binding.source(&scene, Path::new("."))?,
                binding.buffer_header(&scene)?,
            ))
        };
        assert_eq!(shader("plain")?, shader("paint")?);
        let plain = super::super::instance(&scene, "plain")?.unwrap();
        let paint = super::super::instance(&scene, "paint")?.unwrap();
        assert_ne!(
            super::super::instance_key(&plain),
            super::super::instance_key(&paint)
        );
        let graph = paint.graph.unwrap();
        let image = 0xabcde123_456789abu64;
        let words = pack(
            &graph,
            &BTreeMap::from([(paint.images[0].input.clone(), image)]),
            &scene,
        )?;
        let directory = words[0] as usize;
        assert_eq!(&words[1..directory], graph.words.as_slice());
        let descriptor = words[directory] as usize;
        assert_eq!(&words[descriptor..], &[image as u32, (image >> 32) as u32]);
        Ok(())
    }
}
