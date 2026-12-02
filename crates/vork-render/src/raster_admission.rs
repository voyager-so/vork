//! One raster admission decision. A raster request whose scene holds a feature
//! only path transport draws is refused at install, naming each feature and the
//! objects that use it. Features visible in the typed document are refused before
//! any program compiles; the rest as soon as stage and camera analysis knows them.
use crate::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(crate) struct Unsupported(BTreeMap<&'static str, BTreeSet<String>>);

impl Unsupported {
    pub(crate) fn add(&mut self, feature: &'static str, object: impl Into<String>) {
        self.0.entry(feature).or_default().insert(object.into());
    }
    pub(crate) fn extend(&mut self, reasons: impl IntoIterator<Item = (&'static str, String)>) {
        for (feature, object) in reasons { self.add(feature, object); }
    }
    pub(crate) fn refuse(self) -> Result<()> {
        if self.0.is_empty() { return Ok(()); }
        let reasons = self.0.into_iter().map(|(feature, objects)| (feature.to_owned(), objects.into_iter().collect())).collect();
        Err(failure::scene(anyhow::Error::new(failure::RasterRefused(reasons))))
    }
}

/// A node's name with its ancestors', as an author finds it in the document.
pub(crate) fn node_path(parent: &str, node: &Node) -> String {
    if parent.is_empty() { node.name.clone() } else { format!("{parent}/{}", node.name) }
}

/// How a refusal names a node: its path, or for an unnamed node what it is and where.
pub(crate) fn node_label(parent: &str, node: &Node) -> String {
    if !node.name.is_empty() { return format!("`{}`", node_path(parent, node)); }
    let what = match &node.kind {
        NodeKind::Light { shape: vork_scene::LightShape::Environment, medium: Some(medium), .. } => format!("the World medium `{medium}`"),
        NodeKind::Light { shape, .. } => format!("an unnamed {} light", format!("{shape:?}").to_lowercase()),
        NodeKind::Mesh { geometry, .. } => format!("an unnamed mesh of geometry `{geometry}`"),
        NodeKind::Asset { file, .. } => format!("an unnamed asset `{file}`"),
        NodeKind::Camera { .. } => "an unnamed camera".to_owned(),
        _ => "an unnamed node".to_owned(),
    };
    if parent.is_empty() { what } else { format!("{what} under `{parent}`") }
}

pub(crate) fn authored(scene: &Scene) -> Result<()> {
    if scene.render.settings.integrator.is_path() { return Ok(()); }
    let mut unsupported = Unsupported::default();
    if let Some(propagation) = &scene.propagation {
        unsupported.add("curved propagation", format!("program `{}`", propagation.program));
    }
    fn visit(scene: &Scene, nodes: &[Node], parent: &str, unsupported: &mut Unsupported) {
        for node in nodes {
            let name = node_label(parent, node);
            if node.is_holdout { unsupported.add("holdouts", &name); }
            if node.is_shadow_catcher { unsupported.add("shadow catchers", &name); }
            match &node.kind {
                NodeKind::Asset { file, .. } if splats::is_file(file) => unsupported.add("Gaussian splats", &name),
                NodeKind::Light { shape: vork_scene::LightShape::Environment, medium: Some(_), .. } => unsupported.add("participating media", &name),
                NodeKind::Light { shape, image: Some(_), .. } if !matches!(shape, vork_scene::LightShape::Environment) => unsupported.add("image or IES lights", &name),
                NodeKind::Mesh { geometry, materials, .. } => {
                    let g = &scene.geometry[geometry];
                    if matches!(g.topology, vork_scene::v2::Topology::Volume) { unsupported.add("participating media", &name); }
                    let hair = |slot: usize| materials.get(slot).is_some_and(|m| scene.materials[m].program == "std/hair");
                    if install::native_material_slots(g).into_iter().any(hair) { unsupported.add("physical hair", &name); }
                }
                _ => {}
            }
            visit(scene, &node.children, &node_path(parent, node), unsupported);
        }
    }
    visit(scene, &scene.nodes, "", &mut unsupported);
    unsupported.refuse()
}
