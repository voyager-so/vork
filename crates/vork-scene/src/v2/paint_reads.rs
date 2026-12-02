//! Paint dependencies of one immutable typed scene, in authored order followed by track order.
use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PaintRole {
    Fill,
    Stroke,
    RunFill,
    RunStroke,
    Font,
    RunFont,
}

/// A texture supplied through a material uses the material sampler. Only a direct
/// image paint needs a native paint texture. A font list is one ordered family.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PaintInput {
    Image(String),
    Material(String),
    MaterialImage { material: String, input: String, image: String },
    Font(FontFiles),
}

#[derive(Debug)]
pub struct PaintRead {
    pub node: String,
    pub role: PaintRole,
    pub target: Option<Arc<TrackTarget>>,
    pub input: PaintInput,
}

#[derive(Default, Debug)]
pub struct PaintReads {
    all: Vec<PaintRead>,
    by_row: HashMap<usize, Vec<usize>>,
    rows: HashMap<usize, usize>,
    error: Option<anyhow::Error>,
}

impl PaintReads {
    pub fn all(&self) -> &[PaintRead] { &self.all }

    /// Return the preorder row of a node stored in this scene. An evaluated copy
    /// must use its source row, since unnamed nodes have no other stable identity.
    pub fn stored_row(&self, node: &Node) -> usize {
        *self.rows.get(&(std::ptr::from_ref(node) as usize))
            .expect("paint lookup requires a node stored in the indexed scene; use the original preorder row for a copy")
    }

    pub fn for_row(&self, row: usize) -> impl Iterator<Item = &PaintRead> {
        assert!(row < self.rows.len(), "paint lookup row {row} is outside the indexed scene");
        self.by_row.get(&row).into_iter().flatten().map(|&index| &self.all[index])
    }

    /// Validation owns diagnostics for individual tracks. Source admission also
    /// needs to know when the list of dependencies could not be resolved.
    pub fn check(&self) -> Result<()> {
        match &self.error { Some(error) => bail!("{error:#}"), None => Ok(()) }
    }

    fn build(scene: &Scene) -> Self {
        let nodes = scene.nodes_by_name();
        let mut reads = Self::default();
        for (row, &node) in nodes.nodes.iter().enumerate() {
            reads.rows.insert(std::ptr::from_ref(node) as usize, row);
            let mut add = |role, input| reads.push(node, row, role, None, input);
            let (NodeKind::Path { fill, stroke, .. } | NodeKind::Text { fill, stroke, .. }) = &node.kind else { continue };
            collect_paint(scene, fill, PaintRole::Fill, &mut add);
            collect_paint(scene, stroke, PaintRole::Stroke, &mut add);
            if let NodeKind::Text { font, content, .. } = &node.kind {
                add(PaintRole::Font, PaintInput::Font(font.clone()));
                collect_runs(scene, content, &mut add);
            }
        }
        enum KeyField { Paint(PaintRole), Font, Content }
        let keyed = (|| -> Result<()> {
            for (track, target) in scene.resolved_tracks_in(&nodes)? {
                let Values::Inline(values) = &track.values else { continue };
                let (name, field) = match &target {
                    TrackTarget::Node { node, property: NodeProperty::Fill } |
                    TrackTarget::Text { node, property: UnitProperty::Fill, .. } => (node, KeyField::Paint(PaintRole::Fill)),
                    TrackTarget::Node { node, property: NodeProperty::Stroke } |
                    TrackTarget::Text { node, property: UnitProperty::Stroke, .. } => (node, KeyField::Paint(PaintRole::Stroke)),
                    TrackTarget::Node { node, property: NodeProperty::Style(p) } if p.name() == "font" => (node, KeyField::Font),
                    TrackTarget::Node { node, property: NodeProperty::Style(p) } if p.name() == "content" => (node, KeyField::Content),
                    _ => continue,
                };
                let row = nodes.names[name.as_str()];
                let node = nodes.nodes[row];
                let mut resolved = None;
                let mut seen = HashSet::new();
                let mut add = |role: PaintRole, input: PaintInput| {
                    if !seen.insert((role, input.clone())) { return; }
                    let target = resolved.get_or_insert_with(|| Arc::new(target.clone()));
                    reads.push(node, row, role, Some(target.clone()), input);
                };
                for value in values {
                    match field {
                        KeyField::Font => add(PaintRole::Font, PaintInput::Font(serde_json::from_value(value.clone())?)),
                        // A plain content string cannot have a run paint or font (#2833).
                        KeyField::Content if !value.is_string() => {
                            let content = serde_json::from_value(value.clone())?;
                            collect_runs(scene, &content, &mut add);
                        }
                        KeyField::Paint(role) if value.is_object() => {
                            let paint = serde_json::from_value(value.clone())?;
                            collect_paint(scene, &paint, role, &mut add);
                        }
                        _ => {}
                    }
                }
            }
            Ok(())
        })();
        // Sound sums voices in discovery order. Preserve direct images before
        // material samplers, and named keyed alternatives in resource order.
        for indices in reads.by_row.values_mut() {
            let order = |index: &usize| {
                let read = &reads.all[*index];
                let (kind, resource) = match &read.input {
                    PaintInput::Image(name) => (0, name.as_str()),
                    PaintInput::MaterialImage { material, .. } => (1, material.as_str()),
                    _ => (2, ""),
                };
                (kind, read.target.is_some(), if read.target.is_some() { resource } else { "" })
            };
            indices.sort_by(|a, b| order(a).cmp(&order(b)));
        }
        reads.error = keyed.err();
        reads
    }

    fn push(&mut self, node: &Node, row: usize, role: PaintRole, target: Option<Arc<TrackTarget>>, input: PaintInput) {
        self.by_row.entry(row).or_default().push(self.all.len());
        self.all.push(PaintRead { node: node.name.clone(), role, target, input });
    }
}

fn collect_runs(scene: &Scene, content: &Content, add: &mut impl FnMut(PaintRole, PaintInput)) {
    let Content::Runs(runs) = content else { return };
    for run in runs {
        if let Some(font) = &run.font { add(PaintRole::RunFont, PaintInput::Font(font.clone())); }
        if let Some(fill) = &run.fill { collect_paint(scene, fill, PaintRole::RunFill, add); }
        if let Some(stroke) = &run.stroke { collect_paint(scene, stroke, PaintRole::RunStroke, add); }
    }
}

fn collect_paint(scene: &Scene, paint: &Paint, role: PaintRole, add: &mut impl FnMut(PaintRole, PaintInput)) {
    match paint {
        Paint::Image(image) => add(role, PaintInput::Image(image.image.clone())),
        Paint::Material(binding) => {
            add(role, PaintInput::Material(binding.material.clone()));
            if let Some(material) = scene.materials.get(&binding.material) {
                for (name, input) in &material.inputs {
                    if let Input::Texture(texture) = input {
                        add(role, PaintInput::MaterialImage { material: binding.material.clone(), input: name.clone(), image: texture.image.clone() });
                    }
                }
            }
        }
        Paint::None(_) | Paint::Css(_) => {}
    }
}

impl Scene {
    pub fn paint_reads(&self) -> &PaintReads {
        self.paint_reads.get_or_init(|| PaintReads::build(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ancestor_content_keys_publish_run_fonts_and_material_sampler_inputs_on_the_child() -> Result<()> {
        let mut scene: Scene = serde_json::from_value(json!({
            "version": 2, "composition": {"space":"2d"},
            "materials": {"ink":{"program":"shade","inputs":{"brush":{"image":"tile"}}}},
            "nodes": [{"name":"group", "children":[
                {"name":"label", "type":"text", "content":"A", "font":"base.ttf"}
            ], "animation":[{"tracks":[
                {"path":["children","label","content"], "keys":[[0,"A"],[1,[
                    {"content":"B","font":["first.ttf","fallback.ttf"],"fill":{"material":"ink"}}
                ]]]}
            ]}]}]
        }))?;
        let reads = scene.paint_reads();
        reads.check()?;
        assert_eq!(reads.for_row(0).count(), 0);
        let keyed: Vec<_> = reads.for_row(1).filter(|r| r.target.is_some()).collect();
        assert_eq!(keyed.len(), 3);
        for read in &keyed {
            assert!(matches!(read.target.as_deref(), Some(TrackTarget::Node { node, property: NodeProperty::Style(p) })
                if node == "label" && p.name() == "content"));
        }
        assert!(keyed.iter().any(|r| r.role == PaintRole::RunFill && r.input == PaintInput::Material("ink".into())));
        assert!(keyed.iter().any(|r| r.role == PaintRole::RunFill && matches!(&r.input,
            PaintInput::MaterialImage { material, input, image } if material == "ink" && input == "brush" && image == "tile")));
        assert!(keyed.iter().any(|r| r.role == PaintRole::RunFont && matches!(&r.input,
            PaintInput::Font(font) if font.files() == ["first.ttf", "fallback.ttf"])));

        let cloned = scene.clone();
        scene.nodes[0].animation.clear();
        assert_eq!(scene.paint_reads().all().len(), 1);
        assert_eq!(cloned.paint_reads().for_row(1).count(), 4);
        Ok(())
    }
}
