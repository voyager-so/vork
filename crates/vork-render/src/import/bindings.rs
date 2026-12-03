//! Source material slots and per-node bindings for one asset placement.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use vork_scene::{NodeKind, Table};

/// Extra material slots for individual placed meshes; primitives retain their source slot.
#[derive(Clone, Default)]
pub(crate) struct NodeMaterialSlots(BTreeMap<(usize, Option<usize>), usize>);

impl NodeMaterialSlots {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn uv_overrides(
        &self,
        layout: impl Fn(Option<usize>) -> [u32; 2],
    ) -> Vec<(usize, Option<usize>, [u32; 2])> {
        self.0
            .iter()
            .filter_map(|(&(node, source), &slot)| {
                let uv = layout(Some(slot));
                (uv != layout(source)).then_some((node, source, uv))
            })
            .collect()
    }

    pub(crate) fn slot(&self, node: usize, source: Option<usize>) -> Option<usize> {
        self.0.get(&(node, source)).copied().or(source)
    }
}

pub(crate) fn asset_material_slots(
    materials: &Table<String>,
    doc: Option<&gltf::Document>,
    count: usize,
    fbx: bool,
) -> Result<(Vec<Option<String>>, Option<String>)> {
    let mut slots = vec![None; count];
    let default = materials.get("*").cloned();
    slots.fill(default.clone());
    let mut specific = vec![false; slots.len()];
    if materials.keys().any(|key| key != "*") {
        let identities = doc
            .map(|doc| super::identity::materials(doc, fbx))
            .transpose()?;
        for (key, material) in materials.iter().filter(|(key, _)| key.as_str() != "*") {
            let slot = match &identities {
                Some(entries) => entries.resolve(key)?,
                None => {
                    let index = key
                        .strip_prefix('#')
                        .and_then(|s| s.parse::<usize>().ok())
                        .context("asset material bindings require a glTF document")?;
                    ensure!(index < count, "unknown imported material index {key}");
                    index
                }
            };
            ensure!(
                !specific[slot],
                "multiple remaps target imported material #{slot}"
            );
            specific[slot] = true;
            slots[slot] = Some(material.clone());
        }
    }
    if fbx && let Some(doc) = doc {
        for material in doc.materials() {
            if let Some(source) = super::fbx::source_slot(&material) {
                slots[material.index().unwrap()] = slots[source].clone();
            }
        }
    }
    Ok((slots, default))
}

pub(crate) struct MaterialSlots {
    pub(crate) slots: Vec<Option<String>>,
    pub(crate) default: Option<String>,
    pub(crate) node_slots: NodeMaterialSlots,
}

impl MaterialSlots {
    pub(crate) fn new(kind: &NodeKind, doc: Option<&gltf::Document>) -> Result<Self> {
        let mut node_slots = NodeMaterialSlots::default();
        let (slots, default) = match kind {
            NodeKind::Mesh { materials, .. } => {
                let mut slots: Vec<_> = materials.iter().cloned().map(Some).collect();
                if slots.is_empty() {
                    slots.push(None);
                }
                (slots, None)
            }
            NodeKind::Asset {
                file,
                materials,
                nodes,
            } => {
                let fbx = super::fbx::is_file(file.as_ref());
                let count = doc.map_or_else(
                    || usize::from(crate::splats::is_file(file)),
                    |doc| doc.materials().len(),
                );
                let (mut slots, default) = asset_material_slots(materials, doc, count, fbx)?;
                if let Some(doc) = doc.filter(|_| nodes.values().any(|n| !n.materials.is_empty())) {
                    let identities = super::identity::nodes(doc, fbx)?;
                    // Append local finishes after the document slots so the original indices stay valid.
                    let mut extra_slots = BTreeMap::new();
                    for (key, overrides) in nodes.iter().filter(|(_, n)| !n.materials.is_empty()) {
                        let index = identities.resolve(key)?;
                        let mesh = doc
                            .nodes()
                            .nth(index)
                            .and_then(|node| node.mesh())
                            .with_context(|| {
                                format!("asset node {key:?}: material bindings need a mesh")
                            })?;
                        let (local, wildcard) = asset_material_slots(
                            &overrides.materials,
                            Some(doc),
                            doc.materials().len(),
                            fbx,
                        )
                        .with_context(|| format!("asset node {key:?} materials"))?;
                        for primitive in mesh.primitives() {
                            let source = primitive.material().index();
                            let name =
                                source.map_or(wildcard.as_ref(), |slot| local[slot].as_ref());
                            if let Some(name) = name {
                                let slot = *extra_slots.entry(name.clone()).or_insert_with(|| {
                                    slots.push(Some(name.clone()));
                                    slots.len() - 1
                                });
                                node_slots.0.insert((index, source), slot);
                            }
                        }
                    }
                }
                (slots, default)
            }
            _ => (Vec::new(), None),
        };
        Ok(Self {
            slots,
            default,
            node_slots,
        })
    }

    pub(crate) fn select(&self, slot: Option<usize>) -> Option<&str> {
        match slot {
            Some(index) if index < self.slots.len() => self.slots[index].as_deref(),
            _ => self.default.as_deref(),
        }
    }

    pub(crate) fn on_node(&self, node: usize, source: Option<usize>) -> Option<&str> {
        self.select(self.node_slots.slot(node, source))
    }
}
