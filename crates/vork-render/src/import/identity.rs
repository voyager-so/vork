//! Source addresses mapped to dense document indices for asset installation.
use anyhow::{Context, Result, bail};
use std::collections::HashMap;

fn escape(name: &str) -> String {
    name.replace('%', "%25")
        .replace('/', "%2F")
        .replace('#', "%23")
}

pub(super) fn segment(name: &str, id: i64, duplicate: bool) -> String {
    let name = escape(name);
    if duplicate || name.is_empty() {
        format!("{name}#{id}")
    } else {
        name
    }
}

struct Entry {
    index: usize,
    id: Option<i64>,
    path: String,
}

pub(crate) struct Identities(Vec<Entry>);

impl Identities {
    pub(crate) fn resolve(&self, key: &str) -> Result<usize> {
        let id = key.strip_prefix('#').and_then(|s| s.parse::<i64>().ok());
        let full_path = key.starts_with('/') && self.0.iter().any(|entry| entry.path == key);
        let matches: Vec<_> = self
            .0
            .iter()
            .filter(|entry| {
                if let Some(id) = id {
                    return entry.id == Some(id);
                }
                if full_path {
                    return entry.path == key;
                }
                let leaf = entry.path.rsplit('/').next().unwrap_or_default();
                let name = leaf.split('#').next().unwrap_or_default();
                leaf == key || urlencoding::decode(name).is_ok_and(|s| s == key)
            })
            .collect();
        match matches.as_slice() {
            [one] => Ok(one.index),
            [] => bail!("unknown asset override {key:?}. Inspect the asset and use a source path."),
            _ => bail!(
                "ambiguous asset override {key:?}. Use one of {}",
                matches
                    .iter()
                    .map(|e| e.path.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

pub(crate) fn bind_node_overrides(
    doc: &gltf::Document,
    fbx: bool,
    overrides: &mut vork_scene::Table<vork_scene::AssetNodeOverrides>,
) -> Result<()> {
    if overrides.is_empty() {
        return Ok(());
    }
    let identities = nodes(doc, fbx)?;
    for (key, value) in std::mem::take(overrides) {
        let key = format!("#{}", identities.resolve(&key)?);
        anyhow::ensure!(
            overrides.insert(key.clone(), value).is_none(),
            "multiple overrides target {key}"
        );
    }
    Ok(())
}

fn node_leaf(name: &str, fbx: bool) -> &str {
    if fbx {
        name.rsplit('/')
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("")
    } else {
        name
    }
}

/// External clips bind by the original object name across files. FBX document
/// names carry escaped hierarchy paths for overrides.
pub(crate) fn clip_node_name(name: Option<&str>, fbx: bool) -> Option<std::borrow::Cow<'_, str>> {
    let leaf = node_leaf(name?, fbx);
    if leaf.is_empty() {
        None
    } else if fbx {
        urlencoding::decode(leaf).ok()
    } else {
        Some(leaf.into())
    }
}

/// Scene names retain unique glTF names. FBX uses the escaped leaf of its
/// source path. Unnamed and repeated leaves use the source number.
pub(crate) fn scene_names(doc: &gltf::Document, fbx: bool, prefix: &str) -> Result<Vec<String>> {
    let mut counts = HashMap::new();
    for node in doc.nodes() {
        *counts
            .entry(node_leaf(node.name().unwrap_or(""), fbx))
            .or_insert(0usize) += 1;
    }
    doc.nodes()
        .map(|node| {
            let name = node_leaf(node.name().unwrap_or(""), fbx);
            let key = if !name.is_empty()
                && counts[&name] == 1
                && !name
                    .strip_prefix('#')
                    .is_some_and(|n| n.parse::<i64>().is_ok())
            {
                name.to_owned()
            } else {
                let id = if fbx {
                    imported(node.index(), node.name(), node.extras())?.id
                        .context("FBX node without a unique leaf needs a source ID")?
                } else {
                    node.index() as i64
                };
                format!("#{id}")
            };
            Ok(format!("{prefix}/{key}"))
        })
        .collect()
}

fn imported(index: usize, path: Option<&str>, extras: &gltf::json::Extras) -> Result<Entry> {
    #[derive(serde::Deserialize)]
    struct Source {
        source_id: Option<i64>,
    }
    let source: Source =
        serde_json::from_str(extras.as_ref().context("missing FBX identity")?.get())?;
    Ok(Entry {
        index,
        id: source.source_id,
        path: path.context("missing FBX path")?.into(),
    })
}

fn children(parent: &str, siblings: &[(usize, &str)]) -> Vec<Entry> {
    let mut counts = HashMap::<_, usize>::new();
    for &(_, name) in siblings {
        *counts.entry(name).or_default() += 1;
    }
    siblings
        .iter()
        .map(|&(index, name)| {
            let id = index as i64;
            Entry {
                index,
                id: Some(id),
                path: format!("{parent}/{}", segment(name, id, counts[name] > 1)),
            }
        })
        .collect()
}

pub(crate) fn materials(doc: &gltf::Document, fbx: bool) -> Result<Identities> {
    if fbx {
        return doc
            .materials()
            .filter(|m| super::fbx::source_slot(m).is_none())
            .map(|m| imported(m.index().unwrap(), m.name(), m.extras()))
            .collect::<Result<_>>()
            .map(Identities);
    }
    let names = doc
        .materials()
        .map(|m| (m.index().unwrap(), m.name().unwrap_or("")))
        .collect::<Vec<_>>();
    Ok(Identities(children("/Materials", &names)))
}

pub(crate) fn nodes(doc: &gltf::Document, fbx: bool) -> Result<Identities> {
    if fbx {
        return doc
            .nodes()
            .map(|n| imported(n.index(), n.name(), n.extras()))
            .collect::<Result<_>>()
            .map(Identities);
    }
    let mut roots = vec![true; doc.nodes().len()];
    for child in doc.nodes().flat_map(|n| n.children()) {
        roots[child.index()] = false;
    }
    let nodes: Vec<_> = doc.nodes().collect();
    let siblings = |indices: Vec<usize>| {
        indices
            .into_iter()
            .map(|i| (i, nodes[i].name().unwrap_or("")))
            .collect::<Vec<_>>()
    };
    let mut pending = children(
        "",
        &siblings(
            doc.nodes()
                .filter(|n| roots[n.index()])
                .map(|node| node.index())
                .collect(),
        ),
    );
    let mut entries = Vec::new();
    while let Some(entry) = pending.pop() {
        pending.extend(children(
            &entry.path,
            &siblings(
                nodes[entry.index]
                    .children()
                    .map(|node| node.index())
                    .collect(),
            ),
        ));
        entries.push(entry);
    }
    Ok(Identities(entries))
}

#[cfg(test)]
pub(super) fn assert_scene_target(
    doc: &gltf::Document,
    fbx: bool,
    target: &str,
    local: usize,
) -> Result<()> {
    let names = scene_names(doc, fbx, "actor")?;
    let mut nodes = vec![
        crate::EvalNode {
            node: serde_json::from_value(serde_json::json!({"name":"observer","target":target}))?,
            world: glam::Mat4::IDENTITY,
            parent: None,
            dynamic: false,
            camera: None,
            embedded: None,
        },
        crate::EvalNode {
            node: serde_json::from_value(serde_json::json!({"name":"actor"}))?,
            world: glam::Mat4::IDENTITY,
            parent: None,
            dynamic: false,
            camera: None,
            embedded: None,
        },
    ];
    crate::lights::import(
        doc,
        1,
        0,
        glam::Mat4::IDENTITY,
        &names,
        &[target].into_iter().collect(),
        &Default::default(),
        &mut nodes,
        &mut Default::default(),
    )?;
    let plan = crate::targets::Plan::compile(&mut nodes)?;
    let index = plan.aims[0].unwrap().node().unwrap();
    assert_eq!(nodes[index].embedded.unwrap().1, local);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gltf_scene_target_uses_document_index() -> Result<()> {
        let doc = gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0,1]}],"nodes":[{"name":"Body"},{"translation":[4,0,0]}]}"#)?.document;
        super::assert_scene_target(&doc, false, "actor/#1", 1)?;
        super::assert_scene_target(&doc, false, "actor/Body", 0)
    }

    #[test]
    fn skin_joint_is_an_aim_target() -> Result<()> {
        let (doc, _, _) = gltf::import_slice(include_bytes!("../../tests/goldens/skinned-box.gltf"))?;
        let joint = doc.skins().next().unwrap().joints().next().unwrap();
        let address = format!("actor/{}", joint.name().unwrap());
        super::assert_scene_target(&doc, false, &address, joint.index())
    }

    #[test]
    fn gltf_override_addresses() -> Result<()> {
        let doc = gltf::Gltf::from_slice(br##"{"asset":{"version":"2.0"},"nodes":[{"name":"A/%#","children":[1,2]},{"name":"Part"},{"name":"Part"}],"materials":[{"name":"Coat"},{"name":"Coat"}]}"##)?.document;
        let nodes = nodes(&doc, false)?;
        for key in ["/A%2F%25%23/Part#2", "Part#2", "#2"] {
            assert_eq!(nodes.resolve(key)?, 2);
        }
        assert!(
            nodes
                .resolve("Part")
                .unwrap_err()
                .to_string()
                .contains("/A%2F%25%23/Part#1")
        );
        let materials = materials(&doc, false)?;
        for key in ["/Materials/Coat#1", "Coat#1", "#1"] {
            assert_eq!(materials.resolve(key)?, 1);
        }
        Ok(())
    }
}
