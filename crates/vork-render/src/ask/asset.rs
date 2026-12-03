//! Source-file metadata in the imported asset's rest pose, before scene placement.
use super::spatial::{Bounds, ImportedPrimitive, include};
use crate::{animation, asset_revision::SourceFiles, import, materials, splats, warnings};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    path::{Path, PathBuf},
};
use vork_scene::{Node, NodeKind, Scene};

const DETAIL_LIMIT: usize = 1024;
const NAME_BYTES: usize = 256;
const WARNING_BYTES: usize = 1024;

pub(super) struct Files<'a> {
    base: &'a Path,
    bound: BTreeMap<PathBuf, (PathBuf, PathBuf)>,
    sources: &'a SourceFiles,
}

impl<'a> Files<'a> {
    pub(super) fn new(
        base: &'a Path,
        scene: &'a Scene,
        resources: Option<&'a Scene>,
        sources: &'a SourceFiles,
    ) -> Result<Self> {
        fn bind(
            authored: &[Node],
            resources: &[Node],
            base: &Path,
            sources: &SourceFiles,
            bound: &mut BTreeMap<PathBuf, (PathBuf, PathBuf)>,
        ) -> Result<()> {
            for (node, resource) in authored.iter().zip(resources) {
                if let (NodeKind::Asset { file, .. }, NodeKind::Asset { file: backing, .. }) =
                    (&node.kind, &resource.kind)
                {
                    let authored = base.join(file);
                    bound
                        .entry(sources.key(&authored)?)
                        .or_insert_with(|| (authored, base.join(backing)));
                }
                bind(&node.children, &resource.children, base, sources, bound)?;
            }
            Ok(())
        }
        let mut bound = BTreeMap::new();
        if let Some(resources) = resources {
            bind(&scene.nodes, &resources.nodes, base, sources, &mut bound)?;
        }
        Ok(Self {
            base,
            bound,
            sources,
        })
    }

    pub(super) fn info(&self, file: &str) -> Result<Value> {
        let collector = warnings::Collector::quiet().with_sources(self.sources);
        let _scope = collector.enter();
        let query = self.base.join(file);
        let (authored, path) = self
            .bound
            .get(&self.sources.key(&query)?)
            .map_or((query.as_path(), query.as_path()), |(authored, backing)| {
                (authored.as_path(), backing.as_path())
            });
        let mut info = crate::failure::contain("the asset inspector", || {
            if splats::is_file(path) {
                gaussian(path)
            } else {
                gltf(path, authored, self.sources)
            }
        })
        .with_context(|| format!("ask: inspect asset {file:?}"))?;
        let warnings = collector.snapshot();
        info["warning_count"] = json!(warnings.len());
        info["warnings"] = json!(
            warnings
                .into_iter()
                .take(DETAIL_LIMIT)
                .map(|mut warning| {
                    if serde_json::to_vec(&warning.requested)
                        .is_ok_and(|bytes| bytes.len() > WARNING_BYTES)
                    {
                        warning.requested = Value::Null;
                    }
                    warning.dropped = bounded(&warning.dropped, WARNING_BYTES).into();
                    warning
                })
                .collect::<Vec<_>>()
        );
        Ok(info)
    }
}

fn bounded(value: &str, max: usize) -> &str {
    &value[..value.floor_char_boundary(max)]
}

fn name(value: Option<&str>) -> Option<&str> {
    value.map(|name| bounded(name, NAME_BYTES))
}

#[derive(Default, Serialize)]
struct Counts {
    triangles: usize,
    vertices: usize,
    instances: usize,
    splats: usize,
    flat_normal_primitives: usize,
}

#[derive(Default, Serialize)]
struct Spaces {
    #[serde(serialize_with = "serialize_bounds")]
    asset: Option<Bounds>,
    #[serde(serialize_with = "serialize_bounds")]
    vork: Option<Bounds>,
}

fn serialize_bounds<S: serde::Serializer>(
    bounds: &Option<Bounds>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    bounds
        .map(|(min, max)| [min.to_array(), max.to_array()])
        .serialize(serializer)
}

impl Spaces {
    fn merge(&mut self, other: &Self) {
        fn merge(target: &mut Option<Bounds>, other: Option<Bounds>) {
            if let Some((min, max)) = other {
                *target = Some(target.map_or((min, max), |(lo, hi)| (lo.min(min), hi.max(max))));
            }
        }
        merge(&mut self.asset, other.asset);
        merge(&mut self.vork, other.vork);
    }
}

#[derive(Serialize)]
struct ImportedNode<'a> {
    index: usize,
    parent: Option<usize>,
    name: Option<&'a str>,
    mesh: Option<usize>,
    camera: Option<usize>,
    light: Option<usize>,
    transform: [f32; 16],
    bounds: Spaces,
}

fn material_has_textures(material: &gltf::Material<'_>, fbx: bool) -> bool {
    let pbr = material.pbr_metallic_roughness();
    let mapped_socket = fbx && material.extras().as_ref()
        .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
        .is_some_and(|extra| extra["maps"].as_object().is_some_and(|maps| !maps.is_empty()));
    mapped_socket || pbr.base_color_texture().is_some()
        || pbr.metallic_roughness_texture().is_some()
        || material.normal_texture().is_some()
        || material.occlusion_texture().is_some()
        || material.emissive_texture().is_some()
        || material
            .transmission()
            .is_some_and(|t| t.transmission_texture().is_some())
        || material
            .volume()
            .is_some_and(|v| v.thickness_texture().is_some())
        || material
            .extensions()
            .into_iter()
            .flat_map(|extensions| extensions.values())
            .filter_map(Value::as_object)
            .flat_map(|fields| fields.iter())
            .any(|(key, value)| {
                key.ends_with("Texture") && value.get("index").is_some_and(Value::is_u64)
            })
}

fn gltf(path: &Path, authored: &Path, files: &SourceFiles) -> Result<Value> {
    let gltf::Gltf { document, blob } = import::open_published(path, Some(files))?;
    materials::warn_gltf_extensions(&document, authored);
    let base = path.parent().unwrap_or(Path::new("."));
    let buffers = import::buffers(&document, Some(base), blob)?;
    for image in document.images() {
        materials::gltf_image_source(
            &image,
            &buffers,
            base,
            authored.parent().unwrap_or(Path::new(".")),
        )?;
    }
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .context("glTF has no scene")?;
    let prefix = authored.file_name().and_then(|file| file.to_str()).unwrap_or("asset");

    let scene_names = import::identity::scene_names(&document, import::fbx::is_file(authored), prefix)?;
    let mut nodes: Vec<ImportedNode<'_>> = Vec::new();
    let mut node_count = 0;
    let mut counts = Counts::default();
    let mut bounds = Spaces::default();
    let mut materials = BTreeSet::new();
    let mut meshes = BTreeMap::new();
    let mut rest_skin = None;
    // Visit in scene order and finish each subtree before its parent.
    let mut roots = scene.nodes().collect::<Vec<_>>();
    roots.reverse();
    let mut stack: Vec<_> = roots
        .into_iter()
        .map(|node| (node, None, Mat4::IDENTITY, Mat4::IDENTITY))
        .collect();
    // Ancestors hold subtree bounds until all children have been visited.
    let mut ancestors: Vec<(Option<usize>, Spaces)> = Vec::new();
    let mut finish = |ancestors: &mut Vec<(Option<usize>, Spaces)>,
                      nodes: &mut Vec<ImportedNode<'_>>| {
        let (row, subtree) = ancestors.pop().unwrap();
        if let Some((_, parent)) = ancestors.last_mut() {
            parent.merge(&subtree);
        } else {
            bounds.merge(&subtree);
        }
        if let Some(row) = row {
            nodes[row].bounds = subtree;
        }
    };
    while let Some((node, parent, asset_parent, vork_parent)) = stack.pop() {
        let depth = parent.map_or(0, |(_, depth): (usize, usize)| depth + 1);
        while ancestors.len() > depth {
            finish(&mut ancestors, &mut nodes);
        }
        if let Some(camera) = node.camera() {
            let name = &scene_names[node.index()];
            crate::lights::imported_camera_inputs(&camera, &name);
        }
        let local = Mat4::from_cols_array_2d(&node.transform().matrix());
        let asset = asset_parent * local;
        let vork = import::transform(vork_parent, local);
        ensure!(
            asset.is_finite() && vork.is_finite(),
            "nonfinite imported node transform"
        );
        // Collapsed placements retain a source frame but contribute no rendered geometry.
        let visible = !crate::collapsed(vork);
        let mut geometry = Spaces::default();
        if let Some(mesh) = node.mesh() {
            counts.instances += 1;
            let primitives = match meshes.entry(mesh.index()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let mut decoded = Vec::new();
                    for primitive in mesh.primitives() {
                        let primitive = ImportedPrimitive::read(primitive, &buffers)?;
                        let corners = primitive.triangles.indices.len();
                        counts.triangles += corners / 3;
                        counts.vertices += if primitive.flat {
                            corners
                        } else {
                            primitive.triangles.positions.len()
                        };
                        counts.flat_normal_primitives += usize::from(primitive.flat);
                        materials.insert(primitive.material());
                        decoded.push(primitive);
                    }
                    entry.insert(decoded)
                }
            };
            let palette = if let Some(skin) = node.skin() {
                if rest_skin.is_none() {
                    rest_skin = Some(animation::Asset::cached(
                        &document,
                        &buffers,
                        &[],
                        base,
                        "",
                        &mut Default::default(),
                    )?);
                }
                let rest = rest_skin.as_ref().unwrap();
                Some(rest.matrices(rest.rest_pose(), node.index(), Some(skin.index())))
            } else {
                None
            };
            let (asset_transform, vork_transform) = if palette.is_some() {
                (Mat4::IDENTITY, Mat4::IDENTITY)
            } else {
                (asset, vork)
            };
            let same_space = visible && asset_transform == vork_transform;
            for primitive in primitives {
                let (points, indices) = primitive.points(
                    &buffers,
                    animation::rest_weights(&node),
                    palette.as_deref(),
                )?;
                for &index in indices {
                    let point = Vec3::from(points[index as usize]);
                    include(&mut geometry.asset, asset_transform.transform_point3(point))?;
                    if visible && !same_space {
                        include(&mut geometry.vork, vork_transform.transform_point3(point))?;
                    }
                }
            }
            if same_space {
                geometry.vork = geometry.asset;
            }
        }
        let row = (nodes.len() < DETAIL_LIMIT).then(|| {
            let row = nodes.len();
            nodes.push(ImportedNode {
                index: node.index(),
                parent: parent.map(|(index, _)| index),
                name: name(node.name()),
                mesh: node.mesh().map(|mesh| mesh.index()),
                camera: node.camera().map(|camera| camera.index()),
                light: node.light().map(|light| light.index()),
                transform: vork.to_cols_array(),
                bounds: Spaces::default(),
            });
            row
        });
        node_count += 1;
        ancestors.push((row, geometry));
        let children: Vec<_> = node.children().collect();
        stack.extend(
            children
                .into_iter()
                .rev()
                .map(|child| (child, Some((node.index(), depth)), asset, vork)),
        );
    }
    while !ancestors.is_empty() {
        finish(&mut ancestors, &mut nodes);
    }

    let primitive_material_count: usize = meshes.values().map(Vec::len).sum();
    let primitive_materials: Vec<_> = meshes
        .iter()
        .flat_map(|(&mesh, primitives)| {
            primitives.iter().enumerate().map(move |(index, primitive)| {
                json!({"mesh":mesh,"primitive":index,"material":primitive.material()})
            })
        })
        .take(DETAIL_LIMIT)
        .collect();
    let material_count = materials.len();
    let materials = materials
        .into_iter()
        .take(DETAIL_LIMIT)
        .map(|index| {
            let material = index.and_then(|index| document.materials().nth(index));
            json!({"index":index,"name":material.as_ref().and_then(|m| name(m.name())),
            "has_textures":material.as_ref().is_some_and(|m| material_has_textures(m, import::fbx::is_file(authored)))})
        })
        .collect::<Vec<_>>();
    let clip_count = document.animations().len();
    let clips = document
        .animations()
        .take(DETAIL_LIMIT)
        .map(|clip| -> Result<Value> {
            let mut duration = if import::fbx::is_file(authored) {
                clip.extras().as_ref().and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
                    .and_then(|extras| extras["fbx_duration"].as_f64()).unwrap_or(0.) as f32
            } else { 0. };
            for channel in clip.channels() {
                let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
                let times = reader.read_inputs().context("animation inputs")?;
                ensure!(times.len() > 0, "empty animation track");
                let mut previous = None;
                for time in times {
                    ensure!(
                        time.is_finite() && time >= 0. && previous.is_none_or(|t| t < time),
                        "invalid animation keys"
                    );
                    previous = Some(time);
                }
                duration = duration.max(previous.unwrap());
            }
            Ok(json!({"index":clip.index(),"name":name(clip.name()),"duration":duration}))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "format":if crate::import::fbx::is_file(authored) {"fbx"} else {"gltf"},"source_to_vork":Mat4::IDENTITY.to_cols_array(),
        "import_convention":{"up":[0,1,0],"front":[0,0,1],"meters_per_unit":1},
        "bounds":bounds,"counts":counts,"nodes":nodes,"node_count":node_count,
        "primitive_materials":primitive_materials,"primitive_material_count":primitive_material_count,
        "materials":materials,"material_count":material_count,"clips":clips,"clip_count":clip_count,
    }))
}

fn gaussian(path: &Path) -> Result<Value> {
    let cloud = splats::read(path, u64::MAX)?;
    let mut bounds = None;
    for point in 0..cloud.metadata.count as usize {
        let (lo, hi) = cloud.shape(point).bounds(3.)?;
        include(&mut bounds, lo)?;
        include(&mut bounds, hi)?;
    }
    let counts = Counts {
        instances: 1,
        splats: cloud.metadata.count as usize,
        ..Default::default()
    };
    Ok(json!({
        "format":if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("spz")) {"spz"} else {"ply"},
        "source_to_vork":Mat4::IDENTITY.to_cols_array(),"import_convention":null,
        "bounds":Spaces {asset:bounds,vork:bounds},"counts":counts,"nodes":[],"node_count":0,
        "primitive_materials":[],"primitive_material_count":0,
        "materials":[],"material_count":0,"clips":[],"clip_count":0,
    }))
}

#[cfg(test)]
mod texture_tests {
    use super::*;

    #[test]
    fn fbx_socket_only_material_has_textures() {
        for socket in ["specular_roughness", "geometry_coat_normal"] {
            let document = json!({
                "asset": {"version": "2.0"},
                "images": [{"uri": "map.png"}],
                "textures": [{"source": 0}],
                "materials": [{"extras": {"maps": {(socket): {"info": {"index": 0}}}}}]
            });
            let asset = gltf::Gltf::from_slice(&serde_json::to_vec(&document).unwrap()).unwrap();
            assert!(material_has_textures(&asset.materials().next().unwrap(), true), "{socket}");
        }
    }
}
