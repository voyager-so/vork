//! Physical draw ranges over evaluated authored occurrences. Addresses in
//! the canvas, including every paint program site, remain source preorder.
use super::*;
use moda_engine::tess::{self, moda_engine_path_types as pt};
use moda_scene::path_instances::PathInstances;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

const MIN_RUN: usize = MIN_PACKED_PATHS;
const MAX_RUN: usize = 1 << 20;
const MAX_VERTICES: usize = 1 << 20;

#[derive(Default)]
pub(super) struct Packing {
    keyed: Option<Arc<HashSet<usize>>>,
    pub ranges: BTreeMap<usize, Range>,
    vertex_budget_split: bool,
    // Local inputs to the partition. Parent/reference topology is also checked by Form.
    classes: Vec<(Class, bool)>,
}

pub(super) struct Range {
    pub end: usize,
    pub row: u32,
    pub run: Arc<PathInstances>,
}

fn placed(node: &Node, value: &Values) -> bool {
    value.visible
        && value.opacity == 1.
        && node.filter.0.is_empty()
        && node.clip_path.is_none()
        && node.mask.is_none()
        && node.blend == v2::MixBlendMode::Normal
        && node.isolation == v2::Isolation::Auto
        && value.transform.rotation.is_none()
        && value.transform.scale == [1.; 3]
        && value.transform.translation[2] == 0.
}

fn solid<'a>(node: &'a Node, value: &Values) -> Option<(&'a PathItem, [f32; 4])> {
    let Kind::Path(path) = &node.kind else {
        return None;
    };
    // A range only carries RGBA. Keep both original paint bindings on the
    // ordinary path, even if this sample happens to suppress its stroke.
    if !matches!(&path.fill, PaintSource::Color(_))
        || !matches!(&path.stroke, PaintSource::None | PaintSource::Color(_))
    {
        return None;
    }
    let paint = value.path.as_ref().unwrap_or(&path.values);
    if paint.fill_opacity != 1. {
        return None;
    }
    let [fill, stroke] = path.paints(paint);
    if !matches!(stroke.as_ref(), PaintSource::None) {
        return None;
    }
    Some((path, fill.colour()?))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Barrier,
    Parent,
    Individual,
    Solid { opaque: bool },
}

#[derive(Clone, Copy)]
struct Solid<'a> {
    path: &'a PathItem,
    rgba: [u8; 4],
}

fn classify<'a>(
    node: &'a Node,
    value: &Values,
    parent: bool,
    keyed: bool,
) -> (Class, Option<Solid<'a>>) {
    if !parent && (keyed || !matches!(node.kind, Kind::Path(_))) {
        return (Class::Individual, None);
    }
    // A resolved picture owns its descendants. Their path rows belong to the picture's local canvas.
    if matches!(node.kind, Kind::World { .. }) || !placed(node, value) {
        return (Class::Barrier, None);
    }
    if parent {
        return (Class::Parent, None);
    }
    if let Some((path, color)) = solid(node, value) {
        let exact =
            |v: f32| Number::from_f32_shortest(v).and_then(|n| n.as_f64()) == Some(f64::from(v));
        if exact(value.transform.translation[0]) && exact(value.transform.translation[1]) {
            let rgba = vork_std::moda::color_bytes(color);
            return (
                Class::Solid {
                    opaque: rgba[3] == 255,
                },
                Some(Solid { path, rgba }),
            );
        }
    }
    (Class::Individual, None)
}

impl Packing {
    pub fn build(page: &Page, nodes: &[&Node], values: &[Values], old: Option<&Self>) -> Self {
        let mut packing = Self {
            keyed: page.keyed.clone(),
            ..Default::default()
        };
        if nodes.len() < MIN_RUN || page.scale != [1.; 2] || page.offset != [0.; 2] {
            return packing;
        }
        #[cfg(any(test, feature = "packing-oracle"))]
        if !page.packing {
            return packing;
        }
        let Some(keyed) = &page.keyed else {
            return packing;
        };
        let mut referenced = vec![false; nodes.len()];
        let mut children = vec![false; nodes.len()];
        for node in nodes {
            if let Some(parent) = node.parent {
                children[parent] = true;
            }
            for target in [node.mask, node.clip_path].into_iter().flatten() {
                referenced[target] = true;
            }
        }
        let mut partition = Partitioner::new(values, old);
        let mut allowed = Vec::with_capacity(nodes.len());
        let mut span = None;
        let mut start = 0;
        // Delay tessellation until enough structurally compatible leaves have
        // arrived. Short spans never allocate a mesh table.
        let mut pending = Vec::with_capacity(MIN_RUN - 1);
        for (i, node) in nodes.iter().enumerate() {
            let (class, candidate) = classify(node, &values[i], children[i], keyed.contains(&i));
            packing.classes.push((class, children[i]));
            let admitted =
                !referenced[i] && node.parent.is_none_or(|p| allowed[p]) && class != Class::Barrier;
            allowed.push(admitted);
            let candidate = candidate.filter(|_| admitted);
            let key = candidate.map(|_| (node.parent, class));
            if span != key {
                partition.emit(i);
                pending.clear();
                span = key;
                start = i;
            }
            if let Some(candidate) = candidate {
                if i - start < MIN_RUN - 1 {
                    pending.push(candidate);
                } else {
                    for (j, entry) in pending.drain(..).enumerate() {
                        partition.push(start + j, entry);
                    }
                    partition.push(i, candidate);
                }
            }
        }
        partition.emit(nodes.len());
        packing.ranges = partition.ranges;
        packing.vertex_budget_split = partition.vertex_budget_split;
        packing
    }

    pub fn containing(&self, i: usize) -> Option<usize> {
        let (&first, range) = self.ranges.range(..=i).next_back()?;
        (i < range.end).then_some(first)
    }

    /// Read logical draw extents from the same mesh vertices and model precision
    /// as individual draws. Every member keeps its source address for selection.
    pub fn measure(
        range: &Range,
        first: usize,
        parent: [f64; 2],
        wanted: &HashSet<usize>,
        boxes: &mut [Option<[f64; 4]>],
    ) -> Option<[f64; 4]> {
        range.run.world_extents(parent, |ordinal, bounds| {
            if wanted.contains(&(first + ordinal)) {
                boxes[first + ordinal] = Some(bounds);
            }
        })
    }

    /// Stage replacement columns before mutating the installed scene. Returning
    /// None requests a new physical partition of the same occurrence table.
    pub fn edits<'a>(
        &self,
        page: &Page,
        nodes: &impl Fn(usize) -> &'a Node,
        values: &[Values],
        changed: &[(usize, u8)],
    ) -> Option<Vec<(usize, Arc<PathInstances>)>> {
        if self.keyed != page.keyed {
            return None;
        }
        let mut dirty = BTreeSet::new();
        if !self.classes.is_empty() {
            let keyed = page.keyed.as_ref()?;
            for &(i, what) in changed {
                let (previous, parent) = self.classes[i];
                // A translation leaves an ancestor's identity linear map and eligibility intact.
                if parent && what == change::TRANSLATION {
                    continue;
                }
                let (class, _) = classify(nodes(i), &values[i], parent, keyed.contains(&i));
                if class != previous {
                    return None;
                }
                // REST can change which authored geometry first exhausts a
                // shared vertex table, even if its set of meshes is unchanged.
                if self.vertex_budget_split
                    && what & change::REST != 0
                    && matches!(class, Class::Solid { .. })
                {
                    return None;
                }
                if let Some(first) = self.containing(i) {
                    dirty.insert(first);
                } else if matches!(class, Class::Solid { .. }) && what & change::REST != 0 {
                    // Tessellation may now succeed for a previously rejected range.
                    return None;
                }
            }
        }
        dirty
            .into_iter()
            .map(|first| {
                let r = &self.ranges[&first];
                let mut partition = Partitioner::new(values, Some(self));
                for (i, value) in values.iter().enumerate().take(r.end).skip(first) {
                    let (path, color) = solid(nodes(i), value)?;
                    partition.push(
                        i,
                        Solid {
                            path,
                            rgba: vork_std::moda::color_bytes(color),
                        },
                    );
                }
                partition.emit(r.end);
                let updated = partition.ranges.remove(&first)?;
                if updated.end != r.end {
                    return None;
                }
                Some((first, updated.run))
            })
            .collect()
    }
}

/// Keep existing mesh and palette indices where they still fit the compact table.
/// Editing the first occurrence of a style must not renumber every later page.
fn stable_indices<K: Eq + std::hash::Hash>(
    current: impl ExactSizeIterator<Item = K>,
    previous: impl Iterator<Item = K>,
) -> Vec<usize> {
    let n = current.len();
    let previous: HashMap<_, _> = previous.take(n).enumerate().map(|(i, k)| (k, i)).collect();
    let mut used = vec![false; n];
    let found: Vec<_> = current
        .map(|key| {
            previous
                .get(&key)
                .copied()
                .filter(|&i| !std::mem::replace(&mut used[i], true))
        })
        .collect();
    let mut free = (0..n).filter(|&i| !used[i]);
    found
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| free.next().unwrap()))
        .collect()
}

fn mesh_keys<'a>(
    positions: &'a [[f32; 2]],
    meshes: &'a [[u32; 2]],
) -> impl ExactSizeIterator<Item = &'a [u8]> {
    meshes.iter().map(|&[first, count]| {
        bytemuck::cast_slice(&positions[first as usize..(first + count) as usize])
    })
}

type Mesh = moda_engine::seams::TessellatedGeometry;

fn fill_mesh(path: &PathItem) -> Arc<Mesh> {
    let commands = match &path.points {
        Points::Compact(points) => {
            pt::cmds_from_path_points(moda_scene::path_points::PathPoints::Compact(points))
        }
        Points::Json(points) => pt::cmds_from_node_points(points),
    };
    let rule = match path.fill_rule {
        v2::FillRule::NonZero => pt::FillRule::NonZero,
        v2::FillRule::EvenOdd => pt::FillRule::EvenOdd,
    };
    tess::tessellate_combined_cached(
        &commands,
        0.,
        tess::PathClosure::from_field(&path.closed),
        None,
        None,
        0.,
        pt::LineCap::Butt,
        pt::LineJoin::Miter,
        rule,
        pt::StrokeAlign::Center,
    )
}

#[derive(Default)]
struct MeshTable {
    paths: HashMap<(*const PathGeometry, u8), u32>,
    canonical: HashMap<*const Mesh, u32>,
    geometries: Vec<Arc<Mesh>>,
    vertices: usize,
}

#[derive(Default)]
struct RunBuilder {
    meshes: MeshTable,
    palette: HashMap<[u8; 4], u32>,
    colors: Vec<[f32; 4]>,
    indexed: Vec<(u32, u32)>,
}

struct Partitioner<'a> {
    values: &'a [Values],
    old: Option<&'a Packing>,
    run: RunBuilder,
    ranges: BTreeMap<usize, Range>,
    vertex_budget_split: bool,
    rejected: Option<(*const PathGeometry, u8)>,
}

impl<'a> Partitioner<'a> {
    fn new(values: &'a [Values], old: Option<&'a Packing>) -> Self {
        Self {
            values,
            old,
            run: RunBuilder::default(),
            ranges: BTreeMap::new(),
            vertex_budget_split: false,
            rejected: None,
        }
    }

    fn emit(&mut self, end: usize) {
        let run = std::mem::take(&mut self.run);
        let count = run.indexed.len();
        if count < MIN_RUN {
            return;
        }
        let first = end - count;
        let previous = self.old.and_then(|p| p.ranges.get(&first)).map(|r| &r.run);
        let run = run.finish(&self.values[first..end], previous);
        self.ranges.insert(first, Range { end, row: 0, run });
    }

    /// Resolve each new mesh while assigning its occurrence. Rejection ends
    /// the range. Budget exhaustion emits the prefix and carries the already
    /// resolved mesh straight into the next table.
    fn push(&mut self, i: usize, solid: Solid<'_>) {
        if self.run.indexed.len() == MAX_RUN {
            self.emit(i);
        }
        let path = solid.path;
        let key = (Arc::as_ptr(&path.geometry), path.fill_rule as u8);
        let mesh = if let Some(&index) = self.run.meshes.paths.get(&key) {
            index
        } else {
            if self.rejected == Some(key) {
                self.emit(i);
                return;
            }
            let geometry = fill_mesh(path);
            let count = geometry.vertex_count as usize;
            if count == 0 || geometry.fill_dropped.is_some() || count > MAX_VERTICES {
                self.rejected = Some(key);
                self.emit(i);
                return;
            }
            let address = Arc::as_ptr(&geometry);
            let index = if let Some(&index) = self.run.meshes.canonical.get(&address) {
                index
            } else {
                if self.run.meshes.vertices + count > MAX_VERTICES {
                    self.emit(i);
                    self.vertex_budget_split = true;
                }
                let meshes = &mut self.run.meshes;
                let index = meshes.geometries.len() as u32;
                meshes.geometries.push(geometry);
                meshes.canonical.insert(address, index);
                meshes.vertices += count;
                index
            };
            self.run.meshes.paths.insert(key, index);
            index
        };
        let run = &mut self.run;
        let style = *run.palette.entry(solid.rgba).or_insert_with(|| {
            let id = run.colors.len() as u32;
            run.colors
                .push(solid.rgba.map(|v| (f64::from(v) / 255.) as f32));
            id
        });
        run.indexed.push((mesh, style));
    }
}

impl RunBuilder {
    fn finish(
        self,
        values: &[Values],
        previous: Option<&Arc<PathInstances>>,
    ) -> Arc<PathInstances> {
        let Self {
            meshes,
            mut colors,
            mut indexed,
            ..
        } = self;
        let mut positions = Vec::with_capacity(meshes.vertices);
        let mut mesh_ranges = Vec::with_capacity(meshes.geometries.len());
        let mut local_bounds = Vec::with_capacity(meshes.geometries.len());
        for geometry in meshes.geometries {
            mesh_ranges.push([positions.len() as u32, geometry.vertex_count]);
            positions.extend(geometry.positions.chunks_exact(2).map(|p| [p[0], p[1]]));
            local_bounds.push(geometry.bounds);
        }
        if let Some(old) = previous {
            if *old.colors != colors {
                let key = |c: &[f32; 4]| c.map(f32::to_bits);
                let slots = stable_indices(colors.iter().map(key), old.colors.iter().map(key));
                let mut ordered = vec![[0.; 4]; colors.len()];
                for (color, &slot) in colors.iter().zip(&slots) {
                    ordered[slot] = *color;
                }
                colors = ordered;
                for (_, color) in &mut indexed {
                    *color = slots[*color as usize] as u32;
                }
            }
            if *old.meshes != mesh_ranges || *old.positions != positions {
                let slots = stable_indices(
                    mesh_keys(&positions, &mesh_ranges),
                    mesh_keys(&old.positions, &old.meshes),
                );
                let mut ordered = vec![0; slots.len()];
                for (mesh, &slot) in slots.iter().enumerate() {
                    ordered[slot] = mesh;
                }
                let mut vertices = Vec::with_capacity(positions.len());
                let mut ranges = Vec::with_capacity(slots.len());
                let mut bounds = Vec::with_capacity(slots.len());
                for mesh in ordered {
                    let [first, count] = mesh_ranges[mesh];
                    ranges.push([vertices.len() as u32, count]);
                    vertices
                        .extend_from_slice(&positions[first as usize..(first + count) as usize]);
                    bounds.push(local_bounds[mesh]);
                }
                positions = vertices;
                mesh_ranges = ranges;
                local_bounds = bounds;
                for (mesh, _) in &mut indexed {
                    *mesh = slots[*mesh as usize] as u32;
                }
            }
        }
        let mut records = vec![[0; 4]; values.len()];
        let bounds = records
            .par_chunks_mut(2048)
            .zip(values.par_chunks(2048))
            .zip(indexed.par_chunks(2048))
            .map(|((records, nodes), indices)| {
                let mut bounds = None;
                for ((record, node), &(mesh, color)) in records.iter_mut().zip(nodes).zip(indices) {
                    let [x, y, _] = node.transform.translation;
                    *record = [x.to_bits(), y.to_bits(), mesh, color];
                    let [l, t, w, h] = local_bounds[mesh as usize].map(f64::from);
                    bounds = Some(crate::canvas::union(
                        bounds,
                        [
                            l + f64::from(x),
                            t + f64::from(y),
                            l + w + f64::from(x),
                            t + h + f64::from(y),
                        ],
                    ));
                }
                bounds
            })
            .try_reduce_with(|a, b| Some(crate::canvas::union(Some(a), b)))
            .flatten()
            .expect("nonempty ordered range");
        let [l, t, r, b] = bounds;
        PathInstances::new(
            positions,
            mesh_ranges,
            colors,
            records,
            [l, t, r - l, b - t].map(|v| v as f32),
            previous,
        )
    }
}
