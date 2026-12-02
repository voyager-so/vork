//! Retained path dispatch. The kernel uses the raster material table, surface
//! evaluation and programs (hit.slang), and the same per-frame TLAS/light
//! buffer; no second geometry, material or lighting install.
use crate::pipelines::buffer_entry;
use crate::*;
use vork_slang::renderer_registry::{
    REG_PATH_ANALYTIC_TERMS, REG_PATH_FIELD_BASE, REG_PATH_MEDIUM_PHASE_TERM,
    REG_PATH_MESH_BASE, REG_PATH_SURFACE_TERMS,
};

mod pool;

// Matches PathSettings in staged_transport.slang.
#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PathUniform {
    bounces: [u32; 4], limits: [u32; 4], clamp: [u32; 4],
    // Sample planes of the current launch, seed, sampling flags, output flags.
    sampling: [u32; 4],
    adaptive: [u32; 4],
    // Boundary descriptor offset, subsurface descriptor offset, absolute first row, solid owner count.
    boundaries: [u32; 4],
    environment: [u32; 4],
    implicit: [u32;4],
    matte: [u32; 4],
    propagation: [u32; 4],
    // Initial sample planes, total planes, output word offset, round count.
    pool: [u32; 4],
    // First column, first row, skipped row period and row stride of the current launch.
    tile: [u32; 4],
    // Metal queue-count address, direct reset width and camera launch width.
    #[cfg(target_os="macos")]
    metal_dispatch: [u32;4],
    // Total connection terms, round RNG offset, optional camera end, first round header.
    queue_layout: [u32; 4],
    authored_flight: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<PathUniform>() == if cfg!(target_os="macos") {240} else {224});

/// Renderer object rows are split by material primitives and reordered during
/// draw grouping. Recover the authored mesh-instance identity of every row,
/// across all its material groups (u32::MAX for rows no draw uses).
/// This must never use a material ID, output segmentation ID, or TLAS primitive.
pub(crate) fn mesh_identities(draws: &[install::Draw], roots: &[install::MeshRoot]) -> Result<Vec<u32>> {
    let mut identities=std::collections::HashMap::new();
    let mut objects=vec![u32::MAX;roots.len()];
    for draw in draws {
        for object in draw.instances.clone() {
            let root=&roots[object as usize];
            let key=(root.node,draw.gltf_path.clone(),root.instance_index);
            let next=u32::try_from(identities.len()).context("too many mesh identities")?;
            objects[object as usize]=*identities.entry(key).or_insert(next);
        }
    }
    Ok(objects)
}

/// Dielectric solids: mesh instances with a solid-transmission material group.
#[derive(Default)]
pub(crate) struct Solids {
    /// Per object row: its solid if the row's material transmits, else u32::MAX.
    pub(crate) boundaries: Vec<u32>,
    /// Per object row: the solid owning the row's mesh instance, opaque groups included.
    pub(crate) owners: Vec<u32>,
    pub(crate) count: u32,
}
pub(crate) fn solids(draws: &[install::Draw], roots: &[install::MeshRoot], materials: &[Material]) -> Result<Solids> {
    solids_for(draws, roots, |material|materials[material].solid_transmission)
}
pub(crate) fn solids_for(draws: &[install::Draw], roots: &[install::MeshRoot], transmits:impl Fn(usize)->bool) -> Result<Solids> {
    if !draws.iter().any(|d| transmits(d.material)) {return Ok(Solids::default());}
    let meshes = mesh_identities(draws, roots)?;
    // Mesh identities are dense from 0; u32::MAX marks rows no draw uses.
    let mut solid_of = vec![u32::MAX; meshes.iter().filter(|&&m| m != u32::MAX).map(|&m| m as usize + 1).max().unwrap_or(0)];
    let mut boundaries = vec![u32::MAX; roots.len()];
    let mut count = 0u32;
    for draw in draws.iter().filter(|d| transmits(d.material)) {
        for object in draw.instances.clone() {
            let solid = &mut solid_of[meshes[object as usize] as usize];
            if *solid == u32::MAX {
                *solid = count;
                count = count.checked_add(1).context("too many path dielectric boundaries")?;
            }
            boundaries[object as usize] = *solid;
        }
    }
    let owners = meshes.iter().map(|&mesh| solid_of.get(mesh as usize).copied().unwrap_or(u32::MAX)).collect();
    Ok(Solids { boundaries, owners, count })
}

/// Check all material ranges together, so a range boundary can close against
/// another range and excess uses of an edge still invalidate the proof.
fn closed_edges<K: Ord + std::hash::Hash + Copy>(triangles: impl Iterator<Item = [K; 3]>) -> bool {
    let (edges, collapsed) = crate::geometry::triangle_edge_uses(triangles);
    !collapsed && edges.values().all(|&uses| uses == (2, 0))
}

fn triangles(indices: &[u32]) -> impl Iterator<Item = [u32; 3]> + '_ {
    indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]])
}

struct BoundaryRange<'a> {
    geometry: &'a crate::geometry::Geometry,
    start: usize,
    end: usize,
    deform: bool,
}

impl BoundaryRange<'_> {
    fn key(&self) -> (usize, usize, usize, bool) {
        (std::ptr::from_ref(self.geometry).addr(), self.start, self.end, self.deform)
    }

    fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + '_ {
        triangles(&self.geometry.indices[self.start..self.end])
    }
}

fn boundary_closed(ranges: &[BoundaryRange<'_>], welds: &mut std::collections::HashMap<usize, Vec<[u32; 3]>>) -> bool {
    // Authored indices are local to one geometry. Check them before looking
    // for attribute splits in static geometry.
    if ranges.chunk_by(|a, b| std::ptr::eq(a.geometry, b.geometry))
        .all(|group| closed_edges(group.iter().flat_map(BoundaryRange::triangles)))
    {
        return true;
    }
    for range in ranges.iter().filter(|range| !range.deform) {
        welds.entry(range.key().0).or_insert_with(|| {
            // The proof describes the rendered boundary. A tolerance would
            // seal real gaps in the proof while leaving them in the geometry.
            range.geometry.vertices.iter().map(|v| crate::geometry::weld_key(v.POSITION)).collect()
        });
    }
    let welds = &*welds;
    closed_edges(ranges.iter().flat_map(|range| {
        let address = range.key().0;
        range.triangles().map(move |triangle| triangle.map(|index| {
            // Deformation can open a split seam. Its indices remain local.
            if range.deform { (address, [index, 0, 0]) }
            else { (0, welds[&address][index as usize]) }
        }))
    }))
}

/// Closure belongs to the owning mesh instance regardless of which material
/// group caused it to be tracked. The proof follows the root as rows are regrouped.
pub(crate) fn prove_solid_closure(solids: &Solids, draws: &[install::Draw], roots: &mut [install::MeshRoot], displaces: impl Fn(usize) -> bool) {
    if solids.count == 0 { return; }
    let mut ranges: Vec<_> = (0..solids.count).map(|_| Vec::new()).collect();
    let mut unknown = vec![false; solids.count as usize];
    for draw in draws {
        let mut owners: Vec<_> = draw.instances.clone()
            .filter_map(|row| solids.owners.get(row as usize).copied().filter(|&id| id != u32::MAX))
            .collect();
        owners.sort_unstable();
        owners.dedup();
        for owner in owners {
            let id = owner as usize;
            if displaces(draw.material) {
                unknown[id] = true;
            } else if let Some(geometry) = &draw.exit_geometry {
                let start = draw.primitive_start as usize * 3;
                ranges[id].push(BoundaryRange {
                    geometry, start, end: start + draw.count as usize, deform: draw.deform.is_some(),
                });
            } else {
                unknown[id] = true;
            }
        }
    }
    let mut cache = std::collections::HashMap::new();
    let mut welds = std::collections::HashMap::new();
    let closed: Vec<_> = ranges.iter_mut().zip(unknown).map(|(ranges, unknown)| {
        if unknown { return false; }
        ranges.sort_unstable_by_key(BoundaryRange::key);
        let key: Vec<_> = ranges.iter().map(BoundaryRange::key).collect();
        *cache.entry(key).or_insert_with(|| boundary_closed(ranges, &mut welds))
    }).collect();
    for (root, &owner) in roots.iter_mut().zip(&solids.owners) {
        root.closed_solid = closed.get(owner as usize).copied().unwrap_or(false);
    }
}

/// A path solid's bounds in its object space and the object row whose transform places them.
pub(crate) struct PathSolid {
    pub(crate) lo: Vec3, pub(crate) hi: Vec3, pub(crate) row: u32,
    /// Conservative world-space surface bounds; moving/unknown geometry is infinite.
    pub(crate) contact_bounds: (Vec3,Vec3),
    /// Rest bounds of a closed, consistently placed domain. Shadow discovery
    /// refits deforming domains from the existing evaluated geometry bounds.
    pub(crate) shadow_bounds: Option<(Vec3,Vec3)>,
    /// World bounds of a closed solid that never moves or changes shape: every
    /// point the kernel lets it hold lies within them (placed_bounds). None for
    /// open, deforming, compute-placed or animated solids, which may hold any point.
    pub(crate) rest_bounds: Option<(Vec3,Vec3)>,
}

#[derive(Default)]
pub(crate) struct Occupancy {
    pub(crate) solids: Vec<PathSolid>,
    pub(crate) overlap: u32,
}

impl Occupancy {
    pub(crate) fn kernel_capacity(&self) -> u32 {
        kernel_boundaries(self.overlap)
    }

    pub(crate) fn refraction_capacity(&self, enabled: bool) -> u32 {
        // Thin-only walks retain a slot to distinguish them from disabled transport.
        if enabled { self.kernel_capacity().max(1) } else { 0 }
    }

    pub(crate) fn camera_exterior(&self, origins: impl FnOnce() -> Result<Option<Vec<(Vec3, f32)>>>) -> Result<bool> {
        Ok(self.solids.is_empty() || camera_exterior(&self.solids, origins()?.as_deref()))
    }
}

/// Each solid's bounds in its object space (the union of its material groups'
/// draw bounds); ±inf for solids that deform, displace, are compute-instanced,
/// whose groups do not share one transform, or that are open (a water plane, a
/// single-surface pane): an open solid stays the half-space its faces bound.
///
/// Also returns the occupancy capacity: a bound on how many solids' bounds can
/// hold one point at one time. Solids that never move overlap as their world
/// bounds do. A solid moved by animation moves rigidly with the nearest node on
/// its chain that animates itself (a transform track, an aim, a glTF clip); the
/// solids moved by one such node keep their relative placement, so they overlap
/// as their bounds do in that node's frame, whatever it does over time, scale
/// 0 included. Each such group can overlap anything, so their capacities add.
/// Animated materials do not move geometry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occupancy(solids: &Solids, draws: &[install::Draw], roots: &[install::MeshRoot], nodes: &[install::EvalNode], objects: &[Object], compute: Option<&crate::compute::Compute>, animation: &crate::animation::Plan, targets: &crate::targets::Plan) -> Occupancy {
    const EMPTY: (Vec3, Vec3) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let count = solids.count as usize;
    if count == 0 {return Occupancy::default();}
    let mut local = vec![EMPTY; count];
    let mut first = vec![None::<usize>; count];
    let mut unbounded = vec![false; count];
    let mut geometry_unbounded=vec![false;count];
    let mut moving_geometry = vec![false; count];
    for (index, draw) in draws.iter().enumerate() {
        let moves = draw.evaluated() || compute.is_some_and(|c|c.computed_draw(index));
        for object in draw.instances.clone() {
            let object = object as usize;
            let Some(&id) = solids.owners.get(object).filter(|&&id| id != u32::MAX) else {continue};
            let id = id as usize;
            local[id] = (local[id].0.min(draw.bounds.0), local[id].1.max(draw.bounds.1));
            moving_geometry[id] |= moves;
            let placement_unbounded=compute.is_some_and(|c|c.computed_draw(index)) || first[id].is_some_and(|other| !roots[other].same_placement(&roots[object]));
            geometry_unbounded[id] |= placement_unbounded;
            unbounded[id] |= placement_unbounded;
            first[id].get_or_insert(object);
            unbounded[id] |= !roots[object].closed_solid;
        }
    }
    let placed = |id: usize, model: Mat4| placed_bounds(local[id], model);
    let moves_itself = |node: usize| animation.transforms_node(node) || targets.aims[node].is_some()
        || (nodes[node].embedded.is_some() && nodes[node].dynamic);
    let mut fixed = Vec::new();
    let mut contact_bounds=vec![UNBOUNDED;count];
    let mut rest_bounds=vec![None;count];
    let mut groups = std::collections::HashMap::<(usize, u32), Vec<(Vec3, Vec3)>>::new();
    for id in 0..count {
        let Some(object) = first[id] else {continue};
        let root = &roots[object];
        // Static nodes between the solid and the node that moves it.
        let mut chain = Vec::new();
        let mut node = Some(root.node);
        let mover = loop {
            let Some(n) = node else {break None};
            if moves_itself(n) {break Some(n);}
            chain.push(n);
            node = nodes[n].parent;
        };
        if count<=8 && !geometry_unbounded[id] && !moving_geometry[id] && mover.is_none() {
            contact_bounds[id]=placed(id,objects[object].model);
        }
        if unbounded[id] || moving_geometry[id] {fixed.push(UNBOUNDED); continue;}
        match mover {
            None => {
                let bounds=placed(id, objects[object].model);
                rest_bounds[id]=(bounds.0.is_finite() && bounds.1.is_finite()).then_some(bounds);
                fixed.push(bounds);
            }
            // An embedded glTF node's world comes from its asset pose, not this chain.
            Some(_) if chain.iter().any(|&n| nodes[n].embedded.is_some()) => fixed.push(UNBOUNDED),
            Some(mover) => {
                let relative = chain.iter().rev().fold(Mat4::IDENTITY, |m, &n| m * nodes[n].node.transform.matrix()) * root.local;
                // An instance time offset shifts only its own node's animation.
                let offset = if mover == root.node {root.time_offset.to_bits()} else {0};
                // Relative placement: the kernel's margin also grows with the
                // node's world translation, which this does not bound.
                groups.entry((mover, offset)).or_default().push(placed(id, relative));
            }
        }
    }
    let capacity = groups.values().fold(overlap_capacity(&fixed), |sum, group| sum.saturating_add(overlap_capacity(group)));
    // A solid without a row is in no draw, so never hit or tracked; its row is unused.
    let solids = local.into_iter().zip(unbounded).zip(moving_geometry).zip(first).zip(contact_bounds).zip(rest_bounds).map(|((((((lo, hi), unbounded), moving), first), contact_bounds), rest_bounds)| {
        let shadow_bounds=(!unbounded).then_some((lo,hi));
        let (lo, hi) = if unbounded || moving {UNBOUNDED} else {(lo, hi)};
        PathSolid { lo, hi, row: first.unwrap_or_default() as u32, shadow_bounds, contact_bounds, rest_bounds }
    }).collect();
    Occupancy { solids, overlap: capacity }
}
/// Whether a node's world position is fixed for the life of the install: no
/// transform track, glTF clip or aim moves it or any ancestor. An aim on the
/// node itself only turns it about that position.
pub(crate) fn position_at_rest(node: usize, nodes: &[install::EvalNode], animation: &crate::animation::Plan, targets: &crate::targets::Plan) -> bool {
    let moved = |n: usize| animation.transforms_node(n) || (nodes[n].embedded.is_some() && nodes[n].dynamic);
    !moved(node) && std::iter::successors(nodes[node].parent, |&n| nodes[n].parent).all(|n| !moved(n) && targets.aims[n].is_none())
}
/// Whether no camera sample can start inside a solid, so camera containment
/// (dielectric_scene.slang camera_occupancy) is empty for every sample of every
/// frame. `origins` are balls holding every origin of every reachable camera
/// (camera_program::origin_balls); None is a camera whose origins are unknown.
/// Every solid must be closed and at rest, and every ball must miss every
/// solid's placed bounds, which hold each point the kernel's bounds test
/// admits: then no containment candidate passes that test. Without a solid
/// there is nothing to be inside, whatever the cameras are or do.
pub(crate) fn camera_exterior(solids: &[PathSolid], origins: Option<&[(Vec3, f32)]>) -> bool {
    if solids.is_empty() {return true;}
    let Some(origins) = origins else {return false};
    solids.iter().all(|solid| solid.rest_bounds.is_some_and(|(lo, hi)|
        origins.iter().all(|&(centre, radius)| (lo - centre).max(centre - hi).max(Vec3::ZERO).length() > radius)))
}
/// Small register-resident interior list. Actual deeper nesting spills to the
/// device-backed material arena; scene size never grows invocation-private state.
pub(crate) const INLINE_BOUNDARIES: u32 = vork_slang::renderer_registry::REG_PATH_REGISTER_BOUNDARIES;
pub(crate) const BOUNDED_BOUNDARIES: u32 = vork_slang::renderer_registry::REG_PATH_BOUNDED_BOUNDARIES;
pub(crate) fn kernel_boundaries(capacity: u32) -> u32 {capacity.min(BOUNDED_BOUNDARIES + 1)}
/// Equal priorities preserve ordinary last-entered ownership. Disjoint static
/// surface bounds exclude simultaneous crossings even for open/unbounded media.
/// Unknown or moving surfaces retain the general contact transaction.
pub(crate) fn plain_boundaries(solids: &[PathSolid], priorities: impl Iterator<Item=i32>) -> bool {
    let mut priorities=priorities;
    if let Some(first)=priorities.next() {if priorities.any(|p|p!=first) {return false;}}
    if solids.iter().any(|s|!s.contact_bounds.0.is_finite() || !s.contact_bounds.1.is_finite()) {return false;}
    !solids.iter().enumerate().any(|(i,a)|solids[i+1..].iter().any(|b|
        a.contact_bounds.0.cmple(b.contact_bounds.1).all() && b.contact_bounds.0.cmple(a.contact_bounds.1).all()))
}
/// Object-space bounds under `model`, padded twice:
/// - by the f32 error of transforming them (cancellation included),
///   γ7·(|L|·r+|t|), with L, t the model's linear part and translation and r
///   the bounds' reach max(|lo|,|hi|);
/// - by the margin staged_transport.slang's solid_bounds_hold grants a point in object
///   space, γ7·(|W|·|p|+|W_t|) with W = model⁻¹. That margin grows with the
///   points it lets in: an object-space padding e covers it when
///   e ≥ A·e + c, with A = γ7·|L⁻¹|·|L| and c = γ7·|L⁻¹|·(|L|·r+2|t|), which
///   holds for e = ‖c‖∞/(1-‖A‖∞) while ‖A‖∞ < 1/2. |L|·e is its world size.
///
/// Every point the kernel lets a solid hold under `model` lies within the
/// result. Placements too ill-conditioned for that bound (‖A‖∞ ≥ 1/2, which
/// leaves room for e's own rounding), and singular ones (the kernel's test
/// holds every point there), are UNBOUNDED.
fn placed_bounds(bounds: (Vec3, Vec3), model: Mat4) -> (Vec3, Vec3) {
    let gamma = vork_slang::registry::FP32_GAMMA7;
    let (lo, hi) = crate::shadow_envelope::transformed(model, bounds);
    if crate::collapsed(model) {return UNBOUNDED;}
    let linear = glam::Mat3::from_mat4(model);
    let (l_abs, l_inv_abs) = (linear.abs(), linear.inverse().abs());
    let translation = model.w_axis.truncate().abs();
    let reach = bounds.0.abs().max(bounds.1.abs());
    let a = l_inv_abs * l_abs * gamma;
    let c = l_inv_abs * (l_abs * reach + 2. * translation) * gamma;
    let a_norm = (0..3).map(|i| a.row(i).element_sum()).fold(0_f32, f32::max);
    if !(a_norm < 0.5) {return UNBOUNDED;}
    let e = Vec3::splat(c.max_element() / (1. - a_norm));
    let error = (l_abs * reach + translation) * gamma + l_abs * e;
    let (lo, hi) = (lo - error, hi + error);
    if !lo.is_finite() || !hi.is_finite() {return UNBOUNDED;}
    (lo, hi)
}
/// Bounds that hold every point.
const UNBOUNDED: (Vec3, Vec3) = (Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY));
/// At most this many boxes hold any one point. Boxes holding a common point
/// overlap on every axis, so this is at most the fewest boxes overlapping on
/// one axis, and at most one more than the most boxes any one box intersects
/// (staged_transport.slang's camera_occupancy relies on it).
fn overlap_capacity(bounds: &[(Vec3,Vec3)]) -> u32 {
    // An empty box (a degenerate transform, or no geometry) bounds nothing.
    let mut boxes:Vec<_>=bounds.iter().copied().filter(|(lo,hi)|lo.cmple(*hi).all()).collect();
    let axis=(0..3).map(|axis| {
        let mut events:Vec<_>=boxes.iter().flat_map(|&(lo,hi)|[(lo[axis],false),(hi[axis],true)]).collect();
        // Entries precede exits at touching endpoints; roundoff cannot remove a solid.
        events.sort_by(|a,b|a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut active=0u32;let mut peak=0;
        for (_,exit) in events {if exit {active-=1;} else {active+=1;peak=peak.max(active);}}
        peak
    }).min().unwrap_or(0);
    // Sweep x; each box is compared with the boxes still open at its start.
    boxes.sort_by(|a,b|a.0.x.total_cmp(&b.0.x));
    let mut degree=vec![0u32;boxes.len()];
    let mut open:Vec<usize>=Vec::new();
    for i in 0..boxes.len() {
        let (lo,hi)=boxes[i];
        open.retain(|&j|boxes[j].1.x>=lo.x);
        for &j in &open {
            let (a,b)=boxes[j];
            if a.y<=hi.y && lo.y<=b.y && a.z<=hi.z && lo.z<=b.z {degree[i]+=1;degree[j]+=1;}
        }
        open.push(i);
    }
    let pairwise=degree.iter().max().map_or(0,|d|d+1);
    axis.min(pairwise)
}

pub(crate) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::ShaderStages as Stages;
    let mut entries = crate::pipelines::global_entries();
    entries.extend([
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: Stages::COMPUTE,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        },
        buffer_entry(
            12,
            Stages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        wgpu::BindGroupLayoutEntry {
            binding: 13, visibility: Stages::COMPUTE,
            ty: wgpu::BindingType::Buffer {ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true, min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<PathUniform>() as u64)},
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: Stages::COMPUTE,
            // Transport reads the camera environment pass's value from the
            // sample's output pixel before writing the sample there.
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::ReadWrite,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        buffer_entry(
            15,
            Stages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        buffer_entry(27, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::environment_texture_entry(16),
        buffer_entry(17, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        buffer_entry(18, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        buffer_entry(19, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(20, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(24, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(25, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(26, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
    ]);
    entries.push(buffer_entry(28, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }));
    for (binding,format) in [(21,wgpu::TextureFormat::Rg32Float),(22,wgpu::TextureFormat::Rgba16Float),(23,wgpu::TextureFormat::R32Uint)] {
        entries.push(wgpu::BindGroupLayoutEntry {binding,visibility:Stages::COMPUTE,ty:wgpu::BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format,view_dimension:wgpu::TextureViewDimension::D2},count:None});
    }
    for e in &mut entries {
        e.visibility = Stages::COMPUTE;
    }
    entries
}

// Medium integration alone can publish a camera hit that needs a second
// coverage walk. Both first-output shaders consume the same stage-30 queue.
pub(crate) const MEDIUM_FIRST_OUTPUTS: u32 = 55;

const ENGINE_MODES: &[u32] = &[0,1,2,3,4,5,6,9,10,11,12,13,14,15,16,17,22,23,24,25,26,27,30,31,18,7,8,32,34,35,36,37,38,39,41,42,43,44,46,47,48,49,50,51,52,53,54];

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn engine_library_modes() -> Vec<(u32, bool)> {
    let mut entries = Vec::new();
    for &mode in ENGINE_MODES {
        entries.push((mode, stage_uses_flight(mode, false)));
        if mode < 46 && stage_uses_flight(mode, true) {
            entries.push((mode, true));
        }
    }
    entries.push((MEDIUM_FIRST_OUTPUTS, false));
    entries
}

// The two lit dispatches have different queue semantics but one raygen. Keep
// either individual diagnostic request valid and build each flight variant once.
fn dedup_lit_engines(jobs: &mut Vec<(u32, bool)>) {
    for flight in [false, true] {
        if jobs.contains(&(26, flight)) {
            jobs.retain(|&job| job != (8, flight));
        }
    }
}

// Stages 46–54 implement flight directly. Camera admission, light proposals,
// escape, arrival weighting and film publication have both implementations.
fn stage_uses_flight(mode: u32, propagation: bool) -> bool {
    matches!(mode, 46..=54) || propagation && matches!(mode, 0|1|4|5|6|7|8|18|25|26|27|31|35|42)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn prepare_engine(r: &Renderer) -> Result<()> {
    let scene = crate::slang_forward::SlangScene::queued_mesh();
    let empty = crate::programs::Programs::default();
    let mut jobs = engine_library_modes();
    dedup_lit_engines(&mut jobs);
    crate::programs::parallel_map(&jobs, |&(mode, flight)| {
        scene.path_stage_code(r, &empty, mode, flight, None)?;
        if crate::slang_forward::SlangScene::stage_specializes_film(mode) {
            let mut without_film = scene.clone();
            without_film.no_film = true;
            without_film.path_stage_code(r, &empty, mode, flight, None)?;
        }
        Ok(())
    })?;
    Ok(())
}

// A cold stage holds both its compiler inputs and its native pipeline build.
// Allow 2 GiB per stage (the 595 fog install peaked near 8 GiB at four)
// and leave room for the renderer. Slang and nested driver calls also pass
// through process-wide compile_memory admission as headroom changes.
fn stage_workers() -> usize {
    let gib = 1u64 << 30;
    vork_slang::host_memory::Monitor::new()
        .and_then(|monitor| monitor.sample())
        .map_or(1, |sample| (sample.available.saturating_sub(gib) / (2 * gib)).clamp(1, 4) as usize)
}

/// Warm straight-ray engines and representative propagation pipelines.
pub(crate) fn warm_engines(r: &Renderer, exhaustive: bool, selected: &[u32]) -> Result<()> {
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if !r.release_preparation && r.path_unavailable.is_none()
    {
        let mut scene = crate::slang_forward::SlangScene::queued_mesh();
        scene.no_film = selected.is_empty() && !exhaustive;
        let mut jobs = engine_library_modes();
        if !selected.is_empty() {
            for mode in selected {
                anyhow::ensure!(jobs.iter().any(|&(known, _)| known == *mode), "unknown path stage {mode}");
            }
            jobs.retain(|(mode, _)| selected.contains(mode));
        } else if !exhaustive {
            jobs.retain(|&(mode, flight)| match mode {
                46 => true,    // Curved-ray closest-hit traversal.
                MEDIUM_FIRST_OUTPUTS => false, // Auxiliary camera walk, prepared portably.
                _ => !flight, // Includes reusable straight-ray fog libraries.
            });
        }
        dedup_lit_engines(&mut jobs);
        let warm = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| {
            trace(r, scene, Some(jobs), &crate::programs::Programs::default(), TraceLayout::for_device(&r.device).map_err(anyhow::Error::msg)?, false,
                StageQueues { propagation:false, medium:false, medium_camera_outputs:false, mesh_sources:true, fields:true, field_emitters:true, camera_boundary: true, solid: true, weight_arrivals:true, measure_optics:true, thickness: true, walk: true, shadow_shade: true, physical_hair:true, lit_receivers:true, lit_visibility:true, opaque_endpoints:true, authored_queries:true }).map(|_| ())
        };
        warm(&scene, &mut jobs)?;
        if exhaustive {
            scene.no_film = true;
            jobs.retain(|&(mode, _)| crate::slang_forward::SlangScene::stage_specializes_film(mode));
            warm(&scene, &mut jobs)?;
        }
    }
    r.errors.check()
}

#[cfg(any(target_os="macos", test))]
#[path="path_metal.rs"]
pub(crate) mod metal;

#[derive(Clone)]
pub(crate) struct StageCode {
    pub(crate) bytes: std::sync::Arc<[u8]>,
    pub(crate) digest: blake3::Hash,
}

impl From<Vec<u8>> for StageCode {
    fn from(bytes: Vec<u8>) -> Self {
        Self { digest: blake3::hash(&bytes), bytes: bytes.into() }
    }
}

struct CallableBank {
    scene: crate::slang_forward::SlangScene,
    programs: crate::programs::Programs,
    layout: wgpu::PipelineLayout,
    #[cfg(any(target_os="linux",target_os="windows"))]
    key: crate::path_trace::LayoutKey,
    #[cfg(target_os="macos")]
    material_capacity: (u32,u32),
    code: Vec<(u32, Vec<StageCode>)>,
}

pub(crate) struct SourceUpdate {
    executables: Vec<(u32, crate::graph::TraceVariant)>,
    programs: crate::programs::Programs,
    code: Vec<(u32, Vec<StageCode>)>,
}

pub(crate) const GROUP_WIDTH: u32 = 32;

/// Ordinary, propagated and propagated-with-medium traversal all start a round
/// by reading the closest queue. Later field and medium stages may reuse it.
pub(crate) fn starts_closest_queue(mode: u32) -> bool {
    matches!(mode, 2 | 46 | 49)
}

fn finish_tiled_group(stages: usize, end_of_round: bool, next_round: usize, rounds: usize) -> bool {
    // Each indirect stage launches both its argument conversion and its consumer.
    // Charge two launches per stage so the serial encoder stays within the same
    // pass-count budget even when many rounds share a timestamp interval.
    stages >= crate::command_finish::METAL_SEGMENT_PASSES as usize / 2
        || end_of_round && (next_round == rounds || next_round.is_power_of_two())
}

pub(crate) fn queue_word(mode:u32)->u32 {
    match mode {
        m if starts_closest_queue(m) => 0,
        37=>0,0|9|11|38|41|42|44=>3,4|43=>6,5=>9,3|39|47|50|51..=54=>12,10=>15,12=>19,14=>23,15=>26,13=>29,
        16=>32,17|48=>35,19|40|45=>38,18|24=>9,32=>0,34=>12,35=>63,36=>60,25=>54,8|26=>48,27=>51,30=>57,22=>45,_=>unreachable!(),
    }
}
/// Install-time proofs about queue producers. A false field means no launch of
/// that queue can do work for any frame covered by this install.
#[derive(Clone, Copy)]
pub(crate) struct StageQueues {
    pub(crate) propagation: bool,
    pub(crate) medium: bool,
    pub(crate) medium_camera_outputs: bool,
    pub(crate) fields: bool,
    pub(crate) field_emitters: bool,
    pub(crate) mesh_sources: bool,
    pub(crate) camera_boundary: bool,
    pub(crate) solid: bool,
    pub(crate) walk: bool,
    pub(crate) weight_arrivals: bool,
    pub(crate) measure_optics: bool,
    pub(crate) thickness: bool,
    pub(crate) shadow_shade: bool,
    pub(crate) physical_hair: bool,
    pub(crate) opaque_endpoints: bool,
    pub(crate) authored_queries: bool,
    pub(crate) lit_receivers: bool,
    pub(crate) lit_visibility: bool,
}

fn requires_medium(mode: u32) -> bool {
    matches!(mode, 32 | 34 | 35 | 36 | MEDIUM_FIRST_OUTPUTS)
}

impl StageQueues {
    fn stages(self, has_medium: bool) -> impl Iterator<Item = (u32, u32, bool)> {
        ENGINE_MODES.iter().copied().filter(move |&mode| {
            self.reachable(mode) && (has_medium || !requires_medium(mode))
        }).map(move |mode| {
            let shader = if mode == 30 && self.medium && self.medium_camera_outputs { MEDIUM_FIRST_OUTPUTS } else { mode };
            (mode, shader, stage_uses_flight(mode, self.propagation))
        })
    }

    fn reachable(self, mode: u32) -> bool {
        match mode {
            2 | 3 => !self.propagation,
            46 | 47 | 51 | 52 => self.propagation && !self.medium,
            49 | 50 | 53 | 54 => self.propagation && self.medium,
            32 | 34 => !self.propagation,
            22 => self.mesh_sources,
            37 | 39 => self.fields && !self.propagation,
            38 => self.field_emitters,
            40 => self.field_emitters && self.walk,
            42 | 43 => self.weight_arrivals,
            44 => self.measure_optics,
            45 => self.measure_optics && self.walk,
            41 => self.thickness,
            12 => self.shadow_shade,
            13 => self.camera_boundary,
            14..=16 => self.solid,
            17 => self.walk && !self.propagation,
            48 => self.walk && self.propagation,
            19 => self.walk,
            25 => self.physical_hair,
            27 => self.opaque_endpoints,
            26 => self.lit_receivers,
            8 => self.lit_visibility,
            _ => true,
        }
    }
}

pub(crate) struct Trace {
    writes_aovs: bool,
    gaussians: bool,
    camera_environment_slot: Option<u32>,
    propagation_slot: u32,
    queues: StageQueues,
    #[cfg(target_os="macos")]
    metal_launch: metal::Indirect,
    bank: Option<CallableBank>,
    executable: crate::graph::TraceVariant,
    stages: Vec<(u32,crate::graph::TraceVariant)>,
    max_invocations: u32,
    reflecting_lit: bool,
    lit_lobes: u32,
    globals: wgpu::BindGroupLayout,
    material: wgpu::BindGroupLayout,
    hits: wgpu::BindGroupLayout,
}

/// Device-owned state is shared by successive installations. The submit guard
/// covers every command segment of an exposure using these buffers.
#[derive(Default)]
pub(crate) struct Pool {
    buffers: std::sync::Mutex<std::collections::HashMap<&'static str, wgpu::Buffer>>,
    pub(crate) submit: std::sync::Mutex<()>,
}

impl Pool {
    fn buffer(&self, device: &wgpu::Device, label: &'static str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.initialized_buffer(device, label, bytes, usage, |_| {})
    }

    pub(crate) fn initialized_buffer(&self, device: &wgpu::Device, label: &'static str, bytes: u64,
        usage: wgpu::BufferUsages, initialize: impl FnOnce(&wgpu::Buffer)) -> wgpu::Buffer {
        let mut buffers = self.buffers.lock().unwrap();
        if let Some(buffer) = buffers.get(label).filter(|buffer| buffer.size() >= bytes) {
            return buffer.clone();
        }
        if std::env::var_os("VORK_TRACE_OPEN").is_some() {
            eprintln!("path pool allocate {label}: {bytes} bytes");
        }
        let buffer = crate::gpu_memory::buffer(device, &wgpu::BufferDescriptor {
            label: Some(label), size: bytes, usage, mapped_at_creation: false,
        });
        initialize(&buffer);
        buffers.insert(label, buffer.clone());
        buffer
    }
}

impl Trace {
    // The spill arena is installed before the view layout is known and grows
    // on demand. Start from the conservative full transport stride.
    pub(crate) fn initial_spill_slots(&self, r: &Renderer) -> u32 {
        (r.device_memory / 32 / 2560).min(u64::from(self.max_invocations) / 8)
            .clamp(1, 1 << 20) as u32
    }
}

pub(crate) fn install_trace(
    r: &Renderer, scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    keep_bank: bool, queues: StageQueues,
) -> Result<Option<Trace>> {
    // The no-op adapter can compile the real scene's units without making a
    // native pipeline. Every material-table stage shares these same units.
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if r.prepare_path_units {
        for (_, shader, flight) in queues.stages(scene.medium.is_some()) {
            let units = scene.path_stage_code(r, programs, shader, flight, None)?;
            #[cfg(test)]
            if r.adapter_info.backend == wgpu::Backend::Metal
                && let Some(directory) = std::env::var_os("VORK_INSTALLED_METAL_DIR") {
                let capacity = (scene.textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),
                    scene.samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY));
                for (slot, unit) in units.iter().enumerate() {
                    let source = std::str::from_utf8(&unit.bytes)?;
                    let source = if slot == 0 { metal::caller(source)? } else {
                        metal::material(source, &format!("material_{}_{}_{}", unit.digest.to_hex(), capacity.0, capacity.1), capacity)?
                    };
                    let name = blake3::hash(source.as_bytes()).to_hex();
                    std::fs::write(std::path::Path::new(&directory).join(format!("{name}.metal")), source)?;
                }
            }
            drop(units);
        }
    }
    if r.release_preparation {
        return Ok(None);
    }
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    {
        let layout = TraceLayout::for_device(&r.device).map_err(anyhow::Error::msg)?;
        layout.room.check(scene.textures, scene.samplers).map_err(anyhow::Error::msg)?;
        trace(r, scene, None, programs, layout, keep_bank, queues)
    }
    #[cfg(not(any(target_os="linux",target_os="windows",target_os="macos")))]
    anyhow::bail!("no path engine for this platform")
}

/// Material descriptor room above the minimum table, per type and shared.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MaterialRoom {
    textures: u32,
    samplers: u32,
    shared: u32,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl MaterialRoom {
    const BASE: (u32, u32) = (vork_slang::registry::MATERIAL_TEXTURE_CAPACITY, vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);

    /// Type-specific capacities, clamped for diagnostics in test builds.
    fn limits(self) -> (u32, u32) {
        let limits = (Self::BASE.0 + self.textures.min(self.shared), Self::BASE.1 + self.samplers.min(self.shared));
        #[cfg(feature = "test-support")]
        let limits = {
            let clamp = |key, limit: u32| std::env::var(key).ok()
                .and_then(|value| value.parse::<u32>().ok()).map_or(limit, |v| limit.min(v));
            (clamp("VORK_DIAG_STAGED_TEXTURE_LIMIT", limits.0), clamp("VORK_DIAG_STAGED_SAMPLER_LIMIT", limits.1))
        };
        limits
    }

    /// Refuse only a texture/sampler pair the device cannot bind together.
    fn check(self, textures: u32, samplers: u32) -> Result<(), String> {
        let (texture_limit, sampler_limit) = self.limits();
        let mut exceeded: Vec<_> = [("textures", textures, texture_limit), ("samplers", samplers, sampler_limit)]
            .into_iter().filter(|(_, needed, capacity)| needed > capacity)
            .map(|(resource, needed, capacity)| format!("{needed} material {resource} exceed staged capacity {capacity}"))
            .collect();
        let (textures, samplers) = (textures.max(Self::BASE.0), samplers.max(Self::BASE.1));
        let shared = Self::BASE.0 + Self::BASE.1 + self.shared;
        if exceeded.is_empty() && u64::from(textures) + u64::from(samplers) > u64::from(shared) {
            exceeded.push(format!("{textures} material textures and {samplers} material samplers exceed shared staged capacity {shared}"));
        }
        if exceeded.is_empty() { Ok(()) } else { Err(exceeded.join(", ")) }
    }

    /// The device-wide table: samplers up to their distinct keys, textures take the rest.
    fn partition(self) -> (u32, u32) {
        let samplers = self.samplers.min(self.shared);
        (Self::BASE.0 + self.textures.min(self.shared - samplers), Self::BASE.1 + samplers)
    }

    /// The device-wide table when the scene fits it, else one sized to the
    /// scene's samplers with the remaining shared room left to textures.
    fn capacity_for(self, textures: u32, samplers: u32) -> (u32, u32) {
        let partition = self.partition();
        if textures <= partition.0 && samplers <= partition.1 { return partition; }
        let samplers = samplers.clamp(Self::BASE.1, Self::BASE.1 + self.samplers.min(self.shared));
        (Self::BASE.0 + self.textures.min(self.shared - (samplers - Self::BASE.1)), samplers)
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) struct TraceLayout {
    room: MaterialRoom,
    globals: Vec<wgpu::BindGroupLayoutEntry>,
    hits: Vec<wgpu::BindGroupLayoutEntry>,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl TraceLayout {
    const BLOCKERS: u32 = 29;
    const LIT_CLOSURES: u32 = 30;
    const FILM: u32 = 31;

    pub(crate) fn global_entries(visibility: wgpu::ShaderStages) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut globals = layout_entries();
        for binding in [Self::BLOCKERS, Self::LIT_CLOSURES, Self::FILM] {
            globals.push(buffer_entry(binding, visibility, wgpu::BufferBindingType::Storage { read_only: false }));
        }
        for entry in &mut globals { entry.visibility = visibility; }
        globals
    }

    pub(crate) fn material_entries(
        (textures, samplers): (u32, u32), visibility: wgpu::ShaderStages,
        metal: bool,
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = pipelines::material_entries_for(textures, samplers);
        for entry in &mut entries {
            if !metal {
                entry.binding = crate::binding_abi::staged_material_binding(entry.binding);
            }
            entry.visibility = visibility;
        }
        entries.sort_by_key(|entry| entry.binding);
        entries
    }

    fn for_device(device: &wgpu::Device) -> Result<Self, String> {
        let visibility = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::RAY_GENERATION | wgpu::ShaderStages::CALLABLE;
        let globals = Self::global_entries(visibility);
        let hits = vec![crate::rt::hit_buffers_entry(0, visibility)];
        let limits = device.limits();
        let base_textures = vork_slang::registry::MATERIAL_TEXTURE_CAPACITY;
        let base_samplers = vork_slang::registry::MATERIAL_SAMPLER_CAPACITY;
        let minimum = pipelines::material_entries_for(base_textures, base_samplers);
        let reserved: u32 = globals.iter().chain(&hits).chain(&minimum)
            .filter_map(|entry| entry.count).map(|count| count.get()).sum();
        let available = limits.max_binding_array_elements_per_shader_stage.checked_sub(reserved).ok_or("minimum material binding array capacity")?;
        #[cfg(target_os="macos")]
        let (texture_room, sampler_room, total_room) = {
            if limits.max_compute_workgroups_per_dimension < 1 { return Err("one Metal compute workgroup".into()); }
            (available, available, available)
        };
        #[cfg(not(target_os="macos"))]
        let (texture_room, sampler_room, total_room) =
            crate::path_trace::material_headroom(device, &[&globals, &minimum, &hits])?;
        // Each wrap axis has three modes. Authored images specify both filters.
        // Imported images can also omit either of the six min or two mag filters.
        let sampler_keys = crate::materials::MATERIAL_SAMPLER_KEY_COUNT;
        let samplers = limits.max_binding_array_sampler_elements_per_shader_stage
            .min(sampler_keys).checked_sub(base_samplers).ok_or("minimum material sampler capacity")?.min(sampler_room);
        let room = MaterialRoom { textures: texture_room, samplers, shared: available.min(total_room) };
        Ok(Self {globals, hits, room})
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn missing_layout_requirement(device: &wgpu::Device) -> Option<String> {
    TraceLayout::for_device(device).err()
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn trace(r:&Renderer, scene:&crate::slang_forward::SlangScene,
    warm_jobs:Option<&mut [(u32, bool)]>, programs:&crate::programs::Programs, entries:TraceLayout, keep_bank:bool, queues:StageQueues)->Result<Option<Trace>> {
    let visibility=wgpu::ShaderStages::COMPUTE;
    #[cfg(not(target_os="macos"))]
    let visibility=visibility|wgpu::ShaderStages::RAY_GENERATION|wgpu::ShaderStages::CALLABLE;
    let group=|label,mut entries:Vec<wgpu::BindGroupLayoutEntry>, variable_textures| {
        for entry in &mut entries {entry.visibility=visibility;}
        let desc = wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries };
        if variable_textures { r.device.create_variable_texture_bind_group_layout(&desc) }
        else { r.device.create_bind_group_layout(&desc) }
    };
    // Fixed-count backends allocate the entire declaration for each bind group.
    let installed_capacity = (
        scene.textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),
        scene.samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY),
    );
    #[cfg(target_os="macos")]
    let material_capacity = installed_capacity;
    #[cfg(not(target_os="macos"))]
    let (material_capacity, materials) = {
        let capacity = entries.room.capacity_for(scene.textures, scene.samplers);
        let candidate = TraceLayout::material_entries(capacity, visibility, false);
        let flags = wgpu::hal::BindGroupLayoutFlags::VARIABLE_TEXTURE_COUNT | wgpu::hal::BindGroupLayoutFlags::PARTIALLY_BOUND;
        let desc = wgpu::hal::BindGroupLayoutDescriptor { label: None, entries: &candidate, flags };
        let hal = unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() };
        if r.device.features().contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY)
            && hal.is_some_and(|device| device.supports_variable_descriptor_count(&desc)) {
            (capacity, candidate)
        } else {
            (installed_capacity, TraceLayout::material_entries(installed_capacity, visibility, false))
        }
    };
    #[cfg(target_os="macos")]
    let materials = TraceLayout::material_entries(material_capacity, visibility, true);
    let globals=group("path trace globals",entries.globals, false);
    let material=group("path trace materials",materials, cfg!(not(target_os="macos")));
    let hits=group("path trace hits",entries.hits, false);
    let layout=r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:Some("path trace"),
        bind_group_layouts:&[Some(&globals),Some(&material),None,Some(&hits)],immediate_size:0});

    #[cfg(not(target_os="macos"))]
    let key=crate::path_trace::LayoutKey {adaptive:true, separate_blockers:true,
        textures:material_capacity.0,
        samplers:material_capacity.1};
    let trace_open = std::env::var_os("VORK_TRACE_OPEN").is_some();
    #[cfg(not(target_os="macos"))]
    let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
    if let Some(jobs) = warm_jobs {
        let started = std::time::Instant::now();
        // Start the longest driver builds as soon as their own input is ready.
        // Waiting for every Slang job first puts unrelated cache misses on their
        // critical path. Budget live stage builds against host headroom.
        jobs.sort_by_key(|&(mode, _)| match mode {
            MEDIUM_FIRST_OUTPUTS | 35 | 0 | 12 => 0,
            // Curved traversal is a startup probe. Leaving its driver build
            // until the short stages finish idles the other three workers.
            32 | 26 | 8 | 14 | 46 => 1,
            // Keep ordinary stages warm if setup hits its time limit. Within
            // the flight-only batch, start the longest light builds first.
            53 | 54 => 3,
            47..=52 => 4,
            _ => 2,
        });
        crate::programs::parallel_map_with_limit(jobs, stage_workers(), |&(mode, flight)| {
            let input_start = started.elapsed();
            let code = scene.path_stage_code(r,programs,mode,flight,None)?;
            let driver_start = started.elapsed();
            let _stage = vork_slang::progress::announce("path stage", &mode.to_string());
            #[cfg(target_os="macos")]
            metal::pipeline(r,&layout,mode,&code,material_capacity)
                .with_context(|| format!("warm path stage {mode}"))?;
            #[cfg(not(target_os="macos"))]
            {
                // The ordinary camera and stages without a material table have a
                // complete executable before any scene supplies its callables.
                let link = !crate::slang_forward::SlangScene::stage_has_material_table(mode);
                crate::path_trace::Executable::warm_stage(&r.device,&r.compiler,layout.clone(),&code,&r.path_libraries,key,mode,link)
                    .with_context(|| format!("warm path stage {mode}"))?;
            }
            if trace_open {
                let finish = started.elapsed();
                eprintln!("path stage {mode}: input {:.3}s, driver {:.3}s (input {:.3}..{:.3}, driver {:.3}..{:.3})",
                    (driver_start - input_start).as_secs_f64(), (finish - driver_start).as_secs_f64(),
                    input_start.as_secs_f64(), driver_start.as_secs_f64(), driver_start.as_secs_f64(), finish.as_secs_f64());
            }
            Ok(())
        })?;
        if trace_open {
            eprintln!("path engine warmup {:.3}s", started.elapsed().as_secs_f64());
        }
        return Ok(None);
    }
    // Stage zero prepares the material table shared by the other surface stages.
    // Finish its driver libraries first so the remaining workers share them.
    let stage_code = |(mode, shader_mode, flight), surface: Option<&[StageCode]>| {
        if trace_open { eprintln!("queued stage {mode}"); }
        let reuse = surface.filter(|_| matches!(mode,2|3|8|12|13|14|22|26|27|30|37..=39))
            .map(|code| (code, &[0usize][..]));
        scene.path_stage_code(r,programs,shader_mode,
            flight,reuse)
    };
    let install_stage = |mode, shader_mode, code: &[StageCode]| -> Result<_> {
        #[cfg(target_os="macos")]
        {
            Ok((metal::pipeline(r,&layout,shader_mode,code,material_capacity)?, u32::MAX))
        }
        #[cfg(not(target_os="macos"))]
        {
            let slot=r.path_libraries.link_slot(mode,key,code);
            if trace_libraries {
                eprintln!("path trace: {} raygen bytes, {} callable groups{}",code[0].bytes.len(),code.len()-1,
                    if slot.get().is_some() {", linked executable reused"} else {""});
            }
            Ok(crate::pipelines::try_init(&slot,|| {
                let executable=crate::path_trace::Executable::new(&r.device,&r.compiler,layout.clone(),code,shader_mode,Some((&r.path_libraries,key)))?;
                let limit=executable.max_invocations;
                let handle:std::sync::Arc<dyn wgpu::hal::PathTraceExecutable>=executable;
                Ok((crate::pipelines::Drawn::inline(handle),limit))
            })?.clone())
        }
    };
    let mut stages = queues.stages(scene.medium.is_some());
    let surface = stages.next().expect("surface engine");
    let surface_mode = surface.0;
    let surface_code = stage_code(surface, None)?;
    let (executable, mut max_invocations) = install_stage(surface_mode, surface.1, &surface_code)?;
    let remaining: Vec<_> = stages.collect();
    let build = |&stage: &(u32, u32, bool)| -> Result<_> {
        let mode = stage.0;
        let code = stage_code(stage, Some(&surface_code))?;
        let (pipeline, limit) = install_stage(mode, stage.1, &code)?;
        let saved = (keep_bank && crate::slang_forward::SlangScene::stage_has_material_table(mode)
            && code.len() > 1).then_some((mode, code));
        Ok(((mode, pipeline), limit, saved))
    };
    // Overlap scene-specific links within the same budget used by setup.
    let built = if queues.medium || queues.propagation {
        crate::programs::parallel_map_with_limit(&remaining, stage_workers(), build)?
    } else {
        remaining.iter().map(build).collect::<Result<Vec<_>>>()?
    };
    let mut stages = Vec::with_capacity(built.len());
    let mut saved_code = Vec::new();
    if keep_bank && surface_code.len() > 1 { saved_code.push((surface_mode, surface_code)); }
    for (stage, limit, saved) in built {
        stages.push(stage);
        max_invocations = max_invocations.min(limit);
        saved_code.extend(saved);
    }
    let bank=keep_bank.then(|| CallableBank { scene:scene.clone(), programs:programs.callable_bank(), layout, #[cfg(not(target_os="macos"))] key, #[cfg(target_os="macos")] material_capacity, code:saved_code });
    #[cfg(target_os="macos")]
    let metal_launch = metal::Indirect::new(r);
    let camera_environment_slot=scene.environment.as_ref().is_some_and(|env|env.constant_camera.is_none()).then(||scene.camera.as_ref().map_or(0,|camera|camera.units.len() as u32));
    Ok(Some(Trace {#[cfg(target_os="macos")] metal_launch,writes_aovs: programs.writes_aovs(),camera_environment_slot,propagation_slot:programs.callable_count()+if queues.medium {scene.medium.as_ref().map_or(0,|m|m.point_entries.len() as u32)} else {0},gaussians:scene.gaussians,queues,lit_lobes:programs.max_lit_lobes(),reflecting_lit:programs.has_reflecting_lit(),bank,max_invocations,executable,stages,globals,material,hits}))
}

pub(crate) struct Pipeline {
    volume_bounces: u32,
    trace: Trace,
    adaptive: bool,
    random_walk: bool,
    media: Option<u32>,
}
impl Pipeline {
    pub(crate) fn has_callable_bank(&self) -> bool {
        self.trace.bank.is_some()
    }

    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    pub(crate) fn replace_surface(&self, r: &Renderer, old: &std::sync::Arc<vork_slang::Program>,
        new: std::sync::Arc<vork_slang::Program>) -> Result<Option<SourceUpdate>> {
        let trace = &self.trace;
        let Some(bank) = &trace.bank else { return Ok(None) };
        let mut programs = bank.programs.clone();
        let Some(slots) = programs.replace_surface(old, new) else { return Ok(None) };
        let mut scene = bank.scene.clone();
        scene.installed_inputs = crate::programs::session_inputs::current();
        scene.revision_files = vork_slang::RevisionFiles::current();
        let mut codes: Vec<(u32, Vec<StageCode>)> = Vec::new();
        let mut executables=Vec::new();
        for (mode, prior) in &bank.code {
        let code = if let Some((_, updated)) = codes.first() {
            // Only these entries came from the edited material. Keep the
            // installed raygen and the stage's own density or other units.
            let mut code = prior.clone();
            for &slot in &slots {
                code[slot] = updated[slot].clone();
            }
            code
        } else {
            scene.path_stage_code(r, &programs, *mode, stage_uses_flight(*mode, trace.queues.propagation), Some((prior, &slots)))?
        };
        #[cfg(target_os="macos")]
        let executable=metal::pipeline(r,&bank.layout,*mode,&code,bank.material_capacity)?;
        #[cfg(not(target_os="macos"))]
        let executable={
        let slot = r.path_libraries.link_slot(*mode, bank.key, &code);
        let (executable, _) = crate::pipelines::try_init(&slot, || {
            let executable = crate::path_trace::Executable::new(&r.device, &r.compiler,
                bank.layout.clone(), &code, *mode, Some((&r.path_libraries, bank.key)))?;
            let limit = executable.max_invocations;
            let executable: std::sync::Arc<dyn wgpu::hal::PathTraceExecutable> = executable;
            Ok((crate::pipelines::Drawn::inline(executable), limit))
        })?;
        executable.clone()
        };
        executables.push((*mode,executable));
        codes.push((*mode,code));
        }
        Ok(Some(SourceUpdate { executables, programs, code:codes }))
    }

    pub(crate) fn publish_surface(&mut self, update: SourceUpdate) {
        let trace = &mut self.trace;
        let bank = trace.bank.as_mut().unwrap();
        trace.writes_aovs = update.programs.writes_aovs();
        trace.lit_lobes = update.programs.max_lit_lobes();
        bank.programs = update.programs;
        bank.code = update.code;
        for (mode, executable) in update.executables {
            if mode == 0 {trace.executable = executable;} else {trace.stages.iter_mut().find(|(id,_)| *id == mode).unwrap().1 = executable;}
        }
    }

    pub(crate) fn adaptive(&self)->bool {self.adaptive}
    pub(crate) fn trace_variant(&self)->&crate::graph::TraceVariant { &self.trace.executable }
    pub(crate) fn new(r: &Renderer, trace: Trace, adaptive: bool, random_walk: bool,
        media: Option<u32>, options: &crate::InstallOptions) -> Self {
        #[cfg(any(test, feature = "test-support"))]
        let adaptive = adaptive && r.reference_transport_bounces.is_none();
        #[cfg(not(any(test, feature = "test-support")))]
        let volume_bounces = crate::constants::PATH_MAX_BOUNCES;
        #[cfg(any(test, feature = "test-support"))]
        let volume_bounces = if options.test_participating_media {options.test_volume_bounces} else {crate::constants::PATH_MAX_BOUNCES};
        let _ = (r, options);
        Self { volume_bounces, trace, adaptive, random_walk, media }
    }
}

pub(crate) fn variance_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    let compute = wgpu::ShaderStages::COMPUTE;
    [buffer_entry(0, compute, wgpu::BufferBindingType::Storage {read_only: false}),
     buffer_entry(1, compute, wgpu::BufferBindingType::Uniform)]
}

fn variance_dispatch(r: &Renderer, moments: &wgpu::Buffer, width: u32, height: u32, samples: u32) -> crate::graph::Dispatch {
    let label = Some("adaptive pilot variance");
    let pipeline = r.pipelines.path_variance.get_or_init(|| {
        let group = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label, entries: &variance_entries(),
        });
        let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        let shader = &native::PATH_VARIANCE_REDUCE;
        r.compiler.compute_entry(&layout, &native::shader_module(&r.device, shader), shader.entry, "adaptive pilot variance")
    });
    let size = init(&r.device, "adaptive pixel count", bytemuck::cast_slice(&[width, height, samples, 0]), wgpu::BufferUsages::UNIFORM);
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label, layout: &pipeline.get_bind_group_layout(0),
        entries: &[entry(0, moments.as_entire_binding()), entry(1, size.as_entire_binding())],
    });
    crate::graph::Dispatch::new(pipeline, bind, [1, 1, 1])
}

/// One transport launch: columns `x..end_x` of every `stride`-th row from
/// `row`, `rows` rows in all, over a range of sample planes. With `skip`, the
/// launch passes over every `skip`-th of those rows, starting with the first.
/// `leaves` is the range of leaf tiles it covers, in recording order.
#[derive(Clone)]
pub(crate) struct Chunk {
    columns: [u32; 2],
    row: u32,
    stride: u32,
    skip: u32,
    rows: u32,
    first_plane: u32,
    planes: u32,
    leaves: std::ops::Range<u32>,
}

impl Chunk {
    /// Pixels of one sample plane.
    fn pixels(&self) -> u32 { (self.columns[1] - self.columns[0]) * self.rows }
    pub fn rays(&self, remaining_planes: u32) -> u32 {
        self.pixels() * self.planes.min(remaining_planes.saturating_sub(self.first_plane))
    }
    /// The shader's tile: first column, first row, skipped period, row stride.
    fn tile(&self) -> [u32; 4] { [self.columns[0], self.row, self.skip, self.stride] }
    /// The image row of the launch's `k`-th row.
    #[cfg(test)]
    fn image_row(&self, k: u32) -> u32 {
        let step = if self.skip > 1 { k + k / (self.skip - 1) + 1 } else { k };
        self.row + step * self.stride
    }
    /// Leaves always run in order. A larger block runs only when it starts
    /// at the next uncovered leaf and the measured cost fits it in the budget.
    pub fn is_leaf(&self) -> bool { self.leaves.len() == 1 }
    pub fn starts_at(&self, leaf: u32) -> bool { self.leaves.start == leaf }
    pub fn end(&self) -> u32 { self.leaves.end }
}

/// One view's measured cost is shared by all slots. The leaf capacity belongs
/// to this recording; its chunks are the launches it may choose between.
pub(crate) struct TileBudget {
    pub cost: crate::raster_budget::Budget,
    limit: u32,
    recorded: u32,
    leaf: u32,
    pub chunks: Vec<Chunk>,
    /// Leaves per plane group: one whole image.
    pub leaves: u32,
    /// A cold recording also holds blocks of leaves and of plane groups.
    pub grows: bool,
    /// Every leaf interleaves rows across the whole image, so each timed
    /// launch samples the image's mix of pixels and may size the next block.
    /// Otherwise a block waits until the frame has timed one whole image.
    pub interleaved: bool,
}

pub(crate) const COLD_RAY_MS: f64 = 0.025;

impl TileBudget {
    #[cfg(test)]
    pub(crate) fn cold_interleaved_for_tests() -> Self {
        Self { cost: Default::default(), limit: u32::MAX, recorded: u32::MAX, leaf: 1, chunks: Vec::new(),
               leaves: 1, grows: true, interleaved: true }
    }

    fn capacity(cost: &crate::raster_budget::Budget, limit: u32) -> u32 {
        // A cold ray is charged 25 microseconds, including its continuations.
        cost.groups(COLD_RAY_MS).min(limit)
    }

    pub fn needs_resize(&self) -> bool {
        let next = Self::capacity(&self.cost, self.limit);
        next < self.leaf || (next > self.recorded &&
            (next == self.limit || next >= self.recorded.saturating_mul(2)))
    }

    /// The worst cost per ray of any interval timed so far: this frame's live
    /// readbacks, and the accepted history when there is one.
    pub fn ray_ms(&self, live_ms: f64) -> f64 {
        if self.cost.measured() { self.cost.unit_ms(COLD_RAY_MS).max(live_ms) }
        else if live_ms > 0. { live_ms } else { COLD_RAY_MS }
    }

}

/// Reverse the low `bits` bits of `value`.
fn reverse_bits(value: u32, bits: u32) -> u32 {
    if bits == 0 { 0 } else { value.reverse_bits() >> (32 - bits) }
}

/// Leaf tiles cover the image, then the next plane group. A measured
/// recording holds only contiguous leaves of the measured size.
///
/// A cold recording of whole-row leaves rounds the leaf count up to a power
/// of two and interleaves rows: leaf `j` holds the rows congruent to the
/// bit-reversed `j` modulo the leaf count. An aligned block of `2^k` leaves is
/// then one row residue modulo `leaves / 2^k`, again a strided launch over the
/// whole image. The recording offers every aligned block, largest first,
/// ahead of each leaf, and ahead of those at each power-of-two leaf the rest
/// of every aligned block holding it (the block's rows the leaves before it do
/// not hold), so a few timed launches can be followed by one as large as the
/// pool allows. Before each plane group come the blocks of whole-image
/// plane groups: the rest of the batch, then aligned powers of two. The first
/// group gets group blocks only when a frame transports more than one batch.
/// No block exceeds the pool limit, and none repeats a leaf.
fn tile_chunks(extent: [u32; 2], tile: [u32; 2], planes_per_tile: u32, sample_batch: u32,
               samples: u32, cold: bool, limit: u64) -> (Vec<Chunk>, u32, bool) {
    let [width, height] = extent;
    let [tile_width, rows] = tile;
    let columns = width.div_ceil(tile_width);
    let interleaved = cold && columns == 1;
    let contiguous = columns * height.div_ceil(rows);
    let leaves = if interleaved { contiguous.next_power_of_two() } else { contiguous };
    let bits = leaves.trailing_zeros();
    let groups = sample_batch.div_ceil(planes_per_tile);
    let pixels = u64::from(width) * u64::from(height);
    let fits = |chunk: &Chunk| u64::from(chunk.rays(sample_batch)) <= limit;
    // Rows of the aligned block of `size` leaves starting at leaf `first`.
    let strided = |first: u32, size: u32| {
        let stride = leaves / size;
        let row = reverse_bits(first, bits);
        (row, stride, height.saturating_sub(row).div_ceil(stride))
    };
    let mut chunks = Vec::new();
    for group in 0..groups {
        let first_plane = group * planes_per_tile;
        let planes = planes_per_tile.min(sample_batch - first_plane);
        if cold && (group > 0 || samples > sample_batch) {
            let rest = groups - group;
            let largest = if group == 0 { groups.next_power_of_two() } else { 1u32 << group.trailing_zeros() };
            let mut sizes = vec![rest];
            sizes.extend((0..=largest.ilog2()).rev().map(|k| 1u32 << k).filter(|&size| size < rest));
            for size in sizes.into_iter().filter(|&size| size > 1 || leaves > 1) {
                let end = group + size;
                let chunk = Chunk { columns: [0, width], row: 0, stride: 1, skip: 0, rows: height, first_plane,
                    planes: sample_batch.min(end * planes_per_tile) - first_plane,
                    leaves: group * leaves..end * leaves };
                if u64::from(chunk.planes) * pixels <= limit { chunks.push(chunk); }
            }
        }
        for leaf in 0..leaves {
            let base = group * leaves + leaf;
            if interleaved {
                if leaf.is_power_of_two() {
                    // The leaves before this one hold the rows congruent to 0
                    // modulo leaves / leaf. The rest of the aligned block of
                    // 2^m leaves is every (leaves / 2^m)-th row but those.
                    for m in (leaf.ilog2() + 2..=bits).rev() {
                        let stride = leaves >> m;
                        let skip = 1 << (m - leaf.ilog2());
                        let chunk = Chunk { columns: [0, width], row: 0, stride, skip,
                            rows: height.div_ceil(stride) - height.div_ceil(leaves / leaf), first_plane, planes,
                            leaves: base..group * leaves + (1 << m) };
                        if fits(&chunk) { chunks.push(chunk); }
                    }
                }
                // Every aligned block that starts here, largest first. A
                // whole-image block is already offered with the group blocks.
                let largest = if leaf == 0 { leaves } else { 1 << leaf.trailing_zeros() };
                for k in (0..=largest.ilog2()).rev() {
                    let size = 1u32 << k;
                    let (row, stride, count) = strided(leaf, size);
                    let chunk = Chunk { columns: [0, width], row, stride, skip: 0, rows: count, first_plane, planes,
                        leaves: base..base + size };
                    let offered = chunks.last().is_some_and(|c: &Chunk| c.leaves == chunk.leaves);
                    if !offered && (size == 1 || fits(&chunk)) { chunks.push(chunk); }
                }
            } else {
                let x = leaf % columns * tile_width;
                let y = leaf / columns * rows;
                chunks.push(Chunk {
                    columns: [x, x.saturating_add(tile_width).min(width)], row: y, stride: 1, skip: 0,
                    rows: rows.min(height - y), first_plane, planes, leaves: base..base + 1,
                });
            }
        }
    }
    (chunks, leaves, interleaved)
}

pub(crate) fn record(
    s: &InstalledScene,
    r: &Renderer,
    uniform: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    light_tree: &wgpu::Buffer,
    cluster_config: &wgpu::Buffer,
    cluster_lights: &wgpu::Buffer,
    objects: &wgpu::Buffer,
    rays: Option<&crate::rt::FrameRays>,
    path_material: &crate::materials::FrameMaterials,
    target: &wgpu::TextureView,
    aovs: &wgpu::Buffer,
    controls: &crate::view::Targets,
    catcher: &wgpu::Buffer,
    pixels: &wgpu::Buffer,
    catcher_base: u32,
    invalid_bitmap_word: u32,
    recorder: &mut crate::graph::Recorder,
    view: &crate::views::ViewDesc,
    outputs: crate::compositor::Dependencies,
) -> Result<()> {
    if !s.graph.runs(crate::graph::Pass::Path) {return Ok(());}
    let guides=controls.denoising_guides.as_ref();
    let render=match &view.kind {crate::views::ViewKind::Image {render,..}=>&render.settings,_=>&s.render};
    let Some(_) = render.settings.integrator.path() else { return Ok(()); };
    let d = &r.device;
    let rays = rays.context("path integrator requires the installed frame TLAS")?;
    let table = &s
        .rays
        .as_ref()
        .context("path integrator requires hit attributes")?
        .alpha;
    let retained = s.path.as_ref().context("path pipeline installed")?;
    let adaptive = retained.adaptive;
    let random_walk = retained.random_walk;
    let flags = u32::from(crate::constants::PATH_USE_ANIMATED_SEED) << 2;
    let rays_table = s.rays.as_ref().context("path ray table")?;
    let mut params = PathUniform {
        // Propagation table offset and the camera-exterior proof.
        propagation: [s.propagation_base,0,0,0],
        pool: [1,1,0,1],
        tile: [0;4],
        queue_layout: [0;4],
        authored_flight: [s.propagation_base,retained.trace.propagation_slot,0,0],
        #[cfg(target_os="macos")]
        metal_dispatch: [0;4],
        implicit: rays_table.implicit,
        bounces: [crate::constants::PATH_MAX_BOUNCES, crate::constants::PATH_DIFFUSE_BOUNCES, crate::constants::PATH_GLOSSY_BOUNCES, crate::constants::PATH_TRANSMISSION_BOUNCES],
        limits: [retained.volume_bounces, rays_table.film_filter, crate::constants::PATH_TRANSPARENT_MAX_BOUNCES,
            constants::PATH_CAUSTICS],
        clamp: [crate::constants::PATH_SAMPLE_CLAMP_DIRECT.to_bits(), crate::constants::PATH_SAMPLE_CLAMP_INDIRECT.to_bits(), 0, 0],
        sampling: [1, s.render.settings.seed, flags | (u32::from(s.camera_exterior)<<31), 0],
        adaptive: [crate::constants::PATH_ADAPTIVE_THRESHOLD.to_bits(), s.rays.as_ref().context("path emitter topology")?.emitters,
            crate::constants::PATH_LIGHT_SAMPLING_THRESHOLD.to_bits(), u32::from(adaptive) | (u32::from(random_walk)<<1)],
        boundaries: [rays_table.boundaries, rays_table.subsurface, 0, rays_table.occupancy_solids],
        environment: [s.environment.distribution_size[0], s.environment.distribution_size[1], s.render.aovs.len() as u32,
            u32::from(guides.is_some())],
        matte: [if s.has_catchers {catcher_base} else {0},invalid_bitmap_word,
            if s.environment.primary.as_ref().is_some_and(|p|p.constant_camera.is_some()) {2} else {0},u32::from(s.shared_connection_visibility)],
    };
    // Previs keeps required ray camera visibility (IES, hair, custom cameras,
    // catchers and propagation) but spends no diffuse or glossy continuation.
    // Existing direct-light MIS handles a zero continuation budget.
    if render.settings.previs {
        params.bounces[1] = 0;
        params.bounces[2] = 0;
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some(limit)=r.reference_transport_bounces {
        params.bounces=[limit;4];
        params.limits[2]=r.reference_transparent_bounces.unwrap_or(limit);
        params.clamp[0]=0f32.to_bits();
        params.clamp[1]=0f32.to_bits();
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some(limit)=r.reference_transparent_bounces {params.limits[2]=limit;}
    let width = target.texture().width();
    let height = target.texture().height();
    let moments = if adaptive {
        let tiles = u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8));
        let bytes = (u64::from(width) * u64::from(height) + 1 + tiles) * constants::PATH_MOMENT_BYTES;
        ensure!(
            bytes <= d.limits().max_buffer_size
                && bytes <= u64::from(d.limits().max_storage_buffer_binding_size),
            crate::gpu_memory::device_limit("path adaptive moments", format_args!("{bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",d.limits().max_storage_buffer_binding_size,d.limits().max_buffer_size), "reduce resolution")
        );
        // Interleaved captures retain their own convergence
        // history, just as their resolve keeps a separate exposure sum.
        let owned;
        let label = if let crate::views::ViewKind::Image {name,..} = &view.kind {
            owned = format!("image {name}: path adaptive moments"); owned.as_str()
        } else { "path adaptive moments" };
        Some(s.transients.buffer(d,label,bytes,wgpu::BufferUsages::STORAGE))
    } else {
        None
    };
    // Per-sample camera environments live in the output texture; only a
    // proven-constant one has storage of its own (its one installed value).
    let environment_constant=s.environment.primary.as_ref().and_then(|p|p.constant_camera.clone())
        .unwrap_or_else(||s.transients.buffer(d,"unused path environment constant",16,wgpu::BufferUsages::STORAGE));
    let trace=&retained.trace;
    let camera_environment_slot=trace.camera_environment_slot;
    if camera_environment_slot.is_some() { params.matte[2]=4; }
    if s.scene.propagation.is_some() && s.environment.primary.as_ref().is_some_and(|env|env.constant_camera.is_none()) {
        params.matte[2]=5;
    }
    let medium=retained.media.is_some();
    let rare_planes = s.camera_programs.iter().map(|camera| {
        let spectral=u32::from(s.spectral || camera.spectral);
        let optics=if camera.program.sensor_entry.is_some() { 24 }
            else if !camera.standard_camera { 5 } else { spectral };
        optics+7*spectral+3*u32::from(!camera.unit_weight)
    }).max().unwrap_or(8*u32::from(s.spectral));
    let physical_hair = trace.queues.physical_hair;
    {
        if !outputs.aovs { params.environment[2]=0; }
        // Only ray-owned controls use the sampled hit.
        let ray_controls = s.plan.effects.implicit || s.scene.propagation.is_some();
        params.sampling[3]=u32::from(ray_controls && outputs.depth) | (u32::from(ray_controls && outputs.ids)<<1)
            | (u32::from(ray_controls && outputs.normals)<<2) | (u32::from(crate::catcher::has_mattes(&s.scene))<<3)
            | (u32::from(s.spectral)<<4);
    }
    let catcher_film=s.has_catchers;
    if catcher_film { params.sampling[3]|=64; }
    let gaussians=trace.gaussians;
    if gaussians { params.sampling[3]|=128; }
    // Each lobe can request ordinary and subsurface visibility per analytic source.
    let receiver_terms = if trace.queues.lit_visibility {
        let sources = lights.size() / std::mem::size_of::<crate::lights::Light>() as u64;
        u32::try_from(sources * u64::from(trace.lit_lobes) * 2)?.max(1).checked_next_power_of_two()
            .context("lit receiver connection storage exceeds address space")?
    } else { 0 };
    // Surface and receiver terms have disjoint lifetimes. The medium segment
    // survives both and reserves its own analytic pair at the end.
    let surface_terms = if params.implicit[3] != 0 {
        REG_PATH_SURFACE_TERMS
    } else if trace.queues.mesh_sources {
        REG_PATH_FIELD_BASE
    } else {
        REG_PATH_MESH_BASE
    };
    let scratch_terms = (REG_PATH_MEDIUM_PHASE_TERM + 1) * u32::from(medium);
    let receiver_capacity =
        receiver_terms.max(surface_terms).max(scratch_terms) + REG_PATH_ANALYTIC_TERMS * u32::from(medium);
    let open_lighting_planes = if trace.queues.lit_visibility { 6u32 } else { 0 };
    // Each slot reserves this many result terms, interleaved in groups of 32 slots.
    params.propagation[3]=receiver_capacity;
    let output_flags=params.sampling[3];
    let authored_outputs = params.environment[2] != 0 && (trace.writes_aovs);
    let first_outputs = authored_outputs || params.environment[3] != 0 || params.sampling[3] & 15 != 0;
    params.sampling[2] |= u32::from(first_outputs) << 3;
    // No boundary producer can create optical state in an install without solids.
    params.sampling[2] |= u32::from(trace.queues.solid || trace.queues.camera_boundary) << 4;
    let flight_planes=if s.scene.propagation.is_some() {12u64 + 3*u64::from(medium)} else {0};
    // Event visibility is an install fact. In the staged route matte.w holds the round.
    let shared_events = s.shared_connection_visibility && flight_planes == 0 && !gaussians && !medium
        && (!trace.queues.fields && !trace.queues.authored_queries);
    params.sampling[2] |= u32::from(shared_events) << 5;
    params.sampling[2] |= u32::from(trace.queues.shadow_shade) << 6;
    // Each simultaneous connection owns its overflow membership words. Small
    // intervals keep their entire mask in raygen locals.
    let bounded_media = retained.media.unwrap_or(0);
    let membership_words = bounded_media.div_ceil(32);
    // Source evaluation caches RGB scattering and anisotropy for each carrier
    // beyond the one local component used by the staged medium shaders.
    let phase_planes = 4 * u64::from(bounded_media.saturating_sub(1));
    let overflow_planes = u64::from(membership_words.saturating_sub(1)) * u64::from(receiver_capacity)
        + 3 * u64::from(membership_words) + phase_planes;
    let planes = {
        // Through FinishSlots, then each term's RGB result, connection record
        // and a queue index. Regional counters are sized in StateLayout.
        let path_and_terms = 53 + 19 * u64::from(receiver_capacity);
        // Interface pair, walk record and sampled source.
        let side_records = 14 + 19 + 11;
        1 + flight_planes + path_and_terms + side_records + 9 * u64::from(params.implicit[1] != 0)
            + 14 * u64::from(params.implicit[3] != 0) + 6 * u64::from(gaussians)
            + 23 * u64::from(physical_hair) + 7 * u64::from(first_outputs)
            + 7 * u64::from(params.environment[3] != 0) + u64::from(rare_planes)
            + overflow_planes + u64::from(open_lighting_planes) + 22 * u64::from(medium) + 20 * u64::from(catcher_film)
    };

    // Each round has packed dimensions and a four-word row grid. Its last
    // three words also launch the regional prefix pass with zero work if empty.
    let bucket_count = s.materials.iter().map(|m|m.program).max().unwrap_or(0)+1;
    let rounds=(params.bounces[0]+params.limits[2]+2) as usize;
    let reflecting_lit=trace.reflecting_lit;
    let phases=if reflecting_lit {2u64} else {1};
    let round_words=if medium {66u64} else {60u64};
    let header_words = (rounds as u64 * phases + 1) * round_words;
    let layout = pool::StateLayout { planes, buckets: bucket_count, header_words };
    let region_size = layout.region_size();
    let storage=d.limits().max_storage_buffer_binding_size.min(d.limits().max_buffer_size);
    // queue_connection and the shadow stages use blocker nodes for ordered
    // shadow hits, field hits, propagation and segments with a solid owner.
    let needs_blockers = trace.queues.shadow_shade || trace.queues.fields || trace.queues.propagation
        || trace.queues.solid || trace.queues.camera_boundary;
    let blocker_words = if needs_blockers { 8 * u64::from(receiver_capacity) } else { 0 };
    let output_words = 4 * (1 + u64::from(params.environment[2])) + u64::from(adaptive);
    // Budget all simultaneously live bindings, including a deferred film row
    // per slot when samples can batch. Each binding also has its device limit.
    let working_set = pool::StateLayout {
        planes: planes + blocker_words + 128 * u64::from(reflecting_lit) + output_words,
        header_words: header_words + 1 + 128 * u64::from(!reflecting_lit),
        buckets: bucket_count,
    };
    let state_budget = (storage / 4).min(u64::from(u32::MAX));
    // A sixteenth of device memory lets inexpensive transport fill the GPU,
    // while expensive connection layouts admit proportionately fewer paths.
    let slot_limit = working_set.capacity((1 << 20).min(trace.max_invocations / receiver_capacity),
        r.device_memory / 16 / 4);
    let slot_limit = u64::from(slot_limit).min(storage.saturating_sub(4) / (4 * blocker_words.max(1)))
        .min(if reflecting_lit { storage / 512 } else { u64::MAX }) as u32;
    let pixel_count = u64::from(width) * u64::from(height);
    // Nested worlds use installation-local transients under their own submission lock.
    // Reserve only slots their picture can occupy, including all batched samples.
    let slot_limit = if s.nested_world {
        u64::from(slot_limit).min(pixel_count.saturating_mul(u64::from(render.settings.samples))) as u32
    } else { slot_limit };
    let capacity = layout.capacity(slot_limit, state_budget);
    anyhow::ensure!(capacity > 0, "lit receiver connections exceed the GPU pool or dispatch limit");
    let sample_batch = if pixel_count <= u64::from(capacity)
        && s.render.motion_blur.as_ref().is_none_or(|shutter| shutter.shutter == 0.)
        && !s.animation.has_shutter_animation() && s.graph.views.image_renders().next().is_none()
        && !medium && output_flags & 15 == 0 && guides.is_none() && !s.has_catchers {
        let limit = render.settings.samples.min(d.limits().max_compute_workgroups_per_dimension);
        layout.batch_size(capacity, pixel_count, output_words, state_budget, limit)
    } else { 1 };
    // Keep the original sample planes and their frame uniforms. Only the
    // spatial extent of each transport launch follows the measured time.
    let capacity_limit = capacity.min(pixel_count.saturating_mul(u64::from(sample_batch)).min(u64::from(u32::MAX)) as u32);
    let recorded_limit = TileBudget::capacity(&view.path_budget, capacity_limit);
    // Cover the image before adding another plane. Each full-image tile then
    // measures the same mix of pixels, even for a locally expensive camera.
    let plane_limit = (u64::from(recorded_limit) / pixel_count).max(1) as u32;
    let planes_per_tile = sample_batch.div_ceil(sample_batch.div_ceil(plane_limit));
    let pixels_per_tile = recorded_limit / planes_per_tile;
    let tile_width = width.div_ceil(width.div_ceil(pixels_per_tile));
    let rows = height.div_ceil(height.div_ceil(pixels_per_tile / tile_width));
    // Before any measurement, the first plane group runs in cold leaves and
    // times the whole image. Later groups may then run as larger blocks.
    let (tile_chunks, leaves, interleaved) = tile_chunks([width, height], [tile_width, rows], planes_per_tile,
        sample_batch, render.settings.samples, !view.path_budget.measured(), u64::from(capacity_limit));
    let grows = tile_chunks.iter().any(|chunk| !chunk.is_leaf());
    // Admission chooses the tiles and sample batch. Only their live slots
    // need backing, without padding the tile to the device limit. A growing
    // recording reserves the whole admitted batch instead: a fast device's
    // measured recording then reuses this pool rather than allocating a second
    // one while the other frame slots still hold their cold recordings.
    let capacity = if grows { capacity_limit }
        else { tile_chunks.iter().map(|chunk| chunk.rays(sample_batch)).max().unwrap_or(1) };
    let header_offset = layout.header_offset(capacity);
    let output_start = header_offset + header_words;
    // Reset covers the region counters and round headers with a strided loop.
    let reset_width = capacity.div_ceil(region_size).saturating_mul(bucket_count)
        .max(rounds as u32 * phases as u32 + 1)
        .min(trace.max_invocations);
    #[cfg(target_os="macos")]
    let reset_width = {
        let width = reset_width.min(d.limits().max_compute_workgroups_per_dimension.saturating_mul(GROUP_WIDTH));
        params.metal_dispatch[1] = width;
        width
    };
    params.pool = [tile_width*rows, sample_batch, 0, (rounds as u64 * phases) as u32];
    let stage_buffer = |label, bytes, usage| {
        if s.nested_world { s.transients.buffer(d, label, bytes, usage) }
        else { r.path_pool.buffer(d, label, bytes, usage) }
    };
    let state_words = output_start + if sample_batch > 1 {
        u64::from(sample_batch) * pixel_count * output_words
    } else { 0 };
    {
        let header = header_offset as u32 - capacity * flight_planes as u32;
        if flight_planes!=0 { params.authored_flight[2]=header; }
        let tail_planes = open_lighting_planes + 22 * u32::from(medium) + 7 * u32::from(first_outputs) + 20 * u32::from(catcher_film);
        let overflow_start = header - u32::try_from(u64::from(capacity) * overflow_planes)?;
        params.queue_layout = [capacity * receiver_capacity, 0, overflow_start - capacity * tail_planes, overflow_start];
    }

    let mut stages=Vec::new();
    {
        let queues = trace.queues;
        for reference in 0..=usize::from(catcher_film) {
            let start=reference*rounds;
            stages.push((start,6));
            if adaptive && sample_batch == 1 && reference==0 { stages.push((start,23)); }
            stages.push((start,if reference==0 {1} else {31}));
            if !s.camera_exterior { stages.push((start,13)); }
            for round in 0..rounds {
                let step=start+round;
                // Both surface passes publish fresh connections to their own phase header.
                let connections = [16,34,39,3,47,50,51,52,53,54,12];
                let reachable = |mode| queues.reachable(mode) && (medium || !requires_medium(mode));
                for mode in [2,46,49,37,32,35,27,14,10,11,44,41,38,0,30,25,17,48,40,45,19,22,8].into_iter().chain(connections).chain([36,42,9,26,43,4,15,5]) {
                    if mode==30 && (!first_outputs || reference!=0) { continue; }
                    if reachable(mode) { stages.push((step,mode)); }
                }
                if catcher_film { stages.push((step,18)); }
                if adaptive && sample_batch == 1 && reference==0 { stages.push((step,24)); }
                if reflecting_lit {
                    for mode in [44,0,17,48,40,45,19,22].into_iter().chain(connections).chain([42,9,15,5]) {
                        if reachable(mode) { stages.push((step,64+mode)); }
                    }
                    if catcher_film { stages.push((step,64+18)); }
                    if adaptive && sample_batch == 1 && reference==0 { stages.push((step,64+24)); }
                }
            }
        }
    }
    if sample_batch > 1 { stages.push((0,7)); }
    let chunks = tile_chunks.len();
    let first_plane = |index: usize| tile_chunks[index].first_plane;
    let tile = |index: usize| tile_chunks[index].tile();
    let alignment = d.limits().min_uniform_buffer_offset_alignment as usize;
    let stride = std::mem::size_of::<PathUniform>().next_multiple_of(alignment);
    let uniform_bytes = (chunks*stages.len()).checked_mul(stride)
        .filter(|&bytes| bytes as u64 <= d.limits().max_buffer_size
            && bytes.saturating_sub(stride) <= u32::MAX as usize)
        .ok_or_else(|| crate::gpu_memory::DeviceLimit("path settings exceed buffer or dynamic-offset limit".into()))?;
    let mut uniforms = vec![0u8; uniform_bytes];
    for chunk in 0..chunks*stages.len() {
        let (round,mode)=stages[chunk/chunks];
        params.sampling[3]=output_flags | (camera_environment_slot.unwrap_or(0)<<13) | (u32::from(round>=rounds)<<5);
        let round=round%rounds;
        params.matte[3]=round as u32; params.queue_layout[1]=round as u32 * receiver_capacity;
        if mode == 6 {
            // Reset does not consume the per-round RNG offset. Supply the exact
            // requested extent even when the retained binding is larger.
            params.queue_layout[1] = u32::try_from(state_words)?;
            params.sampling[2] |= (rare_planes << 8) | (u32::from(physical_hair) << 16)
                | (u32::from(open_lighting_planes != 0) << 17);
        }
        params.propagation[1]=capacity;
        // Both subsurface walkers publish to the exit-surface list.
        params.propagation[2]=if mode==64 {30} else if mode%64==48 {17} else {mode%64};
        params.adaptive[3]=(params.adaptive[3]&3) | (u32::from(reflecting_lit)<<2) | (u32::from(mode>=64)<<3);
        params.propagation[0]=u32::from(!s.camera_exterior) | (u32::from(medium)<<1);
        params.clamp[2]=(bucket_count as f32).to_bits();
        params.pool[2]=output_start as u32; params.clamp[3]=(header_offset+round_words*(round as u64*phases+u64::from(mode>=64))) as u32;
        #[cfg(target_os="macos")]
        if !matches!(mode%64,1|6|7|23|31) {
            params.metal_dispatch[0] = params.clamp[3] + queue_word(mode%64);
        }
        #[cfg(target_os="macos")]
        {
            let [first, end] = tile_chunks[chunk % chunks].columns;
            params.metal_dispatch[2] = end - first;
        }
        params.tile = tile(chunk % chunks);
        params.pool[0] = tile_chunks[chunk % chunks].pixels();
        params.boundaries[2] = first_plane(chunk % chunks);
        // The camera launch initializes only these planes' slots. The pool
        // may be larger: a cold growing recording reserves the whole batch.
        params.sampling[0] = tile_chunks[chunk % chunks].planes;
        uniforms[chunk * stride..chunk * stride + std::mem::size_of::<PathUniform>()]
            .copy_from_slice(bytemuck::bytes_of(&params));
    }
    let config = init(d, "path settings", &uniforms, wgpu::BufferUsages::UNIFORM);
    let mut entries = vec![
        entry(10, light_tree.as_entire_binding()),
        entry(0, uniform.as_entire_binding()),
        entry(1, objects.as_entire_binding()),
        entry(2, lights.as_entire_binding()),
        entry(
            3,
            wgpu::BindingResource::TextureView(&s.environment.specular),
        ),
        entry(4, wgpu::BindingResource::Sampler(&s.environment.sampler)),
        entry(
            5,
            wgpu::BindingResource::TextureView(&s.environment.diffuse),
        ),
        entry(7, cluster_config.as_entire_binding()),
        entry(8, cluster_lights.as_entire_binding()),
        entry(6, wgpu::BindingResource::TextureView(&s.environment.brdf)),
        entry(
            9,
            wgpu::BindingResource::TextureView(&s.environment.ltc),
        ),
        entry(15, light_tree.as_entire_binding()),
        entry(11, rays.tlas.as_binding()),
        entry(12, table.as_entire_binding()),
        entry(13, wgpu::BindingResource::Buffer(wgpu::BufferBinding {buffer: &config, offset: 0,
            size: std::num::NonZeroU64::new(std::mem::size_of::<PathUniform>() as u64)})),
        entry(14, wgpu::BindingResource::TextureView(target)),
        entry(27,s.environment.primary.as_ref().and_then(|p|p.image_data.as_ref()).unwrap_or(table).as_entire_binding()),
        entry(16, wgpu::BindingResource::TextureView(&s.environment.source)),
        entry(17, s.environment.distribution.as_ref().unwrap_or(table).as_entire_binding()),
        entry(18,rays.emitter_weights.as_ref().map_or(table,|weights|&weights.buffer).as_entire_binding()),
    ];
    entries.push(entry(19, aovs.as_entire_binding()));
    let unused_guides = guides.is_none().then(|| s.transients.buffer(d,"unused path guides",32,wgpu::BufferUsages::STORAGE));
    entries.push(entry(20,guides.or(unused_guides.as_ref()).unwrap().as_entire_binding()));
    entries.extend([entry(21,wgpu::BindingResource::TextureView(&controls.post_depth)),entry(22,wgpu::BindingResource::TextureView(&controls.post_normals)),entry(23,wgpu::BindingResource::TextureView(&controls.post_ids))]);
    entries.push(entry(24, catcher.as_entire_binding()));
    entries.push(entry(25, pixels.as_entire_binding()));
    entries.push(entry(26, environment_constant.as_entire_binding()));
    if let Some(moments) = &moments {
        entries.push(entry(28, moments.as_entire_binding()));
    }
    // Transport also writes the control targets here, so it runs in samples that
    // produce no colour. The camera environment pass runs in exactly the samples
    // transport does: transport reads what that pass left in the output.
    let targets = |dispatch: crate::graph::Dispatch| {
        if (params.sampling[3]&7!=0) || rays_table.implicit[1]>0 || s.scene.propagation.is_some() || s.plan.effects.implicit {dispatch.all_targets()} else {dispatch}
    };
    let unused_moments=(!adaptive).then(||s.transients.buffer(d,"unused path moments",constants::PATH_MOMENT_BYTES,wgpu::BufferUsages::STORAGE));
    let (group,address,state,header) = {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_SRC;
        let state=stage_buffer("queued path fields", 4 * state_words, usage);
        let blockers=stage_buffer("queued shadow blocker nodes",(1 + blocker_words * u64::from(capacity)) * 4,wgpu::BufferUsages::STORAGE);
        let slots=if reflecting_lit {capacity} else {1};
        let lit_results=stage_buffer("returned lit closures",u64::from(slots)*512,wgpu::BufferUsages::STORAGE);
        entries.push(entry(TraceLayout::LIT_CLOSURES,lit_results.as_entire_binding()));
        entries.push(entry(TraceLayout::BLOCKERS,blockers.as_entire_binding()));
        entries.push(entry(TraceLayout::FILM,pixels.as_entire_binding()));
        if let Some(dummy)=&unused_moments {entries.push(entry(28,dummy.as_entire_binding()));}
        entries.iter_mut().find(|e|e.binding==25).unwrap().resource=state.as_entire_binding();
        #[cfg(any(target_os="linux",target_os="windows"))]
        let address=unsafe {
            type Vk=wgpu::hal::api::Vulkan;
            let device=d.as_hal::<Vk>().unwrap();
            let buffer=state.as_hal::<Vk>().unwrap();
            device.raw_device().get_buffer_device_address(&ash::vk::BufferDeviceAddressInfo::default().buffer(buffer.raw_buffer()))
        };
        #[cfg(not(any(target_os="linux",target_os="windows")))]
        let address=0u64;
        (d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace scene"),layout:&trace.globals,entries:&entries}),address,state,4*header_offset)
    };
    let material=path_material.trace_bind(d,&trace.material);
    let geometry=rays.hit_bindings();
    let hits=d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace geometry"),layout:&trace.hits,
        entries:&[entry(0,wgpu::BindingResource::BufferArray(&geometry))]});
    #[cfg(target_os="macos")]
    let metal_args = Some(trace.metal_launch.bind(d,&state,&config));
    // Rounds and tiles reuse the same stage programs. Resolve each scheduled
    // mode once before recording dispatches.
    let mut executables = [None; 64];
    {
        for &(_, mode) in &stages {
            let mode = mode % 64;
            let executable = &mut executables[mode as usize];
            if executable.is_some() {
                continue;
            }
            let program = match mode {19=>0,40=>38,45=>44,_=>mode};
            *executable = Some(if program == 0 {
                &trace.executable
            } else {
                trace.stages.iter().find(|(id, _)| *id == program).map(|(_, exe)| exe)
                    .with_context(|| format!("internal error: missing executable for path stage mode {mode} (program {program})"))?
            });
        }
    }
    let dispatches: Vec<_> = (0..chunks*stages.len()).map(|chunk| {
        let [x, end_x] = tile_chunks[chunk % chunks].columns;
        let (rows, planes) = (tile_chunks[chunk % chunks].rows, tile_chunks[chunk % chunks].planes);
        let (round,mode)=stages[chunk/chunks];
        let round=round%rounds;
        let phase=u64::from(mode>=64);
        let mode=mode%64;
        let argument_address = |offset: u64| {
            let size = state.size();
            assert!(offset + 12 <= size, "path launch dimensions exceed state binding");
            address + offset
        };
        let exe = executables[mode as usize].expect("validated path stage");
        let dims={
            assert!(state_words <= state_budget && 4 * state_words <= state.size(),
                "path state columns, headers or sample outputs exceed binding");
            match mode {
                6 => [reset_width,1,1],
                31 if cfg!(target_os="macos") => [end_x-x,rows,1],
                1 if cfg!(target_os="macos") => [end_x-x,rows,planes],
                31 => { let args=argument_address(45*4); [args as u32,(args>>32) as u32,0] },
                23 => [end_x-x,rows,1],
                1 if adaptive && sample_batch == 1 => {
                    let args = argument_address(header + (rounds as u64 * phases * round_words + 3) * 4);
                    [args as u32,(args>>32) as u32,0]
                }
                1 => [end_x-x,rows,planes],
                7 => [width,height,1],
                _ => {
                    let word = u64::from(queue_word(mode));
                    assert!(word + 3 <= round_words);
                    let args = argument_address(header + ((round as u64*phases+phase)*round_words + word)*4);
                    [args as u32,(args>>32) as u32,0]
                }
            }
        };
        #[allow(unused_mut)]
        let mut dispatch = crate::graph::Dispatch::path_trace(exe.clone(), group.clone(),
            material.clone(), hits.clone(), (chunk*stride) as u32, dims);
        #[cfg(target_os="macos")]
        if !matches!(mode,1|6|7|23|31) {
            dispatch.metal_args = metal_args.clone();
        }
        let dispatch=dispatch.at_path_stage(round,mode,chunk%chunks);
        if matches!(mode,7|18|24|31) {dispatch} else {targets(dispatch)}
    }).collect();
    let pilot_dispatch = |moments: &wgpu::Buffer| {
        let samples = match &view.kind {
            crate::views::ViewKind::Image { render, .. } => render.exposure_samples,
            _ => crate::plan::sampling_counts(render, true).0,
        };
        variance_dispatch(r, moments, width, height, samples)
    };
    {
        // Timings have one timestamp pair per name per sample. A profile run
        // isolates one stage in every round. The ordinary frame uses one pair
        // per round, including all of its upkeep.
        let bands = vec![(state, header)];
        let tiles = TileBudget {
            cost: view.path_budget.clone(), limit: capacity_limit, recorded: recorded_limit,
            leaf: tile_width * rows * planes_per_tile, chunks: tile_chunks, leaves, grows, interleaved,
        };
        let feedback = Some(std::sync::Arc::new(crate::graph::PathFeedback::new(
            d, bands, address, phases*round_words*4, sample_batch as usize, tiles,
        )));
        let selected = std::env::var("VORK_STAGE_PROFILE").ok().and_then(|s| s.parse::<u32>().ok());
        // Reference renders can schedule more rounds than the per-round query
        // budget. Their tail shares a timing interval while keeping feedback
        // and command recording at round boundaries.
        const TIMED_ROUNDS: usize = 22;
        let group_tiled = cfg!(target_os="macos") && chunks > 1 && selected.is_none();
        let mut pending=Vec::new();
        for tile in 0..chunks {
            for (index,stage) in dispatches.chunks(chunks).enumerate() {
                let band=&stage[tile..tile+1];
                let (round,mode)=stages[index];

                let reference = round >= rounds;
                let round = round % rounds;
                if mode == 7 {
                    if tile + 1 != chunks { continue; }
                    let name = crate::constants::GPU_SPANS[75];
                    recorder.compute(crate::graph::Pass::Path,name,name,false,band.to_vec());
                    recorder.feedback_last(r,feedback.clone());
                    continue;
                }
                if round < TIMED_ROUNDS && !reference && selected==Some(mode) {
                    if !pending.is_empty() {
                        let name=crate::constants::GPU_SPANS[32+round];
                        recorder.compute(crate::graph::Pass::Path,name,name,false,std::mem::take(&mut pending));
                        recorder.feedback_last(r,feedback.clone());
                    }
                    let name=crate::constants::GPU_SPANS[76+round];
                    recorder.compute(crate::graph::Pass::Path,name,name,false,band.to_vec());
                    recorder.feedback_last(r,feedback.clone());
                } else { pending.extend_from_slice(band); }
                let end_of_round = mode == 64*u32::from(reflecting_lit) +
                    if adaptive && sample_batch==1 && !reference {24} else if catcher_film {18} else {5};
                let flush = if group_tiled {
                    finish_tiled_group(pending.len(), end_of_round, round + 1, rounds)
                } else { end_of_round };
                if flush && !pending.is_empty() {
                    let name=if chunks>1 {crate::constants::GPU_SPANS[32]} else if round>=TIMED_ROUNDS {"queue tail"} else {crate::constants::GPU_SPANS[if reference {54+round} else if selected.is_some(){98+round}else{32+round}]};
                    recorder.compute(crate::graph::Pass::Path,name,name,false,std::mem::take(&mut pending));
                    recorder.feedback_last(r,feedback.clone());
                }
            }
        }
        if adaptive {
            let pilot = pilot_dispatch(moments.as_ref().unwrap());
            if sample_batch > 1 { recorder.path_pilot(pilot); }
            else { recorder.staged_path_pilot(pilot); }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn closest_queue_probes_start_bounded_tiled_groups() {
        for mode in [2, 46, 49] {
            assert!(starts_closest_queue(mode));
            assert_eq!(queue_word(mode), 0);
        }
        for mode in [6, 32, 37] { assert!(!starts_closest_queue(mode)); }
        let rounds = 65;
        for stages_per_round in [1, 17, 64] {
            let mut pending = 0;
            for round in 0usize..rounds {
                if round.is_power_of_two() {
                    assert_eq!(pending, 0, "probe for round {round} must precede its group");
                }
                for stage in 1..=stages_per_round {
                    pending += 1;
                    assert!(pending * 2 <= crate::command_finish::METAL_SEGMENT_PASSES as usize);
                    if finish_tiled_group(pending, stage == stages_per_round, round + 1, rounds) {
                        pending = 0;
                    }
                }
            }
            assert_eq!(pending, 0, "tile must finish its last round");
        }
    }

    /// Walk the chunks as the frame does: a chunk runs when it starts at the
    /// next uncovered leaf and is a leaf, or once a launch has been timed, a
    /// block `fits` allows. Empty interleaved leaves cover without a launch.
    fn walk(chunks: &[super::Chunk], fits: impl Fn(&super::Chunk) -> bool) -> Vec<usize> {
        let mut covered = 0;
        let mut ran = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            if chunk.starts_at(covered) && (chunk.is_leaf() || (!ran.is_empty() && fits(chunk))) {
                covered = chunk.end();
                if chunk.rows > 0 { ran.push(index); }
            }
        }
        ran
    }

    /// Every (plane, row) the walk launches, each exactly once.
    fn covers_each_row_once(chunks: &[super::Chunk], ran: &[usize], height: u32, planes: u32) {
        let mut seen = std::collections::HashSet::new();
        for &i in ran {
            let c = &chunks[i];
            for plane in c.first_plane..c.first_plane + c.planes {
                for k in 0..c.rows {
                    let row = c.image_row(k);
                    assert!(row < height && seen.insert((plane, row)), "chunk {i} repeats a row");
                }
            }
        }
        assert_eq!(seen.len() as u32, height * planes);
    }

    #[test]
    fn cold_tiles_interleave_rows_and_grow_after_one_timed_leaf() {
        // Black hole, cold: 320x180, 16 planes, leaves of at most 320x50.
        // Four interleaved leaves hold rows 0, 2, 1 and 3 modulo four.
        let (chunks, leaves, interleaved) = super::tile_chunks([320, 180], [320, 50], 1, 16, 16, true, 320 * 180 * 16);
        assert!(interleaved && leaves == 4);
        let rows: Vec<_> = chunks.iter().filter(|c| c.is_leaf()).take(4).map(|c| (c.row, c.stride, c.rows)).collect();
        assert_eq!(rows, [(0, 4, 45), (2, 4, 45), (1, 4, 45), (3, 4, 45)]);
        assert_eq!(chunks.iter().filter(|c| c.is_leaf()).count(), 64);
        // Unlimited budget: one timed leaf sizes the rest of the first image
        // (every row not 0 mod 4), then the other fifteen planes at once.
        let ran = walk(&chunks, |_| true);
        let shape: Vec<_> = ran.iter().map(|&i| (chunks[i].first_plane, chunks[i].planes, chunks[i].leaves.len())).collect();
        assert_eq!(shape, [(0, 1, 1), (0, 1, 3), (1, 15, 60)]);
        let rest = &chunks[ran[1]];
        assert_eq!((rest.tile(), rest.rows), ([0, 0, 4, 1], 135));
        assert_eq!((0..5).map(|k| rest.image_row(k)).collect::<Vec<_>>(), [1, 2, 3, 5, 6]);
        covers_each_row_once(&chunks, &ran, 180, 16);
        // The rest does not fit: leaf, leaf, then the aligned pair of leaves.
        let ran = walk(&chunks, |c| c.leaves.len() <= 2);
        let shape: Vec<_> = ran.iter().take(3).map(|&i| (chunks[i].first_plane, chunks[i].leaves.len())).collect();
        assert_eq!(shape, [(0, 1), (0, 1), (0, 2)]);
        assert_eq!((chunks[ran[2]].row, chunks[ran[2]].stride), (1, 2));
        // No block fits: every leaf runs.
        assert_eq!(walk(&chunks, |_| false).len(), 64);
        // Every walk covers each row of each plane once, whatever the budget allows.
        for most in [2, 3, 4, 8, 16, 32, 64] {
            let ran = walk(&chunks, |c| c.leaves.len() <= most);
            covers_each_row_once(&chunks, &ran, 180, 16);
            assert!(ran.windows(2).all(|w| chunks[w[0]].end() <= chunks[w[1]].leaves.start));
        }
        // The pool needs the largest block: fifteen of the sixteen planes.
        assert_eq!(chunks.iter().map(|c| c.rays(16)).max(), Some(320 * 180 * 15));
        // A measured recording is contiguous leaves only.
        let (measured, leaves, interleaved) = super::tile_chunks([320, 180], [320, 50], 1, 16, 16, false, u64::MAX);
        assert!(!interleaved && leaves == 4 && measured.len() == 64);
        assert!(measured.iter().all(|c| c.is_leaf() && c.stride == 1));
        // Leaves narrower than a row stay contiguous and get no block within the image.
        let (narrow, _, interleaved) = super::tile_chunks([640, 360], [320, 1], 1, 1, 1, true, u64::MAX);
        assert!(!interleaved && narrow.iter().all(|c| c.is_leaf()));
    }

    #[test]
    fn cold_full_hd_first_image_takes_two_launches() {
        // 1920x1080, one plane per batch, eight samples: 135 leaves of eight
        // rows round up to 256 interleaved leaves of at most five rows.
        let (chunks, leaves, _) = super::tile_chunks([1920, 1080], [1920, 8], 1, 1, 8, true, 1920 * 1080);
        assert_eq!(leaves, 256);
        assert!(chunks.iter().filter(|c| c.is_leaf()).all(|c| c.rows <= 5 && c.rows >= 4));
        // One timed leaf, then the rest of the image.
        let first = walk(&chunks, |_| true);
        assert_eq!(first.len(), 2);
        covers_each_row_once(&chunks, &first, 1080, 1);
        // A pool of half the image: after two leaves, the rest of the first
        // half (even rows not 0 mod 128), then the other half (odd rows).
        let (half, _, _) = super::tile_chunks([1920, 1080], [1920, 8], 1, 1, 8, true, 1920 * 540);
        let ramp = walk(&half, |c| c.leaves.start >= 2);
        let sizes: Vec<_> = ramp.iter().map(|&i| half[i].leaves.len()).collect();
        assert_eq!(sizes, [1, 1, 126, 128]);
        assert_eq!(half[ramp[2]].tile(), [0, 0, 64, 2]);
        covers_each_row_once(&half, &ramp, 1080, 1);
        // Two equal leaves give no secant; a pair then does, and the rest of
        // the image follows from leaf 4 (every row not 0 mod 64).
        let ramp = walk(&chunks, |c| c.leaves.len() <= 2 || c.leaves.start == 4);
        let sizes: Vec<_> = ramp.iter().map(|&i| chunks[i].leaves.len()).collect();
        assert_eq!(sizes, [1, 1, 2, 252]);
        assert_eq!(chunks[ramp[3]].tile(), [0, 0, 64, 1]);
        covers_each_row_once(&chunks, &ramp, 1080, 1);
        // A later sample, once timed, may run the whole image in one launch.
        assert_eq!(chunks[0].leaves, 0..256);
        // At most half the image per launch: a leaf, the rest of the first half, the other half.
        let half = walk(&chunks, |c| c.leaves.len() <= 128);
        assert_eq!(half.iter().map(|&i| chunks[i].leaves.len()).collect::<Vec<_>>(), [1, 127, 128]);
        covers_each_row_once(&chunks, &half, 1080, 1);
    }

    #[test]
    fn interleaved_leaves_past_the_last_row_are_empty() {
        // Three rows, one row per leaf: four leaves, the one for row 3 is empty.
        let (chunks, leaves, interleaved) = super::tile_chunks([64, 3], [64, 1], 1, 1, 1, true, u64::MAX);
        assert!(interleaved && leaves == 4);
        assert_eq!(chunks.iter().filter(|c| c.is_leaf() && c.rows == 0).count(), 1);
        for most in [1, 2, 3, 4] {
            covers_each_row_once(&chunks, &walk(&chunks, |c| c.leaves.len() <= most), 3, 1);
        }
    }

    #[test]
    fn path_layout_fits_every_backend_per_stage() {
        let globals = layout_entries();
        let materials = crate::pipelines::material_entries_for(
            vork_slang::registry::MATERIAL_TEXTURE_CAPACITY,
            vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);
        let hits = [crate::rt::hit_buffers_entry(0, wgpu::ShaderStages::COMPUTE)];
        let groups: [&[wgpu::BindGroupLayoutEntry]; 3] = [&globals, &materials, &hits];
        crate::pipelines::check_stage_limits("path layout", &groups, wgpu::ShaderStages::COMPUTE).unwrap();
    }

    use super::*;

    #[test]
    fn material_room_refuses_only_pairs_the_device_cannot_bind() {
        let (t, s) = MaterialRoom::BASE;
        // 32 shared slots above the minimum and at least 32 of each type.
        let room = MaterialRoom { textures: 40, samplers: 32, shared: 32 };
        assert_eq!(room.partition(), (t, s + 32));
        // One extra image and no extra sampler fits, though not the default table.
        room.check(t + 1, s).unwrap();
        assert_eq!(room.capacity_for(t + 1, s), (t + 32, s));
        room.check(t + 32, 0).unwrap();
        assert_eq!(room.capacity_for(t + 32, 0), (t + 32, s));
        room.check(t + 12, s + 20).unwrap();
        assert_eq!(room.capacity_for(t + 12, s + 20), (t + 12, s + 20));
        // Scenes inside the device-wide table keep its shared layout.
        assert_eq!(room.capacity_for(t, s + 32), (t, s + 32));
        assert_eq!(room.capacity_for(0, 0), room.partition());
        // The pair must fit the shared room as well as each type's room.
        let shared = room.check(t + 13, s + 20).unwrap_err();
        assert!(shared.contains("shared staged capacity"), "{shared}");
        let textures = room.check(t + 33, 0).unwrap_err();
        assert!(textures.contains(&format!("{} material textures exceed staged capacity {}", t + 33, t + 32)), "{textures}");
        let samplers = MaterialRoom { textures: 64, samplers: 8, shared: 64 }.check(0, s + 9).unwrap_err();
        assert!(samplers.contains(&format!("exceed staged capacity {}", s + 8)), "{samplers}");
        // A type limit below the shared room leaves the rest to the other type.
        let narrow = MaterialRoom { textures: 10, samplers: 100, shared: 50 };
        assert_eq!(narrow.partition(), (t, s + 50));
        assert_eq!(narrow.capacity_for(t + 10, s + 40), (t + 10, s + 40));
        narrow.check(t + 10, s + 40).unwrap();
        assert!(narrow.check(t + 10, s + 41).is_err());
    }

    /// A copy of staged_transport.slang's solid_bounds_hold (its object-space margin
    /// γ7·(|W|·|p|+|W_t|)), in f32 as the kernel evaluates it.
    fn kernel_holds(bounds: (Vec3, Vec3), model: Mat4, p: Vec3) -> bool {
        let w = model.inverse();
        let local = w.transform_point3(p);
        let error = Vec3::from_array([0, 1, 2].map(|i| w.row(i).abs().dot(p.abs().extend(1.)))) * vork_slang::registry::FP32_GAMMA7;
        !(local + error).cmplt(bounds.0).any() && !(local - error).cmpgt(bounds.1).any()
    }
    #[test]
    fn placed_bounds_hold_every_point_the_kernel_holds() {
        let unit = (Vec3::splat(-0.5), Vec3::splat(0.5));
        for model in [
            Mat4::from_translation(Vec3::new(1000., 0., 0.)),
            Mat4::from_translation(Vec3::new(-4000., 250., 9000.)),
            Mat4::from_scale_rotation_translation(Vec3::new(0.01, 3., 100.), glam::Quat::from_rotation_y(0.7), Vec3::new(1000., -20., 5.)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1e-3), glam::Quat::from_rotation_x(1.1), Vec3::new(0., 0., 2000.)),
            // A sheared placement (condition number about 100) at the origin.
            Mat4::from_cols(glam::Vec4::new(0.5, 0.49, 0., 0.), glam::Vec4::new(0.49, 0.5, 0., 0.), glam::Vec4::Z, glam::Vec4::W),
        ] {
            let (lo, hi) = placed_bounds(unit, model);
            assert!(lo.is_finite() && hi.is_finite(), "{model:?}");
            // Along each axis from the solid's centre, find the farthest point the
            // kernel holds (the held set is convex, so bisect).
            let centre = model.transform_point3(Vec3::ZERO);
            for axis in 0..3 {
                for side in [-1_f32, 1.] {
                    let at = |d: f32| {let mut q = centre; q[axis] += side * d; q};
                    let (mut held, mut out) = (0_f32, 2. * (hi[axis] - lo[axis]));
                    assert!(!kernel_holds(unit, model, at(out)));
                    loop {
                        let mid = 0.5 * (held + out);
                        if mid == held || mid == out {break;}
                        if kernel_holds(unit, model, at(mid)) {held = mid} else {out = mid}
                    }
                    let p = at(held);
                    assert!(p[axis] >= lo[axis] && p[axis] <= hi[axis], "{model:?} axis {axis} side {side}: kernel holds {p:?} outside {lo:?}..{hi:?}");
                }
            }
        }
        // Too ill-conditioned to bound (eigenvalues 1 and 2^-22): unbounded.
        let (a, b) = (0.5 + 2_f32.powi(-23), 0.5 - 2_f32.powi(-23));
        let ill = Mat4::from_cols(glam::Vec4::new(a, b, 0., 0.), glam::Vec4::new(b, a, 0., 0.), glam::Vec4::Z, glam::Vec4::W);
        assert_eq!(placed_bounds(unit, ill), UNBOUNDED);
    }

    #[test]
    fn open_solids_are_found_across_groups() {
        // A unit cube: 12 triangles over 8 corners, outward winding.
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let quads = |faces: &[[u32; 4]]| -> Vec<u32> {faces.iter().flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).collect()};
        let closed = |indices: &[u32]| closed_edges(triangles(indices));
        let cube = quads(&faces);
        assert!(closed(&cube));
        // Material groups are checked together, including winding and duplicate faces.
        assert!(!closed(&quads(&faces[..5])));
        assert!(!closed(&[quads(&faces[..5]), quads(&[[1, 5, 7, 3]])].concat()));
        assert!(!closed(&[cube.clone(), quads(&faces[5..])].concat()));
        assert!(!closed(&[cube.clone(), vec![0, 0, 1]].concat()));
    }

    fn check_boundary_ranges(positions: Vec<[f32; 3]>, indices: Vec<u32>, split: usize, deform: bool) -> (bool, bool) {
        let geometry = crate::geometry::Geometry {
            vertices: positions.into_iter().map(|position| Vertex {
                POSITION: position, ..bytemuck::Zeroable::zeroed()
            }).collect(),
            indices,
            point_centers: Vec::new(),
            point_widths: Vec::new(),
            refinement: None,
            vertex_ids: Vec::new(),
            primitive_ids: Vec::new(),
            bounds: (Vec3::ZERO, Vec3::ZERO),
            uv_sets: 0,
            attributes: Default::default(),
        };
        let ranges = [
            BoundaryRange { geometry: &geometry, start: 0, end: split, deform },
            BoundaryRange { geometry: &geometry, start: split, end: geometry.indices.len(), deform },
        ];
        let mut welds = Default::default();
        (boundary_closed(&ranges, &mut welds), !welds.is_empty())
    }

    #[test]
    fn split_seam_preserves_centimetre_triangle_with_distant_vertex() {
        let corners: [[f32; 3]; 4] = [[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 20_000.]];
        let tetrahedron = vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
        assert_eq!(check_boundary_ranges(corners.to_vec(), tetrahedron.clone(), 3, false), (true, false));

        // Duplicate the near face's positions as a separate attribute chart.
        let mut positions = corners.to_vec();
        positions.extend([[-0., 0., 0.], corners[1], corners[2]]);
        let mut split = tetrahedron;
        for index in &mut split[..3] {
            *index += 4;
        }
        assert_eq!(check_boundary_ranges(positions.clone(), split.clone(), 3, false), (true, true));
        assert_eq!(check_boundary_ranges(positions.clone(), split.clone(), 3, true), (false, false));

        // Even a one-ULP mismatch at the seam leaves the boundary open.
        positions[5][0] = positions[5][0].next_up();
        assert_eq!(check_boundary_ranges(positions, split, 3, false), (false, true));
    }

    #[test]
    fn projected_ocean_grid_requires_a_closed_skirt() {
        // Project screen rays from one metre above the surface. The near
        // grid has centimetre edges while the horizon row reaches 20 km.
        let mut positions = Vec::new();
        for down in [1., 0.25, 1. / 20_000.] {
            for across in [-0.01, 0., 0.01] {
                positions.push([across / down, 0., 1. / down]);
            }
        }
        let mut top = Vec::new();
        for i in [0, 1, 3, 4] {
            top.extend([i, i + 3, i + 1, i + 1, i + 3, i + 4]);
        }
        let perimeter = [0, 3, 6, 7, 8, 5, 2, 1];
        positions.extend(perimeter.map(|i| {
            let [x, _, z] = positions[i];
            [x, -120., z]
        }));
        positions.push([0., -120., 10_000.]);
        let mut closed = top.clone();
        for i in 0..perimeter.len() {
            let j = (i + 1) % perimeter.len();
            let (a, b) = (perimeter[i] as u32, perimeter[j] as u32);
            let (ab, bb) = (9 + i as u32, 9 + j as u32);
            closed.extend([b, a, ab, b, ab, bb, 17, bb, ab]);
        }
        assert_eq!(check_boundary_ranges(positions.clone(), closed.clone(), top.len(), false), (true, false));
        assert_eq!(check_boundary_ranges(positions.clone(), top.clone(), top.len(), false), (false, true));

        // Give the skirt a separate chart, then open its seam at the horizon.
        positions.extend_from_within(..9);
        for index in &mut closed[top.len()..] {
            if *index < 9 {
                *index += 18;
            }
        }
        assert_eq!(check_boundary_ranges(positions.clone(), closed.clone(), top.len(), false), (true, true));
        let horizon_z = &mut positions[18 + 7][2];
        *horizon_z = horizon_z.next_up();
        assert_eq!(check_boundary_ranges(positions, closed, top.len(), false), (false, true));
    }

    #[test]
    fn camera_exterior_requires_resting_solids_and_missing_origin_balls() {
        let solid=|rest_bounds|PathSolid {lo:Vec3::splat(-1.),hi:Vec3::splat(1.),row:0,
            contact_bounds:(Vec3::splat(f32::NEG_INFINITY),Vec3::splat(f32::INFINITY)),shadow_bounds:None,rest_bounds};
        let unit=Some((Vec3::splat(-1.),Vec3::splat(1.)));
        let far=Some((Vec3::new(9.,-1.,-1.),Vec3::new(11.,1.,1.)));
        let ball=|x:f32,radius:f32|(Vec3::new(x,0.,0.),radius);
        // Without a solid no camera can be inside one: a tracked, programmed or
        // otherwise unknown camera holds the proof as a known one does.
        assert!(camera_exterior(&[],None));
        assert!(camera_exterior(&[],Some(&[ball(0.,1.)])));
        // With a solid, unknown origins prove nothing.
        assert!(!camera_exterior(&[solid(unit)],None));
        assert!(!camera_exterior(&[solid(far)],None));
        assert!(camera_exterior(&[solid(unit),solid(far)],Some(&[ball(4.,2.5)])));
        // Inside, touching, and a ball reaching the box all keep the query.
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(0.,0.)])));
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(3.,2.)])));
        assert!(!camera_exterior(&[solid(unit),solid(far)],Some(&[ball(4.,5.5)])));
        // Every camera and every solid must pass.
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(4.,1.),ball(1.5,1.)])));
        assert!(!camera_exterior(&[solid(unit),solid(None)],Some(&[ball(4.,1.)])));
    }
    #[test]
    fn dielectric_storage_bounds_disjoint_nested_and_touching_solids() {
        let b=|lo:f32,hi:f32|(Vec3::new(lo,-1.,-1.),Vec3::new(hi,1.,1.));
        assert_eq!(overlap_capacity(&[]),0);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(2.,3.),b(4.,5.)]),1);
        assert_eq!(overlap_capacity(&[b(0.,5.),b(1.,4.),b(2.,3.)]),3);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(1.,2.)]),2);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(2.,3.),(Vec3::splat(f32::NEG_INFINITY),Vec3::splat(f32::INFINITY))]),2);
        // Choose a separating axis rather than summing mutually disjoint solids.
        let y=|lo:f32,hi:f32|(Vec3::new(-1.,lo,-1.),Vec3::new(1.,hi,1.));
        assert_eq!(overlap_capacity(&[y(0.,1.),y(2.,3.)]),1);
        // Empty boxes (degenerate transforms) bound nothing and never underflow.
        let empty=(Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY));
        assert_eq!(overlap_capacity(&[empty]),0);
        assert_eq!(overlap_capacity(&[empty,empty,b(0.,1.)]),1);
        assert_eq!(overlap_capacity(&[b(0.,5.),empty,b(1.,4.),empty]),2);
        // Every axis has two boxes overlapping, but no two boxes meet.
        let xy=|x:f32,y:f32|(Vec3::new(x,y,0.),Vec3::new(x+1.,y+1.,1.));
        assert_eq!(overlap_capacity(&[xy(0.,0.),xy(0.,2.),xy(2.,0.)]),1);
        assert_eq!(overlap_capacity(&[xy(0.,0.),xy(0.5,0.5),xy(2.,0.)]),2);
    }

}
