//! Shared conservative mesh-source support in the existing ray table.
use crate::*;

pub(crate) fn has_sampleable_surface(draw: &install::Draw) -> bool {
    draw.implicit.is_none() && (draw.count > 0 || draw.procedural_points.as_ref()
        .is_some_and(|points| points.primitive.analytic() && draw.vertex_count > 0))
}

// The proposal domain consists of actual AS instances, not merely installed
// draws. Both the allocation gate and table builder use the same support fact.
pub(crate) fn supports(draw: &install::Draw, material: &Material, physical: bool) -> bool {
    // Implicit sources use a separate direction proposal over their bounds;
    // bounds are not triangle-area sources.
    // Invisible emission must not reserve source connections: even a rejected
    // connection changes the reflection strategy and its finite-sample result.
    has_sampleable_surface(draw) && !material.zero_opacity
        && material.source_emission && (!physical || !material.transparent)
}
pub(crate) fn has_sources(draws: &[install::Draw], instances: &[(usize,u32)], materials: &[Material], physical: bool) -> bool {
    instances.iter().any(|&(draw,_)| supports(&draws[draw],&materials[draws[draw].material],physical))
}

// Immutable membership, not a second copy of geometry or material values. The
// frame-private emitter_weights tree supplies current world-area probabilities;
// the same current corners supply the shader solid-angle Jacobian.
// Header: source count, total triangles, instance count; then instance -> source (or MAX), then
// sources [instance, object, cumulative triangles]. Binary search is O(log N).
pub(crate) fn emitter_topology_counts(
    draws: &[install::Draw], instances: &[(usize,u32)], materials: &[Material], physical: bool,
    triangles: impl Fn(usize,usize)->u32,
) -> Result<Vec<u32>> {
    let mut words = vec![0, 0, instances.len() as u32];
    words.resize(3 + instances.len(), u32::MAX);
    for (instance, &(draw, object)) in instances.iter().enumerate() {
        let count=triangles(instance,draw);
        let draw = &draws[draw];
        if !supports(draw,&materials[draw.material],physical) {continue;}
        words[1] = words[1].checked_add(count).context("too many emitter triangles")?;
        words[3 + instance] = words[0];
        words[0] += 1;
        words.extend([instance as u32, object, words[1]]);
    }
    Ok(words)
}


/// A repeated triangle mesh has one object-space guide. Its placements keep
/// independent world-space leaves, including visibility and material power.
#[derive(Clone)]
pub(crate) struct Subtree {
    pub instance: u32,
    pub object: u32,
    pub leaves: u32,
    pub count: u32,
    pub offset: u32,
}

/// Shader directory entry for a point row whose triangles are sampled uniformly.
const POINT_ROW: u32 = u32::MAX;
const POINT_SPHERE: u32 = u32::MAX - 1;
const POINT_DISC: u32 = u32::MAX - 2;
// Two nodes per padded leaf. Mass, center XYZ, area, flux, half extent
// XYZ. See emitter_weights.slang.
pub(crate) const PLANES: usize = 9;
const WORDS_PER_LEAF: u64 = 2 * PLANES as u64;

pub(crate) struct AreaLayout {
    pub leaves: u32,
    pub bytes: u64,
    pub subtrees: Vec<Subtree>,
    pub has_directory: bool,
}

impl AreaLayout {
    pub(crate) fn new(limits: &wgpu::Limits, count: u32, mut subtrees: Vec<Subtree>) -> Result<Self> {
        let leaves = u64::from(count).next_power_of_two();
        let guide_leaves: u64 = subtrees.iter().map(|tree| u64::from(tree.count).next_power_of_two()).sum();
        let bytes = (leaves + guide_leaves) * WORDS_PER_LEAF * 4;
        let shader_limit = u64::from(u32::MAX) * 4;
        // The final packed size includes the top tree and each distinct guide once.
        ensure!(bytes <= shader_limit && bytes <= limits.max_buffer_size && bytes <= limits.max_storage_buffer_binding_size,
            crate::gpu_memory::device_limit("mesh-source area tree", format_args!("{bytes} bytes"),
                format_args!("storage binding={} bytes, buffer={} bytes, shader addressing={shader_limit} bytes",
                    limits.max_storage_buffer_binding_size, limits.max_buffer_size),
                "reduce emissive geometry or instance count"));
        let mut offset = WORDS_PER_LEAF * leaves;
        for tree in &mut subtrees {
            tree.leaves = tree.count.next_power_of_two();
            tree.offset = offset as u32;
            offset += WORDS_PER_LEAF * u64::from(tree.leaves);
        }
        Ok(Self { leaves: leaves as u32, bytes, subtrees, has_directory: false })
    }
}

pub(crate) fn share_subtrees(words: &mut Vec<u32>, draws: &[install::Draw],
    instances: &[(usize,u32)], point_rows: &[Option<u32>], limits: &wgpu::Limits) -> Result<AreaLayout> {
    use std::collections::HashMap;
    let start = 3 + instances.len();
    let mut keys = HashMap::new();
    let mut geometry = vec![None; draws.len()];
    for (id, draw) in draws.iter().enumerate() {
        // Point rows address distinct poses within the same draw.
        if draw.procedural_points.is_some() || draw.layout.points || draw.point_placement.is_some() || draw.curves.is_some() {continue;}
        let leader = draw.evaluation_leader().or_else(|| draw.evaluated().then_some(id));
        let key = (&draw.vertices, draw.vertex_offset, &draw.indices, draw.index_offset,
            draw.count, draw.layout, leader);
        geometry[id] = Some(*keys.entry(key).or_insert(id));
    }
    let mut uses = vec![0usize; draws.len()];
    for source in words[start..].chunks_exact(3) {
        if let Some(key) = geometry[instances[source[0] as usize].0] { uses[key] += 1; }
    }
    let mut shared = vec![None; draws.len()];
    let mut trees = Vec::new();
    let mut records = Vec::new();
    let mut previous = 0;
    let mut top = 0u32;
    for source in words[start..].chunks_exact(3) {
        let count = source[2] - previous;
        previous = source[2];
        let slot = source[0] as usize;
        let draw = instances[slot].0;
        // A compact point row is one source. Camera-driven tessellation only
        // supplies the conditional hit triangles, which need no retained guide.
        let point = match draws[draw].point_placement {
            Some(vork_scene::v2::PointShape::Sphere) => Some(POINT_SPHERE),
            Some(vork_scene::v2::PointShape::Disc) => Some(POINT_DISC),
            None => (point_rows[slot].is_some() && draws[draw].layout.points).then_some(POINT_ROW),
        };
        let key = geometry[draw].filter(|&k| uses[k] > 1 && count > 1);
        let index = key.map(|k| *shared[k].get_or_insert_with(|| {
            trees.push(Subtree { instance: source[0], object: source[1], count, leaves: 0, offset: 0 });
            trees.len()-1
        }));
        top += if index.is_some() || point.is_some() { 1 } else { count };
        records.push((top, index, point));
    }
    let mut layout = AreaLayout::new(limits, top, trees)?;
    layout.has_directory = records.iter().any(|&(_, index, point)| index.is_some() || point.is_some());
    if layout.has_directory {
        words[2] |= 1 << 31;
        words.push(top);
        for (end, index, point) in records {
            let guide = point.unwrap_or_else(|| index.map_or(0, |i| layout.subtrees[i].offset));
            words.extend([end, guide]);
        }
    }
    Ok(layout)
}

// Same immutable membership policy as physical triangle emitters, but without
// pretending the implicit draw's installation box is an emitting surface.
pub(crate) fn field_source(material:&Material)->bool {
    material.source_emission && !material.transparent && !material.zero_opacity
}
pub(crate) fn implicit_sources(draws:&[install::Draw],instances:&[(usize,u32)],materials:&[Material])->Vec<u32> {
    instances.iter().filter(|&&(draw,_)|draws[draw].implicit.is_some()).enumerate()
        .filter_map(|(field,&(draw,_))| {
            let material=&materials[draws[draw].material];
            field_source(material).then_some(field as u32)
        }).collect()
}

#[cfg(test)]
#[test]
fn area_layout_admits_the_complete_packed_tree() -> Result<()> {
    let leaf_bytes = WORDS_PER_LEAF * 4;
    let mut limits = wgpu::Limits {
        max_storage_buffer_binding_size: 16 * leaf_bytes,
        max_buffer_size: 4096,
        ..Default::default()
    };
    assert_eq!(AreaLayout::new(&limits, 1, Vec::new())?.bytes, leaf_bytes);
    assert_eq!(AreaLayout::new(&limits, 10, Vec::new())?.bytes, 16 * leaf_bytes);

    let guide = Subtree { instance: 0, object: 0, count: 7, offset: 0, leaves: 0 };
    for count in [17, u32::MAX] {
        let error = AreaLayout::new(&limits, count, Vec::new()).err().unwrap();
        assert!(error.is::<crate::gpu_memory::DeviceLimit>());
    }
    let error = AreaLayout::new(&limits, 10, vec![guide.clone()]).err().unwrap();
    assert!(error.is::<crate::gpu_memory::DeviceLimit>());
    limits.max_storage_buffer_binding_size = 24 * leaf_bytes;
    let layout = AreaLayout::new(&limits, 10, vec![guide])?;
    assert_eq!(layout.bytes, 24 * leaf_bytes);
    assert_eq!((layout.subtrees[0].offset, layout.subtrees[0].leaves), (16 * WORDS_PER_LEAF as u32, 8));
    Ok(())
}

// Keep primitive identities in the acceleration structure. Only the proposal
// uses this permutation. A pose change refits the masses and centroids.
fn spatial_order(points: &mut [(u32, [f32; 3])]) {
    if points.len() < 2 { return; }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (_, p) in points.iter() {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (hi[a]-lo[a]).total_cmp(&(hi[b]-lo[b]))).unwrap();
    // The complete tree has padding only on the far right.
    let middle = points.len().next_power_of_two()/2;
    points.select_nth_unstable_by(middle, |a,b|
        a.1[axis].total_cmp(&b.1[axis]).then(a.0.cmp(&b.0)));
    let (left, right) = points.split_at_mut(middle);
    spatial_order(left);
    spatial_order(right);
}

pub(crate) type Orders = std::collections::HashMap<usize, std::sync::Arc<Vec<u32>>>;

// Draw ordinals change when placement groups are formed. Match exactly the
// geometry slice that survives grouping, including primitive group splits.
type SliceKey = (wgpu::Buffer, u64, wgpu::Buffer, u64, u32, u32);
fn slice_key(draw: &install::Draw) -> SliceKey {
    (draw.vertices.clone(), draw.vertex_offset, draw.indices.clone(), draw.index_offset,
        draw.primitive_start, draw.count)
}
#[derive(Default)]
pub(crate) struct GeometryOrders(std::collections::HashMap<SliceKey, std::sync::Arc<Vec<u32>>>);
impl GeometryOrders {
    pub(crate) fn grouped(self, draws: &[install::Draw]) -> Orders {
        if self.0.is_empty() { return Orders::new(); }
        draws.iter().enumerate().filter_map(|(id, draw)|
            self.0.get(&slice_key(draw)).map(|order| (id, order.clone()))).collect()
    }
}

/// Identity order is already represented by the primitive IDs. It needs
/// neither a forward/inverse map nor space in the ray table on an edit.
pub(crate) fn triangle_order(g: &crate::geometry::Geometry, indices: &[u32]) -> Option<Vec<u32>> {
    if indices.len() <= 3 { return None; }
    let mut points: Vec<_> = indices.chunks_exact(3).enumerate().map(|(id, corners)| {
        let p = std::array::from_fn(|axis| corners.iter()
            .map(|&i| g.vertices[i as usize].POSITION[axis]/3.).sum());
        (id as u32, p)
    }).collect();
    spatial_order(&mut points);
    if points.iter().enumerate().all(|(rank, p)| rank as u32 == p.0) { return None; }
    Some(points.into_iter().map(|p| p.0).collect())
}

#[test]
fn equal_length_index_edits_can_require_a_new_spatial_map() {
    let mesh = crate::geometry::Geometry::channels(
        vec![[0.,0.,0.], [0.,1.,0.], [1.,0.,0.], [2.,1.,0.]],
        vec![[0.,0.,1.]; 4], vec![[[0.;2];2]; 4], vec![0,1,2, 2,1,3], 0);
    assert_eq!(triangle_order(&mesh, &mesh.indices), None);
    assert_eq!(triangle_order(&mesh, &[2,1,3, 0,1,2]), Some(vec![1,0]));
}

pub(crate) const ORDER_DIRECTORY: u32 = 1 << 30;

pub(crate) fn orders(draws: &[install::Draw], materials: &[Material]) -> GeometryOrders {
    let mut shared = std::collections::HashMap::new();
    let mut orders = std::collections::HashMap::new();
    for draw in draws {
        if draw.count <= 3 || !supports(draw, &materials[draw.material], false) { continue; }
        let Some(g) = &draw.exit_geometry else { continue };
        if !g.point_centers.is_empty() || draw.curves.is_some() || draw.computed { continue; }
        let key = (std::sync::Arc::as_ptr(g), draw.primitive_start, draw.count);
        let order = shared.entry(key).or_insert_with(|| {
            let start = draw.primitive_start as usize * 3;
            triangle_order(g, &g.indices[start..start+draw.count as usize]).map(std::sync::Arc::new)
        });
        if let Some(order) = order {
            orders.insert(slice_key(draw), order.clone());
        }
    }
    GeometryOrders(orders)
}

/// Permutations stay on the device. Keep only their content identity and
/// word offset relative to the emitter table for subsequent topology edits.
pub(crate) type InstalledOrders = std::collections::HashMap<usize, (blake3::Hash, u32)>;

pub(crate) fn append_orders(words: &mut Vec<u32>, instances: &[(usize,u32)], orders: &Orders) -> Result<InstalledOrders> {
    let mut installed = InstalledOrders::new();
    if orders.is_empty() { return Ok(installed); }
    let directory = order_directory(words, instances.len())?;
    let mut offsets = std::collections::HashMap::new();
    for source in 0..words[0] as usize {
        let record = 3 + instances.len() + 3*source;
        let draw = instances[words[record] as usize].0;
        let Some(order) = orders.get(&draw) else { continue };
        let first = if source == 0 { 0 } else { words[record-1] };
        ensure!(words[record+2]-first == order.len() as u32, "emitter primitive count changed during install");
        let offset = u32::try_from(words.len())?;
        let entry = *offsets.entry(std::sync::Arc::as_ptr(order)).or_insert_with(|| {
            append_permutation(words, order);
            (blake3::hash(bytemuck::cast_slice(order.as_slice())), offset)
        });
        installed.insert(draw, entry);
        words[directory+source] = entry.1;
    }
    Ok(installed)
}

fn order_directory(words: &mut Vec<u32>, instances: usize) -> Result<usize> {
    ensure!(instances < 1 << 30, "too many ray instances for emitter directory");
    let directory = words.len();
    words[2] |= ORDER_DIRECTORY;
    words.resize(directory + words[0] as usize, 0);
    Ok(directory)
}

fn append_permutation(words: &mut Vec<u32>, order: &[u32]) {
    words.extend_from_slice(order);
    let inverse = words.len();
    words.resize(inverse + order.len(), 0);
    for (leaf, &primitive) in order.iter().enumerate() {
        words[inverse + primitive as usize] = leaf as u32;
    }
}

/// Write the changed order once. Pack the other resident ranges immediately
/// after it, preserving sharing even when one draw leaves a shared range.
pub(crate) fn edit_orders(
    words: &mut Vec<u32>, instances: &[(usize,u32)], previous: &InstalledOrders,
    draw: usize, replacement: Option<(blake3::Hash, Vec<u32>)>,
) -> Result<(InstalledOrders, Vec<(u32, u32, u32)>)> {
    let mut installed = InstalledOrders::new();
    let mut copies = Vec::new();
    if replacement.is_none() && previous.keys().all(|&id| id == draw) {
        return Ok((installed, copies));
    }
    let directory = order_directory(words, instances.len())?;
    if let Some((hash, order)) = replacement {
        installed.insert(draw, (hash, u32::try_from(words.len())?));
        append_permutation(words, &order);
    }
    let mut end = u32::try_from(words.len())?;
    let mut moved = std::collections::HashMap::new();
    for source in 0..words[0] as usize {
        let record = 3 + instances.len() + 3*source;
        let id = instances[words[record] as usize].0;
        if id != draw && let Some(&(hash, old)) = previous.get(&id) {
            let start = if source == 0 { 0 } else { words[record-1] };
            let count = words[record+2] - start;
            let offset = *moved.entry(old).or_insert(end);
            if offset == end {
                let size = count.checked_mul(2).context("emitter order too large")?;
                copies.push((old, offset, size));
                end = end.checked_add(size).context("emitter table too large")?;
            }
            installed.insert(id, (hash, offset));
        }
        if let Some(&(_, offset)) = installed.get(&id) { words[directory+source] = offset; }
    }
    Ok((installed, copies))
}

#[test]
fn edited_orders_split_shared_ranges_and_drop_the_last_directory() -> Result<()> {
    let instances = [(0,0), (1,1), (2,2)];
    let prefix = vec![3,9,3, 0,1,2, 0,0,3, 1,1,6, 2,2,9];
    let order = std::sync::Arc::new(vec![2,0,1]);
    let shared = Orders::from([(0,order.clone()), (1,order.clone()), (2,order)]);
    let mut old = prefix.clone();
    let mut installed = append_orders(&mut old, &instances, &shared)?;
    for (draw, next) in [(1, Some(vec![1,2,0])), (0, None), (1, None), (2, None)] {
        let mut words = prefix.clone();
        let order = next.map(|ids| (blake3::hash(bytemuck::cast_slice(&ids)), ids));
        let (updated, copies) = edit_orders(&mut words, &instances, &installed, draw, order)?;
        for (from, to, count) in copies {
            assert_eq!(to as usize, words.len());
            words.extend_from_slice(&old[from as usize..(from+count) as usize]);
        }
        for (&id, &(_, offset)) in &updated {
            assert_eq!(words[prefix.len()+id], offset);
            let at = offset as usize;
            let expected = if id == 1 { [1,2,0] } else { [2,0,1] };
            assert_eq!(words[at..at+3], expected);
            for (leaf, primitive) in expected.into_iter().enumerate() {
                assert_eq!(words[at+3+primitive as usize], leaf as u32);
            }
        }
        if draw == 1 && updated.len() == 3 {
            assert_eq!(updated[&0], updated[&2]);
            assert_ne!(updated[&0], updated[&1]);
        }
        installed = updated;
        old = words;
    }
    assert_eq!(old, prefix);
    Ok(())
}

#[cfg(test)]
#[test]
fn spatial_leaves_replay_shared_and_unshared_primitive_ids() -> Result<()> {
    let mut points = [(0,[20.,0.,0.]), (1,[40.,0.,0.]), (2,[10.,0.,0.]),
        (3,[30.,0.,0.]), (4,[0.,0.,0.])];
    spatial_order(&mut points);
    let ids: Vec<_> = points.iter().map(|p| p.0).collect();
    assert_eq!(ids, [4,2,0,3,1]);
    let order = std::sync::Arc::new(ids);
    let orders = Orders::from([(7,order.clone()),(9,order)]);
    let instances = [(7,0),(8,1),(9,2)];
    let mut words = vec![3,11,3, 0,1,2, 0,0,5, 1,1,6, 2,2,11];
    let dir = words.len();
    append_orders(&mut words, &instances, &orders)?;
    assert_eq!(words[dir], words[dir+2]);
    assert_eq!(words[dir+1], 0);
    let start = words[dir] as usize;
    for leaf in 0..5 {
        let primitive = words[start+leaf] as usize;
        assert_eq!(words[start+5+primitive], leaf as u32);
    }
    Ok(())
}
