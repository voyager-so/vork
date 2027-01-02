use super::*;
use crate::{buffers, geometry::VertexLayout, install::Draw};

pub(super) struct Edit(Vec<Part>);

struct Part {
    draw: usize,
    replacement: Draw,
    rays: crate::rt::TriangleEdit,
    columns: Vec<(String, vork_scene::v2::Buffer)>,
    renamed: Option<(String, String, String, String)>,
    bound_rows: std::collections::BTreeSet<usize>,
}

// Content-addressed columns change both the buffer table and its reference.
// Pair the two names by the attribute slot, never by comparing their values.
pub(super) fn replacement<'a>(before: &'a Scene, next: &'a Scene, paths: &[serde_json::Value])
    -> Option<(&'a str, &'a str, &'a str, &'a str)> {
    let path = paths.iter().find(|p| p.get(0).is_some_and(|v| v == "geometry"))?;
    let [_, mesh, field, attr] = path.as_array()?.as_slice() else { return None };
    if field != "attributes" { return None; }
    let (mesh, geometry) = next.geometry.get_key_value(mesh.as_str()?)?;
    let (attr, new) = geometry.attributes.get_key_value(attr.as_str()?)?;
    let old = before.geometry.get(mesh)?.attributes.get(attr)?;
    if next.buffers.contains_key(old) || before.buffers.contains_key(new)
        || !before.buffers.contains_key(old) || !next.buffers.contains_key(new) { return None; }
    Some((mesh, attr, old, new))
}

// A file-backed column can grow or shrink with its replacement file.
// Count alone must never exempt a retained file from version checks.
pub(super) fn file_columns<'a>(paths: &'a [serde_json::Value]) -> Option<Vec<&'a str>> {
    let mut files = Vec::new();
    let mut counts = Vec::new();
    for path in paths {
        let [table, name, field] = path.as_array()?.as_slice() else { return None };
        if table != "buffers" { return None; }
        match field.as_str()? {
            "file" => files.push(name.as_str()?),
            "count" => counts.push(name.as_str()?),
            _ => return None,
        }
    }
    counts.iter().all(|name| files.contains(name)).then_some(files)
}

impl Edit {
    pub(super) fn plan(world: &InstalledScene, before: &Scene, next: &Scene, paths: &[serde_json::Value],
        base: &Path, renderer: &Renderer, published: &PublishedFiles) -> Result<Option<Self>> {
        if world.software_geometry.is_some() {
            if std::env::var_os("VORK_TRACE_OPEN").is_some() {
                let _ = writeln!(std::io::stderr(), "topology edit requires reinstall: software raster passes retain the installed draw buffers");
            }
            return Ok(None);
        }
        if !world.render.settings.integrator.is_path() || world.compute.is_some() || world.decoupled.is_some()
            || world.probes.is_some()
            || next.has_composition_parts() || !world.image_order.is_empty() { return Ok(None); }
        let renamed = replacement(before, next, paths);
        let columns = if let Some((_, _, _, new)) = renamed {
            vec![new]
        } else if let Some(files) = file_columns(paths) {
            files
        } else {
            let Some(columns) = paths.iter().map(|p| {
                let [table, name, field] = p.as_array()?.as_slice() else { return None };
                (table == "buffers" && (field == "data" || field == "file")).then(|| name.as_str()).flatten()
            }).collect::<Option<Vec<_>>>() else { return Ok(None) };
            columns
        };
        if columns.is_empty() { return Ok(None); }
        if !exclusive_column_edit(before, next, &columns, renamed)? { return Ok(None); }
        let mut remaining: std::collections::BTreeSet<_> = columns.iter().copied().collect();
        let mut parts: Vec<Part> = Vec::new();
        let mut indices = std::collections::BTreeMap::new();
        for (name, source) in &next.geometry {
            let selected: Vec<_> = source.attributes.values().chain(source.indices.iter())
                .map(String::as_str).filter(|column| remaining.remove(column)).collect();
            if selected.is_empty() { continue; }
            if !matches!(source.topology, vork_scene::Topology::Triangles)
                || !source.material_ranges.is_empty() || !source.morphs.is_empty() || source.subdivision.is_some()
                || source.face_vertex_counts.is_some() { return Ok(None); }
            if world.fibre.is_some() && selected.iter().any(|c| !source.attributes.iter()
                .any(|(attr, column)| attr.starts_with("TEXCOORD_") && column == c)) { return Ok(None); }
            let prior = parts.last_mut().map(|part| &mut part.rays);
            let Some(part) = Part::plan(world, next, name, &selected, base, renderer, published, prior)? else { return Ok(None) };
            if indices.insert(part.draw, parts.len()).is_some() { return Ok(None); }
            parts.push(part);
        }
        if !remaining.is_empty() || parts.is_empty() { return Ok(None); }
        if let Some((m,a,o,n)) = renamed {
            parts[0].renamed = Some((m.into(),a.into(),o.into(),n.into()));
        }
        // Each triangle edit sizes the emitter table against the installed
        // draws. Non-emitting parts contribute no entries to its prefix sums.
        if parts.iter().filter(|part| part.rays.changes_emitters()).nth(1).is_some() { return Ok(None); }
        let draws = world.draws.iter().enumerate().map(|(i, draw)|
            indices.get(&i).map_or(draw, |&part| &parts[part].replacement));
        if !world.preserves_photon_draws(draws, |row| world.objects[row].model) { return Ok(None); }
        Ok(Some(Self(parts)))
    }

    pub(super) fn publish(mut self, world: &mut InstalledScene, _next: &Scene, uploads: &crate::upload::Uploads) {
        // Apply every hit-record patch to the final table, including parts
        // prepared before a source changed its permutation.
        for part in &mut self.0 {
            world.rays.as_mut().unwrap().publish_ray_table(&mut part.rays);
        }
        for part in self.0 { part.publish(world, uploads); }
        world.camera_obstructions = Default::default();
        world.transients.submit.lock().unwrap().invalidate_captures();
        world.geometry_vertex_bytes = world.draws.iter().flat_map(|d| [&d.vertices, &d.attributes])
            .collect::<std::collections::HashSet<_>>().into_iter().map(|b| b.size()).sum();
    }
}

impl Part {
    fn plan(world: &InstalledScene, next: &Scene, name: &String, columns: &[&str], base: &Path,
        renderer: &Renderer, published: &PublishedFiles, prior: Option<&mut crate::rt::TriangleEdit>) -> Result<Option<Self>> {
        let source = &next.geometry[name];
        let uses_mesh = |object: u32| matches!(&world.nodes[world.roots[object as usize].node].node.kind,
            NodeKind::Mesh { geometry, .. } if geometry == name);
        let mut draws = world.draws.iter().enumerate().filter(|(_, d)| d.instances.clone().any(uses_mesh));
        let Some((index, draw)) = draws.next() else { return Ok(None) };
        // Opaque grouping can coalesce instances into one draw. A sorted
        // transparent group can remap its object rows across draw slots.
        if world.draw_groups[index].len() > 1 || !draw.instances.clone().all(uses_mesh) { return Ok(None); }
        let material = &world.materials[draw.material];
        if draws.next().is_some() || draw.evaluated() || draw.exit_bvh.is_some() || draw.primitive_start != 0
            || material.solid_transmission || material.solid_absorption || material.subsurface || material.medium_boundary
            || (draw.ray_nonopaque && material.ray_coverage_uses_corners) { return Ok(None); }
        let Some(rays) = world.rays.as_ref() else { return Ok(None) };
        if source.attributes.values().chain(source.indices.iter()).any(|name| world.scene.generated_buffer_words.contains_key(name)
            || next.generated_buffer_words.contains_key(name)) { return Ok(None); }
        let mut data = buffers::SceneBuffers { parts: Default::default(), data: Default::default(), grids: Default::default() };
        let mut captured = Vec::new();
        for column in source.attributes.values().chain(source.indices.iter()) {
            // Unchanged file-backed columns must come from the published version.
            let buffer = if columns.contains(&column.as_str()) {
                let mut buffer = next.buffers[column].clone();
                if let Some(file) = &mut buffer.file {
                    let Some(saved) = published.saved(&base.join(&*file))? else { return Ok(None) };
                    *file = saved.to_str().context("revision resource path is not UTF-8")?.to_owned();
                }
                captured.push((column.clone(), buffer));
                &captured.last().unwrap().1
            } else { &world.scene.buffers[column] };
            data.data.insert(column.clone(), buffers::AttributeData::decode(buffer, base)?);
        }
        buffers::validate_geometry_buffers(next, name, source, &data.data)?;
        let names = crate::attributes::names(&world.scene)?;
        let mesh = buffers::geometry_v2(next, name, &data, &names, 0, None)?;
        let mesh = if mesh.indices.len() <= mesh.vertices.len() { mesh.indexed().unwrap_or(mesh) } else { mesh };
        if mesh.indices.is_empty() || mesh.indices.len()/3 > crate::rt::blas_triangle_budget(&renderer.device.limits()) as usize { return Ok(None); }
        let order = if world.path.is_some() && crate::emitters::supports(draw, material, false) {
            crate::emitters::triangle_order(&mesh, &mesh.indices)
        } else { None };
        let mut layout = VertexLayout::for_vertices(&mesh.vertices, false);
        layout.custom = names.len() as u8;
        layout.stored_custom = names.iter().rposition(|n| mesh.attributes.contains_key(n)).map_or(0, |i| (i+1) as u8);
        if layout != draw.layout { return Ok(None); }
        let mut replacement = draw.clone();
        replacement.generated_bounds = mesh.bounds;
        replacement.bounds = mesh.range_bounds(0..mesh.indices.len());
        replacement.center = (replacement.bounds.0 + replacement.bounds.1) * 0.5;
        let mut bound_rows = std::collections::BTreeSet::new();
        if replacement.bound_words() != draw.bound_words() {
            bound_rows.extend(draw.instances.clone().map(|id| world.objects[id as usize].metadata[2] as usize));
            if world.objects.iter().enumerate().any(|(id, object)| !draw.instances.contains(&(id as u32))
                && bound_rows.contains(&(object.metadata[2] as usize))) { return Ok(None); }
        }
        // Explicit normals and an already indexed mesh make the vertex streams
        // independent of connectivity. Flat normals or vertex welding do not.
        let indices_only = columns.len() == 1 && source.indices.as_deref() == Some(columns[0])
            && source.attributes.contains_key("NORMAL") && draw.count > draw.vertex_count
            && mesh.indices.len() > mesh.vertices.len()
            && data.data[&source.attributes["POSITION"]].count() == draw.vertex_count as usize;
        let limits = renderer.device.limits();
        use wgpu::BufferUsages as U;
        if !indices_only {
            let (vertices, attributes) = layout.pack(&mesh.vertices, &names, &mesh.attributes);
            for length in [vertices.len(), attributes.len()] {
                crate::gpu_memory::storage_binding(&limits, "edited vertex stream", length as u64, "reduce the mesh vertex count")?;
            }
            replacement.vertices = crate::init(&renderer.device, "edited vertices", &vertices, U::VERTEX | U::STORAGE | U::BLAS_INPUT);
            replacement.attributes = crate::init(&renderer.device, "edited attributes", &attributes, U::VERTEX | U::STORAGE);
            replacement.vertex_offset = 0;
        }
        let indices = bytemuck::cast_slice(&mesh.indices);
        crate::gpu_memory::storage_binding(&limits, "edited indices", indices.len() as u64, "reduce the mesh triangle count")?;
        replacement.indices = crate::init(&renderer.device, "edited indices", indices, U::INDEX | U::STORAGE | U::BLAS_INPUT);
        replacement.index_offset = 0;
        replacement.triangle_source = None;
        replacement.geometry_page = None;
        replacement.count = mesh.indices.len().try_into()?;
        replacement.vertex_count = mesh.vertices.len().try_into()?;
        replacement.exit_geometry = None;
        let keep_ray_history = world.ray_history.is_some()
            || world.reusable_slot.as_ref().is_some_and(|slot| slot.rays.is_some());
        let Some(rays) = rays.prepare_triangles(renderer, &world.draws, &world.materials, index, &replacement, order, keep_ray_history, prior)? else { return Ok(None) };
        Ok(Some(Self { draw: index, replacement, rays, bound_rows, columns: captured,
            renamed: None }))
    }

    fn publish(self, world: &mut InstalledScene, uploads: &crate::upload::Uploads) {
        world.rays.as_mut().unwrap().publish_triangles(self.rays, world.ray_history.as_mut().map(|h| &mut h.rays), uploads);
        for row in self.bound_rows {
            world.material_table.write_words(uploads, row, &self.replacement.bound_words());
        }
        world.draws[self.draw] = self.replacement;
        if let Some((mesh, attr, old, new)) = self.renamed {
            world.scene.buffers.remove(&old);
            world.scene.geometry.get_mut(&mesh).unwrap().attributes.insert(attr, new);
        }
        for (name, buffer) in self.columns { world.scene.buffers.insert(name, buffer); }
    }
}

// Compare normalized revisions as expansion can change more than the authored paths.
// Keep numeric buffer payloads borrowed, including unrelated inline geometry.
fn exclusive_column_edit(before: &Scene, next: &Scene, columns: &[&str], renamed: Option<(&str, &str, &str, &str)>) -> Result<bool> {
    use vork_scene::v2::{Buffer, SceneFields};
    if before.buffers.len() != next.buffers.len() { return Ok(false); }
    for (name, buffer) in &before.buffers {
        let replacement = renamed.filter(|(_,_,old,_)| *old == name);
        let Some(other) = next.buffers.get(replacement.map_or(name.as_str(), |(_,_,_,new)| new)) else { return Ok(false) };
        let Buffer { element_type, data, file, grid, dims, offset, count } = buffer;
        if element_type != &other.element_type || grid != &other.grid
            || dims != &other.dims || offset != &other.offset || (count != &other.count && !(columns.contains(&name.as_str()) && file != &other.file))
            || (replacement.is_none() && !columns.contains(&name.as_str()) && (data != &other.data || file != &other.file)) { return Ok(false); }
    }

    fn references(value: &serde_json::Value, names: &[&str]) -> bool {
        match value {
            serde_json::Value::String(s) => names.contains(&s.as_str()),
            serde_json::Value::Object(map) => map.values().any(|v| references(v, names)),
            serde_json::Value::Array(list) => list.iter().any(|v| references(v, names)),
            _ => false,
        }
    }
    fn descriptors(scene: &Scene) -> serde_json::Result<serde_json::Value> {
        let SceneFields { buffers: _, composite_reads: _, solver_ownership: _, generated_buffer_words: _, deferred_geometry: _, gaussian_proxy_geometry: _,
            origins: _, expansion_files: _, library_files: _, delivery: _, geometry: _, schema, version,
            composition, render, nodes, animation, images, programs, geometry_stages, simulation,
            materials, propagation } = &**scene;
        serde_json::to_value((schema, version, composition, render, nodes, animation, images, programs,
            geometry_stages, simulation, materials, propagation))
    }
    let mut names = columns.to_vec();
    if let Some((_,_,old,_)) = renamed { names.push(old); }
    let descriptors_next = descriptors(next)?;
    if descriptors(before)? != descriptors_next || references(&descriptors_next, &names)
        || before.geometry.len() != next.geometry.len() { return Ok(false); }
    let mut owned = std::collections::BTreeSet::new();
    for (name, geometry) in &next.geometry {
        let Some(previous) = before.geometry.get(name) else { return Ok(false) };
        let mut value = serde_json::to_value(geometry)?;
        if let Some((mesh, attr, old, _)) = renamed && mesh == name {
            value["attributes"][attr] = old.into();
        }
        let mut other = names.clone();
        for column in geometry.attributes.values().chain(geometry.indices.iter()) {
            if columns.contains(&column.as_str()) {
                if !owned.insert(column) { return Ok(false); }
                other.retain(|&n| n != column);
                if let Some((_, _, old, new)) = renamed && new == column {
                    other.retain(|&n| n != old);
                }
            }
        }
        if serde_json::to_value(previous)? != value || references(&value, &other) {
            return Ok(false);
        }
    }
    Ok(true)
}
