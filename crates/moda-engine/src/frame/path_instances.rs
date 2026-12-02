//! Immutable mesh, style and occurrence columns for one run of solid paths.
use super::*;
use crate::scratch::PageBuffer;
use moda_scene::path_instances::PathInstances;
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

/// Lossless world translation for ordered-translation.wgsl. Numeric 24-bit
/// digits survive float storage (including devices that canonicalize NaNs).
pub(super) fn translation_words(value: f64) -> [f32; 3] {
    if value == 0. { return [0.; 3]; }
    let single = value as f32;
    if f64::from(single) == value && single.abs() >= 2f32.powi(-100) {
        return [single, 0., 4096.];
    }
    let bits = value.abs().to_bits();
    let exp = (bits >> 52) as i32;
    let mut sig = bits & ((1 << 52) - 1);
    let exponent = if exp == 0 {
        let shift = sig.leading_zeros() - 11;
        sig <<= shift;
        -1022 - shift as i32
    } else {
        sig |= 1 << 52;
        exp - 1023
    };
    let code = (((exponent + 2048) as u32) << 5) | ((sig >> 48) as u32);
    [(sig & 0xffffff) as f32, ((sig >> 24) & 0xffffff) as f32, (code as f32).copysign(single)]
}

pub(super) fn translation_fields(parent: [f64; 2]) -> [[f32; 4]; 2] {
    let [x, y] = parent.map(translation_words);
    [[x[0], x[1], x[2], 1.], [y[0], y[1], y[2], 0.]]
}

#[derive(Default)]
pub(super) struct ResidentRuns {
    runs: HashMap<usize, (Weak<PathInstances>, Arc<Uploaded>)>,
    records: ColumnCache<[u32; 4]>,
    meshes: ColumnCache<[u32; 2]>,
    positions: ColumnCache<[f32; 2]>,
    colors: ColumnCache<[f32; 4]>,
}

#[derive(Default)]
struct ColumnCache<T>(HashMap<usize, (Weak<Vec<T>>, Arc<PageBuffer>)>);

impl<T: bytemuck::Pod> ColumnCache<T> {
    fn prune(&mut self) {
        self.0.retain(|_, (owner, _)| owner.strong_count() != 0);
    }

    fn upload(&mut self, engine: &Engine, values: &Arc<Vec<T>>) -> Arc<PageBuffer> {
        self.0
            .entry(Arc::as_ptr(values) as usize)
            .or_insert_with(|| {
                let buffer = engine.scratch.page_buffer(
                    &engine.gpu.device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("ordered path column"),
                        contents: bytemuck::cast_slice(values),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                    true,
                );
                (Arc::downgrade(values), Arc::new(buffer))
            })
            .1
            .clone()
    }
}

pub(super) struct Uploaded {
    pub spans: Vec<Span>,
}

pub(super) struct Span {
    pub group: wgpu::BindGroup,
    _buffers: [Arc<PageBuffer>; 4],
    pub first: u32,
    pub draws: Vec<(u32, std::ops::Range<u32>)>,
}

/// Instance ordinals for each pass the unpacked sequence would visit.
pub(super) fn depth_bands(z: u64, count: u32) -> impl Iterator<Item = std::ops::Range<u32>> {
    let mut first = 0;
    std::iter::from_fn(move || {
        if first == count { return None; }
        let slots_left = depth::MAX_RENDER_Z - (z + u64::from(first)) % depth::MAX_RENDER_Z;
        let end = count.min(first + slots_left as u32);
        let range = first..end;
        first = end;
        Some(range)
    })
}

/// Keep a large mesh from multiplying the work of thousands of adjacent small meshes.
/// Draw ranges stay contiguous. Each executes at most twice its useful vertex count.
fn draws(
    records: &[[u32; 4]],
    meshes: &[[u32; 2]],
    ordinal: u32,
) -> Vec<(u32, std::ops::Range<u32>)> {
    let mut ranges = Vec::new();
    let mut first = ordinal;
    let mut vertices = 0;
    let mut useful = 0u64;
    for (i, record) in records.iter().enumerate() {
        let i = ordinal + i as u32;
        let count = meshes[record[2] as usize][1];
        if u64::from(vertices.max(count)) * u64::from(i + 1 - first)
            > 2 * (useful + u64::from(count))
        {
            ranges.push((vertices, first..i));
            first = i;
            vertices = 0;
            useful = 0;
        }
        vertices = vertices.max(count);
        useful += u64::from(count);
    }
    ranges.push((vertices, first..ordinal + records.len() as u32));
    ranges
}

impl Engine {
    pub(super) fn upload_path_run(&self, run: &Arc<PathInstances>) -> Arc<Uploaded> {
        if self.retained {
            self.path_instances.lock().unwrap().upload(self, run)
        } else {
            ResidentRuns::default().upload(self, run)
        }
    }
}

impl ResidentRuns {
    pub fn clear(&mut self) -> bool {
        let held = !self.runs.is_empty() || !self.records.0.is_empty() || !self.meshes.0.is_empty()
            || !self.positions.0.is_empty() || !self.colors.0.is_empty();
        *self = Self::default();
        held
    }

    pub fn prune(&mut self) {
        self.runs.retain(|_, (owner, _)| owner.strong_count() != 0);
        self.records.prune();
        self.meshes.prune();
        self.positions.prune();
        self.colors.prune();
    }

    pub fn upload(&mut self, engine: &Engine, run: &Arc<PathInstances>) -> Arc<Uploaded> {
        let key = Arc::as_ptr(run) as usize;
        self.runs
            .entry(key)
            .or_insert_with(|| {
                let meshes = self.meshes.upload(engine, &run.meshes);
                let positions = self.positions.upload(engine, &run.positions);
                let colors = self.colors.upload(engine, &run.colors);
                let mut first = 0;
                let spans = run
                    .occurrences
                    .spans
                    .iter()
                    .map(|span| {
                        let buffers = [
                            self.records.upload(engine, &span.storage),
                            meshes.clone(),
                            positions.clone(),
                            colors.clone(),
                        ];
                        let mut entries = buffers
                            .iter()
                            .enumerate()
                            .map(|(i, buffer)| wgpu::BindGroupEntry {
                                binding: i as u32,
                                resource: buffer.buffer.as_entire_binding(),
                            })
                            .collect::<Vec<_>>();
                        entries[0].resource = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buffers[0].buffer,
                            offset: (16 * span.offset) as u64,
                            size: wgpu::BufferSize::new((16 * span.len) as u64),
                        });
                        let group =
                            engine
                                .gpu
                                .device
                                .create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("ordered paths"),
                                    layout: &engine.layouts.ordered(&engine.gpu.device).0,
                                    entries: &entries,
                                });
                        let draws = draws(span.records(), &run.meshes, first);
                        let result = Span {
                            group,
                            _buffers: buffers,
                            first,
                            draws,
                        };
                        first += span.len as u32;
                        result
                    })
                    .collect();
                (Arc::downgrade(run), Arc::new(Uploaded { spans }))
            })
            .1
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_mesh_preserves_order_and_bounds_vertex_work() {
        let meshes = [[0, 3], [3, 48000]];
        let mut records = vec![[0; 4]; 1024];
        records[640][2] = 1;
        let ranges = draws(&records, &meshes, 4096);
        assert_eq!(
            ranges
                .iter()
                .flat_map(|(_, range)| range.clone())
                .collect::<Vec<_>>(),
            (4096..5120).collect::<Vec<_>>()
        );
        assert!(
            ranges
                .iter()
                .map(|(v, range)| *v as usize * range.len())
                .sum::<usize>()
                <= 2 * (48000 + 1023 * 3)
        );
        assert!(ranges.len() <= 3);
    }
}
