//! GPU-time feedback for independent raster workgroups.
use std::{collections::HashMap, sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}, mpsc}};

use crate::{Renderer, timing};

pub(crate) const MIN_GROUPS: u32 = 16;
// One fifth of the 2 s watchdog window used to size the work, leaving room
// for content changes, timestamp error and work outside the covered dispatches.
pub(crate) const TARGET_MS: f64 = 400.;
pub(crate) const GI_COLD_MS: f64 = 0.030;
pub(crate) const REFLECTION_COLD_MS: f64 = 0.050;

/// The L4 captures put one-sample camera work at about 0.01 ms per
/// full-image workgroup and eight-sample composition at 0.20 ms per group.
/// Account for the extra coverage, closure and transport work per sample.
pub(crate) fn camera_cold_ms(samples: u32) -> f64 {
    0.010 + 0.028 * f64::from(samples.saturating_sub(1))
}

/// Water took two seconds for thirteen interface-tracing groups. Start
/// with one or two groups until this material supplies a device timestamp.
pub(crate) fn camera_evaluation_cold_ms(samples: u32, ray_refraction: bool) -> f64 {
    if ray_refraction { camera_cold_ms(samples).max(160.) } else { camera_cold_ms(samples) }
}
pub(crate) const QUERY_PAIRS: u32 = 256;

#[derive(Clone, Default)]
pub(crate) struct Budget(Arc<AtomicU64>);

impl Budget {
    pub(crate) fn measured(&self) -> bool {
        self.0.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn unit_ms(&self, cold_ms: f64) -> f64 {
        let measured = f64::from_bits(self.0.load(Ordering::Relaxed));
        if measured > 0. { measured } else { cold_ms }
    }

    pub(crate) fn groups(&self, cold_ms: f64) -> u32 {
        ((TARGET_MS / self.unit_ms(cold_ms)) as u32).max(1)
    }

    pub(crate) fn stripes(&self, workgroups: u32, limit: u32, cold_ms: f64) -> u32 {
        workgroups.div_ceil(self.groups(cold_ms).min(65535)).max(1).next_power_of_two().min(limit)
    }

    fn update(&self, ms_per_group: f64) {
        if ms_per_group > 0. {
            self.0.store(ms_per_group.to_bits(), Ordering::Relaxed);
        }
    }
}

type Costs = Vec<(Budget, f64)>;

/// Readbacks can finish before collection discovers that an exposure must be
/// retried. Keep their costs private to the attempt until collection accepts it.
#[derive(Default)]
pub(crate) struct Feedback(Mutex<Vec<mpsc::Receiver<Costs>>>);

impl Feedback {
    fn record(&mut self) -> mpsc::Sender<Costs> {
        let (send, receive) = mpsc::channel();
        self.0.get_mut().unwrap().push(receive);
        send
    }

    pub(crate) fn accept(self) {
        let mut worst = HashMap::new();
        for (budget, cost) in self.0.into_inner().unwrap().into_iter().filter_map(|read| read.recv().ok()).flatten() {
            let entry = worst.entry(Arc::as_ptr(&budget.0)).or_insert((budget, 0.0f64));
            entry.1 = entry.1.max(cost);
        }
        for (_, (budget, cost)) in worst {
            budget.update(cost);
        }
    }
}

// Leave native counter buffers available for frame, simulation and pass queries.
const METAL_DISPATCH_PAGES: usize = 8;

#[derive(Default)]
pub(crate) struct QueryPool {
    allocated: usize,
    idle: Vec<wgpu::QuerySet>,
}

struct QueryPage {
    set: wgpu::QuerySet,
    pool: Option<Arc<Mutex<QueryPool>>>,
}

#[cfg(test)]
thread_local! { pub(crate) static REFUSE_NEXT_QUERY_PAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

impl QueryPage {
    fn take(r: &Renderer, label: &str) -> Option<Self> {
        #[cfg(test)]
        if REFUSE_NEXT_QUERY_PAGE.replace(false) { return None; }
        let descriptor = wgpu::QuerySetDescriptor {
            label: Some(label), ty: wgpu::QueryType::Timestamp, count: 2 * QUERY_PAIRS,
        };
        if r.adapter_info.backend != wgpu::Backend::Metal {
            return Some(Self { set: r.device.create_query_set(&descriptor), pool: None });
        }
        let pool = &r.raster_query_pool;
        let mut state = pool.lock().unwrap();
        if let Some(set) = state.idle.pop() {
            return Some(Self { set, pool: Some(pool.clone()) });
        }
        if state.allocated == METAL_DISPATCH_PAGES { return None; }
        state.allocated += 1;
        drop(state);
        let scope = r.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let set = r.device.create_query_set(&descriptor);
        let page = Self { set, pool: Some(pool.clone()) };
        pollster::block_on(scope.pop()).is_none().then_some(page)
    }

    fn recycle(mut self) {
        if let Some(pool) = self.pool.take() {
            pool.lock().unwrap().idle.push(self.set.clone());
        }
    }
}

// A recording or map callback can be discarded. Retire its reservation and
// let wgpu release that set when its commands retire. Only recycle on success.
impl Drop for QueryPage {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.lock().unwrap().allocated -= 1;
        }
    }
}

struct Queries {
    page: QueryPage,
    groups: Vec<(Budget, DispatchGroups)>,
}

#[derive(Clone, Copy)]
pub(crate) enum DispatchGroups {
    Known(u32),
    Pilot { groups: u32, last: bool },
    CameraBin { word: usize, first: u32, length: u32 },
}

impl DispatchGroups {
    fn resolve(self, counts: &[u32]) -> u32 {
        match self {
            Self::Known(groups) | Self::Pilot { groups, .. } => groups,
            Self::CameraBin { word, first, length } => {
                crate::passes::decoupled::camera_bin_groups(counts, word).saturating_sub(first).min(length)
            }
        }
    }

    fn cost(groups: u32, ms: f64) -> Option<f64> {
        (groups != 0).then(|| ms.max(0.05) / f64::from(groups))
    }
}

/// Cold pilots partition a single material bin. If all its work fits, use
/// its total cost just as for an unsplit bin. Otherwise keep the worst stripe.
#[derive(Default)]
struct PilotCost {
    groups: u32,
    ms: f64,
    peak_rate: f64,
    incomplete: bool,
}

impl PilotCost {
    fn add(&mut self, groups: u32, ms: Option<f64>, last: bool) -> Option<f64> {
        if let Some(ms) = ms {
            self.groups += groups;
            self.ms += ms;
            self.peak_rate = self.peak_rate.max(ms / f64::from(groups));
        } else {
            self.incomplete = true;
        }
        if !last { return None; }
        let pilot = std::mem::take(self);
        if pilot.incomplete { return None; }
        if pilot.ms > TARGET_MS { Some(pilot.peak_rate) }
        else { DispatchGroups::cost(pilot.groups, pilot.ms) }
    }
}

pub(crate) struct Measurements {
    label: &'static str,
    sets: Vec<Queries>,
    full: bool,
    counts: Option<wgpu::Buffer>,
    count_bytes: u64,
}

impl Measurements {
    pub(crate) fn new(label: &'static str) -> Self {
        Self { label, sets: Vec::new(), full: false, counts: None, count_bytes: 0 }
    }

    /// Save the classified bin headers before another band can replace them.
    /// The host reads them with the timestamps after submission.
    pub(crate) fn snapshot_counts(
        &mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer, bytes: u64, bands: u32,
    ) -> usize {
        let counts = self.counts.get_or_insert_with(|| crate::gpu_memory::buffer(device, &wgpu::BufferDescriptor {
            label: Some(self.label), size: bytes * u64::from(bands),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        let offset = self.count_bytes;
        encoder.copy_buffer_to_buffer(source, 0, counts, offset, bytes);
        self.count_bytes += bytes;
        (offset / 4) as usize
    }

    pub(crate) fn writes(&mut self, r: &Renderer, budget: &Budget, groups: u32) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.writes_with_groups(r, budget, DispatchGroups::Known(groups))
    }

    pub(crate) fn writes_with_groups(
        &mut self, r: &Renderer, budget: &Budget, groups: DispatchGroups,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        if self.full { return None; }
        if self.sets.last().is_none_or(|q| q.groups.len() == QUERY_PAIRS as usize) {
            let Some(page) = QueryPage::take(r, self.label) else {
                // Keep a contiguous prefix so a partially sampled pilot can
                // never be combined with the end of a later material's pilot.
                self.full = true;
                return None;
            };
            self.sets.push(Queries {
                page,
                groups: Vec::new(),
            });
        }
        let queries = self.sets.last_mut().unwrap();
        let index = 2 * queries.groups.len() as u32;
        queries.groups.push((budget.clone(), groups));
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &queries.page.set,
            beginning_of_pass_write_index: Some(index),
            end_of_pass_write_index: Some(index + 1),
        })
    }

    pub(crate) fn finish(
        self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments,
    ) {
        if self.sets.is_empty() { return; }
        let size = self.sets.iter().map(|q| q.groups.len() as u64 * 16).sum();
        let buffer = |size, usage| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some(self.label), size, usage, mapped_at_creation: false,
        });
        let stride = u64::from(QUERY_PAIRS) * 16;
        let resolve = buffer(stride * self.sets.len() as u64, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(size + self.count_bytes, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut offset = 0;
        let mut groups = Vec::new();
        let mut pages = Vec::new();
        for (i, queries) in self.sets.into_iter().enumerate() {
            let count = queries.groups.len() as u32;
            let from = i as u64 * stride;
            encoder.resolve_query_set(&queries.page.set, 0..2*count, &resolve, from);
            encoder.copy_buffer_to_buffer(&resolve, from, &read, offset, u64::from(count)*16);
            offset += u64::from(count)*16;
            groups.extend(queries.groups);
            if queries.page.pool.is_some() { pages.push(queries.page); }
        }
        if let Some(counts) = self.counts {
            encoder.copy_buffer_to_buffer(&counts, 0, &read, size, self.count_bytes);
        }
        let result = read.clone();
        let period = r.queue.get_timestamp_period();
        let trace = std::env::var_os("VORK_TRACE_RASTER_DISPATCHES").is_some();
        let send = segments.raster_feedback.get_or_insert_with(Feedback::default).record();
        encoder.map_buffer_on_submit(&read, wgpu::MapMode::Read, .., move |status| {
            if status.is_err() { return; }
            for page in pages { page.recycle(); }
            let bytes = result.get_mapped_range(..);
            let (timestamps, counts) = bytes.split_at(size as usize);
            // A mapped range is only as aligned as its allocation; copy rather than cast.
            let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(timestamps);
            let counts: Vec<u32> = bytemuck::pod_collect_to_vec(counts);
            let counts: &[u32] = &counts;
            let mut costs = Vec::new();
            let mut pilot = PilotCost::default();
            for (pair, (budget, dispatch)) in ticks.chunks_exact(2).zip(groups) {
                let ms = timing::elapsed_ms(pair[0], pair[1], period);
                let groups = dispatch.resolve(counts);
                if trace && let Some(ms) = ms {
                    eprintln!("raster dispatch: {} groups={groups} gpu_ms={ms:.6}", self.label);
                }
                let rate = match dispatch {
                    DispatchGroups::Pilot { last, .. } => pilot.add(groups, ms, last),
                    _ => ms.and_then(|ms| DispatchGroups::cost(groups, ms)),
                };
                if let Some(rate) = rate { costs.push((budget, rate)); }
            }
            drop(bytes);
            result.unmap();
            let _ = send.send(costs);
        });
    }
}

/// Read an already recorded range before choosing the next part of a cold
/// material bin. Its ordinary timestamp also feeds the accepted frame history.
pub(crate) struct Probe {
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
}

impl Probe {
    pub fn new(r: &Renderer) -> Self {
        let buffer = |size, usage| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("submission timing pilot"), size, usage, mapped_at_creation: false,
        });
        Self {
            resolve: buffer(256, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
        }
    }

    pub fn elapsed(&self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments, writes: &wgpu::ComputePassTimestampWrites<'_>,
    ) -> anyhow::Result<Option<f64>> {
        let first = writes.beginning_of_pass_write_index.unwrap();
        encoder.resolve_query_set(writes.query_set, first..first+2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, 16);
        let (submission, _) = segments.interop(r, encoder, "after submission timing pilot");
        let (send, recv) = mpsc::channel();
        self.read.map_async(wgpu::MapMode::Read, .., move |status| { let _ = send.send(status); });
        r.wait(submission)?;
        recv.recv()??;
        let bytes = self.read.get_mapped_range(..);
        let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes);
        let ms = timing::elapsed_ms(ticks[0], ticks[1], r.queue.get_timestamp_period());
        drop(bytes);
        self.read.unmap();
        Ok(ms.filter(|ms| *ms > 0.))
    }
}

// A view may first need a smaller dispatch after a preceding frame completes.
// Retain the scalar bindings that are shared by the original launch and the
// smaller versions so the latter can allocate only when recorded.
pub(crate) struct Bindings(Vec<(u32, Binding)>);

enum Binding {
    Buffer(wgpu::Buffer, u64, Option<std::num::NonZeroU64>),
    Texture(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    Tlas(wgpu::Tlas),
}

impl Bindings {
    pub(crate) fn new(entries: &[wgpu::BindGroupEntry<'_>]) -> Self {
        use wgpu::BindingResource as Res;
        Self(entries.iter().map(|entry| {
            let resource = match &entry.resource {
                Res::Buffer(b) => Binding::Buffer(b.buffer.clone(), b.offset, b.size),
                Res::TextureView(t) => Binding::Texture((*t).clone()),
                Res::Sampler(s) => Binding::Sampler((*s).clone()),
                Res::AccelerationStructure(t) => Binding::Tlas((*t).clone()),
                _ => unreachable!("raster work uses scalar resources"),
            };
            (entry.binding, resource)
        }).collect())
    }

    pub(crate) fn entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        use wgpu::BindingResource as Res;
        self.0.iter().map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match resource {
                Binding::Buffer(buffer, offset, size) => Res::Buffer(wgpu::BufferBinding { buffer, offset: *offset, size: *size }),
                Binding::Texture(t) => Res::TextureView(t),
                Binding::Sampler(s) => Res::Sampler(s),
                Binding::Tlas(t) => Res::AccelerationStructure(t),
            },
        }).collect()
    }
}

type Dispatches = Vec<crate::graph::Dispatch>;

/// Each subdivision preserves the original ordering between ray batches.
pub(crate) struct Work {
    levels: Vec<std::sync::OnceLock<Dispatches>>,
    build: Box<dyn Fn(u32) -> Dispatches + Send + Sync>,
    budget: Budget,
    groups: u32,
    cold_ms: f64,
    separate: bool,
}

impl Work {
    pub(crate) fn new(
        groups: u32, budget: Budget, cold_ms: f64, separate: bool,
        build: impl Fn(u32) -> Dispatches + Send + Sync + 'static,
    ) -> Self {
        let levels = (MIN_GROUPS.ilog2()..=groups.max(MIN_GROUPS).next_power_of_two().ilog2())
            .map(|_| std::sync::OnceLock::new()).collect();
        Self { levels, build: Box::new(build), budget, groups, cold_ms, separate }
    }

    pub(crate) fn encode(
        &self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments, label: &'static str, specialized: bool,
    ) {
        let budget = self.budget.groups(self.cold_ms).max(MIN_GROUPS);
        let split = self.groups > budget;
        let full = self.groups.max(MIN_GROUPS).next_power_of_two().ilog2();
        let exponent = if split { budget.ilog2() } else { full };
        let dispatches = self.levels[(full-exponent) as usize].get_or_init(|| (self.build)(1 << exponent));
        if self.separate && !split {
            crate::command_finish::submission_boundary(r, encoder, segments);
        }
        let mut measurements = Measurements::new(label);
        let unit_ms = self.budget.unit_ms(self.cold_ms);
        let pass_ms = dispatches.iter().map(|d| f64::from(d.workgroups()) * unit_ms).sum::<f64>();
        if !split && !self.separate && pass_ms <= TARGET_MS && inside_pass(&r.device) {
            segments.admit(r, encoder, pass_ms);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label), timestamp_writes: None,
            });
            for dispatch in dispatches {
                let writes = measurements.writes(r, &self.budget, dispatch.workgroups());
                if let Some(writes) = &writes { begin_dispatch(&mut pass, writes); }
                dispatch.encode_raster(&mut pass, specialized);
                if let Some(writes) = &writes { end_dispatch(&mut pass, writes); }
            }
        } else {
            for (index, dispatch) in dispatches.iter().enumerate() {
                if index != 0 && self.separate {
                    crate::command_finish::submission_boundary(r, encoder, segments);
                }
                segments.admit(r, encoder, unit_ms * f64::from(dispatch.workgroups()));
                let writes = measurements.writes(r, &self.budget, dispatch.workgroups());
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label), timestamp_writes: writes,
                });
                dispatch.encode_raster(&mut pass, specialized);
            }
        }
        measurements.finish(r, encoder, segments);
    }
}

pub(crate) fn inside_pass(device: &wgpu::Device) -> bool {
    device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
}

pub(crate) fn begin_dispatch(pass: &mut wgpu::ComputePass<'_>, writes: &wgpu::ComputePassTimestampWrites<'_>) {
    pass.write_timestamp(writes.query_set, writes.beginning_of_pass_write_index.unwrap());
}

pub(crate) fn end_dispatch(pass: &mut wgpu::ComputePass<'_>, writes: &wgpu::ComputePassTimestampWrites<'_>) {
    pass.write_timestamp(writes.query_set, writes.end_of_pass_write_index.unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_bin_pilots_measure_the_whole_workload() {
        let mut pilot = PilotCost::default();
        assert_eq!(pilot.add(2, Some(18.), false), None);
        assert_eq!(pilot.add(128, Some(6.), true), Some(24. / 130.));
        assert_eq!(pilot.add(2, Some(320.), false), None);
        assert_eq!(pilot.add(128, Some(120.), true), Some(160.));
        assert_eq!(pilot.add(2, None, false), None);
        assert_eq!(pilot.add(128, Some(6.), true), None);
    }

    #[test]
    fn only_work_above_the_gpu_time_budget_needs_stripes() {
        let budget = Budget::default();
        assert_eq!(budget.stripes(32_400, 4096, camera_cold_ms(1)), 1);
        assert_eq!(budget.stripes(5280, 4096, camera_cold_ms(8)), 4);
        budget.update(2.);
        assert_eq!(budget.groups(0.01), 200);
        budget.update(50.);
        assert_eq!(budget.groups(0.01), 8);
        budget.update(154.);
        assert_eq!(budget.stripes(13, 16, 0.01), 8);
    }

    #[test]
    fn sparse_camera_bin_teaches_the_cost_for_a_full_bin_next_frame() {
        let budget = Budget::default();
        let cold_ms = camera_cold_ms(1);
        let full = 10_000;
        assert_eq!(budget.stripes(full, 4096, cold_ms), 1);

        let counts = [full * 64, 99 * 64 + 1, 0];
        let sparse = DispatchGroups::CameraBin { word: 1, first: 0, length: full }.resolve(&counts);
        let cost = DispatchGroups::cost(sparse, 10.).unwrap();
        let mut rejected = Feedback::default();
        rejected.record().send(vec![(budget.clone(), cost / 100.)]).unwrap();
        drop(rejected);
        assert_eq!(budget.groups(cold_ms), 40_000);
        let mut feedback = Feedback::default();
        drop(feedback.record());
        feedback.record().send(vec![(budget.clone(), cost)]).unwrap();
        assert_eq!(budget.stripes(full, 4096, cold_ms), 1);
        feedback.accept();
        assert_eq!(budget.groups(cold_ms), 4_000);
        assert_eq!(budget.stripes(full, 4096, cold_ms), 4);
        let empty = DispatchGroups::CameraBin { word: 2, first: 0, length: full }.resolve(&counts);
        assert_eq!(DispatchGroups::cost(empty, 0.1), None);
        let last_range = DispatchGroups::CameraBin { word: 1, first: 88, length: 32 }.resolve(&counts);
        assert_eq!(last_range, 12);
    }
}
