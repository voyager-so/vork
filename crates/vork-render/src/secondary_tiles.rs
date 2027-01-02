//! Storage for the hits that reflections and indirect light shade per tile.
//!
//! Both passes trace a tile, sort its hits by material and shade them. Each
//! tile has a fixed cost per material program, so a large tile is much cheaper
//! per pixel. Tiles above the smallest size are optional: they take a small
//! share of the memory that is free when a view is prepared. A required
//! allocation that would otherwise fail takes that memory back, except while a
//! frame records passes that bind it. The scene then continues with the
//! smallest tiles, whose storage the frame graph owns. Tiles grow again once
//! twice as much memory is free as at the last choice.
use std::sync::{Arc, Mutex, MutexGuard};

/// Largest tile, as a multiple of the smallest.
const MAX_GROWTH: u32 = 8;
/// Shares of the device memory and of the currently free memory.
const DEVICE_SHARE: u64 = 16;
const FREE_SHARE: u64 = 4;
/// Longest wait for submitted frames that still use released storage.
const RELEASE_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Bytes per hit: ray request, transfer planes, pending state and sorted bins.
// Four common float4s, then optional field point, face and shading normal.
// During shading, keep two lists, the ray/reply, its metadata, two
// accumulators, visibility bits and private stream cursors after the seven hit planes.
fn request_bytes(descriptors: u32) -> u64 {
    if descriptors == 0 { 4 * 16 } else { (16 + u64::from(descriptors.div_ceil(2))) * 16 }
}
const PENDING_BYTES: u64 = 8 * 16;
const BIN_BYTES: u64 = 3 * 4;

#[derive(Clone)]
pub(crate) struct Storage {
    pub(crate) requests: wgpu::Buffer,
    pub(crate) bins: wgpu::Buffer,
    pub(crate) transfer: wgpu::Buffer,
    pub(crate) pending: wgpu::Buffer,
}
impl Storage {
    /// Contained: a refusal neither fails the device nor displaces a cache.
    fn new(device: &wgpu::Device, hits: u32, material_bins: u32, request_bytes: u64, transfer_bytes: u64) -> Option<Self> {
        let buffer = |label, size| crate::gpu_memory::retention_buffer(device, &wgpu::BufferDescriptor {
            label: Some(label), size, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let hits = u64::from(hits);
        Some(Self {
            requests: buffer("secondary tile requests", hits * request_bytes)?,
            bins: buffer("secondary tile bins", hits * BIN_BYTES + (3 + 3 * u64::from(material_bins)) * 4)?,
            transfer: buffer("secondary tile transfer", hits * transfer_bytes)?,
            pending: buffer("secondary tile pending", hits * PENDING_BYTES)?,
        })
    }
    fn destroy(&self) {
        for buffer in [&self.requests, &self.bins, &self.transfer, &self.pending] { buffer.destroy(); }
    }
}
// During traversal, plane zero holds a possible miss and each remaining
// plane holds two independent descriptor cursors. Material evaluation
// reuses the entire binding after the worker has published all hits.
fn transfer_bytes(descriptors: u32) -> u64 {
    u64::from(crate::programs::hit_transfer_planes().max(1 + descriptors.div_ceil(2))) * 16
}

/// One tile: how many hits it holds, and its storage unless the frame graph owns it.
#[derive(Clone)]
pub(crate) struct Tile {
    pub(crate) hits: u32,
    pub(crate) request_bytes: u64,
    pub(crate) transfer_bytes: u64,
    /// Size relative to the smallest tile.
    pub(crate) growth: u32,
    pub(crate) storage: Option<Storage>,
}

/// The slot binds tiles that memory pressure has released since; replace it.
#[derive(Debug)]
pub(crate) struct Released;
impl std::fmt::Display for Released {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("the frame's secondary tiles were released") }
}
impl std::error::Error for Released {}

#[derive(Default)]
struct State {
    tile: Option<Tile>,
    /// Counts releases. A frame slot recorded before one binds destroyed storage.
    generation: u64,
    /// Free memory when the tile was chosen or released.
    free: Option<u64>,
    /// The frame being recorded has submitted its last pass that binds the tile.
    spent: bool,
}
struct Shared {
    device: wgpu::Device,
    device_memory: u64,
    smallest: u32,
    request_bytes: u64,
    transfer_bytes: u64,
    state: Mutex<State>,
    recording: Mutex<()>,
}
pub(crate) struct SecondaryTiles {
    shared: Arc<Shared>,
    _registration: crate::residency::Registration,
}

/// The largest growth whose storage fits its share of memory and one binding.
fn growth(smallest: u32, bytes_per_hit: u64, binding_hits: u64, device_memory: u64, free: Option<u64>) -> u32 {
    // Without a reading of free memory there is no room to claim.
    let Some(free) = free else { return 1; };
    let room = (device_memory / DEVICE_SHARE).min(free / FREE_SHARE);
    let fits = |growth: u32| {
        let hits = u64::from(smallest) * u64::from(growth);
        hits <= binding_hits && hits * bytes_per_hit <= room
    };
    let mut growth = 1;
    while growth < MAX_GROWTH && fits(growth * 2) { growth *= 2; }
    growth
}

impl SecondaryTiles {
    pub(crate) fn new(device: &wgpu::Device, device_memory: u64, ledger: &Arc<crate::residency::Ledger>, descriptors: u32) -> Self {
        let mut smallest = crate::rt::smallest_secondary_tile(device);
        if descriptors != 0 {
            // One dispatch granule must fit even at the largest sample batch.
            // A smaller binding is diagnosed by secondary_wavefront_buffers.
            let minimum = crate::raster_budget::MIN_GROUPS
                * crate::native::REFLECTIONS_HITS_COMPUTE.threads.0
                * crate::constants::REFLECTION_BATCH_SAMPLES;
            let limits = device.limits();
            let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
            while smallest > minimum && u64::from(smallest) * transfer_bytes(descriptors).max(request_bytes(descriptors)) > binding {
                smallest = (smallest / 2).max(minimum);
            }
        }
        let shared = Arc::new(Shared {
            device: device.clone(),
            device_memory,
            request_bytes: request_bytes(descriptors),
            transfer_bytes: transfer_bytes(descriptors),
            smallest,
            state: Mutex::default(),
            recording: Mutex::default(),
        });
        let owner = Arc::downgrade(&shared);
        let registration = ledger.register(move || owner.upgrade().is_some_and(|shared| shared.release()));
        Self { shared, _registration: registration }
    }

    /// The scene's tile. Slots that bind an earlier, smaller one stay valid.
    pub(crate) fn tile(&self, material_bins: u32) -> Tile {
        let shared = &*self.shared;
        let mut state = shared.state.lock().unwrap();
        let free = crate::residency::optional_headroom(&shared.device);
        if let Some(tile) = &state.tile && !shared.can_grow(&state, free) { return tile.clone(); }
        let mut growth = shared.growth(free);
        let tile = loop {
            if growth == 1 { break shared.smallest_tile(); }
            let hits = shared.smallest * growth;
            if let Some(storage) = Storage::new(&shared.device, hits, material_bins, shared.request_bytes, shared.transfer_bytes) {
                break Tile { hits, request_bytes: shared.request_bytes, transfer_bytes: shared.transfer_bytes, growth, storage: Some(storage) };
            }
            growth /= 2;
        };
        state.free = free;
        state.tile = Some(tile.clone());
        tile
    }

    /// Whether a view prepared now would get a larger tile.
    pub(crate) fn can_grow(&self) -> bool {
        let state = self.shared.state.lock().unwrap();
        // The query is only worth its cost while the tile is not the largest.
        state.tile.as_ref().is_some_and(|tile| tile.growth < MAX_GROWTH)
            && self.shared.can_grow(&state, crate::residency::optional_headroom(&self.shared.device))
    }

    /// Storage available to the denoiser after the last secondary pass.
    pub(crate) fn reclaimable_bytes(&self) -> u64 {
        let state = self.shared.state.lock().unwrap();
        state.tile.as_ref().and_then(|t| t.storage.as_ref()).map_or(0, |s| {
            s.requests.size() + s.bins.size() + s.transfer.size() + s.pending.size()
        })
    }

    pub(crate) fn generation(&self) -> u64 { self.shared.state.lock().unwrap().generation }

    /// Keep the storage while a frame that binds `generation` is recorded and
    /// submitted. None means it was released and the slot must be replaced.
    pub(crate) fn record(&self, generation: u64) -> Option<MutexGuard<'_, ()>> {
        let recording = self.shared.recording.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut state = self.shared.state.lock().unwrap();
        state.spent = false;
        (state.generation == generation).then_some(recording)
    }

    /// The frame being recorded has submitted every pass that binds the tile:
    /// its remaining allocations may take the memory back.
    pub(crate) fn spend(&self) { self.shared.state.lock().unwrap().spent = true; }

    #[cfg(test)]
    pub(crate) fn release(&self) -> bool { self.shared.release() }
}
impl Shared {
    fn smallest_tile(&self) -> Tile { Tile { hits: self.smallest, request_bytes: self.request_bytes, transfer_bytes: self.transfer_bytes, growth: 1, storage: None } }

    fn growth(&self, free: Option<u64>) -> u32 {
        let limits = self.device.limits();
        let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        growth(self.smallest, self.request_bytes + PENDING_BYTES + BIN_BYTES + self.transfer_bytes,
            binding / self.transfer_bytes.max(PENDING_BYTES).max(self.request_bytes), self.device_memory, free)
    }

    /// Memory was short at the last choice and is not any more. Doubling keeps
    /// a scene near the limit from switching back and forth.
    fn can_grow(&self, state: &State, free: Option<u64>) -> bool {
        let (Some(tile), Some(before), Some(now)) = (&state.tile, state.free, free) else { return false; };
        now >= before.saturating_mul(2) && self.growth(free) > tile.growth
    }

    /// Reached from a failing allocation, possibly on the recording thread.
    fn release(&self) -> bool {
        let recording = self.recording.try_lock();
        let Ok(mut state) = self.state.try_lock() else { return false; };
        if recording.is_err() && !state.spent { return false; }
        let Some(storage) = state.tile.as_ref().and_then(|tile| tile.storage.clone()) else { return false; };
        state.tile = Some(self.smallest_tile());
        state.generation += 1;
        storage.destroy();
        // Submitted frames keep the memory until they finish.
        if let Err(error) = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(RELEASE_WAIT) }) {
            crate::gpu_memory::observe_poll(&self.device, &error);
        }
        state.free = crate::residency::optional_headroom(&self.device);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::growth;
    const SMALLEST: u32 = 262_144;
    const HIT: u64 = 460;
    const GIB: u64 = 1 << 30;

    #[test]
    fn tiles_grow_with_the_card_and_with_free_memory() {
        let grown = |device, free| growth(SMALLEST, HIT, u64::MAX, device, free);
        // A 24 GB card with room takes the largest tile, an 8 GB card a smaller one.
        assert_eq!(grown(23 * GIB, Some(16 * GIB)), 8);
        assert_eq!(grown(8 * GIB, Some(6 * GIB)), 4);
        // Little free memory outweighs the size of the card.
        assert_eq!(grown(96 * GIB, Some(2 * GIB)), 4);
        assert_eq!(grown(96 * GIB, Some(200 << 20)), 1);
        assert_eq!(grown(96 * GIB, Some(0)), 1);
    }

    #[test]
    fn tiles_stay_small_without_a_reading_or_a_large_binding() {
        assert_eq!(growth(SMALLEST, HIT, u64::MAX, 23 * GIB, None), 1);
        assert_eq!(growth(SMALLEST, HIT, u64::from(SMALLEST) * 2, 23 * GIB, Some(16 * GIB)), 2);
    }
}
