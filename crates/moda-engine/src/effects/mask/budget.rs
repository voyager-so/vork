use super::{
    mandatory_coverage_bytes, mask_tiles, CoveragePlacement, MaskPlan, MaskTiles, MASK_BATCH_BYTES,
    MASK_GLOBALS_ALIGNMENT,
};
use anyhow::Result;

/// Byte allowance for recording a physical pass, draw or texture copy. Driver
/// command storage is opaque. Charging every operation keeps subdivision work
/// bounded even when a tiny tile's R8 attachment is almost free.
pub(super) const COMMAND_ALLOWANCE_BYTES: u64 = 512;

pub(crate) struct CoverageRequest {
    pub(super) grid: CoveragePlacement,
    pub(super) feather: f64,
    pub(super) filtered: bool,
    pub(super) draws: usize,
}

impl CoverageRequest {
    pub(crate) fn new(grid: CoveragePlacement, mask: &MaskPlan) -> Self {
        Self {
            grid,
            feather: mask.feather,
            filtered: mask.needs_coverage_filter(),
            draws: mask.draws.len(),
        }
    }
}

/// One admission covers the destinations that coexist, the shared attachment classes,
/// the uniform window (including upload staging), and physical command work.
pub(crate) struct CoverageBudget {
    pub(super) tiles: Vec<MaskTiles>,
    pub(super) record_capacity: usize,
    pub(crate) bytes: u64,
}

pub(crate) fn device_coverage_budget(
    inputs: &[CoverageRequest],
    device: &wgpu::Device,
    scratch: &crate::scratch::ScratchPool,
    headroom: Option<u64>,
) -> Result<CoverageBudget> {
    coverage_budget(
        inputs,
        device.limits().max_texture_dimension_2d,
        headroom,
        |[w, h], samples, usage| {
            scratch.texture_price(
                device,
                crate::scratch::TexKey::capture(
                    w,
                    h,
                    1,
                    samples,
                    wgpu::TextureFormat::R8Unorm,
                    usage,
                ),
            )
        },
    )
}

pub(super) fn coverage_budget(
    inputs: &[CoverageRequest],
    device_side: u32,
    headroom: Option<u64>,
    price: impl Fn([u32; 2], u32, wgpu::TextureUsages) -> u64,
) -> Result<CoverageBudget> {
    if inputs.is_empty() {
        return Ok(CoverageBudget {
            tiles: Vec::new(),
            record_capacity: 0,
            bytes: 0,
        });
    }
    let room = headroom.unwrap_or(u64::MAX);
    let preferred_side = ((MASK_BATCH_BYTES / 6).isqrt() as u32)
        .min(device_side)
        .max(1);
    let max_side = inputs.iter().flat_map(|input| input.grid.tex).max().unwrap().min(device_side);
    let largest_draw_list = inputs.iter().map(|input| input.draws).max().unwrap().max(1) as u64;
    let record_bytes = 2 * MASK_GLOBALS_ALIGNMENT;
    let required_records = largest_draw_list.saturating_mul(record_bytes);
    let mut least_required = u64::MAX;
    let mut probe = |side| {
        let tiles: Vec<_> = inputs
            .iter()
            .map(|input| mask_tiles(input.grid, input.feather, side, device_side))
            .collect();
        let mut total_records = 0u64;
        let mut work = 0u64;
        for (t, input) in tiles.iter().zip(inputs) {
            let count = t.len() as u64;
            total_records = total_records.saturating_add(count.saturating_mul(input.draws as u64));
            let operations =
                1 + input.draws as u64 + u64::from(count > 1) + 2 * u64::from(input.filtered);
            work = work.saturating_add(
                count
                    .saturating_mul(operations)
                    .saturating_mul(COMMAND_ALLOWANCE_BYTES),
            );
        }
        // Keep the command lower bound separate from the attachment price: it
        // only grows as the cores get smaller, even across untiled transitions.
        if work.saturating_add(required_records) > room {
            least_required = least_required.min(work.saturating_add(required_records));
            return (false, None);
        }
        let attachments = mandatory_coverage_bytes(
            tiles.iter().zip(inputs).map(|(&t, input)| (t, input.filtered)),
            &price,
        );
        let fixed = attachments.saturating_add(work);
        least_required = least_required.min(fixed.saturating_add(required_records));
        let capacity = (room.saturating_sub(fixed) / record_bytes)
            .min(total_records.max(1))
            .min((MASK_BATCH_BYTES / record_bytes).max(largest_draw_list));
        (true, (capacity >= largest_draw_list).then(|| CoverageBudget {
            tiles,
            record_capacity: capacity as usize,
            bytes: fixed + capacity * record_bytes,
        }))
    };

    // Keep the usual admission path short. Try the untiled end too because
    // direct resolves can eliminate shared attachments.
    let mut side = preferred_side.min(max_side);
    let mut tried = vec![side];
    let first_excluded = loop {
        let (work_fits, budget) = probe(side);
        if let Some(budget) = budget { return Ok(budget); }
        if !work_fits || side == 1 { break side; }
        side = side.div_ceil(2);
        tried.push(side);
    };
    if max_side > tried[0] {
        let (_, budget) = probe(max_side);
        if let Some(budget) = budget { return Ok(budget); }
        tried.push(max_side);
    }

    // Attachment prices are not monotone: a different remainder changes
    // which attachment sizes coexist. Check the skipped sides before refusing.
    for side in (first_excluded + 1..=max_side).rev() {
        if tried.contains(&side) { continue; }
        let (work_fits, budget) = probe(side);
        if let Some(budget) = budget { return Ok(budget); }
        if !work_fits { break; }
    }
    anyhow::bail!("insufficient mask coverage headroom: {room} bytes available, a batch needs at least {least_required} for destinations, tile attachments, uniforms and commands");
}
