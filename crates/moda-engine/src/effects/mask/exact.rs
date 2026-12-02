//! Eligibility and allocation prices for exact layered mask coverage.
use super::{MaskAtlasPacking, MaskAtlasTarget, MaskLevels, MaskTiles, MASK_SAMPLE_COUNT};
use std::collections::{HashMap, HashSet};

/// Limit the incremental native allocation for layered R8 attachments even
/// when the retained cache or the device has additional room.
pub(super) const MASK_BATCH_BYTES: u64 = 16 * 1024 * 1024;

pub(super) fn pack(
    device: &wgpu::Device, queue: &wgpu::Queue, scratch: &crate::scratch::ScratchPool,
    levels: &MaskLevels, sizes: &[[u32; 2]], layers: u32,
    mandatory: u64, cache_room: u64,
) -> MaskAtlasPacking {
    let price = |[w, h]: [u32; 2], layers, samples, usage| scratch.texture_price(device,
        crate::scratch::TexKey::capture(w, h, layers, samples, wgpu::TextureFormat::R8Unorm, usage));
    // Previous mask builds in this frame may have allocated directly on
    // the device. Price this build's required textures against fresh room.
    scratch.refresh_native_headroom();
    let room = scratch.capture_room(queue, cache_room, &Default::default());
    let allowance = scratch.group_allowance(room.saturating_sub(mandatory), MASK_BATCH_BYTES);
    pack_exact_masks(levels, sizes, device.limits().max_texture_dimension_2d, layers, allowance, |size, layers| {
        [1, MASK_SAMPLE_COUNT].into_iter().map(|samples| {
            price(size, layers, samples, coverage_attachment(size, layers, samples).usage)
        }).sum()
    })
}

/// Match both the scalar viewport and the attachment extent. A larger padded
/// attachment can round edge coverage differently even with the same viewport.
/// Each dependency level finishes before its children sample its cached masks.
fn pack_exact_masks(
    levels: &MaskLevels, sizes: &[[u32; 2]], max_dim: u32, layers: u32, mut room: u64,
    price: impl Fn([u32; 2], u32) -> u64,
) -> MaskAtlasPacking {
    let mut packing = MaskAtlasPacking { spot: vec![None; sizes.len()], atlases: Vec::new() };
    if layers < 2 { return packing; }
    let mut classes = std::collections::BTreeMap::<(_, _), Vec<usize>>::new();
    for (slot, &[w, h]) in sizes.iter().enumerate() {
        if w == 0 || h == 0 || w.max(h) > max_dim { continue; }
        classes.entry((levels.of[slot], [w, h]))
            .or_default().push(slot);
    }
    // All passes of one size overwrite one MSAA/resolve pair, in command order.
    let mut allocated = std::collections::HashSet::new();
    for ((level, size), slots) in classes {
        if slots.len() < 2 { continue; }
        if !allocated.contains(&size) {
            let Some(left) = room.checked_sub(price(size, layers)) else { continue };
            allocated.insert(size);
            room = left;
        }
        for batch in slots.chunks(layers as usize).filter(|batch| batch.len() > 1) {
            for &slot in batch { packing.spot[slot] = Some([0, 0]); }
            packing.atlases.push(MaskAtlasTarget { level, size, slots: batch.to_vec(), layers });
        }
    }
    packing
}

/// Reserve each native destination and the shared attachments needed to render
/// its tiles individually, including halo reads and feather intermediates.
pub(crate) fn mandatory_coverage_bytes(
    grids: impl Iterator<Item = (MaskTiles, bool)>,
    price: impl Fn([u32; 2], u32, wgpu::TextureUsages) -> u64,
) -> u64 {
    use wgpu::TextureUsages as U;
    let mut destinations = HashMap::new();
    let mut shared = HashSet::new();
    for (tiles, filtered) in grids {
        let tiled = tiles.len() > 1;
        *destinations.entry((tiles.grid.tex, tiled, filtered)).or_insert(0u64) += 1;
        for size in tiles.attachment_sizes() {
            shared.insert((size, MASK_SAMPLE_COUNT, U::RENDER_ATTACHMENT));
            if tiled {
                shared.insert((size, 1, U::TEXTURE_BINDING | U::COPY_SRC | U::RENDER_ATTACHMENT));
            }
            if filtered {
                shared.insert((size, 1, U::TEXTURE_BINDING | U::RENDER_ATTACHMENT));
            }
        }
    }
    let mut bytes = 0u64;
    for ((size, tiled, filtered), count) in destinations {
        let destination = if tiled {
            price(size, 1, U::TEXTURE_BINDING | U::COPY_DST)
        } else if filtered {
            price(size, 1, U::TEXTURE_BINDING | U::RENDER_ATTACHMENT)
        } else {
            // The batch decision follows this reservation. A single tile may
            // resolve directly or receive a copy from a layered attachment.
            price(size, 1, U::TEXTURE_BINDING | U::COPY_DST)
                .max(price(size, 1, U::TEXTURE_BINDING | U::RENDER_ATTACHMENT))
        };
        bytes = bytes.saturating_add(count.saturating_mul(destination));
    }
    for (size, samples, usage) in shared {
        bytes = bytes.saturating_add(price(size, samples, usage));
    }
    bytes
}

pub(super) fn coverage_attachment(size: [u32; 2], layers: u32, samples: u32) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("mask coverage batch"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: layers },
        mip_level_count: 1, sample_count: samples, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: if samples == 1 { wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC }
            else { wgpu::TextureUsages::RENDER_ATTACHMENT },
        view_formats: &[],
    }
}
