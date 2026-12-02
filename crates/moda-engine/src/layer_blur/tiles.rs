//! Physical filter captures. Each tile publishes its core and reads only the
//! halo needed by its filters. Shadow offsets translate the source lattice.
use crate::{
    backdrop::plan::Rect,
    seams::{
        BlurFilter, CaptureContent, CoveragePlan, DrawItem, LayerBlurGroup, LayerFilters,
        ShadowPass,
    },
};
use anyhow::{bail, Result};
use std::{
    collections::HashSet,
    hash::{Hash, Hasher},
    sync::Arc,
};

// Driver command storage is opaque. Charge each physical operation along
// with the host's draw and upload records, even when the tile is one texel.
const COMMAND_BYTES: u64 = 512;

/// Radius of all one-dimensional reads after repeated Gaussian passes and level changes.
fn gaussian_halo(reach: f32, block: u32) -> f64 {
    let block = f64::from(block);
    let passes = crate::backdrop::kernel::backdrop_blur_passes(f64::from(reach) / block);
    block
        * (2.0
            + passes
                .iter()
                .map(|p| p.offsets.last().copied().unwrap_or(0.).ceil() as f64)
                .sum::<f64>())
}

fn shadow_footprint(shadow: &ShadowPass) -> (u32, f64) {
    if let Some(ellipse) = shadow.ellipse {
        return (
            1,
            ellipse
                .reaches
                .into_iter()
                .map(|r| gaussian_halo(r, 1))
                .sum(),
        );
    }
    let mut block = 1u32;
    while shadow.radius_px / block as f32 > super::exec::PROGRESSIVE_BLUR_MAX_TAPS
        && block < 1 << 30
    {
        block *= 2;
    }
    (block, f64::from(shadow.radius_px) + 2. * f64::from(block))
}

fn footprint(group: &LayerBlurGroup) -> (u32, u32) {
    let f = &group.filters;
    let mut block = 1;
    let mut shadow_halo = 0.0_f64;
    for s in &f.drop_shadows {
        let (b, reach) = shadow_footprint(s);
        block = block.max(b);
        shadow_halo = shadow_halo.max(reach);
    }
    // Appearance shadows can also read the unshifted silhouette for
    // knockouts and inner coverage. They still share the same source view.
    for s in f.shadow.iter().flat_map(|s| &s.shadows) {
        let (b, reach) = shadow_footprint(s);
        block = block.max(b);
        shadow_halo =
            shadow_halo.max(f64::from(s.offset_px[0].abs().max(s.offset_px[1].abs())) + reach);
    }
    let mut halo = shadow_halo
        + f.texture
            .as_ref()
            .map_or(0., |t| f64::from(t.radius_px) + 2.)
        + f.feather
            .as_ref()
            .map_or(0., |f| f64::from(f.radius_px) + 2.);
    halo += match f.blur {
        Some(BlurFilter::Uniform { radius_px }) => {
            let b = super::exec::uniform_blur_block(radius_px);
            block = block.max(b);
            gaussian_halo(radius_px, b)
        }
        Some(BlurFilter::Elliptical { reaches, .. }) => {
            reaches.into_iter().map(|r| gaussian_halo(r, 1)).sum()
        }
        Some(BlurFilter::Progressive {
            start_radius_px,
            end_radius_px,
            ..
        }) => f64::from(start_radius_px.max(end_radius_px)) + 2.,
        None => 0.,
    };
    (
        block,
        (((halo + 1.) / f64::from(block)).ceil() as u32).saturating_mul(block),
    )
}

struct Grid {
    start: [u32; 2],
    end: [u32; 2],
    step: [u32; 2],
    halo: u32,
}

impl Grid {
    fn new(
        group: &LayerBlurGroup,
        side: u32,
        device_side: u32,
        window: [f64; 4],
        clip: [f32; 4],
        block: u32,
        halo: u32,
    ) -> Option<Self> {
        let border = halo.saturating_mul(2);
        let side = side.max(border.saturating_add(block)).min(device_side);
        let step = side.saturating_sub(border) / block * block;
        let size = [group.width_px, group.height_px];
        let [x, y, w, h] = group.region_canvas;
        let pitch = [w / f64::from(size[0]), h / f64::from(size[1])];
        let origin = [x, y];
        let clip = clip.map(f64::from);
        let mut grid = Self {
            start: [0; 2],
            end: [0; 2],
            step: [1; 2],
            halo,
        };
        for i in 0..2 {
            let lo = ((clip[i].max(window[i]) - origin[i]) / pitch[i])
                .floor()
                .clamp(0., f64::from(size[i])) as u32;
            let hi = (((clip[i] + clip[2 + i]).min(window[i] + window[i + 2]) - origin[i])
                / pitch[i])
                .ceil()
                .clamp(0., f64::from(size[i])) as u32;
            if hi <= lo {
                return Some(Self {
                    end: grid.start,
                    ..grid
                });
            }
            let step = if size[i] <= side {
                size[i]
            } else if step > 0 {
                step
            } else {
                return None;
            };
            // Use the actual reader window. A narrow viewport in an enormous
            // logical capture should pay for its own pixels and filter halo.
            grid.start[i] = lo / block * block;
            grid.end[i] = hi.div_ceil(block).saturating_mul(block).min(size[i]);
            grid.step[i] = step;
        }
        Some(grid)
    }

    fn counts(&self) -> [u32; 2] {
        std::array::from_fn(|axis| (self.end[axis] - self.start[axis]).div_ceil(self.step[axis]))
    }

    fn count(&self) -> u64 {
        self.counts().into_iter().map(u64::from).product()
    }

    fn max_extent(&self, group: &LayerBlurGroup) -> [u32; 2] {
        let size = [group.width_px, group.height_px];
        std::array::from_fn(|axis| {
            self.step[axis]
                .min(self.end[axis] - self.start[axis])
                .saturating_add(self.halo.saturating_mul(2))
                .min(size[axis])
        })
    }
}

fn draw_cost(items: &[DrawItem]) -> (u64, u64) {
    items.iter().fold((0u64, 0u64), |(work, upload), item| {
        let (commands, geometry) = match item {
            DrawItem::LayerBlurComposite { group, .. } => capture_cost(group),
            DrawItem::Body { geometry, .. } => (
                0,
                (geometry.positions.len() as u64
                    + 3 * geometry.vertex_types.len() as u64
                    + geometry.stroke_uv.len() as u64)
                    .saturating_mul(8),
            ),
            _ => (0, 0),
        };
        (
            work.saturating_add(COMMAND_BYTES + std::mem::size_of::<DrawItem>() as u64)
                .saturating_add(commands),
            upload.saturating_add(geometry),
        )
    })
}

fn capture_cost(group: &LayerBlurGroup) -> (u64, u64) {
    let f = &group.filters;
    let mut passes = 4 + f.color_matrices.len() as u64 + f.noise.len() as u64;
    passes += 2 * u64::from(f.texture.is_some()) + 4 * u64::from(f.feather.is_some());
    passes += match f.blur {
        Some(BlurFilter::Uniform { radius_px }) => 2 * gaussian_passes(radius_px),
        Some(BlurFilter::Elliptical { reaches, .. }) => {
            reaches.into_iter().map(gaussian_passes).sum()
        }
        Some(BlurFilter::Progressive { .. }) => 2,
        None => 0,
    };
    for s in f
        .drop_shadows
        .iter()
        .chain(f.shadow.iter().flat_map(|f| &f.shadows))
    {
        let (block, _) = shadow_footprint(s);
        passes += 3 + s.ellipse.map_or_else(
            || 2 + u64::from(block.ilog2()),
            |ellipse| ellipse.reaches.into_iter().map(gaussian_passes).sum(),
        );
    }
    let (work, upload) = draw_cost(&group.items);
    let (shape_work, shape_upload) = draw_cost(&group.coverage);
    let mask_work = group
        .masks
        .iter()
        .map(|mask| (1 + mask.draws.len() as u64) * COMMAND_BYTES)
        .sum::<u64>();
    let copies = 1 + f.drop_shadows.len() as u64;
    (
        passes
            .saturating_mul(COMMAND_BYTES)
            .saturating_add(work.saturating_add(mask_work).saturating_mul(copies))
            .saturating_add(shape_work),
        upload.saturating_mul(copies).saturating_add(shape_upload),
    )
}

fn gaussian_passes(reach: f32) -> u64 {
    crate::backdrop::kernel::backdrop_blur_passes(f64::from(reach)).len() as u64
}

fn shifted_shadow(group: &mut LayerBlurGroup, shadow: &mut ShadowPass, pitch: [f64; 2]) {
    for (axis, pitch) in pitch.into_iter().enumerate() {
        let shift = shadow.offset_px[axis].round();
        group.filters.source_shift[axis] = -f64::from(shift) * pitch;
        shadow.offset_px[axis] -= shift;
    }
}

fn touches(region: [f64; 4], bounds: Option<Rect>, offset: [f64; 2]) -> bool {
    bounds.is_none_or(|b| {
        let [x, y, w, h] = region;
        // Allow bilinear and antialiasing guard texels at the capture edges.
        b.x + b.w + offset[0] >= x
            && b.x + offset[0] <= x + w
            && b.y + b.h + offset[1] >= y
            && b.y + offset[1] <= y + h
    })
}

fn partition_shadow_source(
    tile: &mut LayerBlurGroup,
    node_id: &str,
    pitch: [f64; 2],
    bounds: Option<Rect>,
) -> bool {
    let shadows = &tile.filters.drop_shadows;
    let visible = |shadow: &ShadowPass| {
        // The tile already includes the convolution and downstream halos.
        let offset = [
            f64::from(shadow.offset_px[0]) * pitch[0],
            f64::from(shadow.offset_px[1]) * pitch[1],
        ];
        let [x, y, w, h] = tile.region_canvas;
        touches(
            [
                x - pitch[0],
                y - pitch[1],
                w + 2. * pitch[0],
                h + 2. * pitch[1],
            ],
            bounds,
            offset,
        )
    };
    if tile.filters.shadows_alone && shadows.len() == 1 {
        let mut shadow = shadows[0];
        if !visible(&shadow) {
            return false;
        }
        shifted_shadow(tile, &mut shadow, pitch);
        tile.filters.drop_shadows[0] = shadow;
        return true;
    }

    // Draw each independently translated shadow and then the resolved source
    // into the tile, before any later filters run. These mini captures use the
    // ordinary source and publication executor and share the source draw list.
    let mut items = Vec::new();
    let mut add = |name: String, filters: LayerFilters, shadow: Option<ShadowPass>| {
        let mut source = LayerBlurGroup {
            filters: LayerFilters {
                physical_tile: true,
                preserve_coverage: true,
                ..filters
            },
            cache_key: None,
            ..tile.clone()
        };
        if let Some(mut shadow) = shadow {
            shifted_shadow(&mut source, &mut shadow, pitch);
            source.filters.drop_shadows.push(shadow);
        }
        let z = items.len() as f64;
        items.push(DrawItem::LayerBlurComposite {
            node_id: name,
            z,
            group: Arc::new(source),
            page_clip_bounds: tile.region_canvas.map(|x| x as f32),
            clip_rrect: None,
            mask: None,
        });
    };
    for (i, &shadow) in shadows.iter().enumerate() {
        if visible(&shadow) {
            add(
                format!("{node_id}/shadow-{i}"),
                LayerFilters {
                    shadows_alone: true,
                    ..Default::default()
                },
                Some(shadow),
            );
        }
    }
    if !tile.filters.shadows_alone && touches(tile.region_canvas, bounds, [0.; 2]) {
        add(format!("{node_id}/source"), LayerFilters::default(), None);
    }
    if items.is_empty() && tile.filters.shadows_alone {
        return false;
    }
    tile.content = CaptureContent::new(items, tile.coverage.clone(), Default::default());
    tile.filters.drop_shadows.clear();
    tile.filters.shadows_alone = false;
    true
}

/// Both the publication graph and the immediate renderer use this boundary.
/// Price the entire expansion before allocating records. Only tile descriptors
/// and shared sources enter the plan; the executor batches capture work.
pub(crate) fn physical_plan(
    plan: &CoveragePlan,
    side: u32,
    device_side: u32,
    window: [f64; 4],
    room: u64,
    texture_price: impl Fn([u32; 2]) -> (u64, u64),
) -> Result<Option<CoveragePlan>> {
    let oversized =
        |g: &LayerBlurGroup| g.width_px.max(g.height_px) > side && !g.filters.physical_tile;
    let groups: Vec<_> = plan
        .ordered_items()
        .filter_map(|item| match item {
            DrawItem::LayerBlurComposite {
                node_id,
                group,
                page_clip_bounds,
                ..
            } if oversized(group) => {
                let (block, halo) = footprint(group);
                Some((
                    node_id,
                    group,
                    *page_clip_bounds,
                    block,
                    halo,
                    capture_cost(group),
                ))
            }
            _ => None,
        })
        .collect();
    if groups.is_empty() {
        return Ok(None);
    }

    // The immediate renderer holds the tile results through the parent draws.
    // Charge every result and every tile's commands, plus peak private scratch
    // and geometry staging of the largest indivisible source batch.
    let mut attempt = side;
    let mut least = u64::MAX;
    let grids = loop {
        let mut grids = Vec::with_capacity(groups.len());
        let mut fixed = 0u64;
        let mut commands = 0u64;
        let mut peak = 0u64;
        for &(id, group, clip, block, halo, (work, uploads)) in &groups {
            let Some(grid) = Grid::new(group, attempt, device_side, window, clip, block, halo)
            else {
                bail!("{id}: filter halo {halo} px exceeds device texture side {device_side}");
            };
            let count = grid.count();
            if count != 0 {
                let (result, scratch) = texture_price(grid.max_extent(group));
                let copies = 1 + group.filters.drop_shadows.len() as u64;
                commands = commands.saturating_add(count.saturating_mul(work));
                fixed = fixed.saturating_add(count.saturating_mul(result));
                peak = peak.max(
                    scratch
                        .saturating_add(result.saturating_mul(copies))
                        .saturating_add(uploads),
                );
            }
            grids.push(grid);
        }
        if fixed != 0 {
            let (result, scratch) = texture_price([plan.width_px, plan.height_px]);
            peak = peak.max(result.saturating_add(scratch));
        }
        let required = fixed.saturating_add(commands).saturating_add(peak);
        if required <= room {
            break grids;
        }
        least = least.min(required);
        if attempt == device_side {
            let id = groups[0].0;
            bail!("{id}: insufficient filter tile headroom: {room} bytes available, cheapest planned batch needs {least} for destinations, source attachments, uploads and commands");
        }
        // Smaller cores can reduce scratch but never reduce command work.
        // Try the largest legal tile as well, where fewer destinations can
        // outweigh the scratch cost.
        attempt = if attempt <= 1 || commands >= room {
            device_side
        } else {
            attempt / 2
        };
    };

    let mut names: HashSet<String> = plan
        .items
        .iter()
        .filter_map(|i| match i {
            DrawItem::LayerBlurComposite { node_id, .. } => Some(node_id.clone()),
            _ => None,
        })
        .collect();
    let mut grids = grids.into_iter();
    let mut items = Vec::new();
    for item in plan.ordered_items() {
        let DrawItem::LayerBlurComposite {
            node_id,
            group,
            page_clip_bounds,
            ..
        } = item
        else {
            items.push(item.clone());
            continue;
        };
        if !oversized(group) {
            items.push(item.clone());
            continue;
        }
        let grid = grids.next().expect("grid for oversized capture");
        let [nx, ny] = grid.counts();
        let [dx, dy] = grid.step;
        let halo = grid.halo;
        let size = [group.width_px, group.height_px];
        let [x, y, w, h] = group.region_canvas;
        let pitch = [w / f64::from(size[0]), h / f64::from(size[1])];
        let origin = [x, y];
        let clip = page_clip_bounds.map(f64::from);
        let bounds = (!group.filters.drop_shadows.is_empty())
            .then(|| super::shadow::all_items_canvas_bounds(&group.items))
            .flatten();
        for j in 0..ny {
            for i in 0..nx {
                let lo = [grid.start[0] + i * dx, grid.start[1] + j * dy];
                let hi = [
                    lo[0].saturating_add(dx).min(grid.end[0]),
                    lo[1].saturating_add(dy).min(grid.end[1]),
                ];
                let start = lo.map(|n| n.saturating_sub(halo));
                let end = [
                    hi[0].saturating_add(halo).min(size[0]),
                    hi[1].saturating_add(halo).min(size[1]),
                ];
                let mut tile = (**group).clone();
                tile.width_px = end[0] - start[0];
                tile.height_px = end[1] - start[1];
                let mut core = [0f32; 4];
                for k in 0..2 {
                    let canvas = |px| origin[k] + f64::from(px) * pitch[k];
                    tile.region_canvas[k] = canvas(start[k]);
                    tile.region_canvas[2 + k] = f64::from(end[k] - start[k]) * pitch[k];
                    core[k] = clip[k].max(canvas(lo[k])) as f32;
                    core[2 + k] = (clip[k] + clip[k + 2]).min(canvas(hi[k])) as f32 - core[k];
                    tile.filters.origin_px[k] -= start[k] as f32;
                    if let Some(BlurFilter::Progressive {
                        start_px, end_px, ..
                    }) = &mut tile.filters.blur
                    {
                        start_px[k] -= start[k] as f32;
                        end_px[k] -= start[k] as f32;
                    }
                }
                if core[2] <= 0. || core[3] <= 0. {
                    continue;
                }
                tile.filters.physical_tile = true;
                tile.cache_key = tile.cache_key.map(|key| {
                    let mut hash = rustc_hash::FxHasher::default();
                    (key, start, end).hash(&mut hash);
                    hash.finish()
                });
                let mut name = format!("{node_id}/tile-{i}-{j}");
                if !tile.filters.drop_shadows.is_empty()
                    && !partition_shadow_source(&mut tile, &name, pitch, bounds)
                {
                    continue;
                }
                while !names.insert(name.clone()) {
                    name.push('/');
                }
                let mut next = item.clone();
                let DrawItem::LayerBlurComposite {
                    group,
                    node_id,
                    page_clip_bounds,
                    ..
                } = &mut next
                else {
                    unreachable!()
                };
                *group = Arc::new(tile);
                *page_clip_bounds = core;
                *node_id = name;
                items.push(next);
            }
        }
    }
    let mut physical = plan.with_items(items);
    physical.item_order = None;
    Ok(Some(physical))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter_plan() -> Result<CoveragePlan> {
        use moda_scene::value::json;
        let scene = moda_scene::Scene::load(&json!({
            "nodes": [{"id":"ink","type":"path","closed":true,
                "points":[{"type":"move","x":0,"y":0},{"type":"line","x":1920,"y":0},
                    {"type":"line","x":1920,"y":1080},{"type":"line","x":0,"y":1080},{"type":"close"}],
                "fills":[{"id":"f","paint":{"type":"solid","color":"#e04090"}}],
                "effects":[{"id":"colour","type":"color-matrix","values":[
                    0.9,0.,0.,0., 0.,0.9,0.,0., 0.,0.,0.9,0., 0.,0.,0.,1., 0.,0.,0.,0.]}]}],
            "pages":[{"id":"p","width":1920,"height":1080,"nodeIds":["ink"]}]
        }))?;
        let (plan, warnings) = crate::frame::build_coverage_plan(&scene, 0, &Default::default())?;
        warnings.ensure_drawn()?;
        Ok(plan)
    }

    fn repeat_draws(plan: &mut CoveragePlan, draws: usize) {
        let group = plan
            .items
            .iter_mut()
            .find_map(|item| match item {
                DrawItem::LayerBlurComposite { group, .. } => Some(Arc::make_mut(group)),
                _ => None,
            })
            .expect("filtered input");
        let item = group.items[0].clone();
        group.items.resize(draws, item);
    }

    #[test]
    fn filter_tile_admission_charges_each_draw_before_expanding_the_grid() -> Result<()> {
        let mut plan = filter_plan()?;
        let args = |plan: &CoveragePlan| {
            // Negligible attachment prices isolate command admission. The
            // actual scene has a 1920×1080 grid with a one-texel filter halo.
            physical_plan(plan, 5, 128, [0., 0., 1920., 1080.], 1024 * 1024, |_| {
                (1, 1)
            })
        };
        let tiled = args(&plan)?.expect("one draw fits");
        let source = |item: &DrawItem| match item {
            DrawItem::LayerBlurComposite { group, .. } => Some(group.content.clone()),
            _ => None,
        };
        let content = plan.items.iter().find_map(source).expect("filtered input");
        let tile_sources: Vec<_> = tiled.items.iter().filter_map(source).collect();
        assert!(tile_sources.len() > 1);
        assert!(tile_sources.iter().all(|tile| Arc::ptr_eq(tile, &content)));

        repeat_draws(&mut plan, 100);
        let error = match args(&plan) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("100 draws per tile must exceed the command budget"),
        };
        assert!(
            error.contains("ink: insufficient filter tile headroom"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a working GPU adapter"]
    fn low_headroom_refuses_filter_tiles_before_recording() -> Result<()> {
        use crate::device::{BackendChoice, GpuContext};
        let mut plan = filter_plan()?;
        repeat_draws(&mut plan, 100);
        let mut engine = crate::frame::Engine::new(GpuContext::new(BackendChoice::Auto)?)?;
        engine.set_scratch_memory_policy(|| Some(4096), |_| {});
        let error = engine.render_plan(&plan).unwrap_err().to_string();
        assert!(
            error.contains("ink: insufficient filter tile headroom"),
            "{error}"
        );
        Ok(())
    }
}
