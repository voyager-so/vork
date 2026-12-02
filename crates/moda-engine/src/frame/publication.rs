//! Picture dependencies of one evaluated frame. Coverage determines the
//! actual reads, including pages captured inside a filter or a named matte.
//! The host supplies group graphs and embedded worlds at the reserved indices.
#[path = "publication_plan.rs"]
mod plan;
pub use plan::PicturePlans;

use super::*;
use crate::layer_blur::coverage::{Tile, Tiles};
use crate::seams::CaptureRaster;
use std::collections::{BTreeSet, HashMap};

#[derive(Default)]
pub(super) struct ReadySources {
    pub(super) layers: HashMap<(String, bool), wgpu::Texture>,
    pub(super) masks: HashMap<usize, wgpu::Texture>,
}

enum Source {
    Picture,
    MaskSurface,
    Layer(String, bool),
    Mask(usize),
}

struct Span {
    coverage: CoveragePlan,
    reads: Vec<(usize, Source)>,
}

struct Page {
    scope: usize,
    capture: bool,
    whole: Option<CoveragePlan>,
    keep_depth: bool,
    spans: Vec<Span>,
    tiled: Option<(Vec<Tile>, f64, [u32; 2])>,
}

pub trait PictureHost {
    type Bindings;
    fn engine(&self, scope: usize) -> &Engine;
    /// Dimensions and format of the host's completed output, and the optional compositor
    /// intermediate that its final view samples.
    fn output(&self, scope: usize) -> ([u32; 2], wgpu::TextureFormat, Option<wgpu::TextureFormat>);
    /// Installed world history and recordings, split at the headroom sample
    /// into already resident bytes and additional bytes required for this frame.
    fn world_storage(&self, worlds: &[usize]) -> Result<(u64, u64)>;
    /// FP32 storage bindings of the compositor that finishes this scope.
    fn stage_bytes(&self, scope: usize) -> Vec<u64>;
    fn allocate_stage(&self, bytes: u64) -> wgpu::Buffer;
    fn converts_binding(&self, scope: usize, child: usize) -> bool;
    fn bind(&self, scope: usize, pictures: &[(usize, wgpu::Texture)]) -> Result<Self::Bindings>;
    fn finish(&self, scope: usize, input: Option<wgpu::Texture>, stages: &[wgpu::Buffer]) -> Result<wgpu::Texture>;
}

pub struct PictureGraph {
    scopes: usize,
    pages: Vec<Option<Page>>,
    formats: Vec<(wgpu::TextureFormat, Option<moda_shaders::WorkingColor>)>,
    masks: HashMap<(usize, u64, [u64; 6], [u64; 6]), usize>,
}

impl PictureGraph {
    pub fn new(scopes: usize) -> Self {
        Self { scopes, pages: (0..scopes).map(|_| None).collect(), formats: Vec::new(), masks: HashMap::new() }
    }

    pub fn add_scope(&mut self, scope: usize, engine: &Engine, plan: &CoveragePlan,
        capture: bool, pending: &HashMap<String, usize>) -> Result<()> {
        let page = self.prepare(scope, engine, plan, capture, pending, None)?;
        self.pages[scope] = Some(page);
        Ok(())
    }

    fn child(&mut self, scope: usize, engine: &Engine, plan: &CoveragePlan,
        pending: &HashMap<String, usize>, raster: Option<CaptureRaster>) -> Result<usize> {
        let page = self.prepare(scope, engine, plan, true, pending, raster)?;
        let id = self.pages.len();
        self.pages.push(Some(page));
        Ok(id)
    }

    fn prepare(
        &mut self,
        scope: usize,
        engine: &Engine,
        plan: &CoveragePlan,
        capture: bool,
        pending: &HashMap<String, usize>,
        raster: Option<CaptureRaster>,
    ) -> Result<Page> {
        let physical = engine.physical_plan(plan, None)?;
        let plan = physical.as_ref().unwrap_or(plan);
        let tiled = raster.map(|raster| {
            let tiles = Tiles::new(plan, raster);
            (tiles.iter().collect::<Vec<_>>(), tiles.scale(), [plan.width_px, plan.height_px])
        });
        let mut spans = Vec::new();
        for coverage in plan.publication_spans(pending) {
            let mut reads = Vec::new();
            let mut direct = std::collections::BTreeMap::new();
            for item in &coverage.items {
                let DrawItem::LayerBlurComposite { node_id, group, .. } = item else {
                    if let Some(&id) = item.picture_key().and_then(|key| pending.get(key)) { direct.insert(id, Source::Picture); }
                    continue;
                };
                for (shape, items) in [(false, &group.items), (true, &group.coverage)] {
                    if items.is_empty() { continue; }
                    let mut mini = if shape {
                        crate::layer_blur::exec::build_shape_capture_plan(node_id, group)
                    } else { crate::layer_blur::exec::build_capture_plan(node_id, group) };
                    let raster = group.filters.source_raster.as_deref().copied();
                    if !shape {
                        if raster.is_none() { crate::layer_blur::exec::crop_gaussian_source(&mut mini, group); }
                        if coverage.sample_count == 1 && crate::layer_blur::exec::supersampled_capture() { mini.sample_count = 1; }
                    }
                    let id = self.child(scope, engine, &mini, pending, raster)?;
                    reads.push((id, Source::Layer(node_id.clone(), shape)));
                }
            }
            for mask in coverage.masks.iter() {
                let Some(rendered) = mask.image.as_ref().and_then(|image| image.rendered.as_ref()) else {
                    if let Some(&id) = mask.image.as_ref().and_then(|image| image.surface.as_ref()).and_then(|key| pending.get(key)) {
                        direct.insert(id, Source::MaskSurface);
                    }
                    continue;
                };
                let scale = tiled.as_ref().map_or_else(|| coverage.camera_frame.as_ref().map_or(coverage.scale,
                    |camera| camera.zoom * f64::from(coverage.width_px) / camera.viewport_w), |(_, scale, _)| *scale);
                let scale = engine.mask_source_scale(mask, scale);
                let key = rendered.named_source.map(|(node, mut placement)| {
                    let format = (engine.frame_format, engine.working);
                    let encoding = self.formats.iter().position(|f| f == &format).unwrap_or_else(|| {
                        self.formats.push(format);
                        self.formats.len() - 1
                    });
                    // In the capture the camera subtracts its origin from the source placement.
                    // A whole raster-texel translation changes only where the reader places it.
                    // Keep the pixel phase as well as the source offset within this viewport.
                    let phase = mask.origin.map(|v| (v * scale).rem_euclid(1.0).abs());
                    for axis in 0..2 {
                        let local = f64::from_bits(placement[4 + axis]) - mask.origin[axis];
                        placement[4 + axis] = if local == 0.0 { 0 } else { local.to_bits() };
                    }
                    let grid = [phase[0], phase[1], mask.size[0], mask.size[1], scale, rendered.shader_time_s].map(f64::to_bits);
                    (encoding, node, placement, grid)
                });
                let id = match key.and_then(|k| self.masks.get(&k)) {
                    Some(id) => *id,
                    None => {
                        let mini = rendered.prepare(mask, scale, engine.working, rendered.shader_time_s, false)?;
                        let id = self.child(scope, engine, &mini, pending, None)?;
                        if let Some(key) = key {
                            self.masks.insert(key, id);
                        }
                        id
                    }
                };
                reads.push((id, Source::Mask(std::sync::Arc::as_ptr(rendered) as usize)));
            }
            reads.extend(direct);
            spans.push(Span { coverage, reads });
        }
        let whole = (spans.len() > 1).then(|| plan.clone());
        let keep_depth = plan::depth_crosses_spans(&spans);
        Ok(Page { scope, capture, whole, spans, tiled, keep_depth })
    }

    /// The frame producer may lend direct picture reads to a worker. A page
    /// captured by a mask or filter on the worker must be independent of all
    /// those pixels: its cache belongs to the previously published revision.
    pub fn snapshot_inputs(&self, scope: usize) -> Option<Vec<usize>> {
        let mut direct = BTreeSet::new();
        let mut visited = BTreeSet::new();
        let mut stack = vec![scope];
        while let Some(id) = stack.pop() {
            if !visited.insert(id) { continue; }
            for (child, source) in self.pages[id].as_ref()?.spans.iter().flat_map(|s| &s.reads) {
                match source {
                    // Raw mask surfaces are sampled by the worker itself. Image coverage
                    // has no retained geometry cache key (mask::content_key).
                    Source::Picture | Source::MaskSurface if id == scope => { direct.insert(*child); }
                    Source::Picture | Source::MaskSurface => return None,
                    Source::Layer(..) | Source::Mask(_) => stack.push(*child),
                }
            }
        }
        Some(direct.into_iter().collect())
    }

    fn finish(&self, id: usize, input: Option<wgpu::Texture>, stages: &[wgpu::Buffer], host: &impl PictureHost) -> Result<wgpu::Texture> {
        let result = if id < self.scopes {
            let output = host.finish(id, input.clone(), stages)?;
            if let Some(source) = input.filter(|source| *source != output) {
                // The graph has submitted its last read of this capture. Its
                // separately published output owns the subsequent reader edges.
                host.engine(id).scratch.recycle_attachment(&source);
            }
            output
        } else { input.expect("capture page") };
        Ok(result)
    }

    fn draw_span(&self, id: usize, index: usize, pass: &mut OpenPage, host: &impl PictureHost,
        textures: Vec<wgpu::Texture>) -> Result<Option<wgpu::Texture>> {
        let page = self.pages[id].as_ref().unwrap();
        let span = &page.spans[index];
        let engine = host.engine(page.scope);
        let mut ready = ReadySources::default();
        let mut pictures = Vec::new();
        for ((id, source), texture) in span.reads.iter().zip(textures) {
            match source {
                Source::Picture | Source::MaskSurface => pictures.push((*id, texture)),
                Source::Layer(name, shape) => { ready.layers.insert((name.clone(), *shape), texture); }
                Source::Mask(reader) => { ready.masks.insert(*reader, texture); }
            }
        }
        let _bindings = host.bind(page.scope, &pictures)?;
        let finish = index + 1 == page.spans.len();
        let mut output = None;
        for (i, continuation) in pass.continuations.iter_mut().enumerate() {
            std::mem::swap(&mut continuation.sources, &mut ready);
            let texture = if let Some((tiles, scale, _)) = &page.tiled {
                let tile = &tiles[i];
                let mut plan = span.coverage.clone();
                tile.project(&mut plan, *scale);
                let texture = engine.group_capture_span(&plan, continuation, finish)?;
                if finish {
                    engine.layer_blur_renderer(plan.sample_count)?.integrate_tile(&engine.gpu.queue,
                        &engine.scratch, engine.scratch.view(&texture), pass.surface.as_ref().unwrap(), tile, i != 0);
                }
                texture
            } else if page.capture {
                engine.group_capture_span(&span.coverage, continuation, finish)?
            } else {
                engine.render_publication_span(&span.coverage, continuation, finish)?
            };
            std::mem::swap(&mut continuation.sources, &mut ready);
            if finish && pass.surface.is_none() {
                // A later pass can take scratch attachments of the same size.
                if id >= self.scopes { engine.scratch.keep(&texture); }
                output = Some(texture);
            }
        }
        engine.release_group_publications();
        if finish {
            pass.continuations.clear();
            if let Some(surface) = pass.surface.take() {
                let texture = surface.view(&engine.gpu.device, &engine.scratch).texture().clone();
                engine.scratch.keep(&texture);
                output = Some(texture);
            }
        }
        Ok(output)
    }
}

struct OpenPage {
    continuations: Vec<PageContinuation>,
    surface: Option<FilterSurface>,
}

impl OpenPage {
    fn new(page: &Page) -> Self {
        let count = page.tiled.as_ref().map_or(1, |(tiles, _, _)| tiles.len());
        Self {
            continuations: (0..count).map(|_| PageContinuation { discard_depth: !page.keep_depth, ..Default::default() }).collect(),
            surface: page.tiled.as_ref().map(|(_, _, size)| FilterSurface::new(*size, wgpu::TextureFormat::Rgba16Float)),
        }
    }
}

impl Engine {
    pub(super) fn mask_source_scale(&self, mask: &crate::seams::MaskPlan, scale: f64) -> f64 {
        mask.visible_grid.map_or_else(
            || crate::effects::mask::coverage_scale(scale),
            |grid| grid.scale,
        )
    }
}
