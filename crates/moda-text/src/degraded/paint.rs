//! Attach paint to the ordered glyph coverage emitted by the fallback shaper.
//! Preserve the source texels before applying each brush in painter order.
use super::Canvas;
use crate::ops::{GlyphPaintContext, PathProgram, TextProgram};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

#[derive(Debug, Default, PartialEq)]
pub struct PaintRaster {
    pub spans: Vec<Span>,
    pub size: [f32; 2],
    pub spatial: bool,
    pub fixed_fills: Arc<crate::ops::BitmapBrushes>,
    brushes: Vec<u32>,
    pub bindings: Vec<PathProgram>,
}

#[derive(Debug, PartialEq)]
pub struct Span {
    pub binding: Option<PathProgram>,
    pub glyph: GlyphPaintContext,
    pub intrinsic: bool,
    pub alpha: f32,
    palette: u32,
    /// LTRB texel edges in the trimmed native raster.
    pub rect: [i32; 4],
    pub texels: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq)]
struct Brush {
    binding: Option<PathProgram>,
    glyph: GlyphPaintContext,
    intrinsic: bool,
    alpha: f32,
}

pub(super) struct Capture {
    text: Arc<TextProgram>,
    brush: Brush,
    bounds: Option<[u32; 4]>,
    spans: Vec<Span>,
    samples: Vec<(u32, u32, u32)>,
    boxes: BTreeMap<u32, [u32; 4]>,
}

impl Canvas {
    pub(super) fn select_paint(&mut self, cp: Option<usize>, intrinsic: bool, alpha: f32) {
        let Some(capture) = &mut self.paint else {
            return;
        };
        capture.flush();
        capture.brush = capture.brush_for(cp, intrinsic, alpha);
    }
}

fn union([x, y, r, b]: [u32; 4], a: [u32; 4]) -> [u32; 4] {
    [x.min(a[0]), y.min(a[1]), r.max(a[2]), b.max(a[3])]
}

impl Capture {
    fn brush_for(&self, cp: Option<usize>, intrinsic: bool, alpha: f32) -> Brush {
        let glyph = cp
            .and_then(|cp| self.text.glyphs.get(cp))
            .copied()
            .unwrap_or_default();
        let binding = self
            .text
            .default_fill
            .or_else(|| self.text.fills.get(glyph.run as usize).copied().flatten());
        Brush {
            binding,
            glyph,
            intrinsic,
            alpha,
        }
    }

    pub(super) fn source_alpha(&self) -> f32 { self.brush.alpha }

    pub(super) fn new(text: Arc<TextProgram>) -> Self {
        Self {
            text,
            brush: Brush {
                binding: None,
                glyph: Default::default(),
                intrinsic: false,
                alpha: 1.,
            },
            bounds: None,
            spans: Vec::new(),
            samples: Vec::new(),
            boxes: BTreeMap::new(),
        }
    }

    pub(super) fn sample(&mut self, x: u32, y: u32, color: [f64; 4], alpha: f64) {
        // Swash visits each texel of a glyph once. Retain that source sample,
        // before the native canvas blends it with earlier glyphs.
        let byte = |v: f64| (v * 255. + 0.5) as u8;
        let rgba =
            u32::from_le_bytes([byte(color[0]), byte(color[1]), byte(color[2]), byte(alpha)]);
        self.samples.push((x, y, rgba));
        let pixel = [x, y, x + 1, y + 1];
        self.bounds = Some(self.bounds.map_or(pixel, |bounds| union(bounds, pixel)));
    }

    fn flush(&mut self) {
        let Some(rect) = self.bounds.take() else {
            return;
        };
        self.boxes
            .entry(self.brush.glyph.indices[0])
            .and_modify(|bounds| *bounds = union(*bounds, rect))
            .or_insert(rect);
        let [l, t, r, b] = rect;
        let width = r - l;
        let mut texels = vec![0; (width * (b - t)) as usize];
        for (x, y, rgba) in self.samples.drain(..) {
            texels[((y - t) * width + x - l) as usize] = rgba;
        }
        self.spans.push(Span {
            binding: self.brush.binding,
            glyph: self.brush.glyph,
            intrinsic: self.brush.intrinsic,
            alpha: self.brush.alpha,
            palette: 0,
            rect: rect.map(|v| v as i32),
            texels,
        });
    }

    pub(super) fn finish(mut self, trim: u32) -> PaintRaster {
        self.flush();
        for span in &mut self.spans {
            if let Some(bounds) = self.boxes.get(&span.glyph.indices[0]) {
                span.glyph.ink = bounds.map(|v| v as f32);
                span.glyph.ink[1] -= trim as f32;
                span.glyph.ink[3] -= trim as f32;
            }
            span.rect[1] -= trim as i32;
            span.rect[3] -= trim as i32;
        }
        let spatial = self.spans.iter().any(|s| {
            s.binding
                .is_some_and(|b| self.text.spatial_units.contains(&b.unit))
        });
        let brushes = Self::palette(&mut self.spans, &self.text);
        let mut bindings: Vec<_> = self.spans.iter().filter_map(|s| s.binding).collect();
        bindings.sort_unstable_by_key(|b| (b.unit, b.inputs, b.clock, b.site, b.stroke_uv));
        bindings.dedup();
        PaintRaster {
            fixed_fills: self.text.fixed_fills.clone(),
            spatial,
            brushes,
            bindings,
            spans: self.spans,
            size: self.text.size,
        }
    }
    fn palette(spans: &mut [Span], text: &TextProgram) -> Vec<u32> {
        // Evaluate each distinct brush context once. Coverage is always applied by the span compositor.
        let mut brushes = Vec::new();
        let mut slots = HashMap::new();
        for (i, span) in spans.iter_mut().enumerate() {
            let reads = |units: &std::collections::BTreeSet<u32>| span.binding.is_some_and(|b| units.contains(&b.unit));
            let glyph = reads(&text.individual_units).then_some(span.glyph.indices[0]);
            let line = reads(&text.line_units).then_some(span.glyph.indices[2]);
            let key = (span.glyph.run, glyph, line, span.binding, span.alpha.to_bits());
            span.palette = *slots.entry(key).or_insert_with(|| {
                brushes.push(i as u32);
                (brushes.len() - 1) as u32
            });
        }
        brushes
    }
}

impl PaintRaster {
    pub fn heap_bytes(&self) -> usize {
        self.fixed_fills.descriptors.iter().map(|words| words.capacity() * 4).sum::<usize>()
            + self.brushes.capacity() * 4
            + self.bindings.capacity() * std::mem::size_of::<PathProgram>()
            + self.spans.capacity() * std::mem::size_of::<Span>()
            + self
                .spans
                .iter()
                .map(|s| s.texels.capacity() * 4)
                .sum::<usize>()
    }

    fn tiles(span: &Span, w: u32, h: u32) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
        let [l, t, r, b] = span.rect;
        if span.texels.is_empty() {
            return (0..0, 0..0);
        }
        let range = |lo: i32, hi: i32, extent: u32| {
            ((lo - 2).clamp(0, extent as i32) as u32 / 32)
                ..((hi + 2).clamp(0, extent as i32) as u32).div_ceil(32)
        };
        (range(l, r, w), range(t, b, h))
    }

    pub fn coverage_word_count(&self, w: u32, h: u32) -> usize {
        7 + 18 * self.spans.len() + self.fixed_fills.descriptors.iter().map(|w| w.len()).sum::<usize>()
            + self.brushes.len()
            + 2 * (w.div_ceil(32) * h.div_ceil(32)) as usize
            + self
                .spans
                .iter()
                .map(|s| {
                    let (xs, ys) = Self::tiles(s, w, h);
                    s.texels.len() + xs.len() * ys.len()
                })
                .sum::<usize>()
    }

    pub fn palette_words(&self) -> usize {
        1 + self.brushes.len() * 4
    }

    /// Each ordered record names the original source texels and the paint that shades them.
    /// The node's native display quad supplies placement and clamp-to-edge filtering.
    pub fn coverage_words(
        &self,
        width: u32,
        height: u32,
        local_rect: impl Fn([f32; 4]) -> [f32; 4],
    ) -> Vec<u32> {
        const STRIDE: usize = 18;
        let count = self.spans.len();
        let mut words = Vec::with_capacity(self.coverage_word_count(width, height));
        words.resize(7 + STRIDE * count, 0);
        words[0] = count as u32;
        let columns = width.div_ceil(32);
        let rows = height.div_ceil(32);
        let mut tiles = vec![Vec::new(); (columns * rows) as usize];
        words[5..7].copy_from_slice(&[width, height]);
        let fixed: Vec<_> = self.fixed_fills.descriptors.iter().map(|data| {
            let offset = words.len() as u32;
            words.extend_from_slice(data);
            offset
        }).collect();
        let mut header = 7;
        for (index, span) in self.spans.iter().enumerate() {
            let (xs, ys) = Self::tiles(span, width, height);
            for y in ys {
                for x in xs.clone() {
                    tiles[(y * columns + x) as usize].push(index as u32);
                }
            }
            let start = words.len() as u32;
            let [x, y, r, b] = span.rect;
            words.extend_from_slice(&span.texels);
            words[header..header + 4]
                .copy_from_slice(&local_rect(span.glyph.ink).map(f32::to_bits));
            words[header + 4..header + 8].copy_from_slice(&span.glyph.indices);
            words[header + 8..header + 12].copy_from_slice(&[
                span.binding.map_or(u32::MAX, |b| b.unit),
                span.binding.map_or(0, |b| b.inputs),
                span.glyph.run,
                start,
            ]);
            words[header + 12..header + 16].copy_from_slice(&[
                span.rect[0] as u32,
                span.rect[1] as u32,
                (r - x) as u32 | (((b - y) as u32) << 16),
                span.alpha.to_bits() | (u32::from(span.intrinsic) << 31),
            ]);
            words[header + 16] = span.palette;
            words[header + 17] = self.fixed_fills.by_run.get(span.glyph.run as usize).copied().flatten().map_or(0, |index| fixed[index]);
            header += STRIDE;
        }
        words[4] = words.len() as u32;
        words.extend_from_slice(&self.brushes);
        let table = words.len();
        words[1..4].copy_from_slice(&[columns, self.brushes.len() as u32, table as u32]);
        words.resize(table + 2 * tiles.len(), 0);
        for (i, tile) in tiles.into_iter().enumerate() {
            words[table + 2 * i] = words.len() as u32;
            words[table + 2 * i + 1] = tile.len() as u32;
            words.extend(tile);
        }
        words
    }
}
