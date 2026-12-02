//! Remove interior overlaps from the triangle stream of one stroke.
//! Rasterization can then apply the paint once per sample.
use crate::seams::TessellatedGeometry;

use super::memory;

type Point = [f64; 2];
type Triangle = [Point; 3];

#[derive(Clone, Copy)]
struct Vertex {
    position: Point,
    uv: Point,
}

fn cross(a: Point, b: Point, p: Point) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

struct Piece {
    triangle: Triangle,
    bounds: [f64; 4],
    winding: f64,
    order: usize,
}

impl Piece {
    fn new(order: usize, points: &[f32]) -> Option<Self> {
        let triangle = std::array::from_fn(|i| [points[2 * i] as f64, points[2 * i + 1] as f64]);
        let [a, b, c] = triangle;
        let area = cross(a, b, c);
        if area == 0.0 || !area.is_finite() {
            return None;
        }
        Some(Self {
            triangle,
            bounds: [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
            ],
            winding: area.signum(),
            order,
        })
    }

    fn separates(&self, other: &Self) -> bool {
        let t = self.triangle;
        (0..3).any(|i| {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            other
                .triangle
                .iter()
                .all(|&p| cross(a, b, p) * self.winding <= 0.0)
        })
    }
}

pub(crate) const WARNING: &str = "stroke retained with overlapping coverage";
const COMPLEX: &str = "overlapping stroke exceeds the coverage work budget";

/// Most strokes never overlap. Sweep the triangle boxes along the axis with
/// the lower projected occupancy. If a pair shares only an edge, the stroke
/// still takes the original strip route.
pub(super) fn resolve(geometry: &mut TessellatedGeometry) -> Result<(), &'static str> {
    let Some(first) = geometry.vertex_types.iter().position(|&t| t > 0.5) else {
        return Ok(());
    };
    let triangles = &geometry.positions[2 * first..];
    if triangles.len() < 12 {
        return Ok(());
    }
    let mut pieces = Vec::new();
    memory::reserve(&mut pieces, triangles.len() / 6)?;
    pieces.extend(
        triangles
            .chunks_exact(6)
            .enumerate()
            .filter_map(|(i, p)| Piece::new(i, p)),
    );
    let mut span = [0.0; 2];
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in &pieces {
        for a in 0..2 {
            span[a] += p.bounds[a + 2] - p.bounds[a];
            bounds[a] = bounds[a].min(p.bounds[a]);
            bounds[a + 2] = bounds[a + 2].max(p.bounds[a + 2]);
        }
    }
    let axis = usize::from(span[1] * (bounds[2] - bounds[0]) < span[0] * (bounds[3] - bounds[1]));
    let other = 1 - axis;
    let mut front = Vec::<(usize, usize)>::new();
    let mut work = 500_000 + pieces.len().saturating_mul(32);
    pieces.sort_unstable_by(|a, b| a.bounds[axis].total_cmp(&b.bounds[axis]));
    for (i, a) in pieces.iter().enumerate() {
        for b in &pieces[i + 1..] {
            if b.bounds[axis] >= a.bounds[axis + 2] {
                break;
            }
            work = work.checked_sub(1).ok_or(COMPLEX)?;
            if a.bounds[other] >= b.bounds[other + 2]
                || b.bounds[other] >= a.bounds[other + 2]
                || a.separates(b)
                || b.separates(a)
            {
                continue;
            }
            memory::reserve(&mut front, 1)?;
            front.push((a.order.min(b.order), a.order.max(b.order)));
        }
    }
    if front.is_empty() {
        return Ok(());
    }

    // Preserve the same painter order as separate paths. Subtract later
    // triangles from earlier triangles and interpolate their existing paint
    // coordinates on the cut edges. Covers remain disjoint at every sample.
    front.sort_unstable();
    let mut attributes = Vec::new();
    let parameterized = !geometry.stroke_uv.is_empty();
    let mut output = Vec::new();
    let mut hidden = front.as_slice();
    for (order, p) in triangles.chunks_exact(6).enumerate() {
        let Some(piece) = Piece::new(order, p) else {
            continue;
        };
        let mut remaining = vec![piece
            .triangle
            .iter()
            .enumerate()
            .map(|(i, &position)| {
                let index = 2 * first + 6 * order + 2 * i;
                let uv = if parameterized {
                    [
                        geometry.stroke_uv[index] as f64,
                        geometry.stroke_uv[index + 1] as f64,
                    ]
                } else {
                    [0.0; 2]
                };
                Vertex { position, uv }
            })
            .collect::<Vec<_>>()];
        while let Some(&(_, clip)) = hidden.first().filter(|&&(back, _)| back == order) {
            hidden = &hidden[1..];
            let clip = Piece::new(clip, &triangles[6 * clip..6 * clip + 6]).unwrap();
            let [a, b, c] = clip.triangle;
            let mut uncovered = Vec::new();
            for mut polygon in remaining {
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    work = work.checked_sub(polygon.len()).ok_or(COMPLEX)?;
                    let (inside, outside) = split(&polygon, |p| cross(a, b, p) * clip.winding);
                    if outside.len() >= 3 {
                        memory::reserve(&mut uncovered, 1)?;
                        uncovered.push(outside);
                    }
                    polygon = inside;
                    if polygon.len() < 3 {
                        break;
                    }
                }
            }
            remaining = uncovered;
        }

        for polygon in remaining {
            for pair in polygon[1..].windows(2) {
                let triangle = [polygon[0], pair[0], pair[1]];
                if output.len() / 2 >= u32::MAX as usize - first - 3 {
                    return Err(COMPLEX);
                }
                memory::reserve(&mut output, 6)?;
                if parameterized {
                    memory::reserve(&mut attributes, 6)?;
                }
                for v in triangle {
                    output.extend(v.position.map(|x| x as f32));
                    if parameterized {
                        attributes.extend(v.uv.map(|x| x as f32));
                    }
                }
            }
        }
    }
    let count = output.len() / 2;
    let position_growth = output.len().saturating_sub(triangles.len());
    let type_growth = (first + count).saturating_sub(geometry.vertex_types.len());
    // Reserve every replacement before mutating the original geometry.
    memory::reserve(&mut geometry.positions, position_growth)?;
    memory::reserve(&mut geometry.vertex_types, type_growth)?;
    if parameterized {
        let uv_growth = attributes
            .len()
            .saturating_sub(geometry.stroke_uv.len() - first * 2);
        memory::reserve(&mut geometry.stroke_uv, uv_growth)?;
        geometry.stroke_uv.truncate(first * 2);
        geometry.stroke_uv.extend(attributes);
    }
    geometry.positions.truncate(first * 2);
    geometry.positions.extend(output);
    geometry.vertex_types.resize(first + count, 1.0);
    geometry.vertex_count = (first + count) as u32;
    Ok(())
}

fn split(polygon: &[Vertex], distance: impl Fn(Point) -> f64) -> (Vec<Vertex>, Vec<Vertex>) {
    let (mut inside, mut outside) = (Vec::new(), Vec::new());
    let mut last = *polygon.last().unwrap();
    let mut d = distance(last.position);
    for &next in polygon {
        let e = distance(next.position);
        if (d < 0.0 && e > 0.0) || (d > 0.0 && e < 0.0) {
            let t = d / (d - e);
            let lerp = |a: Point, b: Point| std::array::from_fn(|i| a[i] + t * (b[i] - a[i]));
            let cut = Vertex {
                position: lerp(last.position, next.position),
                uv: lerp(last.uv, next.uv),
            };
            inside.push(cut);
            outside.push(cut);
        }
        if e >= 0.0 {
            inside.push(next);
        }
        if e <= 0.0 {
            outside.push(next);
        }
        last = next;
        d = e;
    }
    (inside, outside)
}
