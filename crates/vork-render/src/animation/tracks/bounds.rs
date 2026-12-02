//! Enclose the numeric material samples written by the animation plan.
use super::*;
use std::collections::BTreeMap;
use vork_slang::{MediumInputRange, Type};

type Range = [f32; 2];

fn hull([a, b]: Range, [c, d]: Range) -> Range {
    [a.min(c), b.max(d)]
}

fn rounded(lo: f64, hi: f64, scale: f64, operations: f64) -> Option<Range> {
    // Bound accumulated roundoff by the absolute sum of the contributing
    // terms, including cancellation and gradual underflow.
    let error = operations * (f64::from(f32::EPSILON) * scale + f64::from(f32::MIN_POSITIVE));
    let result = [
        ((lo - error) as f32).next_down(),
        ((hi + error) as f32).next_up(),
    ];
    result.into_iter().all(f32::is_finite).then_some(result)
}

impl Curve {
    fn component_range(&self, component: usize, time: Range) -> Option<Range> {
        debug_assert!(!self.rotation);
        let cubic = self.interpolation == Interpolation::Cubic;
        let stride = self.width * if cubic { 3 } else { 1 };
        let key = |i, part| self.values[i * stride + part * self.width + component];
        let start = self
            .times
            .partition_point(|&t| t <= time[0])
            .saturating_sub(1);
        let end = self
            .times
            .partition_point(|&t| t <= time[1])
            .min(self.times.len() - 1);
        let first = key(start, usize::from(cubic));

        if self.interpolation == Interpolation::Step {
            let last = self
                .times
                .partition_point(|&t| t <= time[1])
                .saturating_sub(1);
            return Some(
                (start..=last)
                    .map(|i| key(i, 0))
                    .fold([first; 2], |r, v| hull(r, [v; 2])),
            );
        }
        if start == end {
            return Some([first; 2]);
        }

        let mut result = None;
        for i in start..end {
            // Use the sampler's f32 fraction, whose operations are monotone
            // in time for a fixed positive, finite segment duration.
            let dt = self.times[i + 1] - self.times[i];
            if !dt.is_finite() {
                return None;
            }
            let u0 = f64::from(key_fraction(time[0], self.times[i], dt));
            let u1 = f64::from(key_fraction(time[1], self.times[i], dt));
            let a = f64::from(key(i, usize::from(cubic)));
            let b = f64::from(key(i + 1, usize::from(cubic)));
            let range = if u0 == u1 && u0 == 0. {
                [a as f32; 2]
            } else if u0 == u1 && u0 == 1. {
                [b as f32; 2]
            } else if cubic {
                cubic_range(
                    a,
                    b,
                    f64::from(dt),
                    f64::from(key(i, 2)),
                    f64::from(key(i + 1, 0)),
                    u0,
                    u1,
                )?
            } else {
                let lerp = |u| a * (1. - u) + b * u;
                let v0: f64 = lerp(u0);
                let v1 = lerp(u1);
                rounded(v0.min(v1), v0.max(v1), a.abs() + b.abs(), 4.)?
            };
            result = Some(result.map_or(range, |r| hull(r, range)));
        }
        // At a key the sampler switches segments. Include that exact value
        // when the key is inside the window (including the held tail).
        if self.times[end] <= time[1] {
            result = result.map(|range| hull(range, [key(end, usize::from(cubic)); 2]));
        }
        result
    }
}

fn cubic_range(
    a: f64,
    b: f64,
    dt: f64,
    outgoing: f64,
    incoming: f64,
    u0: f64,
    u1: f64,
) -> Option<Range> {
    let m = dt * outgoing;
    let n = dt * incoming;
    // The sampler evaluates the Hermite basis in f32. Its largest basis
    // intermediates have magnitude <= 5, and all weighted intermediates
    // together are bounded by 8 times this sum before rounding.
    let scale = a.abs() + b.abs() + m.abs() + n.abs();
    if 8. * (scale + dt) > f64::from(f32::MAX) {
        return None;
    }
    let c = 3. * (b - a) - 2. * m - n;
    let d = 2. * (a - b) + m + n;
    let value = |u: f64| ((d * u + c) * u + m) * u + a;
    let mut lo = value(u0).min(value(u1));
    let mut hi = value(u0).max(value(u1));
    // Interior extrema solve 3d*u² + 2c*u + m = 0. Use the form
    // that avoids subtracting nearly equal terms to find the second root.
    let include = |u: f64, lo: &mut f64, hi: &mut f64| {
        if u0 <= u && u <= u1 {
            let v = value(u);
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    };
    let slope = 2. * c;
    if d == 0. {
        include(-m / slope, &mut lo, &mut hi);
    } else {
        let discriminant = slope * slope - 12. * d * m;
        if discriminant >= 0. {
            let q = -0.5 * (slope + discriminant.sqrt().copysign(slope));
            include(q / (3. * d), &mut lo, &mut hi);
            include(if q == 0. { 0. } else { m / q }, &mut lo, &mut hi);
        }
    }
    rounded(
        lo,
        hi,
        scale + f64::from(f32::MIN_POSITIVE) * (outgoing.abs() + incoming.abs()),
        64.,
    )
}

fn blend_range(base: Range, value: Range, weight: Range, additive: bool) -> Option<Range> {
    if weight == [0.; 2] {
        return Some(base);
    }
    if base[0] == base[1] || additive {
        // For a fixed base (or an additive layer), the ordered f32 operations
        // are monotone in each operand with the others held fixed.
        let mut result = [f32::INFINITY, f32::NEG_INFINITY];
        for b in base {
            for v in value {
                for w in weight {
                    let v = blend_scalar(b, v, w, additive);
                    if !v.is_finite() {
                        return None;
                    }
                    result = hull(result, [v; 2]);
                }
            }
        }
        return Some(result);
    }
    // Replace uses b+w*(v-b). Tighten the real affine form at the corners,
    // then allow for the three f32 roundings in the sampler.
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut scale: f64 = 0.;
    for b in base.map(f64::from) {
        for v in value.map(f64::from) {
            for w in weight.map(f64::from) {
                let sample = b + w * (v - b);
                lo = lo.min(sample);
                hi = hi.max(sample);
                scale = scale.max(b.abs() + (v.abs() + b.abs()) * w.abs().max(1.));
            }
        }
    }
    if 2. * scale > f64::from(f32::MAX) {
        return None;
    }
    rounded(lo, hi, scale, 4.)
}

fn local_domain(
    layer: &CompiledLayer,
    time: Range,
    exact_step: bool,
    offset: f32,
) -> Option<Range> {
    let all_keys = [f32::NEG_INFINITY, f32::INFINITY];
    if layer.owner_node.is_some() {
        // The node clock may be absent or may visit the full authored span.
        return Some(all_keys);
    }
    if exact_step
        && (layer.source.looping
            || offset != 0.
            || layer.source.offset != 0.
            || layer.source.speed != 1.)
    {
        return Some(all_keys);
    }
    let affine = time.map(|t| layer.source.offset + (t + offset) * layer.source.speed);
    if !affine.into_iter().all(f32::is_finite) {
        return None;
    }
    let local = [affine[0].min(affine[1]), affine[0].max(affine[1])];
    if let Some((a, b)) = layer.span.filter(|(a, b)| layer.source.looping && b > a) {
        let period = b - a;
        let offsets = local.map(|t| t - a);
        if !period.is_finite() || !offsets.into_iter().all(f32::is_finite) {
            return None;
        }
        if offsets[0] < 0. || offsets[1] >= period {
            return Some(all_keys);
        }
        // No wrap in the first cycle. Enclose the actual f32 remapping.
        return Some(local.map(|t| layer.looped(t)));
    }
    // Identity step clocks compare exact author times. Include neighbouring
    // f32 times to cover the projections of both the key and the request.
    Some(if exact_step {
        [local[0].next_down(), local[1].next_up()]
    } else {
        local
    })
}

impl Plan {
    pub(crate) fn medium_input_ranges(
        &self,
        slots: std::ops::Range<usize>,
        time: Range,
        offset: f32,
    ) -> BTreeMap<usize, MediumInputRange> {
        let mut values: BTreeMap<_, _> = self
            .material_bindings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.offset == offset && slots.contains(&b.slot))
            .filter_map(|(i, b)| {
                let Sample::Numeric(default) = &b.default else {
                    return None;
                };
                Some((
                    i,
                    default
                        .iter()
                        .map(|&v| v.is_finite().then_some([v; 2]))
                        .collect::<Vec<_>>(),
                ))
            })
            .collect();
        if values.is_empty() {
            return BTreeMap::new();
        }
        let mut weights: Vec<_> = self
            .layers
            .iter()
            .map(|l| Some([l.source.weight; 2]))
            .collect();
        for (index, layer) in self.layers.iter().enumerate() {
            let weight = weights[index];
            if weight == Some([0.; 2]) {
                continue;
            }
            let additive = matches!(layer.source.blend, v2::Blend::Add);
            for track in &layer.tracks {
                let Channel::Numeric(curve) = &track.channel else {
                    continue;
                };
                let domain = local_domain(layer, time, track.discrete_keys.is_some(), offset);
                let blend = |base: Option<Range>, component| {
                    let base = base?;
                    let range = blend_range(
                        base,
                        curve.component_range(component, domain?)?,
                        weight?,
                        additive,
                    )?;
                    Some(if layer.owner_node.is_some() {
                        hull(base, range)
                    } else {
                        range
                    })
                };
                for &target in track.material_targets.iter().flatten() {
                    if let Some(values) = values.get_mut(&target) {
                        for (k, value) in values.iter_mut().enumerate() {
                            *value = blend(*value, k);
                        }
                    }
                }
                if let Some(target) = track.weight_target {
                    weights[target] = blend(weights[target], 0);
                }
            }
        }
        values
            .into_iter()
            .flat_map(|(i, values)| {
                let binding = &self.material_bindings[i];
                values
                    .into_iter()
                    .enumerate()
                    .filter_map(move |(k, value)| {
                        let value = value?;
                        let range = match binding.storage? {
                            Type::Float | Type::Vector(_) => MediumInputRange::Float(value),
                            Type::Int => MediumInputRange::Int(value.map(|x| x as i32)),
                            Type::Uint => MediumInputRange::Uint(value.map(|x| x as u32)),
                            _ => return None,
                        };
                        Some((binding.slot + k - slots.start, range))
                    })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn curve_bounds_contain_samples_and_clip_to_the_time_window() -> Result<()> {
        for (interpolation, keys, expected) in [
            ("STEP", json!([[0, 0], [1, 2], [2, 1000]]), [0., 2.]),
            ("LINEAR", json!([[0, 0], [1, 4], [2, 1000]]), [1., 3.]),
            (
                "CUBICSPLINE",
                json!([[0, 0, 0, 8], [1, 0, -8, 0], [2, 1000]]),
                [1.5, 2.],
            ),
        ] {
            let track: v2::Track = v2::from_test_value(json!({
                "path":["materials","fog","inputs","density"], "interpolation":interpolation, "keys":keys
            }))?;
            let v2::Values::Inline(values) = &track.values else {
                unreachable!()
            };
            let curve = Curve::authored(&track, false, vec![0., 1., 2.], values)?;
            let time = if interpolation == "STEP" {
                [0.25, 1.25]
            } else {
                [0.25, 0.75]
            };
            let [lo, hi] = curve.component_range(0, time).unwrap();
            assert!(
                lo <= expected[0] && hi >= expected[1],
                "{interpolation}: [{lo}, {hi}]"
            );
            assert!(
                lo > expected[0] - 0.001 && hi < expected[1] + 0.001,
                "{interpolation}: [{lo}, {hi}]"
            );
            let mut sampled = Vec::new();
            for step in 0..=1000 {
                curve.sample(
                    time[0] + (time[1] - time[0]) * (step as f32 / 1000.),
                    &mut sampled,
                );
                assert!(
                    (lo..=hi).contains(&sampled[0]),
                    "{interpolation}: {}",
                    sampled[0]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn material_ranges_follow_layer_weights_and_shifted_copies() -> Result<()> {
        let target = ("fog".to_owned(), "density".to_owned());
        let scene = crate::test_scene(
            json!({
                "version":2,"render":{"resolution":[4,4],"duration":1},
                "nodes":[{"type":"camera"}],
                "programs":{"fog":{"source":"struct Inputs {float density;};"}},
                "materials":{"fog":{"program":"fog","inputs":{"density":0.}}},
                "animation":[
                    {"tracks":[{"path":["materials","fog","inputs","density"],"keys":[[0,0],[1,2],[2,4],[3,1000]]}]},
                    {"blend":"combine","weight":0.5,"tracks":[{"path":["materials","fog","inputs","density"],"keys":[[0,4],[2,8]]}]}
                ]
            }),
            std::path::Path::new("."),
        )?;
        let mut plan = Plan::compile(&scene, std::path::Path::new("."))?;
        plan.bind_material(
            &target,
            [0., 1.]
                .into_iter()
                .enumerate()
                .map(|(slot, offset)| MaterialBinding {
                    slot,
                    offset,
                    parameter: 0,
                    storage: Some(Type::Float),
                    enum_tokens: None,
                    default: Sample::numeric(vec![0.]),
                })
                .collect(),
        )?;
        for (slot, offset, expected) in [(0, 0., [2., 5.]), (1, 1., [5., 8.])] {
            let MediumInputRange::Float([lo, hi]) =
                plan.medium_input_ranges(slot..slot + 1, [0., 1.], offset)[&0]
            else {
                unreachable!()
            };
            assert!(
                lo <= expected[0] && hi >= expected[1] && hi < expected[1] + 0.001,
                "[{lo}, {hi}]"
            );
            let mut samples = plan.samples();
            for step in 0..=100 {
                plan.sample_material_offset(step as f32 / 100., offset, &mut samples);
                let Sample::Numeric(value) =
                    plan.material_values(&samples, offset).next().unwrap().1
                else {
                    unreachable!()
                };
                assert!((lo..=hi).contains(&value[0]));
            }
        }
        Ok(())
    }
}
