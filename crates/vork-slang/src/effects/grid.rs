//! Symbolic propagation for density times a constant. A raw sample becomes
//! density only after max(sample, 0). Reject shifted coordinates, products
//! of samples, mixed slots and additive offsets.
use super::{Evaluation, Value, evaluate_function, exact_f32, normal_f32};
use naga::BinaryOperator as Op;
use std::cell::RefCell;

pub(super) fn binary(op: Op, a: Value, b: Value) -> Value {
    use Value::*;
    match (a, b) {
        (Parts(a), Parts(b)) if a.len() == b.len() => Value::parts(
            a.into_iter()
                .zip(b)
                .map(|(x, y)| binary(op, x, y))
                .collect(),
        ),
        (Parts(_), Parts(_)) => Unknown,
        (Parts(a), b) => Value::parts(a.into_iter().map(|x| binary(op, x, b.clone())).collect()),
        (a, Parts(b)) => Value::parts(b.into_iter().map(|y| binary(op, a.clone(), y)).collect()),
        (Density(slot, k), Number(v)) | (Number(v), Density(slot, k)) if op == Op::Multiply => {
            if v == 0. {
                Number(0.)
            } else {
                Density(slot, k * v)
            }
        }
        (Density(s, x), Density(t, y)) if s == t && matches!(op, Op::Add | Op::Subtract) => {
            Density(s, if op == Op::Add { x + y } else { x - y })
        }
        (Number(x), Number(y)) => exact_f32(op, x, y),
        _ => Unknown,
    }
}

pub(super) fn saturate(v: Value) -> Value {
    match v {
        Value::RawGrid(slot) => Value::Density((slot, true), 1.),
        Value::Parts(p) => Value::parts(p.into_iter().map(saturate).collect()),
        Value::Number(n) if normal_f32(n) => Value::Number(n.clamp(0., 1.)),
        _ => Value::Unknown,
    }
}

pub(crate) fn prove(
    module: &naga::Module,
    entry: &str,
    words: &[Option<u32>],
) -> Option<(usize, [f32; 3], bool, bool)> {
    use Value::*;
    let (_, function) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(entry))?;
    let evaluation = Evaluation {
        module,
        grid: true,
        types: RefCell::default(),
        places: RefCell::default(),
        front_facing: None,
        partition: None,
        calls: RefCell::default(),
        sampling: RefCell::default(),
    };
    let (m, _) = evaluate_function(
        &evaluation,
        function,
        &[GridPosition, Unknown, Integer(0), Unknown, Unknown],
        0,
        false,
        Some(words.into()),
        None,
        false,
        false,
        None,
        None,
        None,
        false,
        None,
    );
    let Parts(fields) = &m else { return None };
    if fields.len() < 3 {
        return None;
    }
    let mut slot = None;
    let mut extinction = [0.; 3];
    for component in fields.iter().take(2) {
        for (i, out) in extinction.iter_mut().enumerate() {
            match component.part(i) {
                Number(0.) => {}
                Density(s, k) if k >= 0. && (k as f32).is_finite() => {
                    if *slot.get_or_insert(s) != s {
                        return None;
                    }
                    *out += k as f32;
                }
                _ => return None,
            }
        }
    }
    if extinction.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (slot, saturate) = slot?;
    Some((slot, extinction, saturate, !fields[2].is_zero()))
}

#[cfg(test)]
mod tests {
    use super::{Op, Value, binary};
    use crate::{Abi, Compiler};
    use anyhow::Result;
    use std::path::Path;

    #[test]
    fn reject_nonlinear_and_mixed_density() {
        use Value::*;
        let capped = super::saturate(RawGrid(0));
        assert_eq!(capped, Density((0, true), 1.));
        let d = Density((0, false), 1.);
        assert_eq!(binary(Op::Add, d.clone(), capped), Unknown);
        assert_eq!(binary(Op::Multiply, d.clone(), d.clone()), Unknown);
        assert_eq!(binary(Op::Add, d.clone(), Density((1, false), 1.)), Unknown);
        assert_eq!(binary(Op::Add, d.clone(), Number(1.)), Unknown);
        assert_eq!(binary(Op::Multiply, d.clone(), Number(0.)), Number(0.));
        assert_eq!(binary(Op::Multiply, d, Number(4.)), Density((0, false), 4.));
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn prove_only_linear_density_at_the_local_position() -> Result<()> {
        let abi = Abi::openpbr(0);
        for (index, (position, expression, expected)) in [
            ("c.position", "d", true),
            ("c.position", "saturate(sample_grid(i.field, c.position))*4.", true),
            ("c.position", "d*d", false),
            ("c.position", "d+1.", false),
            ("c.world_position", "d", false),
            ("c.position.yzx", "d", false),
        ]
        .into_iter()
        .enumerate()
        {
            let source = format!(
                "import std.grid;
                struct Inputs {{ FloatGrid field; }};
                MediumCoefficients medium(MediumContext c, Inputs i) {{
                    float d = max(0., sample_grid(i.field, {position}))*4.;
                    MediumCoefficients m = {{}};
                    m.scattering = ({expression})*float3(.25,.5,.75);
                    m.absorption = ({expression})-m.scattering;
                    return m;
                }}"
            );
            let p = Compiler::discover().compile_medium(
                &abi,
                &source,
                Path::new("density.slang"),
                &format!("linear{index}"),
            )?;
            let eval = p.bounds_evaluator(&abi)?;
            let mut words = vec![Some(128); p.inputs.words];
            words[0] = Some(1);
            let result = eval.grid_extinction(&words);
            assert_eq!(
                result,
                expected.then_some((128, [4.; 3], expression.starts_with("saturate"), false)),
                "{position} {expression}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn installed_color_and_strength() -> Result<()> {
        let abi = Abi::openpbr(0);
        let source = "import std.grid;
            struct Inputs { FloatGrid field; float strength; float3 color; float3 glow; };
            MediumCoefficients medium(MediumContext c, Inputs i) {
                float d = max(0., sample_grid(i.field,c.position))*i.strength;
                MediumCoefficients m = {};
                m.scattering=d*saturate(i.color);
                m.absorption=d-m.scattering;
                m.emission=i.glow*d;
                return m;
            }";
        let p = Compiler::discover().compile_medium(
            &abi,
            source,
            Path::new("color.slang"),
            "colorgrid",
        )?;
        let eval = p.bounds_evaluator(&abi)?;
        let mut words = vec![Some(0); p.inputs.words];
        words[0] = Some(15);
        let field = |name: &str| {
            p.inputs
                .fields
                .iter()
                .find(|f| f.name == name)
                .unwrap()
                .offset
        };
        words[field("field")] = Some(192);
        words[field("strength")] = Some(4f32.to_bits());
        words[field("color")..field("color") + 3].fill(Some(0.5f32.to_bits()));
        assert_eq!(eval.grid_extinction(&words), Some((192, [4.; 3], false, false)));
        words[field("glow")] = Some(1f32.to_bits());
        assert_eq!(eval.grid_extinction(&words), Some((192, [4.; 3], false, true)));
        words[field("strength")] = None;
        assert_eq!(eval.grid_extinction(&words), None);
        Ok(())
    }
}
