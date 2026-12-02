//! Bitmap material fragments run on source texels. Transform each native
//! gradient by the inverse texel-to-picture Jacobian, including rotation.
use super::PathProgramSource;
use anyhow::{Context, Result};
use std::fmt::Write;
use wgpu::naga::{self, DerivativeAxis, Expression, TypeInner};

impl PathProgramSource {
    pub(crate) fn bitmap_library(&self) -> Result<String> {
        let mut library = self.library();
        let Some((module, prefix)) = self.derivative_module()? else {
            return Ok(library);
        };
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .context("validating bitmap paint derivatives")?;
        let mut edits = Vec::new();
        for (handle, f) in module.functions.iter() {
            for (e, expr) in f.expressions.iter() {
                let Expression::Derivative { axis, .. } = expr else {
                    continue;
                };
                let range = f
                    .expressions
                    .get_span(e)
                    .to_range()
                    .context("missing derivative range")?;
                let range = range.start - prefix..range.end - prefix;
                let builtin = &self.wgsl[range.clone()];
                let suffix = builtin
                    .trim_start_matches("dpdx")
                    .trim_start_matches("dpdy")
                    .trim_start_matches("fwidth");
                let ty = match info[handle][e].ty.inner_with(&module.types) {
                    TypeInner::Scalar(_) => "f32",
                    TypeInner::Vector { size, .. } => {
                        ["", "", "vec2f", "vec3f", "vec4f"][*size as usize]
                    }
                    _ => anyhow::bail!("unexpected derivative type"),
                };
                let result = match axis {
                    DerivativeAxis::X => "x",
                    DerivativeAxis::Y => "y",
                    DerivativeAxis::Width => "abs(x)+abs(y)",
                };
                let name = format!("bitmapDerivative{}", edits.len());
                writeln!(
                    library,
                    "fn {name}(v:{ty})->{ty} {{ let d=emoji.ink;
                    let u=dpdx{suffix}(v); let w=dpdy{suffix}(v);
                    let x=select({ty}(0),u*d.x,d.x!=0.)+select({ty}(0),w*d.y,d.y!=0.);
                    let y=select({ty}(0),u*d.z,d.z!=0.)+select({ty}(0),w*d.w,d.w!=0.); return {result}; }}"
                )?;
                edits.push((range, name));
            }
        }
        edits.sort_by_key(|(range, _)| std::cmp::Reverse(range.start));
        for (range, name) in edits {
            library.replace_range(range, &name);
        }
        Ok(library)
    }
}
