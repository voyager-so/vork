//! Select the picture-grid evaluator only for Slang units that emit a derivative.
use super::PathProgramSource;
use anyhow::Result;
use wgpu::naga;

impl PathProgramSource {
    pub(super) fn derivative_module(&self) -> Result<Option<(naga::Module, usize)>> {
        if !["dpdx", "dpdy", "fwidth"].iter().any(|op| self.wgsl.contains(op)) { return Ok(None); }
        let externs = "fn vork_material_word(i:u32)->u32{return i;}\nfn vork_sample_image(s:u32,u:vec2f,x:vec2f,y:vec2f)->vec4f{return vec4f(1); }\n";
        let source = format!("{externs}{}", self.wgsl);
        let module = naga::front::wgsl::parse_str(&source)
            .map_err(|error| anyhow::anyhow!(error.emit_to_string(&source)))?;
        let uses = module.functions.iter().any(|(_, f)| f.expressions.iter()
            .any(|(_, e)| matches!(e, naga::Expression::Derivative { .. })));
        Ok(uses.then_some((module, externs.len())))
    }

    pub(super) fn grid_library(&self, uses_derivatives: bool) -> String {
        format!("{}\nconst pathPaintUsesDerivatives = {uses_derivatives};\n{}", self.library(), include_str!("picture-grid.wgsl"))
    }

    pub(crate) fn mask_library(&self) -> Result<String> {
        Ok(self.grid_library(self.derivative_module()?.is_some()))
    }

}
