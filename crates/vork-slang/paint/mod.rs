//! A numeric fragment stage over an existing canvas path. Only code and the
//! reflected word layout enter this artifact. Every material supplies its own
//! base in the input table.
use super::*;

#[derive(Debug, Serialize, Deserialize)]
pub struct PaintProgram {
    pub wgsl: String,
    pub entry: String,
    pub inputs: InputLayout,
    pub stroke_uv: bool,
    pub time: bool,
    pub separate_glyphs: bool,
    pub spatial: bool,
    pub line: bool,
    pub input_words: Option<Vec<u32>>,
    pub dependencies: Vec<PathBuf>,
}

impl Compiler {
    /// Scope the authored program and its resolved imports to the canvas paint ABI.
    pub fn for_paint(mut self) -> Self {
        self.stage_module = Some(("canvas_paint", include_str!("canvas_paint.slang")));
        self
    }

    pub fn compile_paint(
        &self,
        abi: &Abi,
        source: &str,
        origin: &Path,
        tag: &str,
    ) -> Result<PaintProgram> {
        if self.stage_module.is_none() {
            return self.clone().for_paint().compile_paint(abi, source, origin, tag);
        }
        let compiled = self.compile_with_capacity(abi, source, origin, tag, None, false, true, false, None, |inputs, declarations| {
            ensure!(declarations.contains("paint"), "path paint requires float4 paint(PaintContext, Inputs)");
            for field in &inputs.fields {
                ensure!(matches!(field.ty, Type::Float | Type::Int | Type::Uint | Type::Vector(_) | Type::Image)
                    && field.enumeration.is_none(), "paint input {}: expected a number, vector or Image", field.name);
            }
            let decode = inputs.slang_decode();
            Ok(format!(r#"[shader("compute")][numthreads(1,1,1)] void vork_entry() {{}}
export float4 vork_paint_{tag}(float2 position, float2 uv, float2 strokeUV, float time, uint base, float4 box, uint glyph, uint count, uint line, uint inLine, uint run, float2 glyphUV) {{
    {decode}
    return paint(PaintContext(position, uv, strokeUV, time, box, glyphUV, glyph, count, line, inLine, run), inputs);
}}"#))
        })?;
        let entry = format!("vork_paint_{tag}_0_{tag}");
        let reads = effects::paint_reads(&compiled.output.wgsl, &entry)?;
        Ok(PaintProgram {
            entry,
            wgsl: compiled.output.wgsl,
            inputs: compiled.inputs,
            stroke_uv: reads.stroke,
            time: reads.time,
            separate_glyphs: reads.individual,
            spatial: reads.spatial,
            line: reads.line,
            input_words: reads.words,
            dependencies: compiled.output.dependencies,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires pinned Slang"]
    fn text_reads_preserve_ligatures_until_individual_graphemes_are_addressed() -> Result<()> {
        let compiler = Compiler::discover().for_paint();
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        for (expression, split, spatial) in [
            ("sample(i.plate, c.uv, c)", false, true),
            ("float4(sample(i.plate, c.uv, c).a)", false, true),
            ("float4(c.line_index + c.glyph_count + c.run_index)", false, false),
            ("float4(c.glyph_index)", true, false),
            ("float4(c.index_in_line)", true, false),
            ("float4(c.glyph_uv, 0., 1.)", true, true),
        ] {
            let source = format!("struct Inputs {{ Image plate; }}; float4 paint(PaintContext c, Inputs i) {{ return {expression}; }}");
            let p = compiler.compile_paint(&abi, &source, Path::new("type.slang"), "text")?;
            assert_eq!((p.separate_glyphs, p.spatial), (split, spatial), "{expression}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn paint_context_is_scoped_to_paint_including_imported_helpers() -> Result<()> {
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let compiler = Compiler::discover();
        let dir = Workspace::new()?;
        let origin = dir.0.join("ink.slang");
        fs::write(
            dir.0.join("ink_helper.slang"),
            "import vork; public float across(PaintContext c) { return c.stroke_uv.y; }",
        )?;
        let source = "import ink_helper; struct Inputs {}; float4 paint(PaintContext c, Inputs i) { return float4(across(c)); }";
        let ordinary = compiler.reflect_inputs(&abi, source, &origin).unwrap_err();
        assert!(format!("{ordinary:#}").contains("PaintContext"));
        let paint = compiler.for_paint();
        let prepared = paint.prepare_program(&abi, source, &origin)?;
        let (program, receipt) = prepared
            .compiler()
            .capture_inputs(|c| c.compile_paint(&abi, source, &origin, "ink"))?;
        receipt.verify_proof(&prepared.receipt())?;
        assert!(program.stroke_uv);
        assert!(!program.time);
        assert!(
            program
                .dependencies
                .contains(&dir.0.join("ink_helper.slang"))
        );
        Ok(())
    }

}
