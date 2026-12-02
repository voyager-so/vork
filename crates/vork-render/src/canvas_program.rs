//! CPU-side installation of the path paint table. One unit per Slang program,
//! one word range per material, and one time value per local clock domain.
use crate::{animation, disk_cache, programs};
use anyhow::{Context, Result};
use moda_scene::paint::PathProgram;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
    sync::Arc,
};
use vork_scene::v2;



#[derive(Default)]
pub(crate) struct Paints {
    pub program_at_inputs: BTreeMap<u32, String>,
    pub bindings: HashMap<String, PathProgram>,
    pub sources: Arc<[moda_engine::paint::PathProgramSource]>,
    pub image_names: Vec<String>,
    pub separate_glyphs: BTreeSet<String>,
    pub line_units: Arc<BTreeSet<u32>>,
    pub spatial_units: Arc<BTreeSet<u32>>,
    pub individual_units: Arc<BTreeSet<u32>>,
    defaults: Arc<[u32]>,
    animated: bool,
    clock: bool,
}

impl Paints {
    pub fn install(
        scene: &v2::Scene,
        base: &Path,
        names: BTreeSet<String>,
        plan: &mut animation::Plan,
    ) -> Result<Self> {
        if names.is_empty() {
            return Ok(Self::default());
        }
        let store = disk_cache::Store::host();
        let abi = programs::abi();
        let compiler = vork_slang::Compiler::discover().for_paint();
        let mut result = Self::default();
        let mut units = HashMap::new();
        let mut sources = Vec::new();
        let mut defaults = vec![0]; // slot zero supplies time to an untimed program
        let keyed = plan.material_inputs();
        let mut images = Vec::new();
        let mut slots = HashMap::new();
        for name in names {
            let material = scene
                .materials
                .get(&name)
                .with_context(|| format!("unknown path material {name:?}"))?;
            if !units.contains_key(&material.program) {
                let (source, origin) = programs::material_source(scene, base, &material.program)?;
                // Text can call several paints in one bitmap fragment. Give each compiled
                // Slang unit its own namespace, stable across draw order and input edits.
                let tag = format!("paint{}", blake3::hash(material.program.as_bytes()).to_hex());
                let key = blake3::hash(tag.as_bytes());
                let program = programs::cached_proof(
                    &store,
                    key,
                    &compiler,
                    &abi,
                    &source,
                    &origin,
                    |compiler| {
                        if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
                            eprintln!("canvas path Slang compile {:?}", material.program);
                        }
                        compiler.compile_paint(&abi, &source, &origin, &tag)
                    },
                )
                .with_context(|| {
                    format!("path material {name:?}, program {:?}", material.program)
                })?;
                let index = u32::try_from(sources.len())?;
                let module =
                    fragment_module(&program).with_context(|| format!("materials.{name}"))?;
                sources.push(module);
                units.insert(material.program.clone(), (index, program));
            }
            let (unit, program) = &units[&material.program];
            let inputs: BTreeMap<_, _> = material
                .inputs
                .iter()
                .map(|(k, v)| Ok((k.clone(), serde_json::to_value(v)?)))
                .collect::<Result<_>>()?;
            let mut words = program
                .inputs
                .pack(&inputs, |field, value| {
                    let image = value.get("image").and_then(|v| v.as_str())
                        .with_context(|| format!("paint input {field}: expected an image binding"))?;
                    if let Some(slot) = slots.get(image) { return Ok(*slot); }
                    let slot = u32::try_from(images.len())?;
                    slots.insert(image.to_owned(), slot);
                    images.push(image.to_owned());
                    Ok(slot)
                })
                .with_context(|| format!("materials.{name}.inputs"))?;
            let offset = defaults.len();
            if keyed.iter().any(|(m, _)| m == &name) {
                programs::bind_input_words(
                    plan,
                    &name,
                    &program.inputs,
                    &mut words,
                    offset,
                    0.,
                    false,
                )?;
                result.animated = true;
            }
            // The input offset also identifies the material for a shader diagnostic.
            if words.is_empty() { words.push(0); }
            result.program_at_inputs.insert(u32::try_from(offset)?, material.program.clone());
            defaults.extend(words);
            result.clock |= program.time;
            if program.line { Arc::make_mut(&mut result.line_units).insert(*unit); }
            if program.spatial { Arc::make_mut(&mut result.spatial_units).insert(*unit); }
            if program.separate_glyphs {
                result.separate_glyphs.insert(name.clone());
                Arc::make_mut(&mut result.individual_units).insert(*unit);
            }
            result.bindings.insert(
                name,
                PathProgram {
                    unit: *unit,
                    site: 0,
                    inputs: u32::try_from(offset)?,
                    clock: 0,
                    stroke_uv: program.stroke_uv,
                },
            );
        }
        for source in &mut sources { source.image_count = u32::try_from(images.len())?; }
        result.image_names = images;
        result.defaults = defaults.into();
        result.sources = sources.into();
        Ok(result)
    }

    pub fn clock_slot(&self, plan: &animation::Plan, i: usize) -> Result<u32> {
        Ok(if self.clock {
            u32::try_from(self.defaults.len() + plan.canvas_clock_domain(i))?
        } else {
            0
        })
    }

    pub fn sample(
        &self,
        plan: &animation::Plan,
        samples: &animation::Samples,
        scene: &vork_time::exact::Germ,
    ) -> Result<Arc<[u32]>> {
        if !self.animated && !self.clock {
            return Ok(self.defaults.clone());
        }
        let mut words = self.defaults.to_vec();
        if self.animated {
            for (binding, value) in plan.material_values(samples, 0.) {
                let value = programs::sample_words(value, binding);
                words[binding.slot..binding.slot + value.len()].copy_from_slice(&value);
            }
        }
        if self.clock {
            if plan.has_clocks() {
                for domain in &samples.clocks {
                    words.push(
                        domain
                            .as_ref()
                            .map(|t| t.numeric())
                            .transpose()?
                            .unwrap_or(0.)
                            .to_bits(),
                    );
                }
            } else {
                words.push(scene.numeric()?.to_bits());
            }
        }
        Ok(words.into())
    }
}

fn fragment_module(program: &vork_slang::PaintProgram) -> Result<moda_engine::paint::PathProgramSource> {
    let input_words = program.input_words.clone().unwrap_or_else(|| (0..program.inputs.words as u32).collect());
    let image_inputs = program.inputs.fields.iter().enumerate()
        .filter(|(_, f)| f.ty == vork_slang::Type::Image && input_words.contains(&(f.offset as u32)))
        .map(|(i, f)| ((i/32) as u32, 1u32 << (i%32), f.offset as u32)).collect();
    let source = moda_engine::paint::PathProgramSource {
        image_count: 1,
        time: program.time, input_words, image_inputs,
        entry: program.entry.clone(), wgsl: program.wgsl.clone(),
    };
    let module = source.body_module();
    let ir = wgpu::naga::front::wgsl::parse_str(&module)
        .map_err(|e| anyhow::anyhow!(e.emit_to_string(&module)))?;
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | wgpu::naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            | wgpu::naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING,
    )
    .validate(&ir)
    .with_context(|| "invalid path fragment")?;
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires pinned Slang"]
    fn example_fragments_validate_with_the_path_vertex_and_mask() -> Result<()> {
        let base =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/motion-graphics/path-paint");
        for file in ["cloth.slang", "ink.slang"] {
            let path = base.join(file);
            let source = std::fs::read_to_string(&path)?;
            let program = vork_slang::Compiler::discover().compile_paint(
                &programs::abi(),
                &source,
                &path,
                "path",
            )?;
            fragment_module(&program)?;
        }
        Ok(())
    }
}
