//! Composite bitmap text paints on the native source-texel grid. The result belongs
//! to one prepared frame and its material inputs. The ordinary quad filters it.
use super::*;

type Raster = moda_text::degraded::DegradedRaster;
type Binding = moda_text::ops::PathProgram;
pub(super) type BitmapKey = (usize, [u32; 4], [u32; 4]);

#[derive(Clone)]
pub(super) struct Publication {
    raster: std::sync::Weak<Raster>,
    group: Arc<wgpu::BindGroup>,
}

pub(super) type Publications = ByteLruCache<BitmapKey, Publication>;

impl TextDraw {
    pub fn invalidate_bitmaps(&self, changed: impl Fn(&Binding) -> bool) {
        self.publications.borrow_mut().retain(|entry| {
            entry.raster.upgrade().is_some_and(|r| {
                r.paint
                    .as_ref()
                    .is_some_and(|p| !p.bindings.iter().any(&changed))
            })
        });
    }

    pub(super) fn published_bitmap(
        &self,
        key: BitmapKey,
    ) -> Option<Arc<wgpu::BindGroup>> {
        // The weak owner keeps the allocation's address unique without pinning CPU texels.
        self.publications
            .borrow_mut()
            .get(&key)
            .map(|p| p.group)
    }

    pub(super) fn keep_bitmap(
        &self,
        raster: &Arc<Raster>,
        key: BitmapKey,
        group: Arc<wgpu::BindGroup>,
        bytes: u64,
    ) {
        self.publications.borrow_mut().insert(
            key,
            Publication {
                raster: Arc::downgrade(raster),
                group,
            },
            bytes,
        );
    }

    pub(super) fn bitmap_draw_module(
        &self,
        raster: &Raster,
    ) -> Result<String> {
        let native = if raster.working_half { "text-raster" } else { "text-emoji" };
        let Some(paint) = raster.paint.as_deref() else {
            return Ok(native.into());
        };
        if paint.bindings.is_empty() && paint.fixed_fills.descriptors.is_empty() {
            return Ok(native.into());
        }
        let mut units: Vec<_> = paint.bindings.iter().map(|b| b.unit).collect();
        units.sort_unstable();
        units.dedup();
        let image_count = paint.fixed_fills.frames.len();
        let mut programs = self.bitmap_programs.borrow_mut();
        if let Some(slot) = programs
            .iter()
            .position(|p| p.as_ref().is_some_and(|p| p.units == units && p.image_count == image_count))
        {
            return Ok(format!("text-bitmap/{slot}"));
        }
        let sources = self.programs.borrow();
        let library = if units.is_empty() { "".into() } else {
            let link = sources.bitmap_library.as_ref().context("missing bitmap paint linker")?;
            link(&units)?.into()
        };
        let program = Some(BitmapProgram {
            image_count,
            units,
            library,
            publish: None,
        });
        let slot = programs
            .iter()
            .position(Option::is_none)
            .unwrap_or(programs.len());
        if slot == programs.len() {
            programs.push(program);
        } else {
            programs[slot] = program;
        }
        Ok(format!("text-bitmap/{slot}"))
    }

    fn bitmap_pipeline(
        &self,
        gpu: &GpuContext,
        module_id: &str,
    ) -> Result<Vec<wgpu::RenderPipeline>> {
        let (_, slot) = text_program_unit(module_id).context("missing bitmap program slot")?;
        let mut programs = self.bitmap_programs.borrow_mut();
        let program = programs[slot].as_mut().context("missing bitmap program")?;
        if let Some(pipeline) = &program.publish {
            return Ok(pipeline.clone());
        }
        // The fixed brushes and material inputs occupy the same fragment stage.
        let material_images = if program.units.is_empty() { 0 } else {
            self.programs.borrow().material_image_count as usize
        };
        let count = material_images + program.image_count;
        // Publication uniform, palette and brush words, plus three material buffers.
        crate::device::PaintFragment { textures: 0, buffers: if program.units.is_empty() { 3 } else { 6 } }
            .check(&gpu.device, u32::try_from(count)?, "bitmap glyph paint across its brushes and materials")?;
        let base = moda_shaders::module_source("text-emoji").context("missing text quad")?;
        let wgsl = text_program_shader(base.source, &program.library, "text-bitmap", false, program.image_count);
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Native text bitmap"),
                source: wgpu::ShaderSource::Wgsl(moda_shaders::working_color::specialize(
                    self.working.as_ref(),
                    wgsl.into(),
                )),
            });
        let inputs = self.program_layout.borrow();
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Native text bitmap"),
                bind_group_layouts: &[
                    Some(&self.layouts.bitmap_publish_bgl),
                    Some(&self.brush_layout(&gpu.device, program.image_count)?),
                    inputs.as_ref().filter(|_| !program.units.is_empty()),
                ],
                ..Default::default()
            });
        let pipeline: Vec<_> = ["fsPalette", "fsBitmap"].into_iter().map(|entry| {
            let targets = [Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            crate::device::create_render_pipeline(
                &gpu.device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("Native text bitmap"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vsBitmap"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &targets,
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        }).collect();
        program.publish = Some(pipeline.clone());
        Ok(pipeline)
    }

    pub(super) fn publish_bitmap(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        module: &str,
        coverage: &wgpu::Buffer,
        brushes: &moda_text::ops::BitmapBrushes,
        held: &mut Vec<Arc<wgpu::TextureView>>,
        words: &BitmapPaintUniform,
        width: u32,
        height: u32,
        palette_words: usize,
    ) -> Result<(wgpu::TextureView, wgpu::Buffer)> {
        if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
            eprintln!("canvas bitmap publish {width}x{height}, {palette_words} palette words");
        }
        let pipeline = self.bitmap_pipeline(gpu, module)?;
        let (_, slot) = text_program_unit(module).context("missing bitmap program slot")?;
        let module_has_program = self.bitmap_programs.borrow()[slot].as_ref().is_some_and(|p| !p.units.is_empty());
        let params = create_filled_buffer(
            gpu,
            "Bitmap paint parameters",
            bytemuck::cast_slice(words),
            wgpu::BufferUsages::UNIFORM,
        );
        let palette_bytes = palette_words as u64 * 4;
        gpu.admission.charge(palette_bytes, 0);
        let palette = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Bitmap paint palette"),
            size: palette_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let publish = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bitmap paint publication"),
            layout: &self.layouts.bitmap_publish_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: palette.as_entire_binding(),
                },
            ],
        });
        let texture = gpu.admission.texture(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("Associated text bitmap"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let view = texture.create_view(&Default::default());
        let inputs = self.brush_group(gpu, coverage, brushes, held)?;
        for (index, pipeline) in pipeline.iter().enumerate() {
            if index == 0 && words[4][2] != 3 { continue; }
            let targets = [Some(wgpu::RenderPassColorAttachment {
                view: &view, resolve_target: None, depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Paint text bitmap"),
                color_attachments: &targets,
                ..Default::default()
            });
            if index == 0 {
                pass.set_viewport(0., 0., 1., 1., 0., 1.);
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &publish, &[]);
            pass.set_bind_group(1, &inputs, &[]);
            if let Some(group) = self.program_inputs.borrow().as_ref().filter(|_| module_has_program) {
                pass.set_bind_group(2, group, &[]);
            }
            pass.draw(0..3, 0..1);
        }
        Ok((view, palette))
    }
}
