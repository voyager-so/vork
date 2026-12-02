//! Convert movie texture pixels in the encoder that will sample them.
use super::FrameColor;
use crate::{Renderer, entry, init, native};
use vork_scene::v2::WorkingColorSpace;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Color {
    columns: [[f32; 4]; 3],
    steps: [u32; 4],
}

impl Color {
    pub(super) fn new(
        source: Option<WorkingColorSpace>, target: WorkingColorSpace, policy: FrameColor,
    ) -> Self {
        let (decode, matrix, encode) = source
            .map(|source| source.conversion(target).steps())
            .unwrap_or_default();
        let publish_linear = policy == FrameColor::Surface && !target.is_linear();
        // For an identity conversion, look up the final transfer directly.
        let lookup_decode = decode || (publish_linear && matrix.is_none() && !encode);
        let decode_after = publish_linear && (matrix.is_some() || encode);
        Self {
            columns: matrix.unwrap_or(glam::Mat3::IDENTITY).to_cols_array_2d()
                .map(|[x, y, z]| [x, y, z, 0.]),
            steps: [lookup_decode, matrix.is_some(), encode, decode_after].map(u32::from),
        }
    }
}

/// Keep the existing upload pitch and split large buffers into aligned row
/// ranges when the device permits a larger allocation than a storage binding.
pub(super) fn rows_per_binding(limits: &wgpu::Limits, pitch: u32, height: u32) -> anyhow::Result<u32> {
    let bytes = u64::from(pitch) * u64::from(height);
    let limit = limits.max_storage_buffer_binding_size;
    let rows = if bytes <= limit {
        height
    } else {
        // The storage offset alignment is a power of two.
        let alignment = limits.min_storage_buffer_offset_alignment;
        let row_alignment = 1 << alignment.trailing_zeros().saturating_sub(pitch.trailing_zeros());
        (limit / u64::from(pitch) / row_alignment * row_alignment) as u32
    };
    anyhow::ensure!(bytes <= limits.max_buffer_size && rows > 0,
        crate::gpu_memory::device_limit("movie upload", format_args!("{bytes} bytes with {pitch}-byte rows"),
            format_args!("max_buffer_size={}, max_storage_buffer_binding_size={limit}", limits.max_buffer_size),
            "resize the source video or use a GPU with larger buffer limits"));
    Ok(rows)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    color: Color,
    source: [u32; 4],
}

struct Rows {
    offset: u64,
    size: std::num::NonZeroU64,
    groups: u32,
    params: wgpu::Buffer,
}

pub(super) struct Conversion {
    output: wgpu::TextureView,
    rows: Vec<Rows>,
    groups_x: u32,
    pipeline: wgpu::ComputePipeline,
    transfer: wgpu::Buffer,
}

impl Conversion {
    pub(super) fn new(
        r: &Renderer, target: &wgpu::Texture, color: Color, pitch: u32, rows_per_binding: u32,
    ) -> Self {
        let (pipeline, transfer) = r.pipelines.movie_upload.get_or_init(|| resources(r));
        let output = target.create_view(&wgpu::TextureViewDescriptor {
            mip_level_count: Some(1),
            ..Default::default()
        });
        let rows = (0..target.height()).step_by(rows_per_binding as usize).map(|first| {
            let count = rows_per_binding.min(target.height() - first);
            let params = Params { color, source: [pitch / 8, first, count, 0] };
            Rows {
                offset: u64::from(first) * u64::from(pitch),
                size: std::num::NonZeroU64::new(u64::from(count) * u64::from(pitch)).unwrap(),
                groups: count.div_ceil(8),
                params: init(&r.device, "movie colour conversion", bytemuck::bytes_of(&params),
                    wgpu::BufferUsages::UNIFORM),
            }
        }).collect();
        Self { output, rows, groups_x: target.width().div_ceil(8), pipeline: pipeline.clone(), transfer: transfer.clone() }
    }

    pub(super) fn encode(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Buffer) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("movie colour conversion"),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        let layout = self.pipeline.get_bind_group_layout(0);
        for rows in &self.rows {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("movie conversion"),
                layout: &layout,
                entries: &[
                    entry(0, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: source, offset: rows.offset, size: Some(rows.size),
                    })),
                    entry(1, wgpu::BindingResource::TextureView(&self.output)),
                    entry(2, self.transfer.as_entire_binding()),
                    entry(3, rows.params.as_entire_binding()),
                ],
            });
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.groups_x, rows.groups, 1);
        }
    }
}

fn resources(r: &Renderer) -> (wgpu::ComputePipeline, wgpu::Buffer) {
    let d = &r.device;
    let shader = &native::MOVIE_UPLOAD_CONVERT;
    let module = native::shader_module(d, shader);
    let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("movie conversion"),
        entries: &LAYOUT,
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("movie conversion"),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    });
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("movie conversion"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(shader.entry),
        compilation_options: Default::default(),
        cache: r.cache.as_ref(),
    });

    (pipeline, r.pipelines.movie_transfer.get_or_init(|| transfer_table(d)).clone())
}

fn transfer_table(d: &wgpu::Device) -> wgpu::Buffer {
    // Match the existing float expansion and transfer exactly at all 65536
    // source codes, including codes next to a half-float rounding boundary.
    let transfer: Vec<_> = (0..=u16::MAX).map(|code| {
        let normalized = f32::from(code) / f32::from(u16::MAX);
        [normalized, crate::texture_source::decode_srgb(normalized)]
    }).collect();
    init(d, "movie transfer table", bytemuck::cast_slice(&transfer),
        wgpu::BufferUsages::STORAGE)
}

pub(crate) const LAYOUT: [wgpu::BindGroupLayoutEntry; 4] = [
    buffer(0, wgpu::BufferBindingType::Storage { read_only: true }),
    binding(1, wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: wgpu::TextureFormat::Rgba16Float,
        view_dimension: wgpu::TextureViewDimension::D2,
    }),
    buffer(2, wgpu::BufferBindingType::Storage { read_only: true }),
    buffer(3, wgpu::BufferBindingType::Uniform),
];

const fn binding(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
}

const fn buffer(index: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    binding(index, wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None })
}

/// Publish a movie into the paint working space. The unrounded reduction input
/// preserves paint's per-level half rounding. The graph and surface uploads
/// retain their native filtering of rounded mip zero.
#[derive(Clone)]
pub(crate) struct PaintDevice {
    pub(crate) device: wgpu::Device,
    queue: wgpu::Queue,
    compiler: crate::pipelines::Compiler,
    cache: Option<wgpu::PipelineCache>,
    transfer: std::sync::Arc<std::sync::OnceLock<wgpu::Buffer>>,
    pipelines: std::sync::Arc<std::sync::OnceLock<[wgpu::ComputePipeline; 2]>>,
}

pub(crate) const PAINT_LAYOUT: [wgpu::BindGroupLayoutEntry; 5] = [
    LAYOUT[0], LAYOUT[1], LAYOUT[2], LAYOUT[3], float_output(4),
];
pub(crate) const REDUCTION_LAYOUT: [wgpu::BindGroupLayoutEntry; 3] = [
    binding(0, wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: false },
        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
    }), LAYOUT[1], float_output(2),
];
const fn float_output(index: u32) -> wgpu::BindGroupLayoutEntry {
    binding(index, wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba32Float,
        view_dimension: wgpu::TextureViewDimension::D2,
    })
}

pub(crate) enum PaintPixels<'a> {
    Deep(&'a image::ImageBuffer<image::Rgba<u16>, Vec<u16>>),
    /// The immutable 8-bit publication of an opaque native canvas decoder.
    Canvas(&'a wgpu::Texture),
}

impl PaintDevice {
    pub(crate) fn new(r: &Renderer) -> Self {
        Self { device: r.device.clone(), queue: r.queue.clone(), compiler: r.compiler.clone(), cache: r.cache.clone(),
            transfer: r.pipelines.movie_transfer.clone(), pipelines: r.pipelines.movie_paint.clone() }
    }

    fn pipeline(&self, shader: &native::Compiled, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::ComputePipeline {
        let group = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(shader.name), entries });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(shader.name), bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        self.compiler.compute(&wgpu::ComputePipelineDescriptor {
            label: Some(shader.name), layout: Some(&layout), module: &native::shader_module(&self.device, shader),
            entry_point: Some(shader.entry), compilation_options: Default::default(), cache: self.cache.as_ref(),
        })
    }

    pub(crate) fn publish(&self, pixels: PaintPixels, source: Option<WorkingColorSpace>, target: WorkingColorSpace,
        mipmapped: bool) -> anyhow::Result<moda_assets::ImageFrame> {
        let (width, height, stride) = match &pixels {
            PaintPixels::Deep(image) => (image.width(), image.height(), 8),
            PaintPixels::Canvas(texture) => (texture.width(), texture.height(), 4),
        };
        let device = &self.device;
        let limit = device.limits().max_texture_dimension_2d;
        anyhow::ensure!(width.max(height) <= limit, "canvas movie {width}x{height} exceeds this device's {limit} px texture limit");
        let pitch = (width*stride).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = rows_per_binding(&device.limits(), pitch, height)?;
        if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
            let host_bytes = if matches!(pixels, PaintPixels::Deep(_)) { u64::from(pitch) * u64::from(height) } else { 0 };
            eprintln!("canvas paint movie conversion {width}x{height} host_bytes={host_bytes}");
        }
        let levels = if mipmapped { width.max(height).ilog2()+1 } else { 1 };
        let make = |width,height,levels,format| crate::gpu_memory::texture(device, &wgpu::TextureDescriptor {
            label: Some("Canvas movie paint"), size: wgpu::Extent3d { width,height,depth_or_array_layers:1 },
            mip_level_count: levels, sample_count:1, dimension:wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING, view_formats:&[],
        });
        let output = make(width,height,levels,wgpu::TextureFormat::Rgba16Float);
        let level = |mip| output.create_view(&wgpu::TextureViewDescriptor { base_mip_level:mip, mip_level_count:Some(1), ..Default::default() });
        let scratch = |w,h| make(w,h,1,wgpu::TextureFormat::Rgba32Float).create_view(&Default::default());
        let mut raw = if levels > 1 { scratch(width,height) } else { scratch(1,1) };
        let [publish, reduce] = self.pipelines.get_or_init(|| [
            self.pipeline(&native::PAINT_MOVIE_PUBLISH,&PAINT_LAYOUT), self.pipeline(&native::PAINT_MIP_REDUCE,&REDUCTION_LAYOUT),
        ]);
        let transfer = self.transfer.get_or_init(|| transfer_table(device));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Canvas movie publication") });
        let size = output.size();
        let staging = match pixels {
            PaintPixels::Deep(image) => super::stage_movie_rows(device, pitch, image),
            PaintPixels::Canvas(texture) => {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Native canvas movie rows"), size: u64::from(pitch)*u64::from(height),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation:false,
                });
                encoder.copy_texture_to_buffer(texture.as_image_copy(),wgpu::TexelCopyBufferInfo {
                    buffer:&buffer, layout:wgpu::TexelCopyBufferLayout { offset:0,bytes_per_row:Some(pitch),rows_per_image:None },
                },size);
                buffer
            }
        };
        let zero = level(0);
        let color = Color::new(source,target,FrameColor::CanvasGraph);
        let flags = u32::from(stride==4) | (u32::from(levels>1)<<1);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(publish);
        for first in (0..height).step_by(rows as usize) {
            let count = rows.min(height-first);
            let params = init(device,"Paint movie rows",bytemuck::bytes_of(&Params { color,source:[pitch/8,first,count,flags] }),wgpu::BufferUsages::UNIFORM);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label:Some("Paint movie rows"),
                layout:&publish.get_bind_group_layout(0), entries:&[
                    entry(0,wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer:&staging, offset:u64::from(first)*u64::from(pitch),
                        size:std::num::NonZeroU64::new(u64::from(count)*u64::from(pitch)) })),
                    entry(1,wgpu::BindingResource::TextureView(&zero)), entry(2,transfer.as_entire_binding()),
                    entry(3,params.as_entire_binding()), entry(4,wgpu::BindingResource::TextureView(&raw)),
                ]});
            pass.set_bind_group(0,&group,&[]);
            pass.dispatch_workgroups(width.div_ceil(8),count.div_ceil(8),1);
        }
        drop(pass);
        for mip in 1..levels {
            let size = size.mip_level_size(mip,wgpu::TextureDimension::D2);
            let next = scratch(size.width,size.height);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label:Some("Paint movie mip"),
                layout:&reduce.get_bind_group_layout(0), entries:&[
                    entry(0,wgpu::BindingResource::TextureView(&raw)), entry(1,wgpu::BindingResource::TextureView(&level(mip))),
                    entry(2,wgpu::BindingResource::TextureView(&next)),
                ]});
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(reduce);
            pass.set_bind_group(0,&group,&[]);
            pass.dispatch_workgroups(size.width.div_ceil(8),size.height.div_ceil(8),1);
            raw=next;
        }
        self.queue.submit([encoder.finish()]);
        Ok(moda_assets::ImageFrame::from_texture(device,&output))
    }
}
