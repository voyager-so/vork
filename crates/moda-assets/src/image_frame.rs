//! An immutable associated RGBA16F picture. A sampled frame keeps its upload
//! alive across workers. Sampler and placement belong to the consumer.
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex, Weak,
};

pub struct ImageFrame {
    size: [u32; 2],
    texels: Vec<u32>,
    revision: u64,
    native: Option<(wgpu::Device, Arc<wgpu::TextureView>)>,
    uploads: Mutex<Vec<(wgpu::Device, Weak<wgpu::TextureView>)>>,
}

#[derive(Clone)]
pub struct ImageSlot {
    pub frame: Arc<ImageFrame>,
    pub sampler: u32,
}

impl ImageSlot {
    pub fn revision(&self) -> (u64, u32) {
        (self.frame.revision, self.sampler)
    }
}

impl ImageFrame {
    pub fn from_texture(device: &wgpu::Device, texture: &wgpu::Texture) -> Self {
        let mut frame = Self::new([texture.width(), texture.height()], Vec::new());
        frame.native = Some((
            device.clone(),
            Arc::new(texture.create_view(&Default::default())),
        ));
        frame
    }

    pub fn new(size: [u32; 2], texels: Vec<u32>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            size,
            texels,
            revision: NEXT.fetch_add(1, Ordering::Relaxed),
            native: None,
            uploads: Mutex::default(),
        }
    }

    /// Heap-backed pictures can upload to any device. Native publications belong
    /// to the queue on which their conversion was submitted.
    pub fn available_on(&self, device: &wgpu::Device) -> bool {
        self.native.as_ref().is_none_or(|(owner, _)| owner == device)
    }

    /// Bytes held by the publication itself. Uploads of heap-backed frames are
    /// owned by active draws. A native frame's sole backing is its texture.
    pub fn resident_bytes(&self) -> usize {
        let Some((_, view)) = &self.native else {
            return self.texels.capacity() * std::mem::size_of::<u32>();
        };
        let texture = view.texture();
        (0..texture.mip_level_count()).map(|level| {
            let size = texture.size().mip_level_size(level, wgpu::TextureDimension::D2);
            size.width as usize * size.height as usize * 8
        }).sum()
    }

    pub fn view(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> anyhow::Result<Arc<wgpu::TextureView>> {
        if let Some((owner, view)) = &self.native {
            anyhow::ensure!(owner == device, "canvas movie frame belongs to a different GPU");
            return Ok(view.clone());
        }
        let mut cached = self.uploads.lock().unwrap();
        cached.retain(|(_, view)| view.strong_count() != 0);
        if let Some(view) = cached.iter().find_map(|(owner, view)| (owner == device).then(|| view.upgrade()).flatten()) {
            return Ok(view);
        }
        let [width, height] = self.size;
        let limit = device.limits().max_texture_dimension_2d;
        anyhow::ensure!(
            width.max(height) <= limit,
            "canvas paint image {width}x{height} exceeds this device's {limit} px texture limit"
        );
        let levels = if self.texels.len() == width as usize * height as usize * 2 {
            1
        } else {
            width.max(height).ilog2() + 1
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Published canvas paint image"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
            eprintln!(
                "canvas paint texture upload {width}x{height} bytes={}",
                self.texels.len() * 4
            );
        }
        let mut remaining = self.texels.as_slice();
        for mip in 0..levels {
            let extent = texture
                .size()
                .mip_level_size(mip, wgpu::TextureDimension::D2);
            let (pixels, rest) =
                remaining.split_at(extent.width as usize * extent.height as usize * 2);
            remaining = rest;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    mip_level: mip,
                    ..texture.as_image_copy()
                },
                bytemuck::cast_slice(pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8 * extent.width),
                    rows_per_image: None,
                },
                extent,
            );
        }
        debug_assert!(remaining.is_empty());
        let view = Arc::new(texture.create_view(&Default::default()));
        cached.push((device.clone(), Arc::downgrade(&view)));
        Ok(view)
    }
}

impl std::fmt::Debug for ImageFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageFrame")
            .field("size", &self.size)
            .field("revision", &self.revision)
            .finish()
    }
}

impl PartialEq for ImageFrame {
    fn eq(&self, other: &Self) -> bool {
        self.revision == other.revision
    }
}
