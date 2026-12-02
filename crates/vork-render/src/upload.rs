//! Large CPU uploads share two reusable copy-source buffers per renderer device.
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context, Result, ensure};

use crate::gpu_memory::{self, Errors};

pub(crate) const CHUNK_BYTES: usize = 16 * 1024 * 1024;

static DEVICES: Mutex<Vec<(u64, Weak<Uploads>)>> = Mutex::new(Vec::new());

pub(crate) struct Uploads {
    device: wgpu::Device,
    queue: wgpu::Queue,
    errors: Errors,
    ring: Mutex<Ring>,
}

#[derive(Default)]
struct Ring {
    slots: [Option<Slot>; 2],
    next: usize,
}

struct Slot {
    buffer: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
}

impl Uploads {
    pub(crate) fn register(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        errors: &Errors,
    ) -> Arc<Self> {
        let mut devices = DEVICES.lock().unwrap();
        devices.retain(|(_, uploads)| uploads.strong_count() > 0);
        let key = gpu_memory::device_key(device);
        if let Some(uploads) = devices
            .iter()
            .find(|(id, _)| *id == key)
            .and_then(|(_, uploads)| uploads.upgrade())
        {
            return uploads;
        }
        let uploads = Arc::new(Self {
            device: device.clone(),
            queue: queue.clone(),
            errors: errors.clone(),
            ring: Mutex::default(),
        });
        devices.push((key, Arc::downgrade(&uploads)));
        uploads
    }

    pub(crate) fn for_device(device: &wgpu::Device) -> Option<Arc<Self>> {
        let key = gpu_memory::device_key(device);
        DEVICES
            .lock()
            .unwrap()
            .iter()
            .find(|(id, _)| *id == key)
            .and_then(|(_, uploads)| uploads.upgrade())
    }

    fn chunk(
        &self,
        ring: &mut Ring,
        bytes: usize,
        fill: impl FnOnce(&mut wgpu::BufferViewMut),
        copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    ) -> Result<()> {
        self.errors.check()?;
        let buffer = if let Some(slot) = ring.slots[ring.next].take() {
            let (send, receive) = std::sync::mpsc::sync_channel(1);
            slot.buffer
                .map_async(wgpu::MapMode::Write, .., move |result| {
                    let _ = send.send(result);
                });
            gpu_memory::wait(
                &self.device,
                &self.queue,
                &self.errors,
                Some(slot.submission),
            )?;
            receive
                .recv()
                .context("upload staging map did not finish with its submission")??;
            slot.buffer
        } else {
            let buffer = gpu_memory::upload_staging(&self.device, CHUNK_BYTES as u64)?;
            self.errors.check()?;
            buffer
        };

        fill(&mut buffer.get_mapped_range_mut(..bytes as u64));
        buffer.unmap();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("large upload copy"),
            });
        copy(&mut encoder, &buffer);
        let submission = crate::command_finish::Segments::submit(&self.queue, encoder);
        ring.slots[ring.next] = Some(Slot { buffer, submission });
        ring.next = (ring.next + 1) % ring.slots.len();
        self.errors.check()
    }

    pub(crate) fn buffer(
        &self,
        destination: &wgpu::Buffer,
        offset: u64,
        bytes: usize,
        chunk_bytes: usize,
        mut fill: impl FnMut(usize, &mut wgpu::BufferViewMut),
    ) -> Result<()> {
        let mut ring = self.ring.lock().unwrap();
        for start in (0..bytes).step_by(chunk_bytes) {
            let len = chunk_bytes.min(bytes - start);
            self.chunk(
                &mut ring,
                len,
                |view| fill(start, view),
                |encoder, staging| {
                    encoder.copy_buffer_to_buffer(
                        staging,
                        0,
                        destination,
                        offset + start as u64,
                        len as u64,
                    );
                },
            )?;
        }
        Ok(())
    }

    pub(crate) fn initialize(
        &self,
        destination: &wgpu::Buffer,
        bytes: usize,
        chunk_bytes: usize,
        fill: impl FnMut(usize, &mut wgpu::BufferViewMut),
    ) {
        let result = self.buffer(destination, 0, bytes, chunk_bytes, fill);
        self.errors.record_upload(result);
    }

    pub(crate) fn write_buffer(&self, destination: &wgpu::Buffer, offset: u64, data: &[u8]) {
        if data.len() <= CHUNK_BYTES {
            self.queue.write_buffer(destination, offset, data);
            return;
        }

        let result = (|| {
            ensure!(
                offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
                    && (data.len() as u64).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
                    && offset
                        .checked_add(data.len() as u64)
                        .is_some_and(|end| end <= destination.size()),
                "invalid large buffer upload range"
            );
            self.buffer(
                destination,
                offset,
                data.len(),
                CHUNK_BYTES,
                |start, view| {
                    view.copy_from_slice(&data[start..start + view.len()]);
                },
            )
        })();
        self.errors.record_upload(result);
    }

    pub(crate) fn write_texture(
        &self,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: wgpu::TexelCopyBufferLayout,
        extent: wgpu::Extent3d,
    ) {
        let format = destination.texture.format();
        let (block_width, block_height) = format.block_dimensions();
        let Some(block_bytes) = format.block_copy_size(Some(destination.aspect)) else {
            self.queue.write_texture(destination, data, layout, extent);
            return;
        };
        let row_bytes = (extent.width.div_ceil(block_width) * block_bytes) as usize;
        let rows = extent.height.div_ceil(block_height) as usize;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let pitch = row_bytes.div_ceil(alignment) * alignment;

        if pitch == 0
            || rows == 0
            || extent.depth_or_array_layers == 0
            || pitch as u64 * rows as u64 * u64::from(extent.depth_or_array_layers)
                <= CHUNK_BYTES as u64
                && data.len() <= CHUNK_BYTES
        {
            self.queue.write_texture(destination, data, layout, extent);
            return;
        }

        let result = (|| {
            let source_pitch = layout
                .bytes_per_row
                .map_or(row_bytes, |bytes| bytes as usize);
            let source_rows = layout.rows_per_image.map_or(rows, |rows| rows as usize);
            let layers = extent.depth_or_array_layers as usize;
            let end =
                u64::try_from(((layers - 1) * source_rows + rows - 1) * source_pitch + row_bytes)?;
            ensure!(
                source_pitch >= row_bytes
                    && source_rows >= rows
                    && layout
                        .offset
                        .checked_add(end)
                        .is_some_and(|end| end <= data.len() as u64),
                "invalid large texture upload layout"
            );
            let rows_per_chunk = CHUNK_BYTES / pitch;
            ensure!(
                rows_per_chunk > 0,
                "texture row exceeds upload staging capacity"
            );

            let mut ring = self.ring.lock().unwrap();
            for layer in 0..layers {
                for first_row in (0..rows).step_by(rows_per_chunk) {
                    let count = rows_per_chunk.min(rows - first_row);
                    let start =
                        layout.offset as usize + (layer * source_rows + first_row) * source_pitch;
                    self.chunk(
                        &mut ring,
                        pitch * count,
                        |view| {
                            if pitch == source_pitch {
                                let len = pitch * (count - 1) + row_bytes;
                                view.slice(..len).copy_from_slice(&data[start..start + len]);
                            } else {
                                for row in 0..count {
                                    let source = start + row * source_pitch;
                                    let target = row * pitch;
                                    view.slice(target..target + row_bytes)
                                        .copy_from_slice(&data[source..source + row_bytes]);
                                }
                            }
                        },
                        |encoder, staging| {
                            let y = first_row as u32 * block_height;
                            let mut target = destination;
                            target.origin.y += y;
                            target.origin.z += layer as u32;
                            encoder.copy_buffer_to_texture(
                                wgpu::TexelCopyBufferInfo {
                                    buffer: staging,
                                    layout: wgpu::TexelCopyBufferLayout {
                                        offset: 0,
                                        bytes_per_row: Some(pitch as u32),
                                        rows_per_image: None,
                                    },
                                },
                                target,
                                wgpu::Extent3d {
                                    width: extent.width,
                                    height: (count as u32 * block_height).min(extent.height - y),
                                    depth_or_array_layers: 1,
                                },
                            );
                        },
                    )?;
                }
            }
            Ok(())
        })();
        self.errors.record_upload(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn texture_upload_preserves_strided_rows_and_layers_across_ring_wrap() -> Result<()> {
        let r = crate::test_renderer()?;
        let width = 2049;
        let height = 2049;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 2,
        };
        let source_pitch = width * 4 + 12;
        let source_rows = height + 3;
        let offset = 11u64;
        let mut data = vec![0u8; offset as usize + (2 * source_rows * source_pitch) as usize];
        let samples = [(0, 0), (0, height - 1), (1, 0), (1, height - 1)];
        for (i, (layer, row)) in samples.into_iter().enumerate() {
            let at = offset as usize
                + ((layer * source_rows + row) * source_pitch + (width - 1) * 4) as usize;
            data[at..at + 4].copy_from_slice(&[11 + i as u8, 21, 31, 41]);
        }
        let texture = r.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("large strided upload test"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        r.uploads.write_texture(
            texture.as_image_copy(),
            &data,
            wgpu::TexelCopyBufferLayout {
                offset,
                bytes_per_row: Some(source_pitch),
                rows_per_image: Some(source_rows),
            },
            extent,
        );
        r.errors.check()?;

        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("large strided upload receipt"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        for (i, (layer, row)) in samples.into_iter().enumerate() {
            let mut source = texture.as_image_copy();
            source.origin = wgpu::Origin3d {
                x: width - 1,
                y: row,
                z: layer,
            };
            encoder.copy_texture_to_buffer(
                source,
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * 4,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                crate::extent(1, 1),
            );
        }
        let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        r.wait(Some(submission))?;
        receive.recv()??;
        assert_eq!(
            &*readback.get_mapped_range(..),
            &[
                11, 21, 31, 41, 12, 21, 31, 41, 13, 21, 31, 41, 14, 21, 31, 41
            ]
        );
        Ok(())
    }
}
