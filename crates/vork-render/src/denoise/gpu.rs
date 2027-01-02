//! Same-device OIDN memory sharing. wgpu owns native allocations; OIDN imports
//! remain alive until filters retire. Only GPU buffers cross this boundary.
use super::*;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod device_match;

#[cfg(any(target_os = "linux", target_os = "windows"))]
const STORAGE_USAGE: ash::vk::BufferUsageFlags = ash::vk::BufferUsageFlags::from_raw(ash::vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | ash::vk::BufferUsageFlags::TRANSFER_DST.as_raw());
#[cfg(target_os = "linux")]
const EXTERNAL_HANDLE: ash::vk::ExternalMemoryHandleTypeFlags = ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
#[cfg(target_os = "windows")]
const EXTERNAL_HANDLE: ash::vk::ExternalMemoryHandleTypeFlags = ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
// OIDNExternalMemoryTypeFlag for EXTERNAL_HANDLE.
#[cfg(target_os = "linux")]
const OIDN_EXTERNAL_TYPE: u32 = 1;
#[cfg(target_os = "windows")]
const OIDN_EXTERNAL_TYPE: u32 = 4;
/// `domain:bus:device.function`, the PCI address spelling used in diagnostics.
#[cfg(target_os = "linux")]
fn pci_bdf(address: [u32; 4]) -> String {
    format!("{:04x}:{:02x}:{:02x}.{:x}", address[0], address[1], address[2], address[3])
}

/// Query PCI properties only when the driver advertises VK_EXT_pci_bus_info.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn adapter_pci(r: &Renderer, instance: &ash::Instance, physical: ash::vk::PhysicalDevice) -> std::result::Result<Option<[u32; 4]>, String> {
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
        .map_err(|error| {
            r.errors.health().session.observe_native(vork_encode::gpu_memory::NativeStatus::Vulkan(error.as_raw()));
            format!("could not query Vulkan device extensions: {error}")
        })?;
    if !extensions.iter().any(|extension| unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) } == ash::ext::pci_bus_info::NAME) {
        return Ok(None);
    }
    let mut pci = ash::vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut properties = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    Ok(Some([pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function]))
}

/// The physical device's `domain:bus:device.function`, if OIDN reports it.
/// Only the HIP backend populates this; CUDA devices may leave it unset.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn oidn_pci(api: &Api, index: i32) -> Option<[u32; 4]> {
    if unsafe { (api.physical_int)(index, c"pciAddressSupported".as_ptr()) } == 0 { return None; }
    Some([
        unsafe { (api.physical_int)(index, c"pciDomain".as_ptr()) } as u32,
        unsafe { (api.physical_int)(index, c"pciBus".as_ptr()) } as u32,
        unsafe { (api.physical_int)(index, c"pciDevice".as_ptr()) } as u32,
        unsafe { (api.physical_int)(index, c"pciFunction".as_ptr()) } as u32,
    ])
}
#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" { fn CloseHandle(handle: Handle) -> i32; }

/// Return an already committed GPU device that can share this renderer's memory,
/// or why there is none. Metal must retain its queue at commit.
pub(super) fn select(api: &Api, r: &Renderer) -> std::result::Result<(Handle, Transfer), String> {
    let committed = |handle: Handle, name: &str| -> std::result::Result<Handle, String> {
        if handle.is_null() { return Err(format!("OIDN could not create its {name} device")); }
        unsafe { (api.commit_device)(handle); }
        let mut message = std::ptr::null();
        let code = unsafe { (api.error)(handle, &mut message) };
        if code != 0 {
            let status = vork_encode::gpu_memory::NativeStatus::Oidn(code);
            r.errors.health().session.observe_native(status);
            let message = if message.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(message) }.to_string_lossy() };
            let error = format!("OIDN could not start its {name} device: {message} ({status})");
            unsafe { (api.release_device)(handle); }
            return Err(error);
        }
        Ok(handle)
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if let Some(hal) = unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() } {
        use ash::vk;
        #[cfg(target_os = "linux")]
        let extension = ash::khr::external_memory_fd::NAME;
        #[cfg(target_os = "windows")]
        let extension = ash::khr::external_memory_win32::NAME;
        #[cfg(target_os = "linux")]
        let backends = [(3, "CUDA"), (4, "HIP")];
        #[cfg(target_os = "windows")]
        let backends = [(3, "CUDA")];
        let instance = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe { instance.get_physical_device_properties2(physical, &mut properties); }
        #[cfg(target_os = "linux")]
        let mut hip_seen = false;
        let mut adapter = None;
        let count = unsafe { (api.physical_count)() };
        for (kind, label) in backends {
            if kind != 3 && adapter.is_none() { adapter = adapter_pci(r, instance, physical)?; }
            for index in 0..count {
                if unsafe { (api.physical_int)(index, c"type".as_ptr()) } != kind { continue; }
                #[cfg(target_os = "linux")]
                { hip_seen |= kind == 4; }
                let data_matches = |field: &CStr, expected: &[u8]| {
                    let mut bytes = 0;
                    let data = unsafe { (api.physical_data)(index, field.as_ptr(), &mut bytes) };
                    !data.is_null() && bytes == expected.len() &&
                        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) } == expected
                };
                let pci = if kind == 3 { None } else { oidn_pci(api, index) };
                let uuid_matches = unsafe { (api.physical_int)(index, c"uuidSupported".as_ptr()) } != 0 &&
                    data_matches(c"uuid", &id.device_uuid);
                if !(uuid_matches || device_match::same_pci(adapter, pci)) { continue; }
                let handle = committed(unsafe { (api.new_by_id)(index) }, label)?;
                let supported = unsafe { (api.device_int)(handle, c"externalMemoryTypes".as_ptr()) } as u32;
                let (native_type, oidn_type) = (EXTERNAL_HANDLE, OIDN_EXTERNAL_TYPE);
                let extensions_ok = hal.enabled_device_extensions().contains(&extension);
                if extensions_ok && supported & (oidn_type | (1 << 30)) == (oidn_type | (1 << 30)) {
                    let query = vk::PhysicalDeviceExternalBufferInfo::default().usage(STORAGE_USAGE).handle_type(native_type);
                    let mut external = vk::ExternalBufferProperties::default();
                    unsafe { instance.get_physical_device_external_buffer_properties(physical, &query, &mut external); }
                    if external.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) {
                        return Ok((handle, Transfer::Shared));
                    }
                }
                if kind == 4 { return Ok((handle, Transfer::Host)); }
                unsafe { (api.release_device)(handle); }
                return Err(format!("OIDN's {label} device cannot share Vulkan memory"));
            }
        }
        let backends = if cfg!(windows) { "CUDA" } else { "CUDA or HIP" };
        #[cfg(target_os = "linux")]
        return Err(match adapter {
            Some(address) if hip_seen =>
                format!("OIDN found no {backends} device matching it at PCI {}", pci_bdf(address)),
            Some(address) =>
                format!("OIDN found no {backends} device matching it at PCI {}; for AMD, OIDN's HIP backend needs the ROCm runtime", pci_bdf(address)),
            None => format!("OIDN found no {backends} device matching it; its Vulkan driver reports no PCI address (VK_EXT_pci_bus_info)"),
        });
        #[cfg(target_os = "windows")]
        return Err(format!("OIDN found no {backends} device matching it"));
    }
    #[cfg(target_os = "macos")]
    if let Some(hal) = unsafe { r.device.as_hal::<wgpu::hal::api::Metal>() } {
        use objc2_metal::MTLDevice;
        let native = hal.raw_device();
        let ptr = &**native as *const _ as *mut c_void;
        if unsafe { (api.metal_supported)(ptr) } {
            let queue = native.newCommandQueue().ok_or("OIDN could not get a Metal command queue")?;
            let ptr = &*queue as *const _ as *mut c_void;
            // Commit while the caller's queue is alive: MetalEngine retains it
            // during initialization (OIDN 2.5.1 metal_engine.mm).
            return committed(unsafe { (api.new_metal)(&ptr, 1) }, "Metal").map(|h| (h, Transfer::Shared));
        }
        return Err("OIDN does not support this Metal device".into());
    }
    let _ = (api, r, &committed);
    Err("OIDN has no GPU device for this backend".into())
}

struct Shared {
    // Release OIDN's imported memory before wgpu's native allocation.
    oidn: Buffer,
    buffer: wgpu::Buffer,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    raw: Option<ash::vk::Buffer>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    _oidn_charge: Option<wgpu::hal::vulkan::ExternalMemoryCharge>,
    staging: Option<wgpu::Buffer>,
}
impl Shared {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn staged(r: &Renderer, device: &Arc<Device>, bytes: u64) -> Result<Self> {
        let create = |label, usage| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some(label), size: bytes, usage, mapped_at_creation: false,
        });
        let hal = unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }.context("OIDN needs Vulkan")?;
        let charge = hal.reserve_external("OIDN packed images", bytes)?;
        drop(hal);
        let oidn = device.buffer(bytes as usize, true)?;
        let buffer = create("OIDN packed images", wgpu::BufferUsages::STORAGE |
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let staging = create("OIDN packed readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        Ok(Self { oidn, buffer, staging: Some(staging), raw: None, _oidn_charge: charge })
    }

    fn new(r: &Renderer, device: &Arc<Device>, bytes: u64) -> Result<Self> {
        ensure!(bytes <= u64::from(r.device.limits().max_storage_buffer_binding_size)
            && bytes <= r.device.limits().max_buffer_size, crate::gpu_memory::device_limit("OIDN workspace", format_args!("{bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",r.device.limits().max_storage_buffer_binding_size,r.device.limits().max_buffer_size), "reduce resolution or disable denoising with --set denoise=false"));
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if device.transfer == Transfer::Host { return Self::staged(r, device, bytes); }
        Self::import(r, device, bytes)
    }

    fn import(r: &Renderer, device: &Arc<Device>, bytes: u64) -> Result<Self> {
        let desc = wgpu::BufferDescriptor {label: Some("OIDN shared images"), size: bytes,
            usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false};
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            use ash::vk;
            let hal = unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }.context("OIDN needs Vulkan")?;
            let (native_type, oidn_type) = (EXTERNAL_HANDLE, OIDN_EXTERNAL_TYPE);
            let raw = hal.raw_device();
            let instance = hal.shared_instance().raw_instance();
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(native_type);
            let info = vk::BufferCreateInfo::default().size(bytes).usage(STORAGE_USAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE).push_next(&mut external);
            let buffer = unsafe { raw.create_buffer(&info, None) }?;
            let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
            let memory_properties = unsafe { instance.get_physical_device_memory_properties(hal.raw_physical_device()) };
            let memory_type = (0..memory_properties.memory_type_count).find(|&i|
                requirements.memory_type_bits & (1 << i) != 0 && memory_properties.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
            let Some(memory_type) = memory_type else {
                unsafe { raw.destroy_buffer(buffer, None); }
                return Err(anyhow::anyhow!("No device-local memory for OIDN").context(crate::failure::FailureKind::Device));
            };
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(native_type);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let allocation = vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(memory_type)
                .push_next(&mut export).push_next(&mut dedicated);
            let charge = hal.reserve_external("OIDN shared images", requirements.size)
                .inspect_err(|_| unsafe { raw.destroy_buffer(buffer, None) })?;
            let memory = match unsafe { raw.allocate_memory(&allocation, None) } {
                Ok(memory) => memory,
                Err(error) => { unsafe { raw.destroy_buffer(buffer, None); } return Err(error.into()); }
            };
            let imported = (|| -> Result<Buffer> {
                unsafe { raw.bind_buffer_memory(buffer, memory, 0) }?;
                #[cfg(target_os = "linux")]
                let handle = {
                    use std::os::fd::{FromRawFd, IntoRawFd, AsRawFd, OwnedFd};
                    let extension = ash::khr::external_memory_fd::Device::new(instance, raw);
                    let info = vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(native_type);
                    let fd = unsafe { OwnedFd::from_raw_fd(extension.get_memory_fd(&info)?) };
                    let handle = unsafe { (device.api.shared_fd)(device.handle as Handle, oidn_type | (1 << 30), fd.as_raw_fd(), requirements.size as usize) };
                    // OIDN consumes the fd only on success, including when a later
                    // error query fails. OwnedFd handles every failed import.
                    if !handle.is_null() { let _ = fd.into_raw_fd(); }
                    handle
                };
                #[cfg(target_os = "windows")]
                let handle = {
                    let extension = ash::khr::external_memory_win32::Device::new(instance, raw);
                    let info = vk::MemoryGetWin32HandleInfoKHR::default().memory(memory).handle_type(native_type);
                    let native = unsafe { extension.get_memory_win32_handle(&info)? } as Handle;
                    let handle = unsafe { (device.api.shared_win32)(device.handle as Handle, oidn_type | (1 << 30), native, std::ptr::null(), requirements.size as usize) };
                    // Unlike an fd, CUDA keeps its own reference; the exported handle stays ours.
                    unsafe { CloseHandle(native); }
                    handle
                };
                let imported = Buffer {engine:device.clone(),handle:handle as usize,bytes:bytes as usize};
                device.check()?;
                if handle.is_null() { return Err(anyhow::anyhow!("OIDN returned null imported buffer").context(crate::failure::FailureKind::Device)); }
                Ok(imported)
            })();
            let oidn = match imported {
                Ok(handle) => handle,
                Err(error) => { unsafe { raw.destroy_buffer(buffer, None); raw.free_memory(memory, None); } return Err(error); }
            };
            let native = unsafe { wgpu::hal::vulkan::Buffer::from_raw_managed(buffer, memory, 0, requirements.size, charge) };
            let owned = unsafe { r.device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(native, &desc) };
            Ok(Self { oidn, buffer: owned, raw: Some(buffer), staging: None, _oidn_charge: None })
        }
        #[cfg(target_os = "macos")]
        {
            use objc2_metal::{MTLDevice, MTLResourceOptions};
            let hal = unsafe { r.device.as_hal::<wgpu::hal::api::Metal>() }.context("OIDN needs Metal")?;
            let admission = hal.admit_memory(desc.label, || bytes)?;
            let native = hal.raw_device().newBufferWithLength_options(bytes as usize,
                MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeTracked).ok_or_else(|| OutOfMemory("OIDN Metal allocation".into()))?;
            drop(admission);
            let handle = unsafe { (device.api.shared_metal)(device.handle as Handle, &*native as *const _ as *mut c_void) };
            let oidn = Buffer {engine: device.clone(), handle: handle as usize, bytes: bytes as usize};
            device.check()?;
            if handle.is_null() { return Err(anyhow::anyhow!("OIDN returned null Metal buffer").context(crate::failure::FailureKind::Device)); }
            let native = unsafe { wgpu::hal::metal::Device::buffer_from_raw(native, bytes) };
            let buffer = unsafe { r.device.create_buffer_from_hal::<wgpu::hal::api::Metal>(native, &desc) };
            Ok(Self {oidn, buffer, staging: None})
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        return Err(anyhow::anyhow!("No OIDN memory sharing backend").context(crate::failure::FailureKind::Device));
    }
    fn ownership(&self, r: &Renderer, encoder: &mut wgpu::CommandEncoder, release: bool) {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            use ash::vk;
            let hal = unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }.unwrap();
            let Some(raw) = self.raw else { return; };
            let family = hal.queue_family_index();
            let access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
            let barrier = vk::BufferMemoryBarrier::default().buffer(raw).offset(0).size(vk::WHOLE_SIZE)
                .src_queue_family_index(if release {family} else {vk::QUEUE_FAMILY_EXTERNAL})
                .dst_queue_family_index(if release {vk::QUEUE_FAMILY_EXTERNAL} else {family})
                .src_access_mask(if release {access} else {vk::AccessFlags::empty()})
                .dst_access_mask(if release {vk::AccessFlags::empty()} else {access});
            unsafe { encoder.as_hal_mut::<wgpu::hal::api::Vulkan,_,_>(|native| {
                hal.raw_device().cmd_pipeline_barrier(native.unwrap().raw_handle(),
                    vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(), &[], &[barrier], &[]);
            }); }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let _ = (r, encoder, release); // Tracked Metal resources; completion waits order queues.
    }
}

// OIDN_FORMAT_FLOAT3, tightly packed in the shared byte-address buffer.
const RGB_BYTES: usize = 3 * size_of::<f32>();

pub(super) struct Workspace {
    // Filters refer to shared storage; drop them first.
    filters: Vec<Filter>,
    shared: Shared,
    bounds: wgpu::Buffer,
    readback: wgpu::Buffer,
    extent: [u32; 2],
    capacity: u64,
    scale: f32,
    alignment: u32,
    halo: u32,
    size: [u32;2],
    guides: bool,
}
// Map the inclusive low / exclusive high bounds to the OIDN pooling grid.
// The origin remains in film coordinates. Shared storage starts at (0,0).
fn crop(size: [u32; 2], bounds: [u32; 4], halo: u32, grid: u32) -> ([u32; 2], [u32; 2]) {
    if bounds[2] == 0 { return ([0,0], [0,0]); }
    let origin = std::array::from_fn(|i| size[i].saturating_sub(bounds[i]).saturating_sub(halo) / grid * grid);
    let extent = std::array::from_fn(|i| {
        let high = bounds[i+2].saturating_add(halo).div_ceil(grid).saturating_mul(grid);
        high.min(size[i]) - origin[i]
    });
    (origin, extent)
}

fn packed_bytes(pixels: u64, guides: bool) -> u64 {
    pixels.saturating_mul(RGB_BYTES as u64 * if guides { 3 } else { 1 })
}

impl Workspace {
    fn new(r: &Renderer, device: &Arc<Device>, film: [u32;2], size: [u32;2], guides: bool) -> Result<Self> {
        let bytes = size[0] as u64 * size[1] as u64 * RGB_BYTES as u64;
        let shared_bytes = packed_bytes(u64::from(size[0]) * u64::from(size[1]), guides);
        let shared = Shared::new(r, device, shared_bytes)?;
        let (usage, headroom) = crate::residency::gpu_usage_headroom(&r.device).unwrap_or_else(|| {
            // Imported planes bypass Vulkan's allocator report.
            let reserved = r.device.generate_allocator_report().map_or(0, |m| m.total_reserved_bytes);
            (reserved.saturating_add(shared_bytes), r.camera_memory)
        });
        let memory_mb = memory_limit_mb(r.camera_memory, r.camera_memory_usage_at_creation, usage, headroom)?;
        let mut filters = Vec::new();
        let image = |filter: &Filter, name: &CStr, plane: usize| unsafe {
            (device.api.image)(filter.handle, name.as_ptr(), shared.oidn.handle as Handle,
                3, size[0] as usize, size[1] as usize, plane * bytes as usize, RGB_BYTES, size[0] as usize * RGB_BYTES);
        };
        if guides {
            for (name, plane) in [(c"albedo",1), (c"normal",2)] {
                let filter = device.filter()?;
                image(&filter, name, plane); image(&filter, c"output", plane);
                filters.push(filter);
            }
        }
        let filter = device.filter()?;
        image(&filter, c"color",0); image(&filter, c"output",0);
        if guides { image(&filter,c"albedo",1); image(&filter,c"normal",2); }
        unsafe {
            (device.api.boolean)(filter.handle,c"hdr".as_ptr(),true);
            (device.api.boolean)(filter.handle,c"cleanAux".as_ptr(),true);
            (device.api.float)(filter.handle,c"inputScale".as_ptr(),1.);
        }
        filters.push(filter);
        for (index,filter) in filters.iter().enumerate() {
            let quality=if index+1==filters.len() {OIDN_QUALITY_HIGH} else {OIDN_QUALITY_GUIDES};
            unsafe {
                (device.api.integer)(filter.handle,c"maxMemoryMB".as_ptr(),memory_mb);
                (device.api.integer)(filter.handle,c"quality".as_ptr(),quality);
                (device.api.commit_filter)(filter.handle);
            }
            device.check()?;
        }
        let parameter = |filter: &Filter, name: &CStr| unsafe {
            (device.api.filter_int)(filter.handle, name.as_ptr()) as u32
        };
        let alignment = filters.iter().map(|f| parameter(f, c"tileAlignment")).max().unwrap();
        let beauty_halo = parameter(filters.last().unwrap(), c"tileOverlap");
        let guide_halo = filters[..filters.len()-1].iter().map(|f| parameter(f, c"tileOverlap")).max().unwrap_or(0);
        device.check()?;
        ensure!(alignment.is_power_of_two(), "unsupported OIDN tile alignment {alignment}");
        let cells = u64::from(film[0].div_ceil(16)) * u64::from(film[1].div_ceil(16));
        let buffer = |label, usage| r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size: 32 + 4*cells, usage, mapped_at_creation: false,
        });
        let bounds = buffer("OIDN consumed pixel bounds", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let readback = buffer("OIDN bounds readback", wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        Ok(Self {filters, shared, size: film, guides, bounds, readback, alignment, scale: 1.,
            halo: beauty_halo + guide_halo, extent: size, capacity: u64::from(size[0]) * u64::from(size[1])})
    }

    fn set_extent(&mut self, extent: [u32; 2], scale: f32) -> Result<()> {
        if extent == self.extent && scale == self.scale { return Ok(()); }
        let [width,height] = extent;
        let stride = width as usize * RGB_BYTES;
        let plane_size = stride * height as usize;
        for (index, filter) in self.filters.iter().enumerate() {
            let api = &filter.engine.api;
            if index+1 == self.filters.len() {
                unsafe { (api.float)(filter.handle,c"inputScale".as_ptr(),scale); }
            }
            if extent == self.extent {
                if index+1 == self.filters.len() {
                    unsafe { (api.commit_filter)(filter.handle); }
                    filter.engine.check()?;
                }
                continue;
            }
            let image = |name: &CStr, plane: usize| unsafe {
                (api.image)(filter.handle, name.as_ptr(), self.shared.oidn.handle as Handle, 3,
                    width as usize, height as usize, plane*plane_size, RGB_BYTES, stride);
            };
            if index+1 == self.filters.len() {
                image(c"color",0); image(c"output",0);
                if self.guides { image(c"albedo",1); image(c"normal",2); }
            } else {
                image(if index == 0 {c"albedo"} else {c"normal"}, index+1);
                image(c"output", index+1);
            }
            unsafe { (api.commit_filter)(filter.handle); }
            filter.engine.check()?;
        }
        self.extent = extent;
        self.scale = scale;
        Ok(())
    }
}

pub(crate) fn entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    (0..6).map(|binding| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer {ty: if binding==0 {wgpu::BufferBindingType::Uniform}
                else {wgpu::BufferBindingType::Storage {read_only: binding==2}}, has_dynamic_offset:false, min_binding_size:None},
        }).collect()
}

impl super::Stage {
    /// Additional storage for a full frame after the shot's device slots have
    /// been allocated. A smaller occupied rectangle can still fit at runtime.
    pub(crate) fn sequence_workspace(&self, r: &Renderer) -> u64 {
        if self.gpu.is_none() { return 0; }
        let [w,h] = self.size.map(u64::from);
        let pixels = w * h;
        let Ok(engine) = r.denoiser.lock() else { return 0 };
        let Some(engine) = engine.as_ref() else { return 0 };
        let reuse = engine.gpu_workspace.as_ref().filter(|_| self.gpu_workspace_plan(engine) == WorkspacePlan::Reuse);
        let retained = reuse.map_or(0, |workspace| workspace.capacity);
        // Host transfer holds an OIDN buffer, packed GPU buffer and readback.
        let copies = if engine.device.transfer == Transfer::Host { 3 } else { 1 };
        let meter = if reuse.is_some() { 0 } else { 2 * (32 + 4 * w.div_ceil(16) * h.div_ceil(16)) };
        packed_bytes(pixels.saturating_sub(retained), self.use_guides)
            .saturating_mul(copies).saturating_add(meter)
    }

    pub(super) fn gpu_workspace_plan(&self, engine: &super::Engine) -> WorkspacePlan {
        workspace_plan(engine.gpu_workspace.as_ref().map(|w| (w.size, w.guides)), (self.size, self.use_guides))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkspacePlan { Fresh, Replace, Reuse }

impl WorkspacePlan {
    /// Replacing filters releases opaque native allocations before measuring
    /// headroom. Only a fresh workspace proves a minimum from current usage.
    pub(crate) fn minimum_usage(self, retained: impl FnOnce() -> Option<u64>) -> Option<u64> {
        if self != Self::Fresh { return None; }
        Some(retained()?.saturating_add(1 << 20))
    }
}

fn workspace_plan(current: Option<([u32; 2], bool)>, requested: ([u32; 2], bool)) -> WorkspacePlan {
    match current {
        None => WorkspacePlan::Fresh,
        Some(key) if key == requested => WorkspacePlan::Reuse,
        Some(_) => WorkspacePlan::Replace,
    }
}

pub(crate) struct Stage {
    layout: wgpu::BindGroupLayout,
    pack: wgpu::ComputePipeline,
    meter: wgpu::ComputePipeline,
    unpack: wgpu::ComputePipeline,
}
impl Stage {
    pub(crate) fn shared(r: &Renderer) -> Result<Arc<Self>> {
        crate::pipelines::try_init(&r.pipelines.denoise_io, || {
            let entries = entries();
            let label = "OIDN preparation";
            let layout = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
            let build = |shader: &'static crate::native::Compiled| -> Result<_> {
                let recipe = crate::pipelines::ComputePipeline::shipped(r, shader, vec![Some(entries.clone())]);
                let pipeline_layout = recipe.layout(&r.device, label, &[(0, &layout)]);
                recipe.build(&r.compiler, &pipeline_layout, shader.name, None)
            };
            Ok(Arc::new(Self {
                pack: build(&crate::native::DENOISE_PACK)?,
                meter: build(&crate::native::DENOISE_METER)?,
                unpack: build(&crate::native::DENOISE_UNPACK)?,
                layout,
            }))
        }).cloned()
    }
    pub(super) fn run(&self, stage: &super::Stage, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        samples: usize, input_scale: f32, timing: &mut Timing, segments: &mut crate::command_finish::Segments,
        tiles: Option<&crate::secondary_tiles::SecondaryTiles>) -> Result<()> {
        use wgpu::util::DeviceExt;
        let mut engine=r.denoiser.lock().map_err(|_| anyhow::anyhow!("OIDN engine lock poisoned"))?;
        let engine=engine.as_mut().context("OIDN runtime not initialized")?;
        let allocate = |engine: &mut super::Engine, encoder: &mut wgpu::CommandEncoder,
                        segments: &mut crate::command_finish::Segments, timing: &mut Timing,
                        extent: [u32;2]| -> Result<()> {
            let start=std::time::Instant::now();
            let mut retired_ms=0.;
            let mut retire = || -> Result<()> {
                let retired=std::time::Instant::now();
                let (submission,finish)=segments.interop(r,encoder,"OIDN workspace allocation");
                timing.finish_ms+=finish;
                let wait=std::time::Instant::now();
                r.wait(submission)?;
                timing.wait_ms+=wait.elapsed().as_secs_f64()*1000.;
                retired_ms+=retired.elapsed().as_secs_f64()*1000.;
                Ok(())
            };
            // Growth follows the completed bounds submission. Only a
            // workspace from an incompatible stage can still be in use.
            if stage.gpu_workspace_plan(engine) == WorkspacePlan::Replace { retire()?; }
            engine.gpu_workspace=None;
            let mut first=true;
            engine.gpu_workspace=Some(r.residency.retry(
                || {
                    // Evicted wgpu handles enqueue native destruction. Reap
                    // those releases before retrying OIDN's external allocator.
                    if !first { let _=crate::gpu_memory::poll(&r.device); }
                    first=false;
                    r.errors.check()?;
                    r.errors.health().checked(Workspace::new(r,&engine.device,stage.size,extent,stage.use_guides))
                },
                |error| {
                    if error.is::<OutOfMemory>() { return true; }
                    #[cfg(any(target_os = "linux", target_os = "windows"))]
                    if error.downcast_ref::<ash::vk::Result>().is_some_and(|e|
                        matches!(*e, ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY)) { return true; }
                    false
                },
                &mut retire,
            )?);
            let setup_ms=(start.elapsed().as_secs_f64()*1000.-retired_ms).max(0.);
            timing.filter_ms+=setup_ms;
            crate::timing::creation(&r.device,"OIDN GPU filters","denoiser workspace",0.,setup_ms);
            Ok(())
        };
        let count=stage.size[0]*stage.size[1];
        let bindings = |workspace: &Workspace, channel: u32, origin: [u32;2], extent: [u32;2]| {
            let params=r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label:Some("OIDN preparation parameters"),
                contents:bytemuck::cast_slice(&[count,samples as u32,stage.guide_alpha as u32,stage.size[0],
                    stage.spectral as u32,channel,input_scale.to_bits(),stage.use_guides as u32,
                    origin[0],origin[1],extent[0],extent[1]]),
                usage:wgpu::BufferUsages::UNIFORM});
            let buffers=[&params,&stage.accumulation,&stage.guides,&workspace.shared.buffer,&stage.output,&workspace.bounds];
            let entries:Vec<_>=buffers.iter().enumerate().map(|(i,b)|wgpu::BindGroupEntry {binding:i as u32,resource:b.as_entire_binding()}).collect();
            r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("OIDN preparation"),layout:&self.layout,entries:&entries})
        };
        let dispatch=|encoder:&mut wgpu::CommandEncoder,pipeline:&wgpu::ComputePipeline, group:&wgpu::BindGroup| {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("OIDN preparation"),timestamp_writes:None});
            pass.set_pipeline(pipeline);pass.set_bind_group(0,group,&[]);
            pass.dispatch_workgroups(stage.size[0].div_ceil(vork_slang::registry::DENOISE_GROUP),stage.size[1],1);
        };

        // The filters report tile alignment and overlap only after commit.
        // Bootstrap on a single pixel before allocating the measured region.
        if stage.gpu_workspace_plan(engine) != WorkspacePlan::Reuse { allocate(engine,encoder,segments,timing,[1,1])?; }
        let workspace=engine.gpu_workspace.as_ref().unwrap();
        let started=std::time::Instant::now();
        encoder.clear_buffer(&workspace.bounds, 0, None);
        dispatch(encoder,&self.pack,&bindings(workspace,0,[0,0],[0,0]));
        encoder.copy_buffer_to_buffer(&workspace.bounds,0,&workspace.readback,0,16);
        let (submission,finish)=segments.interop(r,encoder,"OIDN occupied bounds");
        timing.finish_ms+=finish;
        let (tx,rx) = std::sync::mpsc::channel();
        workspace.readback.map_async(wgpu::MapMode::Read,..16,move |result| { let _=tx.send(result); });
        r.wait(submission)?;
        rx.recv()??;
        let raw = *bytemuck::from_bytes::<[u32;4]>(&workspace.readback.get_mapped_range(..16));
        workspace.readback.unmap();
        timing.wait_ms+=started.elapsed().as_secs_f64()*1000.;
        let (origin,extent) = crop(stage.size,raw,workspace.halo,workspace.alignment.max(128));
        let pixels = u64::from(extent[0]) * u64::from(extent[1]);
        if pixels > workspace.capacity {
            // The bounds readback has retired all tile users. Allow eviction
            // on growth without an extra submission on every cropped frame.
            if let Some(tiles) = tiles { tiles.spend(); }
            allocate(engine,encoder,segments,timing,extent)?;
        }
        let workspace=engine.gpu_workspace.as_mut().unwrap();
        for channel in 0..if stage.spectral {3} else {1} {
        let bindings=bindings(workspace,channel,origin,extent);
        let start=std::time::Instant::now();
        #[cfg(test)] if channel==0 {
            let color_bytes = u64::from(count)*16;
            encoder.copy_buffer_to_buffer(&stage.accumulation,0,stage.staging.as_ref().unwrap(),0,color_bytes);
            encoder.copy_buffer_to_buffer(&stage.guides,0,stage.staging.as_ref().unwrap(),color_bytes,u64::from(count)*32);
        }
        if pixels == 0 {
            dispatch(encoder,&self.unpack,&bindings);
            break;
        }
        dispatch(encoder,&self.pack,&bindings);
        {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("OIDN meter"),timestamp_writes:None});
            pass.set_pipeline(&self.meter);
            pass.set_bind_group(0,&bindings,&[]);
            pass.dispatch_workgroups(extent[0].div_ceil(16),extent[1].div_ceil(16),1);
        }
        encoder.copy_buffer_to_buffer(&workspace.bounds,0,&workspace.readback,0,workspace.bounds.size());
        let plane_bytes = pixels * RGB_BYTES as u64;
        // Later spectral passes retain the already filtered normal in OIDN.
        let planes = if !stage.use_guides { 1 } else if channel == 0 { 3 } else { 2 };
        let input_bytes = plane_bytes * planes;
        if let Some(staging) = &workspace.shared.staging {
            encoder.copy_buffer_to_buffer(&workspace.shared.buffer, 0, staging, 0, input_bytes);
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if workspace.shared.staging.is_none() {
            // wgpu's raw encoding mode cannot share an encoder with validated
            // compute passes. Keep the ownership transfer in its own ordered
            // segment, after the pack pass and its resource transitions.
            segments.push(std::mem::replace(encoder,r.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {label:Some("OIDN release ownership")})));
        }
        workspace.shared.ownership(r,encoder,true);
        let (submission,finish)=segments.interop(r,encoder,"after GPU OIDN");
        timing.finish_ms+=finish;
        let (tx, rx) = std::sync::mpsc::channel();
        {
            workspace.readback.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
        }
        let mapped = workspace.shared.staging.as_ref().map(|staging| {
            let (tx, rx) = std::sync::mpsc::channel();
            staging.map_async(wgpu::MapMode::Read, ..input_bytes, move |result| { let _ = tx.send(result); });
            rx
        });
        r.wait(submission)?;
        let filtered = (|| -> Result<()> {
            rx.recv()??;
            let scale = {
                let data = workspace.readback.get_mapped_range(..);
                let cells = bytemuck::cast_slice::<_,f32>(&data[32..]);
                let active = extent[0].div_ceil(16) * extent[1].div_ceil(16);
                super::beauty_scale(cells[..active as usize].iter().copied())
            };
            workspace.readback.unmap();
            workspace.set_extent(extent, scale)?;
            timing.wait_ms+=start.elapsed().as_secs_f64()*1000.;
            if let (Some(mapped), Some(staging)) = (mapped, &workspace.shared.staging) {
                mapped.recv()??;
                let start = std::time::Instant::now();
                {
                    let data = staging.get_mapped_range(..input_bytes);
                    unsafe { (engine.device.api.write)(workspace.shared.oidn.handle as Handle, 0,
                        data.len(), data.as_ptr().cast()); }
                }
                staging.unmap();
                engine.device.check()?;
                timing.pack_ms += start.elapsed().as_secs_f64() * 1000.;
            }
            let start=std::time::Instant::now();
            for (index,filter) in workspace.filters.iter().enumerate() {
                // Normal filtering is independent of tristimulus channel; retain
                // its first result while albedo and beauty are repacked.
                if channel>0 && stage.use_guides && index==1 {continue;}
                unsafe { (engine.device.api.execute)(filter.handle); }
                engine.device.check()?;
            }
            timing.filter_ms+=start.elapsed().as_secs_f64()*1000.;
            Ok(())
        })();
        // Synchronous OIDN execution completes writes before Vulkan reacquires
        // ownership or Metal submits the tracked read on the renderer's queue.
        workspace.shared.ownership(r,encoder,false);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if workspace.shared.staging.is_none() {
            // wgpu can prepend buffer-state barriers to a command buffer at
            // submission. Acquire in a separate, resource-free submission so
            // none of those barriers touch CUDA-owned memory before acquisition.
            // Waiting also retires this raw command's untracked buffer reference
            // on error paths before the workspace can be destroyed.
            let start=std::time::Instant::now();
            let (submission,finish)=segments.interop(r,encoder,"OIDN ownership acquired");
            timing.finish_ms+=finish;
            r.wait(submission)?;
            timing.wait_ms+=start.elapsed().as_secs_f64()*1000.;
        }
        filtered?;
        if workspace.shared.staging.is_some() {
            let start = std::time::Instant::now();
            let mut upload = r.queue.write_buffer_with(&workspace.shared.buffer, 0, plane_bytes.try_into()?)
                .context("could not stage the OIDN output plane")?;
            unsafe { (engine.device.api.read)(workspace.shared.oidn.handle as Handle, 0,
                plane_bytes as usize, upload.slice(..).as_raw_element_ptr().as_ptr().cast()); }
            engine.device.check()?;
            drop(upload);
            timing.upload_ms += start.elapsed().as_secs_f64() * 1000.;
        }
        dispatch(encoder,&self.unpack,&bindings);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_fresh_filters_can_prove_a_shortage_before_shading() {
        let film = ([3840, 2160], true);
        let budget = 8_u64 << 30;
        let minimum = |current| workspace_plan(current, film).minimum_usage(|| Some(budget));
        assert!(minimum(None).is_some_and(|needed| needed > budget));
        assert_eq!(minimum(Some(film)), None);
        assert_eq!(workspace_plan(Some(film), film), WorkspacePlan::Reuse);
        for previous in [([1920, 1080], true), (film.0, false)] {
            assert_eq!(minimum(Some(previous)), None);
            assert_eq!(workspace_plan(Some(previous), film), WorkspacePlan::Replace);
        }
    }

    #[test]
    fn compact_planes_include_neighborhood_and_preserve_pooling_origin() {
        let pixels = 3840 * 2160;
        assert_eq!(packed_bytes(pixels, false), pixels * 12);
        assert_eq!(packed_bytes(pixels, true), pixels * 36);
        assert_eq!(crop([1920,1080],[0;4],96,128), ([0,0],[0,0]));
        assert_eq!(crop([1920,1080],[1120,480,912,688],96,128), ([640,384],[384,512]));
        assert_eq!(crop([1920,1080],[12,19,1920,1080],96,128), ([1792,896],[128,184]));
    }

    #[test]
    #[ignore = "requires real CUDA/HIP/Metal GPU, Slang and pinned OIDN"]
    fn shared_images_match_gpu_host_reference_across_reuse_and_resize() -> Result<()> {
        use wgpu::util::DeviceExt;
        let r=Renderer::new()?;
        // Exercise non-workgroup widths, alpha, background, no guides, retained
        // filters, resolution changes, and repeated handoffs of shared memory.
        // Force the host-staging fallback too; its pre-exposure must match the
        // same independently filtered working-unit reference.
        for cpu in [false, true] {
        if cpu { *r.denoiser.lock().unwrap() = Some(Engine::new()?); }
        for (size,guided,spectral,scale) in [([73,31],true,false,1_f32),([73,31],true,true,131072.),([19,41],false,true,0.03125),([73,31],true,false,131072.)] {
            let count=(size[0]*size[1]) as usize;
            let samples=4;
            let associated:Vec<[f32;4]>=(0..count).map(|i| {
                let alpha=if i%13==0 {0.} else {0.5};
                let rgb=if spectral {[-0.25,0.5,0.125]} else {[(i%17) as f32/17.,0.4,0.8]};
                [alpha*rgb[0]/scale,alpha*rgb[1]/scale,alpha*rgb[2]/scale,alpha].map(|x| x*samples as f32)
            }).collect();
            let guides:Vec<[f32;4]>=(0..count).flat_map(|i| {
                let a=if i%7==0 {0.} else {2.};
                [[0.3*a,0.2*a,0.1*a,a],[0.6*a,0.,0.2*a,0.]]
            }).collect();
            let make=|data:&[[f32;4]]|r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label:Some("OIDN interop test"),contents:bytemuck::cast_slice(data),usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST});
            let accumulation=make(&associated);
            let guide_buffer=make(&guides);
            let output=make(&vec![[0.;4];count]);
            let mut stage=super::super::Stage::new(&r,&Denoiser::default(),&accumulation,&output,&guide_buffer,true,guided,size)?;
            stage.spectral=spectral;
            let device=r.denoiser.lock().unwrap().as_ref().unwrap().device.clone();
            ensure!(device.gpu!=cpu,"test must exercise the requested OIDN backend");
            let mut bytes=bytemuck::cast_slice(&associated).to_vec();
            bytes.extend_from_slice(bytemuck::cast_slice(&guides));
            let Inputs {mut color,mut albedo,normals,..}=unpack_inputs(&bytes,samples,count,true);
            let mut reference=Engine {gpu_workspace:None,device,color:None,output:None,albedo:None,normal:None};
            if spectral {
                for rgb in color.iter_mut().chain(albedo.iter_mut()) { *rgb=spectral_color(*rgb,false); }
            }
            for rgb in &mut color {for c in rgb {*c*=scale;}}
            if spectral {reference.denoise_spectral(&Denoiser::default(),size,&mut color,&albedo,&normals,guided)?;}
            else {reference.denoise(&Denoiser::default(),size,&mut color,&albedo,&normals,guided)?;}
            for rgb in &mut color {for c in rgb.iter_mut() {*c/=scale;}}
            if spectral {for rgb in &mut color { *rgb=spectral_color(*rgb,true); }}
            let mut encoder=r.device.create_command_encoder(&Default::default());
            stage.run(&r,&mut encoder,samples,scale,&mut Timing::default(),&mut crate::command_finish::Segments::default(), None)?;
            let readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:(count*16) as u64,
                usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
            encoder.copy_buffer_to_buffer(&output,0,&readback,0,(count*16) as u64);
            let submission=r.queue.submit([encoder.finish()]);
            let (tx,rx)=std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read,..,move |v| {let _=tx.send(v);});
            r.wait(Some(submission))?;rx.recv()??;
            let data=readback.get_mapped_range(..);
            for (i,pixel) in data.chunks_exact(16).enumerate() {
                let actual:[f32;4]=std::array::from_fn(|c| f32::from_ne_bytes(pixel[c*4..c*4+4].try_into().unwrap()));
                let mut expected=associated[i].map(|x|x/samples as f32);
                // Production installs the filtered associated colour as it is.
                if guides[2*i][3]>0. {for c in 0..3 {expected[c]=color[i][c];}}
                for c in 0..4 {assert!((actual[c]-expected[c]).abs()*(if c<3 {scale} else {1.})<2e-4,"{size:?} guided={guided} pixel {i}: {actual:?} != {expected:?}");}
            }
            drop(data);readback.unmap();
        }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn common_setup_shares_gpu_denoise_io() -> Result<()> {
    let renderer = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
    ))?;
    crate::pipelines::warm_common_stages(&renderer)?;
    let warmed = renderer.pipelines.denoise_io.get().context("setup denoise I/O")?;
    let created = renderer.compiler.created();
    assert!(Arc::ptr_eq(&Stage::shared(&renderer)?, warmed));
    assert_eq!(renderer.compiler.created(), created);
    renderer.errors.check()
}
