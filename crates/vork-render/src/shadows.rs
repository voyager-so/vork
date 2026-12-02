//! Retained raster lighting bindings.
use crate::*;
#[derive(Clone)]
pub(crate) struct Persistent {
    _fibre: Option<std::sync::Arc<crate::fibre_transport::Storage>>,
    _probes: Option<std::sync::Arc<crate::probes::Storage>>,
    pub(crate) changes: std::sync::Arc<std::sync::Mutex<values::LightingTracker>>,
}
impl Persistent {
    pub(crate) fn rebind_probes(&self, probes:std::sync::Arc<crate::probes::Storage>) -> Self {
        let mut replacement=self.clone();
        replacement._probes=Some(probes);
        replacement.changes.lock().unwrap().invalidate_probes();
        replacement
    }
    pub(crate) fn new(s: &InstalledScene) -> Result<Self> {
        let mut changes = values::LightingTracker::default();
        if s.environment.animated() {
            changes.changed(values::LightingKey::EnvironmentInputs, &s.environment.sample_key(0., 0.)?);
        }
        Ok(Self {
            _fibre: s.fibre.as_ref().map(|p| p.storage()),
            _probes: s.probes.as_ref().map(|p| p.storage()),
            changes: std::sync::Arc::new(std::sync::Mutex::new(changes)),
        })
    }
    /// Retained lighting binds alongside this slot's TLAS.
    pub(crate) fn bind(
        &self,
        s: &InstalledScene,
        d: &wgpu::Device,
        rays: Option<&crate::rt::FrameRays>,
    ) -> wgpu::BindGroup {
        let hit_buffers = rays.map(|r| r.hit_bindings()).unwrap_or_default();
        let empty=s.transients.buffer(d,"empty camera resource record",512,wgpu::BufferUsages::STORAGE);
        // Vulkan passthrough uses dense descriptor numbers. Reserve binding 0
        // with the existing empty record so the retained lighting ABI stays fixed.
        let mut entries = vec![entry(0, empty.as_entire_binding())];
        if s.pipelines.ray_shadows {
            let rays=rays.expect("camera ray transport has frame acceleration structures");
            let installed=s.rays.as_ref().expect("camera ray transport is installed");
            entries.push(entry(1,rays.tlas.as_binding()));
            entries.push(entry(2,installed.alpha.as_entire_binding()));
            entries.push(entry(3,wgpu::BindingResource::BufferArray(&hit_buffers)));
        } else {entries.extend((1..4).map(|i|entry(i,empty.as_entire_binding())));}
        let texture=|label,format|s.transients.texture(d,&wgpu::TextureDescriptor {
            label:Some(label),size:wgpu::Extent3d {width:1,height:1,depth_or_array_layers:1},mip_level_count:1,sample_count:1,
            dimension:wgpu::TextureDimension::D2,format,usage:wgpu::TextureUsages::TEXTURE_BINDING,view_formats:&[]
        }).create_view(&wgpu::TextureViewDescriptor {dimension:Some(wgpu::TextureViewDimension::D2),..Default::default()});
        let placeholders=self._fibre.is_none().then(|| [
            texture("empty camera fibre depth",wgpu::TextureFormat::Depth32Float),
            texture("empty camera fibre counts",wgpu::TextureFormat::Rgba32Float),
            texture("empty camera fibre ids",wgpu::TextureFormat::Rg32Uint),
        ]);
        if let Some(fibre)=&self._fibre {entries.extend(fibre.read_bindings(4));} else {
            let [depth,counts,ids]=placeholders.as_ref().unwrap();
            entries.push(entry(4,empty.as_entire_binding()));
            for (binding,view) in [(5,depth),(6,depth),(7,counts),(8,ids)] {entries.push(entry(binding,wgpu::BindingResource::TextureView(view)));}
        }
        let empty_grid=self._probes.is_none().then(||s.transients.buffer(d,"empty probe directory",512,wgpu::BufferUsages::STORAGE));
        if let Some(probes)=&self._probes {entries.extend(probes.read_bindings(9));}
        else {
            entries.extend((9..11).map(|i|entry(i,empty.as_entire_binding())));
            // The writable request directory cannot alias read-only fallbacks
            // in the same dispatch, even when its zero header disables probes.
            entries.push(entry(11,empty_grid.as_ref().unwrap().as_entire_binding()));
        }

        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow read"),
            layout: &s.pipelines.shadow_layout,
            entries: &entries,
        })
    }
}


#[cfg(all(test, vork_private_tests))]
include!("shadows_tests_private.rs");
