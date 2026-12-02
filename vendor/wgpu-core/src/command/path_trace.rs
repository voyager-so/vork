use alloc::sync::Arc;
use crate::{
    binding_model::BindGroup,
    command::{clear::clear_texture, encoder::EncodingState, ArcCommand, CommandEncoder, CommandEncoderError, EncoderStateError},
    device::queue::TempResource,
    global::Global,
    id::{BindGroupId, CommandEncoderId},
    init_tracker::TextureInitRange,
    resource::ParentDevice,
};

impl Global {
    /// # Safety
    /// The executable must use this device, these descriptor layouts and legal launch dimensions.
    pub unsafe fn command_encoder_trace_path(&self, id: CommandEncoderId, groups: [BindGroupId; 3], launches: alloc::vec::Vec<hal::PathTraceLaunch>) -> Result<(), EncoderStateError> {
        let encoder = self.hub.command_encoders.get(id);
        let mut data = encoder.data.lock();
        data.push_with(|| -> Result<_, CommandEncoderError> {
            #[cfg(feature = "trace")]
            if encoder.device.trace.lock().is_some() { return Err(CommandEncoderError::NativePathTrace); }
            let [scene, material, hits] = groups.map(|id| self.hub.bind_groups.get(id).get());
            Ok(ArcCommand::TracePath {launches, groups: [scene?, material?, hits?]})
        })
    }
}

pub(super) fn encode(state: &mut EncodingState, launches: alloc::vec::Vec<hal::PathTraceLaunch>,
    groups: [Arc<BindGroup>; 3]) -> Result<(), CommandEncoderError> {
    state.device.require_features(wgt::Features::EXPERIMENTAL_PATH_CALLABLES)?;
    let mut scope = state.device.new_usage_scope();
    let indices = &state.device.tracker_indices;
    scope.buffers.set_size(indices.buffers.size());
    scope.textures.set_size(indices.textures.size());
    for (set, group) in [0, 1, 3].into_iter().zip(&groups) {
        group.same_device(state.device)?;
        if set == 0 {
            for launch in &launches { group.validate_dynamic_bindings(set, core::slice::from_ref(&launch.offset))?; }
        } else { group.validate_dynamic_bindings(set, &[])?; }
        state.tracker.bind_groups.insert_single(group.clone());
        unsafe { scope.merge_bind_group(&group.used)?; }
        state.buffer_memory_init_actions.extend(group.used_buffer_ranges.iter().filter_map(|action|
            action.buffer.initialization_status.read().check_action(action)));
        for range in &group.used_texture_ranges {
            for clear in state.texture_memory_actions.register_init_action(range) {
                clear_texture(&clear.texture, TextureInitRange {
                    mip_range: clear.mip_level..clear.mip_level + 1,
                    layer_range: clear.layer..clear.layer + 1,
                }, state.raw_encoder, &mut state.tracker.textures, &state.device.alignments,
                    state.device.zero_buffer.as_ref(), state.snatch_guard, state.device.instance_flags)?;
            }
        }
        state.as_actions.extend(group.used.acceleration_structures.into_iter()
            .map(|tlas| crate::ray_tracing::AsAction::UseTlas(tlas.clone())));
    }
    CommandEncoder::insert_barriers_from_scope(state.raw_encoder, state.tracker, &scope, state.snatch_guard);
    let [scene, material, hits] = groups.each_ref().map(|group| group.try_raw(state.snatch_guard));
    let groups = [scene?, material?, hits?];
    for launch in launches {
        unsafe { launch.pipeline.record(state.raw_encoder, groups, launch.offset, launch.dimensions); }
        state.temp_resources.push(TempResource::PathTrace(launch.pipeline));
    }
    Ok(())
}
