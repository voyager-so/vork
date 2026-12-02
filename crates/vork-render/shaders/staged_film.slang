#ifdef VORK_PATH_SAMPLING_CONTEXT
bool begin_path_sample(bool adaptive,uint2 xy,uint width,uint height,uint index,out PathMoment moment) {
    let pixel=xy.y*width+xy.x;
    moment = {};
    if (!adaptive) return true;
    if (index == 0u) {
        path_moments[pixel].stopped = 0u;
        return true;
    }
    moment = path_moments[pixel];
    if (moment.stopped == 0u) {
        let cap = uint(frame.temporal.y);
        let pilot = path_pilot_count(cap);
        if (index < pilot) return true;
        let tile = (xy.y / 8u) * ((width + 7u) / 8u) + xy.x / 8u;
        let opposite = (xy.x + xy.y + 1u) & 1u;
        let budget = path_moments[width * height + 1u + tile].variance;
        let scale = path_moments[width * height].variance[opposite];
        // Compare marginal RGB error with the frame scale at the cap.
        // Coverage uses the least settled pixel of the same independent pilot tile.
        let count = float(index);
        let fraction = count * (count + 1.) / (float(cap) * (float(cap) + 1.));
        let alpha_threshold = path_settings.adaptive.x;
        let alpha_limit = alpha_threshold * alpha_threshold * count * float(pilot - 1u);
        if (!(budget[opposite] <= scale * fraction && budget[2u + opposite] <= alpha_limit)) return true;
        path_moments[pixel].stopped = 1u;
    }
    // Repeat the stopped mean so ordinary exposure accumulation keeps it fixed.
    path_output[xy] = moment.mean;
    if (path_settings.environment.w != 0u) {
        path_guides[pixel * 2u] *= float(index + 1u) / float(index);
        path_guides[pixel * 2u + 1u].xyz *= float(index + 1u) / float(index);
    }
    return false;
}
void add_walk_count(uint word,uint count) {
    uint previous;InterlockedAdd(shader_errors[word],count,previous);
    if(previous>0xffffffffu-count) InterlockedAdd(shader_errors[word+1u],1u);
}
void finish_path_sample(uint pixel, uint index, float4 value, PathMoment moment) {
    let delta = value - moment.mean;
    moment.mean += delta / float(index + 1u);
    if (index < path_pilot_count(uint(frame.temporal.y))) {
        path_moments[pixel].variance = moment.variance + delta * (value - moment.mean);
    }
    path_moments[pixel].mean = moment.mean;
}

#ifdef VORK_TEST_POISON_PATH_SAMPLE
void poison_path_sample(uint pixel, uint index, inout float4 value) {
    if (VORK_TEST_POISON_PATH_SAMPLE == 2 || (pixel == 0u && index == 0u)) {
        value.x = asfloat(0x7fc00000u);
    }
}
#endif
#endif
