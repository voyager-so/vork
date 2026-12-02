fn evaluateTextPaint(PAINT_ARG_local: vec2f, PAINT_ARG_size: vec2f, PAINT_ARG_ink: vec4f, PAINT_ARG_indices: vec4u, PAINT_ARG_run: u32, PAINT_ARG_clock: u32, PAINT_ARG_inputs: u32) -> vec4f {
    let PAINT_ARG_uv = select(vec2f(0.5), PAINT_ARG_local / select(vec2f(1), PAINT_ARG_size, PAINT_ARG_size != vec2f(0)), PAINT_ARG_size != vec2f(0));
    let PAINT_ARG_extent = PAINT_ARG_ink.zw - PAINT_ARG_ink.xy;
    let PAINT_ARG_glyphUV = select(vec2f(0.5), (PAINT_ARG_local - PAINT_ARG_ink.xy) / select(vec2f(1), PAINT_ARG_extent, PAINT_ARG_extent != vec2f(0)), PAINT_ARG_extent != vec2f(0));
    return PAINT_ENTRY(PAINT_ARG_local, PAINT_ARG_uv, vec2f(0), bitcast<f32>(materialWords[PAINT_ARG_clock]), PAINT_ARG_inputs, PAINT_ARG_ink, PAINT_ARG_indices.x, PAINT_ARG_indices.y, PAINT_ARG_indices.z, PAINT_ARG_indices.w, PAINT_ARG_run, PAINT_ARG_glyphUV);
}
