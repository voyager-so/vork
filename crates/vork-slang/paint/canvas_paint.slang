// Values interpolated over an existing path's fill or stroke coverage.
public struct PaintContext
{
    public float2 position;
    public float2 uv;
    public float2 stroke_uv;
    public float time;
    // Shaped text, in node-local pixels. Indices are zero-based.
    public float4 glyph_box; // left, top, right, bottom
    public float2 glyph_uv;
    public uint glyph_index;
    public uint glyph_count;
    public uint line_index;
    public uint index_in_line;
    public uint run_index;
};

// Associated RGBA in the current canvas working space, sampled at normalized UV.
public float4 sample(Image image, float2 uv, PaintContext ctx)
{
    return sample_slot(image.slot, uv, ddx_fine(uv), ddy_fine(uv));
}
