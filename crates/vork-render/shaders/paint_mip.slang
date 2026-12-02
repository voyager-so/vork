#include "movie_half.slangh"

[[vk::binding(0, 0)]] Texture2D<float4> previous : register(t0);
[[vk::binding(1, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> target : register(u0);
[[vk::binding(2, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> reduction : register(u1);

[shader("compute")]
[numthreads(8,8,1)]
void reduce(uint3 id : SV_DispatchThreadID)
{
    uint2 size, old;
    target.GetDimensions(size.x, size.y);
    if (any(id.xy >= size)) return;
    previous.GetDimensions(old.x, old.y);
    // Express each overlap in integer units of 1/destination_extent. An odd
    // side contributes its final texel, including at the narrowest level.
    uint2 lo = id.xy * old;
    uint2 hi = lo + old;
    float4 sum = 0.;
    float denominator = float(size.x) * float(size.y);
    for (uint y = lo.y/size.y; y < (hi.y + size.y - 1u)/size.y; ++y) {
        uint wy = min(hi.y,(y+1u)*size.y) - max(lo.y,y*size.y);
        for (uint x = lo.x/size.x; x < (hi.x + size.x - 1u)/size.x; ++x) {
            uint wx = min(hi.x,(x+1u)*size.x) - max(lo.x,x*size.x);
            float area = float(wx) * float(wy) / denominator;
            sum += previous.Load(int3(x,y,0))*area;
        }
    }
    float4 value = sum / (float(old.x)*float(old.y)/denominator);
    target[id.xy] = round_to_half(value);
    if (any(size > 1u)) reduction[id.xy] = value;
}
