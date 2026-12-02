// Welford M2 occupies variance. Each exposure has trailing records for
// the frame-wide and 8x8 tile RGB variances measured after the common pilot samples.
public struct PathMoment {
    public float4 mean;
    public float4 variance;
    public uint stopped;
};
public uint path_pilot_count(uint cap) {return max(16u,uint(sqrt(float(cap))));}

public float path_rgb_m2(PathMoment moment) {
    return dot(max(moment.variance.xyz, float3(0.)), float3(1.));
}
