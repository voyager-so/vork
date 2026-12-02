import decoupled_slots;

public struct FragmentRegion {
    FragmentLayout layout;
    public uint2 origin;
    public uint2 extent;

    public __init(uint capacity, uint2 origin, uint2 extent) {
        this.layout = FragmentLayout(capacity, extent.x, extent.y);
        this.origin = origin;
        this.extent = extent;
    }

    public uint capacity() { return layout.capacity; }
    public uint record(uint index) { return layout.record(index); }
    public uint head(uint layer, uint2 pixel) { return layout.head(layer, pixel - origin); }
    public uint depth(uint sample, uint2 pixel, uint samples) {
        return layout.depth(sample, pixel - origin, samples);
    }
}

public FragmentRegion decode_fragment_region(RWStructuredBuffer<uint> words) {
    return FragmentRegion(words[2], uint2(words[5], words[6]), uint2(words[7], words[8]));
}
