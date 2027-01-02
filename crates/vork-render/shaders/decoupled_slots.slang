// Generated composition binds the layout. Shared programs decode the header.
#ifndef VORK_CAMERA_MAPPED
#define VORK_CAMERA_MAPPED -1
#endif
// The decoupled slots buffer layout (passes/decoupled.rs slot_words), shared by
// the merge and the shade: dense slots, overflow list heads, overflow pool.
import vork_constants;
// A visibility key is object + 1 (zero marks a pixel no triangle covers) and the
// draw's primitive: every draw has its own objects (install), so the object names the draw.
public uint2 visibility_key(uint object, uint primitive) {return uint2(object+1u,primitive);}
// Visibility sample `sample`'s hashed-alpha index and count: the exposure's
// strata (`temporal`, frame.temporal.xy) times its `samples` (frame.sampling.w).
public uint2 visibility_coverage(uint sample, uint samples, float2 temporal) {
    return uint2(uint(temporal.x)*samples+sample,uint(temporal.y)*samples);
}

// Decode the header once when a traversal visits many neighboring pixels.
public struct SlotPool {
    public uint capacity;
    public bool compact;
    public __init(uint count,bool mapped) {
        capacity=count;
        compact=mapped;
    }
    public __init(uint descriptor) {
        capacity=descriptor&0x7fffffffu;
        compact=(descriptor&0x80000000u)!=0u;
    }
}

public struct SlotLayout {
    public uint pixels;
    public uint first_pixel;
    public uint masks;
    public uint stride;
    public __init(uint pixels, uint samples, uint packet_pixels=0u, uint first_pixel=0u) {
        this.first_pixel=first_pixel;
        this.pixels=packet_pixels==0u ? pixels : packet_pixels;
        masks=(samples+31u)/32u;
        stride=REG_VISIBILITY_KEY_WORDS+masks;
    }
    // A slot record index shared by reflection and diffusion: one
    // per dense slot, then one per overflow pool entry.
    public uint record(uint at,bool direct=false) {
        // Direct visibility visits only dense slot zero; its retained records
        // need no space for the other dense slots or an overflow pool.
        if(direct) {return at/(REG_VISIBILITY_SLOTS*stride);}
        let dense=pixels*REG_VISIBILITY_SLOTS;
        let index=select(at<dense*stride,at/stride,dense+(at-entry(0u)-1u)/(1u+stride));
        return index;
    }
    public uint address(uint index) {
        let dense=pixels*REG_VISIBILITY_SLOTS;
        return index<dense ? index*stride : entry(index-dense)+1u;
    }
    public uint diffusion(StructuredBuffer<uint> slots,uint at) {return payload(slots,at,false)*REG_VISIBILITY_DIFFUSION_WORDS;}
    // The pool capacity fits in 31 bits (each entry has at least four
    // words). The high bit selects a map between pool and sorted links.
    public uint map_word(uint index,uint capacity) {
        return entry(capacity)+(index/REG_VISIBILITY_SLOTS)*(REG_VISIBILITY_SLOTS-1u)+index%REG_VISIBILITY_SLOTS-1u;
    }
    public SlotPool pool_info(StructuredBuffer<uint> slots) {
#if VORK_CAMERA_MAPPED >= 0
        let header=slots[pool_word()];
        return SlotPool(VORK_CAMERA_MAPPED!=0 ? header&0x7fffffffu : header,VORK_CAMERA_MAPPED!=0);
#else
        return SlotPool(slots[pool_word()]);
#endif
    }
    public uint payload(StructuredBuffer<uint> slots,uint at,bool direct) {
#if VORK_CAMERA_MAPPED == 0
        return record(at,direct);
#else
        if(direct) return record(at,true);
        return payload_index(slots,at,pool_info(slots));
#endif
    }
    public uint payload_index(StructuredBuffer<uint> slots,uint at,SlotPool pool) {
        let index=record(at);
        if(!pool.compact) return index;
        let dense_count=pixels*REG_VISIBILITY_SLOTS;
        if(index>=dense_count) return pixels+(index-dense_count);
        if(index%REG_VISIBILITY_SLOTS==0u) return index/REG_VISIBILITY_SLOTS;
        return pixels+slots[map_word(index,pool.capacity)];
    }
    // Every consumer follows the same dense/pool list and empty-slot rule.
    public uint first(StructuredBuffer<uint> slots, uint pixel,uint pool=0xffffffffu) {
        let at=dense(pixel,0u);
        if (slots[at]!=0u) {return at;}
        let e=slots[head(pixel)];return e>pool ? 0xfffffffeu : select(e==0u,0xffffffffu,entry(e-1u)+1u);
    }
    public uint next(StructuredBuffer<uint> slots, uint pixel, uint at,uint pool=0xffffffffu) {
        let end=dense(pixel,REG_VISIBILITY_SLOTS);
        if (at<end-stride) {let following=at+stride;if (slots[following]!=0u) {return following;}}
        var e=0u;
        if (at<end) {e=slots[head(pixel)];} else {e=slots[at-1u];}
        return e>pool ? 0xfffffffeu : select(e==0u,0xffffffffu,entry(e-1u)+1u);
    }
    // Dense slot `slot` of `pixel`: its key, then its masks.
    public uint local(uint pixel) {return pixel-first_pixel;}
    public uint dense(uint pixel, uint slot) {return ((local(pixel))*REG_VISIBILITY_SLOTS+slot)*stride;}
    // The word holding `pixel`'s first overflow entry + 1 (0: none).
    public uint head(uint pixel) {return pixels*REG_VISIBILITY_SLOTS*stride+local(pixel);}
    // Pool entry `index`: the next entry + 1, then a key and its masks.
    public uint pool_word() {return pixels*(REG_VISIBILITY_SLOTS*stride+1u);}
    public uint pool_size(StructuredBuffer<uint> slots) {return pool_info(slots).capacity;}
    public uint entry(uint index) {return pool_word()+1u+index*(1u+stride);}
}
// The transparent fragment lists (decoupled_visibility.slang transparent_fragments_fs):
// a header (allocations, the frame's demand once full, capacity, width, height),
// then `capacity` records (the next record + 1, the key, and the batch's samples
// it covers in their mask word), then per pass of a merge batch, the record + 1
// starting each pixel's list.
public struct FragmentLayout {
    public uint capacity;
    public uint width;
    public uint height;
    public __init(uint capacity, uint width, uint height) {this.capacity=capacity;this.width=width;this.height=height;}
    public uint depth(uint sample,uint2 pixel,uint samples) {return head(min(samples,REG_MERGE_BATCH)+sample%REG_MERGE_BATCH,pixel);}
    public uint record(uint index) {return REG_FRAGMENT_HEADER_WORDS+index*REG_FRAGMENT_RECORD_WORDS;}
    public uint head(uint layer, uint2 pixel) {
        return REG_FRAGMENT_HEADER_WORDS+capacity*REG_FRAGMENT_RECORD_WORDS+(layer*height+pixel.y)*width+pixel.x;
    }
}
