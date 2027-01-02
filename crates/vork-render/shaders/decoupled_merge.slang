import loop_bound;
// Decoupled shading: merge one batch of visibility passes' keys into the
// per-pixel slots (decoupled.slang). The slots buffer holds, in order:
// REG_VISIBILITY_SLOTS dense slots per pixel, one overflow list head per pixel,
// then the overflow pool. A dense slot is a key (object + 1, primitive; word 0
// is zero while free) and the mask of samples it covers; a pool entry is
// the next entry + 1 (0 ends the list), then a key and mask. Every distinct key
// keeps its own coverage: a pixel with more keys than dense slots lists the rest.
// Transparent views append a second set of heads and links, sorted by key.
// The original list still records reverse insertion order for shading.
import vork_constants;
import decoupled_slots;
import decoupled_fragment_region;

[[vk::binding(0,0)]] Texture2DArray<uint2> keys;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> slots;
// The pool's allocations attempted this exposure, the most any exposure of the
// frame attempted once the pool was full (zero if it never was; frame.rs grows
// the pool to it), and the pool's entries.
[[vk::binding(2,0)]] RWStructuredBuffer<uint> overflow;
// The batch's transparent fragments (decoupled_visibility.slang transparent_fragments_fs);
// capacity zero when the scene has none.
[[vk::binding(3,0)]] RWStructuredBuffer<uint> fragments;
// The batch's samples first..first+count of samples, one key layer each; first is
// a multiple of the batch size, a divisor of 32, so they share one mask word.
// Metal numbers buffers in declaration order, matching the binding order.
struct MergePass { uint first; uint count; uint samples; uint packet_pixels; uint first_row; uint end_row; };
[[vk::binding(4,0)]] ConstantBuffer<MergePass> merge_pass;
bool invalid_link(uint link,uint trips,uint capacity,uint site) {
    return loop_exhausted(link>capacity ? capacity : trips,capacity,site);
}
uint allocate(SlotLayout layout, uint head) {
    uint n;InterlockedAdd(overflow[0],1u,n);
    var entry=0u;
    if (n>=overflow[2]) {InterlockedMax(overflow[1],n+1u);}
    else {
        let at=layout.entry(n);slots[at]=head;
        for (uint m=0u;m<layout.masks;m++) {slots[at+1u+REG_VISIBILITY_KEY_WORDS+m]=0u;}
        entry=n+1u;
    }
    return entry;
}

// Adds `bits` (mask word `word`) to key k's slot, allocating one if it is new.
// Select first, then update once, and leave the searches by `break`, never by
// `return`: an early return from a nested search makes Mesa's NIR carry the
// `slots` descriptor in a register that only active lanes write. llvmpipe
// before Mesa 26.2 (upstream 63b89856) takes a uniform descriptor from lane 0
// when no lane is active, reads that register's zero and dereferences it.
// Keep the dense search's trip count uniform, including lanes already matched.
bool key_before(uint2 a,uint2 b) {
    return a.x<b.x || (a.x==b.x && a.y<b.y);
}

void insert(uint2 k, uint bits, SlotLayout layout, uint pixel, uint word,
            uint links, inout uint cursor) {
    var found=false;var chosen=0u;var exhausted=false;
    for (uint s=0u;s<REG_VISIBILITY_SLOTS;s++) {
        if (!found) {
            let at=layout.dense(pixel,s);
            if (slots[at]==0u || (slots[at]==k.x && slots[at+1u]==k.y)) {chosen=at;found=true;}
        }
    }
    let head=layout.head(pixel);
    var following=0u;
    if (!found && links!=0u) {
        // Cursor is the link leading to the first possible match. Each
        // sorted run advances it monotonically, even as new keys are spliced
        // into the index. An empty composition list makes any old head stale.
        if (slots[head]!=0u) {
            following=slots[cursor];
            for(uint visits=0u;;visits++) {
                if(following==0u) break;
                if(invalid_link(following,visits,overflow[2],REG_LOOP_SITE_MERGE_SORTED_INSERT)) {exhausted=true;break;}
                let at=layout.entry(following-1u)+1u;
                let key=uint2(slots[at],slots[at+1u]);
                if (!key_before(key,k)) {
                    if (all(key==k)) {chosen=at;found=true;}
                    break;
                }
                cursor=links+following-1u;
                following=slots[cursor];
            }
        }
    } else if (!found) {
        var e=slots[head];
        for(uint visits=0u;e!=0u;visits++) {
            if(invalid_link(e,visits,overflow[2],REG_LOOP_SITE_MERGE_INSERT)) {exhausted=true;break;}
            let at=layout.entry(e-1u)+1u;
            if (slots[at]==k.x && slots[at+1u]==k.y) {chosen=at;found=true;break;}
            e=slots[layout.entry(e-1u)];
        }
    }
    // An exhausted walk was recorded for the host, which refuses the frame.
    if (!found && !exhausted) {
        let e=allocate(layout,slots[head]);
        if (e!=0u) {
            slots[head]=e;chosen=layout.entry(e-1u)+1u;found=true;
            if (links!=0u) {
                slots[links+e-1u]=following;
                slots[cursor]=e;
            }
        }
    }
    if (found) {slots[chosen]=k.x;slots[chosen+1u]=k.y;slots[chosen+word]|=bits;}
}

bool fragment_before(uint a,uint b) {
    return key_before(uint2(fragments[a+1u],fragments[a+2u]),uint2(fragments[b+1u],fragments[b+2u]));
}

// Fragment atomics publish an unordered list. Each merge invocation owns all
// links for its pixel, so it can sort them before assigning persistent slots.
// Bottom-up merge sort needs no extra storage or bound on the layer count.
uint sort_fragments(FragmentRegion list,uint head) {
    let capacity=list.capacity();
    let passes=1u+uint(firstbithigh(capacity));
    uint span=1u;
    for(uint pass=0u;;pass++) {
        if(loop_exhausted(pass,passes,REG_LOOP_SITE_MERGE_PASSES)) return 0u;
        uint visits=0u;
        var left=head;var tail=0u;var runs=0u;
        for(uint run=0u;;run++) {
            if(left==0u) break;
            if(invalid_link(left,run,capacity,REG_LOOP_SITE_MERGE_RUNS)) return 0u;
            runs++;
            var right=left;var left_count=0u;
            for (;left_count<span && right!=0u;left_count++) {
                if(invalid_link(right,left_count,capacity,REG_LOOP_SITE_MERGE_SPLIT)) return 0u;
                right=fragments[list.record(right-1u)];
            }
            var right_count=span;
            for(;left_count!=0u || (right_count!=0u && right!=0u);visits++) {
                if(left_count!=0u && left==0u) {
                    loop_exhausted(capacity,capacity,REG_LOOP_SITE_MERGE_NODES);
                    return 0u;
                }
                if(invalid_link(left,visits,capacity,REG_LOOP_SITE_MERGE_NODES) || invalid_link(right,visits,capacity,REG_LOOP_SITE_MERGE_NODES)) return 0u;
                let take_right=left_count==0u || (right_count!=0u && right!=0u &&
                    fragment_before(list.record(right-1u),list.record(left-1u)));
                let chosen=take_right ? right : left;
                let next=fragments[list.record(chosen-1u)];
                if (take_right) {right=next;right_count--;} else {left=next;left_count--;}
                if (tail==0u) {head=chosen;} else {fragments[list.record(tail-1u)]=chosen;}
                tail=chosen;
            }
            left=right;
        }
        fragments[list.record(tail-1u)]=0u;
        if (runs==1u) {return head;}
        span+=min(span,capacity-span);
    }
}

void insert_fragment(uint at,SlotLayout layout,uint pixel,uint word,uint links,inout uint cursor) {
    insert(uint2(fragments[at+1u],fragments[at+2u]),fragments[at+3u],layout,pixel,word,links,cursor);
}

// Opaque keys retain their first-appearance order. There are at most
// REG_MERGE_BATCH of them, so each can start at the head of the index.
void insert_opaque(uint2 k,uint bits,SlotLayout layout,uint pixel,uint word,uint links,uint root) {
    var cursor=root;
    insert(k,bits,layout,pixel,word,links,cursor);
}

// Distinct keys a batch gathers in registers before touching the slots.
static const uint GATHERED=4u;

[shader("compute")]
[numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void merge(uint3 gid : SV_DispatchThreadID) {
    uint w,h,layers;keys.GetDimensions(w,h,layers);
    if (gid.x>=w || gid.y>=h) {return;}
    let list=decode_fragment_region(fragments);
    let capacity=list.capacity();
    if (any(gid.xy>=list.extent)) {return;}
    gid.xy+=uint2(list.origin.x,max(list.origin.y,merge_pass.first_row));
    if (gid.y>=list.origin.y+list.extent.y || (merge_pass.packet_pixels!=0u && gid.y>=merge_pass.end_row)) {return;}
    if (gid.x>=w || gid.y>=h) {return;}
    let layout=SlotLayout(w*h,merge_pass.samples,merge_pass.packet_pixels,merge_pass.first_row*w);
    let pixel=gid.y*w+gid.x;
    let word=REG_VISIBILITY_KEY_WORDS+merge_pass.first/32u;
    let heads=capacity==0u ? 0u : layout.entry(overflow[2])+(overflow[3]>>31u)*layout.pixels*(REG_VISIBILITY_SLOTS-1u);
    let links=heads==0u ? 0u : heads+layout.pixels;
    let root=heads+layout.local(pixel);
    // Each distinct key of the batch gathers its coverage bits before one slot
    // update, in order of first appearance (the slots' order): an interior pixel
    // touches its slot once per batch, an edge pixel once per triangle.
    uint2 gathered[GATHERED]={};uint bits[GATHERED]={};var n=0u;
    for (uint j=0u;j<merge_pass.count;j++) {
        let k=keys.Load(int4(gid.xy,j,0));
        if (k.x==0u) {continue;}
        let bit=1u<<((merge_pass.first+j)%32u);
        var found=false;
        for (uint t=0u;t<n;t++) {if (all(gathered[t]==k)) {bits[t]|=bit;found=true;break;}}
        if (found) {continue;}
        if (n==GATHERED) {
            for (uint t=0u;t<n;t++) {insert_opaque(gathered[t],bits[t],layout,pixel,word,links,root);}
            n=0u;
        }
        gathered[n]=k;bits[n]=bit;n++;
    }
    for (uint t=0u;t<n;t++) {insert_opaque(gathered[t],bits[t],layout,pixel,word,links,root);}
    // Then the transparent fragments the batch's passes listed for the pixel.
    for (uint layer=0u;capacity!=0u && layer<merge_pass.count;layer++) {
        var head=fragments[list.head(layer,gid.xy)];
        if (head==0u) {continue;}
        var cursor=root;
        if(invalid_link(head,0u,capacity,REG_LOOP_SITE_MERGE_OUTPUT)) return;
        let first=list.record(head-1u);let next=fragments[first];
        if (next==0u) {insert_fragment(first,layout,pixel,word,links,cursor);continue;}
        if(invalid_link(next,0u,capacity,REG_LOOP_SITE_MERGE_OUTPUT)) return;
        let second=list.record(next-1u);
        if (fragments[second]==0u) {
            let swap=fragment_before(second,first);
            insert_fragment(swap ? second : first,layout,pixel,word,links,cursor);
            insert_fragment(swap ? first : second,layout,pixel,word,links,cursor);
            continue;
        }
        head=sort_fragments(list,head);
        var e=head;
        for(uint visits=0u;e!=0u;visits++) {
            if(invalid_link(e,visits,capacity,REG_LOOP_SITE_MERGE_OUTPUT)) return;
            let at=list.record(e-1u);
            insert_fragment(at,layout,pixel,word,links,cursor);
            e=fragments[at];
        }
    }
    // Keep all dense keys through the last batch so repeated samples
    // coalesce even when the payload reservation is exhausted. Only
    // overflow links need payload IDs while visibility is being merged.
    if ((overflow[3]>>31u)!=0u && merge_pass.first+merge_pass.count==merge_pass.samples) {
        var extra=0u;
        for(uint i=1u;i<REG_VISIBILITY_SLOTS;i++) {
            if(slots[layout.dense(pixel,i)]!=0u) {extra++;}
        }
        if(extra!=0u) {
            uint base;InterlockedAdd(overflow[0],extra,base);
            if(base+extra>overflow[2]) {InterlockedMax(overflow[1],base+extra);}
            for(uint i=0u;i<extra;i++) {
                let at=layout.dense(pixel,i+1u);
                if(base+i<overflow[2]) {slots[layout.map_word(at/layout.stride,overflow[2])]=base+i;}
                else {slots[at]=0u;}
            }
        }
    }
}
