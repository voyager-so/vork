import loop_bound;
// Standalone source selection: no material, connection or path imports.
import vork_constants;
public struct LightTreeNode {
    public float4 lower_power;
    public float4 upper_infinite;
    public uint4 links;
    public uint4 source;
};
public bool lamp_bounds_hit(float3 origin,float3 inverse,bool3 parallel,float3 lower,float3 upper,float maximum) {
    if(any(parallel & ((origin<lower) | (origin>upper)))) return false;
    let a=(lower-origin)*inverse;
    let b=(upper-origin)*inverse;
    let near=select(parallel,float3(0.),min(a,b));
    let far=select(parallel,float3(maximum),max(a,b));
    // Subtraction, reciprocal and multiplication round independently.
    // Expand the interval before comparing it with the segment limit.
    let enter=max(max(near.x,near.y),max(near.z,0.));
    let leave=min(min(far.x,far.y),far.z);
    return enter*(1.-REG_FP32_GAMMA7)<=min(leave*(1.+REG_FP32_GAMMA7),maximum);
}
public struct LightTreePick {
    public uint kind;
    public uint identity;
    public uint leaf;
    public float probability;
};
// Record layout (lights/tree.rs Node): upper_infinite.w is the range flag.
// Positive: the subtree holds an infinite source and is scored by power alone.
// Zero: finite. Negative: a finite leaf of a spread area light whose emission
// cone has half angle -w; links.y (otherwise a child) holds its axis as
// REG_LIGHT_TREE_AXIS_STEPS steps of azimuth (low half) and polar angle.
public bool light_tree_infinite(LightTreeNode node) { return node.upper_infinite.w > 0.; }
public bool light_tree_emission_cone(LightTreeNode node, out float3 axis, out float half_angle) {
    axis = float3(0.); half_angle = 0.;
    if (!(node.upper_infinite.w < 0.)) return false;
    let steps = float(REG_LIGHT_TREE_AXIS_STEPS);
    let phi = float(node.links.y & 0xffffu) * (REG_TAU / steps);
    let polar = float(node.links.y >> 16u) * (REG_PI / steps);
    axis = float3(sin(polar) * cos(phi), sin(polar) * sin(phi), cos(polar));
    half_angle = -node.upper_infinite.w;
    return true;
}
// Effective squared distance for a light-tree node: 0 when dark/out-of-cone,
// 1 when infinite (scored by power alone), else clamped squared distance.
float light_tree_distance(LightTreeNode node, float3 point) {
    if (!(node.lower_power.w > 0.)) return 0.;
    if (light_tree_infinite(node)) return 1.;
    float3 center = .5 * node.lower_power.xyz + .5 * node.upper_infinite.xyz;
    float3 radius = .5 * node.upper_infinite.xyz - .5 * node.lower_power.xyz;
    float3 delta = point - center;
#ifndef VORK_NO_AREA_SPREAD
    float3 axis; float half_angle;
    if(light_tree_emission_cone(node,axis,half_angle)) {
        let height=dot(delta,axis);
        let side=length(cross(delta,axis))*cos(half_angle)-height*sin(half_angle);
        if(max(side,-height)>length(radius)) return 0.;
    }
#endif
    float distance = max(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED, max(dot(delta, delta), dot(radius, radius)));
    return isfinite(distance) ? distance : 0.;
}
// Exact endpoints for zero/dominant sibling weights: Vulkan/SPIR-V OpFDiv only
// guarantees 2.5 ULP, so x / (x + 0) can evaluate to 1 - 2^-24 and let
// choice < p enter a zero-power branch (or > 1 and make 1 - p negative).
public float light_tree_branch_ratio(float x, float y, float fallback) {
    float sum = x + y;
    if (!(sum > 0.) || !isfinite(sum)) return fallback;
    if (x <= 0.) return 0.;
    if (y <= 0. || x == sum) return 1.;
    return saturate(x / sum);
}
[noinline]
float light_tree_branch_log(float pa, float da, float pb, float db) {
    float lx = pa > 0. ? log2(pa) - log2(da) : -REG_FP32_MAX;
    float ly = pb > 0. ? log2(pb) - log2(db) : -REG_FP32_MAX;
    float scale = max(lx, ly);
    float x = exp2(lx - scale), y = exp2(ly - scale);
    return light_tree_branch_ratio(x, y, .5);
}
float light_tree_branch(LightTreeNode a, LightTreeNode b, float3 point) {
    float da = light_tree_distance(a, point);
    float db = light_tree_distance(b, point);
    float pa = da > 0. ? a.lower_power.w : 0.;
    float pb = db > 0. ? b.lower_power.w : 0.;
    if (pa == 0. && pb == 0.) return saturate(float(a.links.w) / (float(a.links.w) + float(b.links.w)));
    if (pa == 0.) return 0.;
    if (pb == 0.) return 1.;
    float x = pa / da;
    float y = pb / db;
    float sum = x + y;
    if (x > 0. && y > 0. && isfinite(sum)) return x == sum ? 1. : saturate(x / sum);
    return light_tree_branch_log(pa, da, pb, db);
}
public interface ILightTreeImportance {
    float branch(LightTreeNode left, LightTreeNode right);
}
struct PointLightImportance : ILightTreeImportance {
    float3 point;
    float branch(LightTreeNode left, LightTreeNode right) {
        return light_tree_branch(left, right, point);
    }
}
public float light_tree_probability<I:ILightTreeImportance>(StructuredBuffer<LightTreeNode> nodes, uint leaf, I importance, float uniform_mix) {
    float probability = 1.;
    uint child = leaf;
    // A full binary tree has one internal node per additional source.
    let node_count=1u+2u*(nodes[0].links.w-1u);
    if(loop_invalid_index(child,node_count,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
    for(uint depth=0u;nodes[child].links.z!=0xffffffffu;depth++) {
        if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
        uint parent = nodes[child].links.z;
        if(loop_invalid_index(parent,node_count,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
        uint2 children = nodes[parent].links.xy;
        if(loop_invalid_index(max(children.x,children.y),node_count,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
        float p = importance.branch(nodes[children.x], nodes[children.y]);
        probability *= child == children.x ? p : 1.-p;
        child = parent;
    }
    return uniform_mix / float(nodes[0].links.w)
        + (1. - uniform_mix) * probability;
}
public float light_tree_probability(StructuredBuffer<LightTreeNode> nodes, uint leaf, float3 point) {
    PointLightImportance importance;
    importance.point = point;
    return light_tree_probability<PointLightImportance>(nodes, leaf, importance, REG_LIGHT_TREE_UNIFORM_MIX);
}
// Independent uniform coordinates in [0,1): x chooses the source, y chooses
// the strategy. Do not split x to choose the strategy: that drops source bits.
// Empty tree returns probability zero, leaf MAX.
public LightTreePick light_tree_pick<I:ILightTreeImportance>(StructuredBuffer<LightTreeNode> nodes, uint node_count, I importance, float2 u, float uniform_mix = REG_LIGHT_TREE_UNIFORM_MIX, uint root=0u) {
    LightTreePick result = {}; result.leaf = 0xffffffffu;
    if (node_count == 0u) return result;
    uint node = root; float probability = 1.;
    float choice = clamp(u.x,0.,(1. - REG_FP32_EPSILON * .5));
    bool uniform = u.y < uniform_mix;
    uint rank = min(uint(choice * float(nodes[root].links.w)), nodes[root].links.w-1u);
    for(uint depth=0u;nodes[node].links.x!=0xffffffffu;depth++) {
        if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LIGHT_CHILDREN)) return result;
        uint2 children = nodes[node].links.xy;
        if(loop_invalid_index(max(children.x,children.y),node_count,REG_LOOP_SITE_LIGHT_CHILDREN)) return result;
        float p = importance.branch(nodes[children.x], nodes[children.y]);
        bool left;
        if (uniform) {
            uint count = nodes[children.x].links.w;
            left = rank < count;
            if (!left) rank -= count;
        } else {
            left = choice < p;
            choice = left ? choice/p : (choice-p)/(1.-p);
            // Renormalization can round to 1 even from a half-open input.
            // Preserve [0,1): a subsequent p=1 must not enter a dark subtree
            // and divide by its zero branch mass (#1186).
            choice = min(choice,(1. - REG_FP32_EPSILON * .5));
        }
        probability *= left ? p : 1.-p;
        node = left ? children.x : children.y;
    }
    result.kind=nodes[node].source.x; result.identity=nodes[node].source.y;
    result.leaf=node;
    result.probability=uniform_mix / float(nodes[root].links.w)
        + (1. - uniform_mix) * probability;
    return result;
}
public LightTreePick light_tree_pick(StructuredBuffer<LightTreeNode> nodes, uint node_count, float3 point, float2 u) {
    PointLightImportance importance;
    importance.point = point;
    return light_tree_pick<PointLightImportance>(nodes, node_count, importance, u);
}

// Distribute simultaneous connections over disjoint subtrees. Even a dim
// emitter can be the only unoccluded source on a backlit receiver.
public LightTreePick light_tree_pick_stratum(StructuredBuffer<LightTreeNode> nodes, uint node_count,
    float3 point, float2 u, uint ordinal, uint budget) {
    PointLightImportance importance;
    importance.point=point;
    var root=0u;
    for(uint depth=0u;;depth++) {
        if(budget<=1u) break;
        if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LIGHT_CHILDREN)) break;
        let children=nodes[root].links.xy;
        if(loop_invalid_index(max(children.x,children.y),node_count,REG_LOOP_SITE_LIGHT_CHILDREN)) break;
        let left=nodes[children.x];let right=nodes[children.y];
        let desired=uint(round(float(budget)*importance.branch(left,right)));
        let minimum=budget-min(budget-1u,right.links.w);
        let left_count=clamp(desired,minimum,min(budget-1u,left.links.w));
        if(ordinal<left_count) {
            root=children.x;budget=left_count;
        } else {
            root=children.y;ordinal-=left_count;budget-=left_count;
        }
    }
    return light_tree_pick<PointLightImportance>(nodes,node_count,importance,u,REG_LIGHT_TREE_UNIFORM_MIX,root);
}
// One child as its parent's pair record stores it (lights/tree.rs Node::pair).
// packed.x and the low half of packed.y: half extent of the box, or the lamp of
// a leaf. High half of packed.y: cosine of a spotlight group's enclosing cone.
// packed.z: mean facing or cone axis, and what reflections and refractions show.
// packed.w: node index, then one bit each for infinite and leaf.
public struct LightTreeChild {
    public float4 center_power;
    public uint4 packed;
    public property bool leaf { get { return (packed.w>>31u)!=0u; } }
    public property bool infinite { get { return ((packed.w>>30u)&1u)!=0u; } }
    public property uint index { get { return packed.w&0x3fffffffu; } }
    public property float3 extent { get { return float3(f16tof32(packed.x&0xffffu),f16tof32(packed.x>>16u),f16tof32(packed.y&0xffffu)); } }
    public property float cone_cosine { get { return f16tof32(packed.y>>16u); } }
    public property float3 axis { get { return float3(uint3(packed.z,packed.z>>10u,packed.z>>20u)&1023u)/float(REG_LIGHT_TREE_FACING_STEPS)-1.; } }
    public property bool2 mirrored { get { return (uint2(packed.z>>30u,packed.z>>31u)&1u)!=0u; } }
};
// Convolve the reflected and refracted directions with the angular extent
// of the family. The diffuse component supplies a broad incidence guide.
public struct FamilyLobes {
    public float3 reflected;
    public float3 transmitted;
    public float roughness;
    public float3 weights;
    public bool directional() { return any(weights.yz>0.); }
    public float response(float3 axis,float extent_squared) {
        let width=clamp(roughness*roughness+extent_squared,.002,1.);
        let offset=1.-clamp(float2(dot(axis,reflected),dot(axis,transmitted)),-1.,1.);
        let tail=width+offset;
        return weights.x+dot(weights.yz,width/(tail*tail));
    }
    public float analytic_response(LightTreeNode root,float3 world) {
        if(light_tree_infinite(root)) return 1.;
        let center=.5*root.lower_power.xyz+.5*root.upper_infinite.xyz-world;
        let extent=.5*root.upper_infinite.xyz-.5*root.lower_power.xyz;
        let d2=max(dot(center,center),1e-12);
        return response(center*rsqrt(d2),dot(extent,extent)/d2);
    }
};
// Relative illumination estimates for finite clusters of lamps or triangles.
public float2 finite_group_estimate(float3 center,float3 half,float3 facing,float power,float4 receiver,FamilyLobes lobes) {
        let near=max(abs(center)-half,float3(0.));
        let distances=max(float2(dot(near,near),dot(center,center)+dot(half,half)/6.),float2(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED));
        let inverse=rsqrt(distances);
        // Project the box on the receiver's normal and on the mean facing. Each
        // projection has a largest value and a mean of its positive part, so a
        // box that straddles a horizon keeps the part above it.
        var projected=float2(dot(receiver.xyz,center),-dot(facing,center));
        if(receiver.w>0.) projected.x=abs(projected.x);
        let spread=float2(dot(abs(receiver.xyz),half),dot(abs(facing),half));
        let largest=max(projected+spread,0.);
        let mean=select(projected>=spread,projected,largest*largest/(4.*max(spread,float2(1e-20))));
        float2 incidence=1.;
        if(any(receiver.xyz!=0.)) incidence=clamp(float2(largest.x,mean.x)*inverse,.1,1.);
        let directed=length(facing);
        let emission=max(1.-directed+4.*min(float2(largest.y,mean.y)*inverse,directed),.1);
        // Mean square extent of the box, so a group beside the reflection keeps
        // less mass than one that contains it.
        if(lobes.directional())
            power*=lobes.response(center*rsqrt(max(dot(center,center),1e-12)),dot(half,half)/(3.*distances.y));
        return (power/(4.*REG_PI))*incidence*emission*(inverse*inverse);
}
public float group_branch(float2 x,float2 y,float fallback) {
        let sum=x+y;
        if(all(sum>0.) && all(isfinite(sum))) {
            // Division may round x/x below one, so a dark sibling is exact.
            let left=select(y<=0. || x==sum,float2(1.),saturate(x/sum));
            return .5*(left.x+left.y);
        }
        let near=light_tree_branch_ratio(x.x,y.x,fallback);
        return .5*(near+light_tree_branch_ratio(x.y,y.y,near));
}
public interface ILightTreePairImportance {
    float branch(LightTreeChild left, LightTreeChild right, float fallback);
}
// The same walk over pair records, which follow the tree's 2n-1 nodes.
public LightTreePick light_tree_pair_pick<I:ILightTreePairImportance>(StructuredBuffer<LightTreeNode> nodes, I importance, float2 u, float uniform_mix) {
    LightTreePick result = {}; result.leaf = 0xffffffffu;
    let total = nodes[0].links.w;
    if(total==0u) return result;
    if(total==1u) { result.identity = nodes[0].source.y; result.leaf = 0u; result.probability = 1.; return result; }
    let pairs = 2u*total-1u;
    uint node = 0u, members = total;
    let largest = 1. - REG_FP32_EPSILON * .5;
    float choice = clamp(u.x,0.,largest);
    let uniform = u.y < uniform_mix;
    uint rank = min(uint(choice * float(total)), total-1u);
    float probability = 1.;
    for(uint depth=0u;;depth++) {
        if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LIGHT_CHILDREN)) return result;
        if(loop_invalid_index(node,pairs,REG_LOOP_SITE_LIGHT_CHILDREN)) return result;
        let pair = nodes[pairs+node];
        let a = LightTreeChild(pair.lower_power,pair.links);
        let b = LightTreeChild(pair.upper_infinite,pair.source);
        // Preorder: a left subtree of n lamps fills the 2n-1 records before b.
        let count = (b.index-node)/2u;
        let p = importance.branch(a,b,float(count)/float(members));
        bool left;
        if(uniform) {
            left = rank < count;
            if(!left) rank -= count;
        } else {
            left = choice < p;
            choice = min(left ? choice/p : (choice-p)/(1.-p),largest);
        }
        probability *= left ? p : 1.-p;
        members = left ? count : members-count;
        let packed = left ? a.packed : b.packed;
        node = packed.w&0x3fffffffu;
        if((packed.w>>31u)!=0u) { result.identity = packed.x; break; }
    }
    result.leaf = node;
    result.probability = uniform_mix/float(total)+(1.-uniform_mix)*probability;
    return result;
}
public float light_tree_pair_probability<I:ILightTreePairImportance>(StructuredBuffer<LightTreeNode> nodes, uint leaf, I importance, float uniform_mix) {
    let total = nodes[0].links.w;
    let pairs = 2u*total-1u;
    if(loop_invalid_index(leaf,pairs,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
    float probability = 1.;
    uint child = leaf, parent = nodes[leaf].links.z;
    for(uint depth=0u;parent!=0xffffffffu;depth++) {
        if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
        if(loop_invalid_index(parent,pairs,REG_LOOP_SITE_LIGHT_PARENTS)) return 0.;
        let links = nodes[parent].links;
        let pair = nodes[pairs+parent];
        let b = LightTreeChild(pair.upper_infinite,pair.source);
        let count = (b.index-parent)/2u;
        let p = importance.branch(LightTreeChild(pair.lower_power,pair.links),b,float(count)/float(links.w));
        probability *= child == b.index ? 1.-p : p;
        child = parent; parent = links.z;
    }
    return uniform_mix/float(total)+(1.-uniform_mix)*probability;
}
