import loop_bound;
// Current area/emission mesh proposal over conservative, immutable source support.
// Read current corners through the consumer's existing hit geometry; own no
// geometry buffers, random stream, footprint or surface/emission evaluator.
import hit_geometry;
import light_tree;
import frame;
import vork_constants;
import stream;

public struct EmitterTriangle { public uint instance; public uint object; public uint primitive; public float2 barycentrics; public float probability; };
public uint emitter_mesh_source<G:IHitGeometry>(G g,uint base, uint source) {
    return base+3u+(g.word(base+2u)&0x3fffffffu)+source*3u;
}
public uint emitter_mesh_leaves(uint count) {return count<=1u ? 1u : (1u<<(firstbithigh(count-1u)+1u));}
// Invert the immutable cumulative triangle counts, independently of weighting.
public EmitterTriangle emitter_mesh_triangle<G:IHitGeometry>(G g,uint base,uint triangle) {
    let count=g.word(base);
    var low=0u;var high=count;
    for(uint comparisons=0u;;comparisons++) {
        if(!(low<high)) break;
        if(loop_exhausted(comparisons,REG_U32_SEARCH_STEPS,REG_LOOP_SITE_EMITTER_TRIANGLE_SEARCH)) return (EmitterTriangle)0;
        let middle=low+(high-low)/2u;if (triangle<g.word(emitter_mesh_source<G>(g,base,middle)+2u)) {high=middle;} else {low=middle+1u;}}
    let record=emitter_mesh_source<G>(g,base,low);
    EmitterTriangle result={};result.instance=g.word(record);result.object=g.word(record+1u);
    result.primitive=triangle-(low==0u ? 0u : g.word(emitter_mesh_source<G>(g,base,low-1u)+2u));
    return result;
}
public struct MeshPlacement {
    public uint record;
    public uint triangleStart;
    public uint count;
    public uint topStart;
    public uint subtree;
    public bool point_row() {return subtree==0xffffffffu;}
    public bool point_disc() {return subtree==0xfffffffdu;}
    public bool point_source() {return subtree>=0xfffffffdu;}
    public bool shared_guide() {return subtree!=0u && !point_source();}
};
public uint mesh_directory<G:IHitGeometry>(G g, uint base) {
    return emitter_mesh_source<G>(g,base,g.word(base));
}
public bool mesh_shared<G:IHitGeometry>(G g,uint base) {return (g.word(base+2u)>>31u)!=0u;}
public uint mesh_top_count<G:IHitGeometry>(G g,uint base) {
    if(mesh_shared<G>(g,base)) return g.word(mesh_directory<G>(g,base));
    return g.word(base+1u);
}
// Offsets are relative to the topology header. Shared placements reuse
// both maps. The uniform component always stays in primitive space.
public uint mesh_permute<G:IHitGeometry>(G g,uint base,uint instance,uint index,bool inverse) {
    if((g.word(base+2u)&0x40000000u)==0u) return index;
    let source=g.word(base+3u+instance);
    let directory=mesh_directory<G>(g,base)+(mesh_shared<G>(g,base) ? 1u+2u*g.word(base) : 0u);
    let offset=g.word(directory+source);
    if(offset==0u) return index;
    let record=emitter_mesh_source<G>(g,base,source);
    let count=g.word(record+2u)-(source>0u ? g.word(record-1u) : 0u);
    return g.word(base+offset+(inverse ? count : 0u)+index);
}
public MeshPlacement mesh_placement<G:IHitGeometry>(G g,uint base,uint source) {
    let rec=emitter_mesh_source<G>(g,base,source);
    let begin=source>0u ? g.word(rec-1u) : 0u;
    MeshPlacement p={rec,begin,g.word(rec+2u)-begin,begin,0u};
    if(mesh_shared<G>(g,base)) {
        let entry=mesh_directory<G>(g,base)+1u+2u*source;
        p.topStart=source>0u ? g.word(entry-2u) : 0u;
        p.subtree=g.word(entry+1u);
    }
    return p;
}
public MeshPlacement mesh_top_placement<G:IHitGeometry>(G g,uint base,uint leaf) {
    uint low=0u, high=g.word(base);
    // At most 32 halvings for the u32 placement count, including a miss.
    for(uint comparisons=0u; comparisons<REG_U32_SEARCH_STEPS && low<high; comparisons++) {
        let mid=low+(high-low)/2u;
        uint end;
        if(mesh_shared<G>(g,base)) end=g.word(mesh_directory<G>(g,base)+1u+2u*mid);
        else end=g.word(emitter_mesh_source<G>(g,base,mid)+2u);
        if(leaf<end) high=mid; else low=mid+1u;
    }
    return mesh_placement<G>(g,base,low);
}
// Sibling means cover equal leaf counts. Form their ratio without adding
// potentially large finite masses; both sampling and PDF reconstruction use it.
// Handle zero endpoints explicitly and saturate the quotient so Vulkan's
// 2.5-ULP division never maps left/(left+0) below 1 (which would descend into
// a zero-weight or padded subtree) or any positive ratio above 1.
public float emitter_mesh_left_probability(float left,float right) {
    if(!(left>0.)) return 0.;
    if(!(right>0.)) return 1.;
    let sum=left+right;
    if(sum>1e-30 && sum<1e30) return saturate(left/sum);
    // Native division can form a reciprocal that flushes to zero for large
    // finite denominators. A shared power-of-two scale preserves the ratio
    // while keeping both reciprocals and products in the normal range.
    let exponent=int((asuint(max(left,right))>>23u)&255u)-127;
    let scale=asfloat(uint(127-exponent/2)<<23u);
    left*=scale;right*=scale;
    if(left>=right) {return left>0. ? saturate(1./(1.+right/left)) : 0.;}
    let ratio=left/right;return saturate(ratio/(1.+ratio));
}
// Caller supplies the current world-space triangle area, never rest-pose area.
public float emitter_mesh_pdf<G:IHitGeometry>(G g,uint base, uint instance, float area, float3 from, float3 point, float3 face) {
    if (g.word(base)==0u || g.word(base+3u+instance)==0xffffffffu) {return 0.;}
    let delta=point-from;let squared=dot(delta,delta);
    // A reconstructed hit can round back to the receiver. There is then
    // no direction for a competing source connection, even on a live face.
    if (squared==0.) return 0.;
    let cosine=abs(dot(face,normalize(delta)));
    return area>0. && cosine>0. ? squared/(area*cosine) : 0.;
}


// Use only the previous position for triangle selection. Both techniques
// can reconstruct the same distribution without retaining a closure.
public struct MeshReceiver { public float4 normal; public FamilyLobes lobes; };
float2 mesh_estimate(StructuredBuffer<float> weights,uint offset,uint leaves,uint index,float3 world,MeshReceiver guide) {
    let node=offset+index;
    let stride=2u*leaves;
    let flux=weights[5u*stride+node];
    if(!(flux>0.)) return float2(0.);
    let delta=float3(weights[stride+node],weights[2u*stride+node],weights[3u*stride+node])-world;
    if(index<leaves) {
        let extent=float3(weights[6u*stride+node],weights[7u*stride+node],weights[8u*stride+node]);
        return finite_group_estimate(delta,extent,float3(0.),flux,guide.normal,guide.lobes);
    }
    let d2=max(dot(delta,delta),1e-12);
    let direction=delta*rsqrt(d2);
    let cosine=dot(guide.normal.xyz,direction);
    let incidence=any(guide.normal.xyz!=0.) ? max(.1,guide.normal.w>0. ? abs(cosine) : cosine) : 1.;
    let area=weights[4u*stride+node]/REG_PI;
    let response=guide.lobes.directional() ? guide.lobes.response(direction,area/d2) : 1.;
    return float2(flux*incidence*response/max(d2,.5*area));
}
public float mesh_family_score<G:IHitGeometry>(G g,uint base,StructuredBuffer<float> weights,float3 world,float4 receiver,FamilyLobes lobes) {
    let leaves=emitter_mesh_leaves(mesh_top_count(g,base));
    MeshReceiver guide={receiver,lobes};
    let score=mesh_estimate(weights,0u,leaves,1u,world,guide);
    // Convert area times radiance to one-sided power. Bound the near term
    // when a receiver lies inside a large, mostly empty box.
    return float(leaves)*REG_PI*.5*(score.y+min(score.x,4.*score.y));
}
// The position-only proposal compares siblings of the same depth. The
// radiometric conversion is common to both, so only squared distances
// and flux enter the ratios. A terminal pair has just one distance.
float2 mesh_distances(StructuredBuffer<float> weights,uint node,uint stride,bool terminal,float3 world) {
    let delta=float3(weights[stride+node],weights[2u*stride+node],weights[3u*stride+node])-world;
    let d2=dot(delta,delta);
    if(terminal) return float2(max(max(d2,REG_LIGHT_TREE_MIN_DISTANCE_SQUARED),weights[4u*stride+node]/(2.*REG_PI)));
    let extent=float3(weights[6u*stride+node],weights[7u*stride+node],weights[8u*stride+node]);
    let near=max(abs(delta)-extent,float3(0.));
    return max(float2(dot(near,near),d2+dot(extent,extent)/6.),float2(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED));
}
float mesh_split(StructuredBuffer<float> weights,uint offset,uint leaves,uint parent,float3 world) {
    let stride=2u*leaves;
    let node=offset+2u*parent;
    let left=weights[node+5u*stride];
    let right=weights[node+5u*stride+1u];
    if(!(left>0.)) return 0.;
    if(!(right>0.)) return 1.;
    let terminal=2u*parent>=leaves;
    // Cross multiply to avoid forming two reciprocals before normalization.
    let a=left*mesh_distances(weights,node+1u,stride,terminal,world);
    let b=right*mesh_distances(weights,node,stride,terminal,world);
    let sum=a+b;
    if(all(sum>1e-30) && all(sum<1e30)) {
        let p=saturate(a/sum);
        return .5*(p.x+p.y);
    }
    // If the distance products exceed the normal range, fall back to
    // positive flux, keeping the same support in both directions.
    return emitter_mesh_left_probability(left,right);
}

public float mesh_branch(StructuredBuffer<float> weights,uint offset,uint leaves,uint node,bool guided,float3 receiver) {
    if(guided) return mesh_split(weights,offset,leaves,node,receiver);
    return emitter_mesh_left_probability(weights[offset+2u*node],weights[offset+2u*node+1u]);
}
uint mesh_descend(StructuredBuffer<float> weights,uint offset,uint leaves,bool guided,float3 receiver,uint target,inout float choice,out float probability) {
    uint node=1u;
    probability=1.;
    let depth=uint(firstbithigh(leaves));
    for(uint level=0u;;level++) {
        if(node>=leaves) break;
        if(loop_exhausted(level,depth,REG_LOOP_SITE_MESH_TREE_DESCENT)) { probability=0.; return 0u; }
        let wl=weights[offset+2u*node];
        let wr=weights[offset+2u*node+1u];
        let p=guided ? mesh_split(weights,offset,leaves,node,receiver) : emitter_mesh_left_probability(wl,wr);
        // Uniform samples already chose a primitive. Follow its rank bits
        // even on zero-mass branches, without conditioning the coordinate.
        bool left=target<leaves ? ((target>>(depth-level-1u))&1u)==0u : choice<p;
        if(!guided && max(wl,wr)<=0.) probability=0.;
        else probability*=(left ? p : 1.-p);
        if(target>=leaves) {
            choice=left ? choice/p : (choice-p)/(1.-p);
            choice=min(choice,asfloat(0x3f7fffffu));
        }
        node=2u*node+(left ? 0u : 1u);
    }
    return node-leaves;
}
// For compact repeated geometry, projected area already spans the
// centroid distribution. Select by area in that local tree. Dispersed
// groups keep position guidance. Re-evaluate after every refit.
bool mesh_local_guidance(StructuredBuffer<float> weights,uint offset,uint leaves) {
    let root=offset+1u;
    let stride=2u*leaves;
    let half=float3(weights[root+6u*stride],weights[root+7u*stride],weights[root+8u*stride]);
    return REG_PI*dot(half,half)>weights[root+4u*stride];
}
float mesh_replay(StructuredBuffer<float> weights,uint offset,uint leaves,uint leaf,bool guided,float3 receiver) {
    float probability=1.;
    for(uint node=leaves+leaf;node>1u;node/=2u) {
        let parent=node/2u;
        if(max(weights[offset+2u*parent],weights[offset+2u*parent+1u])<=0. && !guided) return 0.;
        let p=mesh_branch(weights,offset,leaves,parent,guided,receiver);
        probability*=((node&1u)!=0u ? 1.-p : p);
    }
    return probability;
}
[noinline]
public float mesh_probability<G:IHitGeometry>(G g,uint base,uint instance,uint primitive,StructuredBuffer<float> weights,bool guided,float3 receiver) {
    if(g.word(base)==0u || g.word(base+3u+instance)==0xffffffffu || weights[1]<=0.) return 0.;
    let p=mesh_placement<G>(g,base,g.word(base+3u+instance));
    let leaves=emitter_mesh_leaves(mesh_top_count<G>(g,base));
    let mixture=guided ? (weights[10u*leaves+1u]>0. ? .01 : 1.) : REG_MESH_SOURCE_UNIFORM_MIX;
    let rank=mesh_permute<G>(g,base,instance,primitive,true);
    float weighted=mesh_replay(weights,0u,leaves,p.topStart+(p.subtree==0u ? rank : 0u),guided,receiver);
    if(p.point_source()) {
        weighted/=float(p.count);
    } else if(p.shared_guide()) {
        let local=guided ? mul(object_normal(g.word(p.record+1u)),float4(receiver,1.)).xyz : float3(0.);
        let subLeaves=emitter_mesh_leaves(p.count);
        weighted*=mesh_replay(weights,p.subtree,subLeaves,rank,guided && mesh_local_guidance(weights,p.subtree,subLeaves),local);
    }
    // The defensive component of a shared tree draws a placement and then
    // a primitive on independent coordinates. A single FP32 coordinate
    // cannot address the flattened triangle space of a dense instance set.
    let uniformPdf=mesh_shared<G>(g,base) ? (1./float(g.word(base)))/float(p.count) : 1./float(g.word(base+1u));
    return mixture*uniformPdf+(1.-mixture)*weighted;
}
public float emitter_mesh_probability<G:IHitGeometry>(G g,uint base,uint instance,uint primitive,StructuredBuffer<float> weights) {
    return mesh_probability<G>(g,base,instance,primitive,weights,false,float3(0.));
}
public float mesh_emitter_hit_pdf<G:IHitGeometry>(G g,uint base,StructuredBuffer<float> weights,uint instance,uint primitive,uint object,float2 barycentrics,float3x4 inverse,float3 from,bool guided=false) {
    if(g.word(base)==0u || g.word(base+1u)==0u || g.word(base+3u+instance)==0xffffffffu) {return 0.;}
    let probability=mesh_probability<G>(g,base,instance,primitive,weights,guided,from);
    if(probability<=0.) {return 0.;}
    let geometry=hit_emitter<G>(g,instance,primitive,object,inverse,barycentrics);
    return probability*emitter_mesh_pdf<G>(g,base,instance,geometry.area,from,geometry.point,geometry.face);
}
// High half of bits * count, using 16-bit limbs to keep shader arithmetic
// at 32 bits. The full-width draw can address triangles between lattice taps.
uint point_primitive(uint bits,uint count) {
    let low=bits&0xffffu;let high=bits>>16u;
    let countLow=count&0xffffu;let countHigh=count>>16u;
    let carry=high*countLow+((low*countLow)>>16u);
    let middle=low*countHigh+(carry&0xffffu);
    return high*countHigh+(carry>>16u)+(middle>>16u);
}
public EmitterTriangle mesh_select<G:IHitGeometry>(G g,uint base,float3 u,uint primitiveBits,StructuredBuffer<float> weights,bool guided,float3 receiver,out float2 square) {
    square=float2(0.);
    if(weights[1]<=0.) return emitter_mesh_triangle<G>(g,base,0u);
    let leaves=emitter_mesh_leaves(mesh_top_count<G>(g,base));
    let mixture=guided ? (weights[10u*leaves+1u]>0. ? .01 : 1.) : REG_MESH_SOURCE_UNIFORM_MIX;
    var choice=min(u.x,asfloat(0x3f7fffffu));
    let uniform=u.z<mixture;
    let point=(u.z-(uniform ? 0. : mixture))/(uniform ? mixture : 1.-mixture);
    EmitterTriangle result={};
    var radial=u.y;
    // A rank outside the tree asks descent to sample its own leaf.
    uint target=leaves, rank=0u;
    if(uniform) {
        MeshPlacement placement;
        uint primitive;
        if(mesh_shared<G>(g,base)) {
            let sources=g.word(base);
            let coordinate=choice*float(sources);
            placement=mesh_placement<G>(g,base,min(uint(coordinate),sources-1u));
            primitive=min(uint(u.y*float(placement.count)),placement.count-1u);
            if(!placement.point_source())
                radial=frac(frac(coordinate)+frac(u.y*float(placement.count)));
        } else {
            let count=g.word(base+1u);
            let triangle=min(uint(choice*float(count)),count-1u);
            placement=mesh_top_placement<G>(g,base,triangle);
            primitive=triangle-placement.triangleStart;
        }
        if(!placement.point_source())
            rank=mesh_permute<G>(g,base,g.word(placement.record),primitive,true);
        target=placement.topStart+(placement.subtree==0u ? rank : 0u);
    }
    float weighted;
    let leaf=mesh_descend(weights,0u,leaves,guided,receiver,target,choice,weighted);
    let p=mesh_top_placement<G>(g,base,leaf);
    result.instance=g.word(p.record); result.object=g.word(p.record+1u);
    result.primitive=leaf-p.topStart;
    if(p.point_source()) {
        result.primitive=point_primitive(primitiveBits,p.count);
        weighted/=float(p.count);
    } else if(p.shared_guide()) {
        var primitiveChoice=min(u.y,asfloat(0x3f7fffffu));
        let local=guided ? mul(object_normal(result.object),float4(receiver,1.)).xyz : float3(0.);
        float sub_weighted;
        let subLeaves=emitter_mesh_leaves(p.count);
        result.primitive=mesh_descend(weights,p.subtree,subLeaves,guided && mesh_local_guidance(weights,p.subtree,subLeaves),local,uniform ? rank : subLeaves,primitiveChoice,sub_weighted);
        weighted*=sub_weighted;
        if(!uniform) radial=frac(choice+primitiveChoice);
    }
    result.primitive=mesh_permute<G>(g,base,result.instance,result.primitive,false);
    let uniformPdf=mesh_shared<G>(g,base) ? (1./float(g.word(base)))/float(p.count) : 1./float(g.word(base+1u));
    result.probability=mixture*uniformPdf+(1.-mixture)*weighted;
    square=float2(radial,point);
    return result;
}
public float2 emitter_area_barycentrics(float2 square) {
    let radius=sqrt(square.x);
    let b=radius*(1.-square.y);
    return float2(b,radius-b);
}
public EmitterTriangle emitter_mesh_sample<G:IHitGeometry>(G g,uint base,float3 u,uint primitiveBits,StructuredBuffer<float> distribution) {
    float2 square;
    var result=mesh_select<G>(g,base,u,primitiveBits,distribution,false,float3(0.),square);
    result.barycentrics=emitter_area_barycentrics(square);
    return result;
}
// Uniform solid angle on close triangles. The area swept around b fixes
// the sampled meridian; uniform height on that meridian fixes the point.
public struct AngularTriangle { public float3 a,b,c,delta,e1,e2; public float omega; };
public float triangle_angle(float3 a,float3 b,float3 c) {
    return 2.*atan2(abs(dot(a,cross(b,c))),1.+dot(a,b)+dot(b,c)+dot(c,a));
}
public AngularTriangle angular_triangle_world(TriangleWorldEdges triangle,float3 from) {
    AngularTriangle shape={};
    shape.delta=from-triangle.origin;
    shape.e1=triangle.edge1;
    shape.e2=triangle.edge2;
    shape.a=normalize(-shape.delta);
    shape.b=normalize(shape.e1-shape.delta);
    shape.c=normalize(shape.e2-shape.delta);
    // Ray-plane intersection amplifies direction error by the reciprocal
    // cosine. Choose the fallback for the whole triangle, before drawing.
    let face=normalize(cross(shape.e1,shape.e2));
    if(min(abs(dot(face,shape.a)),min(abs(dot(face,shape.b)),abs(dot(face,shape.c))))<=1./2048.) return shape;
    // The angular inverse and solid-angle determinant lose precision when a
    // pair of corner rays nearly cancels. Use the area proposal (and its hit
    // PDF) there. Keep at least twelve mantissa bits in 1 + dot(i,j).
    let closest_to_opposite=min(dot(shape.a,shape.b),min(dot(shape.b,shape.c),dot(shape.c,shape.a)));
    if(1.+closest_to_opposite<=1./2048.) return shape;
    shape.omega=triangle_angle(shape.a,shape.b,shape.c);
    if(!(shape.omega>.02 && shape.omega<5.5)) shape.omega=0.;
    return shape;
}
public AngularTriangle angular_triangle(HitTriangle t,float3 from) {
    return angular_triangle_world(
        triangle_world_edges(t.c[0].POSITION,t.c[1].POSITION,t.c[2].POSITION,object_model(t.object)),
        from);
}
public float2 angular_barycentrics(AngularTriangle shape,float2 sample) {
    let normal=normalize(cross(shape.a,shape.c));
    let tangent=cross(normal,shape.a);
    // For corner = a cos(phi) + tangent sin(phi), the solid-angle
    // determinant gives cot(phi/2) = (k cot(omega/2) - b.t)/(1+a.b).
    // Recover the corner from half-angle coordinates without a search.
    float sine,cosine_half;
    sincos(.5*sample.x*shape.omega,sine,cosine_half);
    let y=(1.+dot(shape.a,shape.b))*sine;
    let x=abs(dot(shape.b,normal))*cosine_half-dot(shape.b,tangent)*sine;
    let corner=((x*x-y*y)*shape.a+(2.*x*y)*tangent)/(x*x+y*y);
    let cosine=dot(corner,shape.b);
    let z=1.-sample.y*(1.-cosine);
    let axis=z*shape.b+sqrt(max(0.,1.-z*z))*normalize(corner-cosine*shape.b);
    let h=cross(axis,shape.e2);
    return float2(dot(shape.delta,h),dot(axis,cross(shape.delta,shape.e1)))/dot(shape.e1,h);
}
public HitEmitterGeometry emitter_triangle_sample<G:IHitGeometry>(
    G g,
    uint instance,
    uint primitive,
    uint object,
    float3x4 inverse,
    float3 world,
    float2 square,
    bool allow_angular,
    out float2 barycentrics,
    out float omega,
) {
    float3 face;
    let triangle=hit_triangle_world_edges<G>(g,instance,primitive,object,inverse,face);
    omega=0.;
    if(allow_angular) {
        let shape=angular_triangle_world(triangle,world);
        omega=shape.omega;
        if(omega>0.) barycentrics=angular_barycentrics(shape,square);
    }
    if(omega<=0.) barycentrics=emitter_area_barycentrics(square);
    return HitEmitterGeometry(triangle.point(barycentrics),face,triangle.area());
}
public float emitter_mesh_surface_pdf<G:IHitGeometry>(
    G g,
    uint base,
    StructuredBuffer<float> weights,
    uint instance,
    uint primitive,
    uint object,
    float3x4 world_to_object,
    float3 from,
    float3 point,
    float3 face,
    bool unclamped,
    bool guided=true,
) {
    if (g.word(base)==0u || g.word(base+3u+instance)==0xffffffffu) {return 0.;}
    let record=instance_hit_record(g,instance);
    float area;
    let kind=hit_geometry_kind(g,record);
    if(kind==REG_HIT_KIND_SPHERE) {
        let pose=point_pose<G>(g,record,primitive);
        let local=mul(world_to_object,float4(point,1.));
        area=sphere_emitter_area(pose.w,normalize(local-pose.xyz),(float3x3)object_model(object),(float3x3)world_to_object);
    } else if(kind==REG_HIT_KIND_DISC) {
        area=disc_emitter_area(point_pose<G>(g,record,primitive).w,point_disc_normal<G>(g,record,primitive),
            (float3x3)object_model(object),(float3x3)world_to_object);
    } else {
        let triangle=hit_triangle_world_edges<G>(g,instance,primitive,object,world_to_object);
        if(unclamped) {
            let shape=angular_triangle_world(triangle,from);
            if(shape.omega>0.) return mesh_probability<G>(g,base,instance,primitive,weights,guided,from)/shape.omega;
        }
        area=triangle.area();
    }
    return emitter_mesh_pdf<G>(g,base,instance,area,from,point,face)*mesh_probability<G>(g,base,instance,primitive,weights,guided,from);
}
