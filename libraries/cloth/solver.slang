// Original XPBD cloth. Configuration, typed buffers and callbacks precede this include.
// Numerical predicates are dimensionless: divide by the matching power of a
// local edge length (rest length for stretch), or fabric thickness for contact gaps.
// SELF_MARGIN/3 is that thickness, available even without a body collider.
// Written as multiplied comparisons to avoid division by a collapsed scale.
// Lengths and directly computed angles use 1e-6 (squared: 1e-12);
// cancellation-prone Gram determinants use 1e-6 after normalization. Face-region
// distance uses 2.5e-5 of thickness, independent of collider tessellation.
// Normalization has no geometric cutoff. Preserve ordinary arithmetic; scale
// components only when a squared norm underflows or overflows. Weight and UV
// tolerances are unitless.
groupshared float3 cloth_x[CLOTH_VERTICES];
void cloth_contacts_gauss_seidel();
float3 cloth_unit(float3 x) {float l=length(x);if(l>0&&isfinite(l))return x/l;float scale=max(abs(x.x),max(abs(x.y),abs(x.z)));if(scale==0)return float3(0,1,0);x/=scale;return x/length(x);}
float3 cloth_closest(float3 p,float3 a,float3 b,float3 c,out float3 bary) {
 float3 ab=b-a,ac=c-a,ap=p-a;
 float ab2=dot(ab,ab),ac2=dot(ac,ac),bc2=dot(c-b,c-b),abac=dot(ab,ac);
 if(ab2*ac2-abac*abac<=1e-6*ab2*ac2) {
  // A collapsed triangle reduces to its longest edge, including a point.
  float3 start=a,edge=ab,first=float3(1,0,0),last=float3(0,1,0);float e2=ab2;
  if(ac2>e2){edge=ac;last=float3(0,0,1);e2=ac2;}
  if(bc2>e2){start=b;edge=c-b;first=float3(0,1,0);last=float3(0,0,1);e2=bc2;}
  float t=e2>0?saturate(dot(p-start,edge)/e2):0;bary=lerp(first,last,t);return start+t*edge;
 }
 float d1=dot(ab,ap),d2=dot(ac,ap);
 if(d1<=0&&d2<=0){bary=float3(1,0,0);return a;}
 float3 bp=p-b;float d3=dot(ab,bp),d4=dot(ac,bp);
 if(d3>=0&&d4<=d3){bary=float3(0,1,0);return b;}
 float vc=d1*d4-d3*d2;
 if(vc<=0&&d1>=0&&d3<=0){float v=d1/(d1-d3);bary=float3(1-v,v,0);return a+v*ab;}
 float3 cp=p-c;float d5=dot(ab,cp),d6=dot(ac,cp);
 if(d6>=0&&d5<=d6){bary=float3(0,0,1);return c;}
 float vb=d5*d2-d1*d6;
 if(vb<=0&&d2>=0&&d6<=0){float w=d2/(d2-d6);bary=float3(1-w,0,w);return a+w*ac;}
 float va=d3*d6-d5*d4;
 if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){float w=(d4-d3)/((d4-d3)+(d5-d6));bary=float3(0,1-w,w);return b+w*(c-b);}
 float denom=va+vb+vc;
 if(abs(denom)<=1e-6*dot(ab,ab)*dot(ac,ac)){bary=float3(1,0,0);return a;}
 float v=vb/denom,w=vc/denom;bary=float3(1-v-w,v,w);return a+v*ab+w*ac;
}
struct StretchConstraint {
 uint a,b;
 float wa,wb,alpha,rest,lambda;
};
StretchConstraint cloth_load_stretch(uint k,float h) {
 StretchConstraint c;
 c.a=edges_load(2*k);c.b=edges_load(2*k+1);
 c.wa=mass_load(c.a);c.wb=mass_load(c.b);
 c.alpha=stretch_compliance_load(k)/(h*h);c.rest=rest_load(k);c.lambda=lambda_load(k);
 return c;
}
void cloth_project_stretch(inout StretchConstraint c) {
 uint a=c.a,b=c.b;float3 d=cloth_x[b]-cloth_x[a];float l=length(d);
 if(l<=1e-6*c.rest||c.wa+c.wb==0)return;
 float dl=(-(l-c.rest)-c.alpha*c.lambda)/(c.wa+c.wb+c.alpha);
 c.lambda+=dl;float3 q=d*(dl/l);cloth_x[a]-=c.wa*q;cloth_x[b]+=c.wb*q;
}
void cloth_stretch(uint k,float h) {
 var constraint=cloth_load_stretch(k,h);
 cloth_project_stretch(constraint);
 lambda_store(k,constraint.lambda);
}
struct BendConstraint {
 uint4 ids;
 float4 mass;
 float alpha,rest,lambda;
};
BendConstraint cloth_load_bend(uint k,float h) {
 BendConstraint c;
 c.ids=uint4(hinges_load(4*k),hinges_load(4*k+1),hinges_load(4*k+2),hinges_load(4*k+3));
 c.mass=float4(mass_load(c.ids.x),mass_load(c.ids.y),mass_load(c.ids.z),mass_load(c.ids.w));
 c.alpha=bend_compliance_load(k)/(h*h);c.rest=bend_rest_load(k);c.lambda=bend_lambda_load(k);
 return c;
}
void cloth_project_bend(inout BendConstraint constraint) {
 uint a=constraint.ids.x,b=constraint.ids.y,c=constraint.ids.z,d=constraint.ids.w;
 float3 e=cloth_x[b]-cloth_x[a],u=cloth_x[c]-cloth_x[a],v=cloth_x[d]-cloth_x[a];
 float3 n1=cross(e,u),n2=cross(v,e);float e2=dot(e,e),n12=dot(n1,n1),n22=dot(n2,n2);
 if(e2<=1e-12*max(dot(u,u),dot(v,v))||n12<=1e-12*e2*dot(u,u)||n22<=1e-12*e2*dot(v,v))return;
 float el=sqrt(e2),normal_product=n12*n22;
 float cosine=normal_product>0&&isfinite(normal_product)?dot(n1,n2)/sqrt(normal_product):dot(n1/sqrt(n12),n2/sqrt(n22));
 float angle=atan2(dot(cross(n1/sqrt(n12),n2/sqrt(n22)),e/el),cosine);
 float error=angle-constraint.rest;error-=6.28318530718*floor((error+3.14159265359)/6.28318530718);
 float3 gc=-el*n1/n12,gd=-el*n2/n22;float tc=dot(u,e)/e2,td=dot(v,e)/e2;
 float3 ga=-(1-tc)*gc-(1-td)*gd,gb=-tc*gc-td*gd;
 float wa=constraint.mass.x,wb=constraint.mass.y,wc=constraint.mass.z,wd=constraint.mass.w,alpha=constraint.alpha;
 float den=wa*dot(ga,ga)+wb*dot(gb,gb)+wc*dot(gc,gc)+wd*dot(gd,gd)+alpha;
 if(den<=0)return;
 float dl=(-error-alpha*constraint.lambda)/den;constraint.lambda+=dl;
 cloth_x[a]+=wa*dl*ga;cloth_x[b]+=wb*dl*gb;cloth_x[c]+=wc*dl*gc;cloth_x[d]+=wd*dl*gd;
}
void cloth_bend(uint k,float h) {
 var constraint=cloth_load_bend(k,h);
 cloth_project_bend(constraint);
 bend_lambda_store(k,constraint.lambda);
}
// Structural colours stay inside one workgroup; contacts use the whole GPU.
void cloth_integrate(ComputeContext ctx,Inputs inputs) {
 if(ctx.dt>0&&contact_status_load(0)>0)return;
 uint i=ctx.id.x;float h=ctx.dt;
 float3 p=h==0?geometry_POSITION_load(i):p_load(i),v=h==0?float3(0):velocity_load(i);
 old_store(i,p);
 v=exp(-DAMPING*h)*v+cloth_force(i,p,v,ctx.time)*h;
 float3 predicted=mass_load(i)==0?geometry_POSITION_load(i):p+v*h;
 velocity_store(i,v);predicted_store(i,predicted);p_store(i,predicted);
 for(uint k=i;k<CLOTH_EDGES;k+=CLOTH_VERTICES)lambda_store(k,0);
 for(uint k=i;k<CLOTH_HINGES;k+=CLOTH_VERTICES)bend_lambda_store(k,0);
}
static const bool cloth_cache_constraints=CLOTH_VERTICES<=256 && CLOTH_EDGES<=512 && CLOTH_HINGES<=512;
groupshared uint cloth_edge_offsets[cloth_cache_constraints?CLOTH_EDGE_COLORS+1:1];
groupshared uint cloth_bend_offsets[cloth_cache_constraints?CLOTH_BEND_COLORS+1:1];
void cloth_solve(ComputeContext ctx,Inputs inputs) {
 if(contact_status_load(0)>0)return;
 uint lane=ctx.id.x;bool has_contacts=false;
 if(lane==0)for(uint i=0;i<CLOTH_VERTICES;i++)if(contact_count_load(i)>0){has_contacts=true;break;}
 // Each lane owns the same constraints throughout this round. Bound private
 // storage for large meshes, which stream their constraints as before.
 StretchConstraint edges[cloth_cache_constraints && CLOTH_EDGES>0 ? (CLOTH_EDGES+63)/64 : 1];
 BendConstraint bends[cloth_cache_constraints && CLOTH_HINGES>0 ? (CLOTH_HINGES+63)/64 : 1];
 if(cloth_cache_constraints) {
  for(uint i=lane;i<=CLOTH_EDGE_COLORS;i+=64)cloth_edge_offsets[i]=edge_colors_load(i);
  for(uint i=lane;i<=CLOTH_BEND_COLORS;i+=64)cloth_bend_offsets[i]=bend_colors_load(i);
  for(uint k=lane;k<CLOTH_EDGES;k+=64)edges[k/64]=cloth_load_stretch(k,ctx.dt);
  for(uint k=lane;k<CLOTH_HINGES;k+=64)bends[k/64]=cloth_load_bend(k,ctx.dt);
 }
 for(uint i=lane;i<CLOTH_VERTICES;i+=64)cloth_x[i]=p_load(i);
 GroupMemoryBarrierWithGroupSync();
 for(uint iteration=0;iteration<CLOTH_ITERATIONS/CLOTH_ROUNDS;iteration++) {
  for(uint color=0;color<CLOTH_EDGE_COLORS;color++) {
   uint begin=cloth_cache_constraints?cloth_edge_offsets[color]:edge_colors_load(color);
   uint end=cloth_cache_constraints?cloth_edge_offsets[color+1]:edge_colors_load(color+1);
   for(uint k=begin+((lane-begin)&63u);k<end;k+=64) {
    if(cloth_cache_constraints)cloth_project_stretch(edges[k/64]);
    else cloth_stretch(k,ctx.dt);
   }
   GroupMemoryBarrierWithGroupSync();
  }
  for(uint color=0;color<CLOTH_BEND_COLORS;color++) {
   uint begin=cloth_cache_constraints?cloth_bend_offsets[color]:bend_colors_load(color);
   uint end=cloth_cache_constraints?cloth_bend_offsets[color+1]:bend_colors_load(color+1);
   for(uint k=begin+((lane-begin)&63u);k<end;k+=64) {
    if(cloth_cache_constraints)cloth_project_bend(bends[k/64]);
    else cloth_bend(k,ctx.dt);
   }
   GroupMemoryBarrierWithGroupSync();
  }
  if(lane==0&&has_contacts)cloth_contacts_gauss_seidel();
  GroupMemoryBarrierWithGroupSync();
 }
 if(cloth_cache_constraints) {
  for(uint k=lane;k<CLOTH_EDGES;k+=64)lambda_store(k,edges[k/64].lambda);
  for(uint k=lane;k<CLOTH_HINGES;k+=64)bend_lambda_store(k,bends[k/64].lambda);
 }
 for(uint i=lane;i<CLOTH_VERTICES;i+=64)p_store(i,cloth_x[i]);
}
void cloth_publish(ComputeContext ctx,Inputs inputs) {
 uint i=ctx.id.x;float3 p=p_load(i),n=0,t=0,b=0;
 for(uint j=incident_offsets_load(i);j<incident_offsets_load(i+1);j++) {
  uint f=incidents_load(j);uint3 ids=uint3(triangles_load(3*f),triangles_load(3*f+1),triangles_load(3*f+2));
  float3 e1=p_load(ids.y)-p_load(ids.x),e2=p_load(ids.z)-p_load(ids.x);
  n+=cross(e1,e2);
  float2 u=cloth_uv(ids.y)-cloth_uv(ids.x),v=cloth_uv(ids.z)-cloth_uv(ids.x);float det=u.x*v.y-u.y*v.x;
  if(CLOTH_HAS_UV&&abs(det)>1e-12){t+=(v.y*e1-u.y*e2)/det;b+=(-v.x*e1+u.x*e2)/det;}else t+=e1;
 }
 n=cloth_unit(n);float tangent_length2=dot(t,t);t-=dot(t,n)*n;if(dot(t,t)<=1e-12*tangent_length2)t=cross(abs(n.y)<.9?float3(0,1,0):float3(1,0,0),n);
 normal_store(i,n);tangent_store(i,float4(cloth_unit(t),dot(cross(n,t),b)<0?-1.:1.));
 // Preserve integrated velocity: subtracting two world positions each tick
 // loses small accelerations at metre-scale origins. Only projection corrects v.
 velocity_store(i,ctx.dt>0?(mass_load(i)==0?(p-old_load(i))/ctx.dt:velocity_load(i)+(p-predicted_load(i))/ctx.dt):float3(0));
}
