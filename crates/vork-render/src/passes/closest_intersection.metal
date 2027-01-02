#ifdef VORK_FILTERED_CURVES
#define VORK_INTERSECTION_TAGS raytracing::instancing,raytracing::triangle_data,raytracing::world_space_data,raytracing::curve_data
#else
#define VORK_INTERSECTION_TAGS raytracing::instancing,raytracing::triangle_data,raytracing::world_space_data
#endif
using VorkIntersectionTable = raytracing::intersection_function_table<VORK_INTERSECTION_TAGS>;
struct VorkTraversal {
    VorkIntersectionTable table;
    VorkCoveragePayload payload;
};
inline float2x4 vork_filtered_intersect(raytracing::instance_acceleration_structure scene,
    float3 origin,float3 direction,float minimum,float maximum,uint mask,float2 pixel,float wavelength,bool camera,thread VorkTraversal* traversal,uint4 identity) {
    raytracing::intersector<VORK_INTERSECTION_TAGS> intersector;
#ifdef VORK_FILTERED_CURVES
    intersector.assume_geometry_type(raytracing::geometry_type::all);
    intersector.assume_curve_basis(raytracing::curve_basis::bezier);
    intersector.assume_curve_type(raytracing::curve_type::flat);
    intersector.assume_curve_control_point_count(4);
#else
#ifdef VORK_FILTERED_POINTS
    intersector.assume_geometry_type(raytracing::geometry_type::all);
#else
    intersector.assume_geometry_type(raytracing::geometry_type::triangle);
#endif
#endif
    intersector.set_triangle_cull_mode(raytracing::triangle_cull_mode::back);
#ifdef VORK_FILTERED_POINTS
    traversal->payload.identity=identity.xyz;
#endif
#ifdef VORK_CLOSEST_VISIBILITY
    traversal->payload.visibility=identity.w;
    if(identity.w!=0u) intersector.force_opacity(raytracing::forced_opacity::non_opaque);
#endif
    traversal->payload.pixel=pixel;
    traversal->payload.wavelength=wavelength;
    traversal->payload.camera=camera;
    auto hit=intersector.intersect(raytracing::ray(origin,direction,minimum,maximum),scene,mask,traversal->table,traversal->payload);
    if(hit.type==raytracing::intersection_type::none) return float2x4(float4(-1,0,0,0),float4(0));
#ifdef VORK_FILTERED_CURVES
    float2 uv=hit.type==raytracing::intersection_type::curve ? float2(-2.0f,hit.curve_parameter) : hit.triangle_barycentric_coord;
#else
    float2 uv=hit.triangle_barycentric_coord;
#endif
#ifdef VORK_FILTERED_POINTS
    if(hit.type==raytracing::intersection_type::bounding_box) uv=float2(-1.0f,0.0f);
#endif
    return float2x4(float4(hit.distance,as_type<float>(hit.instance_id),as_type<float>(hit.user_instance_id),
        as_type<float>(hit.primitive_id)),float4(uv,0,0));
}
#undef VORK_INTERSECTION_TAGS
