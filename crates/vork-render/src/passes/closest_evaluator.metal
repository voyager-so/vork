inline bool evaluate_candidate(uint instance,uint object,uint primitive,float2 uv,float3 direction,
    float4x3 inverse,float3 position,ray_data VorkCoveragePayload& payload,
    thread float* result=nullptr,float3 localOrigin=float3(0),float3 localDirection=float3(0),float2 interval=float2(0)) {
    uint words[39]={instance,object,primitive,as_type<uint>(uv.x),as_type<uint>(uv.y),
        as_type<uint>(direction.x),as_type<uint>(direction.y),as_type<uint>(direction.z),
        as_type<uint>(payload.pixel.x),as_type<uint>(payload.pixel.y)};
#ifdef VORK_CLOSEST_VISIBILITY
    words[37]=payload.visibility;
#endif
    words[38]=uint(payload.camera);
    words[22]=as_type<uint>(payload.wavelength);
    for(uint row=0;row<3;++row)
        for(uint col=0;col<4;++col) words[10+4*row+col]=as_type<uint>(inverse[col][row]);
    words[23]=as_type<uint>(position.x);
    words[24]=as_type<uint>(position.y);
    words[25]=as_type<uint>(position.z);
#ifdef VORK_FILTERED_POINTS
    words[26]=as_type<uint>(localOrigin.x);
    words[27]=as_type<uint>(localOrigin.y);
    words[28]=as_type<uint>(localOrigin.z);
    words[29]=as_type<uint>(localDirection.x);
    words[30]=as_type<uint>(localDirection.y);
    words[31]=as_type<uint>(localDirection.z);
    words[32]=as_type<uint>(interval.x);
    words[33]=as_type<uint>(interval.y);
    words[34]=payload.identity.x;
    words[35]=payload.identity.y;
    words[36]=payload.identity.z;
#endif
