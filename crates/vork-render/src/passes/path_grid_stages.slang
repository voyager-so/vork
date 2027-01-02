// Up to 32 carriers share one mask per membership plane. Phase storage
// holds four scalars for each carrier beyond the locally cached first.
uint grid_row(uint index) {
    let planes=3u+4u*(volume_domain_count()-1u);
    return path_settings.queue_layout.w+planes*path_settings.propagation.y+VORK_GRID_FLIGHT_WORDS*index;
}
void grid_store3(uint at,float3 v) {
    for(uint i=0;i<3;i++) path_pixels[at+i]=asuint(v[i]);
}
float3 grid_load3(uint at) {
    return asfloat(uint3(path_pixels[at],path_pixels[at+1],path_pixels[at+2]));
}
bool grid_interval(uint at,float3 origin,float3 direction,float limit,bool primary,bool shadow) {
    path_pixels[at]=uint(GridOutcome.Transmission);
    path_pixels[at+1]=0u;
    path_pixels[at+2]=0u;
    grid_store3(at+5,1.);
    grid_store3(at+8,1.);
    path_pixels[at+11]=0u;
    path_pixels[at+22]=0u;
    path_pixels[at+12]=0u;
    if(!(limit>0.)) return false;
    float start=limit,end=0.,chords=0.;
    let count=volume_domain_count();
    uint candidates=0u;
    for(uint i=0u;i<count;i++) {
        let desc=volume_descriptor(i);
        if(shadow && (objects[medium_word(desc)].metadata.y&REG_RAY_SHADOW)==0u) continue;
        let boundary=volume_interval_boundary(desc,origin,direction,0.,limit,~0u,primary);
        let enter=boundary.y!=0. ? 0. : boundary.x;
        if(!(enter<limit)) continue;
        let exit_distance=boundary.y!=0. ? boundary.x : volume_interval_boundary(desc,origin,direction,enter,limit,~0u,primary).x;
        if(enter<exit_distance) {
            chords+=exit_distance-enter;
            start=min(start,enter);
            end=max(end,exit_distance);
            candidates|=1u<<i;
        }
    }
    path_pixels[at+22]=candidates;
    if(!(start<end)) return false;
    path_pixels[at]=uint(GridOutcome.Resume);
    path_pixels[at+1]=asuint(start);
    path_pixels[at+2]=asuint(end);
    path_pixels[at+3]=asuint(start);
    path_pixels[at+4]=asuint(-1.);
    // Empty gaps must not dilute a low-density source proposal.
    path_pixels[at+17]=asuint(min(chords,end-start));
    return true;
}
void prepare_grid(uint3 id) {
    let at=grid_row(id.x);
    let slot=closest_slot(id);
    path_pixels[at]=uint(GridOutcome.Transmission);
    if(path_pixels[column_address(PathColumn.RayEvent,slot)]==0u || nominal_controls()) return;
    let ray=path_segment_ray(slot);
    let kind=EndpointKind(path_pixels[column_address(PathColumn.FilmFlags,slot)]&(film_analytic_emitter|uint(EndpointKind.Geometry)));
    let endpoint=kind==EndpointKind.Open ? REG_FP32_MAX : asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    let primary=camera_segment(slot);
    let limit=max(0.,(primary ? min(ray.TMax,endpoint) : endpoint)-ray.TMin);
    let origin=ray.Origin+ray.Direction*ray.TMin;
    var rng=path_pixels[column_address(PathColumn.Rng,slot)];
    path_pixels[at+16]=rng;
    path_pixels[at+20]=~0u;
    path_pixels[at+21]=asuint(1.);
    if(!grid_interval(at,origin,ray.Direction,limit,primary,false)) return;
    let start=asfloat(path_pixels[at+1]);
    let extent=asfloat(path_pixels[at+2])-start;
    float probability;
    let source=medium_segment_source<Unspecialized>(origin,ray.Direction,limit,rng,probability);
    let arc=medium_light_arc<Unspecialized>(origin+ray.Direction*start,ray.Direction,extent,source,medium_sampler(slot),false,rng);
    path_pixels[at+20]=source;
    path_pixels[at+21]=asuint(probability);
    path_pixels[at+12]=asuint(arc.projection);
    path_pixels[at+13]=asuint(arc.height);
    path_pixels[at+14]=asuint(arc.lower);
    path_pixels[at+15]=asuint(arc.upper);
    if(arc.upper>arc.lower) {
        let t=arc.projection+arc.height*tan(lerp(arc.lower,arc.upper,path_random(rng)));
        if(t>=0. && t<extent && arc.pdf(t)>0.) path_pixels[at+11]=asuint(start+t);
    }
    path_pixels[at+16]=rng;
}
#ifdef VORK_GRID_EMISSION
static float grid_source_floor;
static float3 grid_radiance;
static float3 grid_throughput;
// The proposal process has intensity rate per world metre. Score the
// source before the real/null decision, including the last proposal.
float3 grid_emit(uint mask,float3 position,float3 weight,float rate) {
    float3 sigma=0.;
    for(uint bits=mask;bits!=0u;bits&=bits-1u) {
        let i=uint(firstbitlow(bits));
        let instance=volume_instance_binding(i,true);
        let sample=path_medium_coefficients(instance.program,position,instance.context);
        check_declared_extinction(sample,instance.context.input_base);
        if(!valid_medium_point(sample)) {
            path_boundary_error(REG_PATH_MEDIUM_INVALID,instance.program);
            return -1.;
        }
        sigma+=sample.absorption+sample.scattering;
        let value=component_emission(i+1u,sample.emission,position,instance);
        grid_radiance+=film_emission(instance.object,grid_throughput*weight*value/rate);
    }
    return sigma;
}
#endif
void walk_grid(uint3 id,bool shadow) {
    let first=path_settings.authored_flight.z==0u;
    // Word 23 is a separate index list. No flight state occupies it.
    if(!first) id.x=path_pixels[grid_row(id.x)+23u];
    let at=grid_row(id.x);
    float3 origin,direction;
    if(shadow) {
        let record=connection_record(id.x);
        let destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
        origin=connection_vector(record,connection_origin_word);
        direction=connection_vector(record,connection_direction_word);
        if(first) {
            path_pixels[at]=uint(GridOutcome.Transmission);
            grid_store3(at+5,1.);
            if(is_ao_result(result_slot(destination),destination) || !any(walk_vector(connection_base()+3u*destination)!=0.)) return;
            if(!grid_interval(at,origin,direction,connection_distance(record),false,light_shadow_connection(record))) return;
            path_pixels[at+16]=pixel_hash(path_pixels[connection_word(record,PATH_CONNECTION_SEED)]^REG_SAMPLING_STREAM_VOLUME_RESIDUAL);
        }
    } else {
        if(path_pixels[at]!=uint(GridOutcome.Resume)) return;
        let ray=path_segment_ray(closest_slot(id));
        origin=ray.Origin+ray.Direction*ray.TMin;
        direction=ray.Direction;
    }
    if(path_pixels[at]!=uint(GridOutcome.Resume)) return;
    GridFlight f={};
    let first_budget=64u;
    f.medium=frame.medium.x+material_words[frame.medium.x+5u];
    f.rng=path_pixels[at+16];
    f.cursor=asfloat(path_pixels[at+3]);
    f.remaining=asfloat(path_pixels[at+4]);
    f.prior=first ? float3(1./3.) : grid_load3(at+17);
    let extent=asfloat(path_pixels[at+2])-asfloat(path_pixels[at+1]);
#ifdef VORK_GRID_LIST
    GridList grid={};
    grid.candidates=path_pixels[at+22];
    grid.first=first;
    grid.extent=extent;
#else
    let instance=volume_instance_binding(0u,true);
    GridDensity grid={};
    grid.inverse=instance.context.inverse;
#ifdef VORK_SPATIAL_MAJORANTS
    grid.init(instance,f.medium,first,extent);
#endif
#endif
#ifdef VORK_GRID_EMISSION
    let slot=closest_slot(id);
    grid_throughput=load_vector(PathColumn.ThroughputR,slot);
    // Integration publishes its selected light point after consuming this
    // leg. Until then that slot can hold a partial source sum across slices.
    let pending=medium_word_at(MediumColumn.LightPoints,0u)+MediumColumn.LightPointsWidth*slot;
    grid_source_floor=first ? 1./asfloat(path_pixels[at+17]) : asfloat(path_pixels[pending+3]);
    grid_radiance=first ? float3(0.) : grid_load3(pending);
    path_camera_pixel=slot_pixel(slot);
    if(path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    continuation_emission_pdf=has_volume_sources() && !camera_segment(slot)
        ? max(0.,asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)])) : 0.;
    continuation_emission_origin=load_vector(PathColumn.LastWorldX,slot);
#endif
    // Form each world point before the inverse transform, just as the
    // collision consumer does. Reassociation loses low bits far from zero.
    f.origin=origin;
    f.direction=direction;
    for(uint pass=0;pass<2;pass++) {
        let guide=!shadow && asfloat(path_pixels[at+11])>0.;
        f.shadow=uint(guide || shadow);
        f.limit=asfloat(path_pixels[at+(guide ? 11 : 2)]);
        f.weight=grid_load3(at+(guide ? 8 : 5));
        let budget=first ? first_budget : 4096u-first_budget;
        let event=grid_walk(grid,f,budget);
        grid_store3(at+(guide ? 8 : 5),f.weight);
        if(guide && event.kind==GridOutcome.Transmission) {
            path_pixels[at+11]=asuint(-f.limit);
            f.cursor=asfloat(path_pixels[at+1]);
            f.remaining=-1.;
            continue;
        }
        path_pixels[at]=uint(event.kind);
        break;
    }
    path_pixels[at+16]=f.rng;
    path_pixels[at+3]=asuint(f.cursor);
    path_pixels[at+4]=asuint(f.remaining);
    // Prior is live only on resumption. A completed camera flight hands
    // integration the emission delta, leaving the original radiance intact
    // for lighting passes and denoising guides.
    let resume=path_pixels[at]==uint(GridOutcome.Resume);
#ifdef VORK_GRID_EMISSION
    if(resume) {
        grid_store3(pending,grid_radiance);
        path_pixels[pending+3]=asuint(grid_source_floor);
    }
    grid_store3(at+17,resume ? f.prior : grid_radiance);
#else
    grid_store3(at+17,resume ? f.prior : float3(0.));
#endif
    if(first && path_pixels[at]==uint(GridOutcome.Resume)) {
        uint base=0u;
        let count=WaveActiveCountBits(true);
        if(WaveIsFirstLane()) reserve_queue(shadow ? PATH_QUEUE_GRID_SHADOW_RESUME : PATH_QUEUE_GRID_CAMERA_RESUME,count,base);
        let index=WaveReadLaneFirst(base)+queue_lane_offset();
        path_pixels[grid_row(index)+23u]=id.x;
    }
}
