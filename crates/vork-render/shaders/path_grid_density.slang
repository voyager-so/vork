#ifdef VORK_PATH_CONTEXT
// The descriptor lives in the retained medium table. Density uses the
// existing std.grid sampler, including its motion and sparse indirections.
// The event stage still owns scattering, emission and phase evaluation.
struct GridDensity : IGridWalk {
    uint occupied() { return 1u; }
    float4x4 inverse;
#ifdef VORK_SPATIAL_MAJORANTS
    uint directory;
    uint object;
    [mutating] void init(MediumInstance instance,uint medium,bool first,float extent) {
        let offset=material_words[instance.context.input_base-REG_MEDIUM_SPATIAL_DIRECTORY_BACK];
        let rate=asfloat(grid_word(grid_word(medium+1u)));
        directory=offset!=0u && (!first || rate*extent>64.) ? frame.medium.x+offset : 0u;
        object=instance.object;
    }
#endif
    float span(uint medium,float3 origin,float3 direction,float cursor,float limit,out float end) {
        end=limit;
        let rate=asfloat(grid_word(grid_word(medium+1u)));
#ifdef VORK_SPATIAL_MAJORANTS
        if(directory!=0u && rate*(limit-cursor)>1.) {
            PathMediumInterval interval={};
            interval.majorant=rate;
            interval.spatial_directory=directory;
            interval.spatial_object=object;
            return spatial_span(interval,origin,direction,cursor,limit,end);
        }
#endif
        return rate;
    }
    float3 extinction(uint medium,float3 position) {
        let grid=grid_word(medium);
        let sample_value=grid_lookup(grid,mul(float4(position,1.),inverse).xyz);
        let density=grid_word(medium+5u)!=0u ? saturate(sample_value) : max(0.,sample_value);
        return density*asfloat(uint3(grid_word(medium+2u),
            grid_word(medium+3u),grid_word(medium+4u)));
    }
}

// Boundary crossings and spatial cell faces both terminate a constant-rate
// span. Every null proposal within it shares the same active carriers.
struct GridList : IGridWalk {
    uint candidates;
    uint active;
    uint occupied() { return active; }
    bool first;
    float extent;
    [mutating] float span(uint medium,float3 origin,float3 direction,float cursor,float limit,out float end) {
        active=0u;
        end=limit;
        float sum=0.;
        for(uint bits=candidates;bits!=0u;bits&=bits-1u) {
            let i=uint(firstbitlow(bits));
            let boundary=volume_interval_boundary(volume_descriptor(i),origin,direction,cursor,limit,~0u,false);
            end=min(end,boundary.x);
            if(boundary.y==0.) continue;
            active|=1u<<i;
            GridDensity grid={};
            let at=medium+6u*i;
#ifdef VORK_SPATIAL_MAJORANTS
            grid.init(volume_instance_binding(i,true),at,first,extent);
#endif
            float face;
            sum=medium_majorant_add(sum,grid.span(at,origin,direction,cursor,end,face));
            end=min(end,face);
        }
        return sum;
    }
    float3 extinction(uint medium,float3 position) {
        float3 sum=0.;
        for(uint bits=active;bits!=0u;bits&=bits-1u) {
            let i=uint(firstbitlow(bits));
            GridDensity grid={};
            grid.inverse=volume_instance_binding(i,true).context.inverse;
            sum+=grid.extinction(medium+6u*i,position);
        }
        return sum;
    }
}
#endif
