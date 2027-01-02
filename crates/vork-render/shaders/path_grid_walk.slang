#ifdef VORK_PATH_CONTEXT
// Local rays retain the world distance parameter. The owner keeps the path
// payload until the walk publishes exactly one endpoint or collision.
struct GridFlight {
    float3 origin;
    uint medium;
    float3 direction;
    float limit;
    float3 weight;
    uint rng;
    float3 prior;
    float cursor;
    float remaining;
    uint shadow;
};

enum GridOutcome : uint { Resume, Transmission, Collision, Invalid };

struct GridEvent {
    GridOutcome kind;
    float distance;
    float rate;
};

// A span ends at a change in majorant or the end of this carrier.
// remaining < 0 requests a new exponential variate. Zero is a valid
// residual at a cell face, including across a run of empty cells.
interface IGridWalk {
    [mutating] float span(uint medium,float3 origin,float3 direction,float cursor,float limit,out float end);
    uint occupied();
    float3 extinction(uint medium,float3 position);
};

GridEvent grid_walk<G:IGridWalk>(G grid,inout GridFlight f,uint budget) {
    // A null collision changes the weight, never the certified span.
    // Recompute at the next face or after a queue handoff.
    float end=f.cursor;
    float rate=0.;
    for(uint step=0u;step<budget && f.cursor<f.limit;++step) {
        if(f.cursor>=end)
            rate=grid.span(f.medium,f.origin,f.direction,f.cursor,f.limit,end);
        if(!(end>f.cursor && end<=f.limit && rate>=0. && isfinite(rate)))
            return GridEvent(GridOutcome.Invalid,f.cursor,rate);
#ifdef VORK_GRID_EMISSION
        // Flame may emit in a vacuum. Give every occupied chord support
        // even when its certified extinction bound is exactly zero.
        if(f.shadow==0u && grid.occupied()!=0u) rate=max(rate,grid_source_floor);
#endif
        if(f.remaining<0.) f.remaining=-log(1.-path_random(f.rng));
        let tau=rate*(end-f.cursor);
        if(f.remaining>=tau) {
            f.remaining-=tau;
            f.cursor=end;
            continue;
        }
        f.cursor=min(end,max(f.cursor+f.remaining/rate,asfloat(asuint(f.cursor)+1u)));
        if(f.cursor==end) {
            f.remaining=0.;
            continue;
        }
        f.remaining=-1.;
        let position=f.origin+f.direction*f.cursor;
        float3 sigma;
#ifdef VORK_GRID_EMISSION
        // The authored point already has extinction. Do not resample soot.
        if(f.shadow==0u) sigma=grid_emit(grid.occupied(),position,f.weight,rate);
        else
#endif
        sigma=grid.extinction(f.medium,position);
        if(!all(sigma>=0. && sigma<=rate))
            return GridEvent(GridOutcome.Invalid,f.cursor,rate);
        let ratio=sigma/rate;
        if(f.shadow!=0u) {
            f.weight*=1.-ratio;
            if(!any(f.weight>0.)) return GridEvent(GridOutcome.Transmission,f.limit,0.);
        } else {
            MediumChannelFlight channels={f.prior};
            if(path_random(f.rng)<channels.event_probability(ratio)) {
                f.weight/=channels.vertex_density(sigma);
                return GridEvent(GridOutcome.Collision,f.cursor,rate);
            }
            f.weight*=channels.survived(ratio,false);
            f.prior=channels.prior;
        }
    }
    return GridEvent(f.cursor<f.limit ? GridOutcome.Resume : GridOutcome.Transmission,f.cursor,0.);
}

#endif
