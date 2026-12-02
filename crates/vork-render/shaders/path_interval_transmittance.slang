#ifdef VORK_PATH_CONTEXT
// Accumulate transmission between cursor and segment.end in the current medium.
#if VORK_PATH_HETEROGENEOUS
        if(!segment.valid) {return float3(0.);}
        if(segment.exponential) {
            float3 a,b,g;path_world_exponential(a,b,g);
            let tau=medium_exponential_tau(path_spectrum(a)+path_spectrum(b),dot(g,origin+direction*cursor),dot(g,direction),segment.end-cursor,segment.end==REG_FP32_MAX);
            attenuation*=exp(-tau);
            if(!any(attenuation>float3(0.))) {return float3(0.);}
        }
        if(segment.varying) {
            let validate_only=segment.majorant<=0. && !segment.exponential;
            float candidate=segment.end;
            if(segment.majorant>0.) candidate=medium_candidate(cursor,segment.majorant,rng VORK_WORK_ARGUMENT);
            else if(validate_only) candidate=lerp(cursor,segment.end,path_random(rng));
            // A zero bound still requires one coefficient validation, even if
            // rounding places the sample exactly at the interval endpoint.
            while(validate_only || candidate<segment.end) {
                let point=medium_at(segment,origin+direction*candidate VORK_WORK_ARGUMENT);
                if(!point.valid) {return float3(0.);}
                if(validate_only) break;
                attenuation*=float3(1.)-medium_finite_extinction(point)/segment.majorant;
                if(!any(attenuation>float3(0.))) {return float3(0.);}
                candidate=medium_candidate(candidate,segment.majorant,rng VORK_WORK_ARGUMENT);
            }
        }else
#endif
        {attenuation*=segment.end==REG_FP32_MAX ? medium_infinite_transmittance(segment.extinction) : exp(-segment.extinction*(segment.end-cursor));}
#endif
