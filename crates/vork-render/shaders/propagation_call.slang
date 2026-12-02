// The stage supplies the current flight and the installed input offset.
// Only the authored unit sees the implementation of propagation_dispatch.
public struct PropagationCall {
    public float3 position;
    public float3 direction;
    public float previous_distance;
    public bool escaped;
    public float time;
    public uint base;
    public float distance;
    public float3 radiance;
    public uint status;
};
// Compare exact states at exponentially spaced checkpoints (Brent). Traversal
// order and callback count stay unchanged. Callers supply the changing state
// that can end the flight even when its geometric orbit repeats.
public struct PropagationCycle {
    uint3 position,direction,weight;
    uint previous,remaining,rng,period,age;
    [mutating] public bool repeats(float3 p,float3 d,float prev,float left,float3 gain,uint seed) {
        if(period!=0u && all(position==asuint(p)) && all(direction==asuint(d)) &&
            previous==asuint(prev) && remaining==asuint(left) && all(weight==asuint(gain)) && rng==seed) {
            return true;
        }
        if(age==period) {
            position=asuint(p);direction=asuint(d);previous=asuint(prev);
            remaining=asuint(left);weight=asuint(gain);rng=seed;
            period=period==0u ? 1u : (period<=0x7fffffffu ? period*2u : 0xffffffffu);
            age=0u;
        }
        age++;
        return false;
    }
};
