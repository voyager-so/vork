public float3 reflection_reconstruction_response(float3 reflected) {
    return max(reflected,float3(.04));
}

// Exchange the same amount in opposite directions. Each ring has eight taps,
// the weights sum to at most one, and missing taps leave their weight at home.
// Mass includes response and coverage so the sum is conserved after both are
// restored, even when the two receivers have different responses or counts.
public float3 reflection_exchange(float3 own,float3 tap,float3 mass,float3 tap_mass,int stride,float affinity) {
    let weight=(.05/float(min(stride,8)))*affinity;
    return (tap-own)*(min(mass,tap_mass)*weight);
}
