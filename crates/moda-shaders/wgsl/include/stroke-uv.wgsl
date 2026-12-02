fn decodeStrokeAlong(encoded: f32, crossesSeam: bool) -> f32 {
    // The tessellator negates all three along values on a seam triangle.
    // The flat flag still identifies it when a paint sample is extrapolated.
    let along = select(encoded, -encoded, crossesSeam);
    return clamp(select(along, along - 1.0, crossesSeam && along > 1.0), 0.0, 1.0);
}
