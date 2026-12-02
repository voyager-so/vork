// The host maps each refusal to an input field and its required range.
public enum CameraCalibrationStatus : uint {
    Valid = 0,
    Lens = 1,
    SensorWidth = 2,
    SensorHeight = 3,
    OrthoScale = 4,
    Projection = 5,
    FocusDistance = 6,
    FocusObjectDepth = 7,
    ApertureFstop = 8,
    ApertureBlades = 9,
    ApertureRatio = 10,
};

// A projective acceleration certificate, evaluated with the same Inputs as camera().
// screen: NDC x/y scale and translation; clip: near, far, orthographic, enabled.
// aperture: radius in metres, focus depth in metres, blade count, rotation radians.
// shape: aperture x/y ratio. enabled=0 explicitly declares no projective calibration.
public struct CameraCalibration {
    public float4 screen = float4(0.);
    public float4 clip = float4(0.);
    public float4 aperture = float4(0.);
    public float4 shape = float4(1., 0., 0., 0.);
    // A refusal supplies the offending value. The host skips the certificate vectors.
    public CameraCalibrationStatus status = CameraCalibrationStatus.Valid;
    public float invalid_value = 0.;
};
