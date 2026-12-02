//! Fixed public input and output bounds shared by admission, schemas and help.
//! Device-dependent bounds come from the selected device at runtime.

/// Smallest camera budget accepted by profiles, render-call overrides and the renderer.
pub const MIN_RENDER_SAMPLES: u32 = 1;
/// Offline camera accumulation budget. The precomputed Slang permutations must
/// fit 32-bit arithmetic for this budget, including the shadow sampling domain.
pub const MAX_RENDER_SAMPLES: u32 = 4096;

/// Depth of node hierarchy promised to load and draw. This sizes the JSON
/// envelope and its diagnostic. Scene admission counts JSON containers.
pub const MAX_NODE_DEPTH: usize = 1000;
/// Scene byte and expanded-value admission bounds recursive reads and walks.
/// A child contributes its object and its parent's children array, with 127
/// additional levels for the rest of the document. Session requests add an
/// envelope. Recheck the scene worker's stack reservation if this grows.
pub const MAX_JSON_DEPTH: usize = 2 * MAX_NODE_DEPTH + 127;

/// The audio mixer allocates the entire requested window of stereo frames.
pub const MAX_AUDIO_WINDOW_HOURS: i64 = 1;
pub const MAX_AUDIO_WINDOW_SECONDS: i64 = MAX_AUDIO_WINDOW_HOURS * 60 * 60;

/// Radix-2 FFT window accepted by audio spectrum queries and the FFT itself.
pub const MIN_SPECTRUM_SAMPLES: usize = 4;
pub const MAX_SPECTRUM_SAMPLES: usize = 65_536;

/// Inclusive source frame count allowed for animated glTF export.
pub const MAX_EXPORT_ANIMATION_SAMPLES: u32 = 100_001;
/// Bounds export's animation work and track storage after dependency expansion
/// and again after inserting off-frame authored keys.
pub const MAX_EXPORT_NODE_SAMPLES: u64 = 1_000_000;

/// Maximum printf field width for footage sequences. Frame numbers are u64.
pub const MAX_SEQUENCE_FIELD_DIGITS: usize = 20;

/// Object IDs reserve zero for background and round-trip through a 16-bit channel.
pub const MIN_OBJECT_ID: u32 = 1;
pub const MAX_OBJECT_ID: u32 = u16::MAX as u32;

/// Rec.2100 output peak in cd/m². This is the destination admission bound.
/// PQ's transfer-function normalization is defined independently by ST 2084.
pub const MAX_HDR_PEAK_LUMINANCE: f32 = 10_000.;

/// Numeric CSS font weights admitted for scene text and its styled runs.
pub const MIN_FONT_WEIGHT: f32 = 1.;
pub const MAX_FONT_WEIGHT: f32 = 1000.;

/// FFmpeg's stream-copy MP4 path timestamps frames on a microsecond clock.
pub const MAX_MP4_STREAM_COPY_FPS: u128 = 1_000_000;

/// Shared geometry can fit in memory while its expanded draw work is unbounded.
/// Install checks the aggregate before allocating expanded geometry.
pub const MAX_INSTALL_TRIANGLE_INSTANCES: u64 = u32::MAX as u64;

/// glTF binary headers store total GLB length in an unsigned 32-bit field.
pub const MAX_GLB_BYTES: usize = u32::MAX as usize;

macro_rules! frame_field {
    ($width:literal) => {
        /// Minimum output frame digits for PNG directories and EXR sequences.
        /// Image writing, sidecar naming and output ownership use this width.
        pub const OUTPUT_FRAME_DIGITS: usize = $width;

        /// Required field in an EXR output filename, including for stills.
        pub const EXR_FRAME_FIELD: &str = concat!("%0", stringify!($width), "d");
    };
}
frame_field!(6);
