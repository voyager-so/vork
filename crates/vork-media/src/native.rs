//! Owns the libav demux cursor from stream discovery through the last indexed picture.
use crate::{MediaRevision, NativeMatrix, Picture, Streams, revision::pixel_tool};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    ffi::{CStr, c_char, c_void},
    os::fd::{AsFd, AsRawFd},
    ptr::NonNull,
    sync::{OnceLock, mpsc::{Receiver, sync_channel}},
    thread::{self, JoinHandle},
};

#[repr(C)]
#[derive(Default)]
struct StreamFacts {
    codec: *const c_char,
    pixel_format: *const c_char,
    space: *const c_char,
    transfer: *const c_char,
    primaries: *const c_char,
    alpha: *const c_char,
    duration: i64,
    width: i32,
    height: i32,
    time_num: i32,
    time_den: i32,
    rate_num: i32,
    rate_den: i32,
    channels: i32,
    attached: i32,
    has_rotation: i32,
    rotation: i32,
    frame_cropping: i32,
}

#[repr(C)]
#[derive(Default)]
struct PictureFacts {
    pts: i64,
    raw_pts: i64,
    position: i64,
    key: i32,
    matrix: i32,
    has_rotation: i32,
    rotation: i32,
}

unsafe extern "C" {
    fn vork_inspection_configuration(format: &mut u32, codec: &mut u32) -> *const c_char;
    fn vork_inspection_open(
        fd: i32,
        parameters: *const c_void,
        result: &mut *mut c_void,
        messages: &mut *mut c_char,
    ) -> i32;
    fn vork_inspection_error(status: i32, text: *mut c_char, size: usize);
    fn vork_inspection_free_log(text: *mut c_char);
    fn vork_inspection_close(inspection: *mut c_void);
    fn vork_inspection_format(inspection: *mut c_void, duration: &mut i64) -> *const c_char;
    fn vork_inspection_stream(inspection: *mut c_void, video: i32, facts: &mut StreamFacts) -> i32;
    fn vork_inspection_video_parameters(inspection: *mut c_void) -> *mut c_void;
    fn vork_inspection_free_parameters(parameters: *mut c_void);
    fn vork_inspection_incomplete_prefix(inspection: *mut c_void, limit: i32) -> i32;
    fn vork_inspection_start_pictures(inspection: *mut c_void, uncropped: i32) -> i32;
    fn vork_inspection_next(
        inspection: *mut c_void,
        width: i32,
        height: i32,
        facts: &mut PictureFacts,
    ) -> i32;
}

/// Keep stream and codec metadata in step with the selected pixel tools. In
/// particular an older MOV demuxer can omit the newer decoder's clean aperture.
pub(crate) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let (mut format, mut codec) = (0, 0);
        let config = unsafe { vork_inspection_configuration(&mut format, &mut codec) };
        if config.is_null() {
            return false;
        }
        // Equal ABI versions alone permit a build with demuxers or decoders
        // disabled. Compare the build configuration before any input open.
        pixel_tool().is_some_and(|tool| tool.versions == (format, codec)
            && unsafe { CStr::from_ptr(config) }.to_bytes() == tool.configuration.as_bytes())
    })
}

fn error_text(status: i32) -> String {
    let mut text = [0; 128];
    unsafe {
        vork_inspection_error(status, text.as_mut_ptr(), text.len());
        CStr::from_ptr(text.as_ptr()).to_string_lossy().into_owned()
    }
}

pub(crate) struct VideoParameters(NonNull<c_void>);

// The handle refers to an immutable, owned copy of the codec parameters.
unsafe impl Send for VideoParameters {}
unsafe impl Sync for VideoParameters {}

impl VideoParameters {
    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.0.as_ptr()
    }
}

impl Drop for VideoParameters {
    fn drop(&mut self) {
        unsafe { vork_inspection_free_parameters(self.0.as_ptr()) }
    }
}

pub(crate) struct Inspection(NonNull<c_void>);

// One mutex owns this cursor. No FFmpeg callback borrows the calling thread.
unsafe impl Send for Inspection {}

impl Drop for Inspection {
    fn drop(&mut self) {
        unsafe { vork_inspection_close(self.0.as_ptr()) }
    }
}

impl Inspection {
    pub(crate) fn open(revision: &MediaRevision, streams: Option<&Streams>) -> Result<Option<Self>> {
        let fd = revision.as_fd().as_raw_fd();
        let mut cursor = std::ptr::null_mut();
        let mut messages = std::ptr::null_mut();
        // The native cursor duplicates the live descriptor before reading.
        let parameters = streams.map_or(std::ptr::null(), Streams::video_parameters);
        let status = unsafe { vork_inspection_open(fd, parameters, &mut cursor, &mut messages) };
        if status > 0 {
            return Ok(None);
        }
        if status < 0 {
            let messages = unsafe {
                let text = string(messages).unwrap_or_default();
                vork_inspection_free_log(messages);
                text
            };
            anyhow::bail!("cannot probe {}: {messages}/dev/fd/0: {}",
                revision.original().display(), error_text(status));
        }
        Ok(Some(Self(NonNull::new(cursor).expect("successful inspection returns a cursor"))))
    }

    pub(crate) fn streams(&mut self, revision: &MediaRevision) -> Result<Streams> {
        let mut duration = i64::MIN;
        // The strings belong to FFmpeg and remain alive until this cursor closes.
        let name = unsafe { string(vork_inspection_format(self.0.as_ptr(), &mut duration)) };
        revision.check_format(&name.unwrap_or_default())?;
        let mut streams = Streams::new(
            self.stream(true),
            self.stream(false),
            time(duration, 1, 1_000_000),
        );
        let params = unsafe { vork_inspection_video_parameters(self.0.as_ptr()) };
        streams.video_parameters = NonNull::new(params).map(VideoParameters);
        Ok(streams)
    }

    fn stream(&mut self, video: bool) -> Option<Value> {
        let mut facts = StreamFacts::default();
        if unsafe { vork_inspection_stream(self.0.as_ptr(), i32::from(video), &mut facts) } == 0 {
            return None;
        }
        let base = format!("{}/{}", facts.time_num, facts.time_den);
        let mut stream = json!({
            "codec_name": unsafe { string(facts.codec) },
            "time_base": base,
            "duration": time(facts.duration, facts.time_num, facts.time_den),
        });
        if video {
            stream["codec_type"] = json!("video");
            stream["pix_fmt"] = json!(unsafe { string(facts.pixel_format) });
            stream["color_space"] = json!(unsafe { string(facts.space) });
            stream["color_transfer"] = json!(unsafe { string(facts.transfer) });
            stream["color_primaries"] = json!(unsafe { string(facts.primaries) });
            stream["width"] = json!(facts.width.max(0));
            stream["height"] = json!(facts.height.max(0));
            stream["avg_frame_rate"] = json!(format!("{}/{}", facts.rate_num, facts.rate_den));
            stream["disposition"] = json!({"attached_pic": facts.attached});
            if let Some(alpha) = unsafe { string(facts.alpha) } {
                stream["tags"] = json!({"alpha_mode": alpha});
            }
            let mut side = Vec::new();
            if facts.has_rotation != 0 {
                side.push(json!({"side_data_type": "Display Matrix", "rotation": facts.rotation}));
            }
            if facts.frame_cropping != 0 {
                side.push(json!({"side_data_type": "Frame Cropping"}));
            }
            stream["side_data_list"] = json!(side);
        } else {
            stream["codec_type"] = json!("audio");
            stream["channels"] = json!(facts.channels.max(0));
        }
        Some(stream)
    }

    pub(crate) fn pictures(self, source_raster: Option<[u32; 2]>) -> Result<PictureCursor> {
        let uncropped = i32::from(source_raster.is_some());
        let status = unsafe { vork_inspection_start_pictures(self.0.as_ptr(), uncropped) };
        ensure!(status >= 0, "probe displayed video frames failed: {}", error_text(status));
        let [width, height] = source_raster.unwrap_or_default();
        Ok(PictureCursor {
            inspection: self,
            width: width.try_into()?,
            height: height.try_into()?,
        })
    }
}

unsafe fn string(value: *const c_char) -> Option<String> {
    (!value.is_null()).then(|| unsafe { CStr::from_ptr(value) }.to_string_lossy().into_owned())
}

fn time(ticks: i64, num: i32, den: i32) -> Option<String> {
    (ticks != i64::MIN).then(|| format!("{:.6}", (f64::from(num) / f64::from(den)) * ticks as f64))
}

/// Retain the decoder's read-ahead with a bounded queue of picture facts.
const PICTURE_READ_AHEAD: usize = 256;
// Broken inputs with a known short prefix must emit their demux/decoder
// diagnostics during admission. Bound the extra decode to two queuefuls.
const INCOMPLETE_SCAN_LIMIT: i32 = 2 * PICTURE_READ_AHEAD as i32;

type PictureResult = Result<Option<Picture>>;

pub(crate) struct PictureReader {
    receiver: Option<Receiver<PictureResult>>,
    worker: Option<JoinHandle<()>>,
    incomplete_prefix: bool,
}

impl PictureReader {
    pub(crate) fn start(mut cursor: PictureCursor) -> Result<Self> {
        let incomplete_prefix = unsafe {
            vork_inspection_incomplete_prefix(cursor.inspection.0.as_ptr(), INCOMPLETE_SCAN_LIMIT) != 0
        };
        let (sender, receiver) = sync_channel(PICTURE_READ_AHEAD);
        let worker = thread::Builder::new()
            .name("vork-picture-index".into())
            .spawn(move || loop {
                let result = cursor.next();
                let done = !matches!(result, Ok(Some(_)));
                if sender.send(result).is_err() || done {
                    break;
                }
            })
            .context("probe displayed video frames")?;
        Ok(Self { receiver: Some(receiver), worker: Some(worker), incomplete_prefix })
    }

    pub(crate) fn validation_prefix(&self) -> Option<usize> {
        self.incomplete_prefix.then_some(INCOMPLETE_SCAN_LIMIT as usize)
    }

    pub(crate) fn next(&mut self) -> PictureResult {
        self.receiver.as_ref().unwrap().recv().context("probe displayed video frames failed")?
    }
}

impl Drop for PictureReader {
    fn drop(&mut self) {
        // Disconnect first so a worker blocked on a full queue can finish.
        drop(self.receiver.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub(crate) struct PictureCursor {
    inspection: Inspection,
    width: i32,
    height: i32,
}

impl PictureCursor {
    pub(crate) fn next(&mut self) -> PictureResult {
        let mut facts = PictureFacts::default();
        let status = unsafe {
            vork_inspection_next(self.inspection.0.as_ptr(), self.width, self.height, &mut facts)
        };
        ensure!(status >= 0, "probe displayed video frames failed: {}", error_text(status));
        if status == 0 {
            return Ok(None);
        }
        ensure!(facts.pts != i64::MIN, "video frame has no presentation timestamp");
        Ok(Some(Picture {
            pts: facts.pts,
            raw_pts: (facts.raw_pts != i64::MIN).then_some(facts.raw_pts),
            position: facts.position,
            key: facts.key != 0,
            matrix: Ok(match facts.matrix {
                1 => Some(NativeMatrix::Bt709),
                2 => Some(NativeMatrix::Bt601),
                _ => None,
            }),
            rotation: (facts.has_rotation != 0).then_some(facts.rotation),
        }))
    }
}
