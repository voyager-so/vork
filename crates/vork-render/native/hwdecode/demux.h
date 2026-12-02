// The pixel readers each own a demux cursor and hardware surfaces.
#define NV12_METADATA_ONLY
#include "nv12.h"
#include "avformat_io.h"
#include "../../../vork-encode/native/gpu_status.h"

// Positive parser results and expected drain/try-again statuses are control flow.
static inline int video_result(int value) {
  if (value < 0 && value != AVERROR_EOF && value != AVERROR(EAGAIN))
    vork_gpu_report(VORK_LIBAV, value);
  return value;
}

static int open_video_demux(Demux *d, int input_fd, const VideoParameters *params) {
  // The private pixel cursor retains the hardware reader's demux defaults.
  if (video_result(open_demux(d, input_fd, vork_avformat_library(), 0)) < 0)
    return -1;
  d->stream = first_stream(d, AVMEDIA_TYPE_VIDEO);
  int adopted = use_video_parameters(d, params);
  if (adopted < 0 || (adopted && params->rotated))
    return -1;
  if (!adopted) {
    if (video_result(d->avformat_find_stream_info(d->input, NULL)) < 0)
      return -1;
    d->stream = first_stream(d, AVMEDIA_TYPE_VIDEO);
  }
  if (d->stream < 0)
    return -1;
  // FFmpeg CLI autorotates. Defer any display matrix to that reader.
  size_t size;
  if (stream_side_data(d->input->streams[d->stream], AV_PKT_DATA_DISPLAYMATRIX, &size))
    return -1;
  d->packet = d->av_packet_alloc();
  return d->packet ? 0 : -1;
}

int vork_decode_supported_size(int width, int height) {
  return nv12_supported_size(width, height);
}
