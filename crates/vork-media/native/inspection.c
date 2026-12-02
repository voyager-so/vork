// In-process stream facts and an incremental, software-decoded picture clock.
#include "avformat_io.h"
#include "avformat_library.h"
#include <libavutil/pixdesc.h>
#include <pthread.h>

// Header probes capture stderr and report it only on refusal. Picture probes
// inherit stderr. Preserve that distinction even though discovery is shared.
typedef struct {
  char *text;
  size_t length;
  int print_prefix;
} ProbeLog;

static void *format_library;
static __typeof__(&av_log_default_callback) default_log;
static __typeof__(&av_log_format_line2) format_log;
static __typeof__(&av_strerror) error_string;
static _Thread_local ProbeLog *header_log;
static _Thread_local int picture_logging, picture_error_logged;

static void media_log(void *context, int level, const char *format, va_list args) {
  ProbeLog *log = header_log;
  if (!log) {
    if (!picture_logging || level <= AV_LOG_ERROR) {
      picture_error_logged = 1;
      default_log(context, level, format, args);
    }
    return;
  }
  if (level > AV_LOG_ERROR)
    return;

  int prefix = log->print_prefix;
  va_list copy;
  va_copy(copy, args);
  int length = format_log(context, level, format, copy, NULL, 0, &prefix);
  va_end(copy);
  if (length <= 0 || (size_t)length >= SIZE_MAX - log->length)
    return;
  size_t capacity = log->length + (size_t)length + 1;
  char *text = realloc(log->text, capacity);
  if (!text)
    return;
  log->text = text;
  format_log(context, level, format, args, text + log->length,
             length + 1, &log->print_prefix);
  log->length += length;
}

static void load_avformat(void) {
  format_library = open_avformat();
}

void *vork_avformat_library(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, load_avformat);
  return format_library;
}

#define INSPECT_FUNCS(F) F(av_buffer_alloc) \
  F(av_buffer_unref) \
  F(avcodec_parameters_alloc) \
  F(avcodec_parameters_free) \
  F(av_dict_get) \
  F(av_get_pix_fmt_name) \
  F(avformat_index_get_entries_count) \
  F(avformat_index_get_entry) \
  F(avcodec_get_name) \
  F(av_color_space_name) \
  F(av_color_transfer_name) \
  F(av_color_primaries_name) \
  F(av_display_rotation_get) \
  F(avcodec_find_decoder) \
  F(avcodec_alloc_context3) \
  F(avcodec_parameters_to_context) \
  F(avcodec_open2) \
  F(avcodec_receive_frame) \
  F(avcodec_send_packet) \
  F(avcodec_free_context) \
  F(av_frame_alloc) \
  F(av_frame_unref) \
  F(av_frame_free) \
  F(av_frame_get_side_data)

// Verify the inspector's full symbol set before opening the first input.
const char *vork_inspection_configuration(unsigned *format, unsigned *codec) {
  void *library = vork_avformat_library();
  if (!library)
    return NULL;
#define FIND_AV(fn) if (!dlsym(library, #fn)) return NULL;
  DEMUX_FUNCS(FIND_AV)
  INSPECT_FUNCS(FIND_AV)
#undef FIND_AV
  __typeof__(&avformat_version) format_version = dlsym(library, "avformat_version");
  __typeof__(&avcodec_version) codec_version = dlsym(library, "avcodec_version");
  __typeof__(&avformat_configuration) format_config = dlsym(library, "avformat_configuration");
  __typeof__(&avcodec_configuration) codec_config = dlsym(library, "avcodec_configuration");
  __typeof__(&av_log_set_callback) set_callback = dlsym(library, "av_log_set_callback");
  default_log = dlsym(library, "av_log_default_callback");
  format_log = dlsym(library, "av_log_format_line2");
  error_string = dlsym(library, "av_strerror");
  if (!format_version || !codec_version || !format_config || !codec_config || !set_callback ||
      !default_log || !format_log || !error_string)
    return NULL;
  *format = format_version();
  *codec = codec_version();
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 10, 100)
  // Older headers cannot read the crop metadata newer pixel tools apply.
  if (*codec >= AV_VERSION_INT(61, 10, 100))
    return NULL;
#endif
  const char *configuration = format_config();
  if (strcmp(configuration, codec_config()) != 0)
    return NULL;
  set_callback(media_log);
  return configuration;
}

void vork_inspection_error(int status, char *text, size_t size) {
  error_string(status, text, size);
}

void vork_inspection_free_log(char *text) {
  free(text);
}

typedef struct {
  Demux media;
  INSPECT_FUNCS(AV_FIELD)
  AVCodecContext *codec;
  AVFrame *frame;
  ProbeLog discovery;
} Inspection;

typedef struct {
  const char *codec, *pixel_format, *space, *transfer, *primaries, *alpha;
  int64_t duration;
  int width, height, time_num, time_den, rate_num, rate_den;
  int channels, attached, has_rotation, rotation, frame_cropping;
} StreamFacts;

typedef struct {
  int64_t pts, raw_pts, position;
  int key, matrix, has_rotation, rotation;
} PictureFacts;

void vork_inspection_close(Inspection *inspection) {
  if (!inspection)
    return;
  if (inspection->frame)
    inspection->av_frame_free(&inspection->frame);
  if (inspection->codec)
    inspection->avcodec_free_context(&inspection->codec);
  close_demux(&inspection->media);
  free(inspection->discovery.text);
  free(inspection);
}

static enum AVCodecID first_codec(const Demux *d, enum AVMediaType type) {
  int stream = first_stream(d, type);
  return stream < 0 ? AV_CODEC_ID_NONE : d->input->streams[stream]->codecpar->codec_id;
}

static int missing_decoder(Inspection *p, enum AVMediaType type) {
  enum AVCodecID id = first_codec(&p->media, type);
  return id != AV_CODEC_ID_NONE && id != AV_CODEC_ID_PROBE && !p->avcodec_find_decoder(id);
}

// A positive result reports missing installation capability. Negative results
// are native failures and must retain their diagnostic.
int vork_inspection_open(int fd, const VideoParameters *params,
                         Inspection **result, char **messages) {
  Inspection *p = calloc(1, sizeof(*p));
  if (!p)
    return AVERROR(ENOMEM);

  p->discovery.print_prefix = 1;
  header_log = &p->discovery;
  int status = open_demux(&p->media, fd, vork_avformat_library(), 1);
  if (status >= 0) {
#define FIND_AV(fn) p->fn = dlsym(p->media.format_lib, #fn);
    INSPECT_FUNCS(FIND_AV)
#undef FIND_AV
    p->media.stream = first_stream(&p->media, AVMEDIA_TYPE_VIDEO);
    status = use_video_parameters(&p->media, params);
    if (status == 0)
      status = p->media.avformat_find_stream_info(p->media.input, NULL);
  }
  header_log = NULL;

  if (status == AVERROR_DEMUXER_NOT_FOUND ||
      (status >= 0 && (missing_decoder(p, AVMEDIA_TYPE_VIDEO) || missing_decoder(p, AVMEDIA_TYPE_AUDIO)))) {
    vork_inspection_close(p);
    return 1;
  }
  if (status < 0) {
    *messages = p->discovery.text;
    p->discovery.text = NULL;
    vork_inspection_close(p);
    return status;
  }
  p->media.stream = first_stream(&p->media, AVMEDIA_TYPE_VIDEO);
  *result = p;
  return 0;
}

const char *vork_inspection_format(Inspection *p, int64_t *duration) {
  *duration = p->media.input->duration;
  return p->media.input->iformat->name;
}

static int rotation(Inspection *p, const uint8_t *data, size_t size, int *angle) {
  if (!data || size < 9 * sizeof(int32_t))
    return 0;
  int32_t matrix[9];
  memcpy(matrix, data, sizeof(matrix));
  double degrees = p->av_display_rotation_get(matrix);
  *angle = degrees >= -180 && degrees <= 180 ? (int)degrees : 0;
  return 1;
}

int vork_inspection_stream(Inspection *p, int video, StreamFacts *facts) {
  int index = video ? p->media.stream : first_stream(&p->media, AVMEDIA_TYPE_AUDIO);
  if (index < 0)
    return 0;
  const AVStream *s = p->media.input->streams[index];
  const AVCodecParameters *par = s->codecpar;
  facts->codec = p->avcodec_get_name(par->codec_id);
  facts->duration = s->duration;
  facts->time_num = s->time_base.num;
  facts->time_den = s->time_base.den;
  if (!video) {
    facts->channels = par->ch_layout.nb_channels;
    return 1;
  }
  facts->pixel_format = p->av_get_pix_fmt_name(par->format);
  facts->space = p->av_color_space_name(par->color_space);
  facts->transfer = p->av_color_transfer_name(par->color_trc);
  facts->primaries = p->av_color_primaries_name(par->color_primaries);
  facts->width = par->width;
  facts->height = par->height;
  facts->rate_num = s->avg_frame_rate.num;
  facts->rate_den = s->avg_frame_rate.den;
  facts->attached = !!(s->disposition & AV_DISPOSITION_ATTACHED_PIC);
  const AVDictionaryEntry *alpha = p->av_dict_get(s->metadata, "alpha_mode", NULL, 0);
  facts->alpha = alpha ? alpha->value : NULL;
  size_t size = 0;
  const uint8_t *matrix = stream_side_data(s, AV_PKT_DATA_DISPLAYMATRIX, &size);
  facts->has_rotation = rotation(p, matrix, size, &facts->rotation);
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 10, 100)
  facts->frame_cropping = stream_side_data(s, AV_PKT_DATA_FRAME_CROPPING, &size) != NULL;
#endif
  return 1;
}

VideoParameters *vork_inspection_video_parameters(Inspection *p) {
  if (p->media.stream < 0)
    return NULL;
  const AVStream *s = p->media.input->streams[p->media.stream];
  // MOV carries the complete sample tables in its header. Other demuxers can
  // need packet discovery on their own cursor to establish seek semantics.
  if (strcmp(p->media.input->iformat->name, "mov,mp4,m4a,3gp,3g2,mj2") != 0)
    return NULL;
  VideoParameters *params = malloc(sizeof(*params));
  if (!params)
    return NULL;
  params->codec = p->avcodec_parameters_alloc();
  if (!params->codec || p->media.avcodec_parameters_copy(params->codec, s->codecpar) < 0) {
    p->avcodec_parameters_free(&params->codec);
    free(params);
    return NULL;
  }
  params->stream_index = s->index;
  params->stream_id = s->id;
  params->time_base = s->time_base;
  size_t size;
  params->rotated = stream_side_data(s, AV_PKT_DATA_DISPLAYMATRIX, &size) != NULL;
  return params;
}

void vork_inspection_free_parameters(VideoParameters *params) {
  __typeof__(&avcodec_parameters_free) release = dlsym(vork_avformat_library(), "avcodec_parameters_free");
  release(&params->codec);
  free(params);
}

int vork_inspection_incomplete_prefix(Inspection *p, int limit) {
  if (p->media.stream < 0 ||
      strcmp(p->media.input->iformat->name, "mov,mp4,m4a,3gp,3g2,mj2") != 0)
    return 0;
  AVStream *stream = p->media.input->streams[p->media.stream];
  int packets = p->avformat_index_get_entries_count(stream);
  if (packets <= 0)
    return 0;
  int boundary = packets < limit ? packets - 1 : limit - 1;
  const AVIndexEntry *packet = p->avformat_index_get_entry(stream, boundary);
  struct stat size;
  return packet && packet->size > 0 && packet->pos >= 0 &&
    fstat(p->media.input_fd, &size) == 0 &&
    (packet->pos > size.st_size || packet->size > size.st_size - packet->pos);
}

static int open_picture_reader(Inspection *p, int uncropped) {
  if (p->media.stream < 0)
    return AVERROR_STREAM_NOT_FOUND;
  const AVStream *s = p->media.input->streams[p->media.stream];
  const AVCodec *codec = p->avcodec_find_decoder(s->codecpar->codec_id);
  if (!codec)
    return AVERROR_DECODER_NOT_FOUND;
  p->codec = p->avcodec_alloc_context3(codec);
  if (!p->codec)
    return AVERROR(ENOMEM);
  int status = p->avcodec_parameters_to_context(p->codec, s->codecpar);
  if (status < 0)
    return status;
  p->codec->pkt_timebase = s->time_base;
  p->codec->thread_count = 1;
  p->codec->skip_loop_filter = AVDISCARD_ALL;
  p->codec->apply_cropping = !uncropped;
  p->codec->flags |= AV_CODEC_FLAG_COPY_OPAQUE;
  status = p->avcodec_open2(p->codec, codec, NULL);
  if (status < 0)
    return status;
  p->frame = p->av_frame_alloc();
  p->media.packet = p->media.av_packet_alloc();
  return p->frame && p->media.packet ? 0 : AVERROR(ENOMEM);
}

int vork_inspection_start_pictures(Inspection *p, int uncropped) {
  if (p->discovery.text) {
    fputs(p->discovery.text, stderr);
    free(p->discovery.text);
    p->discovery.text = NULL;
  }
  picture_logging = 1;
  int result = open_picture_reader(p, uncropped);
  picture_logging = 0;
  return result;
}

static int picture_matrix(const AVFrame *frame, int source_width, int source_height, int rotated) {
  switch (frame->format) {
  case AV_PIX_FMT_YUV420P:
  case AV_PIX_FMT_YUV422P:
  case AV_PIX_FMT_YUV444P:
  case AV_PIX_FMT_NV12:
  case AV_PIX_FMT_RGB24:
  case AV_PIX_FMT_BGR24:
#ifdef __linux__
  case AV_PIX_FMT_YUV420P10LE:
#endif
    break;
  default:
    return 0;
  }
#ifdef __linux__
  if (rotated ||
      (frame->color_range != AVCOL_RANGE_UNSPECIFIED && frame->color_range != AVCOL_RANGE_MPEG) ||
      (frame->chroma_location != AVCHROMA_LOC_UNSPECIFIED && frame->chroma_location != AVCHROMA_LOC_LEFT))
    return 0;
#else
  (void)rotated;
#endif
  if (source_width &&
      (frame->crop_left || frame->crop_top ||
       (size_t)frame->width != (size_t)source_width + frame->crop_right ||
       (size_t)frame->height != (size_t)source_height + frame->crop_bottom))
    return 0;
  switch (frame->colorspace) {
  case AVCOL_SPC_BT709:
    return 1;
  case AVCOL_SPC_BT470BG:
  case AVCOL_SPC_SMPTE170M:
  case AVCOL_SPC_UNSPECIFIED:
    return 2;
  default:
    return 0;
  }
}

static int next_picture(Inspection *p, int source_width, int source_height, PictureFacts *facts) {
  AVFrame *frame = p->frame;
  for (;;) {
    p->av_frame_unref(frame);
    int got = p->avcodec_receive_frame(p->codec, frame);
    if (got == AVERROR_EOF)
      return 0;
    if (got == 0)
      break;
    if (p->media.draining)
      return got == AVERROR(EAGAIN) || got == AVERROR_INVALIDDATA ? 0 : got;
    if (got != AVERROR(EAGAIN) && got != AVERROR_INVALIDDATA)
      return got;

    picture_error_logged = 0;
    int status = read_video_packet(&p->media);
    if (status == AVERROR(EAGAIN))
      continue;
    if (status < 0) {
      // An error can end the input while buffered pictures are still usable.
      // Keep the demuxer's diagnostic, or the native cause if it logged none.
      if (status != AVERROR_EOF && !picture_error_logged) {
        char reason[AV_ERROR_MAX_STRING_SIZE];
        error_string(status, reason, sizeof(reason));
        fprintf(stderr, "read displayed video packets: %s\n", reason);
      }
      p->media.draining = 1;
      status = p->avcodec_send_packet(p->codec, NULL);
      if (status < 0 && status != AVERROR_EOF && status != AVERROR_INVALIDDATA)
        return status;
      continue;
    }
    AVPacket *packet = p->media.packet;
    p->av_buffer_unref(&packet->opaque_ref);
    packet->opaque_ref = p->av_buffer_alloc(sizeof(packet->pos));
    if (!packet->opaque_ref)
      return AVERROR(ENOMEM);
    memcpy(packet->opaque_ref->data, &packet->pos, sizeof(packet->pos));
    status = p->avcodec_send_packet(p->codec, packet);
    p->media.av_packet_unref(packet);
    // FFprobe skips malformed packets and can still display the usable prefix.
    if (status < 0 && status != AVERROR_INVALIDDATA)
      return status;
  }
  facts->pts = frame->best_effort_timestamp;
  facts->raw_pts = frame->pts;
#if LIBAVUTIL_VERSION_MAJOR == 58
  // FFmpeg 6.0 only sets key_frame. The 6.1 decoder fills both fields.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  facts->key = !!frame->key_frame;
#pragma GCC diagnostic pop
#else
  facts->key = !!(frame->flags & AV_FRAME_FLAG_KEY);
#endif
  facts->position = -1;
  if (frame->opaque_ref && frame->opaque_ref->size == sizeof(facts->position))
    memcpy(&facts->position, frame->opaque_ref->data, sizeof(facts->position));
  const AVFrameSideData *side = p->av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX);
  facts->has_rotation = side && rotation(p, side->data, side->size, &facts->rotation);
  facts->matrix = picture_matrix(frame, source_width, source_height, side != NULL);
  return 1;
}

int vork_inspection_next(Inspection *p, int width, int height, PictureFacts *facts) {
  picture_logging = 1;
  int result = next_picture(p, width, height, facts);
  picture_logging = 0;
  return result;
}
