// Shared libavformat session for the native footage readers.
#include <dlfcn.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/hwcontext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#define STR1(x) #x
#define STR(x) STR1(x)
#define DEMUX_FUNCS(F) F(av_dict_free) \
  F(av_dict_set) \
  F(av_freep) \
  F(av_malloc) \
  F(avio_alloc_context) \
  F(avio_context_free) \
  F(avformat_alloc_context) \
  F(avformat_open_input) \
  F(avformat_find_stream_info) \
  F(avformat_close_input) \
  F(av_read_frame) \
  F(av_seek_frame) \
  F(av_packet_alloc) \
  F(av_packet_unref) \
  F(av_packet_free) \
  F(avcodec_parameters_copy)

// The matching libav libraries remain loaded for the process lifetime.
void *vork_avformat_library(void);

typedef struct {
  AVCodecParameters *codec;
  int stream_index, stream_id;
  AVRational time_base;
  int rotated;
} VideoParameters;

#define AV_FIELD(fn) __typeof__(&fn) fn;
typedef struct {
  void *format_lib;
  DEMUX_FUNCS(AV_FIELD)
  int input_fd;
  int64_t offset;
  AVIOContext *io;
  AVFormatContext *input;
  AVPacket *packet;
  int stream, draining;
} Demux;

// dup() holds the original inode. Each libav session advances its own offset.
static int read_media(void *opaque, uint8_t *buf, int size) {
  Demux *d = opaque;
  ssize_t n;
  do {
    n = pread(d->input_fd, buf, size, d->offset);
  } while (n < 0 && errno == EINTR);
  if (n <= 0)
    return n == 0 ? AVERROR_EOF : AVERROR(errno);
  d->offset += n;
  return (int)n;
}

static int64_t seek_media(void *opaque, int64_t delta, int whence) {
  Demux *d = opaque;
  int64_t base = 0, position;
  whence &= ~AVSEEK_FORCE;
  if (whence == AVSEEK_SIZE || whence == SEEK_END) {
    struct stat st;
    if (fstat(d->input_fd, &st) < 0)
      return AVERROR(errno);
    if (whence == AVSEEK_SIZE)
      return st.st_size;
    base = st.st_size;
  } else if (whence == SEEK_CUR) {
    base = d->offset;
  } else if (whence != SEEK_SET) {
    return AVERROR(EINVAL);
  }
  if (__builtin_add_overflow(base, delta, &position) || position < 0)
    return AVERROR(EINVAL);
  return d->offset = position;
}

// Secondary URLs cannot be pinned by the media revision. The initial open
// uses the supplied AVIOContext and never needs this callback.
static int refuse_member(AVFormatContext *input, AVIOContext **io, const char *url,
                         int flags, AVDictionary **options) {
  (void)input; (void)io; (void)url; (void)flags; (void)options;
  return AVERROR(EACCES);
}

static int open_demux(Demux *d, int input_fd, void *format_lib, int scan_all_pmts) {
  d->format_lib = format_lib;
  d->input_fd = -1;
  if (!format_lib)
    return AVERROR(ENOSYS);
  d->input_fd = fcntl(input_fd, F_DUPFD_CLOEXEC, 0);
  if (d->input_fd < 0)
    return AVERROR(errno);
#define FIND_AV(fn) if (!(d->fn = dlsym(format_lib, #fn))) return AVERROR(ENOSYS);
  DEMUX_FUNCS(FIND_AV)
#undef FIND_AV
  const int size = 32768;
  unsigned char *buffer = d->av_malloc(size);
  if (!buffer)
    return AVERROR(ENOMEM);
  d->io = d->avio_alloc_context(buffer, size, 0, d, read_media, NULL, seek_media);
  if (!d->io) {
    d->av_freep(&buffer);
    return AVERROR(ENOMEM);
  }
  d->input = d->avformat_alloc_context();
  if (!d->input)
    return AVERROR(ENOMEM);
  d->input->pb = d->io;
  d->input->flags |= AVFMT_FLAG_CUSTOM_IO;
  d->input->io_open = refuse_member;
  if (!scan_all_pmts)
    return d->avformat_open_input(&d->input, NULL, NULL, NULL);
  // Match FFprobe's discovery of tracks added by later MPEG-TS program maps.
  AVDictionary *options = NULL;
  int status = d->av_dict_set(&options, "scan_all_pmts", "1", 0);
  if (status >= 0)
    status = d->avformat_open_input(&d->input, NULL, NULL, &options);
  d->av_dict_free(&options);
  return status;
}

static int first_stream(const Demux *d, enum AVMediaType type) {
  for (unsigned i = 0; i < d->input->nb_streams; ++i)
    if (d->input->streams[i]->codecpar->codec_type == type)
      return i;
  return -1;
}

static int use_video_parameters(Demux *d, const VideoParameters *params) {
  if (!params || d->stream < 0 ||
      strcmp(d->input->iformat->name, "mov,mp4,m4a,3gp,3g2,mj2") != 0)
    return 0;
  AVStream *stream = d->input->streams[d->stream];
  if (stream->index != params->stream_index || stream->id != params->stream_id ||
      stream->codecpar->codec_id != params->codec->codec_id ||
      stream->time_base.num != params->time_base.num || stream->time_base.den != params->time_base.den)
    return 0;
  int status = d->avcodec_parameters_copy(stream->codecpar, params->codec);
  return status < 0 ? status : 1;
}

static const uint8_t *stream_side_data(const AVStream *s, enum AVPacketSideDataType type, size_t *size) {
#if LIBAVCODEC_VERSION_MAJOR >= 61
  const AVPacketSideData *data = s->codecpar->coded_side_data;
  int count = s->codecpar->nb_coded_side_data;
#else
  const AVPacketSideData *data = s->side_data;
  int count = s->nb_side_data;
#endif
  for (int i = 0; i < count; ++i)
    if (data[i].type == type) {
      *size = data[i].size;
      return data[i].data;
    }
  return NULL;
}

static void close_demux(Demux *d) {
  if (d->packet)
    d->av_packet_free(&d->packet);
  if (d->input)
    d->avformat_close_input(&d->input);
  if (d->io) {
    d->av_freep(&d->io->buffer);
    d->avio_context_free(&d->io);
  }
  if (d->input_fd >= 0)
    close(d->input_fd);
}

static int read_video_packet(Demux *d) {
  int rc;
  do {
    d->av_packet_unref(d->packet);
    rc = d->av_read_frame(d->input, d->packet);
  } while (rc == 0 && d->packet->stream_index != d->stream);
  return rc;
}
