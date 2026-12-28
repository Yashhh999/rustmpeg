/* Oracle harness for libavformat/framecrcenc.c (FFmpeg release/9.1).
 *
 * Compiles the verbatim framecrcenc.c + framehash.c against minimal stub
 * headers (this directory) and drives ff_framecrc_muxer.write_header /
 * write_packet with hand-built AVFormatContext state, dumping the exact
 * output bytes plus the header/packet return codes for every scenario.
 * Deterministic: no time, no randomness, no libc locale dependence.
 *
 * usage: ./harness <output-dir>
 *
 * The stub headers only model the little-endian build (HAVE_BIGENDIAN == 0),
 * matching the reference x86-64 build; the byte-swapped side-data CRC block
 * of framecrcenc.c is preprocessed out exactly as upstream.
 */
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avformat.h"
#include "libavutil/adler32.h"
#include "libavutil/avstring.h"
#include "libavutil/channel_layout.h"
#include "libavutil/intreadwrite.h"
#include "libavcodec/packet.h"
#include "mux.h"

/* ------------------------------------------------------------------ */
/* AVIOContext backed by a growable memory buffer                      */
/* ------------------------------------------------------------------ */
typedef struct Buf {
    unsigned char *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_reserve(Buf *b, size_t extra)
{
    if (b->len + extra > b->cap) {
        size_t nc = b->cap ? b->cap : 256;
        while (nc < b->len + extra)
            nc *= 2;
        b->data = realloc(b->data, nc);
        if (!b->data) {
            fprintf(stderr, "oom\n");
            exit(2);
        }
        b->cap = nc;
    }
}

void avio_write(AVIOContext *s, const unsigned char *buf, int size)
{
    Buf *b = s->opaque;
    buf_reserve(b, (size_t)size);
    memcpy(b->data + b->len, buf, (size_t)size);
    b->len += (size_t)size;
}

void avio_printf(AVIOContext *s, const char *fmt, ...)
{
    char tmp[1024];
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) {
        if (n > (int)sizeof(tmp))
            n = (int)sizeof(tmp);
        avio_write(s, (const unsigned char *)tmp, (int)n);
    }
}

/* ------------------------------------------------------------------ */
/* libavutil/adler32.c (canonical NMAX-block algorithm; bit-identical  */
/* to the HAVE_FAST_64BIT path the reference build compiles)           */
/* ------------------------------------------------------------------ */
uint32_t av_adler32_update(uint32_t adler, const unsigned char *buf, size_t len)
{
    uint32_t s1 = adler & 0xffff;
    uint32_t s2 = adler >> 16;

    while (len > 0) {
        size_t k = len < 5552 ? len : 5552;
        len -= k;
        while (k >= 16) {
            s1 += buf[0];  s2 += s1;
            s1 += buf[1];  s2 += s1;
            s1 += buf[2];  s2 += s1;
            s1 += buf[3];  s2 += s1;
            s1 += buf[4];  s2 += s1;
            s1 += buf[5];  s2 += s1;
            s1 += buf[6];  s2 += s1;
            s1 += buf[7];  s2 += s1;
            s1 += buf[8];  s2 += s1;
            s1 += buf[9];  s2 += s1;
            s1 += buf[10]; s2 += s1;
            s1 += buf[11]; s2 += s1;
            s1 += buf[12]; s2 += s1;
            s1 += buf[13]; s2 += s1;
            s1 += buf[14]; s2 += s1;
            s1 += buf[15]; s2 += s1;
            buf += 16;
            k -= 16;
        }
        while (k--) {
            s1 += *buf++;
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
    }
    return (s2 << 16) | s1;
}

/* ------------------------------------------------------------------ */
/* libavutil/avstring.c                                                */
/* ------------------------------------------------------------------ */
int av_strlcatf(char *dst, size_t size, const char *fmt, ...)
{
    int len = (int)strlen(dst);
    if (size > (size_t)len + 1) {
        va_list arg_ptr;
        va_start(arg_ptr, fmt);
        len += vsnprintf(dst + len, size - (size_t)len, fmt, arg_ptr);
        va_end(arg_ptr);
    }
    return len;
}

/* ------------------------------------------------------------------ */
/* libavcodec/packet.c: av_packet_side_data_name()                     */
/* ------------------------------------------------------------------ */
const char *av_packet_side_data_name(enum AVPacketSideDataType type)
{
    switch (type) {
    case AV_PKT_DATA_PALETTE:                    return "Palette";
    case AV_PKT_DATA_NEW_EXTRADATA:              return "New Extradata";
    case AV_PKT_DATA_PARAM_CHANGE:               return "Param Change";
    case AV_PKT_DATA_H263_MB_INFO:               return "H263 MB Info";
    case AV_PKT_DATA_REPLAYGAIN:                 return "Replay Gain";
    case AV_PKT_DATA_DISPLAYMATRIX:              return "Display Matrix";
    case AV_PKT_DATA_STEREO3D:                   return "Stereo 3D";
    case AV_PKT_DATA_AUDIO_SERVICE_TYPE:         return "Audio Service Type";
    case AV_PKT_DATA_QUALITY_STATS:              return "Quality stats";
    case AV_PKT_DATA_FALLBACK_TRACK:             return "Fallback track";
    case AV_PKT_DATA_CPB_PROPERTIES:             return "CPB properties";
    case AV_PKT_DATA_SKIP_SAMPLES:               return "Skip Samples";
    case AV_PKT_DATA_JP_DUALMONO:                return "JP Dual Mono";
    case AV_PKT_DATA_STRINGS_METADATA:           return "Strings Metadata";
    case AV_PKT_DATA_SUBTITLE_POSITION:          return "Subtitle Position";
    case AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL:   return "Matroska BlockAdditional";
    case AV_PKT_DATA_WEBVTT_IDENTIFIER:          return "WebVTT ID";
    case AV_PKT_DATA_WEBVTT_SETTINGS:            return "WebVTT Settings";
    case AV_PKT_DATA_METADATA_UPDATE:            return "Metadata Update";
    case AV_PKT_DATA_MPEGTS_STREAM_ID:           return "MPEGTS Stream ID";
    case AV_PKT_DATA_MASTERING_DISPLAY_METADATA: return "Mastering display metadata";
    case AV_PKT_DATA_CONTENT_LIGHT_LEVEL:        return "Content light level metadata";
    case AV_PKT_DATA_SPHERICAL:                  return "Spherical Mapping";
    case AV_PKT_DATA_A53_CC:                     return "A53 Closed Captions";
    case AV_PKT_DATA_ENCRYPTION_INIT_INFO:       return "Encryption initialization data";
    case AV_PKT_DATA_ENCRYPTION_INFO:            return "Encryption info";
    case AV_PKT_DATA_AFD:                        return "Active Format Description data";
    case AV_PKT_DATA_PRFT:                       return "Producer Reference Time";
    case AV_PKT_DATA_ICC_PROFILE:                return "ICC Profile";
    case AV_PKT_DATA_DOVI_CONF:                  return "DOVI configuration record";
    case AV_PKT_DATA_S12M_TIMECODE:              return "SMPTE ST 12-1:2014 timecode";
    case AV_PKT_DATA_DYNAMIC_HDR10_PLUS:         return "HDR10+ Dynamic Metadata (SMPTE 2094-40)";
    case AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5:return "HDR Dynamic Metadata (SMPTE 2094-50)";
    case AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT:return "Ambient viewing environment";
    case AV_PKT_DATA_IAMF_MIX_GAIN_PARAM:        return "IAMF Mix Gain Parameter Data";
    case AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM:   return "IAMF Demixing Info Parameter Data";
    case AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM: return "IAMF Recon Gain Info Parameter Data";
    case AV_PKT_DATA_FRAME_CROPPING:             return "Frame Cropping";
    case AV_PKT_DATA_LCEVC:                      return "LCEVC NAL data";
    case AV_PKT_DATA_3D_REFERENCE_DISPLAYS:      return "3D Reference Displays Info";
    case AV_PKT_DATA_RTCP_SR:                    return "RTCP Sender Report";
    case AV_PKT_DATA_EXIF:                       return "EXIF metadata";
    case AV_PKT_DATA_HEVC_CONF:                  return "HEVC enhancement-layer decoder configuration";
    case AV_PKT_DATA_GAIN_MAP_PARAMS:            return "Gain Map Parameters";
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* libavcodec/codec_desc.c: avcodec_get_name() (subset)                */
/* ------------------------------------------------------------------ */
const char *avcodec_get_name(enum AVCodecID id)
{
    switch (id) {
    case AV_CODEC_ID_NONE:       return "none";
    case AV_CODEC_ID_RAWVIDEO:   return "rawvideo";
    case AV_CODEC_ID_PCM_S16LE:  return "pcm_s16le";
    case AV_CODEC_ID_PCM_S16BE:  return "pcm_s16be";
    }
    return "unknown";
}

/* ------------------------------------------------------------------ */
/* libavutil/avutil.c: av_get_media_type_string()                      */
/* ------------------------------------------------------------------ */
const char *av_get_media_type_string(enum AVMediaType media_type)
{
    switch (media_type) {
    case AVMEDIA_TYPE_VIDEO:      return "video";
    case AVMEDIA_TYPE_AUDIO:      return "audio";
    case AVMEDIA_TYPE_DATA:       return "data";
    case AVMEDIA_TYPE_SUBTITLE:   return "subtitle";
    case AVMEDIA_TYPE_ATTACHMENT: return "attachment";
    default:                      return NULL;
    }
}

/* ------------------------------------------------------------------ */
/* libavutil/channel_layout.c: av_channel_layout_describe()            */
/*                                                                     */
/* Models AV_CHANNEL_ORDER_UNSPEC, the standard NATIVE layout table and  */
/* the "N channels (FL+FR...)" fallback for non-standard native masks.   */
/* ------------------------------------------------------------------ */
static const struct {
    const char *name;
    uint64_t mask;
} channel_layout_map[] = {
    { "mono",           0x4 },
    { "stereo",         0x3 },
    { "2.1",            0xB },
    { "3.0",            0x7 },
    { "3.0(back)",      0x103 },
    { "4.0",            0x107 },
    { "quad",           0x33 },
    { "quad(side)",     0x603 },
    { "3.1",            0xF },
    { "5.0",            0x37 },
    { "5.0(side)",      0x607 },
    { "4.1",            0x10F },
    { "5.1",            0x3F },
    { "5.1(side)",      0x60F },
    { "6.0",            0x707 },
    { "6.0(front)",     0x6C3 },
    { "3.1.2",          0x500F },
    { "hexagonal",      0x137 },
    { "6.1",            0x70F },
    { "6.1(back)",      0x13F },
    { "6.1(front)",     0x6CB },
    { "7.0",            0x637 },
    { "7.0(front)",     0x6C7 },
    { "7.1",            0x63F },
    { "7.1(wide)",      0xFF },
    { "7.1(wide-side)", 0x6CF },
    { "5.1.2",          0x560F },
    { "5.1.2(back)",    0x503F },
    { "octagonal",      0x737 },
    { "cube",           0x2D033 },
    { "5.1.4",          0x2D60F },
    { "5.1.6",          0x2FE0F },
    { "7.1.2",          0x563F },
    { "7.1.4",          0x2D63F },
    { "7.1.6",          0x2FE3F },
    { "7.2.3",          0x80001563F },
    { "9.1.4",          0x2D6FF },
    { "9.1.6",          0x300002D6FF },
    { "hexadecagonal",  0x18003F737 },
    { "binaural",       0x6000000000000000 },
    { "downmix",        0x60000000 },
    { "22.2",           0x1F80003FFFF },
};

/* AV_CHAN_* short names (libavutil/channel_layout.c channel_names[]). */
static const char *const channel_names[] = {
    [0] = "FL",  [1] = "FR",  [2] = "FC",  [3] = "LFE",
    [4] = "BL",  [5] = "BR",  [6] = "FLC", [7] = "FRC",
    [8] = "BC",  [9] = "SL",  [10] = "SR", [11] = "TC",
    [12] = "TFL", [13] = "TFC", [14] = "TFR", [15] = "TBL",
    [16] = "TBC", [17] = "TBR",
};

static int channel_from_index_native(uint64_t mask, int nb_channels, int idx)
{
    int i;
    if (idx < 0 || idx >= nb_channels)
        return -1;
    for (i = 0; i < 64; i++) {
        if (mask & (UINT64_C(1) << i)) {
            if (idx == 0)
                return i;
            idx--;
        }
    }
    return -1;
}

int av_channel_layout_describe(const AVChannelLayout *cl, char *buf, size_t buf_size)
{
    size_t i;

    if (cl->order == AV_CHANNEL_ORDER_UNSPEC) {
        snprintf(buf, buf_size, "%d channels", cl->nb_channels);
        return (int)strlen(buf) + 1;
    }
    if (cl->order == AV_CHANNEL_ORDER_NATIVE) {
        for (i = 0; i < sizeof(channel_layout_map) / sizeof(channel_layout_map[0]); i++) {
            if (cl->u.mask == channel_layout_map[i].mask) {
                snprintf(buf, buf_size, "%s", channel_layout_map[i].name);
                return (int)strlen(buf) + 1;
            }
        }
        /* fallthrough: the C code continues in the CUSTOM case with the
         * order == CUSTOM block skipped, i.e. the channel-name listing. */
        if (cl->nb_channels) {
            char tmp[512];
            size_t pos = 0;
            int ret = snprintf(buf, buf_size, "%d channels (", cl->nb_channels);
            if (ret < 0)
                return ret;
            pos = (size_t)ret < buf_size ? (size_t)ret : buf_size - 1;
            for (i = 0; i < (size_t)cl->nb_channels; i++) {
                int ch = channel_from_index_native(cl->u.mask, cl->nb_channels, (int)i);
                const char *name = ch >= 0 && ch < 18 ? channel_names[ch] : NULL;
                char nm[32];
                if (!name) {
                    if (ch < 0)
                        name = "UNK";
                    else
                        snprintf(nm, sizeof(nm), "USR%d", ch);
                    name = nm;
                }
                if (i) {
                    if (pos + 1 < buf_size)
                        buf[pos++] = '+';
                }
                while (*name && pos + 1 < buf_size)
                    buf[pos++] = *name++;
            }
            if (pos + 1 < buf_size)
                buf[pos++] = ')';
            buf[pos] = 0;
            (void)tmp;
            return (int)pos + 1;
        }
        snprintf(buf, buf_size, "%d channels", cl->nb_channels);
        return (int)strlen(buf) + 1;
    }
    return -22; /* AVERROR(EINVAL) */
}

/* ------------------------------------------------------------------ */
/* AVFormatContext builders                                            */
/* ------------------------------------------------------------------ */
static AVFormatContext *ctx_new(Buf *b, int flags)
{
    AVFormatContext *s = calloc(1, sizeof(*s));
    s->pb = calloc(1, sizeof(*s->pb));
    s->pb->opaque = b;
    s->flags = flags;
    return s;
}

static AVStream *ctx_add_stream(AVFormatContext *s, enum AVMediaType type,
                                enum AVCodecID id)
{
    AVStream *st;
    s->streams = realloc(s->streams,
                         (size_t)(s->nb_streams + 1) * sizeof(*s->streams));
    st = calloc(1, sizeof(**s->streams));
    st->codecpar = calloc(1, sizeof(*st->codecpar));
    st->codecpar->codec_type = type;
    st->codecpar->codec_id = id;
    s->streams[s->nb_streams++] = st;
    return st;
}

static void set_native_layout(AVStream *st, int nb_channels, uint64_t mask)
{
    st->codecpar->ch_layout.order = AV_CHANNEL_ORDER_NATIVE;
    st->codecpar->ch_layout.nb_channels = nb_channels;
    st->codecpar->ch_layout.u.mask = mask;
}

static void set_unspec_layout(AVStream *st, int nb_channels)
{
    st->codecpar->ch_layout.order = AV_CHANNEL_ORDER_UNSPEC;
    st->codecpar->ch_layout.nb_channels = nb_channels;
    st->codecpar->ch_layout.u.mask = 0;
}

static void set_extradata(AVStream *st, const uint8_t *data, int size)
{
    st->codecpar->extradata = calloc(1, (size_t)size + 64);
    if (size)
        memcpy(st->codecpar->extradata, data, (size_t)size);
    st->codecpar->extradata_size = size;
}

static AVPacket *pkt_new(const uint8_t *data, int size)
{
    AVPacket *p = calloc(1, sizeof(*p));
    p->data = calloc(1, (size_t)size + 1);
    if (size)
        memcpy(p->data, data, (size_t)size);
    p->size = size;
    return p;
}

static void pkt_add_side_data(AVPacket *p, int type, const uint8_t *data, size_t size)
{
    p->side_data = realloc(p->side_data,
                           (size_t)(p->side_data_elems + 1) * sizeof(*p->side_data));
    p->side_data[p->side_data_elems].data = calloc(1, size + 1);
    if (size)
        memcpy(p->side_data[p->side_data_elems].data, data, size);
    p->side_data[p->side_data_elems].size = size;
    p->side_data[p->side_data_elems].type = (enum AVPacketSideDataType)type;
    p->side_data_elems++;
}

/* ------------------------------------------------------------------ */
/* Scenarios                                                           */
/* ------------------------------------------------------------------ */
typedef struct PktList {
    AVPacket **v;
    size_t n;
} PktList;

static void pl_add(PktList *l, AVPacket *p)
{
    l->v = realloc(l->v, (l->n + 1) * sizeof(*l->v));
    l->v[l->n++] = p;
}

static void fill(uint8_t *p, int n, uint8_t seed)
{
    int i;
    for (i = 0; i < n; i++)
        p[i] = (uint8_t)(seed + i * 7);
}

/* 0: completely empty context. */
static void build_empty(AVFormatContext *s, PktList *pl)
{
    (void)s; (void)pl;
}

/* 1: one video stream, extradata, timestamp/flag extremes. */
static void build_video(AVFormatContext *s, PktList *pl)
{
    static const uint8_t extra[3] = { 'a', 'b', 'c' };
    static const uint8_t d0[12] = { 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
                                    0x01, 0x02, 0x03, 0x04, 0x05, 0x06 };
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;
    uint8_t buf[100];

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 16;
    st->codecpar->height = 8;
    set_extradata(st, extra, 3);

    p = pkt_new(d0, 12);
    p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new(d0, 12);
    p->pts = p->dts = 1; p->duration = 1; p->flags = 0;
    pl_add(pl, p);

    p = pkt_new(d0, 5);
    p->pts = p->dts = -1; p->duration = -1; p->flags = AV_PKT_FLAG_CORRUPT;
    pl_add(pl, p);

    p = pkt_new(NULL, 0);
    p->pts = p->dts = p->duration = INT64_MIN; /* AV_NOPTS_VALUE */
    p->flags = AV_PKT_FLAG_DISPOSABLE;
    pl_add(pl, p);

    p = pkt_new(d0, 3);
    p->pts = INT64_MAX; p->dts = INT64_MIN; p->duration = INT64_MAX;
    p->flags = AV_PKT_FLAG_KEY | AV_PKT_FLAG_CORRUPT;
    pl_add(pl, p);

    p = pkt_new(d0, 1);
    p->pts = 123456789012345LL; p->dts = -987654321098765LL; p->duration = 0;
    p->flags = (int)0xFFFFFFFF;
    pl_add(pl, p);

    fill(buf, 100, 0x10);
    p = pkt_new(buf, 100);
    p->pts = p->dts = 5; p->duration = 0; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
}

/* 2: audio streams: native stereo / 5.1 / 5.1(side) and UNSPEC layouts. */
static void build_audio(AVFormatContext *s, PktList *pl)
{
    AVStream *st0 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVStream *st1 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE);
    AVStream *st2 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVStream *st3 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVPacket *p;
    uint8_t buf[100];

    st0->time_base = (AVRational){ 1, 44100 };
    st0->codecpar->sample_rate = 44100;
    set_native_layout(st0, 2, 0x3);

    st1->time_base = (AVRational){ 1, 48000 };
    st1->codecpar->sample_rate = 48000;
    set_unspec_layout(st1, 2);

    st2->time_base = (AVRational){ 1, 48000 };
    st2->codecpar->sample_rate = 48000;
    set_native_layout(st2, 6, 0x3F);

    st3->time_base = (AVRational){ 1, 48000 };
    st3->codecpar->sample_rate = 48000;
    set_native_layout(st3, 6, 0x60F);

    p = pkt_new((const uint8_t *)"abcd", 4);
    p->stream_index = 0; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"abcdefgh", 8);
    p->stream_index = 1; p->pts = p->dts = 0; p->duration = 2; p->flags = 0;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"abcdefghijkl", 12);
    p->stream_index = 2; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new(NULL, 0);
    p->stream_index = 0; p->pts = p->dts = 1; p->duration = 1; p->flags = 0;
    pl_add(pl, p);

    fill(buf, 100, 0x20);
    p = pkt_new(buf, 100);
    p->stream_index = 1; p->pts = p->dts = -5; p->duration = -1; p->flags = AV_PKT_FLAG_DISPOSABLE;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"1234567890", 10);
    p->stream_index = 3; p->pts = p->dts = 7; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
}

/* 3: extradata lines for video / audio / data streams, one stream without. */
static void build_extradata(AVFormatContext *s, PktList *pl)
{
    static const uint8_t e0[1] = { 0x42 };
    static const uint8_t e2[4] = { 0xDE, 0xAD, 0xBE, 0xEF };
    uint8_t e1[100];
    AVStream *st0 = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVStream *st1 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVStream *st2 = ctx_add_stream(s, AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
    AVStream *st3 = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;
    int i;

    for (i = 0; i < 100; i++)
        e1[i] = (uint8_t)i;

    st0->time_base = (AVRational){ 1, 25 };
    st0->sample_aspect_ratio = (AVRational){ 0, 1 };
    st0->codecpar->width = 16;
    st0->codecpar->height = 8;
    set_extradata(st0, e0, 1);

    st1->time_base = (AVRational){ 1, 8000 };
    st1->codecpar->sample_rate = 8000;
    set_native_layout(st1, 1, 0x4);
    set_extradata(st1, e1, 100);

    st2->time_base = (AVRational){ 1, 1000 };
    set_extradata(st2, e2, 4);

    st3->time_base = (AVRational){ 1, 30 };
    st3->sample_aspect_ratio = (AVRational){ 1, 1 };
    st3->codecpar->width = 32;
    st3->codecpar->height = 16;
    /* no extradata */

    p = pkt_new((const uint8_t *)"v0", 2);
    p->stream_index = 0; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
    p = pkt_new((const uint8_t *)"a0", 2);
    p->stream_index = 1; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
    p = pkt_new((const uint8_t *)"d0", 2);
    p->stream_index = 2; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
    p = pkt_new((const uint8_t *)"v1", 2);
    p->stream_index = 3; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
}

/* 4: every side-data type the little-endian switch cares about. */
static void build_sidedata(AVFormatContext *s, PktList *pl)
{
    static const uint8_t sd_palette[4] = { 1, 2, 3, 4 };
    static const uint8_t sd_rg[8] = { 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17 };
    static const uint8_t sd_dm[36] = { 0 };
    static const uint8_t sd_3d[4] = { 0, 0, 0, 1 };
    static const uint8_t sd_ast[1] = { 2 };
    static const uint8_t sd_ft[4] = { 0xFF, 0xFF, 0xFF, 0xFF };
    static const uint8_t sd_cpb[24] = { 0x01 };
    static const uint8_t sd_md[24] = { 0x02 };
    static const uint8_t sd_sph[20] = { 0x03 };
    static const uint8_t sd_cll[8] = { 0x04 };
    static const uint8_t sd_tc[8] = { 0x05 };
    static const uint8_t sd_hdr[100] = { 0x06 };
    static const uint8_t sd_prft[16] = { 0x07 };
    static const uint8_t sd_iamf[10] = { 0x08 };
    static const uint8_t sd_unk[3] = { 0x09 };
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;
    int i;

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 16;
    st->codecpar->height = 8;

    for (i = 0; i < 20; i++) {
        static const int types[20] = {
            AV_PKT_DATA_PALETTE,
            AV_PKT_DATA_REPLAYGAIN,
            AV_PKT_DATA_DISPLAYMATRIX,
            AV_PKT_DATA_STEREO3D,
            AV_PKT_DATA_AUDIO_SERVICE_TYPE,
            AV_PKT_DATA_FALLBACK_TRACK,
            AV_PKT_DATA_CPB_PROPERTIES,
            AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
            AV_PKT_DATA_SPHERICAL,
            AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
            AV_PKT_DATA_S12M_TIMECODE,
            AV_PKT_DATA_DYNAMIC_HDR10_PLUS,
            AV_PKT_DATA_PRFT,
            AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
            AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
            AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
            999, /* unknown type: av_packet_side_data_name() == NULL */
            AV_PKT_DATA_PALETTE, /* zero-size */
            AV_PKT_DATA_NEW_EXTRADATA,
            AV_PKT_DATA_SKIP_SAMPLES,
        };
        static const uint8_t *const datas[20] = {
            sd_palette, sd_rg, sd_dm, sd_3d, sd_ast, sd_ft, sd_cpb, sd_md,
            sd_sph, sd_cll, sd_tc, sd_hdr, sd_prft, sd_iamf, sd_iamf, sd_iamf,
            sd_unk, sd_palette, sd_rg, sd_dm,
        };
        static const size_t sizes[20] = {
            4, 8, 36, 4, 1, 4, 24, 24, 20, 8, 8, 100, 16, 10, 0, 5, 3, 0, 8, 36,
        };
        p = pkt_new(sd_palette, 4);
        p->pts = p->dts = i; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
        pkt_add_side_data(p, types[i], datas[i], sizes[i]);
        pl_add(pl, p);
    }

    /* one packet with three side-data entries */
    p = pkt_new(sd_palette, 4);
    p->pts = p->dts = 100; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pkt_add_side_data(p, AV_PKT_DATA_PALETTE, sd_palette, 4);
    pkt_add_side_data(p, AV_PKT_DATA_REPLAYGAIN, sd_rg, 8);
    pkt_add_side_data(p, AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, sd_iamf, 2);
    pl_add(pl, p);

    /* control: no side data at all */
    p = pkt_new(sd_palette, 4);
    p->pts = p->dts = 101; p->duration = 1; p->flags = 0;
    pl_add(pl, p);
}

/* 5: lines longer than 255 bytes are truncated mid-entry. */
static void build_truncation(AVFormatContext *s, PktList *pl)
{
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;
    int i;

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 16;
    st->codecpar->height = 8;

    /* 10 IAMF demixing entries: ~59 bytes each -> ~600 byte line. */
    p = pkt_new((const uint8_t *)"x", 1);
    p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    for (i = 0; i < 10; i++)
        pkt_add_side_data(p, AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM, NULL, 0);
    pl_add(pl, p);

    /* 4 HDR10+ entries: ~65 bytes each -> ~290 byte line. */
    p = pkt_new((const uint8_t *)"x", 1);
    p->pts = p->dts = 1; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    for (i = 0; i < 4; i++)
        pkt_add_side_data(p, AV_PKT_DATA_DYNAMIC_HDR10_PLUS, NULL, 0);
    pl_add(pl, p);

    /* 3 HDR10+ entries: ~195 + base -> fits. */
    p = pkt_new((const uint8_t *)"x", 1);
    p->pts = p->dts = 2; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    for (i = 0; i < 3; i++)
        pkt_add_side_data(p, AV_PKT_DATA_DYNAMIC_HDR10_PLUS, NULL, 0);
    pl_add(pl, p);

    /* 1 HDR10+ entry + F= suffix + S= -> fits with newline. */
    p = pkt_new((const uint8_t *)"x", 1);
    p->pts = p->dts = 3; p->duration = 1; p->flags = AV_PKT_FLAG_CORRUPT;
    pkt_add_side_data(p, AV_PKT_DATA_DYNAMIC_HDR10_PLUS, NULL, 0);
    pl_add(pl, p);

    /* 5 unknown-type entries (name "(null)"): ~30 bytes each -> ~180. */
    p = pkt_new((const uint8_t *)"x", 1);
    p->pts = p->dts = 4; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    for (i = 0; i < 5; i++)
        pkt_add_side_data(p, 999, NULL, 0);
    pl_add(pl, p);

    /* 9 unknown-type entries: ~270 -> truncation. */
    p = pkt_new((const uint8_t *)"x", 1);
    p->pts = p->dts = 5; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    for (i = 0; i < 9; i++)
        pkt_add_side_data(p, 999, NULL, 0);
    pl_add(pl, p);
}

/* 6: AVFMT_FLAG_BITEXACT suppresses the "#software:" line. */
static void build_bitexact(AVFormatContext *s, PktList *pl)
{
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 16;
    st->codecpar->height = 8;

    p = pkt_new((const uint8_t *)"bitexact", 8);
    p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
}

/* 7: no BITEXACT: the "#software: Lavf63.16.100" line is emitted. */
static void build_software(AVFormatContext *s, PktList *pl)
{
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 16;
    st->codecpar->height = 8;

    p = pkt_new((const uint8_t *)"software", 8);
    p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
}

/* 8: video + audio + data + subtitle + attachment + unknown streams,
 *    extradata, side data and flags all at once. */
static void build_mixed(AVFormatContext *s, PktList *pl)
{
    static const uint8_t extra[4] = { 0x01, 0x02, 0x03, 0x04 };
    AVStream *st0 = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVStream *st1 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVStream *st2 = ctx_add_stream(s, AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
    AVStream *st3 = ctx_add_stream(s, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_NONE);
    AVStream *st4 = ctx_add_stream(s, AVMEDIA_TYPE_ATTACHMENT, AV_CODEC_ID_NONE);
    AVStream *st5 = ctx_add_stream(s, AVMEDIA_TYPE_UNKNOWN, AV_CODEC_ID_NONE);
    AVPacket *p;

    st0->time_base = (AVRational){ 1, 25 };
    st0->sample_aspect_ratio = (AVRational){ 1, 1 };
    st0->codecpar->width = 16;
    st0->codecpar->height = 8;
    set_extradata(st0, extra, 4);

    st1->time_base = (AVRational){ 1, 44100 };
    st1->codecpar->sample_rate = 44100;
    set_native_layout(st1, 2, 0x3);

    st2->time_base = (AVRational){ 1, 1000 };
    st3->time_base = (AVRational){ 1, 1000 };
    st4->time_base = (AVRational){ 1, 1000 };
    st5->time_base = (AVRational){ 1, 1000 };

    p = pkt_new((const uint8_t *)"frame0", 6);
    p->stream_index = 0; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pkt_add_side_data(p, AV_PKT_DATA_PALETTE, extra, 4);
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"samp0", 5);
    p->stream_index = 1; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"data0", 5);
    p->stream_index = 2; p->pts = p->dts = 0; p->duration = 1; p->flags = 0;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"sub0", 4);
    p->stream_index = 3; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"att0", 4);
    p->stream_index = 4; p->pts = p->dts = 0; p->duration = 1; p->flags = 0;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"unk0", 4);
    p->stream_index = 5; p->pts = p->dts = 0; p->duration = 1; p->flags = 0;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"frame1", 6);
    p->stream_index = 0; p->pts = p->dts = 1; p->duration = 1; p->flags = 0;
    pl_add(pl, p);
}

/* 9: stream_index values are printed verbatim (no validation). */
static void build_streamidx(AVFormatContext *s, PktList *pl)
{
    AVPacket *p;
    int i;

    for (i = 0; i < 3; i++)
        (void)ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    for (i = 0; i < 3; i++) {
        s->streams[i]->time_base = (AVRational){ 1, 25 };
        s->streams[i]->sample_aspect_ratio = (AVRational){ 1, 1 };
        s->streams[i]->codecpar->width = 16;
        s->streams[i]->codecpar->height = 8;
    }

    {
        static const int idx[] = { 0, 1, 2, 100, -1, 0x7FFFFFFF };
        for (i = 0; i < 6; i++) {
            p = pkt_new((const uint8_t *)"si", 2);
            p->stream_index = idx[i];
            p->pts = p->dts = i; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
            pl_add(pl, p);
        }
    }
}

/* 10: every AV_PKT_FLAG_* combination (the F=0x%X suffix).  0xFFF stands
 * in for -1: the public-API path treats bit 0x2000
 * (AV_PKT_FLAG_UNCODED_FRAME) specially, so an all-bits-set value would
 * crash there; the video scenario still exercises -1 directly. */
static void build_flags(AVFormatContext *s, PktList *pl)
{
    static const int flags[] = {
        0, 1, 2, 3, 0x10, 0x80000000, 0xFFF, 0x2 | 0x4 | 0x8 | 0x10,
    };
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
    AVPacket *p;
    int i;

    st->time_base = (AVRational){ 1, 1000 };

    for (i = 0; i < (int)(sizeof(flags) / sizeof(flags[0])); i++) {
        p = pkt_new((const uint8_t *)"fl", 2);
        p->pts = p->dts = i; p->duration = 1; p->flags = flags[i];
        pl_add(pl, p);
    }
}

/* 11: one packet with several side-data types at once (mirrors the
 *     public-API cross-validation harness exactly). */
static void build_realapi(AVFormatContext *s, PktList *pl)
{
    static const uint8_t extra[3] = { 'a', 'b', 'c' };
    static const uint8_t data[4] = { 1, 2, 3, 4 };
    static const uint8_t pal[4] = { 1, 2, 3, 4 };
    static const uint8_t iamf[10] = { 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 };
    static const uint8_t unk[3] = { 9, 9, 9 };
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 16;
    st->codecpar->height = 8;
    set_extradata(st, extra, 3);

    p = pkt_new(data, 4);
    p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pkt_add_side_data(p, AV_PKT_DATA_PALETTE, pal, 4);
    pkt_add_side_data(p, AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, iamf, 10);
    pkt_add_side_data(p, 999, unk, 3);
    pl_add(pl, p);
}

/* 12: API-safe audio scenario (valid timestamps/durations) mirroring the
 *     public-API cross-validation harness. */
static void build_audio_api(AVFormatContext *s, PktList *pl)
{
    AVStream *st0 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVStream *st1 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE);
    AVStream *st2 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVStream *st3 = ctx_add_stream(s, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    AVPacket *p;

    st0->time_base = (AVRational){ 1, 44100 };
    st0->codecpar->sample_rate = 44100;
    set_native_layout(st0, 2, 0x3);

    st1->time_base = (AVRational){ 1, 48000 };
    st1->codecpar->sample_rate = 48000;
    set_unspec_layout(st1, 2);

    st2->time_base = (AVRational){ 1, 48000 };
    st2->codecpar->sample_rate = 48000;
    set_native_layout(st2, 6, 0x3F);

    st3->time_base = (AVRational){ 1, 48000 };
    st3->codecpar->sample_rate = 48000;
    set_native_layout(st3, 6, 0x60F);

    p = pkt_new((const uint8_t *)"abcd", 4);
    p->stream_index = 0; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    /* API-safe: every packet uses AV_PKT_FLAG_KEY because the public-API
     * path (prepare_input_packet) ORs the key flag in for intra-only
     * streams, so a flags==0 packet cannot reach the muxer unchanged. */
    p = pkt_new((const uint8_t *)"abcdefgh", 8);
    p->stream_index = 1; p->pts = p->dts = 0; p->duration = 2; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"abcdefghijkl", 12);
    p->stream_index = 2; p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);

    p = pkt_new((const uint8_t *)"1234567890", 10);
    p->stream_index = 3; p->pts = p->dts = 7; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
}

/* 13: large packet payload (> 5552 bytes exercises the adler32 NMAX
 *     multi-block path). */
static void build_large(AVFormatContext *s, PktList *pl)
{
    AVStream *st = ctx_add_stream(s, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    AVPacket *p;
    uint8_t *buf = malloc(10000);
    int i;

    if (!buf) {
        fprintf(stderr, "oom\n");
        exit(2);
    }
    for (i = 0; i < 10000; i++)
        buf[i] = (uint8_t)(i * 31 + 7);

    st->time_base = (AVRational){ 1, 25 };
    st->sample_aspect_ratio = (AVRational){ 1, 1 };
    st->codecpar->width = 100;
    st->codecpar->height = 100;

    p = pkt_new(buf, 10000);
    p->pts = p->dts = 0; p->duration = 1; p->flags = AV_PKT_FLAG_KEY;
    pl_add(pl, p);
    free(buf);
}

/* ------------------------------------------------------------------ */
/* Runner                                                              */
/* ------------------------------------------------------------------ */
typedef struct Scenario {
    const char *name;
    int flags; /* AVFormatContext.flags */
    void (*build)(AVFormatContext *s, PktList *pl);
} Scenario;

static const Scenario scenarios[] = {
    { "empty",       0,                 build_empty },
    { "video",       0,                 build_video },
    { "audio",       0,                 build_audio },
    { "extradata",   0,                 build_extradata },
    { "sidedata",    0,                 build_sidedata },
    { "truncation",  0,                 build_truncation },
    { "bitexact",    AVFMT_FLAG_BITEXACT, build_bitexact },
    { "software",    0,                 build_software },
    { "mixed",       0,                 build_mixed },
    { "streamidx",   0,                 build_streamidx },
    { "flags",       0,                 build_flags },
    { "realapi",     0,                 build_realapi },
    { "audio_api",   0,                 build_audio_api },
    { "large",       0,                 build_large },
};

int main(int argc, char **argv)
{
    const char *outdir = argc > 1 ? argv[1] : ".";
    char path[4096];
    size_t i;
    FILE *rc;

    snprintf(path, sizeof(path), "%s/retcodes.txt", outdir);
    rc = fopen(path, "w");
    if (!rc) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }

    for (i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++) {
        const Scenario *sc = &scenarios[i];
        Buf b = { 0 };
        AVFormatContext *s = ctx_new(&b, sc->flags);
        PktList pl = { 0 };
        int rh, rp = 0;
        size_t j;

        sc->build(s, &pl);
        rh = ff_framecrc_muxer.write_header(s);
        for (j = 0; j < pl.n; j++)
            rp = ff_framecrc_muxer.write_packet(s, pl.v[j]);

        snprintf(path, sizeof(path), "%s/%s.txt", outdir, sc->name);
        {
            FILE *f = fopen(path, "wb");
            if (!f) {
                fprintf(stderr, "cannot open %s\n", path);
                return 2;
            }
            if (b.len)
                fwrite(b.data, 1, b.len, f);
            fclose(f);
        }
        fprintf(rc, "%s %d %d %d %zu\n", sc->name, rh, rp, 0, b.len);
        printf("%s: header=%d packet=%d bytes=%zu\n", sc->name, rh, rp, b.len);

        for (j = 0; j < pl.n; j++) {
            AVPacket *p = pl.v[j];
            int k;
            for (k = 0; k < p->side_data_elems; k++)
                free(p->side_data[k].data);
            free(p->side_data);
            free(p->data);
            free(p);
        }
        free(pl.v);
        for (j = 0; j < (size_t)s->nb_streams; j++) {
            free(s->streams[j]->codecpar->extradata);
            free(s->streams[j]->codecpar);
            free(s->streams[j]);
        }
        free(s->streams);
        free(s->pb);
        free(s);
        free(b.data);
    }
    fclose(rc);
    return 0;
}
