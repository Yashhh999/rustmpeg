/*
 * Oracle driver for libavformat/dtshddec.c (FFmpeg release/9.1).
 *
 * Compiled together with the verbatim dtshddec.c (same directory) against
 * the real FFmpeg 9.1 static libraries:
 *
 *   gcc -O2 -fwrapv -std=c11 -I$FFMPEG_SRC -I$FFMPEG_SRC/libavformat \
 *       -I$FFMPEG_INST/include harness.c dtshddec.c \
 *       $FFMPEG_INST/lib/libavformat.a $FFMPEG_INST/lib/libavcodec.a \
 *       $FFMPEG_INST/lib/libswresample.a $FFMPEG_INST/lib/libavutil.a \
 *       -lm -latomic -lbz2 -lz -lcurl -llzma -pthread -o harness
 *
 * Usage: harness <input> <seek|noseek>
 *
 * The input is wrapped in a memory AVIOContext whose read callback mimics
 * the file protocol (AVERROR_EOF at end of file).  read_header is invoked
 * directly on a context set up like avformat_open_input would (priv_data,
 * iformat, CUSTOM_IO), so partial state is observable even when it fails.
 * Packets are read with ff_dtshd_demuxer.read_packet directly, bypassing
 * demux.c's parser / timestamp machinery.
 *
 * Output is a deterministic line protocol (see the Rust oracle test):
 *
 *   PROBE <score>
 *   OPEN <ret>
 *   NSTREAMS <n>
 *   STREAM <index> codec_type=.. codec_id=.. sample_rate=.. nb_channels=..
 *          ch_mask=.. initial_padding=.. trailing_padding=..
 *          bits_per_coded_sample=.. frame_size=.. block_align=..
 *          extradata_size=.. start_time=.. duration=.. time_base=../..
 *          pts_wrap_bits=.. need_parsing=.. start_skip_samples=..
 *          first_discard_sample=.. last_discard_sample=..
 *   META <key>=<value>
 *   PKT <ret> size=.. pos=.. pts=.. dts=.. duration=.. flags=..
 *       stream_index=.. md5=<32 hex>
 *   END <ret>
 *   TELL <pos>
 *   EOF <0|1>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#include "libavformat/avformat.h"
#include "libavformat/demux.h"
#include "libavformat/internal.h"
#include "libavcodec/codec_par.h"
#include "libavutil/dict.h"
#include "libavutil/md5.h"
#include "libavutil/mem.h"
#include "libavutil/error.h"

extern const FFInputFormat ff_dtshd_demuxer;

typedef struct {
    const uint8_t *data;
    size_t size;
    int64_t pos;
} MemState;

static int mem_read(void *opaque, uint8_t *buf, int buf_size)
{
    MemState *m = opaque;
    size_t left;
    int n;
    if (m->pos < 0 || (size_t)m->pos >= m->size)
        return AVERROR_EOF;
    left = m->size - (size_t)m->pos;
    n = (int)(left < (size_t)buf_size ? left : (size_t)buf_size);
    memcpy(buf, m->data + m->pos, n);
    m->pos += n;
    return n;
}

static int64_t mem_seek(void *opaque, int64_t offset, int whence)
{
    MemState *m = opaque;
    int64_t base, np;
    switch (whence & ~AVSEEK_FORCE) {
    case AVSEEK_SIZE:
        return (int64_t)m->size;
    case SEEK_SET:
        base = 0;
        break;
    case SEEK_CUR:
        base = m->pos;
        break;
    case SEEK_END:
        base = (int64_t)m->size;
        break;
    default:
        return AVERROR(EINVAL);
    }
    np = base + offset;
    if (np < 0)
        return AVERROR(EINVAL);
    m->pos = np;
    return np;
}

static void dump_dict(AVDictionary *d)
{
    const AVDictionaryEntry *e = NULL;
    while ((e = av_dict_get(d, "", e, AV_DICT_IGNORE_SUFFIX)))
        printf("META %s=%s\n", e->key, e->value);
}

int main(int argc, char **argv)
{
    FILE *f;
    uint8_t *data;
    long sz;
    int seekable, ret, score, i;
    AVFormatContext *s;
    AVIOContext *pb;
    unsigned char *iobuf;
    MemState m;
    AVPacket *pkt;

    if (argc < 3) {
        fprintf(stderr, "usage: %s file seek|noseek\n", argv[0]);
        return 2;
    }
    seekable = !strcmp(argv[2], "seek");

    f = fopen(argv[1], "rb");
    if (!f) {
        perror("fopen");
        return 2;
    }
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    data = malloc(sz ? (size_t)sz : 1);
    if (!data) {
        perror("malloc");
        return 2;
    }
    if (sz && fread(data, 1, (size_t)sz, f) != (size_t)sz) {
        perror("fread");
        return 2;
    }
    fclose(f);

    /* dtshd_probe */
    {
        AVProbeData pd = { 0 };
        pd.buf = av_mallocz((size_t)sz + AVPROBE_PADDING_SIZE);
        if (!pd.buf)
            return 2;
        if (sz)
            memcpy(pd.buf, data, (size_t)sz);
        pd.buf_size = (int)sz;
        score = ff_dtshd_demuxer.read_probe(&pd);
        av_free(pd.buf);
    }
    printf("PROBE %d\n", score);

    /* Context setup mirroring avformat_open_input's essentials. */
    s = avformat_alloc_context();
    if (!s)
        return 2;
    iobuf = av_malloc(32768);
    if (!iobuf)
        return 2;
    m.data = data;
    m.size = (size_t)sz;
    m.pos = 0;
    pb = avio_alloc_context(iobuf, 32768, 0, &m, mem_read, NULL,
                            seekable ? mem_seek : NULL);
    if (!pb)
        return 2;
    s->pb = pb;
    s->flags |= AVFMT_FLAG_CUSTOM_IO;
    s->iformat = &ff_dtshd_demuxer.p;
    s->priv_data = av_mallocz(ff_dtshd_demuxer.priv_data_size);
    if (!s->priv_data)
        return 2;
    s->url = av_strdup("");
    s->start_time = s->duration = AV_NOPTS_VALUE;

    ret = ff_dtshd_demuxer.read_header(s);
    printf("OPEN %d\n", ret);
    printf("NSTREAMS %d\n", s->nb_streams);
    for (i = 0; i < s->nb_streams; i++) {
        AVStream *st = s->streams[i];
        FFStream *sti = ffstream(st);
        printf("STREAM %d codec_type=%d codec_id=%d sample_rate=%d "
               "nb_channels=%d ch_mask=%" PRIu64 " initial_padding=%d "
               "trailing_padding=%d bits_per_coded_sample=%d frame_size=%d "
               "block_align=%d extradata_size=%d start_time=%" PRId64
               " duration=%" PRId64 " time_base=%d/%d pts_wrap_bits=%d "
               "need_parsing=%d start_skip_samples=%" PRId64
               " first_discard_sample=%" PRId64
               " last_discard_sample=%" PRId64 "\n",
               st->index, st->codecpar->codec_type, st->codecpar->codec_id,
               st->codecpar->sample_rate, st->codecpar->ch_layout.nb_channels,
               st->codecpar->ch_layout.u.mask, st->codecpar->initial_padding,
               st->codecpar->trailing_padding,
               st->codecpar->bits_per_coded_sample, st->codecpar->frame_size,
               st->codecpar->block_align, st->codecpar->extradata_size,
               st->start_time, st->duration, st->time_base.num,
               st->time_base.den, st->pts_wrap_bits, sti->need_parsing,
               sti->start_skip_samples, sti->first_discard_sample,
               sti->last_discard_sample);
    }
    dump_dict(s->metadata);

    if (ret >= 0) {
        pkt = av_packet_alloc();
        if (!pkt)
            return 2;
        for (;;) {
            ret = ff_dtshd_demuxer.read_packet(s, pkt);
            if (ret < 0) {
                printf("END %d\n", ret);
                break;
            }
            {
                uint8_t digest[16];
                char md5[33];
                av_md5_sum(digest, pkt->data, pkt->size);
                for (i = 0; i < 16; i++)
                    sprintf(md5 + 2 * i, "%02x", digest[i]);
                md5[32] = 0;
                printf("PKT %d size=%d pos=%" PRId64 " pts=%" PRId64
                       " dts=%" PRId64 " duration=%" PRId64 " flags=%d "
                       "stream_index=%d md5=%s\n",
                       ret, pkt->size, pkt->pos, pkt->pts, pkt->dts,
                       pkt->duration, pkt->flags, pkt->stream_index, md5);
            }
            av_packet_unref(pkt);
        }
        av_packet_free(&pkt);
    }
    printf("TELL %" PRId64 "\n", avio_tell(pb));
    printf("EOF %d\n", avio_feof(pb));

    /* avformat_free_context frees s->priv_data, s->url and s->metadata. */
    avio_context_free(&pb);
    avformat_free_context(s);
    free(data);
    return 0;
}
