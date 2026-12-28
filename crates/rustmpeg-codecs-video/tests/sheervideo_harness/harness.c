/*
 * Oracle harness for libavcodec/sheervideo.c (FFmpeg release/9.1).
 *
 * Links the VERBATIM release/9.1 decoder from the static FFmpeg 9.1 build
 * (git tree 08fe207, configure --disable-asm --enable-static --disable-shared
 * --prefix=/home/vscode/ffmpeg9-inst, gcc 12.2.0 -O2). The decoder is driven
 * through the public avcodec_open2 / avcodec_send_packet /
 * avcodec_receive_frame API with thread_count = 1.
 *
 * The verbatim sources are committed under src/libavcodec/ for reference
 * and for rebuilding the harness against a local FFmpeg 9.1 build:
 *
 *     gcc -O2 -fwrapv -I "$FFMPEG9/include" -o harness harness.c \
 *         -L "$FFMPEG9/lib" -lavcodec -lavutil -lswresample -lm -lz \
 *         -latomic -pthread -llzma
 *     ./harness > transcript.txt
 *
 * (sheervideo.c itself is not compiled by this harness: the oracle is the
 * real libavcodec.a. src/libavcodec/sheervideodata.h IS compiled in, to
 * build canonical codewords for the deterministic packet generator.)
 *
 * Packet generation: every row is either raw (flag bit 1 + N samples of
 * 8/10 bits) or VLC-coded (flag bit 0 + N canonical codewords). The
 * canonical assignment mirrors ff_vlc_init_from_lengths exactly (the same
 * algorithm build_vlc uses), so every generated codeword is valid for the
 * real decoder table. All Sheer tables are complete (Kraft = 1), so no
 * invalid code is ever produced.
 *
 * The frame allocator is a zeroing get_buffer2: the C decoder leaves the
 * 4th byte of RGB0/ARGB pixels and all linesize padding untouched, and
 * ff_frame_get_video_buffer uses av_buffer_alloc (uninitialized). Zeroing
 * makes the oracle deterministic; the Rust port zero-fills its planes.
 *
 * Transcript format (one CASE block per stream):
 *
 *     CASE <name>
 *     OPEN <width> <height>
 *     PKT <packet-hex>
 *     SEND <ret>
 *     FRAME <pixfmt> <w> <h> <visible-region-hex>   (or NORECV <ret>)
 *     ...
 *     FLUSH
 *     RECV <ret>
 *     END
 *
 * FRAME hex is av_image_copy_to_buffer(..., align=1): the visible region
 * of every plane, tightly packed, native-endian (LE) 16-bit samples for
 * the 10-bit formats.
 */
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "src/libavcodec/sheervideodata.h"

/* ------------------------------------------------------------------ */
/* deterministic RNG (xorshift32)                                      */
/* ------------------------------------------------------------------ */

static uint32_t rng_state;

static uint32_t rng_next(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* ------------------------------------------------------------------ */
/* canonical codewords — mirror of ff_vlc_init_from_lengths            */
/* ------------------------------------------------------------------ */

typedef struct {
    int sym;
    int len;
    uint32_t code; /* right-aligned in its low len bits */
} Canon;

static int build_canonical(const SheerTable *t, Canon *out, int max_out)
{
    uint8_t lens[1024];
    unsigned count = 0;
    const uint8_t *cur = t->lens;
    int j = 0;
    uint32_t code = 0;

    for (int step = 1, len = 1; len > 0; len += step) {
        unsigned new_count = count;
        if (len == 16) {
            new_count += t->nb_16s;
            step = -1;
        } else {
            new_count += *cur++;
        }
        for (; count < new_count; count++)
            lens[count] = (uint8_t)len;
    }
    for (unsigned i = 0; i < count; i++) {
        int len = lens[i];
        if (len == 0)
            continue;
        if (j >= max_out)
            return -1;
        out[j].sym = (int)i;
        out[j].len = len;
        out[j].code = code >> (32 - len);
        j++;
        code += 1u << (32 - len);
    }
    return j;
}

/* ------------------------------------------------------------------ */
/* MSB-first bit writer                                                */
/* ------------------------------------------------------------------ */

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t len;
    uint32_t acc;
    int bit;
} BitWriter;

static void bw_init(BitWriter *bw, uint8_t *buf, size_t cap)
{
    bw->buf = buf;
    bw->cap = cap;
    bw->len = 0;
    bw->acc = 0;
    bw->bit = 0;
}

static void bw_put(BitWriter *bw, int n, uint32_t v)
{
    for (int i = n - 1; i >= 0; i--) {
        bw->acc = (bw->acc << 1) | ((v >> i) & 1u);
        if (++bw->bit == 8) {
            if (bw->len >= bw->cap) {
                fprintf(stderr, "bitwriter overflow\n");
                exit(2);
            }
            bw->buf[bw->len++] = (uint8_t)bw->acc;
            bw->acc = 0;
            bw->bit = 0;
        }
    }
}

static void bw_finish(BitWriter *bw)
{
    if (bw->bit) {
        if (bw->len >= bw->cap) {
            fprintf(stderr, "bitwriter overflow\n");
            exit(2);
        }
        bw->buf[bw->len++] = (uint8_t)(bw->acc << (8 - bw->bit));
        bw->acc = 0;
        bw->bit = 0;
    }
}

/* ------------------------------------------------------------------ */
/* format table                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    char fourcc[4];
    const SheerTable *table; /* [2] */
    int bits;                /* 8 or 10 */
    int per_pixel;           /* samples per pixel (444/packed), 0 for 422 */
    int per_pair;            /* samples per 2-pixel iteration (422), 0 else */
    int packed;              /* single packed plane */
} Fmt;

#define F(a, b, c, d, table, bits, pp, pr, packed) \
    { { a, b, c, d }, table, bits, pp, pr, packed }

static const Fmt FMTS[] = {
    F(' ', 'R', 'G', 'B', rgb, 8, 3, 0, 1),
    F(' ', 'r', 'G', 'B', rgbi, 8, 3, 0, 1),
    F('A', 'R', 'G', 'X', rgbx, 10, 4, 0, 0),
    F('A', 'r', 'G', 'X', rgbxi, 10, 4, 0, 0),
    F('R', 'G', 'B', 'X', rgbx, 10, 3, 0, 0),
    F('r', 'G', 'B', 'X', rgbxi, 10, 3, 0, 0),
    F('A', 'R', 'G', 'B', rgb, 8, 4, 0, 1),
    F('A', 'r', 'G', 'B', rgbi, 8, 4, 0, 1),
    F('A', 'Y', 'B', 'R', ybr, 8, 4, 0, 0),
    F('A', 'Y', 'b', 'R', ybr, 8, 4, 0, 0),
    F('A', 'y', 'B', 'R', ybri, 8, 4, 0, 0),
    F('A', 'y', 'b', 'R', ybri, 8, 4, 0, 0),
    F(' ', 'Y', 'B', 'R', ybr, 8, 3, 0, 0),
    F(' ', 'Y', 'b', 'R', ybr, 8, 3, 0, 0),
    F(' ', 'y', 'B', 'R', ybri, 8, 3, 0, 0),
    F(' ', 'y', 'b', 'R', ybri, 8, 3, 0, 0),
    F('Y', 'B', 'R', 0x0a, ybr10, 10, 3, 0, 0),
    F('y', 'B', 'R', 0x0a, ybr10i, 10, 3, 0, 0),
    F('C', 'A', '4', 'p', ybr10, 10, 4, 0, 0),
    F('C', 'A', '4', 'i', ybr10i, 10, 4, 0, 0),
    F('B', 'Y', 'R', 'Y', byry, 8, 0, 4, 0),
    F('B', 'Y', 'R', 'y', byryi, 8, 0, 4, 0),
    F('Y', 'b', 'Y', 'r', ybyr, 8, 0, 4, 0),
    F('C', '8', '2', 'p', byry, 8, 0, 6, 0),
    F('C', '8', '2', 'i', byryi, 8, 0, 6, 0),
    F(0xa2, 'Y', 'R', 'Y', yry10, 10, 0, 4, 0),
    F(0xa2, 'Y', 'R', 'y', yry10i, 10, 0, 4, 0),
    F('C', 'A', '2', 'p', yry10, 10, 0, 6, 0),
    F('C', 'A', '2', 'i', yry10i, 10, 0, 6, 0),
};

#define NFMT (int)(sizeof(FMTS) / sizeof(FMTS[0]))

/* ------------------------------------------------------------------ */
/* zeroing frame allocator                                             */
/* ------------------------------------------------------------------ */

static int zeroing_get_buffer2(AVCodecContext *avctx, AVFrame *frame, int flags)
{
    (void)avctx;
    (void)flags;
    int ret = av_frame_get_buffer(frame, 0);
    if (ret < 0)
        return ret;
    for (int i = 0; i < 4 && frame->data[i]; i++) {
        int ls = frame->linesize[i] < 0 ? -frame->linesize[i] : frame->linesize[i];
        memset(frame->data[i], 0, (size_t)ls * (size_t)frame->height);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* transcript helpers                                                  */
/* ------------------------------------------------------------------ */

static void hexdump(const uint8_t *p, size_t n)
{
    static const char dig[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        putchar(dig[p[i] >> 4]);
        putchar(dig[p[i] & 15]);
    }
}

/* ------------------------------------------------------------------ */
/* packet generation                                                   */
/* ------------------------------------------------------------------ */

/* mode: 0 = mixed raw/VLC rows, 1 = raw only, 2 = VLC only */
static size_t gen_packet(const Fmt *f, int w, int h, int mode, uint32_t seed,
                         uint8_t *pkt, size_t pktcap)
{
    static Canon codes[1024];
    static uint8_t payload[1 << 20];
    int ncodes = build_canonical(f->table, codes, 1024);
    int samples_per_row = f->per_pair ? f->per_pair * ((w + 1) / 2)
                                      : f->per_pixel * w;
    uint32_t mask = f->bits == 10 ? 1023u : 255u;
    BitWriter bw;

    if (ncodes <= 0 || pktcap < 20 || sizeof(payload) < pktcap - 20) {
        fprintf(stderr, "gen_packet: bad args\n");
        exit(2);
    }
    rng_state = seed;
    memset(pkt, 0, 20);
    pkt[0] = 'S';
    pkt[1] = 'h';
    pkt[2] = 'i';
    pkt[3] = 'r';
    memcpy(pkt + 16, f->fourcc, 4);
    bw_init(&bw, payload, sizeof(payload));
    for (int y = 0; y < h; y++) {
        int raw = mode == 1 ? 1 : mode == 2 ? 0 : (int)(rng_next() & 1u);
        bw_put(&bw, 1, (uint32_t)raw);
        if (raw) {
            for (int s = 0; s < samples_per_row; s++)
                bw_put(&bw, f->bits, rng_next() & mask);
        } else {
            for (int s = 0; s < samples_per_row; s++) {
                int idx = (int)(rng_next() % (uint32_t)ncodes);
                bw_put(&bw, codes[idx].len, codes[idx].code);
            }
        }
    }
    bw_finish(&bw);
    memcpy(pkt + 20, payload, bw.len);
    return 20 + bw.len;
}

/* ------------------------------------------------------------------ */
/* decode driver                                                       */
/* ------------------------------------------------------------------ */

/* Drives one packet through a fresh decoder context. Reports the
 * avcodec_send_packet and avcodec_receive_frame results separately (FFmpeg
 * eagerly decodes inside send_packet, so a decode error is returned by
 * SEND and the following RECEIVE reports EAGAIN — the packet is consumed).
 * On success fills frame info. */
static void decode_pkt(int w, int h, const uint8_t *data, size_t len,
                       int *send_ret, int *recv_ret,
                       int *pkt_fmt, int *pkt_w, int *pkt_h,
                       uint8_t *framebuf, size_t framecap)
{
    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_SHEERVIDEO);
    AVCodecContext *avctx;
    AVPacket *pkt;
    AVFrame *frame;
    int ret;

    *send_ret = 0;
    *recv_ret = -11; /* AVERROR(EAGAIN) */
    *pkt_fmt = -1;
    if (!codec) {
        fprintf(stderr, "no sheervideo decoder\n");
        exit(2);
    }
    avctx = avcodec_alloc_context3(codec);
    if (!avctx) {
        fprintf(stderr, "alloc_context3\n");
        exit(2);
    }
    avctx->codec_type = AVMEDIA_TYPE_VIDEO;
    avctx->width = w;
    avctx->height = h;
    avctx->thread_count = 1;
    avctx->get_buffer2 = zeroing_get_buffer2;
    ret = avcodec_open2(avctx, codec, NULL);
    if (ret < 0) {
        fprintf(stderr, "avcodec_open2(%dx%d) = %d\n", w, h, ret);
        exit(2);
    }
    pkt = av_packet_alloc();
    frame = av_frame_alloc();
    if (!pkt || !frame) {
        fprintf(stderr, "alloc\n");
        exit(2);
    }
    ret = av_new_packet(pkt, (int)len);
    if (ret < 0) {
        fprintf(stderr, "av_new_packet\n");
        exit(2);
    }
    memcpy(pkt->data, data, len);
    ret = avcodec_send_packet(avctx, pkt);
    *send_ret = ret;
    ret = avcodec_receive_frame(avctx, frame);
    *recv_ret = ret;
    if (ret >= 0) {
        int sz = av_image_get_buffer_size(frame->format, frame->width,
                                          frame->height, 1);
        if (sz < 0 || (size_t)sz > framecap) {
            fprintf(stderr, "frame buffer too small\n");
            exit(2);
        }
        ret = av_image_copy_to_buffer(framebuf, sz,
                                      (const uint8_t * const *)frame->data,
                                      frame->linesize, frame->format,
                                      frame->width, frame->height, 1);
        if (ret < 0) {
            fprintf(stderr, "av_image_copy_to_buffer\n");
            exit(2);
        }
        *pkt_fmt = frame->format;
        *pkt_w = frame->width;
        *pkt_h = frame->height;
    }
    av_frame_free(&frame);
    av_packet_free(&pkt);
    avcodec_free_context(&avctx);
}

/* ------------------------------------------------------------------ */
/* case emission                                                       */
/* ------------------------------------------------------------------ */

static void emit_case(const char *name, int w, int h, const uint8_t *pkt,
                      size_t len)
{
    static uint8_t framebuf[1 << 20];
    int fmt, fw, fh, send_ret, recv_ret;

    printf("CASE %s\n", name);
    printf("OPEN %d %d\n", w, h);
    printf("PKT ");
    hexdump(pkt, len);
    printf("\n");
    decode_pkt(w, h, pkt, len, &send_ret, &recv_ret, &fmt, &fw, &fh,
               framebuf, sizeof(framebuf));
    printf("SEND %d\n", send_ret);
    if (recv_ret >= 0) {
        int sz = av_image_get_buffer_size(fmt, fw, fh, 1);
        printf("FRAME %d %d %d ", fmt, fw, fh);
        hexdump(framebuf, (size_t)sz);
        printf("\n");
    } else {
        printf("NORECV %d\n", recv_ret);
    }
    printf("END\n");
}

/* Multi-packet stream on one decoder context. */
static void emit_stream(const char *name, int w, int h,
                        const uint8_t *const *pkts, const size_t *lens,
                        int n)
{
    static uint8_t framebuf[1 << 20];
    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_SHEERVIDEO);
    AVCodecContext *avctx;
    AVPacket *pkt;
    AVFrame *frame;
    int ret;

    printf("CASE %s\n", name);
    printf("OPEN %d %d\n", w, h);
    avctx = avcodec_alloc_context3(codec);
    avctx->codec_type = AVMEDIA_TYPE_VIDEO;
    avctx->width = w;
    avctx->height = h;
    avctx->thread_count = 1;
    avctx->get_buffer2 = zeroing_get_buffer2;
    ret = avcodec_open2(avctx, codec, NULL);
    if (ret < 0) {
        fprintf(stderr, "stream open\n");
        exit(2);
    }
    pkt = av_packet_alloc();
    frame = av_frame_alloc();
    for (int i = 0; i < n; i++) {
        printf("PKT ");
        hexdump(pkts[i], lens[i]);
        printf("\n");
        ret = av_new_packet(pkt, (int)lens[i]);
        if (ret < 0) {
            fprintf(stderr, "av_new_packet\n");
            exit(2);
        }
        memcpy(pkt->data, pkts[i], lens[i]);
        ret = avcodec_send_packet(avctx, pkt);
        printf("SEND %d\n", ret);
        if (ret >= 0) {
            ret = avcodec_receive_frame(avctx, frame);
        } else {
            /* failed send: receive_frame must report EAGAIN */
            ret = avcodec_receive_frame(avctx, frame);
        }
        if (ret >= 0) {
            int sz = av_image_get_buffer_size(frame->format, frame->width,
                                              frame->height, 1);
            ret = av_image_copy_to_buffer(framebuf, sz,
                                          (const uint8_t * const *)frame->data,
                                          frame->linesize, frame->format,
                                          frame->width, frame->height, 1);
            if (ret < 0) {
                fprintf(stderr, "copy_to_buffer\n");
                exit(2);
            }
            printf("FRAME %d %d %d ", frame->format, frame->width, frame->height);
            hexdump(framebuf, (size_t)sz);
            printf("\n");
        } else {
            printf("NORECV %d\n", ret);
        }
        av_frame_unref(frame);
    }
    av_packet_free(&pkt);
    printf("FLUSH\n");
    ret = avcodec_send_packet(avctx, NULL);
    printf("SENDFLUSH %d\n", ret);
    ret = avcodec_receive_frame(avctx, frame);
    printf("RECV %d\n", ret);
    av_frame_free(&frame);
    avcodec_free_context(&avctx);
    printf("END\n");
}

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */

static uint32_t case_seed(const char *fourcc, int w, int h, int mode)
{
    uint32_t s = 0x9E3779B9u;
    for (int i = 0; i < 4; i++)
        s = s * 1664525u + (uint8_t)fourcc[i] + 1013904223u;
    s = s * 1664525u + (uint32_t)w + 1013904223u;
    s = s * 1664525u + (uint32_t)h + 1013904223u;
    s = s * 1664525u + (uint32_t)mode + 1013904223u;
    return s;
}

int main(void)
{
    static uint8_t pkt[1 << 20];
    char name[128];

    /* Single-packet cases: every format x {16x8 mixed, 17x9 mixed,
     * 8x1 raw, 8x1 vlc, 32x16 mixed}. */
    for (int f = 0; f < NFMT; f++) {
        const Fmt *fmt = &FMTS[f];
        static const int dims[][2] = { { 16, 8 }, { 17, 9 }, { 8, 1 }, { 8, 1 }, { 32, 16 } };
        static const int modes[] = { 0, 0, 1, 2, 0 };
        for (int c = 0; c < 5; c++) {
            int w = dims[c][0], h = dims[c][1], mode = modes[c];
            size_t len = gen_packet(fmt, w, h, mode,
                                    case_seed(fmt->fourcc, w, h, mode), pkt,
                                    sizeof(pkt));
            snprintf(name, sizeof(name), "fmt%02d_%dx%d_m%d", f, w, h, mode);
            emit_case(name, w, h, pkt, len);
        }
    }

    /* Multi-packet streams. */
    {
        /* 3x YbYr 16x8 on one context (VLC cache reuse). */
        static uint8_t p0[1 << 20], p1[1 << 20], p2[1 << 20];
        static const uint8_t *pkts[3];
        static size_t lens[3];
        const Fmt *fy = &FMTS[22]; /* YbYr */
        pkts[0] = p0;
        pkts[1] = p1;
        pkts[2] = p2;
        lens[0] = gen_packet(fy, 16, 8, 0, 0x11111111u, p0, sizeof(p0));
        lens[1] = gen_packet(fy, 16, 8, 0, 0x22222222u, p1, sizeof(p1));
        lens[2] = gen_packet(fy, 16, 8, 0, 0x33333333u, p2, sizeof(p2));
        emit_stream("stream_ybyr_x3", 16, 8, pkts, lens, 3);
    }
    {
        /* Format switch: YbYr -> RGB -> YbYr (VLC rebuild). */
        static uint8_t p0[1 << 20], p1[1 << 20], p2[1 << 20];
        static const uint8_t *pkts[3];
        static size_t lens[3];
        const Fmt *fy = &FMTS[22]; /* YbYr */
        const Fmt *fr = &FMTS[0];  /* RGB */
        pkts[0] = p0;
        pkts[1] = p1;
        pkts[2] = p2;
        lens[0] = gen_packet(fy, 16, 8, 0, 0x44444444u, p0, sizeof(p0));
        lens[1] = gen_packet(fr, 16, 8, 0, 0x55555555u, p1, sizeof(p1));
        lens[2] = gen_packet(fy, 16, 8, 0, 0x66666666u, p2, sizeof(p2));
        emit_stream("stream_switch", 16, 8, pkts, lens, 3);
    }
    {
        /* alt-flag family: AYBR -> AyBR ->  YBR ->  yBR. */
        static uint8_t p0[1 << 20], p1[1 << 20], p2[1 << 20], p3[1 << 20];
        static const uint8_t *pkts[4];
        static size_t lens[4];
        pkts[0] = p0;
        pkts[1] = p1;
        pkts[2] = p2;
        pkts[3] = p3;
        lens[0] = gen_packet(&FMTS[8], 16, 8, 0, 0x77777777u, p0, sizeof(p0));
        lens[1] = gen_packet(&FMTS[10], 16, 8, 0, 0x88888888u, p1, sizeof(p1));
        lens[2] = gen_packet(&FMTS[12], 16, 8, 0, 0x99999999u, p2, sizeof(p2));
        lens[3] = gen_packet(&FMTS[14], 16, 8, 0, 0xAAAAAAAAu, p3, sizeof(p3));
        emit_stream("stream_alt", 16, 8, pkts, lens, 4);
    }

    /* Error cases. A completely empty packet is NOT here: FFmpeg's generic
     * avcodec_send_packet rejects size-0 packets with EINVAL before
     * sheervideo is reached (sheervideo itself returns INVALIDDATA for
     * size <= 20, covered by err_19/err_20). */
    {
        static uint8_t e[64];
        /* 19 bytes */
        memset(e, 0, sizeof(e));
        emit_case("err_19", 16, 16, e, 19);
        /* 20 bytes, valid tag */
        memset(e, 0, sizeof(e));
        memcpy(e, "Shir", 4);
        emit_case("err_20", 16, 16, e, 20);
        /* 21 bytes, bad tag */
        memset(e, 0, sizeof(e));
        memcpy(e, "XXXX", 4);
        emit_case("err_badtag", 16, 16, e, 21);
        /* 21 bytes, good tag, unsupported format */
        memset(e, 0, sizeof(e));
        memcpy(e, "Shir", 4);
        memcpy(e + 16, "XXXX", 4);
        emit_case("err_fmt", 16, 16, e, 21);
        /* good tag + YbYr, packet too small for 16x16 (needs >= 36) */
        memset(e, 0, sizeof(e));
        memcpy(e, "Shir", 4);
        memcpy(e + 16, "YbYr", 4);
        emit_case("err_small", 16, 16, e, 30);
        /* zero dimensions (avcodec_open2 accepts 0x16; sheervideo's
         * ff_thread_get_buffer -> av_image_check_size then rejects it).
         * Negative dimensions are NOT here: avcodec_open2 itself rejects
         * them (-22) before sheervideo is reached, so they test the
         * generic layer, not this codec. */
        memset(e, 0, sizeof(e));
        memcpy(e, "Shir", 4);
        memcpy(e + 16, "YbYr", 4);
        emit_case("err_dim0", 0, 16, e, 64);
    }

    return 0;
}
