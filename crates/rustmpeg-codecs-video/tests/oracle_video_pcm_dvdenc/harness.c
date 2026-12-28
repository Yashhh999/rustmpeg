/* Oracle harness for the verbatim libavcodec/pcm-dvdenc.c (FFmpeg release/9.1).
 *
 * Build:  gcc -O2 -fwrapv -I stubs -I . harness.c -o harness
 * Run:    ./harness > dump.txt
 *
 * pcm-dvdenc.c is included verbatim; the stub headers in stubs/ provide the
 * minimal FFmpeg surface it needs.  The harness drives pcm_dvd_encode_init()
 * and pcm_dvd_encode_frame() directly (bypassing avcodec_open2 / the generic
 * encode layer) and dumps deterministic inputs + outputs.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pcm-dvdenc.c"

/* --- ff_get_encode_buffer (libavcodec/encode.c): malloc-backed packet --- */
int ff_get_encode_buffer(AVCodecContext *avctx, AVPacket *avpkt, int64_t size, int flags)
{
    (void)avctx;
    (void)flags;
    if (size < 0 || size > 0x7fffffffLL)
        return AVERROR(EINVAL);
    avpkt->data = (uint8_t *)malloc((size_t)size);
    if (!avpkt->data)
        return AVERROR(ENOMEM);
    avpkt->size = (int)size;
    return 0;
}

/* --- deterministic input generator (mirrored in the Rust tests) --- */
static uint64_t rng_state;

static void rng_seed(uint64_t seed)
{
    rng_state = seed;
}

static uint8_t rng_byte(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint8_t)(rng_state >> 33);
}

/* Interesting 32-byte prefix: min/max/tie values for both depths. */
static const uint8_t interesting[32] = {
    0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
    0x7f, 0xff, 0xff, 0xff, 0x80, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00,
    0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0,
};

enum pattern { PAT_LCG, PAT_SILENCE, PAT_MAX, PAT_RAMP };

static void gen_input(uint8_t *buf, size_t n, uint64_t seed, enum pattern pat, int fmt)
{
    size_t i;
    rng_seed(seed);
    for (i = 0; i < n; i++)
        buf[i] = rng_byte();
    for (i = 0; i < sizeof(interesting) && i < n; i++)
        buf[i] = interesting[i];
    for (i = 32; i < 48 && i < n; i++)
        buf[i] = (uint8_t)i;
    if (pat == PAT_SILENCE) {
        memset(buf, 0, n);
    } else if (pat == PAT_MAX) {
        if (fmt == AV_SAMPLE_FMT_S16) {
            for (i = 0; i + 1 < n; i += 2) {
                buf[i] = (i / 2) & 1 ? 0x00 : 0xff;
                buf[i + 1] = (i / 2) & 1 ? 0x80 : 0x7f;
            }
        } else {
            for (i = 0; i + 3 < n; i += 4) {
                int hi = (i / 4) & 1;
                buf[i] = hi ? 0x00 : 0xff;
                buf[i + 1] = hi ? 0x00 : 0xff;
                buf[i + 2] = hi ? 0x00 : 0xff;
                buf[i + 3] = hi ? 0x80 : 0x7f;
            }
        }
    } else if (pat == PAT_RAMP) {
        if (fmt == AV_SAMPLE_FMT_S16) {
            for (i = 0; i + 1 < n; i += 2) {
                uint16_t v = (uint16_t)(i / 2);
                buf[i] = (uint8_t)(v >> 8);
                buf[i + 1] = (uint8_t)v;
            }
        } else {
            for (i = 0; i + 3 < n; i += 4) {
                uint32_t v = (uint32_t)(i / 4);
                buf[i] = (uint8_t)(v >> 24);
                buf[i + 1] = (uint8_t)(v >> 16);
                buf[i + 2] = (uint8_t)(v >> 8);
                buf[i + 3] = (uint8_t)v;
            }
        }
    }
}

static void hexdump(const uint8_t *p, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        printf("%02x", p[i]);
}

typedef struct {
    int fmt;
    int rate;
    int channels;
    int nb_samples;
    enum pattern pat;
    const char *tag;
} Case;

#define MAX_CASES 256
static Case cases[MAX_CASES];
static int ncases;

static void add_case(int fmt, int rate, int channels, int nb_samples, enum pattern pat, const char *tag)
{
    if (ncases >= MAX_CASES) {
        fprintf(stderr, "too many cases\n");
        exit(1);
    }
    cases[ncases].fmt = fmt;
    cases[ncases].rate = rate;
    cases[ncases].channels = channels;
    cases[ncases].nb_samples = nb_samples;
    cases[ncases].pat = pat;
    cases[ncases].tag = tag;
    ncases++;
}

static void dump_init(int fmt, int rate, int channels, PCMDVDContext *s, AVCodecContext *avctx)
{
    printf("INIT|%s|%d|%d|", fmt == AV_SAMPLE_FMT_S16 ? "s16" : "s32", rate, channels);
    hexdump(s->header, 3);
    printf("|%d|%d|%d|%d|%d|%d|%lld\n",
           s->block_size, s->samples_per_block, s->groups_per_block,
           avctx->frame_size, avctx->bits_per_coded_sample, avctx->block_align,
           (long long)avctx->bit_rate);
}

static void run_case(const Case *c)
{
    AVCodecContext avctx;
    PCMDVDContext s;
    AVFrame frame;
    AVPacket pkt;
    int got = 0;
    int ret;
    size_t nbytes, i;
    uint8_t *input;

    memset(&avctx, 0, sizeof(avctx));
    memset(&s, 0, sizeof(s));
    memset(&frame, 0, sizeof(frame));
    memset(&pkt, 0, sizeof(pkt));

    avctx.priv_data = &s;
    avctx.sample_rate = c->rate;
    avctx.sample_fmt = c->fmt;
    avctx.ch_layout.order = AV_CHANNEL_ORDER_NATIVE;
    avctx.ch_layout.nb_channels = c->channels;
    avctx.ch_layout.u.mask = 0; /* not used by the codec itself */

    ret = pcm_dvd_encode_init(&avctx);
    if (ret < 0) {
        fprintf(stderr, "init failed\n");
        exit(1);
    }

    nbytes = (size_t)c->nb_samples * (size_t)c->channels *
             (c->fmt == AV_SAMPLE_FMT_S16 ? 2u : 4u);
    input = (uint8_t *)malloc(nbytes ? nbytes : 1);
    if (!input)
        exit(1);
    gen_input(input, nbytes, 0x9E3779B97F4A7C15ULL ^ (uint64_t)(c->fmt * 131 + c->rate * 17 + c->channels * 7 + c->nb_samples), c->pat, c->fmt);

    frame.nb_samples = c->nb_samples;
    frame.data[0] = input;

    ret = pcm_dvd_encode_frame(&avctx, &pkt, &frame, &got);
    if (ret < 0) {
        fprintf(stderr, "encode failed\n");
        exit(1);
    }

    printf("CASE|%s|%d|%d|%d|%d|%s|%zu|", c->tag, c->rate, c->channels,
           c->nb_samples, got, c->fmt == AV_SAMPLE_FMT_S16 ? "s16" : "s32", nbytes);
    hexdump(input, nbytes);
    printf("|%d|", got ? pkt.size : 0);
    if (got)
        hexdump(pkt.data, (size_t)pkt.size);
    printf("\n");

    free(input);
    free(pkt.data);
}

int main(void)
{
    static const int fmts[2] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32 };
    static const int rates[2] = { 48000, 96000 };
    static const int chans[4] = { 1, 2, 6, 8 };
    int fi, ri, ci;

    printf("# pcm-dvdenc oracle dump (verbatim FFmpeg release/9.1 libavcodec/pcm-dvdenc.c)\n");
    printf("# gcc -O2 -fwrapv; INIT fmt rate channels header block_size spb gpb frame_size bits block_align bit_rate\n");
    printf("# CASE tag rate channels nb_samples got fmt nbytes input_hex out_nbytes out_hex\n");

    for (fi = 0; fi < 2; fi++) {
        for (ri = 0; ri < 2; ri++) {
            for (ci = 0; ci < 4; ci++) {
                int fmt = fmts[fi], rate = rates[ri], channels = chans[ci];
                AVCodecContext avctx;
                PCMDVDContext s;
                int spb, fs;

                memset(&avctx, 0, sizeof(avctx));
                memset(&s, 0, sizeof(s));
                avctx.priv_data = &s;
                avctx.sample_rate = rate;
                avctx.sample_fmt = fmt;
                avctx.ch_layout.order = AV_CHANNEL_ORDER_NATIVE;
                avctx.ch_layout.nb_channels = channels;
                if (pcm_dvd_encode_init(&avctx) < 0) {
                    /* Bitrate check: AVERROR(EINVAL) = -22. */
                    printf("INITFAIL|%s|%d|%d|-22\n",
                           fmt == AV_SAMPLE_FMT_S16 ? "s16" : "s32", rate, channels);
                    continue;
                }
                dump_init(fmt, rate, channels, &s, &avctx);
                spb = s.samples_per_block;
                fs = avctx.frame_size;

                add_case(fmt, rate, channels, spb, PAT_LCG, "one_block");
                add_case(fmt, rate, channels, spb * 2 + 1, PAT_LCG, "two_blocks_partial");
                add_case(fmt, rate, channels, 1, PAT_LCG, "one_sample");
                add_case(fmt, rate, channels, 0, PAT_LCG, "empty");
                if (spb > 1)
                    add_case(fmt, rate, channels, spb - 1, PAT_LCG, "below_block");
                add_case(fmt, rate, channels, fs, PAT_LCG, "full_frame");
            }
        }
    }

    /* Multi-block full frames. */
    add_case(AV_SAMPLE_FMT_S16, 48000, 2, 1004, PAT_LCG, "multi_s16_stereo");
    add_case(AV_SAMPLE_FMT_S32, 48000, 2, 336, PAT_LCG, "multi_s32_stereo");
    /* Pattern torture cases. */
    add_case(AV_SAMPLE_FMT_S16, 48000, 2, 502, PAT_SILENCE, "pat_silence_s16");
    add_case(AV_SAMPLE_FMT_S16, 48000, 2, 502, PAT_MAX, "pat_max_s16");
    add_case(AV_SAMPLE_FMT_S16, 48000, 2, 502, PAT_RAMP, "pat_ramp_s16");
    add_case(AV_SAMPLE_FMT_S32, 48000, 2, 168, PAT_SILENCE, "pat_silence_s32");
    add_case(AV_SAMPLE_FMT_S32, 48000, 2, 168, PAT_MAX, "pat_max_s32");
    add_case(AV_SAMPLE_FMT_S32, 48000, 1, 168, PAT_RAMP, "pat_ramp_s32");

    {
        int i;
        for (i = 0; i < ncases; i++)
            run_case(&cases[i]);
    }
    printf("# total cases: %d\n", ncases);
    return 0;
}
