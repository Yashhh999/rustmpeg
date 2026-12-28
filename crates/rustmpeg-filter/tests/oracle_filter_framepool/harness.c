/*
 * Deterministic transcript harness for libavutil/framepool.c (FFmpeg
 * release/9.1), compiled verbatim against the static libavutil.a of the
 * /home/vscode/ffmpeg9 build tree (release/9.1, --disable-asm
 * --enable-static, CONFIG_MEMORY_POISONING 0, av_malloc ALIGN 16).
 *
 * Every printed value is address-independent:
 *  - buffer sizes, linesizes, pool presence, return codes, equality flags;
 *  - data offsets are printed only when the pool alignment is <= 16, where
 *    FFALIGN(av_malloc'd base, align) - base is always 0 regardless of the
 *    heap address.  For align > 16 the offset depends on the actual glibc
 *    heap address and is printed as the sentinel "?" (the Rust replay prints
 *    the same sentinel; the FFALIGN(data, align) arithmetic is covered by a
 *    separate Rust-only test against the documented 64-byte base model).
 *
 * Build (see build.sh):
 *   gcc -O2 -fwrapv -I$FF9 -I$FF9/libavutil -DHAVE_AV_CONFIG_H ... \
 *       framepool_harness.c $FF9/libavutil/libavutil.a -lm -lpthread -latomic -lz
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

#include "libavutil/framepool.h"
#include "libavutil/frame.h"
#include "libavutil/pixfmt.h"
#include "libavutil/samplefmt.h"

static void dump_video_cfg(const char *tag, const FFFramePool *p)
{
    printf("%s cfg type=%d w=%d h=%d fmt=%d align=%d ls=%d,%d,%d,%d pools=%d%d%d%d\n",
           tag, p->type, p->width, p->height, p->pix_fmt, p->align,
           p->linesize[0], p->linesize[1], p->linesize[2], p->linesize[3],
           p->pools[0] != NULL, p->pools[1] != NULL, p->pools[2] != NULL,
           p->pools[3] != NULL);
}

static void dump_audio_cfg(const char *tag, const FFFramePool *p)
{
    printf("%s cfg type=%d planes=%d ch=%d ns=%d fmt=%d align=%d ls0=%d pools0=%d\n",
           tag, p->type, p->planes, p->channels, p->nb_samples, p->sample_fmt,
           p->align, p->linesize[0], p->pools[0] != NULL);
}

/* Count non-zero bytes over every plane the frame owns (video: buf[0..3],
 * audio: buf[0..7] + extended_buf). */
static void dump_zero(const char *tag, AVFrame *f, int nplanes)
{
    long nz = 0;
    int allzero = 1;
    for (int i = 0; i < nplanes; i++) {
        AVBufferRef *b = i < 8 ? f->buf[i] : f->extended_buf[i - 8];
        if (!b)
            break;
        uint8_t *d = f->extended_data[i];
        size_t off = (size_t)(d - b->data);
        for (size_t k = off; k < b->size; k++)
            if (b->data[k]) {
                allzero = 0;
                nz++;
            }
    }
    printf("%s allzero=%d nz=%ld\n", tag, allzero, nz);
}

/* offsets != 0: print the numeric data[i] - buf[i]->data; else print the
 * address-dependent "?" sentinel. */
static void dump_video_frame(const char *tag, FFFramePool *p, int offsets)
{
    AVFrame *f = ff_frame_pool_get(p);
    printf("%s frame=%d\n", tag, f != NULL);
    if (!f)
        return;
    printf("%s w=%d h=%d fmt=%d ext=%d\n", tag, f->width, f->height, f->format,
           f->extended_data == f->data);
    for (int i = 0; i < 4; i++) {
        int have = f->buf[i] != NULL;
        char offbuf[32];
        if (!have)
            strcpy(offbuf, "-1");
        else if (offsets)
            snprintf(offbuf, sizeof(offbuf), "%zd",
                     (ptrdiff_t)(f->data[i] - f->buf[i]->data));
        else
            strcpy(offbuf, "?");
        printf("%s plane%d ls=%d have=%d size=%zu off=%s\n", tag, i,
               f->linesize[i], have,
               have ? f->buf[i]->size : (size_t)0, offbuf);
    }
    dump_zero(tag, f, 4);
    if (f->format == AV_PIX_FMT_PAL8) {
        uint32_t *pal = (uint32_t *)f->data[1];
        printf("%s pal0=%08x pal1=%08x pal2=%08x pal255=%08x\n", tag,
               pal[0], pal[1], pal[2], pal[255]);
    }
    av_frame_free(&f);
}

static void dump_audio_frame(const char *tag, FFFramePool *p, int nplanes, int offsets)
{
    AVFrame *f = ff_frame_pool_get(p);
    printf("%s frame=%d\n", tag, f != NULL);
    if (!f)
        return;
    printf("%s ns=%d ch=%d fmt=%d ls0=%d ext=%d nbext=%d\n", tag, f->nb_samples,
           f->ch_layout.nb_channels, f->format, f->linesize[0],
           f->extended_data == f->data, f->nb_extended_buf);
    for (int i = 0; i < 8; i++) {
        int have = f->buf[i] != NULL;
        char offbuf[32];
        if (!have)
            strcpy(offbuf, "-1");
        else if (offsets)
            snprintf(offbuf, sizeof(offbuf), "%zd",
                     (ptrdiff_t)(f->data[i] - f->buf[i]->data));
        else
            strcpy(offbuf, "?");
        printf("%s plane%d have=%d size=%zu off=%s\n", tag, i, have,
               have ? f->buf[i]->size : (size_t)0, offbuf);
    }
    for (int i = 0; i < f->nb_extended_buf; i++) {
        char offbuf[32];
        if (offsets)
            snprintf(offbuf, sizeof(offbuf), "%zd",
                     (ptrdiff_t)(f->extended_data[8 + i] - f->extended_buf[i]->data));
        else
            strcpy(offbuf, "?");
        printf("%s ext%d have=%d size=%zu off=%s\n", tag, i,
               f->extended_buf[i] != NULL, f->extended_buf[i]->size, offbuf);
    }
    int ok = 1;
    for (int i = 0; i < 8; i++)
        if (f->extended_data[i] != f->data[i])
            ok = 0;
    printf("%s extdata=%d\n", tag, ok);
    dump_zero(tag, f, nplanes);
    av_frame_free(&f);
}

int main(void)
{
    FFFramePool pool;
    AVFrame *fa, *fb, *fc;
    AVBufferPool *save;

    memset(&pool, 0, sizeof(pool));

    /* ---------------- video: yuv420p 64x48 align 16 ---------------- */
    printf("vinit=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 16));
    dump_video_cfg("yuv420p", &pool);
    dump_video_frame("yuv420p", &pool, 1);

    /* reuse: free a frame, the next get returns the same buffer */
    fa = ff_frame_pool_get(&pool);
    {
        uint8_t *p0 = fa->data[0];
        av_frame_free(&fa);
        fb = ff_frame_pool_get(&pool);
        printf("reuse0=%d\n", fb->data[0] == p0);
        fc = ff_frame_pool_get(&pool);
        printf("distinct=%d\n", fb->data[0] != fc->data[0]);
        av_frame_free(&fb);
        av_frame_free(&fc);
    }

    /* reinit with the same FFALIGNed geometry: no-op, raw w/h updated */
    printf("reinit_same=%d\n", ff_frame_pool_video_reinit(&pool, 63, 47, AV_PIX_FMT_YUV420P, 16));
    printf("after_same w=%d h=%d align=%d\n", pool.width, pool.height, pool.align);
    dump_video_frame("after_same", &pool, 1);

    /* reinit with the same aligned height but different raw height */
    printf("reinit_h=%d\n", ff_frame_pool_video_reinit(&pool, 64, 33, AV_PIX_FMT_YUV420P, 16));
    printf("after_h w=%d h=%d\n", pool.width, pool.height);

    /* pool pointer stability across a no-op reinit */
    save = pool.pools[0];
    printf("reinit_noop=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 16));
    printf("same_ptr=%d\n", pool.pools[0] == save);
    printf("reinit_fmt=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_RGB24, 16));
    dump_video_cfg("rgb24", &pool);
    dump_video_frame("rgb24", &pool, 1);

    /* ---------------- video: other formats ---------------- */
    printf("gray8=%d\n", ff_frame_pool_video_reinit(&pool, 33, 17, AV_PIX_FMT_GRAY8, 16));
    dump_video_cfg("gray8", &pool);
    dump_video_frame("gray8", &pool, 1);

    printf("nv12=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_NV12, 16));
    dump_video_cfg("nv12", &pool);
    dump_video_frame("nv12", &pool, 1);

    printf("yuva420p=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUVA420P, 16));
    dump_video_cfg("yuva420p", &pool);
    dump_video_frame("yuva420p", &pool, 1);

    printf("yuv420p10le=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P10LE, 16));
    dump_video_cfg("yuv420p10le", &pool);
    dump_video_frame("yuv420p10le", &pool, 1);

    printf("monow=%d\n", ff_frame_pool_video_reinit(&pool, 65, 17, AV_PIX_FMT_MONOWHITE, 16));
    dump_video_cfg("monow", &pool);
    dump_video_frame("monow", &pool, 1);

    printf("monob=%d\n", ff_frame_pool_video_reinit(&pool, 65, 17, AV_PIX_FMT_MONOBLACK, 16));
    dump_video_cfg("monob", &pool);
    dump_video_frame("monob", &pool, 1);

    /* ---------------- video: alignment ---------------- */
    printf("align1=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 1));
    dump_video_cfg("align1", &pool);
    dump_video_frame("align1", &pool, 1);

    printf("align32=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 32));
    dump_video_cfg("align32", &pool);
    dump_video_frame("align32", &pool, 0);

    printf("align64=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 64));
    dump_video_cfg("align64", &pool);
    dump_video_frame("align64", &pool, 0);

    printf("align128=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 128));
    dump_video_cfg("align128", &pool);
    dump_video_frame("align128", &pool, 0);

    printf("align256=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 256));
    dump_video_cfg("align256", &pool);
    dump_video_frame("align256", &pool, 0);

    /* non-power-of-two alignment: FFALIGN bit arithmetic, offsets sentineled */
    printf("align3=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 3));
    dump_video_cfg("align3", &pool);
    dump_video_frame("align3", &pool, 0);

    /* ---------------- video: palette ---------------- */
    printf("pinit=%d\n", ff_frame_pool_video_reinit(&pool, 32, 32, AV_PIX_FMT_PAL8, 16));
    dump_video_cfg("pal8", &pool);
    dump_video_frame("pal8", &pool, 1);

    /* palette with a large alignment: the palette is written at the aligned
     * data[1] offset, contents are address-independent */
    printf("pinit128=%d\n", ff_frame_pool_video_reinit(&pool, 32, 32, AV_PIX_FMT_PAL8, 128));
    dump_video_cfg("pal8_128", &pool);
    dump_video_frame("pal8_128", &pool, 0);

    /* ---------------- video: error paths ---------------- */
    printf("bad_w0=%d\n", ff_frame_pool_video_reinit(&pool, 0, 10, AV_PIX_FMT_YUV420P, 16));
    printf("bad_h0=%d\n", ff_frame_pool_video_reinit(&pool, 10, 0, AV_PIX_FMT_YUV420P, 16));
    printf("bad_wneg=%d\n", ff_frame_pool_video_reinit(&pool, -1, 10, AV_PIX_FMT_YUV420P, 16));
    printf("bad_hneg=%d\n", ff_frame_pool_video_reinit(&pool, 10, -1, AV_PIX_FMT_YUV420P, 16));
    printf("bad_big=%d\n", ff_frame_pool_video_reinit(&pool, 100000, 100000, AV_PIX_FMT_YUV420P, 16));
    printf("bad_max=%d\n", ff_frame_pool_video_reinit(&pool, 2147483647, 1, AV_PIX_FMT_YUV420P, 16));
    printf("bad_16k=%d\n", ff_frame_pool_video_reinit(&pool, 16384, 16384, AV_PIX_FMT_YUV420P, 16));
    printf("bad_fmt_none=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_NONE, 16));
    printf("bad_fmt=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, 99999, 16));
    printf("bad_hwaccel=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_CUDA, 16));
    /* pool is now zeroed by the failed init */
    dump_video_cfg("after_bad", &pool);
    /* a valid reinit after the failure works */
    printf("after_bad_ok=%d\n", ff_frame_pool_video_reinit(&pool, 16, 16, AV_PIX_FMT_GRAY8, 16));
    dump_video_cfg("after_bad_ok", &pool);
    /* 16000x16000 passes the size check (pool structs only, no frame get) */
    printf("big_ok=%d\n", ff_frame_pool_video_reinit(&pool, 16000, 16000, AV_PIX_FMT_YUV420P, 16));
    dump_video_cfg("big_ok", &pool);
    ff_frame_pool_uninit(&pool);

    /* ---------------- video: uninit semantics ---------------- */
    printf("u1=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 16));
    fa = ff_frame_pool_get(&pool);
    printf("outstanding=%d\n", fa != NULL);
    ff_frame_pool_uninit(&pool);
    /* the frame outlives the pool: its buffer is still valid */
    printf("out_size=%zu out_byte=%d out_w=%d out_h=%d\n",
           fa->buf[0]->size, fa->data[0][0], fa->width, fa->height);
    av_frame_free(&fa);
    dump_video_cfg("after_uninit", &pool);
    /* get on a zeroed pool: type 0 == VIDEO, format 0, no pools */
    dump_video_frame("zero_pool", &pool, 1);

    /* ---------------- audio ---------------- */
    printf("ainit=%d\n", ff_frame_pool_audio_reinit(&pool, 10, 64, AV_SAMPLE_FMT_FLTP, 16));
    dump_audio_cfg("afltp10", &pool);
    dump_audio_frame("afltp10", &pool, 10, 1);

    printf("ainit2=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_S16, 16));
    dump_audio_cfg("as16", &pool);
    dump_audio_frame("as16", &pool, 1, 1);

    printf("ainit3=%d\n", ff_frame_pool_audio_reinit(&pool, 1, 100, AV_SAMPLE_FMT_U8P, 16));
    dump_audio_cfg("au8p", &pool);
    dump_audio_frame("au8p", &pool, 1, 1);

    printf("ainit4=%d\n", ff_frame_pool_audio_reinit(&pool, 8, 32, AV_SAMPLE_FMT_S64P, 16));
    dump_audio_cfg("as64p8", &pool);
    dump_audio_frame("as64p8", &pool, 8, 1);

    printf("ainit5=%d\n", ff_frame_pool_audio_reinit(&pool, 9, 32, AV_SAMPLE_FMT_S64P, 16));
    dump_audio_cfg("as64p9", &pool);
    dump_audio_frame("as64p9", &pool, 9, 1);

    printf("ainit6=%d\n", ff_frame_pool_audio_reinit(&pool, 6, 32, AV_SAMPLE_FMT_FLT, 16));
    dump_audio_cfg("aflt6", &pool);
    dump_audio_frame("aflt6", &pool, 1, 1);

    printf("ainit7=%d\n", ff_frame_pool_audio_reinit(&pool, 3, 7, AV_SAMPLE_FMT_DBLP, 16));
    dump_audio_cfg("adblp3", &pool);
    dump_audio_frame("adblp3", &pool, 3, 1);

    /* audio alignment */
    printf("aalign1=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_S16P, 1));
    dump_audio_cfg("aalign1", &pool);
    dump_audio_frame("aalign1", &pool, 2, 1);

    printf("aalign32=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_S16P, 32));
    dump_audio_cfg("aalign32", &pool);
    dump_audio_frame("aalign32", &pool, 2, 0);

    printf("aalign128=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_S16P, 128));
    dump_audio_cfg("aalign128", &pool);
    dump_audio_frame("aalign128", &pool, 2, 0);

    /* audio reinit: same config is a no-op; same linesize but different
     * nb_samples is NOT (exact-match rule) */
    printf("areinit_same=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_S16P, 128));
    printf("areinit_ns=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 101, AV_SAMPLE_FMT_S16P, 128));
    dump_audio_cfg("ans101", &pool);

    /* audio error paths */
    printf("abad_fmt=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_NONE, 16));
    printf("abad_ch0=%d\n", ff_frame_pool_audio_reinit(&pool, 0, 100, AV_SAMPLE_FMT_S16, 16));
    printf("abad_ns0=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 0, AV_SAMPLE_FMT_S16, 16));
    printf("abad_chneg=%d\n", ff_frame_pool_audio_reinit(&pool, -1, 100, AV_SAMPLE_FMT_S16, 16));
    printf("abad_nsneg=%d\n", ff_frame_pool_audio_reinit(&pool, 2, -1, AV_SAMPLE_FMT_S16, 16));
    dump_audio_cfg("after_abad", &pool);

    /* audio frame outliving the pool */
    printf("au1=%d\n", ff_frame_pool_audio_reinit(&pool, 4, 16, AV_SAMPLE_FMT_S16P, 16));
    fa = ff_frame_pool_get(&pool);
    printf("aoutstanding=%d\n", fa != NULL);
    ff_frame_pool_uninit(&pool);
    printf("aout_ns=%d aout_ch=%d aout_ls=%d aout_byte=%d\n",
           fa->nb_samples, fa->ch_layout.nb_channels, fa->linesize[0], fa->data[0][0]);
    av_frame_free(&fa);

    /* video <-> audio type switches */
    printf("to_video=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 16));
    dump_video_cfg("to_video", &pool);
    printf("to_audio=%d\n", ff_frame_pool_audio_reinit(&pool, 2, 100, AV_SAMPLE_FMT_S16, 16));
    dump_audio_cfg("to_audio", &pool);
    printf("to_video2=%d\n", ff_frame_pool_video_reinit(&pool, 64, 48, AV_PIX_FMT_YUV420P, 16));
    dump_video_cfg("to_video2", &pool);
    ff_frame_pool_uninit(&pool);

    printf("end\n");
    return 0;
}
