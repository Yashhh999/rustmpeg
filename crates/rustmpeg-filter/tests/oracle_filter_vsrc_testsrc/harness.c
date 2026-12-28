/*
 * C oracle harness for libavfilter/vsrc_testsrc.c (FFmpeg release/9.1).
 *
 * The verbatim upstream vsrc_testsrc.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/vsrc_testsrc.c,
 * byte-identical to the copy committed next to this file, sha256
 * ad82946e5281e3bac4bef5c0f769021416b2a49b368176c6d6db282f85071d2f)
 * is #included so the file-scope static fill functions are visible, and
 * the harness is linked against the FFmpeg 9.1 static libavfilter /
 * libavutil installed in /home/vscode/ffmpeg9-inst (--disable-asm
 * --enable-static).
 *
 * Build (paths match the swarm image):
 *
 *   mkdir -p /tmp/opencode/vsrc_testsrc
 *   gcc -O2 -fwrapv -ffp-contract=off \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
 *       -include libavutil/internal.h \
 *       -o /tmp/opencode/vsrc_testsrc/harness harness.c \
 *       -L/home/vscode/ffmpeg9-inst/lib \
 *       -lavfilter -lavformat -lavcodec -lswresample -lswscale -lavutil \
 *       -lm -latomic -lz -lbz2 -lcurl -llzma -pthread
 *
 * Run and regenerate the fixture:
 *
 *   /tmp/opencode/vsrc_testsrc/harness > ../fixtures/vsrc_testsrc_oracle.txt
 *
 * Re-verify the fixture (byte-for-byte):
 *
 *   /tmp/opencode/vsrc_testsrc/harness | diff ../fixtures/vsrc_testsrc_oracle.txt -
 *
 * The transcript is deterministic: every case uses fixed integer /
 * floating-point inputs and the only entropy-free state is the LCG in
 * testsrc2's checker and the zoneplate LUT (both pure integer / libm).
 *
 * Output format (line oriented):
 *
 *   VER 9.1
 *   CASE <kind> <name> <fmt> <w> <h> <nb_frame> <pts> <tb_num> <tb_den>
 *        <nb_decimals> <alpha> <depth> <complement> <level> <type> <pw> <ph>
 *        <lut_precision> <xo> <yo> <to> <k0> <kx> <ky> <kt> <kxt> <kyt>
 *        <kxy> <kx2> <ky2> <kt2> <kU> <kV> <hash_only>
 *   P <plane> <linesize> <nbytes> <hex>     small frame: full plane dump
 *   H <plane> <linesize> <nbytes> <hash>    large frame: FNV-1a 64-bit
 *   ENDCASE
 *   END
 *
 * Every plane is dumped as `linesize * height` bytes (the C harness
 * allocates each plane with the unaligned av_image_fill_linesizes stride
 * and zero-fills it, so unwritten padding rows are deterministic).
 */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavfilter/avfilter.h"
#include "libavutil/csp.h"
#include "libavutil/frame.h"
#include "libavutil/imgutils.h"
#include "libavutil/mem.h"
#include "libavutil/pixdesc.h"

#include "vsrc_testsrc.c"

typedef struct Case {
    const char *kind;
    const char *name;
    int fmt, w, h;
    unsigned nb_frame;
    int64_t pts;
    int tb_num, tb_den;
    int nb_decimals, alpha, depth, complement, level, type_, pw, ph,
        lut_precision;
    int xo, yo, to, k0, kx, ky, kt, kxt, kyt, kxy, kx2, ky2, kt2, kU, kV;
    int hash_only;
} Case;

#define CASE(kind, name, fmt, w, h, nb_frame, pts, tb_num, tb_den,          \
             nb_decimals, alpha, depth, complement, level, type_, pw, ph,   \
             lut_precision, xo, yo, to, k0, kx, ky, kt, kxt, kyt, kxy,      \
             kx2, ky2, kt2, kU, kV, hash_only)                              \
    {                                                                       \
        kind, name, fmt, w, h, nb_frame, pts, tb_num, tb_den, nb_decimals,  \
            alpha, depth, complement, level, type_, pw, ph, lut_precision,  \
            xo, yo, to, k0, kx, ky, kt, kxt, kyt, kxy, kx2, ky2, kt2, kU,   \
            kV, hash_only,                                                  \
    }

static const Case cases[] = {
    { .kind = "testsrc", .name = "ts_64x48_f0", .fmt = AV_PIX_FMT_RGB24, .w = 64, .h = 48, .tb_num = 1, .tb_den = 25 },
    { .kind = "testsrc", .name = "ts_64x48_f3_d2", .fmt = AV_PIX_FMT_RGB24, .w = 64, .h = 48, .nb_frame = 3, .tb_num = 1, .tb_den = 25, .nb_decimals = 2 },
    { .kind = "testsrc", .name = "ts_80x64_f17_d5", .fmt = AV_PIX_FMT_RGB24, .w = 80, .h = 64, .nb_frame = 17, .tb_num = 1, .tb_den = 25, .nb_decimals = 5 },
    { .kind = "testsrc", .name = "ts_160x120_f100_d3", .fmt = AV_PIX_FMT_RGB24, .w = 160, .h = 120, .nb_frame = 100, .tb_num = 1, .tb_den = 30, .nb_decimals = 3 },
    { .kind = "testsrc", .name = "ts_320x240_f1_ntsc", .fmt = AV_PIX_FMT_RGB24, .w = 320, .h = 240, .nb_frame = 1, .tb_num = 1001, .tb_den = 30000 },
    { .kind = "testsrc", .name = "ts_64x48_f5_d17", .fmt = AV_PIX_FMT_RGB24, .w = 64, .h = 48, .nb_frame = 5, .tb_num = 1, .tb_den = 1, .nb_decimals = 17 },
    { .kind = "testsrc", .name = "ts_128x96_f250_d4", .fmt = AV_PIX_FMT_RGB24, .w = 128, .h = 96, .nb_frame = 250, .tb_num = 1, .tb_den = 60, .nb_decimals = 4 },
    { .kind = "testsrc", .name = "ts_96x80_f7_d1", .fmt = AV_PIX_FMT_RGB24, .w = 96, .h = 80, .nb_frame = 7, .tb_num = 1, .tb_den = 25, .nb_decimals = 1 },
    { .kind = "testsrc2", .name = "t2_64x64_rgba_a255_p0", .fmt = AV_PIX_FMT_RGBA, .w = 64, .h = 64, .tb_num = 1, .tb_den = 25, .alpha = 255 },
    { .kind = "testsrc2", .name = "t2_64x64_rgba_a128_p1", .fmt = AV_PIX_FMT_RGBA, .w = 64, .h = 64, .pts = 1, .tb_num = 1, .tb_den = 25, .alpha = 128 },
    { .kind = "testsrc2", .name = "t2_128x96_rgb24_p100", .fmt = AV_PIX_FMT_RGB24, .w = 128, .h = 96, .pts = 100, .tb_num = 1, .tb_den = 25, .alpha = 255 },
    { .kind = "testsrc2", .name = "t2_320x240_bgra_a0_p1000", .fmt = AV_PIX_FMT_BGRA, .w = 320, .h = 240, .pts = 1000, .tb_num = 1, .tb_den = 30, .alpha = 0 },
    { .kind = "testsrc2", .name = "t2_64x64_gbrp_p5", .fmt = AV_PIX_FMT_GBRP, .w = 64, .h = 64, .pts = 5, .tb_num = 1, .tb_den = 25, .alpha = 255 },
    { .kind = "testsrc2", .name = "t2_96x64_rgb0_p7", .fmt = AV_PIX_FMT_RGB0, .w = 96, .h = 64, .pts = 7, .tb_num = 1, .tb_den = 25, .alpha = 200 },
    { .kind = "testsrc2", .name = "t2_64x64_yuv420p_p33", .fmt = AV_PIX_FMT_YUV420P, .w = 64, .h = 64, .pts = 33, .tb_num = 1, .tb_den = 25, .alpha = 255 },
    { .kind = "color", .name = "col_rgba", .fmt = AV_PIX_FMT_RGBA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_bgra", .fmt = AV_PIX_FMT_BGRA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_argb", .fmt = AV_PIX_FMT_ARGB, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_abgr", .fmt = AV_PIX_FMT_ABGR, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_rgb24", .fmt = AV_PIX_FMT_RGB24, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_bgr24", .fmt = AV_PIX_FMT_BGR24, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_yuv420p", .fmt = AV_PIX_FMT_YUV420P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_yuv422p", .fmt = AV_PIX_FMT_YUV422P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_yuv444p", .fmt = AV_PIX_FMT_YUV444P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_yuv440p", .fmt = AV_PIX_FMT_YUV440P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_gbrp", .fmt = AV_PIX_FMT_GBRP, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_gbrap", .fmt = AV_PIX_FMT_GBRAP, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_rgb48le", .fmt = AV_PIX_FMT_RGB48LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "color", .name = "col_gbrp10le", .fmt = AV_PIX_FMT_GBRP10LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "haldclutsrc", .name = "hald_l2_rgb24", .fmt = AV_PIX_FMT_RGB24, .w = 8, .h = 8, .tb_num = 1, .tb_den = 25, .level = 2 },
    { .kind = "haldclutsrc", .name = "hald_l2_rgba", .fmt = AV_PIX_FMT_RGBA, .w = 8, .h = 8, .tb_num = 1, .tb_den = 25, .level = 2 },
    { .kind = "haldclutsrc", .name = "hald_l2_gbrp", .fmt = AV_PIX_FMT_GBRP, .w = 8, .h = 8, .tb_num = 1, .tb_den = 25, .level = 2 },
    { .kind = "haldclutsrc", .name = "hald_l2_gbrap", .fmt = AV_PIX_FMT_GBRAP, .w = 8, .h = 8, .tb_num = 1, .tb_den = 25, .level = 2 },
    { .kind = "haldclutsrc", .name = "hald_l2_gbrp10le", .fmt = AV_PIX_FMT_GBRP10LE, .w = 8, .h = 8, .tb_num = 1, .tb_den = 25, .level = 2 },
    { .kind = "haldclutsrc", .name = "hald_l2_rgb48le", .fmt = AV_PIX_FMT_RGB48LE, .w = 8, .h = 8, .tb_num = 1, .tb_den = 25, .level = 2 },
    { .kind = "haldclutsrc", .name = "hald_l3_rgb24", .fmt = AV_PIX_FMT_RGB24, .w = 27, .h = 27, .tb_num = 1, .tb_den = 25, .level = 3 },
    { .kind = "haldclutsrc", .name = "hald_l3_gbrp", .fmt = AV_PIX_FMT_GBRP, .w = 27, .h = 27, .tb_num = 1, .tb_den = 25, .level = 3 },
    { .kind = "nullsrc", .name = "null_yuv420p", .fmt = AV_PIX_FMT_YUV420P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_rgba", .fmt = AV_PIX_FMT_RGBA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_bgra", .fmt = AV_PIX_FMT_BGRA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_argb", .fmt = AV_PIX_FMT_ARGB, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_abgr", .fmt = AV_PIX_FMT_ABGR, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_bgr24", .fmt = AV_PIX_FMT_BGR24, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_rgb24", .fmt = AV_PIX_FMT_RGB24, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_rgb48le", .fmt = AV_PIX_FMT_RGB48LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_bgr48le", .fmt = AV_PIX_FMT_BGR48LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_rgba64le", .fmt = AV_PIX_FMT_RGBA64LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_bgra64le", .fmt = AV_PIX_FMT_BGRA64LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrp", .fmt = AV_PIX_FMT_GBRP, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrp9le", .fmt = AV_PIX_FMT_GBRP9LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrp10le", .fmt = AV_PIX_FMT_GBRP10LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrp12le", .fmt = AV_PIX_FMT_GBRP12LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrp14le", .fmt = AV_PIX_FMT_GBRP14LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrp16le", .fmt = AV_PIX_FMT_GBRP16LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrap", .fmt = AV_PIX_FMT_GBRAP, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrap10le", .fmt = AV_PIX_FMT_GBRAP10LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrap12le", .fmt = AV_PIX_FMT_GBRAP12LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrap14le", .fmt = AV_PIX_FMT_GBRAP14LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_gbrap16le", .fmt = AV_PIX_FMT_GBRAP16LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "rgbtestsrc", .name = "rgb_rgba_comp", .fmt = AV_PIX_FMT_RGBA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25, .complement = 1 },
    { .kind = "rgbtestsrc", .name = "rgb_rgb24_comp", .fmt = AV_PIX_FMT_RGB24, .w = 64, .h = 48, .tb_num = 1, .tb_den = 25, .complement = 1 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p", .fmt = AV_PIX_FMT_YUV444P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuvj444p", .fmt = AV_PIX_FMT_YUVJ444P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p9le", .fmt = AV_PIX_FMT_YUV444P9LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p10le", .fmt = AV_PIX_FMT_YUV444P10LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p12le", .fmt = AV_PIX_FMT_YUV444P12LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p14le", .fmt = AV_PIX_FMT_YUV444P14LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p16le", .fmt = AV_PIX_FMT_YUV444P16LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_vyu444", .fmt = AV_PIX_FMT_VYU444, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuva444p", .fmt = AV_PIX_FMT_YUVA444P, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuva444p9le", .fmt = AV_PIX_FMT_YUVA444P9LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuva444p10le", .fmt = AV_PIX_FMT_YUVA444P10LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuva444p12le", .fmt = AV_PIX_FMT_YUVA444P12LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuva444p16le", .fmt = AV_PIX_FMT_YUVA444P16LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p10msble", .fmt = AV_PIX_FMT_YUV444P10MSBLE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_yuv444p12msble", .fmt = AV_PIX_FMT_YUV444P12MSBLE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_ayuv", .fmt = AV_PIX_FMT_AYUV, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_uyva", .fmt = AV_PIX_FMT_UYVA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_ayuv64le", .fmt = AV_PIX_FMT_AYUV64LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_vuya", .fmt = AV_PIX_FMT_VUYA, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_vuyx", .fmt = AV_PIX_FMT_VUYX, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_xv48le", .fmt = AV_PIX_FMT_XV48LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_xv30le", .fmt = AV_PIX_FMT_XV30LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_v30xle", .fmt = AV_PIX_FMT_V30XLE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_xv36le", .fmt = AV_PIX_FMT_XV36LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_nv24", .fmt = AV_PIX_FMT_NV24, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_nv42", .fmt = AV_PIX_FMT_NV42, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_p410le", .fmt = AV_PIX_FMT_P410LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_p412le", .fmt = AV_PIX_FMT_P412LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "yuvtestsrc", .name = "yuv_p416le", .fmt = AV_PIX_FMT_P416LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25 },
    { .kind = "pal75bars", .name = "pal75_yuv420p", .fmt = AV_PIX_FMT_YUV420P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "pal75bars", .name = "pal75_yuv422p", .fmt = AV_PIX_FMT_YUV422P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "pal75bars", .name = "pal75_yuv444p", .fmt = AV_PIX_FMT_YUV444P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "pal100bars", .name = "pal100_yuv420p", .fmt = AV_PIX_FMT_YUV420P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "pal100bars", .name = "pal100_yuv444p", .fmt = AV_PIX_FMT_YUV444P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptebars", .name = "smpte_yuv420p", .fmt = AV_PIX_FMT_YUV420P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptebars", .name = "smpte_yuv422p", .fmt = AV_PIX_FMT_YUV422P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptebars", .name = "smpte_yuv444p", .fmt = AV_PIX_FMT_YUV444P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptebars", .name = "smpte_yuv440p", .fmt = AV_PIX_FMT_YUV440P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptebars", .name = "smpte_yuv410p", .fmt = AV_PIX_FMT_YUV410P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptebars", .name = "smpte_yuv411p", .fmt = AV_PIX_FMT_YUV411P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptehdbars", .name = "smptehd_yuv420p", .fmt = AV_PIX_FMT_YUV420P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptehdbars", .name = "smptehd_yuv422p", .fmt = AV_PIX_FMT_YUV422P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptehdbars", .name = "smptehd_yuv444p", .fmt = AV_PIX_FMT_YUV444P, .w = 72, .h = 56, .tb_num = 1, .tb_den = 25 },
    { .kind = "smptehdbars", .name = "smptehd_yuv420p_128x96", .fmt = AV_PIX_FMT_YUV420P, .w = 128, .h = 96, .tb_num = 1, .tb_den = 25 },
    { .kind = "allyuv", .name = "allyuv_4096", .fmt = AV_PIX_FMT_YUV444P, .w = 4096, .h = 4096, .tb_num = 1, .tb_den = 25, .hash_only = 1 },
    { .kind = "allrgb", .name = "allrgb_4096", .fmt = AV_PIX_FMT_RGB24, .w = 4096, .h = 4096, .tb_num = 1, .tb_den = 25, .hash_only = 1 },
    { .kind = "colorspectrum", .name = "cs_32x24_t0", .fmt = AV_PIX_FMT_GBRPF32LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25, .type_ = 0 },
    { .kind = "colorspectrum", .name = "cs_32x24_t1", .fmt = AV_PIX_FMT_GBRPF32LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25, .type_ = 1 },
    { .kind = "colorspectrum", .name = "cs_32x24_t2", .fmt = AV_PIX_FMT_GBRPF32LE, .w = 32, .h = 24, .tb_num = 1, .tb_den = 25, .type_ = 2 },
    { .kind = "colorspectrum", .name = "cs_64x48_t0", .fmt = AV_PIX_FMT_GBRPF32LE, .w = 64, .h = 48, .tb_num = 1, .tb_den = 25, .type_ = 0 },
    { .kind = "colorspectrum", .name = "cs_64x48_t1", .fmt = AV_PIX_FMT_GBRPF32LE, .w = 64, .h = 48, .tb_num = 1, .tb_den = 25, .type_ = 1 },
    { .kind = "colorspectrum", .name = "cs_64x48_t2", .fmt = AV_PIX_FMT_GBRPF32LE, .w = 64, .h = 48, .tb_num = 1, .tb_den = 25, .type_ = 2 },
    { .kind = "colorchart", .name = "chart_ref_16", .fmt = AV_PIX_FMT_GBRP, .w = 0, .h = 0, .tb_num = 1, .tb_den = 25, .pw = 16, .ph = 16 },
    { .kind = "colorchart", .name = "chart_skin_16", .fmt = AV_PIX_FMT_GBRP, .w = 0, .h = 0, .tb_num = 1, .tb_den = 25, .type_ = 1, .pw = 16, .ph = 16 },
    { .kind = "colorchart", .name = "chart_ref_32", .fmt = AV_PIX_FMT_GBRP, .w = 0, .h = 0, .tb_num = 1, .tb_den = 25, .pw = 32, .ph = 32 },
    { .kind = "colorchart", .name = "chart_skin_8", .fmt = AV_PIX_FMT_GBRP, .w = 0, .h = 0, .tb_num = 1, .tb_den = 25, .type_ = 1, .pw = 8, .ph = 8 },
    { .kind = "zoneplate", .name = "zp_32x32_p10", .fmt = AV_PIX_FMT_YUV444P, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 10 },
    { .kind = "zoneplate", .name = "zp_32x32_p10_d9", .fmt = AV_PIX_FMT_YUV444P9LE, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 10 },
    { .kind = "zoneplate", .name = "zp_32x32_p10_d10", .fmt = AV_PIX_FMT_YUV444P10LE, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 10 },
    { .kind = "zoneplate", .name = "zp_32x32_p10_d12", .fmt = AV_PIX_FMT_YUV444P12LE, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 10 },
    { .kind = "zoneplate", .name = "zp_32x32_p10_d14", .fmt = AV_PIX_FMT_YUV444P14LE, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 10 },
    { .kind = "zoneplate", .name = "zp_32x32_p10_d16", .fmt = AV_PIX_FMT_YUV444P16LE, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 10 },
    { .kind = "zoneplate", .name = "zp_32x32_p4_params", .fmt = AV_PIX_FMT_YUV444P, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 4, .xo = 3, .yo = -2, .to = 1, .k0 = 100, .kx = 50, .ky = -30, .kt = 7, .kxt = 3, .kyt = -4, .kxy = 5, .kx2 = 2, .ky2 = -1, .kt2 = 1, .kU = 10, .kV = -10 },
    { .kind = "zoneplate", .name = "zp_48x32_p16_params", .fmt = AV_PIX_FMT_YUV444P10LE, .w = 48, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 16, .xo = -5, .yo = 7, .to = -3, .k0 = 1000, .kx = -500, .ky = 300, .kt = -70, .kxt = 30, .kyt = -40, .kxy = 50, .kx2 = 20, .ky2 = -10, .kt2 = 10, .kU = 100, .kV = -100 },
    { .kind = "zoneplate", .name = "zp_32x32_p16_params", .fmt = AV_PIX_FMT_YUV444P, .w = 32, .h = 32, .tb_num = 1, .tb_den = 25, .lut_precision = 16, .xo = 1, .yo = 1, .to = 1, .k0 = 1, .kx = 2, .ky = 3, .kt = 4, .kxt = 5, .kyt = 6, .kxy = 7, .kx2 = 8, .ky2 = 9, .kt2 = 10, .kU = 11, .kV = 12 },
};

static void frame_setup(AVFrame *f, int fmt, int w, int h)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(fmt);
    int nb_planes = av_pix_fmt_count_planes(fmt);
    int ls[4];
    int p;

    av_image_fill_linesizes(ls, fmt, w);
    memset(f, 0, sizeof(*f));
    f->format = fmt;
    f->width = w;
    f->height = h;
    for (p = 0; p < nb_planes; p++) {
        f->data[p] = av_mallocz((size_t)ls[p] * h);
        f->linesize[p] = ls[p];
    }
    (void)desc;
}

static void frame_free(AVFrame *f)
{
    int p;
    for (p = 0; p < 4; p++)
        av_freep(&f->data[p]);
}

static void dump_frame(const AVFrame *f, int hash_only)
{
    int nb_planes = av_pix_fmt_count_planes(f->format);
    int p;

    for (p = 0; p < nb_planes; p++) {
        size_t n = (size_t)f->linesize[p] * f->height;
        if (hash_only) {
            uint64_t h = 0xcbf29ce484222325ULL;
            size_t i;
            for (i = 0; i < n; i++) {
                h ^= f->data[p][i];
                h *= 0x100000001b3ULL;
            }
            printf("H %d %d %zu %016" PRIx64 "\n", p, f->linesize[p], n, h);
        } else {
            size_t i;
            printf("P %d %d %zu ", p, f->linesize[p], n);
            for (i = 0; i < n; i++)
                printf("%02x", f->data[p][i]);
            printf("\n");
        }
    }
}

static void run_case(const Case *c)
{
    TestSourceContext test;
    AVFilterContext ctx;
    AVFilterLink outlink;
    AVFilterLink *outputs[1];
    AVFrame frame;

    memset(&test, 0, sizeof(test));
    test.w = c->w;
    test.h = c->h;
    test.nb_frame = c->nb_frame;
    test.pts = c->pts;
    test.time_base.num = c->tb_num;
    test.time_base.den = c->tb_den;
    test.frame_rate.num = c->tb_den;
    test.frame_rate.den = c->tb_num;
    test.nb_decimals = c->nb_decimals;
    test.alpha = c->alpha;
    test.depth = c->depth;
    test.complement = c->complement;
    test.level = c->level;
    test.type = c->type_;
    test.pw = c->pw;
    test.ph = c->ph;
    test.lut_precision = c->lut_precision;
    test.xo = c->xo;
    test.yo = c->yo;
    test.to = c->to;
    test.k0 = c->k0;
    test.kx = c->kx;
    test.ky = c->ky;
    test.kt = c->kt;
    test.kxt = c->kxt;
    test.kyt = c->kyt;
    test.kxy = c->kxy;
    test.kx2 = c->kx2;
    test.ky2 = c->ky2;
    test.kt2 = c->kt2;
    test.kU = c->kU;
    test.kV = c->kV;
    test.color_rgba[0] = 0;
    test.color_rgba[1] = 0;
    test.color_rgba[2] = 0;
    test.color_rgba[3] = 255;

    memset(&ctx, 0, sizeof(ctx));
    memset(&outlink, 0, sizeof(outlink));
    outputs[0] = &outlink;
    ctx.priv = &test;
    ctx.outputs = outputs;
    outlink.src = &ctx;
    outlink.format = c->fmt;
    outlink.colorspace = AVCOL_SPC_UNSPECIFIED;
    outlink.color_range = AVCOL_RANGE_UNSPECIFIED;
    outlink.alpha_mode = AVALPHA_MODE_UNSPECIFIED;

    if (!strcmp(c->kind, "testsrc2")) {
        test2_config_props(&outlink);
    } else if (!strcmp(c->kind, "color")) {
        color_config_props(&outlink);
    } else if (!strcmp(c->kind, "haldclutsrc")) {
        haldclutsrc_config_props(&outlink);
    } else if (!strcmp(c->kind, "rgbtestsrc") ||
               !strcmp(c->kind, "rgbtestsrc_complement")) {
        rgbtest_config_props(&outlink);
    } else if (!strcmp(c->kind, "yuvtestsrc")) {
        yuvtest_config_props(&outlink);
    } else if (!strcmp(c->kind, "allrgb")) {
        allrgb_config_props(&outlink);
    } else if (!strcmp(c->kind, "colorchart")) {
        colorchart_init(&ctx);
        colorchart_config_props(&outlink);
    } else if (!strcmp(c->kind, "zoneplate")) {
        zoneplate_config_props(&outlink);
    }

    frame_setup(&frame, c->fmt, test.w, test.h);

    if (!strcmp(c->kind, "testsrc"))
        test_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "testsrc2"))
        test2_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "color"))
        color_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "haldclutsrc"))
        haldclutsrc_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "nullsrc"))
        nullsrc_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "rgbtestsrc"))
        rgbtest_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "rgbtestsrc_complement"))
        rgbtest_fill_picture_complement(&ctx, &frame);
    else if (!strcmp(c->kind, "yuvtestsrc"))
        yuvtest_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "pal75bars"))
        pal75bars_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "pal100bars"))
        pal100bars_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "smptebars"))
        smptebars_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "smptehdbars"))
        smptehdbars_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "allyuv"))
        allyuv_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "allrgb"))
        allrgb_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "colorspectrum"))
        colorspectrum_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "colorchart"))
        colorchart_fill_picture(&ctx, &frame);
    else if (!strcmp(c->kind, "zoneplate"))
        test.fill_slice_fn(&ctx, &frame, 0, 1);
    else {
        fprintf(stderr, "unknown kind %s\n", c->kind);
        exit(2);
    }

    dump_frame(&frame, c->hash_only);
    frame_free(&frame);
}

int main(void)
{
    size_t i;

    printf("VER 9.1\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const Case *c = &cases[i];
        printf("CASE %s %s %d %d %d %u %" PRId64 " %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
               c->kind, c->name, c->fmt, c->w, c->h, c->nb_frame, c->pts,
               c->tb_num, c->tb_den, c->nb_decimals, c->alpha, c->depth,
               c->complement, c->level, c->type_, c->pw, c->ph,
               c->lut_precision, c->xo, c->yo, c->to, c->k0, c->kx, c->ky,
               c->kt, c->kxt, c->kyt, c->kxy, c->kx2, c->ky2, c->kt2, c->kU,
               c->kV, c->hash_only);
        run_case(c);
        printf("ENDCASE\n");
    }
    printf("END\n");
    return 0;
}
