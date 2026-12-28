/*
 * Oracle harness for libavfilter/colorspace.c (FFmpeg release/9.1).
 *
 * The verbatim upstream colorspace.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/colorspace.c)
 * is compiled together with this harness against the FFmpeg 9.1 static
 * libavutil installed in /home/vscode/ffmpeg9-inst.
 *
 * Build (from this directory; the binary is kept out of the source tree):
 *   mkdir -p /tmp/opencode/colorspace
 *   gcc -O2 -fwrapv -ffp-contract=off \
 *       -I/home/vscode/ffmpeg9-inst/include -I. \
 *       -o /tmp/opencode/colorspace/harness harness.c colorspace.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lz -latomic -pthread
 *
 * Run and regenerate the fixture (the fixture is the hex of the text):
 *   /tmp/opencode/colorspace/harness > /tmp/opencode/colorspace/oracle.txt
 *   python3 -c 'import sys; sys.stdout.write(open("/tmp/opencode/colorspace/oracle.txt","rb").read().hex()+"\n")' \
 *       > ../fixtures/oracle_filter_colorspace.hex
 *
 * Output format (one case per three lines):
 *   CASE <kind> <name>
 *   IN <hex of the exact bytes the Rust side reconstructs as input>
 *   OUT <hex of the exact bytes the Rust side must produce>
 *
 * Kinds:
 *   inv      in: 9 f64 (3x3 row-major)          out: 9 f64
 *   mul      in: 18 f64 (src1, src2)            out: 9 f64
 *   mulvec   in: 12 f64 (vec[3], mat[3][3])     out: 3 f64
 *   rgb2xyz  in: 8 AVRational (r.x,r.y,g.x,g.y, out: 9 f64
 *            b.x,b.y,wp.x,wp.y)
 *   rgb2yuv  in: 3 AVRational (cr,cg,cb)        out: 9 f64
 *   peak     in: i32 color_trc, u32 nb_sd,      out: 8 bytes (f64)
 *            then nb_sd * (i32 type, u32 len, bytes)
 *   update   in: peak input followed by f64     out: u32 nb_sd, then
 *            nb_sd * (i32 type, u32 len, bytes)
 *
 * All multi-byte integers and f64 are native (little-endian x86-64).
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include <libavutil/frame.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/csp.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>

#include "colorspace.h"

/* ------------------------------------------------------------------ output */

static void print_hex(const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        printf("%02x", p[i]);
}

static void emit(const char *kind, const char *name,
                 const void *in, size_t in_len,
                 const void *out, size_t out_len)
{
    printf("CASE %s %s\nIN ", kind, name);
    print_hex((const uint8_t *)in, in_len);
    printf("\nOUT ");
    print_hex((const uint8_t *)out, out_len);
    printf("\n");
}

/* ------------------------------------------------------------- deterministic RNG */

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t rng_next(void)
{
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static double rng_double(void)
{
    /* uniform in [-2, 2) */
    return (double)(int64_t)(rng_next() >> 11) * (4.0 / 9007199254740992.0) - 2.0;
}

static double bits_to_double(uint64_t bits)
{
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}

/* --------------------------------------------------------------- matrix cases */

static void case_inv(const char *name, const double m[3][3])
{
    double out[3][3];
    uint8_t in[72], outb[72];
    memcpy(in, m, sizeof in);
    ff_matrix_invert_3x3(m, out);
    memcpy(outb, out, sizeof outb);
    emit("inv", name, in, sizeof in, outb, sizeof outb);
}

static void case_mul(const char *name, const double a[3][3], const double b[3][3])
{
    double out[3][3];
    uint8_t in[144], outb[72];
    memcpy(in, a, 72);
    memcpy(in + 72, b, 72);
    ff_matrix_mul_3x3(out, a, b);
    memcpy(outb, out, sizeof outb);
    emit("mul", name, in, sizeof in, outb, sizeof outb);
}

static void case_mulvec(const char *name, const double v[3], const double m[3][3])
{
    double out[3];
    uint8_t in[96], outb[24];
    memcpy(in, v, 24);
    memcpy(in + 24, m, 72);
    ff_matrix_mul_3x3_vec(out, v, m);
    memcpy(outb, out, sizeof outb);
    emit("mulvec", name, in, sizeof in, outb, sizeof outb);
}

/* --------------------------------------------------------------- table cases */

static void case_rgb2xyz(const char *name, const AVRational q[8])
{
    AVPrimaryCoefficients prim;
    AVWhitepointCoefficients wp;
    double out[3][3];
    uint8_t in[64], outb[72];
    memcpy(in, q, sizeof in);
    prim.r.x = q[0];
    prim.r.y = q[1];
    prim.g.x = q[2];
    prim.g.y = q[3];
    prim.b.x = q[4];
    prim.b.y = q[5];
    wp.x = q[6];
    wp.y = q[7];
    ff_fill_rgb2xyz_table(&prim, &wp, out);
    memcpy(outb, out, sizeof outb);
    emit("rgb2xyz", name, in, sizeof in, outb, sizeof outb);
}

static void case_rgb2yuv(const char *name, const AVRational q[3])
{
    AVLumaCoefficients coeffs;
    double out[3][3];
    uint8_t in[24], outb[72];
    memcpy(in, q, sizeof in);
    coeffs.cr = q[0];
    coeffs.cg = q[1];
    coeffs.cb = q[2];
    ff_fill_rgb2yuv_table(&coeffs, out);
    memcpy(outb, out, sizeof outb);
    emit("rgb2yuv", name, in, sizeof in, outb, sizeof outb);
}

/* --------------------------------------------------------------- frame cases */

typedef struct {
    uint8_t buf[65536];
    size_t off;
} Blob;

static void blob_i32(Blob *b, int32_t v)
{
    memcpy(b->buf + b->off, &v, 4);
    b->off += 4;
}

static void blob_u32(Blob *b, uint32_t v)
{
    memcpy(b->buf + b->off, &v, 4);
    b->off += 4;
}

static void blob_f64(Blob *b, double v)
{
    memcpy(b->buf + b->off, &v, 8);
    b->off += 8;
}

static void blob_bytes(Blob *b, const void *p, size_t n)
{
    memcpy(b->buf + b->off, p, n);
    b->off += n;
}

typedef struct {
    int32_t type;
    uint32_t len;
    const uint8_t *data;
} SdSpec;

static void build_peak_input(Blob *b, int32_t trc, const SdSpec *sds, uint32_t nb)
{
    b->off = 0;
    blob_i32(b, trc);
    blob_u32(b, nb);
    for (uint32_t i = 0; i < nb; i++) {
        blob_i32(b, sds[i].type);
        blob_u32(b, sds[i].len);
        blob_bytes(b, sds[i].data, sds[i].len);
    }
}

static AVFrame *make_frame(int32_t trc, const SdSpec *sds, uint32_t nb)
{
    AVFrame *f = av_frame_alloc();
    if (!f) {
        fprintf(stderr, "av_frame_alloc failed\n");
        exit(1);
    }
    f->color_trc = trc;
    for (uint32_t i = 0; i < nb; i++) {
        AVFrameSideData *sd = av_frame_new_side_data(
            f, (enum AVFrameSideDataType)sds[i].type, sds[i].len);
        if (!sd) {
            fprintf(stderr, "av_frame_new_side_data failed\n");
            exit(1);
        }
        memcpy(sd->data, sds[i].data, sds[i].len);
    }
    return f;
}

static void case_peak(const char *name, int32_t trc, const SdSpec *sds, uint32_t nb)
{
    Blob in;
    uint8_t out[8];
    double peak;
    AVFrame *f;

    build_peak_input(&in, trc, sds, nb);
    f = make_frame(trc, sds, nb);
    peak = ff_determine_signal_peak(f);
    memcpy(out, &peak, sizeof out);
    emit("peak", name, in.buf, in.off, out, sizeof out);
    av_frame_free(&f);
}

static void case_update(const char *name, int32_t trc, const SdSpec *sds,
                        uint32_t nb, double peak)
{
    Blob in, out;
    AVFrame *f;

    build_peak_input(&in, trc, sds, nb);
    blob_f64(&in, peak);
    f = make_frame(trc, sds, nb);
    ff_update_hdr_metadata(f, peak);
    out.off = 0;
    blob_u32(&out, (uint32_t)f->nb_side_data);
    for (int i = 0; i < f->nb_side_data; i++) {
        AVFrameSideData *sd = f->side_data[i];
        blob_i32(&out, (int32_t)sd->type);
        blob_u32(&out, (uint32_t)sd->size);
        blob_bytes(&out, sd->data, sd->size);
    }
    emit("update", name, in.buf, in.off, out.buf, out.off);
    av_frame_free(&f);
}

/* --------------------------------------------------------------- payload pool */

static uint8_t payload_pool[512][128];
static int payload_next;

static const uint8_t *make_clm(unsigned MaxCLL, unsigned MaxFALL)
{
    AVContentLightMetadata clm;
    clm.MaxCLL = MaxCLL;
    clm.MaxFALL = MaxFALL;
    memcpy(payload_pool[payload_next], &clm, sizeof clm);
    return payload_pool[payload_next++];
}

static const uint8_t *make_mdm(int has_luminance, AVRational max_luminance)
{
    size_t size = 0;
    AVMasteringDisplayMetadata *mdm = av_mastering_display_metadata_alloc_size(&size);
    if (!mdm) {
        fprintf(stderr, "av_mastering_display_metadata_alloc failed\n");
        exit(1);
    }
    mdm->has_luminance = has_luminance;
    mdm->max_luminance = max_luminance;
    memcpy(payload_pool[payload_next], mdm, size);
    av_free(mdm);
    return payload_pool[payload_next++];
}

/* ------------------------------------------------------------------ generators */

static void matrix_cases(void)
{
    const AVColorPrimariesDesc *d709 = av_csp_primaries_desc_from_id(AVCOL_PRI_BT709);
    double m709[3][3];
    double ident[3][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
    double zero[3][3]  = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } };
    double singular[3][3] = { { 1, 2, 3 }, { 2, 4, 6 }, { 7, 8, 9 } };
    double nearsing[3][3] = { { 1, 2, 3 }, { 2, 4, 6 }, { 7, 8, 9.000000000000001 } };
    double nanm[3][3], infm[3][3], ninfm[3][3], mixed[3][3];
    double negzero[3][3] = { { -0.0, 0.0, -0.0 }, { 0.0, -0.0, 0.0 }, { -0.0, 0.0, -0.0 } };
    double denorm[3][3] = { { 5e-324, 1e-323, -5e-324 },
                            { 1e-323, -1e-323, 5e-324 },
                            { -5e-324, 5e-324, 1e-323 } };
    double huge[3][3] = { { 1e308, 1e308, -1e308 },
                          { 1e308, -1e308, 1e308 },
                          { -1e308, 1e308, 1e308 } };
    double v[3] = { 1.0, 2.0, 3.0 };
    char name[64];

    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            nanm[i][j] = NAN;
            infm[i][j] = INFINITY;
            ninfm[i][j] = -INFINITY;
        }
    mixed[0][0] = NAN;          mixed[0][1] = INFINITY;      mixed[0][2] = -INFINITY;
    mixed[1][0] = 0.0;          mixed[1][1] = -0.0;          mixed[1][2] = 1e308;
    mixed[2][0] = -1e308;       mixed[2][1] = 5e-324;        mixed[2][2] = 1.0;

    ff_fill_rgb2xyz_table(&d709->prim, &d709->wp, m709);

    case_inv("inv_identity", ident);
    case_inv("inv_zero", zero);
    case_inv("inv_singular", singular);
    case_inv("inv_near_singular", nearsing);
    case_inv("inv_709", m709);
    case_inv("inv_negzero", negzero);
    case_inv("inv_denorm", denorm);
    case_inv("inv_huge", huge);
    case_inv("inv_nan", nanm);
    case_inv("inv_inf", infm);
    case_inv("inv_ninf", ninfm);
    case_inv("inv_mixed", mixed);

    for (int i = 0; i < 24; i++) {
        double m[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                m[r][c] = rng_double();
        snprintf(name, sizeof name, "inv_rand_%02d", i);
        case_inv(name, m);
        if (i < 8) {
            snprintf(name, sizeof name, "mul_rand_%02d", i);
            case_mul(name, m, ident);
            snprintf(name, sizeof name, "mul_ident_rand_%02d", i);
            case_mul(name, ident, m);
        }
    }

    case_mul("mul_709_rand", m709, ident);
    case_mul("mul_zero_709", zero, m709);
    case_mul("mul_singular_singular", singular, singular);
    case_mul("mul_nan_ident", nanm, ident);
    case_mul("mul_mixed_huge", mixed, huge);

    case_mulvec("mulvec_709", v, m709);
    case_mulvec("mulvec_ident", v, ident);
    case_mulvec("mulvec_zero", v, zero);
    case_mulvec("mulvec_nan", v, nanm);
    case_mulvec("mulvec_mixed", v, mixed);
}

static void rgb2xyz_cases(void)
{
    static const int ids[] = {
        AVCOL_PRI_BT709, AVCOL_PRI_BT470M, AVCOL_PRI_BT470BG,
        AVCOL_PRI_SMPTE170M, AVCOL_PRI_SMPTE240M, AVCOL_PRI_FILM,
        AVCOL_PRI_BT2020, AVCOL_PRI_SMPTE428, AVCOL_PRI_SMPTE431,
        AVCOL_PRI_SMPTE432, AVCOL_PRI_EBU3213, AVCOL_PRI_V_GAMUT,
        AVCOL_PRI_UNSPECIFIED, AVCOL_PRI_RESERVED,
    };
    char name[64];

    for (size_t i = 0; i < sizeof ids / sizeof ids[0]; i++) {
        const AVColorPrimariesDesc *d = av_csp_primaries_desc_from_id(ids[i]);
        AVRational q[8];
        if (!d) {
            snprintf(name, sizeof name, "rgb2xyz_pri_%d_missing", ids[i]);
            AVRational z = { 0, 1 };
            for (int k = 0; k < 8; k++)
                q[k] = z;
            case_rgb2xyz(name, q);
            continue;
        }
        q[0] = d->prim.r.x; q[1] = d->prim.r.y;
        q[2] = d->prim.g.x; q[3] = d->prim.g.y;
        q[4] = d->prim.b.x; q[5] = d->prim.b.y;
        q[6] = d->wp.x;     q[7] = d->wp.y;
        snprintf(name, sizeof name, "rgb2xyz_pri_%d", ids[i]);
        case_rgb2xyz(name, q);
    }

    /* Synthetic rational sets, including degenerate denominators. */
    {
        AVRational q[8];
        AVRational z = { 0, 1 }, one = { 1, 1 }, third = { 1, 3 };
        AVRational zero_zero = { 0, 0 }, inf_q = { 1, 0 }, neg = { -1, 3 };
        AVRational big = { INT32_MAX, 1 }, tiny = { 1, INT32_MAX };
        AVRational nmin = { INT32_MIN, 1 }, nmin_d = { 1, INT32_MIN };

        for (int k = 0; k < 8; k++) q[k] = z;
        case_rgb2xyz("rgb2xyz_syn_zero", q);

        for (int k = 0; k < 8; k++) q[k] = one;
        case_rgb2xyz("rgb2xyz_syn_one", q);

        for (int k = 0; k < 8; k++) q[k] = zero_zero;
        case_rgb2xyz("rgb2xyz_syn_0_0", q);

        for (int k = 0; k < 8; k++) q[k] = inf_q;
        case_rgb2xyz("rgb2xyz_syn_inf", q);

        q[0] = z;     q[1] = z;     q[2] = one;  q[3] = one;
        q[4] = third; q[5] = third; q[6] = z;    q[7] = z;
        case_rgb2xyz("rgb2xyz_syn_mix1", q);

        q[0] = neg;   q[1] = big;   q[2] = tiny; q[3] = nmin;
        q[4] = nmin_d; q[5] = one;  q[6] = inf_q; q[7] = zero_zero;
        case_rgb2xyz("rgb2xyz_syn_mix2", q);

        q[0] = one;   q[1] = zero_zero; q[2] = one; q[3] = one;
        q[4] = one;   q[5] = one;       q[6] = one; q[7] = one;
        case_rgb2xyz("rgb2xyz_syn_degenerate", q);
    }
}

static void rgb2yuv_cases(void)
{
    static const int ids[] = {
        AVCOL_SPC_RGB, AVCOL_SPC_BT709, AVCOL_SPC_FCC,
        AVCOL_SPC_BT470BG, AVCOL_SPC_SMPTE170M, AVCOL_SPC_SMPTE240M,
        AVCOL_SPC_YCGCO, AVCOL_SPC_BT2020_NCL, AVCOL_SPC_BT2020_CL,
    };
    char name[64];

    for (size_t i = 0; i < sizeof ids / sizeof ids[0]; i++) {
        const AVLumaCoefficients *c = av_csp_luma_coeffs_from_avcsp(ids[i]);
        AVRational q[3];
        if (!c) {
            snprintf(name, sizeof name, "rgb2yuv_csp_%d_missing", ids[i]);
            AVRational z = { 0, 1 };
            for (int k = 0; k < 3; k++)
                q[k] = z;
            case_rgb2yuv(name, q);
            continue;
        }
        q[0] = c->cr; q[1] = c->cg; q[2] = c->cb;
        snprintf(name, sizeof name, "rgb2yuv_csp_%d", ids[i]);
        case_rgb2yuv(name, q);
    }

    {
        AVRational q[3];
        AVRational z = { 0, 1 }, one = { 1, 1 }, quarter = { 1, 4 };
        AVRational half = { 1, 2 }, zero_zero = { 0, 0 }, inf_q = { 1, 0 };
        AVRational ycgco[3] = { { 25000, 100000 }, { 50000, 100000 }, { 25000, 100000 } };
        AVRational ycgco_eq[3] = { quarter, half, quarter };
        AVRational gbr[3] = { one, one, one };
        AVRational cb1[3] = { one, half, one };
        AVRational cr1[3] = { one, one, half };
        AVRational neg[3] = { { -1, 3 }, { -1, 2 }, { -1, 4 } };
        AVRational big[3] = { { INT32_MAX, 1 }, { 1, INT32_MAX }, { 1, 0 } };

        case_rgb2yuv("rgb2yuv_syn_zero", (const AVRational[3]){ z, z, z });
        case_rgb2yuv("rgb2yuv_syn_one", (const AVRational[3]){ one, one, one });
        case_rgb2yuv("rgb2yuv_syn_0_0", (const AVRational[3]){ zero_zero, zero_zero, zero_zero });
        case_rgb2yuv("rgb2yuv_syn_inf", (const AVRational[3]){ inf_q, inf_q, inf_q });
        case_rgb2yuv("rgb2yuv_ycgco", ycgco);
        case_rgb2yuv("rgb2yuv_ycgco_eq", ycgco_eq);
        case_rgb2yuv("rgb2yuv_gbr", gbr);
        case_rgb2yuv("rgb2yuv_cb1", cb1);
        case_rgb2yuv("rgb2yuv_cr1", cr1);
        case_rgb2yuv("rgb2yuv_neg", neg);
        case_rgb2yuv("rgb2yuv_big", big);
        case_rgb2yuv("rgb2yuv_mix", (const AVRational[3]){ quarter, one, half });
    }
}

static void peak_cases(void)
{
    static const uint8_t panscan[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    AVRational q1000 = { 1000, 1 }, q2000 = { 2000, 1 }, q1_3 = { 1, 3 };
    AVRational q0_1 = { 0, 1 }, q0_0 = { 0, 0 }, qneg = { -1000, 1 };
    AVRational qinf = { 1, 0 }, qhalf = { 1, 2 };

    const uint8_t *clm0 = make_clm(0, 0);
    const uint8_t *clm1 = make_clm(1, 0);
    const uint8_t *clm1000 = make_clm(1000, 0);
    const uint8_t *clm4000 = make_clm(4000, 0);
    const uint8_t *clm_max = make_clm(0xFFFFFFFFu, 0xFFFFFFFFu);
    const uint8_t *clm_hi = make_clm(0x80000000u, 0);

    const uint8_t *mdm1000 = make_mdm(1, q1000);
    const uint8_t *mdm2000 = make_mdm(1, q2000);
    const uint8_t *mdm1_3 = make_mdm(1, q1_3);
    const uint8_t *mdm0 = make_mdm(1, q0_1);
    const uint8_t *mdm00 = make_mdm(1, q0_0);
    const uint8_t *mdmneg = make_mdm(1, qneg);
    const uint8_t *mdminf = make_mdm(1, qinf);
    const uint8_t *mdmhalf = make_mdm(1, qhalf);
    const uint8_t *mdmnolum = make_mdm(0, q1000);

    SdSpec sd_clm0 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm0 };
    SdSpec sd_clm1 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm1 };
    SdSpec sd_clm1000 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm1000 };
    SdSpec sd_clm4000 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm4000 };
    SdSpec sd_clm_max = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm_max };
    SdSpec sd_clm_hi = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm_hi };
    SdSpec sd_mdm1000 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm1000 };
    SdSpec sd_mdm2000 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm2000 };
    SdSpec sd_mdm1_3 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm1_3 };
    SdSpec sd_mdm0 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm0 };
    SdSpec sd_mdm00 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm00 };
    SdSpec sd_mdmneg = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdmneg };
    SdSpec sd_mdminf = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdminf };
    SdSpec sd_mdmhalf = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdmhalf };
    SdSpec sd_mdmnolum = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdmnolum };
    SdSpec sd_other = { AV_FRAME_DATA_PANSCAN, 8, panscan };

    SdSpec two_clm[2] = { sd_clm1000, sd_clm4000 };
    SdSpec two_mdm[2] = { sd_mdm1000, sd_mdm2000 };
    SdSpec clm_mdm[2] = { sd_clm0, sd_mdm1000 };
    SdSpec clm_mdm2[2] = { sd_clm1000, sd_mdm1000 };
    SdSpec other_clm[2] = { sd_other, sd_clm1000 };

    /* No side data: reference-white fallback. */
    case_peak("peak_empty_unspec", AVCOL_TRC_UNSPECIFIED, NULL, 0);
    case_peak("peak_empty_2084", AVCOL_TRC_SMPTE2084, NULL, 0);
    case_peak("peak_empty_linear", AVCOL_TRC_LINEAR, NULL, 0);
    case_peak("peak_empty_unknown", 12345, NULL, 0);

    /* Content light level only. */
    case_peak("peak_clm_0", AVCOL_TRC_UNSPECIFIED, &sd_clm0, 1);
    case_peak("peak_clm_0_2084", AVCOL_TRC_SMPTE2084, &sd_clm0, 1);
    case_peak("peak_clm_1", AVCOL_TRC_UNSPECIFIED, &sd_clm1, 1);
    case_peak("peak_clm_1000", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1);
    case_peak("peak_clm_4000", AVCOL_TRC_UNSPECIFIED, &sd_clm4000, 1);
    case_peak("peak_clm_max", AVCOL_TRC_UNSPECIFIED, &sd_clm_max, 1);
    case_peak("peak_clm_hi", AVCOL_TRC_UNSPECIFIED, &sd_clm_hi, 1);

    /* Mastering display metadata only. */
    case_peak("peak_mdm_1000", AVCOL_TRC_UNSPECIFIED, &sd_mdm1000, 1);
    case_peak("peak_mdm_2000", AVCOL_TRC_UNSPECIFIED, &sd_mdm2000, 1);
    case_peak("peak_mdm_1_3", AVCOL_TRC_UNSPECIFIED, &sd_mdm1_3, 1);
    case_peak("peak_mdm_0", AVCOL_TRC_UNSPECIFIED, &sd_mdm0, 1);
    case_peak("peak_mdm_0_0", AVCOL_TRC_UNSPECIFIED, &sd_mdm00, 1);
    case_peak("peak_mdm_neg", AVCOL_TRC_UNSPECIFIED, &sd_mdmneg, 1);
    case_peak("peak_mdm_inf", AVCOL_TRC_UNSPECIFIED, &sd_mdminf, 1);
    case_peak("peak_mdm_half", AVCOL_TRC_UNSPECIFIED, &sd_mdmhalf, 1);
    case_peak("peak_mdm_nolum", AVCOL_TRC_UNSPECIFIED, &sd_mdmnolum, 1);
    case_peak("peak_mdm_nolum_2084", AVCOL_TRC_SMPTE2084, &sd_mdmnolum, 1);

    /* Multiple / mixed side data. */
    case_peak("peak_two_clm", AVCOL_TRC_UNSPECIFIED, two_clm, 2);
    case_peak("peak_two_mdm", AVCOL_TRC_UNSPECIFIED, two_mdm, 2);
    case_peak("peak_clm0_mdm", AVCOL_TRC_UNSPECIFIED, clm_mdm, 2);
    case_peak("peak_clm1000_mdm", AVCOL_TRC_UNSPECIFIED, clm_mdm2, 2);
    case_peak("peak_other", AVCOL_TRC_UNSPECIFIED, &sd_other, 1);
    case_peak("peak_other_clm", AVCOL_TRC_UNSPECIFIED, other_clm, 2);
}

static void update_cases(void)
{
    static const uint8_t panscan[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    AVRational q1000 = { 1000, 1 }, q2000 = { 2000, 1 }, q1_3 = { 1, 3 };
    AVRational q0_1 = { 0, 1 }, q0_0 = { 0, 0 }, qneg = { -1000, 1 };
    AVRational qinf = { 1, 0 }, qhalf = { 1, 2 };

    const uint8_t *clm0 = make_clm(0, 0);
    const uint8_t *clm1 = make_clm(1, 0);
    const uint8_t *clm1000 = make_clm(1000, 0);
    const uint8_t *clm_max = make_clm(0xFFFFFFFFu, 0xFFFFFFFFu);

    const uint8_t *mdm1000 = make_mdm(1, q1000);
    const uint8_t *mdm2000 = make_mdm(1, q2000);
    const uint8_t *mdm1_3 = make_mdm(1, q1_3);
    const uint8_t *mdm0 = make_mdm(1, q0_1);
    const uint8_t *mdm00 = make_mdm(1, q0_0);
    const uint8_t *mdmneg = make_mdm(1, qneg);
    const uint8_t *mdminf = make_mdm(1, qinf);
    const uint8_t *mdmhalf = make_mdm(1, qhalf);
    const uint8_t *mdmnolum = make_mdm(0, q1000);

    SdSpec sd_clm0 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm0 };
    SdSpec sd_clm1 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm1 };
    SdSpec sd_clm1000 = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm1000 };
    SdSpec sd_clm_max = { AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8, clm_max };
    SdSpec sd_mdm1000 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm1000 };
    SdSpec sd_mdm2000 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm2000 };
    SdSpec sd_mdm1_3 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm1_3 };
    SdSpec sd_mdm0 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm0 };
    SdSpec sd_mdm00 = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdm00 };
    SdSpec sd_mdmneg = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdmneg };
    SdSpec sd_mdminf = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdminf };
    SdSpec sd_mdmhalf = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdmhalf };
    SdSpec sd_mdmnolum = { AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), mdmnolum };
    SdSpec sd_other = { AV_FRAME_DATA_PANSCAN, 8, panscan };

    SdSpec two_clm[2] = { sd_clm1000, sd_clm0 };
    SdSpec two_mdm[2] = { sd_mdm1000, sd_mdm2000 };
    SdSpec clm_mdm[2] = { sd_clm0, sd_mdm1000 };
    SdSpec other_clm[2] = { sd_other, sd_clm1000 };

    /* Content light level only, peak sweep. */
    case_update("update_clm_0", AVCOL_TRC_UNSPECIFIED, &sd_clm0, 1, 0.0);
    case_update("update_clm_1", AVCOL_TRC_UNSPECIFIED, &sd_clm1, 1, 1.0);
    case_update("update_clm_10", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 10.0);
    case_update("update_clm_100", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 100.0);
    case_update("update_clm_1000", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 1000.0);
    case_update("update_clm_half", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 0.5);
    case_update("update_clm_third", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 1.0 / 3.0);
    case_update("update_clm_neg", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, -1.0);
    case_update("update_clm_neghalf", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, -0.5);
    case_update("update_clm_tiny", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 1e-9);
    case_update("update_clm_1e10", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 1e10);
    case_update("update_clm_1e30", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, 1e30);
    case_update("update_clm_nan", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, NAN);
    case_update("update_clm_inf", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, INFINITY);
    case_update("update_clm_ninf", AVCOL_TRC_UNSPECIFIED, &sd_clm1000, 1, -INFINITY);
    case_update("update_clm_u32max", AVCOL_TRC_UNSPECIFIED, &sd_clm_max, 1, 42949672.95);
    case_update("update_clm_u32max1", AVCOL_TRC_UNSPECIFIED, &sd_clm_max, 1, 42949672.96);

    /* Mastering display metadata only. */
    case_update("update_mdm_1000", AVCOL_TRC_UNSPECIFIED, &sd_mdm1000, 1, 5.0);
    case_update("update_mdm_1_3", AVCOL_TRC_UNSPECIFIED, &sd_mdm1_3, 1, 5.0);
    case_update("update_mdm_0", AVCOL_TRC_UNSPECIFIED, &sd_mdm0, 1, 5.0);
    case_update("update_mdm_0_0", AVCOL_TRC_UNSPECIFIED, &sd_mdm00, 1, 5.0);
    case_update("update_mdm_neg", AVCOL_TRC_UNSPECIFIED, &sd_mdmneg, 1, 5.0);
    case_update("update_mdm_inf", AVCOL_TRC_UNSPECIFIED, &sd_mdminf, 1, 5.0);
    case_update("update_mdm_half", AVCOL_TRC_UNSPECIFIED, &sd_mdmhalf, 1, 5.0);
    case_update("update_mdm_nolum", AVCOL_TRC_UNSPECIFIED, &sd_mdmnolum, 1, 5.0);
    case_update("update_mdm_negpeak", AVCOL_TRC_UNSPECIFIED, &sd_mdm1000, 1, -5.0);
    case_update("update_mdm_nanpeak", AVCOL_TRC_UNSPECIFIED, &sd_mdm1000, 1, NAN);
    case_update("update_mdm_infpeak", AVCOL_TRC_UNSPECIFIED, &sd_mdm1000, 1, INFINITY);
    case_update("update_mdm_ninfpeak", AVCOL_TRC_UNSPECIFIED, &sd_mdm1000, 1, -INFINITY);

    /* Multiple / mixed side data. */
    case_update("update_two_clm", AVCOL_TRC_UNSPECIFIED, two_clm, 2, 5.0);
    case_update("update_two_mdm", AVCOL_TRC_UNSPECIFIED, two_mdm, 2, 5.0);
    case_update("update_clm_mdm", AVCOL_TRC_UNSPECIFIED, clm_mdm, 2, 5.0);
    case_update("update_other_clm", AVCOL_TRC_UNSPECIFIED, other_clm, 2, 5.0);
    case_update("update_other", AVCOL_TRC_UNSPECIFIED, &sd_other, 1, 5.0);
    case_update("update_empty", AVCOL_TRC_UNSPECIFIED, NULL, 0, 5.0);
}

int main(void)
{
    matrix_cases();
    rgb2xyz_cases();
    rgb2yuv_cases();
    peak_cases();
    update_cases();
    return 0;
}
