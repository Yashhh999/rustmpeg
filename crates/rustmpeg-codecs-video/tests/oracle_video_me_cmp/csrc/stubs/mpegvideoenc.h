/* Minimal mpegvideoenc.h / mpegvideo.h stub for the me_cmp C oracle harness.
 *
 * The DSP context headers (fdctdsp.h, pixblockdsp.h, idctdsp.h,
 * mpegvideoencdsp.h) and me_cmp.h are the VERBATIM release/9.1 headers; they
 * only need <stdint.h>/<stddef.h> and a forward-declared AVCodecContext, so
 * they compile against the minimal avcodec.h stub.  Only ScanTable,
 * MpegEncContext and MPVEncContext are stubbed here, with field types copied
 * verbatim from libavcodec/mpegvideo.h and libavcodec/mpegvideoenc.h so the
 * verbatim me_cmp.c and the verbatim dependency excerpts compile against
 * exactly the layouts they use upstream.  Fields not accessed by me_cmp.c or
 * its dependencies are omitted. */
#ifndef AVCODEC_MPEGVIDEOENC_H
#define AVCODEC_MPEGVIDEOENC_H

#include <stddef.h>
#include <stdint.h>

#include "avcodec.h"
#include "me_cmp.h"
#include "fdctdsp.h"
#include "pixblockdsp.h"
#include "idctdsp.h"
#include "mpegvideoencdsp.h"
#include "libavutil/avassert.h"
#include "libavutil/mem_internal.h"

/* mpegvideoenc.h:289 — run/level index into the AC VLC length tables. */
#define UNI_AC_ENC_INDEX(run, level) ((run) * 128 + (level))

/* ---- libavcodec/mpegvideo.h: ScanTable ---- */
typedef struct ScanTable {
    const uint8_t *scantable;
    uint8_t permutated[64];
    uint8_t raster_end[64];
} ScanTable;

typedef struct MpegEncContext MpegEncContext;
typedef struct MpegEncContext MPVContext;

/* ---- libavcodec/mpegvideo.h: MpegEncContext (fields used by me_cmp.c) ---- */
struct MpegEncContext {
    AVCodecContext *avctx;
    int y_dc_scale, c_dc_scale;
    int block_last_index[12];
    int h263_aic;
    ScanTable inter_scantable;
    ScanTable intra_scantable;
    int qscale;
    IDCTDSPContext idsp;
    int mb_intra;
    uint16_t intra_matrix[64];
    uint16_t inter_matrix[64];
    void (*dct_unquantize_intra)(const MPVContext *s, int16_t *block, int n, int qscale);
    void (*dct_unquantize_inter)(const MPVContext *s, int16_t *block, int n, int qscale);
};

/* ---- libavcodec/mpegvideoenc.h: MPVEncContext (fields used by me_cmp.c) ---- */
struct MPVEncContext {
    MpegEncContext c;
    FDCTDSPContext fdsp;
    MpegvideoEncDSPContext mpvencdsp;
    PixblockDSPContext pdsp;

    int intra_quant_bias;
    int inter_quant_bias;
    int max_qcoeff;
    int ac_esc_length;
    const uint8_t *intra_ac_vlc_length;
    const uint8_t *intra_ac_vlc_last_length;
    const uint8_t *inter_ac_vlc_length;
    const uint8_t *inter_ac_vlc_last_length;
    const uint8_t *luma_dc_vlc_length;

    int (*q_intra_matrix)[64];
    int (*q_chroma_intra_matrix)[64];
    int (*q_inter_matrix)[64];

    int (*dct_error_sum)[64];
    int dct_count[2];
    uint16_t (*dct_offset)[64];

    int (*dct_quantize)(struct MPVEncContext *s, int16_t *block, int n, int qscale, int *overflow);

    me_cmp_func sse_cmp[2];
    int (*sum_abs_dctelem)(const int16_t *block);
};

#endif /* AVCODEC_MPEGVIDEOENC_H */
