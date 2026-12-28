/* Quantization dependency fragments for the me_cmp harness main TU.
 * All verbatim release/9.1 excerpts from libavcodec/mpegvideo_enc.c and
 * libavcodec/mpegvideo_unquantize.c.  The functions are static upstream and
 * are only referenced through the MPVEncContext function pointers (or
 * directly by the harness main), so they stay in this TU.  None of them
 * defines macros that collide with me_cmp.c. */
#include "excerpt_denoise_dct.c"   /* denoise_dct */
#include "excerpt_block_permute.c" /* ff_block_permute */
#include "excerpt_dct_quantize.c"  /* dct_quantize_c */
#include "excerpt_unquantize.c"    /* dct_unquantize_mpeg1_{intra,inter}_c */
