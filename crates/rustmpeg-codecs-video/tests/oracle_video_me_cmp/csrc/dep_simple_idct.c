/* Simple-IDCT dependency TU: verbatim libavcodec/simple_idct_template.c
 * (release/9.1) instantiated at BIT_DEPTH 8 / IN_IDCT_DEPTH 16, exactly as
 * libavcodec/simple_idct.c does for ff_simple_idct_int16_8bit. */
#define IN_IDCT_DEPTH 16
#define BIT_DEPTH 8
#include "simple_idct_template.c"
#undef BIT_DEPTH
#undef IN_IDCT_DEPTH
