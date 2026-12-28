/* IJG IDCT dependency TU: verbatim libavcodec/jrevdct.c (release/9.1)
 * (excerpt_jrevdct.c, the local dct.h/idctdsp.h includes dropped) plus the
 * verbatim ff_put/ff_add_pixels_clamped_c from libavcodec/idctdsp.c
 * (excerpt_clamped.c), which ff_jref_idct_put/add call. */
#include "libavutil/common.h"
#include "libavutil/intreadwrite.h"

#include "excerpt_clamped.c"
#include "excerpt_jrevdct.c"
