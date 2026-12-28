# WMV2 encoder gcc oracles (FFmpeg release/9.1)

Two C harnesses, compiled with `gcc -O2 -fwrapv` against a release/9.1
tree and its static libs.  They are the *strongest* possible oracle: the
verbatim upstream C, not a reimplementation.

## Build configuration (important)

The Rust `mpegvideo_enc::Pb` bit writer is a literal port of
`libavcodec/put_bits.h` with `BUF_BITS == 64` (the x86-64 `BitBuf`), and
the Rust codec uses the pure-C DSP / `ff_msmpeg4_pred_dc` reference path
(no x86 inline asm).  A stock `./configure --disable-asm` build forces
`arch=c` and therefore `ARCH_X86_64=0` → `BUF_BITS=32`, which changes the
out-of-range `put_bits` behaviour (the DC escape writes 8 bits of a level
that can exceed 255) and thus the bitstream.  Conversely, a stock
asm-enabled x86-64 build uses the `ff_msmpeg4_pred_dc` inline-asm FASTDIV
path, which floors negative quotients where the C reference truncates
toward zero — also a different bitstream.

The fixtures are therefore generated with a **`--disable-asm` build whose
`libavcodec/put_bits.h` is patched to force the 64-bit `BitBuf`** (the
`#if ARCH_X86_64` guard replaced by `#if 1`).  That matches the Rust model
exactly: C DSP, C `ff_msmpeg4_pred_dc`, `BUF_BITS=64`.

Reproduce:

```sh
git clone --depth 1 --branch release/9.1 https://github.com/FFmpeg/FFmpeg.git ffmpeg9-c64
cd ffmpeg9-c64
./configure --disable-asm --disable-doc --enable-static --disable-shared --disable-debug
# patch libavcodec/put_bits.h: #if ARCH_X86_64  ->  #if 1
make -j4 libavcodec/libavcodec.a libavutil/libavutil.a libswresample/libswresample.a
```

## `oracle.c` — verbatim `wmv2enc.c` functions

`#include`s `libavcodec/wmv2enc.c` so its `static` functions
(`encode_ext_header`, `wmv2_encode_picture_header`, `wmv2_encode_mb`,
`wmv2_get_cbp_table_index`) are visible, and links `libavcodec.a` for the
`ff_msmpeg4_*` / `ff_h263_pred_motion` helpers.  The generic-core symbols
`ff_mpv_encode_init` / `ff_mpv_encode_end` / `ff_mpv_encode_picture` /
`ff_mpv_enc_class` are stubbed (the harness drives the static functions
with hand-built contexts, exactly like the C encoder does per-MB).

```sh
gcc -O2 -fwrapv -std=c17 -DHAVE_AV_CONFIG_H \
    -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
    -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
    -I$FFMPEG -I$FFMPEG/libavcodec -I$FFMPEG/compat/stdbit \
    oracle.c $FFMPEG/libavcodec/libavcodec.a $FFMPEG/libavutil/libavutil.a \
    -lm -lpthread -o oracle
./oracle
```

Output lines are `name=<value>`, `name=<nbits>:<bits>` (MSB-first) or
`name=<hex>`.  Split into `../cbp.hex`, `../ext.hex`, `../ph.hex`,
`../mb.hex` by the `cbp_` / `ext_` / `ph_` / `mb_` prefixes.

## `enc_oracle.c` — full-frame public-API encoder

Drives the release/9.1 `wmv2` encoder through the public avcodec API and
dumps extradata + every packet of a deterministic frame sequence.

```sh
gcc -O2 -fwrapv -std=c17 -I$FFMPEG -I$FFMPEG/libavcodec \
    enc_oracle.c $FFMPEG/libavcodec/libavcodec.a \
    $FFMPEG/libswresample/libswresample.a $FFMPEG/libavutil/libavutil.a \
    -lm -lpthread -lz -llzma -lbz2 -o enc_oracle
./enc_oracle <width> <height> <qscale> <gop> <nframes> [bit_rate]
```

Output: `extra=<hex>` then `pkt=<n>:<hex>` lines.  Saved as
`../enc_<config>.hex`.

## Notes

* The full-packet replay is currently blocked by a pre-existing
  `mpegvideo_enc` core limitation (per-plane `AVFrame.buf[i]` unwraps vs
  the single `buf[0]` allocation); see the test module docs.  The
  `enc_*.hex` packets are kept for a future full-packet comparison.
* `mb.hex` exercises the out-of-range `put_bits(8, level)` DC/esc3 escape
  path (levels up to 32767), which is exactly why the `BUF_BITS` match
  matters.
