# rv30dsp C oracle harness

Reproducible oracle for the Rust port of `libavcodec/rv30dsp.c`
(FFmpeg release/9.1) in `crates/rustmpeg-codecs-video/src/rv30dsp.rs`.
The Rust oracle test `tests/oracle_video_rv30dsp.rs` embeds the
transcript produced here (`transcript.txt`, 324 digest cases) and the raw
byte fixtures (`raw.txt`, 10 cases) and replays them.

## Files

- `rv30dsp.c` — the **verbatim** release/9.1 `libavcodec/rv30dsp.c`
  (fetched from `raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1`).
- `rv30dsp_oracle.c` — the stub-based harness: `#include`s the verbatim
  `rv30dsp.c` and provides only the surrounding FFmpeg infrastructure
  (stub headers in `stub/`, the real `ff_crop_tab` layout, no-op IDCT
  stubs for `ff_rv34dsp_init`, and the verbatim `h264chroma_template.c`
  / `pel_template.c` `BIT_DEPTH == 8` kernels for
  `ff_h264chroma_init` / `ff_h264qpel_init`).
- `rv30dsp_real.c` — the cross-validation harness: the same verbatim
  `rv30dsp.c` compiled against the **real** 9.1 headers and linked
  against the **real** static `libavcodec.a` / `libavutil.a` built with
  `--disable-asm` (so the C reference paths are exactly what the shipped
  ffmpeg 9.1 binary uses). `ff_crop_tab`, `ff_rv34dsp_init`,
  `ff_h264chroma_init` and `ff_h264qpel_init` come from the real
  libraries.
- `stub/` — minimal stub headers (`libavutil/attributes.h`,
  `mathops.h`, `qpeldsp.h`, `h264chroma.h`, `h264qpel.h`, `rv34dsp.h`)
  with the exact upstream typedefs/structs.
- `transcript.txt` — 324 digest lines (`<kind> <seq> <params...>
  fnv=<FNV-1a 64 of the whole 4096-byte dst>`).
- `raw.txt` — 10 raw lines with the full 1024-byte `src` + `dst` hex.

## Build & run

```sh
# Stub-based harness (self-contained, no FFmpeg tree needed):
gcc -O2 -fwrapv -I stub -o rv30dsp_oracle.exe rv30dsp_oracle.c
./rv30dsp_oracle.exe        > transcript.txt
./rv30dsp_oracle.exe raw    > raw.txt

# Cross-validation against the real FFmpeg 9.1 static build:
FFMPEG9=/path/to/ffmpeg9          # 9.1 source tree (has config.h)
FFMPEG9_INST=/path/to/ffmpeg9-inst # --disable-asm install prefix
gcc -O2 -fwrapv -I "$FFMPEG9" -I "$FFMPEG9/libavcodec" \
    -I "$FFMPEG9/libavutil" -o rv30dsp_real.exe rv30dsp_real.c \
    "$FFMPEG9_INST/lib/libavcodec.a" "$FFMPEG9_INST/lib/libavutil.a" \
    -lm -lpthread
./rv30dsp_real.exe        > transcript_real.txt
./rv30dsp_real.exe raw    > raw_real.txt
diff transcript.txt transcript_real.txt   # byte-identical
diff raw.txt raw_real.txt                 # byte-identical
```

## Case battery

- 96 `lp` — the 24 lowpass kernels (put/avg x {8,16} x
  {h,v,hv,hhv,hvv,hhvv}) x 2 strides; the 1-D ones with the coefficient
  sets (12,6)/(6,12)/(20,20)/(32,32).
- 64 `mc` — the 32 `RV30_MC` kernels (put/avg x {8,16} x 8 modes) x 2
  strides.
- 128 `ch` — the chroma tabs through `ff_rv30dsp_init` (put/avg x
  {8,4-wide} x h in {8,16} x 8 (x,y) pairs covering the `D == 0` 1-D
  shortcut x 2 strides).
- 36 `ctx` — every pixel-table slot `ff_rv30dsp_init` assigns (put/avg x
  {16,8} x modes {0,1,2,4,5,6,8,9,10}).
- 10 `raw` — full-buffer byte fixtures.

The LCG is `s = s*1664525 + 1013904223` (u32 wrap), one stream fills
`src` then `dst`, high byte per step. The hash is FNV-1a 64
(`0xcbf29ce484222325` offset basis, `0x100000001b3` prime) over the whole
`dst` buffer (sentinel fill included), so stray writes are caught.

## Traps hit while building the oracle

- `const ff_crop_tab` runtime-init through a const-cast is UB; gcc -O2
  folds the reads to zero (all-zero crop table -> zero output). The table
  must be statically initialized like mathtables.c. Caught by the
  real-lib cross-validation (the two harnesses disagreed).
- The FNV-1a 64 offset basis is `14695981039346656037`
  (`0xcbf29ce484222325`); a copy of the rv40dsp oracle's
  `1_469_598_103_934_665_603` is missing the final digit.
