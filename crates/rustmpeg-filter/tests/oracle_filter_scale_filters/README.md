# Oracle harness — `libavfilter/scale_filters.c` (FFmpeg release/9.1)

`libavfilter/scale_filters.c` is a 19-line shim whose entire body is
`#include "libswscale/filters.c"`.  This directory therefore contains the
**verbatim** release/9.1 `libswscale/filters.c` (md5
`501f31efdeb068c2ec6bc5d597adb207`), `filters.h` (`def0f1b4d2ef0821e1a0f8d7ba181ff3`)
and `swscale.h` (`d35e4f4ee4c298f201e90fac7ec9f9e2`), byte-identical to
`/home/vscode/ffmpeg9/libswscale/` — the source tree of the live
`/usr/local/bin/ffmpeg` 9.1 build `08fe207` (gcc 12.2.0, glibc 2.36,
`--disable-asm --enable-static --disable-shared`).

`harness.c` `#include`s `filters.c` textually, so every `av_unused static`
kernel (`box`, `triangle`, `cosine`, `hann`, `hamming`, `welch`,
`bessel_i0`, `kaiser`, `blackman`, `bohman`, `gaussian`, `quadratic`,
`sinc`, `jinc`, `sphinx`, `cubic`, `spline`, `spline_coeff`) plus the
public `ff_sws_filter_generate()` are callable.  It links against the
static FFmpeg 9.1 `libavutil.a` for `av_malloc` / `av_free` / `av_log` /
`av_refstruct_*`.

## Build / generate / verify

```sh
cd crates/rustmpeg-filter/tests/oracle_filter_scale_filters
gcc -O2 -fwrapv -I. -I/home/vscode/ffmpeg9 \
    -I/home/vscode/ffmpeg9/libswscale harness.c \
    /home/vscode/ffmpeg9-inst/lib/libavutil.a -lm -lpthread -o harness
./harness > ../../fixtures/scale_filters_oracle.txt
./harness --verify ../../fixtures/scale_filters_oracle.txt   # 0 failures
```

UBSan build (`-fsanitize=undefined -fno-sanitize-recover=all`): clean,
byte-identical transcript.  (AddressSanitizer cannot initialize in this
container — DEADLYSIGNAL during shadow-memory setup — so only UBSan was
run.)

## Fixture

`../../fixtures/scale_filters_oracle.txt` (2.4 MB, 679 GEN + 5761 KERNEL +
272 CCASE cases).  Doubles are raw `u64` bit patterns; i32 arrays are raw
native-endian (x86-64 little-endian) bytes.  The Rust replay
(`tests/oracle_filter_scale_filters.rs`) reconstructs them with
`f64::from_bits` / `i32::from_le_bytes`, so every comparison is bit-exact
by construction.

## Coverage

* **GEN A** — scaler sweep `{-1, 0..10}` × 7 ratios (up/down/identity/
  tiny/large, chroma `virtual_size` 99→50/100).
* **GEN B** — ratio sweep: 8 valid scalers × 9 src sizes × 6 dst sizes
  (1..33), every `filter_size`, edge clamping.
* **GEN C** — `virtual_size` sweep (0/50/99/100/101/200/400), 5 scalers.
* **GEN D** — offset sweep (0, ±0.5, ±1, ±0.25), 4 scalers.
* **GEN E** — parameter sweeps: bicubic (b,c) 10 sets, gaussian sigma 8
  sets, lanczos radius 9 sets, including every invalid boundary
  (`B == 3`, `sigma < 0`, `radius < 1`, `radius > 10`).
* **GEN F** — `dst_size == 0` edge cases (POINT / AREA / virtual == src).
* **GEN G** — large real-world-ish sizes (1920×1080, 1080×1920, 1000×1,
  1×1000, 255/256/257 squares, 640×480, 480×640).
* **GEN H** — `ENOTSUP`: 100000→1 for all six nontrivial scalers.
* **KERNEL** — all 18 kernels on a 0..12 grid plus boundary specials
  (0, 1e-12, 1e-9, 1e-8 ± eps, 0.5/1/2/10 ± eps), 2–8 parameter sets
  each; `j1` additionally on a 0..20 step-0.01 sweep (2001 points) plus
  negative / huge / inf / nan / subnormal-boundary values.
* **CCASE** — `spline_coeff` over 4 coefficient sets × 0..12 grid.

## Notes on valid-input domain

Upstream `av_assert0(wsum > 0)` / `av_assert0(filter_size >= 1)` abort for
degenerate configurations (e.g. `virtual_size < dst_size`, large offsets
that push the whole filter window outside the source, or `dst_size == 0`
with a non-`POINT` scaler and `virtual_size == 0`).  Those are invalid
inputs, not part of the contract; the harness stays inside the valid
domain.  The Rust port panics in the same places (`assert!`).
