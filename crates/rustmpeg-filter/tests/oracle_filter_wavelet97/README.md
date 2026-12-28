# wavelet97 oracle harness

Deterministic C-harness oracle for the Rust port
`crates/rustmpeg-filter/src/wavelet97.rs`
(`libavfilter/wavelet97.c` + `wavelet97.h`).

## Provenance

`wavelet97.c` / `wavelet97.h` are **verbatim** copies of the upstream
`master` branch (the only branch that carries the extracted module; the
local `release/9.1` checkout at `08fe207` predates the extraction and
carries the *identical* kernels inline in `libavfilter/vf_owdenoise.c`).

```text
wavelet97.c  sha256 b6bbea92fe493e5b1f6f546414ff6292e5d62a2d13c86ee7eba8a347a37fee2d
wavelet97.h  sha256 98dd1df7f4ead8e6735c29baf2cb02e23c51a12669aa1335759ba3d64acf06ca
```

Upstream commits that introduced the file: `c1fd7be5` (extract from
`vf_owdenoise.c`), `20517294` (per-line `line0..line1` ranges), `ba940deb`
(decimated transform).

The harness compiles the verbatim C against the configured FFmpeg 9.1
source tree `/home/vscode/ffmpeg9` (which provides the byte-identical
`avpriv_mirror()` from `libavutil/internal.h` and `M_SQRT2` from
`libavutil/mathematics.h`):

```sh
gcc -O2 -fwrapv -ffp-contract=off -Wall -Wextra \
    -I/home/vscode/ffmpeg9 -I. \
    -o harness harness.c libavfilter/wavelet97.c -lm
./harness > ../fixtures/wavelet97_oracle.txt
```

`-ffp-contract=off` forbids FMA contraction so the `double` accumulation
matches Rust's non-contracted `mul`+`add` bit-for-bit.

## Validation performed

* `-O0`, `-O2`, `-O3` builds produce **byte-identical** fixtures (no UB,
  no optimization-dependent floating point).
* `-fsanitize=address,undefined -fno-sanitize-recover=all` build runs clean
  and produces the same fixture (no out-of-bounds, no signed overflow).
* The fixture is a pure function of the source: re-running the harness
  reproduces it byte-for-byte.

## What it drives

All six entry points, 476 cases:

| kind | entry point | buffers |
|------|-------------|---------|
| 0 | `ff_wavelet97_decompose_lines` | `in=[src]`, `dst=[dst_l,dst_h]` |
| 1 | `ff_wavelet97_compose_lines` | `in=[src_l,src_h]`, `dst=[dst]` |
| 2 | `ff_wavelet97_decompose_decimated_lines` | `in=[src]`, `dst=[dst]` |
| 3 | `ff_wavelet97_compose_decimated_lines` | `in=[src]`, `dst=[dst]` |
| 4 | `ff_wavelet97_decompose` | `in=[src]`, `dst=[dst0..3,temp0..1]` |
| 5 | `ff_wavelet97_compose` | `in=[src0..3]`, `dst=[temp0,temp1,dst]` |

Coverage: both stride orientations, dilation `step` 1/2/4, widths 1..17
(incl. the `w == 1` degenerate mirror and the `wsub == 0` no-op sub-lattice
that C forms but never dereferences), sub-line ranges `[0,h)`, `[1,h-1)`,
`[0,1)`, `[h-1,h)`, the empty `[3,3)`, both coefficient tables
(`ff_wavelet97_coeff` and an exactly-representable custom table), and six
xorshift32 input patterns (small ints, large ints, full-mantissa uniforms —
which hit the single-precision `float + float` rounding path — `ldexp`-scaled,
alternating `+/-1`, ramp).

Every destination plane is pre-filled with the sentinel `0x4B000000` and
dumped before (`preN`) and after (`outN`) the call, so the Rust replay
verifies the written values bit-for-bit *and* that no other element was
touched. Buffer sizes are the exact touched bound + a 32-float margin.

## Fixture format

See the header comment in `harness.c` and the module docs of
`tests/oracle_filter_wavelet97.rs`. All buffers are raw little-endian `f32`
bytes as hex; doubles (the coefficient tables) are raw `u64` bits.
