# h263dec oracle harness

Deterministic C-harness oracle for the Rust port
`crates/rustmpeg-formats-raw/src/h263dec.rs`
(`libavformat/h263dec.c`, FFmpeg release/9.1, commit `08fe207`).

## Provenance

* `h263dec.c` — **verbatim** copy of
  `/home/vscode/ffmpeg9/libavformat/h263dec.c` (the local `release/9.1`
  checkout at `08fe207`), md5 `d60206a679b2f1e21d84da80e52af3d5`,
  sha256 `56065a8c8c79aaa8e80f950fe9b0cf9db6a1af6d9895f46f6dfb2fde5bc98df0`.

  The task brief's `libavraw/` is a misnomer: FFmpeg has no `libavraw`
  directory in release/9.1; the raw H.263 demuxer lives in
  `libavformat/` (the same file the sibling `h261dec.rs` port targets).

* `harness.c` — `#include`s the verbatim `h263dec.c` (so the `static`
  `h263_probe` is visible) and links the **unmodified** FFmpeg 9.1
  static libraries.  For every fixture it drives the real
  `ff_h263_demuxer` entry points:

  | section | entry point |
  |---|---|
  | `META` | `ff_h263_demuxer` struct fields (`name`, `long_name`, `extensions`, `flags`, `raw_codec_id`, `priv_data_size`) |
  | `PROBE` | `h263_probe` (static, via the verbatim include) |
  | `HEADER` | `ff_raw_video_read_header` (libavformat/rawdec.c) |
  | `STREAM` | the `AVStream` it creates |
  | `READ` | `ff_raw_read_partial_packet` (libavformat/rawdec.c) loop |

  The private context is initialised with the AVOption defaults that
  `avformat_open_input` would install (`framerate = 25/1`,
  `raw_packet_size = 1024`); the `AVIOContext` reads from an in-memory
  buffer whose callback returns `AVERROR_EOF` at end of input (as
  `libavformat/file.c:file_read` does).

## Build

```sh
gcc -O2 -fwrapv -ffp-contract=off -DHAVE_AV_CONFIG_H -Wall -Wextra \
    -Wno-unused-parameter -Wno-missing-field-initializers \
    -Wno-sign-compare -Wno-deprecated-declarations -Wno-unused-function \
    -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavformat \
    -I/home/vscode/ffmpeg9/libavcodec -I/home/vscode/ffmpeg9/libavutil \
    -o harness harness.c \
    /home/vscode/ffmpeg9/libavformat/libavformat.a \
    /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
    /home/vscode/ffmpeg9/libswresample/libswresample.a \
    /home/vscode/ffmpeg9/libswscale/libswscale.a \
    /home/vscode/ffmpeg9/libavutil/libavutil.a \
    -lm -latomic -lbz2 -lz -lcurl -llzma -pthread \
    -Wl,--allow-multiple-definition
./harness . > golden.txt
```

`-DHAVE_AV_CONFIG_H` is required so `libavutil/common.h` pulls in
`libavutil/internal.h` (which defines `NULL_IF_CONFIG_SMALL`, used by
`FF_DEF_RAWVIDEO_DEMUXER`).  `-Wl,--allow-multiple-definition` is
harmless here (the harness only adds `main`).

## Fixtures

`gen_fixtures.py` (run with `python3 gen_fixtures.py`) writes
`fixtures/*.bin` and the `cases.txt` manifest.  The fixtures are crafted
H.263v1 bitstreams (PSC + TR + PTYPE picture headers, GSC + GN + GFID +
GQUANT GOB headers, byte-aligned GSCs) plus PRNG garbage.  They cover:

* all three probe bands — 0 (29 cases), 25 (36), 50 (7);
* every PSC branch: repeated TR, I-picture with PB-frame, marker/id/src_fmt
  0, formats 6 (custom) and 7 (extended PTYPE);
* the `res_change` latching rules (formats 6/7 never count, `last_src_fmt`
  0 never counts, early `continue` keeps the old latch);
* GOB number ordering (ascending / descending / repeated / GN=0, whose
  22-bit window is indistinguishable from a PSC);
* the `(uint64_t)-1` shift-register seed (PSCs at offsets 0, 3, 5, 6);
* degenerate sizes (0, 1, 5, 6 bytes), all-zero / all-0xFF / alternating
  buffers, and PRNG garbage up to 4096 bytes.

## Validation performed

* The harness is deterministic: two runs produce byte-identical
  `golden.txt` (verified with `cmp`).
* The Rust oracle test
  (`crates/rustmpeg-formats-raw/tests/oracle_raw_h263dec.rs`) replays the
  same 72 fixtures through `rustmpeg_formats_raw::h263dec` and compares
  the transcript byte-for-byte.
