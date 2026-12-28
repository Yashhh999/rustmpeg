# lswsutils C oracle harness

Reproduces `fixtures/oracle_filter_lswsutils.hex`, the transcript the
`oracle_filter_lswsutils` Rust test replays against
`rustmpeg_filter::lswsutils`.

* `lswsutils.c`, `lswsutils.h` — **verbatim** FFmpeg `release/9.1`
  `libavfilter/lswsutils.c` / `lswsutils.h` (the unit under test).
* `harness.c` — drives `ff_scale_image()` over the deterministic case
  matrix and prints the transcript (see its header comment for the wire
  format).
* `gen_cases.py` — generates `cases.inc` (included by `harness.c`) from
  the rustmpeg-swscale crate's byte-exact-verified fixture manifest
  (`crates/rustmpeg-swscale/tests/convert/manifest.txt`).

## Regenerate

Requires the static FFmpeg 9.1 build (the wave-1 release/9.1 build at
`/home/vscode/ffmpeg9-inst`, `--disable-asm` so the pure-C scaler runs)
and gcc:

```sh
python3 gen_cases.py
gcc -O2 -fwrapv -Wall -Wextra -I. \
    -I/home/vscode/ffmpeg9-inst/include \
    -o harness harness.c lswsutils.c \
    /home/vscode/ffmpeg9-inst/lib/libswscale.a \
    /home/vscode/ffmpeg9-inst/lib/libavutil.a \
    -lm -lz -latomic -pthread
./harness > ../fixtures/oracle_filter_lswsutils.hex
```

The transcript is deterministic: the harness resets its LCG per case and
the source image is regenerated in Rust from the case parameters (the
`SRCHASH` record proves the regeneration is byte-identical).

## Notes

* `AV_PIX_FMT_NONE` is deliberately absent from the error cases: 9.1's
  `sws_getContext` *aborts* (`av_assert0(desc)` inside
  `sws_setColorspaceDetails` -> `isYUV`) for a NULL pixel-format
  descriptor instead of returning NULL, so there is no graceful C result
  to record.  The Rust port returns `AVERROR(EINVAL)`; that deviation is
  covered by the Rust-side `none_format_returns_einval` test.
* Scaled paletted sources and scaled float-gray sources are absent: the
  rustmpeg-swscale crate only implements the unscaled palette wrappers
  and has no float-gray general-graph input reader.  See `gen_cases.py`.
