# scpr3 C oracle harness

Oracle for the Rust port of `libavcodec/scpr3.c` (FFmpeg release/9.1),
used by `crates/rustmpeg-codecs-video/tests/oracle_video_scpr3.rs`.

## Files

* `scpr3.c` — the **verbatim** FFmpeg release/9.1 source, fetched from
  `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/scpr3.c`
  (sha256 `0d978122a7c875d907a27a7456b4eafdcbf51b90eccf53be1d1dffb12626bb0c`,
  1213 lines). Do not edit.
* `scpr.h` — verbatim `libavcodec/scpr.h`
  (sha256 `c205427b7bc3f00e467b0fe88cdddf8a4089dcce63185180f0cbfaa2c093b1e8`);
  provides `RangeCoder`, `SCPRContext`, `decode_run_i`, `decode_run_p`.
* `scpr3.h` — verbatim `libavcodec/scpr3.h`
  (sha256 `7938332bcc950a6d180675486aca59a8f20c74fae308ac3e8082e6e5bbe03b2f`);
  the `PixelModel3` / `RunModel3` / ... model structs.
* `libavutil/qsort.h` — verbatim `libavutil/qsort.h`
  (sha256 `dd90277c1afd4aaaadabecc3524e417829fcab5324a2149a338f5eb5eda0754c`);
  `AV_QSORT` is ported literally in Rust (`av_qsort_u8`).
* `libavutil/macros.h`, `avcodec.h`, `bytestream.h` — minimal stubs.
  `bytestream2_*` are semantic copies of the real static-inline
  bounds-checked readers; `av_frame_copy` copies `width*4` bytes per row
  (what `av_image_copy_plane` does for a 4-byte packed plane).
* `harness.c` — `#include`s the verbatim `scpr3.c` and drives every
  function directly (bypassing `avcodec_open2` / `decode_frame`) over a
  deterministic case matrix.
* `search.c`, `disearch.c` — offline LCG searches that found the
  DP-successful / DI-successful packets embedded in `dp_ok_pkts.h` /
  `di_ok_pkts.h`.
* `dp_ok_pkts.h`, `di_ok_pkts.h` — the successful packets (fixtures).
* `dump.txt` — the captured oracle transcript (see below).

## Build & run

```sh
cd crates/rustmpeg-codecs-video/tests/oracle_video_scpr3
gcc -O2 -fwrapv -I . harness.c -o harness
./harness > dump.txt
```

`-fwrapv` pins the C signed-overflow semantics the Rust port mirrors
with `wrapping_*`. The transcript is one `|`-separated line per record:

```text
SCENARIO|name       scenario marker
RESETPM             persistent models zeroed (reset_pm)
SETPM|state         persistent PixelModel3 := state (full hex)
RENEW|kind|nsym|cntsum|blob   blob = freqs(2*nsym u16) cnts(nsym u16)
                              dectab(32 u8), concatenated hex
UNIT|code|bufid|pos|full|ret|value|rc_code|rc_code1|state
VALUE|kind|max|code|bufid|pos|full|ret|value|rc_code|rc_code1|state
STATIC1|val|ret|state            (also STATIC2 / STATIC3)
ADAPT45|max|rccode|c|ret|value|a|b|c2|state
ADAPT6|code|ret|value|a|b|state
UPDM56|value|ret|state  UPDM67|ret|state  UPDM45|value|ret|state
UPDM26|value|a4|ret|state  UPDM12|val|ret|state  UPDM14|val|ret|state
UPDM15|val|ret|state  UPDM23|val|ret|state  UPDM37|value|ret|state
RESCALE_DEC|ret|state  INCR|a|state  ADDDEC|sym|f1|f2|ret|state
GROW|state  CALCSUM|state  CALCSUM5|state  RESCALE|totfr|state
RUNI|ptype|run|x|y|clr|ls|w|h|bpc|lx|ly|cx|cx1|pat|ret|x2|y2|lx2|ly2|cx2|cx12|dst
RUNP|ptype|run|x|y|clr|ls|pls|w|h|bpc|sx1|sx2|bx|by|cx|cx1|pat|ret|bx2|by2|cx2|cx12|dst
DI|w|h|bpc|ls|pat|pktlen|pkt|fulldump|ret|rc_code|rc_code1|mhash|cur
DP|w|h|bpc|ls|pls|pat|pktlen|pkt|fulldump|renew|ret|rc_code|rc_code1|mhash|cur
```

`RESETPM`/`SETPM` make the harness's `reset_pm()` calls and manual
`pm.` setup blocks visible to the replay (the persistent model state is
part of the transcript).

`renew` (DP only) is 1 when the harness called `reinit_tables3()` before
the decode (the dp-ok packets were found under exactly those
conditions); 0 means the models continue from the previous record.

`state` is the full model state as hex when `full=1`, otherwise the
FNV-1a-64 hash of that same field-by-field byte stream (16 hex digits).
`cur` is the full frame plane hex when `fulldump=1`, otherwise its
FNV-1a-64 hash. All numeric fields are emitted as their numeric value
(endian-independent); u8 arrays are emitted byte-wise.

## Coverage

* `RENEW` — all 7 model kinds (run/count/range/fill/op/sxy/mv).
* `UNIT` — `decode_unit3` driven through the full type ladder
  0→1→2→3→7 (ramp scenario) and 0→1→4→5→6→7 (repeat5), plus a long
  type-7 run that exercises `decode_value3`'s rescale.
* `VALUE` — `decode_value3` on every run-like model kind (run/mv/fill/
  op/sxy/count/range), including the search fix-up loop and rescale.
* `STATIC1/2/3`, `ADAPT45/6`, `UPDM*`, `RESCALE_DEC`, `INCR`, `ADDDEC`,
  `GROW`, `CALCSUM/5`, `RESCALE` — every model function called directly.
* `RUNI`/`RUNP` — `decode_run_i` / `decode_run_p` for all ptypes 0..=5,
  bpc 24/16, `linesize > width` (backstep), and the error paths.
* `DI`/`DP` — `decompress_i3` / `decompress_p3` end-to-end: random
  packets (error paths), 36 DI-successful and 13 DP-successful packets
  (full decodes), and DI→DP model-continuation sequences.

## The DP-successful packets

`decompress_p3` rejects almost every random packet: the fill/count loop
spins until `count == 0` whenever `max >= nbcount` (min caps at nbcount),
so a packet only succeeds when `max < nbcount` *and* the block decoding
succeeds. `search.c` replays LCG packets through the verbatim
`decompress_p3` at 512x512/256x256/1024x1024 (bpc 24/32/16) and keeps
the first 13 that return 0. They are embedded in `dp_ok_pkts.h` and
replayed by the harness with `reinit_tables3()` + 0xA5 planes (exactly
the search conditions).

## Cross-check

The system FFmpeg 5.1.9 `scpr` decoder is not bit-exact-relevant here
(the v3 model machinery changed after 5.1); the gcc harness above is the
bit-exactness oracle. The optional `ffmpeg_oracle_live_decode` test
re-runs a real FFmpeg 9.1 binary when one is found on `PATH`.
