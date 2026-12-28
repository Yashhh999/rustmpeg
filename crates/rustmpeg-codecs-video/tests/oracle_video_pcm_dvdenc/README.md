# pcm_dvdenc C oracle harness

Oracle for the Rust port of `libavcodec/pcm-dvdenc.c`
(FFmpeg release/9.1), used by
`crates/rustmpeg-codecs-video/tests/oracle_video_pcm_dvdenc.rs`.

## Files

* `pcm-dvdenc.c` — the **verbatim** FFmpeg release/9.1 source, fetched from
  `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/pcm-dvdenc.c`
  (sha256 `165747eaa9d34387c75514b7e38bc2ac2639d230ac3952394e452fb67960b571`,
  191 lines). Do not edit.
* `stubs/` — minimal stand-ins for the FFmpeg headers `pcm-dvdenc.c`
  includes (`libavutil/avassert.h`, `libavutil/channel_layout.h`,
  `avcodec.h`, `bytestream.h`, `codec_internal.h`, `encode.h`). Only the
  fields/macros the codec touches are provided; `bytestream2_*` writers are
  semantic copies of the real static-inline bounds-checked writers.
* `harness.c` — `#include`s the verbatim `pcm-dvdenc.c`, provides
  `ff_get_encode_buffer()` (malloc-backed) and `main()`. It drives
  `pcm_dvd_encode_init()` / `pcm_dvd_encode_frame()` directly (bypassing
  `avcodec_open2` and the generic encode layer) over a fixed case matrix:
  every `(fmt, rate, channels)` combination with
  `nb_samples ∈ {samples_per_block, 2*samples_per_block+1, 1, 0,
  samples_per_block-1, frame_size}`, plus multi-block full frames and
  silence/max/ramp pattern torture cases (78 cases total).
* `dump.txt` — the captured oracle transcript (see below).

## Build & run

```sh
cd crates/rustmpeg-codecs-video/tests/oracle_video_pcm_dvdenc
gcc -O2 -fwrapv -I stubs -I . harness.c -o harness
./harness > dump.txt
```

`-fwrapv` pins the C signed-overflow semantics the Rust port mirrors with
`wrapping_*`. The transcript format is one `|`-separated line per record:

```text
INIT|fmt|rate|channels|header_hex|block_size|samples_per_block|groups_per_block|frame_size|bits_per_coded_sample|block_align|bit_rate
INITFAIL|fmt|rate|channels|-22
CASE|tag|rate|channels|nb_samples|got|fmt|nbytes|input_hex|out_nbytes|out_hex
```

`fmt` is `s16`/`s32`; an empty `out_hex` (with `got=0`) means the C encoder
produced no packet at all (`blocks == 0`). The three `INITFAIL` records are
the combinations rejected by the `bit_rate > 9800000` guard
(s16/96k/8ch, s32/96k/6ch, s32/96k/8ch).

The Rust test embeds every `INIT`/`INITFAIL`/`CASE` record as hex fixtures
and replays them through `rustmpeg_codecs_video::pcm_dvdenc::PcmDvdEncoder`.
It can additionally recompile this harness live (when `gcc` is on `PATH`)
and compare the fresh transcript against both the fixtures and the Rust
encoder (`gcc_oracle_live_replay`).

## Cross-check

The system FFmpeg 5.1.9 `pcm_dvd` encoder (the format is unchanged since the
encoder was introduced) was byte-compared against this oracle for the
full S16 stereo frame (`full_frame` case): identical 2011-byte packet.
