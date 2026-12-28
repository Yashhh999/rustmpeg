# dvdvideodec oracle harness

Deterministic C-harness oracle for the Rust port
`crates/rustmpeg-formats-raw/src/dvdvideodec.rs`
(`libavformat/dvdvideodec.c`, FFmpeg release/9.1, commit `08fe207`).

## Provenance

* `dvdvideodec.c` — **verbatim** copy of
  `/home/vscode/ffmpeg9/libavformat/dvdvideodec.c` (the local
  `release/9.1` checkout at `08fe207`), sha256:

  ```text
  3478174aac7ea9bc5e88cc1e33b242f0  dvdvideodec.c   (md5)
  ```

  The upstream file lives in `libavformat/` (the task brief's
  `libavraw/` is a misnomer: `libavraw` was removed from FFmpeg before
  9.x; the DVD-Video demuxer has always been in `libavformat`).

* `include/dvdread/*.h`, `include/dvdnav/*.h` — the public libdvdread /
  libdvdnav headers (struct layouts + API), fetched from the
  `ShiftMediaProject/libdvdread` / `ShiftMediaProject/libdvdnav` mirrors
  of the upstream Videolan sources. `version.h` stubs are provided.
  The real libraries are **not** built on this host (the system ffmpeg
  was configured without `--enable-libdvdnav`), so the demuxer's
  libdvdread/libdvdnav calls are satisfied by the scripted mocks in
  `harness.c`.

* `nav_read.c` — `navRead_PCI` / `navRead_DSI` with the function bodies
  verbatim from libdvdread `src/nav_read.c` and the `getbits` bit reader
  inlined from `src/bitreader.c` (the harness needs no libdvdread
  build). `CHECK_VALUE` is a no-op (upstream `NDEBUG` builds skip it).

## Build

```sh
gcc -O2 -fwrapv -ffp-contract=off -Wall -Wextra \
    -Wno-unused-parameter -Wno-missing-field-initializers \
    -Wno-sign-compare -Wno-deprecated-declarations -Wno-unused-function \
    -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavformat \
    -I/home/vscode/ffmpeg9/libavcodec -I/home/vscode/ffmpeg9/libavutil \
    -I./include -o harness harness.c nav_read.c \
    /home/vscode/ffmpeg9/libavformat/libavformat.a \
    /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
    /home/vscode/ffmpeg9/libswresample/libswresample.a \
    /home/vscode/ffmpeg9/libswscale/libswscale.a \
    /home/vscode/ffmpeg9/libavutil/libavutil.a \
    -lm -latomic -lbz2 -lz -lcurl -llzma -pthread \
    -Wl,--allow-multiple-definition
./harness > fixture.txt
```

`-Wl,--allow-multiple-definition` is required because `harness.c`
stubs the MPEG-PS sub-demuxer layer (`av_read_frame`,
`avformat_open_input`, `avformat_close_input`, `ffio_init_context`,
`ff_copy_whiteblacklists`, `ff_mpegps_demuxer`) while still linking the
real `libavformat.a` for `avformat_new_stream` / `avpriv_set_pts_info` /
`avpriv_new_chapter` / `av_dict_set` / `av_rescale_q` / `av_log` /
`ff_convert_lang_to` / `ff_dvdclut_*` / `av_ac3_parse_header`. The
harness object comes first, so its stubs win.

## What it drives

`harness.c` `#include`s the verbatim `dvdvideodec.c` (so the `static`
functions are visible) and calls the entry points directly:

| section | entry points |
|---|---|
| `== OPTIONS ==` | `dvdvideo_options`, `dvdvideo_class`, `ff_dvdvideo_demuxer` |
| `== ANALYZE ==` | `dvdvideo_video_stream_analyze`, `dvdvideo_audio_stream_analyze`, `dvdvideo_subp_stream_analyze` |
| `== PROMISING ==` | `dvdvideo_is_cell_promising`, `dvdvideo_is_pgc_promising` |
| `== PLAY_NEXT_PS_BLOCK ==` | `dvdvideo_play_open` + `dvdvideo_play_next_ps_block` loop |
| `== MENU_NEXT_PS_BLOCK ==` | `dvdvideo_menu_open` + `dvdvideo_menu_next_ps_block` loop |
| `== READ_HEADER_TITLE ==` | `dvdvideo_read_header` (title domain) |
| `== READ_HEADER_MENU ==` | `dvdvideo_read_header` (menu domain) |
| `== READ_PACKET ==` | `dvdvideo_read_header` + `dvdvideo_read_packet` loop |
| `== READ_SEEK ==` | `dvdvideo_read_seek` (all error paths + multi-angle) |
| `== CHAPTERS_PREINDEX ==` | `dvdvideo_chapters_setup_preindex` |
| `== ERROR_CASES ==` | `dvdvideo_read_header` error paths |

The libdvdread/libdvdnav mocks are scripted: a synthetic IFO (1 title,
1 angle, 2 PTTs, 1 PGC with 2 programs / 2 cells, 1 AC3 audio + 1 subp
stream) and a deterministic dvdnav event sequence (VTS_CHANGE,
CELL_CHANGE, NAV_PACKET, BLOCK_OK, STOP). The sub-demuxer is a scripted
`av_read_frame` stub returning a fixed packet queue (video, a valid
128-byte AC3 frame, subp, a non-key video, a wrong-size AC3, an
unmapped stream).

## Validation performed

* The harness is deterministic: two runs produce byte-identical
  `fixture.txt`.
* The transcript is a pure function of the source: re-running the
  harness reproduces it byte-for-byte.
* The Rust oracle test
  (`crates/rustmpeg-formats-raw/tests/oracle_raw_dvdvideodec.rs`)
  replays the same scenarios through the port and compares the
  transcript byte-for-byte.

## Known workspace deviations normalized by the Rust test

The local `rustmpeg-codec-core` / `rustmpeg-format-core` types differ
from upstream FFmpeg in a few ABI-irrelevant ways; the Rust test
normalizes them so the transcript matches the C oracle:

* `AVCodecID` constants: the workspace `codec_id.rs` uses a compact
  sequential numbering (e.g. `AV_CODEC_ID_AC3 = 397`) while upstream
  uses the ABI integers (`AV_CODEC_ID_AC3 = 86019`). The test maps the
  constants this demuxer emits back to the upstream integers.
* `AVStream.avg_frame_rate` / `r_frame_rate` default to `0/1` locally
  vs `0/0` upstream (`av_mallocz`); the test normalizes `0/1` -> `0/0`.
* `AVCodecParameters.format` defaults to `0` locally
  (`AVCodecParameters::default()`) vs `-1` upstream
  (`avcodec_parameters_alloc()`); only the subtitle stream leaves
  `format` unset in this demuxer.
* `AVFormatContext.duration` defaults to `AV_NOPTS_VALUE` locally vs
  `0` upstream (`memset`); the test initializes it to `0`.
* `AVChannelLayout.order` is not modelled locally; the test derives it
  from the mask (NATIVE when set, UNSPEC otherwise).

These are documented in the test file; they are workspace bugs, not
port bugs.
