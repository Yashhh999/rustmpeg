# sheervideo_harness — gcc-compiled C oracle for `libavcodec/sheervideo.c`

Oracle for the BitJazz SheerVideo decoder port in
`crates/rustmpeg-codecs-video/src/sheervideo.rs` (FFmpeg release/9.1).

## Provenance

The oracle is the **real FFmpeg 9.1 decoder** compiled into the static
build at `/home/vscode/ffmpeg9-inst`:

```
ffmpeg version 08fe207 Copyright (c) 2000-2026 the FFmpeg developers
built with gcc 12 (Debian 12.2.0-14+deb12u1)
configuration: --disable-asm --disable-doc --enable-static --disable-shared
               --prefix=/home/vscode/ffmpeg9-inst --disable-debug
libavcodec 63.24.101 / libavutil 61.19.100
```

`--disable-asm` guarantees the scalar C path (SheerVideo has no SIMD
anyway). The harness links `libavcodec.a`/`libavutil.a` and drives the
decoder through the public `avcodec_open2` / `avcodec_send_packet` /
`avcodec_receive_frame` API with `thread_count = 1`.

The verbatim release/9.1 sources are committed under `src/libavcodec/`
for reference and for rebuilding against a local FFmpeg 9.1 tree:

| file | sha256 |
| --- | --- |
| `src/libavcodec/sheervideo.c` | `4d6e9934843279be7af0c05908c2c91a132a155a52e668bf863847e0cc4e2d88` |
| `src/libavcodec/sheervideodata.h` | `5251e75dd718247bd8d174d046e88172566abb21393293027a03986178b0db2e` |

Both match `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/…`
byte for byte. (In release/9.1 the file lives in `libavcodec/`, not
`libavvideo/`.)

## Rebuild

```sh
cd crates/rustmpeg-codecs-video/tests/sheervideo_harness
gcc -O2 -fwrapv -I "$FFMPEG9/include" -o harness harness.c \
    -L "$FFMPEG9/lib" -lavcodec -lavutil -lswresample -lm -lz \
    -latomic -pthread -llzma
./harness > transcript.txt
```

with `FFMPEG9=/home/vscode/ffmpeg9-inst`. The run is fully
deterministic (xorshift32 packet generator, no threads, no wall clock);
two consecutive runs are byte-identical.

`harness.c` compiles `src/libavcodec/sheervideodata.h` in to build
**canonical codewords** for the packet generator. The canonical
assignment mirrors `ff_vlc_init_from_lengths` exactly (the same
algorithm `build_vlc` uses), so every generated VLC row is a valid
bitstream for the real decoder tables. All Sheer tables are complete
(Kraft sum 1, 256/1024 symbols, max code length 16), so no invalid
codeword is ever produced and the decoder never takes an error path
inside `get_vlc2`.

## Determinism notes

* The C decoder allocates frames with `ff_frame_get_video_buffer`, which
  uses `av_buffer_alloc` (**uninitialized**). The harness installs a
  zeroing `get_buffer2`, so the untouched bytes — the 4th byte of
  `RGB0`/`ARGB` pixels and all linesize padding — are deterministically
  0. The Rust port zero-fills its plane buffers to match.
* `FRAME` hex is `av_image_copy_to_buffer(..., align = 1)`: the visible
  region of every plane, tightly packed, native-endian (LE) 16-bit
  samples for the 10-bit formats. The odd-width 4:2:2 luma scratch
  column the C `x += 2` loops write past `width` is padding and is not
  part of the dump.
* `SEND`/`NORECV` are the raw `avcodec_send_packet` /
  `avcodec_receive_frame` return codes. FFmpeg eagerly decodes inside
  `avcodec_send_packet`, so a decode error is reported by `SEND` and the
  following `RECEIVE` reports `EAGAIN` (-11) — the packet is consumed.
  A completely empty packet is not in the battery: the generic
  `avcodec_send_packet` rejects size-0 packets with EINVAL before
  sheervideo is reached.

## Case battery (154 streams)

* Every one of the 29 format fourccs (all 25 `decode_*` variants, the
  `AYBR`/`YBR` capital-Y `alt` fallthroughs included) x
  `{16x8 mixed rows, 17x9 mixed rows (odd width/height), 8x1 raw-only,
  8x1 VLC-only, 32x16 mixed rows}` — 145 single-packet cases.
* `stream_ybyr_x3`: three `YbYr` packets on one context (VLC cache
  reuse).
* `stream_switch`: `YbYr` → ` RGB` → `YbYr` (VLC rebuild on format
  change).
* `stream_alt`: `AYBR` → `AyBR` → ` YBR` → ` yBR` (alt-flag family).
* 6 error cases: 19/20-byte packets, bad tag, unsupported format,
  too-small packet for the dimensions, zero width.

## Transcript format

```
CASE <name>
OPEN <width> <height>
PKT <packet-hex>
SEND <ret>
FRAME <pixfmt> <w> <h> <visible-region-hex>   (or NORECV <ret>)
...                                         (multi-packet streams)
FLUSH
SENDFLUSH <ret>
RECV <ret>
END
```
