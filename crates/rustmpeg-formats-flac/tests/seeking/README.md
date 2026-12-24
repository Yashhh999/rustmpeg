# FLAC `flac_read_timestamp()` / FLAC parser oracle fixtures

Generated with the reference build
`ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100 / libavcodec 63.24.100 / libavutil 61.19.100).

`stereo_44100.flac` is a real 3-second stereo 44.1 kHz FLAC produced by system
ffmpeg 9.1:

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=3" \
       -f lavfi -i "sine=frequency=660:sample_rate=44100:duration=3" \
       -filter_complex "[0:a][1:a]amerge=inputs=2[a]" -map "[a]" \
       -c:a flac stereo_44100.flac
```

It has no SEEKTABLE, so `flac_seek()` fails and
`ff_seek_frame_binary()` drives `flac_read_timestamp()` (via the FLAC parser
in `libavcodec/flac_parser.c`) when ffprobe seeks.

The `*.ffprobe.txt` files are verbatim ffprobe 9.1 output (default writer,
ASCII, CRLF):

```sh
ffprobe -v error -show_entries packet=pos,size,pts,duration \
        -of default=noprint_wrappers=1 stereo_44100.flac > full.ffprobe.txt

ffprobe -v error -read_intervals "0.25%+#5" \
        -show_entries packet=pos,size,pts,duration \
        -of default=noprint_wrappers=1 stereo_44100.flac > seek_0.25.ffprobe.txt

ffprobe -v error -read_intervals "0.75%+#5" \
        -show_entries packet=pos,size,pts,duration \
        -of default=noprint_wrappers=1 stereo_44100.flac > seek_0.75.ffprobe.txt

ffprobe -v error -read_intervals "2.5%+#5" \
        -show_entries packet=pos,size,pts,duration \
        -of default=noprint_wrappers=1 stereo_44100.flac > seek_2.5.ffprobe.txt
```

`ffprobe -read_intervals` invokes
`avformat_seek_file(fmt_ctx, -1, -INT64_MAX, target, INT64_MAX, 0)`; the first
five packets after the seek are compared with our full
`FlacDemuxer::seek_file` path (`FlacSeekFormat` -> `ff_seek_frame_binary` ->
`FlacDemuxer::read_timestamp`), and the full packet list is used to check
`read_timestamp()` at every frame start and inside frames.

`seektable_fastseek_0.5.ffprobe.txt` is the fast-seek (`flac_seek` instead of
`flac_read_timestamp`) oracle for the existing `tests/metadata/seektable.flac`:

```sh
ffprobe -v error -fflags +fastseek -read_intervals "0.5%+#3" \
        -show_entries packet=pos,size,pts,duration \
        -of default=noprint_wrappers=1 ../metadata/seektable.flac \
        > seektable_fastseek_0.5.ffprobe.txt
```

Notable oracle facts:

* 130 packets, first packet `pts=0 pos=8288` (metadata head); frame size 1024
  samples, last frame 204 samples.
* `read_timestamp()` from inside a frame advances `*ppos` to the next frame
  start (`parser->next_frame_offset - size`) and returns that frame's
  `frame_or_sample_num * blocksize`.
* The lone final fixed-blocksize frame has no following child header, so
  C's `get_best_header()` leaves `pc->pts` unset and the function returns
  `AV_NOPTS_VALUE`.
