# FLAC ID3v2 / raw-frame / probe oracle fixtures

Generated with the reference build `ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100 / libavcodec 63.24.100 / libavutil 61.19.100).

The `*.flac` files are produced (or minimally edited) by the reference tools;
the `*.ffprobe.txt` files are verbatim ffprobe output. `tests/oracle_flac_id3.rs`
embeds both, so the tests run without ffmpeg.

## Base file

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.3" -c:a flac base.flac
```

## Fixture matrix

The block/tag surgery is `generate.rs` (not a cargo test target):

```sh
rustc --edition 2021 -O generate.rs -o generate.exe
./generate.exe <scratch dir with base.flac> .
```

| file | content |
|---|---|
| `raw_frames.flac` | audio frames only (no `fLaC` marker/metadata): the "no marker" path of `flac_read_header`, whose `sr_table` sets `time_base=1/44100` |
| `id3_tags.flac` | ID3v2.3 tag (text frames, TXXX, COMM, TYER/TDAT/TIME) prepended to the complete FLAC; the FLAC keeps its VorbisComment, so upstream discards the ID3 tags |
| `id3_nometa.flac` | ID3v2.4 tag with footer (UTF-16 text, TXXX) prepended to a STREAMINFO-only FLAC; upstream keeps the ID3 tags as format metadata |
| `probe_low.flac` | `base.flac` with STREAMINFO `min_block_size = 0`: `flac_probe()` returns `AVPROBE_SCORE_EXTENSION` (50) |

## Oracle capture (run in this directory, relative file names)

```sh
ffprobe -v error -show_format -show_streams -show_packets id3_tags.flac   > id3_tags.ffprobe.txt
ffprobe -v error -show_format -show_streams -show_packets id3_nometa.flac > id3_nometa.ffprobe.txt
ffprobe -v error -show_format -show_streams -show_packets raw_frames.flac > raw_frames.ffprobe.txt
ffprobe -v error -show_format -show_streams probe_low.flac               > probe_low.ffprobe.txt

# probe score trace (documentation; the score is also in FORMAT.probe_score)
for f in id3_tags id3_nometa raw_frames probe_low; do
    echo "=== $f.flac"
    ffprobe -v trace "$f.flac" 2>&1 | grep 'Probing flac'
done > probe.ffprobe.txt
```

Notable oracle details:

* `FORMAT.probe_score` is the score `av_probe_input_buffer2()` reports; the
  test runs the same file through `av_probe_input_format3()` with the FLAC
  demuxer registered, so the framework's ID3v2 strip loop is exercised too.
  `raw_frames.flac` scores 13 = `AVPROBE_SCORE_EXTENSION / 4 + 1`
  (`raw_flac_probe`), `probe_low.flac` scores 50, the others 100.
* `id3_tags.flac`: `TAG:encoder=Lavf63.16.100` only - the ID3v2 tags are
  discarded by `avformat_open_input()` because the FLAC demuxer produced
  metadata. Packet `pos` values include the 180-byte ID3v2 prefix.
* `id3_nometa.flac`: ffprobe shows `TAG:title=Utf16 Title` and `TAG:KEY=val`
  from the ID3v2 tag (no VorbisComment exists). The local demuxer strips the
  tag but does not parse its payload (`id3v2.c` is not ported in this crate),
  so the test only asserts the stream/packet fields for this file.
* `raw_frames.flac`: no STREAMINFO, so ffprobe prints `duration_ts=N/A`
  while `time_base=1/44100` comes from `sr_table`; packets are the frames.
