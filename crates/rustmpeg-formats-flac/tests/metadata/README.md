# FLAC demuxer metadata oracle fixtures

Generated with the reference build `ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100 / libavcodec 63.24.100 / libavutil 61.19.100).

The `*.flac` files are real FLAC streams produced (or minimally edited) by the
reference tools; the `*.ffprobe.txt` files are verbatim ffprobe output for
them. `tests/oracle_flac_extra.rs` embeds both, so the tests run without
ffmpeg.

## Base files

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.5" -c:a pcm_s16le tone.wav
ffmpeg -f lavfi -i "color=c=red:s=16x16:d=1" -frames:v 1 cover16.png
ffmpeg -i tone.wav -c:a flac base.flac
ffmpeg -i tone.wav -c:a flac \
    -metadata title="Hello World" -metadata artist=Alice \
    -metadata album_artist=AA -metadata track=7 \
    -metadata comment="Nice=Stuff" \
    -metadata REPLAYGAIN_TRACK_GAIN="-7.23 dB" \
    -metadata REPLAYGAIN_TRACK_PEAK=0.5 tags.flac
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.5" \
    -filter_complex "[0:a][0:a][0:a]amerge=inputs=3[a]" -map "[a]" -c:a flac \
    -metadata WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0xb chmask.flac
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=1" -c:a flac seekbase.flac
ffmpeg -i tone.wav -i cover16.png -map 0:a -map 1:v -c:v copy \
    -disposition:v attached_pic -c:a flac pic.flac
```

## Fixture matrix

| file | generation |
|---|---|
| `tags.flac` | `tags.flac` plus a duplicate `artist=Bob` VorbisComment (merged as `Alice;Bob` by `AV_DICT_APPEND`) |
| `chmask.flac` | unchanged 3-channel FLAC carrying `WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0xb` (2.1) |
| `cuesheet.flac` | `base.flac` with a CUESHEET block (tracks 1/2, ISRCs, one index each) inserted after STREAMINFO |
| `seektable.flac` | `seekbase.flac` with a SEEKTABLE block (one point per real frame from ffprobe packet `pos`/`pts`/`duration`, offsets relative to the first frame, plus a `u64::MAX` placeholder) |
| `pic_comment.flac` | `base.flac` with `METADATA_BLOCK_PICTURE=<base64 PNG>` appended to the VorbisComment (no PICTURE block) |

The block surgery is `generate.rs` (not a cargo test target):

```sh
rustc --edition 2021 -O generate.rs -o generate.exe
./generate.exe <scratch dir with the base files> .
```

Oracle capture (run in this directory, relative file names):

```sh
ffprobe -v error -show_format -show_streams tags.flac       > tags.ffprobe.txt
ffprobe -v error -show_format -show_streams chmask.flac     > chmask.ffprobe.txt
ffprobe -v error -show_chapters -show_format -show_streams cuesheet.flac > cuesheet.ffprobe.txt
ffprobe -v error -show_packets -show_format seektable.flac  > seektable.ffprobe.txt
ffprobe -v error -show_streams -show_format pic_comment.flac > pic_comment.ffprobe.txt
```

Notable oracle details:

* `tags.ffprobe.txt`: the VorbisComment dictionary exactly as `flacdec.c`
  leaves it after the native->generic conversion (`album_artist`, `track`,
  `comment`) and duplicate merge (`artist=Alice;Bob`); the `[SIDE_DATA]`
  record is the ReplayGain side data `ff_replaygain_export()` attaches.
* `chmask.ffprobe.txt`: `channels=3`, `channel_layout=2.1`; the mask tag is
  consumed and therefore absent from the tags.
* `cuesheet.ffprobe.txt`: chapters `id=1/2`, `time_base=1/44100`,
  `start=0/11025`, `TAG:title` = track ISRC. ffprobe's `end` values come from
  `compute_chapters_end()` in `avformat_find_stream_info`, not from the
  demuxer (flacdec leaves `end = AV_NOPTS_VALUE`).
* `seektable.ffprobe.txt`: packet `pts`/`pos`/`duration` are the source of the
  seek points; the test compares our index entries (positions shifted by the
  metadata head size, as `reset_index_position()` does) and `read_seek`
  results with them.
* `pic_comment.ffprobe.txt`: stream 1 is the attached PNG created by
  `ff_vorbis_comment(..., parse_picture=1)`.
