# mov_extra10 fixtures

`PROGRESS.json` was queried first (`entries | where c_file -match 'mov|isom'`):

```
DONE | libavformat/mov.c | rustmpeg-formats-mp4/src/demux.rs | oracle=KAT_PASS
DONE | libavformat/movenc.c | rustmpeg-formats-mp4/src/mux.rs (MovMuxer) | oracle=PASS
DONE | libavformat/isom.c | rustmpeg-formats-mp4/src/isom.rs | oracle=PASS
DONE | libavformat/isom_tags.c | rustmpeg-formats-mp4/src/isom_tags.rs | oracle=PASS
DONE | libavformat/mov_chan.c | rustmpeg-formats-mp4/src/mov_chan.rs | oracle=PASS
DONE | libavformat/mov_esds.c | rustmpeg-formats-mp4/src/mov_esds.rs | oracle=PASS
DONE | libavformat/movenccenc.c | rustmpeg-formats-mp4/src/movenccenc.rs | oracle=PASS
DONE | libavformat/movenchint.rs -> movenchint.rs | oracle=PASS
DONE | libavformat/dovi_isom.c | rustmpeg-formats-mp4/src/dovi_isom.rs | oracle=PASS
DONE | libavformat/isom.h | rustmpeg-formats-mp4/src/demux.rs | oracle=KAT_PASS
```

There is no `PENDING` `mov*`/`isom*` entry. This wave audited the
`libavformat/mov.c` release/9.1 demuxer against
`crates/rustmpeg-formats-mp4/src/demux.rs` and implemented the next missing
pieces that the local demuxer model can express:

1. **`video_codec_id` option / `stsd` edge cases** in `mov_read_stsd()`,
   `mov_skip_multiple_stsd()` and `mov_parse_stsd_audio()`:
   * `MovDemuxOptions::video_codec_id` (`AVFormatContext.video_codec_id`).
     When non-zero, `mov_skip_multiple_stsd()` compares
     `ff_codec_get_id(ff_codec_movvideo_tags, format)` against it instead of
     the default `codec_tag != 'jpeg'` clause.
   * Reject a duplicated `stsd` box in one track with
     `AVERROR_INVALIDDATA` (`Duplicate stsd found in this track.`).
   * Store `MOVStreamContext.stsd_version` and use
     `stsd_version == 0 && version > 0` for the QuickTime sound description
     v1/v2 extension condition.

2. **HEVC open-GOP key points + seek** in `mov_read_sgpd()`,
   `mov_read_sbgp()`, `build_open_gop_key_points()`,
   `get_sgpd_sync_index()`, `is_open_key_sample()`,
   `can_seek_to_key_sample()`, `mov_seek_stream()`, `mov_current_sample_set()`,
   `mov_get_skip_samples()` and `mov_read_seek()`:
   * `sgpd` with `grouping_type == 'sync'` (v1 `default_length` and
     per-entry length when `default_length == 0`, v2 default group index).
   * `sbgp` with `grouping_type == 'sync'` in addition to the existing
     `'rap '` table (v1 `grouping_type_parameter` skipped, zero entries leave
     the old table intact, EOF is `AVERROR_EOF`).
   * `build_open_gop_key_points()` unrolls CTTS offsets into
     `sample_offsets`, collects `open_key_samples` for the `sgpd` entry whose
     NAL unit type is 21 (`HEVC_NAL_CRA_NUT`), and computes
     `min_sample_duration` from `stts`.
   * `MovDemuxer::read_seek_stream()`, `read_seek_file()` and the trait
     `InputFormat::read_seek()` use the rebuilt index (including edit-list
     adjusted timestamps) and the open-GOP check. `mov_get_skip_samples()`
     restores audio skip samples on seek. `MovDemuxOptions` now also exposes
     `seek_streams_individually` (upstream default: true).

The `mux.rs` side was audited but not changed in this wave: the muxer already
writes `sgpd`/`sgbp` for roll recovery and `stps`/`sdtp`, and the demuxer
feature set above has no muxer counterpart in `movenc.c` (`movenc.c` never
writes `sgpd`/`sbgp` `sync` groups).

## Fixture generation (system FFmpeg 9.1)

`make_fixtures.py` runs system FFmpeg 9.1 and builds the fixtures in this
directory:

```
python make_fixtures.py
```

It executes:

```
ffmpeg -y -v error -f lavfi -i "testsrc=size=64x64:rate=25:duration=1.2" ^
       -c:v libx265 -pix_fmt yuv420p ^
       -x265-params "keyint=5:min-keyint=5:open-gop=1:bframes=2:scenecut=0" ^
       -tag:v hvc1 -fflags +bitexact hevc_base.mp4
```

`hevc_base.mp4` is a 30-frame HEVC clip (time base 1/12800, frame duration
512) with an edit list (`media_time = 1024`) and B-frames. Sample 0 is an IDR
(NAL type 20); samples 3, 8, 13, 18, 23 are CRA (NAL type 21) and are the
`stss` keyframes.

The script then appends boxes to `stbl`:

* `hevc_open_gop.mp4` — `sgpd` v1 `sync` (`default_length = 1`,
  entry `21 = HEVC_NAL_CRA_NUT`) and `sbgp` `sync` marking samples
  3, 8, 13, 18, 23 with group description index 1 (all other samples 0).
* `hevc_sync_idr.mp4` — same boxes but `sgpd` entry `19 = IDR_W_RADL`, so
  `get_sgpd_sync_index(sc, 21) == 0` and no open-GOP key samples are built.
* `multi_tag.mp4` — `../mov_extra9/base_v.mp4` (real FFmpeg 9.1 H.264
  output) with its single `stsd` entry duplicated and the second entry's
  fourcc changed from `avc1` to `hev1`.
* `dup_stsd.m4a` — `../mov_extra9/base_aac.m4a` (real FFmpeg 9.1 AAC
  output) with a second copy of its `stsd` box inserted in `stbl`.

## Expectations

`make_expected.py` runs system FFmpeg 9.1:

```
python make_expected.py
```

For `multi_tag.mp4`, for each of `default`, `-vcodec h264`, `-vcodec hevc`:

```
ffmpeg -hide_banner -v info [-vcodec <codec>] -i multi_tag.mp4 -map 0 -c copy ^
       -frames:v 1 -f framemd5 -
```

The input stream line supplies `codec`, `tag`, `width` and `height`; the
`#extradata 0, <size>, <md5>` line supplies the primary extradata size/hash.
The results are written to `multi_tag.expected`.

For `hevc_base.mp4`, `hevc_sync_idr.mp4` and `hevc_open_gop.mp4`, for each
`-ss` value `0.08`, `0.12`, `0.2`, `0.28`, `0.32`:

```
ffmpeg -hide_banner -v trace -ss <ss> -i <fixture> -map 0 -c copy -copyinkf ^
       -t 0.01 -f null -
ffmpeg -hide_banner -v error -ss <ss> -i <fixture> -map 0 -c copy -copyinkf ^
       -frames:v 1 -f framemd5 -
```

The first command's `stream 0, found sample N` trace line gives the chosen
sample; the second gives the first packet's size and MD5. They are written to
`hevc_seek.expected` as
`<fixture>,<ts_us>,<found_sample>,<size>,<md5>`, where `ts_us` is `-ss` in
microseconds (`avformat_seek_file(ic, -1, INT64_MIN, ts_us, ts_us, 0)`).

For `dup_stsd.m4a`:

```
ffmpeg -hide_banner -v error -i dup_stsd.m4a -f null -
```

The signed exit code (-1094995529 = `AVERROR_INVALIDDATA`) and the message
`Duplicate stsd found in this track.` are written to `dup_stsd.expected`.

## Behaviour demonstrations

* `mov_video_codec_id_multi_stsd_matches_ffmpeg`: with the default
  options, `multi_tag.mp4` selects `avc1`/`h264`, `64x64`, 45-byte `avcC`
  extradata. With `video_codec_id = AV_CODEC_ID_HEVC`, the second `hev1`
  entry is parsed and the stream becomes `hevc`/`hev1`, still `64x64` with
  the primary entry-0 extradata (all values compared against
  `multi_tag.expected`). `video_codec_id = AV_CODEC_ID_H264` keeps `avc1`;
  `AV_CODEC_ID_MPEG4` matches neither entry and still skips the second one.
* `mov_video_codec_id_preserves_packets`: all packet payloads, positions,
  timestamps and the primary extradata are unchanged by the option.
* `mov_duplicate_stsd_matches_ffmpeg_error`: `read_header` returns
  `AVERROR_INVALIDDATA` (-1094995529), the value in `dup_stsd.expected`.
* `mov_hevc_open_gop_seek_file_matches_ffmpeg`: every line of
  `hevc_seek.expected` is checked. For example at `-ss 0.12` (1536 ticks in
  the 1/12800 stream time base) the base/IDR files select CRA sample 3 while
  the open-GOP file rejects that CRA (its PTS is 2560 > requested 512 after
  the edit-list offset) and falls back to sample 0. At `-ss 0.32` base/IDR
  select sample 8 while open-GOP falls back to sample 3.
* `mov_hevc_open_gop_seek_stream_and_flags`: explicit `read_seek_stream()` at
  1536/4096 ticks, the trait `read_seek()` (and its `-1` rejection for byte
  seek), `seek_streams_individually = false`, and `read_seek_file()`
  validation (`-1`, `AVERROR(EINVAL) = -22`).
* `mov_seek_legacy_cursor_matches_index`: seeking a track without an edit
  list (`multi_tag.mp4`) repositions the legacy sample cursor to the same
  sample as the index (including non-keyframe fallback to sample 0/5).

## Limits and traps

* `mov_read_seek` is implemented for non-fragmented files (this demuxer does
  not parse `moof`/`traf` fragments); `mov_seek_fragment()` is a no-op.
* `AVFMT_NO_BYTE_SEEK` is honoured: `read_seek(..., by_bytes = true)`
  returns `-1`. The local trait convention passes `ts` in the first stream's
  time base; `read_seek_file()` accepts the upstream `AV_TIME_BASE` units for
  `stream_index == -1`.
* `video_codec_id` only implements the `mov_skip_multiple_stsd()` branch.
  The `audio_codec_id`/`subtitle_codec_id`/`data_codec_id` fields and the
  MPEG-4/H.261/H.263 `width = height = 0` reset in `mov_read_trak()` (line
  5710 of mov.c) are not added here because existing muxer oracle fixtures
  rely on `mov.c`'s stsd dimensions surviving demux.
* `sgpd` only consumes `grouping_type == 'sync'`; other grouping types
  (e.g. `roll`) are ignored, exactly as `mov_read_sgpd()` does.
* `build_open_gop_key_points()` only runs for HEVC with a non-empty `sbgp`
  `sync` table. Its `sample_offsets` are unrolled from `ctts` only, so a file
  with no `ctts` has `sample_offsets_count == 0` and
  `can_seek_to_key_sample()` always returns 1 (same as upstream). It stores a
  group's starting `sample_id` once per sample in the group (not `sample_id +
  j`), matching upstream's loop literally.
* `min_corrected_pts` is zero-initialised like `av_mallocz`; `mov_fix_index()`
  resets it to `-1` and recomputes it for edited tracks. `seek_track_stream()`
  subtracts `min_corrected_pts + dts_shift`, matching `mov_seek_stream()`.
* The `seek_streams_individually == false` branch reproduces
  `mov_read_seek()`'s reset-and-advance walk with the local
  `mov_find_next_sample()` ordering.
* A duplicated `stsd` is rejected before parsing its entries, returning the
  same `AVERROR_INVALIDDATA` that system FFmpeg reports.
