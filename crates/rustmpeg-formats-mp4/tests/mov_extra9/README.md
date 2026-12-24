# mov_extra9 fixtures

`PROGRESS.json` has no `PENDING` `mov*`/`isom*` entry (`libavformat/mov.c` and
`libavformat/movenc.c` are `DONE`). This wave implements two remaining
documented gaps from the wave-302 journal limits:

1. **Multiple `stsd` sample descriptions / `pseudo_stream_id`** in the MOV
   demuxer: `mov_read_stsd()`, `ff_mov_read_stsd_entries()`,
   `mov_skip_multiple_stsd()`, the per-description extradata table,
   `mov_read_header()`'s primary-extradata selection from `stsc_data[0].id`,
   `mov_build_index()`'s `pseudo_stream_id` filter, and
   `mov_finalize_packet()`/`mov_change_extradata()` attaching
   `AV_PKT_DATA_NEW_EXTRADATA` when a chunk switches sample description.
2. **`covr` muxing** in `movenc.c`: `codec_cover_image_tags[]`,
   `is_cover_image()`, `mov_find_codec_tag()`'s cover-image branch,
   `mov_write_packet()`'s cover-image branch, `mov_write_covr()`, and the
   cover-image exclusion in `mov_write_ftyp_tag()`.

The HEVC open-GOP key-point table was not chosen because this demuxer exposes
no seek method, so `mov_seek_stream()`/`can_seek_to_key_sample()` (the only
consumers of `open_key_samples`) are not part of the local model yet.

## Commands used to produce the fixtures (system FFmpeg 9.1)

Base files:

```
ffmpeg -y -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.2" -c:a aac -fflags +bitexact base_aac.m4a

ffmpeg -y -f lavfi -i "testsrc=size=64x64:rate=25:duration=0.4" -c:v libx264 -pix_fmt yuv420p -g 5 -bf 0 -use_editlist 0 -fflags +bitexact base_v.mp4
```

`make_multi_stsd.py` builds the multiple-stsd fixtures from those two files
(it keeps `mdat` untouched, duplicates the single `stsd` entry, splits the
single chunk into two 5-sample chunks with a two-entry `stco`, and adds a
second `stsc` entry):

```
python make_multi_stsd.py .
```

Outputs:

* `multi_stsd.m4a` — two identical AAC entries; chunk 1 uses description 1,
  chunk 2 uses description 2.
* `multi_stsd_alt.m4a` — entry 0 is the FFmpeg 5-byte AAC ASC
  (`12 08 56 e5 00`), entry 1 replaces it with the 2-byte AAC-LC/44100/mono
  ASC `12 08`; chunk 1 -> description 1, chunk 2 -> description 2.
* `multi_stsd_first2.m4a` — same two entries, but chunk 1 starts on
  description 2 and chunk 2 switches back to description 1. The stream's
  primary extradata must therefore be entry 1 (`12 08`), and packet 5 carries
  `NEW_EXTRADATA = 12 08 56 e5 00`.
* `multi_stsd_video.mp4` — two identical H.264/`avc1` entries; `base_v.mp4`
  has no edit list, so this exercises the legacy sample-cursor path.

Expected outputs come from system ffprobe 9.1:

```
python make_expected.py .
```

which runs, for each multiple-stsd fixture:

```
ffprobe -v error -show_streams -show_packets -of json <fixture>
ffprobe -v error -show_entries stream=extradata -show_data -of json <fixture>
```

and writes:
`stream.<i>.{codec_name,extradata_size,extradata}` and
`packet.<n>=<pts>,<dts>,<duration>,<size>,<pos>,<flags>,<skip>,<discard>,<new_extradata>`
(`skip`/`discard` are the `AV_PKT_DATA_SKIP_SAMPLES` values; `new_extradata`
is 1 when ffprobe lists a `New Extradata` side-data item).

The reference remuxes are:

```
ffmpeg -y -i multi_stsd_alt.m4a -map 0 -c copy -fflags +bitexact multi_stsd_alt_ref.m4a
ffmpeg -y -i multi_stsd_first2.m4a -map 0 -c copy -fflags +bitexact multi_stsd_first2_ref.m4a
```

The cover-art fixtures `covr_jpg.m4a`, `covr_png.m4a`, `covr.jpg` and
`covr.png` are copied from `tests/mov_extra6` (real system FFmpeg 9.1 outputs
from `tests/tone_oracle.m4a` with an attached picture). Their remux references
were generated with:

```
ffmpeg -y -i covr_jpg.m4a -map 0 -c copy -fflags +bitexact covr_jpg_ref.m4a
ffmpeg -y -i covr_png.m4a -map 0 -c copy -fflags +bitexact covr_png_ref.m4a
```

## Behaviour demonstrations

* `multi_stsd*.m4a`: ffprobe reports the primary extradata size/hex and a
  `New Extradata` side-data item on packet 5 (the first sample of the second
  chunk). `mov_multi_stsd_new_extradata_payloads` checks the exact payload
  bytes (`12 08` / `12 08 56 e5 00`) and that no other packet carries it.
* `multi_stsd_video.mp4`: the same description switch emits `NEW_EXTRADATA`
  on packet 5 through the legacy cursor path (no edit list).
* Remuxing `multi_stsd_alt.m4a` / `multi_stsd_first2.m4a` preserves both
  sample descriptions and is byte-identical to FFmpeg 9.1's remux.
* Remuxing `covr_jpg.m4a` / `covr_png.m4a` writes a `covr` atom with data type
  `0xD` (JPEG) / `0xE` (PNG), the exact picture bytes, and no `trak` for the
  attached-picture stream; the result is byte-identical to FFmpeg 9.1's remux.
  A second packet on the cover stream is ignored (upstream logs
  `Got more than one picture in stream ... ignoring`).
