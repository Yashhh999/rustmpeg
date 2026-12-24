# FLAC ID3v2 / raw-frame / probe oracle fixtures

Generated with the reference build `ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100 / libavcodec 63.24.100 / libavutil 61.19.100).

The `*.flac` files are produced (or minimally edited) by the reference tools
or by the fixture generators; the `*.ffprobe.txt` files are verbatim ffprobe
output. `tests/oracle_flac_id3.rs` embeds both, so the tests run without
ffmpeg.

## Base file

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.3" -c:a flac base.flac
```

## Fixture matrix

The block/tag surgery is `generate.rs` and `generate_id3v2.py` (neither is a
cargo test target):

```sh
rustc --edition 2021 -O generate.rs -o generate.exe
./generate.exe <scratch dir with base.flac> .

python generate_id3v2.py
```

| file | content |
|---|---|
| `raw_frames.flac` | audio frames only (no `fLaC` marker/metadata): the "no marker" path of `flac_read_header`, whose `sr_table` sets `time_base=1/44100` |
| `id3_tags.flac` | ID3v2.3 tag (text frames, TXXX, COMM, TYER/TDAT/TIME) prepended to the complete FLAC; the FLAC keeps its VorbisComment, so upstream discards the ID3 tags |
| `id3_nometa.flac` | ID3v2.4 tag with footer (UTF-16 text, TXXX) prepended to a STREAMINFO-only FLAC; upstream keeps the ID3 tags as format metadata |
| `probe_low.flac` | `base.flac` with STREAMINFO `min_block_size = 0`: `flac_probe()` returns `AVPROBE_SCORE_EXTENSION` (50) |
| `id3_v23_full.flac` | ID3v2.3 tag (ISO-8859 text, TCON `(17)`, TXXX, TYER/TDAT/TIME, COMM with descriptor `desc` + language `eng`, USLT, PRIV, APIC PNG, two CHAP with nested TIT2/TALB) prepended to the STREAMINFO-only FLAC |
| `id3_v22.flac` | ID3v2.2 tag (TT2/TP1/TAL/TCO/TRK/COM/PIC with 3-byte `PNG` mime) prepended to the STREAMINFO-only FLAC |
| `id3_v24_zlib.flac` | ID3v2.4 tag with footer: zlib-compressed TIT2 (DATALEN\|COMPRESSION) and TPE1 (DATALEN\|UNSYNCH\|COMPRESSION), frame-level unsynchronised TPE2 (`A\xff\x00B` -> `AÿB`), syncsafe-sized TXXX BIG (190 bytes, exercises the v2.4 syncsafe-vs-v3 size heuristic), TCON `(0)`, TDRC, TXXX, PRIV; prepended to the STREAMINFO-only FLAC |
| `id3_discard_extra.flac` | ID3v2.3 tag (TIT2, TXXX, PRIV, APIC PNG, CHAP) prepended to the complete FLAC: the ID3 metadata is discarded because of the VorbisComment, but APIC/CHAP/PRIV extra meta is still processed by `avformat_open_input()` |

## Oracle capture (run in this directory, relative file names)

```sh
ffprobe -v error -show_format -show_streams -show_packets id3_tags.flac   > id3_tags.ffprobe.txt
ffprobe -v error -show_format -show_streams -show_packets id3_nometa.flac > id3_nometa.ffprobe.txt
ffprobe -v error -show_format -show_streams -show_packets raw_frames.flac > raw_frames.ffprobe.txt
ffprobe -v error -show_format -show_streams probe_low.flac               > probe_low.ffprobe.txt

for f in id3_v23_full id3_v22 id3_discard_extra id3_v24_zlib; do
    ffprobe -v error -show_format -show_streams -show_chapters -show_packets \
        $f.flac > $f.ffprobe.txt
done
ffprobe -v error -fflags +legacy_id3v2_comm_keys \
    -show_format -show_streams -show_chapters -show_packets \
    id3_v23_full.flac > id3_v23_full_legacy.ffprobe.txt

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
  from the ID3v2 tag (no VorbisComment exists); the parsed ID3v2 payload
  becomes the format metadata through the `avformat_open_input()` merge rule.
* `id3_v23_full.flac`: the tag has the FLAC's picture stream (APIC), two
  chapters (CHAP), and the format tags in dictionary order
  `title, artist, album, genre, track, lyrics-eng, comment-desc-eng, MYKEY,
  date, id3v2_priv.com.example.owner`. Note the order: `merge_date()` deletes
  TYER/TDAT/TIME with `av_dict_set(..., NULL)` whose swap-with-last removal
  moves the later entries, and `ff_id3v2_parse_priv()` runs after the metadata
  merge. The same file with `-fflags +legacy_id3v2_comm_keys` additionally
  exports the bare COMM descriptor key `desc=the comment` between
  `comment-desc-eng` and `MYKEY`.
* `id3_v22.flac`: v2.2 frame ids are converted by `id3v2_2_metadata_conv`;
  `COM` with empty descriptor and language `eng` produces `comment-eng`; the
  3-byte `PNG` mime of `PIC` maps to `AV_CODEC_ID_PNG`.
* `id3_v24_zlib.flac`: `TPE2` uses the frame-level UNSYNCH flag; the bytes on
  disk are `\x00A\xff\x00B`, de-unsynchronised to `\x00A\xffB`, and the
  ISO-8859-1 text `0xFF` becomes UTF-8 `AÿB`. The compressed TIT2/TPE1 frames are
  inflated by zlib's `uncompress()` port. `BIG` is a 190-byte TXXX frame whose
  syncsafe size is > 0x7F, so the v2.4 syncsafe-vs-v3 size heuristic in
  `id3v2_parse()` runs.
* `id3_discard_extra.flac`: the ID3v2 text tags (TIT2/TXXX) are discarded
  (VorbisComment wins), but `ff_id3v2_parse_apic`, `ff_id3v2_parse_chapters`
  and `ff_id3v2_parse_priv` still run: the picture stream and chapter exist and
  `id3v2_priv.priv.owner` is appended to the VorbisComment metadata.
* Attached pictures created by `ff_id3v2_parse_apic()` have width/height 0 in
  `codecpar` right after `avformat_open_input()`; ffprobe prints 16x16 because
  `avformat_find_stream_info()` decodes the attached picture. `ffprobe` also
  prints the attached-picture packet first (queued by
  `avformat_queue_attached_pictures()`), which the demuxer exposes as
  `AVStream::attached_pic`.
* `raw_frames.flac`: no STREAMINFO, so ffprobe prints `duration_ts=N/A`
  while `time_base=1/44100` comes from `sr_table`; packets are the frames.
