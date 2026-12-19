# TTA ID3v2 oracle fixtures

The TTA muxer has no ID3v2 writer, so `generate.rs` (not a cargo test
target) prepends handcrafted ID3v2 tags to the existing TTA fixtures:

```
rustc -O generate.rs -o generate.exe
./generate.exe <crate>/tests <crate>/tests/id3v2
```

`remux_tta_mono_id3v2.tta` is then produced by system ffmpeg 9.1:

```
ffmpeg -i tta_mono_id3v2.tta -c copy -fflags +bitexact remux_tta_mono_id3v2.tta
```

The demuxer carries `FF_INFMT_FLAG_ID3V2_AUTO`: upstream's
`avformat_open_input` strips every leading ID3v2 tag before `read_header`,
parses the frames into `si->id3v2_meta`/extra metadata, and after
`read_header` keeps the ID3v2 metadata only when the demuxer produced none
of its own (ID3v1/APEv2 win).

## Fixtures and ffprobe 9.1 output

`ffprobe -show_entries format_tags -of default=noprint_wrappers=1` unless
noted otherwise.

* `tta_mono_id3v2.tta` (sha256
  `e781254a9791b30af1a6f0abc94b5c66f3099b4b15abff7fdcaae1a4572d96d9`):
  v2.3 text tag in front of `../data/tta_mono.tta`.
  ```
  TAG:title=Id3 Title
  TAG:artist=Id3 Artist
  TAG:album=Id3 Album
  TAG:genre=Rock
  TAG:track=7
  TAG:date=2024-03-15
  ```
  The first packet is at `pos=158` (128-byte tag + 30).
* `tta_mono_id3v2_rich.tta` (sha256
  `5e3e58ff611608f1da97448ad45d2c129adad9faf40700866c49749f7934c4c0`):
  v2.3 tag with `TIT2`, `TPE1`, `APIC` (image/png, type 3, description
  `cover desc`), `CHAP` (`ch1`, 0..500 ms, nested `TIT2=Chapter One`) and
  `PRIV` (`owner1` = `hello\0world`).
  ```
  TAG:title=Rich Title
  TAG:artist=Rich Artist
  TAG:id3v2_priv.owner1=hello\x00world
  ```
  `-show_streams`: stream 1 is `codec_name=png`, `codec_type=video`,
  `DISPOSITION:attached_pic=1`, `TAG:title=cover desc`,
  `TAG:comment=Cover (front)`. `-show_chapters`: `id=0`,
  `time_base=1/1000`, `start=0`, `end=500`, `TAG:title=Chapter One`.
  The attached picture is also the first packet (40 bytes); the audio
  packet follows at `pos=236`.
* `tta_id3v2_then_id3v1.tta` (sha256
  `9b0363d584f1c0fbba7d764caba527916c8cad235c3c7e33922db91d6c62d09b`):
  the v2.3 tag in front of `../id3v1/tta_mono_id3v1.tta`. ffprobe reports
  only the ID3v1 fields (the ID3v2 metadata is discarded).
* `tta_id3v2_then_ape.tta` (sha256
  `f406ab0f2a45f7956bb16230db5967de0265483b26dd52670339cfac60ecb72f`):
  the v2.3 tag in front of `../apetag/tagged.tta`. ffprobe reports only
  `title=Hello`, `artist=World` (APEv2 wins).
* `tta_mono_id3v2_v24_footer.tta` (sha256
  `db150bb399c996bfcf7553a3c648974eaee8588290133a46c148d4ceb15358eb`):
  v2.4 tag with a footer, UTF-16 `TIT2` and `TXXX`.
  ```
  TAG:title=Utf16 Title
  TAG:KEY=val
  ```
  First packet at `pos=103` (73-byte tag + 30): the 10-byte footer is
  skipped.
* `tta_mono_id3v2_x2.tta` (sha256
  `f497539db3a5041d87ba5e9ab8befacdd38ef108798869b1c8f30db142c16e9e`):
  the v2.3 tag followed by the v2.4 tag; both are read and merged.
  ```
  TAG:title=Id3 Title
  TAG:artist=Id3 Artist
  TAG:album=Id3 Album
  TAG:KEY=val
  TAG:genre=Rock
  TAG:track=7
  TAG:date=2024-03-15
  ```
* `remux_tta_mono_id3v2.tta` (sha256
  `5dab5f5eaf930863b2e33260674083bb78e6e7a18c3e738132298c7e6bd41d0a`):
  ffmpeg's remux of `tta_mono_id3v2.tta`; the ID3v2 metadata is written
  back as an APEv2 tag (in dictionary order: title, artist, album, genre,
  track, date).

`oracle_tta_id3v2.rs` checks the demuxer dictionaries, streams, chapter and
packets against these captures, and that the demux -> mux roundtrip is
byte-identical to ffmpeg's output (the prefixed `tta_id3v2_then_id3v1` and
`tta_id3v2_then_ape` files remux to the existing
`../id3v1/remux_tta_mono_id3v1.tta` and `../apetag/tagged.tta`).
