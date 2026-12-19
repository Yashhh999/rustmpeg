# TTA APEv2 tag oracle fixtures

Produced by system ffmpeg/ffprobe 9.1 from `../data/tta_mono.tta`
(md5-independent provenance: same file bytes, sha256
`b248d890ef43ed780c3983f9733b6d777efc6f43db07291185a284adf1c811cf`).

```
ffmpeg -i tta_mono.tta -c copy -metadata title=Hello -metadata artist=World \
       -fflags +bitexact tagged.tta
ffmpeg -i tta_mono.tta -c copy -metadata creation_time=2020-01-01T00:00:00Z \
       -fflags +bitexact creation.tta
```

`ffprobe -show_entries format_tags -of default=noprint_wrappers=1`:

* `tagged.tta` (sha256 `885160b35aeb3c8887cf1f213a580ec8a2f230b032c473d380500bd35f4c243d`):
  ```
  TAG:title=Hello
  TAG:artist=World
  ```
* `creation.tta` (sha256 `a3fe5ce6c47e4f4ba03c1c71ddb44ef13d3774cd481680d2af7a8503afbd956c`):
  ```
  TAG:creation_time=2020-01-01T00:00:00.000000Z
  ```
  ffmpeg canonicalises the `-metadata creation_time` value while writing the
  tag (`ff_standardize_creation_time`).

`oracle_tta_apetag.rs` checks that the demuxer exposes exactly these
dictionaries and that muxing the same metadata back is byte-identical to the
ffmpeg output (both fixtures, plus a full demux -> mux roundtrip).
