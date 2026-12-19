# APEv2 fixtures

Produced by system ffmpeg 9.1 from the existing untagged fixtures:

```sh
ffmpeg -y -i tests/data/wv_mono16.wv -c copy \
  -metadata title=Hello -metadata artist=World \
  -metadata creation_time=2020-01-01T00:00:00Z \
  -fflags +bitexact -f wv tests/ape_tag/wv_mono16_tagged.wv

ffmpeg -y -i tests/data/wv_stereo24.wv -c copy \
  -metadata album="The Album" -metadata comment="A comment" \
  -metadata creation_time=2021-06-15T12:34:56Z \
  -fflags +bitexact -f wv tests/ape_tag/wv_stereo24_tagged.wv
```

`wvenc.c` writes the APEv2 tag from the format metadata in
`write_trailer()`, so these files carry exactly what `ff_ape_write_tag`
produced (including the canonicalized `.000000Z` creation time).
`tests/oracle_wv_extra.rs` parses them with the ported reader, re-serializes
with the ported writer and requires the tag bytes to be identical.
