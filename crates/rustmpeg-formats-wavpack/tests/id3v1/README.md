# ID3v1 fixtures

* `wv_mono16_id3v1.wv` = `tests/data/wv_mono16.wv` + a 128-byte ID3v1 tag:
  title `Test Title`, artist `Test Artist`, album `Test Album`, date `2026`,
  comment `A comment`, track 7, genre 17 (`Rock`).
* `wv_mono16_id3v1_then_ape.wv` = the same bytes with the APEv2 tag of
  `tests/ape_tag/wv_mono16_tagged.wv` appended.  `wvdec.c` reads ID3v1 only
  when the APE tag produced no metadata, so `ffprobe` reports the APE fields
  (title/artist/creation_time) and none of the ID3v1 ones.

`tests/oracle_wv_extra.rs` compares the parsed dictionaries against
`ffprobe 9.1`.
