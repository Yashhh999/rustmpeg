# TTA ID3v1 oracle fixtures

Crafted by appending a 128-byte ID3v1 tag to `../data/tta_mono.tta` (the TTA
muxer has no ID3v1 writer, so ffmpeg cannot produce these directly).

* `tta_mono_id3v1.tta` (sha256
  `8974992cfa53d0fb405e3f89a52e3e11645b2c3605e42e9f4126f5f4e42f8fc1`):
  `title=ID3 Title`, `artist=ID3 Artist`, `album=ID3 Album`, `date=1999`,
  `comment=ID3 Comment`, track byte pair (`125 == 0`, `126 == 7`), genre 17.
* `tta_mono_id3v1_spaces.tta` (sha256
  `ab79dc503da0e5cde4f80d38f562c2f3d564f4cbfb2216fab2dad5104635add7`):
  trailing spaces in `title`/`artist`, a full 30-byte comment, no track,
  genre 255 (out of range, dropped).
* `remux_tta_mono_id3v1.tta` (sha256
  `dca31bbbcb10562cb8b22f65872c92117a1c070c9238e1a8a58dd479b277111d`):
  `ffmpeg -i tta_mono_id3v1.tta -c copy -fflags +bitexact` (system ffmpeg
  9.1).  The TTA muxer re-emits the metadata as an APEv2 tag.

`ffprobe -show_entries format_tags -of default=noprint_wrappers=1`:

* `tta_mono_id3v1.tta`:
  ```
  TAG:title=ID3 Title
  TAG:artist=ID3 Artist
  TAG:album=ID3 Album
  TAG:date=1999
  TAG:comment=ID3 Comment
  TAG:track=7
  TAG:genre=Rock
  ```
* `tta_mono_id3v1_spaces.tta`:
  ```
  TAG:title=Spaced Title
  TAG:artist=A  B
  TAG:comment=cccccccccccccccccccccccccccccc
  ```

`oracle_tta_id3v1.rs` checks the demuxer dictionary against this output, that
packets are unchanged by the trailer, and that the demux -> mux roundtrip is
byte-identical to the ffmpeg remux.
