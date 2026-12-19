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

## Binary items and tag ordering

`binary.tta` (sha256
`205854f7988b4e9e902722c9c8ac0e01bcaa319b80532c5e82632c0f28be3900`) is
`../data/tta_mono.tta` plus a handcrafted APEv2 tag (ffmpeg's TTA muxer only
writes text metadata) with:

* text item `title=WithPic`,
* binary item `Cover` = `cover.png\0` + a 40-byte fake PNG payload,
* binary item `Data` = `notes.txt\0` + `hello attachment`.

`ffprobe -show_entries stream=index,codec_name,codec_type:stream_tags:format_tags`:

```
index=0
codec_name=tta
codec_type=audio
index=1
codec_name=png
codec_type=video
TAG:Cover=cover.png
index=2
codec_name=unknown
codec_type=attachment
TAG:Data=notes.txt
TAG:title=WithPic
```

Stream 1 has `DISPOSITION:attached_pic=1`; its payload is the binary value
(`AVStream.attached_pic`).  Stream 2 is an attachment whose `extradata` is the
binary value.

`ape_then_id3v1.tta` and `id3v1_then_ape.tta` place the two tag kinds next to
each other: only the tag that ends at EOF is visible (ID3v1 reads the last 128
bytes, APE reads its footer at EOF), matching ffprobe:

* `ape_then_id3v1.tta`: only the ID3v1 fields, one stream.
* `id3v1_then_ape.tta`: only `title=WithPic`, three streams.

