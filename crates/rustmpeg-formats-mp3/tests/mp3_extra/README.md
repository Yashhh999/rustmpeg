# MP3 demuxer extension fixtures

Generated once with the reference oracle:

```
ffmpeg version 9.1-full_build-www.gyan.dev
ffprobe version 9.1-full_build-www.gyan.dev (libavformat 63.16.100)
```

## Common base

```
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.1" -ac 2 \
       -c:a libmp3lame -b:a 128k -write_xing 0 -id3v2_version 0 \
       -write_id3v1 0 base_cbr.mp3
```

## vbri.mp3

`base_cbr.mp3` with a VBRI header patched in at byte 36 (32 bytes after the
MPEG header). Fields: version 1, delay 0, quality 0, stream bytes = file
size (2089), frame count = 4.

## itunes.mp3

```
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.1" -ac 2 \
       -c:a libmp3lame -b:a 128k -write_xing 0 -id3v2_version 4 \
       -write_id3v1 0 \
       -metadata "iTunSMPB= 00000000 00000840 000001C0 000000000001F40 ..." \
       itunes.mp3
```

The TXXX comment carries priming 0x840 (2112), remainder 0x1C0 (448) and
sample count 0x1F40 (8000).

## xing_info.mp3

Same base encoded with the default Xing header (`-write_xing 1`), which the
mp3 muxer writes as an `Info` tag for CBR output.

## xing_bad_size.mp3

`xing_info.mp3` with the Xing "stream bytes" field patched to a quarter of
the real file size, exercising the concatenated-file detection in
`mp3_parse_info_tag` (frame count dropped, duration estimated from the
bitrate).

## Expected output

`*.ffprobe.txt` is verbatim selected output of:

```
ffprobe -v error -show_streams -show_format <file>
```

keeping the stream/format fields the demuxer determines
(`codec_name/sample_rate/channels/time_base/start_pts/start_time/
duration_ts/duration/bit_rate` and `format_name/start_time/duration/size/
bit_rate/probe_score`).
