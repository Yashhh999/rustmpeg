# MP3 muxer oracle fixtures

Generated with the reference build `ffmpeg version 9.1-full_build-www.gyan.dev`
(libavformat 63.16.100). The inputs are raw MP3s without any tags, so the
demuxed packets are exactly the audio frames:

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.1" -ac 2 \
       -c:a libmp3lame -b:a 128k -write_xing 0 -id3v2_version 0 -write_id3v1 0 \
       a_cbr_in.mp3
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.1" -ac 2 \
       -c:a libmp3lame -q:a 4 -write_xing 0 -id3v2_version 0 -write_id3v1 0 \
       c_vbr_in.mp3
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.1" -ac 1 \
       -c:a libmp3lame -b:a 64k -write_xing 0 -id3v2_version 0 -write_id3v1 0 \
       e_mono_in.mp3
```

The expected outputs are the reference muxer's files (`-fflags +bitexact`
makes `mux.c` drop the `encoder` metadata key; `-map_metadata -1` removes the
input tags):

| output | command |
|---|---|
| `b_cbr_v4_out.mp3` | `ffmpeg -i a_cbr_in.mp3 -c copy -map_metadata -1 -metadata title="Hello World" -metadata artist=Alice -metadata album="Album X" -metadata date=2004-05-06 -metadata comment="Nice track" -metadata track=7 -metadata genre=Rock -id3v2_version 4 -write_xing 1 -write_id3v1 1 -fflags +bitexact` |
| `d_vbr_v4_out.mp3` | `ffmpeg -i c_vbr_in.mp3 -c copy -map_metadata -1 -metadata title="Hello World" -metadata artist=Alice -id3v2_version 4 -write_xing 1 -write_id3v1 0 -fflags +bitexact` |
| `f_mono_v3_out.mp3` | `ffmpeg -i e_mono_in.mp3 -c copy -map_metadata -1 -metadata title=Mono -id3v2_version 3 -write_xing 1 -write_id3v1 1 -fflags +bitexact` |
| `g_pic_v4_out.mp3` | `ffmpeg -i a_cbr_in.mp3 -i cover.png -map 0:a -map 1:v -c copy -disposition:v attached_pic -map_metadata -1 -metadata title="Pic Title" -id3v2_version 4 -write_xing 1 -write_id3v1 1 -fflags +bitexact` |
| `h_now_xing.mp3` | `ffmpeg -i a_cbr_in.mp3 -c copy -map_metadata -1 -metadata title=X -id3v2_version 4 -write_xing 0 -write_id3v1 1 -fflags +bitexact` |
| `i_no_id3.mp3` | `ffmpeg -i a_cbr_in.mp3 -c copy -map_metadata -1 -metadata TIT2="Native Title" -metadata TPE1="Native Artist" -metadata TCON=Rock -metadata comment=Hi -metadata TRCK=3 -id3v2_version 0 -write_xing 0 -write_id3v1 1 -fflags +bitexact` |
| `j_pad100.mp3` | `ffmpeg -i a_cbr_in.mp3 -c copy -map_metadata -1 -metadata title=Pad -id3v2_version 4 -metadata_header_padding 100 -fflags +bitexact` |
| `l_rg_out.mp3` | remux of `k_rg_in.mp3` (see below) with `-c copy -map_metadata -1 -metadata title=RG -id3v2_version 4 -write_xing 1 -write_id3v1 0 -fflags +bitexact` |

`cover.png` is `../id3v2/cover.png` (16x16 PNG).

## k_rg_in.mp3

`b_cbr_v4_out.mp3` with the LAME ReplayGain fields patched and the tag CRC
recomputed:

* peak (4 bytes at Xing offset 131) = `0x00100000`
* radio ReplayGain (2 bytes at 135) = `0x2223` (type 1, negative, 35)
* audiophile ReplayGain (2 bytes at 137) = `0x4014` (type 2, positive, 20)
* tag CRC at 154 = CRC-16/ARC over the 190 bytes starting at the Xing frame.

The C demuxer exports those as `AV_PKT_DATA_REPLAYGAIN` coded side data; the
local demuxer exposes the same payload via `Mp3Demuxer::replaygain()` (the
local `AVCodecParameters` has no `coded_side_data`), and the test passes that
value to `Mp3Muxer::replaygain` before comparing the remuxed file byte for
byte with `l_rg_out.mp3`.
