//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Interplay MVE demuxer (`libavformat/ipmovie.c`, FFmpeg release/9.1).
//!
//! There is no MVE muxer in 9.1, so every fixture is crafted from the
//! chunk/opcode logic of `ipmovie.c` and embedded below as hex; the matching
//! reference blocks are real ffprobe 9.1 output (`-show_format -show_streams
//! -show_packets -show_data_hash md5`) captured at dev time.
//!
//! Compared: container name/long name/probe score, the stream parameters the
//! demuxer owns, and the packet list (stream, size, pos, pts, flags, payload
//! MD5, side-data types). `dts`, `duration`, the KEY flag on PCM audio and
//! `bits_per_sample` are downstream (`compute_pkt_fields` / codec open), so
//! the Rust demuxer's raw values are asserted instead.
//!
//! `no_end` has no CHUNK_END: the demuxer returns AVERROR_INVALIDDATA once
//! AVIO hits EOF (demux.c turns that into EOF for ffprobe, which exits 0).
//! `bad_first_chunk` / `short` fail in the header (ffprobe rc=1).

// Test-only pedantic lints: the embedded ffprobe references are raw strings
// without interior quotes, the fixture assertions use C-style casts, and the
// doc comments name upstream symbols.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_raw_string_hashes,
    clippy::semicolon_if_nothing_returned,
    clippy::items_after_statements
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_INTERPLAY_DPCM, AV_CODEC_ID_INTERPLAY_VIDEO, AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_PCM_U8, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ipmovie::{IpmovieDemuxer, probe_bytes};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    av_packet_side_data_name, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational,
};

const BASIC_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 0a 00 00 00 06 00 03 01 00 00 03 00 22 56 58 00
03 00 0e 00 08 00 aa aa aa aa aa aa 10 1b 26 31 3c 47 52 5d 02 00 04 00 01 02 01 00 09 00 03 02
00 0a 00 04 05 01 00 0b 00 06 02 00 0d 00 07 08 01 00 12 00 09 01 00 13 00 0a 01 00 14 00 0b 01
00 15 00 0c 00 00 07 00 0a 00 06 00 20 2b 36 41 4c 57 62 6d 78 83 00 00 01 00 14 00 03 00 0c 00
10 00 40 4b 56 61 6c 77 82 8d 98 a3 ae b9 00 00 01 00 04 00 05 00 00 00 00 00"#;
const BASIC_REF: &str = r#"[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=2
duration_time=0.000091
size=8
pos=76
flags=K__
data_hash=MD5:62e18e057ac023a52500e0276ce9fec9
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=18
pos=140
flags=___
data_hash=MD5:db7ee27e67346dc5a691d179e11cb1b2
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=100000
pts_time=0.100000
dts=100000
dts_time=0.100000
duration=N/A
duration_time=N/A
size=20
pos=162
flags=___
data_hash=MD5:8579841eb9e5b18eaf96292d76c16b5c
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=2
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[STREAM]
index=1
codec_name=pcm_s16le
codec_long_name=PCM signed 16-bit little-endian
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=s16
sample_rate=22050
channels=2
channel_layout=stereo
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/22050
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=705600
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=basic.mve
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=N/A
size=186
bit_rate=N/A
probe_score=100
[/FORMAT]
[stderr]
Input #0, ipmovie, from 'basic.mve':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
  Stream #0:1: Audio: pcm_s16le, 22050 Hz, stereo, s16, 705 kb/s
[rc=0]
"#;

const MAPS_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 16 00 02 00 06 00
02 00 a0 86 01 00 01 00 08 00 05 02 28 00 19 00 00 00 01 00 24 00 03 00 06 00 0f 00 50 5b 66 71
7c 87 0a 00 06 00 60 6b 76 81 8c 97 a2 ad b8 c3 04 00 0e 00 70 7b 86 91 00 00 01 00 04 00 05 00
00 00 00 00"#;
const MAPS_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=28
pos=84
flags=___
data_hash=MD5:c42e9f6645d5c34265fc4d8bf2ed63e8
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=rgb555le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=maps.mve
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=N/A
size=100
bit_rate=N/A
probe_score=100
[/FORMAT]
[stderr]
Input #0, ipmovie, from 'maps.mve':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: interplayvideo, rgb555le, 320x200, 1000k tbr, 1000k tbn
[rc=0]
"#;

const DPCM_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 0a 00 00 00 06 00 03 01 00 00 05 00 22 56 12 00
01 00 0a 00 08 00 80 8b 96 a1 ac b7 c2 cd d8 e3 00 00 01 00 04 00 05 00 00 00 00 00"#;
const DPCM_REF: &str = r#"[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.000045
size=10
pos=70
flags=K__
data_hash=MD5:6fa603bca0d1e10a308cf19a0c303b83
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=N/A
start_time=N/A
duration_ts=1361
duration=0.001361
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=N/A
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[STREAM]
index=1
codec_name=interplay_dpcm
codec_long_name=DPCM Interplay
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=s16
sample_rate=22050
channels=2
channel_layout=stereo
bits_per_sample=0
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/22050
start_pts=0
start_time=0.000000
duration_ts=30
duration=0.001361
bit_rate=176400
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=dpcm.mve
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=0.001361
size=92
bit_rate=540778
probe_score=100
[/FORMAT]
[stderr]
[ipmovie @ 000001e9716f2fc0] Estimating duration from bitrate, this may be inaccurate
Input #0, ipmovie, from 'dpcm.mve':
  Duration: 00:00:00.00, start: 0.000000, bitrate: 540 kb/s
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
  Stream #0:1: Audio: interplay_dpcm, 22050 Hz, stereo, s16, 176 kb/s
[rc=0]
"#;

const PCM_U8_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 0a 00 00 00 06 00 03 00 00 00 00 00 40 1f 20 00
03 00 0a 00 08 00 bb bb bb bb bb bb 30 3b 46 51 0a 00 06 00 35 40 4b 56 61 6c 77 82 8d 98 00 00
01 00 04 00 05 00 00 00 00 00"#;
const PCM_U8_REF: &str = r#"[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=4
duration_time=0.000500
size=4
pos=76
flags=K__
data_hash=MD5:8072049a167c895e4466ee0b0fee6baa
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=18
pos=84
flags=___
data_hash=MD5:873758d76abe1ff1be7996343bbda8f1
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=5500
duration=0.005500
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[STREAM]
index=1
codec_name=pcm_u8
codec_long_name=PCM unsigned 8-bit
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=u8
sample_rate=8000
channels=1
channel_layout=mono
bits_per_sample=8
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/8000
start_pts=0
start_time=0.000000
duration_ts=44
duration=0.005500
bit_rate=64000
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=pcm_u8.mve
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=0.005500
size=106
bit_rate=154181
probe_score=100
[/FORMAT]
[stderr]
[ipmovie @ 000002715e1a4cc0] Estimating duration from bitrate, this may be inaccurate
Input #0, ipmovie, from 'pcm_u8.mve':
  Duration: 00:00:00.01, start: 0.000000, bitrate: 154 kb/s
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
  Stream #0:1: Audio: pcm_u8, 8000 Hz, mono, u8, 64 kb/s
[rc=0]
"#;

const PALETTE_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 1a 03 03 00 04 03 0c 00 00 00 00 01 00 00 00 01
03 07 02 06 0e 03 09 15 04 0c 1c 05 0f 23 06 12 2a 07 15 31 08 18 38 09 1b 3f 0a 1e 06 0b 21 0d
0c 24 14 0d 27 1b 0e 2a 22 0f 2d 29 10 30 30 11 33 37 12 36 3e 13 39 05 14 3c 0c 15 3f 13 16 02
1a 17 05 21 18 08 28 19 0b 2f 1a 0e 36 1b 11 3d 1c 14 04 1d 17 0b 1e 1a 12 1f 1d 19 20 20 20 21
23 27 22 26 2e 23 29 35 24 2c 3c 25 2f 03 26 32 0a 27 35 11 28 38 18 29 3b 1f 2a 3e 26 2b 01 2d
2c 04 34 2d 07 3b 2e 0a 02 2f 0d 09 30 10 10 31 13 17 32 16 1e 33 19 25 34 1c 2c 35 1f 33 36 22
3a 37 25 01 38 28 08 39 2b 0f 3a 2e 16 3b 31 1d 3c 34 24 3d 37 2b 3e 3a 32 3f 3d 39 00 00 00 01
03 07 02 06 0e 03 09 15 04 0c 1c 05 0f 23 06 12 2a 07 15 31 08 18 38 09 1b 3f 0a 1e 06 0b 21 0d
0c 24 14 0d 27 1b 0e 2a 22 0f 2d 29 10 30 30 11 33 37 12 36 3e 13 39 05 14 3c 0c 15 3f 13 16 02
1a 17 05 21 18 08 28 19 0b 2f 1a 0e 36 1b 11 3d 1c 14 04 1d 17 0b 1e 1a 12 1f 1d 19 20 20 20 21
23 27 22 26 2e 23 29 35 24 2c 3c 25 2f 03 26 32 0a 27 35 11 28 38 18 29 3b 1f 2a 3e 26 2b 01 2d
2c 04 34 2d 07 3b 2e 0a 02 2f 0d 09 30 10 10 31 13 17 32 16 1e 33 19 25 34 1c 2c 35 1f 33 36 22
3a 37 25 01 38 28 08 39 2b 0f 3a 2e 16 3b 31 1d 3c 34 24 3d 37 2b 3e 3a 32 3f 3d 39 00 00 00 01
03 07 02 06 0e 03 09 15 04 0c 1c 05 0f 23 06 12 2a 07 15 31 08 18 38 09 1b 3f 0a 1e 06 0b 21 0d
0c 24 14 0d 27 1b 0e 2a 22 0f 2d 29 10 30 30 11 33 37 12 36 3e 13 39 05 14 3c 0c 15 3f 13 16 02
1a 17 05 21 18 08 28 19 0b 2f 1a 0e 36 1b 11 3d 1c 14 04 1d 17 0b 1e 1a 12 1f 1d 19 20 20 20 21
23 27 22 26 2e 23 29 35 24 2c 3c 25 2f 03 26 32 0a 27 35 11 28 38 18 29 3b 1f 2a 3e 26 2b 01 2d
2c 04 34 2d 07 3b 2e 0a 02 2f 0d 09 30 10 10 31 13 17 32 16 1e 33 19 25 34 1c 2c 35 1f 33 36 22
3a 37 25 01 38 28 08 39 2b 0f 3a 2e 16 3b 31 1d 3c 34 24 3d 37 2b 3e 3a 32 3f 3d 39 00 00 00 01
03 07 02 06 0e 03 09 15 04 0c 1c 05 0f 23 06 12 2a 07 15 31 08 18 38 09 1b 3f 0a 1e 06 0b 21 0d
0c 24 14 0d 27 1b 0e 2a 22 0f 2d 29 10 30 30 11 33 37 12 36 3e 13 39 05 14 3c 0c 15 3f 13 16 02
1a 17 05 21 18 08 28 19 0b 2f 1a 0e 36 1b 11 3d 1c 14 04 1d 17 0b 1e 1a 12 1f 1d 19 20 20 20 21
23 27 22 26 2e 23 29 35 24 2c 3c 25 2f 03 26 32 0a 27 35 11 28 38 18 29 3b 1f 2a 3e 26 2b 01 2d
2c 04 34 2d 07 3b 2e 0a 02 2f 0d 09 30 10 10 31 13 17 32 16 1e 33 19 25 34 1c 2c 35 1f 33 36 22
3a 37 25 01 38 28 08 39 2b 0f 3a 2e 16 3b 31 1d 3c 34 24 3d 37 2b 3e 3a 32 3f 3d 39 0a 00 06 00
90 9b a6 b1 bc c7 d2 dd e8 f3 00 00 01 00 04 00 05 00 00 00 00 00"#;
const PALETTE_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=18
pos=832
flags=___
data_hash=MD5:48b66b5c4f4f0f0d629d6c50f9943ae0
[SIDE_DATA]
side_data_type=Palette
[/SIDE_DATA]
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=palette.mve
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=N/A
size=854
bit_rate=N/A
probe_score=100
[/FORMAT]
[stderr]
Input #0, ipmovie, from 'palette.mve':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
[rc=0]
"#;

const PARAM_CHANGE_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 12 00 03 00 0a 00 06 00 a0 ab b6 c1 cc d7 e2 ed
f8 03 00 00 01 00 0c 00 02 00 04 00 05 01 50 00 32 00 00 00 01 00 14 00 03 00 0c 00 11 00 b0 bb
c6 d1 dc e7 f2 fd 08 13 1e 29 00 00 01 00 04 00 05 00 00 00 00 00"#;
const PARAM_CHANGE_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=18
pos=56
flags=___
data_hash=MD5:a556bf884af37d4ba0d23ae74b46af72
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=100000
pts_time=0.100000
dts=100000
dts_time=0.100000
duration=N/A
duration_time=N/A
size=20
pos=94
flags=___
data_hash=MD5:8adcc668203d2935efc516542d7bc906
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=2
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=param_change.mve
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=N/A
size=118
bit_rate=N/A
probe_score=100
[/FORMAT]
[stderr]
Input #0, ipmovie, from 'param_change.mve':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
[rc=0]
"#;

const BAD_FIRST_CHUNK_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 04 00 03 00 00 00
01 00"#;
const BAD_FIRST_CHUNK_REF: &str = r#"[stderr]
bad_first_chunk.mve: Invalid data found when processing input
[rc=1]
"#;

const SHORT_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20"#;
const SHORT_REF: &str = r#"[stderr]
short.mve: Invalid data found when processing input
[rc=1]
"#;

const NO_END_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 12 00 03 00 0a 00 06 00 c0 cb d6 e1 ec f7 02 0d
18 23 00 00 01 00"#;
const NO_END_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=18
pos=56
flags=___
data_hash=MD5:9b1fc3c10ebcd15da0f91a5fd5994f14
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=no_end.mve
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=N/A
size=70
bit_rate=N/A
probe_score=100
[/FORMAT]
[stderr]
Input #0, ipmovie, from 'no_end.mve':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
[rc=0]
"#;

const SHUTDOWN_HEX: &str = r#"49 6e 74 65 72 70 6c 61 79 20 4d 56 45 20 46 69 6c 65 1a 00 1a 00 00 00 00 00 12 00 02 00 06 00
02 00 a0 86 01 00 01 00 04 00 05 01 28 00 19 00 12 00 03 00 0a 00 06 00 d0 db e6 f1 fc 07 12 1d
28 33 00 00 01 00 04 00 04 00 00 00 00 00"#;
const SHUTDOWN_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=18
pos=56
flags=___
data_hash=MD5:09ae8416aacbc4f4d9b84ad6bd319b4e
[SIDE_DATA]
side_data_type=Param Change
[/SIDE_DATA]
[/PACKET]
[STREAM]
index=0
codec_name=interplayvideo
codec_long_name=Interplay MVE video
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
coded_width=320
coded_height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=pal8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000000/1
avg_frame_rate=0/0
time_base=1/1000000
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=shutdown.mve
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=ipmovie
format_long_name=Interplay MVE
start_time=0.000000
duration=N/A
size=78
bit_rate=N/A
probe_score=100
[/FORMAT]
[stderr]
Input #0, ipmovie, from 'shutdown.mve':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: interplayvideo, pal8, 320x200, 1000k tbr, 1000k tbn
[rc=0]
"#;


fn load_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    for b in AvMd5::digest(data) {
        let _ = write!(s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing (same wire format as tests/common/mod.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
    side_data: Vec<String>,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

#[derive(PartialEq)]
enum Mode {
    None,
    Packet,
    Stream,
    Format,
    SideData,
}

impl Reference {
    fn parse(text: &str) -> Self {
        let mut r = Reference::default();
        let mut mode = Mode::None;
        let mut pkt = RefPacket::default();
        let mut stream: Vec<(String, String)> = Vec::new();
        for line in text.lines() {
            match line {
                "[PACKET]" => {
                    pkt = RefPacket::default();
                    mode = Mode::Packet;
                }
                "[/PACKET]" => {
                    r.packets.push(std::mem::take(&mut pkt));
                    mode = Mode::None;
                }
                "[STREAM]" => {
                    stream.clear();
                    mode = Mode::Stream;
                }
                "[/STREAM]" => {
                    r.streams.push(std::mem::take(&mut stream));
                    mode = Mode::None;
                }
                "[FORMAT]" => mode = Mode::Format,
                "[/FORMAT]" | "[stderr]" => mode = Mode::None,
                "[SIDE_DATA]" => mode = Mode::SideData,
                "[/SIDE_DATA]" => mode = Mode::Packet,
                _ => {
                    if let Some(v) = line.strip_prefix("[rc=") {
                        r.rc = v.trim_end_matches(']').parse().unwrap();
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('=') {
                        match mode {
                            Mode::Packet => match k {
                                "stream_index" => pkt.stream_index = v.parse().unwrap(),
                                "pts" => pkt.pts = parse_num(v),
                                "dts" => pkt.dts = parse_num(v),
                                "duration" => pkt.duration = parse_num(v),
                                "size" => pkt.size = v.parse().unwrap(),
                                "pos" => pkt.pos = parse_num(v),
                                "flags" => pkt.flags = v.to_string(),
                                "data_hash" => {
                                    pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string)
                                }
                                _ => {}
                            },
                            Mode::Stream => stream.push((k.to_string(), v.to_string())),
                            Mode::Format => r.format.push((k.to_string(), v.to_string())),
                            Mode::SideData => {
                                if k == "side_data_type" {
                                    pkt.side_data.push(v.to_string());
                                }
                            }
                            Mode::None => {}
                        }
                    }
                }
            }
        }
        r
    }

    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(|v| {
            if v == "N/A" {
                None
            } else {
                Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
            }
        })
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn time_base(&self, idx: usize) -> AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }
}

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    hex: &'static str,
    reference: &'static str,
    probe: i32,
    /// read_header error (ffprobe rc=1, no streams).
    header_error: Option<i32>,
    /// read_packet terminal error once the packets are drained.
    end_error: i32,
    /// video bits_per_coded_sample the demuxer must report (None = no video).
    video_bpp: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        hex: BASIC_HEX,
        reference: BASIC_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(8),
    },
    Fixture {
        name: "maps",
        hex: MAPS_HEX,
        reference: MAPS_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(16),
    },
    Fixture {
        name: "dpcm",
        hex: DPCM_HEX,
        reference: DPCM_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(8),
    },
    Fixture {
        name: "pcm_u8",
        hex: PCM_U8_HEX,
        reference: PCM_U8_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(8),
    },
    Fixture {
        name: "palette",
        hex: PALETTE_HEX,
        reference: PALETTE_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(8),
    },
    Fixture {
        name: "param_change",
        hex: PARAM_CHANGE_HEX,
        reference: PARAM_CHANGE_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(8),
    },
    Fixture {
        name: "bad_first_chunk",
        hex: BAD_FIRST_CHUNK_HEX,
        reference: BAD_FIRST_CHUNK_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end_error: 0,
        video_bpp: None,
    },
    Fixture {
        name: "short",
        hex: SHORT_HEX,
        reference: SHORT_REF,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end_error: 0,
        video_bpp: None,
    },
    Fixture {
        name: "no_end",
        hex: NO_END_HEX,
        reference: NO_END_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_INVALIDDATA,
        video_bpp: Some(8),
    },
    Fixture {
        name: "shutdown",
        hex: SHUTDOWN_HEX,
        reference: SHUTDOWN_REF,
        probe: 100,
        header_error: None,
        end_error: AVERROR_EOF,
        video_bpp: Some(8),
    },
];

fn codec_name(codec_id: i32) -> &'static str {
    match codec_id {
        AV_CODEC_ID_INTERPLAY_VIDEO => "interplayvideo",
        AV_CODEC_ID_INTERPLAY_DPCM => "interplay_dpcm",
        AV_CODEC_ID_PCM_S16LE => "pcm_s16le",
        AV_CODEC_ID_PCM_U8 => "pcm_u8",
        other => panic!("unmapped codec id {other}"),
    }
}

fn demux_all(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> (Vec<rustmpeg_util::AVPacket>, i32) {
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    (packets, end)
}

#[test]
fn oracle_ipmovie_demux() {
    for f in FIXTURES {
        let data = load_hex(f.hex);
        let r = Reference::parse(f.reference);
        let demux = IpmovieDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe_bytes", f.name);

        let mut demux = demux;
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
                continue;
            }
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
        }

        assert_eq!(ctx.format_name, "ipmovie", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Interplay MVE", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("ipmovie"), "{}: ref format", f.name);
        assert_eq!(r.format_field("format_long_name"), Some("Interplay MVE"), "{}: ref long", f.name);
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);

        for (idx, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.index, idx as i32, "{}: st {idx} index", f.name);
            assert_eq!(st.time_base, r.time_base(idx), "{}: st {idx} time base", f.name);
            // ipmovie.c never sets start_time; ffprobe's 0 comes from
            // avformat_find_stream_info.
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: st {idx} start", f.name);
            match st.codecpar.codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_INTERPLAY_VIDEO, "{}: video codec", f.name);
                    assert_eq!(r.stream_field(idx, "codec_name"), Some(codec_name(AV_CODEC_ID_INTERPLAY_VIDEO)), "{}: ref video codec", f.name);
                    assert_eq!(r.stream_field(idx, "codec_type"), Some("video"), "{}: ref video type", f.name);
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: video tag", f.name);
                    assert_eq!(r.stream_field(idx, "codec_tag"), Some("0x0000"), "{}: ref video tag", f.name);
                    assert_eq!(i64::from(st.codecpar.width), r.stream_i64(idx, "width").unwrap(), "{}: width", f.name);
                    assert_eq!(i64::from(st.codecpar.height), r.stream_i64(idx, "height").unwrap(), "{}: height", f.name);
                    assert_eq!(st.codecpar.bits_per_coded_sample, f.video_bpp.unwrap(), "{}: video bpp", f.name);
                }
                AVMEDIA_TYPE_AUDIO => {
                    let name = codec_name(st.codecpar.codec_id);
                    assert_eq!(r.stream_field(idx, "codec_name"), Some(name), "{}: ref audio codec", f.name);
                    assert_eq!(r.stream_field(idx, "codec_type"), Some("audio"), "{}: ref audio type", f.name);
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: audio tag", f.name);
                    assert_eq!(r.stream_field(idx, "codec_tag"), Some("0x0000"), "{}: ref audio tag", f.name);
                    assert_eq!(st.codecpar.sample_rate, r.stream_i64(idx, "sample_rate").unwrap() as i32, "{}: sample rate", f.name);
                    assert_eq!(i64::from(st.codecpar.ch_layout.nb_channels), r.stream_i64(idx, "channels").unwrap(), "{}: channels", f.name);
                    assert_eq!(st.codecpar.bit_rate, r.stream_i64(idx, "bit_rate").unwrap(), "{}: bit rate", f.name);
                    // ffprobe's bits_per_sample is post-codec-open (0 for
                    // interplay_dpcm); the demuxer's bits_per_coded_sample is
                    // asserted from the fixture design instead.
                    assert!(st.codecpar.bits_per_coded_sample == 8 || st.codecpar.bits_per_coded_sample == 16,
                        "{}: audio bits {}", f.name, st.codecpar.bits_per_coded_sample);
                }
                other => panic!("{}: unexpected codec_type {other}", f.name),
            }
        }

        let (packets, end) = demux_all(&mut demux, &mut ctx, &mut io);
        assert_eq!(end, f.end_error, "{}: end error", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
            // dts / duration are filled downstream (compute_pkt_fields).
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            // The demuxer never flags KEY/CORRUPT; demux.c adds KEY for PCM.
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            let sd_names: Vec<&str> = p
                .side_data
                .iter()
                .map(|(ty, _)| av_packet_side_data_name(*ty).unwrap_or("?"))
                .collect();
            let ref_sd: Vec<&str> = rp.side_data.iter().map(String::as_str).collect();
            assert_eq!(sd_names, ref_sd, "{}: pkt {idx} side data", f.name);
        }
    }
}

#[test]
fn ipmovie_probe_heuristics() {
    let good = load_hex(BASIC_HEX);
    assert_eq!(IpmovieDemuxer::new().probe(&good), 100);
    assert_eq!(probe_bytes(&[]), 0);
    // Signature not at offset 0.
    let mut shifted = vec![0u8; 5];
    shifted.extend_from_slice(&good);
    assert_eq!(probe_bytes(&shifted), 100);
    // First byte corrupted.
    let mut bad = good.clone();
    bad[0] = b'X';
    assert_eq!(probe_bytes(&bad), 0);
    // The C do-while misses the last fully-fitting position (buf_size - 22).
    let mut d = vec![0u8; 30];
    d[8..].copy_from_slice(&good[..22]);
    assert_eq!(probe_bytes(&d), 0);
}

#[test]
fn ipmovie_palette_side_data_contents() {
    // The palette fixture stores entry i as (i & 0x3f, (i*3) & 0x3f,
    // (i*7) & 0x3f) scaled by 4 with bit replication; the demuxer must emit
    // the 1024-byte native-endian palette as AV_PKT_DATA_PALETTE.
    let data = load_hex(PALETTE_HEX);
    let mut demux = IpmovieDemuxer::new();
    let mut ctx = AVFormatContext::new("palette");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let (packets, _) = demux_all(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 1);
    let pkt = &packets[0];
    let pal = pkt
        .side_data
        .iter()
        .find(|(ty, _)| *ty == 0)
        .map(|(_, d)| d)
        .expect("palette side data");
    assert_eq!(pal.len(), 1024);
    for i in [0usize, 1, 2, 128, 255] {
        let r = ((i & 0x3f) * 4) as u8;
        let g = (((i * 3) & 0x3f) * 4) as u8;
        let b = (((i * 7) & 0x3f) * 4) as u8;
        let mut entry = (0xFFu32 << 24) | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        entry |= (entry >> 6) & 0x30303;
        let got = u32::from_ne_bytes([pal[i * 4], pal[i * 4 + 1], pal[i * 4 + 2], pal[i * 4 + 3]]);
        assert_eq!(got, entry, "palette entry {i}");
    }
}

#[test]
fn ipmovie_param_change_side_data_contents() {
    // basic: first video packet carries Param Change 320x200; param_change:
    // the two packets carry 320x200 then 640x400.
    let data = load_hex(PARAM_CHANGE_HEX);
    let mut demux = IpmovieDemuxer::new();
    let mut ctx = AVFormatContext::new("param_change");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let (packets, _) = demux_all(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 2);
    for (idx, (w, h)) in [(320i32, 200i32), (640, 400)].iter().enumerate() {
        let pkt = &packets[idx];
        let pc = pkt
            .side_data
            .iter()
            .find(|(ty, _)| *ty == 2)
            .map(|(_, d)| d)
            .expect("param change side data");
        let mut expect = Vec::new();
        expect.extend_from_slice(&8u32.to_le_bytes());
        expect.extend_from_slice(&w.to_le_bytes());
        expect.extend_from_slice(&h.to_le_bytes());
        assert_eq!(pc.as_slice(), expect.as_slice(), "packet {idx} param change");
    }
}

#[test]
fn ipmovie_video_packet_header_layout() {
    // maps: the video packet is [frame_format][send_buffer][video_size u16]
    // [decode_map_size u16][skip_map_size u16] + video + decode map + skip map.
    let data = load_hex(MAPS_HEX);
    let mut demux = IpmovieDemuxer::new();
    let mut ctx = AVFormatContext::new("maps");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let (packets, _) = demux_all(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 1);
    let pkt = &packets[0];
    let d = pkt.data();
    assert_eq!(d.len(), 28);
    assert_eq!(d[0], 0x06, "frame format");
    assert_eq!(d[1], 0, "send buffer");
    assert_eq!(u16::from_le_bytes([d[2], d[3]]), 10, "video size");
    assert_eq!(u16::from_le_bytes([d[4], d[5]]), 6, "decode map size");
    assert_eq!(u16::from_le_bytes([d[6], d[7]]), 4, "skip map size");
    // The payload pieces follow in order.
    let raw = load_hex(MAPS_HEX);
    let video = &raw[70..80];
    let decode = &raw[60..66];
    let skip = &raw[84..88];
    assert_eq!(&d[8..18], video);
    assert_eq!(&d[18..24], decode);
    assert_eq!(&d[24..28], skip);
}
