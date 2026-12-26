//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! Silicon Graphics Movie demuxer (`libavformat/mvdec.c`, release/9.1).
//!
//! MV has no muxer in FFmpeg 9.1, so every fixture is crafted from the
//! header logic of `mvdec.c`. The fixture bytes are embedded as hex below
//! and the matching reference blocks are real ffprobe 9.1 output
//! (`-show_format -show_streams -show_packets -show_data_hash md5`),
//! captured at dev time by `gen_fixtures.py` in the scratch workspace.
//!
//! What the demuxer owns vs. what demux.c / find_stream_info add:
//! * `mv` sets the stream codec parameters, time bases, frame counts, the
//!   video duration (v2 frame count / v3 `__DIR_COUNT`), the format
//!   metadata and each packet's stream index, pts, KEY flag, size and pos.
//!   `dts`/`duration` are left to demux.c (asserted at their defaults).
//! * `r_frame_rate`, the audio duration estimate and `start_time` come from
//!   `avformat_find_stream_info()`; the Rust streams keep the demuxer's
//!   untouched values (`AV_NOPTS_VALUE`).
//! * v2 audio never sets `bits_per_coded_sample` (ffprobe shows the PCM
//!   codec's value from find_stream_info); v3 sets it from `SAMPLE_WIDTH`.
//! * For a single `AV_CODEC_ID_NONE` stream (v3 `SAMPLE_WIDTH` > 16) ffprobe
//!   reads no packets at all, so packet comparison is skipped there; the
//!   stream fields are still checked.
//!
//! None of the formats has a muxer in FFmpeg 9.1, so there is no
//! byte-identical mux check.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MVC1, AV_CODEC_ID_MVC2,
    AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S8, AV_CODEC_ID_RAWVIDEO,
    AV_CODEC_ID_SGIRLE,
};
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::mvdec::MvDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, AV_NOPTS_VALUE, pkt_flag,
};

/// `AVERROR(ENOSYS)` (POSIX errno), mirroring the demuxer's local const.
const AVERROR_ENOSYS: i32 = -38;

// === GENERATED: FIXTURES ===
const V2_SILENT_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 02 00 00 00 00 00 02
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 78 00 00 00 00 00 00 00 0a 00 00 00 00
00 00 00 00 00 00 02 82 00 00 00 00 00 00 00 0c 00 00 00 00 00 00 00 00 10 11 12 13 14 15 16 17
18 19 20 21 22 23 24 25 26 27 28 29 2a 2b
";
const V2_SILENT_REF: &str = r"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=10
pos=632
flags=K__
data_hash=MD5:59149c17094b41beeb78ae9747df9c7c
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=1
pts_time=0.040000
dts=1
dts_time=0.040000
duration=1
duration_time=0.040000
size=12
pos=642
flags=K__
data_hash=MD5:4b02ead81e91ae475a241ce11570e4b4
[/PACKET]
[STREAM]
index=0
codec_name=mvc1
codec_long_name=Silicon Graphics Motion Video Compressor 1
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
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.080000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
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
filename=v2_silent.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.080000
size=654
bit_rate=65400
probe_score=100
TAG:title=
TAG:comment=
[/FORMAT]
[rc=0]
";
const V2_SOUND_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 01 00 00 00 00 00 03
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 ac 44 00 00 00 02
00 00 01 91 00 00 00 02 00 00 00 00 00 00 00 00 53 47 49 20 74 65 73 74 20 6d 6f 76 69 65 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 63 72 61 66 74 65 64 20 62 79 20 67 65 6e 5f 66
69 78 74 75 72 65 73 2e 70 79 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 8c 00 00 06 e4 00 00 00 64 00 00 00 00
00 00 00 00 00 00 09 d4 00 00 06 e4 00 00 00 78 00 00 00 00 00 00 00 00 00 00 11 30 00 00 06 e4
00 00 00 8c 00 00 00 00 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4
f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4
f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4
f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4
f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4
f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4
f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14
15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34
35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54
55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74
75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94
95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4
b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4
d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f
90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af
b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf
d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d
2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d
4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d
6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 81 82 83 84 85 86 87 88
89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8
a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8
c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8
e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2
f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2
f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2
f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2
f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2
f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2
f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12
13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32
33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52
53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72
73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 82 83 84 85 86 87 88 89 8a 8b 8c 8d
8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad
ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd
ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed
ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d
";
const V2_SOUND_REF: &str = r"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=441
duration_time=0.010000
size=1764
pos=652
flags=K__
data_hash=MD5:0ec724ab26de97d72b9afdfef69bae32
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=100
pos=2416
flags=K__
data_hash=MD5:4b3a1be75a8adaaa9a2a436a8ebe0a2c
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=441
pts_time=0.010000
dts=441
dts_time=0.010000
duration=441
duration_time=0.010000
size=1764
pos=2516
flags=K__
data_hash=MD5:c2ea97101db4279adf758d40c2d4833a
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=1
pts_time=0.040000
dts=1
dts_time=0.040000
duration=1
duration_time=0.040000
size=120
pos=4280
flags=K__
data_hash=MD5:de530486c9493343a9bf621a4ed78bcb
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=882
pts_time=0.020000
dts=882
dts_time=0.020000
duration=441
duration_time=0.010000
size=1764
pos=4400
flags=K__
data_hash=MD5:eae92881c0dea67786c03e2aa7188091
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=2
pts_time=0.080000
dts=2
dts_time=0.080000
duration=1
duration_time=0.040000
size=140
pos=6164
flags=K__
data_hash=MD5:ae05358d2317bb72f1108cf6b4b0a0f6
[/PACKET]
[STREAM]
index=0
codec_name=pcm_s16be
codec_long_name=PCM signed 16-bit big-endian
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=stereo
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=1411200
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=3
nb_read_frames=N/A
nb_read_packets=3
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
codec_name=mvc1
codec_long_name=Silicon Graphics Motion Video Compressor 1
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
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=3
duration=0.120000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=3
nb_read_frames=N/A
nb_read_packets=3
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
filename=v2_sound.mvi
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.120000
size=6304
bit_rate=420266
probe_score=100
TAG:title=SGI test movie
TAG:comment=crafted by gen_fixtures.py
[/FORMAT]
[rc=0]
";
const V2_RAWVIDEO_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 24 00 00 00 00 00 00 00 01 00 00 00 00 00 02
00 00 00 02 00 00 00 10 00 00 00 10 00 00 00 00 00 00 00 00 00 00 00 00 00 00 1f 40 00 00 00 01
00 00 01 91 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 78 00 00 00 50 00 00 00 40 00 00 00 00
00 00 00 00 00 00 03 08 00 00 00 50 00 00 00 40 00 00 00 00 00 00 00 00 20 21 22 23 24 25 26 27
28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47
48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67
68 69 6a 6b 6c 6d 6e 6f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38
39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58
59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 a1 a2 a3 a4 a5 a6 a7 a8
a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8
c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0
";
const V2_RAWVIDEO_REF: &str = r"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=80
duration_time=0.010000
size=80
pos=632
flags=K__
data_hash=MD5:a619826c0f6845473d25d3bba78998f2
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.100000
size=64
pos=712
flags=K__
data_hash=MD5:cb2ae0d566138ecbadb06ead3b4aa4db
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=80
pts_time=0.010000
dts=80
dts_time=0.010000
duration=80
duration_time=0.010000
size=80
pos=776
flags=K__
data_hash=MD5:3c0f2fbead8aec9d2b7579c48830efee
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=1
pts_time=0.100000
dts=1
dts_time=0.100000
duration=1
duration_time=0.100000
size=64
pos=856
flags=K__
data_hash=MD5:3771eb71c24a9ac411020b7bb3424769
[/PACKET]
[STREAM]
index=0
codec_name=pcm_s8
codec_long_name=PCM signed 8-bit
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
duration_ts=N/A
duration=N/A
bit_rate=64000
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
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
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=ARGB
codec_tag=0x42475241
width=16
height=16
coded_width=16
coded_height=16
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=argb
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=10/1
avg_frame_rate=10/1
time_base=1/10
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.200000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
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
filename=v2_rawvideo.mvi
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.200000
size=920
bit_rate=36800
probe_score=100
TAG:title=
TAG:comment=
[/FORMAT]
[rc=0]
";
const V2_VERSION1_HEX: &str = r"4d 4f 56 49 00 01 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 02 00 00 00 00 00 01
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 64 00 00 00 00 00 00 00 0a 00 00 00 00
00 00 00 00 80 81 82 83 84 85 86 87 88 89
";
const V2_VERSION1_REF: &str = r"[stderr]
[mv @ 0000017bcecc3340] Version 1 is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mv @ 0000017bcecc3340] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
v2_version1.mvi: Not yet implemented in FFmpeg, patches welcome
[rc=1]
";
const V2_ZERO_BPS_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 01 00 00 00 00 00 01
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 ac 44 00 00 00 00
00 00 01 91 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 64 00 00 00 00 00 00 00 0a 00 00 00 00
00 00 00 00 80 81 82 83 84 85 86 87 88 89
";
const V2_ZERO_BPS_REF: &str = r"[stderr]
[mv @ 00000203afa762c0] Audio sample size 0 bytes is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mv @ 00000203afa762c0] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
v2_zero_bps.mvi: Invalid data found when processing input
[rc=1]
";
const V2_ZERO_RATE_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 01 00 00 00 00 00 01
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02
00 00 01 91 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 64 00 00 00 00 00 00 00 0a 00 00 00 00
00 00 00 00 80 81 82 83 84 85 86 87 88 89
";
const V2_ZERO_RATE_REF: &str = r"[stderr]
[mv @ 00000287aac533c0] Invalid sample rate 0
v2_zero_rate.mvi: Invalid data found when processing input
[rc=1]
";
const V2_ZERO_CHANNELS_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 01 00 00 00 00 00 01
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 ac 44 00 00 00 02
00 00 01 91 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 64 00 00 00 00 00 00 00 0a 00 00 00 00
00 00 00 00 80 81 82 83 84 85 86 87 88 89
";
const V2_ZERO_CHANNELS_REF: &str = r"[stderr]
[mv @ 0000021275145280] Channel count 0 invalid.
v2_zero_channels.mvi: Invalid data found when processing input
[rc=1]
";
const V2_AUDIO_COMP_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 01 00 00 00 00 00 01
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 ac 44 00 00 00 02
00 00 01 92 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 64 00 00 00 64 00 00 00 0a 00 00 00 00
00 00 00 00 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b
4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b
6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b
8c 8d 8e 8f 90 91 92 93 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9
";
const V2_AUDIO_COMP_REF: &str = r"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=100
pos=612
flags=K__
data_hash=MD5:c9298999202cdc3b7a27fcdbe0997f14
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=10
pos=712
flags=K__
data_hash=MD5:460b8cb64c82442339dd956a7a23d884
[/PACKET]
[STREAM]
index=0
codec_name=unknown
codec_long_name=unknown
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=unknown
sample_rate=44100
channels=2
channel_layout=stereo
bits_per_sample=0
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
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
codec_name=mvc1
codec_long_name=Silicon Graphics Motion Video Compressor 1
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
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.040000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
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
filename=v2_audio_comp.mvi
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.040000
size=722
bit_rate=144400
probe_score=100
TAG:title=
TAG:comment=
[/FORMAT]
[rc=0]
";
const V2_VIDEO_COMP_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 02 00 00 00 00 00 01
00 00 00 63 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 64 00 00 00 00 00 00 00 0a 00 00 00 00
00 00 00 00 80 81 82 83 84 85 86 87 88 89
";
const V2_VIDEO_COMP_REF: &str = r"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=10
pos=612
flags=K__
data_hash=MD5:c4b4e6f65ceb0320033bd9b300c1d330
[/PACKET]
[STREAM]
index=0
codec_name=unknown
codec_long_name=unknown
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=320
height=200
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=unknown
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.040000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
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
filename=v2_video_comp.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.040000
size=622
bit_rate=124400
probe_score=100
TAG:title=
TAG:comment=
[/FORMAT]
[rc=0]
";
const V2_TRUNC_INDEX_HEX: &str = r"4d 4f 56 49 00 02 00 00 00 00 00 00 00 00 00 00 40 39 00 00 00 00 00 00 00 01 00 00 00 00 00 02
00 00 00 01 00 00 01 40 00 00 00 c8 00 00 00 00 00 00 00 00 00 00 00 00 00 00 ac 44 00 00 00 02
00 00 01 91 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 78 00 00 06 e4 00 00 00 64 00 00 00 00
00 00 00 00 00 00 09 c0 00 00
";
const V2_TRUNC_INDEX_REF: &str = r"[stderr]
v2_trunc_index.mvi: Invalid data found when processing input
[rc=1]
";
const V3_AV_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 07 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 31 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 31 54 49 54 4c 45 00 00 00 00 00 00 00 00 00 00 00 00 00 00 08 76 33 20 74 69 74 6c 65 43 4f
4d 4d 45 4e 54 00 00 00 00 00 00 00 00 00 00 00 00 0a 76 33 20 63 6f 6d 6d 65 6e 74 4c 4f 4f 50
5f 4d 4f 44 45 00 00 00 00 00 00 00 00 00 00 01 30 4e 55 4d 5f 4c 4f 4f 50 53 00 00 00 00 00 00
00 00 00 00 01 31 4f 50 54 49 4d 49 5a 45 44 00 00 00 00 00 00 00 00 00 00 01 31 00 00 00 00 00
00 00 07 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00 00 00 00 01 32 41 55 44 49
4f 5f 46 4f 52 4d 41 54 00 00 00 00 00 00 00 03 34 30 31 43 4f 4d 50 52 45 53 53 49 4f 4e 00 00
00 00 00 00 00 00 03 31 30 30 44 45 46 41 55 4c 54 5f 56 4f 4c 00 00 00 00 00 00 00 00 03 32 35
35 4e 55 4d 5f 43 48 41 4e 4e 45 4c 53 00 00 00 00 00 00 00 01 32 53 41 4d 50 4c 45 5f 52 41 54
45 00 00 00 00 00 00 00 00 05 34 34 31 30 30 53 41 4d 50 4c 45 5f 57 49 44 54 48 00 00 00 00 00
00 00 01 32 00 00 00 00 00 00 00 0a 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00
00 00 00 01 32 43 4f 4d 50 52 45 53 53 49 4f 4e 00 00 00 00 00 00 00 00 01 31 46 50 53 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 00 02 32 35 48 45 49 47 48 54 00 00 00 00 00 00 00 00 00 00
00 00 00 03 32 30 30 50 49 58 45 4c 5f 41 53 50 45 43 54 00 00 00 00 00 00 00 03 31 2e 30 57 49
44 54 48 00 00 00 00 00 00 00 00 00 00 00 00 00 00 03 33 32 30 51 5f 53 50 41 54 49 41 4c 00 00
00 00 00 00 00 00 00 00 01 30 51 5f 54 45 4d 50 4f 52 41 4c 00 00 00 00 00 00 00 00 00 01 30 49
4e 54 45 52 4c 41 43 49 4e 47 00 00 00 00 00 00 00 00 01 30 50 41 43 4b 49 4e 47 00 00 00 00 00
00 00 00 00 00 00 00 01 30 00 00 02 49 00 00 06 e4 00 00 00 00 00 00 00 00 00 00 09 91 00 00 06
e4 00 00 00 00 00 00 00 00 00 00 09 2d 00 00 00 64 00 00 00 00 00 00 00 00 00 00 10 75 00 00 00
78 00 00 00 00 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7
f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7
f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7
f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7
f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7
f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7
f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17
18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37
38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57
58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77
78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97
98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7
b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7
d8 d9 da db dc dd de df e0 e1 e2 e3 e4 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92
93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2
b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2
d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0
f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0
f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0
f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0
f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0
f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0
f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30
31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50
51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70
71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90
91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0
b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0
d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 81 82 83 84 85 86 87 88 89 8a 8b
8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab
ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb
cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb
ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8
";
const V3_AV_REF: &str = r"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=441
duration_time=0.010000
size=1764
pos=585
flags=K__
data_hash=MD5:dbda50222316bd133857ff22f591a3e6
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=100
pos=2349
flags=K__
data_hash=MD5:a3433034e74f6b84b80a347bc163ac71
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=441
pts_time=0.010000
dts=441
dts_time=0.010000
duration=441
duration_time=0.010000
size=1764
pos=2449
flags=K__
data_hash=MD5:4366339d319431f27f6393c146cddce2
[/PACKET]
[PACKET]
codec_type=video
stream_index=1
pts=1
pts_time=0.040000
dts=1
dts_time=0.040000
duration=1
duration_time=0.040000
size=120
pos=4213
flags=K__
data_hash=MD5:0cd1fd50d62dc102fb8714dc2f59d5eb
[/PACKET]
[STREAM]
index=0
codec_name=pcm_s16be
codec_long_name=PCM signed 16-bit big-endian
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=stereo
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=N/A
duration=N/A
bit_rate=1411200
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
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
codec_name=mvc1
codec_long_name=Silicon Graphics Motion Video Compressor 1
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
sample_aspect_ratio=1:1
display_aspect_ratio=8:5
pix_fmt=rgb555le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.080000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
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
filename=v3_av.mvi
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.080000
size=4397
bit_rate=439700
probe_score=100
TAG:TITLE=v3 title
TAG:COMMENT=v3 comment
TAG:DEFAULT_VOL=255
TAG:Q_SPATIAL=0
TAG:Q_TEMPORAL=0
[/FORMAT]
[rc=0]
";
const V3_VIDEO_ONLY_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 31 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 30 00 00 00 00 00 00 00 05 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00 00 00
00 01 32 43 4f 4d 50 52 45 53 53 49 4f 4e 00 00 00 00 00 00 00 00 01 33 46 50 53 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 05 32 39 2e 39 37 57 49 44 54 48 00 00 00 00 00 00 00 00 00 00
00 00 00 00 02 36 34 48 45 49 47 48 54 00 00 00 00 00 00 00 00 00 00 00 00 00 02 34 38 00 00 00
bd 00 00 00 0a 00 00 00 00 00 00 00 00 00 00 00 c7 00 00 00 0c 00 00 00 00 00 00 00 00 50 51 52
53 54 55 56 57 58 59 51 52 53 54 55 56 57 58 59 5a 5b 5c
";
const V3_VIDEO_ONLY_REF: &str = r"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033367
size=10
pos=189
flags=K__
data_hash=MD5:41e99a38a6e5d20dceeeedcc3ea22f1a
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=1
pts_time=0.033367
dts=1
dts_time=0.033367
duration=1
duration_time=0.033367
size=12
pos=199
flags=K__
data_hash=MD5:e7e526fb5a4134efd51216c6fb569cf9
[/PACKET]
[STREAM]
index=0
codec_name=sgirle
codec_long_name=SGI RLE 8-bit
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=64
height=48
coded_width=64
coded_height=48
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bgr8
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=2997/100
avg_frame_rate=2997/100
time_base=100/2997
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.066733
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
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
filename=v3_video_only.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.066733
size=243
bit_rate=29131
probe_score=100
[/FORMAT]
[rc=0]
";
const V3_AUDIO_ONLY_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 30 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 31 00 00 00 00 00 00 00 06 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00 00 00
00 01 33 41 55 44 49 4f 5f 46 4f 52 4d 41 54 00 00 00 00 00 00 00 03 34 30 31 43 4f 4d 50 52 45
53 53 49 4f 4e 00 00 00 00 00 00 00 00 03 31 30 30 4e 55 4d 5f 43 48 41 4e 4e 45 4c 53 00 00 00
00 00 00 00 01 31 53 41 4d 50 4c 45 5f 52 41 54 45 00 00 00 00 00 00 00 00 04 38 30 30 30 53 41
4d 50 4c 45 5f 57 49 44 54 48 00 00 00 00 00 00 00 01 32 00 00 00 d3 00 00 03 20 00 00 00 00 00
00 00 00 00 00 03 f3 00 00 03 20 00 00 00 00 00 00 00 00 00 00 07 13 00 00 03 20 00 00 00 00 00
00 00 00 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c
7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c
9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc
bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc
dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc
fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c
1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c
3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c
5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c
7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c
9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc
bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc
dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc
fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c
1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c
3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c
5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c
7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c
9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc
bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc
dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc
fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c
1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c
3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c
5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c
7d 7e 7f 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d
7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d
9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd
be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd
de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd
fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d
1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d
3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d
5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d
7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d
9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd
be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd
de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd
fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d
1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d
3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d
5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d
7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d
9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd
be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd
de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd
fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d
1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d
3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d
5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d
7e 7f 80 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e
7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e
9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be
bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de
df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe
ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e
1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e
3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e
5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e
7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e
9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be
bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de
df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe
ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e
1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e
3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e
5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e
7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e
9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be
bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de
df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe
ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e
1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e
3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e
5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e
7f 80 81
";
const V3_AUDIO_ONLY_REF: &str = r"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=400
duration_time=0.050000
size=800
pos=211
flags=K__
data_hash=MD5:cf80a5867c0e3d712a2b866ba15f4b45
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=400
pts_time=0.050000
dts=400
dts_time=0.050000
duration=400
duration_time=0.050000
size=800
pos=1011
flags=K__
data_hash=MD5:46a55ff052e05905c3d2d07cacb30432
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=800
pts_time=0.100000
dts=800
dts_time=0.100000
duration=400
duration_time=0.050000
size=800
pos=1811
flags=K__
data_hash=MD5:1b73e6f1737de5d5151a0f488cde0731
[/PACKET]
[STREAM]
index=0
codec_name=pcm_s16be
codec_long_name=PCM signed 16-bit big-endian
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=s16
sample_rate=8000
channels=1
channel_layout=mono
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/8000
start_pts=0
start_time=0.000000
duration_ts=1200
duration=0.150000
bit_rate=128000
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=3
nb_read_frames=N/A
nb_read_packets=3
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
filename=v3_audio_only.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.150000
size=2659
bit_rate=141813
probe_score=100
[/FORMAT]
[rc=0]
";
const V3_ORIENTATION_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 31 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 30 00 00 00 00 00 00 00 06 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00 00 00
00 01 31 43 4f 4d 50 52 45 53 53 49 4f 4e 00 00 00 00 00 00 00 00 02 31 30 46 50 53 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 00 02 32 35 57 49 44 54 48 00 00 00 00 00 00 00 00 00 00 00 00
00 00 01 38 48 45 49 47 48 54 00 00 00 00 00 00 00 00 00 00 00 00 00 01 38 4f 52 49 45 4e 54 41
54 49 4f 4e 00 00 00 00 00 00 00 00 04 31 31 30 31 00 00 00 d1 00 00 00 08 00 00 00 00 00 00 00
00 70 71 72 73 74 75 76 77
";
const V3_ORIENTATION_REF: &str = r"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=8
pos=209
flags=K__
data_hash=MD5:b120583ee79f3d0b90e4b9e0fe9ad3cb
[/PACKET]
[STREAM]
index=0
codec_name=mjpeg
codec_long_name=Motion JPEG
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=unknown
color_range=unknown
color_space=bt470bg
color_transfer=unknown
color_primaries=unknown
chroma_location=center
field_order=unknown
id=N/A
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.040000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
extradata_size=9
extradata_hash=MD5:23a1a1470577291b5a5f41ffa00587ae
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
filename=v3_orientation.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.040000
size=233
bit_rate=46600
probe_score=100
[/FORMAT]
[rc=0]
";
const V3_UNKNOWN_VAR_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 31 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 30 00 00 00 00 00 00 00 06 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00 00 00
00 01 31 43 4f 4d 50 52 45 53 53 49 4f 4e 00 00 00 00 00 00 00 00 01 31 46 50 53 00 00 00 00 00
00 00 00 00 00 00 00 00 00 00 00 02 32 35 57 49 44 54 48 00 00 00 00 00 00 00 00 00 00 00 00 00
00 01 38 48 45 49 47 48 54 00 00 00 00 00 00 00 00 00 00 00 00 00 01 38 4d 59 53 54 45 52 59 00
00 00 00 00 00 00 00 00 00 00 00 06 61 62 63 64 65 66 00 00 00 d2 00 00 00 04 00 00 00 00 00 00
00 00 90 91 92 93
";
const V3_UNKNOWN_VAR_REF: &str = r"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=4
pos=210
flags=K__
data_hash=MD5:b5379d0559a34568a129fea645c060b9
[/PACKET]
[STREAM]
index=0
codec_name=mvc1
codec_long_name=Silicon Graphics Motion Video Compressor 1
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=8
height=8
coded_width=8
coded_height=8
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
r_frame_rate=25/1
avg_frame_rate=25/1
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.040000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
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
filename=v3_unknown_var.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=0.000000
duration=0.040000
size=230
bit_rate=46000
probe_score=100
[/FORMAT]
[rc=0]
";
const V3_BAD_WIDTH_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 30 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 31 00 00 00 00 00 00 00 06 00 00 00 00 5f 5f 44 49 52 5f 43 4f 55 4e 54 00 00 00 00 00 00 00
00 01 31 41 55 44 49 4f 5f 46 4f 52 4d 41 54 00 00 00 00 00 00 00 03 34 30 31 43 4f 4d 50 52 45
53 53 49 4f 4e 00 00 00 00 00 00 00 00 03 31 30 30 4e 55 4d 5f 43 48 41 4e 4e 45 4c 53 00 00 00
00 00 00 00 01 31 53 41 4d 50 4c 45 5f 52 41 54 45 00 00 00 00 00 00 00 00 04 38 30 30 30 53 41
4d 50 4c 45 5f 57 49 44 54 48 00 00 00 00 00 00 00 01 33 00 00 00 d3 00 00 00 04 00 00 00 00 00
00 00 00 91 92 93 94
";
const V3_BAD_WIDTH_REF: &str = r"[STREAM]
index=0
codec_name=unknown
codec_long_name=unknown
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
sample_fmt=unknown
sample_rate=8000
channels=1
channel_layout=mono
bits_per_sample=0
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/8000
start_pts=N/A
start_time=N/A
duration_ts=N/A
duration=N/A
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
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
[FORMAT]
filename=v3_bad_width.mvi
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mv
format_long_name=Silicon Graphics Movie
start_time=N/A
duration=N/A
size=231
bit_rate=N/A
probe_score=100
[/FORMAT]
[rc=0]
";
const V3_NEG_TRACKS_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 02 2d 31 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00
00 01 30
";
const V3_NEG_TRACKS_REF: &str = r"[stderr]
[mv @ 000002eeba8f51c0] Stream count is invalid.
v3_neg_tracks.mvi: Invalid data found when processing input
[rc=1]
";
const V3_COUNTS0_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 30 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 30
";
const V3_COUNTS0_REF: &str = r"[stderr]
[mv @ 000001a1d8113500] Stream count is invalid.
v3_counts0.mvi: Invalid data found when processing input
[rc=1]
";
const V3_MULTI_AUDIO_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 30 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 32
";
const V3_MULTI_AUDIO_REF: &str = r"[stderr]
[mv @ 000001fa64d64e40] Multiple audio streams support is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mv @ 000001fa64d64e40] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
v3_multi_audio.mvi: Not yet implemented in FFmpeg, patches welcome
[rc=1]
";
const V3_MULTI_VIDEO_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 00 00 00 01 32 5f 5f 4e 55 4d 5f 41 5f 54 52 41 43 4b 53 00 00 00 00 00
01 30
";
const V3_MULTI_VIDEO_REF: &str = r"[stderr]
[mv @ 000002a0e99a4f80] Multiple video streams support is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mv @ 000002a0e99a4f80] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
v3_multi_video.mvi: Not yet implemented in FFmpeg, patches welcome
[rc=1]
";
const V3_TRUNC_TABLE_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 02 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52
";
const V3_TRUNC_TABLE_REF: &str = r"[stderr]
v3_trunc_table.mvi: Invalid data found when processing input
[rc=1]
";
const V3_BAD_SIZE_HEX: &str = r"4d 4f 56 49 00 00 00 03 00 00 00 00 00 00 00 00 00 00 00 01 00 00 00 00 5f 5f 4e 55 4d 5f 49 5f
54 52 41 43 4b 53 00 00 80 00 00 00 31
";
const V3_BAD_SIZE_REF: &str = r"[stderr]
[mv @ 0000022253ed2e80] entry size -2147483648 is invalid
v3_bad_size.mvi: Invalid data found when processing input
[rc=1]
";

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "v2_silent",
        data: V2_SILENT_HEX,
        reference: V2_SILENT_REF,
        probe: 100,
        header_error: None,
        v3: false,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v2_sound",
        data: V2_SOUND_HEX,
        reference: V2_SOUND_REF,
        probe: 100,
        header_error: None,
        v3: false,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v2_rawvideo",
        data: V2_RAWVIDEO_HEX,
        reference: V2_RAWVIDEO_REF,
        probe: 100,
        header_error: None,
        v3: false,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v2_version1",
        data: V2_VERSION1_HEX,
        reference: V2_VERSION1_REF,
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        v3: false,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v2_zero_bps",
        data: V2_ZERO_BPS_HEX,
        reference: V2_ZERO_BPS_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: false,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v2_zero_rate",
        data: V2_ZERO_RATE_HEX,
        reference: V2_ZERO_RATE_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: false,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v2_zero_channels",
        data: V2_ZERO_CHANNELS_HEX,
        reference: V2_ZERO_CHANNELS_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: false,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v2_audio_comp",
        data: V2_AUDIO_COMP_HEX,
        reference: V2_AUDIO_COMP_REF,
        probe: 100,
        header_error: None,
        v3: false,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v2_video_comp",
        data: V2_VIDEO_COMP_HEX,
        reference: V2_VIDEO_COMP_REF,
        probe: 100,
        header_error: None,
        v3: false,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v2_trunc_index",
        data: V2_TRUNC_INDEX_HEX,
        reference: V2_TRUNC_INDEX_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: false,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v3_av",
        data: V3_AV_HEX,
        reference: V3_AV_REF,
        probe: 100,
        header_error: None,
        v3: true,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v3_video_only",
        data: V3_VIDEO_ONLY_HEX,
        reference: V3_VIDEO_ONLY_REF,
        probe: 100,
        header_error: None,
        v3: true,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v3_audio_only",
        data: V3_AUDIO_ONLY_HEX,
        reference: V3_AUDIO_ONLY_REF,
        probe: 100,
        header_error: None,
        v3: true,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v3_orientation",
        data: V3_ORIENTATION_HEX,
        reference: V3_ORIENTATION_REF,
        probe: 100,
        header_error: None,
        v3: true,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v3_unknown_var",
        data: V3_UNKNOWN_VAR_HEX,
        reference: V3_UNKNOWN_VAR_REF,
        probe: 100,
        header_error: None,
        v3: true,
        skip_packets: false,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v3_bad_width",
        data: V3_BAD_WIDTH_HEX,
        reference: V3_BAD_WIDTH_REF,
        probe: 100,
        header_error: None,
        v3: true,
        skip_packets: true,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "v3_neg_tracks",
        data: V3_NEG_TRACKS_HEX,
        reference: V3_NEG_TRACKS_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: true,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v3_counts0",
        data: V3_COUNTS0_HEX,
        reference: V3_COUNTS0_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: true,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v3_multi_audio",
        data: V3_MULTI_AUDIO_HEX,
        reference: V3_MULTI_AUDIO_REF,
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        v3: true,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v3_multi_video",
        data: V3_MULTI_VIDEO_HEX,
        reference: V3_MULTI_VIDEO_REF,
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        v3: true,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v3_trunc_table",
        data: V3_TRUNC_TABLE_HEX,
        reference: V3_TRUNC_TABLE_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: true,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "v3_bad_size",
        data: V3_BAD_SIZE_HEX,
        reference: V3_BAD_SIZE_REF,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        v3: true,
        skip_packets: false,
        end: 0,
        reference_rc: 1,
    },
];
// === END GENERATED ===

fn hex_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(
            u8::from_str_radix(tok, 16)
                .unwrap_or_else(|e| panic!("hex token {tok}: {e}")),
        );
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

/// ffprobe prints aspect ratios with a colon (`1:1`), time bases with `/`.
fn parse_rational_colon(s: &str) -> AVRational {
    let (n, d) = s.split_once(':').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "mvc1" => AV_CODEC_ID_MVC1,
        "mvc2" => AV_CODEC_ID_MVC2,
        "rawvideo" => AV_CODEC_ID_RAWVIDEO,
        "sgirle" => AV_CODEC_ID_SGIRLE,
        "mjpeg" => AV_CODEC_ID_MJPEG,
        "pcm_s16be" => AV_CODEC_ID_PCM_S16BE,
        "pcm_s8" => AV_CODEC_ID_PCM_S8,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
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
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    stderr: String,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(text: &str) -> Reference {
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
        Stderr,
    }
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
            "[/FORMAT]" => mode = Mode::None,
            "[stderr]" => mode = Mode::Stderr,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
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
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string);
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None | Mode::Stderr => {}
                    }
                } else if mode == Mode::Stderr {
                    r.stderr.push_str(line);
                    r.stderr.push('\n');
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Fixture harness
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    data: &'static str,
    reference: &'static str,
    probe: i32,
    /// read_header error (None = the header parses).
    header_error: Option<i32>,
    /// v3 fixtures set `bits_per_coded_sample` from SAMPLE_WIDTH; v2 does not.
    v3: bool,
    /// ffprobe reads no packets (single AV_CODEC_ID_NONE stream).
    skip_packets: bool,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    /// ffprobe's exit code.
    reference_rc: i32,
}

/// Result of draining a demuxer: header context, demuxer packets, end error.
struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<rustmpeg_util::AVPacket>,
    end: i32,
}

/// Run probe + read_header + read_packet loop. `AVERROR(EAGAIN)` is retried
/// like `ff_read_packet()` in demux.c (bounded so a bug cannot hang).
fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
    probe: i32,
    header_error: Option<i32>,
) -> Option<Demuxed> {
    assert_eq!(demux.probe(data), probe, "{label}: probe");
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    if let Err(e) = demux.read_header(&mut ctx, &mut io) {
        assert_eq!(Some(e), header_error, "{label}: header error");
        return None;
    }
    assert_eq!(header_error, None, "{label}: unexpected header success");
    let mut packets = Vec::new();
    let mut retries = 0;
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(AVERROR_EAGAIN) => {
                retries += 1;
                assert!(retries < 1000, "{label}: EAGAIN loop");
            }
            Err(e) => break e,
        }
    };
    Some(Demuxed { ctx, packets, end })
}

fn metadata_map(ctx: &AVFormatContext) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = ctx
        .metadata
        .as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

fn verify_streams(name: &str, ctx: &AVFormatContext, r: &Reference, v3: bool) {
    assert_eq!(ctx.streams.len(), r.streams.len(), "{name}: stream count");
    for (i, st) in ctx.streams.iter().enumerate() {
        let ctype = match r.stream_field(i, "codec_type").unwrap() {
            "audio" => AVMEDIA_TYPE_AUDIO,
            "video" => AVMEDIA_TYPE_VIDEO,
            other => panic!("unmapped codec type {other}"),
        };
        assert_eq!(st.id, i as i32, "{name}: stream {i} id");
        assert_eq!(
            st.codecpar.codec_type, ctype,
            "{name}: stream {i} type"
        );
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(r.stream_field(i, "codec_name").unwrap()),
            "{name}: stream {i} codec id"
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{name}: stream {i} codec tag");
        assert_eq!(
            st.time_base,
            parse_rational(r.stream_field(i, "time_base").unwrap()),
            "{name}: stream {i} tb"
        );
        assert_eq!(
            st.pts_wrap_bits,
            if ctype == AVMEDIA_TYPE_VIDEO { 64 } else { 33 },
            "{name}: stream {i} wrap bits"
        );
        // The demuxer never sets start_time; find_stream_info fills it in.
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{name}: stream {i} start");
        match ctype {
            AVMEDIA_TYPE_VIDEO => {
                assert_eq!(
                    st.codecpar.width,
                    r.stream_field_i64(i, "width").unwrap() as i32,
                    "{name}: stream {i} width"
                );
                assert_eq!(
                    st.codecpar.height,
                    r.stream_field_i64(i, "height").unwrap() as i32,
                    "{name}: stream {i} height"
                );
                assert_eq!(
                    st.avg_frame_rate,
                    parse_rational(r.stream_field(i, "avg_frame_rate").unwrap()),
                    "{name}: stream {i} avg_frame_rate"
                );
                assert_eq!(
                    st.duration,
                    r.stream_field_i64(i, "duration_ts").unwrap(),
                    "{name}: stream {i} duration"
                );
                assert_eq!(
                    st.nb_frames,
                    r.stream_field_i64(i, "nb_frames").unwrap(),
                    "{name}: stream {i} nb_frames"
                );
                match r.stream_field(i, "sample_aspect_ratio") {
                    Some("N/A") => assert_eq!(
                        st.sample_aspect_ratio,
                        AVRational::new(0, 1),
                        "{name}: stream {i} sar default"
                    ),
                    Some(sar) => assert_eq!(
                        st.sample_aspect_ratio,
                        parse_rational_colon(sar),
                        "{name}: stream {i} sar"
                    ),
                    None => {}
                }
                let ed_size = r.stream_field_i64(i, "extradata_size").unwrap_or(0);
                assert_eq!(
                    st.codecpar.extradata.len() as i64,
                    ed_size,
                    "{name}: stream {i} extradata size"
                );
                if let Some(hash) = r
                    .stream_field(i, "extradata_hash")
                    .and_then(|h| h.strip_prefix("MD5:"))
                {
                    assert_eq!(
                        md5_hex(&st.codecpar.extradata),
                        hash,
                        "{name}: stream {i} extradata hash"
                    );
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                assert_eq!(
                    st.codecpar.sample_rate,
                    r.stream_field_i64(i, "sample_rate").unwrap() as i32,
                    "{name}: stream {i} sample rate"
                );
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels,
                    r.stream_field_i64(i, "channels").unwrap() as i32,
                    "{name}: stream {i} channels"
                );
                let mask = match r.stream_field(i, "channel_layout") {
                    Some("mono") => 0x4,
                    Some("stereo") => 0x3,
                    Some(other) => panic!("unmapped channel_layout {other}"),
                    None => 0,
                };
                assert_eq!(
                    st.codecpar.ch_layout.mask, mask,
                    "{name}: stream {i} layout mask"
                );
                // v2 never sets bits_per_coded_sample; v3 sets it from
                // SAMPLE_WIDTH (and the reference agrees).
                if v3 {
                    assert_eq!(
                        st.codecpar.bits_per_coded_sample,
                        r.stream_field_i64(i, "bits_per_sample").unwrap() as i32,
                        "{name}: stream {i} bits"
                    );
                } else {
                    assert_eq!(
                        st.codecpar.bits_per_coded_sample, 0,
                        "{name}: stream {i} bits (v2 default)"
                    );
                }
                assert_eq!(
                    st.nb_frames,
                    r.stream_field_i64(i, "nb_frames").unwrap(),
                    "{name}: stream {i} nb_frames"
                );
                // The demuxer never sets the audio duration.
                assert_eq!(
                    st.duration, AV_NOPTS_VALUE,
                    "{name}: stream {i} duration default"
                );
            }
            _ => {}
        }
    }
}

fn verify_metadata(name: &str, ctx: &AVFormatContext, r: &Reference) {
    let mut tags: Vec<(String, String)> = r
        .format
        .iter()
        .filter(|(k, _)| k.starts_with("TAG:"))
        .map(|(k, v)| (k[4..].to_string(), v.clone()))
        .collect();
    tags.sort();
    assert_eq!(metadata_map(ctx), tags, "{name}: format metadata");
}

fn run_fixtures(fixtures: &[Fixture]) {
    for f in fixtures {
        let data = hex_bytes(f.data);
        let r = parse_reference(f.reference);
        let mut demux = MvDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.probe, f.header_error) else {
            assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);
            continue;
        };
        assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);
        assert_eq!(d.end, f.end, "{}: end of stream", f.name);

        assert_eq!(d.ctx.format_name, "mv", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name,
            "Silicon Graphics Movie",
            "{}: long name",
            f.name
        );
        if let Some(name) = r.format_field("format_name") {
            assert_eq!(name, "mv", "{}: ffprobe format name", f.name);
        }
        if let Some(score) = r.format_field("probe_score") {
            assert_eq!(
                score.parse::<i32>().unwrap(),
                f.probe,
                "{}: ffprobe probe score",
                f.name
            );
        }

        verify_streams(f.name, &d.ctx, &r, f.v3);
        verify_metadata(f.name, &d.ctx, &r);

        if f.skip_packets {
            continue;
        }
        assert_eq!(d.packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            let label = format!("{} pkt {idx}", f.name);
            assert_eq!(p.stream_index, rp.stream_index, "{label}: stream index");
            assert_eq!(p.size(), rp.size, "{label}: size");
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{label}: pos"),
                None => assert_eq!(p.pos, -1, "{label}: pos (ffprobe N/A)"),
            }
            assert_eq!(Some(p.pts), rp.pts, "{label}: pts");
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{label}: md5");
            }
            // The demuxer flags every packet KEY; ffprobe must show it.
            assert!(p.is_key(), "{label}: key flag");
            assert!(
                rp.flags.contains('K'),
                "{label}: demuxer key flag missing in ffprobe ({})",
                rp.flags
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.corrupt(),
                "{label}: corrupt flag (ffprobe {})",
                rp.flags
            );
            assert_eq!(p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT), 0, "{label}: flags");
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{label}: dts default");
            assert_eq!(p.duration, 0, "{label}: duration default");
        }
    }
}

#[test]
fn oracle_mv_dec() {
    run_fixtures(FIXTURES);
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

#[test]
fn mv_probe_heuristics() {
    let probe = |data: &[u8]| MvDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    // "MOVI" + a zero-padded version word below 3.
    assert_eq!(probe(b"MOVI"), 100);
    let mut v2 = b"MOVI".to_vec();
    v2.extend_from_slice(&[0, 2]);
    assert_eq!(probe(&v2), 100);
    let mut v1 = b"MOVI".to_vec();
    v1.extend_from_slice(&[0, 1]);
    assert_eq!(probe(&v1), 100);
    let mut v0 = b"MOVI".to_vec();
    v0.extend_from_slice(&[0, 0]);
    assert_eq!(probe(&v0), 100);
    // version 3 is rejected.
    let mut v3 = b"MOVI".to_vec();
    v3.extend_from_slice(&[0, 3]);
    assert_eq!(probe(&v3), 0);
    // version 0x0100 (256) is rejected.
    let mut hi = b"MOVI".to_vec();
    hi.extend_from_slice(&[1, 0]);
    assert_eq!(probe(&hi), 0);
    // wrong magic
    let mut bad = b"MOVX".to_vec();
    bad.extend_from_slice(&[0, 2]);
    assert_eq!(probe(&bad), 0);
}

// ---------------------------------------------------------------------------
// Seek / end-of-stream behaviour
// ---------------------------------------------------------------------------

#[test]
fn mv_seek_uses_index() {
    let data = hex_bytes(V2_SOUND_HEX);
    let mut demux = MvDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.mvi");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();

    // Seek the audio stream (index 0) to timestamp 441: both streams' frame
    // counters land on frame 1 (audio pts 441 @ pos 2516, video pts 1 @
    // pos 4280).
    demux.read_seek(&mut ctx, &mut io, 441, false).unwrap();
    let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p0.stream_index, p0.pts, p0.pos), (0, 441, 2516));
    let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p1.stream_index, p1.pts, p1.pos), (1, 1, 4280));

    // AVSEEK_FLAG_BYTE is not implemented.
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 0, true),
        Err(AVERROR_ENOSYS)
    );
    // A timestamp past the last index entry is invalid data.
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 100_000, false),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn mv_eagain_then_eof() {
    // Two streams: after both exhaust, read_packet returns EAGAIN once (the
    // stream index is not advanced) and then EOF.
    let data = hex_bytes(V2_SOUND_HEX);
    let mut demux = MvDemuxer::new();
    let mut ctx = AVFormatContext::new("eagain.mvi");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut n = 0;
    let mut saw_eagain = false;
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 100, "eagain loop");
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(_) => n += 1,
            Err(AVERROR_EAGAIN) => saw_eagain = true,
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(n, 6, "packet count");
    assert!(saw_eagain, "EAGAIN must be observed");
}
