//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Microsoft XMV demuxer ported from release/9.1 (`libavformat/xmv.c`,
//! `ff_xmv_demuxer`).
//!
//! Fixture bytes are embedded as hex; the matching reference text is real
//! ffprobe 9.1 output (`ffprobe -show_format -show_streams -show_packets
//! -show_data_hash md5`, then `[rc=N]` and the non-banner stderr) captured by
//! the generator. XMV has no muxer in FFmpeg 9.1, so the fixtures are crafted
//! from the header logic; the video payloads are real WMV2 bitstreams (encoded
//! with the system ffmpeg) so the WMV2 decoder opens and `avformat_find_stream_info`
//! terminates.
//!
//! What is compared is only what the demuxer owns:
//! * probe score, header errors and the end-of-stream error;
//! * packet stream index / size / pos / payload MD5 / corrupt flag;
//! * video packet PTS (accumulated frame timestamps), duration 0, DTS
//!   `AV_NOPTS_VALUE` and the key flag;
//! * stream codec id / tag / time base / duration (video only) / dimensions /
//!   extradata and the audio sample rate / channels / bits / bit rate.
//!
//! `demux.c` interpolates the audio PTS/DTS/duration and adds the KEY flag for
//! intra-only audio codecs, so those are asserted to stay at the packet
//! defaults instead of being compared against ffprobe. The audio stream
//! duration is likewise overwritten by `avformat_find_stream_info`.
//!
//! `xmv_adpcm51` is local-only: ffprobe exits 1 because the ADPCM IMA Xbox
//! decoder rejects 6 channels, but the demuxer itself succeeds.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::xmv::XmvDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational,
};

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
    }
    out
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    codec_type: String,
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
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

impl Reference {
    fn parse(text: &str) -> Self {
        let mut r = Reference::default();
        #[derive(PartialEq)]
        enum Mode {
            None,
            Packet,
            Stream,
            Format,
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
                "[/FORMAT]" | "[stderr]" => mode = Mode::None,
                _ => {
                    if let Some(v) = line.strip_prefix("[rc=") {
                        r.rc = v.trim_end_matches(']').parse().unwrap();
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('=') {
                        match mode {
                            Mode::Packet => match k {
                                "codec_type" => pkt.codec_type = v.to_string(),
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
        self.stream_field(idx, key).and_then(parse_num)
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

fn codec_id_for_name(name: &str) -> i32 {
    match name {
        "wmv2" => AV_CODEC_ID_WMV2,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "pcm_u8" => AV_CODEC_ID_PCM_U8,
        "adpcm_ima_xbox" => AV_CODEC_ID_ADPCM_IMA_XBOX,
        other => panic!("unmapped oracle codec name {other}"),
    }
}

fn tag_from_ref(v: &str) -> u32 {
    u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap()
}

struct Fixture {
    name: &'static str,
    data: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Expected end-of-stream error after the last packet (successful headers).
    end: Option<i32>,
    /// Whether ffprobe could open the file (rc == 0) and produced streams.
    ffprobe_ok: bool,
    /// ffprobe probe_score, when comparable (None = skip).
    probe_score: Option<i32>,
    /// Expected stream count when `ffprobe_ok` is false (local-only fixture).
    local_streams: Option<usize>,
    /// Expected packet count when `ffprobe_ok` is false (local-only fixture).
    local_packets: Option<usize>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "xmv_basic",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 d0 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 d0 00 00 00 c4 00 80 00 00 00 00 00 2f 00 50 00 88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10
84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84
21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42
10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 40 00 00 00 00 00 00 c4 00 80 00 00 00 00 00 2f 00 a0 00
88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21
08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10
84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 40 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=40
pts_time=0.040000
dts=40
dts_time=0.040000
duration=N/A
duration_time=N/A
size=192
pos=608
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=120
pts_time=0.120000
dts=120
dts_time=0.120000
duration=N/A
duration_time=N/A
size=192
pos=816
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=25/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=3
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_basic.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=1008
bit_rate=8064
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_basic.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 8 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 25 tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_audio",
        data: r#"80 03 00 00 80 03 00 00 50 03 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 01 00 02 00 44 ac 00 00 10 00 00 00
f4 01 00 00 24 02 80 80 00 00 00 00 20 01 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 7d a2 c7 ec 11 36 5b 80 a5 ca ef 14 39 5e 83 a8
cd f2 17 3c 61 86 ab d0 f5 1a 3f 64 89 ae d3 f8 1d 42 67 8c b1 d6 fb 20 45 6a 8f b4 d9 fe 23 48 6d 92 b7 dc 01 26 4b 70 95 ba df 04 29 4e 73 98
bd e2 07 2c 51 76 9b c0 e5 0a 2f 54 79 9e c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88
ad d2 f7 1c 41 66 8b b0 d5 fa 1f 44 69 8e b3 d8 fd 22 47 6c 91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06 2b 50 75 9a bf e4 09 2e 53 78
9d c2 e7 0c 31 56 7b a0 c5 ea 0f 34 59 7e a3 c8 ed 12 37 5c 81 a6 cb f0 15 3a 5f 84 a9 ce f3 18 3d 62 87 ac d1 f6 1b 40 65 8a af d4 f9 1e 43 68
8d b2 d7 fc 21 46 6b 90 b5 da ff 24 49 6e 93 b8 dd 02 27 4c 71 96 bb e0 05 2a 4f 74 99 be e3 08 2d 52 77 9c c1 e6 0b 30 55 7a 9f c4 e9 0e 33 58
7d a2 c7 ec 11 36 5b 80 a5 ca ef 14 39 5e 83 a8 cd f2 17 3c 61 86 ab d0 f5 1a 3f 64 89 ae d3 f8 00 00 00 00 c8 00 80 00 00 00 00 00 20 01 00 00
2f 00 50 00 88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84
21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42
10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21
08 40 00 00 ef 14 39 5e 83 a8 cd f2 17 3c 61 86 ab d0 f5 1a 3f 64 89 ae d3 f8 1d 42 67 8c b1 d6 fb 20 45 6a 8f b4 d9 fe 23 48 6d 92 b7 dc 01 26
4b 70 95 ba df 04 29 4e 73 98 bd e2 07 2c 51 76 9b c0 e5 0a 2f 54 79 9e c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16
3b 60 85 aa cf f4 19 3e 63 88 ad d2 f7 1c 41 66 8b b0 d5 fa 1f 44 69 8e b3 d8 fd 22 47 6c 91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06
2b 50 75 9a bf e4 09 2e 53 78 9d c2 e7 0c 31 56 7b a0 c5 ea 0f 34 59 7e a3 c8 ed 12 37 5c 81 a6 cb f0 15 3a 5f 84 a9 ce f3 18 3d 62 87 ac d1 f6
1b 40 65 8a af d4 f9 1e 43 68 8d b2 d7 fc 21 46 6b 90 b5 da ff 24 49 6e 93 b8 dd 02 27 4c 71 96 bb e0 05 2a 4f 74 99 be e3 08 2d 52 77 9c c1 e6
0b 30 55 7a 9f c4 e9 0e 33 58 7d a2 c7 ec 11 36 5b 80 a5 ca ef 14 39 5e 83 a8 cd f2 17 3c 61 86 ab d0 f5 1a 3f 64 89 ae d3 f8 1d 42 67 8c b1 d6
fb 20 45 6a"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=72
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=72
duration_time=0.001633
size=288
pos=608
flags=K__
data_hash=MD5:53dea7bcf2e82d0ae8c89be748f40823
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=40
pts_time=0.040000
dts=40
dts_time=0.040000
duration=N/A
duration_time=N/A
size=192
pos=916
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=72
pts_time=0.001633
dts=72
dts_time=0.001633
duration=72
duration_time=0.001633
size=288
pos=1108
flags=K__
data_hash=MD5:6bc2bc78a5254eb2ddb2065ee78114ad
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=2
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=44100
duration=1.000000
bit_rate=1411200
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
filename=xmv_audio.xmv
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=1396
bit_rate=11168
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_audio.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 11 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 44100 Hz, 2 channels, s16, 1411 kb/s
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_adpcm",
        data: r#"f0 02 00 00 f0 02 00 00 c0 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 69 00 01 00 22 56 00 00 04 00 00 00
00 00 00 00 24 02 80 80 00 00 00 00 90 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 61 86 ab d0 f5 1a 3f 64 89 ae d3 f8 1d 42 67 8c
b1 d6 fb 20 45 6a 8f b4 d9 fe 23 48 6d 92 b7 dc 01 26 4b 70 95 ba df 04 29 4e 73 98 bd e2 07 2c 51 76 9b c0 e5 0a 2f 54 79 9e c3 e8 0d 32 57 7c
a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88 ad d2 f7 1c 41 66 8b b0 d5 fa 1f 44 69 8e b3 d8 fd 22 47 6c
91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06 2b 50 75 9a bf e4 09 2e 53 78 9d c2 e7 0c"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=72
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=256
duration_time=0.011610
size=144
pos=608
flags=K__
data_hash=MD5:ee0dd372118dc9cb1728257c9bdc0e3a
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
codec_name=adpcm_ima_xbox
codec_long_name=ADPCM IMA Xbox
profile=unknown
level=-99
codec_type=audio
codec_tag_string=i[0][0][0]
codec_tag=0x0069
sample_fmt=s16p
sample_rate=22050
channels=1
channel_layout=unknown
bits_per_sample=4
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/22050
start_pts=0
start_time=0.000000
duration_ts=22050
duration=1.000000
bit_rate=88200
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
filename=xmv_adpcm.xmv
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=752
bit_rate=6016
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_adpcm.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 6 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: adpcm_ima_xbox (i[0][0][0] / 0x0069), 22050 Hz, 1 channels, s16p, 88 kb/s
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_extradata",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_extradata.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=592
bit_rate=4736
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_extradata.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_two_audio",
        data: r#"00 03 00 00 00 03 00 00 c4 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 02 00 00 00 01 00 02 00 44 ac 00 00 10 00 00 00
01 00 01 00 40 1f 00 00 08 00 00 00 00 00 00 00 28 02 80 80 00 00 00 00 90 00 00 00 00 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3
d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00
d3 f8 1d 42 67 8c b1 d6 fb 20 45 6a 8f b4 d9 fe 23 48 6d 92 b7 dc 01 26 4b 70 95 ba df 04 29 4e 73 98 bd e2 07 2c 51 76 9b c0 e5 0a 2f 54 79 9e
c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88 ad d2 f7 1c 41 66 8b b0 d5 fa 1f 44 69 8e
b3 d8 fd 22 47 6c 91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06 2b 50 75 9a bf e4 09 2e 53 78 9d c2 e7 0c 31 56 7b a0 c5 ea 0f 34 59 7e"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=88
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=36
duration_time=0.000816
size=144
pos=624
flags=K__
data_hash=MD5:947d20befa9d9c7686a77e1d01e45d40
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=44100
duration=1.000000
bit_rate=1411200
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
index=2
codec_name=pcm_u8
codec_long_name=PCM unsigned 8-bit
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=u8
sample_rate=8000
channels=1
channel_layout=unknown
bits_per_sample=8
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/8000
start_pts=0
start_time=0.000000
duration_ts=8000
duration=1.000000
bit_rate=64000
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
[FORMAT]
filename=xmv_two_audio.xmv
nb_streams=3
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=768
bit_rate=6144
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_two_audio.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 6 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 44100 Hz, 2 channels, s16, 1411 kb/s
  Stream #0:2: Audio: pcm_u8 ([1][0][0][0] / 0x0001), 8000 Hz, 1 channels, u8, 64 kb/s
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_version1",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 01 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_version1.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=592
bit_rate=4736
probe_score=100
[/FORMAT]
[stderr]
[xmv @ 0000025bfa5a26c0] Uncommon version 1 is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[xmv @ 0000025bfa5a26c0] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
Input #0, xmv, from 'xmv_version1.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_fc0",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 00 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_fc0.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=592
bit_rate=4736
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_fc0.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_fc0_audio",
        data: r#"a8 02 00 00 a8 02 00 00 78 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 01 00 02 00 44 ac 00 00 10 00 00 00
00 00 00 00 24 02 00 80 00 00 00 00 48 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 45 6a 8f b4 d9 fe 23 48 6d 92 b7 dc 01 26 4b 70
95 ba df 04 29 4e 73 98 bd e2 07 2c 51 76 9b c0 e5 0a 2f 54 79 9e c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60
85 aa cf f4 19 3e 63 88"#,
        reference: r#"[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=18
duration_time=0.000408
size=72
pos=608
flags=K__
data_hash=MD5:4a619f7e2540b6bdde8e940aa84529f5
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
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
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=N/A
start_time=N/A
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=N/A
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=N/A
start_time=N/A
duration_ts=44100
duration=1.000000
bit_rate=1411200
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
filename=xmv_fc0_audio.xmv
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=N/A
duration=1.000000
size=680
bit_rate=5440
probe_score=100
[/FORMAT]
[stderr]
[xmv @ 00000170b4ce2700] Could not find codec parameters for stream 0 (Video: wmv2 (2VMW / 0x574D5632), none, 320x240): unspecified pixel format
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, xmv, from 'xmv_fc0_audio.xmv':
  Duration: 00:00:01.00, bitrate: 5 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), none, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 44100 Hz, 2 channels, s16, 1411 kb/s
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_trunc",
        data: r#"4c 02 00 00 4c 02 00 00 28 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 1c 02 80 00 00 00 00 00
ff ff 29 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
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
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=N/A
start_time=N/A
duration_ts=1000
duration=1.000000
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
[FORMAT]
filename=xmv_trunc.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=N/A
duration=1.000000
size=588
bit_rate=4704
probe_score=100
[/FORMAT]
[stderr]
[wmv2 @ 0000018b7a0d4280] [IMGUTILS @ 00000018275ff370] Picture size 0x0 is invalid
[xmv @ 0000018b7a012c80] Failed to open codec in avformat_find_stream_info
[xmv @ 0000018b7a012c80] Could not find codec parameters for stream 0 (Video: wmv2 (2VMW / 0x574D5632), none, 320x240): unspecified pixel format
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, xmv, from 'xmv_trunc.xmv':
  Duration: 00:00:01.00, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), none, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_INVALIDDATA),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_badmagic",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 58 58 58 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 d0 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 d0 00 00 00 c4 00 80 00 00 00 00 00 2f 00 50 00 88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10
84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84
21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42
10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 40 00 00 00 00 00 00 c4 00 80 00 00 00 00 00 2f 00 a0 00
88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21
08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10
84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 40 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=40
pts_time=0.040000
dts=40
dts_time=0.040000
duration=N/A
duration_time=N/A
size=192
pos=608
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=120
pts_time=0.120000
dts=120
dts_time=0.120000
duration=N/A
duration_time=N/A
size=192
pos=816
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=25/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=3
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_badmagic.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=1008
bit_rate=8064
probe_score=1
[/FORMAT]
[stderr]
[xmv @ 00000298af8d30c0] Format xmv detected only with low score of 1, misdetection possible!
Input #0, xmv, from 'xmv_badmagic.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 8 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 25 tbr, 1k tbn
[rc=0]
"#,
        probe: 0,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: None,
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_short",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00"#,
        reference: r#"[stderr]
[xmv @ 0000012c546a3480] Format xmv detected only with low score of 1, misdetection possible!
xmv_short.xmv: Invalid data found when processing input
[rc=1]
"#,
        probe: 0,
        header_error: None,
        end: Some(AVERROR_INVALIDDATA),
        ffprobe_ok: false,
        probe_score: None,
        local_streams: Some(0),
        local_packets: Some(0),
    },
    Fixture {
        name: "xmv_zero_tracks",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_zero_tracks.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=592
bit_rate=4736
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_zero_tracks.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_bad_pktsize",
        data: r#"50 02 00 00 0a 00 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[stderr]
xmv_bad_pktsize.xmv: Invalid data found when processing input
[rc=1]
"#,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
        ffprobe_ok: false,
        probe_score: None,
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_audio_ch0",
        data: r#"60 02 00 00 60 02 00 00 30 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 01 00 00 00 44 ac 00 00 10 00 00 00
00 00 00 00 24 02 80 80 00 00 00 00 00 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[stderr]
[xmv @ 000001d50d0c2f80] Invalid parameters for audio track 0.
xmv_audio_ch0.xmv: Invalid data found when processing input
[rc=1]
"#,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
        ffprobe_ok: false,
        probe_score: None,
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_audio_rate0",
        data: r#"60 02 00 00 60 02 00 00 30 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 01 00 02 00 00 00 00 00 10 00 00 00
00 00 00 00 24 02 80 80 00 00 00 00 00 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[stderr]
[xmv @ 00000205838e2ec0] Invalid parameters for audio track 0.
xmv_audio_rate0.xmv: Invalid data found when processing input
[rc=1]
"#,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
        ffprobe_ok: false,
        probe_score: None,
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_audio_chbig",
        data: r#"60 02 00 00 60 02 00 00 30 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 01 00 1c 07 44 ac 00 00 10 00 00 00
00 00 00 00 24 02 80 80 00 00 00 00 00 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[stderr]
[xmv @ 0000018a27372ec0] Invalid parameters for audio track 0.
xmv_audio_chbig.xmv: Invalid data found when processing input
[rc=1]
"#,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: None,
        ffprobe_ok: false,
        probe_score: None,
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_adpcm51",
        data: r#"38 03 00 00 38 03 00 00 08 03 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 69 00 06 00 80 bb 00 00 04 00 07 00
00 00 00 00 24 02 80 80 00 00 00 00 d8 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 b7 dc 01 26 4b 70 95 ba df 04 29 4e 73 98 bd e2
07 2c 51 76 9b c0 e5 0a 2f 54 79 9e c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88 ad d2
f7 1c 41 66 8b b0 d5 fa 1f 44 69 8e b3 d8 fd 22 47 6c 91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06 2b 50 75 9a bf e4 09 2e 53 78 9d c2
e7 0c 31 56 7b a0 c5 ea 0f 34 59 7e a3 c8 ed 12 37 5c 81 a6 cb f0 15 3a 5f 84 a9 ce f3 18 3d 62 87 ac d1 f6 1b 40 65 8a af d4 f9 1e 43 68 8d b2
d7 fc 21 46 6b 90 b5 da ff 24 49 6e 93 b8 dd 02 27 4c 71 96 bb e0 05 2a 4f 74 99 be e3 08 2d 52 77 9c c1 e6 0b 30 55 7a 9f c4 e9 0e 33 58 7d a2
c7 ec 11 36 5b 80 a5 ca"#,
        reference: r#"[stderr]
[xmv @ 000001628cc93640] Unsupported 5.1 ADPCM audio stream (0x0007)
[adpcm_ima_xbox @ 000001628cd3d6c0] Invalid number of channels
[adpcm_ima_xbox @ 000001628cd3d6c0] Decoder requires channel layout to be set
[xmv @ 000001628cc93640] Failed to open codec in avformat_find_stream_info
[xmv @ 000001628cc93640] Could not find codec parameters for stream 1 (Audio: adpcm_ima_xbox (i[0][0][0] / 0x0069), 48000 Hz, 0 channels): unspecified number of channels
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, xmv, from 'xmv_adpcm51.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 6 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: adpcm_ima_xbox (i[0][0][0] / 0x0069), 48000 Hz, 6 channels, 1152 kb/s
[adpcm_ima_xbox @ 000001628cd49f00] Invalid number of channels
Could not open codec for input stream 1
[rc=1]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: false,
        probe_score: None,
        local_streams: Some(2),
        local_packets: Some(2),
    },
    Fixture {
        name: "xmv_extradata2",
        data: r#"50 02 00 00 50 02 00 00 2c 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 80 80 00 00 00 00
41 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:8e843487c4d1e0df8eef4ab70120db4a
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
filename=xmv_extradata2.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=592
bit_rate=4736
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_extradata2.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_extradata_audio",
        data: r#"a8 02 00 00 a8 02 00 00 78 02 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 01 00 00 00 01 00 02 00 44 ac 00 00 10 00 00 00
00 00 00 00 24 02 80 80 00 00 00 00 48 00 00 00 02 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 29 4e 73 98 bd e2 07 2c 51 76 9b c0 e5 0a 2f 54
79 9e c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88 ad d2 f7 1c 41 66 8b b0 d5 fa 1f 44
69 8e b3 d8 fd 22 47 6c"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=72
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=18
duration_time=0.000408
size=72
pos=608
flags=K__
data_hash=MD5:16e0333dbb754e947779051c4054c426
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:117604cf5c767f23d909e47e78529beb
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
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=44100
duration=1.000000
bit_rate=1411200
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
filename=xmv_extradata_audio.xmv
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=680
bit_rate=5440
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_extradata_audio.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 5 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 44100 Hz, 2 channels, s16, 1411 kb/s
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_pts",
        data: r#"d8 03 00 00 d8 03 00 00 b4 03 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 ec 02 00 00 a8 03 80 81 00 00 00 00
6d 00 00 00 85 00 14 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00 2f 00 28 00 88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21
08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10
84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84
21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 40 00 00 2f 00 3c 00 88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84
21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42
10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21
08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 40 00 00 00 00 00 00 e0 02 00 01 00 00 00 00 85 00 0a 00 00 10 60 78 75 63 df e3
d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00
2f 00 1e 00 88 23 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08
42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84
21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42
10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21 08 42 10 84 21
08 40 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=10
pts_time=0.010000
dts=10
dts_time=0.010000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=30
pts_time=0.030000
dts=30
dts_time=0.030000
duration=N/A
duration_time=N/A
size=192
pos=596
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=60
pts_time=0.060000
dts=60
dts_time=0.060000
duration=N/A
duration_time=N/A
size=192
pos=792
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=65
pts_time=0.065000
dts=65
dts_time=0.065000
duration=N/A
duration_time=N/A
size=536
pos=1000
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=80
pts_time=0.080000
dts=80
dts_time=0.080000
duration=N/A
duration_time=N/A
size=192
pos=1540
flags=K__
data_hash=MD5:51ac53c65d134b5934a76faec51bac17
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=10
start_time=0.010000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=5
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_pts.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.010000
duration=1.000000
size=1732
bit_rate=13856
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_pts.xmv':
  Duration: 00:00:01.00, start: 0.010000, bitrate: 13 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn, start 0.010000
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_ignored_fields",
        data: r#"34 12 00 00 50 02 00 00 78 56 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 20 02 80 80 00 00 00 00
6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=56
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
filename=xmv_ignored_fields.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=592
bit_rate=4736
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_ignored_fields.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 4 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_shortread",
        data: r#"48 00 00 00 48 00 00 00 24 00 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 00 00 00 00 00 00 00 00 36 00 80 00 00 00 00 00
0b 00 00 00 00 10 60 78 75 63 df e3 d9 22 15 50 55 41 55 05 54 15 50 55"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=N/A
pts_time=N/A
dts=N/A
dts_time=N/A
duration=N/A
duration_time=N/A
size=20
pos=52
flags=__C
data_hash=MD5:705fd20975f289c488568f5b3101d347
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=N/A
start_time=N/A
duration_ts=1000
duration=1.000000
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
filename=xmv_shortread.xmv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=N/A
duration=1.000000
size=72
bit_rate=576
probe_score=100
[/FORMAT]
[stderr]
[xmv @ 0000015260c33100] Packet corrupt (stream = 0, dts = NOPTS).
Input #0, xmv, from 'xmv_shortread.xmv':
  Duration: 00:00:01.00, bitrate: 0 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },
    Fixture {
        name: "xmv_two_audio_data",
        data: r#"90 03 00 00 90 03 00 00 54 03 00 00 78 6f 62 58 04 00 00 00 40 01 00 00 f0 00 00 00 e8 03 00 00 02 00 00 00 01 00 02 00 44 ac 00 00 10 00 00 00
01 00 01 00 40 1f 00 00 08 00 00 00 00 00 00 00 28 02 80 80 00 00 00 00 90 00 00 00 00 00 00 00 6d 00 00 00 85 00 00 00 00 10 60 78 75 63 df e3
d9 22 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15
50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54
15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05
54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55
05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41
55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55
41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50
55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 05 54 15 50 55 41 55 00 00 00
9b c0 e5 0a 2f 54 79 9e c3 e8 0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88 ad d2 f7 1c 41 66
8b b0 d5 fa 1f 44 69 8e b3 d8 fd 22 47 6c 91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06 2b 50 75 9a bf e4 09 2e 53 78 9d c2 e7 0c 31 56
7b a0 c5 ea 0f 34 59 7e a3 c8 ed 12 37 5c 81 a6 cb f0 15 3a 5f 84 a9 ce f3 18 3d 62 87 ac d1 f6 1b 40 65 8a af d4 f9 1e 43 68 8d b2 d7 fc 21 46
0d 32 57 7c a1 c6 eb 10 35 5a 7f a4 c9 ee 13 38 5d 82 a7 cc f1 16 3b 60 85 aa cf f4 19 3e 63 88 ad d2 f7 1c 41 66 8b b0 d5 fa 1f 44 69 8e b3 d8
fd 22 47 6c 91 b6 db 00 25 4a 6f 94 b9 de 03 28 4d 72 97 bc e1 06 2b 50 75 9a bf e4 09 2e 53 78 9d c2 e7 0c 31 56 7b a0 c5 ea 0f 34 59 7e a3 c8
ed 12 37 5c 81 a6 cb f0 15 3a 5f 84 a9 ce f3 18 3d 62 87 ac d1 f6 1b 40 65 8a af d4 f9 1e 43 68 8d b2 d7 fc 21 46 6b 90 b5 da ff 24 49 6e 93 b8"#,
        reference: r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=536
pos=88
flags=K__
data_hash=MD5:d4f77743ed2e13b662d021dc39d815e2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=36
duration_time=0.000816
size=144
pos=624
flags=K__
data_hash=MD5:f41e9cc5a6a945d1316bcd132b6dd831
[/PACKET]
[PACKET]
codec_type=audio
stream_index=2
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=144
duration_time=0.018000
size=144
pos=768
flags=K__
data_hash=MD5:82299e755a875dfe730daff33f049990
[/PACKET]
[STREAM]
index=0
codec_name=wmv2
codec_long_name=Windows Media Video 8
profile=unknown
level=-99
codec_type=video
codec_tag_string=2VMW
codec_tag=0x574d5632
width=320
height=240
coded_width=320
coded_height=240
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=1000/1
avg_frame_rate=0/0
time_base=1/1000
start_pts=0
start_time=0.000000
duration_ts=1000
duration=1.000000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=N/A
nb_read_frames=N/A
nb_read_packets=1
extradata_size=4
extradata_hash=MD5:2871fa624b8e026cbb464cd6dc334109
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
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=44100
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/44100
start_pts=0
start_time=0.000000
duration_ts=44100
duration=1.000000
bit_rate=1411200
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
index=2
codec_name=pcm_u8
codec_long_name=PCM unsigned 8-bit
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=u8
sample_rate=8000
channels=1
channel_layout=unknown
bits_per_sample=8
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/8000
start_pts=0
start_time=0.000000
duration_ts=8000
duration=1.000000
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
filename=xmv_two_audio_data.xmv
nb_streams=3
nb_programs=0
nb_stream_groups=0
format_name=xmv
format_long_name=Microsoft XMV
start_time=0.000000
duration=1.000000
size=912
bit_rate=7296
probe_score=100
[/FORMAT]
[stderr]
Input #0, xmv, from 'xmv_two_audio_data.xmv':
  Duration: 00:00:01.00, start: 0.000000, bitrate: 7 kb/s
  Stream #0:0: Video: wmv2 (2VMW / 0x574D5632), yuv420p, 320x240, 1k tbr, 1k tbn
  Stream #0:1: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 44100 Hz, 2 channels, s16, 1411 kb/s
  Stream #0:2: Audio: pcm_u8 ([1][0][0][0] / 0x0001), 8000 Hz, 1 channels, u8, 64 kb/s
[rc=0]
"#,
        probe: 100,
        header_error: None,
        end: Some(AVERROR_EOF),
        ffprobe_ok: true,
        probe_score: Some(100),
        local_streams: None,
        local_packets: None,
    },

];

#[test]
fn oracle_xmv_demux() {
    for f in FIXTURES {
        let data = hex(f.data);
        let r = Reference::parse(f.reference);
        let mut demux = XmvDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "xmv", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Microsoft XMV", "{}: long name", f.name);
        if f.ffprobe_ok {
            assert_eq!(r.format_field("format_name"), Some("xmv"), "{}: ref format", f.name);
            assert_eq!(r.format_field("format_long_name"), Some("Microsoft XMV"), "{}: ref long", f.name);
            if let Some(ps) = f.probe_score {
                assert_eq!(r.format_field("probe_score"), Some(ps.to_string().as_str()), "{}: probe score", f.name);
            }
        }

        // ---- drain packets
        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(Some(end), f.end, "{}: end", f.name);

        if !f.ffprobe_ok {
            // Local-only fixture (ffprobe exited 1): the demuxer still has to
            // produce the streams/packets the C logic dictates.
            assert_eq!(ctx.streams.len(), f.local_streams.unwrap(), "{}: stream count", f.name);
            assert_eq!(packets.len(), f.local_packets.unwrap(), "{}: packet count", f.name);
            continue;
        }

        // ---- packets vs ffprobe
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt (ffprobe {:?})", f.name, rp.flags
            );
            if rp.codec_type == "video" {
                // Demuxer-owned: pts, duration 0, dts NOPTS, key flag.
                assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
                assert_eq!(p.duration, rp.duration.unwrap_or(0), "{}: pkt {idx} duration", f.name);
                assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                assert_eq!(
                    p.flags & pkt_flag::KEY != 0,
                    rp.flags.contains('K'),
                    "{}: pkt {idx} key (ffprobe {:?})", f.name, rp.flags
                );
            } else {
                // Audio: demux.c interpolates pts/dts/duration and adds KEY.
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
                assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
                assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key", f.name);
            }
            assert_eq!(
                p.time_base,
                ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt {idx} time base", f.name
            );
        }

        // ---- streams vs ffprobe (created lazily during the packet loop)
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            let name = r.stream_field(i, "codec_name").unwrap();
            assert_eq!(st.codecpar.codec_id, codec_id_for_name(name), "{}: stream {i} codec", f.name);
            let ctype = r.stream_field(i, "codec_type").unwrap();
            let want_type = if ctype == "video" { AVMEDIA_TYPE_VIDEO } else { AVMEDIA_TYPE_AUDIO };
            assert_eq!(st.codecpar.codec_type, want_type, "{}: stream {i} type", f.name);
            let tag = r.stream_field(i, "codec_tag").unwrap();
            assert_eq!(st.codecpar.codec_tag, tag_from_ref(tag), "{}: stream {i} tag", f.name);
            assert_eq!(st.time_base, r.time_base(i), "{}: stream {i} tb", f.name);
            if ctype == "video" {
                assert_eq!(st.codecpar.width.to_string(), r.stream_field(i, "width").unwrap(), "{}: stream {i} width", f.name);
                assert_eq!(st.codecpar.height.to_string(), r.stream_field(i, "height").unwrap(), "{}: stream {i} height", f.name);
                assert_eq!(st.duration, r.stream_i64(i, "duration_ts").unwrap(), "{}: stream {i} duration", f.name);
                match r.stream_field(i, "extradata_size") {
                    Some(size) => {
                        assert_eq!(st.codecpar.extradata.len() as i64, size.parse::<i64>().unwrap(), "{}: stream {i} extradata size", f.name);
                        let hash = r.stream_field(i, "extradata_hash").unwrap().strip_prefix("MD5:").unwrap();
                        assert_eq!(md5_hex(&st.codecpar.extradata), hash, "{}: stream {i} extradata hash", f.name);
                    }
                    None => assert!(st.codecpar.extradata.is_empty(), "{}: stream {i} no extradata", f.name),
                }
            } else {
                assert_eq!(st.codecpar.sample_rate.to_string(), r.stream_field(i, "sample_rate").unwrap(), "{}: stream {i} rate", f.name);
                assert_eq!(st.codecpar.ch_layout.nb_channels.to_string(), r.stream_field(i, "channels").unwrap(), "{}: stream {i} channels", f.name);
                assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: stream {i} layout mask", f.name);
                assert_eq!(st.codecpar.bits_per_coded_sample.to_string(), r.stream_field(i, "bits_per_sample").unwrap(), "{}: stream {i} bits", f.name);
                assert_eq!(st.codecpar.bit_rate.to_string(), r.stream_field(i, "bit_rate").unwrap(), "{}: stream {i} bit rate", f.name);
                // duration is overwritten by avformat_find_stream_info.
            }
        }
    }
}

#[test]
fn xmv_adpcm51_local() {
    // ffprobe exits 1 (the ADPCM IMA Xbox decoder rejects 6 channels), but
    // the demuxer itself succeeds: the 5.1 ADPCM flag is only a warning.
    let f = FIXTURES.iter().find(|f| f.name == "xmv_adpcm51").unwrap();
    let data = hex(f.data);
    let mut demux = XmvDemuxer::new();
    assert_eq!(demux.probe(&data), 100);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    assert_eq!(end, AVERROR_EOF);
    assert_eq!(ctx.streams.len(), 2);
    let vst = &ctx.streams[0];
    assert_eq!(vst.codecpar.codec_id, AV_CODEC_ID_WMV2);
    assert_eq!(vst.codecpar.codec_tag, 0x574D_5632);
    assert_eq!(vst.codecpar.width, 320);
    assert_eq!(vst.codecpar.height, 240);
    assert_eq!(vst.time_base, AVRational::new(1, 1000));
    assert_eq!(vst.duration, 1000);
    let ast = &ctx.streams[1];
    assert_eq!(ast.codecpar.codec_id, AV_CODEC_ID_ADPCM_IMA_XBOX);
    assert_eq!(ast.codecpar.codec_tag, 0x0069);
    assert_eq!(ast.codecpar.sample_rate, 48000);
    assert_eq!(ast.codecpar.ch_layout.nb_channels, 6);
    assert_eq!(ast.codecpar.ch_layout.mask, 0);
    assert_eq!(ast.codecpar.bits_per_coded_sample, 4);
    assert_eq!(ast.codecpar.bit_rate, 4 * 48000 * 6);
    assert_eq!(ast.codecpar.block_align, 36 * 6);
    assert_eq!(ast.time_base, AVRational::new(1, 48000));
    assert_eq!(ast.duration, 1000);
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].stream_index, 0);
    assert_eq!(packets[1].stream_index, 1);
}
