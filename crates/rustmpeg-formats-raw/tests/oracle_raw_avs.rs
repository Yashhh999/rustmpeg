//! Oracle tests for the AVS demuxer port (`libavformat/avs.c`,
//! `ff_avs_demuxer`, FFmpeg release/9.1) — Argonaut Games Creature Shock.
//!
//! Fixtures are hand-assembled from the format logic and embedded as hex
//! below; the matching expectations were captured from real ffprobe 9.1
//! (Gyan full build, libavformat 63.16.100) with
//! `ffprobe -v error -f avs -show_format -show_streams -show_packets
//! -show_data_hash md5`. `oracle_avs_ffprobe` re-runs ffprobe at test time
//! when a system binary is on PATH (walking PATH and skipping any candidate
//! whose `-version` mentions "rustmpeg"), so the oracle stays live.
//!
//! What the demuxer owns vs. what the framework adds:
//! * Video packets: the demuxer sets `stream_index`, `size`, `pos = -1`
//!   (av_new_packet), the KEY flag (sub_type 0) and the payload
//!   `[palette block][video block]`. `pts`/`dts`/`duration` are
//!   `compute_pkt_fields()`-owned (ffprobe interpolates pts = frame * 9000,
//!   duration = 9000 from avg_frame_rate); the raw demuxer leaves them
//!   NOPTS/NOPTS/0.
//! * Audio packets: `ff_voc_get_packet` sets pts/dts (VOC sample count),
//!   duration (`av_get_audio_frame_duration2`), pos and the KEY flag
//!   (`avs_read_audio_packet`). `bit_rate` is the demuxer formula
//!   `sample_rate * channels * bits_per_coded_sample`; ffprobe's
//!   `avformat_find_stream_info` overrides it, so the table stores the
//!   demuxer value.
//! * Stream fields: the demuxer sets codec_type/codec_id/width/height/
//!   bits_per_coded_sample/nb_frames/avg_frame_rate (video) and
//!   sample_rate/channels/time_base/pts_wrap_bits (audio). ffprobe's
//!   r_frame_rate, pix_fmt and bits_per_sample come from the framework.
//! * `audio_voc_bad_codec`: the VOC parser sets `remaining_size` before the
//!   unknown-codec check, so the first read returns AVERROR(EINVAL) and the
//!   second (audio fast path) returns the payload — ffprobe lists the packet
//!   after logging the error (same as the VOC crate's compliance test). The
//!   `retry_einval` flag models that framework retry.
//! * `audio_voc_eof`: a VOC EOF block returns AVERROR_EOF (not EIO), which
//!   terminates the whole AVS demux (upstream quirk).
//! * `truncated`: a short video payload makes `ffio_read_size` return
//!   AVERROR_INVALIDDATA, and `avs_read_video_packet` propagates it `+ 4`.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AVS, AV_CODEC_ID_PCM_U8, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::avs::{probe_bytes, AvsDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

fn parse_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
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

const AUDIO_ONLY_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 02 00 00 00 01 00 10 00 00 02 0c 00 01 04 00 00 83 00 01 02 01 00 10 00 00 02 0c 00 01 04 00 00 83 00 03 04";
const AUDIO_VOC_BAD_CODEC_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 12 00 00 02 0e 00 01 06 00 00 83 05 01 02 03 04";
const AUDIO_VOC_BAD_RATE_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 19 00 00 02 15 00 09 0d 00 00 00 00 00 00 08 01 00 00 00 00 00 00 01";
const AUDIO_VOC_BLOCK9_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 1c 00 00 02 18 00 09 10 00 00 40 1f 00 00 08 01 00 00 00 00 00 00 01 02 03 04";
const AUDIO_VOC_EOF_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 0e 00 00 02 05 00 00 00 01 05 00 07";
const AUDIO_VOC_EXT_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 1a 00 00 02 16 00 08 04 00 00 00 06 00 00 01 06 00 00 83 00 aa bb cc dd";
const AUDIO_VOC_LEN0_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 10 00 00 02 0c 00 01 00 00 00 83 00 aa bb";
const AUDIO_VOC_MIDSTREAM_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 18 00 00 02 14 00 01 04 00 00 83 00 01 02 01 04 00 00 83 04 03 04";
const AUDIO_VOC_SKIPPED_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 2c 00 00 02 28 00 03 02 00 00 00 00 04 01 00 00 00 05 02 00 00 68 69 06 02 00 00 01 00 07 01 00 00 00 01 04 00 00 83 00 01 02";
const BAD_BLOCK_SIZE_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 08 00 00 01 03 00";
const BASIC_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 02 00 00 00 01 00 24 00 00 03 0a 00 aa bb cc dd ee ff 00 01 08 00 01 02 03 04 00 02 0e 00 01 06 00 00 83 00 0a 0b 0c 0d 01 00 1a 00 01 01 08 00 05 06 07 08 00 02 0e 00 01 06 00 00 83 00 0a 0b 0c 0d";
const EMPTY_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 00 00 00 00";
const EOF_ZERO_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 00 00 08 00";
const FPS_ZERO_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 00 00 01 00 00 00 01 00 09 00 00 01 05 00 01";
const GAME_DATA_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 16 00 00 04 07 00 01 02 03 00 05 06 00 04 05 00 01 05 00 06";
const MULTI_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 03 00 00 00 01 00 23 00 00 01 05 00 01 00 02 1a 00 01 12 00 00 83 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 01 00 23 00 00 01 05 00 02 00 02 1a 00 01 12 00 00 83 00 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 01 00 23 00 00 01 05 00 03 00 02 1a 00 01 12 00 00 83 00 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f";
const NB_FRAMES_ZERO_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 00 00 00 00 01 00 09 00 00 01 05 00 01";
const PALETTE_MAX_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 11 03 00 03 08 03 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f 50 51 52 53 54 55 56 57 58 59 5a 5b 5c 5d 5e 5f 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f 80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 ba bb bc bd be bf c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff 00 00 00 00 00 01 05 00 01";
const PALETTE_TOO_BIG_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 0d 03 00 03 09 03 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00";
const TRUNCATED_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 01 00 00 00 01 00 0c 00 00 01 08 00 01 02";
const VIDEO_ONLY_HEX: &str = "77 57 10 00 3e 01 c6 00 08 00 0a 00 03 00 00 00 01 00 0a 00 00 01 06 00 01 02 01 00 0a 00 01 01 06 00 03 04 01 00 0a 00 00 01 06 00 05 06";
const WRONG_DIMS_HEX: &str = "77 57 10 00 40 01 c8 00 08 00 0a 00 01 00 00 00 01 00 09 00 00 01 05 00 01";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StreamExp {
    codec_type: i32,
    codec_id: i32,
    width: Option<i32>,
    height: Option<i32>,
    bps: Option<i32>,
    nb_frames: Option<i64>,
    avg_frame_rate: Option<AVRational>,
    time_base: Option<AVRational>,
    sample_rate: Option<i32>,
    channels: Option<i32>,
    bit_rate: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PktExp {
    stream_index: i32,
    pts: i64,
    dts: i64,
    duration: i64,
    size: usize,
    pos: Option<i64>,
    key: bool,
    corrupt: bool,
    hash: Option<&'static str>,
}

struct Fixture {
    name: &'static str,
    hex: &'static str,
    probe: i32,
    end: i32,
    /// `audio_voc_bad_codec`: the first read returns AVERROR(EINVAL) with
    /// `voc_remaining_size` already set; the framework retries and the next
    /// read returns the payload.
    retry_einval: bool,
    streams: &'static [StreamExp],
    packets: &'static [PktExp],
}

const FIXTURES: &[Fixture] = &[
// audio_only
    Fixture {
        name: "audio_only",
        hex: AUDIO_ONLY_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 2, size: 2, pos: Some(30), key: true, corrupt: false, hash: Some("0cb988d042a7f28dd5fe2b55b3f5ac7a") },
            PktExp { stream_index: 0, pts: 2, dts: 2, duration: 2, size: 2, pos: Some(46), key: true, corrupt: false, hash: Some("c58cea7ef6e89ca39f9401edb12d241d") },
        ],
    },
    // audio_voc_bad_codec
    Fixture {
        name: "audio_voc_bad_codec",
        hex: AUDIO_VOC_BAD_CODEC_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: true,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 0, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 0, size: 4, pos: Some(30), key: true, corrupt: false, hash: Some("08d6c05a21512a79a1dfeb9d2a8f262f") },
        ],
    },
    // audio_voc_bad_rate
    Fixture {
        name: "audio_voc_bad_rate",
        hex: AUDIO_VOC_BAD_RATE_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 0, width: None, height: None, bps: Some(8), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: Some(0), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
        ],
    },
    // audio_voc_block9
    Fixture {
        name: "audio_voc_block9",
        hex: AUDIO_VOC_BLOCK9_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(8), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(64000) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 4, size: 4, pos: Some(40), key: true, corrupt: false, hash: Some("08d6c05a21512a79a1dfeb9d2a8f262f") },
        ],
    },
    // audio_voc_eof
    Fixture {
        name: "audio_voc_eof",
        hex: AUDIO_VOC_EOF_HEX,
        probe: 55,
        end: AVERROR_EOF,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 0, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: Some(0), channels: Some(0), bit_rate: Some(0) },
        ],
        packets: &[
        ],
    },
    // audio_voc_ext
    Fixture {
        name: "audio_voc_ext",
        hex: AUDIO_VOC_EXT_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 4000)), sample_rate: Some(4000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 4, size: 4, pos: Some(38), key: true, corrupt: false, hash: Some("ca6ffbf95b47864fd4e73f2601326304") },
        ],
    },
    // audio_voc_len0
    Fixture {
        name: "audio_voc_len0",
        hex: AUDIO_VOC_LEN0_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 2, size: 2, pos: Some(30), key: true, corrupt: false, hash: Some("58cea1f6b2b06520613e09af90dc1c47") },
        ],
    },
    // audio_voc_midstream
    Fixture {
        name: "audio_voc_midstream",
        hex: AUDIO_VOC_MIDSTREAM_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 2, size: 2, pos: Some(30), key: true, corrupt: false, hash: Some("0cb988d042a7f28dd5fe2b55b3f5ac7a") },
            PktExp { stream_index: 0, pts: 2, dts: 2, duration: 2, size: 2, pos: Some(38), key: true, corrupt: false, hash: Some("c58cea7ef6e89ca39f9401edb12d241d") },
        ],
    },
    // audio_voc_skipped
    Fixture {
        name: "audio_voc_skipped",
        hex: AUDIO_VOC_SKIPPED_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: 0, dts: 0, duration: 2, size: 2, pos: Some(58), key: true, corrupt: false, hash: Some("0cb988d042a7f28dd5fe2b55b3f5ac7a") },
        ],
    },
    // bad_block_size
    Fixture {
        name: "bad_block_size",
        hex: BAD_BLOCK_SIZE_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
        ],
        packets: &[
        ],
    },
    // basic
    Fixture {
        name: "basic",
        hex: BASIC_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(2), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: None, nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 18, pos: None, key: true, corrupt: false, hash: Some("faf7e02535cf93facb9c8493b27520bd") },
            PktExp { stream_index: 1, pts: 0, dts: 0, duration: 4, size: 4, pos: Some(48), key: true, corrupt: false, hash: Some("fc123461286600a20713dbda5546390c") },
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 8, pos: None, key: false, corrupt: false, hash: Some("d2e07c37d2b0fb8d031798d2f2d7aba2") },
            PktExp { stream_index: 1, pts: 4, dts: 4, duration: 4, size: 4, pos: Some(74), key: true, corrupt: false, hash: Some("fc123461286600a20713dbda5546390c") },
        ],
    },
    // empty
    Fixture {
        name: "empty",
        hex: EMPTY_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
        ],
        packets: &[
        ],
    },
    // eof_zero
    Fixture {
        name: "eof_zero",
        hex: EOF_ZERO_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
        ],
        packets: &[
        ],
    },
    // fps_zero
    Fixture {
        name: "fps_zero",
        hex: FPS_ZERO_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(1), avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("3de5b032586aea82f660fc70ad7e15ab") },
        ],
    },
    // game_data
    Fixture {
        name: "game_data",
        hex: GAME_DATA_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(1), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("820876ec3f91e99b247f4cbd70426454") },
        ],
    },
    // multi
    Fixture {
        name: "multi",
        hex: MULTI_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(3), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
            StreamExp { codec_type: 1, codec_id: 283, width: None, height: None, bps: Some(0), nb_frames: None, avg_frame_rate: Some(AVRational::new(0, 1)), time_base: Some(AVRational::new(1, 8000)), sample_rate: Some(8000), channels: Some(1), bit_rate: Some(0) },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("3de5b032586aea82f660fc70ad7e15ab") },
            PktExp { stream_index: 1, pts: 0, dts: 0, duration: 16, size: 16, pos: Some(35), key: true, corrupt: false, hash: Some("1ac1ef01e96caf1be0d329331a4fc2a8") },
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("c3753191be3d2692007d5027b7302ba8") },
            PktExp { stream_index: 1, pts: 16, dts: 16, duration: 16, size: 16, pos: Some(70), key: true, corrupt: false, hash: Some("1bf42e241816ba29ff5f307bb1bc1d16") },
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("e2914caf0d81c92f1fe86615f1e2dbaf") },
            PktExp { stream_index: 1, pts: 32, dts: 32, duration: 16, size: 16, pos: Some(105), key: true, corrupt: false, hash: Some("35ba6d08f0e34c15b9d0b09998960eb6") },
        ],
    },
    // nb_frames_zero
    Fixture {
        name: "nb_frames_zero",
        hex: NB_FRAMES_ZERO_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: None, avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("3de5b032586aea82f660fc70ad7e15ab") },
        ],
    },
    // palette_max
    Fixture {
        name: "palette_max",
        hex: PALETTE_MAX_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(1), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 781, pos: None, key: true, corrupt: false, hash: Some("480b855608faab7b65a98e522bf2234b") },
        ],
    },
    // palette_too_big
    Fixture {
        name: "palette_too_big",
        hex: PALETTE_TOO_BIG_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
        ],
        packets: &[
        ],
    },
    // truncated
    Fixture {
        name: "truncated",
        hex: TRUNCATED_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA.wrapping_add(4),
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(1), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
        ],
    },
    // video_only
    Fixture {
        name: "video_only",
        hex: VIDEO_ONLY_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(318), height: Some(198), bps: Some(8), nb_frames: Some(3), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 6, pos: None, key: true, corrupt: false, hash: Some("fc57d4c525935783c2a8b199a82a2fca") },
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 6, pos: None, key: false, corrupt: false, hash: Some("82551d4f71d6b588ef86bcd8357e6d5d") },
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 6, pos: None, key: true, corrupt: false, hash: Some("8e438d3d2fbacc1bedef415be666835f") },
        ],
    },
    // wrong_dims
    Fixture {
        name: "wrong_dims",
        hex: WRONG_DIMS_HEX,
        probe: 55,
        end: AVERROR_INVALIDDATA,
        retry_einval: false,
        streams: &[
            StreamExp { codec_type: 0, codec_id: 82, width: Some(320), height: Some(200), bps: Some(8), nb_frames: Some(1), avg_frame_rate: Some(AVRational::new(10, 1)), time_base: Some(AVRational::new(1, 90000)), sample_rate: None, channels: None, bit_rate: None },
        ],
        packets: &[
            PktExp { stream_index: 0, pts: -9223372036854775808, dts: -9223372036854775808, duration: 0, size: 5, pos: None, key: true, corrupt: false, hash: Some("3de5b032586aea82f660fc70ad7e15ab") },
        ],
    },
];

fn run_fixture(
    f: &Fixture,
) -> (AvsDemuxer, AVFormatContext, Vec<rustmpeg_util::AVPacket>, i32) {
    let data = parse_hex(f.hex);
    let mut demux = AvsDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    let mut retried = false;
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                // audio_voc_bad_codec: the VOC parser left voc_remaining_size
                // set before returning AVERROR(EINVAL); the framework retries
                // and the next read returns the payload.
                if f.retry_einval && !retried && e == AVERROR_EINVAL {
                    retried = true;
                    continue;
                }
                break e;
            }
        }
    };
    (demux, ctx, packets, end)
}

/// Demuxer-owned fields: probe score, header, streams, packets, end error.
#[test]
fn oracle_avs_demux() {
    for f in FIXTURES {
        let data = parse_hex(f.hex);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe", f.name);
        assert_eq!(
            AvsDemuxer::new().probe(&data),
            f.probe,
            "{}: probe trait",
            f.name
        );
        let (demux, ctx, packets, end) = run_fixture(f);
        assert_eq!(end, f.end, "{}: end error", f.name);
        assert_eq!(ctx.format_name, "avs", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            "Argonaut Games Creature Shock",
            "{}: long name",
            f.name
        );
        assert_eq!(
            ctx.streams.len(),
            f.streams.len(),
            "{}: stream count",
            f.name
        );
        for (i, (st, exp)) in ctx.streams.iter().zip(f.streams).enumerate() {
            assert_eq!(
                st.codecpar.codec_type,
                exp.codec_type,
                "{}: st{i} type",
                f.name
            );
            assert_eq!(
                st.codecpar.codec_id,
                exp.codec_id,
                "{}: st{i} codec",
                f.name
            );
            if let Some(w) = exp.width {
                assert_eq!(st.codecpar.width, w, "{}: st{i} width", f.name);
            }
            if let Some(h) = exp.height {
                assert_eq!(st.codecpar.height, h, "{}: st{i} height", f.name);
            }
            if let Some(b) = exp.bps {
                assert_eq!(
                    st.codecpar.bits_per_coded_sample, b,
                    "{}: st{i} bits_per_coded_sample",
                    f.name
                );
            }
            if let Some(n) = exp.nb_frames {
                assert_eq!(st.nb_frames, n, "{}: st{i} nb_frames", f.name);
            }
            if let Some(r) = exp.avg_frame_rate {
                assert_eq!(
                    st.avg_frame_rate, r,
                    "{}: st{i} avg_frame_rate",
                    f.name
                );
            }
            if let Some(t) = exp.time_base {
                assert_eq!(st.time_base, t, "{}: st{i} time_base", f.name);
            }
            if let Some(sr) = exp.sample_rate {
                assert_eq!(
                    st.codecpar.sample_rate, sr,
                    "{}: st{i} sample_rate",
                    f.name
                );
            }
            if let Some(ch) = exp.channels {
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels, ch,
                    "{}: st{i} channels",
                    f.name
                );
            }
            if let Some(br) = exp.bit_rate {
                assert_eq!(
                    st.codecpar.bit_rate, br,
                    "{}: st{i} bit_rate",
                    f.name
                );
            }
        }
        assert_eq!(
            packets.len(),
            f.packets.len(),
            "{}: packet count",
            f.name
        );
        for (i, (p, exp)) in packets.iter().zip(f.packets).enumerate() {
            assert_eq!(
                p.stream_index, exp.stream_index,
                "{}: pkt{i} stream",
                f.name
            );
            assert_eq!(p.pts, exp.pts, "{}: pkt{i} pts", f.name);
            assert_eq!(p.dts, exp.dts, "{}: pkt{i} dts", f.name);
            assert_eq!(
                p.duration, exp.duration,
                "{}: pkt{i} duration",
                f.name
            );
            assert_eq!(p.size(), exp.size, "{}: pkt{i} size", f.name);
            assert_eq!(p.pos, exp.pos.unwrap_or(-1), "{}: pkt{i} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                exp.key,
                "{}: pkt{i} key",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                exp.corrupt,
                "{}: pkt{i} corrupt",
                f.name
            );
            if let Some(h) = exp.hash {
                assert_eq!(md5_hex(p.data()), h, "{}: pkt{i} data hash", f.name);
            }
            assert_eq!(
                p.time_base,
                ctx.streams[p.stream_index as usize].time_base,
                "{}: pkt{i} time_base",
                f.name
            );
        }
        let _ = demux;
    }
}

/// Locate a system ffprobe. Cargo prepends the workspace `target/debug`
/// directory (which contains this project's own CLI shims) to PATH, so every
/// PATH entry is tried and a candidate whose `-version` mentions "rustmpeg"
/// is skipped. `ORACLE_FFMPEG_DIR` overrides the search directory.
fn oracle_tool(name: &str) -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("ORACLE_FFMPEG_DIR") {
        return Some(std::path::PathBuf::from(dir).join(format!("{name}.exe")));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(filename);
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = std::process::Command::new(&candidate)
                .arg("-version")
                .output()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                if text.contains("version") && !text.contains("rustmpeg") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// One ffprobe `-show_packets` block (default wrapper format).
#[derive(Debug, Default)]
struct RefPacket {
    stream_index: i32,
    size: usize,
    pos: Option<i64>,
    flags: String,
    hash: Option<String>,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

/// Run ffprobe and split its output into packet blocks (starting at
/// `codec_type=`) and stream blocks (starting at `index=`). Packets come
/// first, then streams, then the format section (`filename=`).
fn ffprobe_run(
    path: &std::path::Path,
) -> Option<(Vec<RefPacket>, Vec<Vec<(String, String)>>)> {
    let ffprobe = oracle_tool("ffprobe")?;
    let out = std::process::Command::new(ffprobe)
        .args([
            "-v", "error", "-f", "avs", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
    }
    let mut mode = Mode::None;
    let mut packets = Vec::new();
    let mut streams: Vec<Vec<(String, String)>> = Vec::new();
    let mut cur_pkt: Option<RefPacket> = None;
    let mut cur_stream: Option<Vec<(String, String)>> = None;
    for line in text.lines() {
        if line.starts_with("codec_type=") && mode != Mode::Stream {
            if let Some(p) = cur_pkt.take() {
                packets.push(p);
            }
            cur_pkt = Some(RefPacket::default());
            mode = Mode::Packet;
        } else if line.starts_with("index=") {
            if let Some(p) = cur_pkt.take() {
                packets.push(p);
            }
            if let Some(s) = cur_stream.take() {
                streams.push(s);
            }
            cur_stream = Some(Vec::new());
            mode = Mode::Stream;
        } else if line.starts_with("filename=") {
            if let Some(p) = cur_pkt.take() {
                packets.push(p);
            }
            if let Some(s) = cur_stream.take() {
                streams.push(s);
            }
            mode = Mode::None;
        } else if let Some((k, v)) = line.split_once('=') {
            match mode {
                Mode::Packet => {
                    let p = cur_pkt.as_mut().unwrap();
                    match k {
                        "stream_index" => p.stream_index = v.parse().unwrap(),
                        "size" => p.size = v.parse().unwrap(),
                        "pos" => p.pos = parse_num(v),
                        "flags" => p.flags = v.to_string(),
                        "data_hash" => {
                            p.hash = v.strip_prefix("MD5:").map(str::to_string)
                        }
                        _ => {}
                    }
                }
                Mode::Stream => {
                    cur_stream
                        .as_mut()
                        .unwrap()
                        .push((k.to_string(), v.to_string()));
                }
                Mode::None => {}
            }
        }
    }
    if let Some(p) = cur_pkt.take() {
        packets.push(p);
    }
    if let Some(s) = cur_stream.take() {
        streams.push(s);
    }
    Some((packets, streams))
}

/// Live ffprobe 9.1 oracle: packet list (stream/size/pos/flags/hash) and the
/// demuxer-owned stream fields. Skipped when no system ffprobe is on PATH.
#[test]
fn oracle_avs_ffprobe() {
    let dir = std::env::temp_dir().join(format!("rustmpeg_avs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut ran = 0;
    for f in FIXTURES {
        let data = parse_hex(f.hex);
        let path = dir.join(format!("{}.avs", f.name));
        std::fs::write(&path, &data).unwrap();
        let Some((packets, streams)) = ffprobe_run(&path) else {
            let _ = std::fs::remove_dir_all(&dir);
            eprintln!("no system ffprobe 9.1 on PATH; skipping live oracle");
            return;
        };
        let (_, ctx, mine, _) = run_fixture(f);
        assert_eq!(
            packets.len(),
            mine.len(),
            "{}: ffprobe packet count",
            f.name
        );
        for (i, (rp, p)) in packets.iter().zip(mine.iter()).enumerate() {
            assert_eq!(
                rp.stream_index, p.stream_index,
                "{}: pkt{i} stream",
                f.name
            );
            assert_eq!(rp.size, p.size(), "{}: pkt{i} size", f.name);
            assert_eq!(
                rp.pos.unwrap_or(-1),
                p.pos,
                "{}: pkt{i} pos",
                f.name
            );
            assert_eq!(
                rp.flags.contains('K'),
                p.flags & pkt_flag::KEY != 0,
                "{}: pkt{i} key",
                f.name
            );
            assert_eq!(
                rp.flags.contains('C'),
                p.flags & pkt_flag::CORRUPT != 0,
                "{}: pkt{i} corrupt",
                f.name
            );
            if let (Some(rh), Some(mh)) = (
                &rp.hash,
                f.packets.get(i).and_then(|e| e.hash),
            ) {
                assert_eq!(rh, mh, "{}: pkt{i} data hash", f.name);
            }
        }
        assert_eq!(
            streams.len(),
            ctx.streams.len(),
            "{}: ffprobe streams",
            f.name
        );
        for (i, (rs, st)) in streams.iter().zip(ctx.streams.iter()).enumerate() {
            let get = |k: &str| {
                rs.iter()
                    .find(|(kk, _)| kk == k)
                    .map(|(_, v)| v.as_str())
            };
            let ct = get("codec_type").unwrap();
            let want = if ct == "video" {
                AVMEDIA_TYPE_VIDEO
            } else {
                AVMEDIA_TYPE_AUDIO
            };
            assert_eq!(
                st.codecpar.codec_type, want,
                "{}: st{i} type",
                f.name
            );
            let codec = get("codec_name").unwrap();
            let want_id = if codec == "avs" {
                AV_CODEC_ID_AVS
            } else if codec == "pcm_u8" {
                AV_CODEC_ID_PCM_U8
            } else {
                rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE
            };
            assert_eq!(
                st.codecpar.codec_id, want_id,
                "{}: st{i} codec",
                f.name
            );
            // width/height are not compared: avformat_find_stream_info opens
            // the AVS decoder, which forces the fixed 318x198 size (the
            // demuxer-owned values are the header's, asserted above).
            // Audio streams keep the local AVStream::new default 0/1; ffprobe
            // prints 0/0 (avformat_new_stream zeroes it).
            if ct == "video" {
                let avg = get("avg_frame_rate").unwrap();
                let (n, d) = avg.split_once('/').unwrap();
                assert_eq!(
                    st.avg_frame_rate,
                    AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
                    "{}: st{i} avg_frame_rate",
                    f.name
                );
            } else {
                assert_eq!(
                    st.avg_frame_rate,
                    AVRational::new(0, 1),
                    "{}: st{i} avg_frame_rate",
                    f.name
                );
            }
            let tb = get("time_base").unwrap();
            let (n, d) = tb.split_once('/').unwrap();
            assert_eq!(
                st.time_base,
                AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
                "{}: st{i} time_base",
                f.name
            );
            if let Some(sr) = get("sample_rate").and_then(|v| v.parse::<i32>().ok()) {
                assert_eq!(
                    st.codecpar.sample_rate, sr,
                    "{}: st{i} sample_rate",
                    f.name
                );
            }
            if let Some(ch) = get("channels").and_then(|v| v.parse::<i32>().ok()) {
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels, ch,
                    "{}: st{i} channels",
                    f.name
                );
            }
        }
        ran += 1;
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ran > 0, "no fixtures exercised");
}
