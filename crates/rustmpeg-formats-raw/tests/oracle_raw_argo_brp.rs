//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! Argonaut Games BRP demuxer ported from release/9.1
//! `libavformat/argo_brp.c` (`ff_argo_brp_demuxer`).
//!
//! Fixture bytes are embedded as hex below; the reference is live
//! `ffprobe -show_format -show_streams -show_packets -show_data_hash md5`
//! (walked from `PATH`, skipping rustmpeg shadow builds whose `-version`
//! mentions "rustmpeg"). Every fixture is demuxed by the Rust port and
//! compared field by field against that reference: stream fields, packet
//! list, packet positions, payload md5 and the demuxer's terminating error.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * BRP sets `pts` (ms for BVID/MASK/unknown, rescaled samples for BASF),
//!   `duration` and `pos`; `dts` is left unset (demux.c fills it), so the
//!   raw value is asserted as `AV_NOPTS_VALUE`.
//! * `compute_pkt_fields()` sets `AV_PKT_FLAG_KEY` for DATA streams and
//!   intra-only codecs (adpcm_argo), so ffprobe prints `K__` even though the
//!   demuxer returns flags 0; the demuxer-level flags are asserted as 0.
//! * `r_frame_rate`, `avg_frame_rate`, `pix_fmt`, `start_pts` and the format
//!   `start_time`/`duration` are `avformat_find_stream_info()` deductions,
//!   not demuxer-owned; they are not compared.
//!
//! There is no BRP muxer in FFmpeg 9.1, so there is no byte-identical mux
//! check.
//!
//! Edge cases covered:
//! * `brp_basf_late`: the first BASF block is at index 10, beyond
//!   `BRP_BASF_LOOKAHEAD`. `read_header` succeeds (goto done) but the BASF
//!   stream parameters stay zero-filled; ffprobe then fails to open the
//!   adpcm_argo decoder (rc 1) while the Rust demuxer returns 10 video
//!   packets and then `AVERROR_INVALIDDATA` on the attribute check.
//! * `err_basf_attr` / `err_pkt_stream` / `err_trunc`: header parses, a
//!   mid-stream `read_packet` returns `AVERROR_INVALIDDATA`; ffprobe stops
//!   reading packets and exits 0.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_ARGO, AV_CODEC_ID_ARGO, AV_CODEC_ID_NONE, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::argo_brp::{ArgoBrpDemuxer, probe_bytes};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16P;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational,
};

struct Fixture {
    name: &'static str,
    hex: &'static str,
    probe: i32,
    /// `read_header` error (None = the header parses).
    header_error: Option<i32>,
    /// Error of the first `read_packet` after the last returned packet.
    end: i32,
    /// ffprobe exit code.
    ffprobe_rc: i32,
    /// ffprobe was invoked with `-f argo_brp` (probe score not comparable).
    forced: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "brp_vid",
        hex: concat!(
            "42 52 50 50 01 00 00 00 a0 86 01 00 42 56 49 44 00 00 00 00 e8 03 00 00 a0 86 01 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00 10 1d 2a 37 00 00 ",
            "00 00 f4 01 00 00 04 00 00 00 20 2d 3a 47 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "brp_asf",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 00 36 00 ",
            "00 00 02 00 00 00 20 00 00 00 00 00 00 00 22 56 ff ff 0d 00 00 00 30 3d 4a 57 64 71 7e 8b 98 a5 b2 ",
            "bf cc d9 e6 f3 00 0d 1a 27 34 41 4e 5b 68 75 82 8f 9c a9 b6 c3 d0 dd ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "brp_vid_asf",
        hex: concat!(
            "42 52 50 50 02 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 a0 86 01 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 42 41 53 46 01 00 00 00 e8 03 00 00 00 00 00 00 18 00 ",
            "00 00 41 53 46 00 01 00 01 00 01 00 00 00 18 00 00 00 61 75 64 69 6f 00 00 00 00 00 00 00 00 00 00 ",
            "00 04 00 00 00 40 4d 5a 67 01 00 00 00 00 00 00 00 25 00 00 00 01 00 00 00 20 00 00 00 00 00 00 00 ",
            "44 ac ff ff 0d 00 00 00 50 5d 6a 77 84 91 9e ab b8 c5 d2 df ec f9 06 13 20 ff ff ff ff ff ff ff ff ",
            "ff ff ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "brp_mask",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 4d 41 53 4b 00 00 00 00 e8 03 00 00 00 00 00 00 0c 00 00 00 03 ",
            "00 00 00 10 00 00 00 10 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00 60 6d 7a 87 ff ff ff ff ff ff ",
            "ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "brp_unknown",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 58 58 58 58 00 00 00 00 e8 03 00 00 00 00 00 00 06 00 00 00 70 ",
            "7d 8a 97 a4 b1 00 00 00 00 00 00 00 00 04 00 00 00 80 8d 9a a7 ff ff ff ff ff ff ff ff ff ff ff ff ",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "brp_asf_stereo",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 00 58 00 ",
            "00 00 02 00 00 00 20 00 00 00 00 00 00 00 44 ac ff ff 0f 00 00 00 90 9d aa b7 c4 d1 de eb f8 05 12 ",
            "1f 2c 39 46 53 60 6d 7a 87 94 a1 ae bb c8 d5 e2 ef fc 09 16 23 30 3d 4a 57 64 71 7e 8b 98 a5 b2 bf ",
            "cc d9 e6 f3 00 0d 1a 27 34 41 4e 5b 68 75 82 8f 9c a9 b6 c3 d0 dd ea f7 ff ff ff ff ff ff ff ff ff ",
            "ff ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "brp_basf_late",
        hex: concat!(
            "42 52 50 50 02 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 a0 86 01 00 10 00 00 00 0b ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 42 41 53 46 01 00 00 00 e8 03 00 00 00 00 00 00 18 00 ",
            "00 00 41 53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 ",
            "00 02 00 00 00 a0 ad 00 00 00 00 64 00 00 00 02 00 00 00 a1 ae 00 00 00 00 c8 00 00 00 02 00 00 00 ",
            "a2 af 00 00 00 00 2c 01 00 00 02 00 00 00 a3 b0 00 00 00 00 90 01 00 00 02 00 00 00 a4 b1 00 00 00 ",
            "00 f4 01 00 00 02 00 00 00 a5 b2 00 00 00 00 58 02 00 00 02 00 00 00 a6 b3 00 00 00 00 bc 02 00 00 ",
            "02 00 00 00 a7 b4 00 00 00 00 20 03 00 00 02 00 00 00 a8 b5 00 00 00 00 84 03 00 00 02 00 00 00 a9 ",
            "b6 01 00 00 00 00 00 00 00 25 00 00 00 01 00 00 00 20 00 00 00 00 00 00 00 22 56 ff ff 0d 00 00 00 ",
            "bb c8 d5 e2 ef fc 09 16 23 30 3d 4a 57 64 71 7e 8b ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "brp_nostreams",
        hex: "42 52 50 50 00 00 00 00 00 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "err_magic",
        hex: concat!(
            "42 52 50 58 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: true,
    },
    Fixture {
        name: "err_streams",
        hex: "42 52 50 50 21 00 00 00 00 00 00 00",
        probe: 51,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_id",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 01 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_zero_frames",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 00 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_width",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 00 00 01 00 c8 00 00 00 08 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_height",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 00 00 01 00 08 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_depth",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 19 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_depth7",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 07 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_two_basf",
        hex: concat!(
            "42 52 50 50 02 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 42 41 53 46 01 00 00 00 e8 03 ",
            "00 00 00 00 00 00 18 00 00 00 41 53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 ",
            "00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_magic",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 58 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_chunks",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 00 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_offset",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 14 00 00 00 74 65 73 74 00 00 00 00 ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_bvid_extra_size",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 0f 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_extra_size",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 17 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_samples",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 00 36 00 ",
            "00 00 02 00 00 00 1f 00 00 00 00 00 00 00 22 56 ff ff 0d 00 00 00 c0 cd da e7 f4 01 0e 1b 28 35 42 ",
            "4f 5c 69 76 83 90 9d aa b7 c4 d1 de eb f8 05 12 1f 2c 39 46 53 60 6d ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_flags",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 00 36 00 ",
            "00 00 02 00 00 00 20 00 00 00 00 00 00 00 22 56 ff ff 00 00 00 00 c0 cd da e7 f4 01 0e 1b 28 35 42 ",
            "4f 5c 69 76 83 90 9d aa b7 c4 d1 de eb f8 05 12 1f 2c 39 46 53 60 6d ff ff ff ff ff ff ff ff ff ff ",
            "ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_short_block",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 00 0a 00 ",
            "00 00 c0 cd da e7 f4 01 0e 1b 28 35 ff ff ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
    Fixture {
        name: "err_basf_attr",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 41 53 46 00 00 00 00 e8 03 00 00 00 00 00 00 18 00 00 00 41 ",
            "53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00 00 00 00 00 00 00 00 00 25 00 ",
            "00 00 01 00 00 00 20 00 00 00 00 00 00 00 22 56 ff ff 0d 00 00 00 c0 cd da e7 f4 01 0e 1b 28 35 42 ",
            "4f 5c 69 76 83 90 00 00 00 00 11 00 00 00 25 00 00 00 01 00 00 00 20 00 00 00 00 00 00 00 11 2b ff ",
            "ff 0d 00 00 00 c1 ce db e8 f5 02 0f 1c 29 36 43 50 5d 6a 77 84 91 ff ff ff ff ff ff ff ff ff ff ff ",
            "ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "err_pkt_stream",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 fe ff ff ff 00 00 00 00 04 00 00 00 d0 dd ea f7 ff ff ",
            "ff ff ff ff ff ff ff ff ff ff",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "err_trunc",
        hex: concat!(
            "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00 02 ",
            "00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 00 00 00 00 00 00 00 00 64 00 00 00 d0 dd ea",
        ),
        probe: 51,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        ffprobe_rc: 0,
        forced: false,
    },
    Fixture {
        name: "err_short",
        hex: "42 52 50 50 01 00 00 00 00 00 00 00 42 56 49 44 00 00 00 00 e8 03",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
        ffprobe_rc: 1,
        forced: false,
    },
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn from_hex(hex: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in hex.split_whitespace() {
        out.push(
            u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")),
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

/// Walk `PATH` for `ffprobe`, skipping rustmpeg shadow builds (whose
/// `-version` mentions "rustmpeg").
fn find_ffprobe() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                    let s = String::from_utf8_lossy(&out.stdout);
                    if !s.contains("rustmpeg") {
                        return Some(candidate);
                    }
                }
            }
        }
    }
    None
}

fn tmpdir() -> PathBuf {
    let base = std::env::var_os("TEMP")
        .or_else(|| std::env::var_os("TMP"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let d = base.join(format!("rustmpeg_argo_brp_{}_{}", std::process::id(), nanos));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    size: usize,
    pos: Option<i64>,
    duration: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

#[derive(Debug, Default)]
struct FfprobeOut {
    streams: Vec<Vec<(String, String)>>,
    packets: Vec<RefPacket>,
    format: Vec<(String, String)>,
    rc: i32,
}

/// Parse ffprobe `-show_format -show_streams -show_packets -show_data_hash
/// md5` stdout.
fn parse_ffprobe(text: &str) -> (Vec<Vec<(String, String)>>, Vec<RefPacket>, Vec<(String, String)>) {
    let mut streams: Vec<Vec<(String, String)>> = Vec::new();
    let mut packets: Vec<RefPacket> = Vec::new();
    let mut format: Vec<(String, String)> = Vec::new();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
        SideData,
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
                packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            "[SIDE_DATA]" => mode = Mode::SideData,
            "[/SIDE_DATA]" => mode = Mode::Packet,
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string)
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => format.push((k.to_string(), v.to_string())),
                        _ => {}
                    }
                }
            }
        }
    }
    (streams, packets, format)
}

fn stream_field<'a>(streams: &'a [Vec<(String, String)>], idx: usize, key: &str) -> Option<&'a str> {
    streams
        .get(idx)?
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn stream_i64(streams: &[Vec<(String, String)>], idx: usize, key: &str) -> Option<i64> {
    stream_field(streams, idx, key).and_then(parse_num)
}

fn format_field<'a>(format: &'a [(String, String)], key: &str) -> Option<&'a str> {
    format
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "argo" => AV_CODEC_ID_ARGO,
        "adpcm_argo" => AV_CODEC_ID_ADPCM_ARGO,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

/// Write `data` to `<tmp>/<name>.brp` and run ffprobe on it.
fn run_ffprobe(ffprobe: &Path, tmp: &Path, name: &str, data: &[u8], forced: bool) -> FfprobeOut {
    let path = tmp.join(format!("{name}.brp"));
    std::fs::write(&path, data).unwrap_or_else(|e| panic!("{name}: write: {e}"));
    let mut cmd = Command::new(ffprobe);
    cmd.args([
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-show_packets",
        "-show_data_hash",
        "md5",
    ]);
    if forced {
        cmd.arg("-f").arg("argo_brp");
    }
    cmd.arg(&path);
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("{name}: ffprobe: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let rc = out.status.code().unwrap_or(-1);
    let (streams, packets, format) = parse_ffprobe(&stdout);
    FfprobeOut {
        streams,
        packets,
        format,
        rc,
    }
}

/// Compare the demuxer-owned stream fields against the ffprobe reference.
fn verify_streams(name: &str, ctx: &AVFormatContext, out: &FfprobeOut) {
    assert_eq!(
        ctx.streams.len(),
        out.streams.len(),
        "{name}: stream count"
    );
    for (i, st) in ctx.streams.iter().enumerate() {
        let codec_name = stream_field(&out.streams, i, "codec_name")
            .unwrap_or_else(|| panic!("{name}: stream {i} codec_name"));
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(codec_name),
            "{name}: stream {i} codec"
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{name}: stream {i} codec tag");
        assert!(
            st.codecpar.extradata.is_empty(),
            "{name}: stream {i} extradata"
        );
        assert_eq!(st.pts_wrap_bits, 64, "{name}: stream {i} wrap bits");

        let tb = stream_field(&out.streams, i, "time_base")
            .unwrap_or_else(|| panic!("{name}: stream {i} time_base"));
        let (n, d) = tb.split_once('/').unwrap_or_else(|| panic!("{name}: {tb}"));
        assert_eq!(
            st.time_base,
            AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
            "{name}: stream {i} time base"
        );
        assert_eq!(
            st.duration,
            stream_i64(&out.streams, i, "duration_ts").unwrap_or(AV_NOPTS_VALUE),
            "{name}: stream {i} duration"
        );
        // ffprobe prints N/A for nb_frames == 0 / bit_rate == 0.
        assert_eq!(
            st.nb_frames,
            stream_i64(&out.streams, i, "nb_frames").unwrap_or(0),
            "{name}: stream {i} nb_frames"
        );
        assert_eq!(
            st.codecpar.bit_rate,
            stream_i64(&out.streams, i, "bit_rate").unwrap_or(0),
            "{name}: stream {i} bit rate"
        );

        let codec_type = stream_field(&out.streams, i, "codec_type")
            .unwrap_or_else(|| panic!("{name}: stream {i} codec_type"));
        match codec_type {
            "video" => {
                assert_eq!(
                    st.codecpar.codec_type,
                    AVMEDIA_TYPE_VIDEO,
                    "{name}: stream {i} type"
                );
                assert_eq!(
                    i64::from(st.codecpar.width),
                    stream_i64(&out.streams, i, "width").unwrap(),
                    "{name}: stream {i} width"
                );
                assert_eq!(
                    i64::from(st.codecpar.height),
                    stream_i64(&out.streams, i, "height").unwrap(),
                    "{name}: stream {i} height"
                );
                // start_time is a find_stream_info deduction for video.
                assert_eq!(
                    st.start_time, AV_NOPTS_VALUE,
                    "{name}: stream {i} start"
                );
            }
            "audio" => {
                assert_eq!(
                    st.codecpar.codec_type,
                    AVMEDIA_TYPE_AUDIO,
                    "{name}: stream {i} type"
                );
                assert_eq!(
                    st.codecpar.format, AV_SAMPLE_FMT_S16P,
                    "{name}: stream {i} sample fmt"
                );
                assert_eq!(
                    st.codecpar.sample_rate,
                    stream_i64(&out.streams, i, "sample_rate").unwrap() as i32,
                    "{name}: stream {i} sample rate"
                );
                assert_eq!(
                    i64::from(st.codecpar.ch_layout.nb_channels),
                    stream_i64(&out.streams, i, "channels").unwrap(),
                    "{name}: stream {i} channels"
                );
                // ffprobe 9.1 no longer prints `block_align` (the field is
                // absent from fftools/ffprobe.c after the AVTextFormat
                // refactor), so it cannot be oracle-compared. Assert the ASF
                // formula instead: ff_argo_asf_fill_stream() rejects
                // num_samples != 32, hence block_align = ch + (32/2)*ch = 17*ch.
                assert_eq!(
                    st.codecpar.block_align,
                    17 * st.codecpar.ch_layout.nb_channels,
                    "{name}: stream {i} block align"
                );
                assert_eq!(
                    st.codecpar.bits_per_coded_sample,
                    stream_i64(&out.streams, i, "bits_per_sample").unwrap() as i32,
                    "{name}: stream {i} bits"
                );
                // BASF start_time = av_rescale_rnd(first block start_ms, rate, 1000, UP);
                // every BASF fixture starts at ms 0.
                assert_eq!(st.start_time, 0, "{name}: stream {i} start");
            }
            "data" => {
                assert_eq!(
                    st.codecpar.codec_type,
                    AVMEDIA_TYPE_DATA,
                    "{name}: stream {i} type"
                );
                assert_eq!(
                    st.start_time, AV_NOPTS_VALUE,
                    "{name}: stream {i} start"
                );
            }
            "unknown" => {
                assert_eq!(
                    st.codecpar.codec_type,
                    AVMEDIA_TYPE_UNKNOWN,
                    "{name}: stream {i} type"
                );
                assert_eq!(
                    st.start_time, AV_NOPTS_VALUE,
                    "{name}: stream {i} start"
                );
            }
            other => panic!("{name}: stream {i} unmapped codec_type {other}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_argo_brp_demux() {
    let ffprobe = find_ffprobe();
    let tmp = tmpdir();

    for f in FIXTURES {
        let data = from_hex(f.hex);
        let mut demux = ArgoBrpDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe_bytes", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                if let Some(ffprobe) = &ffprobe {
                    let out = run_ffprobe(ffprobe, &tmp, f.name, &data, f.forced);
                    assert_eq!(out.rc, f.ffprobe_rc, "{}: ffprobe rc", f.name);
                }
                continue;
            }
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
        }

        assert_eq!(ctx.format_name, "argo_brp", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name,
            "Argonaut Games BRP",
            "{}: format long name",
            f.name
        );

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end error", f.name);

        if let Some(ffprobe) = &ffprobe {
            let out = run_ffprobe(ffprobe, &tmp, f.name, &data, f.forced);
            assert_eq!(out.rc, f.ffprobe_rc, "{}: ffprobe rc", f.name);
            if f.ffprobe_rc == 0 {
                assert_eq!(
                    format_field(&out.format, "format_name"),
                    Some("argo_brp"),
                    "{}: ffprobe format name",
                    f.name
                );
                assert_eq!(
                    format_field(&out.format, "format_long_name"),
                    Some("Argonaut Games BRP"),
                    "{}: ffprobe format long name",
                    f.name
                );
                assert_eq!(
                    format_field(&out.format, "nb_streams")
                        .and_then(|v| v.parse::<i64>().ok()),
                    Some(ctx.streams.len() as i64),
                    "{}: ffprobe nb_streams",
                    f.name
                );
                if !f.forced {
                    assert_eq!(
                        format_field(&out.format, "probe_score")
                            .and_then(|v| v.parse::<i32>().ok()),
                        Some(f.probe),
                        "{}: ffprobe probe score",
                        f.name
                    );
                }

                verify_streams(f.name, &ctx, &out);

                assert_eq!(
                    packets.len(),
                    out.packets.len(),
                    "{}: packet count",
                    f.name
                );
                for (idx, (p, rp)) in packets.iter().zip(&out.packets).enumerate() {
                    assert_eq!(
                        p.stream_index, rp.stream_index,
                        "{}: pkt {idx} stream index",
                        f.name
                    );
                    assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
                    assert_eq!(
                        p.pos,
                        rp.pos.unwrap_or(-1),
                        "{}: pkt {idx} pos",
                        f.name
                    );
                    assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
                    // demux.c fills dts from pts; the demuxer leaves it unset.
                    assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                    assert_eq!(
                        p.duration,
                        rp.duration.unwrap_or(0),
                        "{}: pkt {idx} duration",
                        f.name
                    );
                    // compute_pkt_fields() adds KEY for DATA / intra-only codecs.
                    assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
                    assert_eq!(
                        p.time_base,
                        ctx.streams[p.stream_index as usize].time_base,
                        "{}: pkt {idx} time base",
                        f.name
                    );
                    if let Some(hash) = &rp.data_hash {
                        assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
                    }
                }
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

/// `brp_basf_late`: the BASF block sits at index 10, past the lookahead.
/// `read_header` succeeds without filling the BASF stream; the first BASF
/// `read_packet` then fails the chunk-attribute check against the
/// zero-filled `basf.ckhdr`.
#[test]
fn argo_brp_basf_late() {
    let f = FIXTURES
        .iter()
        .find(|f| f.name == "brp_basf_late")
        .unwrap();
    let data = from_hex(f.hex);
    let mut demux = ArgoBrpDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();

    assert_eq!(ctx.streams.len(), 2);
    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_ARGO);
    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_ADPCM_ARGO);
    // fill_stream() was never called: everything stays at the 1/1000 default.
    assert_eq!(a.codecpar.sample_rate, 0);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 0);
    assert_eq!(a.time_base, AVRational::new(1, 1000));
    assert_eq!(a.nb_frames, 1); // num_chunks

    let mut n = 0usize;
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                assert_eq!(p.stream_index, 0);
                n += 1;
            }
            Err(e) => break e,
        }
    };
    assert_eq!(n, 10, "10 video packets before the BASF block");
    assert_eq!(end, AVERROR_INVALIDDATA);
}

/// Pure-Rust checks that do not need ffprobe: probe edge cases, header
/// parsing and the demuxer state machine on the video-only fixture.
#[test]
fn argo_brp_probe_and_parse() {
    // probe: zero-padded AV_RL32, AVPROBE_SCORE_EXTENSION + 1.
    assert_eq!(probe_bytes(b"BRPP"), 51);
    assert_eq!(probe_bytes(b"BRPX"), 0);
    assert_eq!(probe_bytes(b""), 0);
    assert_eq!(probe_bytes(b"B"), 0);
    assert_eq!(probe_bytes(b"BRP"), 0);

    let f = FIXTURES.iter().find(|f| f.name == "brp_vid").unwrap();
    let data = from_hex(f.hex);
    let mut demux = ArgoBrpDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ARGO);
    assert_eq!(st.codecpar.width, 320);
    assert_eq!(st.codecpar.height, 200);
    assert_eq!(st.codecpar.bits_per_coded_sample, 8);
    assert_eq!(st.nb_frames, 2);
    assert_eq!(st.duration, 1000);
    assert_eq!(st.time_base, AVRational::new(1, 1000));
    assert_eq!(st.codecpar.bit_rate, 800000);

    let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p0.pos, 60);
    assert_eq!(p0.pts, 0);
    assert_eq!(p0.duration, 500);
    assert_eq!(p0.data(), &data[60..64]);
    let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p1.pos, 76);
    assert_eq!(p1.pts, 500);
    assert_eq!(p1.duration, 500);
    assert!(
        matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ),
        "expected AVERROR_EOF"
    );
}
