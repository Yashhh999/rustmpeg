//! `libavformat/mpeg.c` + `libavformat/mpeg.h` -- the pure-CPU, self-contained
//! MPEG-PS helpers shared by the MPEG-PS demuxer and the VobSub demuxer
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - the `mpeg.h` constants ([`PACK_START_CODE`] … [`STREAM_TYPE_AUDIO_AC3`]),
//!   [`LPCM_FREQ_TAB`] and [`ff_parse_pes_pts`]
//! - [`check_pes`], [`check_pack_header`], [`mpegps_probe`]
//! - [`find_next_start_code`], [`get_pts`], [`mpegps_psm_parse`]
//! - [`MpegDemuxContext`] (the `psm_es_type` map and the Sofdec/DVD/IMKH
//!   detection flags)
//!
//! # Rust model
//!
//! * [`mpegps_probe`] takes the crate [`ProbeData`](crate::format::ProbeData)
//!   (its `buf` is the exact probe slice; the C `AVProbeData` padding is
//!   modelled by zero-filling reads past the end).
//! * [`check_pes`] / [`check_pack_header`] read up to 10 bytes past the
//!   start code (the C reads into the zero padding); the port zero-fills.
//! * [`find_next_start_code`] / [`get_pts`] / [`mpegps_psm_parse`] take
//!   `&mut AVIOContext<O>` and the `size_ptr` / `header_state` /
//!   `MpegDemuxContext` out-parameters exactly like the C.
//!
//! # Documented skips
//!
//! * The MPEG-PS demuxer state machine (`mpegps_read_header`,
//!   `mpegps_read_pes_header`, `mpegps_read_packet`, `mpegps_read_dts`,
//!   `ff_mpegps_demuxer`) and the whole VobSub demuxer (`vobsub_*`) are
//!   container demuxers and are not ported here.
//! * `av_log` calls are dropped.
//!
//! # Traps
//!
//! * [`check_pes`] computes `pes2` from `p[3]`/`p[4]`/`p[6]` *before* the
//!   `p += 3` / `p += 2` skips, and the `pes1` expression uses `&` on
//!   bytes (not `&&`).
//! * [`mpegps_probe`] mutates the loop variable (`i += len`) to skip PES
//!   payloads, and `len > INT_MAX - i` breaks out.
//! * [`mpegps_psm_parse`] trusts `psm_length` (ignores the read
//!   `es_map_length`) and returns `2 + psm_length`.
//! * [`find_next_start_code`] keeps `state` as a 32-bit wrapping shift and
//!   returns the 24-bit state (or -1).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_util::intreadwrite::av_rb16;

use crate::aviobuf::AVIOContext;
use crate::format::{AVPROBE_SCORE_EXTENSION, ProbeData};

/// `PACK_START_CODE` (mpeg.h).
pub const PACK_START_CODE: u32 = 0x0000_01ba;
/// `SYSTEM_HEADER_START_CODE` (mpeg.h).
pub const SYSTEM_HEADER_START_CODE: u32 = 0x0000_01bb;
/// `SEQUENCE_END_CODE` (mpeg.h).
pub const SEQUENCE_END_CODE: u32 = 0x0000_01b7;
/// `PACKET_START_CODE_MASK` (mpeg.h).
pub const PACKET_START_CODE_MASK: u32 = 0xffffff00;
/// `PACKET_START_CODE_PREFIX` (mpeg.h).
pub const PACKET_START_CODE_PREFIX: u32 = 0x0000_0100;
/// `ISO_11172_END_CODE` (mpeg.h).
pub const ISO_11172_END_CODE: u32 = 0x0000_01b9;

/// `PROGRAM_STREAM_MAP` (mpeg.h).
pub const PROGRAM_STREAM_MAP: i32 = 0x1bc;
/// `PRIVATE_STREAM_1` (mpeg.h).
pub const PRIVATE_STREAM_1: i32 = 0x1bd;
/// `PADDING_STREAM` (mpeg.h).
pub const PADDING_STREAM: i32 = 0x1be;
/// `PRIVATE_STREAM_2` (mpeg.h).
pub const PRIVATE_STREAM_2: i32 = 0x1bf;

/// `AUDIO_ID` (mpeg.h).
pub const AUDIO_ID: u32 = 0xc0;
/// `VIDEO_ID` (mpeg.h).
pub const VIDEO_ID: u32 = 0xe0;
/// `H264_ID` (mpeg.h).
pub const H264_ID: u32 = 0xe2;
/// `AC3_ID` (mpeg.h).
pub const AC3_ID: u32 = 0x80;
/// `DTS_ID` (mpeg.h).
pub const DTS_ID: u32 = 0x88;
/// `LPCM_ID` (mpeg.h).
pub const LPCM_ID: u32 = 0xa0;
/// `SUB_ID` (mpeg.h).
pub const SUB_ID: u32 = 0x20;

/// `STREAM_TYPE_VIDEO_MPEG1` (mpeg.h).
pub const STREAM_TYPE_VIDEO_MPEG1: u8 = 0x01;
/// `STREAM_TYPE_VIDEO_MPEG2` (mpeg.h).
pub const STREAM_TYPE_VIDEO_MPEG2: u8 = 0x02;
/// `STREAM_TYPE_AUDIO_MPEG1` (mpeg.h).
pub const STREAM_TYPE_AUDIO_MPEG1: u8 = 0x03;
/// `STREAM_TYPE_AUDIO_MPEG2` (mpeg.h).
pub const STREAM_TYPE_AUDIO_MPEG2: u8 = 0x04;
/// `STREAM_TYPE_PRIVATE_SECTION` (mpeg.h).
pub const STREAM_TYPE_PRIVATE_SECTION: u8 = 0x05;
/// `STREAM_TYPE_PRIVATE_DATA` (mpeg.h).
pub const STREAM_TYPE_PRIVATE_DATA: u8 = 0x06;
/// `STREAM_TYPE_AUDIO_AAC` (mpeg.h).
pub const STREAM_TYPE_AUDIO_AAC: u8 = 0x0f;
/// `STREAM_TYPE_VIDEO_MPEG4` (mpeg.h).
pub const STREAM_TYPE_VIDEO_MPEG4: u8 = 0x10;
/// `STREAM_TYPE_VIDEO_H264` (mpeg.h).
pub const STREAM_TYPE_VIDEO_H264: u8 = 0x1b;
/// `STREAM_TYPE_VIDEO_HEVC` (mpeg.h).
pub const STREAM_TYPE_VIDEO_HEVC: u8 = 0x24;
/// `STREAM_TYPE_VIDEO_VVC` (mpeg.h).
pub const STREAM_TYPE_VIDEO_VVC: u8 = 0x33;
/// `STREAM_TYPE_VIDEO_CAVS` (mpeg.h).
pub const STREAM_TYPE_VIDEO_CAVS: u8 = 0x42;
/// `STREAM_TYPE_AUDIO_AC3` (mpeg.h).
pub const STREAM_TYPE_AUDIO_AC3: u8 = 0x81;

/// `lpcm_freq_tab[4]` (mpeg.h).
pub const LPCM_FREQ_TAB: [i32; 4] = [48000, 96000, 44100, 32000];

/// `ff_parse_pes_pts()` (mpeg.h inline): parse a five-byte PES timestamp.
#[must_use]
pub fn ff_parse_pes_pts(buf: &[u8]) -> i64 {
    i64::from(buf[0] & 0x0e) << 29
        | i64::from(av_rb16(&buf[1..]) >> 1) << 15
        | i64::from(av_rb16(&buf[3..]) >> 1)
}

/// Zero-filled byte access (the C `AVProbeData` / `AV_INPUT_BUFFER_PADDING_SIZE`
/// zero padding).
fn at(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

/// `check_pes()` (mpeg.c). `p` is the probe buffer, `start` the start-code
/// offset, `end` the probe buffer size (`p->buf_size`).
pub fn check_pes(buf: &[u8], start: usize, end: usize) -> bool {
    let p = start;
    let pes2 = (at(buf, p + 3) & 0xC0) == 0x80
        && (at(buf, p + 4) & 0xC0) != 0x40
        && ((at(buf, p + 4) & 0xC0) == 0x00
            || (at(buf, p + 4) & 0xC0) >> 2 == (at(buf, p + 6) & 0xF0));

    let mut q = p + 3;
    while q < end && at(buf, q) == 0xFF {
        q += 1;
    }
    if (at(buf, q) & 0xC0) == 0x40 {
        q += 2;
    }

    let pes1: i32;
    if (at(buf, q) & 0xF0) == 0x20 {
        pes1 = i32::from(at(buf, q) & at(buf, q + 2) & at(buf, q + 4) & 1);
    } else if (at(buf, q) & 0xF0) == 0x30 {
        pes1 = i32::from(
            at(buf, q)
                & at(buf, q + 2)
                & at(buf, q + 4)
                & at(buf, q + 5)
                & at(buf, q + 7)
                & at(buf, q + 9)
                & 1,
        );
    } else {
        pes1 = i32::from(at(buf, q) == 0x0F);
    }

    pes1 != 0 || pes2
}

/// `check_pack_header()` (mpeg.c).
pub fn check_pack_header(buf: &[u8], start: usize) -> bool {
    (at(buf, start + 1) & 0xC0) == 0x40 || (at(buf, start + 1) & 0xF0) == 0x20
}

/// `mpegps_probe()` (mpeg.c).
pub fn mpegps_probe(p: &ProbeData<'_>) -> i32 {
    let buf = p.buf;
    let buf_size = buf.len();
    let mut code: u32 = u32::MAX;
    let mut sys = 0i32;
    let mut pspack = 0i32;
    let mut priv1 = 0i32;
    let mut vid = 0i32;
    let mut audio = 0i32;
    let mut invalid = 0i32;
    let mut score = 0i32;
    let mut endpes = 0i32;

    let mut i = 0usize;
    while i < buf_size {
        code = (code << 8).wrapping_add(u32::from(buf[i]));
        if (code & 0xffffff00) == 0x100 {
            let len = i32::from(at(buf, i + 1)) << 8 | i32::from(at(buf, i + 2));
            let pes = endpes <= i as i32 && check_pes(buf, i, buf_size);
            let pack = check_pack_header(buf, i);

            if len > i32::MAX - i as i32 {
                break;
            }

            if code == SYSTEM_HEADER_START_CODE {
                sys += 1;
            } else if code == PACK_START_CODE && pack {
                pspack += 1;
            } else if (code & 0xf0) == VIDEO_ID && pes {
                endpes = i as i32 + len;
                vid += 1;
            } else if (code & 0xe0) == AUDIO_ID && pes {
                audio += 1;
                i += len as usize;
            } else if code == PRIVATE_STREAM_1 as u32 && pes {
                priv1 += 1;
                i += len as usize;
            } else if code == 0x1fd && pes {
                vid += 1; // VC1
            } else if (code & 0xf0) == VIDEO_ID && !pes {
                invalid += 1;
            } else if (code & 0xe0) == AUDIO_ID && !pes {
                invalid += 1;
            } else if code == PRIVATE_STREAM_1 as u32 && !pes {
                invalid += 1;
            }
        }
        i += 1;
    }

    if vid + audio > invalid + 1 {
        // invalid VDR files nd short PES streams
        score = AVPROBE_SCORE_EXTENSION / 2;
    }

    if sys > invalid && sys * 9 <= pspack * 10 {
        return if audio > 12 || vid > 3 || pspack > 2 {
            AVPROBE_SCORE_EXTENSION + 2
        } else {
            AVPROBE_SCORE_EXTENSION / 2 + i32::from(audio + vid + pspack > 1)
        }; // 1 more than mp3
    }
    if pspack > invalid && (priv1 + vid + audio) * 10 >= pspack * 9 {
        return if pspack > 2 {
            AVPROBE_SCORE_EXTENSION + 2
        } else {
            AVPROBE_SCORE_EXTENSION / 2
        }; // 1 more than .mpg
    }
    if ((vid != 0) != (audio != 0))
        && (audio > 4 || vid > 1)
        && sys == 0
        && pspack == 0
        && buf_size > 2048
        && vid + audio > invalid
    {
        // PES stream
        return if audio > 12 || vid > 6 + 2 * invalid {
            AVPROBE_SCORE_EXTENSION + 1
        } else {
            AVPROBE_SCORE_EXTENSION / 2
        };
    }

    // 02-Penguin.flac has sys:0 priv1:0 pspack:0 vid:0 audio:1
    // mp3_misidentified_2.mp3 has sys:0 priv1:0 pspack:0 vid:0 audio:6
    // Have\ Yourself\ a\ Merry\ Little\ Christmas.mp3 0 0 0 5 0 1 len:21618
    score
}

/// `MpegDemuxContext` (mpeg.c): the private data of the MPEG-PS demuxer.
#[derive(Debug, Clone)]
pub struct MpegDemuxContext {
    pub header_state: i32,
    pub psm_es_type: [u8; 256],
    pub sofdec: i32,
    pub dvd: i32,
    pub imkh_cctv: i32,
    pub raw_ac3: i32,
}

impl Default for MpegDemuxContext {
    fn default() -> Self {
        // memset(m, 0, sizeof(*m))
        Self {
            header_state: 0,
            psm_es_type: [0; 256],
            sofdec: 0,
            dvd: 0,
            imkh_cctv: 0,
            raw_ac3: 0,
        }
    }
}

/// `find_next_start_code()` (mpeg.c).
pub fn find_next_start_code<O>(
    pb: &mut AVIOContext<O>,
    size_ptr: &mut i32,
    header_state: &mut i32,
) -> i32 {
    let mut state: u32 = *header_state as u32;
    let mut n = *size_ptr;
    let val: i32;

    while n > 0 {
        if pb.avio_feof() {
            break;
        }
        let v = pb.avio_r8() as u32;
        n -= 1;
        if state == 0x0000_01 {
            state = ((state << 8) | v) & 0xff_ffff;
            val = state as i32;
            *header_state = state as i32;
            *size_ptr = n;
            return val;
        }
        state = ((state << 8) | v) & 0xff_ffff;
    }
    val = -1;

    *header_state = state as i32;
    *size_ptr = n;
    val
}

/// `get_pts()` (mpeg.c).
pub fn get_pts<O>(pb: &mut AVIOContext<O>, c: i32) -> i64 {
    let mut buf = [0u8; 5];
    buf[0] = if c < 0 { pb.avio_r8() as u8 } else { c as u8 };
    let ret = pb.avio_read(&mut buf[1..]);
    if ret < 4 {
        return rustmpeg_util::AV_NOPTS_VALUE;
    }

    ff_parse_pes_pts(&buf)
}

/// `mpegps_psm_parse()` (mpeg.c): extract stream types from a program
/// stream map. Returns the number of bytes occupied by the PSM.
pub fn mpegps_psm_parse<O>(m: &mut MpegDemuxContext, pb: &mut AVIOContext<O>) -> i64 {
    let psm_length;
    let ps_info_length;
    let mut es_map_length;

    psm_length = pb.avio_rb16();
    pb.avio_r8();
    pb.avio_r8();
    ps_info_length = pb.avio_rb16();

    // skip program_stream_info
    pb.avio_skip(i64::from(ps_info_length));
    // es_map_length = avio_rb16(pb); /* Ignore es_map_length, trust psm_length */
    let _ = pb.avio_rb16();
    es_map_length = psm_length as i32 - ps_info_length as i32 - 10;

    // at least one es available?
    while es_map_length >= 4 {
        let type_ = pb.avio_r8() as u8;
        let es_id = pb.avio_r8() as usize;
        let es_info_length = pb.avio_rb16();

        // remember mapping from stream id to stream type
        m.psm_es_type[es_id] = type_;
        // skip program_stream_info
        pb.avio_skip(i64::from(es_info_length));
        es_map_length -= 4 + es_info_length as i32;
    }
    let _ = pb.avio_rb32(); // crc32
    i64::from(2 + psm_length)
}
