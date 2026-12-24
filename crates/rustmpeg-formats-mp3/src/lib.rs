//! MP2/3 (MPEG audio layer 2/3) container — port of `libavformat/mp3dec.c`:
//! probe by chained-frame validation, packets are whole MPEG audio frames
//! split on the header frame_size (upstream hands the bitstream parser
//! 1024-byte chunks; our frame-split model matches the resulting packets).
//! Xing/Info tag parsing supplies frame count, duration and LAME
//! gapless padding (`initial_padding`); VBRI tags and Apple iTunSMPB comments
//! supply the same information when no LAME extension is present.
//!
//! Also ported from `mp3dec.c`: the Xing TOC (`read_xing_toc` builds the
//! demuxer's index entries), `mp3_sync`, `mp3_seek` (TOC and fast-seek
//! scaling paths, exposed as [`Mp3Demuxer::mp3_seek`]) and the ID3v1 tail read
//! (`ff_id3v1_read` when no ID3v2 metadata exists, filling
//! `AVFormatContext::metadata`).
//!
//! ReplayGain from the CRC-validated Xing/LAME extension and from
//! `REPLAYGAIN_*` metadata tags (`ff_replaygain_export`) is exported on the
//! demuxer as [`Mp3Demuxer::replaygain`] / [`Mp3Demuxer::replaygain_entries`]
//! (the local `AVCodecParameters` has no `coded_side_data`).
//!
//! The `mp3dec.c` `demuxer_class` AVOption table is exposed by
//! [`mp3_demuxer_options`] / [`mp3_demuxer_class`] and bridged into the
//! demuxer through [`Mp3Demuxer::option_object`], [`Mp3Demuxer::set_option`]
//! and [`Mp3Demuxer::get_option`] (the `usetoc` option updates
//! [`Mp3Demuxer::usetoc`]). `ff_itunes_parse_smpb`'s four `%16llx` fields
//! follow libc `sscanf` semantics: optional sign and `0x`/`0X` prefix inside
//! the 16-character field width, negative values wrapping as `u64`.
//!
//! Documented limits (all from `mp3dec.c`): the TOC index lives on the
//! demuxer because the local `AVStream` has no `index_entries`;
//! `mp3_read_packet`'s 1024-byte chunking and its filesize clamp are
//! modelled by whole-frame packets; when `mp3_seek` returns `-1` (no TOC
//! option and no fast seek) `demux.c`'s `seek_frame_generic` fallback is
//! outside the local `InputFormat` trait, so `read_seek` returns the error;
//! the `InputFormat` trait has no open-time AVOption hook, so options are set
//! through [`Mp3Demuxer::set_option`] (or the public field) before
//! `read_header`.
//!
//! The muxer ([`Mp3Muxer`], `libavformat/mp3enc.c`) is in [`mp3enc`]. The
//! full line-by-line audit of `mp3dec.c`, `mp3enc.c`, `id3v2.c` and
//! `id3v2enc.c` - every function, its port status and the documented limits -
//! follows.

#![doc = include_str!("../AUDIT.md")]

#![forbid(unsafe_code)]

use std::sync::{Arc, LazyLock};

use rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, AvioRead};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, flags as fmt_flags};
use rustmpeg_format_core::replaygain::{
    AVReplayGain, ff_replaygain_export, ff_replaygain_export_raw,
};
use rustmpeg_format_core::seek::{
    AVINDEX_KEYFRAME, AVIndexEntry, ff_add_index_entry, ff_index_search_timestamp,
};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_DECODING_PARAM, AVClass, AVOption, AVOptionType, OptDefaultValue, OptObject,
    av_opt_get, av_opt_get_int, av_opt_set, av_opt_set_defaults, av_opt_set_int, class_category,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_rescale, av_rescale_q, pkt_flag,
};

pub mod id3v2;
pub mod id3v2enc;
pub mod inflate;
pub mod mp3enc;

pub use mp3enc::Mp3Muxer;

const BITRATE_TAB: [[[u16; 15]; 3]; 2] = [
    [
        [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
        ],
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
        ],
        [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ],
    ],
    [
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
        ],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];
const FREQ_TAB: [i32; 3] = [44100, 48000, 32000];

/// lcm of all mp3 sample rates (upstream `avpriv_set_pts_info(st, 64, 1, 14112000)`).
const TB_DEN: i64 = 14112000;
const MP3_MASK: u32 = 0xFFFE_0CCF;
const MP3_DECODER_DELAY: i64 = 529;

/// `SEEK_WINDOW` (mp3dec.c).
const SEEK_WINDOW: i32 = 4096;
/// `MIN_VALID` (mp3dec.c).
const MIN_VALID: i32 = 3;
/// `enum CheckRet`: `CHECK_WRONG_HEADER` / `CHECK_SEEK_FAILED`.
const CHECK_WRONG_HEADER: i32 = -1;
const CHECK_SEEK_FAILED: i32 = -2;
/// `XING_TOC_COUNT`.
const XING_TOC_COUNT: usize = 100;
/// `RELATIVE_TS_BASE` (avformat_internal.h).
const RELATIVE_TS_BASE: i64 = i64::MAX - (1i64 << 48);

/// `is_relative` (avformat_internal.h).
fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1i64 << 48)
}

/// `MPADecodeHeader2` as filled by `ff_mpegaudio_decode_header`
/// (mpegaudiodecheader.c). `frame_size == 0` and `bit_rate == 0` mean free
/// format, where `avpriv_mpegaudio_decode_header2` returns 1 (the frame size
/// must be computed externally).
#[derive(Debug, Clone, Copy, Default)]
struct Hdr {
    lsf: i32,
    layer: i32,
    sample_rate: i32,
    /// 0..8 (index into the 3-entry table, offset by MPEG version).
    sample_rate_index: i32,
    channels: i32,
    bit_rate: i32,
    bitrate_index: i32,
    frame_size: usize,
    spf: i32,
    error_protection: i32,
    padding: i32,
    mode: i32,
    mode_ext: i32,
    private_bit: i32,
    copyright: i32,
    original: i32,
    emphasis: i32,
}

impl Hdr {
    /// `ff_mpa_encode_header` (mpegaudiodecheader.h).
    fn encode_header(&self) -> u32 {
        let version = if self.sample_rate_index < 6 {
            3 - self.sample_rate_index / 3
        } else {
            0
        };
        (0xffeu32 << 20)
            | ((version as u32) << 19)
            | (((4 - self.layer) as u32) << 17)
            | ((u32::from(self.error_protection == 0)) << 16)
            | ((self.bitrate_index as u32) << 12)
            | (((self.sample_rate_index % 3) as u32) << 10)
            | ((self.padding as u32) << 9)
            | ((self.private_bit as u32) << 8)
            | ((self.mode as u32) << 6)
            | ((self.mode_ext as u32) << 4)
            | ((self.copyright as u32) << 3)
            | ((self.original as u32) << 2)
            | (self.emphasis as u32)
    }
}

fn check_header(header: u32) -> bool {
    // ff_mpa_check_header
    (header & 0xffe0_0000) == 0xffe0_0000
        && (header & (3 << 19)) != 1 << 19
        && (header & (3 << 17)) != 0
        && (header & (0xf << 12)) != 0xf << 12
        && (header & (3 << 10)) != 3 << 10
}

/// `avpriv_mpegaudio_decode_header2` (`ff_mpegaudio_decode_header`).
///
/// Returns the decoded header; `frame_size == 0` is the free-format case
/// where the C function returns 1. `None` is a negative return: bad header.
fn parse_header(header: u32) -> Option<Hdr> {
    if !check_header(header) {
        return None;
    }
    let (lsf, mpeg25) = if header & (1 << 20) != 0 {
        (if header & (1 << 19) != 0 { 0 } else { 1 }, 0)
    } else {
        (1, 1)
    };
    let layer = 4 - ((header >> 17) & 3) as i32;
    let mut sri = ((header >> 10) & 3) as i32;
    if sri >= 3 {
        sri = 0;
    }
    let sample_rate = FREQ_TAB[sri as usize] >> (lsf + mpeg25);
    let bitrate_index = ((header >> 12) & 0xF) as i32;
    let padding = ((header >> 9) & 1) as i32;
    let mode = ((header >> 6) & 3) as i32;
    let channels = if mode == 3 { 1 } else { 2 };
    let spf = match layer {
        1 => 384,
        2 => 1152,
        _ => {
            if lsf != 0 {
                576
            } else {
                1152
            }
        }
    };
    let mut h = Hdr {
        lsf,
        layer,
        sample_rate,
        sample_rate_index: sri + 3 * (lsf + mpeg25),
        channels,
        bit_rate: 0,
        bitrate_index,
        frame_size: 0,
        spf,
        error_protection: (((header >> 16) & 1) as i32) ^ 1,
        padding,
        mode,
        mode_ext: ((header >> 4) & 3) as i32,
        private_bit: ((header >> 8) & 1) as i32,
        copyright: ((header >> 3) & 1) as i32,
        original: ((header >> 2) & 1) as i32,
        emphasis: (header & 3) as i32,
    };
    if bitrate_index != 0 {
        let br = BITRATE_TAB[lsf as usize][(layer - 1) as usize][bitrate_index as usize] as i32;
        h.bit_rate = br * 1000;
        let frame_size = match layer {
            1 => ((br * 12000) / sample_rate + padding) * 4,
            2 => (br * 144000) / sample_rate + padding,
            _ => (br * 144000) / (sample_rate << lsf) + padding,
        };
        h.frame_size = frame_size as usize;
    }
    // bitrate_index == 0: free format, frame size unknown (C returns 1).
    Some(h)
}

fn rb32(d: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

/// ID3v2 tag length at `data` (0 when absent): syncsafe size + 10 (+footer).
/// This is `ff_id3v2_tag_len` without the preceding `ff_id3v2_match`.
fn id3v2_len(data: &[u8]) -> usize {
    if data.len() < 10 || &data[0..3] != b"ID3" {
        return 0;
    }
    let size = ((data[6] as usize & 0x7f) << 21)
        | ((data[7] as usize & 0x7f) << 14)
        | ((data[8] as usize & 0x7f) << 7)
        | (data[9] as usize & 0x7f);
    10 + size + if data[5] & 0x10 != 0 { 10 } else { 0 }
}

/// `ff_id3v2_match(ID3v2_DEFAULT_MAGIC)` + `ff_id3v2_tag_len`, returning 0
/// when the magic does not match.
fn id3v2_match_len(data: &[u8]) -> usize {
    if data.len() < 10
        || data[0] != b'I'
        || data[1] != b'D'
        || data[2] != b'3'
        || data[3] == 0xff
        || data[4] == 0xff
        || data[6] & 0x80 != 0
        || data[7] & 0x80 != 0
        || data[8] & 0x80 != 0
        || data[9] & 0x80 != 0
    {
        return 0;
    }
    id3v2_len(data)
}

/// Port of `mp3_read_probe` scoring tiers.
///
/// Like the C function this does not strip `ID3v2` tags itself: the caller
/// that declares `FF_INFMT_FLAG_ID3V2_AUTO` (`probe_input_format_internal`
/// in format.c) already skipped them before `read_probe`.
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut buf0 = 0usize;
    while buf0 + 4 < data.len() && data[buf0] == 0 {
        buf0 += 1;
    }
    let end = data.len().saturating_sub(4);
    let mut max_frames = 0i32;
    let mut max_framesizes = 0usize;
    let mut first_frames = 0i32;
    let mut whole_used = false;
    let mut buf = buf0;
    while buf < end {
        let mut buf2 = buf;
        let mut framesizes = 0usize;
        let mut frames = 0i32;
        while buf2 < end {
            let header = rb32(data, buf2);
            let Some(h) = parse_header(header) else { break };
            if h.frame_size == 0 {
                // Free format: decode_header2 returns 1, the C loop breaks
                // (`ret != 0`) before counting the frame.
                break;
            }
            let available = h.frame_size.min(end - buf2);
            let mut header_emu = 0;
            let mut buf3 = buf2 + 4;
            while buf3 < buf2 + available {
                if rb32(data, buf3) & MP3_MASK == header & MP3_MASK {
                    header_emu += 1;
                }
                buf3 += 1;
            }
            if header_emu > 2 {
                break;
            }
            framesizes += h.frame_size;
            frames += 1;
            if available < h.frame_size {
                break;
            }
            buf2 += h.frame_size;
        }
        max_frames = max_frames.max(frames);
        max_framesizes = max_framesizes.max(framesizes);
        if buf == buf0 {
            first_frames = frames;
            // C: buf2 == end + sizeof(uint32_t), i.e. the chain consumed the
            // whole buffer exactly.
            if buf2 == data.len() {
                whole_used = true;
            }
        }
        buf = buf2 + 1; // C for-loop increment: buf = buf2 + 1
    }
    let buf_size = data.len() as i64;
    const EXT: i32 = 50;
    let id3_len = id3v2_match_len(&data[buf0.min(data.len())..]) as i64;
    if first_frames >= 7 {
        EXT + 2
    } else if max_frames > 200 && buf_size < 2 * max_framesizes as i64 {
        EXT
    } else if max_frames >= 4 && buf_size < 2 * max_framesizes as i64 {
        EXT / 2
    } else if id3_len > 0 && 2 * id3_len >= buf_size {
        if buf_size < rustmpeg_format_core::format::PROBE_BUF_MAX as i64 {
            EXT / 4
        } else {
            EXT - 2
        }
    } else if first_frames > 1 && whole_used {
        5
    } else if max_frames >= 1 && buf_size < 10 * max_framesizes as i64 {
        1
    } else {
        0
    }
}

/// Parsed Xing/Info/VBRI information (`MP3DecContext` fields filled by
/// `mp3_parse_info_tag` / `mp3_parse_vbri_tag`).
#[derive(Debug, Default, Clone, Copy)]
struct VbrTag {
    found: bool,
    /// Xing "Info" tag: constant bitrate file.
    is_cbr: bool,
    frames: u64,
    header_filesize: u64,
    start_pad: i64,
    end_pad: i64,
    /// The 9-byte encoder string starts with LAME/Lavf/Lavc, so the delay
    /// fields are meaningful (`sti->start_skip_samples` was set upstream).
    lame: bool,
    /// `mp3->xing_toc`: [`read_xing_toc`] filled index entries.
    xing_toc: bool,
    /// `AV_PKT_DATA_REPLAYGAIN` coded side data attached by
    /// `mp3_parse_info_tag` (CRC-validated LAME ReplayGain fields) and/or
    /// `ff_replaygain_export(st, s->metadata)` (`REPLAYGAIN_*` tags).
    replaygain: Option<AVReplayGain>,
}

/// `read_xing_toc`: turn the 100-byte Xing TOC into index entries.
///
/// The C `s->streams[0]` index array lives on the demuxer (the local
/// `AVStream` has no `index_entries`); `av_add_index_entry` is ported as
/// [`ff_add_index_entry`] on a fresh array whose `pts_wrap_behavior` is
/// `AV_PTS_WRAP_IGNORE`, so `ff_wrap_timestamp` is the identity.
/// `fill_index_option` is `usetoc || fast_seek`; `duration > 0` is checked
/// here like the C `fill_index` expression.
fn read_xing_toc(
    data: &[u8],
    toc_off: usize,
    filesize: u64,
    duration: i64,
    fill_index_option: bool,
) -> Vec<AVIndexEntry> {
    let mut entries = Vec::new();
    let mut filesize = filesize;
    let fill_index = fill_index_option && duration > 0;
    if filesize == 0 {
        // (filesize = avio_size(s->pb)) <= 0: an in-memory file always has a
        // size, so the C "Cannot determine file size" path does not trigger.
        filesize = data.len() as u64;
    }
    let mut nb_entries = 0i32;
    let mut allocated_size = 0u32;
    for i in 0..XING_TOC_COUNT {
        // avio_r8 past EOF yields 0.
        let b = data.get(toc_off + i).copied().unwrap_or(0) as i64;
        if fill_index {
            ff_add_index_entry(
                &mut entries,
                &mut nb_entries,
                &mut allocated_size,
                av_rescale(b, filesize as i64, 256),
                av_rescale(i as i64, duration, XING_TOC_COUNT as i64),
                0,
                0,
                AVINDEX_KEYFRAME,
            );
        }
    }
    // ff_add_index_entry grows the C allocation with slack
    // (av_fast_realloc); AVStream only exposes nb_index_entries entries.
    entries.truncate(nb_entries.max(0) as usize);
    entries
}

/// Xing/Info tag on the first frame. `fill_index` is the option half of
/// `fill_index = (usetoc || fast_seek) && duration > 0`; upstream fills the
/// TOC index only when one of those options is set at open time.
fn parse_info_tag(
    data: &[u8],
    frame_off: usize,
    h: &Hdr,
    fill_index: bool,
) -> (VbrTag, Vec<AVIndexEntry>) {
    // xing_offtbl[lsf==1][mono]
    let off = match (h.lsf == 1, h.channels == 1) {
        (false, false) => 32,
        (false, true) => 17,
        (true, false) => 17,
        (true, true) => 9,
    };
    let p = frame_off + 4 + off;
    if p + 4 > data.len() || (&data[p..p + 4] != b"Xing" && &data[p..p + 4] != b"Info") {
        return (VbrTag::default(), Vec::new());
    }
    let mut t = VbrTag {
        found: true,
        is_cbr: &data[p..p + 4] == b"Info",
        ..VbrTag::default()
    };
    let mut q = p + 4;
    // avio_rb32 past EOF yields the zero padding upstream.
    let rb = |o: usize| -> u32 {
        if o + 4 <= data.len() {
            rb32(data, o)
        } else {
            0
        }
    };
    let flags = rb(q);
    q += 4;
    if flags & 0x01 != 0 {
        t.frames = rb(q) as u64;
        q += 4;
    }
    if flags & 0x02 != 0 {
        t.header_filesize = rb(q) as u64;
        q += 4;
    }
    // Invalid concatenated file detection (mp3_parse_info_tag): a file
    // larger than the Xing-declared size by >1/16 drops the frame count and
    // falls back to the bitrate estimate.
    // uint64_t fsize = avio_size(pb); int64_t pos = avio_tell(pb);
    // fsize = fsize >= pos ? fsize - pos : 0;
    // `pos` is after the 4-byte frame header read by mp3_parse_vbr_tags.
    let fsize = (data.len() as u64).saturating_sub(frame_off as u64 + 4);
    if fsize != 0 && t.header_filesize != 0 {
        let min = fsize.min(t.header_filesize);
        let delta = fsize.max(t.header_filesize) - min;
        if fsize > t.header_filesize && delta > min >> 4 {
            t.frames = 0;
        }
        // else if delta > min >> 4: "filesize and duration do not match
        // (growing file?)" - log only.
    }
    let toc_off = q;
    let has_toc = flags & 0x04 != 0;
    if has_toc {
        q += 100;
    }
    if flags & 0x08 != 0 {
        q += 4;
    }
    let mut toc_entries = Vec::new();
    if has_toc {
        // read_xing_toc(s, mp3->header_filesize,
        //               av_rescale_q(mp3->frames, {spf, sample_rate}, tb))
        let duration = av_rescale_q(
            t.frames as i64,
            AVRational::new(h.spf, h.sample_rate),
            AVRational::new(1, TB_DEN as i32),
        );
        toc_entries = read_xing_toc(data, toc_off, t.header_filesize, duration, fill_index);
        t.xing_toc = !toc_entries.is_empty();
    }
    // LAME extension: 9-byte version, rev, lowpass, peak(4), rgain(2+2),
    // flags, abr, delays(3: start_pad<<12 | end_pad), misc, gain, preset(2),
    // musiclen(4), musiccrc(2), infocrc(2)
    // avio_read / avio_r8 past EOF see zero padding.
    let r8 = |o: usize| -> u8 { data.get(o).copied().unwrap_or(0) };
    let version: [u8; 9] = std::array::from_fn(|i| r8(q + i));
    t.lame = version.starts_with(b"LAME") || version.starts_with(b"Lavf") || version.starts_with(b"Lavc");
    if t.lame {
        let dpos = q + 9 + 1 + 1 + 4 + 2 + 2 + 1 + 1;
        let v = (u32::from(r8(dpos)) << 16)
            | (u32::from(r8(dpos + 1)) << 8)
            | u32::from(r8(dpos + 2));
        t.start_pad = (v >> 12) as i64;
        t.end_pad = (v & 4095) as i64;
    }

    // ReplayGain fields + Info Tag CRC (mp3_parse_info_tag):
    //   peak = av_rescale(avio_rb32(pb), 100000, 1 << 23);
    //   radio ReplayGain / audiophile ReplayGain, type in bits 13..15;
    //   if (v == crc) ff_replaygain_export_raw(st, r_gain, peak, a_gain, 0);
    let rb32z = |o: usize| -> u32 {
        u32::from(r8(o)) << 24
            | u32::from(r8(o + 1)) << 16
            | u32::from(r8(o + 2)) << 8
            | u32::from(r8(o + 3))
    };
    let crc_pos = q + 34;
    if crc_pos + 2 <= data.len() {
        let stored = u16::from_be_bytes([data[crc_pos], data[crc_pos + 1]]) as u32;
        if let Some(tab) = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc16AnsiLe)
            && rustmpeg_util::av_crc(tab, 0, &data[frame_off..crc_pos]) == stored
        {
            let peak_v = rb32z(q + 11);
            let peak = av_rescale(i64::from(peak_v), 100_000, 1 << 23) as u32;

            let mut r_gain = i32::MIN;
            let v = (u32::from(r8(q + 15)) << 8) | u32::from(r8(q + 16));
            let middle_bits = |k: u32, m: u32, n: u32| (k >> m) & ((1 << (n - m + 1)) - 1);
            if middle_bits(v, 13, 15) == 1 {
                r_gain = (middle_bits(v, 0, 8) * 10_000) as i32;
                if v & (1 << 9) != 0 {
                    r_gain *= -1;
                }
            }

            let mut a_gain = i32::MIN;
            let v = (u32::from(r8(q + 17)) << 8) | u32::from(r8(q + 18));
            if middle_bits(v, 13, 15) == 2 {
                a_gain = (middle_bits(v, 0, 8) * 10_000) as i32;
                if v & (1 << 9) != 0 {
                    a_gain *= -1;
                }
            }

            t.replaygain = ff_replaygain_export_raw(r_gain, peak, a_gain, 0);
        }
    }
    (t, toc_entries)
}

/// `mp3_parse_vbri_tag`: VBRI header 32 bytes after the MPEG header.
/// Returns (stream bytes, frame count).
///
/// The C code seeks to `base + 36` before reading; seeking past EOF succeeds
/// and `avio_r*` then returns zeros, which the padded reads mirror.
fn parse_vbri_tag(data: &[u8], base: usize) -> Option<(u64, u64)> {
    let p = base + 4 + 32;
    let r8 = |o: usize| -> u8 { data.get(o).copied().unwrap_or(0) };
    let rb16p = |o: usize| -> u16 { u16::from(r8(o)) << 8 | u16::from(r8(o + 1)) };
    let rb32p = |o: usize| -> u32 {
        u32::from(r8(o)) << 24
            | u32::from(r8(o + 1)) << 16
            | u32::from(r8(o + 2)) << 8
            | u32::from(r8(o + 3))
    };
    if [r8(p), r8(p + 1), r8(p + 2), r8(p + 3)] != *b"VBRI" {
        return None;
    }
    if rb16p(p + 4) != 1 {
        return None;
    }
    // skip delay and quality
    let header_filesize = u64::from(rb32p(p + 10));
    let frames = u64::from(rb32p(p + 14));
    Some((header_filesize, frames))
}

/// `av_dict_get(md, key, NULL, AV_DICT_IGNORE_SUFFIX)`: first entry whose key
/// starts with `prefix`, compared case-insensitively like C's `av_toupper`.
fn metadata_has_prefix(k: &str, prefix: &str) -> bool {
    k.len() >= prefix.len()
        && k.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// `find_itunes_smpb`: a COMM language key, a TXXX description key, or the
/// bare key (files remuxed by older versions). Dictionary lookups are
/// case-insensitive.
fn find_itunes_smpb(metadata: &[(String, String)]) -> Option<&str> {
    const COMMENT: &str = "comment-iTunSMPB";
    // while ((de = av_dict_get(metadata, comment, de, AV_DICT_IGNORE_SUFFIX))):
    // a sequential scan visits the same entries in the same order.
    for (k, v) in metadata {
        if metadata_has_prefix(k, COMMENT) {
            let lang = &k[COMMENT.len()..];
            // und and xxx come without a suffix, the rest as a three letter one.
            if lang.is_empty() || (lang.starts_with('-') && lang.len() == 4) {
                return Some(v);
            }
        }
    }
    metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("iTunSMPB"))
        .map(|(_, v)| v.as_str())
}

/// One `%16llx` conversion of C `sscanf` (`ff_itunes_parse_smpb` in
/// `libavformat/demux_utils.c` calls libc `sscanf`):
///
/// * leading whitespace is skipped and does not count towards the width;
/// * the 16-character field width includes the optional sign and the
///   optional `0x`/`0X` prefix, exactly like C;
/// * an optional `+`/`-` sign is accepted; negative values wrap to `u64`
///   (two's complement), matching `strtoul`/`scanf` of `%llx`;
/// * `0x`/`0X` is only accepted as a prefix at the start of the field and
///   only when a hexadecimal digit follows it (`sscanf("0x", "%llx", ...)`
///   fails to match).
///
/// Returns (value, position after the field).
fn scan_hex16(b: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut i = start;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let field_start = i;
    // Width 16 counts every character of the conversion's input field after
    // the skipped whitespace: sign, 0x prefix and digits.
    let limit = field_start.saturating_add(16).min(b.len());
    let mut neg = false;
    if i < limit && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    if i + 1 < limit && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
        // A prefix without a following hexadecimal digit is a matching failure.
        if i + 2 >= limit || !b[i + 2].is_ascii_hexdigit() {
            return None;
        }
        i += 2;
    }
    let mut v: u64 = 0;
    let mut n = 0usize;
    while i < limit && b[i].is_ascii_hexdigit() {
        v = v
            .wrapping_mul(16)
            .wrapping_add(u64::from((b[i] as char).to_digit(16).unwrap()));
        i += 1;
        n += 1;
    }
    if n == 0 {
        return None;
    }
    if neg {
        v = v.wrapping_neg();
    }
    Some((v, i))
}

/// `ff_itunes_parse_smpb`: reserved, priming, remainder, samples as four hex
/// fields; a field cut short at 16 digits and counts over 2^40 are rejected.
fn itunes_parse_smpb(value: &str) -> Option<(i64, i64, i64)> {
    const SMPB_MAX_SAMPLES: u64 = 1 << 40;
    let b = value.as_bytes();
    let mut i = 0usize;
    let mut vals = [0u64; 4];
    for v in &mut vals {
        let (val, end) = scan_hex16(b, i)?;
        if end < b.len() && b[end].is_ascii_hexdigit() {
            return None;
        }
        *v = val;
        i = end;
    }
    let [_, p, r, s] = vals;
    if p > SMPB_MAX_SAMPLES || r > SMPB_MAX_SAMPLES || s > SMPB_MAX_SAMPLES {
        return None;
    }
    Some((p as i64, r as i64, s as i64))
}

/// Leading ID3v2 metadata (the framework hands upstream `s->metadata` from
/// `si->id3v2_meta` before `read_header`; this port parses the leading tag).
/// `id3v2_parse_priv_dict` is not applied: `mp3_read_header` only sees the
/// metadata dictionary, the PRIV payload is merged later.
fn leading_id3v2_metadata(data: &[u8]) -> crate::id3v2::Metadata {
    use rustmpeg_format_core::avio::MemoryIo;
    let mut io = MemoryIo::from_slice(data);
    crate::id3v2::id3v2_read_dict(&mut io, crate::id3v2::ID3V2_DEFAULT_MAGIC).metadata
}

/// CRC-validated Xing/Info "encoder" version string, if present.
/// Upstream accumulates an A001 CRC over every byte read from the first
/// frame header through the end of the tag (minus the CRC field itself).
fn xing_encoder_tag(data: &[u8], frame_off: usize, h: &Hdr) -> Option<String> {
    let off = match (h.lsf == 1, h.channels == 1) {
        (false, false) => 32,
        (false, true) => 17,
        (true, false) => 17,
        (true, true) => 9,
    };
    let p = frame_off + 4 + off;
    if p + 8 > data.len() || (&data[p..p + 4] != b"Xing" && &data[p..p + 4] != b"Info") {
        return None;
    }
    let flags = rb32(data, p + 4);
    let mut q = p + 8;
    if flags & 0x01 != 0 {
        q += 4;
    }
    if flags & 0x02 != 0 {
        q += 4;
    }
    if flags & 0x04 != 0 {
        q += 100;
    }
    if flags & 0x08 != 0 {
        q += 4;
    }
    // version(9) rev(1) lowpass(1) peak(4) rgain(2+2) flags(1) abr(1)
    // delays(3) misc(1) gain(1) preset(2) musiclen(4) musiccrc(2) = 34
    let crc_pos = q + 34;
    if crc_pos + 2 > data.len() || q + 9 > data.len() {
        return None;
    }
    // The C code writes the encoder metadata for any version string when the
    // tag CRC matches (the LAME-only gate above it is for the delay fields).
    let version = &data[q..q + 9];
    let stored = u16::from_be_bytes([data[crc_pos], data[crc_pos + 1]]) as u32;
    let tab = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc16AnsiLe)?;
    let computed = rustmpeg_util::av_crc(tab, 0, &data[frame_off..crc_pos]);
    if computed != stored {
        return None;
    }
    let end = version
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(version.len());
    Some(String::from_utf8_lossy(&version[..end]).into_owned())
}

/// The `MP3DecContext` fields referenced by `options[]` (`mp3dec.c`), laid
/// out like the C struct so `offset_of!(..., usetoc)` is 28 on the 64-bit
/// targets of this workspace. Only the offsets are observable through
/// AVOptions (same modelling as `rustmpeg-format-core`'s
/// `AVFormatContextOptFields`).
#[repr(C)]
#[allow(dead_code)]
struct Mp3DecContextOptFields {
    class: usize,
    filesize: i64,
    xing_toc: i32,
    start_pad: i32,
    end_pad: i32,
    usetoc: i32,
    frames: u32,
    header_filesize: u32,
    frame_duration: u32,
    is_cbr: i32,
}

/// `options[]` of `mp3dec.c` (release/9.1):
///
/// ```c
/// { "usetoc", "use table of contents", offsetof(MP3DecContext, usetoc),
///   AV_OPT_TYPE_BOOL, {.i64 = 0}, 0, 1, AV_OPT_FLAG_DECODING_PARAM },
/// ```
static MP3_DEMUXER_OPTIONS: LazyLock<Vec<AVOption>> = LazyLock::new(|| {
    vec![
        AVOption::new(
            "usetoc",
            "use table of contents",
            std::mem::offset_of!(Mp3DecContextOptFields, usetoc),
            AVOptionType::BOOL,
            OptDefaultValue::Int(0),
        )
        .range(0.0, 1.0)
        .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
    ]
});

/// The MP3 demuxer's `AVOption` table (`options[]` of `mp3dec.c`), in table
/// order.
#[must_use]
pub fn mp3_demuxer_options() -> &'static [AVOption] {
    &MP3_DEMUXER_OPTIONS
}

/// `av_default_item_name` (`libavutil/log.c`): the class name.
fn mp3_default_item_name(obj: &OptObject) -> String {
    obj.class().default_item_name().to_string()
}

/// `demuxer_class` of `mp3dec.c`: class name `mp3`, the `usetoc` option,
/// `LIBAVUTIL_VERSION_INT` and the demuxer category.
static MP3_DEMUXER_CLASS: LazyLock<Arc<AVClass>> = LazyLock::new(|| {
    let mut class = AVClass::with_options("mp3", mp3_demuxer_options().to_vec());
    class.item_name = Some(mp3_default_item_name);
    class.version = LIBAVUTIL_VERSION_INT;
    class.category = class_category::DEMUXER;
    Arc::new(class)
});

/// `demuxer_class` of `mp3dec.c` (`AVClass` of the demuxer private context).
#[must_use]
pub fn mp3_demuxer_class() -> &'static Arc<AVClass> {
    &MP3_DEMUXER_CLASS
}

#[derive(Debug, Default)]
pub struct Mp3Demuxer {
    data: Vec<u8>,
    pos: usize,
    next_pts: i64,
    started: bool,
    sample_rate: i32,

    // ---- MP3DecContext (mp3dec.c) ----
    /// `usetoc` demuxer option (default off, read at header time like
    /// upstream). Settable through [`Mp3Demuxer::set_option`] using the
    /// `demuxer_class` AVOption table, or directly.
    pub usetoc: bool,
    /// `mp3->xing_toc`: the TOC index was filled.
    xing_toc: bool,
    /// `sti->index_entries` (the local `AVStream` has no index).
    index_entries: Vec<AVIndexEntry>,
    /// `mp3->frames`.
    frames: u64,
    /// `mp3->header_filesize`.
    header_filesize: u64,
    /// `mp3->frame_duration`.
    frame_duration: i64,
    /// `mp3->is_cbr`.
    is_cbr: bool,
    /// `st->duration` at seek time.
    stream_duration: i64,
    /// `si->data_offset`: the audio start (position after the header).
    data_offset: i64,
    /// `sti->start_skip_samples` (LAME priming or iTunSMPB priming).
    start_skip_samples: i64,
    /// `sti->first_discard_sample`.
    first_discard_sample: i64,
    /// `sti->last_discard_sample`.
    last_discard_sample: i64,
    /// `sti->skip_samples`, consumed by the first packet.
    skip_samples: i64,
    /// `AV_PKT_DATA_REPLAYGAIN` entries exported during header parsing, in
    /// upstream order (Xing/LAME tag first, then `ff_replaygain_export` from
    /// `REPLAYGAIN_*` metadata). The local `AVCodecParameters` has no
    /// `coded_side_data`, so they live on the demuxer.
    replaygain_entries: Vec<AVReplayGain>,
}

impl Mp3Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The demuxer's `AVOptions` object (`MP3DecContext`), with `options[]`
    /// defaults applied and the current [`Mp3Demuxer::usetoc`] value.
    #[must_use]
    pub fn option_object(&self) -> OptObject {
        let mut obj = OptObject::new(Arc::clone(mp3_demuxer_class()));
        av_opt_set_defaults(&mut obj);
        let ret = av_opt_set_int(&mut obj, "usetoc", if self.usetoc { 1 } else { 0 }, 0);
        debug_assert!(ret >= 0, "av_opt_set_int(usetoc) failed: {ret}");
        obj
    }

    /// `av_opt_set()` on a demuxer option. Applies the option table's type and
    /// range checks and copies the result back into the demuxer fields.
    ///
    /// # Errors
    ///
    /// Returns the exact `av_opt_set()` error (`AVERROR_OPTION_NOT_FOUND`,
    /// `AVERROR(EINVAL)`, `AVERROR(ERANGE)` = -34, ...).
    pub fn set_option(&mut self, name: &str, value: Option<&str>) -> Result<(), i32> {
        let mut obj = self.option_object();
        let ret = av_opt_set(&mut obj, name, value, 0);
        if ret < 0 {
            return Err(ret);
        }
        self.usetoc = av_opt_get_int(&obj, "usetoc", 0)? != 0;
        Ok(())
    }

    /// `av_opt_get()` on a demuxer option as text.
    ///
    /// # Errors
    ///
    /// Returns the exact `av_opt_get()` error (e.g. `AVERROR_OPTION_NOT_FOUND`).
    pub fn get_option(&self, name: &str) -> Result<String, i32> {
        let obj = self.option_object();
        let mut out = None;
        let ret = av_opt_get(&obj, name, 0, &mut out);
        if ret < 0 {
            return Err(ret);
        }
        Ok(out.unwrap_or_default())
    }

    /// `sti->index_entries` filled by [`read_xing_toc`] (positions are
    /// absolute, shifted by the audio start like `mp3_read_header`).
    #[must_use]
    pub fn index_entries(&self) -> &[AVIndexEntry] {
        &self.index_entries
    }

    /// `mp3->xing_toc`.
    #[must_use]
    pub fn xing_toc(&self) -> bool {
        self.xing_toc
    }

    /// First `AV_PKT_DATA_REPLAYGAIN` entry, as `av_packet_side_data_get()`
    /// returns it (coded side data stand-in: the local `AVCodecParameters`
    /// has no `coded_side_data`).
    #[must_use]
    pub fn replaygain(&self) -> Option<AVReplayGain> {
        self.replaygain_entries.first().copied()
    }

    /// All `AV_PKT_DATA_REPLAYGAIN` entries, in upstream attach order.
    #[must_use]
    pub fn replaygain_entries(&self) -> &[AVReplayGain] {
        &self.replaygain_entries
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.data.extend_from_slice(&buf[..n]);
                    if n < buf.len() {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn frame_at(&self, off: usize) -> Option<Hdr> {
        if off + 4 > self.data.len() {
            return None;
        }
        parse_header(rb32(&self.data, off))
    }

    /// First valid frame at/after `from` with a consistent next frame
    /// (upstream two-consecutive check); falls back to first valid.
    fn find_frame(&self, from: usize) -> Option<(usize, Hdr)> {
        let mut first = None;
        let mut off = from;
        while off + 4 <= self.data.len() && off - from < 64 * 1024 {
            if let Some(h) = self.frame_at(off) {
                // frame_size 0 is free format, which check() rejects.
                if h.frame_size >= 4 {
                    if first.is_none() {
                        first = Some((off, h));
                    }
                    let next = off + h.frame_size;
                    if let Some(h2) = self.frame_at(next) {
                        if h2.frame_size >= 4
                            && h2.sample_rate == h.sample_rate
                            && h2.layer == h.layer
                        {
                            return Some((off, h));
                        }
                    }
                }
            }
            off += 1;
        }
        first
    }

    /// The `check()` helper of `mp3_sync`/`mp3_read_header`: seek to `pos`,
    /// read four header bytes and decode them. Returns the frame size, or
    /// `CHECK_WRONG_HEADER` / `CHECK_SEEK_FAILED` like the C enum.
    fn check(&self, pos: i64) -> i32 {
        // avio_seek() to a negative offset fails; reads past EOF return less
        // than four bytes (both are CHECK_SEEK_FAILED).
        let Ok(pos) = usize::try_from(pos) else {
            return CHECK_SEEK_FAILED;
        };
        match pos.checked_add(4) {
            Some(end) if end <= self.data.len() => {}
            _ => return CHECK_SEEK_FAILED,
        }
        let header = rb32(&self.data, pos);
        if !check_header(header) {
            return CHECK_WRONG_HEADER;
        }
        match parse_header(header) {
            // decode_header2 returns 1 for free format (frame size unknown);
            // the C caller treats any nonzero return as a wrong header.
            Some(h) if h.frame_size > 0 => h.frame_size as i32,
            _ => CHECK_WRONG_HEADER,
        }
    }

    /// The sync loop of `mp3_read_header`: find two consecutive frames
    /// (same `MP3_MASK` fields) within 64 KiB, else stay at `off`. Returns
    /// the new position, or `AVERROR_INVALIDDATA` on a failed seek.
    fn sync_scan(&self, off: usize) -> Result<usize, i32> {
        let mut i = 0usize;
        while i < 64 * 1024 {
            let frame_size = self.check(off.wrapping_add(i) as i64);
            if frame_size > 0 {
                let next = off.wrapping_add(i).wrapping_add(frame_size as usize);
                let ret = self.check(next as i64);
                if ret >= 0
                    && next + 4 <= self.data.len()
                    && rb32(&self.data, off + i) & MP3_MASK == rb32(&self.data, next) & MP3_MASK
                {
                    break;
                }
            } else if frame_size == CHECK_SEEK_FAILED {
                return Err(AVERROR_INVALIDDATA);
            }
            i += 1;
        }
        if i == 64 * 1024 { Ok(off) } else { Ok(off + i) }
    }

    /// `mp3_sync()`: find the best frame boundary near `target_pos`.
    ///
    /// The C code seeks `s->pb`; an in-memory input only fails for negative
    /// positions, and the returned position is the final seek target.
    pub fn mp3_sync(&self, target_pos: i64, flags: i32) -> Result<i64, i32> {
        let dir: i64 = if flags & AVSEEK_FLAG_BACKWARD != 0 {
            -1
        } else {
            1
        };
        if target_pos < 0 {
            // avio_seek(target_pos, SEEK_SET) < 0
            return Err(-22);
        }

        let mut best_pos = target_pos;
        let mut best_score = 999i32;
        for i in 0..SEEK_WINDOW {
            let mut pos = target_pos.wrapping_add(if dir > 0 {
                i64::from(i) - i64::from(SEEK_WINDOW / 4)
            } else {
                -i64::from(i)
            });
            let mut candidate: i64 = -1;
            let mut score = 999i32;

            if pos < 0 {
                continue;
            }

            let mut j = 0i32;
            while j < MIN_VALID {
                let ret = self.check(pos);
                if ret < 0 {
                    if ret == CHECK_WRONG_HEADER {
                        break;
                    } else if ret == CHECK_SEEK_FAILED {
                        // av_log(s, AV_LOG_ERROR, "Could not seek to %"PRId64".\n", pos);
                        return Err(-22); // AVERROR(EINVAL)
                    }
                }
                if target_pos.wrapping_sub(pos).wrapping_mul(dir) <= 0
                    && (MIN_VALID / 2 - j).abs() < score
                {
                    candidate = pos;
                    score = (MIN_VALID / 2 - j).abs();
                }
                pos = pos.wrapping_add(i64::from(ret));
                j += 1;
            }
            if best_score > score && j == MIN_VALID {
                best_pos = candidate;
                best_score = score;
                if score == 0 {
                    break;
                }
            }
        }
        Ok(best_pos)
    }

    /// `mp3_seek()`: TOC index path, fast-seek scaling path, else `-1` (the
    /// C caller then falls back to the generic index seek).
    ///
    /// On success `next_pts` takes the role of `avpriv_update_cur_dts` and
    /// `pos` the final `avio_seek(best_pos)`.
    pub fn mp3_seek(&mut self, timestamp: i64, flags: i32, fast_seek: bool) -> Result<(), i32> {
        let mut filesize = self.header_filesize as i64;
        if filesize <= 0 {
            let size = self.data.len() as i64; // avio_size(s->pb)
            if size > 0 && size > self.data_offset {
                filesize = size - self.data_offset;
            }
        }

        let mut ie_timestamp;
        let ie_pos;
        let mut scaled = false;
        if self.xing_toc && (self.usetoc || (fast_seek && !self.is_cbr)) {
            let ret = ff_index_search_timestamp(
                &self.index_entries,
                self.index_entries.len() as i32,
                timestamp,
                flags,
            );
            // NOTE: The MP3 TOC is not a precise lookup table. Accuracy is
            // worse for bigger files.
            if ret < 0 {
                return Err(ret);
            }
            let ie = self.index_entries[ret as usize];
            ie_timestamp = ie.timestamp;
            ie_pos = ie.pos;
        } else if fast_seek && self.stream_duration > 0 && filesize > 0 {
            scaled = true;
            let ts = timestamp.clamp(0, self.stream_duration);
            ie_timestamp = ts;
            // ie->pos = av_rescale(timestamp, filesize, st->duration) + data_offset
            ie_pos = av_rescale(ts, filesize, self.stream_duration) + self.data_offset;
        } else {
            return Err(-1); // generic index code
        }

        let best_pos = self.mp3_sync(ie_pos, flags)?;

        if self.is_cbr && scaled && self.frames > 0 && self.header_filesize > 0 {
            ie_timestamp = self.frame_duration.wrapping_mul(av_rescale(
                best_pos.wrapping_sub(self.data_offset),
                self.frames as i64,
                self.header_filesize as i64,
            ));
        }

        // avpriv_update_cur_dts(s, st, ie->timestamp)
        self.next_pts = ie_timestamp;
        self.pos = usize::try_from(best_pos).map_err(|_| -22)?;
        Ok(())
    }
}

impl InputFormat for Mp3Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mp3"
    }

    fn long_name(&self) -> &'static str {
        "MP2/3 (MPEG audio layer 2/3)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        // avformat_open_input reads the leading ID3v2 tag(s) with
        // ff_id3v2_match/ff_id3v2_tag_len before read_header; consecutive
        // tags are consumed by the same loop.
        let mut start0 = 0usize;
        while start0 + 10 <= self.data.len() {
            let l = id3v2_match_len(&self.data[start0..]);
            if l == 0 {
                break;
            }
            start0 = start0.saturating_add(l);
        }
        start0 = start0.min(self.data.len());

        // mp3_read_header: s->metadata = si->id3v2_meta;
        // if (!av_dict_count(s->metadata)) ff_id3v1_read(s);
        // The framework strips ID3v2 before read_header upstream; this port
        // parses the leading tag here and falls back to the ID3v1 tail.
        let mut md = if start0 > 0 && start0 <= self.data.len() {
            leading_id3v2_metadata(&self.data[..start0])
        } else {
            Vec::new()
        };
        if md.is_empty() {
            let mut mio = rustmpeg_format_core::avio::MemoryIo::from_slice(&self.data);
            crate::id3v2::id3v1_read(&mut mio, &mut md);
        }
        if !md.is_empty() {
            let mut dict = None;
            for (k, v) in &md {
                rustmpeg_util::opt::av_dict_set(&mut dict, Some(k.as_str()), Some(v.as_str()), 0);
            }
            ctx.metadata = dict;
        }

        // mp3_parse_vbr_tags: Xing/Info, VBRI and iTunSMPB all live on the
        // first frame right after the ID3v2 tag(s) (`off = avio_tell`).
        let mut pos = start0;
        let mut vbr = VbrTag::default();
        let mut toc_entries: Vec<AVIndexEntry> = Vec::new();
        let mut xing_enc = None;
        let mut itunes: Option<(i64, i64, i64)> = None;
        let mut vbr_header: Option<Hdr> = None;
        let mut replaygain_entries: Vec<AVReplayGain> = Vec::new();
        self.frame_duration = 0;

        if let Some(c) = self.frame_at(start0) {
            // avpriv_mpegaudio_decode_header2 >= 0; for free format it
            // returns 1 and vbrtag_size stays 0 (frame size unknown).
            let vbrtag_size = c.frame_size;
            // C: a non-layer-3 header sets ret = -1 and skips the tag parse
            // (read_header then seeks back to off).
            if c.layer == 3 {
                vbr_header = Some(c);
                self.frame_duration = av_rescale_q(
                    c.spf as i64,
                    AVRational::new(1, c.sample_rate),
                    AVRational::new(1, TB_DEN as i32),
                );
                // usetoc/fast_seek are open-time options upstream; the local
                // demuxer exposes usetoc as a field and fastseek via
                // AVFormatContext.flags.
                let fill_index = self.usetoc || (ctx.flags & fmt_flags::FAST_SEEK != 0);
                let (tag, entries) = parse_info_tag(&self.data, start0, &c, fill_index);
                vbr = tag;
                toc_entries = entries;
                if vbr.found {
                    xing_enc = xing_encoder_tag(&self.data, start0, &c);
                }
                if let Some(rg) = vbr.replaygain {
                    replaygain_entries.push(rg);
                }
                if let Some((filesize, frames)) = parse_vbri_tag(&self.data, start0) {
                    vbr.header_filesize = filesize;
                    vbr.frames = frames;
                }
                // A LAME extension already described the padding, else the
                // Apple comment (iTunSMPB) carries priming/remainder/samples.
                if !vbr.lame {
                    if let Some(value) = find_itunes_smpb(&md) {
                        if let Some((priming, remainder, samples)) = itunes_parse_smpb(value) {
                            if priming <= 16384
                                && samples != 0
                                && (vbr.frames == 0
                                    || priming + samples + remainder
                                        == vbr.frames as i64 * c.spf as i64)
                            {
                                itunes = Some((priming, remainder, samples));
                            }
                        }
                    }
                }
                // Skip the VBR tag frame when it carried frame/size info.
                if vbr.frames != 0 || vbr.header_filesize != 0 {
                    pos = start0 + vbrtag_size;
                }
            }
        }

        // mp3_read_header: after mp3_parse_vbr_tags,
        //   ret = ff_replaygain_export(st, s->metadata);
        if let Some(rg) = ff_replaygain_export(ctx.metadata.as_ref()) {
            replaygain_entries.push(rg);
        }
        self.replaygain_entries = replaygain_entries;

        // mp3_read_header: resync from the current position over up to
        // 64 KiB of junk; the seek index is relative to the end of the xing
        // vbr headers, so shift it by the final audio start.
        let audio_start = self.sync_scan(pos)?;
        self.pos = audio_start;
        self.data_offset = audio_start as i64;
        for e in &mut toc_entries {
            e.pos = e.pos.wrapping_add(audio_start as i64);
        }
        self.index_entries = toc_entries;
        self.xing_toc = vbr.xing_toc;
        self.frames = vbr.frames;
        self.header_filesize = vbr.header_filesize;
        self.is_cbr = vbr.is_cbr;

        // The parameters will be extracted from the compressed bitstream
        // upstream; this port fills them from the first synced header.
        let h = match self.frame_at(audio_start) {
            Some(h) if h.frame_size >= 4 => h,
            _ => self
                .find_frame(start0)
                .map(|(_, h)| h)
                .ok_or(AVERROR_INVALIDDATA)?,
        };
        self.sample_rate = h.sample_rate;

        let codec_id = match h.layer {
            1 => AV_CODEC_ID_MP1,
            2 => AV_CODEC_ID_MP2,
            _ => AV_CODEC_ID_MP3,
        };

        // Header used by mp3_parse_vbr_tags for its timestamp math (falls
        // back to the synced header when the tag parse did not run).
        let hv = vbr_header.unwrap_or(h);
        let initial_padding = if let Some((priming, _, _)) = itunes {
            // Contrary to the LAME tag, the priming count covers the
            // decoder delay.
            priming as i32
        } else if vbr.lame {
            // sti->start_skip_samples = start_pad + 528 + 1 (also when both
            // delay fields are zero: the decoder delay is always skipped).
            (vbr.start_pad + MP3_DECODER_DELAY) as i32
        } else {
            0
        };
        let trailing_padding = if let Some((_, remainder, _)) = itunes {
            remainder as i32
        } else if vbr.lame {
            // Parser discard on the last packet: end_pad minus decoder delay
            // (first_discard = -end_pad + MP3_DECODER_DELAY + frames*spf).
            (vbr.end_pad - MP3_DECODER_DELAY).max(0) as i32
        } else {
            0
        };
        // Gapless fields that demux.c turns into AV_PKT_DATA_SKIP_SAMPLES
        // (start_skip -> skip_samples on the first packet, first/last
        // discard -> discard_padding on the last one).
        let mut start_skip_samples = 0i64;
        let mut first_discard_sample = 0i64;
        let mut last_discard_sample = 0i64;
        if let Some((priming, remainder, samples)) = itunes {
            start_skip_samples = priming;
            first_discard_sample = priming + samples;
            last_discard_sample = priming + samples + remainder;
        } else if vbr.lame {
            start_skip_samples = vbr.start_pad + MP3_DECODER_DELAY;
            if vbr.frames > 0 {
                first_discard_sample =
                    -vbr.end_pad + MP3_DECODER_DELAY + vbr.frames as i64 * hv.spf as i64;
                last_discard_sample = vbr.frames as i64 * hv.spf as i64;
            }
        }
        self.start_skip_samples = start_skip_samples;
        self.first_discard_sample = first_discard_sample;
        self.last_discard_sample = last_discard_sample;
        self.skip_samples = 0;
        let tb = rustmpeg_util::AVRational::new(1, TB_DEN as i32);
        let to_tb = |samples: i64| -> i64 {
            av_rescale_q(samples, AVRational::new(1, hv.sample_rate.max(1)), tb)
        };

        // Stream duration: the VBR tag frame count when present (the
        // iTunSMPB duration wins), else left to estimate_timings_from_bitrate.
        let mut dur_samples: i64 = 0;
        let mut dur_tb_est: i64 = 0;
        let mut tag_duration = false;
        if let Some((_, _, samples)) = itunes {
            dur_samples = samples;
            tag_duration = true;
        } else if vbr.frames > 0 {
            dur_samples = vbr.frames as i64 * hv.spf as i64 - vbr.start_pad - vbr.end_pad;
            tag_duration = true;
        } else if h.bit_rate > 0 {
            // estimate_timings_from_bit_rate: av_rescale(filesize, 8 * tb.den,
            // bit_rate * tb.num) over the bytes after data_offset.
            let audio_bytes = self.data.len().saturating_sub(self.pos) as i128;
            let br = h.bit_rate as i128;
            dur_tb_est = ((audio_bytes * 8 * TB_DEN as i128 + br / 2) / br) as i64;
            dur_samples = (dur_tb_est as i128 * h.sample_rate as i128 / TB_DEN as i128) as i64;
        }

        let st_start = to_tb(initial_padding as i64);
        let st_duration = if dur_tb_est > 0 {
            dur_tb_est
        } else if dur_samples > 0 {
            to_tb(dur_samples)
        } else {
            0
        };
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = codec_id;
            st.codecpar.sample_rate = h.sample_rate;
            st.codecpar.ch_layout.nb_channels = h.channels;
            st.codecpar.ch_layout.mask = if h.channels == 1 { 0x4 } else { 0x3 };
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
            st.codecpar.bit_rate = h.bit_rate as i64;
            // VBR bitrate from the Xing/VBRI stream size (upstream only sets
            // it for non-CBR files with a known byte count).
            if vbr.header_filesize > 0 && !vbr.is_cbr && vbr.frames > 0 {
                let den = vbr.frames as i128 * hv.spf as i128;
                st.codecpar.bit_rate = ((vbr.header_filesize as i128 * 8 * hv.sample_rate as i128
                    + den / 2)
                    / den) as i64;
            }
            st.codecpar.initial_padding = initial_padding;
            st.codecpar.trailing_padding = trailing_padding;
            st.codecpar.frame_size = h.spf;
            st.time_base = tb;
            // avpriv_set_pts_info(st, 64, 1, 14112000)
            st.pts_wrap_bits = 64;
            st.start_time = st_start;
            if tag_duration || dur_tb_est > 0 {
                st.duration = st_duration;
            }
            if let Some(enc) = xing_enc {
                st.metadata.push(("encoder".to_string(), enc));
            }
        }
        ctx.format_name = "mp3".to_string();
        ctx.format_long_name = "MP2/3 (MPEG audio layer 2/3)".to_string();
        // ctx times are AV_TIME_BASE (microseconds) units, rounded like
        // av_rescale_q (nearest, ties away from zero for positive values)
        let sr = h.sample_rate.max(1) as i128;
        ctx.start_time = ((initial_padding as i128 * 1_000_000 + sr / 2) / sr) as i64;
        if dur_tb_est > 0 {
            ctx.duration =
                ((dur_tb_est as i128 * 1_000_000 + TB_DEN as i128 / 2) / TB_DEN as i128) as i64;
        } else if dur_samples > 0 {
            ctx.duration = ((dur_samples as i128 * 1_000_000 + sr / 2) / sr) as i64;
        }
        // overall bitrate: filesize * 8 / duration (upstream
        // update_stream_timings)
        if ctx.duration > 0 {
            ctx.bit_rate = (self.data.len() as i128 * 8 * 1_000_000 / ctx.duration as i128) as i64;
        }
        self.stream_duration = ctx
            .streams
            .first()
            .map_or(rustmpeg_util::AV_NOPTS_VALUE, |st| st.duration);
        self.started = true;
        Ok(())
    }

    /// `read_seek` glue over [`Mp3Demuxer::mp3_seek`].
    ///
    /// `by_bytes` is the trait's only flag: it maps to `AVSEEK_FLAG_BYTE`,
    /// which upstream handles in `seek_frame_byte()` before ever calling
    /// `mp3_seek` (clamp to `[data_offset, size - 1]` and reposition).
    /// Timestamp seeks pass `AVSEEK_FLAG_BACKWARD`, the direction
    /// `avformat_seek_file(..., INT64_MIN, ts, ts, 0)` resolves to for
    /// positive timestamps in the reference build, and `fast_seek` from
    /// `AVFormatContext.flags`; `usetoc` is the demuxer field.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            if self.data.is_empty() {
                return Err(-22);
            }
            let pos_max = (self.data.len() as i64 - 1).max(self.data_offset);
            let pos = ts.clamp(self.data_offset, pos_max);
            self.pos = pos as usize;
            return Ok(());
        }
        let fast_seek = ctx.flags & fmt_flags::FAST_SEEK != 0;
        self.mp3_seek(ts, AVSEEK_FLAG_BACKWARD, fast_seek)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        // resync scan if junk between frames
        let mut off = self.pos;
        let h = loop {
            if off + 4 > self.data.len() {
                return Err(AVERROR_EOF);
            }
            if let Some(h) = self.frame_at(off) {
                if h.frame_size >= 4 {
                    break h;
                }
            }
            off += 1;
            if off - self.pos > 64 * 1024 {
                return Err(AVERROR_EOF);
            }
        };
        let len = h.frame_size.min(self.data.len() - off);
        if len < 4 {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&self.data[off..off + len]);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = (h.spf as i128 * TB_DEN as i128 / h.sample_rate.max(1) as i128) as i64;
        pkt.pos = off as i64;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        self.next_pts += pkt.duration;
        self.pos = off + len;

        // demux.c: inject AV_PKT_DATA_SKIP_SAMPLES from the gapless fields
        // read_header stored (the local AVFormatContext has no FFStream to
        // keep them on).
        let sample_rate = h.sample_rate.max(1) as i64;
        let ts_to_samples = |ts: i64| -> i64 {
            av_rescale(
                ts,
                pkt.time_base.num as i64 * sample_rate,
                i64::from(pkt.time_base.den),
            )
        };
        let mut discard_padding = 0i64;
        if self.first_discard_sample != 0 && pkt.pts != rustmpeg_util::AV_NOPTS_VALUE {
            let pts = pkt.pts - if is_relative(pkt.pts) { RELATIVE_TS_BASE } else { 0 };
            let sample = ts_to_samples(pts);
            let duration = i64::from(h.spf).max(ts_to_samples(pkt.duration));
            let end_sample = sample.saturating_add(duration);
            if duration > 0
                && end_sample >= self.first_discard_sample
                && sample < self.last_discard_sample
            {
                discard_padding = (end_sample - self.first_discard_sample).min(duration);
            }
        }
        if self.start_skip_samples != 0 && (pkt.pts == 0 || pkt.pts == RELATIVE_TS_BASE) {
            self.skip_samples = self.start_skip_samples;
        }
        self.skip_samples = self.skip_samples.max(0);
        if self.skip_samples != 0 || discard_padding != 0 {
            let mut d = [0u8; 10];
            d[0..4].copy_from_slice(&(self.skip_samples as u32).to_le_bytes());
            d[4..8].copy_from_slice(&(discard_padding as u32).to_le_bytes());
            pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES as i32, d.to_vec()));
            self.skip_samples = 0;
        }
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_garbage() {
        assert_eq!(probe_bytes(b"hello world, not mp3 at all........"), 0);
        assert_eq!(probe_bytes(&[0u8; 100]), 0);
    }

    /// MPEG1 layer III 128 kbit/s 44100 Hz stereo frames (417 bytes each).
    fn frame_chain(n: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for _ in 0..n {
            data.extend_from_slice(&0xFFFB_9000u32.to_be_bytes());
            data.resize(data.len() + 417 - 4, 0);
        }
        data
    }

    #[test]
    fn probe_frame_chain_scores() {
        // first_frames >= 7 -> AVPROBE_SCORE_EXTENSION + 2
        assert_eq!(probe_bytes(&frame_chain(8)), 52);
        // max_frames >= 4 and buf_size < 2 * max_framesizes -> score / 2
        assert_eq!(probe_bytes(&frame_chain(4)), 25);
        // one or two frames -> minimal score
        assert_eq!(probe_bytes(&frame_chain(2)), 1);
        assert_eq!(probe_bytes(&frame_chain(1)), 1);
    }

    #[test]
    fn probe_id3v2_fallback_and_probe_buf_max() {
        // A tag that claims more bytes than the probe buffer: the ID3v2
        // fallback tier applies (no MPEG frames found).
        let mut data = b"ID3\x04\x00\x00\x7f\x7f\x7f\x7f".to_vec();
        data.resize(4096, 0);
        // p->buf_size < PROBE_BUF_MAX -> AVPROBE_SCORE_EXTENSION / 4
        assert_eq!(probe_bytes(&data), 12);
        // At PROBE_BUF_MAX the larger fallback score is used.
        data.resize(1 << 20, 0);
        assert_eq!(probe_bytes(&data), 48);
    }

    #[test]
    fn header_parse() {
        // MPEG1 Layer III 128k 44100 no padding: 0xFFFB 0x90 0x00
        let h = parse_header(0xFFFB_9000).unwrap();
        assert_eq!(h.layer, 3);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.sample_rate_index, 0);
        assert_eq!(h.frame_size, (128_000 * 144) / 44100);
        assert_eq!(h.spf, 1152);
        assert_eq!(h.channels, 2);
        assert_eq!(h.bitrate_index, 9);
        assert_eq!(h.error_protection, 0);
        // ff_mpa_encode_header round trip
        assert_eq!(h.encode_header(), 0xFFFB_9000);

        // MPEG2.5 layer III (version bits 00): sample rate >> 2, spf 576.
        let h25 = parse_header(0xFFE3_8000).unwrap();
        assert_eq!(h25.sample_rate, 11025);
        assert_eq!(h25.spf, 576);
        assert_eq!(h25.lsf, 1);
        assert_eq!(h25.layer, 3);
    }

    #[test]
    fn free_format_header_decodes_without_frame_size() {
        // bitrate index 0: avpriv_mpegaudio_decode_header2 returns 1 and
        // leaves frame_size/bit_rate zero (check() treats it as wrong).
        let h = parse_header(0xFFFB_0000).unwrap();
        assert_eq!(h.frame_size, 0);
        assert_eq!(h.bit_rate, 0);
        assert_eq!(h.bitrate_index, 0);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.spf, 1152);
    }

    #[test]
    fn itunes_smpb_parse() {
        // reserved priming remainder samples
        assert_eq!(
            itunes_parse_smpb(" 00000000 00000840 000001C0 000000000001F40"),
            Some((0x840, 0x1C0, 0x1F40))
        );
        assert_eq!(itunes_parse_smpb("0 0 0 0"), Some((0, 0, 0)));
        assert_eq!(itunes_parse_smpb("0\t0\n0 0"), Some((0, 0, 0)));
        // four conversions required
        assert_eq!(itunes_parse_smpb("0 0 0"), None);
        assert_eq!(itunes_parse_smpb(""), None);
        // counts are capped at 2^40 (inclusive)
        assert_eq!(
            itunes_parse_smpb("0 0 0 10000000000"),
            Some((0, 0, 1 << 40))
        );
        assert_eq!(itunes_parse_smpb("0 0 0 10000000001"), None);
        assert_eq!(itunes_parse_smpb("0 10000000001 0 0"), None);
        // a 17th digit would shift every following field
        assert_eq!(itunes_parse_smpb("00000000000000001 0 0 0"), None);
        assert_eq!(itunes_parse_smpb("garbage"), None);
    }

    #[test]
    fn itunes_smpb_sscanf_sign_and_0x_forms() {
        // Optional + / - signs and 0x / 0X prefixes, as C libc sscanf
        // "%16" SCNx64 "%n ..." accepts them.
        assert_eq!(
            itunes_parse_smpb(" -0x0 +0x840 0X1C0 0x1F40"),
            Some((0x840, 0x1C0, 0x1F40))
        );
        assert_eq!(
            itunes_parse_smpb("0x0 +0x0 -0x0 0X0"),
            Some((0, 0, 0))
        );
        // A negative field wraps to u64 (two's complement) and then trips
        // the 2^40 cap.
        assert_eq!(scan_hex16(b"-1", 0), Some((u64::MAX, 2)));
        assert_eq!(itunes_parse_smpb("0 -1 0 0"), None);
        assert_eq!(itunes_parse_smpb("0 0 -0x1 0"), None);
        // The 16-character width includes the sign and the 0x prefix.
        assert_eq!(scan_hex16(b"0x1234567890abcd", 0), Some((0x1234_5678_90ab_cd, 16)));
        assert_eq!(
            scan_hex16(b"0x1234567890abcdef", 0),
            Some((0x1234_5678_90ab_cd, 16))
        );
        assert_eq!(
            scan_hex16(b"+0000000000000010", 0),
            Some((1, 16))
        );
        assert_eq!(
            scan_hex16(b"-0000000000000010", 0),
            Some((u64::MAX, 16))
        );
        // Leading whitespace is skipped and does not count towards the width.
        assert_eq!(scan_hex16(b"   0x10", 0), Some((16, 7)));
        // A 0x prefix without a following digit is a matching failure.
        assert_eq!(scan_hex16(b"0x", 0), None);
        assert_eq!(scan_hex16(b"0x 1", 0), None);
        assert_eq!(scan_hex16(b"-0x", 0), None);
        assert_eq!(scan_hex16(b"0xg", 0), None);
        assert_eq!(itunes_parse_smpb("0x 1 2 3"), None);
    }

    #[test]
    fn demuxer_options_and_class() {
        let opts = mp3_demuxer_options();
        assert_eq!(opts.len(), 1);
        let o = &opts[0];
        assert_eq!(o.name, "usetoc");
        assert_eq!(o.help, "use table of contents");
        assert_eq!(o.offset, 28);
        assert_eq!(o.type_, AVOptionType::BOOL);
        assert_eq!(o.default_val, OptDefaultValue::Int(0));
        assert_eq!((o.min, o.max), (0.0, 1.0));
        assert_eq!(o.flags, AV_OPT_FLAG_DECODING_PARAM);
        assert!(o.unit.is_none());

        let class = mp3_demuxer_class();
        assert_eq!(class.class_name, "mp3");
        assert_eq!(class.category, class_category::DEMUXER);
        assert_eq!(class.version, LIBAVUTIL_VERSION_INT);
        assert_eq!(class.default_item_name(), "mp3");
        assert_eq!(class.option.len(), 1);

        let mut out = String::new();
        rustmpeg_util::opt::av_opt_show2(&Mp3Demuxer::new().option_object(), &mut out, 3, 0);
        assert_eq!(
            out,
            "mp3 AVOptions:\n  -usetoc            <boolean>    .D......... use table of contents (default false)\n"
        );
    }

    #[test]
    fn demuxer_option_bridge_set_get() {
        let mut d = Mp3Demuxer::new();
        assert!(!d.usetoc);
        assert_eq!(d.get_option("usetoc"), Ok("false".to_string()));
        d.set_option("usetoc", Some("1")).unwrap();
        assert!(d.usetoc);
        assert_eq!(d.get_option("usetoc"), Ok("true".to_string()));
        d.set_option("usetoc", Some("false")).unwrap();
        assert!(!d.usetoc);
        assert_eq!(d.get_option("usetoc"), Ok("false".to_string()));
        assert_eq!(d.set_option("usetoc", Some("2")), Err(-22));
        assert_eq!(
            d.set_option("missing", Some("1")),
            Err(rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND)
        );
        assert_eq!(
            d.get_option("missing"),
            Err(rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND)
        );
    }

    #[test]
    fn itunes_smpb_lookup_keys() {
        let md = |k: &str| vec![(k.to_string(), "v".to_string())];
        assert_eq!(find_itunes_smpb(&md("iTunSMPB")), Some("v"));
        assert_eq!(find_itunes_smpb(&md("comment-iTunSMPB")), Some("v"));
        assert_eq!(find_itunes_smpb(&md("comment-iTunSMPB-eng")), Some("v"));
        assert_eq!(find_itunes_smpb(&md("comment-iTunSMPB-xy")), None);
        assert_eq!(find_itunes_smpb(&md("title")), None);
        // the first matching key wins in dictionary order
        let both = vec![
            ("comment-iTunSMPB-eng".to_string(), "a".to_string()),
            ("iTunSMPB".to_string(), "b".to_string()),
        ];
        assert_eq!(find_itunes_smpb(&both), Some("a"));
    }

    #[test]
    fn vbri_tag_fields() {
        // one MPEG1 layer III frame header + VBRI at base + 36
        let mut data = vec![0u8; 4 + 32 + 18];
        data[0..4].copy_from_slice(&0xFFFB_9000u32.to_be_bytes());
        let p = 4 + 32;
        data[p..p + 4].copy_from_slice(b"VBRI");
        data[p + 4..p + 6].copy_from_slice(&1u16.to_be_bytes());
        data[p + 10..p + 14].copy_from_slice(&12345u32.to_be_bytes());
        data[p + 14..p + 18].copy_from_slice(&67u32.to_be_bytes());
        assert_eq!(parse_vbri_tag(&data, 0), Some((12345, 67)));
        // wrong version is ignored
        data[p + 4..p + 6].copy_from_slice(&2u16.to_be_bytes());
        assert_eq!(parse_vbri_tag(&data, 0), None);
    }
}
