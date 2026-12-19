//! MP2/3 (MPEG audio layer 2/3) container — port of `libavformat/mp3dec.c`:
//! probe by chained-frame validation, packets are whole MPEG audio frames
//! split on the header frame_size (upstream hands the bitstream parser
//! 1024-byte chunks; our frame-split model matches the resulting packets).
//! Xing/Info tag parsing supplies frame count, duration and LAME
//! gapless padding (`initial_padding`); VBRI tags and Apple iTunSMPB comments
//! supply the same information when no LAME extension is present.
//!
//! Documented limits (all from `mp3dec.c`): the Xing TOC is skipped but not
//! turned into index entries and `read_seek`/`mp3_sync` is not implemented
//! (the local `InputFormat` has no index plumbing into `AVStream`); ReplayGain
//! from the LAME extension is not exported; ID3v1 tags at the end of the file
//! are not read (ID3v2 metadata is parsed for iTunSMPB only).

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

pub mod id3v2;
pub mod id3v2enc;

const BITRATE_TAB: [[[u16; 15]; 3]; 2] = [
    [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    ],
    [
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];
const FREQ_TAB: [i32; 3] = [44100, 48000, 32000];

/// lcm of all mp3 sample rates (upstream `avpriv_set_pts_info(st, 64, 1, 14112000)`).
const TB_DEN: i64 = 14112000;
const MP3_MASK: u32 = 0xFFFE_0CCF;
const MP3_DECODER_DELAY: i64 = 529;

#[derive(Debug, Clone, Copy)]
struct Hdr {
    lsf: i32,
    layer: i32,
    sample_rate: i32,
    channels: i32,
    bit_rate: i32,
    frame_size: usize,
    spf: i32,
}

fn check_header(header: u32) -> bool {
    // ff_mpa_check_header
    (header & 0xffe0_0000) == 0xffe0_0000
        && (header & (3 << 19)) != 1 << 19
        && (header & (3 << 17)) != 0
        && (header & (0xf << 12)) != 0xf << 12
        && (header & (3 << 10)) != 3 << 10
}

/// `avpriv_mpegaudio_decode_header2` (non-free-format subset).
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
    let bitrate_index = ((header >> 12) & 0xF) as usize;
    let padding = ((header >> 9) & 1) as i32;
    let mode = ((header >> 6) & 3) as i32;
    let channels = if mode == 3 { 1 } else { 2 };
    if bitrate_index == 0 {
        return None; // free format: unsupported here (upstream parser handles)
    }
    let br = BITRATE_TAB[lsf as usize][(layer - 1) as usize][bitrate_index] as i32;
    let frame_size = match layer {
        1 => ((br * 12000) / sample_rate + padding) * 4,
        2 => (br * 144000) / sample_rate + padding,
        _ => (br * 144000) / (sample_rate << lsf) + padding,
    };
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
    Some(Hdr {
        lsf,
        layer,
        sample_rate,
        channels,
        bit_rate: br * 1000,
        frame_size: frame_size as usize,
        spf,
    })
}

fn rb32(d: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

/// ID3v2 tag length at `data` (0 when absent): syncsafe size + 10 (+footer).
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

/// Port of `mp3_read_probe` scoring tiers. The demuxer declares
/// ID3V2_AUTO, so the framework strips any ID3v2 tag before probing;
/// mirror that here.
pub fn probe_bytes(data: &[u8]) -> i32 {
    let data = &data[id3v2_len(data).min(data.len())..];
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
            let available = h.frame_size.min(end - buf2);
            let mut header_emu = 0;
            let mut buf3 = buf2 + 4;
            while buf3 + 4 <= buf2 + available {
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
            if buf2 >= end {
                whole_used = true;
            }
        }
        buf += 1;
    }
    let buf_size = data.len() as i64;
    const EXT: i32 = 50;
    if first_frames >= 7 {
        EXT + 2
    } else if max_frames > 200 && buf_size < 2 * max_framesizes as i64 {
        EXT
    } else if max_frames >= 4 && buf_size < 2 * max_framesizes as i64 {
        EXT / 2
    } else if id3v2_len(&data[buf0..]) > 0 && 2 * id3v2_len(&data[buf0..]) as i64 >= buf_size {
        if buf_size < 4096 {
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
}

/// Xing/Info tag on the first frame.
fn parse_info_tag(data: &[u8], frame_off: usize, h: &Hdr) -> VbrTag {
    // xing_offtbl[lsf==1][mono]
    let off = match (h.lsf == 1, h.channels == 1) {
        (false, false) => 32,
        (false, true) => 17,
        (true, false) => 17,
        (true, true) => 9,
    };
    let p = frame_off + 4 + off;
    if p + 4 > data.len() || (&data[p..p + 4] != b"Xing" && &data[p..p + 4] != b"Info") {
        return VbrTag::default();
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
    if flags & 0x04 != 0 {
        // TOC: 100 bytes (read_xing_toc fills the index; no index here)
        q += 100;
    }
    if flags & 0x08 != 0 {
        q += 4;
    }
    // LAME extension: 9-byte version, rev, lowpass, peak(4), rgain(2+2),
    // flags, abr, delays(3: start_pad<<12 | end_pad), misc, gain, preset(2),
    // musiclen(4), musiccrc(2), infocrc(2)
    if q + 9 <= data.len() {
        let ver = &data[q..q + 9];
        t.lame = ver.starts_with(b"LAME") || ver.starts_with(b"Lavf") || ver.starts_with(b"Lavc");
        if t.lame {
            let dpos = q + 9 + 1 + 1 + 4 + 2 + 2 + 1 + 1;
            if dpos + 3 <= data.len() {
                let v = ((data[dpos] as u32) << 16)
                    | ((data[dpos + 1] as u32) << 8)
                    | data[dpos + 2] as u32;
                t.start_pad = (v >> 12) as i64;
                t.end_pad = (v & 4095) as i64;
            }
        }
    }
    t
}

/// `mp3_parse_vbri_tag`: VBRI header 32 bytes after the MPEG header.
/// Returns (stream bytes, frame count).
fn parse_vbri_tag(data: &[u8], base: usize) -> Option<(u64, u64)> {
    let p = base + 4 + 32;
    if p + 18 > data.len() || &data[p..p + 4] != b"VBRI" {
        return None;
    }
    let version = u16::from_be_bytes([data[p + 4], data[p + 5]]);
    if version != 1 {
        return None;
    }
    // skip delay (2) and quality (2)
    let header_filesize = rb32(data, p + 10) as u64;
    let frames = rb32(data, p + 14) as u64;
    Some((header_filesize, frames))
}

/// `find_itunes_smpb`: a COMM language key, a TXXX description key, or the
/// bare key (files remuxed by older versions).
fn find_itunes_smpb(metadata: &[(String, String)]) -> Option<&str> {
    const COMMENT: &str = "comment-iTunSMPB";
    for (k, v) in metadata {
        if let Some(lang) = k.strip_prefix(COMMENT) {
            // und and xxx come without a suffix, the rest as a three letter one.
            if lang.is_empty() || (lang.starts_with('-') && lang.len() == 4) {
                return Some(v);
            }
        }
    }
    metadata
        .iter()
        .find(|(k, _)| k == "iTunSMPB")
        .map(|(_, v)| v.as_str())
}

/// One `%16llx` conversion of C `sscanf` in its plain form (no sign or `0x`
/// prefix, which the tag format never uses): skip whitespace, at most 16 hex
/// digits. Returns (value, position after the field).
fn scan_hex16(b: &[u8], mut i: usize) -> Option<(u64, usize)> {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut v: u64 = 0;
    let mut n = 0usize;
    while i < b.len() && n < 16 && b[i].is_ascii_hexdigit() {
        v = v.wrapping_mul(16).wrapping_add(u64::from((b[i] as char).to_digit(16).unwrap()));
        i += 1;
        n += 1;
    }
    if n == 0 {
        return None;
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
    let version = &data[q..q + 9];
    if !(version.starts_with(b"LAME") || version.starts_with(b"Lavf") || version.starts_with(b"Lavc")) {
        return None;
    }
    let stored = u16::from_be_bytes([data[crc_pos], data[crc_pos + 1]]) as u32;
    let tab = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc16AnsiLe)?;
    let computed = rustmpeg_util::av_crc(tab, 0, &data[frame_off..crc_pos]);
    if computed != stored {
        return None;
    }
    let end = version.iter().position(|&b| b == 0).unwrap_or(version.len());
    Some(String::from_utf8_lossy(&version[..end]).into_owned())
}

#[derive(Debug, Default)]
pub struct Mp3Demuxer {
    data: Vec<u8>,
    pos: usize,
    next_pts: i64,
    started: bool,
    sample_rate: i32,
}

impl Mp3Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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
                if first.is_none() {
                    // framesize sanity: must fit (or be last partial)
                    if h.frame_size >= 4 {
                        first = Some((off, h));
                    }
                }
                let next = off + h.frame_size;
                if let Some(h2) = self.frame_at(next) {
                    if h2.sample_rate == h.sample_rate && h2.layer == h.layer {
                        return Some((off, h));
                    }
                }
            }
            off += 1;
        }
        first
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
        let start0 = id3v2_len(&self.data);
        let (off, h) = self.find_frame(start0).ok_or(AVERROR_INVALIDDATA)?;
        self.pos = off;
        self.sample_rate = h.sample_rate;

        let codec_id = match h.layer {
            1 => AV_CODEC_ID_MP1,
            2 => AV_CODEC_ID_MP2,
            _ => AV_CODEC_ID_MP3,
        };

        // mp3_parse_vbr_tags: Xing/Info, VBRI and iTunSMPB all live on the
        // first frame right after the ID3v2 tag (the demuxer may resync over
        // junk later, but the tag parse uses that first header).
        let mut vbr = VbrTag::default();
        let mut xing_enc = None;
        let mut itunes: Option<(i64, i64, i64)> = None;
        if h.layer == 3 {
            if let Some(h0) = self.frame_at(start0) {
                vbr = parse_info_tag(&self.data, start0, &h0);
                if vbr.found {
                    // invalid concatenated file detection: a file larger
                    // than the Xing-declared size by >1/16 drops the frame
                    // count and falls back to the bitrate estimate.
                    let fsize = (self.data.len() - start0) as u64;
                    if fsize != 0 && vbr.header_filesize != 0 {
                        let min = fsize.min(vbr.header_filesize);
                        let delta = fsize.max(vbr.header_filesize) - min;
                        if fsize > vbr.header_filesize && delta > min >> 4 {
                            vbr.frames = 0;
                        }
                    }
                    xing_enc = xing_encoder_tag(&self.data, start0, &h0);
                }
                if let Some((filesize, frames)) = parse_vbri_tag(&self.data, start0) {
                    vbr.header_filesize = filesize;
                    vbr.frames = frames;
                }
                // A LAME extension already described the padding, else the
                // Apple comment (iTunSMPB) carries priming/remainder/samples.
                if !vbr.lame && start0 > 0 {
                    let md = leading_id3v2_metadata(&self.data[..start0]);
                    if let Some(value) = find_itunes_smpb(&md) {
                        if let Some((priming, remainder, samples)) = itunes_parse_smpb(value) {
                            if priming <= 16384
                                && samples != 0
                                && (vbr.frames == 0
                                    || priming + samples + remainder
                                        == vbr.frames as i64 * h0.spf as i64)
                            {
                                itunes = Some((priming, remainder, samples));
                            }
                        }
                    }
                }
                // Skip the VBR tag frame when it carried frame/size info.
                if vbr.frames != 0 || vbr.header_filesize != 0 {
                    self.pos = start0 + h0.frame_size;
                }
            }
        }
        let initial_padding = if let Some((priming, _, _)) = itunes {
            // Contrary to the LAME tag, the priming count covers the
            // decoder delay.
            priming as i32
        } else if vbr.lame && (vbr.start_pad > 0 || vbr.end_pad > 0) {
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
        let tb = rustmpeg_util::AVRational::new(1, TB_DEN as i32);
        let to_tb = |samples: i64| -> i64 {
            // av_rescale_q(samples, {1, sample_rate}, tb)
            (samples as i128 * TB_DEN as i128 / h.sample_rate.max(1) as i128) as i64
        };

        // duration: VBR tag frame count when present, else filesize/bitrate
        // estimate (upstream estimate_timings_from_bitrate: single rescale
        // from bytes to stream tb, no intermediate sample truncation)
        let mut dur_samples: i64 = 0;
        let mut dur_tb_est: i64 = 0;
        if let Some((_, _, samples)) = itunes {
            dur_samples = samples;
        } else if vbr.frames > 0 {
            dur_samples = vbr.frames as i64 * h.spf as i64 - vbr.start_pad - vbr.end_pad;
        } else if h.bit_rate > 0 {
            // estimate_timings_from_bitrate over the bytes left after the
            // header (the VBR tag frame is already skipped above).
            let audio_bytes = self.data.len().saturating_sub(self.pos) as i128;
            let br = h.bit_rate as i128;
            dur_tb_est = ((audio_bytes * 8 * TB_DEN as i128 + br / 2) / br) as i64;
            dur_samples = (dur_tb_est as i128 * h.sample_rate as i128 / TB_DEN as i128) as i64;
        }

        let st_start = if initial_padding != 0 {
            to_tb(initial_padding as i64)
        } else {
            0
        };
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
                let den = vbr.frames as i128 * h.spf as i128;
                st.codecpar.bit_rate = ((vbr.header_filesize as i128 * 8 * h.sample_rate as i128
                    + den / 2)
                    / den) as i64;
            }
            st.codecpar.initial_padding = initial_padding;
            st.codecpar.trailing_padding = trailing_padding;
            st.codecpar.frame_size = h.spf;
            st.time_base = tb;
            st.start_time = st_start;
            if dur_samples > 0 {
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
            ctx.duration = ((dur_tb_est as i128 * 1_000_000 + TB_DEN as i128 / 2) / TB_DEN as i128) as i64;
        } else if dur_samples > 0 {
            ctx.duration = ((dur_samples as i128 * 1_000_000 + sr / 2) / sr) as i64;
        }
        // overall bitrate: filesize * 8 / duration (upstream
        // update_stream_timings)
        if ctx.duration > 0 {
            ctx.bit_rate = (self.data.len() as i128 * 8 * 1_000_000 / ctx.duration as i128) as i64;
        }
        self.started = true;
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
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
        Ok(pkt)
    }
}

#[derive(Debug, Default)]
pub struct Mp3Muxer {
    started: bool,
}

impl Mp3Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for Mp3Muxer {
    fn name(&self) -> &'static str {
        "mp3"
    }

    fn long_name(&self) -> &'static str {
        "MP2/3 (MPEG audio layer 2/3)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or(-22)?;
        if st.codecpar.codec_id != AV_CODEC_ID_MP3 && st.codecpar.codec_id != AV_CODEC_ID_MP2 {
            return Err(-22);
        }
        self.started = true;
        ctx.format_name = "mp3".to_string();
        Ok(())
    }

    fn write_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_garbage() {
        assert_eq!(probe_bytes(b"hello world, not mp3 at all........"), 0);
    }

    #[test]
    fn header_parse() {
        // MPEG1 Layer III 128k 44100 no padding: 0xFFFB 0x90 0x00
        let h = parse_header(0xFFFB_9000).unwrap();
        assert_eq!(h.layer, 3);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.frame_size, (128_000 * 144) / 44100);
        assert_eq!(h.spf, 1152);
        assert_eq!(h.channels, 2);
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
