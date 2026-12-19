//! IFF (Interchange File Format) demuxer - port of `libavformat/iff.c`
//! (`iff_probe`, `iff_read_header`, `iff_read_packet`, `read_dst_frame`,
//! `parse_dsd_diin`, `parse_dsd_prop`, `get_anim_duration`,
//! `get_sbdy_offset`), FFmpeg release/9.1.
//!
//! Covers the upstream forms: 8SVX/16SV audio, MAUD audio, ILBM/PBM/ACBM/
//! DEEP/RGB8/RGBN still images, ANIM movies (with SBDY audio chunks) and
//! DSDIFF (`FRM8` + `DSD `/`DST `) including DST frames.
//!
//! Scope notes (local model, same as the DSF port):
//! - Metadata goes to `AVFormatContext.metadata` / `AVStream.metadata`; values
//!   are the C strings up to the first NUL (what `av_dict_set` copies),
//!   decoded as UTF-8 (lossy for non-UTF-8 bytes).
//! - The `ID3 ` chunk inside a DSDIFF `PROP` is located and skipped exactly
//!   like `ff_id3v2_read` (including the `max_search_size` bounds and the
//!   v2.4 footer), but ID3 metadata and attached pictures are not exposed:
//!   this port has no ID3v2 module (same documented limit as `dsfdec.c`).
//! - `av_log`/`avpriv_request_sample` side effects are not reproduced; the
//!   returned error codes are.
//! - `av_assert0(0)` in `iff_read_packet` is unreachable after the header
//!   validation; the port returns `AVERROR_INVALIDDATA` there instead of
//!   aborting.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::avcodec::av_get_bits_per_sample;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, AVStream};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_ABGR, AV_PIX_FMT_ARGB, AV_PIX_FMT_BGRA, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGBA,
};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
};

const fn fourcc(s: [u8; 4]) -> u32 {
    u32::from_le_bytes(s)
}

const ID_8SVX: u32 = fourcc(*b"8SVX");
const ID_16SV: u32 = fourcc(*b"16SV");
const ID_MAUD: u32 = fourcc(*b"MAUD");
const ID_MHDR: u32 = fourcc(*b"MHDR");
const ID_MDAT: u32 = fourcc(*b"MDAT");
const ID_VHDR: u32 = fourcc(*b"VHDR");
#[allow(dead_code)]
const ID_ATAK: u32 = fourcc(*b"ATAK");
#[allow(dead_code)]
const ID_RLSE: u32 = fourcc(*b"RLSE");
const ID_CHAN: u32 = fourcc(*b"CHAN");
const ID_PBM: u32 = fourcc(*b"PBM ");
const ID_ILBM: u32 = fourcc(*b"ILBM");
const ID_BMHD: u32 = fourcc(*b"BMHD");
const ID_DGBL: u32 = fourcc(*b"DGBL");
const ID_CAMG: u32 = fourcc(*b"CAMG");
const ID_CMAP: u32 = fourcc(*b"CMAP");
const ID_ACBM: u32 = fourcc(*b"ACBM");
const ID_DEEP: u32 = fourcc(*b"DEEP");
const ID_RGB8: u32 = fourcc(*b"RGB8");
const ID_RGBN: u32 = fourcc(*b"RGBN");
const ID_DSD: u32 = fourcc(*b"DSD ");
const ID_DST: u32 = fourcc(*b"DST ");
#[allow(dead_code)]
const ID_DSTC: u32 = fourcc(*b"DSTC");
const ID_DSTF: u32 = fourcc(*b"DSTF");
const ID_FRTE: u32 = fourcc(*b"FRTE");
const ID_ANIM: u32 = fourcc(*b"ANIM");
const ID_ANHD: u32 = fourcc(*b"ANHD");
#[allow(dead_code)]
const ID_DLTA: u32 = fourcc(*b"DLTA");
const ID_DPAN: u32 = fourcc(*b"DPAN");

const ID_FORM: u32 = fourcc(*b"FORM");
const ID_FRM8: u32 = fourcc(*b"FRM8");
const ID_ANNO: u32 = fourcc(*b"ANNO");
const ID_AUTH: u32 = fourcc(*b"AUTH");
#[allow(dead_code)]
const ID_CHRS: u32 = fourcc(*b"CHRS");
const ID_COPYRIGHT: u32 = fourcc(*b"(c) ");
#[allow(dead_code)]
const ID_CSET: u32 = fourcc(*b"CSET");
const ID_FVER_TAG: u32 = fourcc(*b"FVER");
const ID_NAME: u32 = fourcc(*b"NAME");
const ID_TEXT: u32 = fourcc(*b"TEXT");
const ID_ABIT: u32 = fourcc(*b"ABIT");
const ID_BODY: u32 = fourcc(*b"BODY");
const ID_DBOD: u32 = fourcc(*b"DBOD");
const ID_DPEL: u32 = fourcc(*b"DPEL");
const ID_DLOC: u32 = fourcc(*b"DLOC");
const ID_TVDC: u32 = fourcc(*b"TVDC");
const ID_SXHD: u32 = fourcc(*b"SXHD");
const ID_DIIN: u32 = fourcc(*b"DIIN");
const ID_PROP: u32 = fourcc(*b"PROP");
const ID_COMT: u32 = fourcc(*b"COMT");
const ID_SND: u32 = fourcc(*b"SND ");

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// Bytes of IFF extra video data prepended to each video packet.
const IFF_EXTRA_VIDEO_SIZE: usize = 41;

/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = -12;
/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;

/// DSDIFF channel speaker tags (dsd_stereo / dsd_5point0 / dsd_5point1).
const DSD_SLFT: u32 = fourcc(*b"SLFT");
const DSD_SRGT: u32 = fourcc(*b"SRGT");
const DSD_MLFT: u32 = fourcc(*b"MLFT");
const DSD_MRGT: u32 = fourcc(*b"MRGT");
const DSD_C: u32 = fourcc(*b"C   ");
const DSD_LS: u32 = fourcc(*b"LS  ");
const DSD_RS: u32 = fourcc(*b"RS  ");
const DSD_LFE: u32 = fourcc(*b"LFE ");

const DSD_STEREO: [u32; 2] = [DSD_SLFT, DSD_SRGT];
const DSD_5POINT0: [u32; 5] = [DSD_MLFT, DSD_MRGT, DSD_C, DSD_LS, DSD_RS];
const DSD_5POINT1: [u32; 6] = [DSD_MLFT, DSD_MRGT, DSD_C, DSD_LFE, DSD_LS, DSD_RS];

/// `AV_CH_LAYOUT_MONO`.
const CH_MONO: u64 = 0x4;
/// `AV_CH_LAYOUT_STEREO`.
const CH_STEREO: u64 = 0x3;
/// `AV_CH_LAYOUT_5POINT0` (side left/right).
const CH_5POINT0: u64 = 0x607;
/// `AV_CH_LAYOUT_5POINT1` (5.0 + LFE).
const CH_5POINT1: u64 = 0x60f;

// ------------------------------------------------------------------ avio

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    u32::from(avio_r8(io)) << 8 | u32::from(avio_r8(io))
}

fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    u32::from(avio_r8(io))
        | u32::from(avio_r8(io)) << 8
        | u32::from(avio_r8(io)) << 16
        | u32::from(avio_r8(io)) << 24
}

fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    u32::from(avio_r8(io)) << 24
        | u32::from(avio_r8(io)) << 16
        | u32::from(avio_r8(io)) << 8
        | u32::from(avio_r8(io))
}

fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    (u64::from(avio_rb32(io)) << 32) | u64::from(avio_rb32(io))
}

#[allow(dead_code)]
fn avio_rl64(io: &mut dyn AvioRead) -> u64 {
    u64::from(avio_rl32(io)) | (u64::from(avio_rl32(io)) << 32)
}

/// `avio_skip`: seek when possible, else read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> i64 {
    if let Ok(pos) = io.avio_seek(offset, 1) {
        return pos;
    }
    if offset <= 0 {
        return -1;
    }
    let mut left = offset;
    let mut buf = [0u8; 512];
    while left > 0 {
        let want = (left as usize).min(buf.len());
        match io.avio_read(&mut buf[..want]) {
            Ok(0) | Err(_) => break,
            Ok(n) => left -= n as i64,
        }
    }
    -1
}

/// `avio_read` filling `buf` (short only at EOF/error).
fn read_up_to(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(off)
}

/// `ffio_read_size`: exact read, else the upstream error mapping.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let size = buf.len() as i32;
    let ret = match read_up_to(io, buf) {
        Ok(n) => n as i32,
        Err(e) => e,
    };
    if ret == size {
        return ret;
    }
    if ret < 0 && ret != AVERROR_EOF {
        return ret;
    }
    AVERROR_INVALIDDATA
}

/// `av_get_packet`: read up to `size` bytes; an empty result is AVERROR_EOF.
fn av_get_packet(io: &mut dyn AvioRead, size: i32) -> Result<AVPacket, i32> {
    if size < 0 || size > i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32 {
        return Err(EINVAL);
    }
    let pos = io.avio_tell();
    let mut data = vec![0u8; size as usize];
    let ret = read_up_to(io, &mut data)?;
    if ret == 0 {
        return Err(AVERROR_EOF);
    }
    data.truncate(ret);
    let mut pkt = AVPacket::new(&data);
    pkt.pos = pos;
    Ok(pkt)
}

/// C string view of a zero-terminated byte buffer (up to the first NUL).
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// `av_dict_set(&st->metadata, key, value, 0)` on the Vec-backed stream
/// dictionary: case-insensitive lookup, swap-remove, append (dict.c order).
fn stream_dict_set(st: &mut AVStream, key: &str, value: &str) {
    if let Some(pos) = st
        .metadata
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        st.metadata.swap_remove(pos);
    }
    st.metadata.push((key.to_string(), value.to_string()));
}

// ------------------------------------------------------- bytestream2 subset

/// Minimal `GetByteContext`: checked reads return 0 without advancing,
/// `skip` clamps to the end.
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn init(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn bytes_left(&self) -> u32 {
        (self.buf.len() - self.pos) as u32
    }
    fn tell(&self) -> usize {
        self.pos
    }
    fn skip(&mut self, n: u32) {
        // bytestream2_skip: FFMIN(bytes_left, size)
        self.pos += (n as usize).min(self.buf.len() - self.pos);
    }
    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() >= 4 {
            let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
            self.pos += 4;
            v
        } else {
            0
        }
    }
    fn get_be32(&mut self) -> u32 {
        if self.bytes_left() >= 4 {
            let v = u32::from_be_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
            self.pos += 4;
            v
        } else {
            0
        }
    }
}

// --------------------------------------------------------------- demuxer

/// IFF demuxer state (`IffDemuxContext`; unsigned fields keep the C widths
/// and the `-1` sentinels are `u32::MAX`).
#[derive(Debug)]
pub struct IffDemuxer {
    is_64bit: i32,
    body_pos: i64,
    body_end: i64,
    sbdy_pos: i64,
    resume_pos: i64,
    body_size: u32,
    svx8_compression: i32,
    maud_bits: u32,
    maud_compression: u32,
    bitmap_compression: u32,
    bpp: u32,
    ham: u32,
    flags: u32,
    transparency: u32,
    masking: u32,
    tvdc: [u8; 32],
    form_tag: u32,
    audio_stream_index: i32,
    video_stream_index: i32,
}

impl Default for IffDemuxer {
    fn default() -> Self {
        Self {
            is_64bit: 0,
            body_pos: 0,
            body_end: 0,
            sbdy_pos: 0,
            resume_pos: 0,
            body_size: 0,
            svx8_compression: 0,
            maud_bits: 0,
            maud_compression: 0,
            bitmap_compression: 0,
            bpp: 0,
            ham: 0,
            flags: 0,
            transparency: 0,
            masking: 0,
            tvdc: [0; 32],
            form_tag: 0,
            audio_stream_index: 0,
            video_stream_index: 0,
        }
    }
}

/// `new_stream`: create the stream once, remembering its index.
fn new_stream(
    ctx: &mut AVFormatContext,
    st: &mut Option<usize>,
    index_ptr: &mut i32,
    codec_type: i32,
) {
    if st.is_none() {
        let s = ctx.new_stream();
        s.codecpar.codec_type = codec_type;
        *index_ptr = s.index;
        *st = Some(s.index as usize);
    }
}

/// `avpriv_set_pts_info(st, bits, 1, rate)`.
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, rate: u32) {
    if rate == 0 {
        // av_reduce rejects a zero denominator; the C helper returns early.
        return;
    }
    st.time_base = AVRational::new(1, rate as i32);
    st.pts_wrap_bits = pts_wrap_bits;
}

impl IffDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `get_metadata`: read `data_size` bytes and set them as metadata.
    fn get_metadata(
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        tag: &str,
        data_size: u32,
    ) -> Result<(), i32> {
        // C: `(data_size + 1) == 0` for unsigned data_size detects UINT_MAX.
        if data_size == u32::MAX {
            return Err(ENOMEM);
        }
        let size = data_size as usize + 1;
        // ffio_read_size takes an `int`: sizes above INT_MAX become negative
        // and avio_read fails with AVERROR(EINVAL).  The C malloc attempt for
        // such sizes is not modelled.
        if data_size > i32::MAX as u32 {
            return Err(EINVAL);
        }
        // When the input size is known, a short read is detectable up front:
        // avoid a multi-gigabyte allocation for truncated chunks (C would
        // malloc then fail the read with the same AVERROR_INVALIDDATA).
        let avail = io.avio_size();
        if avail >= 0 && i64::from(data_size) > avail - io.avio_tell() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut buf = Vec::new();
        if buf.try_reserve_exact(size).is_err() {
            return Err(ENOMEM);
        }
        buf.resize(size, 0u8);
        let res = ffio_read_size(io, &mut buf[..data_size as usize]);
        if res < 0 {
            return Err(res);
        }
        let value = c_string(&buf);
        let ret = av_dict_set(&mut ctx.metadata, Some(tag), Some(&value), 0);
        if ret != 0 {
            return Err(ret);
        }
        Ok(())
    }

    /// `read_id3`: the `ff_id3v2_read` skip loop (metadata/APIC not ported).
    fn read_id3(io: &mut dyn AvioRead, max_search_size: i64) {
        const ID3V2_HEADER_SIZE: i64 = 10;
        if max_search_size != 0 && max_search_size < ID3V2_HEADER_SIZE {
            return;
        }
        let start = io.avio_tell();
        loop {
            let off = io.avio_tell();
            if max_search_size != 0
                && off - start >= max_search_size - ID3V2_HEADER_SIZE
            {
                let _ = io.avio_seek(off, 0);
                break;
            }
            let mut hdr = [0u8; 10];
            let n = match read_up_to(io, &mut hdr) {
                Ok(n) => n,
                Err(_) => 0,
            };
            if n != 10 {
                let _ = io.avio_seek(off, 0);
                break;
            }
            // ff_id3v2_match
            let matched = &hdr[0..3] == b"ID3"
                && hdr[3] != 0xff
                && hdr[4] != 0xff
                && (hdr[6] & 0x80) == 0
                && (hdr[7] & 0x80) == 0
                && (hdr[8] & 0x80) == 0
                && (hdr[9] & 0x80) == 0;
            if !matched {
                let _ = io.avio_seek(off, 0);
                break;
            }
            let len = i64::from(
                u32::from(hdr[6] & 0x7f) << 21
                    | u32::from(hdr[7] & 0x7f) << 14
                    | u32::from(hdr[8] & 0x7f) << 7
                    | u32::from(hdr[9] & 0x7f),
            );
            let end = off + ID3V2_HEADER_SIZE;
            if end > i64::MAX - len - 10 {
                return;
            }
            let mut end = end + len;
            // Footer, always 10 bytes, skipped over.
            if hdr[3] == 4 && hdr[5] & 0x10 != 0 {
                end += 10;
            }
            let _ = io.avio_seek(end, 0);
        }
    }

    /// `parse_dsd_diin`.
    fn parse_dsd_diin(
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        _st: usize,
        eof: u64,
    ) -> Result<(), i32> {
        while (io.avio_tell().saturating_add(12) as u64) <= eof && !io.avio_eof() {
            let tag = avio_rl32(io);
            let size = avio_rb64(io);
            let orig_pos = io.avio_tell() as u64;
            let mut metadata_tag: Option<&'static str> = None;

            if size >= i64::MAX as u64 {
                return Err(AVERROR_INVALIDDATA);
            }

            match tag {
                t if t == fourcc(*b"DIAR") => metadata_tag = Some("artist"),
                t if t == fourcc(*b"DITI") => metadata_tag = Some("title"),
                _ => {}
            }

            if let Some(mt) = metadata_tag {
                if size > 4 {
                    let tag_size = avio_rb32(io);
                    // FFMIN(tag_size, size - 4) promotes to uint64, then is
                    // truncated back to the unsigned parameter.
                    let n = u64::from(tag_size).min(size - 4) as u32;
                    Self::get_metadata(ctx, io, mt, n)?;
                }
            }

            let consumed = io.avio_tell() as u64;
            let skip = size
                .wrapping_sub(consumed.wrapping_sub(orig_pos))
                .wrapping_add(size & 1);
            avio_skip(io, skip as i64);
        }
        Ok(())
    }

    /// `parse_dsd_prop`.
    fn parse_dsd_prop(
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        st: usize,
        eof: u64,
    ) -> Result<(), i32> {
        while (io.avio_tell().saturating_add(12) as u64) <= eof && !io.avio_eof() {
            let tag = avio_rl32(io);
            let size = avio_rb64(io);
            let orig_pos = io.avio_tell() as u64;

            if size >= i64::MAX as u64 {
                return Err(AVERROR_INVALIDDATA);
            }

            match tag {
                t if t == fourcc(*b"ABSS") => {
                    if size < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let hour = avio_rb16(io);
                    let min = avio_r8(io);
                    let sec = avio_r8(io);
                    let abss = format!(
                        "{:02}h:{:02}m:{:02}s:{}",
                        hour,
                        min,
                        sec,
                        // C passes unsigned avio_rb32() to %d.
                        avio_rb32(io) as i32
                    );
                    stream_dict_set(&mut ctx.streams[st], "absolute_start_time", &abss);
                }
                t if t == fourcc(*b"CHNL") => {
                    if size < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    // C sets order = UNSPEC and the channel count, leaving
                    // the mask union untouched.
                    let nb = avio_rb16(io) as i32;
                    ctx.streams[st].codecpar.ch_layout.nb_channels = nb;
                    if size < 2 + (nb as u64).wrapping_mul(4) || nb == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if nb > 6 {
                        // avpriv_request_sample: break out of the switch.
                    } else {
                        let mut dsd_layout = [0u32; 6];
                        for item in dsd_layout.iter_mut().take(nb as usize) {
                            *item = avio_rl32(io);
                        }
                        let n = nb as usize;
                        let mut matched: Option<u64> = None;
                        if n == DSD_STEREO.len() && dsd_layout[..n] == DSD_STEREO {
                            matched = Some(CH_STEREO);
                        } else if n == DSD_5POINT0.len() && dsd_layout[..n] == DSD_5POINT0 {
                            matched = Some(CH_5POINT0);
                        } else if n == DSD_5POINT1.len() && dsd_layout[..n] == DSD_5POINT1 {
                            matched = Some(CH_5POINT1);
                        }
                        if let Some(mask) = matched {
                            ctx.streams[st].codecpar.ch_layout.mask = mask;
                            ctx.streams[st].codecpar.ch_layout.nb_channels =
                                mask.count_ones() as i32;
                        }
                    }
                }
                t if t == fourcc(*b"CMPR") => {
                    if size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let tag2 = avio_rl32(io);
                    let par = &mut ctx.streams[st].codecpar;
                    par.codec_tag = tag2;
                    par.codec_id = match tag2 {
                        t if t == ID_DSD => AV_CODEC_ID_DSD_MSBF,
                        t if t == ID_DST => AV_CODEC_ID_DST,
                        _ => AV_CODEC_ID_NONE,
                    };
                    if par.codec_id == AV_CODEC_ID_NONE {
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    par.format = rustmpeg_util::AV_SAMPLE_FMT_DSD;
                }
                t if t == fourcc(*b"FS  ") => {
                    if size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    ctx.streams[st].codecpar.sample_rate = (avio_rb32(io) / 8) as i32;
                }
                t if t == fourcc(*b"ID3 ") => {
                    // max_search_size is an unsigned int parameter in C.
                    Self::read_id3(io, i64::from(size as u32));
                    let consumed = (io.avio_tell() as u64).wrapping_sub(orig_pos);
                    if size < consumed {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                t if t == fourcc(*b"LSCO") => {
                    if size < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let config = avio_rb16(io);
                    if config != 0xFFFF {
                        const LOUDSPEAKER: [u64; 5] = [CH_STEREO, 0, 0, CH_5POINT0, CH_5POINT1];
                        if (config as usize) < LOUDSPEAKER.len() {
                            let mask = LOUDSPEAKER[config as usize];
                            ctx.streams[st].codecpar.ch_layout.mask = mask;
                            ctx.streams[st].codecpar.ch_layout.nb_channels =
                                mask.count_ones() as i32;
                        }
                        if ctx.streams[st].codecpar.ch_layout.nb_channels == 0 {
                            return Err(AVERROR_PATCHWELCOME);
                        }
                    }
                }
                _ => {}
            }

            let consumed = io.avio_tell() as u64;
            let skip = size
                .wrapping_sub(consumed.wrapping_sub(orig_pos))
                .wrapping_add(size & 1);
            avio_skip(io, skip as i64);
        }
        Ok(())
    }

    /// `read_dst_frame`: `pkt == None` returns Ok after locating the DSTF
    /// data; otherwise one DSTF chunk is read into a packet.
    fn read_dst_frame(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        pkt: Option<&mut AVPacket>,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pkt = pkt;
        while !io.avio_eof() {
            let mut chunk_pos = io.avio_tell();
            if chunk_pos >= self.body_end {
                return Err(AVERROR_EOF);
            }

            let chunk_id = avio_rl32(io);
            let data_size = if self.is_64bit != 0 {
                avio_rb64(io)
            } else {
                u64::from(avio_rb32(io))
            };
            let data_pos = io.avio_tell();

            if data_size < 1 || data_size >= i64::MAX as u64 {
                return Err(AVERROR_INVALIDDATA);
            }

            match chunk_id {
                ID_DSTF => {
                    if pkt.is_none() {
                        self.body_pos = io.avio_tell()
                            - if self.is_64bit != 0 { 12 } else { 8 };
                        self.body_size = (self.body_end - self.body_pos) as u32;
                        return Ok(());
                    }
                    // av_get_packet takes an int size.
                    let mut p = av_get_packet(io, data_size as i32)?;
                    if data_size & 1 != 0 {
                        avio_skip(io, 1);
                    }
                    p.flags |= rustmpeg_util::pkt_flag::KEY;
                    p.stream_index = self.audio_stream_index;
                    p.duration = i64::from(ctx.streams[0].codecpar.sample_rate / 75);
                    p.pos = chunk_pos;
                    if let Some(out) = pkt.as_mut() {
                        **out = p;
                    }

                    chunk_pos = io.avio_tell();
                    if chunk_pos >= self.body_end {
                        return Ok(());
                    }
                    let _ = io.avio_seek(chunk_pos, 0);
                    return Ok(());
                }
                ID_FRTE => {
                    if data_size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let sr = ctx.streams[0].codecpar.sample_rate;
                    // C: avio_rb32() * (uint64_t)sample_rate / 75, assigned to
                    // the int64 duration.
                    let v = u64::from(avio_rb32(io))
                        .wrapping_mul(sr as u64)
                        / 75;
                    ctx.streams[0].duration = v as i64;
                }
                _ => {}
            }

            let consumed = (io.avio_tell() - data_pos) as u64;
            let skip = data_size
                .wrapping_sub(consumed)
                .wrapping_add(data_size & 1);
            avio_skip(io, skip as i64);
        }
        // C's `ret` is initialized to AVERROR_EOF.
        Err(AVERROR_EOF)
    }

    /// `get_anim_duration`: note the C expression `size + size & 1` is
    /// `(size + size) & 1` == 0, so the padding is never skipped.
    fn get_anim_duration(buf: &[u8]) -> u32 {
        let mut gb = ByteCursor::init(buf);
        gb.skip(4);
        while gb.bytes_left() > 8 {
            let chunk = gb.get_le32();
            let size = gb.get_be32();
            if chunk == ID_ANHD {
                if size < 40 {
                    break;
                }
                gb.skip(14);
                return gb.get_be32();
            }
            gb.skip(size.wrapping_add(size) & 1);
        }
        10
    }

    /// `get_sbdy_offset`: same C precedence quirk as `get_anim_duration`.
    fn get_sbdy_offset(buf: &[u8]) -> i64 {
        let mut gb = ByteCursor::init(buf);
        gb.skip(4);
        while gb.bytes_left() > 8 {
            let chunk = gb.get_le32();
            let size = gb.get_be32();
            if chunk == fourcc(*b"SBDY") {
                return gb.tell() as i64;
            }
            gb.skip(size.wrapping_add(size) & 1);
        }
        0
    }
}

impl InputFormat for IffDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        if data.len() < 12 {
            return 0;
        }
        let rl32 = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        let form = rl32(0);
        let matches = form == ID_FORM
            && matches!(
                rl32(8),
                ID_8SVX
                    | ID_16SV
                    | ID_MAUD
                    | ID_PBM
                    | ID_ACBM
                    | ID_DEEP
                    | ID_ILBM
                    | ID_RGB8
                    | ID_ANIM
                    | ID_RGBN
            )
            || (form == ID_FRM8 && data.len() >= 16 && rl32(12) == ID_DSD);
        if matches {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "iff"
    }

    fn long_name(&self) -> &'static str {
        "IFF (Interchange File Format)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut sta: Option<usize> = None;
        let mut stv: Option<usize> = None;
        let mut screenmode: u32 = 0;
        let mut transparency: u32 = 0;
        let mut masking: u32 = 0;
        let mut fmt = [0u8; 16];

        self.audio_stream_index = -1;
        self.video_stream_index = -1;
        self.is_64bit = i32::from(avio_rl32(io) == ID_FRM8);
        avio_skip(io, if self.is_64bit != 0 { 8 } else { 4 });
        self.form_tag = avio_rl32(io);
        if self.form_tag == ID_ANIM {
            avio_skip(io, 12);
        }
        self.bitmap_compression = u32::MAX;
        self.svx8_compression = -1;
        self.maud_bits = u32::MAX;
        self.maud_compression = u32::MAX;

        while !io.avio_eof() {
            let chunk_id = avio_rl32(io);
            let data_size = if self.is_64bit != 0 {
                avio_rb64(io)
            } else {
                u64::from(avio_rb32(io))
            };
            let orig_pos = io.avio_tell() as u64;
            let mut metadata_tag: Option<&'static str> = None;

            if data_size >= i64::MAX as u64 {
                return Err(AVERROR_INVALIDDATA);
            }

            match chunk_id {
                ID_VHDR => {
                    if data_size < 14 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    new_stream(ctx, &mut sta, &mut self.audio_stream_index, AVMEDIA_TYPE_AUDIO);
                    avio_skip(io, 12);
                    let sr = avio_rb16(io) as i32;
                    let i = sta.expect("stream created");
                    ctx.streams[i].codecpar.sample_rate = sr;
                    if data_size >= 16 {
                        avio_skip(io, 1);
                        self.svx8_compression = avio_r8(io) as i32;
                    }
                    ctx.streams[i].codecpar.ch_layout.mask = CH_MONO;
                    ctx.streams[i].codecpar.ch_layout.nb_channels = 1;
                }
                ID_MHDR => {
                    if data_size < 32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    new_stream(ctx, &mut sta, &mut self.audio_stream_index, AVMEDIA_TYPE_AUDIO);
                    avio_skip(io, 4);
                    self.maud_bits = avio_rb16(io);
                    avio_skip(io, 2);
                    let num = avio_rb32(io);
                    let den = avio_rb16(io);
                    if den == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 2);
                    let i = sta.expect("stream created");
                    ctx.streams[i].codecpar.sample_rate = (num / den) as i32;
                    // order = UNSPEC, then the channel count.
                    let nb = avio_rb16(io) as i32;
                    ctx.streams[i].codecpar.ch_layout.nb_channels = nb;
                    self.maud_compression = avio_rb16(io);
                    if nb == 1 {
                        ctx.streams[i].codecpar.ch_layout.mask = CH_MONO;
                    } else if nb == 2 {
                        ctx.streams[i].codecpar.ch_layout.mask = CH_STEREO;
                    } else if nb == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                ID_ABIT | ID_BODY | ID_DBOD | ID_DSD | ID_DST | ID_MDAT => {
                    let body_pos = io.avio_tell();
                    if body_pos < 0
                        || (body_pos as u64).wrapping_add(data_size) > i64::MAX as u64
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.body_pos = body_pos;
                    self.body_end = body_pos + data_size as i64;
                    self.body_size = data_size as u32;
                    if chunk_id == ID_DST {
                        self.read_dst_frame(ctx, io, None)?;
                    }
                }
                ID_CHAN => {
                    if data_size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let Some(i) = sta else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    let n = avio_rb32(io);
                    if n < 6 {
                        ctx.streams[i].codecpar.ch_layout.mask = CH_MONO;
                        ctx.streams[i].codecpar.ch_layout.nb_channels = 1;
                    } else {
                        ctx.streams[i].codecpar.ch_layout.mask = CH_STEREO;
                        ctx.streams[i].codecpar.ch_layout.nb_channels = 2;
                    }
                }
                ID_CAMG => {
                    if data_size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    screenmode = avio_rb32(io);
                }
                ID_CMAP => {
                    if data_size < 3 || data_size > 768 || data_size % 3 != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let Some(i) = stv else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    let total = data_size as usize + IFF_EXTRA_VIDEO_SIZE;
                    ctx.streams[i].codecpar.extradata = vec![0u8; total];
                    let res = {
                        let e = &mut ctx.streams[i].codecpar.extradata;
                        ffio_read_size(io, &mut e[IFF_EXTRA_VIDEO_SIZE..])
                    };
                    if res < 0 {
                        ctx.streams[i].codecpar.extradata.clear();
                        return Err(res);
                    }
                }
                ID_BMHD => {
                    if data_size <= 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    new_stream(ctx, &mut stv, &mut self.video_stream_index, AVMEDIA_TYPE_VIDEO);
                    let i = stv.expect("stream created");
                    let s = &mut ctx.streams[i];
                    s.codecpar.width = avio_rb16(io) as i32;
                    s.codecpar.height = avio_rb16(io) as i32;
                    avio_skip(io, 4); // x, y offset
                    s.codecpar.bits_per_coded_sample = avio_r8(io) as i32;
                    if data_size >= 10 {
                        masking = avio_r8(io);
                    }
                    if data_size >= 11 {
                        self.bitmap_compression = avio_r8(io);
                    }
                    if data_size >= 14 {
                        avio_skip(io, 1); // padding
                        transparency = avio_rb16(io);
                    }
                    if data_size >= 16 {
                        s.sample_aspect_ratio.num = avio_r8(io) as i32;
                        s.sample_aspect_ratio.den = avio_r8(io) as i32;
                    }
                }
                ID_ANHD => {}
                ID_DPAN => {
                    let Some(i) = stv else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    avio_skip(io, 2);
                    ctx.streams[i].duration = i64::from(avio_rb16(io));
                }
                ID_DPEL => {
                    if data_size < 4 || (data_size & 3) != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if stv.is_none() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let i = stv.expect("stream checked");
                    let fmt_size = ffio_read_size(io, &mut fmt);
                    if fmt_size < 0 {
                        return Err(fmt_size);
                    }
                    let format = if fmt == [0, 0, 0, 3, 0, 1, 0, 8, 0, 2, 0, 8, 0, 3, 0, 8] {
                        Some(AV_PIX_FMT_RGB24)
                    } else if fmt == [0, 0, 0, 4, 0, 1, 0, 8, 0, 2, 0, 8, 0, 3, 0, 8] {
                        Some(AV_PIX_FMT_RGBA)
                    } else if fmt == [0, 0, 0, 4, 0, 3, 0, 8, 0, 2, 0, 8, 0, 1, 0, 8] {
                        Some(AV_PIX_FMT_BGRA)
                    } else if fmt == [0, 0, 0, 4, 0, 17, 0, 8, 0, 1, 0, 8, 0, 2, 0, 8] {
                        Some(AV_PIX_FMT_ARGB)
                    } else if fmt == [0, 0, 0, 4, 0, 17, 0, 8, 0, 3, 0, 8, 0, 2, 0, 8] {
                        Some(AV_PIX_FMT_ABGR)
                    } else {
                        None
                    };
                    match format {
                        Some(f) => ctx.streams[i].codecpar.format = f,
                        None => return Err(AVERROR_PATCHWELCOME),
                    }
                }
                ID_DGBL => {
                    if data_size < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    new_stream(ctx, &mut stv, &mut self.video_stream_index, AVMEDIA_TYPE_VIDEO);
                    let i = stv.expect("stream created");
                    let s = &mut ctx.streams[i];
                    s.codecpar.width = avio_rb16(io) as i32;
                    s.codecpar.height = avio_rb16(io) as i32;
                    self.bitmap_compression = avio_rb16(io);
                    s.sample_aspect_ratio.num = avio_r8(io) as i32;
                    s.sample_aspect_ratio.den = avio_r8(io) as i32;
                    s.codecpar.bits_per_coded_sample = 24;
                }
                ID_DLOC => {
                    if data_size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    new_stream(ctx, &mut stv, &mut self.video_stream_index, AVMEDIA_TYPE_VIDEO);
                    let i = stv.expect("stream created");
                    ctx.streams[i].codecpar.width = avio_rb16(io) as i32;
                    ctx.streams[i].codecpar.height = avio_rb16(io) as i32;
                }
                ID_TVDC => {
                    if data_size < self.tvdc.len() as u64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if let Err(e) = io.avio_read(&mut self.tvdc) {
                        return Err(e);
                    }
                }
                ID_SXHD => {
                    if data_size < 22 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    new_stream(ctx, &mut sta, &mut self.audio_stream_index, AVMEDIA_TYPE_AUDIO);
                    let i = sta.expect("stream created");
                    ctx.streams[i].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    match avio_r8(io) {
                        8 => ctx.streams[i].codecpar.codec_id = AV_CODEC_ID_PCM_S8_PLANAR,
                        _ => return Err(AVERROR_INVALIDDATA),
                    }
                    avio_skip(io, 9);
                    if avio_rb32(io) != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 1);
                    let nb = avio_r8(io) as i32;
                    ctx.streams[i].codecpar.ch_layout.nb_channels = nb;
                    if nb == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if nb == 1 {
                        ctx.streams[i].codecpar.ch_layout.mask = CH_MONO;
                    } else if nb == 2 {
                        ctx.streams[i].codecpar.ch_layout.mask = CH_STEREO;
                    }
                    let sr = avio_rb32(io);
                    ctx.streams[i].codecpar.sample_rate = sr as i32;
                    set_pts_info(&mut ctx.streams[i], 64, sr);
                    avio_skip(io, 2);
                }
                ID_ANNO | ID_TEXT => metadata_tag = Some("comment"),
                ID_AUTH => metadata_tag = Some("artist"),
                ID_COPYRIGHT => metadata_tag = Some("copyright"),
                ID_NAME => metadata_tag = Some("title"),
                ID_FVER_TAG => {
                    if self.form_tag == ID_DSD || self.form_tag == ID_DST {
                        if data_size < 4 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let _version = avio_rb32(io); // logged only
                        new_stream(
                            ctx,
                            &mut sta,
                            &mut self.audio_stream_index,
                            AVMEDIA_TYPE_AUDIO,
                        );
                        let i = sta.expect("stream created");
                        ctx.streams[i].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    }
                }
                ID_DIIN => {
                    let Some(i) = sta else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    Self::parse_dsd_diin(ctx, io, i, orig_pos.wrapping_add(data_size))?;
                }
                ID_PROP => {
                    if data_size < 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if avio_rl32(io) != ID_SND {
                        // avpriv_request_sample: unknown property type.
                    } else {
                        let Some(i) = sta else {
                            return Err(AVERROR_INVALIDDATA);
                        };
                        Self::parse_dsd_prop(ctx, io, i, orig_pos.wrapping_add(data_size))?;
                    }
                }
                ID_COMT => {
                    if data_size < 2 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let Some(i) = sta else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    let nb_comments = avio_rb16(io);
                    for c in 0..nb_comments {
                        let year = avio_rb16(io);
                        let mon = avio_r8(io);
                        let day = avio_r8(io);
                        let hour = avio_r8(io);
                        let min = avio_r8(io);
                        let tmp = format!(
                            "{:04}-{:02}-{:02} {:02}:{:02}",
                            year, mon, day, hour, min
                        );
                        stream_dict_set(&mut ctx.streams[i], "comment_time", &tmp);
                        let ctype = avio_rb16(io);
                        let cref = avio_rb16(io);
                        let tag: String = match ctype {
                            1 => {
                                if c == 0 {
                                    "channel_comment".to_string()
                                } else {
                                    format!("channel{cref}_comment")
                                }
                            }
                            2 => if cref < 3 {
                                ["dsd_source_comment", "analogue_source_comment", "pcm_source_comment"]
                                    [cref as usize]
                            } else {
                                "source_comment"
                            }
                            .to_string(),
                            3 => if cref < 5 {
                                [
                                    "general_remark",
                                    "operator_name",
                                    "creating_machine",
                                    "timezone",
                                    "file_revision",
                                ][cref as usize]
                            } else {
                                "file_history"
                            }
                            .to_string(),
                            _ => "comment".to_string(),
                        };
                        let metadata_size = avio_rb32(io);
                        Self::get_metadata(ctx, io, &tag, metadata_size)?;
                        if metadata_size & 1 != 0 {
                            avio_skip(io, 1);
                        }
                    }
                }
                _ => {}
            }

            if let Some(tag) = metadata_tag {
                Self::get_metadata(ctx, io, tag, data_size as u32)?;
            }

            let consumed = io.avio_tell() as u64;
            let skip = data_size
                .wrapping_sub(consumed.wrapping_sub(orig_pos))
                .wrapping_add(data_size & 1);
            avio_skip(io, skip as i64);
        }

        if (sta.is_none() && stv.is_none())
            || (self.form_tag == ID_ANIM && stv.is_none())
            || (self.form_tag != ID_ANIM && sta.is_some() && stv.is_some())
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.form_tag == ID_ANIM {
            let _ = io.avio_seek(12, 0);
        } else {
            let _ = io.avio_seek(self.body_pos, 0);
        }

        if let Some(i) = sta {
            let st = &mut ctx.streams[i];
            set_pts_info(st, 32, st.codecpar.sample_rate as u32);
            if st.codecpar.codec_id != AV_CODEC_ID_NONE {
                // codec_id already set by PROP or SXHD chunk
            } else if self.form_tag == ID_16SV {
                st.codecpar.codec_id = AV_CODEC_ID_PCM_S16BE_PLANAR;
            } else if self.form_tag == ID_MAUD {
                if self.maud_bits == 8 && self.maud_compression == 0 {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
                } else if self.maud_bits == 16 && self.maud_compression == 0 {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_S16BE;
                } else if self.maud_bits == 8 && self.maud_compression == 2 {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_ALAW;
                } else if self.maud_bits == 8 && self.maud_compression == 3 {
                    st.codecpar.codec_id = AV_CODEC_ID_PCM_MULAW;
                } else {
                    return Err(AVERROR_PATCHWELCOME);
                }
            } else {
                match self.svx8_compression {
                    0 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S8_PLANAR,
                    1 => st.codecpar.codec_id = AV_CODEC_ID_8SVX_FIB,
                    2 => st.codecpar.codec_id = AV_CODEC_ID_8SVX_EXP,
                    _ => return Err(-1),
                }
            }

            st.codecpar.bits_per_coded_sample = av_get_bits_per_sample(st.codecpar.codec_id);
            st.codecpar.bit_rate = i64::from(st.codecpar.ch_layout.nb_channels)
                * i64::from(st.codecpar.sample_rate)
                * i64::from(st.codecpar.bits_per_coded_sample);
            st.codecpar.block_align = st.codecpar.ch_layout.nb_channels
                * st.codecpar.bits_per_coded_sample;
            if (st.codecpar.codec_tag == ID_DSD || self.form_tag == ID_MAUD)
                && st.codecpar.block_align <= 0
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if let Some(i) = stv {
            self.bpp = ctx.streams[i].codecpar.bits_per_coded_sample as u32;
            if self.form_tag == ID_ANIM {
                set_pts_info(&mut ctx.streams[i], 32, 60);
            }
            if (screenmode & 0x800) != 0 && self.bpp <= 8 {
                self.ham = if self.bpp > 6 { 6 } else { 4 };
                ctx.streams[i].codecpar.bits_per_coded_sample = 24;
            }
            self.flags = u32::from((screenmode & 0x80) != 0 && self.bpp <= 8);
            self.masking = masking;
            self.transparency = transparency;

            if ctx.streams[i].codecpar.extradata.is_empty() {
                ctx.streams[i].codecpar.extradata = vec![0u8; IFF_EXTRA_VIDEO_SIZE];
            }
            debug_assert!(ctx.streams[i].codecpar.extradata.len() >= IFF_EXTRA_VIDEO_SIZE);
            {
                let e = &mut ctx.streams[i].codecpar.extradata;
                e[0] = 0;
                e[1] = IFF_EXTRA_VIDEO_SIZE as u8;
                e[2] = self.bitmap_compression as u8;
                e[3] = self.bpp as u8;
                e[4] = self.ham as u8;
                e[5] = self.flags as u8;
                e[6] = (self.transparency >> 8) as u8;
                e[7] = self.transparency as u8;
                e[8] = self.masking as u8;
                e[9..41].copy_from_slice(&self.tvdc);
            }
            ctx.streams[i].codecpar.codec_id = AV_CODEC_ID_IFF_ILBM;
            // codec_tag used by the ByteRun1 decoder to distinguish
            // progressive (PBM) and interlaced (ILBM) content.
            ctx.streams[i].codecpar.codec_tag = self.form_tag;
        }

        ctx.format_name = "iff".to_string();
        ctx.format_long_name = "IFF (Interchange File Format)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        if self.form_tag != ID_ANIM && pos >= self.body_end {
            return Err(AVERROR_EOF);
        }

        if self.sbdy_pos != 0 {
            let _ = io.avio_seek(self.sbdy_pos, 0);
            let data_size = if self.is_64bit != 0 {
                avio_rb64(io)
            } else {
                u64::from(avio_rb32(io))
            };
            let mut pkt = av_get_packet(io, data_size as i32)?;
            pkt.stream_index = self.audio_stream_index;
            let ch = ctx.streams[self.audio_stream_index as usize]
                .codecpar
                .ch_layout
                .nb_channels;
            pkt.duration = data_size as i64 / i64::from(ch);
            pkt.pos = i32::MAX as i64; // not seekable

            self.sbdy_pos = 0;
            let _ = io.avio_seek(self.resume_pos, 0);
            return Ok(pkt);
        }

        if self.audio_stream_index >= 0 && self.video_stream_index < 0 {
            // audio only
            let sta = &ctx.streams[self.audio_stream_index as usize];
            if sta.codecpar.codec_tag == ID_DSD || self.form_tag == ID_MAUD {
                let block_align = sta.codecpar.block_align;
                let size = (self.body_end - pos)
                    .min(i64::from(1024i32.wrapping_mul(block_align)));
                let mut pkt = av_get_packet(io, size as i32)?;
                pkt.stream_index = self.audio_stream_index;
                return Ok(pkt);
            } else if sta.codecpar.codec_tag == ID_DST {
                let mut pkt = AVPacket::default();
                self.read_dst_frame(ctx, io, Some(&mut pkt))?;
                return Ok(pkt);
            } else {
                if self.body_size > i32::MAX as u32 || self.body_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut pkt = av_get_packet(io, self.body_size as i32)?;
                pkt.stream_index = self.audio_stream_index;
                return Ok(pkt);
            }
        } else if self.form_tag == ID_ANIM {
            let mut data_size: u64 = 0;
            let mut orig_pos: u64 = 0;
            loop {
                if io.avio_eof() {
                    break;
                }
                orig_pos = io.avio_tell() as u64;
                let chunk_id = avio_rl32(io);
                data_size = u64::from(avio_rb32(io));
                let chunk_id2 = avio_rl32(io);

                if chunk_id == ID_FORM && chunk_id2 == ID_ILBM {
                    avio_skip(io, -4);
                    break;
                } else if chunk_id == ID_FORM && chunk_id2 == ID_ANIM {
                    continue;
                } else {
                    avio_skip(io, data_size as i64);
                }
            }
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            if data_size == 0 || data_size > i32::MAX as u64 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pkt = av_get_packet(io, data_size as i32)?;
            pkt.stream_index = self.video_stream_index;
            pkt.pos = orig_pos as i64;
            pkt.duration = i64::from(Self::get_anim_duration(pkt.data()));
            if pos == 12 {
                pkt.flags |= rustmpeg_util::pkt_flag::KEY;
            }
            if self.audio_stream_index >= 0 {
                self.sbdy_pos = Self::get_sbdy_offset(pkt.data());
                if self.sbdy_pos != 0 {
                    self.sbdy_pos += orig_pos as i64 + 4;
                    self.resume_pos = io.avio_tell();
                }
            }
            Ok(pkt)
        } else if self.video_stream_index >= 0 && self.audio_stream_index < 0 {
            // video only
            if self.body_size > i32::MAX as u32 || self.body_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pkt = av_get_packet(io, self.body_size as i32)?;
            pkt.stream_index = self.video_stream_index;
            pkt.pos = pos;
            if pos == self.body_pos {
                pkt.flags |= rustmpeg_util::pkt_flag::KEY;
            }
            Ok(pkt)
        } else {
            // av_assert0(0)
            Err(AVERROR_INVALIDDATA)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_recognizes_form_types_and_frm8_dsd() {
        let mut d = vec![0u8; 16];
        d[0..4].copy_from_slice(b"FORM");
        d[8..12].copy_from_slice(b"8SVX");
        assert_eq!(IffDemuxer::new().probe(&d), 100);
        d[8..12].copy_from_slice(b"ANIM");
        assert_eq!(IffDemuxer::new().probe(&d), 100);
        d[0..4].copy_from_slice(b"FRM8");
        d[8..12].copy_from_slice(b"DSD ");
        // FRM8: the DSD tag is at offset 12.
        assert_eq!(IffDemuxer::new().probe(&d), 0);
        d[12..16].copy_from_slice(b"DSD ");
        assert_eq!(IffDemuxer::new().probe(&d), 100);
        d[0..4].copy_from_slice(b"RIFF");
        assert_eq!(IffDemuxer::new().probe(&d), 0);
        assert_eq!(IffDemuxer::new().probe(b"FORM"), 0);
    }

    #[test]
    fn anim_helpers_follow_bytestream2_clamping() {
        // ANHD chunk with size 40 at offset 4: skip 14 then read duration.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"XXXX");
        buf.extend_from_slice(b"ANHD");
        buf.extend_from_slice(&40u32.to_be_bytes());
        buf.extend_from_slice(&[0u8; 14]);
        buf.extend_from_slice(&1234u32.to_be_bytes());
        assert_eq!(IffDemuxer::get_anim_duration(&buf), 1234);
        // Truncated input: no ANHD -> default 10.
        assert_eq!(IffDemuxer::get_anim_duration(b"XXXX"), 10);

        let mut sbdy = Vec::new();
        sbdy.extend_from_slice(b"XXXX");
        sbdy.extend_from_slice(b"SBDY");
        sbdy.extend_from_slice(&8u32.to_be_bytes());
        sbdy.extend_from_slice(&[0u8; 8]);
        assert_eq!(IffDemuxer::get_sbdy_offset(&sbdy), 12);
        assert_eq!(IffDemuxer::get_sbdy_offset(b"XXXX"), 0);
    }
}
