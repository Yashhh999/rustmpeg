//! DNxHD / VC-3 / DNxHR frame parser — literal port of
//! `libavcodec/dnxhd_parser.c` (FFmpeg release/9.1) plus the parser-side
//! dependency closure of `libavcodec/dnxhddata.h` / `libavcodec/dnxhddata.c`.
//!
//! # Coverage
//!
//! * [`ff_dnxhd_check_header_prefix_hr`] / [`ff_dnxhd_check_header_prefix`] /
//!   [`ff_dnxhd_parse_header_prefix`] — the `av_always_inline` header-prefix
//!   probes from `dnxhddata.h`.
//! * [`ff_dnxhd_get_frame_size`] / [`ff_dnxhd_get_hr_frame_size`] — the CID
//!   frame-size lookups from `dnxhddata.c` (`DNXHD_VARIABLE` CIDs 1270..1274
//!   use the `packet_scale` rational; every other CID uses the fixed
//!   `frame_size`).
//! * [`dnxhd_find_frame_end`] — the state machine: 6-byte prefix scan,
//!   `cur_byte`-indexed field extraction (height @ 0x18, width @ 0x1a,
//!   CID @ 0x28), frame-size computation and the cross-buffer `remaining`
//!   accounting.
//! * [`ff_dnxhd_parser`] — the `const FFCodecParser ff_dnxhd_parser`
//!   descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_DNXHD)`, `.parse`,
//!   `.close = ff_parse_close`).
//!
//! # Mapping onto the local model
//!
//! * `ParseContext` / `ff_combine_frame` / `END_NOT_FOUND` /
//!   `PARSER_FLAG_COMPLETE_FRAMES` are the `rustmpeg-codec-core` `parser`
//!   module ports (already literal).
//! * The C private data `DNXHDParserContext { ParseContext pc; int cur_byte;
//!   int remaining; int w, h; }` becomes [`DnxhdParser`] (zero-initialized,
//!   like C `av_mallocz`).
//! * The C `parse()` callback becomes [`ParserImpl::parse`]; the C
//!   `*poutbuf` / `*poutbuf_size` out-params become the returned
//!   `Option<AVPacket>` (the `av_parser_parse2` wrapper drops zero-size
//!   packets, exactly like C sets `*poutbuf = NULL`).
//! * `ff_dnxhd_get_cid_table()` lives in [`crate::dnxhd_tables`] (the
//!   generated CID table port); this module only adds the `packet_scale`
//!   rational that the generated table does not carry.
//!
//! # Traps (bit-exactness notes)
//!
//! * The prefix probe runs on `state & 0xffffffffff00` — a 48-bit window
//!   that keeps the last **six** bytes with the sixth forced to `0x00`.
//!   `DNXHD_HEADER_INITIAL` (`0x000002800100`) / `DNXHD_HEADER_444`
//!   (`0x000002800200`) therefore match `00 00 02 80 01/02 XX` for any
//!   sixth byte. The DNxHR probe additionally requires byte 4 == `0x03`
//!   and bytes 0..3 (big-endian `data_offset`) in `[0x0280, 0x2170]`,
//!   multiple of 4.
//! * `pc->state64 = -1` and the local `state = -1` are `u64::MAX`.
//! * `cur_byte` counts bytes *after* the 6-byte prefix: `cur_byte == k`
//!   corresponds to header offset `5 + k`. Hence height at
//!   `cur_byte == 24` (offset 0x18), width at `cur_byte == 26` (0x1a) and
//!   the CID at `cur_byte == 42` (0x28, read as `(state >> 32) & 0xFFFFFFFF`).
//! * `remaining += i - 47`: `i` is the index of the byte just consumed, so
//!   `i - 47` is the header start offset within the current buffer. When
//!   the header straddles buffers `i - 47` is **negative**; the formula is
//!   still correct because the buffered prefix bytes live in `pc.index`.
//! * Leading garbage before the header is **included** in the emitted
//!   frame (`remaining = frame_size + header_offset`), verified against
//!   ffprobe: 100 garbage bytes + a 16384-byte frame yield one 16484-byte
//!   packet.
//! * The EOF branch `if (!buf_size) return 0;` returns **without** saving
//!   `pc->frame_start_found` / `pc->state64` (they keep the previous
//!   call's values). Literal C behavior; EOF is terminal so it is
//!   unobservable in practice. Note the `0` return requires
//!   `pic_found && remaining == 0` (prefix seen, frame size never
//!   resolved — e.g. unknown CID); a *truncated* frame (CID resolved,
//!   `remaining > 0`) makes the EOF call return `END_NOT_FOUND` and the
//!   flush happens inside `ff_combine_frame` (`next == END_NOT_FOUND &&
//!   buf_size == 0` -> `next = 0`).
//! * `dnxhd_find_frame_end` never returns a negative value other than
//!   [`END_NOT_FOUND`], so `ff_combine_frame`'s overread path (`next < 0`)
//!   is never exercised by this parser (unlike avs2/mpeg4video).
//! * C's `ff_combine_frame` may write `*buf_size` on its `ENOMEM` path;
//!   that path is not representable in Rust (allocation failure aborts).
//!   On the reachable paths `buf_size` is unchanged, so the C
//!   `return buf_size` on the combine-error path is the original input
//!   size here.
//! * `ff_dnxhd_get_hr_frame_size` divides by `packet_scale.den`. For the
//!   five `DNXHD_VARIABLE` CIDs `den == 255`; for every other CID
//!   `packet_scale == {0, 0}` and C would raise SIGFPE (division by zero).
//!   The Rust port returns `-1` for `den == 0` instead of panicking; this
//!   is unreachable from the parser (`ff_dnxhd_get_frame_size` is `> 0`
//!   for all non-variable CIDs, so the HR fallback is never taken).
//! * `PARSER_FLAG_COMPLETE_FRAMES` bypasses `dnxhd_find_frame_end` and
//!   `ff_combine_frame` entirely: the whole input is one packet.
//!
//! # Documented limits
//!
//! * `ff_dnxhd_find_cid()` / `ff_dnxhd_print_profiles()` (encoder-side,
//!   used by `dnxhdenc.c`) are not part of the parser's dependency
//!   closure and are not ported.
//! * `ff_dnxhd_get_hr_frame_size` uses `wrapping_add` for the C `int`
//!   overflow in `(result + 2048)` (C signed overflow is UB; gcc/msvc
//!   wrap). The intermediate `((h + 15) / 16) * ((w + 15) / 16)` is done
//!   in `i64` exactly like the C `(int64_t)` promotion.
//! * The C `av_always_inline` prefix probes are plain functions here; the
//!   bodies are identical.
//! * `ff_dnxhd_parse_header_prefix` reads `buf[0..5]` unconditionally
//!   (C trusts the caller; the demuxer probe guarantees `buf_size >= 0x2c`).
//!   Short slices panic — same as C reading out of bounds.

// Casts mirror the C implicit conversions of the original code (buf_size is
// an `int`; a slice longer than INT_MAX cannot be allocated here).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::unreadable_literal
)]

use crate::dnxhd_tables::get_cid_table;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, END_NOT_FOUND,
    PARSER_FLAG_COMPLETE_FRAMES, ParseContext, ParserImpl,
};
use rustmpeg_util::AVPacket;

/// `DNXHD_HEADER_INITIAL` (`dnxhddata.h`): `00 00 02 80 01 00`.
pub const DNXHD_HEADER_INITIAL: u64 = 0x0000_0280_0100;
/// `DNXHD_HEADER_444` (`dnxhddata.h`): `00 00 02 80 02 00`.
pub const DNXHD_HEADER_444: u64 = 0x0000_0280_0200;

/// `DNXHD_VARIABLE` (`dnxhddata.h`): a `CIDEntry` value read from the
/// bitstream (used for the DNxHR CIDs 1270..1274 width/height/frame_size).
pub const DNXHD_VARIABLE: u32 = 0;

/// `ff_dnxhd_check_header_prefix_hr()` (`dnxhddata.h`).
///
/// DNxHR prefix: bytes 0..3 are the big-endian data offset (header size),
/// byte 4 is `0x03`, byte 5 is the flags byte (don't care). Returns
/// `prefix` when it matches, `0` otherwise.
#[inline]
#[must_use]
#[allow(clippy::verbose_bit_mask)] // C: (data_offset & 3) == 0
pub fn ff_dnxhd_check_header_prefix_hr(prefix: u64) -> u64 {
    let data_offset = prefix >> 16;
    if (prefix & 0x0000_FFFF_0000_FFFF) == 0x0300
        && (0x0280..=0x2170).contains(&data_offset)
        && (data_offset & 3) == 0
    {
        return prefix;
    }
    0
}

/// `ff_dnxhd_check_header_prefix()` (`dnxhddata.h`).
///
/// Matches `DNXHD_HEADER_INITIAL`, `DNXHD_HEADER_444` or the DNxHR prefix.
/// Returns `prefix` when it matches, `0` otherwise.
#[inline]
#[must_use]
pub fn ff_dnxhd_check_header_prefix(prefix: u64) -> u64 {
    if prefix == DNXHD_HEADER_INITIAL
        || prefix == DNXHD_HEADER_444
        || ff_dnxhd_check_header_prefix_hr(prefix) != 0
    {
        return prefix;
    }
    0
}

/// `ff_dnxhd_parse_header_prefix()` (`dnxhddata.h`).
///
/// Reads the first 5 bytes big-endian (`AV_RB32(buf) << 16 | buf[4] << 8`)
/// and runs [`ff_dnxhd_check_header_prefix`]. The caller must guarantee
/// `buf.len() >= 5` (C reads unconditionally).
#[inline]
#[must_use]
pub fn ff_dnxhd_parse_header_prefix(buf: &[u8]) -> u64 {
    let prefix = u64::from(buf[0]) << 24
        | u64::from(buf[1]) << 16
        | u64::from(buf[2]) << 8
        | u64::from(buf[3]);
    let prefix = (prefix << 16) | (u64::from(buf[4]) << 8);
    ff_dnxhd_check_header_prefix(prefix)
}

/// `CIDEntry.packet_scale` (`dnxhddata.c`) for the DNxHR variable-size
/// CIDs. Every other CID is zero-initialized (`{0, 0}`); those are never
/// passed to [`ff_dnxhd_get_hr_frame_size`] by the parser.
fn dnxhd_packet_scale(cid: i32) -> (i32, i32) {
    match cid {
        1270 => (57344, 255),
        1271 | 1272 => (28672, 255),
        1273 => (18944, 255),
        1274 => (5888, 255),
        _ => (0, 0),
    }
}

/// `ff_dnxhd_get_frame_size()` (`dnxhddata.c`).
///
/// Returns the fixed `frame_size` of `cid`, or `-1` when the CID is not in
/// the table. The DNxHR CIDs 1270..1274 have `frame_size == DNXHD_VARIABLE
/// == 0` (the caller then falls back to [`ff_dnxhd_get_hr_frame_size`]).
#[must_use]
pub fn ff_dnxhd_get_frame_size(cid: i32) -> i32 {
    match get_cid_table(cid) {
        Some(entry) => entry.frame_size as i32,
        None => -1,
    }
}

/// `ff_dnxhd_get_hr_frame_size()` (`dnxhddata.c`).
///
/// ```text
/// result = ((h + 15) / 16) * ((w + 15) / 16) * (int64_t)packet_scale.num
///          / packet_scale.den;
/// result = (result + 2048) / 4096 * 4096;
/// return FFMAX(result, 8192);
/// ```
///
/// The `(int64_t)` promotion, the truncation to `int` on assignment and
/// the two's-complement wrap of `(result + 2048)` (C UB, gcc/msvc wrap)
/// are reproduced exactly. `den == 0` (non-DNxHR CID) returns `-1`
/// instead of C's SIGFPE; unreachable from the parser.
#[must_use]
pub fn ff_dnxhd_get_hr_frame_size(cid: i32, w: i32, h: i32) -> i32 {
    if get_cid_table(cid).is_none() {
        return -1;
    }
    let (num, den) = dnxhd_packet_scale(cid);
    if den == 0 {
        // C: division by zero (SIGFPE). Not reachable from the parser.
        return -1;
    }
    // C: ((h + 15) / 16) * ((w + 15) / 16) is int arithmetic (no overflow
    // for the 16-bit fields the parser feeds), then * (int64_t)num / den.
    let result = (((h.wrapping_add(15)) / 16) as i64
        * (((w.wrapping_add(15)) / 16) as i64)
        * i64::from(num))
        / i64::from(den);
    // C: assignment to `int result` truncates to 32 bits.
    let mut result = result as i32;
    // C: (result + 2048) / 4096 * 4096 in int arithmetic; the add wraps
    // (C signed overflow is UB, gcc/msvc wrap). The /4096*4096 cannot
    // overflow: |x / 4096 * 4096| <= |x| + 4095.
    result = result.wrapping_add(2048) / 4096 * 4096;
    result.max(8192)
}

/// `DNXHDParserContext` (`dnxhd_parser.c`): the parser private data.
///
/// C `av_mallocz`s it, so every field starts at 0.
#[derive(Debug, Default)]
pub struct DnxhdParser {
    /// `ParseContext pc`.
    pub pc: ParseContext,
    /// `int cur_byte`.
    pub cur_byte: i32,
    /// `int remaining`.
    pub remaining: i32,
    /// `int w`.
    pub w: i32,
    /// `int h`.
    pub h: i32,
}

impl DnxhdParser {
    /// `av_parser_init(AV_CODEC_ID_DNXHD)` state (zeroed private data).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `dnxhd_find_frame_end()` (`dnxhd_parser.c`).
///
/// Returns the number of bytes of the current buffer that belong to the
/// next frame (`> 0`), `0` for the EOF flush of a buffered frame whose
/// size was never resolved, or [`END_NOT_FOUND`]. Never returns a negative
/// value other than [`END_NOT_FOUND`].
#[must_use]
pub fn dnxhd_find_frame_end(dctx: &mut DnxhdParser, buf: &[u8]) -> i32 {
    let pc = &mut dctx.pc;
    let mut state: u64 = pc.state64;
    let mut pic_found: i32 = pc.frame_start_found;
    let buf_size = buf.len() as i32;
    let mut i: i32 = 0;

    if pic_found == 0 {
        while i < buf_size {
            state = (state << 8) | u64::from(buf[i as usize]);
            if ff_dnxhd_check_header_prefix(state & 0x0000_FFFF_FFFF_FF00) != 0 {
                i += 1;
                pic_found = 1;
                dctx.cur_byte = 0;
                dctx.remaining = 0;
                break;
            }
            i += 1;
        }
    }

    if pic_found != 0 && dctx.remaining == 0 {
        // EOF considered as end of frame.
        if buf_size == 0 {
            return 0;
        }
        while i < buf_size {
            dctx.cur_byte += 1;
            state = (state << 8) | u64::from(buf[i as usize]);

            if dctx.cur_byte == 24 {
                dctx.h = ((state >> 32) & 0xFFFF) as i32;
            } else if dctx.cur_byte == 26 {
                dctx.w = ((state >> 32) & 0xFFFF) as i32;
            } else if dctx.cur_byte == 42 {
                let cid = ((state >> 32) & 0xFFFF_FFFF) as i32;
                let mut remaining;

                if cid <= 0 {
                    i += 1;
                    continue;
                }

                remaining = ff_dnxhd_get_frame_size(cid);
                if remaining <= 0 {
                    remaining = ff_dnxhd_get_hr_frame_size(cid, dctx.w, dctx.h);
                    if remaining <= 0 {
                        i += 1;
                        continue;
                    }
                }
                remaining += i - 47;
                dctx.remaining = remaining;
                if buf_size >= dctx.remaining {
                    pc.frame_start_found = 0;
                    pc.state64 = u64::MAX; // C: pc->state64 = -1
                    dctx.cur_byte = 0;
                    dctx.remaining = 0;
                    return remaining;
                }
                // C: else { ...; break; } — the if branch returns, so the
                // else is redundant (clippy::redundant_else).
                dctx.remaining -= buf_size;
                // Update variables for correctness, they are currently not used beyond here
                state = u64::MAX; // C: state = -1
                dctx.cur_byte += buf_size - i;
                break;
            }
            i += 1;
        }
    } else if pic_found != 0 {
        if dctx.remaining > buf_size {
            dctx.remaining -= buf_size;
        } else {
            let remaining = dctx.remaining;

            pc.frame_start_found = 0;
            pc.state64 = u64::MAX; // C: pc->state64 = -1
            dctx.cur_byte = 0;
            dctx.remaining = 0;
            return remaining;
        }
    }
    pc.frame_start_found = pic_found;
    pc.state64 = state;
    END_NOT_FOUND
}

/// `ff_dnxhd_parser` (`const FFCodecParser` in C): the parser descriptor.
///
/// `PARSER_CODEC_LIST(AV_CODEC_ID_DNXHD)` zero-pads `codec_ids[7]` with
/// `AV_CODEC_ID_NONE`; `.parse = dnxhd_parse`, `.close = ff_parse_close`.
#[must_use]
pub fn ff_dnxhd_parser() -> AVCodecParser {
    AVCodecParser::new(&[AV_CODEC_ID_DNXHD], "dnxhd", dnxhd_parser_create)
}

fn dnxhd_parser_create() -> Box<dyn ParserImpl + Send> {
    Box::new(DnxhdParser::new())
}

impl ParserImpl for DnxhdParser {
    /// `dnxhd_parse()` (`dnxhd_parser.c`).
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        _avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let next: i32;
        let frame: Option<Vec<u8>>;

        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf_size;
            frame = Some(buf.to_vec());
        } else {
            next = dnxhd_find_frame_end(self, buf);
            // C: if (ff_combine_frame(pc, next, &buf, &buf_size) < 0)
            //        { *poutbuf = NULL; *poutbuf_size = 0; return buf_size; }
            // Both the buffered (-1) and the error returns are negative.
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((0, f)) => frame = f,
                _ => return Ok((buf_size, None)),
            }
        }

        // C: *poutbuf = buf; *poutbuf_size = buf_size; — non-NULL even when
        // empty; av_parser_parse2 drops zero-size packets.
        let frame = frame.unwrap_or_default();
        let pkt = Some(AVPacket::new(&frame));
        Ok((next, pkt))
    }

    /// `ff_parse_close`: frees the `ParseContext` buffer (C `av_freep`).
    fn close(&mut self) {
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DNXHD
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE};
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s = s.trim();
        (0..s.len())
            .step_by(2)
            .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
            .collect()
    }

    fn new_avctx() -> AVCodecContext {
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXHD;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx
    }

    /// `00 00 02 80 01 XX` — standard DNxHD (sixth byte don't-care).
    const PREFIX_STD: [u8; 6] = [0x00, 0x00, 0x02, 0x80, 0x01, 0x01];
    /// `00 00 02 80 02 XX` — DNxHD 4:4:4.
    const PREFIX_444: [u8; 6] = [0x00, 0x00, 0x02, 0x80, 0x02, 0x01];
    /// `00 00 02 80 03 XX` — DNxHR (data_offset 0x0280).
    const PREFIX_HR: [u8; 6] = [0x00, 0x00, 0x02, 0x80, 0x03, 0x01];

    /// Build a synthetic frame: 6-byte prefix, height @ 0x18, width @ 0x1a,
    /// CID @ 0x28, zero payload out to `frame_size`.
    fn build_frame(prefix: [u8; 6], w: u16, h: u16, cid: u32, frame_size: usize) -> Vec<u8> {
        let mut v = vec![0u8; frame_size];
        v[..6].copy_from_slice(&prefix);
        v[24..26].copy_from_slice(&h.to_be_bytes());
        v[26..28].copy_from_slice(&w.to_be_bytes());
        v[40..44].copy_from_slice(&cid.to_be_bytes());
        v
    }

    /// Independent reference for `ff_dnxhd_get_hr_frame_size` (u64
    /// intermediates; identical for every reachable w/h). The C formula
    /// `(h + 15) / 16` is kept verbatim (clippy::manual_div_ceil).
    #[allow(clippy::manual_div_ceil)]
    fn ref_hr_frame_size(cid: i32, w: i32, h: i32) -> Option<i32> {
        let (num, den) = match cid {
            1270 => (57344u64, 255u64),
            1271 | 1272 => (28672, 255),
            1273 => (18944, 255),
            1274 => (5888, 255),
            _ => return None,
        };
        let mb = ((h as u64 + 15) / 16) * ((w as u64 + 15) / 16);
        let r = (mb * num / den) as i32; // C int truncation
        let r = r.wrapping_add(2048) / 4096 * 4096;
        Some(r.max(8192))
    }

    /// Feed explicit chunks through `av_parser_parse2` (honouring the
    /// returned index) plus the EOF flush; returns the emitted packets.
    fn parse_chunks(chunks: &[&[u8]]) -> Vec<Vec<u8>> {
        let mut reg = ParserRegistry::new();
        reg.register(ff_dnxhd_parser());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXHD).expect("dnxhd parser");
        let mut avctx = new_avctx();
        let mut out = Vec::new();
        let mut pos_total = 0i64;
        for chunk in chunks {
            let mut cpos = 0usize;
            let mut guard = 0usize;
            loop {
                guard += 1;
                assert!(guard < 1000, "parse loop did not converge");
                let (index, pkt) = av_parser_parse2(
                    &mut s,
                    &mut avctx,
                    &chunk[cpos..],
                    0,
                    0,
                    pos_total + cpos as i64,
                )
                .expect("av_parser_parse2");
                let has_pkt = pkt.is_some();
                if let Some(p) = pkt {
                    out.push(p.data().to_vec());
                }
                if index > 0 {
                    cpos += index as usize;
                } else if !has_pkt {
                    break;
                }
                if cpos >= chunk.len() {
                    break;
                }
            }
            pos_total += chunk.len() as i64;
        }
        for _ in 0..4 {
            let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, pos_total)
                .expect("av_parser_parse2");
            let has_pkt = pkt.is_some();
            if let Some(p) = pkt {
                out.push(p.data().to_vec());
            }
            if index > 0 || !has_pkt {
                break;
            }
        }
        out
    }

    /// Feed `data` in `chunk`-sized pieces plus the EOF flush.
    fn parse_all(data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
        let chunks: Vec<&[u8]> = data.chunks(chunk.max(1)).collect();
        parse_chunks(&chunks)
    }

    // ------------------------------------------------------------------
    // Header prefix probes
    // ------------------------------------------------------------------

    #[test]
    fn check_header_prefix_standard() {
        assert_eq!(
            ff_dnxhd_check_header_prefix(DNXHD_HEADER_INITIAL),
            DNXHD_HEADER_INITIAL
        );
        assert_eq!(
            ff_dnxhd_check_header_prefix(DNXHD_HEADER_444),
            DNXHD_HEADER_444
        );
        // The state machine passes `state & 0xffffffffff00`: the sixth byte
        // is masked off BEFORE the call, so the function itself does exact
        // equality against the low-byte-zero constant. Simulate the caller
        // for every possible sixth byte: 00 00 02 80 01/02 XX matches.
        for b5 in 0u64..=0xff {
            let p = (DNXHD_HEADER_INITIAL | b5) & 0x0000_FFFF_FFFF_FF00;
            assert_eq!(ff_dnxhd_check_header_prefix(p), p);
            let p = (DNXHD_HEADER_444 | b5) & 0x0000_FFFF_FFFF_FF00;
            assert_eq!(ff_dnxhd_check_header_prefix(p), p);
        }
        // ff_dnxhd_parse_header_prefix never reads buf[5] at all.
        for b5 in 0u8..=0xff {
            let mut buf = [0u8; 6];
            buf[..5].copy_from_slice(&[0x00, 0x00, 0x02, 0x80, 0x01]);
            buf[5] = b5;
            assert_eq!(
                ff_dnxhd_parse_header_prefix(&buf),
                DNXHD_HEADER_INITIAL
            );
        }
        assert_eq!(ff_dnxhd_check_header_prefix(0), 0);
        // Exact equality: a non-zero low byte (which the caller never
        // produces) does not match.
        assert_eq!(ff_dnxhd_check_header_prefix(0x0000_0280_0101), 0);
        assert_eq!(ff_dnxhd_check_header_prefix(0x0000_0380_0100), 0);
    }

    #[test]
    fn check_header_prefix_hr() {
        // data_offset = prefix >> 16; byte 4 (bits 8..15) must be 0x03.
        let hr = |doff: u64, b4: u64| -> u64 {
            let prefix = (doff << 16) | (b4 << 8);
            ff_dnxhd_check_header_prefix_hr(prefix)
        };
        for doff in [0x0280u64, 0x0284, 0x1000, 0x2170] {
            assert_eq!(hr(doff, 0x03), (doff << 16) | (0x03 << 8), "doff {doff:#x}");
        }
        // Boundaries: below 0x0280, above 0x2170, not a multiple of 4.
        for doff in [0x027cu64, 0x027f, 0x2174, 0x2171, 0x0281, 0x0282, 0x0283] {
            assert_eq!(hr(doff, 0x03), 0, "doff {doff:#x}");
        }
        // byte 4 must be exactly 0x03.
        for b4 in [0u64, 1, 2, 4, 0x80, 0xff] {
            assert_eq!(hr(0x0280, b4), 0, "b4 {b4:#x}");
        }
        // High bytes must be zero (0xFFFF0000FFFF mask).
        assert_eq!(ff_dnxhd_check_header_prefix_hr(0xFFFF_0280_0300), 0);
    }

    #[test]
    fn parse_header_prefix() {
        // AV_RB32(buf) << 16 | buf[4] << 8
        assert_eq!(
            ff_dnxhd_parse_header_prefix(&[0x00, 0x00, 0x02, 0x80, 0x01, 0x00]),
            DNXHD_HEADER_INITIAL
        );
        assert_eq!(
            ff_dnxhd_parse_header_prefix(&[0x00, 0x00, 0x02, 0x80, 0x02, 0x00]),
            DNXHD_HEADER_444
        );
        assert_eq!(
            ff_dnxhd_parse_header_prefix(&[0x00, 0x00, 0x02, 0x80, 0x03, 0x01]),
            0x0000_0280_0300
        );
        assert_eq!(
            ff_dnxhd_parse_header_prefix(&[0x00, 0x00, 0x03, 0x00, 0x02, 0x00]),
            0
        );
        // 1920x1200-class data offset 0x029c (mb_height 75 > 68).
        assert_eq!(
            ff_dnxhd_parse_header_prefix(&[0x00, 0x00, 0x02, 0x9c, 0x03, 0x01]),
            0x0000_029C_0300
        );
    }

    // ------------------------------------------------------------------
    // Frame-size lookups
    // ------------------------------------------------------------------

    #[test]
    fn get_frame_size_table() {
        // Every CID in the generated table reports its frame_size.
        for entry in crate::dnxhd_tables::CID_TABLE {
            assert_eq!(
                ff_dnxhd_get_frame_size(entry.cid),
                entry.frame_size as i32,
                "cid {}",
                entry.cid
            );
        }
        // DNxHR CIDs are variable-size (0).
        for cid in 1270..=1274 {
            assert_eq!(ff_dnxhd_get_frame_size(cid), DNXHD_VARIABLE as i32);
        }
        assert_eq!(ff_dnxhd_get_frame_size(0), -1);
        assert_eq!(ff_dnxhd_get_frame_size(1234), -1);
        assert_eq!(ff_dnxhd_get_frame_size(1261), -1);
        assert_eq!(ff_dnxhd_get_frame_size(1275), -1);
        assert_eq!(ff_dnxhd_get_frame_size(i32::MAX), -1);
        assert_eq!(ff_dnxhd_get_frame_size(i32::MIN), -1);
    }

    #[test]
    fn get_hr_frame_size_reference() {
        for cid in 1270..=1274 {
            for &(w, h) in &[
                (0, 0),
                (1, 1),
                (16, 16),
                (256, 120),
                (320, 240),
                (640, 480),
                (1280, 720),
                (1920, 1080),
                (1920, 1200),
                (3840, 2160),
                (65535, 65535),
                (65535, 0),
                (0, 65535),
            ] {
                assert_eq!(
                    ff_dnxhd_get_hr_frame_size(cid, w, h),
                    ref_hr_frame_size(cid, w, h).unwrap(),
                    "cid {cid} {w}x{h}"
                );
            }
        }
        // Unknown CID -> -1 (before any division).
        assert_eq!(ff_dnxhd_get_hr_frame_size(0, 1920, 1080), -1);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1235, 1920, 1080), -1); // den == 0 path
        assert_eq!(ff_dnxhd_get_hr_frame_size(i32::MAX, 1, 1), -1);
    }

    #[test]
    fn get_hr_frame_size_known_profiles() {
        // At 1920x1080 the DNxHR sizes coincide with the fixed DNxHD
        // profile CIDs (HQ 1235, SQ 1237, LB 1253, 444 1256).
        assert_eq!(ff_dnxhd_get_hr_frame_size(1270, 1920, 1080), 1835008);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1271, 1920, 1080), 917504);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1272, 1920, 1080), 917504);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1273, 1920, 1080), 606208);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1274, 1920, 1080), 188416);
        // 256x120 real-encode sizes (ffprobe-verified).
        assert_eq!(ff_dnxhd_get_hr_frame_size(1270, 256, 120), 28672);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1271, 256, 120), 16384);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1272, 256, 120), 16384);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1273, 256, 120), 8192);
        assert_eq!(ff_dnxhd_get_hr_frame_size(1274, 256, 120), 8192);
        // Minimum frame size clamp: 16x16 -> 8192.
        assert_eq!(ff_dnxhd_get_hr_frame_size(1274, 16, 16), 8192);
    }

    // ------------------------------------------------------------------
    // State machine: whole-buffer and chunked feeding
    // ------------------------------------------------------------------

    #[test]
    fn find_frame_end_whole_buffer() {
        // Two HR frames back to back: the first call must return the first
        // frame size and leave the state reset.
        let f1 = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let f2 = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let mut data = f1.clone();
        data.extend_from_slice(&f2);

        let mut dctx = DnxhdParser::new();
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &data), 16384);
        assert_eq!(dctx.pc.frame_start_found, 0);
        assert_eq!(dctx.pc.state64, u64::MAX);
        assert_eq!(dctx.cur_byte, 0);
        assert_eq!(dctx.remaining, 0);
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &data[16384..]), 16384);
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &[]), END_NOT_FOUND);
    }

    #[test]
    fn find_frame_end_chunked_equivalence() {
        // Two HR frames: the direct find_frame_end driver must produce the
        // same frames as the whole-buffer framework for every chunk size.
        // (1-byte chunks over the 188416-byte standard frame are O(n^2)
        // through ff_combine_frame; covered separately on small frames.)
        let f1 = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let f2 = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let mut data = f1.clone();
        data.extend_from_slice(&f2);

        // Reference: whole buffer through the framework.
        let expect = parse_all(&data, data.len());
        assert_eq!(expect.len(), 2);

        // Direct find_frame_end driver: the remainder past a returned
        // frame end is re-fed (av_parser_parse2 does the same via its
        // index return).
        for chunk in [1usize, 2, 3, 5, 7, 13, 47, 48, 64, 1000, 16384, 100000] {
            let mut dctx = DnxhdParser::new();
            let mut out = Vec::new();
            let mut buf: Vec<u8> = Vec::new();
            let mut pos = 0usize;
            while pos < data.len() {
                let end = (pos + chunk).min(data.len());
                let next = dnxhd_find_frame_end(&mut dctx, &data[pos..end]);
                if next == END_NOT_FOUND {
                    buf.extend_from_slice(&data[pos..end]);
                    pos = end;
                } else {
                    let n = next as usize;
                    let mut frame = std::mem::take(&mut buf);
                    frame.extend_from_slice(&data[pos..pos + n]);
                    out.push(frame);
                    pos += n;
                }
            }
            // EOF flush: ff_combine_frame emits the buffered bytes.
            if !buf.is_empty() {
                out.push(buf);
            }
            assert_eq!(out, expect, "chunk {chunk}");
        }
    }

    #[test]
    fn find_frame_end_leading_garbage() {
        // 100 garbage bytes before the header: the emitted frame includes
        // them (remaining = frame_size + header_offset), ffprobe-verified.
        let f = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let mut data = vec![0xAAu8; 100];
        data.extend_from_slice(&f);
        let mut dctx = DnxhdParser::new();
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &data), 16384 + 100);
        assert_eq!(dctx.pc.frame_start_found, 0);
    }

    #[test]
    fn find_frame_end_straddled_header() {
        let f = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let mut dctx = DnxhdParser::new();
        // Feed the first 5 bytes: prefix not yet complete.
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &f[..5]), END_NOT_FOUND);
        assert_eq!(dctx.pc.frame_start_found, 0);
        // Feed byte 5 (the 6th prefix byte): prefix found, pic_found = 1.
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &f[5..6]), END_NOT_FOUND);
        assert_eq!(dctx.pc.frame_start_found, 1);
        assert_eq!(dctx.cur_byte, 0);
        // Header offsets 6..47: the CID is consumed at cur_byte 42 (i = 41),
        // remaining = 16384 + (41 - 47) = 16378 > buf_size 42, so the frame
        // carries over: remaining -= 42, cur_byte += 42 - 41.
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &f[6..48]), END_NOT_FOUND);
        assert_eq!(dctx.cur_byte, 43);
        assert_eq!(dctx.remaining, 16384 - 48);
        // The rest of the frame completes it.
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &f[48..]), 16384 - 48);
        assert_eq!(dctx.pc.frame_start_found, 0);
        assert_eq!(dctx.pc.state64, u64::MAX);
    }

    #[test]
    fn find_frame_end_eof_flush() {
        // Truncated frame (CID resolved, remaining > 0): the EOF call
        // returns END_NOT_FOUND; ff_combine_frame's internal EOF flush
        // (next == END_NOT_FOUND && buf_size == 0 -> next = 0) emits the
        // buffered bytes.
        let f = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let mut dctx = DnxhdParser::new();
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &f[..1000]), END_NOT_FOUND);
        assert_eq!(dctx.remaining, 16384 - 1000);
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &[]), END_NOT_FOUND);
        // C quirk: the EOF path does not save the state; pic_found stays 1.
        assert_eq!(dctx.pc.frame_start_found, 1);
    }

    #[test]
    fn find_frame_end_unknown_cid() {
        // CID 9999 / CID 0: prefix found, but no frame size is ever
        // resolved; everything is buffered and the EOF call returns 0
        // (pic_found && remaining == 0), which flushes the buffered bytes.
        for cid in [9999u32, 0] {
            let f = build_frame(PREFIX_STD, 256, 120, cid, 512);
            let mut dctx = DnxhdParser::new();
            assert_eq!(dnxhd_find_frame_end(&mut dctx, &f), END_NOT_FOUND);
            assert_eq!(dctx.pc.frame_start_found, 1);
            assert_eq!(dnxhd_find_frame_end(&mut dctx, &[]), 0);
        }
        // Bad HR data offset (not a multiple of 4): no prefix match at all,
        // so even the EOF call returns END_NOT_FOUND.
        let mut f = build_frame(PREFIX_HR, 256, 120, 1272, 512);
        f[2] = 0x02;
        f[3] = 0x81;
        let mut dctx = DnxhdParser::new();
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &f), END_NOT_FOUND);
        assert_eq!(dctx.pc.frame_start_found, 0);
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &[]), END_NOT_FOUND);
    }

    // ------------------------------------------------------------------
    // ParserImpl / framework
    // ------------------------------------------------------------------

    #[test]
    fn descriptor_codec_list() {
        let p = ff_dnxhd_parser();
        assert_eq!(
            p.codec_ids,
            [
                AV_CODEC_ID_DNXHD,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
            ]
        );
        assert_eq!(p.name, "dnxhd");
        assert!(p.handles(AV_CODEC_ID_DNXHD));
    }

    #[test]
    fn framework_parses_real_frames() {
        // HR 256x120 (CID 1272, 16384 bytes/frame) + standard 1080p
        // (CID 1253, 188416 bytes/frame): whole-buffer and a few large
        // chunks. (av_parser_parse2 costs ~1ms/call in debug builds due to
        // AVOption lookups in the core framework, so keep the call count
        // low; byte-by-byte equivalence is covered by the direct driver.)
        let hr = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        let std = build_frame(PREFIX_STD, 1920, 1080, 1253, 188416);
        let mut data = hr.clone();
        data.extend_from_slice(&hr);
        data.extend_from_slice(&std);
        let expect = vec![hr.clone(), hr.clone(), std.clone()];
        for chunk in [data.len().max(1), 100000, 16384, 1000] {
            let got = parse_all(&data, chunk);
            assert_eq!(got, expect, "chunk {chunk}");
        }
    }

    #[test]
    fn framework_small_chunks() {
        // Two complete 8192-byte HR frames (CID 1274, the smallest fixed
        // DNxHR size): small chunk sizes through the real av_parser_parse2
        // entry point. (Two *truncated* frames would merge into one packet
        // — the first header wins and the rest is payload — which is
        // correct C behavior, so complete frames are used here.)
        let f = build_frame(PREFIX_HR, 256, 120, 1274, 8192);
        let mut data = f.clone();
        data.extend_from_slice(&f);
        let expect = vec![f.clone(), f.clone()];
        for chunk in [13usize, 64, 512, 8192, 16384] {
            let got = parse_all(&data, chunk);
            assert_eq!(got, expect, "chunk {chunk}");
        }
    }

    #[test]
    fn framework_byte_by_byte_truncated() {
        // Byte-by-byte through the framework on a truncated frame: one
        // EOF-flushed packet. (Byte-by-byte on complete frames is covered
        // by the direct driver in find_frame_end_chunked_equivalence.)
        let f = build_frame(PREFIX_HR, 256, 120, 1272, 512);
        let got = parse_all(&f, 1);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], f);
    }

    #[test]
    fn framework_full_standard_frame() {
        // The complete 188416-byte standard frame (CID 1253) is emitted
        // whole; moderate chunk sizes only.
        let std = build_frame(PREFIX_STD, 1920, 1080, 1253, 188416);
        let expect = vec![std.clone()];
        for chunk in [std.len(), 1000, 16384, 100000] {
            let got = parse_all(&std, chunk);
            assert_eq!(got, expect, "chunk {chunk}");
        }
    }

    #[test]
    fn framework_444_standard_prefix() {
        // 00 00 02 80 02 XX (DNXHD_HEADER_444) with CID 1256 (4:4:4,
        // frame_size 1835008): truncated to 512 bytes, EOF-flushed whole.
        let f = build_frame(PREFIX_444, 1920, 1080, 1256, 512);
        let got = parse_all(&f, f.len());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], f);
        assert_eq!(ff_dnxhd_get_frame_size(1256), 1835008);
    }

    #[test]
    fn framework_leading_trailing_garbage() {
        let f = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        // Leading garbage is part of the frame.
        let mut lead = vec![0xAAu8; 100];
        lead.extend_from_slice(&f);
        let got = parse_all(&lead, lead.len());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].len(), 16384 + 100);
        assert_eq!(&got[0][100..], &f[..]);
        // Trailing garbage is a separate EOF-flushed packet.
        let mut trail = f.clone();
        trail.extend_from_slice(&[0xBBu8; 50]);
        let got = parse_all(&trail, trail.len());
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], f);
        assert_eq!(got[1], vec![0xBBu8; 50]);
    }

    #[test]
    #[allow(clippy::assert_is_empty)] // assert!(x.is_empty()) is the intent
    fn framework_eof_flush_and_empty() {
        let f = build_frame(PREFIX_HR, 256, 120, 1272, 16384);
        // Truncated frame -> one EOF-flushed packet.
        let got = parse_all(&f[..1000], 1000);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], f[..1000]);
        // Empty input -> no packets.
        assert!(parse_all(&[], 1).is_empty());
        // Complete frame + EOF -> exactly one packet, no extra flush.
        let got = parse_all(&f, f.len());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], f);
    }

    #[test]
    fn framework_complete_frames_flag() {
        let mut reg = ParserRegistry::new();
        reg.register(ff_dnxhd_parser());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXHD).expect("dnxhd parser");
        let mut avctx = new_avctx();
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let data = [0xAAu8; 37];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, 37);
        assert_eq!(pkt.unwrap().data(), &data[..]);
        // EOF: empty packet, index 0.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 37).unwrap();
        assert_eq!(index, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn framework_codec_id_mismatch() {
        let mut reg = ParserRegistry::new();
        reg.register(ff_dnxhd_parser());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXHD).expect("dnxhd parser");
        let mut avctx = new_avctx();
        avctx.codec_id = AV_CODEC_ID_NONE;
        assert!(av_parser_parse2(&mut s, &mut avctx, &[0u8], 0, 0, 0).is_err());
    }

    #[test]
    fn hex_smoke_std1080_header() {
        // Real 1920x1080 DNxHD header (CID 1253) captured from ffmpeg 9.1.
        let hdr = hex_bytes(
            "00000280010180a00000000000000000000000000000000004380780000438000038880000000000000004e580000000",
        );
        assert_eq!(hdr.len(), 48);
        assert_eq!(ff_dnxhd_parse_header_prefix(&hdr), DNXHD_HEADER_INITIAL);
        assert_eq!(ff_dnxhd_get_frame_size(1253), 188416);
        let mut dctx = DnxhdParser::new();
        // Full synthetic frame: header + zero payload.
        let mut frame = vec![0u8; 188416];
        frame[..48].copy_from_slice(&hdr);
        assert_eq!(dnxhd_find_frame_end(&mut dctx, &frame), 188416);
    }
}
