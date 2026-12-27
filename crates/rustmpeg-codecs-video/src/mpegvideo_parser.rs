//! MPEG-1 / MPEG-2 video parser — literal port of
//! `libavcodec/mpegvideo_parser.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`mpeg1_find_frame_end`] (`mpeg1_find_frame_end()`): the frame-boundary
//!   state machine over a [`ParseContext`] (the `0/1/2/3/4` `frame_start_found`
//!   states, `EXT_START_CODE` byte-wise skipping, `SEQ_END_CODE` early exit and
//!   the `ff_fetch_timestamp()` hook on `PICTURE_START_CODE`).
//! * [`mpegvideo_extract_headers`] (`mpegvideo_extract_headers()`): the
//!   sequence / sequence-extension / picture / picture-coding-extension header
//!   reader. It publishes `pict_type`, `repeat_pict`, `field_order`,
//!   `picture_structure`, `format`, `width`/`height`/`coded_width`/
//!   `coded_height` on the parser context and `framerate`, `bit_rate`,
//!   `rc_max_rate`, `has_b_frames`, `codec_id` on the codec context.
//! * [`mpegvideo_parse`] (`mpegvideo_parse()`): the `FFCodecParser.parse`
//!   callback — `PARSER_FLAG_COMPLETE_FRAMES` short circuit, frame finding,
//!   [`ff_combine_frame`] reassembly and header extraction.
//! * [`MpegVideoParser`] (`struct MpvParseContext`): the private parser state,
//!   implementing [`ParserImpl`] so it plugs into
//!   [`av_parser_init`](rustmpeg_codec_core::parser::av_parser_init) /
//!   [`av_parser_parse2`](rustmpeg_codec_core::parser::av_parser_parse2).
//! * [`MpegVideoParser::descriptor`] (`ff_mpegvideo_parser`,
//!   `PARSER_CODEC_LIST(AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO)`).
//!
//! # Mapping notes
//!
//! * C reads the private state back from `s->priv_data` inside
//!   `mpegvideo_extract_headers()`; the local model has no trait-object
//!   downcast, so the concrete [`MpegVideoParser`] is passed explicitly.
//! * `ff_set_dimensions()` is `pub(crate)` in `rustmpeg-codec-core`; it is
//!   re-implemented here verbatim (on top of the public
//!   [`av_image_check_size2`]) exactly like the C `utils.c` original, including
//!   the `AV_CEIL_RSHIFT` lowres path.
//! * `ff_dlog()` is a no-op in release builds and is not modeled.
//! * `av_assert1(pc->frame_start_found >= 0 && <= 4)` becomes a `debug_assert!`
//!   (C compiles it out with `ASSERT_LEVEL < 1`).
//!
//! # Traps (upstream quirks preserved)
//!
//! * `mpeg1_find_frame_end` returns the index of the first byte of the *next*
//!   frame, which can be negative (`i - 3`): the boundary then lies a few
//!   bytes before the scanned region (a start code split across calls) and
//!   `ff_combine_frame` turns it into overread bytes.
//! * On `SEQ_END_CODE` the state machine resets `pc->state = -1` (`u32::MAX`)
//!   and returns `i + 1`; the same reset happens when a non-slice `0x1xx`
//!   start code terminates a frame.
//! * `mpegvideo_extract_headers` walks start codes with
//!   `avpriv_find_start_code` and stops at the first slice start code or when
//!   the last 4 bytes are `FF FF FF FF` (`case -1`), so a header split across
//!   frames is only parsed once the whole frame has been reassembled.
//! * The `bit_rate` publication rules differ per codec: MPEG-2 sets
//!   `rc_max_rate` (but `bit_rate` only when `vbv_delay != 0xFFFF`), MPEG-1
//!   sets `bit_rate` (unless the bit-rate field is the escape value
//!   `0x3FFFF`).
//! * `avctx->framerate` is multiplied in place by the sequence-extension
//!   `frame_rate_ext_n/d + 1` factors, while the base rate used for the
//!   multiplication is `pc->frame_rate` (the un-extended table entry).
//! * `s->repeat_pict`/`field_order`/`picture_structure` are overwritten at the
//!   end for MPEG-1 (`repeat_pict = 1`, `picture_structure = FRAME`,
//!   `field_order = PROGRESSIVE`) or when more than one picture coding
//!   extension was seen (`field_order = first_field`).
//!
//! # Documented limits
//!
//! * `av_image_check_size2()` is called without a log context (the local
//!   port has no `void *log_ctx`); the return value and the
//!   `width = height = 0` failure path are identical.
//! * The C `int` overflows (`framerate.num/den` products, `400LL * bit_rate`)
//!   are modeled with `wrapping_mul` / `i64` exactly like two's-complement C.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    // Literal C port: the range comparisons and nested ifs mirror the C
    // source exactly (do not "simplify" into RangeInclusive::contains).
    clippy::manual_range_contains,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::match_same_arms
)]

use rustmpeg_codec_core::avcodec::{av_image_check_size2, AVCodecContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO};
use rustmpeg_codec_core::parser::{
    ff_combine_frame, ff_fetch_timestamp, AVCodecParser, AVCodecParserContext, ParseContext,
    ParserImpl, END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codec_core::utils::avpriv_find_start_code;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::AVPacket;

use crate::mpeg12framerate::FF_MPEG12_FRAME_RATE_TAB;

// Start codes (`libavcodec/mpeg12.h`).
const SEQ_END_CODE: u32 = 0x0000_01b7;
const SEQ_START_CODE: u32 = 0x0000_01b3;
const PICTURE_START_CODE: u32 = 0x0000_0100;
const SLICE_MIN_START_CODE: u32 = 0x0000_0101;
const SLICE_MAX_START_CODE: u32 = 0x0000_01af;
const EXT_START_CODE: u32 = 0x0000_01b5;

/// `AV_FIELD_UNKNOWN` (`libavutil/pixfmt.h`, `enum AVFieldOrder`).
const AV_FIELD_UNKNOWN: i32 = 0;
/// `AV_FIELD_PROGRESSIVE`.
const AV_FIELD_PROGRESSIVE: i32 = 1;
/// `AV_FIELD_TT`.
const AV_FIELD_TT: i32 = 2;
/// `AV_FIELD_BB`.
const AV_FIELD_BB: i32 = 3;

/// `AV_PICTURE_STRUCTURE_TOP_FIELD` (`libavutil/avutil.h`).
const AV_PICTURE_STRUCTURE_TOP_FIELD: i32 = 1;
/// `AV_PICTURE_STRUCTURE_BOTTOM_FIELD`.
const AV_PICTURE_STRUCTURE_BOTTOM_FIELD: i32 = 2;
/// `AV_PICTURE_STRUCTURE_FRAME`.
const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;

/// `FFALIGN(a, b)` for the non-negative dimensions parsed here.
#[inline]
fn ffalign(a: i32, b: i32) -> i32 {
    (a.wrapping_add(b - 1)) & !(b - 1)
}

/// `AV_CEIL_RSHIFT(a, b)` (`libavutil/common.h`) for the non-negative
/// dimensions / lowres used by `ff_set_dimensions`.
fn av_ceil_rshift(a: i32, b: i32) -> i32 {
    if b <= 0 {
        return a;
    }
    if b >= 31 {
        return 0;
    }
    ((a as u32).wrapping_add((1u32 << b) - 1) >> b) as i32
}

/// `ff_set_dimensions()` (`libavcodec/utils.c`), verbatim port on top of the
/// public [`av_image_check_size2`] (the C original also passes a log context).
fn ff_set_dimensions(ctx: &mut AVCodecContext, width: i32, height: i32) -> i32 {
    let mut width = width;
    let mut height = height;
    let ret = av_image_check_size2(
        width as u32,
        height as u32,
        ctx.max_pixels(),
        AV_PIX_FMT_NONE,
    );
    if ret < 0 {
        width = 0;
        height = 0;
    }
    ctx.coded_width = width;
    ctx.coded_height = height;
    let lowres = ctx.lowres();
    let w = av_ceil_rshift(width, lowres);
    let h = av_ceil_rshift(height, lowres);
    ctx.set_width_height(w, h);
    ret
}

/// `mpegvideo_parse_init()` (`mpegvideo_parser.c`): `av_cold` init callback.
///
/// C sets `s->pict_type = AV_PICTURE_TYPE_NONE` (the first frame might be
/// partial). The local [`av_parser_init`] folds the factory into the
/// constructor and cannot run callbacks on `s`, so callers that need the C
/// post-init state must invoke this explicitly.
pub fn mpegvideo_parse_init(s: &mut AVCodecParserContext) -> i32 {
    s.pict_type = picture_type::NONE;
    0
}

/// `struct MpvParseContext` (`mpegvideo_parser.c`): the parser private data.
///
/// Implements [`ParserImpl`] so it can be registered through
/// [`MpegVideoParser::descriptor`] / `av_parser_init()`.
pub struct MpegVideoParser {
    /// `ParseContext pc` (embedded by value in C).
    pub pc: ParseContext,
    /// `AVRational frame_rate`: base rate from the sequence header.
    pub frame_rate: AVRational,
    /// `int progressive_sequence`.
    pub progressive_sequence: i32,
    /// `int width`.
    pub width: i32,
    /// `int height`.
    pub height: i32,
}

impl Default for MpegVideoParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegVideoParser {
    /// `av_mallocz(priv_data_size)` zero state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            frame_rate: AVRational::new(0, 0),
            progressive_sequence: 0,
            width: 0,
            height: 0,
        }
    }

    /// The `ff_mpegvideo_parser` descriptor
    /// (`PARSER_CODEC_LIST(AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO)`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(
            &[AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO],
            "mpegvideo",
            || Box::new(Self::new()),
        )
    }
}

/// `mpeg1_find_frame_end()` (`mpegvideo_parser.c`): find the end of the
/// current frame in the bitstream.
///
/// Returns the position of the first byte of the next frame, `END_NOT_FOUND`
/// when no boundary was found, or `0` for an empty buffer (EOF is considered
/// the end of the frame). The returned index may be negative: the boundary
/// then lies a few bytes before the scanned region and `ff_combine_frame`
/// turns it into overread bytes.
///
/// `s` is the C `AVCodecParserContext *s` (may be `None`; C checks `s &&`
/// before the `ff_fetch_timestamp` hook).
pub fn mpeg1_find_frame_end(
    pc: &mut ParseContext,
    buf: &[u8],
    mut s: Option<&mut AVCodecParserContext>,
) -> i32 {
    let buf_size = buf.len() as i32;
    let mut state = pc.state;

    /* EOF considered as end of frame */
    if buf_size == 0 {
        return 0;
    }

    /*
      0  frame start         -> 1/4
      1  first_SEQEXT        -> 0/2
      2  first field start   -> 3/0
      3  second_SEQEXT       -> 2/0
      4  searching end
    */

    let mut i: i32 = 0;
    while i < buf_size {
        debug_assert!((0..=4).contains(&pc.frame_start_found));
        if pc.frame_start_found & 1 != 0 {
            if state == EXT_START_CODE && (buf[i as usize] & 0xF0) != 0x80 {
                pc.frame_start_found -= 1;
            } else if state == EXT_START_CODE + 2 {
                if (buf[i as usize] & 3) == 3 {
                    pc.frame_start_found = 0;
                } else {
                    pc.frame_start_found = (pc.frame_start_found + 1) & 3;
                }
            }
            state = state.wrapping_add(1);
        } else {
            let rel = avpriv_find_start_code(&buf[i as usize..buf_size as usize], &mut state);
            i = rel as i32 + i - 1;
            if pc.frame_start_found == 0
                && state >= SLICE_MIN_START_CODE
                && state <= SLICE_MAX_START_CODE
            {
                i += 1;
                pc.frame_start_found = 4;
            }
            if state == SEQ_END_CODE {
                pc.frame_start_found = 0;
                pc.state = u32::MAX;
                return i + 1;
            }
            if pc.frame_start_found == 2 && state == SEQ_START_CODE {
                pc.frame_start_found = 0;
            }
            if pc.frame_start_found < 4 && state == EXT_START_CODE {
                pc.frame_start_found += 1;
            }
            if pc.frame_start_found == 4 && (state & 0xFFFF_FF00) == 0x100 {
                if state < SLICE_MIN_START_CODE || state > SLICE_MAX_START_CODE {
                    pc.frame_start_found = 0;
                    pc.state = u32::MAX;
                    return i - 3;
                }
            }
            if pc.frame_start_found == 0 {
                if let Some(ctx) = s.as_deref_mut() {
                    if state == PICTURE_START_CODE {
                        ff_fetch_timestamp(ctx, i - 3, 1, i32::from(i > 3));
                    }
                }
            }
        }
        i += 1;
    }
    pc.state = state;
    END_NOT_FOUND
}

/// `mpegvideo_extract_headers()` (`mpegvideo_parser.c`).
///
/// C reads the private state from `s->priv_data`; the local model passes the
/// concrete [`MpegVideoParser`] explicitly (no trait-object downcast).
///
/// `buf` is the whole frame; `buf_size` is its length (C signature keeps the
/// redundant length because `buf` is a raw pointer).
pub fn mpegvideo_extract_headers(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    pc: &mut MpegVideoParser,
    buf: &[u8],
    buf_size: i32,
) {
    let buf_end = buf_size as usize;
    let mut bytes_left;
    let mut did_set_size = 0;
    let mut set_dim_ret = 0;
    let mut bit_rate = 0;
    let mut vbv_delay = 0;
    let mut pix_fmt = AV_PIX_FMT_NONE;

    // number of picture coding extensions (i.e. MPEG2 pictures)
    // in this packet - should be 1 or 2
    let mut nb_pic_ext = 0;
    // when there are two pictures in the packet this indicates
    // which field is in the first of them
    let mut first_field = AV_FIELD_UNKNOWN;

    // FIXME replace the crap with get_bits()
    let mut pos = 0usize;
    while pos < buf_end {
        let mut start_code: u32 = u32::MAX;
        let rel = avpriv_find_start_code(&buf[pos..buf_end], &mut start_code);
        pos += rel;
        bytes_left = buf_end as i32 - pos as i32;
        match start_code {
            PICTURE_START_CODE => {
                if bytes_left >= 2 {
                    s.pict_type = i32::from(buf[pos + 1] >> 3) & 7;
                    if bytes_left >= 4 {
                        vbv_delay = (i32::from(buf[pos + 1] & 0x07) << 13)
                            | (i32::from(buf[pos + 2]) << 5)
                            | i32::from(buf[pos + 3] >> 3);
                    }
                }
            }
            SEQ_START_CODE => {
                if bytes_left >= 7 {
                    let frame_rate_index = buf[pos + 3] & 0xf;

                    pc.width = (i32::from(buf[pos]) << 4) | i32::from(buf[pos + 1] >> 4);
                    pc.height = (i32::from(buf[pos + 1] & 0x0f) << 8) | i32::from(buf[pos + 2]);
                    if avctx.width() == 0
                        || avctx.height() == 0
                        || avctx.coded_width == 0
                        || avctx.coded_height == 0
                    {
                        set_dim_ret = ff_set_dimensions(avctx, pc.width, pc.height);
                        did_set_size = 1;
                    }
                    pix_fmt = AV_PIX_FMT_YUV420P;
                    pc.frame_rate = FF_MPEG12_FRAME_RATE_TAB[frame_rate_index as usize];
                    avctx.framerate = pc.frame_rate;
                    bit_rate = (i32::from(buf[pos + 4]) << 10)
                        | (i32::from(buf[pos + 5]) << 2)
                        | i32::from(buf[pos + 6] >> 6);
                    avctx.codec_id = AV_CODEC_ID_MPEG1VIDEO;
                }
            }
            EXT_START_CODE => {
                if bytes_left >= 1 {
                    match buf[pos] >> 4 {
                        // ext_type
                        0x1 => {
                            /* sequence extension */
                            if bytes_left >= 6 {
                                let horiz_size_ext =
                                    ((i32::from(buf[pos + 1]) & 1) << 1) | i32::from(buf[pos + 2] >> 7);
                                let vert_size_ext = (i32::from(buf[pos + 2]) >> 5) & 3;
                                let bit_rate_ext = ((i32::from(buf[pos + 2]) & 0x1F) << 7)
                                    | i32::from(buf[pos + 3] >> 1);
                                let frame_rate_ext_n = (i32::from(buf[pos + 5]) >> 5) & 3;
                                let frame_rate_ext_d = i32::from(buf[pos + 5]) & 0x1f;
                                pc.progressive_sequence = i32::from(buf[pos + 1]) & (1 << 3);
                                avctx.set_option_int(
                                    "has_b_frames",
                                    i64::from((buf[pos + 5] >> 7) == 0),
                                );

                                match (buf[pos + 1] >> 1) & 3 {
                                    // chroma_format
                                    1 => pix_fmt = AV_PIX_FMT_YUV420P,
                                    2 => pix_fmt = AV_PIX_FMT_YUV422P,
                                    3 => pix_fmt = AV_PIX_FMT_YUV444P,
                                    _ => {}
                                }

                                pc.width = (pc.width & 0xFFF) | (horiz_size_ext << 12);
                                pc.height = (pc.height & 0xFFF) | (vert_size_ext << 12);
                                bit_rate = (bit_rate & 0x3FFFF) | (bit_rate_ext << 18);
                                if did_set_size != 0 {
                                    set_dim_ret = ff_set_dimensions(avctx, pc.width, pc.height);
                                }
                                avctx.framerate.num =
                                    pc.frame_rate.num.wrapping_mul(frame_rate_ext_n + 1);
                                avctx.framerate.den =
                                    pc.frame_rate.den.wrapping_mul(frame_rate_ext_d + 1);
                                avctx.codec_id = AV_CODEC_ID_MPEG2VIDEO;
                            }
                        }
                        0x8 => {
                            /* picture coding extension */
                            if bytes_left >= 5 {
                                let top_field_first = i32::from(buf[pos + 3]) & (1 << 7);
                                let repeat_first_field = i32::from(buf[pos + 3]) & (1 << 1);
                                let progressive_frame = i32::from(buf[pos + 4]) & (1 << 7);

                                /* check if we must repeat the frame */
                                s.repeat_pict = 1;
                                if repeat_first_field != 0 {
                                    if pc.progressive_sequence != 0 {
                                        if top_field_first != 0 {
                                            s.repeat_pict = 5;
                                        } else {
                                            s.repeat_pict = 3;
                                        }
                                    } else if progressive_frame != 0 {
                                        s.repeat_pict = 2;
                                    }
                                }

                                if pc.progressive_sequence == 0 && progressive_frame == 0 {
                                    if top_field_first != 0 {
                                        s.field_order = AV_FIELD_TT;
                                    } else {
                                        s.field_order = AV_FIELD_BB;
                                    }
                                } else {
                                    s.field_order = AV_FIELD_PROGRESSIVE;
                                }

                                s.picture_structure = i32::from(buf[pos + 2]) & 3;

                                if nb_pic_ext == 0 {
                                    // remember parity of the first field for the case
                                    // when there are 2 fields in packet
                                    match s.picture_structure {
                                        AV_PICTURE_STRUCTURE_BOTTOM_FIELD => {
                                            first_field = AV_FIELD_BB;
                                        }
                                        AV_PICTURE_STRUCTURE_TOP_FIELD => {
                                            first_field = AV_FIELD_TT;
                                        }
                                        _ => {}
                                    }
                                }

                                nb_pic_ext += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
            u32::MAX => break, // case -1: goto the_end
            _ => {
                /* we stop parsing when we encounter a slice. It ensures
                   that this function takes a negligible amount of time */
                if start_code >= SLICE_MIN_START_CODE
                    && start_code <= SLICE_MAX_START_CODE
                {
                    break;
                }
            }
        }
    }
    // the_end:
    if set_dim_ret < 0 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "Failed to set dimensions\n",
        );
    }

    if avctx.codec_id == AV_CODEC_ID_MPEG2VIDEO && bit_rate != 0 && bit_rate != 0x3FFFF {
        avctx.set_option_int("maxrate", 400 * i64::from(bit_rate));
    }
    if bit_rate != 0
        && ((avctx.codec_id == AV_CODEC_ID_MPEG1VIDEO && bit_rate != 0x3FFFF)
            || vbv_delay != 0xFFFF)
    {
        avctx.set_bit_rate(400 * i64::from(bit_rate));
    }

    if pix_fmt != AV_PIX_FMT_NONE {
        s.format = pix_fmt;
        s.width = pc.width;
        s.height = pc.height;
        s.coded_width = ffalign(pc.width, 16);
        s.coded_height = ffalign(pc.height, 16);
    }

    if avctx.codec_id == AV_CODEC_ID_MPEG1VIDEO || nb_pic_ext > 1 {
        s.repeat_pict = 1;
        s.picture_structure = AV_PICTURE_STRUCTURE_FRAME;
        s.field_order = if nb_pic_ext > 1 {
            first_field
        } else {
            AV_FIELD_PROGRESSIVE
        };
    }
}

/// `mpegvideo_parse()` (`mpegvideo_parser.c`): the `FFCodecParser.parse`
/// callback.
///
/// Returns `(next, frame)` where `next` is the C return value (bytes of
/// `buf` consumed, may be negative) and `frame` is the C `*poutbuf` view
/// (`None` when C sets `*poutbuf = NULL`, i.e. no complete frame yet).
pub fn mpegvideo_parse(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    parser: &mut MpegVideoParser,
    buf: &[u8],
) -> (i32, Option<Vec<u8>>) {
    let buf_size = buf.len() as i32;
    let next;
    let frame: Option<Vec<u8>>;

    if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
        next = buf_size;
        frame = Some(buf.to_vec());
    } else {
        next = mpeg1_find_frame_end(&mut parser.pc, buf, Some(s));

        match ff_combine_frame(&mut parser.pc, next, buf) {
            // C: ff_combine_frame() < 0 -> *poutbuf = NULL, return buf_size.
            Ok((-1, _)) => return (buf_size, None),
            Ok((0, f)) => frame = f,
            Ok(_) | Err(_) => return (buf_size, None),
        }
    }
    /* we have a full frame : we just parse the first few MPEG headers
       to have the full timing information. The time take by this
       function should be negligible for uncorrupted streams */
    if let Some(f) = &frame {
        mpegvideo_extract_headers(s, avctx, parser, f, f.len() as i32);
    }
    ff_dlog_note(s, avctx);

    (next, frame)
}

/// `ff_dlog(NULL, "pict_type=%d frame_rate=%0.3f repeat_pict=%d\n", ...)`:
/// debug-only in C (compiled out without `FF_DEBUG`), kept as a no-op hook.
fn ff_dlog_note(_s: &AVCodecParserContext, _avctx: &AVCodecContext) {}

impl ParserImpl for MpegVideoParser {
    #[allow(clippy::too_many_lines)]
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let (next, frame) = mpegvideo_parse(s, avctx, self, buf);
        // C sets *poutbuf non-NULL whenever a frame is ready (even empty);
        // av_parser_parse2() filters empty packets before delivery.
        let pkt = frame.map(|f| AVPacket::new(&f));
        Ok((next, pkt))
    }

    fn close(&mut self) {
        // ff_parse_close(): free the ParseContext buffer.
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        // The C parser serves both codec ids; MPEG-1 is the primary one.
        AV_CODEC_ID_MPEG1VIDEO
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::parser::{
        av_parser_close, av_parser_init, av_parser_parse2, ParserRegistry,
    };

    fn avctx(codec_id: i32) -> AVCodecContext {
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = codec_id;
        // The local "b"/"ab" options share storage and the "ab" default
        // (128000) wins over AV_CODEC_DEFAULT_BITRATE, so seed both rate
        // fields to 0 to mirror the C harness's zero-initialized AVCodecContext.
        avctx.set_bit_rate(0);
        avctx.set_option_int("maxrate", 0);
        avctx
    }

    /// Drive [`ParserImpl::parse`] directly and return `(next, frame bytes)`.
    /// Empty frames are filtered exactly like `av_parser_parse2()` does
    /// (`pkt.filter(|p| p.size() > 0)`), so `None` means "no packet".
    fn feed(
        p: &mut MpegVideoParser,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        data: &[u8],
    ) -> (i32, Option<Vec<u8>>) {
        let (ret, pkt) = p.parse(s, avctx, data).expect("parse");
        (ret, pkt.and_then(|k| (!k.data().is_empty()).then(|| k.data().to_vec())))
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// MPEG-1: SEQ(64x48, 25fps, 400kbps) + I-pic + slice + P-pic + slice + SEQ_END.
    ///
    /// Layout: SEQ 0..12, I-pic 12..20, slice 20..25, P-pic 25..33,
    /// slice 33..38, SEQ_END 38..42.
    const MPEG1_STREAM: &str = concat!(
        "000001b30400301300fa2040", // sequence header (12 bytes)
        "00000100000fffff",         // I picture (vbv_delay 0xFFFF)
        "0000010100",               // slice 0
        "000001000017ffff",         // P picture
        "0000010100",               // slice 1
        "000001b7",                 // sequence end
    );

    #[test]
    fn descriptor_covers_both_codecs() {
        let d = MpegVideoParser::descriptor();
        assert_eq!(
            d.codec_ids,
            [AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, 0, 0, 0, 0, 0]
        );
        assert_eq!(d.name, "mpegvideo");
        let mut reg = ParserRegistry::new();
        reg.register(d);
        for cid in [AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO] {
            let s = av_parser_init(&reg, cid).expect("parser init");
            assert!(s.priv_data.is_some());
            // NOTE: the local `av_parser_init` folds the C `init` callback
            // into the factory and cannot touch `s`, so `pict_type` stays at
            // the `AVCodecParserContext::new` default (I) instead of the C
            // post-init NONE. `mpegvideo_parse_init` is ported separately.
            assert_eq!(s.pict_type, picture_type::I);
        }
        assert!(av_parser_init(&reg, 0).is_none());
    }

    #[test]
    fn parse_init_sets_pict_type_none() {
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!(mpegvideo_parse_init(&mut s), 0);
        assert_eq!(s.pict_type, picture_type::NONE);
    }

    #[test]
    fn mpeg1_stream_frame_split() {
        let data = hex(MPEG1_STREAM);
        assert_eq!(data.len(), 42);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s); // mirror the C init callback
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        // Whole buffer: frame 1 ends right before the second picture start
        // code (offset 25), frame 2 at SEQ_END (offset 38 + 4).
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data);
        assert_eq!(next, 25);
        let f1 = frame.expect("frame 1");
        assert_eq!(f1.len(), 25);
        assert_eq!(f1, data[..25]);
        assert_eq!(s.pict_type, 1); // I
        assert_eq!(s.width, 64);
        assert_eq!(s.height, 48);
        assert_eq!(s.coded_width, 64);
        assert_eq!(s.coded_height, 48);
        assert_eq!(s.format, AV_PIX_FMT_YUV420P);
        assert_eq!(s.repeat_pict, 1);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
        assert_eq!(s.field_order, AV_FIELD_PROGRESSIVE);
        assert_eq!(avctx.codec_id, AV_CODEC_ID_MPEG1VIDEO);
        assert_eq!(avctx.framerate, AVRational::new(25, 1));
        assert_eq!(avctx.bit_rate(), 400_000); // 400 * 1000
        assert_eq!(p.width, 64);
        assert_eq!(p.height, 48);
        assert_eq!(p.frame_rate, AVRational::new(25, 1));

        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data[25..]);
        assert_eq!(next, 17);
        let f2 = frame.expect("frame 2");
        assert_eq!(f2, data[25..]);
        assert_eq!(s.pict_type, 2); // P

        // EOF flush: nothing buffered -> no packet.
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &[]);
        assert_eq!(next, 0);
        assert!(frame.is_none());
    }

    #[test]
    fn mpeg1_stream_one_byte_at_a_time() {
        let data = hex(MPEG1_STREAM);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);
        let mut frames: Vec<Vec<u8>> = Vec::new();
        // Mirror the av_parser_parse2() caller: a negative index is clamped
        // to 0, so the same byte is re-fed until it is consumed.
        let mut i = 0;
        while i < data.len() {
            let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data[i..=i]);
            if let Some(f) = frame {
                frames.push(f);
            }
            if next > 0 {
                i += 1;
            }
        }
        let (_, frame) = feed(&mut p, &mut s, &mut avctx, &[]);
        if let Some(f) = frame {
            frames.push(f);
        }
        assert_eq!(frames.len(), 2, "one-byte feeding must reassemble");
        assert_eq!(frames[0], data[..25]);
        assert_eq!(frames[1], data[25..]);
    }

    #[test]
    fn mpeg2_progressive_stream() {
        // SEQ + sequence extension (progressive, 4:2:0) + I-pic + picture
        // coding extension (frame, progressive_frame) + slice + P-pic + ... + SEQ_END.
        //
        // Layout: SEQ 0..12, SEQ_EXT 12..22, I-pic 22..30, PIC_EXT 30..39,
        // slice 39..44, P-pic 44..52, PIC_EXT 52..61, slice 61..66,
        // SEQ_END 66..70.
        let stream = concat!(
            "000001b30400301300fa2040", // sequence header
            "000001b5148a00000100",     // sequence extension
            "00000100000fffff",         // I picture
            "000001b58000030080",       // picture coding extension (9 bytes)
            "0000010100",               // slice
            "000001000017ffff",         // P picture
            "000001b58000030080",       // picture coding extension
            "0000010100",               // slice
            "000001b7",                 // sequence end
        );
        let data = hex(stream);
        assert_eq!(data.len(), 70);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data);
        // Frame 1 ends at the second picture start code (offset 44).
        assert_eq!(next, 44);
        let f1 = frame.expect("frame 1");
        assert_eq!(f1, data[..44]);
        assert_eq!(s.pict_type, 1);
        assert_eq!(s.width, 64);
        assert_eq!(s.height, 48);
        assert_eq!(s.format, AV_PIX_FMT_YUV420P);
        assert_eq!(s.repeat_pict, 1);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
        assert_eq!(s.field_order, AV_FIELD_PROGRESSIVE);
        assert_eq!(avctx.codec_id, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(avctx.framerate, AVRational::new(25, 1));
        assert_eq!(avctx.has_b_frames(), 1);
        // MPEG-2 with vbv_delay == 0xFFFF: rc_max_rate set, bit_rate not.
        assert_eq!(avctx.option_int("maxrate"), 400_000);
        assert_eq!(avctx.bit_rate(), 0);
        assert_eq!(p.progressive_sequence, 8);

        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data[44..]);
        assert_eq!(next, 26);
        assert_eq!(frame.unwrap(), data[44..]);
        assert_eq!(s.pict_type, 2);
        // No SEQ in frame 2: pix_fmt NONE locally, so format/width stay.
        assert_eq!(s.width, 64);
    }

    #[test]
    fn mpeg2_field_pictures() {
        // progressive_sequence = 0. The boundary state machine's
        // frame_start_found == 2 ("first field start") state keeps the two
        // field pictures in ONE frame: the first field's slices do not set
        // frame_start_found = 4, and the second field's picture start code
        // does not terminate the frame. nb_pic_ext == 2 -> the final override
        // sets picture_structure = FRAME and field_order = first_field.
        //
        // Layout: SEQ 0..12, SEQ_EXT 12..22, PIC 22..30, PIC_EXT 30..39,
        // slice 39..44, PIC 44..52, PIC_EXT 52..61, slice 61..66,
        // SEQ_END 66..70.
        let stream = concat!(
            "000001b30400301300fa2040", // sequence header
            "000001b5148200000100",     // sequence extension (progressive_sequence=0)
            "00000100000fffff",         // I picture (top field)
            "000001b58000018200",       // picture coding ext: top field, tff, rff
            "0000010100",               // slice
            "00000100000fffff",         // I picture (bottom field)
            "000001b58000020000",       // picture coding ext: bottom field
            "0000010100",               // slice
            "000001b7",                 // sequence end
        );
        let data = hex(stream);
        assert_eq!(data.len(), 70);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data);
        assert_eq!(next, 70, "both fields must land in one frame");
        assert_eq!(frame.expect("frame"), data);
        // extract_headers stops at the first slice, so only the top field's
        // headers are parsed: nb_pic_ext == 1, no final override.
        assert_eq!(s.field_order, AV_FIELD_TT);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_TOP_FIELD);
        assert_eq!(s.repeat_pict, 1); // rff but progressive_frame=0
        assert_eq!(p.progressive_sequence, 0);
    }

    #[test]
    fn mpeg2_two_pictures_in_one_packet() {
        // A header-only first picture (no slices) keeps the boundary state
        // machine at frame_start_found == 0, so the second picture lands in
        // the SAME frame: nb_pic_ext == 2 -> field_order = first_field.
        //
        // Layout: SEQ 0..12, SEQ_EXT 12..22, PIC1 22..30, PIC_EXT1 30..39,
        // PIC2 39..47, PIC_EXT2 47..56, slice 56..61, SEQ_END 61..65.
        let stream = concat!(
            "000001b30400301300fa2040", // sequence header
            "000001b5148200000100",     // sequence extension (progressive_sequence=0)
            "00000100000fffff",         // picture 1 (no slices)
            "000001b58000018200",       // picture coding ext: top field, tff, rff
            "000001000017ffff",         // picture 2
            "000001b58000020000",       // picture coding ext: bottom field
            "0000010100",               // slice
            "000001b7",                 // sequence end
        );
        let data = hex(stream);
        assert_eq!(data.len(), 65);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data);
        assert_eq!(next, 65, "both pictures must land in one frame");
        assert_eq!(frame.expect("frame"), data);
        assert_eq!(s.pict_type, 2); // second picture header wins
        assert_eq!(s.field_order, AV_FIELD_TT); // first_field of picture 1
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
        assert_eq!(s.repeat_pict, 1);
    }

    #[test]
    fn mpeg2_chroma_formats() {
        for (chroma_byte, want) in [(0x8cu8, AV_PIX_FMT_YUV422P), (0x8eu8, AV_PIX_FMT_YUV444P)] {
            let mut payload = [0u8; 6];
            payload[0] = 0x14;
            payload[1] = chroma_byte;
            payload[4] = 0x01; // marker bit
            let mut stream = hex("000001b30400301300fa2040");
            stream.extend_from_slice(&hex("000001b5"));
            stream.extend_from_slice(&payload);
            stream.extend_from_slice(&hex("00000100000fffff"));
            stream.extend_from_slice(&hex("0000010100"));
            stream.extend_from_slice(&hex("000001b7"));

            let mut p = MpegVideoParser::new();
            let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
            mpegvideo_parse_init(&mut s);
            let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);
            let (_, frame) = feed(&mut p, &mut s, &mut avctx, &stream);
            let f = frame.expect("frame");
            assert_eq!(s.format, want, "chroma {chroma_byte:02x}");
            assert_eq!(f.len(), stream.len());
        }
    }

    #[test]
    fn truncated_headers_ignored() {
        // The `bytes_left >= N` guards count from the start code to the END
        // of the frame, so a truly short header needs a small direct buffer.
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        // SEQ start code + 3 payload bytes: bytes_left = 3 < 7 -> skipped.
        let seq_short = hex("000001b3040030");
        mpegvideo_extract_headers(
            &mut s,
            &mut avctx,
            &mut p,
            &seq_short,
            seq_short.len() as i32,
        );
        assert_eq!(p.width, 0);
        assert_eq!(p.height, 0);
        assert_eq!(avctx.framerate, AVRational::new(0, 1));
        assert_eq!(s.format, -1);

        // EXT start code with no payload: bytes_left = 0 < 1 -> skipped.
        let ext_empty = hex("000001b5");
        mpegvideo_extract_headers(
            &mut s,
            &mut avctx,
            &mut p,
            &ext_empty,
            ext_empty.len() as i32,
        );

        // PIC start code + 1 payload byte: bytes_left = 1 < 2 -> skipped.
        let pic_short = hex("0000010000");
        mpegvideo_extract_headers(
            &mut s,
            &mut avctx,
            &mut p,
            &pic_short,
            pic_short.len() as i32,
        );
        assert_eq!(s.pict_type, picture_type::NONE);

        // PIC start code + 3 payload bytes: bytes_left = 3 >= 2 but < 4 ->
        // pict_type parsed, vbv_delay not.
        let pic_3 = hex("000001000017ff");
        mpegvideo_extract_headers(&mut s, &mut avctx, &mut p, &pic_3, pic_3.len() as i32);
        assert_eq!(s.pict_type, 2);

        // SEQ start code + 6 payload bytes: bytes_left = 6 < 7 -> skipped.
        let seq_6 = hex("000001b30400301300fa");
        mpegvideo_extract_headers(&mut s, &mut avctx, &mut p, &seq_6, seq_6.len() as i32);
        assert_eq!(p.width, 0);

        // SEQ start code + 7 payload bytes: parsed.
        let seq_7 = hex("000001b30400301300fa20");
        mpegvideo_extract_headers(&mut s, &mut avctx, &mut p, &seq_7, seq_7.len() as i32);
        assert_eq!(p.width, 64);
        assert_eq!(p.height, 48);
    }

    #[test]
    fn extract_headers_stops_at_slice_and_ff_tail() {
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        // A slice start code stops the walk: the second picture header is
        // never parsed.
        let stream = hex(concat!(
            "000001b30400301300fa2040", // SEQ
            "00000100000fffff",         // I picture
            "0000010100",               // slice -> stop
            "000001000017ffff",         // P picture (not parsed)
        ));
        mpegvideo_extract_headers(
            &mut s,
            &mut avctx,
            &mut p,
            &stream,
            stream.len() as i32,
        );
        assert_eq!(s.pict_type, 1);

        // An FF FF FF FF tail (`case -1`) also stops the walk.
        let mut stream2 = hex("000001b30400301300fa2040");
        stream2.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        let mut s2 = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s2);
        mpegvideo_extract_headers(
            &mut s2,
            &mut avctx,
            &mut p,
            &stream2,
            stream2.len() as i32,
        );
        assert_eq!(s2.width, 64);
    }

    #[test]
    fn complete_frames_flag() {
        let data = hex(MPEG1_STREAM);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);

        // With PARSER_FLAG_COMPLETE_FRAMES the whole input is one frame and
        // the boundary state machine is not run at all. extract_headers still
        // stops at the first slice, so the I picture wins.
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data);
        assert_eq!(next, data.len() as i32);
        assert_eq!(frame.unwrap(), data);
        assert_eq!(s.pict_type, 1);
        assert_eq!(p.pc.state, 0); // untouched
        assert_eq!(p.pc.frame_start_found, 0);
    }

    #[test]
    fn all_ff_tail_and_garbage() {
        // No start codes at all: the data is buffered (the C callback returns
        // buf_size when ff_combine_frame buffers) and flushed at EOF.
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);
        let garbage = [0xFFu8; 16];
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &garbage);
        assert_eq!(next, 16);
        assert!(frame.is_none());
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &[]);
        assert_eq!(next, 0);
        assert_eq!(frame.unwrap(), garbage);
    }

    #[test]
    fn seq_end_early_exit() {
        // A bare SEQ_END returns immediately, even without any picture.
        let data = hex("000001b7");
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data);
        assert_eq!(next, 4);
        assert_eq!(frame.unwrap(), data);
        assert_eq!(p.pc.state, u32::MAX);
    }

    #[test]
    fn av_parser_parse2_integration() {
        let mut reg = ParserRegistry::new();
        reg.register(MpegVideoParser::descriptor());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_MPEG1VIDEO).unwrap();
        // The local av_parser_init cannot run the C init callback.
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);
        let data = hex(MPEG1_STREAM);

        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 100, 90, 0).unwrap();
        assert_eq!(index, 25);
        let pkt = pkt.expect("packet");
        assert_eq!(pkt.data(), &data[..25]);
        assert_eq!(s.pict_type, 1);
        assert_eq!(s.width, 64);
        assert_eq!(avctx.width(), 64);
        assert_eq!(avctx.framerate, AVRational::new(25, 1));

        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &data[25..], 200, 190, 25).unwrap();
        assert_eq!(index, 17);
        let pkt = pkt.expect("packet");
        assert_eq!(pkt.data(), &data[25..]);
        assert_eq!(s.pict_type, 2);

        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 42).unwrap();
        assert_eq!(index, 0);
        assert!(pkt.is_none());
        av_parser_close(&mut Some(s));
    }

    #[test]
    fn find_frame_end_returns_negative_for_split_start_code() {
        // The P-picture start code (offset 25) is split so that its 00 00
        // prefix ends the first call and 01 00 begins the second: the second
        // call must report next == -2 so ff_combine_frame overreads.
        let data = hex(MPEG1_STREAM);
        let mut p = MpegVideoParser::new();
        let mut s = AVCodecParserContext::new(MpegVideoParser::descriptor());
        mpegvideo_parse_init(&mut s);
        let mut avctx = avctx(AV_CODEC_ID_MPEG1VIDEO);
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data[..27]);
        assert_eq!(next, 27);
        assert!(frame.is_none());
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data[27..]);
        assert_eq!(next, -2);
        let f = frame.expect("frame 1 reassembled");
        assert_eq!(f, data[..25]);
        // The two overread bytes (00 00) are replayed before the next frame.
        assert_eq!(p.pc.overread, 2);
        // av_parser_parse2() clamps the negative index to 0, so the caller
        // re-feeds the SAME buffer; the replayed overread prefix plus the
        // re-scanned tail then complete frame 2.
        let (next, frame) = feed(&mut p, &mut s, &mut avctx, &data[27..]);
        assert_eq!(next, 15);
        assert_eq!(frame.expect("frame 2"), data[25..]);
    }
}
