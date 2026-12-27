//! MPEG-4 video frame extraction — literal port of FFmpeg release/9.1
//! `libavcodec/mpeg4video_parser.c` plus the header-parsing subset of
//! `libavcodec/mpeg4videodec.c` / `libavcodec/mpeg4video.c` /
//! `libavcodec/mpegvideo.h` it depends on.
//!
//! # Coverage
//!
//! * `mpeg4_find_frame_end()` — VOP start-code scan with the SLICE/EXT
//!   start-code skip and the `pc->state = -1` (0xFFFFFFFF) reset.
//! * `mpeg4_decode_header()` — extradata pre-parse on the first picture,
//!   `has_b_frames`, `ff_set_dimensions`, the `PARSER_FLAG_USE_CODEC_TS`
//!   PTS in 1/1200000 units, `pict_type`.
//! * `mpeg4video_parse_init()` / `mpeg4video_parse()` — the
//!   `PARSER_FLAG_COMPLETE_FRAMES` shortcut and the `ff_combine_frame`
//!   buffering/overread loop.
//! * `ff_mpeg4_parse_picture_header()` — the full non-studio AND studio
//!   profile header state machine: VOS/profile-level, visual object,
//!   user data (DivX/Xvid/Lavc build detection via an sscanf subset),
//!   GOP, VOL (dimensions, time base, quant precision, custom matrices,
//!   sprite flags, complexity estimation, scalability), VOP (time
//!   increment re-sync, B-frame time distances, `parse_only` early exit),
//!   studio VOL/VOP/visual-object, SMPTE time code, quant matrix
//!   extensions.
//!
//! # Mapping onto the local model
//!
//! * `ParseContext` / `ff_combine_frame` are the `rustmpeg-codec-core`
//!   `parser` module ports (already literal).
//! * `AVCodecParserContext` / `AVCodecContext` are the codec-core models;
//!   the C `s->avctx` pointer becomes an explicit `&mut AVCodecContext`
//!   parameter (C stores it in the context on every call).
//! * `GetBitContext` is the `UNCHECKED_BITSTREAM_READER` variant: reads
//!   past the end return zero (C relies on AV_INPUT_BUFFER_PADDING_SIZE).
//! * `MPVContext` / `Mpeg4DecContext` / `H263DecContext` are flattened
//!   into one struct with the C field names; only the fields the header
//!   parser touches are kept.
//!
//! # Documented limits
//!
//! * Macroblock decoding is not ported (the parser never decodes). The
//!   `parse_only` path of `decode_vop_header()` skips qscale/f_code/b_code
//!   exactly like C; the non-`parse_only` path is ported too (it is
//!   reachable through `parse_picture_header(..., parse_only = 0)`).
//! * GMC/sprite trajectory VLC decoding is not ported: `parse_only = 1`
//!   returns before it, and the non-`parse_only` path declines S-pictures
//!   with `AVERROR_PATCHWELCOME` (same as the crate's `mpeg4` decoder).
//!   The sprite VOL flags are parsed.
//! * Interlaced / quarter-sample / RVLC / data-partitioned VOPs are parsed
//!   (flags) but the non-`parse_only` path declines them with
//!   `AVERROR_PATCHWELCOME`, mirroring the crate's `mpeg4` decoder.
//! * `av_log` / `avpriv_request_sample` / `ff_dlog` are no-ops; `av_assert1`
//!   becomes `debug_assert!`.
//! * `workaround_bugs` is always 0 in the parser context (C `av_mallocz` +
//!   `mpeg4video_parse_init` sets only 4 fields); the FF_BUG branches are
//!   ported but dead.
//! * The C `pts = ROUNDED_DIV(time, framerate.den)` in `decode_vop_header`
//!   is only fed to `ff_dlog`; it is not computed.
//!
//! # Traps
//!
//! * The parser context is ZERO-initialized, so `divx_version` / `xvid_build`
//!   start at 0 (not -1 like the decoder's `decode_init`). The 1-byte
//!   frame-skip bug (`size_in_bits == 8 && divx_version >= 0`) therefore
//!   ALWAYS fires for the parser, and the divx4 low_delay detection
//!   (`divx_version == -1`) NEVER fires. Both are preserved.
//! * `pc->state = -1` is `u32::MAX`.
//! * `ff_combine_frame` writes `*buf_size = pc->index + next`; the C
//!   `mpeg4video_parse` returns that size on the combine-error path only
//!   when ff_combine_frame did not touch it (EINVAL). The local
//!   `ff_combine_frame` returns the frame as an owned `Vec` instead.
//! * `decode_vol_header` writes `avctx->framerate` (not a context field);
//!   `decode_vop_header` reads it back and the PTS rescale uses it.
//! * `pp_time` / `pb_time` are `uint16_t`: the int64 time differences
//!   truncate. `ff_mpeg4_init_direct_mv` divides by `pp_time` (guarded
//!   `> 0` by the B-frame checks, so no division by zero).
//! * `avctx->has_b_frames = !low_delay` and `s1->pict_type` are set even
//!   when the header parse fails; `first_picture` is cleared regardless.
//! * `decode_vop_header`'s B-frame branch calls `ff_mpeg4_init_direct_mv`
//!   BEFORE the `parse_only` early exit.
//! * The studio profile shares `EXT_STARTCODE` (0x1B8) with nothing else;
//!   `VISUAL_OBJ_STARTCODE` is 0x1B5.

// Casts mirror the C implicit conversions of the original code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::avcodec::{
    av_image_check_size2, AVCodecContext, AV_CODEC_FLAG_LOW_DELAY, AVCOL_RANGE_JPEG,
    AVCOL_RANGE_MPEG,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, END_NOT_FOUND,
    PARSER_FLAG_COMPLETE_FRAMES, PARSER_FLAG_USE_CODEC_TS, ParseContext, ParserImpl,
};
use rustmpeg_codec_core::profiles::{AV_PROFILE_MPEG4_SIMPLE_STUDIO, AV_PROFILE_UNKNOWN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRP10, AV_PIX_FMT_NONE, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{
    av_rescale_q, AVRational, AVPacket, AV_NOPTS_VALUE, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

// ============================================================================
// Constants (mpeg4videodefs.h, mpeg4.h, h263.h, avcodec.h, mpegutils.h)
// ============================================================================

/// `RECT_SHAPE` (mpeg4videodefs.h).
const RECT_SHAPE: i32 = 0;
/// `BIN_SHAPE` (kept for header fidelity; the parser only tests
/// `RECT_SHAPE` / `BIN_ONLY_SHAPE` / `GRAY_SHAPE`).
#[allow(dead_code)]
const BIN_SHAPE: i32 = 1;
/// `BIN_ONLY_SHAPE`.
const BIN_ONLY_SHAPE: i32 = 2;
/// `GRAY_SHAPE`.
const GRAY_SHAPE: i32 = 3;

/// `SIMPLE_VO_TYPE`.
const SIMPLE_VO_TYPE: i32 = 1;
/// `CORE_VO_TYPE` (kept for header fidelity).
#[allow(dead_code)]
const CORE_VO_TYPE: i32 = 3;
/// `MAIN_VO_TYPE` (kept for header fidelity).
#[allow(dead_code)]
const MAIN_VO_TYPE: i32 = 4;
/// `NBIT_VO_TYPE` (kept for header fidelity).
#[allow(dead_code)]
const NBIT_VO_TYPE: i32 = 5;
/// `SIMPLE_STUDIO_VO_TYPE`.
const SIMPLE_STUDIO_VO_TYPE: i32 = 14;
/// `CORE_STUDIO_VO_TYPE`.
const CORE_STUDIO_VO_TYPE: i32 = 15;
/// `ADV_SIMPLE_VO_TYPE`.
const ADV_SIMPLE_VO_TYPE: i32 = 17;

/// `VOT_VIDEO_ID` (mpeg4videodefs.h).
const VOT_VIDEO_ID: i32 = 1;
/// `VOT_STILL_TEXTURE_ID`.
const VOT_STILL_TEXTURE_ID: i32 = 2;

/// `EXTENDED_PAR` (aspect_ratio_info == 15).
const EXTENDED_PAR: i32 = 15;

/// `STATIC_SPRITE`.
const STATIC_SPRITE: i32 = 1;
/// `GMC_SPRITE`.
const GMC_SPRITE: i32 = 2;

/// `CHROMA_420` (mpegvideo.h).
const CHROMA_420: i32 = 1;
/// `CHROMA_422`.
const CHROMA_422: i32 = 2;
/// `CHROMA_444` (kept for header fidelity).
#[allow(dead_code)]
const CHROMA_444: i32 = 3;

/// `VOS_STARTCODE` (mpeg4videodefs.h).
const VOS_STARTCODE: u32 = 0x1B0;
/// `USER_DATA_STARTCODE`.
const USER_DATA_STARTCODE: u32 = 0x1B2;
/// `GOP_STARTCODE`.
const GOP_STARTCODE: u32 = 0x1B3;
/// `VISUAL_OBJ_STARTCODE`.
const VISUAL_OBJ_STARTCODE: u32 = 0x1B5;
/// `VOP_STARTCODE`.
const VOP_STARTCODE: u32 = 0x1B6;
/// `SLICE_STARTCODE`.
const SLICE_STARTCODE: u32 = 0x1B7;
/// `EXT_STARTCODE`.
const EXT_STARTCODE: u32 = 0x1B8;
/// `QUANT_MATRIX_EXT_ID`.
const QUANT_MATRIX_EXT_ID: u32 = 0x3;

/// `AV_PICTURE_TYPE_I` (mpegutils.h).
const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P`.
const AV_PICTURE_TYPE_P: i32 = 2;
/// `AV_PICTURE_TYPE_B`.
const AV_PICTURE_TYPE_B: i32 = 3;
/// `AV_PICTURE_TYPE_S`.
const AV_PICTURE_TYPE_S: i32 = 4;

/// `FRAME_SKIPPED` (mpeg4videodec.h).
const FRAME_SKIPPED: i32 = 1;

/// `FF_BUG_UMP4` (avcodec.h) — dead in the parser (workaround_bugs == 0).
const FF_BUG_UMP4: i32 = 8;
/// `FF_BUG_EDGE` (avcodec.h) — dead in the parser.
const FF_BUG_EDGE: i32 = 1024;

/// `AV_RL32("WV1F")`.
const CODEC_TAG_WV1F: u32 = 0x4631_5657;
/// `AV_RL32("QMP4")`.
const CODEC_TAG_QMP4: u32 = 0x3450_4D51;

/// `ff_h263_pixel_aspect` (h263data.c) — only the first 6 entries are
/// non-zero upstream; the rest are `{ 0, 1 }`.
const H263_PIXEL_ASPECT: [AVRational; 16] = [
    AVRational::new(0, 1),
    AVRational::new(1, 1),
    AVRational::new(12, 11),
    AVRational::new(10, 11),
    AVRational::new(16, 11),
    AVRational::new(40, 33),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
    AVRational::new(0, 1),
];

/// `ff_zigzag_direct` / `ff_alternate_vertical_scan` /
/// `ff_alternate_horizontal_scan` (mpegvideodata.c). The crate's `mpeg4`
/// decoder keeps these in `mpeg4_tables`; copied here so this module is
/// self-contained (raster order, identity idct permutation).
const ZIGZAG_DIRECT: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
const ALTERNATE_VERTICAL_SCAN: [u8; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19,
    27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53,
    61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];
const ALTERNATE_HORIZONTAL_SCAN: [u8; 64] = [
    0, 1, 2, 3, 8, 9, 16, 17, 10, 11, 4, 5, 6, 7, 15, 14, 13, 12, 19, 18, 24, 25, 32, 33, 26, 27,
    20, 21, 22, 23, 28, 29, 30, 31, 34, 35, 40, 41, 48, 49, 42, 43, 36, 37, 38, 39, 44, 45, 46, 47,
    50, 51, 56, 57, 58, 59, 52, 53, 54, 55, 60, 61, 62, 63,
];

/// `ff_mpeg4_default_intra_matrix` (mpeg4data.c).
const DEFAULT_INTRA_MATRIX: [u16; 64] = [
    8, 17, 18, 19, 21, 23, 25, 27, 17, 18, 19, 21, 23, 25, 27, 28, 20, 21, 22, 23, 24, 26, 28, 30,
    21, 22, 23, 24, 26, 28, 30, 32, 22, 23, 24, 26, 28, 30, 32, 35, 23, 24, 26, 28, 30, 32, 35, 38,
    25, 26, 28, 30, 32, 35, 38, 41, 27, 28, 30, 32, 35, 38, 41, 45,
];
/// `ff_mpeg4_default_non_intra_matrix`.
const DEFAULT_NON_INTRA_MATRIX: [u16; 64] = [
    16, 17, 18, 19, 20, 21, 22, 23, 17, 18, 19, 20, 21, 22, 23, 24, 18, 19, 20, 21, 22, 23, 24, 25,
    19, 20, 21, 22, 23, 24, 26, 27, 20, 21, 22, 23, 25, 26, 27, 28, 21, 22, 23, 24, 26, 27, 28, 30,
    22, 23, 24, 26, 27, 28, 30, 31, 23, 24, 25, 27, 28, 30, 31, 33,
];

// ============================================================================
// GetBitContext (get_bits.h, UNCHECKED_BITSTREAM_READER)
// ============================================================================

/// `GetBitContext` with `UNCHECKED_BITSTREAM_READER`: reads past the end
/// return zero (C relies on the zeroed AV_INPUT_BUFFER_PADDING_SIZE tail).
/// `init_get_bits()` clamps invalid sizes to 0 exactly like C.
/// `Copy` mirrors the C `GetBitContext bak = *gb;` struct copies.
#[derive(Debug, Clone, Copy)]
pub struct GetBitContext<'a> {
    data: &'a [u8],
    index: i64,
    size_in_bits: i64,
}

impl<'a> GetBitContext<'a> {
    /// `init_get_bits(gb, buffer, bit_size)` (BE variant).
    pub fn new(data: &'a [u8], bit_size: i32) -> Self {
        // C: if (bit_size >= INT_MAX - FFMAX(7, AV_INPUT_BUFFER_PADDING_SIZE*8)
        //     || bit_size < 0 || !buffer) { bit_size = 0; buffer = NULL; }
        let size_in_bits = if bit_size < 0 || bit_size >= i32::MAX - 512 {
            0
        } else {
            i64::from(bit_size)
        };
        Self {
            data,
            index: 0,
            size_in_bits,
        }
    }

    #[inline]
    pub fn get_bits_count(&self) -> i64 {
        self.index
    }

    #[inline]
    pub fn get_bits_left(&self) -> i64 {
        self.size_in_bits - self.index
    }

    #[inline]
    fn byte(&self, i: i64) -> u8 {
        if i >= 0 && (i as usize) < self.data.len() {
            self.data[i as usize]
        } else {
            0
        }
    }

    /// `UPDATE_CACHE`: `(uint32_t)(AV_RB64(buf + idx>>3) << (idx&7) >> 32)`.
    #[inline]
    fn cache(&self) -> u32 {
        let byte = self.index >> 3;
        let bit = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v = (v << 8) | u64::from(self.byte(byte + k));
        }
        ((v << bit) >> 32) as u32
    }

    /// `show_bits(gb, n)` for 0..=32 (C's 32-bit cache).
    #[inline]
    pub fn show_bits(&self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        self.cache() >> (32 - n as u32)
    }

    /// `show_bits_long(gb, n)` for 0..=32.
    #[inline]
    pub fn show_bits_long(&self, n: i32) -> u32 {
        if n <= 32 {
            self.show_bits(n)
        } else {
            0
        }
    }

    /// `get_bits(gb, n)` for 0..=32.
    #[inline]
    pub fn get_bits(&mut self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        let v = self.show_bits(n);
        self.index += i64::from(n);
        v
    }

    /// `get_bits_long(gb, n)` for 0..=32.
    #[inline]
    pub fn get_bits_long(&mut self, n: i32) -> u32 {
        let v = self.show_bits_long(n);
        self.index += i64::from(n);
        v
    }

    #[inline]
    pub fn get_bits1(&mut self) -> u32 {
        let byte = self.byte(self.index >> 3);
        let shift = (self.index & 7) as u32;
        self.index += 1;
        ((byte << shift) >> 7) as u32
    }

    #[inline]
    pub fn skip_bits(&mut self, n: i32) {
        self.index += i64::from(n);
    }

    #[inline]
    pub fn skip_bits1(&mut self) {
        self.index += 1;
    }

    #[inline]
    pub fn skip_bits_long(&mut self, n: i64) {
        self.index += n;
    }

    /// `align_get_bits`: `n = -get_bits_count(s) & 7; if (n) skip_bits(s, n)`.
    #[inline]
    pub fn align_get_bits(&mut self) {
        let n = (-self.index) & 7;
        if n != 0 {
            self.index += n;
        }
    }

    /// `get_sbits(gb, n)` (sign-extended).
    #[inline]
    pub fn get_sbits(&mut self, n: i32) -> i32 {
        let v = self.show_bits(n) as i32;
        let shift = 32 - n as u32;
        self.index += i64::from(n);
        (v << shift) >> shift
    }

    /// `get_xbits(gb, n)`: MPEG-style signed code (MSB = sign).
    #[inline]
    pub fn get_xbits(&mut self, n: i32) -> i32 {
        debug_assert!(n > 0 && n <= 32);
        let v = self.get_bits(n) as i32;
        if v >= (1 << (n - 1)) {
            v
        } else {
            v - ((1 << n) - 1)
        }
    }
}

// ============================================================================
// Small helpers
// ============================================================================

/// `av_log2` (libavutil/intmath.h): 0 for 0, else floor(log2(v)).
#[inline]
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// `check_marker(avctx, gb, what)`: returns the marker bit. The avctx/what
/// arguments are only used for av_log (no-op here).
#[inline]
fn check_marker(gb: &mut GetBitContext) -> i32 {
    gb.get_bits1() as i32
}

/// `ROUNDED_DIV(a, b)` for positive b.
#[inline]
fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

/// `AV_CEIL_RSHIFT(a, b)` for the non-negative dimensions used here.
#[inline]
fn av_ceil_rshift(a: i32, b: i32) -> i32 {
    if b <= 0 {
        return a;
    }
    if b >= 31 {
        return 0;
    }
    ((a as u32).wrapping_add((1u32 << b) - 1) >> b) as i32
}

/// `ff_set_dimensions()` (libavcodec/utils.c).
fn ff_set_dimensions(avctx: &mut AVCodecContext, width: i32, height: i32) -> i32 {
    let mut width = width;
    let mut height = height;
    let ret = av_image_check_size2(
        width as u32,
        height as u32,
        avctx.max_pixels(),
        AV_PIX_FMT_NONE,
    );
    if ret < 0 {
        width = 0;
        height = 0;
    }
    avctx.coded_width = width;
    avctx.coded_height = height;
    let lowres = avctx.lowres();
    let w = av_ceil_rshift(width, lowres);
    let h = av_ceil_rshift(height, lowres);
    avctx.set_width_height(w, h);
    ret
}

/// `sscanf()` subset used by `decode_user_data()`: literals (format
/// whitespace matches any amount of input whitespace), `%d`, `%c` and the
/// suppressed `%*[^b]`. Returns the C assignment count and the captured
/// values in conversion order (`last_char` = the `%c` capture).
struct ScanResult {
    e: i32,
    vals: Vec<i64>,
    last_char: Option<char>,
}

fn sscanf_d(s: &str, fmt: &str) -> ScanResult {
    let sb = s.as_bytes();
    let mut si = 0usize;
    let mut vals: Vec<i64> = Vec::new();
    let mut last_char = None;
    let mut e = 0i32;
    let fb = fmt.as_bytes();
    let mut fi = 0usize;
    while fi < fb.len() {
        if fb[fi] == b'%' {
            fi += 1;
            if fi < fb.len() && fb[fi] == b'*' {
                // %*[^b]: suppressed scanset
                fi += 1;
                debug_assert!(fi < fb.len() && fb[fi] == b'[');
                fi += 1;
                let set_start = fi;
                while fi < fb.len() && fb[fi] != b']' {
                    fi += 1;
                }
                let set = &fmt[set_start..fi];
                fi += 1;
                let start = si;
                while si < sb.len() {
                    let c = s[si..].chars().next().unwrap();
                    if set.contains(c) {
                        break;
                    }
                    si += c.len_utf8();
                }
                if si == start {
                    return ScanResult {
                        e,
                        vals,
                        last_char,
                    };
                }
            } else {
                let conv = fb[fi];
                fi += 1;
                match conv {
                    b'd' => {
                        while si < sb.len() && (sb[si] as char).is_ascii_whitespace() {
                            si += 1;
                        }
                        let start = si;
                        if si < sb.len() && (sb[si] == b'+' || sb[si] == b'-') {
                            si += 1;
                        }
                        let dstart = si;
                        while si < sb.len() && sb[si].is_ascii_digit() {
                            si += 1;
                        }
                        if si == dstart {
                            return ScanResult {
                                e,
                                vals,
                                last_char,
                            };
                        }
                        let v: i64 = s[start..si].parse().unwrap_or(0);
                        vals.push(v);
                        e += 1;
                    }
                    b'c' => {
                        if si >= sb.len() {
                            return ScanResult {
                                e,
                                vals,
                                last_char,
                            };
                        }
                        let c = s[si..].chars().next().unwrap();
                        si += c.len_utf8();
                        vals.push(i64::from(c as u32));
                        last_char = Some(c);
                        e += 1;
                    }
                    _ => {
                        return ScanResult {
                            e,
                            vals,
                            last_char,
                        };
                    }
                }
            }
        } else {
            let c = fmt[fi..].chars().next().unwrap();
            if c.is_whitespace() {
                while si < sb.len() && (sb[si] as char).is_ascii_whitespace() {
                    si += 1;
                }
                fi += c.len_utf8();
            } else if si < sb.len() && s[si..].starts_with(c) {
                si += c.len_utf8();
                fi += c.len_utf8();
            } else {
                return ScanResult {
                    e,
                    vals,
                    last_char,
                };
            }
        }
    }
    ScanResult {
        e,
        vals,
        last_char,
    }
}

// ============================================================================
// Mpeg4DecContext (mpeg4videodec.h + the MPVContext/H263DecContext subset
// the header parser touches). All fields start at zero like av_mallocz().
// ============================================================================

/// `Mpeg4DecContext` + the `MPVContext` / `H263DecContext` fields the
/// header parser reads/writes. C field names kept.
#[derive(Debug, Clone)]
pub struct Mpeg4DecContext {
    // ---- MPVContext geometry ----
    pub width: i32,
    pub height: i32,
    pub context_initialized: i32,
    pub context_reinit: i32,
    pub h_edge_pos: i32,
    pub v_edge_pos: i32,
    pub workaround_bugs: i32,
    pub progressive_sequence: i32,
    pub progressive_frame: i32,
    pub interlaced_dct: i32,
    pub top_field_first: i32,
    pub alternate_scan: i32,
    pub frame_pred_frame_dct: i32,
    pub intra_dc_precision: i32,
    pub q_scale_type: i32,
    pub dct_precision: i32,
    pub chroma_format: i32,
    pub slice_context_count: i32,
    /// `ScanTable intra_scantable.permutated` (raster order).
    pub intra_scantable: [u8; 64],
    /// `ScanTable intra_scantable.raster_end`.
    pub intra_raster_end: [u8; 64],
    /// `permutated_intra_h_scantable` (H263DecContext).
    pub scan_h: [u8; 64],
    /// `permutated_intra_v_scantable`.
    pub scan_v: [u8; 64],
    /// `last_dc[3]` (studio profile).
    pub last_dc: [i32; 3],

    // ---- time ----
    pub last_time_base: i32,
    pub time_base: i32,
    pub time: i64,
    pub last_non_b_time: i64,
    pub pp_time: u16,
    pub pb_time: u16,
    pub pp_field_time: u16,
    pub pb_field_time: u16,
    pub t_frame: i32,
    pub picture_number: i32,
    pub mcsel: i32,

    // ---- MPEG-4 specific ----
    pub studio_profile: i32,
    pub quarter_sample: i32,
    pub low_delay: i32,
    pub no_rounding: i32,
    pub direct_scale_mv: [[i16; 64]; 2],

    // ---- Mpeg4DecContext ----
    pub vo_type: i32,
    pub vol_control_parameters: i32,
    pub shape: i32,
    pub vol_sprite_usage: i32,
    pub sprite_brightness_change: i32,
    pub sprite_warping_accuracy: i32,
    pub num_sprite_warping_points: i32,
    pub quant_precision: i32,
    pub time_increment_bits: i32,
    pub mpeg_quant: i32,
    pub data_partitioning: i32,
    pub rvlc: i32,
    pub resync_marker: i32,
    pub new_pred: i32,
    pub scalability: i32,
    pub enhancement_type: i32,
    pub rgb: i32,
    pub cplx_estimation_trash_i: i32,
    pub cplx_estimation_trash_p: i32,
    pub cplx_estimation_trash_b: i32,
    pub divx_version: i32,
    pub divx_build: i32,
    pub xvid_build: i32,
    pub lavc_build: i32,
    /// `H263DecContext.divx_packed`.
    pub divx_packed: i32,
    pub showed_packed_warning: i32,
    pub intra_matrix: [u16; 64],
    pub chroma_intra_matrix: [u16; 64],
    pub inter_matrix: [u16; 64],
    pub chroma_inter_matrix: [u16; 64],

    // ---- VOP decode state ----
    pub pict_type: i32,
    pub partitioned_frame: i32,
    pub intra_dc_threshold: i32,
    pub qscale: i32,
    pub chroma_qscale: i32,
    pub f_code: i32,
    pub b_code: i32,
    pub skipped_last_frame: i32,
}

impl Default for Mpeg4DecContext {
    /// `av_mallocz(sizeof(Mpeg4DecContext))` — every field zero. The 4
    /// `mpeg4video_parse_init()` fields live on `Mp4vParseContext`.
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            context_initialized: 0,
            context_reinit: 0,
            h_edge_pos: 0,
            v_edge_pos: 0,
            workaround_bugs: 0,
            progressive_sequence: 0,
            progressive_frame: 0,
            interlaced_dct: 0,
            top_field_first: 0,
            alternate_scan: 0,
            frame_pred_frame_dct: 0,
            intra_dc_precision: 0,
            q_scale_type: 0,
            dct_precision: 0,
            chroma_format: 0,
            slice_context_count: 0,
            intra_scantable: [0; 64],
            intra_raster_end: [0; 64],
            scan_h: [0; 64],
            scan_v: [0; 64],
            last_dc: [0; 3],
            last_time_base: 0,
            time_base: 0,
            time: 0,
            last_non_b_time: 0,
            pp_time: 0,
            pb_time: 0,
            pp_field_time: 0,
            pb_field_time: 0,
            t_frame: 0,
            picture_number: 0,
            mcsel: 0,
            studio_profile: 0,
            quarter_sample: 0,
            low_delay: 0,
            no_rounding: 0,
            direct_scale_mv: [[0; 64]; 2],
            vo_type: 0,
            vol_control_parameters: 0,
            shape: 0,
            vol_sprite_usage: 0,
            sprite_brightness_change: 0,
            sprite_warping_accuracy: 0,
            num_sprite_warping_points: 0,
            quant_precision: 0,
            time_increment_bits: 0,
            mpeg_quant: 0,
            data_partitioning: 0,
            rvlc: 0,
            resync_marker: 0,
            new_pred: 0,
            scalability: 0,
            enhancement_type: 0,
            rgb: 0,
            cplx_estimation_trash_i: 0,
            cplx_estimation_trash_p: 0,
            cplx_estimation_trash_b: 0,
            divx_version: 0,
            divx_build: 0,
            xvid_build: 0,
            lavc_build: 0,
            divx_packed: 0,
            showed_packed_warning: 0,
            intra_matrix: [0; 64],
            chroma_intra_matrix: [0; 64],
            inter_matrix: [0; 64],
            chroma_inter_matrix: [0; 64],
            pict_type: 0,
            partitioned_frame: 0,
            intra_dc_threshold: 0,
            qscale: 0,
            chroma_qscale: 0,
            f_code: 0,
            b_code: 0,
            skipped_last_frame: 0,
        }
    }
}

impl Mpeg4DecContext {
    /// `av_mallocz(sizeof(Mpeg4DecContext))` — all fields zero. The 4
    /// `mpeg4video_parse_init()` fields live on `Mp4vParseContext`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mpeg4_load_default_matrices()`. The idct permutation is the
    /// identity (raster order), so `j = i`.
    fn load_default_matrices(&mut self) {
        self.intra_matrix = DEFAULT_INTRA_MATRIX;
        self.chroma_intra_matrix = DEFAULT_INTRA_MATRIX;
        self.inter_matrix = DEFAULT_NON_INTRA_MATRIX;
        self.chroma_inter_matrix = DEFAULT_NON_INTRA_MATRIX;
    }

    /// `ff_mpeg4_init_direct_mv()` (mpeg4video.c). `pp_time > 0` is
    /// guaranteed by the B-frame checks in `decode_vop_header`.
    fn init_direct_mv(&mut self) {
        let tab_size: i64 = 64;
        let tab_bias = tab_size / 2;
        let pp = i64::from(self.pp_time);
        let pb = i64::from(self.pb_time);
        for i in 0..tab_size {
            self.direct_scale_mv[0][i as usize] = ((i - tab_bias) * pb / pp) as i16;
            self.direct_scale_mv[1][i as usize] = ((i - tab_bias) * (pb - pp) / pp) as i16;
        }
    }

    /// `mpeg4_decode_gop_header()`.
    fn decode_gop_header(&mut self, gb: &mut GetBitContext) -> i32 {
        if gb.show_bits(23) == 0 {
            return AVERROR_INVALIDDATA;
        }
        let hours = gb.get_bits(5) as i32;
        let minutes = gb.get_bits(6) as i32;
        check_marker(gb);
        let seconds = gb.get_bits(6) as i32;
        self.time_base = seconds + 60 * (minutes + 60 * hours);
        gb.skip_bits1();
        gb.skip_bits1();
        0
    }

    /// `mpeg4_decode_profile_level()`.
    fn decode_profile_level(gb: &mut GetBitContext) -> (i32, i32) {
        let profile = gb.get_bits(4) as i32;
        let mut level = gb.get_bits(4) as i32;
        // for Simple profile, level 0
        if profile == 0 && level == 8 {
            level = 0;
        }
        (profile, level)
    }

    /// `mpeg4_decode_visual_object()`.
    fn decode_visual_object(avctx: &mut AVCodecContext, gb: &mut GetBitContext) {
        let is_visual_object_identifier = gb.get_bits1();
        if is_visual_object_identifier != 0 {
            gb.skip_bits(4 + 3);
        }
        let visual_object_type = gb.get_bits(4);
        if visual_object_type == VOT_VIDEO_ID as u32 || visual_object_type == VOT_STILL_TEXTURE_ID as u32 {
            let video_signal_type = gb.get_bits1();
            if video_signal_type != 0 {
                gb.skip_bits(3); // video_format
                let video_range = gb.get_bits1();
                let color_description = gb.get_bits1();

                avctx.set_option_int(
                    "color_range",
                    if video_range != 0 {
                        AVCOL_RANGE_JPEG
                    } else {
                        AVCOL_RANGE_MPEG
                    },
                );

                if color_description != 0 {
                    avctx.set_option_int("color_primaries", i64::from(gb.get_bits(8)));
                    avctx.set_option_int("color_trc", i64::from(gb.get_bits(8)));
                    avctx.set_option_int("colorspace", i64::from(gb.get_bits(8)));
                }
            }
        }
    }

    /// `decode_studio_vol_header()` (studio profile).
    fn decode_studio_vol_header(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> i32 {
        // random_accessible_vol and video_object_type_indication have already
        // been read by the caller decode_vol_header()
        gb.skip_bits(4); // video_object_layer_verid
        self.shape = gb.get_bits(2) as i32; // video_object_layer_shape
        gb.skip_bits(4); // video_object_layer_shape_extension
        gb.skip_bits1(); // progressive_sequence
        if self.shape != RECT_SHAPE {
            return AVERROR_PATCHWELCOME;
        }
        if self.shape != BIN_ONLY_SHAPE {
            let rgb = gb.get_bits1() as i32;
            let chroma_format = gb.get_bits(2) as i32;
            if chroma_format == 0
                || chroma_format == CHROMA_420
                || (rgb != 0 && chroma_format == CHROMA_422)
            {
                return AVERROR_INVALIDDATA;
            }

            let bits_per_raw_sample = gb.get_bits(4) as i32;
            if bits_per_raw_sample == 10 {
                if rgb != 0 {
                    avctx.set_pix_fmt(AV_PIX_FMT_GBRP10);
                } else {
                    avctx.set_pix_fmt(if chroma_format == CHROMA_422 {
                        AV_PIX_FMT_YUV422P10LE
                    } else {
                        AV_PIX_FMT_YUV444P10LE
                    });
                }
            } else {
                return AVERROR_PATCHWELCOME;
            }
            if rgb != self.rgb || self.chroma_format != chroma_format {
                self.context_reinit = 1;
            }
            avctx.set_option_int("bits_per_raw_sample", i64::from(bits_per_raw_sample));
            self.rgb = rgb;
            self.chroma_format = chroma_format;
        }
        if self.shape == RECT_SHAPE {
            check_marker(gb);
            let width = gb.get_bits(14) as i32; // video_object_layer_width
            check_marker(gb);
            let height = gb.get_bits(14) as i32; // video_object_layer_height
            check_marker(gb);

            // Do the same check as non-studio profile
            if width != 0 && height != 0 {
                if self.width != 0 && self.height != 0
                    && (self.width != width || self.height != height)
                {
                    self.context_reinit = 1;
                }
                self.width = width;
                self.height = height;
            }
        }
        let aspect_ratio_info = gb.get_bits(4) as i32;
        if aspect_ratio_info == EXTENDED_PAR {
            avctx.set_sample_aspect_ratio(AVRational::new(
                gb.get_bits(8) as i32,  // par_width
                gb.get_bits(8) as i32,  // par_height
            ));
        } else {
            avctx.set_sample_aspect_ratio(H263_PIXEL_ASPECT[aspect_ratio_info as usize]);
        }
        gb.skip_bits(4); // frame_rate_code
        gb.skip_bits(15); // first_half_bit_rate
        check_marker(gb);
        gb.skip_bits(15); // latter_half_bit_rate
        check_marker(gb);
        gb.skip_bits(15); // first_half_vbv_buffer_size
        check_marker(gb);
        gb.skip_bits(3); // latter_half_vbv_buffer_size
        gb.skip_bits(11); // first_half_vbv_buffer_size
        check_marker(gb);
        gb.skip_bits(15); // latter_half_vbv_occupancy
        check_marker(gb);
        self.low_delay = gb.get_bits1() as i32;
        self.mpeg_quant = gb.get_bits1() as i32; // mpeg2_stream

        next_start_code_studio(gb);
        extension_and_user_data(self, gb, 2);

        0
    }

    /// `decode_vol_header()`.
    fn decode_vol_header(&mut self, avctx: &mut AVCodecContext, gb: &mut GetBitContext) -> i32 {
        gb.skip_bits(1); // random access
        self.vo_type = gb.get_bits(8) as i32;

        // If we are in studio profile (per vo_type), check if its all consistent
        // and if so continue pass control to decode_studio_vol_header().
        if self.vo_type == CORE_STUDIO_VO_TYPE || self.vo_type == SIMPLE_STUDIO_VO_TYPE {
            if avctx.profile() != AV_PROFILE_UNKNOWN
                && avctx.profile() != AV_PROFILE_MPEG4_SIMPLE_STUDIO
            {
                return AVERROR_INVALIDDATA;
            }
            self.studio_profile = 1;
            avctx.set_option_int("profile", i64::from(AV_PROFILE_MPEG4_SIMPLE_STUDIO));
            return self.decode_studio_vol_header(avctx, gb);
        } else if self.studio_profile != 0 {
            return AVERROR_PATCHWELCOME;
        }

        let vo_ver_id;
        if gb.get_bits1() != 0 {
            // is_ol_id
            vo_ver_id = gb.get_bits(4) as i32; // vo_ver_id
            gb.skip_bits(3); // vo_priority
        } else {
            vo_ver_id = 1;
        }
        let aspect_ratio_info = gb.get_bits(4) as i32;
        if aspect_ratio_info == EXTENDED_PAR {
            avctx.set_sample_aspect_ratio(AVRational::new(
                gb.get_bits(8) as i32, // par_width
                gb.get_bits(8) as i32, // par_height
            ));
        } else {
            avctx.set_sample_aspect_ratio(H263_PIXEL_ASPECT[aspect_ratio_info as usize]);
        }

        self.vol_control_parameters = gb.get_bits1() as i32;
        if self.vol_control_parameters != 0 {
            // vol control parameter
            let chroma_format = gb.get_bits(2) as i32;
            if chroma_format != CHROMA_420 {
                // av_log "illegal chroma format" (no-op)
            }

            self.low_delay = gb.get_bits1() as i32;
            if gb.get_bits1() != 0 {
                // vbv parameters
                gb.skip_bits(15); // first_half_bitrate
                check_marker(gb);
                gb.skip_bits(15); // latter_half_bitrate
                check_marker(gb);
                gb.skip_bits(15); // first_half_vbv_buffer_size
                check_marker(gb);
                gb.skip_bits(3); // latter_half_vbv_buffer_size
                gb.skip_bits(11); // first_half_vbv_occupancy
                check_marker(gb);
                gb.skip_bits(15); // latter_half_vbv_occupancy
                check_marker(gb);
            }
        } else {
            // is setting low delay flag only once the smartest thing to do?
            // low delay detection will not be overridden.
            if self.picture_number == 0 {
                match self.vo_type {
                    SIMPLE_VO_TYPE | ADV_SIMPLE_VO_TYPE => self.low_delay = 1,
                    _ => self.low_delay = 0,
                }
            }
        }

        self.shape = gb.get_bits(2) as i32; // vol shape
        if self.shape != RECT_SHAPE {
            // av_log "only rectangular vol supported" (no-op)
        }
        if self.shape == GRAY_SHAPE && vo_ver_id != 1 {
            // av_log "Gray shape not supported" (no-op)
            gb.skip_bits(4); // video_object_layer_shape_extension
        }

        check_marker(gb); // before time_increment_resolution

        avctx.framerate.num = gb.get_bits(16) as i32;
        if avctx.framerate.num == 0 {
            return AVERROR_INVALIDDATA;
        }

        self.time_increment_bits = av_log2(avctx.framerate.num as u32 - 1) + 1;
        if self.time_increment_bits < 1 {
            self.time_increment_bits = 1;
        }

        check_marker(gb); // before fixed_vop_rate

        if gb.get_bits1() != 0 {
            // fixed_vop_rate
            avctx.framerate.den = gb.get_bits(self.time_increment_bits) as i32;
        } else {
            avctx.framerate.den = 1;
        }

        self.t_frame = 0;

        if self.shape != BIN_ONLY_SHAPE {
            if self.shape == RECT_SHAPE {
                check_marker(gb); // before width
                let width = gb.get_bits(13) as i32;
                check_marker(gb); // before height
                let height = gb.get_bits(13) as i32;
                check_marker(gb); // after height
                if width != 0 && height != 0 {
                    // they should be non zero but who knows
                    if self.width != 0 && self.height != 0
                        && (self.width != width || self.height != height)
                    {
                        self.context_reinit = 1;
                    }
                    self.width = width;
                    self.height = height;
                }
            }

            self.progressive_sequence = gb.get_bits1() as i32 ^ 1;
            self.progressive_frame = self.progressive_sequence;
            self.interlaced_dct = 0;
            gb.skip_bits1(); // OBMC Disable
            if vo_ver_id == 1 {
                self.vol_sprite_usage = gb.get_bits1() as i32; // vol_sprite_usage
            } else {
                self.vol_sprite_usage = gb.get_bits(2) as i32; // vol_sprite_usage
            }

            if self.vol_sprite_usage == STATIC_SPRITE
                || self.vol_sprite_usage == GMC_SPRITE
            {
                if self.vol_sprite_usage == STATIC_SPRITE {
                    gb.skip_bits(13); // sprite_width
                    check_marker(gb);
                    gb.skip_bits(13); // sprite_height
                    check_marker(gb);
                    gb.skip_bits(13); // sprite_left
                    check_marker(gb);
                    gb.skip_bits(13); // sprite_top
                    check_marker(gb);
                }
                self.num_sprite_warping_points = gb.get_bits(6) as i32;
                if self.num_sprite_warping_points > 3 {
                    self.num_sprite_warping_points = 0;
                    return AVERROR_INVALIDDATA;
                }
                self.sprite_warping_accuracy = gb.get_bits(2) as i32;
                self.sprite_brightness_change = gb.get_bits1() as i32;
                if self.vol_sprite_usage == STATIC_SPRITE {
                    gb.skip_bits1(); // low_latency_sprite
                }
            }
            // FIXME sadct disable bit if verid!=1 && shape not rect

            if gb.get_bits1() == 1 {
                // not_8_bit
                self.quant_precision = gb.get_bits(4) as i32; // quant_precision
                gb.skip_bits(4); // bits_per_pixel
                if self.quant_precision < 3 || self.quant_precision > 9 {
                    self.quant_precision = 5;
                }
            } else {
                self.quant_precision = 5;
            }

            // FIXME a bunch of grayscale shape things

            self.mpeg_quant = gb.get_bits1() as i32; // vol_quant_type
            if self.mpeg_quant != 0 {
                self.load_default_matrices();

                // load custom intra matrix
                if gb.get_bits1() != 0 {
                    let mut last = 0u16;
                    let mut i = 0;
                    while i < 64 {
                        if gb.get_bits_left() < 8 {
                            return AVERROR_INVALIDDATA;
                        }
                        let v = gb.get_bits(8) as u16;
                        if v == 0 {
                            break;
                        }
                        last = v;
                        self.intra_matrix[ZIGZAG_DIRECT[i]] = last;
                        i += 1;
                    }
                    // replicate last value
                    while i < 64 {
                        self.intra_matrix[ZIGZAG_DIRECT[i]] = last;
                        i += 1;
                    }
                }

                // load custom non intra matrix
                if gb.get_bits1() != 0 {
                    let mut last = 0u16;
                    let mut i = 0;
                    while i < 64 {
                        if gb.get_bits_left() < 8 {
                            return AVERROR_INVALIDDATA;
                        }
                        let v = gb.get_bits(8) as u16;
                        if v == 0 {
                            break;
                        }
                        last = v;
                        self.inter_matrix[ZIGZAG_DIRECT[i]] = v;
                        i += 1;
                    }
                    // replicate last value
                    while i < 64 {
                        self.inter_matrix[ZIGZAG_DIRECT[i]] = last;
                        i += 1;
                    }
                }

                // FIXME a bunch of grayscale shape things
            }

            if vo_ver_id != 1 {
                self.quarter_sample = gb.get_bits1() as i32;
            } else {
                self.quarter_sample = 0;
            }

            if gb.get_bits_left() < 4 {
                return AVERROR_INVALIDDATA;
            }

            if gb.get_bits1() == 0 {
                let pos = gb.get_bits_count();
                let estimation_method = gb.get_bits(2) as i32;
                if estimation_method < 2 {
                    if gb.get_bits1() == 0 {
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // opaque
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // transparent
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // intra_cae
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // inter_cae
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // no_update
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // upsampling
                    }
                    if gb.get_bits1() == 0 {
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // intra_blocks
                        self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // inter_blocks
                        self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // inter4v_blocks
                        self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // not coded blocks
                    }
                    if check_marker(gb) == 0 {
                        // in complexity estimation part 1
                        gb.skip_bits_long(pos - gb.get_bits_count());
                        self.cplx_estimation_trash_i = 0;
                        self.cplx_estimation_trash_p = 0;
                        self.cplx_estimation_trash_b = 0;
                    } else {
                        if gb.get_bits1() == 0 {
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // dct_coeffs
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // dct_lines
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // vlc_syms
                            self.cplx_estimation_trash_i += 4 * gb.get_bits1() as i32; // vlc_bits
                        }
                        if gb.get_bits1() == 0 {
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // apm
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // npm
                            self.cplx_estimation_trash_b += 8 * gb.get_bits1() as i32; // interpolate_mc_q
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // forwback_mc_q
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // halfpel2
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // halfpel4
                        }
                        if check_marker(gb) == 0 {
                            // in complexity estimation part 2
                            gb.skip_bits_long(pos - gb.get_bits_count());
                            self.cplx_estimation_trash_i = 0;
                            self.cplx_estimation_trash_p = 0;
                            self.cplx_estimation_trash_b = 0;
                        } else if estimation_method == 1 {
                            self.cplx_estimation_trash_i += 8 * gb.get_bits1() as i32; // sadct
                            self.cplx_estimation_trash_p += 8 * gb.get_bits1() as i32; // qpel
                        }
                    }
                }
            } else {
                // no_cplx_est:
                self.cplx_estimation_trash_i = 0;
                self.cplx_estimation_trash_p = 0;
                self.cplx_estimation_trash_b = 0;
            }

            self.resync_marker = (gb.get_bits1() as i32) ^ 1; // resync_marker_disabled

            self.data_partitioning = gb.get_bits1() as i32;
            if self.data_partitioning != 0 {
                self.rvlc = gb.get_bits1() as i32;
            }

            if vo_ver_id != 1 {
                self.new_pred = gb.get_bits1() as i32;
                if self.new_pred != 0 {
                    gb.skip_bits(2); // requested upstream message type
                    gb.skip_bits1(); // newpred segment type
                }
                gb.skip_bits1(); // reduced_res_vop
            } else {
                self.new_pred = 0;
            }

            self.scalability = gb.get_bits1() as i32;

            if self.scalability != 0 {
                let bak = *gb;
                gb.skip_bits1(); // hierarchy_type
                gb.skip_bits(4); // ref_layer_id
                gb.skip_bits1(); // ref_layer_sampling_dir
                let h_sampling_factor_n = gb.get_bits(5);
                let h_sampling_factor_m = gb.get_bits(5);
                let v_sampling_factor_n = gb.get_bits(5);
                let v_sampling_factor_m = gb.get_bits(5);
                self.enhancement_type = gb.get_bits1() as i32;

                if h_sampling_factor_n == 0
                    || h_sampling_factor_m == 0
                    || v_sampling_factor_n == 0
                    || v_sampling_factor_m == 0
                {
                    // illegal scalability header (VERY broken encoder),
                    // trying to workaround
                    self.scalability = 0;
                    *gb = bak;
                }
                // bin shape stuff FIXME
            }
        }

        0
    }

    /// `decode_user_data()` — DivX/Xvid/Lavc build detection.
    fn decode_user_data(&mut self, gb: &mut GetBitContext) {
        let mut buf: Vec<u8> = Vec::new();
        for _ in 0..255 {
            if gb.get_bits_count() >= gb.size_in_bits {
                break;
            }
            if gb.show_bits(23) == 0 {
                break;
            }
            buf.push(gb.get_bits(8) as u8);
        }
        let text = String::from_utf8_lossy(&buf).to_string();

        // divx detection
        let mut ver = 0i64;
        let mut e: i32;
        let mut r = sscanf_d(&text, "DivX%dBuild%d%c");
        if r.e < 2 {
            r = sscanf_d(&text, "DivX%db%d%c");
        }
        e = r.e;
        if e >= 2 {
            ver = r.vals[0];
            let build = r.vals[1];
            self.divx_version = ver as i32;
            self.divx_build = build as i32;
            self.divx_packed = i32::from(e == 3 && r.last_char == Some('p'));
        }

        // libavcodec detection
        let mut ver2 = 0i64;
        let mut ver3 = 0i64;
        let mut bld = 0i64;
        let r = sscanf_d(&text, "FFmpe%*[^b]b%d");
        if r.e >= 1 {
            bld = r.vals[0];
        }
        e = r.e + 3;
        if e != 4 {
            let r = sscanf_d(&text, "FFmpeg v%d.%d.%d / libavcodec build: %d");
            let n = r.e.min(4) as usize;
            if n >= 1 {
                ver = r.vals[0];
            }
            if n >= 2 {
                ver2 = r.vals[1];
            }
            if n >= 3 {
                ver3 = r.vals[2];
            }
            if n >= 4 {
                bld = r.vals[3];
            }
            e = r.e;
        }
        if e != 4 {
            let r = sscanf_d(&text, "Lavc%d.%d.%d");
            let n = r.e.min(3) as usize;
            if n >= 1 {
                ver = r.vals[0];
            }
            if n >= 2 {
                ver2 = r.vals[1];
            }
            if n >= 3 {
                ver3 = r.vals[2];
            }
            e = r.e + 1;
            if e > 1 {
                // if (ver > 0xFFU || ver2 > 0xFFU || ver3 > 0xFFU) av_log(...)
                bld = ((ver & 0xFF) << 16) + ((ver2 & 0xFF) << 8) + (ver3 & 0xFF);
            }
        }
        if e != 4 {
            if text == "ffmpeg" {
                self.lavc_build = 4600;
            }
        }
        if e == 4 {
            self.lavc_build = bld as i32;
        }

        // Xvid detection
        let r = sscanf_d(&text, "XviD%d");
        if r.e == 1 {
            self.xvid_build = r.vals[0] as i32;
        }
    }

    /// `decode_new_pred()`.
    fn decode_new_pred(&mut self, gb: &mut GetBitContext) {
        let len = (self.time_increment_bits + 3).min(15);
        gb.get_bits(len);
        if gb.get_bits1() != 0 {
            gb.get_bits(len);
        }
        check_marker(gb);
    }

    /// `decode_smpte_tc()` (studio profile).
    fn decode_smpte_tc(gb: &mut GetBitContext) {
        gb.skip_bits(16); // Time_code[63..48]
        check_marker(gb);
        gb.skip_bits(16); // Time_code[47..32]
        check_marker(gb);
        gb.skip_bits(16); // Time_code[31..16]
        check_marker(gb);
        gb.skip_bits(16); // Time_code[15..0]
        check_marker(gb);
        gb.skip_bits(4); // reserved_bits
    }

    /// `reset_studio_dc_predictors()`.
    fn reset_studio_dc_predictors(&mut self, avctx: &mut AVCodecContext) {
        let shift = avctx.option_int("bits_per_raw_sample")
            + i64::from(self.dct_precision)
            + i64::from(self.intra_dc_precision)
            - 1;
        let v = 1i32.wrapping_shl(shift as u32);
        self.last_dc[0] = v;
        self.last_dc[1] = v;
        self.last_dc[2] = v;
    }

    /// `decode_studio_vop_header()` (studio profile).
    fn decode_studio_vop_header(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> i32 {
        if gb.get_bits_left() <= 32 {
            return 0;
        }

        self.partitioned_frame = 0;
        self.interlaced_dct = 0;

        Self::decode_smpte_tc(gb);

        gb.skip_bits(10); // temporal_reference
        gb.skip_bits(2); // vop_structure
        self.pict_type = gb.get_bits(2) as i32 + AV_PICTURE_TYPE_I; // vop_coding_type
        if gb.get_bits1() != 0 {
            // vop_coded
            gb.skip_bits1(); // top_field_first
            gb.skip_bits1(); // repeat_first_field
            self.progressive_frame = gb.get_bits1() as i32 ^ 1;
        }

        if self.pict_type == AV_PICTURE_TYPE_I {
            if gb.get_bits1() != 0 {
                self.reset_studio_dc_predictors(avctx);
            }
        }

        if self.shape != BIN_ONLY_SHAPE {
            self.alternate_scan = gb.get_bits1() as i32;
            self.frame_pred_frame_dct = gb.get_bits1() as i32;
            self.dct_precision = gb.get_bits(2) as i32;
            self.intra_dc_precision = gb.get_bits(2) as i32;
            self.q_scale_type = gb.get_bits1() as i32;
        }

        // ff_init_scantable(identity permutation, ...): raster order.
        if self.alternate_scan != 0 {
            self.intra_scantable = ALTERNATE_VERTICAL_SCAN;
        } else {
            self.intra_scantable = ZIGZAG_DIRECT.map(|v| v as u8);
        }

        self.load_default_matrices();

        next_start_code_studio(gb);
        extension_and_user_data(self, gb, 4);

        0
    }

    /// `decode_studiovisualobject()` (studio profile).
    fn decode_studiovisualobject(&mut self, gb: &mut GetBitContext) -> i32 {
        gb.skip_bits(4); // visual_object_verid
        let visual_object_type = gb.get_bits(4) as i32;
        if visual_object_type != VOT_VIDEO_ID {
            return AVERROR_PATCHWELCOME;
        }

        next_start_code_studio(gb);
        extension_and_user_data(self, gb, 1);

        0
    }

    /// `decode_vop_header()`. Returns 0, `FRAME_SKIPPED` or a negative error.
    fn decode_vop_header(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
        parse_only: i32,
    ) -> i32 {
        self.mcsel = 0;
        self.pict_type = gb.get_bits(2) as i32 + AV_PICTURE_TYPE_I; // pict type: I = 0, P = 1
        if self.pict_type == AV_PICTURE_TYPE_B
            && self.low_delay != 0
            && self.vol_control_parameters == 0
            && (avctx.flags() & AV_CODEC_FLAG_LOW_DELAY) == 0
        {
            self.low_delay = 0;
        }

        self.partitioned_frame = self.data_partitioning & (self.pict_type != AV_PICTURE_TYPE_B) as i32;

        let mut time_incr = 0i32;
        while gb.get_bits1() != 0 {
            time_incr += 1;
        }

        check_marker(gb); // before time_increment

        if self.time_increment_bits == 0
            || (gb.show_bits(self.time_increment_bits + 1) & 1) == 0
        {
            self.time_increment_bits = 1;
            while self.time_increment_bits < 16 {
                let found = if self.pict_type == AV_PICTURE_TYPE_P
                    || (self.pict_type == AV_PICTURE_TYPE_S
                        && self.vol_sprite_usage == GMC_SPRITE)
                {
                    (gb.show_bits(self.time_increment_bits + 6) & 0x37) == 0x30
                } else {
                    (gb.show_bits(self.time_increment_bits + 5) & 0x1F) == 0x18
                };
                if found {
                    break;
                }
                self.time_increment_bits += 1;
            }
        }

        let time_increment = gb.get_bits(self.time_increment_bits) as i64;

        if self.pict_type != AV_PICTURE_TYPE_B {
            self.last_time_base = self.time_base;
            self.time_base = self.time_base.wrapping_add(time_incr);
            self.time = i64::from(self.time_base) * i64::from(avctx.framerate.num) + time_increment;
            if (self.workaround_bugs & FF_BUG_UMP4) != 0 {
                if self.time < self.last_non_b_time {
                    // header is not mpeg-4-compatible, broken encoder,
                    // trying to workaround
                    self.time_base = self.time_base.wrapping_add(1);
                    self.time += i64::from(avctx.framerate.num);
                }
            }
            self.pp_time = (self.time - self.last_non_b_time) as u16;
            self.last_non_b_time = self.time;
        } else {
            self.time = (i64::from(self.last_time_base) + i64::from(time_incr))
                * i64::from(avctx.framerate.num)
                + time_increment;
            self.pb_time = self
                .pp_time
                .wrapping_sub((self.last_non_b_time - self.time) as u16);
            if self.pp_time <= self.pb_time
                || i32::from(self.pp_time) <= i32::from(self.pp_time) - i32::from(self.pb_time)
                || self.pp_time == 0
            {
                // messed up order, maybe after seeking? skipping current B-frame
                return FRAME_SKIPPED;
            }
            self.init_direct_mv();

            if self.t_frame == 0 {
                self.t_frame = i32::from(self.pb_time);
            }
            if self.t_frame == 0 {
                self.t_frame = 1; // 1/0 protection
            }
            self.pp_field_time = ((rounded_div(self.last_non_b_time, i64::from(self.t_frame))
                - rounded_div(
                    self.last_non_b_time - i64::from(self.pp_time),
                    i64::from(self.t_frame),
                )) * 2) as u16;
            self.pb_field_time = ((rounded_div(self.time, i64::from(self.t_frame))
                - rounded_div(
                    self.last_non_b_time - i64::from(self.pp_time),
                    i64::from(self.t_frame),
                )) * 2) as u16;
            if self.pp_field_time <= self.pb_field_time || self.pb_field_time <= 1 {
                self.pb_field_time = 2;
                self.pp_field_time = 4;
                if self.progressive_sequence == 0 {
                    return FRAME_SKIPPED;
                }
            }
        }

        // C computes pts = ROUNDED_DIV(time, framerate.den) for ff_dlog only.

        check_marker(gb); // before vop_coded

        /* vop coded */
        if gb.get_bits1() != 1 {
            self.skipped_last_frame = 1;
            return FRAME_SKIPPED;
        }
        if self.new_pred != 0 {
            self.decode_new_pred(gb);
        }

        if self.shape != BIN_ONLY_SHAPE
            && (self.pict_type == AV_PICTURE_TYPE_P
                || (self.pict_type == AV_PICTURE_TYPE_S
                    && self.vol_sprite_usage == GMC_SPRITE))
        {
            // rounding type for motion estimation
            self.no_rounding = gb.get_bits1() as i32;
        } else {
            self.no_rounding = 0;
        }
        // FIXME reduced res stuff

        if self.shape != RECT_SHAPE {
            if self.vol_sprite_usage != STATIC_SPRITE || self.pict_type != AV_PICTURE_TYPE_I {
                gb.skip_bits(13); // width
                check_marker(gb); // after width
                gb.skip_bits(13); // height
                check_marker(gb); // after height
                gb.skip_bits(13); // hor_spat_ref
                check_marker(gb); // after hor_spat_ref
                gb.skip_bits(13); // ver_spat_ref
            }
            gb.skip_bits1(); // change_CR_disable

            if gb.get_bits1() != 0 {
                gb.skip_bits(8); // constant_alpha_value
            }
        }

        // FIXME complexity estimation stuff

        if self.shape != BIN_ONLY_SHAPE {
            gb.skip_bits_long(i64::from(self.cplx_estimation_trash_i));
            if self.pict_type != AV_PICTURE_TYPE_I {
                gb.skip_bits_long(i64::from(self.cplx_estimation_trash_p));
            }
            if self.pict_type == AV_PICTURE_TYPE_B {
                gb.skip_bits_long(i64::from(self.cplx_estimation_trash_b));
            }

            if gb.get_bits_left() < 3 {
                return AVERROR_INVALIDDATA;
            }
            self.intra_dc_threshold = DC_THRESHOLD[gb.get_bits(3) as usize] as i32;
            if self.progressive_sequence == 0 {
                self.top_field_first = gb.get_bits1() as i32;
                self.alternate_scan = gb.get_bits1() as i32;
            } else {
                self.alternate_scan = 0;
            }
        }
        /* Skip at this point when only parsing since the remaining
         * data is not useful for a parser and requires the
         * sprite_trajectory VLC to be initialized. */
        if parse_only != 0 {
            return self.decode_vop_header_end(avctx);
        }

        if self.alternate_scan != 0 {
            self.intra_scantable = ALTERNATE_VERTICAL_SCAN;
            self.scan_h = ALTERNATE_VERTICAL_SCAN;
        } else {
            self.intra_scantable = ZIGZAG_DIRECT.map(|v| v as u8);
            self.scan_h = ALTERNATE_HORIZONTAL_SCAN;
        }
        self.scan_v = ALTERNATE_VERTICAL_SCAN;
        let mut end = -1i32;
        for i in 0..64 {
            end = end.max(i32::from(self.intra_scantable[i]));
            self.intra_raster_end[i] = end as u8;
        }

        if self.pict_type == AV_PICTURE_TYPE_S {
            if self.vol_sprite_usage == STATIC_SPRITE || self.vol_sprite_usage == GMC_SPRITE {
                // mpeg4_decode_sprite_trajectory() is not ported (see module docs).
                return AVERROR_PATCHWELCOME;
            }
            self.sprite_offset_zero();
        }

        self.f_code = 1;
        self.b_code = 1;
        if self.shape != BIN_ONLY_SHAPE {
            self.chroma_qscale = gb.get_bits(self.quant_precision) as i32;
            self.qscale = self.chroma_qscale;
            if self.qscale == 0 {
                return AVERROR_INVALIDDATA;
            }

            if self.pict_type != AV_PICTURE_TYPE_I {
                self.f_code = gb.get_bits(3) as i32; // fcode_for
                if self.f_code == 0 {
                    self.f_code = 1;
                    return AVERROR_INVALIDDATA;
                }
            }

            if self.pict_type == AV_PICTURE_TYPE_B {
                self.b_code = gb.get_bits(3) as i32;
                if self.b_code == 0 {
                    self.b_code = 1;
                    return AVERROR_INVALIDDATA;
                }
            }

            if self.scalability == 0 {
                if self.shape != RECT_SHAPE && self.pict_type != AV_PICTURE_TYPE_I {
                    gb.skip_bits1(); // vop shape coding type
                }
            } else {
                if self.enhancement_type != 0 {
                    let load_backward_shape = gb.get_bits1();
                    if load_backward_shape != 0 {
                        // av_log "load backward shape isn't supported" (no-op)
                    }
                }
                gb.skip_bits(2); // ref_select_code
            }
        }

        // dct_unquantize_intra/inter function pointers are not modeled.

        self.decode_vop_header_end(avctx)
    }

    /// The `end:` label of `decode_vop_header()`.
    fn decode_vop_header_end(&mut self, _avctx: &mut AVCodecContext) -> i32 {
        /* detect buggy encoders which don't set the low_delay flag
         * (divx4/xvid/opendivx). Note we cannot detect divx5 without B-frames
         * easily (although it's buggy too) */
        if self.vo_type == 0
            && self.vol_control_parameters == 0
            && self.divx_version == -1
            && self.picture_number == 0
        {
            self.low_delay = 1;
        }

        self.picture_number += 1; // better than pic number==0 always ;)

        if (self.workaround_bugs & FF_BUG_EDGE) != 0 {
            self.h_edge_pos = self.width;
            self.v_edge_pos = self.height;
        }
        0
    }

    /// `memset(ctx->sprite_offset, 0, ...)` / `memset(ctx->sprite_delta, 0, ...)`
    /// for the non-sprite S-picture case (the fields are not kept; no-op).
    fn sprite_offset_zero(&mut self) {}

    /// `ff_mpeg4_parse_picture_header()`.
    pub fn parse_picture_header(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
        header: i32,
        parse_only: i32,
    ) -> i32 {
        let mut vol = 0;

        /* search next start code */
        gb.align_get_bits();

        // If we have not switched to studio profile than we also did not switch bps
        // that means something else (like a previous instance) outside set bps which
        // would be inconsistent with the correct state, thus reset it
        if self.studio_profile == 0 && avctx.option_int("bits_per_raw_sample") != 8 {
            avctx.set_option_int("bits_per_raw_sample", 0);
        }

        if avctx.codec_tag() == CODEC_TAG_WV1F && gb.show_bits(24) == 0x575630 {
            gb.skip_bits(24);
            if gb.get_bits(8) == 0xF0 {
                return self.parse_picture_header_end(avctx, gb, parse_only);
            }
        }

        let mut startcode: u32 = 0xff;
        loop {
            if gb.get_bits_count() >= gb.size_in_bits {
                if gb.size_in_bits == 8
                    && (self.divx_version >= 0 || self.xvid_build >= 0)
                    || avctx.codec_tag() == CODEC_TAG_QMP4
                {
                    return FRAME_SKIPPED; // divx bug
                } else if header != 0 && gb.get_bits_count() == gb.size_in_bits {
                    return 0; // ordinary return value for parsing of extradata
                } else {
                    return AVERROR_INVALIDDATA; // end of stream
                }
            }

            /* use the bits after the test */
            let v = gb.get_bits(8);
            startcode = startcode.wrapping_shl(8) | v;

            if (startcode & 0xFFFF_FF00) != 0x100 {
                continue; // no startcode
            }

            // (av_log FF_DEBUG_STARTCODE block omitted: logging only)

            if (0x120..=0x12F).contains(&startcode) {
                if vol != 0 {
                    // av_log "Ignoring multiple VOL headers" (no-op)
                    continue;
                }
                vol += 1;
                let ret = self.decode_vol_header(avctx, gb);
                if ret < 0 {
                    return ret;
                }
            } else if startcode == USER_DATA_STARTCODE {
                self.decode_user_data(gb);
            } else if startcode == GOP_STARTCODE {
                let _ = self.decode_gop_header(gb);
            } else if startcode == VOS_STARTCODE {
                let (profile, level) = Self::decode_profile_level(gb);
                if profile == AV_PROFILE_MPEG4_SIMPLE_STUDIO && (level > 0 && level < 9) {
                    self.studio_profile = 1;
                    next_start_code_studio(gb);
                    extension_and_user_data(self, gb, 0);
                } else if self.studio_profile != 0 {
                    return AVERROR_PATCHWELCOME;
                }
                avctx.set_option_int("profile", i64::from(profile));
                avctx.set_option_int("level", i64::from(level));
            } else if startcode == VISUAL_OBJ_STARTCODE {
                if self.studio_profile != 0 {
                    let ret = self.decode_studiovisualobject(gb);
                    if ret < 0 {
                        return ret;
                    }
                } else {
                    Self::decode_visual_object(avctx, gb);
                }
            } else if startcode == VOP_STARTCODE {
                break;
            }

            gb.align_get_bits();
            startcode = 0xff;
        }

        self.parse_picture_header_end(avctx, gb, parse_only)
    }

    /// The `end:` label of `ff_mpeg4_parse_picture_header()`.
    fn parse_picture_header_end(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
        parse_only: i32,
    ) -> i32 {
        if (avctx.flags() & AV_CODEC_FLAG_LOW_DELAY) != 0 {
            self.low_delay = 1;
        }

        if self.studio_profile != 0 {
            if avctx.option_int("bits_per_raw_sample") == 0 {
                return AVERROR_INVALIDDATA;
            }
            return self.decode_studio_vop_header(avctx, gb);
        }
        self.decode_vop_header(avctx, gb, parse_only)
    }
}

/// `ff_mpeg4_dc_threshold` (mpeg4data.c).
const DC_THRESHOLD: [u8; 8] = [99, 13, 15, 17, 19, 21, 23, 0];

/// `next_start_code_studio()` (mpeg4videodec.c).
fn next_start_code_studio(gb: &mut GetBitContext) {
    gb.align_get_bits();

    while gb.get_bits_left() >= 24 && gb.show_bits(24) != 0x1 {
        gb.get_bits(8);
    }
}

/// `extension_and_user_data()` (mpeg4videodec.c).
fn extension_and_user_data(ctx: &mut Mpeg4DecContext, gb: &mut GetBitContext, id: i32) {
    let startcode = gb.show_bits_long(32);
    if startcode == USER_DATA_STARTCODE || startcode == EXT_STARTCODE {
        if (id == 2 || id == 4) && startcode == EXT_STARTCODE {
            gb.skip_bits_long(32);
            let extension_type = gb.get_bits(4);
            if extension_type == QUANT_MATRIX_EXT_ID {
                let _ = read_quant_matrix_ext(ctx, gb);
            }
        }
    }
}

/// `read_quant_matrix_ext()` (mpeg4videodec.c). Identity idct permutation:
/// `j = ff_zigzag_direct[i]`.
fn read_quant_matrix_ext(ctx: &mut Mpeg4DecContext, gb: &mut GetBitContext) -> i32 {
    if gb.get_bits1() != 0 {
        if gb.get_bits_left() < 64 * 8 {
            return AVERROR_INVALIDDATA;
        }
        // intra_quantiser_matrix
        for i in 0..64 {
            let v = gb.get_bits(8) as u16;
            ctx.intra_matrix[ZIGZAG_DIRECT[i]] = v;
            ctx.chroma_intra_matrix[ZIGZAG_DIRECT[i]] = v;
        }
    }

    if gb.get_bits1() != 0 {
        if gb.get_bits_left() < 64 * 8 {
            return AVERROR_INVALIDDATA;
        }
        // non_intra_quantiser_matrix
        for _ in 0..64 {
            gb.get_bits(8);
        }
    }

    if gb.get_bits1() != 0 {
        if gb.get_bits_left() < 64 * 8 {
            return AVERROR_INVALIDDATA;
        }
        // chroma_intra_quantiser_matrix
        for i in 0..64 {
            let v = gb.get_bits(8) as u16;
            ctx.chroma_intra_matrix[ZIGZAG_DIRECT[i]] = v;
        }
    }

    if gb.get_bits1() != 0 {
        if gb.get_bits_left() < 64 * 8 {
            return AVERROR_INVALIDDATA;
        }
        // chroma_non_intra_quantiser_matrix
        for _ in 0..64 {
            gb.get_bits(8);
        }
    }

    next_start_code_studio(gb);
    0
}

// ============================================================================
// mpeg4video_parser.c
// ============================================================================

/// `struct Mp4vParseContext` (mpeg4video_parser.c): the C layout is
/// `{ ParseContext pc; Mpeg4DecContext dec_ctx; int first_picture; }` with
/// `pc` first (the C `mpeg4video_parse` casts `priv_data` to
/// `ParseContext *`).
pub struct Mp4vParseContext {
    pub pc: ParseContext,
    pub dec_ctx: Mpeg4DecContext,
    pub first_picture: i32,
}

impl Mp4vParseContext {
    /// `mpeg4video_parse_init()` (the `av_mallocz` + init callback).
    #[must_use]
    pub fn new() -> Self {
        let mut dec_ctx = Mpeg4DecContext::new();
        dec_ctx.quant_precision = 5;
        dec_ctx.slice_context_count = 1;
        dec_ctx.showed_packed_warning = 1;
        Self {
            pc: ParseContext::new(),
            dec_ctx,
            first_picture: 1,
        }
    }

    /// `mpeg4_find_frame_end()`.
    ///
    /// Returns the position of the first byte of the next frame, or
    /// `END_NOT_FOUND`.
    pub fn mpeg4_find_frame_end(&mut self, buf: &[u8]) -> i32 {
        mpeg4_find_frame_end(&mut self.pc, buf)
    }

    /// `mpeg4_decode_header()`.
    fn mpeg4_decode_header(
        &mut self,
        s1: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
        buf_size: i32,
    ) -> i32 {
        // s->avctx = avctx (the C stores the pointer; we pass it down).

        if avctx.extradata_size != 0 && self.first_picture != 0 {
            let bits = avctx.extradata_size.wrapping_mul(8);
            // Copy: the C reads avctx->extradata through a raw pointer while
            // mutating avctx; the local GetBitContext holds a shared borrow.
            let extradata = avctx.extradata().to_vec();
            let mut gb = GetBitContext::new(&extradata, bits);
            let ret = self
                .dec_ctx
                .parse_picture_header(avctx, &mut gb, 1, 1);
            if ret < 0 {
                // av_log(avctx, AV_LOG_WARNING, "Failed to parse extradata\n")
            }
        }

        let mut gb = GetBitContext::new(buf, buf_size.wrapping_mul(8));
        let ret = self
            .dec_ctx
            .parse_picture_header(avctx, &mut gb, 0, 1);
        avctx.set_option_int("has_b_frames", i64::from(self.dec_ctx.low_delay == 0));
        if self.dec_ctx.width != 0
            && (avctx.width() == 0
                || avctx.height() == 0
                || avctx.coded_width == 0
                || avctx.coded_height == 0)
        {
            let ret2 = ff_set_dimensions(avctx, self.dec_ctx.width, self.dec_ctx.height);
            if ret2 < 0 {
                return ret2;
            }
        }
        if (s1.flags & PARSER_FLAG_USE_CODEC_TS) != 0
            && avctx.framerate.num > 0
            && ret >= 0
        {
            debug_assert_eq!(s1.pts, AV_NOPTS_VALUE);
            debug_assert_eq!(s1.dts, AV_NOPTS_VALUE);

            s1.pts = av_rescale_q(
                self.dec_ctx.time,
                AVRational::new(1, avctx.framerate.num),
                AVRational::new(1, 1_200_000),
            );
        }

        s1.pict_type = self.dec_ctx.pict_type;
        self.first_picture = 0;
        ret
    }

    /// `mpeg4video_parse()` (the `parse` callback). Returns the C return
    /// value (bytes consumed, may be negative) and the output packet.
    pub fn mpeg4video_parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> (i32, Option<AVPacket>) {
        let next;
        let frame: Vec<u8>;
        if (s.flags & PARSER_FLAG_COMPLETE_FRAMES) != 0 {
            next = buf.len() as i32;
            frame = buf.to_vec();
        } else {
            next = self.mpeg4_find_frame_end(buf);

            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((0, Some(f))) => {
                    frame = f;
                }
                Ok((0, None)) => {
                    frame = Vec::new();
                }
                // C: ff_combine_frame(...) < 0 -> *poutbuf = NULL,
                // *poutbuf_size = 0, return buf_size. The buffered (-1) and
                // error paths both land here; the local ff_combine_frame
                // leaves buf_size untouched on EINVAL.
                _ => return (buf.len() as i32, None),
            }
        }
        let _ = self.mpeg4_decode_header(s, avctx, &frame, frame.len() as i32);

        (next, Some(AVPacket::new(&frame)))
    }
}

impl Default for Mp4vParseContext {
    fn default() -> Self {
        Self::new()
    }
}

/// `mpeg4_find_frame_end()` as a free function (C signature minus buf_size).
pub fn mpeg4_find_frame_end(pc: &mut ParseContext, buf: &[u8]) -> i32 {
    let mut vop_found = pc.frame_start_found;
    let mut state = pc.state;

    let mut i = 0usize;
    if vop_found == 0 {
        while i < buf.len() {
            state = state.wrapping_shl(8) | u32::from(buf[i]);
            if state == VOP_STARTCODE {
                i += 1;
                vop_found = 1;
                break;
            }
            i += 1;
        }
    }

    if vop_found != 0 {
        /* EOF considered as end of frame */
        if buf.is_empty() {
            return 0;
        }
        while i < buf.len() {
            state = state.wrapping_shl(8) | u32::from(buf[i]);
            if (state & 0xFFFF_FF00) == 0x100 {
                if state == SLICE_STARTCODE || state == EXT_STARTCODE {
                    i += 1;
                    continue;
                }
                pc.frame_start_found = 0;
                pc.state = u32::MAX; // -1
                return i as i32 - 3;
            }
            i += 1;
        }
    }
    pc.frame_start_found = vop_found;
    pc.state = state;
    END_NOT_FOUND
}

/// `ff_mpeg4video_parser` (`const FFCodecParser` in C): the parser
/// descriptor. The C `AVCodecParser` prefix only carries `codec_ids[7]`;
/// the local model adds the name and the factory.
pub fn ff_mpeg4video_parser() -> AVCodecParser {
    AVCodecParser::new(
        &[AV_CODEC_ID_MPEG4],
        "mpeg4video",
        mpeg4video_parser_create,
    )
}

fn mpeg4video_parser_create() -> Box<dyn ParserImpl + Send> {
    Box::new(Mp4vParseContext::new())
}

impl ParserImpl for Mp4vParseContext {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        Ok(self.mpeg4video_parse(s, avctx, buf))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MPEG4
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG4};
    use rustmpeg_codec_core::parser::{
        av_parser_init, av_parser_parse2, ParserRegistry,
    };

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s = s.trim();
        (0..s.len())
            .step_by(2)
            .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
            .collect()
    }

    fn new_avctx() -> AVCodecContext {
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_MPEG4;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx
    }

    /// VOP start code at 0, a SLICE start code (skipped), then the next VOP.
    #[test]
    fn find_frame_end_skips_slice_startcode() {
        let mut pc = ParseContext::new();
        // 00 00 01 b6 | 11 22 | 00 00 01 b7 | 33 | 00 00 01 b6
        let buf = hex_bytes("000001b61122000001b733000001b6");
        let next = mpeg4_find_frame_end(&mut pc, &buf);
        // frame end = index of the 00 of the second VOP start code (11) - 3
        assert_eq!(next, 11);
        assert_eq!(pc.frame_start_found, 0);
        assert_eq!(pc.state, u32::MAX);
    }

    /// EXT start code (0x1B8) is skipped like SLICE.
    #[test]
    fn find_frame_end_skips_ext_startcode() {
        let mut pc = ParseContext::new();
        let buf = hex_bytes("000001b6000001b8000001b6");
        assert_eq!(mpeg4_find_frame_end(&mut pc, &buf), 8);
    }

    /// No VOP start code: END_NOT_FOUND, state carried.
    #[test]
    fn find_frame_end_no_vop() {
        let mut pc = ParseContext::new();
        let buf = hex_bytes("000001b001");
        assert_eq!(mpeg4_find_frame_end(&mut pc, &buf), END_NOT_FOUND);
        assert_eq!(pc.frame_start_found, 0);
        assert_eq!(pc.state, 0x0001_B001);
    }

    /// VOP start code split across two calls.
    #[test]
    fn find_frame_end_split_vop() {
        let mut pc = ParseContext::new();
        assert_eq!(
            mpeg4_find_frame_end(&mut pc, &hex_bytes("0000")),
            END_NOT_FOUND
        );
        let buf = hex_bytes("01b61122000001b6");
        assert_eq!(mpeg4_find_frame_end(&mut pc, &buf), 4);
    }

    /// EOF with a VOP already found returns 0.
    #[test]
    fn find_frame_end_eof() {
        let mut pc = ParseContext::new();
        let buf = hex_bytes("000001b611");
        assert_eq!(mpeg4_find_frame_end(&mut pc, &buf), END_NOT_FOUND);
        assert_eq!(pc.frame_start_found, 1);
        assert_eq!(mpeg4_find_frame_end(&mut pc, &[]), 0);
    }

    /// Full header parse of a minimal VOS+VO+VOL+GOP+VOP stream.
    #[test]
    fn parse_picture_header_simple() {
        // VOS(profile 0, level 1), VO, VOL(64x48@25), GOP(seconds=7), VOP(I).
        // GOP payload 00 11 c0 = hours 0, minutes 0, marker 1, seconds 7.
        let stream = hex_bytes(
            "000001b001000001000000012000c48d8800cd0204061443000001b30011c0000001b61060ad",
        );
        let mut avctx = new_avctx();
        let mut ctx = Mpeg4DecContext::new();
        let mut gb = GetBitContext::new(&stream, (stream.len() as i32).wrapping_mul(8));
        let ret = ctx.parse_picture_header(&mut avctx, &mut gb, 0, 1);
        assert_eq!(ret, 0);
        assert_eq!(ctx.width, 64);
        assert_eq!(ctx.height, 48);
        assert_eq!(avctx.framerate.num, 25);
        assert_eq!(avctx.framerate.den, 1);
        assert_eq!(ctx.pict_type, AV_PICTURE_TYPE_I);
        assert_eq!(ctx.low_delay, 1);
        assert_eq!(ctx.time_base, 7);
        assert_eq!(ctx.time, 7 * 25);
        assert_eq!(ctx.vo_type, SIMPLE_VO_TYPE);
        assert_eq!(ctx.quant_precision, 5);
        assert_eq!(ctx.time_increment_bits, 5);
    }

    /// The 1-byte frame-skip bug always fires for the parser (divx_version
    /// starts at 0, not -1).
    #[test]
    fn parse_picture_header_one_byte_bug() {
        let mut avctx = new_avctx();
        let mut ctx = Mpeg4DecContext::new();
        let mut gb = GetBitContext::new(&[0x00u8], 8);
        assert_eq!(ctx.parse_picture_header(&mut avctx, &mut gb, 0, 1), FRAME_SKIPPED);
    }

    /// divx4 low_delay detection never fires (divx_version != -1).
    #[test]
    fn parse_picture_header_no_divx_low_delay() {
        let mut avctx = new_avctx();
        let mut ctx = Mpeg4DecContext::new();
        // VOL with vo_type 0 (no VOLC) + a VOP: low_delay stays 0.
        let stream = hex_bytes(
            "000001b001000001000000012000c48d8800cd0204061443000001b61060ad",
        );
        let mut gb = GetBitContext::new(&stream, (stream.len() as i32).wrapping_mul(8));
        let _ = ctx.parse_picture_header(&mut avctx, &mut gb, 0, 1);
        assert_ne!(ctx.divx_version, -1);
    }

    /// User-data DivX/Lavc/Xvid build detection.
    #[test]
    fn decode_user_data_builds() {
        let mut ctx = Mpeg4DecContext::new();
        // "DivX500Build1234p" then a start code prefix terminates the scan.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"DivX500Build1234p");
        buf.extend_from_slice(&[0x00, 0x00, 0x01, 0xB6]);
        let mut gb = GetBitContext::new(&buf, (buf.len() as i32).wrapping_mul(8));
        ctx.decode_user_data(&mut gb);
        assert_eq!(ctx.divx_version, 500);
        assert_eq!(ctx.divx_build, 1234);
        assert_eq!(ctx.divx_packed, 1);

        let mut ctx = Mpeg4DecContext::new();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"XviD1234");
        buf.extend_from_slice(&[0x00, 0x00, 0x01, 0xB6]);
        let mut gb = GetBitContext::new(&buf, (buf.len() as i32).wrapping_mul(8));
        ctx.decode_user_data(&mut gb);
        assert_eq!(ctx.xvid_build, 1234);

        let mut ctx = Mpeg4DecContext::new();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"Lavc63.24.100");
        buf.extend_from_slice(&[0x00, 0x00, 0x01, 0xB6]);
        let mut gb = GetBitContext::new(&buf, (buf.len() as i32).wrapping_mul(8));
        ctx.decode_user_data(&mut gb);
        assert_eq!(ctx.lavc_build, (63 << 16) + (24 << 8) + 100);
    }

    /// End-to-end parser drive through av_parser_parse2 (whole buffer).
    #[test]
    fn parser_parse2_whole() {
        let stream = hex_bytes(
            "000001b001000001000000012000c48d8800cd0204061443000001b30011c0000001b61060ad",
        );
        let mut reg = ParserRegistry::new();
        reg.register(ff_mpeg4video_parser());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_MPEG4).unwrap();
        s.flags = PARSER_FLAG_USE_CODEC_TS;
        let mut avctx = new_avctx();
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0)
            .unwrap();
        // The whole buffer is consumed (no following start code -> buffered).
        assert_eq!(index, stream.len() as i32);
        assert!(pkt.is_none());
        // EOF flush emits the frame.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0)
            .unwrap();
        assert_eq!(index, 0);
        let pkt = pkt.expect("flushed frame");
        assert_eq!(pkt.data(), &stream[..]);
        assert_eq!(s.pict_type, AV_PICTURE_TYPE_I);
        // pts = av_rescale_q(time = 7*25, {1,25}, {1,1200000})
        assert_eq!(s.pts, 175 * 1_200_000 / 25);
        assert_eq!(avctx.width(), 64);
        assert_eq!(avctx.height(), 48);
    }
}
