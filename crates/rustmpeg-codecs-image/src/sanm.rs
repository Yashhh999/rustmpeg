//! LucasArts SANM/Smush video decoder - literal port of
//! `libavcodec/sanm.c` (FFmpeg release/9.1).
//!
//! Two bitstream families share this decoder:
//! * ANM/SAN (`version == 0`, extradata carries the subversion and the
//!   256-colour palette): a chunk stream of `FOBJ`/`XPAL`/`STOR`/`FTCH`
//!   objects decoded by the "old codec" block decoders into an 8-bit frame
//!   buffer.
//! * BL16 (`version == 1`, no extradata): one 16-bit RGB565 frame per packet,
//!   decoded by `bl16_decode_*` into `frm0` with motion-compensated blocks.
//!
//! Buffers keep the C layout: `frm0`/`frm1`/`frm2`/`fbuf` are byte buffers of
//! `FFALIGN(width,8) * FFALIGN(height,8) * 2`, addressed as 16-bit pixels
//! (`pitch = width`) by the BL16 path and as bytes (`pitch = width`) by the
//! old codecs, exactly like the C pointer casts.
//!
//! Documented limits:
//! * `bytestream2` is reimplemented by [`ByteReader`] with the same
//!   checked/unchecked semantics; reads past the end return the packet
//!   padding zeros instead of dereferencing padding memory.
//! * Frame threading (`AV_CODEC_CAP_DR1` only) is not modelled; the decoder
//!   is single-threaded like every other codec in this crate.
//! * The BL16 path is oracle-verified against the FATE sample
//!   `smush/ronin_part.znm`. The ANM/SAN (`version == 0`) path is a literal
//!   port as well, but the local FATE suite has no SAN sample exercising it
//!   (`deluxepaint-anm` uses the separate `anm.c` decoder), so it has no
//!   differential oracle here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::many_single_char_names,
    dead_code
)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SANM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB565LE};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `NGLYPHS`.
const NGLYPHS: usize = 256;
/// `GLYPH_COORD_VECT_SIZE`.
const GLYPH_COORD_VECT_SIZE: usize = 16;
/// `PALETTE_SIZE`.
const PALETTE_SIZE: usize = 256;
/// `PALETTE_DELTA`.
const PALETTE_DELTA: usize = 768;

// ---------------------------------------------------------------------------
// sanm.c static tables
// ---------------------------------------------------------------------------

/// `glyph4_x` (`sanm.c`).
const GLYPH4_X: [i8; 16] = [0, 1, 2, 3, 3, 3, 3, 2, 1, 0, 0, 0, 1, 2, 2, 1];
/// `glyph4_y` (`sanm.c`).
const GLYPH4_Y: [i8; 16] = [0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 2, 1, 1, 1, 2, 2];
/// `glyph8_x` (`sanm.c`).
const GLYPH8_X: [i8; 16] = [0, 2, 5, 7, 7, 7, 7, 7, 7, 5, 2, 0, 0, 0, 0, 0];
/// `glyph8_y` (`sanm.c`).
const GLYPH8_Y: [i8; 16] = [0, 0, 0, 0, 1, 3, 4, 6, 7, 7, 7, 7, 6, 4, 3, 1];
/// `c47_mv` (`sanm.c`): codec47/bl16 motion vectors (C zero-fills the
/// one unlisted pair).
const C47_MV: [[i8; 2]; 256] = [
    [0, 0],
    [-1, -43],
    [6, -43],
    [-9, -42],
    [13, -41],
    [-16, -40],
    [19, -39],
    [-23, -36],
    [26, -34],
    [-2, -33],
    [4, -33],
    [-29, -32],
    [-9, -32],
    [11, -31],
    [-16, -29],
    [32, -29],
    [18, -28],
    [-34, -26],
    [-22, -25],
    [-1, -25],
    [3, -25],
    [-7, -24],
    [8, -24],
    [24, -23],
    [36, -23],
    [-12, -22],
    [13, -21],
    [-38, -20],
    [0, -20],
    [-27, -19],
    [-4, -19],
    [4, -19],
    [-17, -18],
    [-8, -17],
    [8, -17],
    [18, -17],
    [28, -17],
    [39, -17],
    [-12, -15],
    [12, -15],
    [-21, -14],
    [-1, -14],
    [1, -14],
    [-41, -13],
    [-5, -13],
    [5, -13],
    [21, -13],
    [-31, -12],
    [-15, -11],
    [-8, -11],
    [8, -11],
    [15, -11],
    [-2, -10],
    [1, -10],
    [31, -10],
    [-23, -9],
    [-11, -9],
    [-5, -9],
    [4, -9],
    [11, -9],
    [42, -9],
    [6, -8],
    [24, -8],
    [-18, -7],
    [-7, -7],
    [-3, -7],
    [-1, -7],
    [2, -7],
    [18, -7],
    [-43, -6],
    [-13, -6],
    [-4, -6],
    [4, -6],
    [8, -6],
    [-33, -5],
    [-9, -5],
    [-2, -5],
    [0, -5],
    [2, -5],
    [5, -5],
    [13, -5],
    [-25, -4],
    [-6, -4],
    [-3, -4],
    [3, -4],
    [9, -4],
    [-19, -3],
    [-7, -3],
    [-4, -3],
    [-2, -3],
    [-1, -3],
    [0, -3],
    [1, -3],
    [2, -3],
    [4, -3],
    [6, -3],
    [33, -3],
    [-14, -2],
    [-10, -2],
    [-5, -2],
    [-3, -2],
    [-2, -2],
    [-1, -2],
    [0, -2],
    [1, -2],
    [2, -2],
    [3, -2],
    [5, -2],
    [7, -2],
    [14, -2],
    [19, -2],
    [25, -2],
    [43, -2],
    [-7, -1],
    [-3, -1],
    [-2, -1],
    [-1, -1],
    [0, -1],
    [1, -1],
    [2, -1],
    [3, -1],
    [10, -1],
    [-5, 0],
    [-3, 0],
    [-2, 0],
    [-1, 0],
    [1, 0],
    [2, 0],
    [3, 0],
    [5, 0],
    [7, 0],
    [-10, 1],
    [-7, 1],
    [-3, 1],
    [-2, 1],
    [-1, 1],
    [0, 1],
    [1, 1],
    [2, 1],
    [3, 1],
    [-43, 2],
    [-25, 2],
    [-19, 2],
    [-14, 2],
    [-5, 2],
    [-3, 2],
    [-2, 2],
    [-1, 2],
    [0, 2],
    [1, 2],
    [2, 2],
    [3, 2],
    [5, 2],
    [7, 2],
    [10, 2],
    [14, 2],
    [-33, 3],
    [-6, 3],
    [-4, 3],
    [-2, 3],
    [-1, 3],
    [0, 3],
    [1, 3],
    [2, 3],
    [4, 3],
    [19, 3],
    [-9, 4],
    [-3, 4],
    [3, 4],
    [7, 4],
    [25, 4],
    [-13, 5],
    [-5, 5],
    [-2, 5],
    [0, 5],
    [2, 5],
    [5, 5],
    [9, 5],
    [33, 5],
    [-8, 6],
    [-4, 6],
    [4, 6],
    [13, 6],
    [43, 6],
    [-18, 7],
    [-2, 7],
    [0, 7],
    [2, 7],
    [7, 7],
    [18, 7],
    [-24, 8],
    [-6, 8],
    [-42, 9],
    [-11, 9],
    [-4, 9],
    [5, 9],
    [11, 9],
    [23, 9],
    [-31, 10],
    [-1, 10],
    [2, 10],
    [-15, 11],
    [-8, 11],
    [8, 11],
    [15, 11],
    [31, 12],
    [-21, 13],
    [-5, 13],
    [5, 13],
    [41, 13],
    [-1, 14],
    [1, 14],
    [21, 14],
    [-12, 15],
    [12, 15],
    [-39, 17],
    [-28, 17],
    [-18, 17],
    [-8, 17],
    [8, 17],
    [17, 18],
    [-4, 19],
    [0, 19],
    [4, 19],
    [27, 19],
    [38, 20],
    [-13, 21],
    [12, 22],
    [-36, 23],
    [-24, 23],
    [-8, 24],
    [7, 24],
    [-3, 25],
    [1, 25],
    [22, 25],
    [34, 26],
    [-18, 28],
    [-32, 29],
    [16, 29],
    [-11, 31],
    [9, 32],
    [29, 32],
    [-4, 33],
    [2, 33],
    [-26, 34],
    [23, 36],
    [-19, 39],
    [16, 40],
    [-13, 41],
    [9, 42],
    [-6, 43],
    [1, 43],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
];
/// `c37_mv` (`sanm.c`): codec37/48 motion vector table.
const C37_MV: [i8; 1536] = [
    0, 0, 1, 0, 2, 0, 3, 0, 5, 0, 8, 0, 13, 0, 21, 0, -1, 0, -2, 0,
    -3, 0, -5, 0, -8, 0, -13, 0, -17, 0, -21, 0, 0, 1, 1, 1, 2, 1, 3, 1,
    5, 1, 8, 1, 13, 1, 21, 1, -1, 1, -2, 1, -3, 1, -5, 1, -8, 1, -13, 1,
    -17, 1, -21, 1, 0, 2, 1, 2, 2, 2, 3, 2, 5, 2, 8, 2, 13, 2, 21, 2,
    -1, 2, -2, 2, -3, 2, -5, 2, -8, 2, -13, 2, -17, 2, -21, 2, 0, 3, 1, 3,
    2, 3, 3, 3, 5, 3, 8, 3, 13, 3, 21, 3, -1, 3, -2, 3, -3, 3, -5, 3,
    -8, 3, -13, 3, -17, 3, -21, 3, 0, 5, 1, 5, 2, 5, 3, 5, 5, 5, 8, 5,
    13, 5, 21, 5, -1, 5, -2, 5, -3, 5, -5, 5, -8, 5, -13, 5, -17, 5, -21, 5,
    0, 8, 1, 8, 2, 8, 3, 8, 5, 8, 8, 8, 13, 8, 21, 8, -1, 8, -2, 8,
    -3, 8, -5, 8, -8, 8, -13, 8, -17, 8, -21, 8, 0, 13, 1, 13, 2, 13, 3, 13,
    5, 13, 8, 13, 13, 13, 21, 13, -1, 13, -2, 13, -3, 13, -5, 13, -8, 13, -13, 13,
    -17, 13, -21, 13, 0, 21, 1, 21, 2, 21, 3, 21, 5, 21, 8, 21, 13, 21, 21, 21,
    -1, 21, -2, 21, -3, 21, -5, 21, -8, 21, -13, 21, -17, 21, -21, 21, 0, -1, 1, -1,
    2, -1, 3, -1, 5, -1, 8, -1, 13, -1, 21, -1, -1, -1, -2, -1, -3, -1, -5, -1,
    -8, -1, -13, -1, -17, -1, -21, -1, 0, -2, 1, -2, 2, -2, 3, -2, 5, -2, 8, -2,
    13, -2, 21, -2, -1, -2, -2, -2, -3, -2, -5, -2, -8, -2, -13, -2, -17, -2, -21, -2,
    0, -3, 1, -3, 2, -3, 3, -3, 5, -3, 8, -3, 13, -3, 21, -3, -1, -3, -2, -3,
    -3, -3, -5, -3, -8, -3, -13, -3, -17, -3, -21, -3, 0, -5, 1, -5, 2, -5, 3, -5,
    5, -5, 8, -5, 13, -5, 21, -5, -1, -5, -2, -5, -3, -5, -5, -5, -8, -5, -13, -5,
    -17, -5, -21, -5, 0, -8, 1, -8, 2, -8, 3, -8, 5, -8, 8, -8, 13, -8, 21, -8,
    -1, -8, -2, -8, -3, -8, -5, -8, -8, -8, -13, -8, -17, -8, -21, -8, 0, -13, 1, -13,
    2, -13, 3, -13, 5, -13, 8, -13, 13, -13, 21, -13, -1, -13, -2, -13, -3, -13, -5, -13,
    -8, -13, -13, -13, -17, -13, -21, -13, 0, -17, 1, -17, 2, -17, 3, -17, 5, -17, 8, -17,
    13, -17, 21, -17, -1, -17, -2, -17, -3, -17, -5, -17, -8, -17, -13, -17, -17, -17, -21, -17,
    0, -21, 1, -21, 2, -21, 3, -21, 5, -21, 8, -21, 13, -21, 21, -21, -1, -21, -2, -21,
    -3, -21, -5, -21, -8, -21, -13, -21, -17, -21, 0, 0, 0, 0, -8, -29, 8, -29, -18, -25,
    17, -25, 0, -23, -6, -22, 6, -22, -13, -19, 12, -19, 0, -18, 25, -18, -25, -17, -5, -17,
    5, -17, -10, -15, 10, -15, 0, -14, -4, -13, 4, -13, 19, -13, -19, -12, -8, -11, -2, -11,
    0, -11, 2, -11, 8, -11, -15, -10, -4, -10, 4, -10, 15, -10, -6, -9, -1, -9, 1, -9,
    6, -9, -29, -8, -11, -8, -8, -8, -3, -8, 3, -8, 8, -8, 11, -8, 29, -8, -5, -7,
    -2, -7, 0, -7, 2, -7, 5, -7, -22, -6, -9, -6, -6, -6, -3, -6, -1, -6, 1, -6,
    3, -6, 6, -6, 9, -6, 22, -6, -17, -5, -7, -5, -4, -5, -2, -5, 0, -5, 2, -5,
    4, -5, 7, -5, 17, -5, -13, -4, -10, -4, -5, -4, -3, -4, -1, -4, 0, -4, 1, -4,
    3, -4, 5, -4, 10, -4, 13, -4, -8, -3, -6, -3, -4, -3, -3, -3, -2, -3, -1, -3,
    0, -3, 1, -3, 2, -3, 4, -3, 6, -3, 8, -3, -11, -2, -7, -2, -5, -2, -3, -2,
    -2, -2, -1, -2, 0, -2, 1, -2, 2, -2, 3, -2, 5, -2, 7, -2, 11, -2, -9, -1,
    -6, -1, -4, -1, -3, -1, -2, -1, -1, -1, 0, -1, 1, -1, 2, -1, 3, -1, 4, -1,
    6, -1, 9, -1, -31, 0, -23, 0, -18, 0, -14, 0, -11, 0, -7, 0, -5, 0, -4, 0,
    -3, 0, -2, 0, -1, 0, 0, -31, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 7, 0,
    11, 0, 14, 0, 18, 0, 23, 0, 31, 0, -9, 1, -6, 1, -4, 1, -3, 1, -2, 1,
    -1, 1, 0, 1, 1, 1, 2, 1, 3, 1, 4, 1, 6, 1, 9, 1, -11, 2, -7, 2,
    -5, 2, -3, 2, -2, 2, -1, 2, 0, 2, 1, 2, 2, 2, 3, 2, 5, 2, 7, 2,
    11, 2, -8, 3, -6, 3, -4, 3, -2, 3, -1, 3, 0, 3, 1, 3, 2, 3, 3, 3,
    4, 3, 6, 3, 8, 3, -13, 4, -10, 4, -5, 4, -3, 4, -1, 4, 0, 4, 1, 4,
    3, 4, 5, 4, 10, 4, 13, 4, -17, 5, -7, 5, -4, 5, -2, 5, 0, 5, 2, 5,
    4, 5, 7, 5, 17, 5, -22, 6, -9, 6, -6, 6, -3, 6, -1, 6, 1, 6, 3, 6,
    6, 6, 9, 6, 22, 6, -5, 7, -2, 7, 0, 7, 2, 7, 5, 7, -29, 8, -11, 8,
    -8, 8, -3, 8, 3, 8, 8, 8, 11, 8, 29, 8, -6, 9, -1, 9, 1, 9, 6, 9,
    -15, 10, -4, 10, 4, 10, 15, 10, -8, 11, -2, 11, 0, 11, 2, 11, 8, 11, 19, 12,
    -19, 13, -4, 13, 4, 13, 0, 14, -10, 15, 10, 15, -5, 17, 5, 17, 25, 17, -25, 18,
    0, 18, -12, 19, 13, 19, -6, 22, 6, 22, 0, 23, -17, 25, 18, 25, -8, 29, 8, 29,
    0, 31, 0, 0, 0, 0, -6, -22, 6, -22, -13, -19, 12, -19, 0, -18, -5, -17, 5, -17,
    -10, -15, 10, -15, 0, -14, -4, -13, 4, -13, 19, -13, -19, -12, -8, -11, -2, -11, 0, -11,
    2, -11, 8, -11, -15, -10, -4, -10, 4, -10, 15, -10, -6, -9, -1, -9, 1, -9, 6, -9,
    -11, -8, -8, -8, -3, -8, 0, -8, 3, -8, 8, -8, 11, -8, -5, -7, -2, -7, 0, -7,
    2, -7, 5, -7, -22, -6, -9, -6, -6, -6, -3, -6, -1, -6, 1, -6, 3, -6, 6, -6,
    9, -6, 22, -6, -17, -5, -7, -5, -4, -5, -2, -5, -1, -5, 0, -5, 1, -5, 2, -5,
    4, -5, 7, -5, 17, -5, -13, -4, -10, -4, -5, -4, -3, -4, -2, -4, -1, -4, 0, -4,
    1, -4, 2, -4, 3, -4, 5, -4, 10, -4, 13, -4, -8, -3, -6, -3, -4, -3, -3, -3,
    -2, -3, -1, -3, 0, -3, 1, -3, 2, -3, 3, -3, 4, -3, 6, -3, 8, -3, -11, -2,
    -7, -2, -5, -2, -4, -2, -3, -2, -2, -2, -1, -2, 0, -2, 1, -2, 2, -2, 3, -2,
    4, -2, 5, -2, 7, -2, 11, -2, -9, -1, -6, -1, -5, -1, -4, -1, -3, -1, -2, -1,
    -1, -1, 0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 9, -1, -23, 0,
    -18, 0, -14, 0, -11, 0, -7, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0, 0, -23,
    1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 7, 0, 11, 0, 14, 0, 18, 0, 23, 0,
    -9, 1, -6, 1, -5, 1, -4, 1, -3, 1, -2, 1, -1, 1, 0, 1, 1, 1, 2, 1,
    3, 1, 4, 1, 5, 1, 6, 1, 9, 1, -11, 2, -7, 2, -5, 2, -4, 2, -3, 2,
    -2, 2, -1, 2, 0, 2, 1, 2, 2, 2, 3, 2, 4, 2, 5, 2, 7, 2, 11, 2,
    -8, 3, -6, 3, -4, 3, -3, 3, -2, 3, -1, 3, 0, 3, 1, 3, 2, 3, 3, 3,
    4, 3, 6, 3, 8, 3, -13, 4, -10, 4, -5, 4, -3, 4, -2, 4, -1, 4, 0, 4,
    1, 4, 2, 4, 3, 4, 5, 4, 10, 4, 13, 4, -17, 5, -7, 5, -4, 5, -2, 5,
    -1, 5, 0, 5, 1, 5, 2, 5, 4, 5, 7, 5, 17, 5, -22, 6, -9, 6, -6, 6,
    -3, 6, -1, 6, 1, 6, 3, 6, 6, 6, 9, 6, 22, 6, -5, 7, -2, 7, 0, 7,
    2, 7, 5, 7, -11, 8, -8, 8, -3, 8, 0, 8, 3, 8, 8, 8, 11, 8, -6, 9,
    -1, 9, 1, 9, 6, 9, -15, 10, -4, 10, 4, 10, 15, 10, -8, 11, -2, 11, 0, 11,
    2, 11, 8, 11, 19, 12, -19, 13, -4, 13, 4, 13, 0, 14, -10, 15, 10, 15, -5, 17,
    5, 17, 0, 18, -12, 19, 13, 19, -6, 22, 6, 22, 0, 23, 0, 0,
];


/// `enum GlyphEdge`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GlyphEdge {
    LeftEdge,
    TopEdge,
    RightEdge,
    BottomEdge,
    NoEdge,
}

/// `enum GlyphDir`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GlyphDir {
    Left,
    Up,
    Right,
    Down,
    NoDir,
}

/// `which_edge()`.
fn which_edge(x: i32, y: i32, edge_size: i32) -> GlyphEdge {
    let edge_max = edge_size - 1;
    if y == 0 {
        GlyphEdge::BottomEdge
    } else if y == edge_max {
        GlyphEdge::TopEdge
    } else if x == 0 {
        GlyphEdge::LeftEdge
    } else if x == edge_max {
        GlyphEdge::RightEdge
    } else {
        GlyphEdge::NoEdge
    }
}

/// `which_direction()`.
fn which_direction(edge0: GlyphEdge, edge1: GlyphEdge) -> GlyphDir {
    use GlyphEdge::*;
    if (edge0 == LeftEdge && edge1 == RightEdge)
        || (edge1 == LeftEdge && edge0 == RightEdge)
        || (edge0 == BottomEdge && edge1 != TopEdge)
        || (edge1 == BottomEdge && edge0 != TopEdge)
    {
        GlyphDir::Up
    } else if (edge0 == TopEdge && edge1 != BottomEdge)
        || (edge1 == TopEdge && edge0 != BottomEdge)
    {
        GlyphDir::Down
    } else if (edge0 == LeftEdge && edge1 != RightEdge)
        || (edge1 == LeftEdge && edge0 != RightEdge)
    {
        GlyphDir::Left
    } else if (edge0 == TopEdge && edge1 == BottomEdge)
        || (edge1 == TopEdge && edge0 == BottomEdge)
        || (edge0 == RightEdge && edge1 != LeftEdge)
        || (edge1 == RightEdge && edge0 != LeftEdge)
    {
        GlyphDir::Right
    } else {
        GlyphDir::NoDir
    }
}

/// `interp_point()`.
fn interp_point(x0: i32, y0: i32, x1: i32, y1: i32, pos: i32, npoints: i32) -> [i8; 2] {
    let mut points = [0i8; 2];
    if npoints != 0 {
        points[0] = ((x0 * pos + x1 * (npoints - pos) + (npoints >> 1)) / npoints) as i8;
        points[1] = ((y0 * pos + y1 * (npoints - pos) + (npoints >> 1)) / npoints) as i8;
    } else {
        points[0] = x0 as i8;
        points[1] = y0 as i8;
    }
    points
}

/// `make_glyphs()`.
fn make_glyphs(
    pglyphs: &mut [[i8; 64]],
    xvec: &[i8; GLYPH_COORD_VECT_SIZE],
    yvec: &[i8; GLYPH_COORD_VECT_SIZE],
    side_length: i32,
) {
    let glyph_size = (side_length * side_length) as usize;
    let mut gi = 0usize;
    for i in 0..GLYPH_COORD_VECT_SIZE {
        let x0 = i32::from(xvec[i]);
        let y0 = i32::from(yvec[i]);
        let edge0 = which_edge(x0, y0, side_length);
        for j in 0..GLYPH_COORD_VECT_SIZE {
            let x1 = i32::from(xvec[j]);
            let y1 = i32::from(yvec[j]);
            let edge1 = which_edge(x1, y1, side_length);
            let dir = which_direction(edge0, edge1);
            let npoints = (x1 - x0).abs().max((y1 - y0).abs());
            if gi >= pglyphs.len() {
                return;
            }
            let glyph = &mut pglyphs[gi];
            for ipoint in 0..=npoints {
                let point = interp_point(x0, y0, x1, y1, ipoint, npoints);
                let (px, py) = (i32::from(point[0]), i32::from(point[1]));
                let put = |glyph: &mut [i8; 64], row: i32, col: i32| {
                    let idx = col + row * side_length;
                    if idx >= 0 && (idx as usize) < glyph_size {
                        glyph[idx as usize] = 1;
                    }
                };
                match dir {
                    GlyphDir::Up => {
                        let mut irow = py;
                        while irow >= 0 {
                            put(glyph, irow, px);
                            irow -= 1;
                        }
                    }
                    GlyphDir::Down => {
                        let mut irow = py;
                        while irow < side_length {
                            put(glyph, irow, px);
                            irow += 1;
                        }
                    }
                    GlyphDir::Left => {
                        let mut icol = px;
                        while icol >= 0 {
                            put(glyph, py, icol);
                            icol -= 1;
                        }
                    }
                    GlyphDir::Right => {
                        let mut icol = px;
                        while icol < side_length {
                            put(glyph, py, icol);
                            icol += 1;
                        }
                    }
                    GlyphDir::NoDir => {}
                }
            }
            gi += 1;
        }
    }
}

/// `make_glyphs()` for the 4x4 table (`[i8; 16]` glyphs).
fn make_glyphs4(pglyphs: &mut [[i8; 16]], xvec: &[i8; 16], yvec: &[i8; 16], side_length: i32) {
    let glyph_size = (side_length * side_length) as usize;
    let mut gi = 0usize;
    for i in 0..GLYPH_COORD_VECT_SIZE {
        let x0 = i32::from(xvec[i]);
        let y0 = i32::from(yvec[i]);
        let edge0 = which_edge(x0, y0, side_length);
        for j in 0..GLYPH_COORD_VECT_SIZE {
            let x1 = i32::from(xvec[j]);
            let y1 = i32::from(yvec[j]);
            let edge1 = which_edge(x1, y1, side_length);
            let dir = which_direction(edge0, edge1);
            let npoints = (x1 - x0).abs().max((y1 - y0).abs());
            if gi >= pglyphs.len() {
                return;
            }
            let glyph = &mut pglyphs[gi];
            for ipoint in 0..=npoints {
                let point = interp_point(x0, y0, x1, y1, ipoint, npoints);
                let (px, py) = (i32::from(point[0]), i32::from(point[1]));
                let mut put = |glyph: &mut [i8; 16], row: i32, col: i32| {
                    let idx = col + row * side_length;
                    if idx >= 0 && (idx as usize) < glyph_size {
                        glyph[idx as usize] = 1;
                    }
                };
                match dir {
                    GlyphDir::Up => {
                        let mut irow = py;
                        while irow >= 0 {
                            put(glyph, irow, px);
                            irow -= 1;
                        }
                    }
                    GlyphDir::Down => {
                        let mut irow = py;
                        while irow < side_length {
                            put(glyph, irow, px);
                            irow += 1;
                        }
                    }
                    GlyphDir::Left => {
                        let mut icol = px;
                        while icol >= 0 {
                            put(glyph, py, icol);
                            icol -= 1;
                        }
                    }
                    GlyphDir::Right => {
                        let mut icol = px;
                        while icol < side_length {
                            put(glyph, py, icol);
                            icol += 1;
                        }
                    }
                    GlyphDir::NoDir => {}
                }
            }
            gi += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// ByteReader - `GetByteContext` / bytestream2
// ---------------------------------------------------------------------------

/// `GetByteContext`. `pos` may run past the end on unchecked reads (like the
/// C pointer); reads there return the packet-padding zeros.
#[derive(Default, Clone)]
struct ByteReader {
    buf: Vec<u8>,
    pos: usize,
}

impl ByteReader {
    fn init(&mut self, data: &[u8]) {
        self.buf.clear();
        self.buf.extend_from_slice(data);
        self.pos = 0;
    }

    /// `bytestream2_init` over a sub-slice of another reader, copying.
    fn init_sub(&mut self, other: &ByteReader, size: usize) {
        let end = other.pos.saturating_add(size).min(other.buf.len());
        let start = other.pos.min(other.buf.len());
        self.buf.clear();
        self.buf.extend_from_slice(&other.buf[start..end]);
        self.pos = 0;
    }

    /// `bytestream2_get_bytes_left` (`buffer_end - buffer`, never negative
    /// after the checked skip/seek of the C API).
    fn bytes_left(&self) -> i32 {
        self.buf.len().saturating_sub(self.pos) as i32
    }

    /// `bytestream2_tell`.
    fn tell(&self) -> usize {
        self.pos
    }

    /// `bytestream2_seek(p, offset, SEEK_SET)`: clamps to the buffer.
    fn seek(&mut self, offset: usize) {
        self.pos = offset.min(self.buf.len());
    }

    /// `bytestream2_skip`: advances at most to the end.
    fn skip(&mut self, size: usize) {
        self.pos = self.pos.saturating_add(size).min(self.buf.len());
    }

    /// `bytestream2_skipu`: unchecked advance.
    fn skipu(&mut self, size: usize) {
        self.pos = self.pos.saturating_add(size);
    }

    /// `bytestream2_peek_byte`.
    fn peek_byte(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }

    /// `bytestream2_get_byte`: 0 (without advancing) when exhausted.
    fn get_byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let v = self.buf[self.pos];
            self.pos += 1;
            v
        } else {
            0
        }
    }

    /// `bytestream2_get_byteu`: unchecked.
    fn get_byteu(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        v
    }

    /// `bytestream2_get_le16`.
    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            return 0;
        }
        u16::from(self.get_byteu()) | (u16::from(self.get_byteu()) << 8)
    }

    /// `bytestream2_get_le16u`.
    fn get_le16u(&mut self) -> u16 {
        u16::from(self.get_byteu()) | (u16::from(self.get_byteu()) << 8)
    }

    /// `bytestream2_get_le32u`.
    fn get_le32u(&mut self) -> u32 {
        u32::from(self.get_le16u()) | (u32::from(self.get_le16u()) << 16)
    }

    /// `bytestream2_get_be16`.
    fn get_be16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            return 0;
        }
        (u16::from(self.get_byteu()) << 8) | u16::from(self.get_byteu())
    }

    /// `bytestream2_get_be24u`.
    fn get_be24u(&mut self) -> u32 {
        (u32::from(self.get_byteu()) << 16)
            | (u32::from(self.get_byteu()) << 8)
            | u32::from(self.get_byteu())
    }

    /// `bytestream2_get_be32u`.
    fn get_be32u(&mut self) -> u32 {
        (u32::from(self.get_byteu()) << 24)
            | (u32::from(self.get_byteu()) << 16)
            | (u32::from(self.get_byteu()) << 8)
            | u32::from(self.get_byteu())
    }

    /// `bytestream2_get_bufferu`: copies n bytes (padding zeros past the
    /// end), advancing n.
    fn get_bufferu(&mut self, dst: &mut [u8], n: usize) {
        for d in dst.iter_mut().take(n) {
            *d = self.get_byteu();
        }
    }

    /// `bytestream2_get_buffer`: copies min(n, left), returns copied.
    fn get_buffer(&mut self, dst: &mut [u8], n: usize) -> usize {
        let copied = n.min(self.bytes_left().max(0) as usize);
        for d in dst.iter_mut().take(copied) {
            *d = self.get_byteu();
        }
        copied
    }
}

// ---------------------------------------------------------------------------
// Decoder context
// ---------------------------------------------------------------------------

fn rd_u16(buf: &[u8], idx: usize) -> u16 {
    match (buf.get(idx * 2), buf.get(idx * 2 + 1)) {
        (Some(a), Some(b)) => u16::from_le_bytes([*a, *b]),
        _ => 0,
    }
}

fn wr_u16(buf: &mut [u8], idx: usize, v: u16) {
    if idx * 2 + 1 < buf.len() {
        let b = v.to_le_bytes();
        buf[idx * 2] = b[0];
        buf[idx * 2 + 1] = b[1];
    }
}

/// `av_clip_uint8`.
#[inline]
fn av_clip_uint8(a: i32) -> i32 {
    a.clamp(0, 255)
}

/// `av_log2` for u32.
#[inline]
fn av_log2(v: u32) -> i32 {
    31 - v.leading_zeros() as i32
}

/// `FFALIGN` on int.
#[inline]
fn ffalign(x: i32, a: i32) -> i32 {
    (x.wrapping_add(a - 1)) & !(a - 1)
}

/// `MKBETAG`.
const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
}

/// The decoder.
pub struct SanmDecoder {
    gb: ByteReader,
    version: i32,
    subversion: i32,
    have_dimensions: i32,
    first_fob: i32,
    pal: [u32; PALETTE_SIZE],
    delta_pal: [i16; PALETTE_DELTA],
    shift_pal: [i16; PALETTE_DELTA],
    pitch: usize,
    width: i32,
    height: i32,
    aligned_width: i32,
    aligned_height: i32,
    prev_seq: i32,
    fbuf: Vec<u8>,
    frm0: Vec<u8>,
    frm1: Vec<u8>,
    frm2: Vec<u8>,
    stored_frame: Vec<u8>,
    stor_size: usize,
    rle_buf: Vec<u8>,
    codebook: [u16; 256],
    small_codebook: [u16; 4],
    p4x4glyphs: Vec<[i8; 16]>,
    p8x8glyphs: Vec<[i8; 64]>,
    c47itbl: Vec<u8>,
    c23lut: [u8; 256],
    c4tbl: Vec<[u8; 16]>,
    c4param: u16,
    c47cb: [u8; 4],
    c45tbl1: Vec<u8>,
    c45tbl2: Vec<u8>,
    frame_flags: i32,
    pict_type: i32,
    out_frame: Option<AVFrame>,
    queue: VecDeque<AVFrame>,
    opened: bool,
    flushed: bool,
}

impl Default for SanmDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SanmDecoder {
    #[must_use]
    pub fn new() -> Self {
        let mut p4x4glyphs = vec![[0i8; 16]; NGLYPHS];
        let p8x8glyphs = vec![[0i8; 64]; NGLYPHS];
        make_glyphs4(&mut p4x4glyphs, &GLYPH4_X, &GLYPH4_Y, 4);
        let mut s = Self {
            gb: ByteReader::default(),
            version: 1,
            subversion: 0,
            have_dimensions: 0,
            first_fob: 0,
            pal: [0; PALETTE_SIZE],
            delta_pal: [0; PALETTE_DELTA],
            shift_pal: [0; PALETTE_DELTA],
            pitch: 0,
            width: 0,
            height: 0,
            aligned_width: 0,
            aligned_height: 0,
            prev_seq: 0,
            fbuf: Vec::new(),
            frm0: Vec::new(),
            frm1: Vec::new(),
            frm2: Vec::new(),
            stored_frame: Vec::new(),
            stor_size: 0,
            rle_buf: Vec::new(),
            codebook: [0; 256],
            small_codebook: [0; 4],
            p4x4glyphs,
            p8x8glyphs,
            c47itbl: vec![0; 0x10000],
            c23lut: [0; 256],
            c4tbl: vec![[0u8; 16]; 2 * 256],
            c4param: 0xffff,
            c47cb: [0; 4],
            c45tbl1: vec![0; 0x300],
            c45tbl2: vec![0; 0x8000],
            frame_flags: 0,
            pict_type: 0,
            out_frame: None,
            queue: VecDeque::new(),
            opened: false,
            flushed: false,
        };
        make_glyphs(&mut s.p8x8glyphs, &GLYPH8_X, &GLYPH8_Y, 8);
        s
    }

    /// `init_sizes()`.
    fn init_sizes(&mut self, width: i32, height: i32) {
        self.width = width;
        self.height = height;
        self.aligned_width = ffalign(width, 8);
        self.aligned_height = ffalign(height, 8);
        self.pitch = width.max(0) as usize;
    }

    /// `npixels` (`width * height`).
    fn npixels(&self) -> usize {
        (self.width * self.height).max(0) as usize
    }

    /// `buf_size`.
    fn buf_size(&self) -> usize {
        (self.aligned_width * self.aligned_height).max(0) as usize * 2
    }

    fn alloc_zeroed(v: &mut Vec<u8>, size: usize) {
        if v.len() < size {
            v.resize(size, 0);
        }
    }

    /// `init_buffers()`. Allocations cannot fail in Rust.
    fn init_buffers(&mut self) {
        let size = self.buf_size();
        Self::alloc_zeroed(&mut self.fbuf, size);
        Self::alloc_zeroed(&mut self.frm0, size);
        Self::alloc_zeroed(&mut self.frm1, size);
        Self::alloc_zeroed(&mut self.frm2, size);
        if self.version == 0 {
            Self::alloc_zeroed(&mut self.stored_frame, size);
            self.stor_size = 0;
        }
    }

    /// `rotate_bufs()`.
    fn rotate_bufs(&mut self, rotate_code: i32) {
        if rotate_code == 2 {
            std::mem::swap(&mut self.frm1, &mut self.frm2);
        }
        std::mem::swap(&mut self.frm2, &mut self.frm0);
    }

    // -----------------------------------------------------------------------
    // Tile generation (codec 4 / 33)
    // -----------------------------------------------------------------------

    /// `codec33_gen_tiles()`.
    fn codec33_gen_tiles(&mut self, param1: i8) {
        let dst = &mut self.c4tbl[..256];
        let mut di = 0usize;
        let param1 = i32::from(param1);
        for i in 0..8 {
            for k in 0..8 {
                let j = i + param1;
                let l = k + param1;
                let pp = (j + l) >> 1;
                let n = (j + pp) >> 1;
                let m = (pp + l) >> 1;
                for v in [pp, pp, n, j, pp, pp, n, j, m, m, pp, j, l, l, m, pp] {
                    if di < 256 * 16 {
                        dst[di / 16][di % 16] = v as u8;
                        di += 1;
                    }
                }
            }
        }
        for i in 0..8 {
            for k in 0..8 {
                let j = i + param1;
                let l = k + param1;
                let n = (j + l) >> 1;
                let m = (l + n) >> 1;
                for _ in 0..4 {
                    for v in [j, n, m, l] {
                        if di < 256 * 16 {
                            dst[di / 16][di % 16] = v as u8;
                            di += 1;
                        }
                    }
                }
            }
        }
        for i in 0..8 {
            for k in 0..8 {
                let j = i + param1;
                let l = k + param1;
                let m = (j + l) >> 1;
                let n = (j + m) >> 1;
                let o = (l + m) >> 1;
                for v in [j, j, n, m, j, j, n, m, n, n, m, o, m, m, o, l] {
                    if di < 256 * 16 {
                        dst[di / 16][di % 16] = v as u8;
                        di += 1;
                    }
                }
            }
        }
        for i in 0..8 {
            for k in 0..8 {
                let j = i + param1;
                let l = k + param1;
                let m = (j + l) >> 1;
                let n = (l + m) >> 1;
                for _ in 0..4 {
                    for v in [j, m, n, l] {
                        if di < 256 * 16 {
                            dst[di / 16][di % 16] = v as u8;
                            di += 1;
                        }
                    }
                }
            }
        }
    }

    /// `codec4_gen_tiles()`.
    fn codec4_gen_tiles(&mut self, param1: u16) {
        let p1 = i32::from(param1);
        let dst = &mut self.c4tbl[..256];
        let mut di = 0usize;
        let mut push = |dst: &mut [[u8; 16]], di: &mut usize, v: [u8; 16]| {
            if *di < 256 {
                dst[*di] = v;
                *di += 1;
            }
        };
        for i in (1..16).step_by(2) {
            for k in 0..16 {
                let j = i + p1;
                let l = k + p1;
                let m = (j + l) / 2;
                let n = (j + m) / 2;
                let o = (l + m) / 2;
                if j == m || l == m {
                    push(
                        dst,
                        &mut di,
                        [l as u8, j as u8, l as u8, j as u8, j as u8, l as u8, j as u8, j as u8,
                         l as u8, j as u8, l as u8, j as u8, l as u8, l as u8, j as u8, l as u8],
                    );
                } else {
                    push(
                        dst,
                        &mut di,
                        [m as u8, m as u8, n as u8, j as u8, m as u8, m as u8, n as u8, j as u8,
                         o as u8, o as u8, m as u8, n as u8, l as u8, l as u8, o as u8, m as u8],
                    );
                }
            }
        }
        for i in (0..16).step_by(2) {
            for k in 0..16 {
                let j = i + p1;
                let l = k + p1;
                let m = (j + l) / 2;
                let n = (j + m) / 2;
                let o = (l + m) / 2;
                if m == j || m == l {
                    push(
                        dst,
                        &mut di,
                        [j as u8, j as u8, l as u8, j as u8, j as u8, j as u8, j as u8, l as u8,
                         l as u8, j as u8, l as u8, l as u8, j as u8, l as u8, j as u8, l as u8],
                    );
                } else {
                    push(
                        dst,
                        &mut di,
                        [j as u8, j as u8, n as u8, m as u8, j as u8, j as u8, n as u8, m as u8,
                         n as u8, n as u8, m as u8, o as u8, m as u8, m as u8, o as u8, l as u8],
                    );
                }
            }
        }
    }

    /// `codec4_load_tiles()`.
    fn codec4_load_tiles(&mut self, param2: u16, clr: u8) -> Result<(), i32> {
        let loop_n = u32::from(param2) * 8;
        if param2 > 256 || self.gb.bytes_left() < loop_n as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut dst = 0usize;
        for _ in 0..loop_n {
            let c = self.gb.get_byteu();
            if dst < 256 * 16 {
                self.c4tbl[256 + dst / 16][dst % 16] = (c >> 4).wrapping_add(clr);
                dst += 1;
            }
            if dst < 256 * 16 {
                self.c4tbl[256 + dst / 16][dst % 16] = (c & 0xf).wrapping_add(clr);
                dst += 1;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Old (ANM/SAN) codecs
    // -----------------------------------------------------------------------

    /// `rle_decode()`.
    fn rle_decode(&mut self, dst: &mut [u8], out_size: usize) -> Result<(), i32> {
        let mut left = out_size;
        let mut dpos = 0usize;
        while left > 0 {
            let opcode = self.gb.get_byte();
            let run_len = (i32::from(opcode) >> 1) as usize + 1;
            if run_len > left || self.gb.bytes_left() <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if opcode & 1 != 0 {
                let color = self.gb.get_byte();
                let n = run_len.min(dst.len().saturating_sub(dpos));
                for b in dst[dpos..dpos + n].iter_mut() {
                    *b = color;
                }
            } else {
                if self.gb.bytes_left() < run_len as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let n = run_len.min(dst.len().saturating_sub(dpos));
                self.gb.get_bufferu(&mut dst[dpos..dpos + n], n);
            }
            dpos += run_len;
            left -= run_len;
        }
        Ok(())
    }

    /// `blt_solid()`.
    fn blt_solid(
        dst: &mut [u8],
        src: &[u8],
        left: i32,
        top: i32,
        srcxoff: u16,
        srcyoff: u16,
        srcwidth: u16,
        srcheight: u16,
        srcpitch: u16,
        dstpitch: u16,
        dstheight: u16,
        size: i32,
    ) {
        let mut left = left;
        let mut top = top;
        let mut srcxoff = i32::from(srcxoff);
        let mut srcyoff = i32::from(srcyoff);
        let mut srcwidth = i32::from(srcwidth);
        let mut srcheight = i32::from(srcheight);
        let srcpitch = i32::from(srcpitch);
        let dstpitch = i32::from(dstpitch);
        let dstheight = i32::from(dstheight);
        let mut size = size;

        if srcwidth < 1 || srcheight < 1 || size < 1 {
            return;
        }
        if top < 0 {
            if -top >= srcheight {
                return;
            }
            srcyoff -= top;
            srcheight += top;
            size += srcpitch * top;
            top = 0;
        }
        if top + srcheight > dstheight {
            let clip = top + srcheight - dstheight;
            if clip >= srcheight {
                return;
            }
            srcheight -= clip;
        }
        if left < 0 {
            if -left >= srcwidth {
                return;
            }
            srcxoff -= left;
            srcwidth += left;
            size += left;
            left = 0;
        }
        if left + srcwidth > dstpitch {
            let clip = left + srcwidth - dstpitch;
            if clip >= srcwidth {
                return;
            }
            srcwidth -= clip;
        }
        let mut sp = (srcyoff as usize).saturating_mul(srcpitch as usize) + srcxoff.max(0) as usize;
        let mut dp = (top as usize).saturating_mul(dstpitch as usize) + left.max(0) as usize;
        while srcheight > 0 && size >= srcwidth {
            for j in 0..srcwidth as usize {
                let s = src.get(sp + j).copied().unwrap_or(0);
                if let Some(d) = dst.get_mut(dp + j) {
                    *d = s;
                }
            }
            sp = sp.saturating_add(srcpitch as usize);
            dp = dp.saturating_add(dstpitch as usize);
            size -= srcpitch;
            srcheight -= 1;
        }
        if size > 0 && size < srcwidth && srcheight > 0 {
            for j in 0..size as usize {
                let s = src.get(sp + j).copied().unwrap_or(0);
                if let Some(d) = dst.get_mut(dp + j) {
                    *d = s;
                }
            }
        }
    }

    /// `blt_mask()`.
    fn blt_mask(
        dst: &mut [u8],
        src: &[u8],
        left: i32,
        top: i32,
        srcxoff: u16,
        srcyoff: u16,
        srcwidth: u16,
        srcheight: u16,
        srcpitch: u16,
        dstpitch: u16,
        dstheight: u16,
        size: i32,
        skipcolor: u8,
    ) {
        let mut left = left;
        let mut top = top;
        let mut srcxoff = i32::from(srcxoff);
        let mut srcyoff = i32::from(srcyoff);
        let mut srcwidth = i32::from(srcwidth);
        let mut srcheight = i32::from(srcheight);
        let srcpitch = i32::from(srcpitch);
        let dstpitch = i32::from(dstpitch);
        let dstheight = i32::from(dstheight);
        let mut size = size;

        if srcwidth < 1 || srcheight < 1 || size < 1 {
            return;
        }
        if top < 0 {
            if -top >= srcheight {
                return;
            }
            srcyoff -= top;
            srcheight += top;
            size += srcpitch * top;
            top = 0;
        }
        if top + srcheight > dstheight {
            let clip = top + srcheight - dstheight;
            if clip >= srcheight {
                return;
            }
            srcheight -= clip;
        }
        if left < 0 {
            if -left >= srcwidth {
                return;
            }
            srcxoff -= left;
            srcwidth += left;
            size += left;
            left = 0;
        }
        if left + srcwidth > dstpitch {
            let clip = left + srcwidth - dstpitch;
            if clip >= srcwidth {
                return;
            }
            srcwidth -= clip;
        }
        let mut sp = (srcyoff as usize).saturating_mul(srcpitch as usize) + srcxoff.max(0) as usize;
        let mut dp = (top as usize).saturating_mul(dstpitch as usize) + left.max(0) as usize;
        for _ in 0..srcheight {
            if size <= 0 {
                break;
            }
            for j in 0..srcwidth as usize {
                if size <= 0 {
                    break;
                }
                let s = src.get(sp + j).copied().unwrap_or(0);
                if s != skipcolor {
                    if let Some(d) = dst.get_mut(dp + j) {
                        *d = s;
                    }
                }
                size -= 1;
            }
            sp = sp.saturating_add(srcpitch as usize);
            dp = dp.saturating_add(dstpitch as usize);
        }
    }

    /// `blt_ipol()`.
    #[allow(clippy::too_many_arguments)]
    fn blt_ipol(
        dst: &mut [u8],
        src1: &[u8],
        src2: &[u8],
        left: i32,
        top: i32,
        srcxoff: u16,
        srcyoff: u16,
        srcwidth: u16,
        srcheight: u16,
        srcpitch: u16,
        dstpitch: u16,
        dstheight: u16,
        size: i32,
        itbl: &[u8],
    ) {
        let mut left = left;
        let mut top = top;
        let mut srcxoff = i32::from(srcxoff);
        let mut srcyoff = i32::from(srcyoff);
        let mut srcwidth = i32::from(srcwidth);
        let mut srcheight = i32::from(srcheight);
        let srcpitch = i32::from(srcpitch);
        let dstpitch = i32::from(dstpitch);
        let dstheight = i32::from(dstheight);
        let mut size = size;

        if srcwidth < 1 || srcheight < 1 || size < 1 {
            return;
        }
        if top < 0 {
            if -top >= srcheight {
                return;
            }
            srcyoff -= top;
            srcheight += top;
            size += srcpitch * top;
            top = 0;
        }
        if top + srcheight > dstheight {
            let clip = top + srcheight - dstheight;
            if clip >= srcheight {
                return;
            }
            srcheight -= clip;
        }
        if left < 0 {
            if -left >= srcwidth {
                return;
            }
            srcxoff -= left;
            srcwidth += left;
            size += left;
            left = 0;
        }
        if left + srcwidth > dstpitch {
            let clip = left + srcwidth - dstpitch;
            if clip >= srcwidth {
                return;
            }
            srcwidth -= clip;
        }
        let mut p1 = (srcyoff as usize).saturating_mul(srcpitch as usize) + srcxoff.max(0) as usize;
        let mut p2 = p1;
        let mut dp = (top as usize).saturating_mul(dstpitch as usize) + left.max(0) as usize;
        for _ in 0..srcheight {
            if size <= 0 {
                break;
            }
            for j in 0..srcwidth as usize {
                if size <= 0 {
                    break;
                }
                let a = src1.get(p1 + j).copied().unwrap_or(0);
                let b = src2.get(p2 + j).copied().unwrap_or(0);
                let idx = ((a as usize) << 8) | b as usize;
                if let Some(d) = dst.get_mut(dp + j) {
                    *d = itbl.get(idx).copied().unwrap_or(0);
                }
                size -= 1;
            }
            p1 = p1.saturating_add(srcpitch as usize);
            p2 = p2.saturating_add(srcpitch as usize);
            dp = dp.saturating_add(dstpitch as usize);
        }
    }
}

impl SanmDecoder {
    /// `old_codec4()` (codecs 4, 5, 33, 34).
    fn old_codec4(
        &mut self,
        top: i32,
        left: i32,
        w: i32,
        h: i32,
        param: u8,
        param2: u16,
        mut codec: i32,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch;

        if self.c4param != u16::from(param) {
            if codec > 32 {
                self.codec33_gen_tiles(param as i8);
            } else {
                self.codec4_gen_tiles(u16::from(param));
            }
            self.c4param = u16::from(param);
        }
        if param2 > 0 {
            self.codec4_load_tiles(param2, param)?;
        }

        if codec > 32 {
            codec -= 29;
        }

        let mut j = 0;
        while j < w {
            let mut mask: u8 = 0;
            let mut bits: i32 = 0;
            let x = left + j;
            let mut i = 0;
            while i < h {
                let y = top + i;
                let bit: u8;
                if param2 > 0 {
                    if bits == 0 {
                        if self.gb.bytes_left() < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        mask = self.gb.get_byteu();
                        bits = 8;
                    }
                    bit = u8::from(mask & 0x80 != 0);
                    mask <<= 1;
                    bits -= 1;
                } else {
                    bit = 0;
                }

                if self.gb.bytes_left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let idx = self.gb.get_byteu();
                if bit == 0 && idx == 0x80 && codec != 5 {
                    i += 4;
                    continue;
                }
                if y >= my || y + 4 < 0 || x + 4 < 0 || x >= mx {
                    i += 4;
                    continue;
                }
                let gs: [u8; 16] = self.c4tbl[bit as usize * 256 + idx as usize];
                if y >= 0 && x >= 0 && y + 4 < my && x + 4 < mx {
                    for k in 0..4usize {
                        for l in 0..4usize {
                            let yo = (y + k as i32) as usize;
                            let xo = (x) as usize + l;
                            let off = yo * p + xo;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = gs[k * 4 + l];
                            }
                        }
                    }
                } else {
                    for k in 0..4usize {
                        for l in 0..4usize {
                            let yo = y + k as i32;
                            let xo = x + l as i32;
                            if yo >= 0 && yo < my && xo >= 0 && xo < mx {
                                let off = yo as usize * p + xo as usize;
                                if off < self.fbuf.len() {
                                    self.fbuf[off] = gs[k * 4 + l];
                                }
                            }
                        }
                    }
                }
                i += 4;
            }
            j += 4;
        }
        Ok(())
    }

    /// `old_codec23()`.
    fn old_codec23(
        &mut self,
        top: i32,
        left: i32,
        width: i32,
        height: i32,
        param: u8,
        param2: u16,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch;
        let mut lut = [0u8; 256];
        let mut height = height;
        let mut top = top;

        if self.subversion < 2 {
            // Rebel Assault 1: constant offset + 0xd0
            for i in 0..256 {
                lut[i] = (i as u8).wrapping_add(param).wrapping_add(0xd0);
            }
        } else if param2 == 256 {
            if self.gb.bytes_left() < 256 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut tmp = [0u8; 256];
            self.gb.get_bufferu(&mut tmp, 256);
            self.c23lut = tmp;
            lut = tmp;
        } else if param2 < 256 {
            for i in 0..256 {
                lut[i] = (i as u8).wrapping_add(param2 as u8);
            }
        } else {
            lut = self.c23lut;
        }
        if self.gb.bytes_left() < 1 {
            return Ok(()); // some c23 frames just set up the LUT
        }
        if top + height < 0 || top >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        if top < 0 {
            let mut y = -top;
            while y > 0 && self.gb.bytes_left() > 1 {
                let ls = self.gb.get_le16u() as usize;
                if (self.gb.bytes_left() as usize) < ls {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.gb.skip(ls);
                y -= 1;
            }
            height += top;
            top = 0;
        }
        let mut y = top;
        while self.gb.bytes_left() > 1 && height > 0 && y < my {
            let mut ls = self.gb.get_le16u() as i32;
            let mut sk = 1;
            let mut pc = left;
            while self.gb.bytes_left() > 0 && ls > 0 && pc <= width + left {
                let mut j = i32::from(self.gb.get_byteu());
                ls -= 1;
                if sk == 0 {
                    while j > 0 {
                        if pc >= 0 && pc < mx {
                            let off = y as usize * p + pc as usize;
                            if off < self.fbuf.len() {
                                let c = self.fbuf[off];
                                self.fbuf[off] = lut[c as usize];
                            }
                        }
                        if pc < mx {
                            pc += 1;
                        }
                        j -= 1;
                    }
                } else if pc < mx {
                    pc += j;
                }
                sk ^= 1;
            }
            height -= 1;
            y += 1;
        }
        Ok(())
    }

    /// `old_codec21()`.
    fn old_codec21(&mut self, top: i32, left: i32, width: i32, height: i32) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch;
        let mut height = height;

        if top + height < 0 || top >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        let mut y = top;
        while self.gb.bytes_left() > 2 && height > 0 && y < my {
            let mut ls = i32::from(self.gb.get_le16u());
            if y < 0 {
                if ls as i32 >= self.gb.bytes_left() {
                    return Ok(());
                }
                self.gb.skip(ls as usize);
                height -= 1;
                y += 1;
                continue;
            }
            let mut sk = 1;
            let mut pc = left;
            while self.gb.bytes_left() > 1 && ls > 1 && pc <= width + left {
                let mut j = i32::from(self.gb.get_le16u());
                ls -= 2;
                if sk != 0 {
                    if pc < mx {
                        pc += j;
                    }
                } else {
                    while self.gb.bytes_left() > 0 && ls > 0 && j >= 0 {
                        let c = self.gb.get_byteu();
                        if pc >= 0 && pc < mx {
                            let off = y as usize * p + pc as usize;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = c;
                            }
                        }
                        ls -= 1;
                        j -= 1;
                        if pc < mx {
                            pc += 1;
                        }
                    }
                }
                sk ^= 1;
            }
            height -= 1;
            y += 1;
        }
        Ok(())
    }

    /// `old_codec1()` (codecs 1 and 3).
    fn old_codec1(
        &mut self,
        top: i32,
        left: i32,
        width: i32,
        height: i32,
        opaque: bool,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch;
        let mut height = height;
        let mut top = top;

        if top + height < 0 || top >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        if top < 0 {
            let mut y = -top;
            while y > 0 && self.gb.bytes_left() > 1 {
                let dlen = self.gb.get_le16u() as usize;
                if (self.gb.bytes_left() as usize) <= dlen {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.gb.skip(dlen);
                y -= 1;
            }
            height += top;
            top = 0;
        }
        let mut y = top;
        while self.gb.bytes_left() > 1 && height > 0 && y < my {
            let mut dlen = i32::from(self.gb.get_le16u());
            let mut x = left;
            while self.gb.bytes_left() > 1 && dlen != 0 {
                let code = self.gb.get_byteu();
                dlen -= 1;
                let flag = code & 1;
                let mut code = i32::from((code >> 1) + 1);
                if flag != 0 {
                    let c = self.gb.get_byteu();
                    dlen -= 1;
                    if x >= mx {
                        continue;
                    }
                    if x < 0 {
                        let dff = (-x).min(code);
                        code -= dff;
                        x += dff;
                    }
                    if x + code >= mx {
                        code = mx - x;
                    }
                    if code < 1 {
                        continue;
                    }
                    let mut j = 0;
                    while j < code && (c != 0 || opaque) {
                        let off = y as usize * p + (x + j) as usize;
                        if off < self.fbuf.len() {
                            self.fbuf[off] = c;
                        }
                        j += 1;
                    }
                    x += code;
                } else {
                    if (self.gb.bytes_left() as i32) < code {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..code {
                        let c = self.gb.get_byteu();
                        if x >= 0 && x < mx && (c != 0 || opaque) {
                            let off = y as usize * p + x as usize;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = c;
                            }
                        }
                        if x < mx {
                            x += 1;
                        }
                    }
                    dlen -= code;
                }
            }
            height -= 1;
            y += 1;
        }
        Ok(())
    }

    /// `old_codec31()` (codecs 31 and 32).
    fn old_codec31(
        &mut self,
        top: i32,
        left: i32,
        width: i32,
        height: i32,
        p1: i32,
        opaque: bool,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch;
        let mut height = height;
        let mut top = top;

        if top + height < 0 || top >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        if top < 0 {
            let mut y = -top;
            while y > 0 && self.gb.bytes_left() > 1 {
                let dlen = self.gb.get_le16u() as usize;
                if (self.gb.bytes_left() as usize) <= dlen {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.gb.skip(dlen);
                y -= 1;
            }
            height += top;
            top = 0;
        }
        let mut y = top;
        while self.gb.bytes_left() > 1 && height > 0 && y < my {
            let mut dlen = i32::from(self.gb.get_le16u());
            let mut x = left;
            while self.gb.bytes_left() > 1 && dlen != 0 {
                let code = self.gb.get_byteu();
                dlen -= 1;
                let flag = code & 1;
                let code = i32::from((code >> 1) + 1);
                if flag != 0 {
                    let c = self.gb.get_byteu();
                    dlen -= 1;
                    for _ in 0..code {
                        if (opaque || (c & 0xf) != 0) && x >= 0 && x < mx {
                            let off = y as usize * p + x as usize;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = (p1 + i32::from(c & 0xf)) as u8;
                            }
                        }
                        if x < mx {
                            x += 1;
                        }
                        if (opaque || (c >> 4) != 0) && x >= 0 && x < mx {
                            let off = y as usize * p + x as usize;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = (p1 + i32::from(c >> 4)) as u8;
                            }
                        }
                        if x < mx {
                            x += 1;
                        }
                    }
                } else {
                    if (self.gb.bytes_left() as i32) < code {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..code {
                        let c = self.gb.get_byteu();
                        if (opaque || (c & 0xf) != 0) && x >= 0 && x < mx {
                            let off = y as usize * p + x as usize;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = (p1 + i32::from(c & 0xf)) as u8;
                            }
                        }
                        if x < mx {
                            x += 1;
                        }
                        if (opaque || (c >> 4) != 0) && x >= 0 && x < mx {
                            let off = y as usize * p + x as usize;
                            if off < self.fbuf.len() {
                                self.fbuf[off] = (p1 + i32::from(c >> 4)) as u8;
                            }
                        }
                        if x < mx {
                            x += 1;
                        }
                    }
                    dlen -= code;
                }
            }
            height -= 1;
            y += 1;
        }
        Ok(())
    }

    /// `old_codec2()`.
    fn old_codec2(&mut self, top: i32, left: i32, _width: i32, _height: i32) {
        let mut xpos = left as i16;
        let mut ypos = top as i16;
        while self.gb.bytes_left() > 3 {
            xpos = xpos.wrapping_add(self.gb.get_le16u() as i16);
            ypos = ypos.wrapping_add(self.gb.get_byteu() as i16);
            let col = self.gb.get_byteu();
            if xpos >= 0 && ypos >= 0 && (xpos as i32) < self.width && (ypos as i32) < self.height {
                let off = xpos as usize + ypos as usize * self.pitch;
                if off < self.fbuf.len() {
                    self.fbuf[off] = col;
                }
            }
        }
    }

    /// `old_codec20()`.
    fn old_codec20(&mut self, top: i32, left: i32, w: i32, h: i32) -> Result<(), i32> {
        let size = (w * h).min(self.gb.bytes_left()).max(0);
        let src_start = self.gb.pos.min(self.gb.buf.len());
        // Split the two fields of self for the call.
        let src = &self.gb.buf[src_start..];
        Self::blt_solid(
            &mut self.fbuf,
            src,
            left,
            top,
            0,
            0,
            w as u16,
            h as u16,
            w as u16,
            self.pitch as u16,
            self.height as u16,
            size,
        );
        Ok(())
    }
}

/// Copy a square block with independent strides; out-of-range source bytes
/// read as 0 and out-of-range destinations are dropped (C trusts padding).
fn copy_block_sq(
    dst: &mut [u8],
    doff: usize,
    src: &[u8],
    soff: isize,
    dst_stride: usize,
    src_stride: usize,
    len: usize,
) {
    for k in 0..len {
        for l in 0..len {
            let s = if soff >= 0 {
                src.get(soff as usize + k * src_stride + l).copied().unwrap_or(0)
            } else {
                0
            };
            if let Some(d) = dst.get_mut(doff + k * dst_stride + l) {
                *d = s;
            }
        }
    }
}

impl SanmDecoder {
    /// `old_codec37()`.
    fn old_codec37(&mut self, top: i32, left: i32, width: i32, height: i32) -> Result<(), i32> {
        let mut width = ffalign(width, 4);
        if width > self.aligned_width {
            return Err(AVERROR_INVALIDDATA);
        }
        if ffalign(height, 4) > self.aligned_height {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.gb.bytes_left() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compr = i32::from(self.gb.get_byteu());
        let mvoff = i32::from(self.gb.get_byteu());
        let seq = i32::from(self.gb.get_le16u());
        let mut decoded_size = self.gb.get_le32u() as i32;
        self.gb.skip(4);
        let flags = i32::from(self.gb.get_byteu());
        self.gb.skip(3);

        if decoded_size > height * width {
            decoded_size = height * width;
        }
        if (seq & 1 != 0 || flags & 1 == 0) && (compr != 0 && compr != 2) {
            std::mem::swap(&mut self.frm0, &mut self.frm2);
        }
        if mvoff > 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        if compr == 2 {
            let mut tmp = vec![0u8; decoded_size.max(0) as usize];
            self.rle_decode(&mut tmp, decoded_size.max(0) as usize)?;
            for (i, v) in tmp.iter().enumerate() {
                if i < self.frm0.len() {
                    self.frm0[i] = *v;
                }
            }
            self.frm2.fill(0);
        } else {
        {
            let gb = &mut self.gb;
            let dst = &mut self.frm0;
            let prev = &self.frm2;
            match compr {
                0 => {
                    if gb.bytes_left() < width * height {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 0..(width * height) as usize {
                        let b = gb.get_byteu();
                        if i < dst.len() {
                            dst[i] = b;
                        }
                    }
                    self.frm2.fill(0);
                }
                1 => {
                    let mut run = 0i32;
                    let mut len: i32 = -1;
                    let mut code = 0u8;
                    let mut j = 0;
                    while j < height {
                        let mut i = 0;
                        while i < width {
                            let mut skip = 0i32;
                            if len < 0 {
                                if gb.bytes_left() < 1 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                code = gb.get_byte();
                                len = i32::from(code >> 1);
                                run = i32::from(code & 1);
                                skip = 0;
                            } else {
                                skip = run;
                            }
                            if skip == 0 {
                                if gb.bytes_left() < 1 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                code = gb.get_byte();
                                if code == 0xff {
                                    len -= 1;
                                    for k in 0..4usize {
                                        for l in 0..4usize {
                                            if len < 0 {
                                                if gb.bytes_left() < 1 {
                                                    return Err(AVERROR_INVALIDDATA);
                                                }
                                                code = gb.get_byte();
                                                len = i32::from(code >> 1);
                                                run = i32::from(code & 1);
                                                if run != 0 {
                                                    if gb.bytes_left() < 1 {
                                                        return Err(AVERROR_INVALIDDATA);
                                                    }
                                                    code = gb.get_byte();
                                                }
                                            }
                                            if run == 0 {
                                                if gb.bytes_left() < 1 {
                                                    return Err(AVERROR_INVALIDDATA);
                                                }
                                                code = gb.get_byte();
                                            }
                                            let off = i as usize + k * width as usize + l;
                                            let row = j as usize;
                                            let idx = row * width as usize + off;
                                            if idx < dst.len() {
                                                dst[idx] = code;
                                            }
                                            len -= 1;
                                        }
                                    }
                                    i += 4;
                                    continue;
                                }
                            }
                            // 4x4 block copy from prev with MV
                            let mvi = (mvoff as usize * 256 + code as usize) * 2;
                            let mx = i32::from(C37_MV[mvi]);
                            let my = i32::from(C37_MV[mvi + 1]);
                            Self::codec37_mv(
                                dst,
                                (j as usize) * width as usize + i as usize,
                                prev,
                                j as isize * width as isize
                                    + i as isize
                                    + mx as isize
                                    + my as isize * width as isize,
                                height,
                                width,
                                i + mx,
                                j + my,
                            );
                            len -= 1;
                            i += 4;
                        }
                        j += 4;
                    }
                }
                2 => {}
                3 | 4 => {
                    let mut skip_run = 0i32;
                    let mut j = 0;
                    while j < height {
                        let mut i = 0;
                        while i < width {
                            if skip_run != 0 {
                                skip_run -= 1;
                                copy_block_sq(
                                    dst,
                                    j as usize * width as usize + i as usize,
                                    prev,
                                    (j as usize * width as usize + i as usize) as isize,
                                    width as usize,
                                    width as usize,
                                    4,
                                );
                                i += 4;
                                continue;
                            }
                            if gb.bytes_left() < 1 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let mut code = i32::from(gb.get_byteu());
                            if code == 0xFF {
                                if gb.bytes_left() < 16 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                for k in 0..4usize {
                                    for l in 0..4usize {
                                        let b = gb.get_byteu();
                                        let idx = j as usize * width as usize
                                            + i as usize
                                            + k * width as usize
                                            + l;
                                        if idx < dst.len() {
                                            dst[idx] = b;
                                        }
                                    }
                                }
                            } else if flags & 4 != 0 && code == 0xFE {
                                if gb.bytes_left() < 4 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                for k in (0..4usize).step_by(2) {
                                    let c1 = gb.get_byteu();
                                    let c2 = gb.get_byteu();
                                    for l in 0..2usize {
                                        let base = j as usize * width as usize
                                            + i as usize
                                            + (k + l) * width as usize;
                                        for (m, c) in [c1, c1, c2, c2].iter().enumerate() {
                                            if base + m < dst.len() {
                                                dst[base + m] = *c;
                                            }
                                        }
                                    }
                                }
                            } else if flags & 4 != 0 && code == 0xFD {
                                if gb.bytes_left() < 1 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let t = gb.get_byteu();
                                for k in 0..4usize {
                                    for l in 0..4usize {
                                        let idx = j as usize * width as usize
                                            + i as usize
                                            + k * width as usize
                                            + l;
                                        if idx < dst.len() {
                                            dst[idx] = t;
                                        }
                                    }
                                }
                            } else {
                                let mvi = (mvoff as usize * 256 + code as usize) * 2;
                                let mx = i32::from(C37_MV[mvi]);
                                let my = i32::from(C37_MV[mvi + 1]);
                                Self::codec37_mv(
                                    dst,
                                    j as usize * width as usize + i as usize,
                                    prev,
                                    j as isize * width as isize
                                        + i as isize
                                        + mx as isize
                                        + my as isize * width as isize,
                                    height,
                                    width,
                                    i + mx,
                                    j + my,
                                );
                                if compr == 4 && code == 0 {
                                    if gb.bytes_left() < 1 {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    skip_run = i32::from(gb.get_byteu());
                                }
                            }
                            let _ = &mut code;
                            i += 4;
                        }
                        j += 4;
                    }
                }
                _ => {
                    return Err(AVERROR_PATCHWELCOME);
                }
            }
        }
        }

        if flags & 2 == 0 {
            Self::blt_solid(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width as u16,
                height as u16,
                width as u16,
                self.pitch as u16,
                self.height as u16,
                width * height,
            );
        } else {
            Self::blt_mask(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width as u16,
                height as u16,
                width as u16,
                self.pitch as u16,
                self.height as u16,
                width * height,
                0,
            );
        }
        Ok(())
    }

    /// `codec37_mv()` with checked source/destination addressing.
    fn codec37_mv(
        dst: &mut [u8],
        dst_off: usize,
        src: &[u8],
        src_off: isize,
        height: i32,
        stride: i32,
        x: i32,
        y: i32,
    ) {
        let mut pos = x + y * stride;
        let mut doff = dst_off;
        let mut soff = src_off;
        for _ in 0..4 {
            for i in 0..4usize {
                let v = if (pos + i as i32) < 0 || (pos + i as i32) >= height * stride {
                    0
                } else if soff >= 0 {
                    src.get(soff as usize + i).copied().unwrap_or(0)
                } else {
                    0
                };
                if let Some(d) = dst.get_mut(doff + i) {
                    *d = v;
                }
            }
            doff = doff.saturating_add(stride as usize);
            soff += stride as isize;
            pos += stride;
        }
    }
}

impl SanmDecoder {
    /// `codec47_block()`.
    #[allow(clippy::too_many_arguments)]
    fn codec47_block(
        gb: &mut ByteReader,
        dst: &mut [u8],
        dst_off: usize,
        prev1: &[u8],
        prev1_off: usize,
        prev2: &[u8],
        prev2_off: isize,
        stride: usize,
        size: usize,
        glyphs8: &[[i8; 64]],
        glyphs4: &[[i8; 16]],
        c47cb: &[u8; 4],
        frm2_len: usize,
    ) -> Result<(), i32> {
        if gb.bytes_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut code = i32::from(gb.get_byteu());
        if code >= 0xF8 {
            match code {
                0xFF => {
                    if size == 2 {
                        if gb.bytes_left() < 4 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let a = gb.get_byteu();
                        let b = gb.get_byteu();
                        let c = gb.get_byteu();
                        let d = gb.get_byteu();
                        if let Some(s) = dst.get_mut(dst_off) {
                            *s = a;
                        }
                        if let Some(s) = dst.get_mut(dst_off + 1) {
                            *s = b;
                        }
                        if let Some(s) = dst.get_mut(dst_off + stride) {
                            *s = c;
                        }
                        if let Some(s) = dst.get_mut(dst_off + 1 + stride) {
                            *s = d;
                        }
                    } else {
                        let half = size >> 1;
                        Self::codec47_block(gb, dst, dst_off, prev1, prev1_off, prev2, prev2_off, stride, half, glyphs8, glyphs4, c47cb, frm2_len)?;
                        Self::codec47_block(gb, dst, dst_off + half, prev1, prev1_off + half, prev2, prev2_off + half as isize, stride, half, glyphs8, glyphs4, c47cb, frm2_len)?;
                        Self::codec47_block(gb, dst, dst_off + half * stride, prev1, prev1_off + half * stride, prev2, prev2_off + (half * stride) as isize, stride, half, glyphs8, glyphs4, c47cb, frm2_len)?;
                        Self::codec47_block(gb, dst, dst_off + half + half * stride, prev1, prev1_off + half + half * stride, prev2, prev2_off + (half + half * stride) as isize, stride, half, glyphs8, glyphs4, c47cb, frm2_len)?;
                    }
                }
                0xFE => {
                    if gb.bytes_left() < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let t = gb.get_byteu();
                    for k in 0..size {
                        for l in 0..size {
                            if let Some(s) = dst.get_mut(dst_off + k * stride + l) {
                                *s = t;
                            }
                        }
                    }
                }
                0xFD => {
                    if gb.bytes_left() < 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    code = i32::from(gb.get_byteu());
                    let glyph: &[i8] = if size == 8 {
                        &glyphs8[code as usize]
                    } else {
                        &glyphs4[code as usize]
                    };
                    let mut colors = [0u8; 2];
                    gb.get_bufferu(&mut colors, 2);
                    let mut gi = 0usize;
                    for k in 0..size {
                        for t in 0..size {
                            let g = glyph.get(gi).copied().unwrap_or(0);
                            gi += 1;
                            let c = colors[usize::from(g == 0)];
                            if let Some(s) = dst.get_mut(dst_off + t + k * stride) {
                                *s = c;
                            }
                        }
                    }
                }
                0xFC => {
                    for k in 0..size {
                        for l in 0..size {
                            let v = prev1.get(prev1_off + k * stride + l).copied().unwrap_or(0);
                            if let Some(s) = dst.get_mut(dst_off + k * stride + l) {
                                *s = v;
                            }
                        }
                    }
                }
                _ => {
                    let t = c47cb[code as usize & 3];
                    for k in 0..size {
                        for l in 0..size {
                            if let Some(s) = dst.get_mut(dst_off + k * stride + l) {
                                *s = t;
                            }
                        }
                    }
                }
            }
        } else {
            let mx = i32::from(C47_MV[code as usize][0]);
            let my = i32::from(C47_MV[code as usize][1]);
            let index = prev2_off;
            let bufsz = (frm2_len >> 1) as isize;
            if index < -(mx as isize) - (my as isize) * stride as isize
                || bufsz - index
                    < (mx + size as i32 + (my + size as i32 - 1) * stride as i32) as isize
            {
                return Err(AVERROR_INVALIDDATA);
            }
            for k in 0..size {
                for l in 0..size {
                    let s = if prev2_off + (my as isize + k as isize) * stride as isize + mx as isize + l as isize >= 0 {
                        prev2
                            .get((prev2_off + (my as isize + k as isize) * stride as isize + mx as isize + l as isize) as usize)
                            .copied()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if let Some(d) = dst.get_mut(dst_off + k * stride + l) {
                        *d = s;
                    }
                }
            }
        }
        Ok(())
    }

    /// `codec47_read_interptable()`.
    fn codec47_read_interptable(gb: &mut ByteReader, itbl: &mut [u8]) {
        for i in 0..256usize {
            let base = i * 256;
            for j in 0..(256 - i) {
                let v = gb.get_byte();
                let p1 = base + i + j;
                let p2 = base + i + j * 256;
                if p1 < itbl.len() {
                    itbl[p1] = v;
                }
                if p2 < itbl.len() {
                    itbl[p2] = v;
                }
            }
        }
    }

    /// `codec47_comp1()`.
    fn codec47_comp1(
        gb: &mut ByteReader,
        dst_in: &mut [u8],
        width: usize,
        height: usize,
        stride: usize,
        itbl: &[u8],
    ) {
        let mut dpos = stride; // dst = dst_in + stride
        let mut rows: usize = 0;
        let mut i = 0usize;
        while i < height {
            let mut p1 = gb.get_byte();
            if dpos < dst_in.len() {
                dst_in[dpos] = p1;
            }
            dpos += 1;
            if dpos < dst_in.len() {
                dst_in[dpos] = p1;
            }
            dpos += 1;
            let mut px = u16::from(p1);
            let mut j = 2usize;
            while j < width {
                p1 = gb.get_byte();
                px = (px << 8) | u16::from(p1);
                let v = itbl.get(px as usize).copied().unwrap_or(0);
                if dpos < dst_in.len() {
                    dst_in[dpos] = v;
                }
                dpos += 1;
                if dpos < dst_in.len() {
                    dst_in[dpos] = p1;
                }
                dpos += 1;
                j += 2;
            }
            dpos += stride;
            i += 2;
            rows += 2;
        }
        let _ = rows;
        // memcpy(dst_in, dst_in + stride, width);
        for j in 0..width {
            let v = dst_in.get(stride + j).copied().unwrap_or(0);
            if j < dst_in.len() {
                dst_in[j] = v;
            }
        }
        let mut dpos = 2 * stride;
        let mut i = 2usize;
        while i < height.saturating_sub(1) {
            for j in 0..width {
                let a = if dpos >= stride { dst_in.get(dpos - stride).copied().unwrap_or(0) } else { 0 };
                let b = dst_in.get(dpos + stride).copied().unwrap_or(0);
                let px = (u16::from(a) << 8) | u16::from(b);
                let v = itbl.get(px as usize).copied().unwrap_or(0);
                if dpos < dst_in.len() {
                    dst_in[dpos] = v;
                }
                dpos += 1;
                let _ = j;
            }
            dpos += stride;
            i += 2;
        }
    }

    /// `old_codec47()`.
    fn old_codec47(&mut self, top: i32, left: i32, width: i32, height: i32) -> Result<(), i32> {
        let mut width = ffalign(width, 8);
        if width > self.aligned_width {
            return Err(AVERROR_INVALIDDATA);
        }
        if ffalign(height, 8) > self.aligned_height {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.gb.bytes_left() < 26 {
            return Err(AVERROR_INVALIDDATA);
        }
        let seq = i32::from(self.gb.get_le16u());
        let compr = i32::from(self.gb.get_byteu());
        let new_rot = i32::from(self.gb.get_byteu());
        let skip = i32::from(self.gb.get_byteu());
        self.gb.skip(3);
        let mut c47cb = [0u8; 4];
        self.gb.get_bufferu(&mut c47cb, 4);
        self.c47cb = c47cb;
        let auxcol0 = self.gb.get_byteu();
        let auxcol1 = self.gb.get_byteu();
        let mut decoded_size = self.gb.get_le32u() as i32;
        self.gb.skip(8);

        if decoded_size > self.aligned_height * width {
            decoded_size = height * width;
        }
        if skip & 1 != 0 {
            if self.gb.bytes_left() < 0x8080 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut itbl = std::mem::take(&mut self.c47itbl);
            Self::codec47_read_interptable(&mut self.gb, &mut itbl);
            self.c47itbl = itbl;
        }
        if seq == 0 {
            self.prev_seq = -1;
            self.frm1.fill(auxcol0);
            self.frm2.fill(auxcol1);
        }

        match compr {
            0 => {
                if self.gb.bytes_left() < width * height {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..(width * height) as usize {
                    let b = self.gb.get_byteu();
                    if i < self.frm0.len() {
                        self.frm0[i] = b;
                    }
                }
            }
            1 => {
                if self.gb.bytes_left() < ((width + 1) >> 1) * ((height + 1) >> 1) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let itbl = std::mem::take(&mut self.c47itbl);
                Self::codec47_comp1(
                    &mut self.gb,
                    &mut self.frm0,
                    width as usize,
                    height as usize,
                    width as usize,
                    &itbl,
                );
                self.c47itbl = itbl;
            }
            2 => {
                if seq == self.prev_seq + 1 {
                    let mut j = 0;
                    while j < height {
                        let mut i = 0;
                        while i < width {
                            let off = j as usize * width as usize + i as usize;
                            Self::codec47_block(
                                &mut self.gb,
                                &mut self.frm0,
                                off,
                                &self.frm1,
                                off,
                                &self.frm2,
                                off as isize,
                                width as usize,
                                8,
                                &self.p8x8glyphs,
                                &self.p4x4glyphs,
                                &self.c47cb,
                                self.frm2.len(),
                            )?;
                            i += 8;
                        }
                        j += 8;
                    }
                }
            }
            3 => {
                self.frm0.clone_from_slice(&self.frm2);
            }
            4 => {
                self.frm0.clone_from_slice(&self.frm1);
            }
            5 => {
                let mut tmp = vec![0u8; decoded_size.max(0) as usize];
                self.rle_decode(&mut tmp, decoded_size.max(0) as usize)?;
                for (i, v) in tmp.iter().enumerate() {
                    if i < self.frm0.len() {
                        self.frm0[i] = *v;
                    }
                }
            }
            _ => {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        Self::blt_solid(
            &mut self.fbuf,
            &self.frm0,
            left,
            top,
            0,
            0,
            width as u16,
            height as u16,
            width as u16,
            self.pitch as u16,
            self.height as u16,
            width * height,
        );
        if seq == self.prev_seq + 1 && new_rot != 0 {
            self.rotate_bufs(new_rot);
        }
        self.prev_seq = seq;
        Ok(())
    }

    /// `c48_4to8()`.
    fn c48_4to8(dst: &mut [u8], src: &[u8], w: usize) {
        let mut di = 0usize;
        let mut si = 0usize;
        for i in 0..4usize {
            let mut j = 0usize;
            while j < 8 {
                let p = src.get(si).copied().unwrap_or(0);
                si += 1;
                let p16 = (u16::from(p) << 8) | u16::from(p);
                for row in 0..2usize {
                    let off = di + w * row + j;
                    if off + 1 < dst.len() {
                        let b = p16.to_le_bytes();
                        dst[off] = b[0];
                        dst[off + 1] = b[1];
                    }
                }
                j += 2;
            }
            di += w * 2;
        }
    }

    /// `c48_invalid_mv()`.
    fn c48_invalid_mv(x: i32, y: i32, w: i32, h: i32, blocksize: i32, mvofs: i32) -> bool {
        if mvofs < -x + -y * w {
            return true;
        }
        if mvofs > w - x - blocksize + w * (h - y - blocksize) {
            return true;
        }
        false
    }

    /// `codec48_block()`.
    #[allow(clippy::too_many_arguments)]
    fn codec48_block(
        gb: &mut ByteReader,
        dst: &mut [u8],
        dst_off: usize,
        db: &[u8],
        x: i32,
        y: i32,
        w: usize,
        aligned_height: i32,
        itbl: &[u8],
    ) -> Result<(), i32> {
        if gb.bytes_left() < 1 {
            return Ok(());
        }
        let mut opc = gb.get_byteu();
        let w32 = w as i32;
        let mut sb = [0u8; 16];
        match opc {
            0xFF => {
                if gb.bytes_left() < 1 {
                    return Ok(());
                }
                if y > 0 && x > 0 {
                    sb[15] = gb.get_byteu();
                    let d = |dst: &[u8], off: isize| -> u8 {
                        if off >= 0 { dst.get(off as usize).copied().unwrap_or(0) } else { 0 }
                    };
                    let it = |itbl: &[u8], a: u8, b: u8| itbl.get(((a as usize) << 8) | b as usize).copied().unwrap_or(0);
                    sb[7] = it(itbl, d(dst, dst_off as isize - w32 as isize + 7), sb[15]);
                    sb[3] = it(itbl, d(dst, dst_off as isize - w32 as isize + 7), sb[7]);
                    sb[11] = it(itbl, sb[15], sb[7]);
                    sb[1] = it(itbl, d(dst, dst_off as isize - 1), sb[3]);
                    sb[0] = it(itbl, d(dst, dst_off as isize - 1), sb[1]);
                    sb[2] = it(itbl, sb[3], sb[1]);
                    sb[5] = it(itbl, d(dst, dst_off as isize + 2 * w32 as isize - 1), sb[7]);
                    sb[4] = it(itbl, d(dst, dst_off as isize + 2 * w32 as isize - 1), sb[5]);
                    sb[6] = it(itbl, sb[7], sb[5]);
                    sb[9] = it(itbl, d(dst, dst_off as isize + 3 * w32 as isize - 1), sb[11]);
                    sb[8] = it(itbl, d(dst, dst_off as isize + 3 * w32 as isize - 1), sb[9]);
                    sb[10] = it(itbl, sb[11], sb[9]);
                    sb[13] = it(itbl, d(dst, dst_off as isize + 4 * w32 as isize - 1), sb[15]);
                    sb[12] = it(itbl, d(dst, dst_off as isize + 4 * w32 as isize - 1), sb[13]);
                    sb[14] = it(itbl, sb[15], sb[13]);
                } else {
                    opc = gb.get_byteu();
                    for v in sb.iter_mut() {
                        *v = opc;
                    }
                }
                let c48_off = dst_off.min(dst.len()); Self::c48_4to8(&mut dst[c48_off..], &sb, w);
            }
            0xFE => {
                if gb.bytes_left() < 2 {
                    return Ok(());
                }
                let mvofs = gb.get_le16() as i16 as i32;
                if !Self::c48_invalid_mv(x, y, w32, aligned_height, 8, mvofs) {
                    for i in 0..8usize {
                        for k in 0..8usize {
                            let o = w * i + k;
                            let v = db_offset(db, dst_off, o, mvofs);
                            if let Some(s) = dst.get_mut(dst_off + o) {
                                *s = v;
                            }
                        }
                    }
                }
            }
            0xFD => {
                if gb.bytes_left() < 4 {
                    return Ok(());
                }
                sb[5] = gb.get_byteu();
                sb[7] = gb.get_byteu();
                sb[13] = gb.get_byteu();
                sb[15] = gb.get_byteu();
                let d = |dst: &[u8], off: isize| -> u8 {
                    if off >= 0 { dst.get(off as usize).copied().unwrap_or(0) } else { 0 }
                };
                let it = |itbl: &[u8], a: u8, b: u8| itbl.get(((a as usize) << 8) | b as usize).copied().unwrap_or(0);
                if y > 0 && x > 0 {
                    sb[1] = it(itbl, d(dst, dst_off as isize - w32 as isize + 3), sb[5]);
                    sb[3] = it(itbl, d(dst, dst_off as isize - w32 as isize + 7), sb[7]);
                    sb[9] = it(itbl, sb[13], sb[5]);
                    sb[11] = it(itbl, sb[15], sb[7]);
                    sb[0] = it(itbl, d(dst, dst_off as isize - 1), sb[1]);
                    sb[2] = it(itbl, sb[3], sb[1]);
                    sb[4] = it(itbl, d(dst, dst_off as isize + 2 * w32 as isize - 1), sb[5]);
                    sb[6] = it(itbl, sb[7], sb[5]);
                    sb[8] = it(itbl, d(dst, dst_off as isize + 3 * w32 as isize - 1), sb[9]);
                    sb[10] = it(itbl, sb[11], sb[9]);
                    sb[12] = it(itbl, d(dst, dst_off as isize + 4 * w32 as isize - 1), sb[13]);
                    sb[14] = it(itbl, sb[15], sb[13]);
                } else {
                    sb[0] = sb[5];
                    sb[1] = sb[5];
                    sb[4] = sb[5];
                    sb[2] = sb[7];
                    sb[3] = sb[7];
                    sb[6] = sb[7];
                    sb[8] = sb[13];
                    sb[9] = sb[13];
                    sb[12] = sb[13];
                    sb[10] = sb[15];
                    sb[11] = sb[15];
                    sb[14] = sb[15];
                }
                let c48_off = dst_off.min(dst.len()); Self::c48_4to8(&mut dst[c48_off..], &sb, w);
            }
            0xFC => {
                if gb.bytes_left() < 4 {
                    return Ok(());
                }
                for i in (0..8usize).step_by(4) {
                    for k in (0..8usize).step_by(4) {
                        let op = gb.get_byteu();
                        let mvofs = i32::from(C37_MV[op as usize * 2])
                            + i32::from(C37_MV[op as usize * 2 + 1]) * w32;
                        if Self::c48_invalid_mv(x + k as i32, y + i as i32, w32, aligned_height, 4, mvofs) {
                            continue;
                        }
                        for j in 0..4usize {
                            let o = w * (j + i) + k;
                            for l in 0..4usize {
                                let v = db_offset(db, dst_off, o + l, mvofs);
                                if let Some(s) = dst.get_mut(dst_off + o + l) {
                                    *s = v;
                                }
                            }
                        }
                    }
                }
            }
            0xFB => {
                if gb.bytes_left() < 8 {
                    return Ok(());
                }
                for i in (0..8usize).step_by(4) {
                    for k in (0..8usize).step_by(4) {
                        let mvofs = gb.get_le16() as i16 as i32;
                        if Self::c48_invalid_mv(x + k as i32, y + i as i32, w32, aligned_height, 4, mvofs) {
                            continue;
                        }
                        for j in 0..4usize {
                            let o = w * (j + i) + k;
                            for l in 0..4usize {
                                let v = db_offset(db, dst_off, o + l, mvofs);
                                if let Some(s) = dst.get_mut(dst_off + o + l) {
                                    *s = v;
                                }
                            }
                        }
                    }
                }
            }
            0xFA => {
                if gb.bytes_left() < 16 {
                    return Ok(());
                }
                gb.get_bufferu(&mut sb, 16);
                let c48_off = dst_off.min(dst.len()); Self::c48_4to8(&mut dst[c48_off..], &sb, w);
            }
            0xF9 => {
                if gb.bytes_left() < 16 {
                    return Ok(());
                }
                for i in (0..8usize).step_by(2) {
                    for j in (0..8usize).step_by(2) {
                        let o = w * i + j;
                        let op = gb.get_byteu();
                        let mvofs = i32::from(C37_MV[op as usize * 2])
                            + i32::from(C37_MV[op as usize * 2 + 1]) * w32;
                        if Self::c48_invalid_mv(x + j as i32, y + i as i32, w32, aligned_height, 2, mvofs) {
                            continue;
                        }
                        for l in 0..2usize {
                            let v0 = db_offset(db, dst_off, o + l, mvofs);
                            let v1 = db_offset(db, dst_off, o + l + w, mvofs);
                            if let Some(s) = dst.get_mut(dst_off + o + l) {
                                *s = v0;
                            }
                            if let Some(s) = dst.get_mut(dst_off + o + l + w) {
                                *s = v1;
                            }
                        }
                    }
                }
            }
            0xF8 => {
                if gb.bytes_left() < 32 {
                    return Ok(());
                }
                for i in (0..8usize).step_by(2) {
                    for j in (0..8usize).step_by(2) {
                        let o = w * i + j;
                        let mvofs = gb.get_le16() as i16 as i32;
                        if Self::c48_invalid_mv(x + j as i32, y + i as i32, w32, aligned_height, 2, mvofs) {
                            continue;
                        }
                        for l in 0..2usize {
                            let v0 = db_offset(db, dst_off, o + l, mvofs);
                            let v1 = db_offset(db, dst_off, o + l + w, mvofs);
                            if let Some(s) = dst.get_mut(dst_off + o + l) {
                                *s = v0;
                            }
                            if let Some(s) = dst.get_mut(dst_off + o + l + w) {
                                *s = v1;
                            }
                        }
                    }
                }
            }
            0xF7 => {
                if gb.bytes_left() < 64 {
                    return Ok(());
                }
                for i in 0..8usize {
                    let o = i * w;
                    for l in 0..8usize {
                        let v = gb.get_byteu();
                        if let Some(s) = dst.get_mut(dst_off + o + l) {
                            *s = v;
                        }
                    }
                }
            }
            _ => {
                let mvofs = i32::from(C37_MV[opc as usize * 2])
                    + i32::from(C37_MV[opc as usize * 2 + 1]) * w32;
                if Self::c48_invalid_mv(x, y, w32, aligned_height, 8, mvofs) {
                    return Ok(());
                }
                for i in 0..8usize {
                    let o = i * w;
                    for l in 0..8usize {
                        let v = db_offset(db, dst_off, o + l, mvofs);
                        if let Some(s) = dst.get_mut(dst_off + o + l) {
                            *s = v;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// `*(db + dst_off + o + mvofs)` with checked addressing.
fn db_offset(db: &[u8], dst_off: usize, o: usize, mvofs: i32) -> u8 {
    let idx = dst_off as isize + o as isize + mvofs as isize;
    if idx >= 0 {
        db.get(idx as usize).copied().unwrap_or(0)
    } else {
        0
    }
}

impl SanmDecoder {
    /// `old_codec48()`.
    fn old_codec48(&mut self, top: i32, left: i32, width: i32, height: i32) -> Result<(), i32> {
        let width = ffalign(width, 8);
        if width > self.aligned_width {
            return Err(AVERROR_INVALIDDATA);
        }
        let ah = ffalign(height, 8);
        if ah > self.aligned_height {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.gb.bytes_left() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compr = i32::from(self.gb.get_byteu());
        let mvidx = i32::from(self.gb.get_byteu());
        let seq = i32::from(self.gb.get_le16u());
        let mut decoded_size = self.gb.get_le32u() as i32;
        if mvidx != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.gb.skip(4);
        let flags = i32::from(self.gb.get_byteu());
        self.gb.skip(3);

        if flags & 8 != 0 {
            if self.gb.bytes_left() < 0x8080 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut itbl = std::mem::take(&mut self.c47itbl);
            Self::codec47_read_interptable(&mut self.gb, &mut itbl);
            self.c47itbl = itbl;
        }

        if seq == 0 {
            self.frm2.fill(0);
        }

        match compr {
            0 => {
                if self.gb.bytes_left() < width * height {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..(width * height) as usize {
                    let b = self.gb.get_byteu();
                    if i < self.frm0.len() {
                        self.frm0[i] = b;
                    }
                }
            }
            2 => {
                if decoded_size > width * height {
                    decoded_size = width * height;
                }
                let mut tmp = vec![0u8; decoded_size.max(0) as usize];
                self.rle_decode(&mut tmp, decoded_size.max(0) as usize)?;
                for (i, v) in tmp.iter().enumerate() {
                    if i < self.frm0.len() {
                        self.frm0[i] = *v;
                    }
                }
            }
            3 => {
                if seq == 0 || seq == self.prev_seq + 1 {
                    if seq & 1 != 0 || flags & 1 == 0 || flags & 0x10 != 0 {
                        std::mem::swap(&mut self.frm0, &mut self.frm2);
                    }
                    let itbl = std::mem::take(&mut self.c47itbl);
                    let mut j = 0;
                    while j < height {
                        let mut i = 0;
                        while i < width {
                            let off = j as usize * width as usize + i as usize;
                            Self::codec48_block(
                                &mut self.gb,
                                &mut self.frm0,
                                off,
                                &self.frm2,
                                i,
                                j,
                                width as usize,
                                ah,
                                &itbl,
                            )?;
                            i += 8;
                        }
                        j += 8;
                    }
                    self.c47itbl = itbl;
                }
            }
            5 => {
                if self.gb.bytes_left() < ((width + 1) >> 1) * ((height + 1) >> 1) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let itbl = std::mem::take(&mut self.c47itbl);
                Self::codec47_comp1(
                    &mut self.gb,
                    &mut self.frm0,
                    width as usize,
                    height as usize,
                    width as usize,
                    &itbl,
                );
                self.c47itbl = itbl;
            }
            6 => {
                // stub frame that follows a frame with flag 0x10 set
            }
            _ => {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        self.prev_seq = seq;
        if flags & 2 == 0 {
            if flags & 0x10 != 0 {
                Self::blt_ipol(
                    &mut self.fbuf,
                    &self.frm0,
                    &self.frm2,
                    left,
                    top,
                    0,
                    0,
                    width as u16,
                    height as u16,
                    width as u16,
                    self.pitch as u16,
                    self.height as u16,
                    width * height,
                    &self.c47itbl,
                );
                return Ok(());
            }
            Self::blt_solid(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width as u16,
                height as u16,
                width as u16,
                self.pitch as u16,
                self.height as u16,
                width * height,
            );
        } else {
            Self::blt_mask(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width as u16,
                height as u16,
                width as u16,
                self.pitch as u16,
                self.height as u16,
                width * height,
                0,
            );
        }
        Ok(())
    }

    /// `old_codec45()`.
    fn old_codec45(&mut self, top: i32, left: i32, flag: bool) {
        let mut top = top;
        let mut left = left;
        if self.gb.bytes_left() < 6 {
            return;
        }
        self.gb.skip(2);
        let t1 = self.gb.get_le16u();
        let t2 = self.gb.get_byteu();
        self.gb.skip(1);
        if t2 != 1 {
            return;
        }
        if t1 == 0 {
            if self.gb.bytes_left() < 0x300 {
                return;
            }
            self.gb.get_bufferu(&mut self.c45tbl1, 0x300);
            let mut i = 0usize;
            while self.gb.bytes_left() > 1 && i < 0x8000 {
                let len = self.gb.get_byteu() as usize;
                let val = self.gb.get_byteu();
                let len = len.min(0x8000 - i);
                for v in self.c45tbl2[i..i + len].iter_mut() {
                    *v = val;
                }
                i += len;
            }
        }
        if flag {
            return;
        }
        while self.gb.bytes_left() > 3 {
            left += i32::from((self.gb.get_le16u() as i16).wrapping_add(0));
            top += i32::from(self.gb.get_byteu());
            let mut len = i32::from(self.gb.get_byteu());
            while len >= 0 {
                if left > 0 && top > 0 && left < self.width - 1 {
                    if top >= self.height - 1 {
                        return;
                    }
                    let dst = left as usize + top as usize * self.pitch;
                    let c1 = self.fbuf.get(dst.wrapping_sub(1)).copied().unwrap_or(0) as usize * 3;
                    let c2 = self.fbuf.get(dst + 1).copied().unwrap_or(0) as usize * 3;
                    let mut r = usize::from(self.c45tbl1[c1]) + usize::from(self.c45tbl1[c2]);
                    let mut g = usize::from(self.c45tbl1[c1 + 1]) + usize::from(self.c45tbl1[c2 + 1]);
                    let mut b = usize::from(self.c45tbl1[c1 + 2]) + usize::from(self.c45tbl1[c2 + 2]);
                    let c1 = self.fbuf.get(dst.wrapping_sub(self.pitch)).copied().unwrap_or(0) as usize * 3;
                    let c2 = self.fbuf.get(dst + self.pitch).copied().unwrap_or(0) as usize * 3;
                    r += usize::from(self.c45tbl1[c1]) + usize::from(self.c45tbl1[c2]);
                    g += usize::from(self.c45tbl1[c1 + 1]) + usize::from(self.c45tbl1[c2 + 1]);
                    b += usize::from(self.c45tbl1[c1 + 2]) + usize::from(self.c45tbl1[c2 + 2]);
                    let idx = ((r << 5) & 0x7c00) | (g & 0x3e0) | (b >> 5);
                    let v = self.c45tbl2.get(idx).copied().unwrap_or(0);
                    if let Some(d) = self.fbuf.get_mut(dst) {
                        *d = v;
                    }
                }
                left += 1;
                len -= 1;
            }
            left -= 1;
        }
    }
}

impl SanmDecoder {
    // -----------------------------------------------------------------------
    // BL16 (version 1)
    // -----------------------------------------------------------------------

    /// `bl16_decode_0()`.
    fn bl16_decode_0(&mut self) -> Result<(), i32> {
        if self.gb.bytes_left() < self.width * self.height * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        for y in 0..self.height as usize {
            for x in 0..self.width as usize {
                let v = self.gb.get_le16u();
                wr_u16(&mut self.frm0, y * self.pitch + x, v);
            }
        }
        Ok(())
    }

    /// `bl16_c1_avg_col()`.
    fn bl16_c1_avg_col(c1: u16, c2: u16) -> u16 {
        let c1 = i32::from(c1);
        let c2 = i32::from(c2);
        ((((c2 & 0x07e0) + (c1 & 0x07e0)) & 0x00fc0)
            | (((c2 & 0xf800) + (c1 & 0xf800)) & 0x1f000)
            | (((c2 & 0x001f) + (c1 & 0x001f)) >> 1)) as u16
    }

    /// `bl16_decode_1()`.
    fn bl16_decode_1(&mut self) -> Result<(), i32> {
        let hh = (self.height as usize + 1) >> 1;
        let hw1 = (self.width as usize - 1) >> 1;
        if hw1 == 0 || self.gb.bytes_left() < (hh * hw1 * 2) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pitch = self.pitch;
        let mut dst1 = pitch; // start with line 1 (u16 index)
        for _ in 0..hh {
            let mut hw = hw1;
            let mut c1 = self.gb.get_le16u();
            wr_u16(&mut self.frm0, dst1, c1);
            wr_u16(&mut self.frm0, dst1 + 1, c1);
            let mut dst2 = dst1 + 2;
            while hw > 1 {
                hw -= 1;
                let c2 = self.gb.get_le16u();
                let avg = Self::bl16_c1_avg_col(c1, c2);
                wr_u16(&mut self.frm0, dst2, avg);
                dst2 += 1;
                wr_u16(&mut self.frm0, dst2, c2);
                dst2 += 1;
                c1 = c2;
            }
            dst1 += pitch * 2;
        }
        // line 0 is a copy of line 1: memcpy(frm0, frm0 + pitch, pitch) - the
        // C memcpy size is `pitch` BYTES.
        let src: Vec<u8> = self.frm0[pitch * 2..pitch * 2 + pitch.min(self.frm0.len().saturating_sub(pitch * 2))].to_vec();
        for (i, b) in src.iter().enumerate() {
            if i < self.frm0.len() {
                self.frm0[i] = *b;
            }
        }

        let mut dst1 = pitch * 2;
        let mut hh = (self.height as usize - 1) >> 1;
        while hh > 0 {
            hh -= 1;
            for _ in 0..self.width as usize {
                let above = rd_u16(&self.frm0, dst1 - pitch);
                let below = rd_u16(&self.frm0, dst1 + pitch);
                let avg = Self::bl16_c1_avg_col(above, below);
                wr_u16(&mut self.frm0, dst1, avg);
                dst1 += 1;
            }
            dst1 += pitch * 2 - self.width as usize;
        }
        Ok(())
    }

    /// `copy_block()` - copies a `block_size` x `block_size` u16 block.
    fn copy_block(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, block_size: usize, pitch: usize) {
        for k in 0..block_size {
            for l in 0..block_size {
                let v = rd_u16(src, src_off + k * pitch + l);
                wr_u16(dst, dst_off + k * pitch + l, v);
            }
        }
    }

    /// `fill_block()`.
    fn fill_block(buf: &mut [u8], off: usize, color: u16, block_size: usize, pitch: usize) {
        for k in 0..block_size {
            for l in 0..block_size {
                wr_u16(buf, off + k * pitch + l, color);
            }
        }
    }

    /// `draw_glyph()`.
    fn draw_glyph(
        &mut self,
        dst_off: usize,
        index: usize,
        fg_color: u16,
        bg_color: u16,
        block_size: usize,
        pitch: usize,
    ) -> Result<(), i32> {
        if index >= NGLYPHS {
            return Err(AVERROR_INVALIDDATA);
        }
        let colors = [fg_color, bg_color];
        if block_size == 8 {
            let glyph = self.p8x8glyphs[index];
            for y in 0..8usize {
                for x in 0..8usize {
                    let c = colors[usize::from(glyph[y * 8 + x] != 0)];
                    wr_u16(&mut self.frm0, dst_off + y * pitch + x, c);
                }
            }
        } else {
            let glyph = self.p4x4glyphs[index];
            for y in 0..4usize {
                for x in 0..4usize {
                    let c = colors[usize::from(glyph[y * 4 + x] != 0)];
                    wr_u16(&mut self.frm0, dst_off + y * pitch + x, c);
                }
            }
        }
        Ok(())
    }

    /// `opcode_0xf7()`.
    fn opcode_0xf7(&mut self, cx: usize, cy: usize, block_size: usize, pitch: usize) -> Result<(), i32> {
        let dst = cx + cy * pitch;
        if block_size == 2 {
            if self.gb.bytes_left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut indices = self.gb.get_le32u();
            let c = self.codebook[(indices & 0xFF) as usize];
            wr_u16(&mut self.frm0, dst, c);
            indices >>= 8;
            let c = self.codebook[(indices & 0xFF) as usize];
            wr_u16(&mut self.frm0, dst + 1, c);
            indices >>= 8;
            let c = self.codebook[(indices & 0xFF) as usize];
            wr_u16(&mut self.frm0, dst + pitch, c);
            indices >>= 8;
            let c = self.codebook[(indices & 0xFF) as usize];
            wr_u16(&mut self.frm0, dst + pitch + 1, c);
        } else {
            if self.gb.bytes_left() < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            let glyph = self.gb.get_byteu() as usize;
            let bgcolor = self.codebook[self.gb.get_byteu() as usize];
            let fgcolor = self.codebook[self.gb.get_byteu() as usize];
            self.draw_glyph(dst, glyph, fgcolor, bgcolor, block_size, pitch)?;
        }
        Ok(())
    }

    /// `opcode_0xf8()`.
    fn opcode_0xf8(&mut self, cx: usize, cy: usize, block_size: usize, pitch: usize) -> Result<(), i32> {
        let dst = cx + cy * pitch;
        if block_size == 2 {
            if self.gb.bytes_left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let v0 = self.gb.get_le16u();
            let v1 = self.gb.get_le16u();
            let v2 = self.gb.get_le16u();
            let v3 = self.gb.get_le16u();
            wr_u16(&mut self.frm0, dst, v0);
            wr_u16(&mut self.frm0, dst + 1, v1);
            wr_u16(&mut self.frm0, dst + pitch, v2);
            wr_u16(&mut self.frm0, dst + pitch + 1, v3);
        } else {
            if self.gb.bytes_left() < 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            let glyph = self.gb.get_byteu() as usize;
            let bgcolor = self.gb.get_le16u();
            let fgcolor = self.gb.get_le16u();
            self.draw_glyph(dst, glyph, fgcolor, bgcolor, block_size, pitch)?;
        }
        Ok(())
    }

    /// `good_mvec()`.
    fn good_mvec(&self, cx: i32, cy: i32, mx: i32, my: i32, block_size: i32) -> bool {
        let start_pos = cx + mx + (cy + my) * self.pitch as i32;
        let end_pos = start_pos + (block_size - 1) * (self.pitch as i32 + 1);
        start_pos >= 0 && end_pos < (self.buf_size() >> 1) as i32
    }

    /// `bl16_block()`.
    fn bl16_block(&mut self, cx: usize, cy: usize, blk_size: usize) -> Result<(), i32> {
        if self.gb.bytes_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pitch = self.pitch;
        let opcode = self.gb.get_byteu() as usize;
        match opcode {
            0xF5 => {
                if self.gb.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // C stores the LE16 into an int16_t `index`.
                let index = i32::from(self.gb.get_le16u() as i16);
                let mx = index % self.width;
                let my = index / self.width;
                if self.good_mvec(cx as i32, cy as i32, mx, my, blk_size as i32) {
                    let doff = cx + pitch * cy;
                    let soff = (cx as i32 + mx + (cy as i32 + my) * pitch as i32).max(0) as usize;
                    Self::copy_block(&mut self.frm0, doff, &self.frm2, soff, blk_size, pitch);
                }
            }
            0xF6 => {
                let off = cx + pitch * cy;
                Self::copy_block(&mut self.frm0, off, &self.frm1, off, blk_size, pitch);
            }
            0xF7 => {
                self.opcode_0xf7(cx, cy, blk_size, pitch)?;
            }
            0xF8 => {
                self.opcode_0xf8(cx, cy, blk_size, pitch)?;
            }
            0xF9..=0xFC => {
                let color = self.small_codebook[opcode - 0xf9];
                Self::fill_block(&mut self.frm0, cx + cy * pitch, color, blk_size, pitch);
            }
            0xFD => {
                if self.gb.bytes_left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let c = self.codebook[self.gb.get_byteu() as usize];
                Self::fill_block(&mut self.frm0, cx + cy * pitch, c, blk_size, pitch);
            }
            0xFE => {
                if self.gb.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let c = self.gb.get_le16u();
                Self::fill_block(&mut self.frm0, cx + cy * pitch, c, blk_size, pitch);
            }
            0xFF => {
                if blk_size == 2 {
                    self.opcode_0xf8(cx, cy, blk_size, pitch)?;
                } else {
                    let half = blk_size >> 1;
                    self.bl16_block(cx, cy, half)?;
                    self.bl16_block(cx + half, cy, half)?;
                    self.bl16_block(cx, cy + half, half)?;
                    self.bl16_block(cx + half, cy + half, half)?;
                }
            }
            _ => {
                let mut mx = i32::from(C47_MV[opcode][0]);
                let mut my = i32::from(C47_MV[opcode][1]);
                if self.width > 761 {
                    let index = (my * self.width + mx) as i16;
                    mx = i32::from(index) % self.width;
                    my = i32::from(index) / self.width;
                }
                if self.good_mvec(cx as i32, cy as i32, mx, my, blk_size as i32) {
                    let doff = cx + pitch * cy;
                    let soff = (cx as i32 + mx + (cy as i32 + my) * pitch as i32).max(0) as usize;
                    Self::copy_block(&mut self.frm0, doff, &self.frm2, soff, blk_size, pitch);
                }
            }
        }
        Ok(())
    }

    /// `bl16_decode_2()`.
    fn bl16_decode_2(&mut self) -> Result<(), i32> {
        let mut cy = 0usize;
        while cy < self.aligned_height as usize {
            let mut cx = 0usize;
            while cx < self.aligned_width as usize {
                self.bl16_block(cx, cy, 8)?;
                cx += 8;
            }
            cy += 8;
        }
        Ok(())
    }

    /// `bl16_decode_5()`.
    fn bl16_decode_5(&mut self, rle_size: usize) -> Result<(), i32> {
        let mut tmp = vec![0u8; rle_size];
        self.rle_decode(&mut tmp, rle_size)?;
        let n = tmp.len().min(self.frm0.len());
        self.frm0[..n].copy_from_slice(&tmp[..n]);
        Ok(())
    }

    /// `bl16_decode_6()`.
    fn bl16_decode_6(&mut self) -> Result<(), i32> {
        let npixels = self.npixels();
        if (self.gb.bytes_left() as usize) < npixels {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..npixels {
            let c = self.codebook[self.gb.get_byteu() as usize];
            wr_u16(&mut self.frm0, i, c);
        }
        Ok(())
    }

    /// `bl16_decode_7()`.
    fn bl16_decode_7(&mut self) -> Result<(), i32> {
        let hh = (self.height as usize + 1) >> 1;
        let hw1 = (self.width as usize - 1) >> 1;
        if hw1 == 0 || (self.gb.bytes_left() as usize) < hh * hw1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pitch = self.pitch;
        let mut dst1 = pitch;
        for _ in 0..hh {
            let mut hw = hw1;
            let mut c1 = self.codebook[self.gb.get_byteu() as usize];
            wr_u16(&mut self.frm0, dst1, c1);
            wr_u16(&mut self.frm0, dst1 + 1, c1);
            let mut dst2 = dst1 + 2;
            while hw > 1 {
                hw -= 1;
                let c2 = self.codebook[self.gb.get_byteu() as usize];
                let avg = Self::bl16_c1_avg_col(c1, c2);
                wr_u16(&mut self.frm0, dst2, avg);
                dst2 += 1;
                wr_u16(&mut self.frm0, dst2, c2);
                dst2 += 1;
                c1 = c2;
            }
            dst1 += pitch * 2;
        }
        let src: Vec<u8> = self.frm0[pitch * 2..pitch * 2 + pitch.min(self.frm0.len().saturating_sub(pitch * 2))].to_vec();
        for (i, b) in src.iter().enumerate() {
            if i < self.frm0.len() {
                self.frm0[i] = *b;
            }
        }
        let mut dst1 = pitch * 2;
        let mut hh = (self.height as usize - 1) >> 1;
        while hh > 0 {
            hh -= 1;
            for _ in 0..self.width as usize {
                let above = rd_u16(&self.frm0, dst1 - pitch);
                let below = rd_u16(&self.frm0, dst1 + pitch);
                let avg = Self::bl16_c1_avg_col(above, below);
                wr_u16(&mut self.frm0, dst1, avg);
                dst1 += 1;
            }
            dst1 += pitch * 2 - self.width as usize;
        }
        Ok(())
    }

    /// `bl16_decode_8()`.
    fn bl16_decode_8(&mut self) -> Result<(), i32> {
        let npixels = self.npixels();
        self.rle_buf.resize(npixels, 0);
        let mut tmp = std::mem::take(&mut self.rle_buf);
        let r = self.rle_decode(&mut tmp, npixels);
        self.rle_buf = tmp;
        r?;
        for i in 0..npixels {
            let c = self.codebook[self.rle_buf[i] as usize];
            wr_u16(&mut self.frm0, i, c);
        }
        Ok(())
    }

    /// `fill_frame()`.
    fn fill_frame(buf: &mut [u8], buf_size: usize, color: u16) {
        for i in 0..buf_size {
            wr_u16(buf, i, color);
        }
    }

    /// `copy_output()`.
    fn copy_output(&mut self, sanm: bool) -> Result<(), i32> {
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        let mut f = AVFrame::new();
        f.width = self.width;
        f.height = self.height;
        f.flags = self.frame_flags;
        f.pict_type = self.pict_type;
        if sanm {
            f.format = AV_PIX_FMT_RGB565LE;
            let srcpitch = self.pitch * 2;
            f.linesize[0] = srcpitch as i32;
            let mut plane = vec![0u8; srcpitch * h];
            let n = plane.len().min(self.frm0.len());
            plane[..n].copy_from_slice(&self.frm0[..n]);
            f.buf[0] = Some(AVBuffer::from_bytes(&plane));
        } else {
            f.format = AV_PIX_FMT_PAL8;
            let srcpitch = self.pitch;
            f.linesize[0] = srcpitch as i32;
            let mut plane = vec![0u8; srcpitch * h];
            let n = plane.len().min(self.fbuf.len());
            plane[..n].copy_from_slice(&self.fbuf[..n]);
            f.buf[0] = Some(AVBuffer::from_bytes(&plane));
            let _ = w;
            let mut palette = vec![0u8; 1024];
            for (i, c) in self.pal.iter().enumerate() {
                palette[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
            }
            f.linesize[1] = 0;
            f.buf[1] = Some(AVBuffer::from_bytes(&palette));
        }
        self.out_frame = Some(f);
        Ok(())
    }

    /// `decode_bl16()`.
    fn decode_bl16(&mut self) -> Result<bool, i32> {
        if self.gb.bytes_left() < 560 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.gb.skip(8); // skip pad
        let w = self.gb.get_le32u() as i32;
        let h = self.gb.get_le32u() as i32;
        if w != self.width || h != self.height {
            return Err(AVERROR_PATCHWELCOME);
        }
        let seq_num = self.gb.get_le16u();
        let codec = self.gb.get_byteu();
        let rcode = self.gb.get_byteu();
        self.gb.skip(4); // skip pad
        for i in 0..4 {
            self.small_codebook[i] = self.gb.get_le16u();
        }
        let bg_color = self.gb.get_le16u();
        self.gb.skip(2); // skip pad
        let mut rle_output_size = self.gb.get_le32u() as i32;
        if rle_output_size as usize > self.width as usize * self.aligned_height as usize * 2 {
            rle_output_size = self.width * self.aligned_height * 2;
        }
        for i in 0..256 {
            self.codebook[i] = self.gb.get_le16u();
        }
        self.gb.skip(8); // skip pad

        if seq_num == 0 {
            self.frame_flags |= rustmpeg_util::frame_flag::KEY;
            self.pict_type = rustmpeg_util::frame::picture_type::I;
            let npixels = self.npixels();
            let mut f1 = std::mem::take(&mut self.frm1);
            Self::fill_frame(&mut f1, npixels, bg_color);
            self.frm1 = f1;
            let mut f2 = std::mem::take(&mut self.frm2);
            Self::fill_frame(&mut f2, npixels, bg_color);
            self.frm2 = f2;
        } else {
            self.frame_flags &= !rustmpeg_util::frame_flag::KEY;
            self.pict_type = rustmpeg_util::frame::picture_type::P;
        }

        match codec {
            0 => self.bl16_decode_0()?,
            1 => self.bl16_decode_1()?,
            2 => self.bl16_decode_2()?,
            3 => {
                self.frm0.clone_from_slice(&self.frm2);
            }
            4 => {
                self.frm0.clone_from_slice(&self.frm1);
            }
            5 => self.bl16_decode_5(rle_output_size.max(0) as usize)?,
            6 => self.bl16_decode_6()?,
            7 => self.bl16_decode_7()?,
            8 => self.bl16_decode_8()?,
            _ => {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        self.copy_output(true)?;
        if rcode != 0 {
            self.rotate_bufs(i32::from(rcode));
        }
        Ok(true)
    }
}

impl SanmDecoder {
    // -----------------------------------------------------------------------
    // Chunk processing (version 0)
    // -----------------------------------------------------------------------

    /// `process_frame_obj()`. The C function takes a separate `GetByteContext`;
    /// the old codecs here read the context's `gb`, so the callers swap it in
    /// and out around this body (observable behaviour is identical).
    fn process_frame_obj(&mut self, gb: &mut ByteReader, xoff: i32, yoff: i32) -> Result<(), i32> {
        std::mem::swap(&mut self.gb, gb);
        let r = self.process_frame_obj_inner(xoff, yoff);
        std::mem::swap(&mut self.gb, gb);
        r
    }

    fn process_frame_obj_inner(&mut self, xoff: i32, yoff: i32) -> Result<(), i32> {
        let codec = self.gb.get_byteu() as i32;
        let param = self.gb.get_byteu();
        let mut left = i32::from(self.gb.get_le16u() as i16);
        let mut top = i32::from(self.gb.get_le16u() as i16);
        let w = self.gb.get_le16u() as i32;
        let h = self.gb.get_le16u() as i32;
        self.gb.skip(2);
        let parm2 = self.gb.get_le16u();

        if w < 1 || h < 1 || w > 640 || h > 480 || left > 640 || top > 480 || left + w <= 0 || top + h <= 0 {
            // codec45 frames with data for the 2 tables have nonsensical dimensions
            if codec == 45 {
                self.old_codec45(0, 0, true);
                return Ok(());
            }
            return Ok(());
        }

        // codecs with their own buffers
        let fsc = codec == 37 || codec == 47 || codec == 48;

        // special case for "Shadows of the Empire" videos
        if w == 640 && h == 272 && top == 60 && codec == 47 {
            left = 0;
            top = 0;
        }

        if self.have_dimensions == 0 && codec != 45 {
            let mut xres: i32;
            let mut yres: i32;
            if self.subversion < 2 {
                // Rebel Assault 1: 384x242 internal size
                xres = 384;
                yres = 242;
                if w > xres || h > yres {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.have_dimensions = 1;
            } else {
                // detect common sizes
                xres = w + left;
                yres = h + top;
                if (xres == 424 && yres == 260)
                    || (xres == 320 && yres == 200)
                    || (xres == 640 && yres == 272)
                    || (xres == 640 && yres == 350)
                    || (xres == 640 && yres == 480)
                {
                    self.have_dimensions = 1;
                }
                xres = xres.max(self.width);
                yres = yres.max(self.height);
            }
            let minv = if fsc { 8 } else { 1 };
            if xres < minv || yres < minv || xres > 640 || yres > 480 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.width < xres || self.height < yres {
                self.init_sizes(xres, yres);
                self.init_buffers();
            }
        } else if (w > self.width || h > self.height || w * h > self.buf_size() as i32) && fsc {
            return Err(AVERROR_INVALIDDATA);
        }

        // users of codecs>=37 are subversion 2, enforce that for STOR/FTCH
        if fsc && self.subversion < 2 {
            self.subversion = 2;
            self.stor_size = 0;
        }

        // clear the main buffer on the first fob
        if self.first_fob != 0 {
            self.first_fob = 0;
            if !fsc {
                self.fbuf.fill(0);
            }
        }

        left = (left as u32).wrapping_add(xoff as u32) as u16 as i16 as i32;
        top = (top as u32).wrapping_add(yoff as u32) as u16 as i16 as i32;

        match codec {
            1 | 3 => self.old_codec1(top, left, w, h, codec == 3)?,
            2 => self.old_codec2(top, left, w, h),
            4 | 5 | 33 | 34 => self.old_codec4(top, left, w, h, param, parm2, codec)?,
            20 => self.old_codec20(top, left, w, h)?,
            21 => self.old_codec21(top, left, w, h)?,
            23 => self.old_codec23(top, left, w, h, param, parm2)?,
            31 | 32 => self.old_codec31(top, left, w, h, i32::from(param), codec == 32)?,
            37 => self.old_codec37(top, left, w, h)?,
            45 => self.old_codec45(top, left, false),
            47 => self.old_codec47(top, left, w, h)?,
            48 => self.old_codec48(top, left, w, h)?,
            _ => {
                self.frame_flags |= rustmpeg_util::frame_flag::CORRUPT;
            }
        }
        Ok(())
    }

    /// `process_ftch()`.
    fn process_ftch(&mut self, size: i32) -> Result<i32, i32> {
        let (xoff, yoff);
        if size == 6 {
            self.gb.skip(2);
            xoff = i32::from(self.gb.get_le16u());
            yoff = i32::from(self.gb.get_le16u());
        } else if size == 12 {
            if self.gb.bytes_left() < 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.gb.skip(4);
            xoff = self.gb.get_be32u() as i32;
            yoff = self.gb.get_be32u() as i32;
        } else {
            return Ok(1);
        }

        if self.stor_size > 0 {
            let mut bitstream = ByteReader::default();
            bitstream.init(&self.stored_frame[..self.stor_size.min(self.stored_frame.len())]);
            let ret = self.process_frame_obj(&mut bitstream, xoff, yoff);
            match ret {
                Ok(()) => Ok(0),
                Err(e) => Err(e),
            }
        } else {
            // no valid image fetched
            Ok(1)
        }
    }

    /// `process_xpal()`.
    fn process_xpal(&mut self, size: i32) -> Result<(), i32> {
        if size < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.gb.skip(2);
        let cmd = self.gb.get_be16();
        let mut size = size - 4;

        if cmd == 1 {
            let mut i = 0usize;
            while i < PALETTE_DELTA {
                for j in 0..3usize {
                    self.shift_pal[i + j] =
                        self.shift_pal[i + j].wrapping_add(self.delta_pal[i + j]);
                    let c = av_clip_uint8(i32::from(self.shift_pal[i + j]) >> 7) & 0xFF;
                    let _ = c;
                }
                let c0 = av_clip_uint8(i32::from(self.shift_pal[i]) >> 7);
                let c1 = av_clip_uint8(i32::from(self.shift_pal[i + 1]) >> 7);
                let c2 = av_clip_uint8(i32::from(self.shift_pal[i + 2]) >> 7);
                let idx = i / 3;
                if idx < PALETTE_SIZE {
                    self.pal[idx] = (0xFFu32 << 24)
                        | ((c0 as u32) << 16)
                        | ((c1 as u32) << 8)
                        | (c2 as u32);
                }
                i += 3;
            }
        } else if cmd == 0 || cmd == 2 {
            if size < (PALETTE_DELTA * 2) as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..PALETTE_DELTA {
                self.delta_pal[i] = self.gb.get_le16u() as i16;
            }
            size -= (PALETTE_DELTA * 2) as i32;

            if size >= (PALETTE_SIZE * 3) as i32 {
                for i in 0..PALETTE_SIZE {
                    self.pal[i] = (0xFFu32 << 24) | self.gb.get_be24u();
                }
                if self.subversion < 2 {
                    self.pal[0] = 0xFFu32 << 24;
                }
            }
            let mut j = 0usize;
            let mut i = 0usize;
            while i < PALETTE_DELTA {
                let v = self.pal[j];
                self.shift_pal[i] = (((v >> 16) & 0xFF) as i16) << 7;
                self.shift_pal[i + 1] = (((v >> 8) & 0xFF) as i16) << 7;
                self.shift_pal[i + 2] = ((v & 0xFF) as i16) << 7;
                i += 3;
                j += 1;
            }
        }
        Ok(())
    }

    /// `decode_anim()`.
    fn decode_anim(&mut self) -> Result<bool, i32> {
        let mut to_store = false;
        let mut have_img = false;
        self.first_fob = 1;

        while self.gb.bytes_left() >= 8 {
            let sig = self.gb.get_be32u();
            let size = self.gb.get_be32u() as i32;
            let pos = self.gb.tell();

            if (self.gb.bytes_left() as i64) < i64::from(size) {
                break;
            }
            match sig {
                x if x == mkbetag(b'N', b'P', b'A', b'L') => {
                    if size != (PALETTE_SIZE * 3) as i32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 0..PALETTE_SIZE {
                        self.pal[i] = (0xFFu32 << 24) | self.gb.get_be24u();
                    }
                    if self.subversion < 2 {
                        self.pal[0] = 0xFFu32 << 24;
                    }
                }
                x if x == mkbetag(b'F', b'O', b'B', b'J') => {
                    if size < 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut fc = ByteReader::default();
                    fc.init_sub(&self.gb, size as usize);
                    self.process_frame_obj(&mut fc, 0, 0)?;
                    have_img = true;

                    if to_store {
                        to_store = false;
                        if self.subversion < 2 {
                            if size as usize <= self.stored_frame.len() {
                                fc.seek(0);
                                fc.get_bufferu(&mut self.stored_frame, size as usize);
                                self.stor_size = size as usize;
                            } else {
                                return Err(rustmpeg_util::error::averror(12)); // ENOMEM
                            }
                        } else {
                            let n = self.buf_size().min(self.stored_frame.len());
                            let src = self.fbuf[..n].to_vec();
                            self.stored_frame[..n].copy_from_slice(&src);
                            self.stor_size = self.buf_size();
                        }
                    }
                    self.gb.skip(size as usize);
                }
                x if x == mkbetag(b'X', b'P', b'A', b'L') => {
                    self.process_xpal(size)?;
                }
                x if x == mkbetag(b'S', b'T', b'O', b'R') => {
                    to_store = true;
                }
                x if x == mkbetag(b'F', b'T', b'C', b'H') => {
                    if self.subversion < 2 {
                        let ret = self.process_ftch(size)?;
                        have_img = ret == 0;
                    } else if self.stor_size > 0 {
                        let n = self.buf_size().min(self.stored_frame.len());
                        let src = self.stored_frame[..n].to_vec();
                        self.fbuf[..n].copy_from_slice(&src);
                        have_img = true;
                    }
                }
                _ => {
                    self.gb.skip(size as usize);
                }
            }
            self.gb.seek(pos.saturating_add(size.max(0) as usize));
            if (pos + size as usize) & 1 != 0 && self.gb.peek_byte() == 0 {
                self.gb.skip(1);
            }
        }

        if have_img {
            self.copy_output(false)?;
            if let Some(f) = self.out_frame.as_mut() {
                let mut palette = vec![0u8; 1024];
                for (i, c) in self.pal.iter().enumerate() {
                    palette[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
                }
                f.buf[1] = Some(AVBuffer::from_bytes(&palette));
            }
        }
        Ok(have_img)
    }
}

impl Decoder for SanmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.version = i32::from(par.extradata.is_empty());
        if self.version == 0 && par.extradata.len() < 1026 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        if self.version == 0 {
            self.subversion = i32::from(u16::from_le_bytes([
                par.extradata.first().copied().unwrap_or(0),
                par.extradata.get(1).copied().unwrap_or(0),
            ]));
            for i in 0..PALETTE_SIZE {
                let o = 2 + i * 4;
                let v = u32::from_le_bytes([
                    par.extradata.get(o).copied().unwrap_or(0),
                    par.extradata.get(o + 1).copied().unwrap_or(0),
                    par.extradata.get(o + 2).copied().unwrap_or(0),
                    par.extradata.get(o + 3).copied().unwrap_or(0),
                ]);
                self.pal[i] = (0xFFu32 << 24) | v;
            }
            if self.subversion < 2 {
                self.pal[0] = 0xFFu32 << 24;
            }
        } else if self.width > 800 || self.height > 600 || self.width < 8 || self.height < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.init_sizes(self.width, self.height);
        self.init_buffers();
        self.c4param = 0xffff;
        self.have_dimensions = 0;
        self.first_fob = 0;
        self.prev_seq = 0;
        self.frame_flags = 0;
        self.pict_type = 0;
        self.out_frame = None;
        self.queue.clear();
        self.opened = true;
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.frame_flags = 0;
                self.pict_type = 0;
                self.out_frame = None;
                self.gb.init(pkt.data());
                let got = if self.version == 0 {
                    self.decode_anim()?
                } else {
                    self.decode_bl16()?
                };
                if got {
                    if let Some(f) = self.out_frame.take() {
                        self.queue.push_back(f);
                    }
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.out_frame = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SANM
    }

    fn name(&self) -> &'static str {
        "sanm"
    }
}
