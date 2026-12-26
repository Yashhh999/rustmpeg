//! LucasArts Smush video decoder - literal port of `libavcodec/sanm.c`
//! (FFmpeg release/9.1).
//!
//! Two bitstream families share the `sanm` codec id:
//! - SMUSH v1 (`Bl16`, no extradata): 16-bit RGB565 block codecs, output
//!   `AV_PIX_FMT_RGB565LE`.
//! - `ANIM`/`ANM` with 1026 bytes of extradata: 8-bit paletted frames built
//!   from `FOBJ`/`FTCH`/`STOR`/`NPAL`/`XPAL` chunks, output
//!   `AV_PIX_FMT_PAL8`.
//!
//! The C code aliases the frame buffers through `uint16_t *` and `uint8_t *`
//! pointers; here the buffers are byte vectors and every access is
//! bounds-checked (short/truncated packets return errors or drop the
//! out-of-picture pixels, never panicking).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SANM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::frame_flag;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB565LE};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

const NGLYPHS: usize = 256;
const GLYPH_COORD_VECT_SIZE: usize = 16;
const PALETTE_SIZE: usize = 256;
const PALETTE_DELTA: usize = 768;

// ---------------------------------------------------------------------------
// Tables (sanm.c)
// ---------------------------------------------------------------------------

const GLYPH4_X: [i8; GLYPH_COORD_VECT_SIZE] = [0, 1, 2, 3, 3, 3, 3, 2, 1, 0, 0, 0, 1, 2, 2, 1];
const GLYPH4_Y: [i8; GLYPH_COORD_VECT_SIZE] = [0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 2, 1, 1, 1, 2, 2];
const GLYPH8_X: [i8; GLYPH_COORD_VECT_SIZE] = [0, 2, 5, 7, 7, 7, 7, 7, 7, 5, 2, 0, 0, 0, 0, 0];
const GLYPH8_Y: [i8; GLYPH_COORD_VECT_SIZE] = [0, 0, 0, 0, 1, 3, 4, 6, 7, 7, 7, 7, 6, 4, 3, 1];

const C47_MV: [[i8; 2]; 256] = [
    [0, 0], [-1, -43], [6, -43], [-9, -42], [13, -41], [-16, -40], [19, -39], [-23, -36],
    [26, -34], [-2, -33], [4, -33], [-29, -32], [-9, -32], [11, -31], [-16, -29], [32, -29],
    [18, -28], [-34, -26], [-22, -25], [-1, -25], [3, -25], [-7, -24], [8, -24], [24, -23],
    [36, -23], [-12, -22], [13, -21], [-38, -20], [0, -20], [-27, -19], [-4, -19], [4, -19],
    [-17, -18], [-8, -17], [8, -17], [18, -17], [28, -17], [39, -17], [-12, -15], [12, -15],
    [-21, -14], [-1, -14], [1, -14], [-41, -13], [-5, -13], [5, -13], [21, -13], [-31, -12],
    [-15, -11], [-8, -11], [8, -11], [15, -11], [-2, -10], [1, -10], [31, -10], [-23, -9],
    [-11, -9], [-5, -9], [4, -9], [11, -9], [42, -9], [6, -8], [24, -8], [-18, -7],
    [-7, -7], [-3, -7], [-1, -7], [2, -7], [18, -7], [-43, -6], [-13, -6], [-4, -6],
    [4, -6], [8, -6], [-33, -5], [-9, -5], [-2, -5], [0, -5], [2, -5], [5, -5],
    [13, -5], [-25, -4], [-6, -4], [-3, -4], [3, -4], [9, -4], [-19, -3], [-7, -3],
    [-4, -3], [-2, -3], [-1, -3], [0, -3], [1, -3], [2, -3], [4, -3], [6, -3],
    [33, -3], [-14, -2], [-10, -2], [-5, -2], [-3, -2], [-2, -2], [-1, -2], [0, -2],
    [1, -2], [2, -2], [3, -2], [5, -2], [7, -2], [14, -2], [19, -2], [25, -2],
    [43, -2], [-7, -1], [-3, -1], [-2, -1], [-1, -1], [0, -1], [1, -1], [2, -1],
    [3, -1], [10, -1], [-5, 0], [-3, 0], [-2, 0], [-1, 0], [1, 0], [2, 0],
    [3, 0], [5, 0], [7, 0], [-10, 1], [-7, 1], [-3, 1], [-2, 1], [-1, 1],
    [0, 1], [1, 1], [2, 1], [3, 1], [-43, 2], [-25, 2], [-19, 2], [-14, 2],
    [-5, 2], [-3, 2], [-2, 2], [-1, 2], [0, 2], [1, 2], [2, 2], [3, 2],
    [5, 2], [7, 2], [10, 2], [14, 2], [-33, 3], [-6, 3], [-4, 3], [-2, 3],
    [-1, 3], [0, 3], [1, 3], [2, 3], [4, 3], [19, 3], [-9, 4], [-3, 4],
    [3, 4], [7, 4], [25, 4], [-13, 5], [-5, 5], [-2, 5], [0, 5], [2, 5],
    [5, 5], [9, 5], [33, 5], [-8, 6], [-4, 6], [4, 6], [13, 6], [43, 6],
    [-18, 7], [-2, 7], [0, 7], [2, 7], [7, 7], [18, 7], [-24, 8], [-6, 8],
    [-42, 9], [-11, 9], [-4, 9], [5, 9], [11, 9], [23, 9], [-31, 10], [-1, 10],
    [2, 10], [-15, 11], [-8, 11], [8, 11], [15, 11], [31, 12], [-21, 13], [-5, 13],
    [5, 13], [41, 13], [-1, 14], [1, 14], [21, 14], [-12, 15], [12, 15], [-39, 17],
    [-28, 17], [-18, 17], [-8, 17], [8, 17], [17, 18], [-4, 19], [0, 19], [4, 19],
    [27, 19], [38, 20], [-13, 21], [12, 22], [-36, 23], [-24, 23], [-8, 24], [7, 24],
    [-3, 25], [1, 25], [22, 25], [34, 26], [-18, 28], [-32, 29], [16, 29], [-11, 31],
    [9, 32], [29, 32], [-4, 33], [2, 33], [-26, 34], [23, 36], [-19, 39], [16, 40],
    [-13, 41], [9, 42], [-6, 43], [1, 43], [0, 0], [0, 0], [0, 0], [0, 0],
];

const C37_MV: [i8; 1536] = [
    0, 0, 1, 0, 2, 0, 3, 0, 5, 0, 8, 0, 13, 0, 21, 0, -1, 0, -2, 0, -3, 0, -5, 0,
    -8, 0, -13, 0, -17, 0, -21, 0, 0, 1, 1, 1, 2, 1, 3, 1, 5, 1, 8, 1, 13, 1, 21, 1,
    -1, 1, -2, 1, -3, 1, -5, 1, -8, 1, -13, 1, -17, 1, -21, 1, 0, 2, 1, 2, 2, 2, 3, 2,
    5, 2, 8, 2, 13, 2, 21, 2, -1, 2, -2, 2, -3, 2, -5, 2, -8, 2, -13, 2, -17, 2, -21, 2,
    0, 3, 1, 3, 2, 3, 3, 3, 5, 3, 8, 3, 13, 3, 21, 3, -1, 3, -2, 3, -3, 3, -5, 3,
    -8, 3, -13, 3, -17, 3, -21, 3, 0, 5, 1, 5, 2, 5, 3, 5, 5, 5, 8, 5, 13, 5, 21, 5,
    -1, 5, -2, 5, -3, 5, -5, 5, -8, 5, -13, 5, -17, 5, -21, 5, 0, 8, 1, 8, 2, 8, 3, 8,
    5, 8, 8, 8, 13, 8, 21, 8, -1, 8, -2, 8, -3, 8, -5, 8, -8, 8, -13, 8, -17, 8, -21, 8,
    0, 13, 1, 13, 2, 13, 3, 13, 5, 13, 8, 13, 13, 13, 21, 13, -1, 13, -2, 13, -3, 13, -5, 13,
    -8, 13, -13, 13, -17, 13, -21, 13, 0, 21, 1, 21, 2, 21, 3, 21, 5, 21, 8, 21, 13, 21, 21, 21,
    -1, 21, -2, 21, -3, 21, -5, 21, -8, 21, -13, 21, -17, 21, -21, 21, 0, -1, 1, -1, 2, -1, 3, -1,
    5, -1, 8, -1, 13, -1, 21, -1, -1, -1, -2, -1, -3, -1, -5, -1, -8, -1, -13, -1, -17, -1, -21, -1,
    0, -2, 1, -2, 2, -2, 3, -2, 5, -2, 8, -2, 13, -2, 21, -2, -1, -2, -2, -2, -3, -2, -5, -2,
    -8, -2, -13, -2, -17, -2, -21, -2, 0, -3, 1, -3, 2, -3, 3, -3, 5, -3, 8, -3, 13, -3, 21, -3,
    -1, -3, -2, -3, -3, -3, -5, -3, -8, -3, -13, -3, -17, -3, -21, -3, 0, -5, 1, -5, 2, -5, 3, -5,
    5, -5, 8, -5, 13, -5, 21, -5, -1, -5, -2, -5, -3, -5, -5, -5, -8, -5, -13, -5, -17, -5, -21, -5,
    0, -8, 1, -8, 2, -8, 3, -8, 5, -8, 8, -8, 13, -8, 21, -8, -1, -8, -2, -8, -3, -8, -5, -8,
    -8, -8, -13, -8, -17, -8, -21, -8, 0, -13, 1, -13, 2, -13, 3, -13, 5, -13, 8, -13, 13, -13, 21, -13,
    -1, -13, -2, -13, -3, -13, -5, -13, -8, -13, -13, -13, -17, -13, -21, -13, 0, -17, 1, -17, 2, -17, 3, -17,
    5, -17, 8, -17, 13, -17, 21, -17, -1, -17, -2, -17, -3, -17, -5, -17, -8, -17, -13, -17, -17, -17, -21, -17,
    0, -21, 1, -21, 2, -21, 3, -21, 5, -21, 8, -21, 13, -21, 21, -21, -1, -21, -2, -21, -3, -21, -5, -21,
    -8, -21, -13, -21, -17, -21, 0, 0, 0, 0, -8, -29, 8, -29, -18, -25, 17, -25, 0, -23, -6, -22, 6, -22,
    -13, -19, 12, -19, 0, -18, 25, -18, -25, -17, -5, -17, 5, -17, -10, -15, 10, -15, 0, -14, -4, -13, 4, -13,
    19, -13, -19, -12, -8, -11, -2, -11, 0, -11, 2, -11, 8, -11, -15, -10, -4, -10, 4, -10, 15, -10, -6, -9,
    -1, -9, 1, -9, 6, -9, -29, -8, -11, -8, -8, -8, -3, -8, 3, -8, 8, -8, 11, -8, 29, -8, -5, -7,
    -2, -7, 0, -7, 2, -7, 5, -7, -22, -6, -9, -6, -6, -6, -3, -6, -1, -6, 1, -6, 3, -6, 6, -6,
    9, -6, 22, -6, -17, -5, -7, -5, -4, -5, -2, -5, 0, -5, 2, -5, 4, -5, 7, -5, 17, -5, -13, -4,
    -10, -4, -5, -4, -3, -4, -1, -4, 0, -4, 1, -4, 3, -4, 5, -4, 10, -4, 13, -4, -8, -3, -6, -3,
    -4, -3, -3, -3, -2, -3, -1, -3, 0, -3, 1, -3, 2, -3, 4, -3, 6, -3, 8, -3, -11, -2, -7, -2,
    -5, -2, -3, -2, -2, -2, -1, -2, 0, -2, 1, -2, 2, -2, 3, -2, 5, -2, 7, -2, 11, -2, -9, -1,
    -6, -1, -4, -1, -3, -1, -2, -1, -1, -1, 0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 6, -1, 9, -1,
    -31, 0, -23, 0, -18, 0, -14, 0, -11, 0, -7, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0, 0, -31,
    1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 7, 0, 11, 0, 14, 0, 18, 0, 23, 0, 31, 0, -9, 1,
    -6, 1, -4, 1, -3, 1, -2, 1, -1, 1, 0, 1, 1, 1, 2, 1, 3, 1, 4, 1, 6, 1, 9, 1,
    -11, 2, -7, 2, -5, 2, -3, 2, -2, 2, -1, 2, 0, 2, 1, 2, 2, 2, 3, 2, 5, 2, 7, 2,
    11, 2, -8, 3, -6, 3, -4, 3, -2, 3, -1, 3, 0, 3, 1, 3, 2, 3, 3, 3, 4, 3, 6, 3,
    8, 3, -13, 4, -10, 4, -5, 4, -3, 4, -1, 4, 0, 4, 1, 4, 3, 4, 5, 4, 10, 4, 13, 4,
    -17, 5, -7, 5, -4, 5, -2, 5, 0, 5, 2, 5, 4, 5, 7, 5, 17, 5, -22, 6, -9, 6, -6, 6,
    -3, 6, -1, 6, 1, 6, 3, 6, 6, 6, 9, 6, 22, 6, -5, 7, -2, 7, 0, 7, 2, 7, 5, 7,
    -29, 8, -11, 8, -8, 8, -3, 8, 3, 8, 8, 8, 11, 8, 29, 8, -6, 9, -1, 9, 1, 9, 6, 9,
    -15, 10, -4, 10, 4, 10, 15, 10, -8, 11, -2, 11, 0, 11, 2, 11, 8, 11, 19, 12, -19, 13, -4, 13,
    4, 13, 0, 14, -10, 15, 10, 15, -5, 17, 5, 17, 25, 17, -25, 18, 0, 18, -12, 19, 13, 19, -6, 22,
    6, 22, 0, 23, -17, 25, 18, 25, -8, 29, 8, 29, 0, 31, 0, 0, 0, 0, -6, -22, 6, -22, -13, -19,
    12, -19, 0, -18, -5, -17, 5, -17, -10, -15, 10, -15, 0, -14, -4, -13, 4, -13, 19, -13, -19, -12, -8, -11,
    -2, -11, 0, -11, 2, -11, 8, -11, -15, -10, -4, -10, 4, -10, 15, -10, -6, -9, -1, -9, 1, -9, 6, -9,
    -11, -8, -8, -8, -3, -8, 0, -8, 3, -8, 8, -8, 11, -8, -5, -7, -2, -7, 0, -7, 2, -7, 5, -7,
    -22, -6, -9, -6, -6, -6, -3, -6, -1, -6, 1, -6, 3, -6, 6, -6, 9, -6, 22, -6, -17, -5, -7, -5,
    -4, -5, -2, -5, -1, -5, 0, -5, 1, -5, 2, -5, 4, -5, 7, -5, 17, -5, -13, -4, -10, -4, -5, -4,
    -3, -4, -2, -4, -1, -4, 0, -4, 1, -4, 2, -4, 3, -4, 5, -4, 10, -4, 13, -4, -8, -3, -6, -3,
    -4, -3, -3, -3, -2, -3, -1, -3, 0, -3, 1, -3, 2, -3, 3, -3, 4, -3, 6, -3, 8, -3, -11, -2,
    -7, -2, -5, -2, -4, -2, -3, -2, -2, -2, -1, -2, 0, -2, 1, -2, 2, -2, 3, -2, 4, -2, 5, -2,
    7, -2, 11, -2, -9, -1, -6, -1, -5, -1, -4, -1, -3, -1, -2, -1, -1, -1, 0, -1, 1, -1, 2, -1,
    3, -1, 4, -1, 5, -1, 6, -1, 9, -1, -23, 0, -18, 0, -14, 0, -11, 0, -7, 0, -5, 0, -4, 0,
    -3, 0, -2, 0, -1, 0, 0, -23, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 7, 0, 11, 0, 14, 0,
    18, 0, 23, 0, -9, 1, -6, 1, -5, 1, -4, 1, -3, 1, -2, 1, -1, 1, 0, 1, 1, 1, 2, 1,
    3, 1, 4, 1, 5, 1, 6, 1, 9, 1, -11, 2, -7, 2, -5, 2, -4, 2, -3, 2, -2, 2, -1, 2,
    0, 2, 1, 2, 2, 2, 3, 2, 4, 2, 5, 2, 7, 2, 11, 2, -8, 3, -6, 3, -4, 3, -3, 3,
    -2, 3, -1, 3, 0, 3, 1, 3, 2, 3, 3, 3, 4, 3, 6, 3, 8, 3, -13, 4, -10, 4, -5, 4,
    -3, 4, -2, 4, -1, 4, 0, 4, 1, 4, 2, 4, 3, 4, 5, 4, 10, 4, 13, 4, -17, 5, -7, 5,
    -4, 5, -2, 5, -1, 5, 0, 5, 1, 5, 2, 5, 4, 5, 7, 5, 17, 5, -22, 6, -9, 6, -6, 6,
    -3, 6, -1, 6, 1, 6, 3, 6, 6, 6, 9, 6, 22, 6, -5, 7, -2, 7, 0, 7, 2, 7, 5, 7,
    -11, 8, -8, 8, -3, 8, 0, 8, 3, 8, 8, 8, 11, 8, -6, 9, -1, 9, 1, 9, 6, 9, -15, 10,
    -4, 10, 4, 10, 15, 10, -8, 11, -2, 11, 0, 11, 2, 11, 8, 11, 19, 12, -19, 13, -4, 13, 4, 13,
    0, 14, -10, 15, 10, 15, -5, 17, 5, 17, 0, 18, -12, 19, 13, 19, -6, 22, 6, 22, 0, 23, 0, 0,
];

// ---------------------------------------------------------------------------
// Byte reader (libavcodec/bytestream.h, GetByteContext)
// ---------------------------------------------------------------------------

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn bytes_left(&self) -> i32 {
        self.data.len().saturating_sub(self.pos) as i32
    }

    #[inline]
    fn tell(&self) -> i32 {
        self.pos as i32
    }

    fn skip(&mut self, n: i32) {
        if n > 0 {
            self.pos = self.pos.saturating_add(n as usize).min(self.data.len());
        }
    }

    fn seek(&mut self, pos: i32) {
        let p = if pos < 0 { 0 } else { pos as usize };
        self.pos = p.min(self.data.len());
    }

    fn peek_byte(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }

    // bytestream2_get_byte() - checked: consumes the rest on short input.
    fn get_byte(&mut self) -> u8 {
        if self.bytes_left() < 1 {
            self.pos = self.data.len();
            return 0;
        }
        self.get_byteu()
    }

    fn get_byteu(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    fn get_le16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        self.get_le16u()
    }

    fn get_le16u(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_le32u(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }

    fn get_be16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        self.get_be16u()
    }

    fn get_be16u(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_be24u(&mut self) -> u32 {
        if self.bytes_left() < 3 {
            self.pos = self.data.len();
            return 0;
        }
        let v = ((self.data[self.pos] as u32) << 16)
            | ((self.data[self.pos + 1] as u32) << 8)
            | (self.data[self.pos + 2] as u32);
        self.pos += 3;
        v
    }

    fn get_be32u(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_be_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }

    fn get_bufferu(&mut self, out: &mut [u8]) {
        for b in out.iter_mut() {
            *b = self.get_byteu();
        }
    }

    fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos.min(self.data.len())..]
    }
}

#[inline]
fn clip_uint8(v: i32) -> u8 {
    if v & !0xFF != 0 {
        (!v >> 31) as u8
    } else {
        v as u8
    }
}

#[inline]
fn read_u16_le(buf: &[u8], idx: i64) -> u16 {
    if idx < 0 {
        return 0;
    }
    let i = idx as usize;
    match (buf.get(i), buf.get(i + 1)) {
        (Some(&a), Some(&b)) => u16::from_le_bytes([a, b]),
        _ => 0,
    }
}

#[inline]
fn write_u16_le(buf: &mut [u8], idx: i64, v: u16) {
    if idx < 0 {
        return;
    }
    let i = idx as usize;
    let b = v.to_le_bytes();
    if let Some(p) = buf.get_mut(i) {
        *p = b[0];
    }
    if let Some(p) = buf.get_mut(i + 1) {
        *p = b[1];
    }
}

#[inline]
fn get_u8(buf: &[u8], idx: i64) -> u8 {
    if idx < 0 {
        0
    } else {
        buf.get(idx as usize).copied().unwrap_or(0)
    }
}

#[inline]
fn set_u8(buf: &mut [u8], idx: i64, v: u8) {
    if idx >= 0 {
        if let Some(p) = buf.get_mut(idx as usize) {
            *p = v;
        }
    }
}

#[inline]
fn copy_bytes(dst: &mut [u8], dst_off: i64, src: &[u8], src_off: i64, len: i64) {
    for k in 0..len.max(0) {
        let v = get_u8(src, src_off + k);
        set_u8(dst, dst_off + k, v);
    }
}

#[inline]
fn fill_bytes(dst: &mut [u8], dst_off: i64, v: u8, len: i64) {
    for k in 0..len.max(0) {
        set_u8(dst, dst_off + k, v);
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

struct SanmContext {
    version: i32,
    subversion: i32,
    have_dimensions: bool,
    first_fob: bool,
    pal: [u32; PALETTE_SIZE],
    delta_pal: [i16; PALETTE_DELTA],
    shift_pal: [i16; PALETTE_DELTA],

    pitch: i32,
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
    fbuf_size: u32,
    frm0_size: u32,
    frm1_size: u32,
    frm2_size: u32,
    stor_size: u32,
    stored_frame_size: u32,

    rle_buf: Vec<u8>,
    rle_buf_size: u32,

    npixels: i64,
    buf_size: i64,

    codebook: [u16; 256],
    small_codebook: [u16; 4],

    p4x4glyphs: [[i8; 16]; NGLYPHS],
    p8x8glyphs: [[i8; 64]; NGLYPHS],
    c47itbl: Vec<u8>,
    c23lut: [u8; 256],
    c4tbl: [[[u8; 16]; 256]; 2],
    c4param: u16,
    c47cb: [u8; 4],
    c45tbl1: [u8; 0x300],
    c45tbl2: Vec<u8>,

    frame_flags: i32,
    frame_pict_type: i32,
}

impl Default for SanmContext {
    fn default() -> Self {
        Self {
            version: 0,
            subversion: 0,
            have_dimensions: false,
            first_fob: false,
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
            fbuf_size: 0,
            frm0_size: 0,
            frm1_size: 0,
            frm2_size: 0,
            stor_size: 0,
            stored_frame_size: 0,
            rle_buf: Vec::new(),
            rle_buf_size: 0,
            npixels: 0,
            buf_size: 0,
            codebook: [0; 256],
            small_codebook: [0; 4],
            p4x4glyphs: [[0; 16]; NGLYPHS],
            p8x8glyphs: [[0; 64]; NGLYPHS],
            c47itbl: vec![0u8; 0x10000],
            c23lut: [0; 256],
            c4tbl: [[[0; 16]; 256]; 2],
            c4param: 0xffff,
            c47cb: [0; 4],
            c45tbl1: [0; 0x300],
            c45tbl2: vec![0u8; 0x8000],
            frame_flags: 0,
            frame_pict_type: picture_type::NONE,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlyphEdge {
    Left,
    Top,
    Right,
    Bottom,
    NoEdge,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlyphDir {
    Left,
    Up,
    Right,
    Down,
    NoDir,
}

fn which_edge(x: i32, y: i32, edge_size: i32) -> GlyphEdge {
    let edge_max = edge_size - 1;
    if y == 0 {
        GlyphEdge::Bottom
    } else if y == edge_max {
        GlyphEdge::Top
    } else if x == 0 {
        GlyphEdge::Left
    } else if x == edge_max {
        GlyphEdge::Right
    } else {
        GlyphEdge::NoEdge
    }
}

fn which_direction(edge0: GlyphEdge, edge1: GlyphEdge) -> GlyphDir {
    use GlyphEdge::*;
    if (edge0 == Left && edge1 == Right)
        || (edge1 == Left && edge0 == Right)
        || (edge0 == Bottom && edge1 != Top)
        || (edge1 == Bottom && edge0 != Top)
    {
        GlyphDir::Up
    } else if (edge0 == Top && edge1 != Bottom) || (edge1 == Top && edge0 != Bottom) {
        GlyphDir::Down
    } else if (edge0 == Left && edge1 != Right) || (edge1 == Left && edge0 != Right) {
        GlyphDir::Left
    } else if (edge0 == Top && edge1 == Bottom)
        || (edge1 == Top && edge0 == Bottom)
        || (edge0 == Right && edge1 != Left)
        || (edge1 == Right && edge0 != Left)
    {
        GlyphDir::Right
    } else {
        GlyphDir::NoDir
    }
}

impl SanmContext {
    fn init_sizes(&mut self, width: i32, height: i32) {
        self.width = width;
        self.height = height;
        self.npixels = (width as i64) * (height as i64);
        self.aligned_width = (width + 7) & !7;
        self.aligned_height = (height + 7) & !7;
        self.buf_size = (self.aligned_width as i64) * (self.aligned_height as i64) * 2;
        self.pitch = width;
    }

    fn init_buffers(&mut self) -> Result<(), i32> {
        let size = self.buf_size.max(0) as usize;
        self.fbuf.resize(size, 0);
        self.fbuf.fill(0);
        self.frm0.resize(size, 0);
        self.frm0.fill(0);
        self.frm1.resize(size, 0);
        self.frm1.fill(0);
        self.frm2.resize(size, 0);
        self.frm2.fill(0);
        self.fbuf_size = size as u32;
        self.frm0_size = size as u32;
        self.frm1_size = size as u32;
        self.frm2_size = size as u32;
        if self.version == 0 {
            self.stored_frame.resize(size, 0);
            self.stored_frame.fill(0);
            self.stored_frame_size = size as u32;
            self.stor_size = 0;
        }
        Ok(())
    }

    fn make_glyphs4(&mut self, xvec: &[i8; 16], yvec: &[i8; 16]) {
        let side_length = 4i32;
        for i in 0..GLYPH_COORD_VECT_SIZE {
            let x0 = xvec[i] as i32;
            let y0 = yvec[i] as i32;
            let edge0 = which_edge(x0, y0, side_length);
            for j in 0..GLYPH_COORD_VECT_SIZE {
                let x1 = xvec[j] as i32;
                let y1 = yvec[j] as i32;
                let edge1 = which_edge(x1, y1, side_length);
                let dir = which_direction(edge0, edge1);
                let npoints = (x1 - x0).abs().max((y1 - y0).abs());
                let gi = i * GLYPH_COORD_VECT_SIZE + j;
                for ipoint in 0..=npoints {
                    let (px, py) = if npoints != 0 {
                        (
                            (x0 * ipoint + x1 * (npoints - ipoint) + (npoints >> 1)) / npoints,
                            (y0 * ipoint + y1 * (npoints - ipoint) + (npoints >> 1)) / npoints,
                        )
                    } else {
                        (x0, y0)
                    };
                    match dir {
                        GlyphDir::Up => {
                            let mut irow = py;
                            while irow >= 0 {
                                let idx = px + irow * side_length;
                                if idx >= 0 && (idx as usize) < 16 {
                                    self.p4x4glyphs[gi][idx as usize] = 1;
                                }
                                irow -= 1;
                            }
                        }
                        GlyphDir::Down => {
                            let mut irow = py;
                            while irow < side_length {
                                let idx = px + irow * side_length;
                                if idx >= 0 && (idx as usize) < 16 {
                                    self.p4x4glyphs[gi][idx as usize] = 1;
                                }
                                irow += 1;
                            }
                        }
                        GlyphDir::Left => {
                            let mut icol = px;
                            while icol >= 0 {
                                let idx = icol + py * side_length;
                                if idx >= 0 && (idx as usize) < 16 {
                                    self.p4x4glyphs[gi][idx as usize] = 1;
                                }
                                icol -= 1;
                            }
                        }
                        GlyphDir::Right => {
                            let mut icol = px;
                            while icol < side_length {
                                let idx = icol + py * side_length;
                                if idx >= 0 && (idx as usize) < 16 {
                                    self.p4x4glyphs[gi][idx as usize] = 1;
                                }
                                icol += 1;
                            }
                        }
                        GlyphDir::NoDir => {}
                    }
                }
            }
        }
    }

    fn make_glyphs8(&mut self, xvec: &[i8; 16], yvec: &[i8; 16]) {
        let side_length = 8i32;
        for i in 0..GLYPH_COORD_VECT_SIZE {
            let x0 = xvec[i] as i32;
            let y0 = yvec[i] as i32;
            let edge0 = which_edge(x0, y0, side_length);
            for j in 0..GLYPH_COORD_VECT_SIZE {
                let x1 = xvec[j] as i32;
                let y1 = yvec[j] as i32;
                let edge1 = which_edge(x1, y1, side_length);
                let dir = which_direction(edge0, edge1);
                let npoints = (x1 - x0).abs().max((y1 - y0).abs());
                let gi = i * GLYPH_COORD_VECT_SIZE + j;
                for ipoint in 0..=npoints {
                    let (px, py) = if npoints != 0 {
                        (
                            (x0 * ipoint + x1 * (npoints - ipoint) + (npoints >> 1)) / npoints,
                            (y0 * ipoint + y1 * (npoints - ipoint) + (npoints >> 1)) / npoints,
                        )
                    } else {
                        (x0, y0)
                    };
                    match dir {
                        GlyphDir::Up => {
                            let mut irow = py;
                            while irow >= 0 {
                                let idx = px + irow * side_length;
                                if idx >= 0 && (idx as usize) < 64 {
                                    self.p8x8glyphs[gi][idx as usize] = 1;
                                }
                                irow -= 1;
                            }
                        }
                        GlyphDir::Down => {
                            let mut irow = py;
                            while irow < side_length {
                                let idx = px + irow * side_length;
                                if idx >= 0 && (idx as usize) < 64 {
                                    self.p8x8glyphs[gi][idx as usize] = 1;
                                }
                                irow += 1;
                            }
                        }
                        GlyphDir::Left => {
                            let mut icol = px;
                            while icol >= 0 {
                                let idx = icol + py * side_length;
                                if idx >= 0 && (idx as usize) < 64 {
                                    self.p8x8glyphs[gi][idx as usize] = 1;
                                }
                                icol -= 1;
                            }
                        }
                        GlyphDir::Right => {
                            let mut icol = px;
                            while icol < side_length {
                                let idx = icol + py * side_length;
                                if idx >= 0 && (idx as usize) < 64 {
                                    self.p8x8glyphs[gi][idx as usize] = 1;
                                }
                                icol += 1;
                            }
                        }
                        GlyphDir::NoDir => {}
                    }
                }
            }
        }
    }

    fn codec33_gen_tiles(&mut self, param1: i8) {
        let p1 = param1 as i32;
        let mut flat = [0u8; 2 * 256 * 16];
        let mut pos = 0usize;
        for i in 0..8 {
            for k in 0..8 {
                let j = i + p1;
                let l = k + p1;
                let p = (j + l) >> 1;
                let n = (j + p) >> 1;
                let m = (p + l) >> 1;
                for v in [p, p, n, j, p, p, n, j, m, m, p, j, l, l, m, p] {
                    flat[pos] = v as u8;
                    pos += 1;
                }
            }
        }
        for i in 0..8 {
            for k in 0..8 {
                let j = i + p1;
                let l = k + p1;
                let n = (j + l) >> 1;
                let m = (l + n) >> 1;
                for v in [j, j, j, j, n, n, n, n, m, m, m, m, l, l, l, l] {
                    flat[pos] = v as u8;
                    pos += 1;
                }
            }
        }
        for i in 0..8 {
            for k in 0..8 {
                let j = i + p1;
                let l = k + p1;
                let m = (j + l) >> 1;
                let n = (j + m) >> 1;
                let o = (l + m) >> 1;
                for v in [j, j, n, m, j, j, n, m, n, n, m, o, m, m, o, l] {
                    flat[pos] = v as u8;
                    pos += 1;
                }
            }
        }
        for i in 0..8 {
            for k in 0..8 {
                let j = i + p1;
                let l = k + p1;
                let m = (j + l) >> 1;
                let n = (l + m) >> 1;
                for v in [j, m, n, l, j, m, n, l, j, m, n, l, j, m, n, l] {
                    flat[pos] = v as u8;
                    pos += 1;
                }
            }
        }
        for row in 0..256 {
            for col in 0..16 {
                self.c4tbl[0][row][col] = flat[row * 16 + col];
            }
        }
    }

    fn codec4_gen_tiles(&mut self, param1: u16) {
        let p1 = param1 as i32;
        let mut flat = [0u8; 2 * 256 * 16];
        let mut pos = 0usize;
        for i in (1..16).step_by(2) {
            for k in 0..16 {
                let j = i + p1;
                let l = k + p1;
                let m = (j + l) / 2;
                let n = (j + m) / 2;
                let o = (l + m) / 2;
                let vals = if j == m || l == m {
                    [l, j, l, j, j, l, j, j, l, j, l, j, l, l, j, l]
                } else {
                    [m, m, n, j, m, m, n, j, o, o, m, n, l, l, o, m]
                };
                for v in vals {
                    flat[pos] = v as u8;
                    pos += 1;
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
                let vals = if m == j || m == l {
                    [j, j, l, j, j, j, j, l, l, j, l, l, j, l, j, l]
                } else {
                    [j, j, n, m, j, j, n, m, n, n, m, o, m, m, o, l]
                };
                for v in vals {
                    flat[pos] = v as u8;
                    pos += 1;
                }
            }
        }
        for row in 0..256 {
            for col in 0..16 {
                self.c4tbl[0][row][col] = flat[row * 16 + col];
            }
        }
    }

    fn codec4_load_tiles(&mut self, gb: &mut ByteReader, param2: u16, clr: u8) -> Result<(), i32> {
        let mut loop_ = (param2 as u32) * 8;
        if param2 > 256 || gb.bytes_left() < loop_ as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut flat = 0usize;
        while loop_ > 0 {
            loop_ -= 1;
            let c = gb.get_byteu();
            let v0 = (c >> 4).wrapping_add(clr);
            let v1 = (c & 0xf).wrapping_add(clr);
            if flat < 256 * 16 {
                self.c4tbl[1][flat / 16][flat % 16] = v0;
            }
            if flat + 1 < 256 * 16 {
                self.c4tbl[1][(flat + 1) / 16][(flat + 1) % 16] = v1;
            }
            flat += 2;
        }
        Ok(())
    }

    fn rotate_bufs(&mut self, rotate_code: i32) {
        if rotate_code == 2 {
            std::mem::swap(&mut self.frm1, &mut self.frm2);
        }
        std::mem::swap(&mut self.frm2, &mut self.frm0);
    }

    fn decode_init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let extra = &par.extradata;
        self.version = if extra.is_empty() { 1 } else { 0 };
        if self.version == 0 && extra.len() < 1026 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = par.width;
        let height = par.height;
        if self.version == 0 {
            if width != 0 || height != 0 {
                if width < 2 || height < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if width <= 640 && height <= 480 {
                    self.have_dimensions = true;
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        } else if width > 800 || height > 600 || width < 8 || height < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.init_sizes(width, height);
        self.init_buffers()?;

        self.make_glyphs4(&GLYPH4_X, &GLYPH4_Y);
        self.make_glyphs8(&GLYPH8_X, &GLYPH8_Y);

        if self.version == 0 {
            self.subversion = u16::from_le_bytes([extra[0], extra[1]]) as i32;
            for i in 0..PALETTE_SIZE {
                let o = 2 + i * 4;
                let p = u32::from_le_bytes([extra[o], extra[o + 1], extra[o + 2], extra[o + 3]]);
                self.pal[i] = 0xFF00_0000 | p;
            }
            if self.subversion < 2 {
                self.pal[0] = 0xFF00_0000;
            }
        }
        self.c4param = 0xffff;
        Ok(())
    }

    // rle_decode()
    fn rle_decode(gb: &mut ByteReader, dst: &mut [u8], out_size: i32) -> Result<(), i32> {
        let mut left = out_size;
        let mut dpos: i64 = 0;
        while left > 0 {
            let opcode = gb.get_byte();
            let run_len = (opcode >> 1) as i32 + 1;
            if run_len > left || gb.bytes_left() <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if opcode & 1 != 0 {
                let color = gb.get_byte();
                for k in 0..run_len {
                    set_u8(dst, dpos + k as i64, color);
                }
            } else {
                if gb.bytes_left() < run_len {
                    return Err(AVERROR_INVALIDDATA);
                }
                for k in 0..run_len {
                    let b = gb.get_byteu();
                    set_u8(dst, dpos + k as i64, b);
                }
            }
            dpos += run_len as i64;
            left -= run_len;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn old_codec4(
        &mut self,
        gb: &mut ByteReader,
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
        let p = self.pitch as i64;
        if self.c4param != param as u16 {
            if codec > 32 {
                self.codec33_gen_tiles(param as i8);
            } else {
                self.codec4_gen_tiles(param as u16);
            }
            self.c4param = param as u16;
        }
        if param2 > 0 {
            self.codec4_load_tiles(gb, param2, param)?;
        }
        if codec > 32 {
            codec -= 29;
        }
        let _ = codec;
        let mut j = 0i32;
        while j < w {
            let mut mask: u8 = 0;
            let mut bits: i32 = 0;
            let x = left + j;
            let mut i = 0i32;
            while i < h {
                let y = top + i;
                let bit: usize;
                if param2 > 0 {
                    if bits == 0 {
                        if gb.bytes_left() < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        mask = gb.get_byteu();
                        bits = 8;
                    }
                    bit = ((mask & 0x80) != 0) as usize;
                    mask = mask.wrapping_shl(1);
                    bits -= 1;
                } else {
                    bit = 0;
                }
                if gb.bytes_left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let idx = gb.get_byteu();
                if bit == 0 && idx == 0x80 && codec != 5 {
                    i += 4;
                    continue;
                }
                if y >= my || y + 4 < 0 || x + 4 < 0 || x >= mx {
                    i += 4;
                    continue;
                }
                let gs = self.c4tbl[bit][idx as usize];
                if y >= 0 && x >= 0 && y + 4 < my && x + 4 < mx {
                    for k in 0..4 {
                        for l in 0..4 {
                            set_u8(
                                &mut self.fbuf,
                                (x + l) as i64 + (y + k) as i64 * p,
                                gs[(k * 4 + l) as usize],
                            );
                        }
                    }
                } else {
                    for k in 0..4 {
                        for l in 0..4 {
                            let yo = y + k;
                            let xo = x + l;
                            if yo >= 0 && yo < my && xo >= 0 && xo < mx {
                                set_u8(
                                    &mut self.fbuf,
                                    xo as i64 + yo as i64 * p,
                                    gs[(k * 4 + l) as usize],
                                );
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

    #[allow(clippy::too_many_arguments)]
    fn old_codec23(
        &mut self,
        gb: &mut ByteReader,
        top_in: i32,
        left: i32,
        width: i32,
        height_in: i32,
        param: u8,
        param2: u16,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch as i64;
        let mut lut = [0u8; 256];
        if self.subversion < 2 {
            for i in 0..256 {
                lut[i] = (((i as i32) + param as i32 + 0xd0) & 0xff) as u8;
            }
        } else if param2 == 256 {
            if gb.bytes_left() < 256 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut tmp = [0u8; 256];
            gb.get_bufferu(&mut tmp);
            self.c23lut = tmp;
            lut = tmp;
        } else if param2 < 256 {
            for i in 0..256 {
                lut[i] = (((i as i32) + param2 as i32) & 0xff) as u8;
            }
        } else {
            lut = self.c23lut;
        }
        if gb.bytes_left() < 1 {
            return Ok(());
        }
        if top_in + height_in < 0 || top_in >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        let mut top = top_in;
        let mut height = height_in;
        if top < 0 {
            let mut y = -top;
            while y > 0 && gb.bytes_left() > 1 {
                y -= 1;
                let ls = gb.get_le16u() as i32;
                if gb.bytes_left() < ls {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(ls);
            }
            height += top;
            top = 0;
        }
        let mut y = top;
        while gb.bytes_left() > 1 && height > 0 && y < my {
            let mut ls = gb.get_le16u() as i32;
            let mut sk = true;
            let mut pc = left;
            while gb.bytes_left() > 0 && ls > 0 && pc <= width + left {
                let mut j = gb.get_byteu() as i32;
                ls -= 1;
                if !sk {
                    while j > 0 {
                        j -= 1;
                        if pc >= 0 && pc < mx {
                            let idx = (y as i64) * p + pc as i64;
                            let c = get_u8(&self.fbuf, idx);
                            set_u8(&mut self.fbuf, idx, lut[c as usize]);
                        }
                        if pc < mx {
                            pc += 1;
                        }
                    }
                } else if pc < mx {
                    pc += j;
                }
                sk = !sk;
            }
            height -= 1;
            y += 1;
        }
        Ok(())
    }

    fn old_codec21(
        &mut self,
        gb: &mut ByteReader,
        top_in: i32,
        left: i32,
        width: i32,
        height_in: i32,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch as i64;
        if top_in + height_in < 0 || top_in >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        let mut height = height_in;
        let mut y = top_in;
        while gb.bytes_left() > 2 && height > 0 && y < my {
            let mut ls = gb.get_le16u() as i32;
            if y < 0 {
                if ls >= gb.bytes_left() {
                    return Ok(());
                }
                gb.skip(ls);
                height -= 1;
                y += 1;
                continue;
            }
            let mut sk = true;
            let mut pc = left;
            while gb.bytes_left() > 1 && ls > 1 && pc <= width + left {
                let mut j = gb.get_le16u() as i32;
                ls -= 2;
                if sk {
                    if pc < mx {
                        pc += j;
                    }
                } else {
                    while gb.bytes_left() > 0 && ls > 0 && j >= 0 {
                        let c = gb.get_byteu();
                        if pc >= 0 && pc < mx {
                            set_u8(&mut self.fbuf, (y as i64) * p + pc as i64, c);
                        }
                        ls -= 1;
                        j -= 1;
                        if pc < mx {
                            pc += 1;
                        }
                    }
                }
                sk = !sk;
            }
            height -= 1;
            y += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn old_codec1(
        &mut self,
        gb: &mut ByteReader,
        top_in: i32,
        left: i32,
        width: i32,
        height_in: i32,
        opaque: bool,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch as i64;
        if top_in + height_in < 0 || top_in >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        let mut top = top_in;
        let mut height = height_in;
        if top < 0 {
            let mut y = -top;
            while y > 0 && gb.bytes_left() > 1 {
                y -= 1;
                let dlen = gb.get_le16u() as i32;
                if gb.bytes_left() <= dlen {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(dlen);
            }
            height += top;
            top = 0;
        }
        let mut y = top;
        while gb.bytes_left() > 1 && height > 0 && y < my {
            let mut dlen = gb.get_le16u() as i32;
            let mut x = left;
            while gb.bytes_left() > 1 && dlen != 0 {
                let code0 = gb.get_byteu();
                dlen -= 1;
                let flag = code0 & 1 != 0;
                let mut code = (code0 >> 1) as i32 + 1;
                if flag {
                    let c = gb.get_byteu();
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
                    for j in 0..code {
                        if c != 0 || opaque {
                            set_u8(&mut self.fbuf, (y as i64) * p + (x + j) as i64, c);
                        }
                    }
                    x += code;
                } else {
                    if gb.bytes_left() < code {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..code {
                        let c = gb.get_byteu();
                        if x >= 0 && x < mx && (c != 0 || opaque) {
                            set_u8(&mut self.fbuf, (y as i64) * p + x as i64, c);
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

    #[allow(clippy::too_many_arguments)]
    fn old_codec31(
        &mut self,
        gb: &mut ByteReader,
        top_in: i32,
        left: i32,
        width: i32,
        height_in: i32,
        p1: i32,
        opaque: bool,
    ) -> Result<(), i32> {
        let mx = self.width;
        let my = self.height;
        let p = self.pitch as i64;
        if top_in + height_in < 0 || top_in >= my || left + width < 0 || left >= mx {
            return Ok(());
        }
        let mut top = top_in;
        let mut height = height_in;
        if top < 0 {
            let mut y = -top;
            while y > 0 && gb.bytes_left() > 1 {
                y -= 1;
                let dlen = gb.get_le16u() as i32;
                if gb.bytes_left() <= dlen {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(dlen);
            }
            height += top;
            top = 0;
        }
        let mut y = top;
        while gb.bytes_left() > 1 && height > 0 && y < my {
            let mut dlen = gb.get_le16u() as i32;
            let mut x = left;
            while gb.bytes_left() > 1 && dlen != 0 {
                let code0 = gb.get_byteu();
                dlen -= 1;
                let flag = code0 & 1 != 0;
                let code = (code0 >> 1) as i32 + 1;
                if flag {
                    let c = gb.get_byteu();
                    dlen -= 1;
                    for _ in 0..code {
                        if (opaque || (c & 0xf) != 0) && x >= 0 && x < mx {
                            set_u8(
                                &mut self.fbuf,
                                (y as i64) * p + x as i64,
                                (p1 + (c & 0xf) as i32) as u8,
                            );
                        }
                        if x < mx {
                            x += 1;
                        }
                        if (opaque || (c >> 4) != 0) && x >= 0 && x < mx {
                            set_u8(
                                &mut self.fbuf,
                                (y as i64) * p + x as i64,
                                (p1 + (c >> 4) as i32) as u8,
                            );
                        }
                        if x < mx {
                            x += 1;
                        }
                    }
                } else {
                    if gb.bytes_left() < code {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..code {
                        let c = gb.get_byteu();
                        if (opaque || (c & 0xf) != 0) && x >= 0 && x < mx {
                            set_u8(
                                &mut self.fbuf,
                                (y as i64) * p + x as i64,
                                (p1 + (c & 0xf) as i32) as u8,
                            );
                        }
                        if x < mx {
                            x += 1;
                        }
                        if (opaque || (c >> 4) != 0) && x >= 0 && x < mx {
                            set_u8(
                                &mut self.fbuf,
                                (y as i64) * p + x as i64,
                                (p1 + (c >> 4) as i32) as u8,
                            );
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

    fn old_codec2(&mut self, gb: &mut ByteReader, top: i32, left: i32) -> Result<(), i32> {
        let mut xpos: i16 = left as i16;
        let mut ypos: i16 = top as i16;
        while gb.bytes_left() > 3 {
            xpos = xpos.wrapping_add(gb.get_le16u() as i16);
            ypos = ypos.wrapping_add(gb.get_byteu() as i16);
            let col = gb.get_byteu();
            if xpos >= 0
                && ypos >= 0
                && (xpos as i32) < self.width
                && (ypos as i32) < self.height
            {
                set_u8(
                    &mut self.fbuf,
                    (xpos as i64) + (ypos as i64) * (self.pitch as i64),
                    col,
                );
            }
        }
        Ok(())
    }

    fn old_codec20(&mut self, gb: &mut ByteReader, top: i32, left: i32, w: i32, h: i32) {
        let size = gb.bytes_left().min(w * h);
        let src = gb.remaining();
        blt_solid(
            &mut self.fbuf,
            src,
            left,
            top,
            0,
            0,
            w,
            h,
            w,
            self.pitch,
            self.height,
            size,
        );
    }

    fn codec37_mv(
        &mut self,
        dst_block_off: i64,
        src_block_off: i64,
        height: i32,
        stride: i32,
        x: i32,
        y: i32,
    ) {
        let limit = (height as i64) * (stride as i64);
        let mut pos = (x as i64) + (y as i64) * (stride as i64);
        for j in 0..4 {
            for i in 0..4 {
                let pi = pos + i as i64;
                let dst_idx = dst_block_off + (j as i64) * (stride as i64) + i as i64;
                if pi < 0 || pi >= limit {
                    set_u8(&mut self.frm0, dst_idx, 0);
                } else {
                    let v = get_u8(
                        &self.frm2,
                        src_block_off + (j as i64) * (stride as i64) + i as i64,
                    );
                    set_u8(&mut self.frm0, dst_idx, v);
                }
            }
            pos += stride as i64;
        }
    }

    fn old_codec37(
        &mut self,
        gb: &mut ByteReader,
        top: i32,
        left: i32,
        width_in: i32,
        height_in: i32,
    ) -> Result<(), i32> {
        let height = height_in;
        let width = (width_in + 3) & !3;
        if width > self.aligned_width {
            return Err(AVERROR_INVALIDDATA);
        }
        if ((height + 3) & !3) > self.aligned_height {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bytes_left() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compr = gb.get_byteu() as i32;
        let mvoff = gb.get_byteu() as i32;
        let seq = gb.get_le16u() as i32;
        let mut decoded_size = gb.get_le32u() as i32;
        gb.skip(4);
        let flags = gb.get_byteu() as i32;
        gb.skip(3);

        let area = height * width;
        if decoded_size > area {
            decoded_size = area;
        }

        if ((seq & 1 != 0) || (flags & 1) == 0) && (compr != 0 && compr != 2) {
            std::mem::swap(&mut self.frm0, &mut self.frm2);
        }

        if mvoff > 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        match compr {
            0 => {
                if gb.bytes_left() < width * height {
                    return Err(AVERROR_INVALIDDATA);
                }
                for k in 0..(width * height) {
                    let b = gb.get_byteu();
                    set_u8(&mut self.frm0, k as i64, b);
                }
                self.frm2.fill(0);
            }
            1 => {
                let mut run = 0i32;
                let mut len = -1i32;
                let mut code = 0i32;
                let mut j = 0i32;
                while j < height {
                    let mut i = 0i32;
                    while i < width {
                        let skip: i32;
                        if len < 0 {
                            if gb.bytes_left() < 1 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            code = gb.get_byte() as i32;
                            len = code >> 1;
                            run = code & 1;
                            skip = 0;
                        } else {
                            skip = run;
                        }
                        if skip == 0 {
                            if gb.bytes_left() < 1 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            code = gb.get_byte() as i32;
                            if code == 0xff {
                                len -= 1;
                                for k in 0..4 {
                                    for l in 0..4 {
                                        if len < 0 {
                                            if gb.bytes_left() < 1 {
                                                return Err(AVERROR_INVALIDDATA);
                                            }
                                            code = gb.get_byte() as i32;
                                            len = code >> 1;
                                            run = code & 1;
                                            if run != 0 {
                                                if gb.bytes_left() < 1 {
                                                    return Err(AVERROR_INVALIDDATA);
                                                }
                                                code = gb.get_byte() as i32;
                                            }
                                        }
                                        if run == 0 {
                                            if gb.bytes_left() < 1 {
                                                return Err(AVERROR_INVALIDDATA);
                                            }
                                            code = gb.get_byte() as i32;
                                        }
                                        set_u8(
                                            &mut self.frm0,
                                            (j * width + i + k * width + l) as i64,
                                            code as u8,
                                        );
                                        len -= 1;
                                    }
                                }
                                i += 4;
                                continue;
                            }
                        }
                        let mv_idx = ((mvoff * 256 + code) * 2) as usize;
                        let mx = C37_MV[mv_idx] as i32;
                        let my = C37_MV[mv_idx + 1] as i32;
                        let dst_off = (j * width + i) as i64;
                        let src_off = ((j + my) * width + i + mx) as i64;
                        self.codec37_mv(dst_off, src_off, height, width, i + mx, j + my);
                        len -= 1;
                        i += 4;
                    }
                }
                j += 4;
            }
            2 => {
                Self::rle_decode(gb, &mut self.frm0, decoded_size)?;
                self.frm2.fill(0);
            }
            3 | 4 => {
                let mut skip_run = 0i32;
                let mut j = 0i32;
                while j < height {
                    let mut i = 0i32;
                    while i < width {
                        let base = (j * width + i) as i64;
                        if skip_run != 0 {
                            skip_run -= 1;
                            for r in 0..4 {
                                for c in 0..4 {
                                    let v = get_u8(&self.frm2, base + (r * width + c) as i64);
                                    set_u8(&mut self.frm0, base + (r * width + c) as i64, v);
                                }
                            }
                            i += 4;
                            continue;
                        }
                        if gb.bytes_left() < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let code = gb.get_byteu();
                        if code == 0xFF {
                            if gb.bytes_left() < 16 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            for k in 0..4 {
                                for l in 0..4 {
                                    let b = gb.get_byteu();
                                    set_u8(&mut self.frm0, base + (k * width + l) as i64, b);
                                }
                            }
                        } else if (flags & 4) != 0 && code == 0xFE {
                            if gb.bytes_left() < 4 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            for k in (0..4).step_by(2) {
                                let c1 = gb.get_byteu();
                                let c2 = gb.get_byteu();
                                for l in 0..2 {
                                    let r = (k + l) as i64;
                                    set_u8(&mut self.frm0, base + r * width as i64, c1);
                                    set_u8(&mut self.frm0, base + r * width as i64 + 1, c1);
                                    set_u8(&mut self.frm0, base + r * width as i64 + 2, c2);
                                    set_u8(&mut self.frm0, base + r * width as i64 + 3, c2);
                                }
                            }
                        } else if (flags & 4) != 0 && code == 0xFD {
                            if gb.bytes_left() < 1 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let t = gb.get_byteu();
                            for k in 0..4 {
                                for l in 0..4 {
                                    set_u8(&mut self.frm0, base + (k * width + l) as i64, t);
                                }
                            }
                        } else {
                            let mv_idx = ((mvoff * 256 + code as i32) * 2) as usize;
                            let mx = C37_MV[mv_idx] as i32;
                            let my = C37_MV[mv_idx + 1] as i32;
                            let src_off = ((j + my) * width + i + mx) as i64;
                            self.codec37_mv(base, src_off, height, width, i + mx, j + my);
                            if compr == 4 && code == 0 {
                                if gb.bytes_left() < 1 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                skip_run = gb.get_byteu() as i32;
                            }
                        }
                        i += 4;
                    }
                    j += 4;
                }
            }
            _ => {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        if (flags & 2) == 0 {
            blt_solid(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width,
                height,
                width,
                self.pitch,
                self.height,
                width * height,
            );
        } else {
            blt_mask(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width,
                height,
                width,
                self.pitch,
                self.height,
                width * height,
                0,
            );
        }
        Ok(())
    }

    fn codec47_read_interptable(gb: &mut ByteReader, itbl: &mut [u8]) {
        for i in 0..256usize {
            for j in 0..(256 - i) {
                let b = gb.get_byte();
                let r = i;
                let c = i + j;
                if let Some(p) = itbl.get_mut(r * 256 + c) {
                    *p = b;
                }
                if let Some(p) = itbl.get_mut(c * 256 + r) {
                    *p = b;
                }
            }
        }
    }

    fn codec47_comp1(
        gb: &mut ByteReader,
        dst: &mut [u8],
        width: i32,
        height: i32,
        stride: i32,
        itbl: &[u8],
    ) {
        let w = width as i64;
        let st = stride as i64;
        let h = height as i64;
        let mut d = st;
        let mut i = 0i64;
        while i < h {
            let mut p1 = gb.get_byte();
            set_u8(dst, d, p1);
            set_u8(dst, d + 1, p1);
            d += 2;
            let mut px = p1 as u16;
            let mut j = 2i64;
            while j < w {
                p1 = gb.get_byte();
                px = ((px << 8) | p1 as u16) as u16;
                let v = itbl.get(px as usize).copied().unwrap_or(0);
                set_u8(dst, d, v);
                set_u8(dst, d + 1, p1);
                d += 2;
                j += 2;
            }
            d += st;
            i += 2;
        }
        for x in 0..w {
            let v = dst.get((st + x) as usize).copied().unwrap_or(0);
            if let Some(p) = dst.get_mut(x as usize) {
                *p = v;
            }
        }
        let mut d = st * 2;
        let mut i = 2i64;
        while i < h - 1 {
            for _ in 0..w {
                let above = get_u8(dst, d - st) as usize;
                let below = get_u8(dst, d + st) as usize;
                let v = itbl.get((above << 8) | below).copied().unwrap_or(0);
                set_u8(dst, d, v);
                d += 1;
            }
            d += st;
            i += 2;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn codec47_block(
        &mut self,
        gb: &mut ByteReader,
        dst_off: i64,
        p1_off: i64,
        p2_off: i64,
        stride: i32,
        size_in: i32,
    ) -> Result<(), i32> {
        let mut size = size_in;
        let st = stride as i64;
        if gb.bytes_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut code = gb.get_byteu();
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
                        set_u8(&mut self.frm0, dst_off, a);
                        set_u8(&mut self.frm0, dst_off + 1, b);
                        set_u8(&mut self.frm0, dst_off + st, c);
                        set_u8(&mut self.frm0, dst_off + st + 1, d);
                    } else {
                        size >>= 1;
                        self.codec47_block(gb, dst_off, p1_off, p2_off, stride, size)?;
                        self.codec47_block(gb, dst_off + size as i64, p1_off + size as i64, p2_off + size as i64, stride, size)?;
                        let d2 = dst_off + (size as i64) * st;
                        let p1b = p1_off + (size as i64) * st;
                        let p2b = p2_off + (size as i64) * st;
                        self.codec47_block(gb, d2, p1b, p2b, stride, size)?;
                        self.codec47_block(gb, d2 + size as i64, p1b + size as i64, p2b + size as i64, stride, size)?;
                    }
                }
                0xFE => {
                    if gb.bytes_left() < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let t = gb.get_byteu();
                    for k in 0..size {
                        fill_bytes(&mut self.frm0, dst_off + (k as i64) * st, t, size as i64);
                    }
                }
                0xFD => {
                    if gb.bytes_left() < 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    code = gb.get_byteu();
                    let colors = [gb.get_byteu(), gb.get_byteu()];
                    let glyph: [i8; 64] = if size == 8 {
                        self.p8x8glyphs[code as usize]
                    } else {
                        let mut g = [0i8; 64];
                        g[..16].copy_from_slice(&self.p4x4glyphs[code as usize]);
                        g
                    };
                    let mut gi = 0usize;
                    for k in 0..size {
                        for t in 0..size {
                            let gl = glyph[gi];
                            gi += 1;
                            let ci = if gl == 0 { 1 } else { 0 };
                            set_u8(
                                &mut self.frm0,
                                dst_off + (k as i64) * st + t as i64,
                                colors[ci],
                            );
                        }
                    }
                }
                0xFC => {
                    for k in 0..size {
                        for t in 0..size {
                            let v = get_u8(&self.frm1, p1_off + (k as i64) * st + t as i64);
                            set_u8(&mut self.frm0, dst_off + (k as i64) * st + t as i64, v);
                        }
                    }
                }
                _ => {
                    let c = self.c47cb[(code & 3) as usize];
                    for k in 0..size {
                        fill_bytes(&mut self.frm0, dst_off + (k as i64) * st, c, size as i64);
                    }
                }
            }
        } else {
            let mx = C47_MV[code as usize][0] as i32;
            let my = C47_MV[code as usize][1] as i32;
            let index = p2_off;
            if index < (-mx - my * stride) as i64
                || (self.buf_size >> 1) - index < (mx + size + (my + size - 1) * stride) as i64
            {
                return Err(AVERROR_INVALIDDATA);
            }
            for k in 0..size {
                for t in 0..size {
                    let v = get_u8(&self.frm2, p2_off + mx as i64 + ((my + k) as i64) * st + t as i64);
                    set_u8(&mut self.frm0, dst_off + (k as i64) * st + t as i64, v);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn old_codec47(
        &mut self,
        gb: &mut ByteReader,
        top: i32,
        left: i32,
        width_in: i32,
        height_in: i32,
    ) -> Result<(), i32> {
        let width = (width_in + 7) & !7;
        let height = height_in;
        if width > self.aligned_width {
            return Err(AVERROR_INVALIDDATA);
        }
        if ((height + 7) & !7) > self.aligned_height {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bytes_left() < 26 {
            return Err(AVERROR_INVALIDDATA);
        }
        let seq = gb.get_le16u() as i32;
        let compr = gb.get_byteu() as i32;
        let new_rot = gb.get_byteu() as i32;
        let skip = gb.get_byteu() as i32;
        gb.skip(3);
        gb.get_bufferu(&mut self.c47cb);
        let auxcol = [gb.get_byteu(), gb.get_byteu()];
        let mut decoded_size = gb.get_le32u();
        gb.skip(8);

        let area = (self.aligned_height as u32) * (width as u32);
        if decoded_size > area {
            decoded_size = (height as u32) * (width as u32);
        }

        if skip & 1 != 0 {
            if gb.bytes_left() < 0x8080 {
                return Err(AVERROR_INVALIDDATA);
            }
            Self::codec47_read_interptable(gb, &mut self.c47itbl);
        }
        if seq == 0 {
            self.prev_seq = -1;
            self.frm1.fill(auxcol[0]);
            self.frm2.fill(auxcol[1]);
        }

        match compr {
            0 => {
                if gb.bytes_left() < width * height {
                    return Err(AVERROR_INVALIDDATA);
                }
                for k in 0..(width * height) {
                    let b = gb.get_byteu();
                    set_u8(&mut self.frm0, k as i64, b);
                }
            }
            1 => {
                if gb.bytes_left() < ((width + 1) >> 1) * ((height + 1) >> 1) {
                    return Err(AVERROR_INVALIDDATA);
                }
                Self::codec47_comp1(
                    gb,
                    &mut self.frm0,
                    width,
                    height,
                    width,
                    &self.c47itbl,
                );
            }
            2 => {
                if seq == self.prev_seq + 1 {
                    let mut j = 0i32;
                    while j < height {
                        let mut i = 0i32;
                        while i < width {
                            let off = (j * width + i) as i64;
                            self.codec47_block(gb, off, off, off, width, 8)?;
                            i += 8;
                        }
                        j += 8;
                    }
                }
            }
            3 => {
                let src = self.frm2.clone();
                self.frm0 = src;
            }
            4 => {
                let src = self.frm1.clone();
                self.frm0 = src;
            }
            5 => {
                Self::rle_decode(gb, &mut self.frm0, decoded_size as i32)?;
            }
            _ => {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        blt_solid(
            &mut self.fbuf,
            &self.frm0,
            left,
            top,
            0,
            0,
            width,
            height,
            width,
            self.pitch,
            self.height,
            width * height,
        );

        if seq == self.prev_seq + 1 && new_rot != 0 {
            self.rotate_bufs(new_rot);
        }
        self.prev_seq = seq;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn codec48_4to8(dst: &mut [u8], dst_off: i64, src: &[u8; 16], w: i32) {
        let w = w as i64;
        for i in 0..4i64 {
            for j in (0..8i64).step_by(2) {
                let p = src[(i as usize) * 4 + (j as usize) / 2];
                let v = ((p as u16) << 8) | p as u16;
                write_u16_le(dst, dst_off + (w * (2 * i)) + j, v);
                write_u16_le(dst, dst_off + (w * (2 * i + 1)) + j, v);
            }
        }
    }

    fn c48_invalid_mv(x: i32, y: i32, w: i32, h: i32, blocksize: i32, mvofs: i32) -> bool {
        let x = x as i64;
        let y = y as i64;
        let w = w as i64;
        let h = h as i64;
        let blocksize = blocksize as i64;
        let mvofs = mvofs as i64;
        if mvofs < -x + -y * w {
            return true;
        }
        if mvofs > w - x - blocksize + w * (h - y - blocksize) {
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn codec48_block(
        &mut self,
        gb: &mut ByteReader,
        d_off: i64,
        p_off: i64,
        x: i32,
        y: i32,
        w: i32,
        aligned_height: i32,
        itbl: &[u8],
    ) -> bool {
        if gb.bytes_left() < 1 {
            return true;
        }
        let mut opc = gb.get_byteu();
        let w64 = w as i64;
        match opc {
            0xFF => {
                if gb.bytes_left() < 1 {
                    return true;
                }
                let mut sb = [0u8; 16];
                if y > 0 && x > 0 {
                    sb[15] = gb.get_byteu();
                    sb[7] = itbl[((get_u8(&self.frm0, d_off - w64 + 7) as usize) << 8) | sb[15] as usize];
                    sb[3] = itbl[((get_u8(&self.frm0, d_off - w64 + 7) as usize) << 8) | sb[7] as usize];
                    sb[11] = itbl[((sb[15] as usize) << 8) | sb[7] as usize];
                    sb[1] = itbl[((get_u8(&self.frm0, d_off - 1) as usize) << 8) | sb[3] as usize];
                    sb[0] = itbl[((get_u8(&self.frm0, d_off - 1) as usize) << 8) | sb[1] as usize];
                    sb[2] = itbl[((sb[3] as usize) << 8) | sb[1] as usize];
                    sb[5] = itbl[((get_u8(&self.frm0, d_off + 2 * w64 - 1) as usize) << 8) | sb[7] as usize];
                    sb[4] = itbl[((get_u8(&self.frm0, d_off + 2 * w64 - 1) as usize) << 8) | sb[5] as usize];
                    sb[6] = itbl[((sb[7] as usize) << 8) | sb[5] as usize];
                    sb[9] = itbl[((get_u8(&self.frm0, d_off + 3 * w64 - 1) as usize) << 8) | sb[11] as usize];
                    sb[8] = itbl[((get_u8(&self.frm0, d_off + 3 * w64 - 1) as usize) << 8) | sb[9] as usize];
                    sb[10] = itbl[((sb[11] as usize) << 8) | sb[9] as usize];
                    sb[13] = itbl[((get_u8(&self.frm0, d_off + 4 * w64 - 1) as usize) << 8) | sb[15] as usize];
                    sb[12] = itbl[((get_u8(&self.frm0, d_off + 4 * w64 - 1) as usize) << 8) | sb[13] as usize];
                    sb[14] = itbl[((sb[15] as usize) << 8) | sb[13] as usize];
                } else {
                    opc = gb.get_byteu();
                    sb = [opc; 16];
                }
                Self::codec48_4to8(&mut self.frm0, d_off, &sb, w);
            }
            0xFE => {
                if gb.bytes_left() < 2 {
                    return true;
                }
                let mvofs = gb.get_le16() as i16 as i32;
                if Self::c48_invalid_mv(x, y, w, aligned_height, 8, mvofs) {
                    return false;
                }
                for i in 0..8 {
                    for k in 0..8 {
                        let ofs = i as i64 * w64 + k as i64;
                        let v = get_u8(&self.frm2, p_off + ofs + mvofs as i64);
                        set_u8(&mut self.frm0, d_off + ofs, v);
                    }
                }
            }
            0xFD => {
                if gb.bytes_left() < 4 {
                    return true;
                }
                let mut sb = [0u8; 16];
                sb[5] = gb.get_byteu();
                sb[7] = gb.get_byteu();
                sb[13] = gb.get_byteu();
                sb[15] = gb.get_byteu();
                if y > 0 && x > 0 {
                    sb[1] = itbl[((get_u8(&self.frm0, d_off - w64 + 3) as usize) << 8) | sb[5] as usize];
                    sb[3] = itbl[((get_u8(&self.frm0, d_off - w64 + 7) as usize) << 8) | sb[7] as usize];
                    sb[9] = itbl[((sb[13] as usize) << 8) | sb[5] as usize];
                    sb[11] = itbl[((sb[15] as usize) << 8) | sb[7] as usize];
                    sb[0] = itbl[((get_u8(&self.frm0, d_off - 1) as usize) << 8) | sb[1] as usize];
                    sb[2] = itbl[((sb[3] as usize) << 8) | sb[1] as usize];
                    sb[4] = itbl[((get_u8(&self.frm0, d_off + 2 * w64 - 1) as usize) << 8) | sb[5] as usize];
                    sb[6] = itbl[((sb[7] as usize) << 8) | sb[5] as usize];
                    sb[8] = itbl[((get_u8(&self.frm0, d_off + 3 * w64 - 1) as usize) << 8) | sb[9] as usize];
                    sb[10] = itbl[((sb[11] as usize) << 8) | sb[9] as usize];
                    sb[12] = itbl[((get_u8(&self.frm0, d_off + 4 * w64 - 1) as usize) << 8) | sb[13] as usize];
                    sb[14] = itbl[((sb[15] as usize) << 8) | sb[13] as usize];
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
                Self::codec48_4to8(&mut self.frm0, d_off, &sb, w);
            }
            0xFC => {
                if gb.bytes_left() < 4 {
                    return true;
                }
                for i in (0..8).step_by(4) {
                    for k in (0..8).step_by(4) {
                        let op = gb.get_byteu();
                        let mvofs =
                            C37_MV[op as usize * 2] as i32 + C37_MV[op as usize * 2 + 1] as i32 * w;
                        if Self::c48_invalid_mv(x + k, y + i, w, aligned_height, 4, mvofs) {
                            continue;
                        }
                        for j in 0..4 {
                            let ofs = (w * (j + i) + k) as i64;
                            for l in 0..4 {
                                let v = get_u8(&self.frm2, p_off + ofs + l as i64 + mvofs as i64);
                                set_u8(&mut self.frm0, d_off + ofs + l as i64, v);
                            }
                        }
                    }
                }
            }
            0xFB => {
                if gb.bytes_left() < 8 {
                    return true;
                }
                for i in (0..8).step_by(4) {
                    for k in (0..8).step_by(4) {
                        let mvofs = gb.get_le16() as i16 as i32;
                        if Self::c48_invalid_mv(x + k, y + i, w, aligned_height, 4, mvofs) {
                            continue;
                        }
                        for j in 0..4 {
                            let ofs = (w * (j + i) + k) as i64;
                            for l in 0..4 {
                                let v = get_u8(&self.frm2, p_off + ofs + l as i64 + mvofs as i64);
                                set_u8(&mut self.frm0, d_off + ofs + l as i64, v);
                            }
                        }
                    }
                }
            }
            0xFA => {
                if gb.bytes_left() < 16 {
                    return true;
                }
                let mut sb = [0u8; 16];
                gb.get_bufferu(&mut sb);
                Self::codec48_4to8(&mut self.frm0, d_off, &sb, w);
            }
            0xF9 => {
                if gb.bytes_left() < 16 {
                    return true;
                }
                for i in (0..8).step_by(2) {
                    for j in (0..8).step_by(2) {
                        let ofs = (w * i + j) as i64;
                        let op = gb.get_byteu();
                        let mvofs =
                            C37_MV[op as usize * 2] as i32 + C37_MV[op as usize * 2 + 1] as i32 * w;
                        if Self::c48_invalid_mv(x + j, y + i, w, aligned_height, 2, mvofs) {
                            continue;
                        }
                        for l in 0..2 {
                            let v0 = get_u8(&self.frm2, p_off + ofs + l as i64 + mvofs as i64);
                            set_u8(&mut self.frm0, d_off + ofs + l as i64, v0);
                            let v1 = get_u8(&self.frm2, p_off + ofs + l as i64 + w64 + mvofs as i64);
                            set_u8(&mut self.frm0, d_off + ofs + l as i64 + w64, v1);
                        }
                    }
                }
            }
            0xF8 => {
                if gb.bytes_left() < 32 {
                    return true;
                }
                for i in (0..8).step_by(2) {
                    for j in (0..8).step_by(2) {
                        let ofs = (w * i + j) as i64;
                        let mvofs = gb.get_le16() as i16 as i32;
                        if Self::c48_invalid_mv(x + j, y + i, w, aligned_height, 2, mvofs) {
                            continue;
                        }
                        for l in 0..2 {
                            let v0 = get_u8(&self.frm2, p_off + ofs + l as i64 + mvofs as i64);
                            set_u8(&mut self.frm0, d_off + ofs + l as i64, v0);
                            let v1 = get_u8(&self.frm2, p_off + ofs + l as i64 + w64 + mvofs as i64);
                            set_u8(&mut self.frm0, d_off + ofs + l as i64 + w64, v1);
                        }
                    }
                }
            }
            0xF7 => {
                if gb.bytes_left() < 64 {
                    return true;
                }
                for i in 0..8 {
                    let ofs = i as i64 * w64;
                    for l in 0..8 {
                        let b = gb.get_byteu();
                        set_u8(&mut self.frm0, d_off + ofs + l as i64, b);
                    }
                }
            }
            _ => {
                let mvofs =
                    C37_MV[opc as usize * 2] as i32 + C37_MV[opc as usize * 2 + 1] as i32 * w;
                if Self::c48_invalid_mv(x, y, w, aligned_height, 8, mvofs) {
                    return false;
                }
                for i in 0..8 {
                    let ofs = i as i64 * w64;
                    for l in 0..8 {
                        let v = get_u8(&self.frm2, p_off + ofs + l as i64 + mvofs as i64);
                        set_u8(&mut self.frm0, d_off + ofs + l as i64, v);
                    }
                }
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn old_codec48(
        &mut self,
        gb: &mut ByteReader,
        top: i32,
        left: i32,
        width_in: i32,
        height_in: i32,
    ) -> Result<(), i32> {
        let width = (width_in + 7) & !7;
        let height = height_in;
        if width > self.aligned_width {
            return Err(AVERROR_INVALIDDATA);
        }
        let ah = (height + 7) & !7;
        if ah > self.aligned_height {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bytes_left() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compr = gb.get_byteu() as i32;
        let mvidx = gb.get_byteu() as i32;
        let seq = gb.get_le16u() as i32;
        let mut decoded_size = gb.get_le32u();
        if mvidx != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(4);
        let flags = gb.get_byteu() as i32;
        gb.skip(3);

        if flags & 8 != 0 {
            if gb.bytes_left() < 0x8080 {
                return Err(AVERROR_INVALIDDATA);
            }
            Self::codec47_read_interptable(gb, &mut self.c47itbl);
        }

        if seq == 0 {
            self.frm2.fill(0);
        }
        let itbl = self.c47itbl.clone();

        match compr {
            0 => {
                if gb.bytes_left() < width * height {
                    return Err(AVERROR_INVALIDDATA);
                }
                for k in 0..(width * height) {
                    let b = gb.get_byteu();
                    set_u8(&mut self.frm0, k as i64, b);
                }
            }
            2 => {
                if decoded_size > (width * height) as u32 {
                    decoded_size = (width * height) as u32;
                }
                Self::rle_decode(gb, &mut self.frm0, decoded_size as i32)?;
            }
            3 => {
                if seq == 0 || seq == self.prev_seq + 1 {
                    if (seq & 1 != 0) || (flags & 1) == 0 || (flags & 0x10) != 0 {
                        std::mem::swap(&mut self.frm0, &mut self.frm2);
                    }
                    let mut j = 0i32;
                    while j < height {
                        let mut i = 0i32;
                        while i < width {
                            let row_off = (j * width + i) as i64;
                            if self.codec48_block(
                                gb,
                                row_off,
                                row_off,
                                i,
                                j,
                                width,
                                ah,
                                &itbl,
                            ) {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            i += 8;
                        }
                        j += 8;
                    }
                }
            }
            5 => {
                if gb.bytes_left() < ((width + 1) >> 1) * ((height + 1) >> 1) {
                    return Err(AVERROR_INVALIDDATA);
                }
                Self::codec47_comp1(
                    gb,
                    &mut self.frm0,
                    width,
                    height,
                    width,
                    &self.c47itbl,
                );
            }
            6 => {}
            _ => {
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        self.prev_seq = seq;
        if (flags & 2) == 0 {
            if flags & 0x10 != 0 {
                blt_ipol(
                    &mut self.fbuf,
                    &self.frm0,
                    &self.frm2,
                    left,
                    top,
                    0,
                    0,
                    width,
                    height,
                    width,
                    self.pitch,
                    self.height,
                    width * height,
                    &self.c47itbl,
                );
                return Ok(());
            }
            blt_solid(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width,
                height,
                width,
                self.pitch,
                self.height,
                width * height,
            );
        } else {
            blt_mask(
                &mut self.fbuf,
                &self.frm0,
                left,
                top,
                0,
                0,
                width,
                height,
                width,
                self.pitch,
                self.height,
                width * height,
                0,
            );
        }
        Ok(())
    }

    fn old_codec45(&mut self, gb: &mut ByteReader, mut top: i32, mut left: i32, flag: i32) {
        if gb.bytes_left() < 6 {
            return;
        }
        gb.skip(2);
        let t1 = gb.get_le16u() as i32;
        let t2 = gb.get_byteu() as i32;
        gb.skip(1);
        if t2 != 1 {
            return;
        }
        if t1 == 0 {
            if gb.bytes_left() < 0x300 {
                return;
            }
            gb.get_bufferu(&mut self.c45tbl1);
            let mut i = 0usize;
            while gb.bytes_left() > 1 && i < 0x8000 {
                let mut len = gb.get_byteu() as usize;
                let val = gb.get_byteu();
                if i + len > 0x8000 {
                    len = 0x8000 - i;
                }
                for k in 0..len {
                    if let Some(p) = self.c45tbl2.get_mut(i + k) {
                        *p = val;
                    }
                }
                i += len;
            }
        }

        if flag != 0 {
            return;
        }

        while gb.bytes_left() > 3 {
            left += gb.get_le16u() as i16 as i32;
            top += gb.get_byteu() as i32;
            let mut len = gb.get_byteu() as i32;
            while len >= 0 {
                if left > 0 && top > 0 && left < self.width - 1 {
                    if top >= self.height - 1 {
                        return;
                    }
                    let idx = left as i64 + (top as i64) * (self.pitch as i64);
                    let p = self.pitch as i64;
                    let c1 = (get_u8(&self.fbuf, idx - 1) as usize) * 3;
                    let c2 = (get_u8(&self.fbuf, idx + 1) as usize) * 3;
                    let mut r = self.c45tbl1[c1] as usize + self.c45tbl1[c2] as usize;
                    let mut g = self.c45tbl1[c1 + 1] as usize + self.c45tbl1[c2 + 1] as usize;
                    let mut b = self.c45tbl1[c1 + 2] as usize + self.c45tbl1[c2 + 2] as usize;
                    let c1 = (get_u8(&self.fbuf, idx - p) as usize) * 3;
                    let c2 = (get_u8(&self.fbuf, idx + p) as usize) * 3;
                    r += self.c45tbl1[c1] as usize + self.c45tbl1[c2] as usize;
                    g += self.c45tbl1[c1 + 1] as usize + self.c45tbl1[c2 + 1] as usize;
                    b += self.c45tbl1[c1 + 2] as usize + self.c45tbl1[c2 + 2] as usize;
                    let out = (((r << 5) & 0x7c00) | (g & 0x3e0) | (b >> 5)) as usize;
                    let v = self.c45tbl2.get(out).copied().unwrap_or(0);
                    set_u8(&mut self.fbuf, idx, v);
                }
                left += 1;
                len -= 1;
            }
            left -= 1;
        }
    }

    fn process_frame_obj(
        &mut self,
        gb: &mut ByteReader,
        xoff: i32,
        yoff: i32,
    ) -> Result<(), i32> {
        let codec = gb.get_byteu() as i32;
        let param = gb.get_byteu();
        let mut left = gb.get_le16u() as i16;
        let mut top = gb.get_le16u() as i16;
        let w = gb.get_le16u() as i32;
        let h = gb.get_le16u() as i32;
        gb.skip(2);
        let parm2 = gb.get_le16u();

        if w < 1
            || h < 1
            || w > 640
            || h > 480
            || left > 640
            || top > 480
            || left as i32 + w <= 0
            || top as i32 + h <= 0
        {
            if codec == 45 {
                self.old_codec45(gb, 0, 0, 1);
                return Ok(());
            }
            return Ok(());
        }

        let fsc = codec == 37 || codec == 47 || codec == 48;

        if w == 640 && h == 272 && top == 60 && codec == 47 {
            left = 0;
            top = 0;
        }

        if !self.have_dimensions && codec != 45 {
            let xres: i32;
            let yres: i32;
            if self.subversion < 2 {
                xres = 384;
                yres = 242;
                if w > xres || h > yres {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.have_dimensions = true;
            } else {
                let mut xr = w + left as i32;
                let mut yr = h + top as i32;
                if (xr == 424 && yr == 260)
                    || (xr == 320 && yr == 200)
                    || (xr == 640 && yr == 272)
                    || (xr == 640 && yr == 350)
                    || (xr == 640 && yr == 480)
                {
                    self.have_dimensions = true;
                }
                xr = xr.max(self.width);
                yr = yr.max(self.height);
                xres = xr;
                yres = yr;
            }
            let min_dim = if fsc { 8 } else { 1 };
            if xres < min_dim || yres < min_dim || xres > 640 || yres > 480 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.width < xres || self.height < yres {
                self.init_sizes(xres, yres);
                if self.init_buffers().is_err() {
                    return Err(-12i32);
                }
            }
        } else if fsc
            && (w > self.width
                || h > self.height
                || (w as i64) * (h as i64) > self.buf_size)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if fsc && self.subversion < 2 {
            self.subversion = 2;
            self.stor_size = 0;
        }

        if self.first_fob {
            self.first_fob = false;
            if !fsc {
                self.fbuf.fill(0);
            }
        }

        left = (left as i32).wrapping_add(xoff) as i16;
        top = (top as i32).wrapping_add(yoff) as i16;
        let left = left as i32;
        let top = top as i32;

        match codec {
            1 | 3 => self.old_codec1(gb, top, left, w, h, codec == 3),
            2 => self.old_codec2(gb, top, left),
            4 | 5 | 33 | 34 => self.old_codec4(gb, top, left, w, h, param, parm2, codec),
            20 => {
                self.old_codec20(gb, top, left, w, h);
                Ok(())
            }
            21 => self.old_codec21(gb, top, left, w, h),
            23 => self.old_codec23(gb, top, left, w, h, param, parm2),
            31 | 32 => self.old_codec31(gb, top, left, w, h, param as i32, codec == 32),
            37 => self.old_codec37(gb, top, left, w, h),
            45 => {
                self.old_codec45(gb, top, left, 0);
                Ok(())
            }
            47 => self.old_codec47(gb, top, left, w, h),
            48 => self.old_codec48(gb, top, left, w, h),
            _ => {
                self.frame_flags |= frame_flag::CORRUPT;
                Ok(())
            }
        }
    }

    fn process_ftch(&mut self, gb: &mut ByteReader, size: i32) -> i32 {
        let xoff: i32;
        let yoff: i32;
        if size == 6 {
            gb.skip(2);
            xoff = gb.get_le16u() as i32;
            yoff = gb.get_le16u() as i32;
        } else if size == 12 {
            gb.skip(4);
            xoff = gb.get_be32u() as i32;
            yoff = gb.get_be32u() as i32;
        } else {
            return 1;
        }
        if self.stor_size > 0 {
            let bitstream = self.stored_frame[..self.stor_size as usize].to_vec();
            let mut gb2 = ByteReader::new(&bitstream);
            match self.process_frame_obj(&mut gb2, xoff, yoff) {
                Ok(()) => 0,
                Err(e) => e,
            }
        } else {
            1
        }
    }

    fn process_xpal(&mut self, gb: &mut ByteReader, size_in: i32) -> Result<(), i32> {
        if size_in < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(2);
        let cmd = gb.get_be16() as i32;
        let mut size = size_in - 4;
        if cmd == 1 {
            let mut j = 0usize;
            let mut i = 0usize;
            while i < PALETTE_DELTA {
                let mut c = [0u8; 3];
                for k in 0..3 {
                    self.shift_pal[i + k] = self.shift_pal[i + k].wrapping_add(self.delta_pal[i + k]);
                    c[k] = clip_uint8((self.shift_pal[i + k] as i32) >> 7);
                }
                self.pal[j] =
                    0xFF00_0000 | ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
                i += 3;
                j += 1;
            }
        } else if cmd == 0 || cmd == 2 {
            if size < PALETTE_DELTA as i32 * 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..PALETTE_DELTA {
                self.delta_pal[i] = gb.get_le16u() as i16;
            }
            size -= PALETTE_DELTA as i32 * 2;
            if size >= PALETTE_SIZE as i32 * 3 {
                for i in 0..PALETTE_SIZE {
                    self.pal[i] = 0xFF00_0000 | gb.get_be24u();
                }
                if self.subversion < 2 {
                    self.pal[0] = 0xFF00_0000;
                }
            }
            let mut i = 0usize;
            let mut j = 0usize;
            while i < PALETTE_DELTA {
                self.shift_pal[i] = (((self.pal[j]) >> 16) & 0xFF) as i16;
                self.shift_pal[i] = self.shift_pal[i].wrapping_shl(7);
                self.shift_pal[i + 1] = (((self.pal[j]) >> 8) & 0xFF) as i16;
                self.shift_pal[i + 1] = self.shift_pal[i + 1].wrapping_shl(7);
                self.shift_pal[i + 2] = (((self.pal[j]) >> 0) & 0xFF) as i16;
                self.shift_pal[i + 2] = self.shift_pal[i + 2].wrapping_shl(7);
                i += 3;
                j += 1;
            }
        }
        Ok(())
    }

    fn bl16_decode_0(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        if gb.bytes_left() < self.width * self.height * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pitch = self.pitch as i64;
        for y in 0..self.height {
            for x in 0..self.width {
                let v = gb.get_le16u();
                write_u16_le(&mut self.frm0, (x as i64 + y as i64 * pitch) * 2, v);
            }
        }
        Ok(())
    }

    fn bl16_c1_avg_col(c1: u16, c2: u16) -> u16 {
        ((((c2 & 0x07e0) as u32 + (c1 & 0x07e0) as u32) & 0x00fc0)
            | (((c2 & 0xf800) as u32 + (c1 & 0xf800) as u32) & 0x1f000)
            | ((((c2 & 0x001f) as u32 + (c1 & 0x001f) as u32)) >> 1)) as u16
    }

    fn bl16_decode_1(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let pitch = self.pitch as i64;
        let hh = (self.height + 1) >> 1;
        let hw1 = (self.width - 1) >> 1;
        if hw1 == 0 || gb.bytes_left() < hh * hw1 * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut dst1 = pitch;
        for _ in 0..hh {
            let mut hw = hw1;
            let mut c1 = gb.get_le16u();
            write_u16_le(&mut self.frm0, dst1 * 2, c1);
            write_u16_le(&mut self.frm0, (dst1 + 1) * 2, c1);
            let mut dst2 = dst1 + 2;
            while hw > 1 {
                hw -= 1;
                let c2 = gb.get_le16u();
                let avg = Self::bl16_c1_avg_col(c1, c2);
                write_u16_le(&mut self.frm0, dst2 * 2, avg);
                write_u16_le(&mut self.frm0, (dst2 + 1) * 2, c2);
                dst2 += 2;
                c1 = c2;
            }
            dst1 += pitch * 2;
        }
        // line 0 is a copy of line 1
        for x in 0..self.width as i64 {
            let v = read_u16_le(&self.frm0, (pitch + x) * 2);
            write_u16_le(&mut self.frm0, x * 2, v);
        }
        let mut dst1 = pitch * 2;
        let hh = (self.height - 1) >> 1;
        for _ in 0..hh {
            let mut hw = self.width;
            let mut dst2 = dst1;
            while hw > 0 {
                hw -= 1;
                let c1 = read_u16_le(&self.frm0, (dst2 - pitch) * 2);
                let c2 = read_u16_le(&self.frm0, (dst2 + pitch) * 2);
                let avg = Self::bl16_c1_avg_col(c1, c2);
                write_u16_le(&mut self.frm0, dst2 * 2, avg);
                dst2 += 1;
            }
            dst1 += pitch * 2;
        }
        Ok(())
    }

    fn bl16_copy_block(
        frm0: &mut [u8],
        frm2: &[u8],
        dst_pix: i64,
        src_pix: i64,
        block_size: i32,
        pitch: i64,
    ) {
        for y in 0..block_size as i64 {
            for x in 0..block_size as i64 {
                let v = read_u16_le(frm2, (src_pix + x + y * pitch) * 2);
                write_u16_le(frm0, (dst_pix + x + y * pitch) * 2, v);
            }
        }
    }

    fn bl16_fill_block(
        frm0: &mut [u8],
        dst_pix: i64,
        color: u16,
        block_size: i32,
        pitch: i64,
    ) {
        for y in 0..block_size as i64 {
            for x in 0..block_size as i64 {
                write_u16_le(frm0, (dst_pix + x + y * pitch) * 2, color);
            }
        }
    }

    fn draw_glyph(
        &mut self,
        dst_pix: i64,
        index: i32,
        fg_color: u16,
        bg_color: u16,
        block_size: i32,
        pitch: i64,
    ) -> Result<(), i32> {
        if index >= NGLYPHS as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let colors = [fg_color, bg_color];
        let mut gi = 0usize;
        for y in 0..block_size as i64 {
            for x in 0..block_size as i64 {
                let gl = if block_size == 8 {
                    self.p8x8glyphs[index as usize][gi]
                } else {
                    self.p4x4glyphs[index as usize][gi]
                };
                gi += 1;
                // C draw_glyph() indexes colors[*pglyph++]: glyph 0 -> fg, 1 -> bg.
                let ci = if gl == 0 { 0usize } else { 1usize };
                write_u16_le(
                    &mut self.frm0,
                    (dst_pix + x + y * pitch) * 2,
                    colors[ci],
                );
            }
        }
        Ok(())
    }

    fn opcode_0xf7(
        &mut self,
        gb: &mut ByteReader,
        cx: i32,
        cy: i32,
        block_size: i32,
        pitch: i64,
    ) -> Result<(), i32> {
        let dst = cx as i64 + cy as i64 * pitch;
        if block_size == 2 {
            if gb.bytes_left() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut indices = gb.get_le32u();
            let v0 = self.codebook[(indices & 0xFF) as usize];
            indices >>= 8;
            let v1 = self.codebook[(indices & 0xFF) as usize];
            indices >>= 8;
            let v2 = self.codebook[(indices & 0xFF) as usize];
            indices >>= 8;
            let v3 = self.codebook[(indices & 0xFF) as usize];
            write_u16_le(&mut self.frm0, dst * 2, v0);
            write_u16_le(&mut self.frm0, (dst + 1) * 2, v1);
            write_u16_le(&mut self.frm0, (dst + pitch) * 2, v2);
            write_u16_le(&mut self.frm0, (dst + pitch + 1) * 2, v3);
        } else {
            if gb.bytes_left() < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            let glyph = gb.get_byteu() as i32;
            let bgcolor = self.codebook[gb.get_byteu() as usize];
            let fgcolor = self.codebook[gb.get_byteu() as usize];
            self.draw_glyph(dst, glyph, fgcolor, bgcolor, block_size, pitch)?;
        }
        Ok(())
    }

    fn opcode_0xf8(
        &mut self,
        gb: &mut ByteReader,
        cx: i32,
        cy: i32,
        block_size: i32,
        pitch: i64,
    ) -> Result<(), i32> {
        let dst = cx as i64 + cy as i64 * pitch;
        if block_size == 2 {
            if gb.bytes_left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let v0 = gb.get_le16u();
            let v1 = gb.get_le16u();
            let v2 = gb.get_le16u();
            let v3 = gb.get_le16u();
            write_u16_le(&mut self.frm0, dst * 2, v0);
            write_u16_le(&mut self.frm0, (dst + 1) * 2, v1);
            write_u16_le(&mut self.frm0, (dst + pitch) * 2, v2);
            write_u16_le(&mut self.frm0, (dst + pitch + 1) * 2, v3);
        } else {
            if gb.bytes_left() < 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            let glyph = gb.get_byteu() as i32;
            let bgcolor = gb.get_le16u();
            let fgcolor = gb.get_le16u();
            self.draw_glyph(dst, glyph, fgcolor, bgcolor, block_size, pitch)?;
        }
        Ok(())
    }

    fn good_mvec(
        &self,
        cx: i32,
        cy: i32,
        mx: i32,
        my: i32,
        block_size: i32,
    ) -> bool {
        let pitch = self.pitch as i64;
        let start_pos = cx as i64 + mx as i64 + (cy as i64 + my as i64) * pitch;
        let end_pos = start_pos + ((block_size - 1) as i64) * (pitch + 1);
        start_pos >= 0 && end_pos < (self.buf_size >> 1)
    }

    fn bl16_block(
        &mut self,
        gb: &mut ByteReader,
        cx: i32,
        cy: i32,
        blk_size: i32,
    ) -> Result<(), i32> {
        if gb.bytes_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let opcode = gb.get_byteu() as usize;
        let pitch = self.pitch as i64;
        match opcode {
            0xF5 => {
                if gb.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let index = gb.get_le16u() as i16 as i32;
                let mx = index % self.pitch;
                let my = index / self.pitch;
                if self.good_mvec(cx, cy, mx, my, blk_size) {
                    let dst = cx as i64 + (cy as i64) * pitch;
                    let src = dst + mx as i64 + (my as i64) * pitch;
                    Self::bl16_copy_block(&mut self.frm0, &self.frm2, dst, src, blk_size, pitch);
                }
            }
            0xF6 => {
                let dst = cx as i64 + (cy as i64) * pitch;
                Self::bl16_copy_block(&mut self.frm0, &self.frm1, dst, dst, blk_size, pitch);
            }
            0xF7 => {
                self.opcode_0xf7(gb, cx, cy, blk_size, pitch)?;
            }
            0xF8 => {
                self.opcode_0xf8(gb, cx, cy, blk_size, pitch)?;
            }
            0xF9..=0xFC => {
                let color = self.small_codebook[opcode - 0xF9];
                let dst = cx as i64 + (cy as i64) * pitch;
                Self::bl16_fill_block(&mut self.frm0, dst, color, blk_size, pitch);
            }
            0xFD => {
                if gb.bytes_left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let color = self.codebook[gb.get_byteu() as usize];
                let dst = cx as i64 + (cy as i64) * pitch;
                Self::bl16_fill_block(&mut self.frm0, dst, color, blk_size, pitch);
            }
            0xFE => {
                if gb.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let color = gb.get_le16u();
                let dst = cx as i64 + (cy as i64) * pitch;
                Self::bl16_fill_block(&mut self.frm0, dst, color, blk_size, pitch);
            }
            0xFF => {
                if blk_size == 2 {
                    self.opcode_0xf8(gb, cx, cy, blk_size, pitch)?;
                } else {
                    let bs = blk_size >> 1;
                    self.bl16_block(gb, cx, cy, bs)?;
                    self.bl16_block(gb, cx + bs, cy, bs)?;
                    self.bl16_block(gb, cx, cy + bs, bs)?;
                    self.bl16_block(gb, cx + bs, cy + bs, bs)?;
                }
            }
            _ => {
                let mx = C47_MV[opcode][0] as i32;
                let my = C47_MV[opcode][1] as i32;
                let mut mx = mx;
                let mut my = my;
                if self.width > 761 {
                    let index = (my * self.width + mx) as i16 as i32;
                    mx = index % self.width;
                    my = index / self.width;
                }
                if self.good_mvec(cx, cy, mx, my, blk_size) {
                    let dst = cx as i64 + (cy as i64) * pitch;
                    let src = dst + mx as i64 + (my as i64) * pitch;
                    Self::bl16_copy_block(&mut self.frm0, &self.frm2, dst, src, blk_size, pitch);
                }
            }
        }
        Ok(())
    }

    fn bl16_decode_2(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let mut cy = 0;
        while cy < self.aligned_height {
            let mut cx = 0;
            while cx < self.aligned_width {
                self.bl16_block(gb, cx, cy, 8)?;
                cx += 8;
            }
            cy += 8;
        }
        Ok(())
    }

    fn bl16_decode_5(&mut self, gb: &mut ByteReader, rle_size: i32) -> Result<(), i32> {
        Self::rle_decode(gb, &mut self.frm0, rle_size)
    }

    fn bl16_decode_6(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let npixels = self.npixels;
        if gb.bytes_left() < npixels as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..npixels {
            let idx = gb.get_byteu() as usize;
            let c = self.codebook[idx];
            write_u16_le(&mut self.frm0, i * 2, c);
        }
        Ok(())
    }

    fn bl16_decode_7(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let pitch = self.pitch as i64;
        let hh = (self.height + 1) >> 1;
        let hw1 = (self.width - 1) >> 1;
        if hw1 == 0 || gb.bytes_left() < hh * hw1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut dst1 = pitch;
        for _ in 0..hh {
            let mut hw = hw1;
            let mut c1 = self.codebook[gb.get_byteu() as usize];
            write_u16_le(&mut self.frm0, dst1 * 2, c1);
            write_u16_le(&mut self.frm0, (dst1 + 1) * 2, c1);
            let mut dst2 = dst1 + 2;
            while hw > 1 {
                hw -= 1;
                let c2 = self.codebook[gb.get_byteu() as usize];
                let avg = Self::bl16_c1_avg_col(c1, c2);
                write_u16_le(&mut self.frm0, dst2 * 2, avg);
                write_u16_le(&mut self.frm0, (dst2 + 1) * 2, c2);
                dst2 += 2;
                c1 = c2;
            }
            dst1 += pitch * 2;
        }
        for x in 0..self.width as i64 {
            let v = read_u16_le(&self.frm0, (pitch + x) * 2);
            write_u16_le(&mut self.frm0, x * 2, v);
        }
        let mut dst1 = pitch * 2;
        let hh = (self.height - 1) >> 1;
        for _ in 0..hh {
            let mut hw = self.width;
            let mut dst2 = dst1;
            while hw > 0 {
                hw -= 1;
                let c1 = read_u16_le(&self.frm0, (dst2 - pitch) * 2);
                let c2 = read_u16_le(&self.frm0, (dst2 + pitch) * 2);
                let avg = Self::bl16_c1_avg_col(c1, c2);
                write_u16_le(&mut self.frm0, dst2 * 2, avg);
                dst2 += 1;
            }
            dst1 += pitch * 2;
        }
        Ok(())
    }

    fn bl16_decode_8(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let npixels = self.npixels;
        self.rle_buf.resize(npixels as usize, 0);
        self.rle_buf_size = npixels as u32;
        Self::rle_decode(gb, &mut self.rle_buf, npixels as i32)?;
        for i in 0..npixels {
            let idx = self.rle_buf[i as usize] as usize;
            let c = self.codebook[idx];
            write_u16_le(&mut self.frm0, i * 2, c);
        }
        Ok(())
    }

    fn decode_bl16(&mut self, gb: &mut ByteReader) -> Result<AVFrame, i32> {
        if gb.bytes_left() < 560 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip(8);
        let w = gb.get_le32u() as i32;
        let h = gb.get_le32u() as i32;
        if w != self.width || h != self.height {
            return Err(AVERROR_PATCHWELCOME);
        }
        let seq_num = gb.get_le16u() as i32;
        let codec = gb.get_byteu() as i32;
        let rcode = gb.get_byteu() as i32;
        gb.skip(4);
        for i in 0..4 {
            self.small_codebook[i] = gb.get_le16u();
        }
        let bg_color = gb.get_le16u();
        gb.skip(2);
        let mut rle_output_size = gb.get_le32u() as i32;
        if rle_output_size > w * self.aligned_height * 2 {
            rle_output_size = w * self.aligned_height * 2;
        }
        for i in 0..256 {
            self.codebook[i] = gb.get_le16u();
        }
        gb.skip(8);

        if seq_num == 0 {
            self.frame_flags |= frame_flag::KEY;
            self.frame_pict_type = picture_type::I;
            let np = self.npixels;
            for i in 0..np {
                write_u16_le(&mut self.frm1, i * 2, bg_color);
                write_u16_le(&mut self.frm2, i * 2, bg_color);
            }
        } else {
            self.frame_flags &= !frame_flag::KEY;
            self.frame_pict_type = picture_type::P;
        }

        let ret = match codec {
            0 => self.bl16_decode_0(gb),
            1 => self.bl16_decode_1(gb),
            2 => self.bl16_decode_2(gb),
            3 => {
                let src = self.frm2.clone();
                self.frm0 = src;
                Ok(())
            }
            4 => {
                let src = self.frm1.clone();
                self.frm0 = src;
                Ok(())
            }
            5 => self.bl16_decode_5(gb, rle_output_size),
            6 => self.bl16_decode_6(gb),
            7 => self.bl16_decode_7(gb),
            8 => self.bl16_decode_8(gb),
            _ => return Err(AVERROR_PATCHWELCOME),
        };
        ret?;

        let frame = self.copy_output_bl16();
        if rcode != 0 {
            self.rotate_bufs(rcode);
        }
        Ok(frame)
    }

    fn copy_output_bl16(&self) -> AVFrame {
        let w = self.width;
        let h = self.height;
        let mut out = vec![0u8; (w.max(0) as usize) * (h.max(0) as usize) * 2];
        let row = (w.max(0) as usize) * 2;
        for y in 0..h.max(0) as usize {
            let s = y * row;
            if s + row <= self.frm0.len() {
                out[s..s + row].copy_from_slice(&self.frm0[s..s + row]);
            }
        }
        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = AV_PIX_FMT_RGB565LE;
        frame.linesize[0] = w.max(0) * 2;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.flags = self.frame_flags;
        frame.pict_type = self.frame_pict_type;
        frame
    }

    fn decode_anim(&mut self, gb: &mut ByteReader) -> Result<Option<AVFrame>, i32> {
        self.first_fob = true;
        let mut to_store = false;
        let mut have_img = false;
        while gb.bytes_left() >= 8 {
            let sig = gb.get_be32u();
            let size_u = gb.get_be32u();
            let pos = gb.tell();
            if (gb.bytes_left() as u32) < size_u {
                break;
            }
            let size = size_u as i32;
            match sig {
                0x4E50414C => {
                    // 'NPAL'
                    if size != (PALETTE_SIZE * 3) as i32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 0..PALETTE_SIZE {
                        self.pal[i] = 0xFF00_0000 | gb.get_be24u();
                    }
                    if self.subversion < 2 {
                        self.pal[0] = 0xFF00_0000;
                    }
                }
                0x464F424A => {
                    // 'FOBJ'
                    if size < 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let chunk = gb.remaining();
                    let n = (size as usize).min(chunk.len());
                    let mut fc = ByteReader::new(&chunk[..n]);
                    self.process_frame_obj(&mut fc, 0, 0)?;
                    have_img = true;
                    if to_store {
                        to_store = false;
                        if self.subversion < 2 {
                            if size <= self.stored_frame_size as i32 {
                                self.stored_frame.resize(size as usize, 0);
                                let src = &chunk[..n];
                                let m = (size as usize).min(src.len());
                                self.stored_frame[..m].copy_from_slice(&src[..m]);
                                self.stor_size = size as u32;
                            }
                        } else {
                            let len = self.stored_frame.len().min(self.fbuf.len());
                            let fb = self.fbuf[..len].to_vec();
                            self.stored_frame[..len].copy_from_slice(&fb);
                            self.stor_size = self.buf_size as u32;
                        }
                    }
                }
                0x5850414C => {
                    // 'XPAL'
                    self.process_xpal(gb, size)?;
                }
                0x53544F52 => {
                    // 'STOR'
                    to_store = true;
                }
                0x46544348 => {
                    // 'FTCH'
                    if self.subversion < 2 {
                        let ret = self.process_ftch(gb, size);
                        if ret < 0 {
                            return Err(ret);
                        }
                        have_img = ret == 0;
                    } else if self.stor_size > 0 {
                        let len = self.stored_frame.len().min(self.fbuf.len());
                        let sf = self.stored_frame[..len].to_vec();
                        self.fbuf[..len].copy_from_slice(&sf);
                        have_img = true;
                    }
                }
                _ => {}
            }
            gb.seek(pos.saturating_add(size));
            if (pos + size) & 1 != 0 {
                if gb.peek_byte() == 0 {
                    gb.skip(1);
                }
            }
        }

        if have_img {
            Ok(Some(self.make_anim_frame()))
        } else {
            Ok(None)
        }
    }

    fn make_anim_frame(&self) -> AVFrame {
        let w = self.width;
        let h = self.height;
        let mut out = vec![0u8; (w.max(0) as usize) * (h.max(0) as usize)];
        let row = w.max(0) as usize;
        let pitch = self.pitch.max(0) as usize;
        for y in 0..h.max(0) as usize {
            let src = y * pitch;
            let dst = y * row;
            if src + row <= self.fbuf.len() {
                out[dst..dst + row].copy_from_slice(&self.fbuf[src..src + row]);
            }
        }
        let mut pal = vec![0u8; 1024];
        for (i, &p) in self.pal.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = row as i32;
        frame.linesize[1] = 1024;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        frame.flags = self.frame_flags;
        frame.pict_type = self.frame_pict_type;
        frame
    }
}

// ---------------------------------------------------------------------------
// blt helpers (byte planes)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn blt_solid(
    dst: &mut [u8],
    src: &[u8],
    left_in: i32,
    top_in: i32,
    srcxoff_in: i32,
    srcyoff_in: i32,
    srcwidth_in: i32,
    srcheight_in: i32,
    srcpitch_in: i32,
    dstpitch_in: i32,
    dstheight_in: i32,
    size_in: i32,
) {
    let mut left = left_in as i64;
    let mut top = top_in as i64;
    let mut srcxoff = srcxoff_in as i64;
    let mut srcyoff = srcyoff_in as i64;
    let mut srcwidth = srcwidth_in as i64;
    let mut srcheight = srcheight_in as i64;
    let srcpitch = srcpitch_in as i64;
    let dstpitch = dstpitch_in as i64;
    let dstheight = dstheight_in as i64;
    let mut size = size_in as i64;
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
        let clip = (top + srcheight) - dstheight;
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
        let clip = (left + srcwidth) - dstpitch;
        if clip >= srcwidth {
            return;
        }
        srcwidth -= clip;
    }
    let mut src_idx = srcyoff * srcpitch + srcxoff;
    let mut dst_idx = top * dstpitch + left;
    loop {
        let had_row = srcheight;
        srcheight -= 1;
        if had_row == 0 || size < srcwidth {
            break;
        }
        copy_bytes(dst, dst_idx, src, src_idx, srcwidth);
        src_idx += srcpitch;
        dst_idx += dstpitch;
        size -= srcpitch;
    }
    if size > 0 && size < srcwidth && srcheight > 0 {
        copy_bytes(dst, dst_idx, src, src_idx, size);
    }
}

#[allow(clippy::too_many_arguments)]
fn blt_mask(
    dst: &mut [u8],
    src: &[u8],
    left_in: i32,
    top_in: i32,
    srcxoff_in: i32,
    srcyoff_in: i32,
    srcwidth_in: i32,
    srcheight_in: i32,
    srcpitch_in: i32,
    dstpitch_in: i32,
    dstheight_in: i32,
    size_in: i32,
    skipcolor: u8,
) {
    let mut left = left_in as i64;
    let mut top = top_in as i64;
    let mut srcxoff = srcxoff_in as i64;
    let mut srcyoff = srcyoff_in as i64;
    let mut srcwidth = srcwidth_in as i64;
    let mut srcheight = srcheight_in as i64;
    let srcpitch = srcpitch_in as i64;
    let dstpitch = dstpitch_in as i64;
    let dstheight = dstheight_in as i64;
    let mut size = size_in as i64;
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
        let clip = (top + srcheight) - dstheight;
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
        let clip = (left + srcwidth) - dstpitch;
        if clip >= srcwidth {
            return;
        }
        srcwidth -= clip;
    }
    let mut src_idx = srcyoff * srcpitch + srcxoff;
    let mut dst_idx = top * dstpitch + left;
    for _ in 0..srcheight {
        if size <= 0 {
            break;
        }
        for j in 0..srcwidth {
            if size <= 0 {
                break;
            }
            let s = get_u8(src, src_idx + j);
            if s != skipcolor {
                set_u8(dst, dst_idx + j, s);
            }
            size -= 1;
        }
        src_idx += srcpitch;
        dst_idx += dstpitch;
    }
}

#[allow(clippy::too_many_arguments)]
fn blt_ipol(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    left_in: i32,
    top_in: i32,
    srcxoff_in: i32,
    srcyoff_in: i32,
    srcwidth_in: i32,
    srcheight_in: i32,
    srcpitch_in: i32,
    dstpitch_in: i32,
    dstheight_in: i32,
    size_in: i32,
    itbl: &[u8],
) {
    let mut left = left_in as i64;
    let mut top = top_in as i64;
    let mut srcxoff = srcxoff_in as i64;
    let mut srcyoff = srcyoff_in as i64;
    let mut srcwidth = srcwidth_in as i64;
    let mut srcheight = srcheight_in as i64;
    let srcpitch = srcpitch_in as i64;
    let dstpitch = dstpitch_in as i64;
    let dstheight = dstheight_in as i64;
    let mut size = size_in as i64;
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
        let clip = (top + srcheight) - dstheight;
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
        let clip = (left + srcwidth) - dstpitch;
        if clip >= srcwidth {
            return;
        }
        srcwidth -= clip;
    }
    let mut s1_idx = srcyoff * srcpitch + srcxoff;
    let mut s2_idx = srcyoff * srcpitch + srcxoff;
    let mut dst_idx = top * dstpitch + left;
    for _ in 0..srcheight {
        if size <= 0 {
            break;
        }
        for j in 0..srcwidth {
            if size <= 0 {
                break;
            }
            let a = get_u8(src1, s1_idx + j) as usize;
            let b = get_u8(src2, s2_idx + j) as usize;
            let v = itbl.get((a << 8) | b).copied().unwrap_or(0);
            set_u8(dst, dst_idx + j, v);
            size -= 1;
        }
        s1_idx += srcpitch;
        s2_idx += srcpitch;
        dst_idx += dstpitch;
    }
}

// ---------------------------------------------------------------------------
// Decoder trait
// ---------------------------------------------------------------------------

/// SANM/Smush video decoder (`ff_sanm_decoder`).
pub struct SanmDecoder {
    ctx: SanmContext,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SanmDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SanmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: SanmContext::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        self.ctx.frame_flags = 0;
        self.ctx.frame_pict_type = picture_type::NONE;
        let mut gb = ByteReader::new(data);
        if self.ctx.version == 0 {
            self.ctx.decode_anim(&mut gb)
        } else {
            Ok(Some(self.ctx.decode_bl16(&mut gb)?))
        }
    }
}

impl Decoder for SanmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.ctx.decode_init(par)?;
        self.opened = true;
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
                if let Some(f) = self.decode_packet(pkt.data())? {
                    self.queue.push_back(f);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SANM
    }

    fn name(&self) -> &'static str {
        "sanm"
    }
}
