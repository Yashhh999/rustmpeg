//! Cinepak encoder - literal port of `libavcodec/cinepakenc.c`
//! (FFmpeg release/9.1).
//!
//! Input is `AV_PIX_FMT_GRAY8` or `AV_PIX_FMT_RGB24`. The encoder splits each
//! frame into horizontal strips, builds V1 (4x4) and V4 (2x2) vector
//! quantisation codebooks per strip with ELBG, chooses per-macroblock
//! V1/V4/skip coding by a lambda-weighted RD score and packs Cinepak chunks.
//! Output is byte-identical to the C encoder for the same frames, options,
//! gop size and lambda.
//!
//! Traps carried over from the C source:
//! * the strip keyframe byte written into the packet is the one from
//!   `rd_strip` (frame-level keyframe flag); the later `write_strip_keyframe`
//!   pass patches `frame_buf` *after* the packet was copied out of it;
//! * `MODE_MC` writes flags and vector data through a 64-byte temporary whose
//!   flush order depends on the exact bit counter;
//! * the V4/V1 codebook chunks are emitted in V4-then-V1 order even when one
//!   is empty (vintage decoder compatibility), unless `skip_empty_cb`;
//! * the RGB24 input path converts to a pseudo-YUV plane layout with
//!   fixed-point coefficients and the input frame is the only place the
//!   packed RGB triples live.

use crate::a64multi_enc::{elbg_do, AvLfg};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CINEPAK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const CVID_HEADER_SIZE: usize = 10;
const STRIP_HEADER_SIZE: usize = 12;
const CHUNK_HEADER_SIZE: usize = 4;

const MB_SIZE: usize = 4;
const MB_AREA: usize = MB_SIZE * MB_SIZE;

const VECTOR_MAX: usize = 6;
const CODEBOOK_MAX: usize = 256;

const MAX_STRIPS: usize = 32;
const MIN_STRIPS: usize = 1;

const FF_LAMBDA_SCALE: i64 = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CinepakMode {
    V1Only,
    V1V4,
    Mc,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MbEncoding {
    V1,
    V4,
    Skip,
    Uncertain,
}

#[derive(Clone, Copy)]
struct MbInfo {
    v1_vector: i32,
    v1_error: i32,
    v4_vector: [i32; 4],
    v4_error: i32,
    skip_error: i32,
    best_encoding: MbEncoding,
}

impl Default for MbInfo {
    fn default() -> Self {
        Self {
            v1_vector: 0,
            v1_error: 0,
            v4_vector: [0; 4],
            v4_error: 0,
            skip_error: 0,
            best_encoding: MbEncoding::V1,
        }
    }
}

struct StripInfo {
    v1_codebook: [i32; CODEBOOK_MAX * VECTOR_MAX],
    v4_codebook: [i32; CODEBOOK_MAX * VECTOR_MAX],
    v1_size: usize,
    v4_size: usize,
    mode: CinepakMode,
}

impl Default for StripInfo {
    fn default() -> Self {
        Self {
            v1_codebook: [0; CODEBOOK_MAX * VECTOR_MAX],
            v4_codebook: [0; CODEBOOK_MAX * VECTOR_MAX],
            v1_size: 0,
            v4_size: 0,
            mode: CinepakMode::V1Only,
        }
    }
}

/// One picture with up to four planes (the C code's `uint8_t *data[4]`).
#[derive(Clone)]
struct Frame {
    data: [Vec<u8>; 4],
    linesize: [usize; 4],
}

impl Frame {
    fn gray(w: usize, h: usize) -> Self {
        Self {
            data: [vec![0; w * h], Vec::new(), Vec::new(), Vec::new()],
            linesize: [w, 0, 0, 0],
        }
    }

    fn rgb(w: usize, h: usize) -> Self {
        Self {
            data: [
                vec![0; w * h],
                vec![0; w * h / 4],
                vec![0; w * h / 4],
                Vec::new(),
            ],
            linesize: [w, w / 2, w / 2, 0],
        }
    }

    fn vq(rgb: bool) -> Self {
        if rgb {
            Self {
                data: [
                    vec![0; MB_AREA],
                    vec![0; MB_AREA / 4],
                    vec![0; MB_AREA / 4],
                    Vec::new(),
                ],
                linesize: [MB_SIZE, MB_SIZE / 2, MB_SIZE / 2, 0],
            }
        } else {
            Self {
                data: [vec![0; MB_AREA], Vec::new(), Vec::new(), Vec::new()],
                linesize: [MB_SIZE, 0, 0, 0],
            }
        }
    }

    fn get(&self, p: usize, x: usize, y: usize) -> u8 {
        self.data[p]
            .get(x + y * self.linesize[p])
            .copied()
            .unwrap_or(0)
    }

    fn set(&mut self, p: usize, x: usize, y: usize, v: u8) {
        let i = x + y * self.linesize[p];
        if let Some(s) = self.data[p].get_mut(i) {
            *s = v;
        }
    }
}

/// `CinepakEncoder` (`ff_cinepak_encoder`).
pub struct CinepakEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    pix_fmt: i32,
    w: usize,
    h: usize,
    curframe: i32,
    randctx: AvLfg,
    lambda: u64,
    codebook_input: Vec<i32>,
    codebook_closest: Vec<i32>,
    mb: Vec<MbInfo>,
    min_strips: usize,
    max_strips: usize,
    last_frame: Frame,
    best_frame: Frame,
    scratch_frame: Frame,
    input_frame: Frame,
    frame_buf: Vec<u8>,
    strip_buf: Vec<u8>,
    // options
    /// `max_extra_cb_iterations` option (default 2).
    pub max_extra_cb_iterations: i32,
    /// `skip_empty_cb` option (default 0).
    pub skip_empty_cb: bool,
    /// `min_strips` option (default 1).
    pub min_min_strips: usize,
    /// `max_strips` option (default 3).
    pub max_max_strips: usize,
    /// `strip_number_adaptivity` option (default 0).
    pub strip_number_delta_range: usize,
    /// `avctx->gop_size` (default 12).
    pub gop_size: i32,
}

impl Default for CinepakEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            pix_fmt: -1,
            w: 0,
            h: 0,
            curframe: 0,
            randctx: AvLfg::init(1),
            lambda: 0,
            codebook_input: Vec::new(),
            codebook_closest: Vec::new(),
            mb: Vec::new(),
            min_strips: MIN_STRIPS,
            max_strips: 3,
            last_frame: Frame::gray(0, 0),
            best_frame: Frame::gray(0, 0),
            scratch_frame: Frame::gray(0, 0),
            input_frame: Frame::gray(0, 0),
            frame_buf: Vec::new(),
            strip_buf: Vec::new(),
            max_extra_cb_iterations: 2,
            skip_empty_cb: false,
            min_min_strips: MIN_STRIPS,
            max_max_strips: 3,
            strip_number_delta_range: 0,
            gop_size: 12,
        }
    }
}

impl CinepakEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn rgb(&self) -> bool {
        self.pix_fmt == AV_PIX_FMT_RGB24
    }

    fn entry_size(&self) -> usize {
        if self.rgb() {
            6
        } else {
            4
        }
    }

    fn certain(e: MbEncoding) -> bool {
        e != MbEncoding::Uncertain
    }
}

// ---------------------------------------------------------------------------
// vector decoding into a picture
// ---------------------------------------------------------------------------

fn decode_v1_vector(
    rgb: bool,
    entry_size: usize,
    dst: &mut Frame,
    x0: usize,
    y0: usize,
    v1_vector: usize,
    info: &StripInfo,
) {
    let cb = &info.v1_codebook[v1_vector * entry_size..];
    for q in 0..4 {
        let (dx, dy) = ((q & 1) * 2, (q >> 1) * 2);
        let v = cb[q];
        for i in 0..2 {
            for j in 0..2 {
                dst.set(0, x0 + dx + j, y0 + dy + i, v as u8);
            }
        }
    }
    if rgb {
        let (cx, cy) = (x0 >> 1, y0 >> 1);
        for i in 0..2 {
            for j in 0..2 {
                dst.set(1, cx + j, cy + i, cb[4] as u8);
                dst.set(2, cx + j, cy + i, cb[5] as u8);
            }
        }
    }
}

fn decode_v4_vector(
    rgb: bool,
    entry_size: usize,
    dst: &mut Frame,
    x0: usize,
    y0: usize,
    v4_vector: &[i32; 4],
    info: &StripInfo,
) {
    let mut i = 0;
    let mut y = 0;
    while y < 4 {
        let mut x = 0;
        while x < 4 {
            let cb = &info.v4_codebook[v4_vector[i] as usize * entry_size..];
            dst.set(0, x0 + x, y0 + y, cb[0] as u8);
            dst.set(0, x0 + x + 1, y0 + y, cb[1] as u8);
            dst.set(0, x0 + x, y0 + y + 1, cb[2] as u8);
            dst.set(0, x0 + x + 1, y0 + y + 1, cb[3] as u8);
            if rgb {
                dst.set(1, (x0 + x) >> 1, (y0 + y) >> 1, cb[4] as u8);
                dst.set(2, (x0 + x) >> 1, (y0 + y) >> 1, cb[5] as u8);
            }
            i += 1;
            x += 2;
        }
        y += 2;
    }
}

fn copy_mb(rgb: bool, a: &mut Frame, ax: usize, ay: usize, b: &Frame, bx: usize, by: usize) {
    for y in 0..MB_SIZE {
        for x in 0..MB_SIZE {
            a.set(0, ax + x, ay + y, b.get(0, bx + x, by + y));
        }
    }
    if rgb {
        for p in 1..=2 {
            for y in 0..MB_SIZE / 2 {
                for x in 0..MB_SIZE / 2 {
                    a.set(
                        p,
                        (ax >> 1) + x,
                        (ay >> 1) + y,
                        b.get(p, (bx >> 1) + x, (by >> 1) + y),
                    );
                }
            }
        }
    }
}

fn compute_mb_distortion(
    rgb: bool,
    a: &Frame,
    ax: usize,
    ay: usize,
    b: &Frame,
    bx: usize,
    by: usize,
) -> i32 {
    let mut ret = 0i32;
    for y in 0..MB_SIZE {
        for x in 0..MB_SIZE {
            let d = i32::from(a.get(0, ax + x, ay + y)) - i32::from(b.get(0, bx + x, by + y));
            ret = ret.wrapping_add(d * d);
        }
    }
    if rgb {
        for p in 1..=2 {
            for y in 0..MB_SIZE / 2 {
                for x in 0..MB_SIZE / 2 {
                    let d = i32::from(a.get(p, (ax >> 1) + x, (ay >> 1) + y))
                        - i32::from(b.get(p, (bx >> 1) + x, (by >> 1) + y));
                    ret = ret.wrapping_add(d * d);
                }
            }
        }
    }
    ret
}

// ---------------------------------------------------------------------------
// strip encoding
// ---------------------------------------------------------------------------

fn write_chunk_header(buf: &mut [u8], ofs: usize, chunk_type: i32, chunk_size: usize) {
    buf[ofs] = chunk_type as u8;
    let v = (chunk_size + CHUNK_HEADER_SIZE) as u32;
    buf[ofs + 1] = (v >> 16) as u8;
    buf[ofs + 2] = (v >> 8) as u8;
    buf[ofs + 3] = v as u8;
}

fn write_strip_header(buf: &mut [u8], h: usize, keyframe: bool, strip_size: usize, w: usize) {
    buf[0] = if keyframe { 0x10 } else { 0x11 };
    let v = (strip_size + STRIP_HEADER_SIZE) as u32;
    buf[1] = (v >> 16) as u8;
    buf[2] = (v >> 8) as u8;
    buf[3] = v as u8;
    buf[4] = 0;
    buf[5] = 0; // AV_WB16(&buf[4], 0)
    buf[6] = 0;
    buf[7] = 0; // AV_WB16(&buf[6], 0)
    buf[8] = ((h as u32) >> 8) as u8;
    buf[9] = h as u8;
    buf[10] = ((w as u32) >> 8) as u8;
    buf[11] = w as u8;
}

fn write_cvid_header(
    buf: &mut [u8],
    w: usize,
    h: usize,
    num_strips: usize,
    data_size: usize,
    isakeyframe: bool,
) {
    buf[0] = if isakeyframe { 0 } else { 1 };
    let v = (data_size + CVID_HEADER_SIZE) as u32;
    buf[1] = (v >> 16) as u8;
    buf[2] = (v >> 8) as u8;
    buf[3] = v as u8;
    buf[4] = ((w as u32) >> 8) as u8;
    buf[5] = w as u8;
    buf[6] = ((h as u32) >> 8) as u8;
    buf[7] = h as u8;
    buf[8] = ((num_strips as u32) >> 8) as u8;
    buf[9] = num_strips as u8;
}

fn encode_codebook(
    rgb: bool,
    entry_size: usize,
    codebook: &[i32],
    size: usize,
    chunk_type_yuv: i32,
    chunk_type_gray: i32,
    buf: &mut [u8],
    ret: &mut usize,
) {
    let chunk_type = if rgb { chunk_type_yuv } else { chunk_type_gray };
    write_chunk_header(buf, *ret, chunk_type, entry_size * size);
    *ret += CHUNK_HEADER_SIZE;
    for x in 0..size {
        for y in 0..entry_size {
            let v = codebook[y + x * entry_size] as u8;
            buf[*ret] = v ^ if y >= 4 { 0x80 } else { 0 };
            *ret += 1;
        }
    }
}

/// `encode_mode`: returns the number of bytes written into `buf`.
#[allow(clippy::too_many_arguments)]
fn encode_mode(
    rgb: bool,
    skip_empty_cb: bool,
    w: usize,
    y0: usize,
    h: usize,
    mb: &[MbInfo],
    scratch: &mut Frame,
    last: &Frame,
    info: &StripInfo,
    buf: &mut [u8],
) -> usize {
    let mut ret = 0usize;
    let mb_count = w * h / MB_AREA;
    let entry_size = if rgb { 6 } else { 4 };

    if info.v4_size != 0 || !skip_empty_cb {
        encode_codebook(
            rgb,
            entry_size,
            &info.v4_codebook,
            info.v4_size,
            0x20,
            0x24,
            buf,
            &mut ret,
        );
    }
    if info.v1_size != 0 || !skip_empty_cb {
        encode_codebook(
            rgb,
            entry_size,
            &info.v1_codebook,
            info.v1_size,
            0x22,
            0x26,
            buf,
            &mut ret,
        );
    }

    // update the scratch picture
    let mut z = 0usize;
    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            let m = mb[z];
            if info.mode == CinepakMode::Mc && m.best_encoding == MbEncoding::Skip {
                copy_mb(rgb, scratch, x, y0 + y, last, x, y0 + y);
            } else if info.mode == CinepakMode::V1Only || m.best_encoding == MbEncoding::V1 {
                decode_v1_vector(rgb, entry_size, scratch, x, y0 + y, m.v1_vector as usize, info);
            } else {
                decode_v4_vector(rgb, entry_size, scratch, x, y0 + y, &m.v4_vector, info);
            }
            z += 1;
            x += MB_SIZE;
        }
        y += MB_SIZE;
    }

    match info.mode {
        CinepakMode::V1Only => {
            write_chunk_header(buf, ret, 0x32, mb_count);
            ret += CHUNK_HEADER_SIZE;
            for x in 0..mb_count {
                buf[ret] = mb[x].v1_vector as u8;
                ret += 1;
            }
        }
        CinepakMode::V1V4 => {
            let header_ofs = ret;
            ret += CHUNK_HEADER_SIZE;
            let mut x = 0usize;
            while x < mb_count {
                let mut flags = 0u32;
                let end = (x + 32).min(mb_count);
                for y in x..end {
                    if mb[y].best_encoding == MbEncoding::V4 {
                        flags |= 1u32 << (31 - (y - x));
                    }
                }
                buf[ret..ret + 4].copy_from_slice(&flags.to_be_bytes());
                ret += 4;
                for y in x..end {
                    let m = &mb[y];
                    if m.best_encoding == MbEncoding::V1 {
                        buf[ret] = m.v1_vector as u8;
                        ret += 1;
                    } else {
                        for z in 0..4 {
                            buf[ret] = m.v4_vector[z] as u8;
                            ret += 1;
                        }
                    }
                }
                x += 32;
            }
            write_chunk_header(buf, header_ofs, 0x30, ret - header_ofs - CHUNK_HEADER_SIZE);
        }
        CinepakMode::Mc => {
            let header_ofs = ret;
            ret += CHUNK_HEADER_SIZE;
            let mut flags = 0u32;
            let mut bits = 0i32;
            let mut temp = [0u8; 64];
            let mut temp_size = 0usize;

            for x in 0..mb_count {
                let m = mb[x];
                flags |= u32::from(m.best_encoding != MbEncoding::Skip) << (31 - bits);
                bits += 1;
                let mut needs_extra_bit = false;
                let mut should_write_temp = false;

                if m.best_encoding != MbEncoding::Skip {
                    if bits < 32 {
                        flags |= u32::from(m.best_encoding == MbEncoding::V4) << (31 - bits);
                        bits += 1;
                    } else {
                        needs_extra_bit = true;
                    }
                }

                if bits == 32 {
                    buf[ret..ret + 4].copy_from_slice(&flags.to_be_bytes());
                    ret += 4;
                    flags = 0;
                    bits = 0;
                    if m.best_encoding == MbEncoding::Skip || needs_extra_bit {
                        buf[ret..ret + temp_size].copy_from_slice(&temp[..temp_size]);
                        ret += temp_size;
                        temp_size = 0;
                    } else {
                        should_write_temp = true;
                    }
                }

                if needs_extra_bit {
                    flags = u32::from(m.best_encoding == MbEncoding::V4) << 31;
                    bits = 1;
                }

                if m.best_encoding == MbEncoding::V1 {
                    temp[temp_size] = m.v1_vector as u8;
                    temp_size += 1;
                } else if m.best_encoding == MbEncoding::V4 {
                    for z in 0..4 {
                        temp[temp_size] = m.v4_vector[z] as u8;
                        temp_size += 1;
                    }
                }

                if should_write_temp {
                    buf[ret..ret + temp_size].copy_from_slice(&temp[..temp_size]);
                    ret += temp_size;
                    temp_size = 0;
                }
            }

            if bits > 0 {
                buf[ret..ret + 4].copy_from_slice(&flags.to_be_bytes());
                ret += 4;
                buf[ret..ret + temp_size].copy_from_slice(&temp[..temp_size]);
                ret += temp_size;
            }

            write_chunk_header(buf, header_ofs, 0x31, ret - header_ofs - CHUNK_HEADER_SIZE);
        }
    }
    ret
}

impl CinepakEncoder {
    /// `calculate_mode_score`.
    fn calculate_mode_score(
        &mut self,
        h: usize,
        info: &mut StripInfo,
        report: bool,
        training_set_v1_shrunk: &mut i32,
        training_set_v4_shrunk: &mut i32,
    ) -> i64 {
        let entry_size = self.entry_size() as i64;
        let mb_count = self.w * h / MB_AREA;
        let lambda = self.lambda as i64;
        let mut ret = lambda
            * ((if info.v1_size != 0 {
                CHUNK_HEADER_SIZE as i64 + info.v1_size as i64 * entry_size
            } else {
                0
            }) + (if info.v4_size != 0 {
                CHUNK_HEADER_SIZE as i64 + info.v4_size as i64 * entry_size
            } else {
                0
            }) + CHUNK_HEADER_SIZE as i64)
            << 3;

        match info.mode {
            CinepakMode::V1Only => {
                ret += lambda * 8 * mb_count as i64;
                for x in 0..mb_count {
                    let mb = &mut self.mb[x];
                    ret += FF_LAMBDA_SCALE * i64::from(mb.v1_error);
                    mb.best_encoding = MbEncoding::V1;
                }
            }
            CinepakMode::V1V4 => {
                if report {
                    *training_set_v1_shrunk = 0;
                    *training_set_v4_shrunk = 0;
                    for x in 0..mb_count {
                        let mb = &self.mb[x];
                        let score1 = if mb.best_encoding == MbEncoding::V1 {
                            lambda * 9 + FF_LAMBDA_SCALE * i64::from(mb.v1_error)
                        } else {
                            lambda * 33 + FF_LAMBDA_SCALE * i64::from(mb.v4_error)
                        };
                        ret += score1;
                    }
                } else {
                    for x in 0..mb_count {
                        let mb = &mut self.mb[x];
                        let score1 = lambda * 9 + FF_LAMBDA_SCALE * i64::from(mb.v1_error);
                        let score2 = lambda * 33 + FF_LAMBDA_SCALE * i64::from(mb.v4_error);
                        if score1 <= score2 {
                            ret += score1;
                            mb.best_encoding = MbEncoding::V1;
                        } else {
                            ret += score2;
                            mb.best_encoding = MbEncoding::V4;
                        }
                    }
                }
            }
            CinepakMode::Mc => {
                if report {
                    let mut v1_shrunk = 0;
                    let mut v4_shrunk = 0;
                    for x in 0..mb_count {
                        let mb = &mut self.mb[x];
                        let score1 = lambda + FF_LAMBDA_SCALE * i64::from(mb.skip_error);
                        if mb.best_encoding == MbEncoding::Skip {
                            ret += score1;
                        } else if mb.best_encoding == MbEncoding::V1 {
                            let score2 = lambda * 10 + FF_LAMBDA_SCALE * i64::from(mb.v1_error);
                            if score2 >= score1 {
                                mb.best_encoding = MbEncoding::Skip;
                                v1_shrunk += 1;
                                ret += score1;
                            } else {
                                ret += score2;
                            }
                        } else {
                            let score3 = lambda * 34 + FF_LAMBDA_SCALE * i64::from(mb.v4_error);
                            if score3 >= score1 {
                                mb.best_encoding = MbEncoding::Skip;
                                v4_shrunk += 1;
                                ret += score1;
                            } else {
                                ret += score3;
                            }
                        }
                    }
                    *training_set_v1_shrunk = v1_shrunk;
                    *training_set_v4_shrunk = v4_shrunk;
                } else {
                    for x in 0..mb_count {
                        let mb = &mut self.mb[x];
                        let score1 = lambda + FF_LAMBDA_SCALE * i64::from(mb.skip_error);
                        let score2 = lambda * 10 + FF_LAMBDA_SCALE * i64::from(mb.v1_error);
                        let score3 = lambda * 34 + FF_LAMBDA_SCALE * i64::from(mb.v4_error);
                        if score1 <= score2 && score1 <= score3 {
                            ret += score1;
                            mb.best_encoding = MbEncoding::Skip;
                        } else if score2 <= score3 {
                            ret += score2;
                            mb.best_encoding = MbEncoding::V1;
                        } else {
                            ret += score3;
                            mb.best_encoding = MbEncoding::V4;
                        }
                    }
                }
            }
        }
        ret
    }

    /// `quantize`: returns the (possibly shrunk) codebook size.
    fn quantize(
        &mut self,
        y0: usize,
        h: usize,
        data: &Frame,
        v1mode: bool,
        info: &mut StripInfo,
        encoding: MbEncoding,
    ) -> Result<usize, i32> {
        let entry_size = self.entry_size();
        let mut size = if v1mode { info.v1_size } else { info.v4_size };
        let w = self.w;

        let mut i = 0usize;
        let mut y = 0usize;
        while y < h {
            let mut x = 0usize;
            while x < w {
                if Self::certain(encoding) && self.mb[y * w / MB_AREA + x / MB_SIZE].best_encoding != encoding
                {
                    x += MB_SIZE;
                    continue;
                }
                let span = if v1mode { 1 } else { 4 };
                let base =
                    &mut self.codebook_input[i * entry_size..(i + span) * entry_size];
                if v1mode {
                    let mut j = 0usize;
                    let mut y2 = 0usize;
                    while y2 < entry_size {
                        let mut x2 = 0usize;
                        while x2 < 4 {
                            let plane = if y2 < 4 { 0 } else { 1 + (x2 >> 1) };
                            let shift = usize::from(y2 >= 4);
                            let x3 = if shift != 0 { 0 } else { x2 };
                            let y3 = if shift != 0 { 0 } else { y2 };
                            let xx = (x + x3) >> shift;
                            let yy = (y0 + y + y3) >> shift;
                            let ls = data.linesize[plane];
                            let px = |dx: usize, dy: usize| -> i32 {
                                i32::from(
                                    data.data[plane]
                                        .get(xx + dx + (yy + dy) * ls)
                                        .copied()
                                        .unwrap_or(0),
                                )
                            };
                            base[j] = (px(0, 0) + px(1, 0) + px(0, 1) + px(1, 1)) >> 2;
                            j += 1;
                            x2 += 2;
                        }
                        y2 += 2;
                    }
                } else {
                    let mut j = 0usize;
                    let mut y2 = 0usize;
                    while y2 < MB_SIZE {
                        let mut x2 = 0usize;
                        while x2 < MB_SIZE {
                            for k in 0..entry_size {
                                let plane = if k >= 4 { k - 3 } else { 0 };
                                let (x3, y3) = if k >= 4 {
                                    ((x + x2) >> 1, (y0 + y + y2) >> 1)
                                } else {
                                    (x + x2 + (k & 1), y0 + y + y2 + (k >> 1))
                                };
                                base[j] = i32::from(
                                    data.data[plane]
                                        .get(x3 + y3 * data.linesize[plane])
                                        .copied()
                                        .unwrap_or(0),
                                );
                                j += 1;
                            }
                            x2 += 2;
                        }
                        y2 += 2;
                    }
                }
                i += if v1mode { 1 } else { 4 };
                x += MB_SIZE;
            }
            y += MB_SIZE;
        }

        if i == 0 {
            return Ok(0);
        }
        if i < size {
            size = i;
        }

        {
            let codebook = if v1mode {
                &mut info.v1_codebook
            } else {
                &mut info.v4_codebook
            };
            elbg_do(
                &self.codebook_input,
                entry_size,
                i,
                codebook,
                size,
                1,
                &mut self.codebook_closest,
                &mut self.randctx,
            )?;
        }

        let rgb = self.rgb();
        let mut vq_data = Frame::vq(rgb);

        let mut i = 0usize;
        let mut j = 0usize;
        let mut y = 0usize;
        while y < h {
            let mut x = 0usize;
            while x < w {
                let mb = &mut self.mb[j];
                if Self::certain(encoding) && mb.best_encoding != encoding {
                    x += MB_SIZE;
                    j += 1;
                    continue;
                }
                if v1mode {
                    mb.v1_vector = self.codebook_closest[i];
                    decode_v1_vector(
                        rgb,
                        entry_size,
                        &mut vq_data,
                        0,
                        0,
                        mb.v1_vector as usize,
                        info,
                    );
                    mb.v1_error = compute_mb_distortion(rgb, data, x, y0 + y, &vq_data, 0, 0);
                } else {
                    for k in 0..4 {
                        mb.v4_vector[k] = self.codebook_closest[i + k];
                    }
                    decode_v4_vector(rgb, entry_size, &mut vq_data, 0, 0, &mb.v4_vector, info);
                    mb.v4_error = compute_mb_distortion(rgb, data, x, y0 + y, &vq_data, 0, 0);
                }
                i += if v1mode { 1 } else { 4 };
                x += MB_SIZE;
                j += 1;
            }
            y += MB_SIZE;
        }

        Ok(size)
    }

    /// `calculate_skip_errors`.
    fn calculate_skip_errors(&mut self, y0: usize, h: usize, last: &Frame, data: &Frame) {
        let mut i = 0;
        let mut y = 0;
        while y < h {
            let mut x = 0;
            while x < self.w {
                self.mb[i].skip_error =
                    compute_mb_distortion(self.rgb(), last, x, y0 + y, data, x, y0 + y);
                i += 1;
                x += MB_SIZE;
            }
            y += MB_SIZE;
        }
    }

    /// `rd_strip`: returns `(size, strip bytes)`.
    fn rd_strip(
        &mut self,
        y0: usize,
        h: usize,
        keyframe: bool,
        last: &Frame,
        data: &Frame,
        best_score: &mut i64,
        no_skip: &mut bool,
    ) -> Result<(usize, Vec<u8>), i32> {
        let mut best_size = 0usize;
        let mut best_strip = Vec::new();
        let mut info = StripInfo::default();
        let mut v1shrunk = 0;
        let mut v4shrunk = 0;

        if !keyframe {
            self.calculate_skip_errors(y0, h, last, data);
        }

        const SMALLEST_CODEBOOK: usize = 1;
        let mut v1enough = false;
        let mut v1_size = SMALLEST_CODEBOOK;
        while v1_size <= CODEBOOK_MAX && !v1enough {
            let mut v4enough = false;
            let mut v4_size = 0usize;
            while v4_size <= v1_size && !v4enough {
                for mode in [CinepakMode::V1Only, CinepakMode::V1V4, CinepakMode::Mc] {
                    if keyframe && mode == CinepakMode::Mc {
                        continue;
                    }

                    if mode == CinepakMode::V1Only {
                        info.v1_size = v1_size;
                        let new_v1_size =
                            self.quantize(y0, h, data, true, &mut info, MbEncoding::Uncertain)?;
                        info.v1_size = new_v1_size;
                        if info.v1_size < v1_size {
                            v1enough = true;
                        }
                        info.v4_size = 0;
                    } else {
                        if v4_size == 0 {
                            continue;
                        }
                        if mode == CinepakMode::V1V4 {
                            info.v4_size = v4_size;
                            let new_v4_size = self
                                .quantize(y0, h, data, false, &mut info, MbEncoding::Uncertain)?;
                            info.v4_size = new_v4_size;
                            if info.v4_size < v4_size {
                                v4enough = true;
                            }
                        }
                    }

                    info.mode = mode;
                    let mut score =
                        self.calculate_mode_score(h, &mut info, false, &mut v1shrunk, &mut v4shrunk);

                    if mode != CinepakMode::V1Only {
                        let mut extra_iterations_limit = self.max_extra_cb_iterations;
                        info.v1_size = v1_size;
                        let new_v1_size =
                            self.quantize(y0, h, data, true, &mut info, MbEncoding::V1)?;
                        if new_v1_size < info.v1_size {
                            info.v1_size = new_v1_size;
                        }
                        info.v4_size = v4_size;
                        let new_v4_size =
                            self.quantize(y0, h, data, false, &mut info, MbEncoding::V4)?;
                        if new_v4_size < info.v4_size {
                            info.v4_size = new_v4_size;
                        }

                        loop {
                            score = self.calculate_mode_score(
                                h,
                                &mut info,
                                true,
                                &mut v1shrunk,
                                &mut v4shrunk,
                            );
                            let reiterate = (v1shrunk != 0 || v4shrunk != 0)
                                && extra_iterations_limit > 0;
                            if !reiterate {
                                break;
                            }
                            extra_iterations_limit -= 1;
                            if v1shrunk != 0 {
                                info.v1_size = v1_size;
                                let new_v1_size =
                                    self.quantize(y0, h, data, true, &mut info, MbEncoding::V1)?;
                                if new_v1_size < info.v1_size {
                                    info.v1_size = new_v1_size;
                                }
                            }
                            if v4shrunk != 0 {
                                info.v4_size = v4_size;
                                let new_v4_size =
                                    self.quantize(y0, h, data, false, &mut info, MbEncoding::V4)?;
                                if new_v4_size < info.v4_size {
                                    info.v4_size = new_v4_size;
                                }
                            }
                        }
                    }

                    if best_size == 0 || score < *best_score {
                        *best_score = score;
                        let mut strip_buf = vec![0u8; self.strip_buf.len()];
                        best_size = encode_mode(
                            self.rgb(),
                            self.skip_empty_cb,
                            self.w,
                            y0,
                            h,
                            &self.mb,
                            &mut self.scratch_frame,
                            last,
                            &info,
                            &mut strip_buf[STRIP_HEADER_SIZE..],
                        );
                        *no_skip = info.mode != CinepakMode::Mc;
                        write_strip_header(&mut strip_buf, h, keyframe, best_size, self.w);
                        best_strip = strip_buf[..STRIP_HEADER_SIZE + best_size].to_vec();
                    }
                }

                v4_size = if v4_size != 0 {
                    v4_size << 2
                } else if v1_size >= SMALLEST_CODEBOOK << 2 {
                    v1_size >> 2
                } else {
                    SMALLEST_CODEBOOK
                };
            }
            v1_size <<= 2;
        }

        best_size += STRIP_HEADER_SIZE;
        Ok((best_size, best_strip))
    }

    /// `rd_frame`: returns `(packet bytes, got_keyframe)`.
    fn rd_frame(&mut self, frame: &AVFrame, isakeyframe: bool) -> Result<(Vec<u8>, bool), i32> {
        let rgb = self.rgb();
        let w = self.w;
        let h = self.h;

        // Build the input picture.
        let packed_rgb: Option<Vec<u8>> = if rgb {
            // Packed RGB24 triples, tightly packed, then converted below.
            let stride = frame.linesize[0].max(0) as usize;
            let src = frame.plane(0);
            let mut packed = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w * 3 {
                    packed[y * w * 3 + x] = src.get(y * stride + x).copied().unwrap_or(0);
                }
            }
            Some(packed)
        } else {
            None
        };
        let gray_frame: Option<Frame> = if rgb {
            None
        } else {
            let stride = frame.linesize[0].max(0) as usize;
            let src = frame.plane(0);
            let mut f = Frame::gray(w, h);
            for y in 0..h {
                for x in 0..w {
                    f.set(0, x, y, src.get(y * stride + x).copied().unwrap_or(0));
                }
            }
            Some(f)
        };

        if let Some(packed) = &packed_rgb {
            let mut y = 0;
            while y < h {
                let mut x = 0;
                while x < w {
                    let mut r = 0i32;
                    let mut g = 0i32;
                    let mut b = 0i32;
                    for i in 0..4 {
                        let i1 = i & 1;
                        let i2 = usize::from(i >= 2);
                        let o = (y + i2) * w * 3 + (x + i1) * 3;
                        let rr = i32::from(packed.get(o).copied().unwrap_or(0));
                        let gg = i32::from(packed.get(o + 1).copied().unwrap_or(0));
                        let bb = i32::from(packed.get(o + 2).copied().unwrap_or(0));
                        r += rr;
                        g += gg;
                        b += bb;
                        let yv = ((2396625 * rr + 4793251 * gg + 1198732 * bb) >> 23).clamp(0, 255);
                        self.input_frame.set(0, x + i1, y + i2, yv as u8);
                    }
                    let u = ((-299683 * r - 599156 * g + 898839 * b) >> 23).clamp(-128, 127);
                    self.input_frame.set(1, x >> 1, y >> 1, (u + 128) as u8);
                    let v = ((748893 * r - 599156 * g - 149737 * b) >> 23).clamp(-128, 127);
                    self.input_frame.set(2, x >> 1, y >> 1, (v + 128) as u8);
                    x += 2;
                }
                y += 2;
            }
        }

        let last = self.last_frame.clone();
        let data = if rgb {
            self.input_frame.clone()
        } else {
            gray_frame.unwrap_or_else(|| Frame::gray(w, h))
        };

        let mut best_score = 0i64;
        let mut best_nstrips = 0usize;
        let mut best_strip_offsets = [0usize; MAX_STRIPS];
        let mut got_keyframe = false;
        let mut out = Vec::new();

        let mut num_strips = self.min_strips;
        while num_strips <= self.max_strips && num_strips <= h / MB_SIZE {
            let mut strip_offsets = [0usize; MAX_STRIPS];
            let mut all_no_skip = true;
            let mut score = 0i64;
            let mut size = 0usize;

            let mut y = 0usize;
            let mut strip = 1usize;
            while y < h {
                strip_offsets[strip - 1] = size + CVID_HEADER_SIZE;
                let mut nexty = strip * h / num_strips;
                if nexty & 3 != 0 {
                    nexty += 4 - (nexty & 3);
                }
                if (nexty as i64) - (y as i64) <= 0 {
                    strip += 1;
                    y = nexty;
                    continue;
                }
                let strip_height = nexty - y;

                let mut no_skip = false;
                let mut score_temp = 0i64;
                let (temp_size, strip_bytes) = self.rd_strip(
                    y,
                    strip_height,
                    isakeyframe,
                    &last,
                    &data,
                    &mut score_temp,
                    &mut no_skip,
                )?;

                score += score_temp;
                size += temp_size;
                all_no_skip &= no_skip;

                let off = strip_offsets[strip - 1];
                if self.frame_buf.len() < off + strip_bytes.len() {
                    self.frame_buf.resize(off + strip_bytes.len(), 0);
                }
                self.frame_buf[off..off + strip_bytes.len()].copy_from_slice(&strip_bytes);

                strip += 1;
                y = nexty;
            }

            if best_nstrips == 0 || score < best_score {
                best_score = score;
                let mut hdr = [0u8; CVID_HEADER_SIZE];
                write_cvid_header(&mut hdr, w, h, num_strips, size, all_no_skip);
                let mut packet = Vec::with_capacity(CVID_HEADER_SIZE + size);
                packet.extend_from_slice(&hdr);
                packet.extend_from_slice(
                    &self.frame_buf[CVID_HEADER_SIZE..CVID_HEADER_SIZE + size],
                );

                std::mem::swap(&mut self.best_frame, &mut self.scratch_frame);
                out = packet;
                best_nstrips = num_strips;
                got_keyframe = all_no_skip;
                best_strip_offsets = strip_offsets;
            }

            if num_strips as i64 - best_nstrips as i64 > 4 {
                break;
            }
            num_strips += 1;
        }

        // Update strip headers in frame_buf (after the packet was copied).
        for i in 0..best_nstrips {
            self.frame_buf[best_strip_offsets[i]] = if got_keyframe { 0x10 } else { 0x11 };
        }

        // Let the number of strips slowly adapt to the content.
        if self.strip_number_delta_range == 0 {
            if best_nstrips == self.max_strips {
                self.max_strips = best_nstrips + 1;
                if self.max_strips >= self.max_max_strips {
                    self.max_strips = self.max_max_strips;
                }
            } else {
                self.max_strips = best_nstrips;
            }
            self.min_strips = self.max_strips.saturating_sub(1);
            if self.min_strips < self.min_min_strips {
                self.min_strips = self.min_min_strips;
            }
        } else {
            self.max_strips = best_nstrips + self.strip_number_delta_range;
            if self.max_strips >= self.max_max_strips {
                self.max_strips = self.max_max_strips;
            }
            self.min_strips = best_nstrips.saturating_sub(self.strip_number_delta_range);
            if self.min_strips < self.min_min_strips {
                self.min_strips = self.min_min_strips;
            }
        }

        Ok((out, got_keyframe))
    }
}

impl Encoder for CinepakEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 3 != 0 || par.height & 3 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format != AV_PIX_FMT_RGB24 && par.format != AV_PIX_FMT_GRAY8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.min_min_strips > self.max_max_strips {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pix_fmt = par.format;
        self.w = par.width as usize;
        self.h = par.height as usize;
        let (w, h) = (self.w, self.h);
        let rgb = self.rgb();

        self.codebook_input = vec![0i32; (if rgb { 6 } else { 4 }) * (w * h) / 4];
        self.codebook_closest = vec![0i32; (w * h) / 4];
        self.mb = vec![MbInfo::default(); w * h / MB_AREA];
        self.last_frame = if rgb { Frame::rgb(w, h) } else { Frame::gray(w, h) };
        self.best_frame = if rgb { Frame::rgb(w, h) } else { Frame::gray(w, h) };
        self.scratch_frame = if rgb { Frame::rgb(w, h) } else { Frame::gray(w, h) };
        self.input_frame = if rgb { Frame::rgb(w, h) } else { Frame::gray(w, h) };

        let mb_count = w * h / MB_AREA;
        let strip_buf_size = STRIP_HEADER_SIZE
            + 3 * CHUNK_HEADER_SIZE
            + 2 * VECTOR_MAX * CODEBOOK_MAX
            + 4 * (mb_count + (mb_count + 15) / 16)
            + (2 * CODEBOOK_MAX) / 8;
        let frame_buf_size = CVID_HEADER_SIZE + self.max_max_strips * strip_buf_size;
        self.strip_buf = vec![0u8; strip_buf_size];
        self.frame_buf = vec![0u8; frame_buf_size];

        self.randctx = AvLfg::init(1);
        self.curframe = 0;
        self.min_strips = self.min_min_strips;
        self.max_strips = self.max_max_strips;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.lambda = if f.quality != 0 {
                    (f.quality - 1) as u64
                } else {
                    2 * FF_LAMBDA_SCALE as u64
                };
                let keyframe = self.curframe == 0;
                let (buf, got_keyframe) = self.rd_frame(f, keyframe)?;
                let mut pkt = AVPacket::new(&buf);
                if got_keyframe {
                    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                    self.curframe = 0;
                }
                self.queue.push_back(pkt);

                std::mem::swap(&mut self.last_frame, &mut self.best_frame);
                self.curframe += 1;
                if self.curframe >= self.gop_size {
                    self.curframe = 0;
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        AV_CODEC_ID_CINEPAK
    }

    fn name(&self) -> &'static str {
        "cinepak"
    }
}
