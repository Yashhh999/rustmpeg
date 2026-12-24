//! Apple ProRes encoder (`prores_ks`) - literal port of
//! `libavcodec/proresenc_kostya.c` + `proresenc_kostya_common.c`
//! (FFmpeg release/9.1).
//!
//! The encoder accepts the three upstream pixel formats (`yuv422p10le`,
//! `yuv444p10le`, `yuva444p10le`), computes per-slice quantisers with the
//! trellis search, applies the IJG 10-bit integer FDCT (`jfdctint.c`) and
//! writes the ProRes frame/picture/slice headers plus the rice/exp-Golomb
//! coded DC/AC and alpha planes.
//!
//! Options mirror the upstream `AVOption` table: `mbs_per_slice` (8),
//! `profile` (auto), `vendor` ("Lavc"), `bits_per_mb` (0), `quant_mat`
//! (auto), `alpha_bits` (16). The slice-quantiser search is executed
//! sequentially (upstream runs one job per macroblock row through
//! `execute2`); each job is independent, so the output is identical.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use std::collections::VecDeque;

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

use crate::jfdctint::jpeg_fdct_islow_10;
use crate::proresenc_kostya_common::{
    av_log2, ff_prores_kostya_encode_init, ff_prores_kostya_write_frame_header,
    ff_prores_kostya_write_picture_header, ProresCommonContext, ProresCommonInput,
    ProresFrameHeaderParams, ProresProfileInfo, CFACTOR_Y422, CFACTOR_Y444, MAX_MBS_PER_SLICE,
    MAX_PLANES, MAX_STORED_Q, PRORES_PROFILE_4444, PRORES_PROFILE_4444XQ, PRORES_PROFILE_AUTO,
    PRORES_PROFILE_HQ, PROGRESSIVE_SCAN, PROFILE_INFO, QUANT_MAT_DEFAULT,
};

/// `AV_PIX_FMT_YUVA444P10LE` (not declared by `rustmpeg-util`).
const AV_PIX_FMT_YUVA444P10LE: i32 = 91;

/// `TRELLIS_WIDTH`.
const TRELLIS_WIDTH: i32 = 16;
/// `SCORE_LIMIT`.
const SCORE_LIMIT: i32 = i32::MAX / 2;

/// `FIRST_DC_CB`.
const FIRST_DC_CB: u8 = 0xB8;

/// `ff_prores_dc_codebook` (`proresdata.c`).
const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
/// `ff_prores_run_to_cb` (`proresdata.c`).
const RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
/// `ff_prores_level_to_cb` (`proresdata.c`).
const LEVEL_TO_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `av_zero_extend`.
#[inline]
fn av_zero_extend(value: i32, bits: i32) -> u32 {
    if bits <= 0 {
        0
    } else if bits >= 32 {
        value as u32
    } else {
        (value as u32) & ((1u32 << bits) - 1)
    }
}

/// `GET_SIGN(x)`.
#[inline]
fn get_sign(x: i32) -> i32 {
    x >> 31
}

/// `MAKE_CODE(x)`.
#[inline]
fn make_code(x: i32) -> i32 {
    x.wrapping_mul(2) ^ get_sign(x)
}

/// `FFABS` on `int` (wrapping for INT_MIN, as the C expression is UB there but
/// in practice wraps).
#[inline]
fn ffabs(x: i32) -> i32 {
    x.wrapping_abs()
}

/// Read a little-endian u16 at `off`, 0 past the end (C reads the padded
/// frame buffer; a safe port returns 0).
#[inline]
fn rd16(data: &[u8], off: usize) -> u16 {
    match (data.get(off), data.get(off + 1)) {
        (Some(a), Some(b)) => u16::from_le_bytes([*a, *b]),
        _ => 0,
    }
}

/// `put_sbits` (`put_bits.h`): `put_bits(n, value & ((1 << n) - 1))`.
#[inline]
fn put_sbits(pb: &mut PutBitContext, n: i32, value: i32) {
    pb.put_bits(n, u64::from(av_zero_extend(value, n)));
}

/// `bytestream_put_be16` on a byte slice at `pos`.
#[inline]
fn put_be16(buf: &mut [u8], pos: usize, v: i32) {
    let b = (v as u16).to_be_bytes();
    if pos + 1 < buf.len() {
        buf[pos] = b[0];
        buf[pos + 1] = b[1];
    }
}

/// `bytestream_put_be32` on a byte slice at `pos`.
#[inline]
fn put_be32(buf: &mut [u8], pos: usize, v: i32) {
    let b = (v as u32).to_be_bytes();
    if pos + 3 < buf.len() {
        buf[pos..pos + 4].copy_from_slice(&b);
    }
}

// ---------------------------------------------------------------------------
// Trellis node
// ---------------------------------------------------------------------------

/// `struct TrellisNode`.
#[derive(Clone, Copy, Default)]
struct TrellisNode {
    prev_node: i32,
    quant: i32,
    bits: i32,
    score: i32,
}

// ---------------------------------------------------------------------------
// Thread data
// ---------------------------------------------------------------------------

/// `ProresThreadData`.
struct ProresThreadData {
    blocks: Vec<[i16; 64]>,
    emu_buf: [u16; 16 * 16],
    custom_q: [i16; 64],
    custom_chroma_q: [i16; 64],
    nodes: Vec<TrellisNode>,
}

impl ProresThreadData {
    fn new(slices_width: usize) -> Self {
        Self {
            blocks: vec![[0i16; 64]; MAX_PLANES * 4 * MAX_MBS_PER_SLICE],
            emu_buf: [0u16; 16 * 16],
            custom_q: [0i16; 64],
            custom_chroma_q: [0i16; 64],
            nodes: vec![TrellisNode::default(); (slices_width + 1) * TRELLIS_WIDTH as usize],
        }
    }
}

// ---------------------------------------------------------------------------
// Encoder context
// ---------------------------------------------------------------------------

/// Options of the upstream `AVOption` table (names/defaults identical).
#[derive(Clone, Debug)]
pub struct ProresKostyaOptions {
    /// `mbs_per_slice` (default 8, range 1..=8).
    pub mbs_per_slice: i32,
    /// `profile` (default auto = -1).
    pub profile: i32,
    /// `vendor` 4-byte ID (default "Lavc").
    pub vendor: [u8; 4],
    /// `bits_per_mb` (default 0).
    pub bits_per_mb: i32,
    /// `quant_mat` (default auto = -1).
    pub quant_mat: i32,
    /// `alpha_bits` (default 16, range 0..=16).
    pub alpha_bits: i32,
    /// `AV_CODEC_FLAG_INTERLACED_DCT`.
    pub interlaced_dct: bool,
    /// `AVCodecContext.global_quality` (0 unless the caller sets it).
    pub global_quality: i32,
}

impl Default for ProresKostyaOptions {
    fn default() -> Self {
        Self {
            mbs_per_slice: 8,
            profile: PRORES_PROFILE_AUTO,
            vendor: *b"Lavc",
            bits_per_mb: 0,
            quant_mat: -1,
            alpha_bits: 16,
            interlaced_dct: false,
            global_quality: 0,
        }
    }
}

/// `ProresContext` plus the encoder-side packet queue.
pub struct ProresKostyaEncoder {
    pub opts: ProresKostyaOptions,

    // ProresContext
    emu_buf: [u16; 16 * 16],
    quants: [[i16; 64]; MAX_STORED_Q],
    quants_chroma: [[i16; 64]; MAX_STORED_Q],
    quant_mat: [u8; 64],
    quant_chroma_mat: [u8; 64],
    scantable: [u8; 64],
    mb_width: i32,
    mb_height: i32,
    mbs_per_slice: i32,
    num_chroma_blocks: i32,
    chroma_factor: i32,
    slices_width: i32,
    slices_per_picture: i32,
    pictures_per_frame: i32,
    cur_picture_idx: i32,
    num_planes: i32,
    bits_per_mb: i32,
    force_quant: i32,
    alpha_bits: i32,
    warn: i32,
    quant_sel: i32,
    frame_size_upper_bound: i32,
    slice_size_upper_bound: i32,
    profile: i32,
    profile_info: ProresProfileInfo,
    slice_q: Vec<i32>,
    tdata: ProresThreadData,

    // AVCodecContext pieces
    width: i32,
    height: i32,
    pix_fmt: i32,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVPacket>,
    pic: Option<AVFrame>,
}

impl Default for ProresKostyaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ProresKostyaEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(ProresKostyaOptions::default())
    }

    #[must_use]
    pub fn with_options(opts: ProresKostyaOptions) -> Self {
        Self {
            opts,
            emu_buf: [0; 16 * 16],
            quants: [[0; 64]; MAX_STORED_Q],
            quants_chroma: [[0; 64]; MAX_STORED_Q],
            quant_mat: [0; 64],
            quant_chroma_mat: [0; 64],
            scantable: PROGRESSIVE_SCAN,
            mb_width: 0,
            mb_height: 0,
            mbs_per_slice: 0,
            num_chroma_blocks: 0,
            chroma_factor: 0,
            slices_width: 0,
            slices_per_picture: 0,
            pictures_per_frame: 1,
            cur_picture_idx: 0,
            num_planes: 0,
            bits_per_mb: 0,
            force_quant: 0,
            alpha_bits: 0,
            warn: 0,
            quant_sel: 0,
            frame_size_upper_bound: 0,
            slice_size_upper_bound: 0,
            profile: PRORES_PROFILE_AUTO,
            profile_info: PROFILE_INFO[0],
            slice_q: Vec::new(),
            tdata: ProresThreadData::new(0),
            width: 0,
            height: 0,
            pix_fmt: -1,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
            pic: None,
        }
    }

    // -- proresenc_kostya_common.c -----------------------------------------

    /// `ff_prores_kostya_encode_init` (in proresenc_kostya_common.rs).
    fn encode_init(&mut self) -> Result<(), i32> {
        let input = ProresCommonInput {
            width: self.width,
            height: self.height,
            pix_fmt: self.pix_fmt,
            mbs_per_slice: self.opts.mbs_per_slice,
            profile: self.opts.profile,
            quant_sel: self.opts.quant_mat,
            bits_per_mb: self.opts.bits_per_mb,
            alpha_bits: self.opts.alpha_bits,
            global_quality: self.opts.global_quality,
            interlaced: self.opts.interlaced_dct,
            vendor: self.opts.vendor,
        };
        let mut common = ProresCommonContext::default();
        ff_prores_kostya_encode_init(&mut common, &input)?;
        self.scantable = common.scantable;
        self.mbs_per_slice = common.mbs_per_slice;
        self.profile = common.profile;
        self.profile_info = common.profile_info;
        self.alpha_bits = common.alpha_bits;
        self.chroma_factor = common.chroma_factor;
        self.num_planes = common.num_planes;
        self.mb_width = common.mb_width;
        self.mb_height = common.mb_height;
        self.slices_width = common.slices_width;
        self.slices_per_picture = common.slices_per_picture;
        self.pictures_per_frame = common.pictures_per_frame;
        self.quant_sel = common.quant_sel;
        self.quant_mat = common.quant_mat;
        self.quant_chroma_mat = common.quant_chroma_mat;
        self.bits_per_mb = common.bits_per_mb;
        self.force_quant = common.force_quant;
        self.frame_size_upper_bound = common.frame_size_upper_bound;
        self.slice_size_upper_bound = common.slice_size_upper_bound;
        self.quants = common.quants;
        self.quants_chroma = common.quants_chroma;

        self.slice_q = vec![0; self.slices_per_picture.max(0) as usize];
        self.tdata = ProresThreadData::new(self.slices_width.max(0) as usize);

        if self.force_quant == 0 {
            let min_quant = self.profile_info.min_quant;
            let max_quant = self.profile_info.max_quant;
            for i in min_quant..max_quant + 2 {
                self.tdata.nodes[i as usize].prev_node = -1;
                self.tdata.nodes[i as usize].bits = 0;
                self.tdata.nodes[i as usize].score = 0;
            }
        }

        Ok(())
    }

    // -- FDCT ---------------------------------------------------------------

    /// `prores_fdct` (`fdctdsp` default = `ff_jpeg_fdct_islow_10` for
    /// `bits_per_raw_sample == 10`, no CPU SIMD).
    fn prores_fdct<F: Fn(usize, usize) -> u16>(read: F, block: &mut [i16; 64]) {
        for y in 0..8 {
            for x in 0..8 {
                block[y * 8 + x] = read(x, y) as i16;
            }
        }
        jpeg_fdct_islow_10(block);
    }

    /// One 8x8 block from a byte plane at (`off_x`, `off_y`) in pixels.
    fn fdct_plane(src: &[u8], linesize: usize, off_x: usize, off_y: usize, block: &mut [i16; 64]) {
        Self::prores_fdct(
            |x, y| rd16(src, off_y * linesize + off_x * 2 + y * linesize + x * 2),
            block,
        );
    }

    /// `get_slice_data` (no context state is touched).
    fn get_slice_data(
        src: &[u8],
        linesize: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        blocks: &mut [[i16; 64]],
        mbs_per_slice: usize,
        blocks_per_mb: usize,
        is_chroma: bool,
    ) {
        let mb_width = 4 * blocks_per_mb;
        let mut blk = 0usize;
        for i in 0..mbs_per_slice {
            let x = x0 + i * mb_width;
            if x >= w {
                for b in blocks.iter_mut().skip(blk).take((mbs_per_slice - i) * blocks_per_mb) {
                    *b = [0; 64];
                }
                return;
            }
            let fully_inside = x + mb_width <= w && y0 + 16 <= h;
            let mut emu = [0u16; 16 * 16];
            if !fully_inside {
                let bw = (w - x).min(mb_width);
                let bh = (h - y0).min(16);
                for j in 0..bh {
                    for k in 0..bw {
                        emu[j * 16 + k] = rd16(src, (i * mb_width + k) * 2 + j * linesize);
                    }
                    let pix = emu[j * 16 + bw - 1];
                    for k in bw..mb_width {
                        emu[j * 16 + k] = pix;
                    }
                }
                for j in bh..16 {
                    let (head, tail) = emu.split_at_mut(j * 16);
                    tail[..mb_width].copy_from_slice(&head[(bh - 1) * 16..(bh - 1) * 16 + mb_width]);
                }
            }
            let read = |bx: usize, by: usize| -> u16 {
                if fully_inside {
                    rd16(src, (i * mb_width + bx) * 2 + by * linesize)
                } else {
                    emu[by * 16 + bx]
                }
            };
            if !is_chroma {
                Self::prores_fdct(|bx, by| read(bx, by), &mut blocks[blk]);
                blk += 1;
                if blocks_per_mb > 2 {
                    Self::prores_fdct(|bx, by| read(bx + 8, by), &mut blocks[blk]);
                    blk += 1;
                }
                Self::prores_fdct(|bx, by| read(bx, by + 8), &mut blocks[blk]);
                blk += 1;
                if blocks_per_mb > 2 {
                    Self::prores_fdct(|bx, by| read(bx + 8, by + 8), &mut blocks[blk]);
                    blk += 1;
                }
            } else {
                Self::prores_fdct(|bx, by| read(bx, by), &mut blocks[blk]);
                blk += 1;
                Self::prores_fdct(|bx, by| read(bx, by + 8), &mut blocks[blk]);
                blk += 1;
                if blocks_per_mb > 2 {
                    Self::prores_fdct(|bx, by| read(bx + 8, by), &mut blocks[blk]);
                    blk += 1;
                    Self::prores_fdct(|bx, by| read(bx + 8, by + 8), &mut blocks[blk]);
                    blk += 1;
                }
            }
        }
    }

    /// `get_alpha_data`.
    fn get_alpha_data(
        src: &[u8],
        linesize: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        blocks: &mut [u16],
        mbs_per_slice: usize,
        abits: i32,
    ) {
        let slice_width = 16 * mbs_per_slice;
        let copy_w = (w.saturating_sub(x0)).min(slice_width);
        let copy_h = (h.saturating_sub(y0)).min(16);
        let mut row = 0usize;
        for i in 0..copy_h {
            let dst = &mut blocks[i * slice_width..(i + 1) * slice_width];
            for j in 0..copy_w {
                dst[j] = rd16(src, j * 2 + i * linesize);
            }
            if abits == 8 {
                for v in dst.iter_mut().take(copy_w) {
                    *v >>= 2;
                }
            } else {
                for v in dst.iter_mut().take(copy_w) {
                    *v = (*v << 6) | (*v >> 4);
                }
            }
            let last = if copy_w > 0 { dst[copy_w - 1] } else { 0 };
            for v in dst.iter_mut().skip(copy_w) {
                *v = last;
            }
            row = i + 1;
        }
        for i in row..16 {
            let (head, tail) = blocks.split_at_mut(i * slice_width);
            tail[..slice_width]
                .copy_from_slice(&head[(i - 1) * slice_width..i * slice_width]);
        }
    }

    // -- bitstream coding ----------------------------------------------------

    /// `encode_vlc_codeword`.
    fn encode_vlc_codeword(pb: &mut PutBitContext, codebook: u8, val: i32) {
        let switch_bits = (codebook & 3) as i32 + 1;
        let rice_order = (codebook >> 5) as i32;
        let exp_order = ((codebook >> 2) & 7) as i32;
        let switch_val = switch_bits << rice_order;
        let mut val = val;

        if val >= switch_val {
            val -= switch_val - (1 << exp_order);
            let exponent = av_log2(val as u32);
            pb.put_bits(exponent - exp_order + switch_bits, 0);
            pb.put_bits(exponent + 1, val as u32 as u64);
        } else {
            let exponent = val >> rice_order;
            if exponent != 0 {
                pb.put_bits(exponent, 0);
            }
            pb.put_bits(1, 1);
            if rice_order != 0 {
                put_sbits(pb, rice_order, val);
            }
        }
    }

    /// `encode_dcs`.
    fn encode_dcs(pb: &mut PutBitContext, blocks: &[[i16; 64]], blocks_per_slice: usize, scale: i16) {
        let mut codebook = 5;
        let scale = i32::from(scale);
        let mut prev_dc = (i32::from(blocks[0][0]) - 0x4000) / scale;
        Self::encode_vlc_codeword(pb, FIRST_DC_CB, make_code(prev_dc));
        let mut sign = 0i32;

        for b in blocks.iter().take(blocks_per_slice).skip(1) {
            let dc = (i32::from(b[0]) - 0x4000) / scale;
            let mut delta = dc - prev_dc;
            let new_sign = get_sign(delta);
            delta = (delta ^ sign) - sign;
            let code = make_code(delta);
            Self::encode_vlc_codeword(pb, DC_CODEBOOK[codebook as usize], code);
            codebook = code.min(6);
            sign = new_sign;
            prev_dc = dc;
        }
    }

    /// `encode_acs`.
    fn encode_acs(
        pb: &mut PutBitContext,
        blocks: &[[i16; 64]],
        blocks_per_slice: usize,
        scan: &[u8; 64],
        qmat: &[i16; 64],
    ) {
        let mut prev_run = 4usize;
        let mut prev_level = 2usize;
        let mut run = 0i32;
        let max_coeffs = blocks_per_slice << 6;

        for i in 1..64 {
            let mut idx = scan[i] as usize;
            while idx < max_coeffs {
                let blk = idx >> 6;
                let coef = idx & 63;
                let level = i32::from(blocks[blk][coef]) / i32::from(qmat[scan[i] as usize]);
                if level != 0 {
                    let abs_level = ffabs(level);
                    Self::encode_vlc_codeword(pb, RUN_TO_CB[prev_run], run);
                    Self::encode_vlc_codeword(pb, LEVEL_TO_CB[prev_level], abs_level - 1);
                    put_sbits(pb, 1, get_sign(level));

                    prev_run = (run.min(15)) as usize;
                    prev_level = (abs_level.min(9)) as usize;
                    run = 0;
                } else {
                    run += 1;
                }
                idx += 64;
            }
        }
    }

    /// `encode_slice_plane`.
    fn encode_slice_plane(
        &self,
        pb: &mut PutBitContext,
        blocks: &[[i16; 64]],
        mbs_per_slice: usize,
        blocks_per_mb: usize,
        qmat: &[i16; 64],
    ) {
        let blocks_per_slice = mbs_per_slice * blocks_per_mb;
        Self::encode_dcs(pb, blocks, blocks_per_slice, qmat[0]);
        Self::encode_acs(pb, blocks, blocks_per_slice, &self.scantable, qmat);
    }

    /// `put_alpha_diff`.
    fn put_alpha_diff(pb: &mut PutBitContext, cur: i32, prev: i32, abits: i32) {
        let dbits = if abits == 8 { 4 } else { 7 };
        let dsize = 1i32 << (dbits - 1);
        let mut diff = cur - prev;

        diff = av_zero_extend(diff, abits) as i32;
        if diff >= (1 << abits) - dsize {
            diff -= 1 << abits;
        }
        if diff < -dsize || diff > dsize || diff == 0 {
            pb.put_bits(1, 1);
            pb.put_bits(abits, diff as u32 as u64);
        } else {
            pb.put_bits(1, 0);
            pb.put_bits(dbits - 1, (ffabs(diff) - 1) as u32 as u64);
            pb.put_bits(1, u64::from(diff < 0));
        }
    }

    /// `put_alpha_run`.
    fn put_alpha_run(pb: &mut PutBitContext, run: i32) {
        if run != 0 {
            pb.put_bits(1, 0);
            if run < 0x10 {
                pb.put_bits(4, run as u32 as u64);
            } else {
                pb.put_bits(15, run as u32 as u64);
            }
        } else {
            pb.put_bits(1, 1);
        }
    }

    /// `encode_alpha_plane`.
    fn encode_alpha_plane(
        &self,
        pb: &mut PutBitContext,
        mbs_per_slice: usize,
        blocks: &[u16],
        _quant: i32,
    ) {
        let abits = self.alpha_bits;
        let mask = (1i32 << abits) - 1;
        let num_coeffs = mbs_per_slice * 256;
        let mut prev = mask;
        let mut idx = 0usize;
        let mut run = 0i32;

        let mut cur = i32::from(blocks[idx]);
        idx += 1;
        Self::put_alpha_diff(pb, cur, prev, abits);
        prev = cur;
        loop {
            cur = i32::from(blocks[idx]);
            idx += 1;
            if cur != prev {
                Self::put_alpha_run(pb, run);
                Self::put_alpha_diff(pb, cur, prev, abits);
                prev = cur;
                run = 0;
            } else {
                run += 1;
            }
            if idx >= num_coeffs {
                break;
            }
        }
        Self::put_alpha_run(pb, run);
    }

    /// `encode_slice`: writes the payload of one slice, returns the per-plane
    /// byte `sizes` and total size.
    fn encode_slice(
        &mut self,
        pb: &mut PutBitContext,
        sizes: &mut [i32; 4],
        x: i32,
        y: i32,
        quant: i32,
        mbs_per_slice: i32,
    ) -> i32 {
        let mut total_size = 0i32;
        let mps = mbs_per_slice as usize;

        let line_add: i32 = if self.pictures_per_frame == 1 {
            0
        } else {
            let top = self
                .pic
                .as_ref()
                .is_some_and(|p| p.flags & frame_flag::TOP_FIELD_FIRST != 0);
            self.cur_picture_idx ^ i32::from(!top)
        };
        let mut line_add = line_add;
        if (y << 4) * self.pictures_per_frame + line_add >= self.height {
            line_add = 0;
        }
        let picture_height =
            (self.height - line_add + self.pictures_per_frame - 1) / self.pictures_per_frame;

        let mut qmat = [0i16; 64];
        let mut qmat_chroma = [0i16; 64];
        if self.force_quant != 0 {
            qmat = self.quants[0];
            qmat_chroma = self.quants_chroma[0];
        } else if quant < MAX_STORED_Q as i32 {
            qmat = self.quants[quant as usize];
            qmat_chroma = self.quants_chroma[quant as usize];
        } else {
            for i in 0..64 {
                qmat[i] = i16::from(self.quant_mat[i]) * (quant as i16);
                qmat_chroma[i] = i16::from(self.quant_chroma_mat[i]) * (quant as i16);
            }
        }

        let pic = self.pic.take().expect("picture set");
        for i in 0..self.num_planes as usize {
            let is_chroma = i == 1 || i == 2;
            let (xp, yp, num_cblocks, pwidth) =
                if !is_chroma || self.chroma_factor == CFACTOR_Y444 {
                    ((x << 4) as usize, (y << 4) as usize, 4usize, self.width as usize)
                } else {
                    ((x << 3) as usize, (y << 4) as usize, 2usize, (self.width >> 1) as usize)
                };

            let frame_linesize = pic.linesize[i] as usize;
            let linesize = frame_linesize * self.pictures_per_frame as usize;
            let plane = pic.plane(i);
            let off = yp * linesize + line_add as usize * frame_linesize + xp * 2;
            let src = &plane[off.min(plane.len())..];

            let mut blocks = std::mem::take(&mut self.tdata.blocks);
            let plane_blocks = &mut blocks[i * 32..(i + 1) * 32];
            if i < 3 {
                Self::get_slice_data(
                    src,
                    linesize,
                    xp,
                    yp,
                    pwidth,
                    picture_height as usize,
                    plane_blocks,
                    mps,
                    num_cblocks,
                    is_chroma,
                );
                let qm = if is_chroma { &qmat_chroma } else { &qmat };
                self.encode_slice_plane(pb, plane_blocks, mps, num_cblocks, qm);
            } else {
                let mut alpha_blocks = [0u16; 16 * 16 * MAX_MBS_PER_SLICE];
                Self::get_alpha_data(
                    src,
                    linesize,
                    xp,
                    yp,
                    pwidth,
                    picture_height as usize,
                    &mut alpha_blocks,
                    mps,
                    self.alpha_bits,
                );
                self.encode_alpha_plane(pb, mps, &alpha_blocks, quant);
            }
            self.tdata.blocks = blocks;
            pb.flush_put_bits();
            sizes[i] = pb.put_bytes_output() - total_size;
            total_size = pb.put_bytes_output();
        }
        self.pic = Some(pic);
        total_size
    }

    // -- estimation / trellis ------------------------------------------------

    /// `estimate_vlc`.
    fn estimate_vlc(codebook: u8, val: i32) -> i32 {
        let switch_bits = (codebook & 3) as i32 + 1;
        let rice_order = (codebook >> 5) as i32;
        let exp_order = ((codebook >> 2) & 7) as i32;
        let switch_val = switch_bits << rice_order;
        let mut val = val;

        if val >= switch_val {
            val -= switch_val - (1 << exp_order);
            let exponent = av_log2(val as u32);
            exponent * 2 - exp_order + switch_bits + 1
        } else {
            (val >> rice_order) + rice_order + 1
        }
    }

    /// `estimate_dcs`.
    fn estimate_dcs(error: &mut i32, blocks: &[[i16; 64]], blocks_per_slice: usize, scale: i16) -> i32 {
        let scale = i32::from(scale);
        let mut codebook = 5;
        let mut prev_dc = (i32::from(blocks[0][0]) - 0x4000) / scale;
        let mut bits = Self::estimate_vlc(FIRST_DC_CB, make_code(prev_dc));
        let mut sign = 0i32;
        *error += ffabs(i32::from(blocks[0][0]) - 0x4000) % scale;

        for b in blocks.iter().take(blocks_per_slice).skip(1) {
            let dc = (i32::from(b[0]) - 0x4000) / scale;
            *error += ffabs(i32::from(b[0]) - 0x4000) % scale;
            let mut delta = dc - prev_dc;
            let new_sign = get_sign(delta);
            delta = (delta ^ sign) - sign;
            let code = make_code(delta);
            bits += Self::estimate_vlc(DC_CODEBOOK[codebook as usize], code);
            codebook = code.min(6);
            sign = new_sign;
            prev_dc = dc;
        }
        bits
    }

    /// `estimate_acs`.
    fn estimate_acs(
        error: &mut i32,
        blocks: &[[i16; 64]],
        blocks_per_slice: usize,
        scan: &[u8; 64],
        qmat: &[i16; 64],
    ) -> i32 {
        let mut prev_run = 4usize;
        let mut prev_level = 2usize;
        let mut run = 0i32;
        let max_coeffs = blocks_per_slice << 6;
        let mut bits = 0i32;

        for i in 1..64 {
            let mut idx = scan[i] as usize;
            while idx < max_coeffs {
                let blk = idx >> 6;
                let coef = idx & 63;
                let level = i32::from(blocks[blk][coef]) / i32::from(qmat[scan[i] as usize]);
                *error += ffabs(i32::from(blocks[blk][coef])) % i32::from(qmat[scan[i] as usize]);
                if level != 0 {
                    let abs_level = ffabs(level);
                    bits += Self::estimate_vlc(RUN_TO_CB[prev_run], run);
                    bits += Self::estimate_vlc(LEVEL_TO_CB[prev_level], abs_level - 1) + 1;
                    prev_run = (run.min(15)) as usize;
                    prev_level = (abs_level.min(9)) as usize;
                    run = 0;
                } else {
                    run += 1;
                }
                idx += 64;
            }
        }
        bits
    }

    /// `estimate_slice_plane`.
    fn estimate_slice_plane(
        &self,
        error: &mut i32,
        plane: usize,
        mbs_per_slice: usize,
        blocks_per_mb: usize,
        qmat: &[i16; 64],
        td: &ProresThreadData,
    ) -> i32 {
        let blocks_per_slice = mbs_per_slice * blocks_per_mb;
        let plane_blocks = &td.blocks[plane * 32..];
        let mut bits = Self::estimate_dcs(error, plane_blocks, blocks_per_slice, qmat[0]);
        bits += Self::estimate_acs(error, plane_blocks, blocks_per_slice, &self.scantable, qmat);
        (bits + 7) & !7
    }

    /// `est_alpha_diff`.
    fn est_alpha_diff(cur: i32, prev: i32, abits: i32) -> i32 {
        let dbits = if abits == 8 { 4 } else { 7 };
        let dsize = 1i32 << (dbits - 1);
        let mut diff = cur - prev;

        diff = av_zero_extend(diff, abits) as i32;
        if diff >= (1 << abits) - dsize {
            diff -= 1 << abits;
        }
        if diff < -dsize || diff > dsize || diff == 0 {
            abits + 1
        } else {
            dbits + 1
        }
    }

    /// `estimate_alpha_plane`. C reads the plane through an `int16_t *`, so
    /// the values written by `get_alpha_data` (uint16_t) are re-read as
    /// signed 16-bit here - exactly like upstream.
    fn estimate_alpha_plane(&self, mbs_per_slice: usize) -> i32 {
        let abits = self.alpha_bits;
        let mask = (1i32 << abits) - 1;
        let num_coeffs = mbs_per_slice * 256;
        let plane = &self.tdata.blocks[3 * 32..];
        let get = |idx: usize| -> i32 { i32::from(plane[idx >> 6][idx & 63]) };
        let mut prev = mask;
        let mut idx = 0usize;
        let mut run = 0i32;

        let mut cur = get(idx);
        idx += 1;
        let mut bits = Self::est_alpha_diff(cur, prev, abits);
        prev = cur;
        loop {
            cur = get(idx);
            idx += 1;
            if cur != prev {
                if run == 0 {
                    bits += 1;
                } else if run < 0x10 {
                    bits += 4;
                } else {
                    bits += 15;
                }
                bits += Self::est_alpha_diff(cur, prev, abits);
                prev = cur;
                run = 0;
            } else {
                run += 1;
            }
            if idx >= num_coeffs {
                break;
            }
        }
        if run != 0 {
            if run < 0x10 {
                bits += 4;
            } else {
                bits += 15;
            }
        }
        bits
    }

    /// `find_slice_quant`: fills the trellis layer and returns the best node.
    fn find_slice_quant(
        &mut self,
        trellis_node: i32,
        x: i32,
        y: i32,
        mbs_per_slice: i32,
    ) -> i32 {
        let min_quant = self.profile_info.min_quant;
        let max_quant = self.profile_info.max_quant;
        let mbs = x + mbs_per_slice;
        let mut num_cblocks = [0i32; MAX_PLANES];
        let mut is_chroma = [false; MAX_PLANES];
        let mut linesize = [0usize; 4];

        let line_add: i32 = if self.pictures_per_frame == 1 {
            0
        } else {
            let top = self
                .pic
                .as_ref()
                .is_some_and(|p| p.flags & frame_flag::TOP_FIELD_FIRST != 0);
            self.cur_picture_idx ^ i32::from(!top)
        };
        let mut line_add = line_add;
        if (y << 4) * self.pictures_per_frame + line_add >= self.height {
            line_add = 0;
        }
        let picture_height =
            (self.height - line_add + self.pictures_per_frame - 1) / self.pictures_per_frame;

        let pic = self.pic.take().expect("picture set");
        for i in 0..self.num_planes as usize {
            is_chroma[i] = i == 1 || i == 2;
            let (xp, yp, num_cblocks_i, pwidth) =
                if !is_chroma[i] || self.chroma_factor == CFACTOR_Y444 {
                    ((x << 4) as usize, (y << 4) as usize, 4usize, self.width as usize)
                } else {
                    ((x << 3) as usize, (y << 4) as usize, 2usize, (self.width >> 1) as usize)
                };
            num_cblocks[i] = num_cblocks_i as i32;

            let frame_linesize = pic.linesize[i] as usize;
            linesize[i] = frame_linesize * self.pictures_per_frame as usize;
            let plane = pic.plane(i);
            let off = yp * linesize[i] + line_add as usize * frame_linesize + xp * 2;
            let src = &plane[off.min(plane.len())..];

            let mut blocks = std::mem::take(&mut self.tdata.blocks);
            let plane_blocks = &mut blocks[i * 32..(i + 1) * 32];
            if i < 3 {
                Self::get_slice_data(
                    src,
                    linesize[i],
                    xp,
                    yp,
                    pwidth,
                    picture_height as usize,
                    plane_blocks,
                    mbs_per_slice as usize,
                    num_cblocks_i,
                    is_chroma[i],
                );
            } else {
                let mut alpha_blocks = [0u16; 16 * 16 * MAX_MBS_PER_SLICE];
                Self::get_alpha_data(
                    src,
                    linesize[i],
                    xp,
                    yp,
                    pwidth,
                    picture_height as usize,
                    &mut alpha_blocks,
                    mbs_per_slice as usize,
                    self.alpha_bits,
                );
                // C writes the uint16 values through the int16_t pointer.
                for b in 0..16 * mbs_per_slice as usize {
                    plane_blocks[b >> 6][b & 63] = alpha_blocks[b] as i16;
                }
            }
            self.tdata.blocks = blocks;
        }
        self.pic = Some(pic);

        for q in min_quant..max_quant + 2 {
            let idx = (trellis_node + q) as usize;
            self.tdata.nodes[idx].prev_node = -1;
            self.tdata.nodes[idx].quant = q;
        }

        let mut alpha_bits = 0i32;
        if self.alpha_bits != 0 {
            alpha_bits = self.estimate_alpha_plane(mbs_per_slice as usize);
        }

        let mut slice_bits = [0i32; TRELLIS_WIDTH as usize];
        let mut slice_score = [0i32; TRELLIS_WIDTH as usize];
        for q in min_quant..=max_quant {
            let mut bits = alpha_bits;
            let mut error = 0i32;
            {
                let td = &self.tdata;
                bits += self.estimate_slice_plane(&mut error, 0, mbs_per_slice as usize, num_cblocks[0] as usize, &self.quants[q as usize], td);
            }
            for i in 1..(self.num_planes - i32::from(self.alpha_bits != 0)) as usize {
                let td = &self.tdata;
                bits += self.estimate_slice_plane(
                    &mut error,
                    i,
                    mbs_per_slice as usize,
                    num_cblocks[i] as usize,
                    &self.quants_chroma[q as usize],
                    td,
                );
            }
            if bits > 65000 * 8 {
                error = SCORE_LIMIT;
            }
            slice_bits[q as usize] = bits;
            slice_score[q as usize] = error;
        }

        let overquant: i32;
        if slice_bits[max_quant as usize] <= self.bits_per_mb * mbs_per_slice {
            slice_bits[(max_quant + 1) as usize] = slice_bits[max_quant as usize];
            slice_score[(max_quant + 1) as usize] = slice_score[max_quant as usize] + 1;
            overquant = max_quant;
        } else {
            let mut q = max_quant + 1;
            let mut bits = 0;
            let mut error = 0;
            while q < 128 {
                bits = alpha_bits;
                error = 0;
                let (qmat, qmat_chroma) = if (q as usize) < MAX_STORED_Q {
                    (self.quants[q as usize], self.quants_chroma[q as usize])
                } else {
                    let mut qm = [0i16; 64];
                    let mut qc = [0i16; 64];
                    for i in 0..64 {
                        qm[i] = i16::from(self.quant_mat[i]) * (q as i16);
                        qc[i] = i16::from(self.quant_chroma_mat[i]) * (q as i16);
                    }
                    (qm, qc)
                };
                {
                    let td = &self.tdata;
                    bits += self.estimate_slice_plane(&mut error, 0, mbs_per_slice as usize, num_cblocks[0] as usize, &qmat, td);
                }
                for i in 1..(self.num_planes - i32::from(self.alpha_bits != 0)) as usize {
                    let td = &self.tdata;
                    bits += self.estimate_slice_plane(
                        &mut error,
                        i,
                        mbs_per_slice as usize,
                        num_cblocks[i] as usize,
                        &qmat_chroma,
                        td,
                    );
                }
                if bits <= self.bits_per_mb * mbs_per_slice {
                    break;
                }
                q += 1;
            }
            slice_bits[(max_quant + 1) as usize] = bits;
            slice_score[(max_quant + 1) as usize] = error;
            overquant = q;
        }
        self.tdata.nodes[(trellis_node + max_quant + 1) as usize].quant = overquant;

        let bits_limit = mbs * self.bits_per_mb;
        for pq in min_quant..max_quant + 2 {
            let prev = trellis_node - TRELLIS_WIDTH + pq;
            for q in min_quant..max_quant + 2 {
                let cur = trellis_node + q;
                let bits = self.tdata.nodes[prev as usize].bits + slice_bits[q as usize];
                let mut error = slice_score[q as usize];
                if bits > bits_limit {
                    error = SCORE_LIMIT;
                }
                let new_score = if self.tdata.nodes[prev as usize].score < SCORE_LIMIT
                    && error < SCORE_LIMIT
                {
                    self.tdata.nodes[prev as usize].score + error
                } else {
                    SCORE_LIMIT
                };
                let node = &mut self.tdata.nodes[cur as usize];
                if node.prev_node == -1 || node.score >= new_score {
                    node.bits = bits;
                    node.score = new_score;
                    node.prev_node = prev;
                }
            }
        }

        let mut error = self.tdata.nodes[(trellis_node + min_quant) as usize].score;
        let mut pq = trellis_node + min_quant;
        for q in min_quant + 1..max_quant + 2 {
            if self.tdata.nodes[(trellis_node + q) as usize].score <= error {
                error = self.tdata.nodes[(trellis_node + q) as usize].score;
                pq = trellis_node + q;
            }
        }
        pq
    }

    /// `find_quant_thread` for one macroblock row `y`.
    fn find_quant_thread(&mut self, y: i32) {
        let mut mbs_per_slice = self.mbs_per_slice;
        let mut q = 0i32;

        let mut mb = 0i32;
        let mut x = 0i32;
        while x < self.mb_width {
            while self.mb_width - x < mbs_per_slice {
                mbs_per_slice >>= 1;
            }
            q = self.find_slice_quant((mb + 1) * TRELLIS_WIDTH, x, y, mbs_per_slice);
            x += mbs_per_slice;
            mb += 1;
        }

        let mut x = self.slices_width - 1;
        while x >= 0 {
            self.slice_q[(x + y * self.slices_width) as usize] = self.tdata.nodes[q as usize].quant;
            q = self.tdata.nodes[q as usize].prev_node;
            x -= 1;
        }
    }

    // -- frame encoding ------------------------------------------------------

    /// `encode_frame`: returns the complete packet payload.
    fn encode_frame(&mut self) -> Result<Vec<u8>, i32> {
        let slice_hdr_size = 2 * self.num_planes as usize;
        let mut out: Vec<u8> = Vec::new();

        // frame atom + frame header (ff_prores_kostya_write_frame_header)
        out.extend_from_slice(&[0; 4]); // frame size
        let pic = self.pic.as_ref().expect("picture set");
        let top_field_first = pic.flags & frame_flag::TOP_FIELD_FIRST != 0;
        let header_params = ProresFrameHeaderParams {
            width: self.width,
            height: self.height,
            chroma_factor: self.chroma_factor,
            alpha_bits: self.alpha_bits,
            vendor: self.opts.vendor,
            interlaced_dct: self.opts.interlaced_dct,
            top_field_first,
            color_primaries: pic.color_primaries,
            color_trc: pic.color_trc,
            colorspace: pic.colorspace,
            quant_sel: self.quant_sel,
            quant_mat: &self.quant_mat,
            quant_chroma_mat: &self.quant_chroma_mat,
        };
        let _ = ff_prores_kostya_write_frame_header(&mut out, &header_params);

        for cur_picture_idx in 0..self.pictures_per_frame {
            self.cur_picture_idx = cur_picture_idx;
            // picture header (ff_prores_kostya_write_picture_header)
            let pic_start = out.len();
            let picture_size_pos = pic_start + 1;
            let _ = ff_prores_kostya_write_picture_header(
                &mut out,
                self.slices_per_picture,
                self.mbs_per_slice,
            );

            // seek table - filled during slice encoding
            let slice_sizes_pos = out.len();
            out.extend_from_slice(&vec![0u8; self.slices_per_picture.max(0) as usize * 2]);

            // slices
            if self.force_quant == 0 {
                for y in 0..self.mb_height {
                    self.find_quant_thread(y);
                }
            }

            let mut slice_index = 0usize;
            for y in 0..self.mb_height {
                let mut mbs_per_slice = self.mbs_per_slice;
                let mut mb = 0i32;
                let mut x = 0i32;
                while x < self.mb_width {
                    let q = if self.force_quant != 0 {
                        self.force_quant
                    } else {
                        self.slice_q[(mb + y * self.slices_width) as usize]
                    };
                    while self.mb_width - x < mbs_per_slice {
                        mbs_per_slice >>= 1;
                    }

                    out.push((slice_hdr_size << 3) as u8);
                    let slice_hdr_pos = out.len();
                    out.extend_from_slice(&vec![0u8; slice_hdr_size - 1]);

                    let mut pb = PutBitContext::new();
                    let mut sizes = [0i32; 4];
                    let _ = self.encode_slice(&mut pb, &mut sizes, x, y, q, mbs_per_slice);
                    out.extend_from_slice(pb.output());

                    out[slice_hdr_pos] = q as u8;
                    for i in 0..self.num_planes as usize - 1 {
                        put_be16(&mut out, slice_hdr_pos + 1 + 2 * i, sizes[i]);
                    }
                    let slice_size = slice_hdr_size as i32 + sizes[self.num_planes as usize - 1];
                    let mut slice_size = slice_size;
                    for s in sizes.iter().take(self.num_planes as usize - 1) {
                        slice_size += *s;
                    }
                    put_be16(&mut out, slice_sizes_pos + 2 * slice_index, slice_size);
                    slice_index += 1;

                    x += mbs_per_slice;
                    mb += 1;
                }
            }

            let picture_size = (out.len() - pic_start) as i32;
            put_be32(&mut out, picture_size_pos, picture_size);
        }

        let frame_size = out.len() as i32;
        put_be32(&mut out, 0, frame_size);
        Ok(out)
    }
}

impl Encoder for ProresKostyaEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        if !matches!(
            self.pix_fmt,
            AV_PIX_FMT_YUV422P10LE | AV_PIX_FMT_YUV444P10LE | AV_PIX_FMT_YUVA444P10LE
        ) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.encode_init()?;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                self.pic = Some(f.clone());
                let data = self.encode_frame()?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PRORES
    }

    fn name(&self) -> &'static str {
        "prores_ks"
    }
}
