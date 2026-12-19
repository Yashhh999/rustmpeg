//! id RoQ video encoder - literal port of `libavcodec/roqvideoenc.c`,
//! `libavcodec/roqvideo.c` (the reconstruction helpers) and the parts of
//! `libavcodec/roqvideo.h` it needs (FFmpeg release/9.1).
//!
//! Input is `AV_PIX_FMT_YUVJ444P`. The encoder splits each frame into 8x8
//! cels, each of which is coded as motion, codebook vector, or a quad-tree of
//! 4x4/2x2 vectors; two ELBG-generated codebooks are rebuilt for every frame.
//! Output is a RoQ chunk stream (`RoQ_INFO` once, then `RoQ_QUAD_CODEBOOK` /
//! `RoQ_QUAD_VQ` per frame), byte-identical to the C encoder for the same
//! input frames, gop size and lambda.
//!
//! Traps carried over from the C source:
//! * distortion costs use `(uint64_t)ROQ_LAMBDA_SCALE * dist + lambda * bits`
//!   but are stored back into an `int` `best_dist` (truncation preserved);
//! * `mainChunkSize` is a bit count and gets an extra 8 bits when the number
//!   of CCC cels is odd;
//! * typecodes are spooled *after* their arguments and the spool is flushed
//!   in 16-bit units, zero-padded at the end.

use crate::a64multi_enc::{elbg_do, AvLfg};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ROQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const CHROMA_BIAS: i32 = 1;
const MAX_CBS_4X4: usize = 256;
const MAX_CBS_2X2: usize = 256;
/// `ROQ_LAMBDA_SCALE` is `(uint64_t) FF_LAMBDA_SCALE` (128).
const ROQ_LAMBDA_SCALE: u64 = 128;

const ROQ_INFO: u16 = 0x1001;
const ROQ_QUAD_CODEBOOK: u16 = 0x1002;
const ROQ_QUAD_VQ: u16 = 0x1011;

const ROQ_ID_MOT: usize = 0x00;
const ROQ_ID_FCC: usize = 0x01;
const ROQ_ID_SLD: usize = 0x02;
const ROQ_ID_CCC: usize = 0x03;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RoqCell {
    y: [u8; 4],
    u: u8,
    v: u8,
}

#[derive(Clone, Copy, Default)]
struct RoqQCell {
    idx: [i32; 4],
}

#[derive(Clone, Copy, Default)]
struct MotionVect {
    d: [i32; 2],
}

/// A mutable YUV444 frame buffer used for the reconstruction.
struct FrameBuf {
    data: [Vec<u8>; 3],
    linesize: [usize; 3],
    width: usize,
    height: usize,
}

impl FrameBuf {
    fn new(width: usize, height: usize) -> Self {
        Self {
            data: [
                vec![0; width * height],
                vec![0; width * height],
                vec![0; width * height],
            ],
            linesize: [width, width, width],
            width,
            height,
        }
    }

    fn at(&self, p: usize, x: usize, y: usize) -> u8 {
        let i = y * self.linesize[p] + x;
        self.data[p].get(i).copied().unwrap_or(0)
    }

    fn set(&mut self, p: usize, x: usize, y: usize, v: u8) {
        let i = y * self.linesize[p] + x;
        if let Some(s) = self.data[p].get_mut(i) {
            *s = v;
        }
    }
}

/// Borrowed input frame view.
struct FrameView<'a> {
    data: [&'a [u8]; 3],
    linesize: [usize; 3],
}

impl<'a> FrameView<'a> {
    fn new(frame: &'a AVFrame) -> Self {
        let mut data = [&[][..]; 3];
        let mut linesize = [0usize; 3];
        for p in 0..3 {
            data[p] = frame.plane(p);
            linesize[p] = frame.linesize[p].max(0) as usize;
        }
        Self { data, linesize }
    }
}

#[derive(Clone)]
struct RoqCodebooks {
    num_cb4: i32,
    num_cb2: i32,
    used_cb2: [i32; MAX_CBS_2X2],
    used_cb4: [i32; MAX_CBS_4X4],
    unpacked_cb2: [u8; MAX_CBS_2X2 * 2 * 2 * 3],
    unpacked_cb4: [u8; MAX_CBS_4X4 * 4 * 4 * 3],
    unpacked_cb4_enlarged: [u8; MAX_CBS_4X4 * 8 * 8 * 3],
}

impl Default for RoqCodebooks {
    fn default() -> Self {
        Self {
            num_cb4: 0,
            num_cb2: 0,
            used_cb2: [0; MAX_CBS_2X2],
            used_cb4: [0; MAX_CBS_4X4],
            unpacked_cb2: [0; MAX_CBS_2X2 * 2 * 2 * 3],
            unpacked_cb4: [0; MAX_CBS_4X4 * 4 * 4 * 3],
            unpacked_cb4_enlarged: [0; MAX_CBS_4X4 * 8 * 8 * 3],
        }
    }
}

#[derive(Clone)]
struct RoqTempData {
    f2i4: [i32; MAX_CBS_4X4],
    i2f4: [i32; MAX_CBS_4X4],
    f2i2: [i32; MAX_CBS_2X2],
    i2f2: [i32; MAX_CBS_2X2],
    main_chunk_size: i32,
    num_cb4: i32,
    num_cb2: i32,
    codebooks: RoqCodebooks,
    used_option: [i32; 4],
}

impl Default for RoqTempData {
    fn default() -> Self {
        Self {
            f2i4: [0; MAX_CBS_4X4],
            i2f4: [0; MAX_CBS_4X4],
            f2i2: [0; MAX_CBS_2X2],
            i2f2: [0; MAX_CBS_2X2],
            main_chunk_size: 0,
            num_cb4: 0,
            num_cb2: 0,
            codebooks: RoqCodebooks::default(),
            used_option: [0; 4],
        }
    }
}

#[derive(Clone, Copy)]
struct SubcelEvaluation {
    eval_dist: [i32; 4],
    best_bit_use: i32,
    best_coding: usize,
    sub_cels: [i32; 4],
    motion: MotionVect,
    cb_entry: i32,
}

impl Default for SubcelEvaluation {
    fn default() -> Self {
        Self {
            eval_dist: [0; 4],
            best_bit_use: 0,
            best_coding: 0,
            sub_cels: [0; 4],
            motion: MotionVect::default(),
            cb_entry: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct CelEvaluation {
    eval_dist: [i32; 4],
    best_coding: usize,
    sub_cels: [SubcelEvaluation; 4],
    motion: MotionVect,
    cb_entry: i32,
    source_x: usize,
    source_y: usize,
}

impl Default for CelEvaluation {
    fn default() -> Self {
        Self {
            eval_dist: [0; 4],
            best_coding: 0,
            sub_cels: [SubcelEvaluation::default(); 4],
            motion: MotionVect::default(),
            cb_entry: 0,
            source_x: 0,
            source_y: 0,
        }
    }
}

struct RoqContext {
    last_frame: FrameBuf,
    current_frame: FrameBuf,
    width: usize,
    height: usize,
    cb2x2: [RoqCell; 256],
    cb4x4: [RoqQCell; 256],
}

// ---------------------------------------------------------------------------
// roqvideo.c helpers
// ---------------------------------------------------------------------------

fn apply_vector_2x2(ri: &mut RoqContext, x: usize, y: usize, cell: &RoqCell) {
    let f = &mut ri.current_frame;
    for i in 0..2 {
        for j in 0..2 {
            f.set(0, x + j, y + i, cell.y[i * 2 + j]);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            f.set(1, x + j, y + i, cell.u);
            f.set(2, x + j, y + i, cell.v);
        }
    }
}

fn apply_vector_4x4(ri: &mut RoqContext, x: usize, y: usize, cell: &RoqCell) {
    let f = &mut ri.current_frame;
    for i in 0..4 {
        for j in 0..4 {
            // C maps y[0] to the top-left 2x2, y[1] top-right,
            // y[2] bottom-left, y[3] bottom-right.
            f.set(0, x + j, y + i, cell.y[(i / 2) * 2 + j / 2]);
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            f.set(1, x + j, y + i, cell.u);
            f.set(2, x + j, y + i, cell.v);
        }
    }
}

fn apply_motion_generic(
    ri: &mut RoqContext,
    x: usize,
    y: usize,
    deltax: i32,
    deltay: i32,
    sz: usize,
) {
    let mx = x as i32 + deltax;
    let my = y as i32 + deltay;
    if mx < 0 || mx > ri.width as i32 - sz as i32 || my < 0 || my > ri.height as i32 - sz as i32
    {
        return;
    }
    let mx = mx as usize;
    let my = my as usize;
    for cp in 0..3 {
        for i in 0..sz {
            for j in 0..sz {
                let v = ri.last_frame.at(cp, mx + j, my + i);
                ri.current_frame.set(cp, x + j, y + i, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// distortion helpers
// ---------------------------------------------------------------------------

fn square(x: i32) -> i32 {
    x * x
}

fn eval_sse(a: &[u8], b: &[u8], count: usize) -> i32 {
    let mut diff = 0i32;
    for i in 0..count {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        diff += square(i32::from(bv) - i32::from(av));
    }
    diff
}

#[allow(clippy::too_many_arguments)]
fn block_sse(
    f1: &FrameView,
    f2: &FrameBuf,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    size: usize,
) -> i32 {
    let mut sse = 0i32;
    for k in 0..3 {
        let bias = if k != 0 { CHROMA_BIAS } else { 4 };
        let stride1 = f1.linesize[k];
        let stride2 = f2.linesize[k];
        for i in 0..size {
            let o1 = (y1 + i) * stride1 + x1;
            let o2 = (y2 + i) * stride2 + x2;
            sse += bias * eval_sse(&f1.data[k][o1.min(f1.data[k].len())..], &f2.data[k][o2.min(f2.data[k].len())..], size);
        }
    }
    sse
}

fn squared_diff_macroblock(a: &[u8], b: &[u8], size: usize) -> i32 {
    let mut sdiff = 0i32;
    let n = size * size;
    for cp in 0..3 {
        let bias = if cp != 0 { CHROMA_BIAS } else { 4 };
        sdiff += bias * eval_sse(&a[cp * n..], &b[cp * n..], n);
    }
    sdiff
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let mut b = b;
    if a > b {
        if c > b {
            b = if c > a { a } else { c };
        }
    } else if b > c {
        b = if c > a { c } else { a };
    }
    b
}

impl RoqContext {
    fn eval_motion_dist(&self, f: &FrameView, x: usize, y: usize, vect: MotionVect, size: usize) -> i32 {
        let mx = vect.d[0];
        let my = vect.d[1];
        if mx < -7 || mx > 7 {
            return i32::MAX;
        }
        if my < -7 || my > 7 {
            return i32::MAX;
        }
        let mx = mx + x as i32;
        let my = my + y as i32;
        if mx < 0
            || my < 0
            || mx > self.width as i32 - size as i32
            || my > self.height as i32 - size as i32
        {
            return i32::MAX;
        }
        block_sse(f, &self.last_frame, x, y, mx as usize, my as usize, size)
    }
}

fn get_frame_mb(frame: &FrameView, x: usize, y: usize, dim: usize) -> Vec<u8> {
    let mut mb = Vec::with_capacity(3 * dim * dim);
    for cp in 0..3 {
        let stride = frame.linesize[cp];
        for i in 0..dim {
            for j in 0..dim {
                mb.push(frame.data[cp].get((y + i) * stride + x + j).copied().unwrap_or(0));
            }
        }
    }
    mb
}

fn index_mb(cluster: &[u8], cb: &[u8], num_cb: usize, dim: usize) -> (i32, i32) {
    let mut ldiff = i32::MAX;
    let mut pick = 0usize;
    let n = dim * dim * 3;
    for i in 0..num_cb {
        let diff = squared_diff_macroblock(cluster, &cb[i * n..(i + 1) * n], dim);
        if diff < ldiff {
            ldiff = diff;
            pick = i;
        }
    }
    (pick as i32, ldiff)
}

fn unpack_roq_cell(cell: &RoqCell, u: &mut [u8]) {
    u[0..4].copy_from_slice(&cell.y);
    for k in 4..8 {
        u[k] = cell.u;
    }
    for k in 8..12 {
        u[k] = cell.v;
    }
}

fn unpack_roq_qcell(cb2: &[u8], qcell: &RoqQCell, u: &mut [u8]) {
    static OFFSETS: [usize; 4] = [0, 2, 8, 10];
    for cp in 0..3 {
        for i in 0..4 {
            let s = qcell.idx[i] as usize * 2 * 2 * 3 + 4 * cp;
            u[4 * 4 * cp + OFFSETS[i]] = cb2[s];
            u[4 * 4 * cp + OFFSETS[i] + 1] = cb2[s + 1];
            u[4 * 4 * cp + OFFSETS[i] + 4] = cb2[s + 2];
            u[4 * 4 * cp + OFFSETS[i] + 5] = cb2[s + 3];
        }
    }
}

fn enlarge_roq_mb4(base: &[u8], u: &mut [u8]) {
    let mut n = 0;
    for cp in 0..3 {
        for y in 0..8 {
            for x in 0..8 {
                u[n] = base[(y / 2) * 4 + (x / 2) + 16 * cp];
                n += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------

/// id RoQ video encoder (`ff_roq_encoder`).
pub struct RoqVideoEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    common: RoqContext,
    randctx: AvLfg,
    lambda: u64,
    this_motion4: Vec<MotionVect>,
    last_motion4: Vec<MotionVect>,
    this_motion8: Vec<MotionVect>,
    last_motion8: Vec<MotionVect>,
    frames_since_keyframe: u32,
    tmp_data: RoqTempData,
    results4: [RoqCell; 4 * MAX_CBS_4X4],
    tmp_codebook_buf: [i32; 24 * MAX_CBS_4X4],
    cel_evals: Vec<CelEvaluation>,
    closest_cb: Vec<i32>,
    points: Vec<i32>,
    first_frame: bool,
    /// `quake3_compat` option (default 1).
    pub quake3_compat: bool,
    /// `avctx->gop_size` (default 12).
    pub gop_size: i32,
}

impl Default for RoqVideoEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            common: RoqContext {
                last_frame: FrameBuf::new(0, 0),
                current_frame: FrameBuf::new(0, 0),
                width: 0,
                height: 0,
                cb2x2: [RoqCell::default(); 256],
                cb4x4: [RoqQCell::default(); 256],
            },
            randctx: AvLfg::init(1),
            lambda: 0,
            this_motion4: Vec::new(),
            last_motion4: Vec::new(),
            this_motion8: Vec::new(),
            last_motion8: Vec::new(),
            frames_since_keyframe: 0,
            tmp_data: RoqTempData::default(),
            results4: [RoqCell::default(); 4 * MAX_CBS_4X4],
            tmp_codebook_buf: [0; 24 * MAX_CBS_4X4],
            cel_evals: Vec::new(),
            closest_cb: Vec::new(),
            points: Vec::new(),
            first_frame: true,
            quake3_compat: true,
            gop_size: 12,
        }
    }
}

impl RoqVideoEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `create_cel_evals`.
fn create_cel_evals(evals: &mut Vec<CelEvaluation>, width: usize, height: usize) {
    evals.clear();
    evals.resize(width * height / 64, CelEvaluation::default());
    let mut n = 0;
    let mut y = 0;
    while y < height {
        let mut x = 0;
        while x < width {
            for i in 0..4 {
                evals[n].source_x = x + (i & 1) * 8;
                evals[n].source_y = y + (i & 2) * 4;
                n += 1;
            }
            x += 16;
        }
        y += 16;
    }
}

fn frame_block_to_cell(block: &mut [i32], frame: &FrameView, top: usize, left: usize) {
    let mut u = 0i32;
    let mut v = 0i32;
    let mut bi = 0;
    for i in 0..2 {
        for j in 0..2 {
            let x = top + i;
            let y = left + j;
            block[bi] = i32::from(
                frame.data[0]
                    .get(x * frame.linesize[0] + y)
                    .copied()
                    .unwrap_or(0),
            );
            bi += 1;
            let uu = frame.data[1]
                .get(x * frame.linesize[1] + y)
                .copied()
                .unwrap_or(0);
            let vv = frame.data[2]
                .get(x * frame.linesize[2] + y)
                .copied()
                .unwrap_or(0);
            u += i32::from(uu);
            v += i32::from(vv);
        }
    }
    block[bi] = (u + 2) / 4 * CHROMA_BIAS;
    block[bi + 1] = (v + 2) / 4 * CHROMA_BIAS;
}

/// `create_clusters`: fills `points` with 6-int cells for every 4x4 block.
fn create_clusters(frame: &FrameView, w: usize, h: usize, points: &mut [i32]) {
    let mut off = 0usize;
    let mut i = 0;
    while i < h {
        let mut j = 0;
        while j < w {
            for k in 0..2 {
                for l in 0..2 {
                    let cell = &mut points[off + (l + 2 * k) * 6..off + (l + 2 * k) * 6 + 6];
                    frame_block_to_cell(cell, frame, i + 2 * k, j + 2 * l);
                }
            }
            off += 24;
            j += 4;
        }
        i += 4;
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_codebook(
    points: &[i32],
    input_count: usize,
    results: &mut [RoqCell],
    size: usize,
    cbsize: usize,
    codebook: &mut [i32],
    closest_cb: &mut [i32],
    randctx: &mut AvLfg,
) -> Result<(), i32> {
    let c_size = size * size / 4;
    elbg_do(
        points,
        6 * c_size,
        input_count,
        codebook,
        cbsize,
        1,
        closest_cb,
        randctx,
    )?;

    let mut buf = 0usize;
    let mut r = 0usize;
    for _ in 0..cbsize {
        for _ in 0..c_size {
            for j in 0..4 {
                results[r].y[j] = codebook[buf] as u8;
                buf += 1;
            }
            results[r].u = ((codebook[buf] + CHROMA_BIAS / 2) / CHROMA_BIAS) as u8;
            buf += 1;
            results[r].v = ((codebook[buf] + CHROMA_BIAS / 2) / CHROMA_BIAS) as u8;
            buf += 1;
            r += 1;
        }
    }
    Ok(())
}

impl RoqVideoEncoder {
    fn generate_new_codebooks(&mut self, frame: &FrameView) -> Result<(), i32> {
        let width = self.common.width;
        let height = self.common.height;
        let max = width * height / 16;

        create_clusters(frame, width, height, &mut self.points);

        self.tmp_data.codebooks.num_cb4 = if self.quake3_compat {
            (MAX_CBS_4X4 - 1) as i32
        } else {
            MAX_CBS_4X4 as i32
        };

        generate_codebook(
            &self.points,
            max,
            &mut self.results4,
            4,
            self.tmp_data.codebooks.num_cb4 as usize,
            &mut self.tmp_codebook_buf,
            &mut self.closest_cb,
            &mut self.randctx,
        )?;

        let mut cb2 = self.common.cb2x2;
        generate_codebook(
            &self.points,
            max * 4,
            &mut cb2,
            2,
            MAX_CBS_2X2,
            &mut self.tmp_codebook_buf,
            &mut self.closest_cb,
            &mut self.randctx,
        )?;
        self.common.cb2x2 = cb2;

        self.tmp_data.codebooks.num_cb2 = MAX_CBS_2X2 as i32;

        for i in 0..self.tmp_data.codebooks.num_cb2 as usize {
            let cell = self.common.cb2x2[i];
            unpack_roq_cell(
                &cell,
                &mut self.tmp_data.codebooks.unpacked_cb2[i * 2 * 2 * 3..],
            );
        }

        let mut mb2 = [0u8; 3 * 4];
        for i in 0..self.tmp_data.codebooks.num_cb4 as usize {
            for j in 0..4 {
                let cell = self.results4[4 * i + j];
                unpack_roq_cell(&cell, &mut mb2);
                let (idx, _) = index_mb(
                    &mb2,
                    &self.tmp_data.codebooks.unpacked_cb2,
                    self.tmp_data.codebooks.num_cb2 as usize,
                    2,
                );
                self.common.cb4x4[i].idx[j] = idx;
            }
            let q = self.common.cb4x4[i];
            unpack_roq_qcell(
                &self.tmp_data.codebooks.unpacked_cb2,
                &q,
                &mut self.tmp_data.codebooks.unpacked_cb4[i * 4 * 4 * 3..],
            );
            let base = self.tmp_data.codebooks.unpacked_cb4[i * 4 * 4 * 3..(i + 1) * 4 * 4 * 3]
                .to_vec();
            enlarge_roq_mb4(
                &base,
                &mut self.tmp_data.codebooks.unpacked_cb4_enlarged[i * 8 * 8 * 3..],
            );
        }
        Ok(())
    }
}

impl RoqVideoEncoder {
    #[allow(clippy::too_many_arguments)]
    fn eval_motion(
        lowestdiff: &mut i32,
        bestpick: &mut MotionVect,
        cand: MotionVect,
        roq: &RoqContext,
        frame: &FrameView,
        x: usize,
        y: usize,
        blocksize: usize,
    ) {
        let diff = roq.eval_motion_dist(frame, x, y, cand, blocksize);
        if diff < *lowestdiff {
            *lowestdiff = diff;
            *bestpick = cand;
        }
    }

    fn motion_search(
        frame: &FrameView,
        roq: &RoqContext,
        last_motion: &[MotionVect],
        this_motion: &mut [MotionVect],
        this_motion8: &[MotionVect],
        blocksize: usize,
    ) {
        const OFFSETS: [MotionVect; 8] = [
            MotionVect { d: [0, -1] },
            MotionVect { d: [0, 1] },
            MotionVect { d: [-1, 0] },
            MotionVect { d: [1, 0] },
            MotionVect { d: [-1, 1] },
            MotionVect { d: [1, -1] },
            MotionVect { d: [-1, -1] },
            MotionVect { d: [1, 1] },
        ];
        let width = roq.width;
        let height = roq.height;
        let max = (width / blocksize) * height / blocksize;

        let mut i = 0usize;
        while i < height {
            let mut j = 0usize;
            while j < width {
                let mut lowestdiff =
                    roq.eval_motion_dist(frame, j, i, MotionVect { d: [0, 0] }, blocksize);
                let mut bestpick = MotionVect { d: [0, 0] };

                if blocksize == 4 {
                    let m = this_motion8[(i / 8) * (width / 8) + j / 8];
                    Self::eval_motion(&mut lowestdiff, &mut bestpick, m, roq, frame, j, i, blocksize);
                }

                let mut offset = (i / blocksize) * width / blocksize + j / blocksize;
                if offset < max {
                    Self::eval_motion(
                        &mut lowestdiff,
                        &mut bestpick,
                        last_motion[offset],
                        roq,
                        frame,
                        j,
                        i,
                        blocksize,
                    );
                }
                offset += 1;
                if offset < max {
                    Self::eval_motion(
                        &mut lowestdiff,
                        &mut bestpick,
                        last_motion[offset],
                        roq,
                        frame,
                        j,
                        i,
                        blocksize,
                    );
                }
                offset = (i / blocksize + 1) * width / blocksize + j / blocksize;
                if offset < max {
                    Self::eval_motion(
                        &mut lowestdiff,
                        &mut bestpick,
                        last_motion[offset],
                        roq,
                        frame,
                        j,
                        i,
                        blocksize,
                    );
                }

                let off0 = (i / blocksize) * width / blocksize + j / blocksize;
                // C: off[0] = ... - 1; off[1] = off[0] - width/bs + 1; off[2] = off[1] + 1
                // (signed ints; off[0] can be -1 at (0,0), where it is unused).
                let off0 = off0 as i64 - 1;
                let off1 = off0 - (width / blocksize) as i64 + 1;
                let off2 = off1 + 1;
                let off = [off0, off1, off2];
                let get_motion = |o: i64| -> MotionVect {
                    if o >= 0 {
                        this_motion.get(o as usize).copied().unwrap_or_default()
                    } else {
                        MotionVect::default()
                    }
                };

                if i != 0 {
                    let mut vect = MotionVect::default();
                    let m0 = get_motion(off[0]);
                    let m1 = get_motion(off[1]);
                    let m2 = get_motion(off[2]);
                    for k in 0..2 {
                        vect.d[k] = mid_pred(m0.d[k], m1.d[k], m2.d[k]);
                    }
                    Self::eval_motion(&mut lowestdiff, &mut bestpick, vect, roq, frame, j, i, blocksize);
                    for &o in &off {
                        let m = get_motion(o);
                        Self::eval_motion(&mut lowestdiff, &mut bestpick, m, roq, frame, j, i, blocksize);
                    }
                } else if j != 0 {
                    let m = get_motion(off[0]);
                    Self::eval_motion(&mut lowestdiff, &mut bestpick, m, roq, frame, j, i, blocksize);
                }

                let mut vect = bestpick;
                let mut oldbest = -1i32;
                while oldbest != lowestdiff {
                    oldbest = lowestdiff;
                    for k in 0..8 {
                        let mut vect2 = vect;
                        vect2.d[0] += OFFSETS[k].d[0];
                        vect2.d[1] += OFFSETS[k].d[1];
                        Self::eval_motion(&mut lowestdiff, &mut bestpick, vect2, roq, frame, j, i, blocksize);
                    }
                    vect = bestpick;
                }
                let offset = (i / blocksize) * width / blocksize + j / blocksize;
                this_motion[offset] = bestpick;
                j += blocksize;            }
            i += blocksize;
        }
    }
}

struct GatherCtx<'a> {
    roq: &'a RoqContext,
    frame: &'a FrameView<'a>,
    lambda: u64,
    frames_since_keyframe: u32,
}

impl RoqVideoEncoder {
    fn gather_data_for_subcel(
        subcel: &mut SubcelEvaluation,
        x: usize,
        y: usize,
        g: &GatherCtx,
        tmp: &RoqTempData,
        this_motion4: &[MotionVect],
        closest_cb: &[i32],
    ) {
        const BITS_USED: [i32; 4] = [2, 10, 10, 34];
        let roq = g.roq;
        let mb4 = get_frame_mb(g.frame, x, y, 4);
        let mut mb2 = [0u8; 2 * 2 * 3];

        if g.frames_since_keyframe >= 1 {
            subcel.motion = this_motion4
                .get(y * roq.width / 16 + x / 4)
                .copied()
                .unwrap_or_default();
            subcel.eval_dist[ROQ_ID_FCC] =
                roq.eval_motion_dist(g.frame, x, y, subcel.motion, 4);
        } else {
            subcel.eval_dist[ROQ_ID_FCC] = i32::MAX;
        }

        if g.frames_since_keyframe >= 2 {
            subcel.eval_dist[ROQ_ID_MOT] = block_sse(
                g.frame,
                &roq.current_frame,
                x,
                y,
                x,
                y,
                4,
            );
        } else {
            subcel.eval_dist[ROQ_ID_MOT] = i32::MAX;
        }

        let cluster_index = y * roq.width / 16 + x / 4;

        let (cb, dist) = index_mb(
            &mb4,
            &tmp.codebooks.unpacked_cb4,
            tmp.codebooks.num_cb4 as usize,
            4,
        );
        subcel.cb_entry = cb;
        subcel.eval_dist[ROQ_ID_SLD] = dist;

        subcel.eval_dist[ROQ_ID_CCC] = 0;
        for i in 0..4 {
            subcel.sub_cels[i] = *closest_cb
                .get(cluster_index * 4 + i)
                .unwrap_or(&0);
            let cell = subcel.sub_cels[i] as usize;
            let cell_mb = get_frame_mb(g.frame, x + 2 * (i & 1), y + (i & 2), 2);
            let mut mb2 = [0u8; 2 * 2 * 3];
            let n = cell_mb.len().min(mb2.len());
            mb2[..n].copy_from_slice(&cell_mb[..n]);
            subcel.eval_dist[ROQ_ID_CCC] = subcel.eval_dist[ROQ_ID_CCC].wrapping_add(
                squared_diff_macroblock(
                    &tmp.codebooks.unpacked_cb2[cell * 2 * 2 * 3..(cell + 1) * 2 * 2 * 3],
                    &mb2,
                    2,
                ),
            );
        }

        let mut best_dist = i32::MAX;
        for i in 0..4 {
            let cost = ROQ_LAMBDA_SCALE * u64::from(subcel.eval_dist[i] as u32)
                + g.lambda * BITS_USED[i] as u64;
            if cost < best_dist as u64 {
                subcel.best_coding = i;
                subcel.best_bit_use = BITS_USED[i];
                best_dist = cost as i32;
            }
        }
    }

    fn gather_data_for_cel(
        cel: &mut CelEvaluation,
        g: &GatherCtx,
        tmp: &mut RoqTempData,
        this_motion4: &[MotionVect],
        this_motion8: &[MotionVect],
        closest_cb: &[i32],
    ) {
        let roq = g.roq;
        let mut bits_used = [2i32, 10, 10, 0];
        let index = cel.source_y * roq.width / 64 + cel.source_x / 8;
        let mb8 = get_frame_mb(g.frame, cel.source_x, cel.source_y, 8);

        if g.frames_since_keyframe >= 1 {
            cel.motion = this_motion8.get(index).copied().unwrap_or_default();
            cel.eval_dist[ROQ_ID_FCC] =
                roq.eval_motion_dist(g.frame, cel.source_x, cel.source_y, cel.motion, 8);
        } else {
            cel.eval_dist[ROQ_ID_FCC] = i32::MAX;
        }

        if g.frames_since_keyframe >= 2 {
            cel.eval_dist[ROQ_ID_MOT] = block_sse(
                g.frame,
                &roq.current_frame,
                cel.source_x,
                cel.source_y,
                cel.source_x,
                cel.source_y,
                8,
            );
        } else {
            cel.eval_dist[ROQ_ID_MOT] = i32::MAX;
        }

        let (cb, dist) = index_mb(
            &mb8,
            &tmp.codebooks.unpacked_cb4_enlarged,
            tmp.codebooks.num_cb4 as usize,
            8,
        );
        cel.cb_entry = cb;
        cel.eval_dist[ROQ_ID_SLD] = dist;

        let coords = [
            (cel.source_x, cel.source_y),
            (cel.source_x + 4, cel.source_y),
            (cel.source_x, cel.source_y + 4),
            (cel.source_x + 4, cel.source_y + 4),
        ];
        for i in 0..4 {
            Self::gather_data_for_subcel(
                &mut cel.sub_cels[i],
                coords[i].0,
                coords[i].1,
                g,
                tmp,
                this_motion4,
                closest_cb,
            );
        }

        cel.eval_dist[ROQ_ID_CCC] = 0;
        let mut divide_bit_use = 0;
        for i in 0..4 {
            cel.eval_dist[ROQ_ID_CCC] = cel.eval_dist[ROQ_ID_CCC]
                .wrapping_add(cel.sub_cels[i].eval_dist[cel.sub_cels[i].best_coding]);
            divide_bit_use += cel.sub_cels[i].best_bit_use;
        }

        let mut best_dist = i32::MAX;
        bits_used[3] = 2 + divide_bit_use;
        for i in 0..4 {
            let cost = ROQ_LAMBDA_SCALE * u64::from(cel.eval_dist[i] as u32)
                + g.lambda * bits_used[i] as u64;
            if cost < best_dist as u64 {
                cel.best_coding = i;
                best_dist = cost as i32;
            }
        }

        tmp.used_option[cel.best_coding] += 1;
        tmp.main_chunk_size = tmp.main_chunk_size.wrapping_add(bits_used[cel.best_coding]);

        if cel.best_coding == ROQ_ID_SLD {
            tmp.codebooks.used_cb4[cel.cb_entry as usize] += 1;
        }
        if cel.best_coding == ROQ_ID_CCC {
            for i in 0..4 {
                if cel.sub_cels[i].best_coding == ROQ_ID_SLD {
                    tmp.codebooks.used_cb4[cel.sub_cels[i].cb_entry as usize] += 1;
                } else if cel.sub_cels[i].best_coding == ROQ_ID_CCC {
                    for j in 0..4 {
                        let idx = cel.sub_cels[i].sub_cels[j] as usize;
                        tmp.codebooks.used_cb2[idx] += 1;
                    }
                }
            }
        }
    }
}

fn remap_codebooks(roq: &RoqContext, tmp: &mut RoqTempData, quake3: bool) {
    let mut idx = 0usize;
    let n = if quake3 { MAX_CBS_4X4 - 1 } else { MAX_CBS_4X4 };
    for i in 0..n {
        if tmp.codebooks.used_cb4[i] != 0 {
            tmp.i2f4[i] = idx as i32;
            tmp.f2i4[idx] = i as i32;
            for j in 0..4 {
                let k = roq.cb4x4[i].idx[j] as usize;
                tmp.codebooks.used_cb2[k] += 1;
            }
            idx += 1;
        }
    }
    tmp.num_cb4 = idx as i32;

    idx = 0;
    for i in 0..MAX_CBS_2X2 {
        if tmp.codebooks.used_cb2[i] != 0 {
            tmp.i2f2[i] = idx as i32;
            tmp.f2i2[idx] = i as i32;
            idx += 1;
        }
    }
    tmp.num_cb2 = idx as i32;
}

fn write_codebooks(roq: &RoqContext, tmp: &RoqTempData, out: &mut Vec<u8>) {
    if tmp.num_cb2 != 0 {
        out.extend_from_slice(&ROQ_QUAD_CODEBOOK.to_le_bytes());
        out.extend_from_slice(&((tmp.num_cb2 * 6 + tmp.num_cb4 * 4) as u32).to_le_bytes());
        out.push(tmp.num_cb4 as u8);
        out.push(tmp.num_cb2 as u8);

        for i in 0..tmp.num_cb2 as usize {
            let cell = roq.cb2x2[tmp.f2i2[i] as usize];
            out.extend_from_slice(&cell.y);
            out.push(cell.u);
            out.push(cell.v);
        }
        for i in 0..tmp.num_cb4 as usize {
            for j in 0..4 {
                let k = roq.cb4x4[tmp.f2i4[i] as usize].idx[j] as usize;
                out.push(tmp.i2f2[k] as u8);
            }
        }
    }
}

fn motion_arg(mot: MotionVect) -> u8 {
    let ax = 8u8.wrapping_sub(mot.d[0] as u8);
    let ay = 8u8.wrapping_sub(mot.d[1] as u8);
    ((ax & 15) << 4) | (ay & 15)
}

struct CodingSpool {
    type_spool: u32,
    type_spool_length: i32,
    argument_spool: Vec<u8>,
}

fn write_typecode(spool: &mut CodingSpool, out: &mut Vec<u8>, ty: u8) {
    spool.type_spool |= u32::from(ty & 3) << (14 - spool.type_spool_length);
    spool.type_spool_length += 2;
    if spool.type_spool_length == 16 {
        out.extend_from_slice(&(spool.type_spool as u16).to_le_bytes());
        out.extend_from_slice(&spool.argument_spool);
        spool.type_spool_length = 0;
        spool.type_spool = 0;
        spool.argument_spool.clear();
    }
}

fn reconstruct_and_encode_image(
    roq: &mut RoqContext,
    evals: &[CelEvaluation],
    tmp: &mut RoqTempData,
    out: &mut Vec<u8>,
) {
    let mut spool = CodingSpool {
        type_spool: 0,
        type_spool_length: 0,
        argument_spool: Vec::new(),
    };

    if tmp.used_option[ROQ_ID_CCC] % 2 != 0 {
        tmp.main_chunk_size += 8;
    }

    out.extend_from_slice(&ROQ_QUAD_VQ.to_le_bytes());
    out.extend_from_slice(&((tmp.main_chunk_size / 8) as u32).to_le_bytes());
    out.push(0);
    out.push(0);

    for eval in evals.iter() {
        let x = eval.source_x;
        let y = eval.source_y;
        match eval.best_coding {
            ROQ_ID_MOT => {
                write_typecode(&mut spool, out, ROQ_ID_MOT as u8);
            }
            ROQ_ID_FCC => {
                spool.argument_spool.push(motion_arg(eval.motion));
                write_typecode(&mut spool, out, ROQ_ID_FCC as u8);
                apply_motion_generic(roq, x, y, eval.motion.d[0], eval.motion.d[1], 8);
            }
            ROQ_ID_SLD => {
                spool
                    .argument_spool
                    .push(tmp.i2f4[eval.cb_entry as usize] as u8);
                write_typecode(&mut spool, out, ROQ_ID_SLD as u8);
                let q = roq.cb4x4[eval.cb_entry as usize];
                let c0 = roq.cb2x2[q.idx[0] as usize];
                let c1 = roq.cb2x2[q.idx[1] as usize];
                let c2 = roq.cb2x2[q.idx[2] as usize];
                let c3 = roq.cb2x2[q.idx[3] as usize];
                apply_vector_4x4(roq, x, y, &c0);
                apply_vector_4x4(roq, x + 4, y, &c1);
                apply_vector_4x4(roq, x, y + 4, &c2);
                apply_vector_4x4(roq, x + 4, y + 4, &c3);
            }
            ROQ_ID_CCC => {
                write_typecode(&mut spool, out, ROQ_ID_CCC as u8);
                for j in 0..4 {
                    let sub_x = x + 4 * (j & 1);
                    let sub_y = y + 2 * (j & 2);
                    let sub = eval.sub_cels[j];
                    match sub.best_coding {
                        ROQ_ID_MOT => {}
                        ROQ_ID_FCC => {
                            spool.argument_spool.push(motion_arg(sub.motion));
                            apply_motion_generic(
                                roq,
                                sub_x,
                                sub_y,
                                sub.motion.d[0],
                                sub.motion.d[1],
                                4,
                            );
                        }
                        ROQ_ID_SLD => {
                            spool
                                .argument_spool
                                .push(tmp.i2f4[sub.cb_entry as usize] as u8);
                            let q = roq.cb4x4[sub.cb_entry as usize];
                            let c0 = roq.cb2x2[q.idx[0] as usize];
                            let c1 = roq.cb2x2[q.idx[1] as usize];
                            let c2 = roq.cb2x2[q.idx[2] as usize];
                            let c3 = roq.cb2x2[q.idx[3] as usize];
                            apply_vector_2x2(roq, sub_x, sub_y, &c0);
                            apply_vector_2x2(roq, sub_x + 2, sub_y, &c1);
                            apply_vector_2x2(roq, sub_x, sub_y + 2, &c2);
                            apply_vector_2x2(roq, sub_x + 2, sub_y + 2, &c3);
                        }
                        ROQ_ID_CCC => {
                            for k in 0..4 {
                                let cb_idx = sub.sub_cels[k] as usize;
                                spool.argument_spool.push(tmp.i2f2[cb_idx] as u8);
                                let cell = roq.cb2x2[cb_idx];
                                apply_vector_2x2(
                                    roq,
                                    sub_x + 2 * (k & 1),
                                    sub_y + (k & 2),
                                    &cell,
                                );
                            }
                        }
                        _ => {}
                    }
                    write_typecode(&mut spool, out, sub.best_coding as u8);
                }
            }
            _ => {}
        }
    }

    while spool.type_spool_length != 0 {
        write_typecode(&mut spool, out, 0);
    }
}

impl RoqVideoEncoder {
    fn roq_encode_video(&mut self, frame: &AVFrame) -> Result<(), i32> {
        let view = FrameView::new(frame);
        self.tmp_data = RoqTempData::default();

        self.generate_new_codebooks(&view)?;

        if self.frames_since_keyframe >= 1 {
            let m8 = self.this_motion8.clone();
            RoqVideoEncoder::motion_search(
                &view,
                &self.common,
                &self.last_motion8,
                &mut self.this_motion8,
                &m8,
                8,
            );
            let m8 = self.this_motion8.clone();
            RoqVideoEncoder::motion_search(
                &view,
                &self.common,
                &self.last_motion4,
                &mut self.this_motion4,
                &m8,
                4,
            );
        }

        loop {
            let g = GatherCtx {
                roq: &self.common,
                frame: &view,
                lambda: self.lambda,
                frames_since_keyframe: self.frames_since_keyframe,
            };
            for i in 0..self.cel_evals.len() {
                let mut cel = self.cel_evals[i];
                Self::gather_data_for_cel(
                    &mut cel,
                    &g,
                    &mut self.tmp_data,
                    &self.this_motion4,
                    &self.this_motion8,
                    &self.closest_cb,
                );
                self.cel_evals[i] = cel;
            }

            if self.tmp_data.main_chunk_size / 8 > 65535 && self.quake3_compat {
                if self.lambda > 100000 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // C: enc->lambda *= 1.5 (uint64 field: double product truncated).
                self.lambda = (self.lambda as f64 * 1.5) as u64;
                // C stores lambda back into a uint64 field; the rest is reset.
                self.tmp_data.main_chunk_size = 0;
                self.tmp_data.used_option = [0; 4];
                self.tmp_data.codebooks.used_cb4 = [0; MAX_CBS_4X4];
                self.tmp_data.codebooks.used_cb2 = [0; MAX_CBS_2X2];
                continue;
            }
            break;
        }

        let mut tmp = std::mem::take(&mut self.tmp_data);
        remap_codebooks(&self.common, &mut tmp, self.quake3_compat);
        let mut out = Vec::new();
        if self.first_frame {
            // `roq_write_video_info_chunk`: the info chunk is prepended to
            // the first packet, before the codebook/VQ chunks.
            out.extend_from_slice(&ROQ_INFO.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.push(0);
            out.push(0);
            out.extend_from_slice(&(self.common.width as u16).to_le_bytes());
            out.extend_from_slice(&(self.common.height as u16).to_le_bytes());
            out.extend_from_slice(&[0x08, 0x00, 0x04, 0x00]);
            self.first_frame = false;
        }
        write_codebooks(&self.common, &tmp, &mut out);
        reconstruct_and_encode_image(&mut self.common, &self.cel_evals, &mut tmp, &mut out);

        std::mem::swap(&mut self.common.current_frame, &mut self.common.last_frame);
        std::mem::swap(&mut self.last_motion4, &mut self.this_motion4);
        std::mem::swap(&mut self.last_motion8, &mut self.this_motion8);
        self.frames_since_keyframe += 1;

        self.queue.push_back(AVPacket::new(&out));
        Ok(())
    }
}

impl Encoder for RoqVideoEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_YUVJ444P {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width & 0xf != 0 || par.height & 0xf != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.width <= 0 || par.height <= 0 || par.width > 65535 || par.height > 65535 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = par.width as usize;
        let h = par.height as usize;
        self.common.width = w;
        self.common.height = h;
        self.common.last_frame = FrameBuf::new(w, h);
        self.common.current_frame = FrameBuf::new(w, h);
        self.this_motion4 = vec![MotionVect::default(); w * h / 16];
        self.last_motion4 = vec![MotionVect::default(); w * h / 16];
        self.this_motion8 = vec![MotionVect::default(); w * h / 64];
        self.last_motion8 = vec![MotionVect::default(); w * h / 64];
        self.closest_cb = vec![0i32; w * h * 3 / 2];
        self.points = vec![0i32; w * h * 3 / 2];
        create_cel_evals(&mut self.cel_evals, w, h);
        self.randctx = AvLfg::init(1);
        self.frames_since_keyframe = 0;
        self.first_frame = true;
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
                    2 * ROQ_LAMBDA_SCALE
                };
                if self.frames_since_keyframe == self.gop_size as u32 {
                    self.frames_since_keyframe = 0;
                }
                self.roq_encode_video(f)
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
        AV_CODEC_ID_ROQ
    }

    fn name(&self) -> &'static str {
        "roqvideo"
    }
}
