//! SVQ1 encoder - literal port of `libavcodec/svq1enc.c` (FFmpeg
//! release/9.1), using the shared SVQ1 tables already ported in
//! [`crate::svq1_tables`].
//!
//! Supported: intra (`I`) frames for `AV_PIX_FMT_YUV410P`, which is the
//! complete path used when `gop_size <= 1` (the FFmpeg encoder's own
//! intra-only mode). Inter frames need the MPEG-video motion-estimation
//! machinery (`ff_estimate_p_frame_motion`, `hpeldsp`, `me_cmp`) and are
//! declined with `AVERROR_PATCHWELCOME`.
//!
//! The encoder produces the exact same packet bytes as FFmpeg 9.1
//! (`-c:v svq1 -g 1 -qscale:v N`). `quality` mirrors `pict->quality`
//! (`FF_QP2LAMBDA * qscale`) and therefore has to be supplied per frame, as
//! in C. The `SVQ1` decoder ident extradata installed by `svq1_encode_init`
//! is exposed through [`Svq1Encoder::extradata`].

use crate::svq1_tables::{
    FF_SVQ1_INTRA_MEAN_VLC, FF_SVQ1_INTRA_MULTISTAGE_VLC, SVQ1_FRAME_SIZE_TABLE,
    SVQ1_INTRA_CODEBOOK_4X2, SVQ1_INTRA_CODEBOOK_4X4, SVQ1_INTRA_CODEBOOK_8X4,
    SVQ1_INTRA_CODEBOOK_8X8,
};
use rustmpeg_bitstream::writer::{ff_copy_bits, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV410P;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `FF_LAMBDA_SHIFT`.
const FF_LAMBDA_SHIFT: i32 = 7;
/// `QUALITY_THRESHOLD` (svq1enc.c).
const QUALITY_THRESHOLD: i32 = 100;
/// `THRESHOLD_MULTIPLIER` = 0.6 — applied as `threshold * 3 / 5`
/// (the C code uses `THRESHOLD_MULTIPLIER` as a double in
/// `threshold[level] = threshold[level + 1] * THRESHOLD_MULTIPLIER;`).
const THRESHOLD_MULTIPLIER: f64 = 0.6;
/// `MAX_MB_BYTES` (mpegutils.h).
const MAX_MB_BYTES: i32 = 30 * 16 * 16 * 3 / 8 + 120;
/// `FF_INPUT_BUFFER_MIN_SIZE` (encode.h).
const FF_INPUT_BUFFER_MIN_SIZE: i32 = 16384;

/// `svq1_intra_codebook_sum[4][16*6]` from `libavcodec/svq1enc_cb.h`.
const SVQ1_INTRA_CODEBOOK_SUM: [[i8; 96]; 4] = [
    [
        0, 0, 0, -1, -1, -1, -1, -2, 0, -1, -1, 0, -1, 0, 1, 0,
        1, 0, -1, 1, 0, 0, -1, 1, -1, 0, 0, 0, -1, 1, 0, 0,
        -1, 0, 0, 1, -1, 1, 0, -1, -1, 0, 1, 1, 0, 0, -1, 1,
        0, 1, 0, 0, 1, -1, 0, 0, 0, -1, 1, 0, 1, 0, -2, 1,
        0, -1, 1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 0, 0,
        0, 1, 1, 0, 0, -1, 0, 1, 0, 0, 0, 0, -1, 1, 1, -1,
    ],
    [
        -1, -2, 0, -1, 1, 0, -1, 0, -1, -4, -1, -2, -1, -2, 1, -2,
        0, 0, 4, -2, -1, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 0,
        1, 1, 0, -1, -1, -1, 1, 0, -1, -3, -3, 1, -1, 1, -2, -1,
        1, -1, 0, 1, 2, 1, -1, -1, 1, 1, 1, 2, 1, 0, 1, -2,
        -2, 0, -1, -2, -2, 0, -1, -1, -1, 0, 1, 0, -1, -1, 0, -1,
        0, 2, 1, 2, 2, 1, -1, 1, 0, 2, 0, -1, 1, 0, 0, 0,
    ],
    [
        -2, 0, -1, -1, 1, 1, -2, 0, -2, 0, 1, -2, -2, 1, -1, -1,
        3, -2, 0, -3, -4, -3, 2, 1, 0, 3, -2, 2, 3, 2, 2, -1,
        -3, 1, 0, 1, 0, 0, 0, 1, -2, 1, -2, -2, -1, -2, -2, 2,
        0, -4, 0, 2, -1, 0, 2, 2, 2, 1, 0, -1, -1, 1, -3, 2,
        2, 1, 0, 3, 1, -1, 1, 3, 1, 0, 1, 1, 2, -1, 1, -1,
        -2, -1, 0, -1, 1, -1, 1, -2, -2, -1, -1, -3, 1, -4, -3, 1,
    ],
    [
        -2, 0, -2, 3, -1, -1, 0, 2, 2, -1, -3, 2, 1, 0, -2, -1,
        -3, -2, -2, 1, 2, -3, 0, 1, -5, -2, -3, 0, -2, -1, 2, 0,
        -1, -1, 0, -2, 1, 3, -7, -2, -2, -1, 2, -1, 0, 3, 1, 3,
        1, 0, 0, 1, 2, 3, 1, 2, 0, -2, -2, 1, 1, 2, 2, 3,
        4, 1, -1, 2, -2, 4, 0, 0, 0, 4, 2, 0, -2, -2, 2, -4,
        -1, 5, -2, -2, -3, 2, -3, -1, 3, -3, 0, 4, 3, 0, 1, -2,
    ],
];

/// `ff_match_2uint16` (libavcodec/utils.c).
fn match_2uint16(tab: &[[u16; 2]], a: i32, b: i32) -> usize {
    let mut i = 0usize;
    while i < tab.len() && !(i32::from(tab[i][0]) == a && i32::from(tab[i][1]) == b) {
        i += 1;
    }
    i
}

/// `ff_svq1_intra_codebooks[level]` (NULL for levels 4/5).
fn intra_codebook(level: usize) -> &'static [u8] {
    match level {
        0 => &SVQ1_INTRA_CODEBOOK_4X2,
        1 => &SVQ1_INTRA_CODEBOOK_4X4,
        2 => &SVQ1_INTRA_CODEBOOK_8X4,
        3 => &SVQ1_INTRA_CODEBOOK_8X8,
        _ => &[],
    }
}

/// `svq1encdsp.ssd_int8_vs_int16`.
fn ssd_int8_vs_int16(pix1: &[i8], pix2: &[i16], size: usize) -> i32 {
    let mut score = 0i32;
    for i in 0..size {
        let d = i32::from(pix1[i]) - i32::from(pix2[i]);
        score = score.wrapping_add(d.wrapping_mul(d));
    }
    score
}

/// `svq1_write_header` (svq1enc.c).
fn svq1_write_header(pb: &mut PutBitContext, frame_width: i32, frame_height: i32, frame_type: i32) {
    put_bits(pb, 22, 0x20);
    put_bits(pb, 8, 0x00);
    put_bits(pb, 2, (frame_type - 1) as u64);
    if frame_type == 1 {
        // AV_PICTURE_TYPE_I == 1
        put_bits(pb, 5, 2);
        let i = match_2uint16(&SVQ1_FRAME_SIZE_TABLE, frame_width, frame_height);
        put_bits(pb, 3, i as u64);
        if i == 7 {
            put_bits(pb, 12, frame_width as u64);
            put_bits(pb, 12, frame_height as u64);
        }
    }
    put_bits(pb, 2, 0);
}

#[inline]
fn put_bits(pb: &mut PutBitContext, n: i32, value: u64) {
    pb.put_bits(n, value);
}

/// `encode_block` (svq1enc.c) for intra blocks.
///
/// `levels` stands for `SVQ1EncContext.encoded_block_levels`,
/// `reorder_pb` for `SVQ1EncContext.reorder_pb`.
#[allow(clippy::too_many_arguments)]
fn encode_block(
    levels: &mut [[[i16; 256]; 7]; 6],
    reorder_pb: &mut [PutBitContext; 6],
    src: &[u8],
    decoded: &mut [u8],
    stride: usize,
    level: usize,
    threshold: i32,
    lambda: i32,
) -> i32 {
    let mut best_vector = [0i32; 6];
    let mut block_sum = [0i32; 7];
    let w = 2usize << ((level + 2) >> 1);
    let h = 2usize << ((level + 1) >> 1);
    let size = w * h;
    let codebook_sum: Option<&[i8; 96]> = if level < 4 {
        Some(&SVQ1_INTRA_CODEBOOK_SUM[level])
    } else {
        None
    };
    let codebook = intra_codebook(level);
    let mean_vlc = &FF_SVQ1_INTRA_MEAN_VLC;
    let multistage_vlc = &FF_SVQ1_INTRA_MULTISTAGE_VLC[level];

    let mut best_score = 0i32;
    {
        let block0 = &mut levels[level][0];
        for y in 0..h {
            for x in 0..w {
                let v = i32::from(src[x + y * stride]);
                block0[x + w * y] = v as i16;
                best_score += v * v;
                block_sum[0] += v;
            }
        }
    }

    let mut best_count = 0i32;
    best_score -= (((block_sum[0] as u32).wrapping_mul(block_sum[0] as u32)) >> (level + 3)) as i32;
    let mut best_mean = (block_sum[0] + (size as i32 >> 1)) >> (level + 3);

    if level < 4 {
        for count in 1..7usize {
            let mut best_vector_score = i32::MAX;
            let mut best_vector_sum = -999i32;
            let mut best_vector_mean = -999i32;
            let stage = count - 1;
            for i in 0..16usize {
                let sum = i32::from(codebook_sum.unwrap()[stage * 16 + i]);
                let vec_start = stage * size * 16 + i * size;
                // The C code uses `int8_t *vector`; our tables are stored as
                // the two's-complement `u8` bit pattern.
                let vector: Vec<i8> = if vec_start < codebook.len() {
                    codebook[vec_start..vec_start + size]
                        .iter()
                        .map(|&b| b as i8)
                        .collect()
                } else {
                    vec![0i8; size]
                };
                let sqr = ssd_int8_vs_int16(&vector, &levels[level][stage], size);
                let diff = block_sum[stage] - sum;
                let score = sqr.wrapping_sub(
                    ((i64::from(diff) * i64::from(diff)) >> (level + 3)) as i32,
                );
                if score < best_vector_score {
                    let mean = (diff + (size as i32 >> 1)) >> (level + 3);
                    let mean = mean.clamp(0, 255);
                    best_vector_score = score;
                    best_vector[stage] = i as i32;
                    best_vector_sum = sum;
                    best_vector_mean = mean;
                }
            }
            debug_assert_ne!(best_vector_mean, -999);
            let vec_start = stage * size * 16 + best_vector[stage] as usize * size;
            {
                let cur: [i16; 256] = levels[level][stage];
                let block_next = &mut levels[level][stage + 1];
                for j in 0..size {
                    let v = if vec_start + j < codebook.len() {
                        i32::from(codebook[vec_start + j] as i8)
                    } else {
                        0
                    };
                    block_next[j] = (i32::from(cur[j]) - v) as i16;
                }
            }
            block_sum[stage + 1] = block_sum[stage] - best_vector_sum;
            best_vector_score = best_vector_score.wrapping_add(
                lambda.wrapping_mul(
                    1 + 4 * (count as i32)
                        + i32::from(multistage_vlc[1 + count][1])
                        + i32::from(mean_vlc[best_vector_mean as usize][1]),
                ),
            );
            if best_vector_score < best_score {
                best_score = best_vector_score;
                best_count = count as i32;
                best_mean = best_vector_mean;
            }
        }
    }

    if best_mean == -128 {
        best_mean = -127;
    } else if best_mean == 128 {
        best_mean = 127;
    }

    let mut split = 0i32;
    if best_score > threshold && level > 0 {
        let mut score = 0i32;
        let offset = if level & 1 != 0 {
            stride * h / 2
        } else {
            w / 2
        };
        let backup: [PutBitContext; 6] =
            std::array::from_fn(|i| reorder_pb[i].clone());
        score = score.wrapping_add(encode_block(
            levels,
            reorder_pb,
            src,
            decoded,
            stride,
            level - 1,
            threshold >> 1,
            lambda,
        ));
        {
            let (_, src_off) = src.split_at(offset.min(src.len()));
            let (_, dec_off) = decoded.split_at_mut(offset.min(decoded.len()));
            score = score.wrapping_add(encode_block(
                levels,
                reorder_pb,
                src_off,
                dec_off,
                stride,
                level - 1,
                threshold >> 1,
                lambda,
            ));
        }
        score = score.wrapping_add(lambda);
        if score < best_score {
            best_score = score;
            split = 1;
        } else {
            for i in 0..level {
                reorder_pb[i] = backup[i].clone();
            }
        }
    }
    if level > 0 {
        put_bits(&mut reorder_pb[level], 1, split as u64);
    }

    if split == 0 {
        debug_assert!(best_mean >= -256 && best_mean < 256);
        debug_assert!(best_count >= 0 && best_count < 7);
        debug_assert!(level < 4 || best_count == 0);
        // Output the encoding.
        let code = multistage_vlc[1 + best_count as usize][0];
        let len = multistage_vlc[1 + best_count as usize][1];
        put_bits(
            &mut reorder_pb[level],
            i32::from(len),
            u64::from(code),
        );
        let code = mean_vlc[best_mean as usize][0];
        let len = mean_vlc[best_mean as usize][1];
        put_bits(&mut reorder_pb[level], i32::from(len), u64::from(code));
        for i in 0..best_count as usize {
            put_bits(
                &mut reorder_pb[level],
                4,
                best_vector[i] as u64,
            );
        }
        for y in 0..h {
            for x in 0..w {
                let idx = x + w * y;
                decoded[x + y * stride] = (i32::from(src[x + y * stride])
                    - i32::from(levels[level][best_count as usize][idx])
                    + best_mean) as u8;
            }
        }
    }
    best_score
}

/// `svq1_encode_plane` (intra-only subset).
#[allow(clippy::too_many_arguments)]
fn svq1_encode_plane(
    levels: &mut [[[i16; 256]; 7]; 6],
    pb: &mut PutBitContext,
    max_size: i32,
    src_plane: &[u8],
    src_stride: usize,
    frame_width: usize,
    frame_height: usize,
    lambda: i32,
) -> Result<(), i32> {
    let mut threshold = [0i32; 6];
    threshold[5] = QUALITY_THRESHOLD;
    for level in (0..5).rev() {
        threshold[level] = (f64::from(threshold[level + 1]) * THRESHOLD_MULTIPLIER) as i32;
    }

    if frame_width == 0 || frame_height == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    // Frame bounds check: C relies on AVFrame padding; a truncated plane is
    // an error here rather than an out-of-bounds read.
    if src_stride < frame_width {
        return Err(AVERROR_INVALIDDATA);
    }
    let last_row = (frame_height - 1) * src_stride;
    if last_row + frame_width > src_plane.len() {
        return Err(AVERROR_INVALIDDATA);
    }

    let block_width = (frame_width + 15) / 16;
    let block_height = (frame_height + 15) / 16;
    let stride = block_width * 16;

    let mut reorder_pb: [PutBitContext; 6] = std::array::from_fn(|_| PutBitContext::new());
    let mut src_buf = vec![0u8; 16 * stride];
    let mut decoded_buf = vec![0u8; 16 * stride];

    for y_blk in 0..block_height {
        let mut i = 0usize;
        while i < 16 && i + 16 * y_blk < frame_height {
            let src_row = &src_plane[(i + 16 * y_blk) * src_stride..];
            let dst_row = &mut src_buf[i * stride..i * stride + stride];
            dst_row[..frame_width].copy_from_slice(&src_row[..frame_width]);
            let last = dst_row[frame_width - 1];
            for x in frame_width..stride {
                dst_row[x] = last;
            }
            i += 1;
        }
        while i < 16 {
            let prev = src_buf[(i - 1) * stride..i * stride].to_vec();
            src_buf[i * stride..i * stride + stride].copy_from_slice(&prev);
            i += 1;
        }

        for x_blk in 0..block_width {
            if max_size - pb.put_bytes_count(false) < 3000 {
                return Err(-1);
            }
            for i in 0..6 {
                reorder_pb[i] = PutBitContext::new();
            }
            let src_off = 16 * x_blk;
            // Encode an intra 16x16 block. `_ref` is unused for intra.
            let score = encode_block(
                levels,
                &mut reorder_pb,
                &src_buf[src_off..],
                &mut decoded_buf,
                stride,
                5,
                64,
                lambda,
            );
            let _ = score;
            for i in (0..6).rev() {
                let count = reorder_pb[i].put_bits_count();
                reorder_pb[i].flush_put_bits();
                let bytes = reorder_pb[i].output().to_vec();
                ff_copy_bits(pb, &bytes, count);
            }
        }
    }
    Ok(())
}

/// SVQ1 encoder (`ff_svq1_encoder`, intra-frame mode).
#[derive(Debug)]
pub struct Svq1Encoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    frame_width: i32,
    frame_height: i32,
    y_block_width: i32,
    y_block_height: i32,
    frame_num: i64,
    /// `avctx->gop_size`; when `<= 1` every frame is an I-frame (the only
    /// mode supported by this port).
    pub gop_size: i32,
    /// The ident extradata produced by `svq1_encode_init` (`write_ident`).
    extradata: Vec<u8>,
    encoded_block_levels: [[[i16; 256]; 7]; 6],
}

impl Default for Svq1Encoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            frame_width: 0,
            frame_height: 0,
            y_block_width: 0,
            y_block_height: 0,
            frame_num: 0,
            gop_size: 1,
            extradata: Vec::new(),
            encoded_block_levels: [[[0i16; 256]; 7]; 6],
        }
    }
}

impl Svq1Encoder {
    /// SVQ1 encoder with default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// SVQ1 encoder with an explicit `gop_size` (must be `<= 1` for the
    /// I-frame-only mode implemented here).
    #[must_use]
    pub fn with_gop_size(gop_size: i32) -> Self {
        Self {
            gop_size,
            ..Self::default()
        }
    }

    /// Extradata installed by `svq1_encode_init`:
    /// `WB32(size + 8) WL32('SVQ1') ident` where `ident` is
    /// `LIBAVCODEC_IDENT` (or `"Lavc"` with `AV_CODEC_FLAG_BITEXACT`).
    /// The identity string used here is the system ffmpeg 9.1 package's
    /// `LIBAVCODEC_IDENT` (`"Lavc63.24.100"`; the release/9.1 branch later
    /// bumped the micro version to 101). The extradata is not part of the
    /// encoded packet.
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    fn write_ident(&mut self, bitexact: bool) {
        let ident: &str = if bitexact { "Lavc" } else { "Lavc63.24.100" };
        let size = ident.len();
        let mut extra = vec![0u8; size + 8];
        extra[0..4].copy_from_slice(&((size + 8) as u32).to_be_bytes());
        extra[4..8].copy_from_slice(b"SVQ1");
        extra[8..].copy_from_slice(ident.as_bytes());
        self.extradata = extra;
    }
}

impl Encoder for Svq1Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_YUV410P {
            return Err(-22);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(-22);
        }
        if self.gop_size > 1 {
            // Inter frames are not ported.
            return Err(AVERROR_PATCHWELCOME);
        }
        self.frame_width = par.width;
        self.frame_height = par.height;
        self.y_block_width = (self.frame_width + 15) / 16;
        self.y_block_height = (self.frame_height + 15) / 16;
        self.frame_num = 0;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        self.write_ident(false);
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pict) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.frame_width >= 4096 || self.frame_height >= 4096 {
                    return Err(-22);
                }
                // gop_size <= 1 -> always I.
                if self.gop_size > 1 && self.frame_num % i64::from(self.gop_size) != 0 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                if pict.format != AV_PIX_FMT_YUV410P {
                    return Err(AVERROR_INVALIDDATA);
                }
                let max_size = self.y_block_width * self.y_block_height * MAX_MB_BYTES * 3
                    + FF_INPUT_BUFFER_MIN_SIZE;
                let mut pb = PutBitContext::new();
                svq1_write_header(&mut pb, self.frame_width, self.frame_height, 1);
                let quality = pict.quality;
                let lambda = quality.wrapping_mul(quality) >> (2 * FF_LAMBDA_SHIFT);

                let planes: [(usize, usize); 3] = [
                    (self.frame_width as usize, self.frame_height as usize),
                    (
                        self.frame_width as usize / 4,
                        self.frame_height as usize / 4,
                    ),
                    (
                        self.frame_width as usize / 4,
                        self.frame_height as usize / 4,
                    ),
                ];
                for (plane_idx, (w, h)) in planes.into_iter().enumerate() {
                    let linesize = pict.linesize[plane_idx];
                    if linesize <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let plane = pict.plane(plane_idx);
                    svq1_encode_plane(
                        &mut self.encoded_block_levels,
                        &mut pb,
                        max_size,
                        plane,
                        linesize as usize,
                        w,
                        h,
                        lambda,
                    )?;
                }
                while pb.put_bits_count() & 31 != 0 {
                    pb.put_bits(1, 0);
                }
                pb.flush_put_bits();
                let out = pb.output().to_vec();
                let mut pkt = AVPacket::new(&out);
                pkt.pts = pict.pts;
                pkt.dts = pict.pts;
                pkt.duration = pict.duration;
                pkt.time_base = pict.time_base;
                pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                self.frame_num = self.frame_num.wrapping_add(1);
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
        AV_CODEC_ID_SVQ1
    }

    fn name(&self) -> &'static str {
        "svq1"
    }
}
