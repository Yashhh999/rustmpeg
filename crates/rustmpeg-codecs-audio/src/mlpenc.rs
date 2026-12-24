//! MLP / TrueHD encoder - literal port of `libavcodec/mlpenc.c` (FFmpeg
//! release/9.1), plus the shared tables/helpers from `libavcodec/mlp.c`
//! (`ff_mlp_huffman_tables`, `ff_mlp_ch_info`, checksums) and
//! `libavcodec/mlp_parse.h` (`layout_truehd`).
//!
//! Supported (matching the upstream `mlp` / `truehd` encoders): 44.1/48 kHz
//! x {1,2,4} (`frame_size = 40 << factor`), 1..8 channels, S16P and S32P
//! input, and the upstream AVOptions with their defaults
//! (`max_interval=16`, `lpc_coeff_precision=15`, `lpc_type=levinson`,
//! `lpc_passes=2`, `codebook_search=3`, `prediction_order=estimation`,
//! `rematrix_precision=1`).
//!
//! The bitstream writer (`BitWriter`) mirrors FFmpeg's 64-bit big-endian
//! `PutBitContext` including the way a restart header checksum is computed
//! from a flushed copy of the bit writer.
//!
//! Deliberate limits: the `AudioFrameQueue` only tracks sample counts (the
//! upstream packet timestamps/side data are not exported on `AVPacket`);
//! frame input must not exceed `frame_size` samples (shorter frames are
//! zero padded and must be the last frame, like `encode.c`).

#![allow(clippy::too_many_arguments)]

use crate::aacenc::AudioFrameQueue;
use crate::lpc::{ff_lpc_calc_coefs, ff_lpc_init, FfLpcType};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MLP, AV_CODEC_ID_TRUEHD};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::crc::{av_crc, av_crc_get_table, av_crc_init, AvCrcId};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

const AVERROR_EINVAL: i32 = -22;

const MAX_CHANNELS: usize = 8;
const MAX_MATRICES: usize = 8;
const MAX_SUBSTREAMS: usize = 4;
const MAX_BLOCKSIZE: usize = 160;
const NUM_FILTERS: usize = 2;
const MAX_FIR_ORDER: usize = 8;
const MAX_LPC_ORDER: usize = 32;
const MAX_NCHANNELS: usize = MAX_CHANNELS + 2;
const MAX_HEADER_INTERVAL: i32 = 128;
const MLP_MIN_LPC_ORDER: usize = 1;
const MLP_MAX_LPC_ORDER: usize = 8;
const MLP_MIN_LPC_SHIFT: i32 = 0;
const MLP_MAX_LPC_SHIFT: i32 = 15;
const NUM_CODEBOOKS: usize = 4;
const HUFF_OFFSET_MIN: i32 = -16384;
const HUFF_OFFSET_MAX: i32 = 16383;

const PARAMS_DEFAULT: u8 = 0xff;
const PARAM_PRESENCE_FLAGS: i32 = 1 << 8;
const PARAM_BLOCKSIZE: u8 = 1 << 7;
const PARAM_MATRIX: u8 = 1 << 6;
const PARAM_OUTSHIFT: u8 = 1 << 5;
const PARAM_QUANTSTEP: u8 = 1 << 4;
const PARAM_FIR: u8 = 1 << 3;
const PARAM_IIR: u8 = 1 << 2;
const PARAM_HUFFOFFSET: u8 = 1 << 1;
const PARAM_PRESENCE: u8 = 1 << 0;

const FIR: usize = 0;
const IIR: usize = 1;

const SYNC_MAJOR: u64 = 0x00f8_726f;
const SYNC_MLP: u64 = 0xbb;
const SYNC_TRUEHD: u64 = 0xba;
const MAJOR_SYNC_INFO_SIGNATURE: u64 = 0xB752;
const FLAGS_DVDA: u64 = 0x4000;
const SUBSTREAM_INFO_MAX_2_CHAN: u8 = 0x01;
const SUBSTREAM_INFO_HIGH_RATE: u8 = 0x02;
const SUBSTREAM_INFO_ALWAYS_SET: u8 = 0x04;

const END_OF_STREAM: u32 = 0xd234_d234;

const CODEBOOK_CHANGE_BITS: u32 = 21;

mod chan {
    pub const FRONT_LEFT: u64 = 1 << 0;
    pub const FRONT_RIGHT: u64 = 1 << 1;
    pub const FRONT_CENTER: u64 = 1 << 2;
    pub const LOW_FREQUENCY: u64 = 1 << 3;
    pub const BACK_LEFT: u64 = 1 << 4;
    pub const BACK_RIGHT: u64 = 1 << 5;
    pub const FRONT_LEFT_OF_CENTER: u64 = 1 << 6;
    pub const FRONT_RIGHT_OF_CENTER: u64 = 1 << 7;
    pub const BACK_CENTER: u64 = 1 << 8;
    pub const SIDE_LEFT: u64 = 1 << 9;
    pub const SIDE_RIGHT: u64 = 1 << 10;
    pub const TOP_CENTER: u64 = 1 << 11;
    pub const TOP_FRONT_LEFT: u64 = 1 << 12;
    pub const TOP_FRONT_CENTER: u64 = 1 << 13;
    pub const TOP_FRONT_RIGHT: u64 = 1 << 14;
    pub const WIDE_LEFT: u64 = 1 << 31;
    pub const WIDE_RIGHT: u64 = 1 << 32;
    pub const SURROUND_DIRECT_LEFT: u64 = 1 << 33;
    pub const SURROUND_DIRECT_RIGHT: u64 = 1 << 34;
    pub const LOW_FREQUENCY_2: u64 = 1 << 35;
}

const LAYOUT_MONO: u64 = chan::FRONT_CENTER;
const LAYOUT_STEREO: u64 = chan::FRONT_LEFT | chan::FRONT_RIGHT;
const LAYOUT_2POINT1: u64 = LAYOUT_STEREO | chan::LOW_FREQUENCY;
const LAYOUT_2_1: u64 = LAYOUT_STEREO | chan::BACK_CENTER;
const LAYOUT_SURROUND: u64 = LAYOUT_STEREO | chan::FRONT_CENTER;
const LAYOUT_3POINT1: u64 = LAYOUT_SURROUND | chan::LOW_FREQUENCY;
const LAYOUT_4POINT0: u64 = LAYOUT_SURROUND | chan::BACK_CENTER;
const LAYOUT_4POINT1: u64 = LAYOUT_4POINT0 | chan::LOW_FREQUENCY;
const LAYOUT_QUAD: u64 = LAYOUT_STEREO | chan::BACK_LEFT | chan::BACK_RIGHT;
const LAYOUT_5POINT0: u64 = LAYOUT_SURROUND | chan::SIDE_LEFT | chan::SIDE_RIGHT;
const LAYOUT_5POINT1: u64 = LAYOUT_5POINT0 | chan::LOW_FREQUENCY;
const LAYOUT_5POINT0_BACK: u64 = LAYOUT_SURROUND | chan::BACK_LEFT | chan::BACK_RIGHT;
const LAYOUT_5POINT1_BACK: u64 = LAYOUT_5POINT0_BACK | chan::LOW_FREQUENCY;

/// `ff_mlp_huffman_tables[3][18][2]` (mlp.c): `(code, length)`.
const MLP_HUFFMAN_TABLES: [[(u8, u8); 18]; 3] = [
    [
        (0x01, 9), (0x01, 8), (0x01, 7), (0x01, 6), (0x01, 5), (0x01, 4), (0x01, 3),
        (0x04, 3), (0x05, 3), (0x06, 3), (0x07, 3), (0x03, 3), (0x05, 4), (0x09, 5),
        (0x11, 6), (0x21, 7), (0x41, 8), (0x81, 9),
    ],
    [
        (0x01, 9), (0x01, 8), (0x01, 7), (0x01, 6), (0x01, 5), (0x01, 4), (0x01, 3),
        (0x02, 2), (0x03, 2), (0x03, 3), (0x05, 4), (0x09, 5), (0x11, 6), (0x21, 7),
        (0x41, 8), (0x81, 9), (0x00, 0), (0x00, 0),
    ],
    [
        (0x01, 9), (0x01, 8), (0x01, 7), (0x01, 6), (0x01, 5), (0x01, 4), (0x01, 3),
        (0x01, 1), (0x03, 3), (0x05, 4), (0x09, 5), (0x11, 6), (0x21, 7), (0x41, 8),
        (0x81, 9), (0x00, 0), (0x00, 0), (0x00, 0),
    ],
];

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ChannelInformation {
    channel_occupancy: u8,
    group1_channels: u8,
    group2_channels: u8,
    summary_info: u8,
}

/// `ff_mlp_ch_info[21]` (mlp.c).
const MLP_CH_INFO: [ChannelInformation; 21] = [
    ChannelInformation { channel_occupancy: 0x01, group1_channels: 0x01, group2_channels: 0x00, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x03, group1_channels: 0x02, group2_channels: 0x00, summary_info: 0x1b },
    ChannelInformation { channel_occupancy: 0x07, group1_channels: 0x02, group2_channels: 0x01, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x0F, group1_channels: 0x02, group2_channels: 0x02, summary_info: 0x19 },
    ChannelInformation { channel_occupancy: 0x07, group1_channels: 0x02, group2_channels: 0x01, summary_info: 0x03 },
    ChannelInformation { channel_occupancy: 0x0F, group1_channels: 0x02, group2_channels: 0x02, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x02, group2_channels: 0x03, summary_info: 0x01 },
    ChannelInformation { channel_occupancy: 0x07, group1_channels: 0x02, group2_channels: 0x01, summary_info: 0x1a },
    ChannelInformation { channel_occupancy: 0x0F, group1_channels: 0x02, group2_channels: 0x02, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x02, group2_channels: 0x03, summary_info: 0x18 },
    ChannelInformation { channel_occupancy: 0x0F, group1_channels: 0x02, group2_channels: 0x02, summary_info: 0x02 },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x02, group2_channels: 0x03, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x3F, group1_channels: 0x02, group2_channels: 0x04, summary_info: 0x00 },
    ChannelInformation { channel_occupancy: 0x0F, group1_channels: 0x03, group2_channels: 0x01, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x03, group2_channels: 0x02, summary_info: 0x18 },
    ChannelInformation { channel_occupancy: 0x0F, group1_channels: 0x03, group2_channels: 0x01, summary_info: 0x02 },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x03, group2_channels: 0x02, summary_info: 0x1f },
    ChannelInformation { channel_occupancy: 0x3F, group1_channels: 0x03, group2_channels: 0x03, summary_info: 0x00 },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x04, group2_channels: 0x01, summary_info: 0x01 },
    ChannelInformation { channel_occupancy: 0x1F, group1_channels: 0x04, group2_channels: 0x01, summary_info: 0x18 },
    ChannelInformation { channel_occupancy: 0x3F, group1_channels: 0x04, group2_channels: 0x02, summary_info: 0x00 },
];

const THD_LAYOUT: [u64; 13] = [
    chan::FRONT_LEFT | chan::FRONT_RIGHT,
    chan::FRONT_CENTER,
    chan::LOW_FREQUENCY,
    chan::SIDE_LEFT | chan::SIDE_RIGHT,
    chan::TOP_FRONT_LEFT | chan::TOP_FRONT_RIGHT,
    chan::FRONT_LEFT_OF_CENTER | chan::FRONT_RIGHT_OF_CENTER,
    chan::BACK_LEFT | chan::BACK_RIGHT,
    chan::BACK_CENTER,
    chan::TOP_CENTER,
    chan::SURROUND_DIRECT_LEFT | chan::SURROUND_DIRECT_RIGHT,
    chan::WIDE_LEFT | chan::WIDE_RIGHT,
    chan::TOP_FRONT_CENTER,
    chan::LOW_FREQUENCY_2,
];

fn layout_truehd(layout: u64) -> i32 {
    let mut chanmap = 0i32;
    for i in 0..13 {
        if (layout & THD_LAYOUT[i]) == THD_LAYOUT[i] {
            chanmap |= 1 << i;
        }
    }
    chanmap
}

// ---------------------------------------------------------------------------
// Bit writer: FFmpeg PutBitContext (64-bit BE) with an accessible buffer.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BitWriter {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_left: i32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            bit_buf: 0,
            bit_left: 64,
        }
    }

    fn put_bits(&mut self, n: i32, value: u64) {
        if n <= 0 {
            return;
        }
        let value = if n >= 64 { value } else { value & ((1u64 << n) - 1) };
        let mut bit_buf = self.bit_buf;
        let mut bit_left = self.bit_left;
        if n < bit_left {
            bit_buf = (bit_buf << n) | value;
            bit_left -= n;
        } else {
            bit_buf <<= bit_left;
            bit_buf |= value >> (n - bit_left);
            for k in 0..8 {
                self.buf.push((bit_buf >> (56 - 8 * k)) as u8);
            }
            bit_left += 64 - n;
            bit_buf = value;
        }
        self.bit_buf = bit_buf;
        self.bit_left = bit_left;
    }

    fn put_bits32(&mut self, value: u32) {
        self.put_bits(32, u64::from(value));
    }

    fn put_sbits(&mut self, n: i32, value: i32) {
        if n <= 0 {
            return;
        }
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        self.put_bits(n, u64::from((value as u32) & mask));
    }

    fn flush_put_bits(&mut self) {
        if self.bit_left < 64 {
            self.bit_buf <<= self.bit_left;
        }
        while self.bit_left < 64 {
            self.buf.push((self.bit_buf >> 56) as u8);
            self.bit_buf <<= 8;
            self.bit_left += 8;
        }
        self.bit_left = 64;
        self.bit_buf = 0;
    }

    fn put_bits_count(&self) -> i32 {
        (self.buf.len() as i32) * 8 + 64 - self.bit_left
    }

    fn flushed_bytes(&self) -> Vec<u8> {
        let mut c = self.clone();
        c.flush_put_bits();
        c.buf
    }
}

// ---------------------------------------------------------------------------
// MLP checksums (mlp.c)
// ---------------------------------------------------------------------------

fn crc_table_63() -> &'static [u32; 257] {
    static TABLE: OnceLock<[u32; 257]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 257];
        let _ = av_crc_init(&mut t, false, 8, 0x63, 257 * 4);
        t
    })
}

fn crc_table_2d() -> &'static [u32; 257] {
    static TABLE: OnceLock<[u32; 257]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 257];
        let _ = av_crc_init(&mut t, false, 16, 0x002D, 257 * 4);
        t
    })
}

fn mlp_checksum16(buf: &[u8], buf_size: usize) -> u16 {
    if buf_size < 2 || buf_size > buf.len() {
        return 0;
    }
    let crc = av_crc(crc_table_2d(), 0, &buf[..buf_size - 2]);
    let last = u16::from_le_bytes([buf[buf_size - 2], buf[buf_size - 1]]);
    (crc as u16) ^ last
}

fn mlp_checksum8(buf: &[u8], buf_size: usize) -> u8 {
    if buf_size < 1 || buf_size > buf.len() {
        return 0;
    }
    let mut checksum = av_crc(crc_table_63(), 0x3c, &buf[..buf_size - 1]) as u8;
    checksum ^= buf[buf_size - 1];
    checksum
}

fn mlp_restart_checksum(buf: &[u8], bit_size: u32) -> u8 {
    let num_bytes = ((bit_size + 2) / 8) as usize;
    if buf.is_empty() {
        return 0;
    }
    let n = num_bytes.min(buf.len());
    let table = av_crc_get_table(AvCrcId::Crc8Ebu);
    let mut crc = match table {
        Some(t) => av_crc(t, u32::from(buf[0]) & 0xC0, &buf[..n.saturating_sub(1)]),
        None => u32::from(buf[0]) & 0xC0,
    };
    if n > 0 {
        crc ^= u32::from(buf[n - 1]);
    }
    let mut i = 0u32;
    while i < ((bit_size + 2) & 7) {
        crc <<= 1;
        if crc & 0x100 != 0 {
            crc ^= 0x11D;
        }
        let b = buf.get(num_bytes).copied().unwrap_or(0);
        crc ^= u32::from((b >> (7 - i)) & 1);
        i += 1;
    }
    crc as u8
}

fn mlp_calculate_parity(buf: &[u8]) -> u8 {
    let mut scratch = 0u32;
    for &b in buf {
        scratch ^= u32::from(b);
    }
    scratch ^= scratch >> 16;
    scratch ^= scratch >> 8;
    scratch as u8
}

// ---------------------------------------------------------------------------
// Data structures (mlp.h / mlpenc.c)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct FilterParams {
    order: u8,
    shift: u8,
    state: [i32; MAX_FIR_ORDER],
    coeff_bits: i32,
    coeff_shift: i32,
}

#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct ChannelParams {
    filter_params: [FilterParams; NUM_FILTERS],
    coeff: [[i32; MAX_FIR_ORDER]; NUM_FILTERS],
    huff_offset: i16,
    sign_huff_offset: i32,
    codebook: u8,
    huff_lsbs: u8,
}

#[derive(Clone)]
struct MatrixParams {
    count: u8,
    outch: [u8; MAX_MATRICES],
    forco: [[i32; MAX_NCHANNELS]; MAX_MATRICES],
    coeff: [[i32; MAX_NCHANNELS]; MAX_MATRICES],
    fbits: [u8; MAX_MATRICES],
    noise_shift: [i8; MAX_CHANNELS],
    lsb_bypass: [u8; MAX_MATRICES],
    bypassed_lsbs: [[i8; MAX_BLOCKSIZE]; MAX_MATRICES],
}

impl Default for MatrixParams {
    fn default() -> Self {
        Self {
            count: 0,
            outch: [0; MAX_MATRICES],
            forco: [[0; MAX_NCHANNELS]; MAX_MATRICES],
            coeff: [[0; MAX_NCHANNELS]; MAX_MATRICES],
            fbits: [0; MAX_MATRICES],
            noise_shift: [0; MAX_CHANNELS],
            lsb_bypass: [0; MAX_MATRICES],
            bypassed_lsbs: [[0; MAX_BLOCKSIZE]; MAX_MATRICES],
        }
    }
}

#[derive(Clone)]
struct DecodingParams {
    blocksize: u16,
    quant_step_size: [u8; MAX_CHANNELS],
    output_shift: [i8; MAX_CHANNELS],
    max_order: [u8; MAX_CHANNELS],
    matrix_params: MatrixParams,
    param_presence_flags: u8,
    sample_buffer: [[i32; MAX_BLOCKSIZE]; MAX_NCHANNELS],
}

impl Default for DecodingParams {
    fn default() -> Self {
        Self {
            blocksize: 0,
            quant_step_size: [0; MAX_CHANNELS],
            output_shift: [0; MAX_CHANNELS],
            max_order: [0; MAX_CHANNELS],
            matrix_params: MatrixParams::default(),
            param_presence_flags: 0,
            sample_buffer: [[0; MAX_BLOCKSIZE]; MAX_NCHANNELS],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BestOffset {
    offset: i32,
    bitcount: u32,
    lsb_bits: u8,
    min: i32,
    max: i32,
}

#[derive(Clone)]
struct MLPBlock {
    seq_size: u32,
    channel_params: [ChannelParams; MAX_CHANNELS],
    decoding_params: DecodingParams,
    lossless_check_data: i32,
    max_output_bits: u32,
    best_offset: [[BestOffset; NUM_CODEBOOKS]; MAX_CHANNELS],
    major_channel_params: [ChannelParams; MAX_CHANNELS],
    major_decoding_params: DecodingParams,
    major_params_changed: i32,
    inout_buffer: [[i32; MAX_BLOCKSIZE]; MAX_NCHANNELS],
}

impl Default for MLPBlock {
    fn default() -> Self {
        Self {
            seq_size: 0,
            channel_params: [ChannelParams::default(); MAX_CHANNELS],
            decoding_params: DecodingParams::default(),
            lossless_check_data: 0,
            max_output_bits: 0,
            best_offset: [[BestOffset::default(); NUM_CODEBOOKS]; MAX_CHANNELS],
            major_channel_params: [ChannelParams::default(); MAX_CHANNELS],
            major_decoding_params: DecodingParams::default(),
            major_params_changed: 0,
            inout_buffer: [[0; MAX_BLOCKSIZE]; MAX_NCHANNELS],
        }
    }
}

#[derive(Clone, Default)]
struct RestartHeader {
    min_channel: u8,
    max_channel: u8,
    max_matrix_channel: u8,
    max_shift: i8,
    noise_shift: u8,
    noisegen_seed: u32,
    data_check_present: u8,
    lossless_check_data: i32,
    max_huff_lsbs: u8,
    max_output_bits: u8,
}

#[derive(Clone)]
struct MLPSubstream {
    restart_header: RestartHeader,
    cur_restart_header: RestartHeader,
    b: Vec<MLPBlock>,
    major_cur_subblock_index: u32,
    major_filter_state_subblock: u32,
}

impl MLPSubstream {
    fn new() -> Self {
        Self {
            restart_header: RestartHeader::default(),
            cur_restart_header: RestartHeader::default(),
            b: (0..=MAX_HEADER_INTERVAL as usize).map(|_| MLPBlock::default()).collect(),
            major_cur_subblock_index: 0,
            major_filter_state_subblock: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct PathCounter {
    path: [i8; MAX_HEADER_INTERVAL as usize + 2],
    cur_idx: i32,
    bitcount: u32,
}

impl Default for PathCounter {
    fn default() -> Self {
        Self {
            path: [0; MAX_HEADER_INTERVAL as usize + 2],
            cur_idx: 0,
            bitcount: 0,
        }
    }
}

fn clear_decoding_params(dp: &mut DecodingParams) {
    dp.param_presence_flags = 0xff;
    dp.blocksize = 0;
    dp.matrix_params = MatrixParams::default();
    dp.quant_step_size = [0; MAX_CHANNELS];
    dp.sample_buffer = [[0; MAX_BLOCKSIZE]; MAX_NCHANNELS];
    dp.output_shift = [0; MAX_CHANNELS];
    dp.max_order = [MAX_FIR_ORDER as u8; MAX_CHANNELS];
}

fn clear_channel_params(channel_params: &mut [ChannelParams; MAX_CHANNELS], nb_channels: usize) {
    for cp in channel_params.iter_mut().take(nb_channels) {
        cp.filter_params = [FilterParams::default(); NUM_FILTERS];
        cp.huff_offset = 0;
        cp.codebook = 0;
        cp.huff_lsbs = 24;
    }
}

fn default_decoding_params(dp: &mut DecodingParams) {
    clear_decoding_params(dp);
    dp.param_presence_flags = PARAM_BLOCKSIZE
        | PARAM_MATRIX
        | PARAM_OUTSHIFT
        | PARAM_QUANTSTEP
        | PARAM_FIR
        | PARAM_IIR
        | PARAM_HUFFOFFSET
        | PARAM_PRESENCE;
}

fn restart_decoding_params() -> DecodingParams {
    let mut dp = DecodingParams::default();
    clear_decoding_params(&mut dp);
    dp
}

fn restart_channel_params() -> [ChannelParams; MAX_CHANNELS] {
    let mut cp = [ChannelParams::default(); MAX_CHANNELS];
    clear_channel_params(&mut cp, MAX_CHANNELS);
    cp
}

#[inline]
fn number_sbits(n: i32) -> i32 {
    33 - (n.wrapping_abs() | 1).leading_zeros() as i32 - i32::from(n == 0)
}

fn number_trailing_zeroes(sample: i32, max: u32, def: u32) -> u8 {
    if sample != 0 {
        sample.trailing_zeros().min(max) as u8
    } else {
        def as u8
    }
}

fn mlp_peak_bitrate(peak_bitrate: i32, sample_rate: i32) -> i32 {
    ((peak_bitrate << 4) - 8) / sample_rate
}

/// MLP / TrueHD encoder (`ff_mlp_encoder` / `ff_truehd_encoder`).
pub struct MlpEncoder {
    codec_id: i32,
    sample_fmt: i32,
    channels: usize,
    channel_mask: u64,
    sample_rate: i32,
    frame_size: i32,
    frame_num: u32,

    // options
    max_restart_interval: i32,
    min_restart_interval: i32,
    cur_restart_interval: i32,
    lpc_coeff_precision: i32,
    lpc_type: FfLpcType,
    lpc_passes: i32,
    prediction_order: i32,
    max_codebook_search: i32,
    rematrix_precision: i32,

    num_substreams: usize,
    num_channels: usize,
    coded_sample_fmt: [i32; 2],
    coded_sample_rate: [i32; 2],
    coded_peak_bitrate: i32,
    flags: u64,
    substream_info: u8,
    thd_substream_info: u8,
    fs: i32,
    wordlength: i32,
    channel_occupancy: u8,
    summary_info: u8,

    last_frames: i32,
    major_number_of_frames: u32,
    next_major_number_of_frames: u32,
    major_frame_size: u32,
    next_major_frame_size: u32,
    frame_index: u32,
    restart_intervals: i32,
    output_timing: u16,
    input_timing: u16,

    noise_type: u8,
    channel_arrangement: u8,
    channel_arrangement8: u16,
    multichannel_type6ch: u8,
    multichannel_type8ch: u8,
    ch2_presentation_mod: u8,
    ch6_presentation_mod: u8,
    ch8_presentation_mod: u8,

    s: [MLPSubstream; 2],
    filter_state: Box<[[i32; (MAX_HEADER_INTERVAL as usize) * MAX_BLOCKSIZE]; NUM_FILTERS]>,
    lpc_sample_buffer: Box<[i32; (MAX_HEADER_INTERVAL as usize) * MAX_BLOCKSIZE]>,
    lpc_ctx: crate::lpc::LpcContext,
    afq: AudioFrameQueue,

    number_of_frames: u32,
    number_of_subblocks: u32,
    shorten_by: i32,

    afq_override: Option<i32>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    last_audio_frame: bool,
}

impl MlpEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            codec_id: AV_CODEC_ID_MLP,
            sample_fmt: AV_SAMPLE_FMT_S16P,
            channels: 0,
            channel_mask: 0,
            sample_rate: 0,
            frame_size: 0,
            frame_num: 0,
            max_restart_interval: 16,
            min_restart_interval: 16,
            cur_restart_interval: 16,
            lpc_coeff_precision: 15,
            lpc_type: FfLpcType::Levinson,
            lpc_passes: 2,
            prediction_order: crate::lpc::ORDER_METHOD_EST,
            max_codebook_search: 3,
            rematrix_precision: 1,
            num_substreams: 1,
            num_channels: 0,
            coded_sample_fmt: [0; 2],
            coded_sample_rate: [0; 2],
            coded_peak_bitrate: 0,
            flags: 0,
            substream_info: 0,
            thd_substream_info: 0,
            fs: 0,
            wordlength: 0,
            channel_occupancy: 0,
            summary_info: 0,
            last_frames: 0,
            major_number_of_frames: 0,
            next_major_number_of_frames: 0,
            major_frame_size: 0,
            next_major_frame_size: 0,
            frame_index: 0,
            restart_intervals: 1,
            output_timing: 0,
            input_timing: 0,
            noise_type: 0,
            channel_arrangement: 0,
            channel_arrangement8: 0,
            multichannel_type6ch: 0,
            multichannel_type8ch: 0,
            ch2_presentation_mod: 0,
            ch6_presentation_mod: 0,
            ch8_presentation_mod: 0,
            s: [MLPSubstream::new(), MLPSubstream::new()],
            filter_state: Box::new([[0i32; (MAX_HEADER_INTERVAL as usize) * MAX_BLOCKSIZE]; NUM_FILTERS]),
            lpc_sample_buffer: Box::new([0i32; (MAX_HEADER_INTERVAL as usize) * MAX_BLOCKSIZE]),
            lpc_ctx: crate::lpc::LpcContext::new(),
            afq: AudioFrameQueue::default(),
            number_of_frames: 0,
            number_of_subblocks: 0,
            shorten_by: 0,
            afq_override: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            last_audio_frame: false,
        }
    }

    /// `AVCodecContext.frame_size` (40 << rate factor) after `open`.
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// Number of substreams (1 or 2).
    #[must_use]
    pub fn num_substreams(&self) -> usize {
        self.num_substreams
    }

    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.sample_fmt = par.format;
        self.channels = par.ch_layout.nb_channels.max(0) as usize;
        self.channel_mask = par.ch_layout.mask;
        self.sample_rate = par.sample_rate;
        self.codec_id = if par.codec_id == AV_CODEC_ID_TRUEHD {
            AV_CODEC_ID_TRUEHD
        } else {
            AV_CODEC_ID_MLP
        };

        if self.channels == 0 || self.channels > MAX_CHANNELS {
            return Err(AVERROR_EINVAL);
        }

        match par.sample_rate {
            44100 => {
                self.frame_size = 40;
                self.coded_sample_rate[0] = 0x08;
                self.fs = 0x08 + 1;
            }
            88200 => {
                self.frame_size = 80;
                self.coded_sample_rate[0] = 0x08 + 1;
                self.fs = 0x0C + 1;
            }
            176400 => {
                self.substream_info |= SUBSTREAM_INFO_HIGH_RATE;
                self.frame_size = 160;
                self.coded_sample_rate[0] = 0x08 + 2;
                self.fs = 0x10 + 1;
            }
            48000 => {
                self.frame_size = 40;
                self.coded_sample_rate[0] = 0x00;
                self.fs = 0x08 + 2;
            }
            96000 => {
                self.frame_size = 80;
                self.coded_sample_rate[0] = 0x00 + 1;
                self.fs = 0x0C + 2;
            }
            192000 => {
                self.substream_info |= SUBSTREAM_INFO_HIGH_RATE;
                self.frame_size = 160;
                self.coded_sample_rate[0] = 0x00 + 2;
                self.fs = 0x10 + 2;
            }
            _ => return Err(AVERROR_EINVAL),
        }
        self.coded_sample_rate[1] = -1 & 0xf;

        self.coded_peak_bitrate = mlp_peak_bitrate(9_600_000, par.sample_rate);

        self.substream_info |= SUBSTREAM_INFO_ALWAYS_SET;
        if self.channels <= 2 {
            self.substream_info |= SUBSTREAM_INFO_MAX_2_CHAN;
        }

        match par.format {
            AV_SAMPLE_FMT_S16P => {
                self.coded_sample_fmt[0] = 0; // BITS_16
                self.wordlength = 16;
            }
            AV_SAMPLE_FMT_S32P => {
                self.coded_sample_fmt[0] = 2; // BITS_24
                self.wordlength = 24;
            }
            _ => return Err(AVERROR_EINVAL),
        }
        self.coded_sample_fmt[1] = -1 & 0xf;

        self.input_timing = (-self.frame_size) as u16;

        self.num_channels = self.channels + 2; // +2 noise channels
        self.min_restart_interval = self.max_restart_interval;
        self.cur_restart_interval = self.max_restart_interval;
        self.restart_intervals = self.max_restart_interval / self.min_restart_interval;

        self.num_substreams = 1;

        let channels_present = self.channel_mask;

        if self.codec_id == AV_CODEC_ID_MLP {
            let layout_arrangement: [u64; 13] = [
                LAYOUT_MONO,
                LAYOUT_STEREO,
                LAYOUT_2_1,
                LAYOUT_QUAD,
                LAYOUT_2POINT1,
                0,
                0,
                LAYOUT_SURROUND,
                LAYOUT_4POINT0,
                LAYOUT_5POINT0_BACK,
                LAYOUT_3POINT1,
                LAYOUT_4POINT1,
                LAYOUT_5POINT1_BACK,
            ];
            let mut found: Option<usize> = None;
            for (i, &l) in layout_arrangement.iter().enumerate() {
                if channels_present == l {
                    found = Some(i);
                    break;
                }
            }
            let i = match found {
                Some(i) if i < 13 => i,
                _ => return Err(AVERROR_EINVAL),
            };
            self.channel_arrangement = i as u8;
            self.flags = FLAGS_DVDA;
            let ci = MLP_CH_INFO[self.channel_arrangement as usize];
            self.channel_occupancy = ci.channel_occupancy;
            self.summary_info = ci.summary_info;
        } else {
            // TrueHD
            self.num_substreams = 1 + usize::from(self.channels > 2);
            match channels_present {
                LAYOUT_MONO => {
                    self.ch2_presentation_mod = 3;
                    self.ch6_presentation_mod = 3;
                    self.ch8_presentation_mod = 3;
                    self.thd_substream_info = 0x14;
                }
                LAYOUT_STEREO => {
                    self.ch2_presentation_mod = 1;
                    self.ch6_presentation_mod = 1;
                    self.ch8_presentation_mod = 1;
                    self.thd_substream_info = 0x14;
                }
                LAYOUT_2POINT1 | LAYOUT_SURROUND | LAYOUT_3POINT1 | LAYOUT_4POINT0
                | LAYOUT_4POINT1 | LAYOUT_5POINT0 | LAYOUT_5POINT1 | LAYOUT_5POINT0_BACK
                | LAYOUT_5POINT1_BACK => {
                    self.ch2_presentation_mod = 0;
                    self.ch6_presentation_mod = 0;
                    self.ch8_presentation_mod = 0;
                    self.thd_substream_info = 0x3C;
                }
                _ => return Err(AVERROR_EINVAL),
            }
            self.flags = 0;
            self.channel_occupancy = 0;
            self.summary_info = 0;
            self.channel_arrangement = layout_truehd(channels_present) as u8;
            self.channel_arrangement8 = layout_truehd(channels_present) as u16;
        }

        for index in 0..self.restart_intervals as usize {
            for n in 0..self.num_substreams {
                self.s[n].b[index].seq_size = (index as u32 + 1) * self.min_restart_interval as u32 + 1;
            }
        }

        if self.codec_id == AV_CODEC_ID_MLP {
            let rh = &mut self.s[0].restart_header;
            rh.noisegen_seed = 0;
            rh.min_channel = 0;
            rh.max_channel = (self.channels - 1) as u8;
            rh.max_matrix_channel = rh.max_channel;
        } else {
            let rh = &mut self.s[0].restart_header;
            rh.noisegen_seed = 0;
            rh.min_channel = 0;
            rh.max_channel = (self.channels.min(2) - 1) as u8;
            rh.max_matrix_channel = rh.max_channel;
            if self.channels > 2 {
                let rh = &mut self.s[1].restart_header;
                rh.noisegen_seed = 0;
                rh.min_channel = 2;
                rh.max_channel = (self.channels - 1) as u8;
                rh.max_matrix_channel = rh.max_channel;
            }
        }

        ff_lpc_init(&mut self.lpc_ctx, self.frame_size as usize, MLP_MAX_LPC_ORDER, self.lpc_type);
        self.afq.init(0);
        Ok(())
    }

    // -- bitstream writers ------------------------------------------------

    fn write_major_sync(&self) -> Vec<u8> {
        let mut pb = BitWriter::new();
        pb.put_bits(24, SYNC_MAJOR);
        if self.codec_id == AV_CODEC_ID_MLP {
            pb.put_bits(8, SYNC_MLP);
            pb.put_bits(4, self.coded_sample_fmt[0] as u64);
            pb.put_bits(4, self.coded_sample_fmt[1] as u64);
            pb.put_bits(4, self.coded_sample_rate[0] as u64);
            pb.put_bits(4, self.coded_sample_rate[1] as u64);
            pb.put_bits(4, 0);
            pb.put_bits(4, 0);
            pb.put_bits(3, 0);
            pb.put_bits(5, self.channel_arrangement as u64);
        } else {
            pb.put_bits(8, SYNC_TRUEHD);
            pb.put_bits(4, self.coded_sample_rate[0] as u64);
            pb.put_bits(1, self.multichannel_type6ch as u64);
            pb.put_bits(1, self.multichannel_type8ch as u64);
            pb.put_bits(2, 0);
            pb.put_bits(2, self.ch2_presentation_mod as u64);
            pb.put_bits(2, self.ch6_presentation_mod as u64);
            pb.put_bits(5, self.channel_arrangement as u64);
            pb.put_bits(2, self.ch8_presentation_mod as u64);
            pb.put_bits(13, self.channel_arrangement8 as u64);
        }

        pb.put_bits(16, MAJOR_SYNC_INFO_SIGNATURE);
        pb.put_bits(16, self.flags);
        pb.put_bits(16, 0);
        pb.put_bits(1, 1);
        pb.put_bits(15, self.coded_peak_bitrate as u64);
        pb.put_bits(4, self.num_substreams as u64);
        pb.put_bits(2, 0);
        pb.put_bits(2, 0);

        if self.codec_id == AV_CODEC_ID_MLP {
            pb.put_bits(8, self.substream_info as u64);
            pb.put_bits(5, self.fs as u64);
            pb.put_bits(5, self.wordlength as u64);
            pb.put_bits(6, self.channel_occupancy as u64);
            pb.put_bits(3, 0);
            pb.put_bits(10, 0);
            pb.put_bits(3, 0);
            pb.put_bits(16, 0x8080);
            pb.put_bits(7, 0);
            pb.put_bits(4, 0);
            pb.put_bits(5, self.summary_info as u64);
        } else {
            pb.put_bits(8, self.thd_substream_info as u64);
            pb.put_bits(6, 0);
            pb.put_bits(1, 0);
            pb.put_bits(1, 0);
            pb.put_bits(1, 0);
            pb.put_bits(1, 0);
            pb.put_bits(7, 0);
            pb.put_bits(6, 0);
            pb.put_bits(6, 0);
            pb.put_bits(5, 0);
            pb.put_bits(6, 0);
            pb.put_bits(5, 0);
            pb.put_bits(5, 0);
            pb.put_bits(6, 0);
            pb.put_bits(6, 0);
            pb.put_bits(1, 0);
            pb.put_bits(1, 0);
        }

        pb.flush_put_bits();
        let mut out = pb.buf;
        while out.len() < 28 {
            out.push(0);
        }
        let checksum = mlp_checksum16(&out, 26);
        out[26..28].copy_from_slice(&checksum.to_le_bytes());
        out.truncate(28);
        out
    }

    fn write_restart_header(&self, s: &MLPSubstream, pb: &mut BitWriter) {
        let rh = &s.cur_restart_header;
        let mut v = rh.lossless_check_data as u32;
        v ^= v >> 16;
        v ^= v >> 8;
        let lossless_check = v as u8;
        let start_count = pb.put_bits_count();

        pb.put_bits(14, 0x31ea);
        pb.put_bits(16, u64::from(self.output_timing));
        pb.put_bits(4, u64::from(rh.min_channel));
        pb.put_bits(4, u64::from(rh.max_channel));
        pb.put_bits(4, u64::from(rh.max_matrix_channel));
        pb.put_bits(4, u64::from(rh.noise_shift));
        pb.put_bits(23, u64::from(rh.noisegen_seed));
        pb.put_bits(4, rh.max_shift as u8 as u64);
        pb.put_bits(5, u64::from(rh.max_huff_lsbs));
        pb.put_bits(5, u64::from(rh.max_output_bits));
        pb.put_bits(5, u64::from(rh.max_output_bits));
        pb.put_bits(1, u64::from(rh.data_check_present));
        pb.put_bits(8, u64::from(lossless_check));
        pb.put_bits(16, 0);
        for ch in 0..=rh.max_matrix_channel {
            pb.put_bits(6, u64::from(ch));
        }

        let snap = pb.flushed_bytes();
        let checksum = mlp_restart_checksum(&snap, (pb.put_bits_count() - start_count) as u32);
        pb.put_bits(8, u64::from(checksum));
    }

    fn write_matrix_params(&self, s: &MLPSubstream, dp: &DecodingParams, pb: &mut BitWriter) {
        let rh = &s.cur_restart_header;
        let mp = &dp.matrix_params;
        let mut max_channel = rh.max_matrix_channel as i32;
        pb.put_bits(4, u64::from(mp.count));
        if self.noise_type == 0 {
            max_channel += 2;
        }
        for mat in 0..mp.count as usize {
            pb.put_bits(4, u64::from(mp.outch[mat]));
            pb.put_bits(4, u64::from(mp.fbits[mat]));
            pb.put_bits(1, u64::from(mp.lsb_bypass[mat]));
            for ch in 0..=max_channel as usize {
                let coeff = mp.coeff[mat][ch];
                if coeff != 0 {
                    pb.put_bits(1, 1);
                    let coeff = coeff >> (14 - i32::from(mp.fbits[mat]));
                    pb.put_sbits(i32::from(mp.fbits[mat]) + 2, coeff);
                } else {
                    pb.put_bits(1, 0);
                }
            }
        }
    }

    fn write_filter_params(&self, cp: &ChannelParams, pb: &mut BitWriter, filter: usize) {
        let fp = &cp.filter_params[filter];
        pb.put_bits(4, u64::from(fp.order));
        if fp.order > 0 {
            pb.put_bits(4, u64::from(fp.shift));
            pb.put_bits(5, fp.coeff_bits as u64);
            pb.put_bits(3, fp.coeff_shift as u64);
            for i in 0..fp.order as usize {
                pb.put_sbits(fp.coeff_bits, cp.coeff[filter][i] >> fp.coeff_shift);
            }
            pb.put_bits(1, 0);
        }
    }

    fn write_decoding_params(
        &self,
        s: &MLPSubstream,
        pb: &mut BitWriter,
        params_changed: i32,
        subblock_index: usize,
    ) {
        let dp = &s.b[subblock_index].major_decoding_params;
        let rh = &s.cur_restart_header;

        if dp.param_presence_flags != PARAMS_DEFAULT && (params_changed & PARAM_PRESENCE_FLAGS) != 0 {
            pb.put_bits(1, 1);
            pb.put_bits(8, u64::from(dp.param_presence_flags));
        } else {
            pb.put_bits(1, 0);
        }

        if (dp.param_presence_flags & PARAM_BLOCKSIZE) != 0 {
            if (params_changed & PARAM_BLOCKSIZE as i32) != 0 {
                pb.put_bits(1, 1);
                pb.put_bits(9, u64::from(dp.blocksize));
            } else {
                pb.put_bits(1, 0);
            }
        }

        if (dp.param_presence_flags & PARAM_MATRIX) != 0 {
            if (params_changed & PARAM_MATRIX as i32) != 0 {
                pb.put_bits(1, 1);
                self.write_matrix_params(s, dp, pb);
            } else {
                pb.put_bits(1, 0);
            }
        }

        if (dp.param_presence_flags & PARAM_OUTSHIFT) != 0 {
            if (params_changed & PARAM_OUTSHIFT as i32) != 0 {
                pb.put_bits(1, 1);
                for ch in 0..=rh.max_matrix_channel as usize {
                    pb.put_sbits(4, i32::from(dp.output_shift[ch]));
                }
            } else {
                pb.put_bits(1, 0);
            }
        }

        if (dp.param_presence_flags & PARAM_QUANTSTEP) != 0 {
            if (params_changed & PARAM_QUANTSTEP as i32) != 0 {
                pb.put_bits(1, 1);
                for ch in 0..=rh.max_channel as usize {
                    pb.put_bits(4, u64::from(dp.quant_step_size[ch]));
                }
            } else {
                pb.put_bits(1, 0);
            }
        }

        for ch in rh.min_channel as usize..=rh.max_channel as usize {
            let cp = &s.b[subblock_index].major_channel_params[ch];
            if (dp.param_presence_flags & 0xF) != 0 {
                pb.put_bits(1, 1);
                if (dp.param_presence_flags & PARAM_FIR) != 0 {
                    if (params_changed & PARAM_FIR as i32) != 0 {
                        pb.put_bits(1, 1);
                        self.write_filter_params(cp, pb, FIR);
                    } else {
                        pb.put_bits(1, 0);
                    }
                }
                if (dp.param_presence_flags & PARAM_IIR) != 0 {
                    if (params_changed & PARAM_IIR as i32) != 0 {
                        pb.put_bits(1, 1);
                        self.write_filter_params(cp, pb, IIR);
                    } else {
                        pb.put_bits(1, 0);
                    }
                }
                if (dp.param_presence_flags & PARAM_HUFFOFFSET) != 0 {
                    if (params_changed & PARAM_HUFFOFFSET as i32) != 0 {
                        pb.put_bits(1, 1);
                        pb.put_sbits(15, i32::from(cp.huff_offset));
                    } else {
                        pb.put_bits(1, 0);
                    }
                }
                pb.put_bits(2, u64::from(cp.codebook));
                pb.put_bits(5, u64::from(cp.huff_lsbs));
            } else {
                pb.put_bits(1, 0);
            }
        }
    }

    fn write_block_data(&self, s: &MLPSubstream, pb: &mut BitWriter, subblock_index: usize) {
        let rh = &s.cur_restart_header;
        let dp = &s.b[subblock_index].major_decoding_params;
        let mp = &dp.matrix_params;
        let mut sign_huff_offset = [0i32; MAX_CHANNELS];
        let mut codebook_index = [0i32; MAX_CHANNELS];
        let mut lsb_bits = [0i32; MAX_CHANNELS];

        for ch in rh.min_channel as usize..=rh.max_channel as usize {
            let cp = &s.b[subblock_index].major_channel_params[ch];
            lsb_bits[ch] = i32::from(cp.huff_lsbs) - i32::from(dp.quant_step_size[ch]);
            codebook_index[ch] = i32::from(cp.codebook) - 1;
            sign_huff_offset[ch] = i32::from(cp.huff_offset);

            let sign_shift = lsb_bits[ch] + if cp.codebook != 0 { 2 - i32::from(cp.codebook) } else { -1 };
            if cp.codebook > 0 {
                sign_huff_offset[ch] -= 7 << lsb_bits[ch];
            }
            if sign_shift >= 0 {
                sign_huff_offset[ch] -= 1 << sign_shift;
            }
        }

        for i in 0..dp.blocksize as usize {
            for mat in 0..mp.count as usize {
                if mp.lsb_bypass[mat] != 0 {
                    pb.put_bits(1, u64::from(mp.bypassed_lsbs[mat][i] as u8));
                }
            }
            for ch in rh.min_channel as usize..=rh.max_channel as usize {
                let sample_buffer = &dp.sample_buffer[ch];
                let mut sample = sample_buffer[i] >> dp.quant_step_size[ch];
                sample -= sign_huff_offset[ch];

                if codebook_index[ch] >= 0 {
                    let cb = codebook_index[ch] as usize;
                    let vlc = sample >> lsb_bits[ch];
                    let entry = if vlc >= 0 {
                        MLP_HUFFMAN_TABLES[cb].get(vlc as usize).copied().unwrap_or((0, 0))
                    } else {
                        (0, 0)
                    };
                    pb.put_bits(i32::from(entry.1), u64::from(entry.0));
                    sample &= (1i32 << lsb_bits[ch]) - 1;
                }
                pb.put_bits(lsb_bits[ch], sample as u32 as u64);
            }
        }
    }

    fn write_substr(&mut self, idx: usize, restart_frame: bool, substream_data_len: &mut u16) -> Vec<u8> {
        // Work on a local copy of the substream (mirrors the C pointer) and
        // write it back at the end.
        let mut s = self.s[idx].clone();
        let lossless_check_data = s.b[self.frame_index as usize].lossless_check_data;
        let mut cur_subblock_index = s.major_cur_subblock_index;
        let num_subblocks = s.major_filter_state_subblock;
        let mut substr_restart_frame = restart_frame;
        let mut pb = BitWriter::new();

        s.cur_restart_header = s.restart_header.clone();

        for _ in 0..=num_subblocks {
            let subblock_index = cur_subblock_index as usize;
            cur_subblock_index += 1;
            let params_changed = s.b[subblock_index].major_params_changed;

            if substr_restart_frame || params_changed != 0 {
                pb.put_bits(1, 1);
                if substr_restart_frame {
                    pb.put_bits(1, 1);
                    self.write_restart_header(&s, &mut pb);
                    s.restart_header.lossless_check_data = 0;
                    s.cur_restart_header.lossless_check_data = 0;
                } else {
                    pb.put_bits(1, 0);
                }
                self.write_decoding_params(&s, &mut pb, params_changed, subblock_index);
            } else {
                pb.put_bits(1, 0);
            }

            self.write_block_data(&s, &mut pb, subblock_index);
            pb.put_bits(1, u64::from(!substr_restart_frame));
            substr_restart_frame = false;
        }

        let align = (-pb.put_bits_count()) & 15;
        pb.put_bits(align, 0);

        s.restart_header.lossless_check_data ^= lossless_check_data;
        s.cur_restart_header = s.restart_header.clone();

        if self.last_frames == 0 && self.shorten_by != 0 {
            if self.codec_id == AV_CODEC_ID_TRUEHD {
                pb.put_bits(16, u64::from(END_OF_STREAM & 0xFFFF));
                pb.put_bits(16, ((self.shorten_by & 0x1FFF) | 0xE000) as u32 as u64);
            } else {
                pb.put_bits32(END_OF_STREAM);
            }
        }

        pb.flush_put_bits();
        let len = pb.buf.len();
        let parity = mlp_calculate_parity(&pb.buf[..len]) ^ 0xa9;
        let checksum = mlp_checksum8(&pb.buf, len);
        pb.put_bits(8, u64::from(parity));
        pb.put_bits(8, u64::from(checksum));
        pb.flush_put_bits();
        *substream_data_len = pb.buf.len() as u16;

        s.major_cur_subblock_index += s.major_filter_state_subblock + 1;
        s.major_filter_state_subblock = 0;

        // preserve only state the C code keeps in the substream
        self.s[idx] = s;
        pb.buf
    }

    fn write_access_unit(&mut self, restart_frame: bool) -> Vec<u8> {
        let mut substream_data_len = [0u16; MAX_SUBSTREAMS];
        let mut buf: Vec<u8> = vec![0u8; 4];
        if restart_frame {
            let ms = self.write_major_sync();
            buf.extend_from_slice(&ms);
        }
        let buf1_offset = buf.len();
        for _ in 0..self.num_substreams {
            buf.push(0);
            buf.push(0);
        }
        for substr in 0..self.num_substreams {
            let data = self.write_substr(substr, restart_frame, &mut substream_data_len[substr]);
            buf.extend_from_slice(&data);
        }
        let total_length = buf.len();
        let mut frame_header = [0u8; 4];
        let mut substream_headers: Vec<u8> = buf[buf1_offset..buf1_offset + 2 * self.num_substreams].to_vec();
        self.write_frame_headers(
            &mut frame_header,
            &mut substream_headers,
            (total_length / 2) as u32,
            restart_frame,
            &substream_data_len,
        );
        buf[0..4].copy_from_slice(&frame_header);
        buf[buf1_offset..buf1_offset + 2 * self.num_substreams].copy_from_slice(&substream_headers);
        buf
    }

    fn write_frame_headers(
        &self,
        frame_header: &mut [u8; 4],
        substream_headers: &mut [u8],
        length: u32,
        restart_frame: bool,
        substream_data_len: &[u16; MAX_SUBSTREAMS],
    ) {
        let mut parity_nibble: u16 = self.input_timing;
        parity_nibble ^= length as u16;

        let mut substream_data_end: u16 = 0;
        for substr in 0..self.num_substreams {
            substream_data_end = substream_data_end.wrapping_add(substream_data_len[substr]);
            let mut substr_hdr: u16 = 0;
            substr_hdr |= 0 << 15;
            substr_hdr |= u16::from(!restart_frame) << 14;
            substr_hdr |= 1 << 13;
            substr_hdr |= 0 << 12;
            substr_hdr |= (substream_data_end / 2) & 0x0FFF;
            substream_headers[2 * substr] = (substr_hdr >> 8) as u8;
            substream_headers[2 * substr + 1] = (substr_hdr & 0xFF) as u8;
            parity_nibble ^= u16::from(substream_headers[2 * substr]);
            parity_nibble ^= u16::from(substream_headers[2 * substr + 1]);
        }

        parity_nibble ^= parity_nibble >> 8;
        parity_nibble ^= parity_nibble >> 4;
        parity_nibble &= 0xF;

        let mut access_unit_header: u16 = 0;
        access_unit_header |= (parity_nibble ^ 0xF) << 12;
        access_unit_header |= (length & 0xFFF) as u16;

        frame_header[0] = (access_unit_header >> 8) as u8;
        frame_header[1] = (access_unit_header & 0xFF) as u8;
        frame_header[2] = (self.input_timing >> 8) as u8;
        frame_header[3] = (self.input_timing & 0xFF) as u8;
    }

    // -- input -------------------------------------------------------------

    fn input_data(&mut self, s_idx: usize, frame: &AVFrame, nb_samples: usize) {
        let is24 = self.sample_fmt == AV_SAMPLE_FMT_S32P;
        let rh = self.s[s_idx].restart_header.clone();
        let frame_index = self.frame_index as usize;
        let frame_size = self.frame_size as usize;
        let mut bits: u32 = 0;
        let mut temp_lossless_check_data: i32 = 0;

        for i in 0..nb_samples {
            for ch in 0..=rh.max_channel as usize {
                let plane = frame.plane(ch);
                let sample: i32 = if is24 {
                    if (i + 1) * 4 <= plane.len() {
                        i32::from_le_bytes([plane[i * 4], plane[i * 4 + 1], plane[i * 4 + 2], plane[i * 4 + 3]]) >> 8
                    } else {
                        0
                    }
                } else if (i + 1) * 2 <= plane.len() {
                    i32::from(i16::from_le_bytes([plane[i * 2], plane[i * 2 + 1]])) * 256
                } else {
                    0
                };
                let sb = number_sbits(sample);
                if sb as u32 > bits {
                    bits = sb as u32;
                }
                temp_lossless_check_data ^= (sample & 0x00ff_ffff) << ch;
                self.s[s_idx].b[frame_index].inout_buffer[ch][i] = sample;
            }
        }

        for ch in 0..=rh.max_channel as usize {
            for i in nb_samples..frame_size {
                self.s[s_idx].b[frame_index].inout_buffer[ch][i] = 0;
            }
        }

        self.s[s_idx].b[frame_index].max_output_bits = bits;
        self.s[s_idx].b[frame_index].lossless_check_data = temp_lossless_check_data;
    }

    fn input_to_sample_buffer(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        let frame_size = self.frame_size as usize;
        let cur_interval = self.cur_restart_interval as usize;
        for index in 0..self.number_of_frames as usize {
            let cur_index = (self.frame_index as usize + index + 1) % cur_interval;
            let blocksize_cur = self.s[s_idx].b[index + 1].decoding_params.blocksize as usize;
            let mut off = 0usize;
            if blocksize_cur < frame_size {
                let prev_bs = self.s[s_idx].b[index].decoding_params.blocksize as usize;
                for ch in 0..=rh.max_channel as usize {
                    for i in 0..prev_bs {
                        let v = self.s[s_idx].b[cur_index].inout_buffer[ch][i];
                        self.s[s_idx].b[index].decoding_params.sample_buffer[ch][i] = v;
                    }
                }
                off = prev_bs;
            }
            for ch in 0..=rh.max_channel as usize {
                for i in 0..blocksize_cur {
                    let v = self.s[s_idx].b[cur_index].inout_buffer[ch][i + off];
                    self.s[s_idx].b[index + 1].decoding_params.sample_buffer[ch][i] = v;
                }
            }
        }
    }

    fn determine_output_shift(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        let cur_interval = self.cur_restart_interval as usize;
        let mut sample_mask = [0i32; MAX_CHANNELS];
        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for ch in 0..=rh.max_matrix_channel as usize {
                for i in 0..bs {
                    sample_mask[ch] |= self.s[s_idx].b[j].decoding_params.sample_buffer[ch][i];
                }
            }
        }
        let mut shifts = [0i8; MAX_CHANNELS];
        for ch in 0..=rh.max_matrix_channel as usize {
            shifts[ch] = number_trailing_zeroes(sample_mask[ch], 7, 0) as i8;
            self.s[s_idx].b[1].decoding_params.output_shift[ch] = shifts[ch];
        }
        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for ch in 0..=rh.max_matrix_channel as usize {
                let shift = shifts[ch] as u32;
                for i in 0..bs {
                    self.s[s_idx].b[j].decoding_params.sample_buffer[ch][i] >>= shift;
                }
            }
        }
    }

    fn determine_quant_step_size(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        let cur_interval = self.cur_restart_interval as usize;
        let mut sample_mask = [0i32; MAX_CHANNELS];
        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for ch in 0..=rh.max_channel as usize {
                for i in 0..bs {
                    sample_mask[ch] |= self.s[s_idx].b[j].decoding_params.sample_buffer[ch][i];
                }
            }
        }
        for ch in 0..=rh.max_channel as usize {
            self.s[s_idx].b[1].decoding_params.quant_step_size[ch] =
                number_trailing_zeroes(sample_mask[ch], 15, 0);
        }
    }

    fn code_filter_coeffs(fp: &mut FilterParams, fcoeff: &[i32; MAX_FIR_ORDER]) {
        let mut coeff_mask: i32 = 0;
        let mut bits = 0;
        for order in 0..fp.order as usize {
            let coeff = fcoeff[order];
            let sb = number_sbits(coeff);
            if sb > bits {
                bits = sb;
            }
            coeff_mask |= coeff;
        }
        let shift = if coeff_mask != 0 {
            coeff_mask.trailing_zeros().min(7) as i32
        } else {
            0
        };
        fp.coeff_bits = 1.max(bits - shift);
        fp.coeff_shift = shift.min(16 - fp.coeff_bits);
    }

    fn set_filter(&mut self, s_idx: usize, channel: usize, retry_filter: bool) {
        if retry_filter {
            self.s[s_idx].b[1].decoding_params.max_order[channel] -= 1;
        }
        let max_order = self.s[s_idx].b[1].decoding_params.max_order[channel] as usize;
        if max_order == 0 {
            self.s[s_idx].b[1].channel_params[channel].filter_params[FIR].order = 0;
            return;
        }
        let cur_interval = self.cur_restart_interval as usize;
        let mut lpc_len = 0usize;
        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for i in 0..bs {
                self.lpc_sample_buffer[lpc_len] = self.s[s_idx].b[j].decoding_params.sample_buffer[channel][i];
                lpc_len += 1;
            }
        }
        let mut coefs = [[0i32; MAX_LPC_ORDER]; MAX_LPC_ORDER];
        let mut shift = [0i32; MAX_LPC_ORDER];
        let order = ff_lpc_calc_coefs(
            &mut self.lpc_ctx,
            &self.lpc_sample_buffer[..lpc_len],
            lpc_len,
            MLP_MIN_LPC_ORDER,
            max_order,
            self.lpc_coeff_precision,
            &mut coefs,
            &mut shift,
            self.lpc_type,
            self.lpc_passes,
            self.prediction_order,
            MLP_MIN_LPC_SHIFT,
            MLP_MAX_LPC_SHIFT,
            0,
        ) as usize;
        let mut fcoeff = [0i32; MAX_FIR_ORDER];
        {
            let cp = &mut self.s[s_idx].b[1].channel_params[channel];
            cp.filter_params[FIR].order = order as u8;
            cp.filter_params[FIR].shift = if order != 0 { shift[order - 1] as u8 } else { 0 };
            for i in 0..order {
                cp.coeff[FIR][i] = coefs[order - 1][i];
                fcoeff[i] = coefs[order - 1][i];
            }
        }
        let fp = &mut self.s[s_idx].b[1].channel_params[channel].filter_params[FIR];
        Self::code_filter_coeffs(fp, &fcoeff);
    }

    fn determine_filters(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        for ch in rh.min_channel as usize..=rh.max_channel as usize {
            self.set_filter(s_idx, ch, false);
        }
    }

    fn estimate_coeff(&mut self, s_idx: usize, mp: &mut MatrixParams, ch0: usize, ch1: usize) -> i32 {
        let mut maxl = i32::MIN;
        let mut maxr = i32::MIN;
        let mut minl = i32::MAX;
        let mut minr = i32::MAX;
        let mut summ: i64 = 0;
        let mut sums: i64 = 0;
        let mut suml: i64 = 0;
        let mut sumr: i64 = 0;
        let mut enl: i64 = 0;
        let mut enr: i64 = 0;
        let shift = 14 - self.rematrix_precision;
        let cur_interval = self.cur_restart_interval as usize;

        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for i in 0..bs {
                let lm = self.s[s_idx].b[j].decoding_params.sample_buffer[ch0][i];
                let rm = self.s[s_idx].b[j].decoding_params.sample_buffer[ch1][i];
                enl += i64::from(lm).abs();
                enr += i64::from(rm).abs();
                summ += i64::from(lm.wrapping_add(rm)).abs();
                sums += i64::from(lm.wrapping_sub(rm)).abs();
                suml += i64::from(lm);
                sumr += i64::from(rm);
                if lm > maxl {
                    maxl = lm;
                }
                if rm > maxr {
                    maxr = rm;
                }
                if lm < minl {
                    minl = lm;
                }
                if rm < minr {
                    minr = rm;
                }
            }
        }

        summ -= (suml + sumr).abs();
        sums -= (suml - sumr).abs();

        let ml = i64::from(maxl) - i64::from(minl);
        let mr = i64::from(maxr) - i64::from(minr);

        if summ == 0 && sums == 0 {
            return 0;
        }
        if ml == 0 || mr == 0 {
            return 0;
        }
        if (ml.abs() + mr.abs()) >= (1 << 24) {
            return 0;
        }

        let mut cf0 = ((ml.abs().min(mr.abs()) * (1i64 << 14)) / ml.abs().max(mr.abs())) as i32;
        cf0 = (cf0 >> shift) << shift;
        let mut cf1 = -cf0;
        if sums > summ {
            std::mem::swap(&mut cf0, &mut cf1);
        }
        let i = usize::from(enl < enr);
        mp.outch[0] = (ch0 + i) as u8;
        let mut d = [0i32; 4];
        let mut e = [0i32; 4];
        d[usize::from(i == 0)] = cf0;
        d[i] = 1 << 14;
        e[usize::from(i == 0)] = cf1;
        e[i] = 1 << 14;
        mp.coeff[0][ch0] = av_clip_intp2(d[0], 15);
        mp.coeff[0][ch1] = av_clip_intp2(d[1], 15);
        mp.forco[0][ch0] = av_clip_intp2(e[0], 15);
        mp.forco[0][ch1] = av_clip_intp2(e[1], 15);
        1
    }

    fn code_matrix_coeffs(&self, s_idx: usize, dp: &mut DecodingParams, mat: usize) {
        let rh = self.s[s_idx].cur_restart_header.clone();
        let mut coeff_mask: i32 = 0;
        for ch in 0..=rh.max_matrix_channel as usize {
            coeff_mask |= dp.matrix_params.coeff[mat][ch];
        }
        dp.matrix_params.fbits[mat] = (14 - i32::from(number_trailing_zeroes(coeff_mask, 14, 14))) as u8;
    }

    fn lossless_matrix_coeffs(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        self.s[s_idx].b[1].decoding_params.matrix_params.count = 0;
        if self.num_channels - 2 != 2 {
            return;
        }
        let mut mp = MatrixParams::default();
        let count = self.estimate_coeff(s_idx, &mut mp, rh.min_channel as usize, rh.max_channel as usize);
        mp.count = count as u8;
        let mut dp = self.s[s_idx].b[1].decoding_params.clone();
        dp.matrix_params = mp;
        for mat in 0..count as usize {
            self.code_matrix_coeffs(s_idx, &mut dp, mat);
        }
        self.s[s_idx].b[1].decoding_params.matrix_params = dp.matrix_params;
    }

    fn rematrix_channels(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        let mp1 = self.s[s_idx].b[1].decoding_params.matrix_params.clone();
        let maxchan = rh.max_matrix_channel as usize;
        let mut lsb_bypass = [0u8; MAX_MATRICES];
        let cur_interval = self.cur_restart_interval as usize;

        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for i in 0..bs {
                let mut orig_samples = [0i32; MAX_NCHANNELS];
                let mut rematrix_samples = [0i32; MAX_NCHANNELS];
                for ch in 0..=maxchan {
                    orig_samples[ch] = self.s[s_idx].b[j].decoding_params.sample_buffer[ch][i];
                    rematrix_samples[ch] = orig_samples[ch];
                }
                for mat in 0..mp1.count as usize {
                    let outch = mp1.outch[mat] as usize;
                    let mut accum: i64 = 0;
                    for ch in 0..=maxchan {
                        let sample = rematrix_samples[ch];
                        accum += i64::from(sample) * i64::from(mp1.forco[mat][ch]);
                    }
                    rematrix_samples[outch] = (accum >> 14) as i32;
                }
                for ch in 0..=maxchan {
                    self.s[s_idx].b[j].decoding_params.sample_buffer[ch][i] = rematrix_samples[ch];
                }
                for mat in 0..mp1.count as usize {
                    let outch = mp1.outch[mat] as usize;
                    let mut accum: i64 = 0;
                    for ch in 0..=maxchan {
                        let sample = rematrix_samples[ch];
                        accum += i64::from(sample) * i64::from(mp1.coeff[mat][ch]);
                    }
                    rematrix_samples[outch] = (accum >> 14) as i32;
                    let bit = rematrix_samples[outch] != orig_samples[outch];
                    self.s[s_idx].b[j].decoding_params.matrix_params.bypassed_lsbs[mat][i] =
                        i8::from(bit);
                    lsb_bypass[mat] |= u8::from(bit);
                }
            }
        }
        for mat in 0..mp1.count as usize {
            self.s[s_idx].b[1].decoding_params.matrix_params.lsb_bypass[mat] = lsb_bypass[mat];
        }
    }

    fn compare_filter_params(prev_cp: &ChannelParams, cp: &ChannelParams, filter: usize) -> bool {
        let prev = &prev_cp.filter_params[filter];
        let fp = &cp.filter_params[filter];
        if prev.order != fp.order {
            return true;
        }
        if fp.order == 0 {
            return false;
        }
        if prev.shift != fp.shift {
            return true;
        }
        for i in 0..fp.order as usize {
            if prev_cp.coeff[filter][i] != cp.coeff[filter][i] {
                return true;
            }
        }
        false
    }

    fn compare_matrix_params(&self, s_idx: usize, prev: &MatrixParams, mp: &MatrixParams) -> bool {
        let rh = self.s[s_idx].cur_restart_header.clone();
        if prev.count != mp.count {
            return true;
        }
        if mp.count == 0 {
            return false;
        }
        for mat in 0..mp.count as usize {
            if prev.outch[mat] != mp.outch[mat] {
                return true;
            }
            if prev.fbits[mat] != mp.fbits[mat] {
                return true;
            }
            if prev.noise_shift[mat] != mp.noise_shift[mat] {
                return true;
            }
            if prev.lsb_bypass[mat] != mp.lsb_bypass[mat] {
                return true;
            }
            for ch in 0..=rh.max_matrix_channel as usize {
                if prev.coeff[mat][ch] != mp.coeff[mat][ch] {
                    return true;
                }
            }
        }
        false
    }

    fn compare_decoding_params(
        &self,
        s_idx: usize,
        index: usize,
        restart_dp: &DecodingParams,
        restart_cp: &[ChannelParams; MAX_CHANNELS],
    ) -> i32 {
        let prev: DecodingParams = if index != 0 {
            self.s[s_idx].b[index - 1].major_decoding_params.clone()
        } else {
            restart_dp.clone()
        };
        let dp = &self.s[s_idx].b[index].major_decoding_params;
        let rh = &self.s[s_idx].cur_restart_header;
        let mut retval = 0i32;

        if prev.param_presence_flags != dp.param_presence_flags {
            retval |= PARAM_PRESENCE_FLAGS;
        }
        if prev.blocksize != dp.blocksize {
            retval |= PARAM_BLOCKSIZE as i32;
        }
        if self.compare_matrix_params(s_idx, &prev.matrix_params, &dp.matrix_params) {
            retval |= PARAM_MATRIX as i32;
        }
        for ch in 0..=rh.max_matrix_channel as usize {
            if prev.output_shift[ch] != dp.output_shift[ch] {
                retval |= PARAM_OUTSHIFT as i32;
                break;
            }
        }
        for ch in 0..=rh.max_channel as usize {
            if prev.quant_step_size[ch] != dp.quant_step_size[ch] {
                retval |= PARAM_QUANTSTEP as i32;
                break;
            }
        }
        for ch in rh.min_channel as usize..=rh.max_channel as usize {
            let prev_cp: ChannelParams = if index != 0 {
                self.s[s_idx].b[index - 1].major_channel_params[ch]
            } else {
                restart_cp[ch]
            };
            let cp = &self.s[s_idx].b[index].major_channel_params[ch];
            if (retval & PARAM_FIR as i32) == 0 && Self::compare_filter_params(&prev_cp, cp, FIR) {
                retval |= PARAM_FIR as i32;
            }
            if (retval & PARAM_IIR as i32) == 0 && Self::compare_filter_params(&prev_cp, cp, IIR) {
                retval |= PARAM_IIR as i32;
            }
            if prev_cp.huff_offset != cp.huff_offset {
                retval |= PARAM_HUFFOFFSET as i32;
            }
            if prev_cp.codebook != cp.codebook || prev_cp.huff_lsbs != cp.huff_lsbs {
                retval |= PARAM_PRESENCE as i32;
            }
        }
        retval
    }

    fn copy_filter_params(dst: &mut ChannelParams, src: &ChannelParams, filter: usize) {
        dst.filter_params[filter].order = src.filter_params[filter].order;
        if dst.filter_params[filter].order != 0 {
            dst.filter_params[filter].shift = src.filter_params[filter].shift;
            dst.filter_params[filter].coeff_shift = src.filter_params[filter].coeff_shift;
            dst.filter_params[filter].coeff_bits = src.filter_params[filter].coeff_bits;
        }
        for order in 0..dst.filter_params[filter].order as usize {
            dst.coeff[filter][order] = src.coeff[filter][order];
        }
    }

    fn copy_matrix_params(dst: &mut MatrixParams, src: &MatrixParams) {
        dst.count = src.count;
        if dst.count == 0 {
            return;
        }
        for c in 0..MAX_MATRICES {
            dst.outch[c] = src.outch[c];
            dst.fbits[c] = src.fbits[c];
            dst.noise_shift[c] = src.noise_shift[c];
            dst.lsb_bypass[c] = src.lsb_bypass[c];
            for channel in 0..MAX_NCHANNELS {
                dst.coeff[c][channel] = src.coeff[c][channel];
            }
        }
    }

    fn copy_restart_frame_params(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        for index in 0..self.number_of_subblocks as usize {
            let tmp_matrix = self.s[s_idx].b[1].decoding_params.matrix_params.clone();
            let tmp_outshift = self.s[s_idx].b[1].decoding_params.output_shift;
            let tmp_quant = self.s[s_idx].b[1].decoding_params.quant_step_size;
            let tmp_cp = self.s[s_idx].b[1].channel_params;
            {
                let dp = &mut self.s[s_idx].b[index].decoding_params;
                Self::copy_matrix_params(&mut dp.matrix_params, &tmp_matrix);
                for ch in 0..=rh.max_matrix_channel as usize {
                    dp.output_shift[ch] = tmp_outshift[ch];
                }
                for ch in 0..=rh.max_channel as usize {
                    dp.quant_step_size[ch] = tmp_quant[ch];
                }
            }
            if index != 0 {
                for ch in 0..=rh.max_channel as usize {
                    let cp = &mut self.s[s_idx].b[index].channel_params[ch];
                    for filter in 0..NUM_FILTERS {
                        Self::copy_filter_params(cp, &tmp_cp[ch], filter);
                    }
                }
            }
        }
    }

    fn no_codebook_bits_offset(dp: &DecodingParams, offset: i32, min: i32, max: i32, bo: &mut BestOffset) {
        let min = min - offset;
        let max = max - offset;
        let mut lsb_bits = number_sbits(min).max(number_sbits(max)) - 1;
        lsb_bits += i32::from(lsb_bits != 0);
        let mut unsign: i32 = 0;
        if lsb_bits > 0 {
            unsign = 1i32 << (lsb_bits - 1);
        }
        bo.offset = offset;
        bo.lsb_bits = lsb_bits as u8;
        bo.bitcount = (lsb_bits as u32) * u32::from(dp.blocksize);
        bo.min = offset - unsign + 1;
        bo.max = offset + unsign;
    }

    fn no_codebook_bits(dp: &DecodingParams, min: i32, max: i32, bo: &mut BestOffset) {
        let mut min = min;
        let mut max = max;
        if min < HUFF_OFFSET_MIN {
            max = max.max(2 * HUFF_OFFSET_MIN - min + 1);
        }
        if max > HUFF_OFFSET_MAX {
            min = min.min(2 * HUFF_OFFSET_MAX - max - 1);
        }
        let lsb_bits = number_sbits(min).max(number_sbits(max));
        let mut unsign: i32 = 0;
        if lsb_bits > 0 {
            unsign = 1i32 << (lsb_bits - 1);
        }
        let offset = min + (max - min) / 2 + i32::from(lsb_bits != 0);
        bo.offset = offset;
        bo.lsb_bits = lsb_bits as u8;
        bo.bitcount = (lsb_bits as u32) * u32::from(dp.blocksize);
        bo.min = max - unsign + 1;
        bo.max = min + unsign;
        bo.min = bo.min.max(HUFF_OFFSET_MIN);
        bo.max = bo.max.min(HUFF_OFFSET_MAX);
    }

    fn codebook_bits_offset(
        dp: &DecodingParams,
        channel: usize,
        codebook: usize,
        sample_min: i32,
        sample_max: i32,
        offset: i32,
        bo: &mut BestOffset,
    ) {
        let codebook_min = i32::from(CODEBOOK_EXTREMES[codebook][0]);
        let codebook_max = i32::from(CODEBOOK_EXTREMES[codebook][1]);
        let codebook_offset = 7 + (2 - codebook as i32);
        let mut unsign_offset = offset;
        let mut bitcount = 0u32;
        let mut lsb_bits = 0i32;
        let mut offset_min = i32::MAX;
        let mut offset_max = i32::MAX;

        let mut sample_min = sample_min - offset;
        let mut sample_max = sample_max - offset;

        while sample_min < codebook_min || sample_max > codebook_max {
            lsb_bits += 1;
            sample_min >>= 1;
            sample_max >>= 1;
        }

        let unsign = 1i32 << lsb_bits;
        let mask = unsign - 1;

        if codebook == 2 {
            unsign_offset -= unsign;
            lsb_bits += 1;
        }

        for i in 0..dp.blocksize as usize {
            let mut sample = dp.sample_buffer[channel][i] >> dp.quant_step_size[channel];
            sample -= unsign_offset;
            let temp_min = sample & mask;
            if temp_min < offset_min {
                offset_min = temp_min;
            }
            let temp_max = unsign - temp_min - 1;
            if temp_max < offset_max {
                offset_max = temp_max;
            }
            sample >>= lsb_bits;
            let idx = sample + codebook_offset;
            let len = if idx >= 0 {
                MLP_HUFFMAN_TABLES[codebook].get(idx as usize).map_or(0, |e| i32::from(e.1))
            } else {
                0
            };
            bitcount = bitcount.wrapping_add(len as u32);
        }

        bo.offset = offset;
        bo.lsb_bits = lsb_bits as u8;
        bo.bitcount = (lsb_bits as u32) * u32::from(dp.blocksize) + bitcount;
        bo.min = (offset - offset_min).max(HUFF_OFFSET_MIN);
        bo.max = (offset + offset_max).min(HUFF_OFFSET_MAX);
    }

    fn codebook_bits(
        &self,
        dp: &DecodingParams,
        channel: usize,
        codebook: usize,
        offset: i32,
        min: i32,
        max: i32,
        bo: &mut BestOffset,
        direction: i32,
    ) {
        let mut previous_count = u32::MAX;
        let mut is_greater = 0i32;
        let offset_min = min.max(HUFF_OFFSET_MIN);
        let offset_max = max.min(HUFF_OFFSET_MAX);
        let mut offset = offset;

        while offset <= offset_max && offset >= offset_min {
            let mut temp_bo = BestOffset::default();
            Self::codebook_bits_offset(dp, channel, codebook, min, max, offset, &mut temp_bo);
            if temp_bo.bitcount < previous_count {
                if temp_bo.bitcount < bo.bitcount {
                    *bo = temp_bo;
                }
                is_greater = 0;
            } else {
                is_greater += 1;
                if is_greater >= self.max_codebook_search {
                    break;
                }
            }
            previous_count = temp_bo.bitcount;
            if direction != 0 {
                offset = temp_bo.max + 1;
            } else {
                offset = temp_bo.min - 1;
            }
        }
    }

    fn determine_bits(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        for index in 0..self.number_of_subblocks as usize {
            for ch in rh.min_channel as usize..=rh.max_channel as usize {
                let no_filters_used = self.s[s_idx].b[index].channel_params[ch].filter_params[FIR].order == 0;
                let mut min = i32::MAX;
                let mut max = i32::MIN;
                let mut average: i32 = 0;
                let mut offset: i32 = 0;
                let bs = self.s[s_idx].b[index].decoding_params.blocksize as usize;
                let quant_step = self.s[s_idx].b[index].decoding_params.quant_step_size[ch];
                for i in 0..bs {
                    let sample = self.s[s_idx].b[index].decoding_params.sample_buffer[ch][i] >> quant_step;
                    if sample < min {
                        min = sample;
                    }
                    if sample > max {
                        max = sample;
                    }
                    average = average.wrapping_add(sample);
                }
                average /= bs as i32;

                let dp = &self.s[s_idx].b[index].decoding_params;
                if no_filters_used {
                    let mut bo = BestOffset::default();
                    Self::no_codebook_bits(dp, min, max, &mut bo);
                    self.s[s_idx].b[index].best_offset[ch][0] = bo;
                    offset = average.clamp(HUFF_OFFSET_MIN, HUFF_OFFSET_MAX);
                } else {
                    let mut bo = BestOffset::default();
                    Self::no_codebook_bits_offset(dp, offset, min, max, &mut bo);
                    self.s[s_idx].b[index].best_offset[ch][0] = bo;
                }

                for i in 1..NUM_CODEBOOKS {
                    let dp = &self.s[s_idx].b[index].decoding_params;
                    let mut temp_bo = BestOffset {
                        offset: 0,
                        bitcount: u32::MAX,
                        lsb_bits: 0,
                        min: 0,
                        max: 0,
                    };
                    Self::codebook_bits_offset(dp, ch, i - 1, min, max, offset, &mut temp_bo);
                    if no_filters_used {
                        let offset_max = temp_bo.max;
                        self.codebook_bits(dp, ch, i - 1, temp_bo.min - 1, min, max, &mut temp_bo, 0);
                        self.codebook_bits(dp, ch, i - 1, offset_max + 1, min, max, &mut temp_bo, 1);
                    }
                    self.s[s_idx].b[index].best_offset[ch][i] = temp_bo;
                }
            }
        }
    }

    fn apply_filter(&mut self, s_idx: usize, channel: usize) -> i32 {
        let dp1 = self.s[s_idx].b[1].decoding_params.clone();
        let cp = self.s[s_idx].b[1].channel_params[channel];
        let codebook = cp.codebook;
        let mask = -(1i32 << dp1.quant_step_size[channel]);
        let filter_shift = cp.filter_params[FIR].shift;
        {
            let sb0 = &self.s[s_idx].b[0].decoding_params.sample_buffer[channel];
            for k in 0..8 {
                self.filter_state[FIR][k] = sb0[k];
                self.filter_state[IIR][k] = sb0[k];
            }
        }
        let mut i = 8usize;
        let mut j = 1usize;
        let mut k = 0usize;
        loop {
            let blocksize = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            if blocksize == 0 {
                break;
            }
            let sample = self.s[s_idx].b[j].decoding_params.sample_buffer[channel][k];
            let mut accum: i64 = 0;
            for filter in 0..NUM_FILTERS {
                let fcoeff = cp.coeff[filter];
                for order in 0..cp.filter_params[filter].order as usize {
                    accum += i64::from(self.filter_state[filter][i - 1 - order]) * i64::from(fcoeff[order]);
                }
            }
            accum >>= filter_shift;
            let residual = i32::from(0i32)
                .wrapping_add(sample)
                .wrapping_sub((accum & i64::from(mask)) as i32);
            if codebook > 0 && (residual < -(1 << 23) || residual > (1 << 23) - 1) {
                return -1;
            }
            self.filter_state[FIR][i] = sample;
            self.filter_state[IIR][i] = residual;
            i += 1;
            k += 1;
            if k >= blocksize {
                k = 0;
                j += 1;
                if j > self.cur_restart_interval as usize {
                    break;
                }
            }
        }
        let mut l = 0usize;
        for j in 0..=self.cur_restart_interval as usize {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for k in 0..bs {
                let v = self.filter_state[IIR][l];
                self.s[s_idx].b[j].decoding_params.sample_buffer[channel][k] = v;
                l += 1;
            }
        }
        0
    }

    fn apply_filters(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        for ch in rh.min_channel as usize..=rh.max_channel as usize {
            while self.apply_filter(s_idx, ch) < 0 {
                self.set_filter(s_idx, ch, true);
            }
        }
    }

    fn generate_2_noise_channels(&mut self, s_idx: usize) {
        let noise_shift = self.s[s_idx].cur_restart_header.noise_shift;
        let mut seed = self.s[s_idx].cur_restart_header.noisegen_seed;
        let cur_interval = self.cur_restart_interval as usize;
        for j in 0..=cur_interval {
            let bs = self.s[s_idx].b[j].decoding_params.blocksize as usize;
            for i in 0..bs {
                let seed_shr7 = seed >> 7;
                let v2 = (i32::from((seed >> 15) as u8 as i8)) * (1i32 << noise_shift);
                let v1 = (i32::from(seed_shr7 as u8 as i8)) * (1i32 << noise_shift);
                let n = self.num_channels;
                self.s[s_idx].b[j].decoding_params.sample_buffer[n - 2][i] = v2;
                self.s[s_idx].b[j].decoding_params.sample_buffer[n - 1][i] = v1;
                seed = (seed << 16) ^ seed_shr7 ^ (seed_shr7 << 5);
            }
        }
        self.s[s_idx].cur_restart_header.noisegen_seed = seed & ((1 << 24) - 1);
    }

    fn analyze_sample_buffer(&mut self, s_idx: usize) {
        self.s[s_idx].cur_restart_header = self.s[s_idx].restart_header.clone();
        for index in 0..self.number_of_frames as usize {
            self.s[s_idx].b[index + 1].decoding_params.blocksize = self.frame_size as u16;
        }
        self.s[s_idx].b[0].decoding_params.blocksize = 8;
        self.s[s_idx].b[1].decoding_params.blocksize -= 8;

        self.input_to_sample_buffer(s_idx);
        self.determine_output_shift(s_idx);
        self.generate_2_noise_channels(s_idx);
        self.lossless_matrix_coeffs(s_idx);
        self.rematrix_channels(s_idx);
        self.determine_quant_step_size(s_idx);
        self.determine_filters(s_idx);
        self.apply_filters(s_idx);
        self.copy_restart_frame_params(s_idx);
        self.determine_bits(s_idx);
        self.set_best_codebook(s_idx);
    }

    fn set_best_codebook(&mut self, s_idx: usize) {
        let rh = self.s[s_idx].restart_header.clone();
        let restart_best_offset = [BestOffset::default(); NUM_CODEBOOKS];
        for channel in rh.min_channel as usize..=rh.max_channel as usize {
            let mut prev_bo = restart_best_offset;
            let mut path_counter = [PathCounter::default(); NUM_CODEBOOKS + 1];

            for index in 0..self.number_of_subblocks as usize {
                let mut best_bitcount = u32::MAX;
                let mut best_codebook = 0usize;
                let cur_bo = self.s[s_idx].b[index].best_offset[channel];

                for codebook in 0..NUM_CODEBOOKS {
                    let mut prev_best_bitcount = u32::MAX;
                    for last_best in 0..2 {
                        let src_snapshot = if last_best != 0 {
                            path_counter[NUM_CODEBOOKS]
                        } else {
                            if prev_bo[codebook].lsb_bits != cur_bo[codebook].lsb_bits {
                                continue;
                            }
                            path_counter[codebook]
                        };
                        let temp_bitcount = Self::best_codebook_path_cost(
                            &self.s[s_idx],
                            channel,
                            &src_snapshot,
                            codebook,
                            &restart_best_offset,
                        );
                        if temp_bitcount < best_bitcount {
                            best_bitcount = temp_bitcount;
                            best_codebook = codebook;
                        }
                        if temp_bitcount < prev_best_bitcount {
                            prev_best_bitcount = temp_bitcount;
                            if last_best == 0 {
                                // same path_counter[codebook]
                            } else {
                                path_counter[codebook] = src_snapshot;
                            }
                            let dst = &mut path_counter[codebook];
                            if dst.cur_idx < (MAX_HEADER_INTERVAL + 2) - 1 {
                                dst.cur_idx += 1;
                                dst.path[dst.cur_idx as usize] = codebook as i8;
                            }
                            dst.bitcount = temp_bitcount;
                        }
                    }
                }
                prev_bo = cur_bo;
                path_counter[NUM_CODEBOOKS] = path_counter[best_codebook];
            }

            let best_path = path_counter[NUM_CODEBOOKS];
            for index in 0..self.number_of_subblocks as usize {
                let codebook = best_path.path[index + 1] as usize;
                let bo = self.s[s_idx].b[index].best_offset[channel][codebook % NUM_CODEBOOKS];
                let qss = self.s[s_idx].b[index].decoding_params.quant_step_size[channel];
                let cp = &mut self.s[s_idx].b[index].channel_params[channel];
                cp.huff_offset = bo.offset as i16;
                cp.huff_lsbs = bo.lsb_bits.wrapping_add(qss);
                cp.codebook = codebook as u8;
            }
        }
    }

    fn best_codebook_path_cost(
        s: &MLPSubstream,
        channel: usize,
        src: &PathCounter,
        cur_codebook: usize,
        restart_best_offset: &[BestOffset; NUM_CODEBOOKS],
    ) -> u32 {
        let idx = src.cur_idx as usize;
        let cur_bo = &s.b[idx].best_offset[channel];
        let prev_bo = if idx != 0 {
            &s.b[idx - 1].best_offset[channel]
        } else {
            restart_best_offset
        };
        let mut bitcount = src.bitcount;
        bitcount = bitcount.wrapping_add(cur_bo[cur_codebook].bitcount);
        let prev_codebook = (src.path[idx] as usize) % NUM_CODEBOOKS;
        if prev_codebook != cur_codebook
            || prev_bo[prev_codebook].lsb_bits != cur_bo[cur_codebook].lsb_bits
        {
            bitcount = bitcount.wrapping_add(CODEBOOK_CHANGE_BITS);
        }
        bitcount
    }

    fn set_major_params(&mut self, s_idx: usize) {
        let rh_max_matrix = self.s[s_idx].restart_header.max_matrix_channel as usize;
        let rh_min = self.s[s_idx].restart_header.min_channel as usize;
        let rh_max = self.s[s_idx].restart_header.max_channel as usize;
        let mut max_huff_lsbs: u8 = 0;
        let mut max_output_bits: u8 = 0;
        let mut max_shift: i8 = 0;

        let seq_size = self.s[s_idx].b[self.restart_intervals as usize - 1].seq_size as usize;
        for index in 0..seq_size {
            let decoding_params = self.s[s_idx].b[index].decoding_params.clone();
            let channel_params = self.s[s_idx].b[index].channel_params;
            self.s[s_idx].b[index].major_decoding_params = decoding_params.clone();
            for ch in 0..=rh_max_matrix {
                let shift = decoding_params.output_shift[ch];
                if shift > max_shift {
                    max_shift = shift;
                }
            }
            for ch in rh_min..=rh_max {
                let huff_lsbs = channel_params[ch].huff_lsbs;
                if huff_lsbs > max_huff_lsbs {
                    max_huff_lsbs = huff_lsbs;
                }
                self.s[s_idx].b[index].major_channel_params[ch] = channel_params[ch];
            }
        }

        self.s[s_idx].restart_header.max_huff_lsbs = max_huff_lsbs;
        self.s[s_idx].restart_header.max_shift = max_shift;

        for index in 0..self.number_of_frames as usize {
            if max_output_bits < self.s[s_idx].b[index].max_output_bits as u8 {
                max_output_bits = self.s[s_idx].b[index].max_output_bits as u8;
            }
        }
        self.s[s_idx].restart_header.max_output_bits = max_output_bits;

        self.s[s_idx].cur_restart_header = self.s[s_idx].restart_header.clone();

        let restart_dp = restart_decoding_params();
        let restart_cp = restart_channel_params();
        for index in 0..=self.cur_restart_interval as usize {
            let changed = self.compare_decoding_params(s_idx, index, &restart_dp, &restart_cp);
            self.s[s_idx].b[index].major_params_changed = changed;
        }

        self.s[s_idx].major_filter_state_subblock = 1;
        self.s[s_idx].major_cur_subblock_index = 0;
    }

    fn process_major_frame(&mut self, s_idx: usize) {
        self.number_of_frames = self.major_number_of_frames;
        self.s[s_idx].cur_restart_header = self.s[s_idx].restart_header.clone();
        self.generate_2_noise_channels(s_idx);
        self.rematrix_channels(s_idx);
        self.apply_filters(s_idx);
    }

    fn encode_frame(&mut self, frame: Option<&AVFrame>) -> (Option<Vec<u8>>, bool) {
        if frame.is_none() && self.last_frames == 0 {
            self.last_frames =
                (self.afq.remaining_samples + self.frame_size - 1) / self.frame_size;
        }
        if frame.is_none() {
            let lf = self.last_frames;
            self.last_frames -= 1;
            if lf == 0 {
                return (None, true);
            }
        }

        if let Some(f) = frame {
            let nb = self.afq_override.take().unwrap_or(f.nb_samples);
            self.afq.add(nb, f.pts);
        }

        let channels = self.channels;
        self.frame_index = self.frame_num % self.cur_restart_interval as u32;

        let goto_input_and_return =
            self.frame_num < self.cur_restart_interval as u32 && frame.is_some();

        let mut au: Vec<u8> = Vec::new();
        if !goto_input_and_return {
            let restart_frame = self.frame_index == 0;

            if restart_frame {
                for n in 0..self.num_substreams {
                    self.set_major_params(n);
                }
                if self.min_restart_interval != self.cur_restart_interval {
                    self.process_major_frame(0);
                }
            }

            au = self.write_access_unit(restart_frame);

            self.output_timing = self.output_timing.wrapping_add(self.frame_size as u16);
            self.input_timing = self.input_timing.wrapping_add(self.frame_size as u16);
        }
        let bytes_written = au.len();

        if let Some(f) = frame {
            self.shorten_by = self.frame_size - f.nb_samples;
            self.next_major_frame_size += self.frame_size as u32;
            self.next_major_number_of_frames += 1;
            for n in 0..self.num_substreams {
                self.input_data(n, f, f.nb_samples.max(0) as usize);
            }
        }

        let restart_calc = (self.frame_index + 1) % self.min_restart_interval as u32;
        if restart_calc == 0 {
            for seq_index in 0..self.restart_intervals as usize {
                let number_of_frames = self.next_major_number_of_frames;
                self.number_of_frames = number_of_frames;
                self.number_of_subblocks = number_of_frames + 1;
                let number_of_samples = self.frame_size as u32 * self.number_of_frames;

                for n in 0..self.num_substreams {
                    for i in 0..self.s[n].b[seq_index].seq_size as usize {
                        clear_channel_params(&mut self.s[n].b[i].channel_params, channels);
                        default_decoding_params(&mut self.s[n].b[i].decoding_params);
                    }
                }

                if number_of_samples > 0 {
                    for n in 0..self.num_substreams {
                        self.analyze_sample_buffer(n);
                    }
                }
            }

            if self.frame_index == (self.cur_restart_interval - 1) as u32 {
                self.major_frame_size = self.next_major_frame_size;
                self.next_major_frame_size = 0;
                self.major_number_of_frames = self.next_major_number_of_frames;
                self.next_major_number_of_frames = 0;
            }
        }

        if frame.is_none() && self.last_frames < self.cur_restart_interval - 1 {
            self.frame_num += 1;
        }

        if bytes_written > 0 {
            self.afq.remove(self.frame_size);
            (Some(au), false)
        } else {
            (None, false)
        }
    }
}

impl Default for MlpEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for MlpEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // Reset per-open state but keep options.
        let opts = (
            self.max_restart_interval,
            self.lpc_coeff_precision,
            self.lpc_type,
            self.lpc_passes,
            self.prediction_order,
            self.max_codebook_search,
            self.rematrix_precision,
        );
        *self = Self::new();
        self.max_restart_interval = opts.0;
        self.lpc_coeff_precision = opts.1;
        self.lpc_type = opts.2;
        self.lpc_passes = opts.3;
        self.prediction_order = opts.4;
        self.max_codebook_search = opts.5;
        self.rematrix_precision = opts.6;
        self.init(par)?;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        match frame {
            None => {
                if self.flushed {
                    return Ok(());
                }
                self.flushed = true;
                let mut finished_first = false;
                // avcodec_send_frame(NULL) runs the encoder until the first
                // packet (or completion), then increments frame_num once.
                loop {
                    let (pkt, finished) = self.encode_frame(None);
                    if let Some(p) = pkt {
                        self.queue.push_back(AVPacket::new(&p));
                        self.frame_num += 1;
                        break;
                    }
                    if finished {
                        self.frame_num += 1;
                        finished_first = true;
                        break;
                    }
                }
                // Subsequent avcodec_receive_packet calls keep invoking the
                // encoder with no extra frame_num increment from the API.
                if !finished_first {
                    loop {
                        let (pkt, finished) = self.encode_frame(None);
                        if finished {
                            break;
                        }
                        if let Some(p) = pkt {
                            self.queue.push_back(AVPacket::new(&p));
                        }
                    }
                }
                Ok(())
            }
            Some(f) => {
                if self.flushed {
                    return Err(AVERROR_EOF);
                }
                if self.last_audio_frame {
                    return Err(AVERROR_EINVAL);
                }
                let fs = self.frame_size as usize;
                let n = f.nb_samples;
                if n < 0 || n as usize > fs {
                    return Err(AVERROR_EINVAL);
                }
                if (n as usize) < fs {
                    self.last_audio_frame = true;
                }
                // C's encode.c pads short last frames to frame_size with
                // silence; replicate by passing fs samples (zero padded data).
                let padded;
                let input: &AVFrame = if (n as usize) == fs {
                    f
                } else {
                    padded = pad_frame(f, fs, self.sample_fmt);
                    &padded
                };
                if n as usize != fs {
                    self.afq_override = Some(n);
                }
                let (pkt, _) = self.encode_frame(Some(input));
                self.frame_num += 1;
                if let Some(p) = pkt {
                    self.queue.push_back(AVPacket::new(&p));
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_TRUEHD {
            "truehd"
        } else {
            "mlp"
        }
    }
}

fn pad_frame(f: &AVFrame, frame_size: usize, sample_fmt: i32) -> AVFrame {
    let bps = if sample_fmt == AV_SAMPLE_FMT_S32P { 4 } else { 2 };
    let mut out = AVFrame::new();
    out.format = f.format;
    out.nb_samples = frame_size as i32;
    out.channels = f.channels;
    out.sample_rate = f.sample_rate;
    let channels = f.channels.max(0) as usize;
    for ch in 0..channels {
        let plane = f.plane(ch);
        let mut bytes = vec![0u8; frame_size * bps];
        let copy = plane.len().min(frame_size * bps);
        bytes[..copy].copy_from_slice(&plane[..copy]);
        out.buf[ch] = Some(rustmpeg_util::AVBuffer::from_bytes(&bytes));
        out.linesize[ch] = (frame_size * bps) as i32;
    }
    out
}

const CODEBOOK_EXTREMES: [[i8; 2]; 3] = [[-9, 8], [-8, 7], [-15, 14]];

fn av_clip_intp2(a: i32, p: u32) -> i32 {
    let max = (1i32 << p) - 1;
    let min = -(1i32 << p);
    a.clamp(min, max)
}
