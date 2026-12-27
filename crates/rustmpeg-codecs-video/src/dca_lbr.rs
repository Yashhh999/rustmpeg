//! `libavcodec/dca_lbr.c` — literal port of the DTS Express (LBR) decoder
//! (FFmpeg release/9.1).
//!
//! This module is self-contained: every static table from `dcadata.c`,
//! `dcahuff.c` (the LBR tail of `ff_dca_vlc_src_tables`) and `dcadsp.c`
//! needed by `dca_lbr.c` is inlined below, so the port does not depend on
//! any other DCA module.
//!
//! Differences from the C original are limited to Rust API adaptation:
//! - The bitstream reader is `rustmpeg_bitstream::reader::GetBitContext`
//!   with the little-endian accessors (`get_bits_le`/`get_bitsz`/...),
//!   matching `#define BITSTREAM_READER_LE` at the top of dca_lbr.c.
//! - The C `GetBitContext gb` member is threaded through the parse helpers
//!   as a `&mut LbrGb` parameter (the chunk bit readers are re-initialized
//!   per chunk anyway).
//! - The C `GetByteContext` chunk walker is a small `ByteCursor`.
//! - `avctx` logging is omitted; error codes are preserved. The
//!   `err_recognition` / `request_channel_layout` AVCodecContext fields the
//!   C code reads are exposed as public setters (defaults 0, matching the
//!   default AVCodecContext).
//! - The one-time `ff_dca_lbr_init_tables` / `ff_dca_init_vlcs` static
//!   initialization is a `OnceLock` (the LBR VLCs are the tail of
//!   `ff_dca_vlc_src_tables`, built with `VLC_INIT_LE`).
//! - The IMDCT is `rustmpeg_util::tx`'s `AV_TX_FLOAT_MDCT` inverse with
//!   `AV_TX_FULL_IMDCT`, exactly like `av_tx_init(..., AV_TX_FLOAT_MDCT, 1,
//!   1 << (freq_range + 5), &scale_t, AV_TX_FULL_IMDCT)`.
//! - `ff_side_data_update_matrix_encoding(frame, AV_MATRIX_ENCODING_NONE)`
//!   and the `avctx->profile`/`bit_rate`/`bits_per_raw_sample` stores are
//!   not represented (no side data is ever added on this path).
//! - `parse_ch` case 4 reads `ff_dca_rsd_level_8[get_vlc2(...)]`; on an
//!   invalid VLC code the C index is -1 (undefined behaviour). The safe
//!   port clamps the index to 0 instead of reading out of bounds.
//! - `predict` reads `samples[i - j - 1]` (the DCA_LBR_TIME_HISTORY area
//!   before the time-sample block). The safe port passes the whole
//!   `ts_buffer` plus the block offset so the negative C indices stay in
//!   bounds.
//! - `ff_dca_lbr_filter_frame` writes `frame->extended_data[reorder[ch]]`;
//!   when the speaker-pair mask's low-3-bit config index disagrees with the
//!   pair count (e.g. `ch_mask = 0x0011`, C+Cs -> MONO config but 2
//!   channels) the C code indexes `extended_data[-1]` (UB). The safe port
//!   skips channels whose reorder entry is negative.
//! - The FRAME-chunk checksum accumulator is a C `uint16_t`; the safe port
//!   wraps at 16 bits and sums the payload *after* the 2-byte checksum
//!   field, exactly like `bytestream2_get_be16` advancing `gb.buffer`.

use std::sync::OnceLock;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{ff_vlc_init_from_lengths_flags, VlcData, VlcTable, VLC_INIT_LE};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind, AV_TX_FULL_IMDCT};
use rustmpeg_util::{
    AVBuffer, AVChannelLayout, AVRational, AVFrame, AVPacket, AV_SAMPLE_FMT_FLTP, AVERROR_EOF,
    vector_fmul_add, vector_fmul_reverse,
};

/// `DCA_LBR_CHANNELS` (dca_lbr.h).
const DCA_LBR_CHANNELS: usize = 6;
/// `DCA_LBR_CHANNELS_TOTAL`.
const DCA_LBR_CHANNELS_TOTAL: usize = 32;
/// `DCA_LBR_SUBBANDS`.
const DCA_LBR_SUBBANDS: usize = 32;
/// `DCA_LBR_TONES`.
const DCA_LBR_TONES: usize = 512;
/// `DCA_LBR_TIME_SAMPLES`.
const DCA_LBR_TIME_SAMPLES: usize = 128;
/// `DCA_LBR_TIME_HISTORY`.
const DCA_LBR_TIME_HISTORY: usize = 8;
/// `DCA_LBR_TIME_SAMPLES + 2 * DCA_LBR_TIME_HISTORY` (C `nchsamples`).
const LBR_NCHSAMPLES: usize = DCA_LBR_TIME_SAMPLES + 2 * DCA_LBR_TIME_HISTORY;

/// `AMP_MAX` (dca_lbr.c).
const AMP_MAX: i32 = 56;

const AVERROR_INVALIDDATA: i32 = -1094995529; // MKTAG('I','N','D','A') negated
const AVERROR_PATCHWELCOME: i32 = -0x3F8A1C74; // MKTAG('P','A','W','E') negated
const AVERROR_ENOMEM: i32 = -12;

/// `LBRFlags` (dca_lbr.c).  Complete mirror of the C enum; some members are
/// unused by the decoder itself.
#[allow(dead_code)]
mod lbr_flag {
    pub const LBR_FLAG_24_BIT: i32 = 0x01;
    pub const LBR_FLAG_LFE_PRESENT: i32 = 0x02;
    pub const LBR_FLAG_BAND_LIMIT_2_3: i32 = 0x04;
    pub const LBR_FLAG_BAND_LIMIT_1_2: i32 = 0x08;
    pub const LBR_FLAG_BAND_LIMIT_1_3: i32 = 0x0c;
    pub const LBR_FLAG_BAND_LIMIT_1_4: i32 = 0x10;
    pub const LBR_FLAG_BAND_LIMIT_1_8: i32 = 0x18;
    pub const LBR_FLAG_BAND_LIMIT_NONE: i32 = 0x14;
    pub const LBR_FLAG_BAND_LIMIT_MASK: i32 = 0x1c;
    pub const LBR_FLAG_DMIX_STEREO: i32 = 0x20;
    pub const LBR_FLAG_DMIX_MULTI_CH: i32 = 0x40;
}

/// `LBRChunkTypes` (dca_lbr.c).  Complete mirror of the C enum; some members
/// are unused by the decoder itself.
#[allow(dead_code)]
mod lbr_chunk {
    pub const LBR_CHUNK_NULL: i32 = 0x00;
    pub const LBR_CHUNK_PAD: i32 = 0x01;
    pub const LBR_CHUNK_FRAME: i32 = 0x04;
    pub const LBR_CHUNK_FRAME_NO_CSUM: i32 = 0x06;
    pub const LBR_CHUNK_LFE: i32 = 0x0a;
    pub const LBR_CHUNK_ECS: i32 = 0x0b;
    pub const LBR_CHUNK_SCF: i32 = 0x0e;
    pub const LBR_CHUNK_TONAL: i32 = 0x10;
    pub const LBR_CHUNK_TONAL_GRP_1: i32 = 0x11;
    pub const LBR_CHUNK_TONAL_GRP_2: i32 = 0x12;
    pub const LBR_CHUNK_TONAL_GRP_3: i32 = 0x13;
    pub const LBR_CHUNK_TONAL_GRP_4: i32 = 0x14;
    pub const LBR_CHUNK_TONAL_GRP_5: i32 = 0x15;
    pub const LBR_CHUNK_TONAL_SCF: i32 = 0x16;
    pub const LBR_CHUNK_TONAL_SCF_GRP_1: i32 = 0x17;
    pub const LBR_CHUNK_TONAL_SCF_GRP_2: i32 = 0x18;
    pub const LBR_CHUNK_TONAL_SCF_GRP_3: i32 = 0x19;
    pub const LBR_CHUNK_TONAL_SCF_GRP_4: i32 = 0x1a;
    pub const LBR_CHUNK_TONAL_SCF_GRP_5: i32 = 0x1b;
    pub const LBR_CHUNK_RES_GRID_LR: i32 = 0x30;
    pub const LBR_CHUNK_RES_GRID_HR: i32 = 0x40;
    pub const LBR_CHUNK_RES_TS_1: i32 = 0x50;
    pub const LBR_CHUNK_RES_TS_2: i32 = 0x60;
}

/// `DCA_LBR_HEADER_SYNC_ONLY` / `DCA_LBR_HEADER_DECODER_INIT` (dca_lbr.h).
const DCA_LBR_HEADER_SYNC_ONLY: i32 = 1;
const DCA_LBR_HEADER_DECODER_INIT: i32 = 2;

/// `DCA_SYNCWORD_LBR` (dca_syncwords.h).
const DCA_SYNCWORD_LBR: u32 = 0x0A80_1921;

/// `AV_EF_EXPLODE` / `AV_EF_CRCCHECK` / `AV_EF_CAREFUL` (avcodec.h).
const AV_EF_EXPLODE: i32 = 1 << 3;
const AV_EF_CRCCHECK: i32 = 1 << 0;
const AV_EF_CAREFUL: i32 = 1 << 1;

/// `channel_reorder_nolfe` (dca_lbr.c).
const CHANNEL_REORDER_NOLFE: [[i8; 5]; 7] = [
    [0, -1, -1, -1, -1], // C
    [0, 1, -1, -1, -1],  // LR
    [0, 1, 2, -1, -1],   // LR C
    [0, 1, -1, -1, -1],  // LsRs
    [1, 2, 0, -1, -1],   // LsRs C
    [0, 1, 2, 3, -1],    // LR LsRs
    [0, 1, 3, 4, 2],     // LR LsRs C
];

/// `channel_reorder_lfe` (dca_lbr.c).
const CHANNEL_REORDER_LFE: [[i8; 5]; 7] = [
    [0, -1, -1, -1, -1], // C
    [0, 1, -1, -1, -1],  // LR
    [0, 1, 2, -1, -1],   // LR C
    [1, 2, -1, -1, -1],  // LsRs
    [2, 3, 0, -1, -1],   // LsRs C
    [0, 1, 3, 4, -1],    // LR LsRs
    [0, 1, 4, 5, 2],     // LR LsRs C
];

/// `lfe_index` (dca_lbr.c).
const LFE_INDEX: [usize; 7] = [1, 2, 3, 0, 1, 2, 3];

/// `channel_layouts` (dca_lbr.c).
const CHANNEL_LAYOUTS: [u64; 7] = [
    0x4,   // AV_CH_LAYOUT_MONO
    0x3,   // AV_CH_LAYOUT_STEREO
    0x7,   // AV_CH_LAYOUT_SURROUND
    0x600, // AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT
    0x604, // AV_CH_FRONT_CENTER | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT
    0x603, // AV_CH_LAYOUT_2_2
    0x607, // AV_CH_LAYOUT_5POINT0
];

/// `lpc_tab` (dca_lbr.c).
const LPC_TAB: [f32; 16] = [
    /* lpc_tab[i] = sin((i - 8) * (M_PI / ((i < 8) ? 17 : 15))) */
    -0.995734176295034521871191178905,
    -0.961825643172819070408796290732,
    -0.895163291355062322067016499754,
    -0.798017227280239503332805112796,
    -0.673695643646557211712691912426,
    -0.526432162877355800244607799141,
    -0.361241666187152948744714596184,
    -0.183749517816570331574408839621,
    0.0,
    0.207911690817759337101742284405,
    0.406736643075800207753985990341,
    0.587785252292473129168705954639,
    0.743144825477394235014697048974,
    0.866025403784438646763723170753,
    0.951056516295153572116439333379,
    0.994521895368273336922691944981,
];

/// `cos_tab` (dca_lbr.c), computed once like `ff_dca_lbr_init_tables`.
fn cos_tab() -> &'static [f32; 256] {
    static COS: OnceLock<[f32; 256]> = OnceLock::new();
    COS.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = (std::f64::consts::PI * i as f64 / 128.0).cos() as f32;
        }
        t
    })
}

/// `av_ceil_log2` (libavutil/common.h).
fn av_ceil_log2(x: i32) -> i32 {
    if x <= 1 {
        0
    } else {
        32 - ((x as u32) - 1).leading_zeros() as i32
    }
}

/// `av_clip` (libavutil/common.h).
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `ff_dca_count_chs_for_mask` (dca_exss.c) — re-declared locally to keep
/// this module self-contained.
fn ff_dca_count_chs_for_mask(mask: u32) -> i32 {
    let m = (mask & 0xffff) | ((mask & 0xae66) << 16);
    m.count_ones() as i32
}

/// `ff_dca_sampling_freqs` (dca_sample_rate_tab.h).
const FF_DCA_SAMPLING_FREQS: [u32; 16] = [
    8000, 16000, 32000, 64000, 128000, 22050, 44100, 88200, 176400, 352800, 12000, 24000, 48000,
    96000, 192000, 384000,
];

/// `ff_dca_freq_ranges` (dca.c).
const FF_DCA_FREQ_RANGES: [u32; 16] = [0, 1, 2, 3, 4, 1, 2, 3, 4, 4, 0, 1, 2, 3, 4, 4];

/// `DCA_SPEAKER_PAIR_LFE1` / `DCA_SPEAKER_PAIR_LR` (dca.h) — pair masks.
const DCA_SPEAKER_PAIR_LFE1: u32 = 0x0008;
const DCA_SPEAKER_PAIR_LR: u32 = 0x0002;
/// `DCA_SPEAKER_LAYOUT_STEREO` (dca.h) — speaker mask L|R.
const DCA_SPEAKER_LAYOUT_STEREO: u32 = (1 << 1) | (1 << 2);

/// The subset of `DCAExssAsset` (dca_exss.h) that `ff_dca_lbr_parse` reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct DcaExssAsset {
    /// Byte offset of the LBR component inside the EXSS packet.
    pub lbr_offset: i32,
    /// Size of the LBR component in bytes.
    pub lbr_size: i32,
}

/// `LBRChunk` (dca_lbr.c) — a sub-chunk slice into the frame packet.
#[derive(Clone, Copy)]
struct LbrChunk<'a> {
    id: i32,
    data: &'a [u8],
}

impl<'a> LbrChunk<'a> {
    fn empty() -> Self {
        Self {
            id: 0,
            data: &[],
        }
    }
    fn len(&self) -> usize {
        self.data.len()
    }
}

/// Little-endian bit reader wrapper (`BITSTREAM_READER_LE`).
struct LbrGb<'a> {
    gb: GetBitContext<'a>,
}

impl<'a> LbrGb<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(buf),
        }
    }
    #[inline]
    fn get_bits(&mut self, n: i32) -> u32 {
        self.gb.get_bits_le(n)
    }
    #[inline]
    fn get_bits1(&mut self) -> u32 {
        self.gb.get_bits_le(1)
    }
    #[inline]
    fn get_bitsz(&mut self, n: i32) -> u32 {
        if n == 0 {
            0
        } else {
            self.gb.get_bits_le(n)
        }
    }
    #[inline]
    fn get_bits_left(&self) -> i32 {
        self.gb.bits_left()
    }
    #[inline]
    fn skip_bits_long(&mut self, n: i32) {
        self.gb.skip_bits_long(n)
    }
}

/// `parse_vlc` (dca_lbr.c) — free function so the VLC tables (a `static`)
/// never conflict with the `&mut self` state borrow.
fn parse_vlc(gb: &mut LbrGb, vlc: &VlcTable, _nb_bits: i32, max_depth: i32) -> i32 {
    let v = vlc.get_vlc2_le_depth(&mut gb.gb, max_depth);
    if v >= 0 {
        return v;
    }
    // Rare value
    let n = gb.get_bits(3) as i32 + 1;
    gb.get_bits(n) as i32
}

/// The 12 LBR VLC tables (`ff_dca_vlc_*`, dcahuff.c). Built once from the
/// tail of `ff_dca_vlc_src_tables` with `VLC_INIT_LE`, exactly like
/// `LBR_INIT_VLC` in `ff_dca_init_vlcs`.
struct LbrVlcs {
    tnl_grp: [VlcTable; 5],
    tnl_scf: VlcTable,
    damp: VlcTable,
    dph: VlcTable,
    fst_rsd_amp: VlcTable,
    rsd_apprx: VlcTable,
    rsd_amp: VlcTable,
    avg_g3: VlcTable,
    st_grid: VlcTable,
    grid_2: VlcTable,
    grid_3: VlcTable,
    rsd: VlcTable,
}

/// `tnl_grp_sizes` (dcahuff.c).
const TNL_GRP_SIZES: [usize; 5] = [37, 34, 31, 28, 23];

/// `DCA_*_VLC_BITS` (dcahuff.h).
const DCA_TNL_GRP_VLC_BITS: i32 = 9;
const DCA_TNL_SCF_VLC_BITS: i32 = 9;
const DCA_DAMP_VLC_BITS: i32 = 6;
const DCA_DPH_VLC_BITS: i32 = 6;
const DCA_FST_RSD_VLC_BITS: i32 = 9;
const DCA_RSD_APPRX_VLC_BITS: i32 = 5;
const DCA_RSD_AMP_VLC_BITS: i32 = 9;
const DCA_AVG_G3_VLC_BITS: i32 = 9;
const DCA_ST_GRID_VLC_BITS: i32 = 9;
const DCA_GRID_VLC_BITS: i32 = 9;
const DCA_RSD_VLC_BITS: i32 = 6;

impl LbrVlcs {
    fn new() -> Self {
        // The core VLCs consume the first 2709 entries of
        // ff_dca_vlc_src_tables; the LBR tables follow (3043 total).
        const CORE_VLC_ENTRIES: usize = 2709;
        debug_assert_eq!(VLC_SRC_TABLES_TAIL.len(), 334);
        let src = &VLC_SRC_TABLES_TAIL[..];
        let _ = CORE_VLC_ENTRIES;
        let mut off = 0usize;
        let mk = |nb_bits: i32, n: usize, offset: i32, off: &mut usize| {
            let lens: Vec<i8> = src[*off..*off + n].iter().map(|e| e[1] as i8).collect();
            let syms: Vec<u8> = src[*off..*off + n].iter().map(|e| e[0]).collect();
            *off += n;
            ff_vlc_init_from_lengths_flags(
                nb_bits,
                n,
                &lens,
                1,
                Some(VlcData::U8(&syms)),
                1,
                offset,
                VLC_INIT_LE,
            )
            .expect("static LBR VLC tables are valid")
        };
        let mut tnl_grp = Vec::with_capacity(5);
        for i in 0..5 {
            tnl_grp.push(mk(
                DCA_TNL_GRP_VLC_BITS,
                TNL_GRP_SIZES[i],
                -1,
                &mut off,
            ));
        }
        let tnl_scf = mk(DCA_TNL_SCF_VLC_BITS, 20, -1, &mut off);
        let damp = mk(DCA_DAMP_VLC_BITS, 7, -1, &mut off);
        let dph = mk(DCA_DPH_VLC_BITS, 9, -1, &mut off);
        let fst_rsd_amp = mk(DCA_FST_RSD_VLC_BITS, 24, -1, &mut off);
        let rsd_apprx = mk(DCA_RSD_APPRX_VLC_BITS, 6, -1, &mut off);
        let rsd_amp = mk(DCA_RSD_AMP_VLC_BITS, 33, -1, &mut off);
        let avg_g3 = mk(DCA_AVG_G3_VLC_BITS, 18, -1, &mut off);
        let st_grid = mk(DCA_ST_GRID_VLC_BITS, 22, -1, &mut off);
        let grid_2 = mk(DCA_GRID_VLC_BITS, 20, -1, &mut off);
        let grid_3 = mk(DCA_GRID_VLC_BITS, 13, -1, &mut off);
        let rsd = mk(DCA_RSD_VLC_BITS, 9, 0, &mut off);
        debug_assert_eq!(off, src.len());
        Self {
            tnl_grp: tnl_grp.try_into().unwrap(),
            tnl_scf,
            damp,
            dph,
            fst_rsd_amp,
            rsd_apprx,
            rsd_amp,
            avg_g3,
            st_grid,
            grid_2,
            grid_3,
            rsd,
        }
    }
}

fn lbr_vlcs() -> &'static LbrVlcs {
    static VLC: OnceLock<LbrVlcs> = OnceLock::new();
    VLC.get_or_init(LbrVlcs::new)
}

/// `DCALbrTone` (dca_lbr.h).
#[derive(Clone, Copy, Default)]
struct DcaLbrTone {
    x_freq: u8,
    f_delt: u8,
    ph_rot: u8,
    amp: [u8; DCA_LBR_CHANNELS],
    phs: [u8; DCA_LBR_CHANNELS],
}

/// `DCALbrDecoder` (dca_lbr.h).
pub struct DcaLbrDecoder {
    // AVCodecContext fields the C code reads:
    /// `avctx->err_recognition` (default 0).
    pub err_recognition: i32,
    /// `DCAContext.request_channel_layout` (default 0).
    pub request_channel_layout: u32,

    sample_rate: i32,
    ch_mask: i32,
    flags: i32,
    bit_rate_orig: i32,
    bit_rate_scaled: i32,

    nchannels: i32,
    nchannels_total: i32,
    freq_range: i32,
    band_limit: i32,
    limited_rate: i32,
    limited_range: i32,
    res_profile: i32,
    nsubbands: i32,
    g3_avg_only_start_sb: i32,
    min_mono_subband: i32,
    max_mono_subband: i32,

    framenum: i32,
    lbr_rand: i32,
    warned: i32,

    quant_levels: [[u8; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS / 2],
    sb_indices: [u8; DCA_LBR_SUBBANDS],

    sec_ch_sbms: [[u8; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS / 2],
    sec_ch_lrms: [[u8; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS / 2],
    ch_pres: [u32; DCA_LBR_CHANNELS],

    grid_1_scf: [[[u8; 8]; 12]; DCA_LBR_CHANNELS],
    grid_2_scf: [[[u8; 64]; 3]; DCA_LBR_CHANNELS],

    grid_3_avg: [[i8; DCA_LBR_SUBBANDS - 4]; DCA_LBR_CHANNELS],
    grid_3_scf: [[[i8; 8]; DCA_LBR_SUBBANDS - 4]; DCA_LBR_CHANNELS],
    grid_3_pres: [u32; DCA_LBR_CHANNELS],

    high_res_scf: [[[u8; 8]; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS],

    part_stereo: [[[u8; 5]; DCA_LBR_SUBBANDS / 4]; DCA_LBR_CHANNELS],
    part_stereo_pres: u8,

    lpc_coeff: [[[[[f32; 8]; 2]; 3]; DCA_LBR_CHANNELS]; 2],

    sb_scf: [f32; DCA_LBR_SUBBANDS],

    ts_buffer: Vec<f32>,

    history: [[f32; DCA_LBR_SUBBANDS * 4]; DCA_LBR_CHANNELS],
    window: [f32; DCA_LBR_SUBBANDS * 4],

    lfe_data: [f32; 64],
    lfe_history: [[f32; 2]; 5],
    lfe_scale: f32,

    tonal_scf: [u8; 6],
    tonal_bounds: [[[u16; 2]; 32]; 5],
    tones: [DcaLbrTone; DCA_LBR_TONES],
    ntones: i32,

    imdct: Option<TxHandle<f32>>,
}

impl Default for DcaLbrDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DcaLbrDecoder {
    /// `ff_dca_lbr_init` (dca_lbr.c).
    #[must_use]
    pub fn new() -> Self {
        Self {
            err_recognition: 0,
            request_channel_layout: 0,
            sample_rate: 0,
            ch_mask: 0,
            flags: 0,
            bit_rate_orig: 0,
            bit_rate_scaled: 0,
            nchannels: 0,
            nchannels_total: 0,
            freq_range: 0,
            band_limit: 0,
            limited_rate: 0,
            limited_range: 0,
            res_profile: 0,
            nsubbands: 0,
            g3_avg_only_start_sb: 0,
            min_mono_subband: 0,
            max_mono_subband: 0,
            framenum: 0,
            lbr_rand: 1,
            warned: 0,
            quant_levels: [[0; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS / 2],
            sb_indices: [0; DCA_LBR_SUBBANDS],
            sec_ch_sbms: [[0; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS / 2],
            sec_ch_lrms: [[0; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS / 2],
            ch_pres: [0; DCA_LBR_CHANNELS],
            grid_1_scf: [[[0; 8]; 12]; DCA_LBR_CHANNELS],
            grid_2_scf: [[[0; 64]; 3]; DCA_LBR_CHANNELS],
            grid_3_avg: [[0; DCA_LBR_SUBBANDS - 4]; DCA_LBR_CHANNELS],
            grid_3_scf: [[[0; 8]; DCA_LBR_SUBBANDS - 4]; DCA_LBR_CHANNELS],
            grid_3_pres: [0; DCA_LBR_CHANNELS],
            high_res_scf: [[[0; 8]; DCA_LBR_SUBBANDS]; DCA_LBR_CHANNELS],
            part_stereo: [[[0; 5]; DCA_LBR_SUBBANDS / 4]; DCA_LBR_CHANNELS],
            part_stereo_pres: 0,
            lpc_coeff: [[[[[0.0; 8]; 2]; 3]; DCA_LBR_CHANNELS]; 2],
            sb_scf: [0.0; DCA_LBR_SUBBANDS],
            ts_buffer: Vec::new(),
            history: [[0.0; DCA_LBR_SUBBANDS * 4]; DCA_LBR_CHANNELS],
            window: [0.0; DCA_LBR_SUBBANDS * 4],
            lfe_data: [0.0; 64],
            lfe_history: [[0.0; 2]; 5],
            lfe_scale: 0.0,
            tonal_scf: [0; 6],
            tonal_bounds: [[[0; 2]; 32]; 5],
            tones: [DcaLbrTone::default(); DCA_LBR_TONES],
            ntones: 0,
            imdct: None,
        }
    }

    /// `s->sample_rate` (0 until a DECODER_INIT header is parsed).
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Byte offset of the (ch, sb) time-sample block in `ts_buffer`.
    /// The C layout is `ts_buffer + DCA_LBR_TIME_HISTORY + idx * nchsamples`.
    fn ts_off(&self, ch: usize, sb: usize) -> usize {
        DCA_LBR_TIME_HISTORY + (ch * self.nsubbands as usize + sb) * LBR_NCHSAMPLES
    }

    /// `alloc_sample_buffer` (dca_lbr.c).
    fn alloc_sample_buffer(&mut self) -> i32 {
        let nchsamples = LBR_NCHSAMPLES;
        let nsamples = nchsamples * self.nchannels as usize * self.nsubbands as usize;
        self.ts_buffer = vec![0.0f32; nsamples];
        0
    }

    /// `ff_dca_lbr_flush` (dca_lbr.c).
    pub fn flush(&mut self) {
        if self.sample_rate == 0 {
            return;
        }
        // Clear history
        for ps in self.part_stereo.iter_mut() {
            for row in ps.iter_mut() {
                row.fill(16);
            }
        }
        for f in self.lpc_coeff.iter_mut() {
            for ch in f.iter_mut() {
                for sb in ch.iter_mut() {
                    for set in sb.iter_mut() {
                        set.fill(0.0);
                    }
                }
            }
        }
        for h in self.history.iter_mut() {
            h.fill(0.0);
        }
        for tb in self.tonal_bounds.iter_mut() {
            for sf in tb.iter_mut() {
                sf.fill(0);
            }
        }
        for h in self.lfe_history.iter_mut() {
            h.fill(0.0);
        }
        self.framenum = 0;
        self.ntones = 0;

        for ch in 0..self.nchannels as usize {
            for sb in 0..self.nsubbands as usize {
                let off = self.ts_off(ch, sb);
                self.ts_buffer[off - DCA_LBR_TIME_HISTORY..off].fill(0.0);
            }
        }
    }

    /// `parse_lfe_24` (dca_lbr.c).
    fn parse_lfe_24(&mut self, gb: &mut LbrGb) -> i32 {
        let step_max = (LFE_STEP_SIZE_24.len() - 1) as i32;
        let ps = gb.get_bits(24);
        let si = ps >> 23;
        let x = ps & 0x7fffff;
        let v = ((x as i32) ^ -(si as i32)).wrapping_add(si as i32);
        let mut value = v as f32 * (1.0f32 / 0x7fffff as f32);

        let mut step_i = gb.get_bits(8) as i32;
        if step_i > step_max {
            return AVERROR_INVALIDDATA;
        }
        let mut step = LFE_STEP_SIZE_24[step_i as usize];

        for i in 0..64 {
            let code = gb.get_bits(6);
            let mut delta = step * 0.03125f32;
            if code & 16 != 0 {
                delta += step;
            }
            if code & 8 != 0 {
                delta += step * 0.5f32;
            }
            if code & 4 != 0 {
                delta += step * 0.25f32;
            }
            if code & 2 != 0 {
                delta += step * 0.125f32;
            }
            if code & 1 != 0 {
                delta += step * 0.0625f32;
            }

            if code & 32 != 0 {
                value -= delta;
                if value < -3.0f32 {
                    value = -3.0f32;
                }
            } else {
                value += delta;
                if value > 3.0f32 {
                    value = 3.0f32;
                }
            }

            step_i += LFE_DELTA_INDEX_24[(code & 31) as usize] as i32;
            step_i = av_clip(step_i, 0, step_max);
            step = LFE_STEP_SIZE_24[step_i as usize];
            self.lfe_data[i] = value * self.lfe_scale;
        }
        0
    }

    /// `parse_lfe_16` (dca_lbr.c).
    fn parse_lfe_16(&mut self, gb: &mut LbrGb) -> i32 {
        let step_max = (LFE_STEP_SIZE_16.len() - 1) as i32;
        let ps = gb.get_bits(16);
        let si = ps >> 15;
        let x = ps & 0x7fff;
        let v = ((x as i32) ^ -(si as i32)).wrapping_add(si as i32);
        let mut value = v as f32 * (1.0f32 / 0x7fff as f32);

        let mut step_i = gb.get_bits(8) as i32;
        if step_i > step_max {
            return AVERROR_INVALIDDATA;
        }
        let mut step = LFE_STEP_SIZE_16[step_i as usize];

        for i in 0..64 {
            let code = gb.get_bits(4);
            let mut delta = step * 0.125f32;
            if code & 4 != 0 {
                delta += step;
            }
            if code & 2 != 0 {
                delta += step * 0.5f32;
            }
            if code & 1 != 0 {
                delta += step * 0.25f32;
            }

            if code & 8 != 0 {
                value -= delta;
                if value < -3.0f32 {
                    value = -3.0f32;
                }
            } else {
                value += delta;
                if value > 3.0f32 {
                    value = 3.0f32;
                }
            }

            step_i += LFE_DELTA_INDEX_16[(code & 7) as usize] as i32;
            step_i = av_clip(step_i, 0, step_max);
            step = LFE_STEP_SIZE_16[step_i as usize];
            self.lfe_data[i] = value * self.lfe_scale;
        }
        0
    }

    /// `parse_lfe_chunk` (dca_lbr.c).
    fn parse_lfe_chunk(&mut self, chunk: &LbrChunk) -> i32 {
        if self.flags & lbr_flag::LBR_FLAG_LFE_PRESENT == 0 {
            return 0;
        }
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);
        // Determine bit depth from chunk size
        if chunk.len() >= 52 {
            return self.parse_lfe_24(&mut gb);
        }
        if chunk.len() >= 35 {
            return self.parse_lfe_16(&mut gb);
        }
        AVERROR_INVALIDDATA
    }

    /// `parse_tonal` (dca_lbr.c).
    fn parse_tonal(&mut self, gb: &mut LbrGb, group: usize) -> i32 {
        let vlcs = lbr_vlcs();
        let mut amp = [0u32; DCA_LBR_CHANNELS_TOTAL];
        let mut phs = [0u32; DCA_LBR_CHANNELS_TOTAL];
        let ch_nbits = av_ceil_log2(self.nchannels_total);
        // C declares `unsigned int diff` uninitialized; it is assigned by the
        // first parse_vlc before the loop increment reads it.
        let mut diff: u32;
        let mut sf: i32 = 0;

        // Parse subframes for this group
        while sf < (1 << group) {
            let sf_idx = (((self.framenum << group) + sf) & 31) as usize;
            self.tonal_bounds[group][sf_idx][0] = self.ntones as u16;

            // Parse tones for this subframe
            let mut freq: i32 = 1;
            loop {
                if gb.get_bits_left() < 1 {
                    return AVERROR_INVALIDDATA;
                }
                diff = parse_vlc(gb, &vlcs.tnl_grp[group], DCA_TNL_GRP_VLC_BITS, 2) as u32;
                if diff as usize >= FST_AMP.len() {
                    return AVERROR_INVALIDDATA;
                }
                diff = gb.get_bitsz((diff >> 2) as i32) + FST_AMP[diff as usize] as u32;
                if diff <= 1 {
                    break; // End of subframe
                }
                freq += diff as i32 - 2;
                if (freq >> (5 - group as i32)) > self.nsubbands * 4 - 6 {
                    return AVERROR_INVALIDDATA;
                }

                // Main channel
                let main_ch = gb.get_bitsz(ch_nbits) as usize;
                let main_amp = parse_vlc(gb, &vlcs.tnl_scf, DCA_TNL_SCF_VLC_BITS, 2)
                    .wrapping_add(self.tonal_scf[FREQ_TO_SB[(freq >> (7 - group as i32)) as usize] as usize] as i32)
                    .wrapping_add(self.limited_range)
                    .wrapping_sub(2) as u32;
                amp[main_ch] = if main_amp < AMP_MAX as u32 {
                    main_amp
                } else {
                    0
                };
                phs[main_ch] = gb.get_bits(3);

                // Secondary channels
                for ch in 0..self.nchannels_total as usize {
                    if ch == main_ch {
                        continue;
                    }
                    if gb.get_bits1() != 0 {
                        amp[ch] = amp[main_ch]
                            .wrapping_sub(parse_vlc(gb, &vlcs.damp, DCA_DAMP_VLC_BITS, 1) as u32);
                        phs[ch] = phs[main_ch]
                            .wrapping_sub(parse_vlc(gb, &vlcs.dph, DCA_DPH_VLC_BITS, 1) as u32);
                    } else {
                        amp[ch] = 0;
                        phs[ch] = 0;
                    }
                }

                if amp[main_ch] != 0 {
                    // Allocate new tone
                    let nt = self.ntones as usize;
                    let t = &mut self.tones[nt];
                    self.ntones = (self.ntones + 1) & (DCA_LBR_TONES as i32 - 1);

                    t.x_freq = (freq >> (5 - group as i32)) as u8;
                    t.f_delt = ((freq & ((1 << (5 - group as i32)) - 1)) << group) as u8;
                    t.ph_rot = (256 - (t.x_freq & 1) as i32 * 128 - t.f_delt as i32 * 4) as u8;

                    // NB: Rust `<<` binds looser than `-`; the C parentheses
                    // around `(t->ph_rot << (5 - group))` are required.
                    let shift = PH0_SHIFT[((t.x_freq & 3) * 2 + (freq & 1) as u8) as usize] as i32
                        - (((t.ph_rot as i32) << (5 - group as i32)) - t.ph_rot as i32);

                    for ch in 0..self.nchannels as usize {
                        t.amp[ch] = if amp[ch] < AMP_MAX as u32 {
                            amp[ch] as u8
                        } else {
                            0
                        };
                        t.phs[ch] = (128i64 - phs[ch] as i64 * 32 + shift as i64) as u8;
                    }
                }

                // C `for (freq = 1;; freq++)` increment.
                freq += 1;
            }

            self.tonal_bounds[group][sf_idx][1] = self.ntones as u16;
            sf += if diff != 0 { 8 } else { 1 };
        }
        0
    }

    /// `parse_tonal_chunk` (dca_lbr.c).
    fn parse_tonal_chunk(&mut self, chunk: &LbrChunk) -> i32 {
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);

        // Scale factors
        if chunk.id == lbr_chunk::LBR_CHUNK_SCF || chunk.id == lbr_chunk::LBR_CHUNK_TONAL_SCF {
            if gb.get_bits_left() < 36 {
                return AVERROR_INVALIDDATA;
            }
            for sb in 0..6 {
                self.tonal_scf[sb] = gb.get_bits(6) as u8;
            }
        }

        // Tonal groups
        if chunk.id == lbr_chunk::LBR_CHUNK_TONAL || chunk.id == lbr_chunk::LBR_CHUNK_TONAL_SCF {
            for group in 0..5 {
                let ret = self.parse_tonal(&mut gb, group);
                if ret < 0 {
                    return ret;
                }
            }
        }
        0
    }

    /// `parse_tonal_group` (dca_lbr.c).
    fn parse_tonal_group(&mut self, chunk: &LbrChunk) -> i32 {
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);
        self.parse_tonal(&mut gb, chunk.id as usize)
    }

    /// `ensure_bits` (dca_lbr.c).
    fn ensure_bits(gb: &mut LbrGb, n: i32) -> i32 {
        let left = gb.get_bits_left();
        if left < 0 {
            return AVERROR_INVALIDDATA;
        }
        if left < n {
            gb.skip_bits_long(left);
            return 1;
        }
        0
    }

    /// `parse_scale_factors` (dca_lbr.c). Free function (no `self` state).
    fn parse_scale_factors(gb: &mut LbrGb, scf: &mut [u8; 8]) -> i32 {
        let vlcs = lbr_vlcs();
        let mut sf: i32 = 0;
        let mut prev: i32;
        let mut next: i32 = 0;
        let mut dist: i32;

        // Truncated scale factors remain zero
        if Self::ensure_bits(gb, 20) != 0 {
            return 0;
        }

        // Initial scale factor
        prev = parse_vlc(gb, &vlcs.fst_rsd_amp, DCA_FST_RSD_VLC_BITS, 2);

        while sf < 7 {
            scf[sf as usize] = prev as u8; // Store previous value

            if Self::ensure_bits(gb, 20) != 0 {
                return 0;
            }

            // Interpolation distance
            dist = parse_vlc(gb, &vlcs.rsd_apprx, DCA_RSD_APPRX_VLC_BITS, 1) + 1;
            if dist > 7 - sf {
                return AVERROR_INVALIDDATA;
            }

            if Self::ensure_bits(gb, 20) != 0 {
                return 0;
            }

            // Final interpolation point
            next = parse_vlc(gb, &vlcs.rsd_amp, DCA_RSD_AMP_VLC_BITS, 2);

            if next & 1 != 0 {
                next = prev + ((next + 1) >> 1);
            } else {
                next = prev - (next >> 1);
            }

            // Interpolate
            match dist {
                2 => {
                    if next > prev {
                        scf[(sf + 1) as usize] = (prev + ((next - prev) >> 1)) as u8;
                    } else {
                        scf[(sf + 1) as usize] = (prev - ((prev - next) >> 1)) as u8;
                    }
                }
                4 => {
                    if next > prev {
                        scf[(sf + 1) as usize] = (prev + ((next - prev) >> 2)) as u8;
                        scf[(sf + 2) as usize] = (prev + ((next - prev) >> 1)) as u8;
                        scf[(sf + 3) as usize] = (prev + (((next - prev) * 3) >> 2)) as u8;
                    } else {
                        scf[(sf + 1) as usize] = (prev - ((prev - next) >> 2)) as u8;
                        scf[(sf + 2) as usize] = (prev - ((prev - next) >> 1)) as u8;
                        scf[(sf + 3) as usize] = (prev - (((prev - next) * 3) >> 2)) as u8;
                    }
                }
                _ => {
                    for i in 1..dist {
                        scf[(sf + i) as usize] = (prev + (next - prev) * i / dist) as u8;
                    }
                }
            }

            prev = next;
            sf += dist;
        }

        scf[sf as usize] = next as u8; // Store final value
        0
    }

    /// `parse_st_code` (dca_lbr.c). Free function (no `self` state).
    fn parse_st_code(gb: &mut LbrGb, min_v: i32) -> i32 {
        let vlcs = lbr_vlcs();
        let mut v = (parse_vlc(gb, &vlcs.st_grid, DCA_ST_GRID_VLC_BITS, 2) + min_v) as u32;
        if v & 1 != 0 {
            v = 16 + (v >> 1);
        } else {
            v = 16 - (v >> 1);
        }
        if v >= ST_COEFF.len() as u32 {
            v = 16;
        }
        v as i32
    }

    /// `parse_grid_1_chunk` (dca_lbr.c).
    fn parse_grid_1_chunk(&mut self, chunk: &LbrChunk, ch1: usize, ch2: usize) -> i32 {
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);
        let vlcs = lbr_vlcs();

        // Scale factors
        let nsubbands = SCF_TO_GRID_1[(self.nsubbands - 1) as usize] as i32 + 1;
        for sb in 2..nsubbands as usize {
            let ret = Self::parse_scale_factors(&mut gb, &mut self.grid_1_scf[ch1][sb]);
            if ret < 0 {
                return ret;
            }
            if ch1 != ch2 && GRID_1_TO_SCF[sb] < self.min_mono_subband as u8 {
                let ret = Self::parse_scale_factors(&mut gb, &mut self.grid_1_scf[ch2][sb]);
                if ret < 0 {
                    return ret;
                }
            }
        }

        if gb.get_bits_left() < 1 {
            return 0; // Should not happen, but a sample exists that proves otherwise
        }

        // Average values for third grid
        for sb in 0..(self.nsubbands - 4) as usize {
            self.grid_3_avg[ch1][sb] =
                (parse_vlc(&mut gb, &vlcs.avg_g3, DCA_AVG_G3_VLC_BITS, 2) - 16) as i8;
            if ch1 != ch2 {
                if sb + 4 < self.min_mono_subband as usize {
                    self.grid_3_avg[ch2][sb] =
                        (parse_vlc(&mut gb, &vlcs.avg_g3, DCA_AVG_G3_VLC_BITS, 2) - 16) as i8;
                } else {
                    self.grid_3_avg[ch2][sb] = self.grid_3_avg[ch1][sb];
                }
            }
        }

        if gb.get_bits_left() < 0 {
            return AVERROR_INVALIDDATA;
        }

        // Stereo image for partial mono mode
        if ch1 != ch2 {
            let mut min_v = [0i32; 2];

            if Self::ensure_bits(&mut gb, 8) != 0 {
                return 0;
            }

            min_v[0] = gb.get_bits(4) as i32;
            min_v[1] = gb.get_bits(4) as i32;

            let nsubbands = (self.nsubbands - self.min_mono_subband + 3) / 4;
            for sb in 0..nsubbands as usize {
                for ch in ch1..=ch2 {
                    for sf in 1..=4 {
                        self.part_stereo[ch][sb][sf] =
                            Self::parse_st_code(&mut gb, min_v[ch - ch1]) as u8;
                    }
                }
            }

            if gb.get_bits_left() >= 0 {
                self.part_stereo_pres |= 1 << ch1;
            }
        }

        // Low resolution spatial information is not decoded
        0
    }

    /// `parse_grid_1_sec_ch` (dca_lbr.c).
    fn parse_grid_1_sec_ch(&mut self, gb: &mut LbrGb, ch2: usize) -> i32 {
        let vlcs = lbr_vlcs();
        // Scale factors
        let nsubbands = SCF_TO_GRID_1[(self.nsubbands - 1) as usize] as i32 + 1;
        for sb in 2..nsubbands as usize {
            if GRID_1_TO_SCF[sb] >= self.min_mono_subband as u8 {
                let ret = Self::parse_scale_factors(gb, &mut self.grid_1_scf[ch2][sb]);
                if ret < 0 {
                    return ret;
                }
            }
        }

        // Average values for third grid
        for sb in 0..(self.nsubbands - 4) as usize {
            if sb + 4 >= self.min_mono_subband as usize {
                if Self::ensure_bits(gb, 20) != 0 {
                    return 0;
                }
                self.grid_3_avg[ch2][sb] =
                    (parse_vlc(gb, &vlcs.avg_g3, DCA_AVG_G3_VLC_BITS, 2) - 16) as i8;
            }
        }
        0
    }

    /// `parse_grid_3` (dca_lbr.c).
    fn parse_grid_3(&mut self, gb: &mut LbrGb, ch1: usize, ch2: usize, sb: usize, flag: bool) {
        let vlcs = lbr_vlcs();
        for ch in ch1..=ch2 {
            if (ch != ch1 && sb + 4 >= self.min_mono_subband as usize) != flag {
                continue;
            }
            if self.grid_3_pres[ch] & (1u32 << sb) != 0 {
                continue; // Already parsed
            }
            for i in 0..8 {
                if Self::ensure_bits(gb, 20) != 0 {
                    return;
                }
                self.grid_3_scf[ch][sb][i] =
                    (parse_vlc(gb, &vlcs.grid_3, DCA_GRID_VLC_BITS, 2) - 16) as i8;
            }
            // Flag scale factors for this subband parsed
            self.grid_3_pres[ch] |= 1u32 << sb;
        }
    }

    /// `lbr_rand` (dca_lbr.c) — free function so the caller can hold a
    /// mutable slice into `ts_buffer` while advancing the seed.
    fn lbr_rand(rand: &mut i32, sb_scf: f32) -> f32 {
        *rand = (1103515245u32.wrapping_mul(*rand as u32).wrapping_add(12345)) as i32;
        *rand as f32 * sb_scf
    }

    /// `parse_ch` (dca_lbr.c).
    fn parse_ch(&mut self, gb: &mut LbrGb, ch: usize, sb: usize, quant_level: i32, flag: bool) {
        let off = self.ts_off(ch, sb);
        let mut i: i32;
        let mut code: u32;
        let nblocks: i32;
        let coding_method: u32;

        if Self::ensure_bits(gb, 20) != 0 {
            return; // Too few bits left
        }

        coding_method = gb.get_bits1();

        let scf = self.sb_scf[sb];
        let mut rand = self.lbr_rand;
        let buf = &mut self.ts_buffer[off..off + DCA_LBR_TIME_SAMPLES];

        match quant_level {
            1 => {
                nblocks = (gb.get_bits_left() / 8).min(DCA_LBR_TIME_SAMPLES as i32 / 8);
                for b in 0..nblocks {
                    code = gb.get_bits(8);
                    for jj in 0..8 {
                        buf[(b * 8 + jj) as usize] = RSD_LEVEL_2A[((code >> jj) & 1) as usize];
                    }
                }
                i = nblocks * 8;
            }
            2 => {
                if coding_method != 0 {
                    i = 0;
                    while i < DCA_LBR_TIME_SAMPLES as i32 && gb.get_bits_left() >= 2 {
                        if gb.get_bits1() != 0 {
                            buf[i as usize] = RSD_LEVEL_2B[gb.get_bits1() as usize];
                        } else {
                            buf[i as usize] = 0.0;
                        }
                        i += 1;
                    }
                } else {
                    nblocks = (gb.get_bits_left() / 8).min((DCA_LBR_TIME_SAMPLES as i32 + 4) / 5);
                    for b in 0..nblocks {
                        code = RSD_PACK_5_IN_8[gb.get_bits(8) as usize] as u32;
                        for jj in 0..5 {
                            buf[(b * 5 + jj) as usize] =
                                RSD_LEVEL_3[((code >> (jj * 2)) & 3) as usize];
                        }
                    }
                    i = nblocks * 5;
                }
            }
            3 => {
                nblocks = (gb.get_bits_left() / 7).min((DCA_LBR_TIME_SAMPLES as i32 + 2) / 3);
                for b in 0..nblocks {
                    code = gb.get_bits(7);
                    for jj in 0..3 {
                        buf[(b * 3 + jj) as usize] =
                            RSD_LEVEL_5[RSD_PACK_3_IN_7[code as usize][jj as usize] as usize];
                    }
                }
                i = nblocks * 3;
            }
            4 => {
                i = 0;
                while i < DCA_LBR_TIME_SAMPLES as i32 && gb.get_bits_left() >= 6 {
                    let v = lbr_vlcs().rsd.get_vlc2_le_depth(&mut gb.gb, 1);
                    // C reads ff_dca_rsd_level_8[-1] (UB) on an invalid code;
                    // clamp to keep the safe port panic-free on garbage.
                    buf[i as usize] = RSD_LEVEL_8[v.max(0) as usize];
                    i += 1;
                }
            }
            5 => {
                nblocks = (gb.get_bits_left() / 4).min(DCA_LBR_TIME_SAMPLES as i32);
                for b in 0..nblocks {
                    buf[b as usize] = RSD_LEVEL_16[gb.get_bits(4) as usize];
                }
                i = nblocks;
            }
            _ => {
                // av_assert0(0)
                self.lbr_rand = rand;
                return;
            }
        }

        if flag && gb.get_bits_left() < 20 {
            self.lbr_rand = rand;
            return; // Skip incomplete mono subband
        }

        for k in i..DCA_LBR_TIME_SAMPLES as i32 {
            buf[k as usize] = Self::lbr_rand(&mut rand, scf);
        }
        self.lbr_rand = rand;

        self.ch_pres[ch] |= 1u32 << sb;
    }

    /// `parse_ts` (dca_lbr.c).
    fn parse_ts(
        &mut self,
        gb: &mut LbrGb,
        ch1: usize,
        ch2: usize,
        start_sb: i32,
        end_sb: i32,
        flag: bool,
    ) -> i32 {
        for sb in start_sb..end_sb {
            // Subband number before reordering
            let sb_reorder: i32;
            if sb < 6 {
                sb_reorder = sb;
            } else if flag && sb < self.max_mono_subband {
                sb_reorder = self.sb_indices[sb as usize] as i32;
            } else {
                if Self::ensure_bits(gb, 28) != 0 {
                    break;
                }
                let mut v = gb.get_bits(self.limited_range + 3) as i32;
                if v < 6 {
                    v = 6;
                }
                self.sb_indices[sb as usize] = v as u8;
                sb_reorder = v;
            }
            if sb_reorder >= self.nsubbands {
                return AVERROR_INVALIDDATA;
            }

            // Third grid scale factors
            if sb == 12 {
                let n = self.g3_avg_only_start_sb - 4;
                for sb_g3 in 0..n {
                    self.parse_grid_3(gb, ch1, ch2, sb_g3 as usize, flag);
                }
            } else if sb < 12 && sb_reorder >= 4 {
                self.parse_grid_3(gb, ch1, ch2, (sb_reorder - 4) as usize, flag);
            }

            // Secondary channel flags
            if ch1 != ch2 {
                if Self::ensure_bits(gb, 20) != 0 {
                    break;
                }
                if !flag || sb_reorder >= self.max_mono_subband {
                    self.sec_ch_sbms[ch1 / 2][sb_reorder as usize] = gb.get_bits(8) as u8;
                }
                if flag && sb_reorder >= self.min_mono_subband {
                    self.sec_ch_lrms[ch1 / 2][sb_reorder as usize] = gb.get_bits(8) as u8;
                }
            }

            let quant_level = self.quant_levels[ch1 / 2][sb as usize];
            if quant_level == 0 {
                return AVERROR_INVALIDDATA;
            }

            // Time samples for one or both channels
            if sb < self.max_mono_subband && sb_reorder >= self.min_mono_subband {
                if !flag {
                    self.parse_ch(gb, ch1, sb_reorder as usize, quant_level as i32, false);
                } else if ch1 != ch2 {
                    self.parse_ch(gb, ch2, sb_reorder as usize, quant_level as i32, true);
                }
            } else {
                self.parse_ch(gb, ch1, sb_reorder as usize, quant_level as i32, false);
                if ch1 != ch2 {
                    self.parse_ch(gb, ch2, sb_reorder as usize, quant_level as i32, false);
                }
            }
        }
        0
    }

    /// `convert_lpc` (dca_lbr.c).
    fn convert_lpc(coeff: &mut [f32; 8], codes: &[i32; 8]) {
        for i in 0..8 {
            let rc = LPC_TAB[codes[i] as usize];
            for j in 0..(i + 1) / 2 {
                let tmp1 = coeff[j];
                let tmp2 = coeff[i - j - 1];
                coeff[j] = tmp1 + rc * tmp2;
                coeff[i - j - 1] = tmp2 + rc * tmp1;
            }
            coeff[i] = rc;
        }
    }

    /// `parse_lpc` (dca_lbr.c).
    fn parse_lpc(&mut self, gb: &mut LbrGb, ch1: usize, ch2: usize, start_sb: i32, end_sb: i32) -> i32 {
        let f = (self.framenum & 1) as usize;
        let mut codes = [0i32; 16];

        // First two subbands have two sets of coefficients, third subband has one
        for sb in start_sb..end_sb {
            let ncodes = 8 * (1 + i32::from(sb < 2));
            for ch in ch1..=ch2 {
                if Self::ensure_bits(gb, 4 * ncodes) != 0 {
                    return 0;
                }
                for i in 0..ncodes as usize {
                    codes[i] = gb.get_bits(4) as i32;
                }
                for i in 0..(ncodes / 8) as usize {
                    let mut c = [0.0f32; 8];
                    let mut cc = [0i32; 8];
                    cc.copy_from_slice(&codes[i * 8..i * 8 + 8]);
                    Self::convert_lpc(&mut c, &cc);
                    self.lpc_coeff[f][ch][sb as usize][i] = c;
                }
            }
        }
        0
    }

    /// `parse_high_res_grid` (dca_lbr.c).
    fn parse_high_res_grid(&mut self, chunk: &LbrChunk, ch1: usize, ch2: usize) -> i32 {
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);
        let mut quant_levels = [0i32; DCA_LBR_SUBBANDS];

        // Quantizer profile
        let profile = gb.get_bits(8);
        // Overall level
        let ol = (profile >> 3) & 7;
        // Steepness
        let st = profile >> 6;
        // Max energy subband
        let max_sb = profile & 7;

        // Calculate quantization levels
        for sb in 0..self.nsubbands as usize {
            let f = sb as i32 * self.limited_rate / self.nsubbands;
            let a = 18000 / (12 * f / 1000 + 100 + 40 * st as i32) + 20 * ol as i32;
            quant_levels[sb] = if a <= 95 {
                1
            } else if a <= 140 {
                2
            } else if a <= 180 {
                3
            } else if a <= 230 {
                4
            } else {
                5
            };
        }

        // Reorder quantization levels for lower subbands
        for sb in 0..8 {
            self.quant_levels[ch1 / 2][sb] =
                quant_levels[SB_REORDER[max_sb as usize][sb] as usize] as u8;
        }
        for sb in 8..self.nsubbands as usize {
            self.quant_levels[ch1 / 2][sb] = quant_levels[sb] as u8;
        }

        // LPC for the first two subbands
        let ret = self.parse_lpc(&mut gb, ch1, ch2, 0, 2);
        if ret < 0 {
            return ret;
        }

        // Time-samples for the first two subbands of main channel
        let ret = self.parse_ts(&mut gb, ch1, ch2, 0, 2, false);
        if ret < 0 {
            return ret;
        }

        // First two bands of the first grid
        for sb in 0..2 {
            for ch in ch1..=ch2 {
                let ret = Self::parse_scale_factors(&mut gb, &mut self.grid_1_scf[ch][sb]);
                if ret < 0 {
                    return ret;
                }
            }
        }
        0
    }

    /// `parse_grid_2` (dca_lbr.c).
    fn parse_grid_2(
        &mut self,
        gb: &mut LbrGb,
        ch1: usize,
        ch2: usize,
        start_sb: i32,
        end_sb: i32,
        flag: bool,
    ) -> i32 {
        let vlcs = lbr_vlcs();
        let nsubbands = SCF_TO_GRID_2[(self.nsubbands - 1) as usize] as i32 + 1;
        let mut end_sb = end_sb;
        if end_sb > nsubbands {
            end_sb = nsubbands;
        }

        for sb in start_sb..end_sb {
            for ch in ch1..=ch2 {
                if (ch != ch1 && GRID_2_TO_SCF[sb as usize] >= self.min_mono_subband as u8) != flag
                {
                    if !flag {
                        let src = self.grid_2_scf[ch1][sb as usize];
                        self.grid_2_scf[ch][sb as usize].copy_from_slice(&src);
                    }
                    continue;
                }

                let g2_scf = &mut self.grid_2_scf[ch][sb as usize];

                // Scale factors in groups of 8
                let mut i = 0;
                while i < 8 {
                    if gb.get_bits_left() < 1 {
                        g2_scf[i * 8..].fill(0);
                        break;
                    }
                    // Bit indicating if whole group has zero values
                    if gb.get_bits1() != 0 {
                        for j in 0..8 {
                            if Self::ensure_bits(gb, 20) != 0 {
                                break;
                            }
                            g2_scf[i * 8 + j] =
                                parse_vlc(gb, &vlcs.grid_2, DCA_GRID_VLC_BITS, 2) as u8;
                        }
                    } else {
                        g2_scf[i * 8..i * 8 + 8].fill(0);
                    }
                    i += 1;
                }
            }
        }
        0
    }

    /// `parse_ts1_chunk` (dca_lbr.c).
    fn parse_ts1_chunk(&mut self, chunk: &LbrChunk, ch1: usize, ch2: usize) -> i32 {
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);
        let ret = self.parse_lpc(&mut gb, ch1, ch2, 2, 3);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_ts(&mut gb, ch1, ch2, 2, 4, false);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_grid_2(&mut gb, ch1, ch2, 0, 1, false);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_ts(&mut gb, ch1, ch2, 4, 6, false);
        if ret < 0 {
            return ret;
        }
        0
    }

    /// `parse_ts2_chunk` (dca_lbr.c).
    fn parse_ts2_chunk(&mut self, chunk: &LbrChunk, ch1: usize, ch2: usize) -> i32 {
        if chunk.len() == 0 {
            return 0;
        }
        let mut gb = LbrGb::new(chunk.data);
        let ret = self.parse_grid_2(&mut gb, ch1, ch2, 1, 3, false);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_ts(&mut gb, ch1, ch2, 6, self.max_mono_subband, false);
        if ret < 0 {
            return ret;
        }
        if ch1 != ch2 {
            let ret = self.parse_grid_1_sec_ch(&mut gb, ch2);
            if ret < 0 {
                return ret;
            }
            let ret = self.parse_grid_2(&mut gb, ch1, ch2, 0, 3, true);
            if ret < 0 {
                return ret;
            }
        }
        let ret = self.parse_ts(
            &mut gb,
            ch1,
            ch2,
            self.min_mono_subband,
            self.nsubbands,
            true,
        );
        if ret < 0 {
            return ret;
        }
        0
    }

    /// `init_sample_rate` (dca_lbr.c).
    fn init_sample_rate(&mut self) -> i32 {
        let scale = (-1.0f64 / (1i32 << 17) as f64)
            * ((1i32 << (2 - self.limited_range)) as f64).sqrt();
        let scale_t = scale as f32;
        let n = 1usize << (self.freq_range + 5);
        self.imdct = Some(
            av_tx_init::<f32>(TxKind::Mdct, true, n as i32, Some(scale_t as f64), AV_TX_FULL_IMDCT)
                .expect("MDCT init"),
        );

        for i in 0..(32 << self.freq_range) as usize {
            self.window[i] = LONG_WINDOW[i << (2 - self.freq_range) as usize];
        }

        let br_per_ch = self.bit_rate_scaled / self.nchannels_total;
        let mut scale = if br_per_ch < 14000 {
            0.85
        } else if br_per_ch < 32000 {
            (br_per_ch - 14000) as f64 * (1.0 / 120000.0) + 0.85
        } else {
            1.0
        };
        scale *= 1.0 / i32::MAX as f64;

        for i in 0..self.nsubbands as usize {
            self.sb_scf[i] = if i < 2 {
                0.0
            } else if i < 5 {
                ((i as f64 - 1.0) * 0.25 * 0.785 * scale) as f32
            } else {
                (0.785 * scale) as f32
            };
        }

        self.lfe_scale = ((16 << self.freq_range) as f64 * 0.0000078265894) as f32;
        0
    }

    /// `parse_decoder_init` (dca_lbr.c). `cur` is positioned after the
    /// header-type byte.
    fn parse_decoder_init(&mut self, cur: &mut ByteCursor) -> i32 {
        let old_rate = self.sample_rate;
        let old_band_limit = self.band_limit;
        let old_nchannels = self.nchannels;

        // Sample rate of LBR audio
        let sr_code = cur.get_byte() as i32;
        if sr_code >= FF_DCA_SAMPLING_FREQS.len() as i32 {
            return AVERROR_INVALIDDATA;
        }
        self.sample_rate = FF_DCA_SAMPLING_FREQS[sr_code as usize] as i32;
        if self.sample_rate > 48000 {
            return AVERROR_PATCHWELCOME;
        }

        // LBR speaker mask
        self.ch_mask = cur.get_le16() as i32;
        if self.ch_mask & 0x7 == 0 {
            return AVERROR_PATCHWELCOME;
        }
        if self.ch_mask & 0xfff0 != 0 && self.warned & 1 == 0 {
            self.warned |= 1;
        }

        // LBR bitstream version
        let version = cur.get_le16() as i32;
        if version & 0xff00 != 0x0800 {
            return AVERROR_PATCHWELCOME;
        }

        // Flags for LBR decoder initialization
        self.flags = cur.get_byte() as i32;
        if self.flags & lbr_flag::LBR_FLAG_DMIX_MULTI_CH != 0 {
            return AVERROR_PATCHWELCOME;
        }
        if self.flags & lbr_flag::LBR_FLAG_LFE_PRESENT != 0 && self.sample_rate != 48000 {
            if self.warned & 2 == 0 {
                self.warned |= 2;
            }
            self.flags &= !lbr_flag::LBR_FLAG_LFE_PRESENT;
        }

        // Most significant bit rate nibbles
        let bit_rate_hi = cur.get_byte() as i32;

        // Least significant original bit rate word
        self.bit_rate_orig = cur.get_le16() as i32 | ((bit_rate_hi & 0x0F) << 16);

        // Least significant scaled bit rate word
        self.bit_rate_scaled = cur.get_le16() as i32 | ((bit_rate_hi & 0xF0) << 12);

        // Setup number of fullband channels
        self.nchannels_total =
            ff_dca_count_chs_for_mask((self.ch_mask as u32) & !DCA_SPEAKER_PAIR_LFE1);
        self.nchannels = self.nchannels_total.min(DCA_LBR_CHANNELS as i32);

        // Setup band limit
        match self.flags & lbr_flag::LBR_FLAG_BAND_LIMIT_MASK {
            x if x == lbr_flag::LBR_FLAG_BAND_LIMIT_NONE => self.band_limit = 0,
            x if x == lbr_flag::LBR_FLAG_BAND_LIMIT_1_2 => self.band_limit = 1,
            x if x == lbr_flag::LBR_FLAG_BAND_LIMIT_1_4 => self.band_limit = 2,
            _ => return AVERROR_PATCHWELCOME,
        }

        // Setup frequency range
        self.freq_range = FF_DCA_FREQ_RANGES[sr_code as usize] as i32;

        // Setup resolution profile
        if self.bit_rate_orig >= 44000 * (self.nchannels_total + 2) {
            self.res_profile = 2;
        } else if self.bit_rate_orig >= 25000 * (self.nchannels_total + 2) {
            self.res_profile = 1;
        } else {
            self.res_profile = 0;
        }

        // Setup limited sample rate, number of subbands, etc
        self.limited_rate = self.sample_rate >> self.band_limit;
        self.limited_range = self.freq_range - self.band_limit;
        if self.limited_range < 0 {
            return AVERROR_INVALIDDATA;
        }

        self.nsubbands = 8 << self.limited_range;

        self.g3_avg_only_start_sb = self.nsubbands * AVG_G3_FREQS[self.res_profile as usize] as i32
            / (self.limited_rate / 2);
        if self.g3_avg_only_start_sb > self.nsubbands {
            self.g3_avg_only_start_sb = self.nsubbands;
        }

        self.min_mono_subband = self.nsubbands * 2000 / (self.limited_rate / 2);
        if self.min_mono_subband > self.nsubbands {
            self.min_mono_subband = self.nsubbands;
        }

        self.max_mono_subband = self.nsubbands * 14000 / (self.limited_rate / 2);
        if self.max_mono_subband > self.nsubbands {
            self.max_mono_subband = self.nsubbands;
        }

        // Handle change of sample rate
        if (old_rate != self.sample_rate || old_band_limit != self.band_limit)
            && self.init_sample_rate() < 0
        {
            return AVERROR_ENOMEM;
        }

        // Setup stereo downmix
        if self.flags & lbr_flag::LBR_FLAG_DMIX_STEREO != 0 {
            if self.nchannels_total < 3 || self.nchannels_total > DCA_LBR_CHANNELS_TOTAL as i32 - 2
            {
                return AVERROR_INVALIDDATA;
            }

            // This decoder doesn't support ECS chunk
            if self.request_channel_layout != DCA_SPEAKER_LAYOUT_STEREO as u32 && self.warned & 4 == 0
            {
                self.warned |= 4;
            }

            // Account for extra downmixed channel pair
            self.nchannels_total += 2;
            self.nchannels = 2;
            self.ch_mask = DCA_SPEAKER_PAIR_LR as i32;
            self.flags &= !lbr_flag::LBR_FLAG_LFE_PRESENT;
        }

        // Handle change of sample rate or number of channels
        if old_rate != self.sample_rate
            || old_band_limit != self.band_limit
            || old_nchannels != self.nchannels
        {
            self.alloc_sample_buffer();
            self.flush();
        }
        0
    }

    /// `ff_dca_lbr_parse` (dca_lbr.c).
    pub fn parse(&mut self, data: &[u8], asset: &DcaExssAsset) -> i32 {
        let start = asset.lbr_offset.max(0) as usize;
        let size = asset.lbr_size.max(0) as usize;
        if start > data.len() {
            return AVERROR_INVALIDDATA;
        }
        let end = (start + size).min(data.len());
        let mut cur = ByteCursor::new(&data[start..end]);

        // LBR sync word
        if cur.get_be32() != DCA_SYNCWORD_LBR {
            return AVERROR_INVALIDDATA;
        }

        // LBR header type
        match cur.get_byte() as i32 {
            DCA_LBR_HEADER_SYNC_ONLY => {
                if self.sample_rate == 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
            DCA_LBR_HEADER_DECODER_INIT => {
                let ret = self.parse_decoder_init(&mut cur);
                if ret < 0 {
                    self.sample_rate = 0;
                    return ret;
                }
            }
            _ => return AVERROR_INVALIDDATA,
        }

        // LBR frame chunk header
        let chunk_id = cur.get_byte() as i32;
        let mut chunk_len: usize = if chunk_id & 0x80 != 0 {
            cur.get_be16() as usize
        } else {
            cur.get_byte() as usize
        };

        if chunk_len > cur.bytes_left() {
            chunk_len = cur.bytes_left();
            if self.err_recognition & AV_EF_EXPLODE != 0 {
                return AVERROR_INVALIDDATA;
            }
        }

        let frame_data = cur.take(chunk_len);
        let mut cur = ByteCursor::new(frame_data);

        match chunk_id & 0x7f {
            lbr_chunk::LBR_CHUNK_FRAME => {
                if self.err_recognition & (AV_EF_CRCCHECK | AV_EF_CAREFUL) != 0 {
                    // bytestream2_get_be16 advances past the checksum field;
                    // the sum covers chunk_id + len bytes + payload[2..].
                    let checksum = cur.get_be16();
                    let mut res = chunk_id as u16;
                    res = res.wrapping_add(((chunk_len >> 8) & 0xff) as u16);
                    res = res.wrapping_add((chunk_len & 0xff) as u16);
                    for i in 0..chunk_len.saturating_sub(2) {
                        res = res.wrapping_add(cur.buf[2 + i] as u16);
                    }
                    if checksum != res {
                        if self.err_recognition & AV_EF_EXPLODE != 0 {
                            return AVERROR_INVALIDDATA;
                        }
                    }
                } else {
                    cur.skip(2);
                }
            }
            lbr_chunk::LBR_CHUNK_FRAME_NO_CSUM => {}
            _ => return AVERROR_INVALIDDATA,
        }

        // Clear current frame
        for q in self.quant_levels.iter_mut() {
            q.fill(0);
        }
        self.sb_indices.fill(0xff);
        for q in self.sec_ch_sbms.iter_mut() {
            q.fill(0);
        }
        for q in self.sec_ch_lrms.iter_mut() {
            q.fill(0);
        }
        self.ch_pres.fill(0);
        for g in self.grid_1_scf.iter_mut() {
            for row in g.iter_mut() {
                row.fill(0);
            }
        }
        for g in self.grid_2_scf.iter_mut() {
            for row in g.iter_mut() {
                row.fill(0);
            }
        }
        for g in self.grid_3_avg.iter_mut() {
            g.fill(0);
        }
        for g in self.grid_3_scf.iter_mut() {
            for row in g.iter_mut() {
                row.fill(0);
            }
        }
        self.grid_3_pres.fill(0);
        self.tonal_scf.fill(0);
        self.lfe_data.fill(0.0);
        self.part_stereo_pres = 0;
        self.framenum = (self.framenum + 1) & 31;

        for ch in 0..self.nchannels as usize {
            for sb in 0..(self.nsubbands / 4) as usize {
                self.part_stereo[ch][sb][0] = self.part_stereo[ch][sb][4];
                self.part_stereo[ch][sb][4] = 16;
            }
        }

        let f = (self.framenum & 1) as usize;
        for ch in self.lpc_coeff[f].iter_mut() {
            for sb in ch.iter_mut() {
                for set in sb.iter_mut() {
                    set.fill(0.0);
                }
            }
        }

        for group in 0..5 {
            for sf in 0..(1 << group) {
                let sf_idx = (((self.framenum << group) + sf) & 31) as usize;
                self.tonal_bounds[group][sf_idx][0] = self.ntones as u16;
                self.tonal_bounds[group][sf_idx][1] = self.ntones as u16;
            }
        }

        // Parse chunk headers
        let mut chunk_lfe = LbrChunk::empty();
        let mut chunk_tonal = LbrChunk::empty();
        let mut chunk_tonal_grp = [LbrChunk::empty(); 5];
        let mut chunk_grid1 = [LbrChunk::empty(); DCA_LBR_CHANNELS / 2];
        let mut chunk_hr_grid = [LbrChunk::empty(); DCA_LBR_CHANNELS / 2];
        let mut chunk_ts1 = [LbrChunk::empty(); DCA_LBR_CHANNELS / 2];
        let mut chunk_ts2 = [LbrChunk::empty(); DCA_LBR_CHANNELS / 2];

        while cur.bytes_left() > 0 {
            let chunk_id = cur.get_byte() as i32;
            let chunk_len: usize = if chunk_id & 0x80 != 0 {
                cur.get_be16() as usize
            } else {
                cur.get_byte() as usize
            };
            let chunk_id = chunk_id & 0x7f;

            let mut chunk_len = chunk_len;
            if chunk_len > cur.bytes_left() {
                chunk_len = cur.bytes_left();
                if self.err_recognition & AV_EF_EXPLODE != 0 {
                    return AVERROR_INVALIDDATA;
                }
            }

            let cdata = cur.take(chunk_len);
            match chunk_id {
                lbr_chunk::LBR_CHUNK_LFE => {
                    chunk_lfe = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_SCF
                | lbr_chunk::LBR_CHUNK_TONAL
                | lbr_chunk::LBR_CHUNK_TONAL_SCF => {
                    chunk_tonal = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_TONAL_GRP_1
                | lbr_chunk::LBR_CHUNK_TONAL_GRP_2
                | lbr_chunk::LBR_CHUNK_TONAL_GRP_3
                | lbr_chunk::LBR_CHUNK_TONAL_GRP_4
                | lbr_chunk::LBR_CHUNK_TONAL_GRP_5 => {
                    let i = (lbr_chunk::LBR_CHUNK_TONAL_GRP_5 - chunk_id) as usize;
                    chunk_tonal_grp[i] = LbrChunk {
                        id: i as i32,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_TONAL_SCF_GRP_1
                | lbr_chunk::LBR_CHUNK_TONAL_SCF_GRP_2
                | lbr_chunk::LBR_CHUNK_TONAL_SCF_GRP_3
                | lbr_chunk::LBR_CHUNK_TONAL_SCF_GRP_4
                | lbr_chunk::LBR_CHUNK_TONAL_SCF_GRP_5 => {
                    let i = (lbr_chunk::LBR_CHUNK_TONAL_SCF_GRP_5 - chunk_id) as usize;
                    chunk_tonal_grp[i] = LbrChunk {
                        id: i as i32,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_GRID_LR | 0x31 | 0x32 => {
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_GRID_LR) as usize;
                    chunk_grid1[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_GRID_HR | 0x41 | 0x42 => {
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_GRID_HR) as usize;
                    chunk_hr_grid[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_TS_1 | 0x51 | 0x52 => {
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_TS_1) as usize;
                    chunk_ts1[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_TS_2 | 0x61 | 0x62 => {
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_TS_2) as usize;
                    chunk_ts2[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                _ => {}
            }
        }

        // Parse the chunks
        let mut ret = self.parse_lfe_chunk(&chunk_lfe);

        ret |= self.parse_tonal_chunk(&chunk_tonal);

        for i in 0..5 {
            ret |= self.parse_tonal_group(&chunk_tonal_grp[i]);
        }

        for i in 0..(self.nchannels + 1) / 2 {
            let i = i as usize;
            let ch1 = i * 2;
            let ch2 = (i * 2 + 1).min(self.nchannels as usize - 1);

            if self.parse_grid_1_chunk(&chunk_grid1[i], ch1, ch2) < 0
                || self.parse_high_res_grid(&chunk_hr_grid[i], ch1, ch2) < 0
            {
                ret = -1;
                continue;
            }

            // TS chunks depend on both grids. TS_2 depends on TS_1.
            if chunk_grid1[i].len() == 0 || chunk_hr_grid[i].len() == 0 || chunk_ts1[i].len() == 0
            {
                continue;
            }

            if self.parse_ts1_chunk(&chunk_ts1[i], ch1, ch2) < 0
                || self.parse_ts2_chunk(&chunk_ts2[i], ch1, ch2) < 0
            {
                ret = -1;
                continue;
            }
        }

        if ret < 0 && self.err_recognition & AV_EF_EXPLODE != 0 {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `decode_grid` (dca_lbr.c).
    fn decode_grid(&mut self, ch1: usize, ch2: usize) {
        for ch in ch1..=ch2 {
            for sb in 0..self.nsubbands as usize {
                let g1_sb = SCF_TO_GRID_1[sb] as usize;

                let g1_scf_a = self.grid_1_scf[ch][g1_sb];
                let g1_scf_b = self.grid_1_scf[ch][g1_sb + 1];

                let w1 = GRID_1_WEIGHTS[g1_sb][sb] as i32;
                let w2 = GRID_1_WEIGHTS[g1_sb + 1][sb] as i32;

                let hr_scf = &mut self.high_res_scf[ch][sb];

                if sb < 4 {
                    for i in 0..8 {
                        let scf = w1 * g1_scf_a[i] as i32 + w2 * g1_scf_b[i] as i32;
                        hr_scf[i] = (scf >> 7) as u8;
                    }
                } else {
                    let g3_scf = self.grid_3_scf[ch][sb - 4];
                    let g3_avg = self.grid_3_avg[ch][sb - 4] as i32;

                    for i in 0..8 {
                        let scf = w1 * g1_scf_a[i] as i32 + w2 * g1_scf_b[i] as i32;
                        hr_scf[i] = ((scf >> 7) - g3_avg - g3_scf[i] as i32) as u8;
                    }
                }
            }
        }
    }

    /// `random_ts` (dca_lbr.c).
    fn random_ts(&mut self, ch1: usize, ch2: usize) {
        for ch in ch1..=ch2 {
            for sb in 0..self.nsubbands as usize {
                if self.ch_pres[ch] & (1u32 << sb) != 0 {
                    continue; // Skip allocated subband
                }

                let scf = self.sb_scf[sb];
                let mut rand = self.lbr_rand;

                if sb < 2 {
                    // The first two subbands are always zero
                    let off = self.ts_off(ch, sb);
                    self.ts_buffer[off..off + DCA_LBR_TIME_SAMPLES].fill(0.0);
                } else if sb < 10 {
                    let off = self.ts_off(ch, sb);
                    for i in 0..DCA_LBR_TIME_SAMPLES {
                        self.ts_buffer[off + i] = Self::lbr_rand(&mut rand, scf);
                    }
                } else {
                    for blk in 0..DCA_LBR_TIME_SAMPLES / 8 {
                        let mut accum = [0.0f32; 8];
                        // Modulate by subbands 2-5 in blocks of 8
                        for k in 2..6 {
                            let other_off = self.ts_off(ch, k) + blk * 8;
                            for j in 0..8 {
                                accum[j] += self.ts_buffer[other_off + j].abs();
                            }
                        }
                        let off = self.ts_off(ch, sb) + blk * 8;
                        for j in 0..8 {
                            self.ts_buffer[off + j] =
                                (accum[j] * 0.25f32 + 0.5f32) * Self::lbr_rand(&mut rand, scf);
                        }
                    }
                }
                self.lbr_rand = rand;
            }
        }
    }

    /// `predict` (dca_lbr.c). `start` is the byte offset of the
    /// time-sample block inside `ts_buffer`; the C code reads
    /// `samples[i - j - 1]` (the DCA_LBR_TIME_HISTORY area before the
    /// block), which is why the whole buffer is passed instead of a slice.
    fn predict(buf: &mut [f32], start: usize, coeff: &[f32; 8], nsamples: usize) {
        for i in 0..nsamples {
            let mut res = 0.0f32;
            for j in 0..8 {
                res += coeff[j] * buf[start + i - j - 1];
            }
            buf[start + i] -= res;
        }
    }

    /// `synth_lpc` (dca_lbr.c).
    fn synth_lpc(&mut self, ch1: usize, ch2: usize, sb: usize) {
        let f = (self.framenum & 1) as usize;
        for ch in ch1..=ch2 {
            let off = self.ts_off(ch, sb);
            if self.ch_pres[ch] & (1u32 << sb) == 0 {
                continue;
            }
            if sb < 2 {
                let c1 = self.lpc_coeff[f ^ 1][ch][sb][1];
                let c0 = self.lpc_coeff[f][ch][sb][0];
                let c1b = self.lpc_coeff[f][ch][sb][1];
                Self::predict(&mut self.ts_buffer, off, &c1, 16);
                Self::predict(&mut self.ts_buffer, off + 16, &c0, 64);
                Self::predict(&mut self.ts_buffer, off + 80, &c1b, 48);
            } else {
                let c1 = self.lpc_coeff[f ^ 1][ch][sb][0];
                let c0 = self.lpc_coeff[f][ch][sb][0];
                Self::predict(&mut self.ts_buffer, off, &c1, 16);
                Self::predict(&mut self.ts_buffer, off + 16, &c0, 112);
            }
        }
    }

    /// `filter_ts` (dca_lbr.c).
    fn filter_ts(&mut self, ch1: usize, ch2: usize) {
        for sb in 0..self.nsubbands as usize {
            // Scale factors
            for ch in ch1..=ch2 {
                let off = self.ts_off(ch, sb);
                let buf = &mut self.ts_buffer[off..off + DCA_LBR_TIME_SAMPLES];
                let hr_scf = self.high_res_scf[ch][sb];
                if sb < 4 {
                    for i in 0..DCA_LBR_TIME_SAMPLES / 16 {
                        let mut scf = hr_scf[i] as u32;
                        if scf > AMP_MAX as u32 {
                            scf = AMP_MAX as u32;
                        }
                        for j in 0..16 {
                            buf[i * 16 + j] *= QUANT_AMP[scf as usize];
                        }
                    }
                } else {
                    let g2_scf = self.grid_2_scf[ch][SCF_TO_GRID_2[sb] as usize];
                    for i in 0..DCA_LBR_TIME_SAMPLES / 2 {
                        let mut scf = hr_scf[i / 8] as u32 - g2_scf[i] as u32;
                        if scf > AMP_MAX as u32 {
                            scf = AMP_MAX as u32;
                        }
                        buf[i * 2] *= QUANT_AMP[scf as usize];
                        buf[i * 2 + 1] *= QUANT_AMP[scf as usize];
                    }
                }
            }

            // Mid-side stereo
            if ch1 != ch2 {
                let off_l = self.ts_off(ch1, sb);
                let off_r = self.ts_off(ch2, sb);
                let ch2_pres = self.ch_pres[ch2] & (1u32 << sb);

                for i in 0..DCA_LBR_TIME_SAMPLES / 16 {
                    let sbms = (self.sec_ch_sbms[ch1 / 2][sb] >> i) & 1;
                    let lrms = (self.sec_ch_lrms[ch1 / 2][sb] >> i) & 1;

                    let (sl, sr) = self.ts_buffer.split_at_mut(off_r);
                    let samples_l = &mut sl[off_l + i * 16..off_l + i * 16 + 16];
                    let samples_r = &mut sr[i * 16..i * 16 + 16];

                    if sb >= self.min_mono_subband as usize {
                        if lrms != 0 && ch2_pres != 0 {
                            if sbms != 0 {
                                for j in 0..16 {
                                    let tmp = samples_l[j];
                                    samples_l[j] = samples_r[j];
                                    samples_r[j] = -tmp;
                                }
                            } else {
                                for j in 0..16 {
                                    let tmp = samples_l[j];
                                    samples_l[j] = samples_r[j];
                                    samples_r[j] = tmp;
                                }
                            }
                        } else if ch2_pres == 0 {
                            if sbms != 0 && self.part_stereo_pres & (1u8 << ch1) != 0 {
                                for j in 0..16 {
                                    samples_r[j] = -samples_l[j];
                                }
                            } else {
                                for j in 0..16 {
                                    samples_r[j] = samples_l[j];
                                }
                            }
                        }
                    } else if sbms != 0 && ch2_pres != 0 {
                        for j in 0..16 {
                            let tmp = samples_l[j];
                            samples_l[j] = (tmp + samples_r[j]) * 0.5f32;
                            samples_r[j] = (tmp - samples_r[j]) * 0.5f32;
                        }
                    }
                }
            }

            // Inverse prediction
            if sb < 3 {
                self.synth_lpc(ch1, ch2, sb);
            }
        }
    }

    /// `decode_part_stereo` (dca_lbr.c).
    fn decode_part_stereo(&mut self, ch1: usize, ch2: usize) {
        for ch in ch1..=ch2 {
            for sb in self.min_mono_subband as usize..self.nsubbands as usize {
                let pt_st = self.part_stereo[ch][(sb - self.min_mono_subband as usize) / 4];
                let off = self.ts_off(ch, sb);
                let buf = &mut self.ts_buffer[off..off + DCA_LBR_TIME_SAMPLES];

                if self.ch_pres[ch2] & (1u32 << sb) != 0 {
                    continue;
                }

                for sf in 1..=4 {
                    let prev = ST_COEFF[pt_st[sf - 1] as usize];
                    let next = ST_COEFF[pt_st[sf] as usize];
                    let base = (sf - 1) * 32;
                    for i in 0..32 {
                        buf[base + i] *= (32 - i) as f32 * prev + i as f32 * next;
                    }
                }
            }
        }
    }

    /// `synth_tones` (dca_lbr.c).
    fn synth_tones(&mut self, ch: usize, values: &mut [f32], group: usize, group_sf: usize, synth_idx: i32) {
        if synth_idx < 0 {
            return;
        }
        let start = self.tonal_bounds[group][group_sf][0] as usize;
        let count = (self.tonal_bounds[group][group_sf][1] as usize).wrapping_sub(start)
            & (DCA_LBR_TONES - 1);
        let cos = cos_tab();
        for i in 0..count {
            let idx = (start + i) & (DCA_LBR_TONES - 1);
            let t = self.tones[idx];
            if t.amp[ch] != 0 {
                let amp = SYNTH_ENV[synth_idx as usize] * QUANT_AMP[t.amp[ch] as usize];
                let c = amp * cos[(t.phs[ch] as usize) & 255];
                let s = amp * cos[(t.phs[ch] as usize + 64) & 255];
                let cf = CORR_CF[t.f_delt as usize];
                let x_freq = t.x_freq as usize;

                match x_freq {
                    0 => {
                        values[x_freq] += cf[5] * c;
                        values[x_freq + 1] += cf[6] * s;
                        values[x_freq + 2] += cf[7] * -c;
                        values[x_freq + 3] += cf[8] * -s;
                        values[x_freq + 4] += cf[9] * c;
                        values[x_freq + 5] += cf[10] * s;
                    }
                    1 => {
                        values[3] += cf[0] * -s;
                        values[2] += cf[1] * c;
                        values[1] += cf[2] * s;
                        values[0] += cf[3] * -c;
                        values[x_freq - 1] += cf[4] * -s;
                        values[x_freq] += cf[5] * c;
                        values[x_freq + 1] += cf[6] * s;
                        values[x_freq + 2] += cf[7] * -c;
                        values[x_freq + 3] += cf[8] * -s;
                        values[x_freq + 4] += cf[9] * c;
                        values[x_freq + 5] += cf[10] * s;
                    }
                    2 => {
                        values[2] += cf[0] * -s;
                        values[1] += cf[1] * c;
                        values[0] += cf[2] * s;
                        values[x_freq - 2] += cf[3] * -c;
                        values[x_freq - 1] += cf[4] * -s;
                        values[x_freq] += cf[5] * c;
                        values[x_freq + 1] += cf[6] * s;
                        values[x_freq + 2] += cf[7] * -c;
                        values[x_freq + 3] += cf[8] * -s;
                        values[x_freq + 4] += cf[9] * c;
                        values[x_freq + 5] += cf[10] * s;
                    }
                    3 => {
                        values[1] += cf[0] * -s;
                        values[0] += cf[1] * c;
                        values[x_freq - 3] += cf[2] * s;
                        values[x_freq - 2] += cf[3] * -c;
                        values[x_freq - 1] += cf[4] * -s;
                        values[x_freq] += cf[5] * c;
                        values[x_freq + 1] += cf[6] * s;
                        values[x_freq + 2] += cf[7] * -c;
                        values[x_freq + 3] += cf[8] * -s;
                        values[x_freq + 4] += cf[9] * c;
                        values[x_freq + 5] += cf[10] * s;
                    }
                    4 => {
                        values[0] += cf[0] * -s;
                        values[x_freq - 4] += cf[1] * c;
                        values[x_freq - 3] += cf[2] * s;
                        values[x_freq - 2] += cf[3] * -c;
                        values[x_freq - 1] += cf[4] * -s;
                        values[x_freq] += cf[5] * c;
                        values[x_freq + 1] += cf[6] * s;
                        values[x_freq + 2] += cf[7] * -c;
                        values[x_freq + 3] += cf[8] * -s;
                        values[x_freq + 4] += cf[9] * c;
                        values[x_freq + 5] += cf[10] * s;
                    }
                    _ => {
                        values[x_freq - 5] += cf[0] * -s;
                        values[x_freq - 4] += cf[1] * c;
                        values[x_freq - 3] += cf[2] * s;
                        values[x_freq - 2] += cf[3] * -c;
                        values[x_freq - 1] += cf[4] * -s;
                        values[x_freq] += cf[5] * c;
                        values[x_freq + 1] += cf[6] * s;
                        values[x_freq + 2] += cf[7] * -c;
                        values[x_freq + 3] += cf[8] * -s;
                        values[x_freq + 4] += cf[9] * c;
                        values[x_freq + 5] += cf[10] * s;
                    }
                }
            }
            self.tones[idx].phs[ch] = self.tones[idx].phs[ch].wrapping_add(t.ph_rot);
        }
    }

    /// `base_func_synth` (dca_lbr.c).
    fn base_func_synth(&mut self, ch: usize, values: &mut [f32], sf: usize) {
        // Tonal vs residual shift is 22 subframes
        for group in 0..5 {
            let group_sf = (self.framenum << group) + ((sf as i32 - 22) >> (5 - group as i32));
            let synth_idx = ((((sf as i32 - 22) & 31) << group) & 31) + (1 << group) - 1;

            self.synth_tones(
                ch,
                values,
                group,
                (group_sf - 1) as usize & 31,
                30 - synth_idx,
            );
            self.synth_tones(ch, values, group, group_sf as usize & 31, synth_idx);
        }
    }

    /// `transform_channel` (dca_lbr.c).
    fn transform_channel(&mut self, ch: usize, mut output: &mut [f32]) {
        let nsubbands = self.nsubbands as usize;
        let noutsubbands = 8 << self.freq_range;
        let mut values = [0.0f32; DCA_LBR_SUBBANDS * 4];
        let mut result = [0.0f32; DCA_LBR_SUBBANDS * 8];

        // Clear inactive subbands
        if nsubbands < noutsubbands {
            values[nsubbands * 4..noutsubbands * 4].fill(0.0);
        }

        for sf in 0..DCA_LBR_TIME_SAMPLES / 4 {
            // Hybrid filterbank
            lbr_bank(
                &mut values,
                &self.ts_buffer,
                self.nsubbands as usize,
                ch,
                sf * 4,
            );

            self.base_func_synth(ch, &mut values, sf);

            let imdct = self.imdct.as_mut().expect("imdct initialized");
            // `av_tx_fn` stride is in bytes, like C's `sizeof(float)`.
            imdct.run(&mut result, &values, 4);

            // Long window and overlap-add
            let hist = &mut self.history[ch];
            vector_fmul_add(
                output,
                &result[..noutsubbands * 4],
                &self.window[..noutsubbands * 4],
                hist,
                noutsubbands * 4,
            );
            vector_fmul_reverse(
                hist,
                &result[noutsubbands * 4..noutsubbands * 8],
                &self.window[..noutsubbands * 4],
                noutsubbands * 4,
            );
            output = &mut output[noutsubbands * 4..];
        }

        // Update history for LPC and forward MDCT
        for sb in 0..nsubbands {
            let off = self.ts_off(ch, sb);
            let tail = self.ts_buffer[off + DCA_LBR_TIME_SAMPLES - DCA_LBR_TIME_HISTORY
                ..off + DCA_LBR_TIME_SAMPLES]
                .to_vec();
            self.ts_buffer[off - DCA_LBR_TIME_HISTORY..off].copy_from_slice(&tail);
        }
    }

    /// `ff_dca_lbr_filter_frame` (dca_lbr.c).
    pub fn filter_frame(&mut self) -> Result<AVFrame, i32> {
        // Safe-port guard: the C code would index channel_layouts[-1] when
        // ch_mask & 7 == 0 (only reachable with a corrupt/partial init).
        if self.sample_rate == 0 || self.ch_mask & 0x7 == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ch_conf = (self.ch_mask & 0x7) - 1;
        let reorder: &[i8; 5] = if self.flags & lbr_flag::LBR_FLAG_LFE_PRESENT != 0 {
            &CHANNEL_REORDER_LFE[ch_conf as usize]
        } else {
            &CHANNEL_REORDER_NOLFE[ch_conf as usize]
        };
        // C computes nchannels from the base layout BEFORE OR-ing in
        // AV_CH_LOW_FREQUENCY; that local is only used for the ch1/ch2
        // transform guards.  The frame itself is allocated with the full
        // channel_mask (ff_get_buffer uses avctx->ch_layout.nb_channels).
        let mut channel_mask = CHANNEL_LAYOUTS[ch_conf as usize];
        let nchannels = channel_mask.count_ones();
        if self.flags & lbr_flag::LBR_FLAG_LFE_PRESENT != 0 {
            channel_mask |= 0x8; // AV_CH_LOW_FREQUENCY
        }
        let frame_channels = channel_mask.count_ones();

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = frame_channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = 1024 << self.freq_range;
        frame.channel_layout = channel_mask;
        frame.ch_layout = AVChannelLayout::from_mask(channel_mask).unwrap_or_default();
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        let nb = frame.nb_samples as usize;
        for i in 0..frame_channels as usize {
            frame.buf[i] = Some(AVBuffer::from_bytes(&vec![0u8; nb * 4]));
            frame.linesize[i] = (nb * 4) as i32;
        }

        // Filter fullband channels
        let nch = self.nchannels as usize;
        for i in 0..(nch + 1) / 2 {
            let ch1 = i * 2;
            let ch2 = (i * 2 + 1).min(nch - 1);

            self.decode_grid(ch1, ch2);
            self.random_ts(ch1, ch2);
            self.filter_ts(ch1, ch2);

            if ch1 != ch2 && self.part_stereo_pres & (1u8 << ch1) != 0 {
                self.decode_part_stereo(ch1, ch2);
            }

            if ch1 < nchannels as usize && reorder[ch1] >= 0 {
                let mut buf = vec![0.0f32; nb];
                self.transform_channel(ch1, &mut buf);
                write_plane(&mut frame, reorder[ch1] as usize, &buf);
            }
            if ch1 != ch2 && ch2 < nchannels as usize && reorder[ch2] >= 0 {
                let mut buf = vec![0.0f32; nb];
                self.transform_channel(ch2, &mut buf);
                write_plane(&mut frame, reorder[ch2] as usize, &buf);
            }
        }

        // Interpolate LFE channel
        if self.flags & lbr_flag::LBR_FLAG_LFE_PRESENT != 0 {
            let mut buf = vec![0.0f32; nb];
            let factor = 16 << self.freq_range;
            lfe_iir(
                &mut buf,
                &self.lfe_data,
                &LFE_IIR,
                &mut self.lfe_history,
                factor as usize,
            );
            write_plane(&mut frame, LFE_INDEX[ch_conf as usize], &buf);
        }

        Ok(frame)
    }

    /// `ff_dca_lbr_close` is the Drop equivalent: the C version frees the
    /// buffers and resets sample_rate. Rust drops the Vec automatically; the
    /// sample_rate reset is exposed for API parity.
    pub fn close(&mut self) {
        self.sample_rate = 0;
        self.ts_buffer.clear();
        self.imdct = None;
    }
}

/// Write interleaved-planar f32 samples into one AVFrame plane (LE bytes).
fn write_plane(frame: &mut AVFrame, ch: usize, samples: &[f32]) {
    let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = frame.buf[ch].as_mut().expect("plane buffer");
    let dst = buf.as_mut_slice();
    dst[..bytes.len()].copy_from_slice(&bytes);
}

/// `lbr_bank_c` (dcadsp.c). `values` is the flat `[32][4]` output,
/// `ts_buffer` the time-sample pool, `ch`/`nsubbands` select the channel.
fn lbr_bank(values: &mut [f32], ts_buffer: &[f32], nsubbands: usize, ch: usize, ofs: usize) {
    let coeff = BANK_COEFF;
    let sw0 = coeff[0];
    let sw1 = coeff[1];
    let sw2 = coeff[2];
    let sw3 = coeff[3];
    let c1 = coeff[4];
    let c2 = coeff[5];
    let c3 = coeff[6];
    let c4 = coeff[7];
    let al1 = coeff[8];
    let al2 = coeff[9];

    let nchsamples = LBR_NCHSAMPLES;
    // Short window and 8 point forward MDCT
    for i in 0..nsubbands {
        let base = DCA_LBR_TIME_HISTORY + (ch * nsubbands + i) * nchsamples + ofs;
        let src = &ts_buffer[base - 4..base + 4];
        let a = src[0] * sw0 - src[3] * sw3;
        let b = src[1] * sw1 - src[2] * sw2;
        let c = src[6] * sw1 + src[5] * sw2;
        let d = src[7] * sw0 + src[4] * sw3;

        values[i * 4] = c1 * b - c2 * c + c4 * a - c3 * d;
        values[i * 4 + 1] = c1 * d - c2 * a - c4 * b - c3 * c;
        values[i * 4 + 2] = c3 * b + c2 * d - c4 * c + c1 * a;
        values[i * 4 + 3] = c3 * a - c2 * b + c4 * d - c1 * c;
    }

    // Aliasing cancellation for high frequencies
    for i in 12..nsubbands - 1 {
        let a = values[i * 4 + 3] * al1;
        let b = values[(i + 1) * 4] * al1;
        values[i * 4 + 3] += b - a;
        values[(i + 1) * 4] -= b + a;
        let a = values[i * 4 + 2] * al2;
        let b = values[(i + 1) * 4 + 1] * al2;
        values[i * 4 + 2] += b - a;
        values[(i + 1) * 4 + 1] -= b + a;
    }
}

/// `lfe_iir_c` (dcadsp.c).
fn lfe_iir(
    output: &mut [f32],
    input: &[f32; 64],
    iir: &[[f32; 4]; 5],
    hist: &mut [[f32; 2]; 5],
    factor: usize,
) {
    let mut o = 0usize;
    for i in 0..64 {
        let mut res = input[i];
        for _ in 0..factor {
            for k in 0..5 {
                let tmp = hist[k][0] * iir[k][0] + hist[k][1] * iir[k][1] + res;
                res = hist[k][0] * iir[k][2] + hist[k][1] * iir[k][3] + tmp;
                hist[k][0] = hist[k][1];
                hist[k][1] = tmp;
            }
            output[o] = res;
            o += 1;
            res = 0.0;
        }
    }
}

/// `GetByteContext` subset used by dca_lbr.c (`bytestream2_*`).
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn get_byte(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos = (self.pos + 1).min(self.buf.len());
        b
    }
    fn get_be16(&mut self) -> u16 {
        let b0 = self.get_byte() as u16;
        let b1 = self.get_byte() as u16;
        (b0 << 8) | b1
    }
    fn get_be32(&mut self) -> u32 {
        let b0 = self.get_byte() as u32;
        let b1 = self.get_byte() as u32;
        let b2 = self.get_byte() as u32;
        let b3 = self.get_byte() as u32;
        (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    }
    fn get_le16(&mut self) -> u16 {
        let b0 = self.get_byte() as u16;
        let b1 = self.get_byte() as u16;
        b0 | (b1 << 8)
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }
    fn take(&mut self, n: usize) -> &'a [u8] {
        if self.pos >= self.buf.len() {
            return &[];
        }
        let n = n.min(self.bytes_left());
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        s
    }
}

impl Decoder for DcaLbrDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }
    fn send_packet(&mut self, _packet: Option<&AVPacket>) -> Result<(), i32> {
        Err(AVERROR_EAGAIN)
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        Err(AVERROR_EOF)
    }
    fn flush(&mut self) {
        DcaLbrDecoder::flush(self);
    }
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DTS
    }
    fn name(&self) -> &'static str {
        "dca_lbr"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbr_vlc_tables_build() {
        let v = lbr_vlcs();
        assert!(v.tnl_grp[0].max_len() > 0);
        assert!(v.rsd.max_len() > 0);
    }

    #[test]
    fn lbr_counts_mask() {
        // Reference: the C formula (dca_exss.c). The 0xae66 high-bit mapping
        // means this is the DCA speaker-activity-mask count, not a plain
        // popcount.
        fn ref_count(mask: u32) -> i32 {
            ((mask & 0xffff) | ((mask & 0xae66) << 16)).count_ones() as i32
        }
        for mask in [0u32, 1, 3, 6, 0x60f, 0xffff, 0xae66] {
            assert_eq!(ff_dca_count_chs_for_mask(mask), ref_count(mask), "mask {mask:#x}");
        }
    }

    #[test]
    fn lbr_empty_frame_roundtrip() {
        // A DECODER_INIT + empty FRAME chunk must decode deterministic
        // random noise without panicking. Mono (DCA C = 0x1) is the one
        // channel mask whose low-3-bit config index and speaker count agree.
        let mut d = DcaLbrDecoder::new();
        let mut asset = DcaExssAsset::default();
        asset.lbr_offset = 0;
        // Build a minimal LBR packet: sync, DECODER_INIT, frame chunk.
        let mut p = Vec::new();
        p.extend_from_slice(&DCA_SYNCWORD_LBR.to_be_bytes());
        p.push(DCA_LBR_HEADER_DECODER_INIT as u8);
        p.push(12); // sr_code 48000
        p.extend_from_slice(&0x0001u16.to_le_bytes()); // ch_mask mono (C)
        p.extend_from_slice(&0x0800u16.to_le_bytes()); // version
        p.push(0x14); // flags: band limit none
        p.push(0); // bit_rate_hi
        p.extend_from_slice(&0x0000u16.to_le_bytes()); // bit_rate_orig
        p.extend_from_slice(&0x0000u16.to_le_bytes()); // bit_rate_scaled
        p.push(0x06); // FRAME_NO_CSUM
        p.push(0); // chunk_len = 0
        asset.lbr_size = p.len() as i32;
        let ret = d.parse(&p, &asset);
        assert_eq!(ret, 0);
        let f = d.filter_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_FLTP);
        assert_eq!(f.nb_samples, 4096); // 1024 << freq_range(2)
        assert_eq!(f.channels, 1);
        assert_eq!(f.channel_layout, 0x4); // AV_CH_LAYOUT_MONO
    }
}

// ---------------------------------------------------------------------------
// Static tables (verbatim from libavcodec/dcadata.c / dcahuff.c, release/9.1).
// Float literals are the original decimal text; C and Rust both round
// decimal->f32 correctly, so the bits match.
// ---------------------------------------------------------------------------

const AVG_G3_FREQS: [u16; 3] = [
    16000, 18000, 24000,
];

const FST_AMP: [u16; 44] = [
    0, 1, 2, 3, 4, 6, 8, 10,
    12, 16, 20, 24, 28, 36, 44, 52,
    60, 76, 92, 108, 124, 156, 188, 220,
    252, 316, 380, 444, 508, 636, 764, 892,
    1020, 1276, 1532, 1788, 2044, 2556, 3068, 3580,
    4092, 5116, 6140, 7164,
];

const FREQ_TO_SB: [u8; 32] = [
    0, 1, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5,
];

const PH0_SHIFT: [i8; 8] = [
    -32, 96, -96, 32, 96, -32, 32, -96,
];

const GRID_1_TO_SCF: [u8; 11] = [
    0, 1, 2, 3, 4, 6, 7, 10,
    14, 19, 26,
];

const GRID_2_TO_SCF: [u8; 3] = [
    4, 10, 18,
];

const SCF_TO_GRID_1: [u8; 32] = [
    0, 1, 2, 3, 4, 4, 5, 5,
    5, 6, 6, 6, 6, 7, 7, 7,
    7, 7, 8, 8, 8, 8, 8, 8,
    9, 9, 9, 9, 9, 9, 9, 10,
];

const SCF_TO_GRID_2: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 1, 1, 1, 1, 1,
    1, 1, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2,
];

const GRID_1_WEIGHTS: [[u8; 32]; 12] = [
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 128, 85, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 43, 85, 128, 96, 64, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 64, 96, 128, 102, 77, 51, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 26, 51, 77, 102, 128, 107, 85, 64, 43, 21, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 21, 43, 64, 85, 107, 128, 110, 91, 73, 55, 37, 18, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 18, 37, 55, 73, 91, 110, 128],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

const SB_REORDER: [[u8; 8]; 8] = [
    [0, 1, 2, 3, 4, 5, 6, 7],
    [1, 0, 2, 3, 4, 5, 6, 7],
    [3, 1, 0, 2, 4, 5, 6, 7],
    [1, 2, 3, 0, 4, 5, 6, 7],
    [1, 2, 5, 3, 0, 4, 6, 7],
    [1, 2, 2, 5, 3, 0, 4, 6],
    [1, 2, 2, 6, 5, 3, 0, 4],
    [1, 2, 2, 6, 5, 4, 0, 3],
];

const LFE_DELTA_INDEX_16: [i8; 8] = [
    -4, -3, -2, -1, 2, 4, 6, 8,
];

const LFE_DELTA_INDEX_24: [i8; 32] = [
    -8, -8, -7, -7, -6, -6, -5, -5,
    -4, -4, -3, -3, -2, -2, -1, -1,
    1, 1, 2, 2, 3, 3, 4, 4,
    5, 5, 6, 6, 7, 7, 8, 8,
];

const RSD_PACK_5_IN_8: [u16; 256] = [
    0x0000, 0x0100, 0x0200, 0x0040, 0x0140, 0x0240, 0x0080, 0x0180,
    0x0280, 0x0010, 0x0110, 0x0210, 0x0050, 0x0150, 0x0250, 0x0090,
    0x0190, 0x0290, 0x0020, 0x0120, 0x0220, 0x0060, 0x0160, 0x0260,
    0x00a0, 0x01a0, 0x02a0, 0x0004, 0x0104, 0x0204, 0x0044, 0x0144,
    0x0244, 0x0084, 0x0184, 0x0284, 0x0014, 0x0114, 0x0214, 0x0054,
    0x0154, 0x0254, 0x0094, 0x0194, 0x0294, 0x0024, 0x0124, 0x0224,
    0x0064, 0x0164, 0x0264, 0x00a4, 0x01a4, 0x02a4, 0x0008, 0x0108,
    0x0208, 0x0048, 0x0148, 0x0248, 0x0088, 0x0188, 0x0288, 0x0018,
    0x0118, 0x0218, 0x0058, 0x0158, 0x0258, 0x0098, 0x0198, 0x0298,
    0x0028, 0x0128, 0x0228, 0x0068, 0x0168, 0x0268, 0x00a8, 0x01a8,
    0x02a8, 0x0001, 0x0101, 0x0201, 0x0041, 0x0141, 0x0241, 0x0081,
    0x0181, 0x0281, 0x0011, 0x0111, 0x0211, 0x0051, 0x0151, 0x0251,
    0x0091, 0x0191, 0x0291, 0x0021, 0x0121, 0x0221, 0x0061, 0x0161,
    0x0261, 0x00a1, 0x01a1, 0x02a1, 0x0005, 0x0105, 0x0205, 0x0045,
    0x0145, 0x0245, 0x0085, 0x0185, 0x0285, 0x0015, 0x0115, 0x0215,
    0x0055, 0x0155, 0x0255, 0x0095, 0x0195, 0x0295, 0x0025, 0x0125,
    0x0225, 0x0065, 0x0165, 0x0265, 0x00a5, 0x01a5, 0x02a5, 0x0009,
    0x0109, 0x0209, 0x0049, 0x0149, 0x0249, 0x0089, 0x0189, 0x0289,
    0x0019, 0x0119, 0x0219, 0x0059, 0x0159, 0x0259, 0x0099, 0x0199,
    0x0299, 0x0029, 0x0129, 0x0229, 0x0069, 0x0169, 0x0269, 0x00a9,
    0x01a9, 0x02a9, 0x0002, 0x0102, 0x0202, 0x0042, 0x0142, 0x0242,
    0x0082, 0x0182, 0x0282, 0x0012, 0x0112, 0x0212, 0x0052, 0x0152,
    0x0252, 0x0092, 0x0192, 0x0292, 0x0022, 0x0122, 0x0222, 0x0062,
    0x0162, 0x0262, 0x00a2, 0x01a2, 0x02a2, 0x0006, 0x0106, 0x0206,
    0x0046, 0x0146, 0x0246, 0x0086, 0x0186, 0x0286, 0x0016, 0x0116,
    0x0216, 0x0056, 0x0156, 0x0256, 0x0096, 0x0196, 0x0296, 0x0026,
    0x0126, 0x0226, 0x0066, 0x0166, 0x0266, 0x00a6, 0x01a6, 0x02a6,
    0x000a, 0x010a, 0x020a, 0x004a, 0x014a, 0x024a, 0x008a, 0x018a,
    0x028a, 0x001a, 0x011a, 0x021a, 0x005a, 0x015a, 0x025a, 0x009a,
    0x019a, 0x029a, 0x002a, 0x012a, 0x022a, 0x006a, 0x016a, 0x026a,
    0x00aa, 0x01aa, 0x02aa, 0x0155, 0x0155, 0x0155, 0x0155, 0x0155,
    0x0155, 0x0155, 0x0155, 0x0155, 0x0155, 0x0155, 0x0155, 0x0155,
];

const RSD_PACK_3_IN_7: [[u8; 3]; 128] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 2],
    [0, 0, 3],
    [0, 0, 4],
    [0, 1, 0],
    [0, 1, 1],
    [0, 1, 2],
    [0, 1, 3],
    [0, 1, 4],
    [0, 2, 0],
    [0, 2, 1],
    [0, 2, 2],
    [0, 2, 3],
    [0, 2, 4],
    [0, 3, 0],
    [0, 3, 1],
    [0, 3, 2],
    [0, 3, 3],
    [0, 3, 4],
    [0, 4, 0],
    [0, 4, 1],
    [0, 4, 2],
    [0, 4, 3],
    [0, 4, 4],
    [1, 0, 0],
    [1, 0, 1],
    [1, 0, 2],
    [1, 0, 3],
    [1, 0, 4],
    [1, 1, 0],
    [1, 1, 1],
    [1, 1, 2],
    [1, 1, 3],
    [1, 1, 4],
    [1, 2, 0],
    [1, 2, 1],
    [1, 2, 2],
    [1, 2, 3],
    [1, 2, 4],
    [1, 3, 0],
    [1, 3, 1],
    [1, 3, 2],
    [1, 3, 3],
    [1, 3, 4],
    [1, 4, 0],
    [1, 4, 1],
    [1, 4, 2],
    [1, 4, 3],
    [1, 4, 4],
    [2, 0, 0],
    [2, 0, 1],
    [2, 0, 2],
    [2, 0, 3],
    [2, 0, 4],
    [2, 1, 0],
    [2, 1, 1],
    [2, 1, 2],
    [2, 1, 3],
    [2, 1, 4],
    [2, 2, 0],
    [2, 2, 1],
    [2, 2, 2],
    [2, 2, 3],
    [2, 2, 4],
    [2, 3, 0],
    [2, 3, 1],
    [2, 3, 2],
    [2, 3, 3],
    [2, 3, 4],
    [2, 4, 0],
    [2, 4, 1],
    [2, 4, 2],
    [2, 4, 3],
    [2, 4, 4],
    [3, 0, 0],
    [3, 0, 1],
    [3, 0, 2],
    [3, 0, 3],
    [3, 0, 4],
    [3, 1, 0],
    [3, 1, 1],
    [3, 1, 2],
    [3, 1, 3],
    [3, 1, 4],
    [3, 2, 0],
    [3, 2, 1],
    [3, 2, 2],
    [3, 2, 3],
    [3, 2, 4],
    [3, 3, 0],
    [3, 3, 1],
    [3, 3, 2],
    [3, 3, 3],
    [3, 3, 4],
    [3, 4, 0],
    [3, 4, 1],
    [3, 4, 2],
    [3, 4, 3],
    [3, 4, 4],
    [4, 0, 0],
    [4, 0, 1],
    [4, 0, 2],
    [4, 0, 3],
    [4, 0, 4],
    [4, 1, 0],
    [4, 1, 1],
    [4, 1, 2],
    [4, 1, 3],
    [4, 1, 4],
    [4, 2, 0],
    [4, 2, 1],
    [4, 2, 2],
    [4, 2, 3],
    [4, 2, 4],
    [4, 3, 0],
    [4, 3, 1],
    [4, 3, 2],
    [4, 3, 3],
    [4, 3, 4],
    [4, 4, 0],
    [4, 4, 1],
    [4, 4, 2],
    [4, 4, 3],
    [4, 4, 4],
    [2, 2, 2],
    [2, 2, 2],
    [2, 2, 2],
];

const RSD_LEVEL_2A: [f32; 2] = [
    -0.47f32, 0.47f32,
];

const RSD_LEVEL_2B: [f32; 2] = [
    -0.645f32, 0.645f32,
];

const RSD_LEVEL_3: [f32; 3] = [
    -0.645f32, 0.0f32, 0.645f32,
];

const RSD_LEVEL_5: [f32; 5] = [
    -0.875f32, -0.375f32, 0.0f32, 0.375f32, 0.875f32,
];

const RSD_LEVEL_8: [f32; 8] = [
    -1.0f32, -0.625f32, -0.291666667f32, 0.0f32, 0.25f32, 0.5f32, 0.75f32, 1.0f32,
];

const RSD_LEVEL_16: [f32; 16] = [
    -1.3125f32, -1.1375f32, -0.9625f32, -0.7875f32, -0.6125f32, -0.4375f32, -0.2625f32, -0.0875f32,
    0.0875f32, 0.2625f32, 0.4375f32, 0.6125f32, 0.7875f32, 0.9625f32, 1.1375f32, 1.3125f32,
];

const SYNTH_ENV: [f32; 32] = [
    0.00240763666390f32, 0.00960735979838f32, 0.02152983213390f32, 0.03806023374436f32, 0.05903936782582f32, 0.08426519384873f32, 0.11349477331863f32, 0.14644660940673f32,
    0.18280335791818f32, 0.22221488349020f32, 0.26430163158700f32, 0.30865828381746f32, 0.35485766137277f32, 0.40245483899194f32, 0.45099142983522f32, 0.5f32,
    0.54900857016478f32, 0.59754516100806f32, 0.64514233862723f32, 0.69134171618254f32, 0.73569836841300f32, 0.77778511650980f32, 0.81719664208182f32, 0.85355339059327f32,
    0.88650522668137f32, 0.91573480615127f32, 0.94096063217418f32, 0.96193976625564f32, 0.97847016786610f32, 0.99039264020162f32, 0.99759236333610f32, 1.0f32,
];

const CORR_CF: [[f32; 11]; 32] = [
    [-0.01179f32, 0.04281f32, 0.46712f32, 0.46345f32, -3.94525f32, 3.94525f32, -0.46345f32, -0.46712f32, -0.04281f32, 0.01179f32, -0.00299f32],
    [-0.00929f32, 0.04882f32, 0.45252f32, 0.37972f32, -3.85446f32, 4.03189f32, -0.55069f32, -0.48040f32, -0.03599f32, 0.01445f32, -0.00229f32],
    [-0.00696f32, 0.05403f32, 0.43674f32, 0.29961f32, -3.75975f32, 4.11413f32, -0.64135f32, -0.49221f32, -0.02834f32, 0.01726f32, -0.00156f32],
    [-0.00481f32, 0.05847f32, 0.41993f32, 0.22319f32, -3.66138f32, 4.19175f32, -0.73529f32, -0.50241f32, -0.01983f32, 0.02021f32, -0.00080f32],
    [-0.00284f32, 0.06216f32, 0.40224f32, 0.15053f32, -3.55963f32, 4.26452f32, -0.83239f32, -0.51085f32, -0.01047f32, 0.02328f32, -0.00003f32],
    [-0.00105f32, 0.06515f32, 0.38378f32, 0.08168f32, -3.45475f32, 4.33225f32, -0.93249f32, -0.51738f32, -0.00024f32, 0.02646f32, 0.00074f32],
    [0.00054f32, 0.06745f32, 0.36471f32, 0.01668f32, -3.34703f32, 4.39475f32, -1.03543f32, -0.52184f32, 0.01085f32, 0.02973f32, 0.00152f32],
    [0.00195f32, 0.06912f32, 0.34515f32, -0.04445f32, -3.23676f32, 4.45185f32, -1.14105f32, -0.52410f32, 0.02280f32, 0.03306f32, 0.00228f32],
    [0.00318f32, 0.07017f32, 0.32521f32, -0.10168f32, -3.12422f32, 4.50339f32, -1.24914f32, -0.52400f32, 0.03561f32, 0.03643f32, 0.00302f32],
    [0.00422f32, 0.07065f32, 0.30503f32, -0.15503f32, -3.00969f32, 4.54921f32, -1.35952f32, -0.52141f32, 0.04925f32, 0.03981f32, 0.00373f32],
    [0.00508f32, 0.07061f32, 0.28471f32, -0.20450f32, -2.89348f32, 4.58919f32, -1.47197f32, -0.51618f32, 0.06370f32, 0.04319f32, 0.00440f32],
    [0.00577f32, 0.07007f32, 0.26436f32, -0.25013f32, -2.77587f32, 4.62321f32, -1.58627f32, -0.50818f32, 0.07895f32, 0.04652f32, 0.00501f32],
    [0.00629f32, 0.06909f32, 0.24410f32, -0.29194f32, -2.65716f32, 4.65118f32, -1.70219f32, -0.49727f32, 0.09494f32, 0.04979f32, 0.00556f32],
    [0.00666f32, 0.06769f32, 0.22400f32, -0.33000f32, -2.53764f32, 4.67302f32, -1.81949f32, -0.48335f32, 0.11166f32, 0.05295f32, 0.00604f32],
    [0.00687f32, 0.06592f32, 0.20416f32, -0.36435f32, -2.41760f32, 4.68866f32, -1.93791f32, -0.46627f32, 0.12904f32, 0.05597f32, 0.00642f32],
    [0.00694f32, 0.06383f32, 0.18468f32, -0.39506f32, -2.29732f32, 4.69806f32, -2.05720f32, -0.44593f32, 0.14705f32, 0.05881f32, 0.00671f32],
    [0.00689f32, 0.06144f32, 0.16561f32, -0.42223f32, -2.17710f32, 4.70120f32, -2.17710f32, -0.42223f32, 0.16561f32, 0.06144f32, 0.00689f32],
    [0.00671f32, 0.05881f32, 0.14705f32, -0.44593f32, -2.05720f32, 4.69806f32, -2.29732f32, -0.39506f32, 0.18468f32, 0.06383f32, 0.00694f32],
    [0.00642f32, 0.05597f32, 0.12904f32, -0.46627f32, -1.93791f32, 4.68865f32, -2.41759f32, -0.36435f32, 0.20416f32, 0.06592f32, 0.00687f32],
    [0.00604f32, 0.05295f32, 0.11166f32, -0.48334f32, -1.81949f32, 4.67301f32, -2.53763f32, -0.33000f32, 0.22400f32, 0.06769f32, 0.00666f32],
    [0.00556f32, 0.04979f32, 0.09494f32, -0.49727f32, -1.70219f32, 4.65117f32, -2.65715f32, -0.29194f32, 0.24409f32, 0.06909f32, 0.00629f32],
    [0.00501f32, 0.04652f32, 0.07894f32, -0.50818f32, -1.58627f32, 4.62321f32, -2.77587f32, -0.25013f32, 0.26436f32, 0.07007f32, 0.00577f32],
    [0.00440f32, 0.04319f32, 0.06370f32, -0.51618f32, -1.47197f32, 4.58919f32, -2.89348f32, -0.20450f32, 0.28471f32, 0.07061f32, 0.00508f32],
    [0.00373f32, 0.03981f32, 0.04925f32, -0.52141f32, -1.35952f32, 4.54921f32, -3.00970f32, -0.15503f32, 0.30503f32, 0.07065f32, 0.00422f32],
    [0.00302f32, 0.03643f32, 0.03561f32, -0.52400f32, -1.24915f32, 4.50339f32, -3.12422f32, -0.10168f32, 0.32521f32, 0.07017f32, 0.00318f32],
    [0.00228f32, 0.03306f32, 0.02280f32, -0.52410f32, -1.14105f32, 4.45186f32, -3.23677f32, -0.04445f32, 0.34515f32, 0.06912f32, 0.00195f32],
    [0.00152f32, 0.02973f32, 0.01085f32, -0.52184f32, -1.03544f32, 4.39477f32, -3.34704f32, 0.01668f32, 0.36471f32, 0.06745f32, 0.00054f32],
    [0.00074f32, 0.02646f32, -0.00024f32, -0.51738f32, -0.93249f32, 4.33226f32, -3.45476f32, 0.08168f32, 0.38378f32, 0.06515f32, -0.00105f32],
    [-0.00003f32, 0.02328f32, -0.01047f32, -0.51085f32, -0.83239f32, 4.26452f32, -3.55963f32, 0.15053f32, 0.40224f32, 0.06216f32, -0.00284f32],
    [-0.00080f32, 0.02021f32, -0.01983f32, -0.50241f32, -0.73529f32, 4.19174f32, -3.66138f32, 0.22319f32, 0.41993f32, 0.05847f32, -0.00481f32],
    [-0.00156f32, 0.01726f32, -0.02834f32, -0.49221f32, -0.64135f32, 4.11413f32, -3.75974f32, 0.29961f32, 0.43674f32, 0.05403f32, -0.00696f32],
    [-0.00229f32, 0.01445f32, -0.03599f32, -0.48040f32, -0.55069f32, 4.03188f32, -3.85445f32, 0.37972f32, 0.45251f32, 0.04882f32, -0.00929f32],
];

const QUANT_AMP: [f32; 57] = [
    4.88281250E-04f32, 1.46484375E-03f32, 2.32267031E-03f32, 3.28475167E-03f32, 4.64534014E-03f32, 6.56950334E-03f32, 9.29068029E-03f32, 1.31390067E-02f32,
    1.85813606E-02f32, 2.62780134E-02f32, 3.71627212E-02f32, 5.25560267E-02f32, 7.43254423E-02f32, 1.05112053E-01f32, 1.48650885E-01f32, 2.10224107E-01f32,
    2.97301769E-01f32, 4.20448214E-01f32, 5.94603539E-01f32, 8.40896428E-01f32, 1.18920708E+00f32, 1.68179286E+00f32, 2.37841415E+00f32, 3.36358571E+00f32,
    4.75682831E+00f32, 6.72717142E+00f32, 9.51365662E+00f32, 1.34543428E+01f32, 1.90273132E+01f32, 2.69086857E+01f32, 3.80546265E+01f32, 5.38173714E+01f32,
    7.61092529E+01f32, 1.07634743E+02f32, 1.52218506E+02f32, 2.15269485E+02f32, 3.04437012E+02f32, 4.30538971E+02f32, 6.08874023E+02f32, 8.61077942E+02f32,
    1.21774805E+03f32, 1.72215588E+03f32, 2.43549609E+03f32, 3.44431177E+03f32, 4.87099219E+03f32, 6.88862354E+03f32, 9.74198438E+03f32, 1.37772471E+04f32,
    1.94839688E+04f32, 2.75544941E+04f32, 3.89679375E+04f32, 5.51089883E+04f32, 7.79358750E+04f32, 1.10217977E+05f32, 1.55871750E+05f32, 2.20435953E+05f32,
    0.00000000E+00f32,
];

const ST_COEFF: [f32; 34] = [
    2.69086857E+01f32, 2.69086857E+01f32, 1.34543419E+01f32, 6.72717142E+00f32, 3.36358571E+00f32, 1.68179286E+00f32, 8.40896428E-01f32, 5.94603479E-01f32,
    4.20448214E-01f32, 2.97301799E-01f32, 2.10224107E-01f32, 1.48650900E-01f32, 1.05112098E-01f32, 7.43253976E-02f32, 5.25560006E-02f32, 3.71626988E-02f32,
    3.12500000E-02f32, 2.62780003E-02f32, 1.85813997E-02f32, 1.31390002E-02f32, 9.29069985E-03f32, 6.56950008E-03f32, 4.64530010E-03f32, 3.28480010E-03f32,
    2.32270011E-03f32, 1.64240005E-03f32, 1.16130000E-03f32, 5.80699998E-04f32, 2.90299999E-04f32, 1.45200000E-04f32, 7.25999998E-05f32, 3.62999999E-05f32,
    1.82000003E-05f32, 0.00000000E+00f32,
];

const LONG_WINDOW: [f32; 128] = [
    0.00000000E+00f32, 7.42882412E-06f32, 5.28020973E-05f32, 1.71007006E-04f32, 3.96653224E-04f32, 7.63946096E-04f32, 1.30655791E-03f32, 2.05750111E-03f32,
    3.04900459E-03f32, 4.31239139E-03f32, 5.87796280E-03f32, 7.77488295E-03f32, 1.00310687E-02f32, 1.26730874E-02f32, 1.57260559E-02f32, 1.92135461E-02f32,
    2.31574941E-02f32, 2.75781266E-02f32, 3.24938744E-02f32, 3.79213169E-02f32, 4.38751020E-02f32, 5.03679104E-02f32, 5.74104004E-02f32, 6.50111660E-02f32,
    7.31767192E-02f32, 8.19114447E-02f32, 9.12176073E-02f32, 1.01095326E-01f32, 1.11542597E-01f32, 1.22555278E-01f32, 1.34127125E-01f32, 1.46249816E-01f32,
    1.58912972E-01f32, 1.72104210E-01f32, 1.85809180E-01f32, 2.00011641E-01f32, 2.14693516E-01f32, 2.29834959E-01f32, 2.45414421E-01f32, 2.61408776E-01f32,
    2.77793378E-01f32, 2.94542134E-01f32, 3.11627686E-01f32, 3.29021394E-01f32, 3.46693635E-01f32, 3.64613682E-01f32, 3.82750064E-01f32, 4.01070446E-01f32,
    4.19541985E-01f32, 4.38131332E-01f32, 4.56804723E-01f32, 4.75528270E-01f32, 4.94267941E-01f32, 5.12989700E-01f32, 5.31659782E-01f32, 5.50244689E-01f32,
    5.68711281E-01f32, 5.87027133E-01f32, 6.05160415E-01f32, 6.23080134E-01f32, 6.40756190E-01f32, 6.58159554E-01f32, 6.75262392E-01f32, 6.92038059E-01f32,
    7.08461344E-01f32, 7.24508464E-01f32, 7.40157187E-01f32, 7.55386829E-01f32, 7.70178556E-01f32, 7.84515142E-01f32, 7.98381269E-01f32, 8.11763465E-01f32,
    8.24650168E-01f32, 8.37031603E-01f32, 8.48900259E-01f32, 8.60250235E-01f32, 8.71077836E-01f32, 8.81381273E-01f32, 8.91160548E-01f32, 9.00417745E-01f32,
    9.09156621E-01f32, 9.17382956E-01f32, 9.25104082E-01f32, 9.32328999E-01f32, 9.39068437E-01f32, 9.45334494E-01f32, 9.51140642E-01f32, 9.56501782E-01f32,
    9.61433768E-01f32, 9.65953648E-01f32, 9.70079303E-01f32, 9.73829389E-01f32, 9.77223217E-01f32, 9.80280578E-01f32, 9.83021557E-01f32, 9.85466540E-01f32,
    9.87635851E-01f32, 9.89549816E-01f32, 9.91228402E-01f32, 9.92691338E-01f32, 9.93957877E-01f32, 9.95046616E-01f32, 9.95975435E-01f32, 9.96761382E-01f32,
    9.97420728E-01f32, 9.97968733E-01f32, 9.98419642E-01f32, 9.98786569E-01f32, 9.99081731E-01f32, 9.99315977E-01f32, 9.99499321E-01f32, 9.99640644E-01f32,
    9.99747574E-01f32, 9.99826968E-01f32, 9.99884665E-01f32, 9.99925494E-01f32, 9.99953628E-01f32, 9.99972343E-01f32, 9.99984324E-01f32, 9.99991655E-01f32,
    9.99995887E-01f32, 9.99998152E-01f32, 9.99999285E-01f32, 9.99999762E-01f32, 9.99999940E-01f32, 1.00000000E+00f32, 1.00000000E+00f32, 1.00000000E+00f32,
];

const LFE_STEP_SIZE_16: [f32; 101] = [
    2.1362956633198035E-004f32, 2.4414807580797754E-004f32, 2.7466658528397473E-004f32, 2.7466658528397473E-004f32, 3.0518509475997192E-004f32, 3.3570360423596911E-004f32, 3.9674062318796350E-004f32, 4.2725913266396069E-004f32,
    4.5777764213995788E-004f32, 5.1881466109195227E-004f32, 5.7985168004394665E-004f32, 6.1037018951994385E-004f32, 6.7140720847193823E-004f32, 7.6296273689992981E-004f32, 8.2399975585192419E-004f32, 9.1555528427991577E-004f32,
    1.0071108127079073E-003f32, 1.0986663411358989E-003f32, 1.2207403790398877E-003f32, 1.3428144169438765E-003f32, 1.4648884548478652E-003f32, 1.6174810022278512E-003f32, 1.7700735496078372E-003f32, 1.9531846064638203E-003f32,
    2.1362956633198035E-003f32, 2.3499252296517838E-003f32, 2.5940733054597613E-003f32, 2.8687398907437361E-003f32, 3.1434064760277108E-003f32, 3.4485915707876827E-003f32, 3.7842951750236518E-003f32, 4.1810357982116153E-003f32,
    4.6082949308755760E-003f32, 5.0660725730155339E-003f32, 5.5543687246314890E-003f32, 6.1037018951994385E-003f32, 6.7445905941953795E-003f32, 7.4159978026673177E-003f32, 8.1484420300912512E-003f32, 8.9419232764671782E-003f32,
    9.8574785607470940E-003f32, 1.0834070863979004E-002f32, 1.1932737205114903E-002f32, 1.3122959074678793E-002f32, 1.4435254982146673E-002f32, 1.5869624927518540E-002f32, 1.7456587420270394E-002f32, 1.9196142460402233E-002f32,
    2.1118808557390057E-002f32, 2.3224585711233862E-002f32, 2.5543992431409649E-002f32, 2.8107547227393413E-002f32, 3.0915250099185155E-002f32, 3.4028138065736867E-002f32, 3.7415692617572556E-002f32, 4.1169469283120215E-002f32,
    4.5258949552903834E-002f32, 4.9806207464827418E-002f32, 5.4780724509414958E-002f32, 6.0274056215094456E-002f32, 6.6286202581865905E-002f32, 7.2908719138157288E-002f32, 8.0202642902920618E-002f32, 8.8229010895107887E-002f32,
    9.7048860133671075E-002f32, 1.0675374614703818E-001f32, 1.1743522446363720E-001f32, 1.2918485061189611E-001f32, 1.4209418012024294E-001f32, 1.5628528702658162E-001f32, 1.7191076387829218E-001f32, 1.8912320322275461E-001f32,
    2.0804467909787286E-001f32, 2.2882778405102694E-001f32, 2.5171666615802485E-001f32, 2.7689443647572254E-001f32, 3.0457472457045198E-001f32, 3.3503219702749720E-001f32, 3.6854152043214211E-001f32, 4.0537736136967073E-001f32,
    4.4593646046327096E-001f32, 4.9052400280770286E-001f32, 5.3956724753563035E-001f32, 5.9352397228919340E-001f32, 6.5288247322000792E-001f32, 7.1816156498916595E-001f32, 7.9000213629566329E-001f32, 8.6898403881954400E-001f32,
    9.5590075380718409E-001f32, 1.0514847254860074E+000f32, 1.1566209906308176E+000f32, 1.2722861415448470E+000f32, 1.3995178075502792E+000f32, 1.5394756920072024E+000f32, 1.6934110538041323E+000f32, 1.8627582628864405E+000f32,
    2.0490432447279274E+000f32, 2.2539445173497725E+000f32, 2.4793237098300120E+000f32, 2.7272865993224893E+000f32, 3.0000000000000000E+000f32,
];

const LFE_STEP_SIZE_24: [f32; 144] = [
    3.5762791128491298E-006f32, 3.9339070241340428E-006f32, 4.4107442391805934E-006f32, 4.7683721504655064E-006f32, 5.2452093655120570E-006f32, 5.8412558843202453E-006f32, 6.4373024031284336E-006f32, 7.0333489219366219E-006f32,
    7.7486047445064479E-006f32, 8.4638605670762738E-006f32, 9.4175349971693751E-006f32, 1.0252000123500839E-005f32, 1.1324883857355578E-005f32, 1.2516976894971954E-005f32, 1.3709069932588331E-005f32, 1.5139581577727983E-005f32,
    1.6570093222867636E-005f32, 1.8239023475530564E-005f32, 2.0146372335716766E-005f32, 2.2053721195902969E-005f32, 2.4318697967374082E-005f32, 2.6702884042606836E-005f32, 2.9444698029124504E-005f32, 3.2305721319403807E-005f32,
    3.5643581824729662E-005f32, 3.9100651633817152E-005f32, 4.3034558657951193E-005f32, 4.7326093593370149E-005f32, 5.2094465743835655E-005f32, 5.7339675109347712E-005f32, 6.3061721689906320E-005f32, 6.9379814789273121E-005f32,
    7.6293954407448102E-005f32, 8.3923349848192912E-005f32, 9.2268001111507552E-005f32, 1.0156632680491529E-004f32, 1.1169911762465449E-004f32, 1.2290479217824841E-004f32, 1.3518335046569711E-004f32, 1.4865400179076216E-004f32,
    1.6355516476096688E-004f32, 1.7988683937631122E-004f32, 1.9788744424431852E-004f32, 2.1767618866875036E-004f32, 2.3949149125713007E-004f32, 2.6345256131321922E-004f32, 2.8979781744454115E-004f32, 3.1876567825861912E-004f32,
    3.5059456236297636E-004f32, 3.8564209766889782E-004f32, 4.2426591208766842E-004f32, 4.6670442422681142E-004f32, 5.1331526199761173E-004f32, 5.6469447191887759E-004f32, 6.2108047259813216E-004f32, 6.8318851985794547E-004f32,
    7.5149545091336386E-004f32, 8.2671652158695713E-004f32, 9.0932856909377204E-004f32, 1.0002852678639017E-003f32, 1.1003018737199156E-003f32, 1.2103320610919071E-003f32, 1.3314487137137310E-003f32, 1.4646055060154803E-003f32,
    1.6109945310347714E-003f32, 1.7721655097205054E-003f32, 1.9493105351102991E-003f32, 2.1442177467605765E-003f32, 2.3586752842277626E-003f32, 2.5945904963720436E-003f32, 2.8539899413573674E-003f32, 3.1393770145627278E-003f32,
    3.4533743206708813E-003f32, 3.7987236736683454E-003f32, 4.1785245154529228E-003f32, 4.5963531251374630E-003f32, 5.0560242004423382E-003f32, 5.5617100669992049E-003f32, 6.1178214690472445E-003f32, 6.7296036159519689E-003f32,
    7.4025401356864135E-003f32, 8.1428299120461841E-003f32, 8.9571486660419298E-003f32, 9.8527681652031147E-003f32, 1.0838033060793050E-002f32, 1.1921884050593860E-002f32, 1.3114096297513997E-002f32, 1.4425517848195773E-002f32,
    1.5868069633015350E-002f32, 1.7454864675386508E-002f32, 1.9200327301064409E-002f32, 2.1120431556753107E-002f32, 2.3232462791498040E-002f32, 2.5555613703204836E-002f32, 2.8111222757246822E-002f32, 3.0922297349250002E-002f32,
    3.4014586688826884E-002f32, 3.7415985753057691E-002f32, 4.1157608170224208E-002f32, 4.5273428591898514E-002f32, 4.9800759530157987E-002f32, 5.4780847404104160E-002f32, 6.0258872539862694E-002f32, 6.6284783635709721E-002f32,
    7.2913297762071824E-002f32, 8.0204615617348624E-002f32, 8.8225017574431602E-002f32, 9.7047578936526643E-002f32, 1.0675228914645780E-001f32, 1.1742748229831246E-001f32, 1.2917031397465634E-001f32, 1.4208735729305236E-001f32,
    1.5629603341770570E-001f32, 1.7192568444319778E-001f32, 1.8911816944100493E-001f32, 2.0803001022696618E-001f32, 2.2883310661710579E-001f32, 2.5171640535788598E-001f32, 2.7688804589367461E-001f32, 3.0457679087839018E-001f32,
    3.3503452957088109E-001f32, 3.6853794676517804E-001f32, 4.0539174144169587E-001f32, 4.4593089174400469E-001f32, 4.9052399283933557E-001f32, 5.3957635636047796E-001f32, 5.9353406352210802E-001f32, 6.5288742219059737E-001f32,
    7.1817609288407480E-001f32, 7.8999373793527339E-001f32, 8.6899314749159184E-001f32, 9.5589243839889027E-001f32, 1.0514817299225008E+000f32, 1.1566298194682383E+000f32, 1.2722928848615747E+000f32, 1.3995221137430804E+000f32,
    1.5394743131964581E+000f32, 1.6934218041207556E+000f32, 1.8627639845328312E+000f32, 2.0490403233814627E+000f32, 2.2539444272451910E+000f32, 2.4793389414952922E+000f32, 2.7272728356448215E+000f32, 2.9999998807906962E+000f32,
];

const BANK_COEFF: [f32; 10] = [
    0.022810893f32, 0.41799772f32, 0.90844810f32, 0.99973983f32, 0.068974845f32, 0.34675997f32, 0.29396889f32, 0.19642374f32,
    0.308658270f32, 0.038060233f32,
];

const LFE_IIR: [[f32; 4]; 5] = [
    [-0.98618466f32, 1.9861259f32, 1.0f32, -1.9840510f32],
    [-0.98883152f32, 1.9887193f32, 1.0f32, -1.9979848f32],
    [-0.99252087f32, 1.9923381f32, 1.0f32, -1.9990897f32],
    [-0.99591690f32, 1.9956781f32, 1.0f32, -1.9993745f32],
    [-0.99872285f32, 1.9984550f32, 1.0f32, -1.9994639f32],
];

/// Tail of `ff_dca_vlc_src_tables` (dcahuff.c): the 12 LBR VLC code
/// length/symbol tables, entries 2709..3043 of the full array.
const VLC_SRC_TABLES_TAIL: [[u8; 2]; 334] = [
    [5, 3], [4, 3], [19, 8], [33, 12], [31, 12], [28, 11], [34, 14], [37, 14], [35, 15], [0, 15], [36, 14], [32, 12], [30, 11], [24, 9], [22, 8], [23, 9],
    [29, 10], [27, 10], [17, 6], [14, 5], [7, 4], [12, 5], [1, 6], [26, 9], [3, 9], [25, 8], [20, 7], [8, 4], [10, 4], [13, 4], [15, 6], [16, 6],
    [18, 6], [21, 6], [11, 4], [9, 3], [6, 3], [4, 4], [7, 4], [10, 4], [3, 10], [27, 10], [29, 10], [28, 10], [22, 8], [21, 7], [15, 6], [14, 5],
    [8, 4], [16, 6], [19, 7], [23, 8], [26, 9], [30, 10], [33, 13], [34, 14], [0, 14], [32, 12], [31, 11], [12, 5], [5, 3], [9, 3], [1, 4], [20, 7],
    [25, 8], [24, 8], [18, 6], [17, 5], [6, 3], [11, 4], [13, 4], [14, 7], [17, 7], [15, 7], [23, 9], [28, 10], [29, 11], [30, 13], [0, 13], [31, 12],
    [25, 8], [10, 5], [8, 4], [9, 4], [4, 4], [22, 8], [3, 8], [21, 8], [26, 9], [27, 9], [12, 6], [11, 5], [16, 7], [18, 7], [20, 8], [24, 8],
    [19, 7], [13, 5], [5, 3], [1, 2], [6, 3], [7, 3], [8, 6], [2, 6], [7, 6], [23, 7], [12, 7], [5, 4], [10, 6], [20, 8], [25, 9], [26, 10],
    [27, 11], [0, 11], [22, 7], [9, 5], [13, 6], [17, 6], [4, 5], [14, 6], [19, 7], [24, 7], [3, 6], [11, 6], [21, 6], [18, 6], [16, 6], [15, 6],
    [6, 3], [1, 1], [2, 2], [7, 7], [15, 8], [21, 8], [3, 6], [6, 6], [13, 7], [14, 8], [18, 8], [4, 4], [5, 5], [11, 7], [10, 7], [20, 6],
    [12, 8], [16, 9], [22, 10], [0, 10], [17, 7], [19, 6], [8, 6], [9, 6], [1, 1], [3, 3], [11, 6], [16, 9], [17, 10], [18, 11], [19, 12], [0, 12],
    [15, 8], [14, 7], [9, 5], [7, 4], [2, 3], [4, 3], [1, 3], [5, 3], [12, 6], [13, 6], [10, 5], [8, 4], [6, 3], [2, 2], [3, 3], [4, 4],
    [5, 5], [6, 6], [0, 6], [1, 1], [2, 2], [1, 2], [3, 4], [7, 4], [6, 5], [5, 6], [0, 6], [4, 4], [8, 2], [12, 4], [17, 4], [1, 6],
    [8, 6], [9, 5], [20, 7], [3, 7], [5, 6], [6, 6], [2, 7], [22, 9], [23, 10], [0, 10], [21, 8], [11, 4], [19, 5], [7, 6], [4, 6], [16, 3],
    [10, 4], [18, 4], [15, 3], [13, 3], [14, 3], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [0, 5], [2, 3], [1, 3], [5, 3], [14, 8], [20, 9],
    [26, 10], [25, 12], [32, 12], [19, 11], [16, 8], [24, 9], [17, 9], [12, 7], [13, 7], [9, 5], [7, 4], [3, 2], [4, 3], [8, 6], [11, 6], [18, 8],
    [15, 8], [30, 11], [36, 13], [34, 13], [29, 13], [0, 13], [21, 10], [28, 10], [23, 10], [22, 8], [10, 6], [6, 4], [14, 4], [11, 6], [19, 7], [9, 7],
    [13, 5], [10, 6], [20, 8], [8, 8], [6, 10], [23, 11], [0, 11], [21, 9], [7, 8], [12, 5], [18, 4], [16, 2], [15, 2], [17, 2], [4, 4], [3, 4],
    [8, 4], [14, 8], [7, 9], [9, 10], [22, 10], [12, 7], [16, 9], [11, 10], [13, 11], [17, 13], [15, 13], [24, 13], [0, 13], [18, 9], [20, 10], [2, 10],
    [5, 7], [10, 5], [1, 2], [6, 1], [3, 2], [2, 2], [4, 3], [5, 4], [6, 5], [11, 11], [13, 12], [17, 12], [19, 14], [14, 14], [18, 13], [15, 13],
    [16, 14], [0, 14], [12, 11], [10, 9], [9, 8], [8, 7], [7, 6], [1, 2], [18, 3], [15, 4], [19, 5], [14, 6], [13, 8], [12, 10], [11, 12], [0, 12],
    [22, 11], [21, 9], [20, 7], [16, 2], [17, 1], [1, 3], [5, 4], [6, 5], [7, 6], [4, 6], [4, 3], [0, 3], [2, 2], [3, 2],
];

