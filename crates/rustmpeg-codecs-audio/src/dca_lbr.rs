//! `libavcodec/dca_lbr.c` — literal port of the DTS Express (LBR) decoder.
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
//! - `ff_side_data_update_matrix_encoding(frame, AV_MATRIX_ENCODING_NONE)`
//!   and the `avctx->profile`/`bit_rate`/`bits_per_raw_sample` stores are
//!   not represented (no side data is ever added on this path).

use std::sync::OnceLock;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{
    ff_vlc_init_from_lengths_flags, VlcData, VlcTable, VLC_INIT_LE,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AVBuffer, AVRational, AVFrame, AVPacket, AV_SAMPLE_FMT_FLTP, AVERROR_EOF,
    vector_fmul_add, vector_fmul_reverse,
};

use crate::dca_exss::DcaExssAsset;
use crate::dca_ext_tables::*;
use crate::tx::FullImdct;

#[path = "dca_tables.rs"]
mod dca_tables;
use dca_tables::VLC_SRC_TABLES;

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
const AVERROR_PATCHWELCOME: i32 = -0x3F8A1C74;
const AVERROR_ENOMEM: i32 = -12;

/// `LBRFlags` (dca_lbr.c).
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

/// `LBRChunkTypes` (dca_lbr.c).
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
    0x4,    // AV_CH_LAYOUT_MONO
    0x3,    // AV_CH_LAYOUT_STEREO
    0x7,    // AV_CH_LAYOUT_SURROUND
    0x600,  // AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT
    0x604,  // AV_CH_FRONT_CENTER | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT
    0x603,  // AV_CH_LAYOUT_2_2
    0x607,  // AV_CH_LAYOUT_5POINT0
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
/// this module self-contained (the dca_exss one is private).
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
        debug_assert_eq!(VLC_SRC_TABLES.len(), 3043);
        let src = &VLC_SRC_TABLES[CORE_VLC_ENTRIES..];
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

    imdct: Option<FullImdct>,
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
        let mut diff: u32 = 0;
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
                let main_amp = parse_vlc(
                    gb,
                    &vlcs.tnl_scf,
                    DCA_TNL_SCF_VLC_BITS,
                    2,
                ) + self.tonal_scf[FREQ_TO_SB[(freq >> (7 - group as i32)) as usize] as usize] as i32
                    + self.limited_range
                    - 2;
                amp[main_ch] = if main_amp < AMP_MAX {
                    main_amp as u32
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

                    let shift = PH0_SHIFT[((t.x_freq & 3) * 2 + (freq & 1) as u8) as usize] as i32
                        - ((t.ph_rot as i32) << (5 - group as i32) - t.ph_rot as i32);

                    for ch in 0..self.nchannels as usize {
                        t.amp[ch] = if amp[ch] < AMP_MAX as u32 {
                            amp[ch] as u8
                        } else {
                            0
                        };
                        t.phs[ch] = (128i64
                            - phs[ch] as i64 * 32
                            + shift as i64) as u8;
                    }
                }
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
        let mut nblocks: i32;
        let mut coding_method: u32;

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
        let mut nsubbands = SCF_TO_GRID_2[(self.nsubbands - 1) as usize] as i32 + 1;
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
        self.imdct = Some(FullImdct::new(n, scale_t as f64));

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

    /// `parse_decoder_init` (dca_lbr.c). `gb` is positioned after the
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
                    let checksum = cur.get_be16() as u32;
                    let mut res = chunk_id as u32;
                    res += ((chunk_len >> 8) & 0xff) as u32;
                    res += (chunk_len & 0xff) as u32;
                    for i in 0..chunk_len.saturating_sub(2) {
                        res = res.wrapping_add(cur.buf[i] as u32);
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
                lbr_chunk::LBR_CHUNK_SCF | lbr_chunk::LBR_CHUNK_TONAL | lbr_chunk::LBR_CHUNK_TONAL_SCF => {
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
                lbr_chunk::LBR_CHUNK_RES_GRID_LR
                | 0x31 // LBR_CHUNK_RES_GRID_LR + 1
                | 0x32 => {
                    // LBR_CHUNK_RES_GRID_LR + 2
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_GRID_LR) as usize;
                    chunk_grid1[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_GRID_HR
                | 0x41 // LBR_CHUNK_RES_GRID_HR + 1
                | 0x42 => {
                    // LBR_CHUNK_RES_GRID_HR + 2
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_GRID_HR) as usize;
                    chunk_hr_grid[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_TS_1
                | 0x51 // LBR_CHUNK_RES_TS_1 + 1
                | 0x52 => {
                    // LBR_CHUNK_RES_TS_1 + 2
                    let i = (chunk_id - lbr_chunk::LBR_CHUNK_RES_TS_1) as usize;
                    chunk_ts1[i] = LbrChunk {
                        id: chunk_id,
                        data: cdata,
                    };
                }
                lbr_chunk::LBR_CHUNK_RES_TS_2
                | 0x61 // LBR_CHUNK_RES_TS_2 + 1
                | 0x62 => {
                    // LBR_CHUNK_RES_TS_2 + 2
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

    /// `predict` (dca_lbr.c).
    fn predict(samples: &mut [f32], coeff: &[f32; 8], nsamples: usize) {
        for i in 0..nsamples {
            let mut res = 0.0f32;
            for j in 0..8 {
                res += coeff[j] * samples[i - j - 1];
            }
            samples[i] -= res;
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
            let buf = &mut self.ts_buffer[off..off + DCA_LBR_TIME_SAMPLES];
            if sb < 2 {
                let c1 = self.lpc_coeff[f ^ 1][ch][sb][1];
                let c0 = self.lpc_coeff[f][ch][sb][0];
                let c1b = self.lpc_coeff[f][ch][sb][1];
                Self::predict(buf, &c1, 16);
                Self::predict(&mut buf[16..], &c0, 64);
                Self::predict(&mut buf[80..], &c1b, 48);
            } else {
                let c1 = self.lpc_coeff[f ^ 1][ch][sb][0];
                let c0 = self.lpc_coeff[f][ch][sb][0];
                Self::predict(buf, &c1, 16);
                Self::predict(&mut buf[16..], &c0, 112);
            }
        }
    }

    /// `filter_ts` (dca_lbr.c).
    fn filter_ts(&mut self, ch1: usize, ch2: usize) {
        let vlcs = lbr_vlcs();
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
        let _ = vlcs;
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

            let imdct = self.imdct.as_mut().unwrap();
            imdct.imdct(&mut result, &values);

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
        let mut channel_mask = CHANNEL_LAYOUTS[ch_conf as usize];
        if self.flags & lbr_flag::LBR_FLAG_LFE_PRESENT != 0 {
            channel_mask |= 0x8; // AV_CH_LOW_FREQUENCY
        }
        let nchannels = channel_mask.count_ones();

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.channels = nchannels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = 1024 << self.freq_range;
        frame.channel_layout = channel_mask;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        let nb = frame.nb_samples as usize;
        for i in 0..nchannels as usize {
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

            if ch1 < nchannels as usize {
                let mut buf = vec![0.0f32; nb];
                self.transform_channel(ch1, &mut buf);
                write_plane(&mut frame, reorder[ch1] as usize, &buf);
            }
            if ch1 != ch2 && ch2 < nchannels as usize {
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
}

/// Write interleaved-planar f32 samples into one AVFrame plane (LE bytes).
fn write_plane(frame: &mut AVFrame, ch: usize, samples: &[f32]) {
    let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = frame.buf[ch].as_mut().expect("plane buffer");
    let dst = buf.as_mut_slice();
    dst[..bytes.len()].copy_from_slice(&bytes);
}

/// `DCA_SPEAKER_PAIR_LFE1` / `DCA_SPEAKER_PAIR_LR` (dca.h) — pair masks.
const DCA_SPEAKER_PAIR_LFE1: u32 = 0x0008;
const DCA_SPEAKER_PAIR_LR: u32 = 0x0002;
/// `DCA_SPEAKER_LAYOUT_STEREO` (dca.h) — speaker mask L|R.
const DCA_SPEAKER_LAYOUT_STEREO: u32 = (1 << 1) | (1 << 2);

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
fn lfe_iir(output: &mut [f32], input: &[f32; 64], iir: &[[f32; 4]; 5], hist: &mut [[f32; 2]; 5], factor: usize) {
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
        self.pos += 1;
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

// `ff_dca_lbr_close` is the Drop equivalent: the C version frees the
// buffers and resets sample_rate. Rust drops the Vec automatically; the
// sample_rate reset is exposed for API parity.
impl DcaLbrDecoder {
    /// `ff_dca_lbr_close` (dca_lbr.c).
    pub fn close(&mut self) {
        self.sample_rate = 0;
        self.ts_buffer.clear();
        self.imdct = None;
    }
}

impl Decoder for DcaLbrDecoder {
    fn open(&mut self, _par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<(), i32> {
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
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS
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
        assert_eq!(v.tnl_grp[0].max_len() > 0, true);
        assert_eq!(v.rsd.max_len() > 0, true);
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
