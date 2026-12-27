//! `libavcodec/dca_xll.c` — literal port of the DTS-HD Master Audio (XLL)
//! lossless decoder.
//!
//! Differences from the C original are limited to Rust API adaptation:
//! - The bitstream reader is `rustmpeg_bitstream::reader::GetBitContext`
//!   (big-endian, the XLL default). The C `GetBitContext gb` member is
//!   threaded through the parse helpers as a `&mut GetBitContext`.
//! - The C `av_fast_malloc` sample/NAVI/PBR buffers are `Vec`s. The band
//!   sample pointers become per-band `Vec<Vec<i32>>`; band 0 carries the
//!   8-sample decimator-history prefix when `nfreqbands > 1`, exactly like
//!   the C `sample_buffer[0] + ndecisamples` layout. The frequency-band
//!   assembly output (C `sample_buffer[2]`) is `DcaXllChSet.assembled`.
//! - The C `DCAContext` core fields the XLL code touches are grouped in
//!   [`DcaXllCore`] (packet flags, request_channel_layout, ch_mask,
//!   output_rate, npcmsamples, output_samples). `ff_dca_core_map_spkr` is
//!   ported as a method.
//! - `avctx` logging is omitted; error codes are preserved.
//! - `ff_side_data_update_matrix_encoding` / `ff_dca_export_downmix_matrix`
//!   are not represented (no side data is ever added on this path).
//! - `ff_dca_check_crc` is a no-op (default err_recognition has no
//!   CRCCHECK/CAREFUL), matching the existing dca_exss.rs policy.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{
    AVBuffer, AVRational, AVFrame, AVPacket, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
};

use crate::dca_exss::DcaExssAsset;
use crate::dca_ext_tables::*;

#[path = "dca_tables.rs"]
mod dca_tables;
use dca_tables::{DMIXTABLE, DMIX_PRIMARY_NCH};

/// `DCA_XLL_CHSETS_MAX` (dca_xll.h).
const DCA_XLL_CHSETS_MAX: usize = 3;
/// `DCA_XLL_CHANNELS_MAX`.
const DCA_XLL_CHANNELS_MAX: usize = 8;
/// `DCA_XLL_BANDS_MAX`.
const DCA_XLL_BANDS_MAX: usize = 2;
/// `DCA_XLL_ADAPT_PRED_ORDER_MAX`.
const DCA_XLL_ADAPT_PRED_ORDER_MAX: usize = 16;
/// `DCA_XLL_DECI_HISTORY_MAX`.
const DCA_XLL_DECI_HISTORY_MAX: usize = 8;
/// `DCA_XLL_DMIX_SCALES_MAX`.
const DCA_XLL_DMIX_SCALES_MAX: usize = (DCA_XLL_CHSETS_MAX - 1) * DCA_XLL_CHANNELS_MAX;
/// `DCA_XLL_DMIX_COEFFS_MAX`.
const DCA_XLL_DMIX_COEFFS_MAX: usize = DCA_XLL_DMIX_SCALES_MAX * DCA_XLL_CHANNELS_MAX;
/// `DCA_XLL_PBR_BUFFER_MAX`.
const DCA_XLL_PBR_BUFFER_MAX: usize = 240 << 10;

/// `DCA_PACKET_CORE` / `DCA_PACKET_RECOVERY` (dcadec.h).
const DCA_PACKET_CORE: u32 = 0x01;
const DCA_PACKET_RECOVERY: u32 = 0x10;

/// `DCA_SYNCWORD_XLL` / `DCA_SYNCWORD_XLL_X` / `DCA_SYNCWORD_XLL_X_IMAX`
/// (dca_syncwords.h).
const DCA_SYNCWORD_XLL: u32 = 0x41A2_9547;
const DCA_SYNCWORD_XLL_X: u32 = 0x0200_0850;
const DCA_SYNCWORD_XLL_X_IMAX: u32 = 0xF140_00D0;

const AVERROR_INVALIDDATA: i32 = -1094995529;
const AVERROR_PATCHWELCOME: i32 = -0x3F8A1C74;
const AVERROR_ENOMEM: i32 = -12;
const AVERROR_EINVAL: i32 = -22;
const AVERROR_EAGAIN: i32 = -11;

/// `DCA_DMIX_TYPE_*` (dca.h).
const DCA_DMIX_TYPE_LORO: i32 = 1;
const DCA_DMIX_TYPE_LTRT: i32 = 2;
const DCA_DMIX_TYPE_COUNT: i32 = 7;

/// `DCA_REPR_TYPE_*` (dca.h).
const DCA_REPR_TYPE_LTRT: i32 = 2;
const DCA_REPR_TYPE_LHRH: i32 = 3;

/// `DCA_SPEAKER_*` indices (dca.h).
const DCA_SPEAKER_C: usize = 0;
const DCA_SPEAKER_L: usize = 1;
const DCA_SPEAKER_R: usize = 2;
const DCA_SPEAKER_Ls: usize = 3;
const DCA_SPEAKER_Rs: usize = 4;
const DCA_SPEAKER_LFE1: usize = 5;
const DCA_SPEAKER_Lss: usize = 9;
const DCA_SPEAKER_Rss: usize = 10;
const DCA_SPEAKER_COUNT: usize = 32;

const DCA_SPEAKER_MASK_C: u32 = 1 << DCA_SPEAKER_C;
const DCA_SPEAKER_MASK_L: u32 = 1 << DCA_SPEAKER_L;
const DCA_SPEAKER_MASK_R: u32 = 1 << DCA_SPEAKER_R;
const DCA_SPEAKER_MASK_Ls: u32 = 1 << DCA_SPEAKER_Ls;
const DCA_SPEAKER_MASK_Rs: u32 = 1 << DCA_SPEAKER_Rs;
const DCA_SPEAKER_MASK_LFE1: u32 = 1 << DCA_SPEAKER_LFE1;
const DCA_SPEAKER_MASK_Lss: u32 = 1 << DCA_SPEAKER_Lss;
const DCA_SPEAKER_MASK_Rss: u32 = 1 << DCA_SPEAKER_Rss;

const DCA_SPEAKER_LAYOUT_STEREO: u32 = DCA_SPEAKER_MASK_L | DCA_SPEAKER_MASK_R;
const DCA_SPEAKER_LAYOUT_5POINT0: u32 = 0x607;
const DCA_SPEAKER_LAYOUT_5POINT1: u32 = 0x60F;
const DCA_SPEAKER_LAYOUT_7POINT0_WIDE: u32 = 0x607 | (1 << 17) | (1 << 18);
const DCA_SPEAKER_LAYOUT_7POINT1_WIDE: u32 =
    DCA_SPEAKER_LAYOUT_7POINT0_WIDE | DCA_SPEAKER_MASK_LFE1;

/// `DCA_HAS_STEREO(mask)` (dca.h).
fn dca_has_stereo(mask: u32) -> bool {
    (mask & DCA_SPEAKER_LAYOUT_STEREO) == DCA_SPEAKER_LAYOUT_STEREO
}

/// `av_popcount` (libavutil/common.h).
fn av_popcount(x: u32) -> i32 {
    x.count_ones() as i32
}

/// `ff_dca_sampling_freqs` (dca_sample_rate_tab.h).
const FF_DCA_SAMPLING_FREQS: [u32; 16] = [
    8000, 16000, 32000, 64000, 128000, 22050, 44100, 88200, 176400, 352800, 12000, 24000, 48000,
    96000, 192000, 384000,
];

/// `AV_MATRIX_ENCODING_*` (avcodec.h).
const AV_MATRIX_ENCODING_NONE: i32 = 0;
const AV_MATRIX_ENCODING_DOLBY: i32 = 1;
const AV_MATRIX_ENCODING_DOLBYHEADPHONE: i32 = 2;

/// `AV_EF_EXPLODE` (avcodec.h).
const AV_EF_EXPLODE: i32 = 1 << 3;

/// `ff_dca_check_crc` — no-op (default err_recognition).
fn ff_dca_check_crc(_gb: &mut GetBitContext, _p1: i32, _p2: i32) -> i32 {
    0
}

/// `ff_dca_seek_bits` (dcadec.h).
fn ff_dca_seek_bits(s: &mut GetBitContext, p: i32) -> i32 {
    if p < s.get_bits_count() || p > s.bits_left() + s.get_bits_count() {
        return -1;
    }
    s.skip_bits_long(p - s.get_bits_count());
    0
}

/// `get_sbits_long` (get_bits.h) — not in the bitstream crate.
fn get_sbits_long(gb: &mut GetBitContext, n: i32) -> i32 {
    let v = gb.get_bits_long(n);
    if n >= 32 {
        v as i32
    } else {
        ((v << (32 - n)) as i32) >> (32 - n)
    }
}

/// `get_linear` (dca_xll.c).
fn get_linear(gb: &mut GetBitContext, n: i32) -> i32 {
    let v = gb.get_bits_long(n);
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

/// `get_unary` (unary.h).
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// `get_rice_un` (dca_xll.c).
fn get_rice_un(gb: &mut GetBitContext, k: i32) -> i32 {
    let v = get_unary(gb, 1, gb.bits_left());
    (v << k) | gb.get_bits_long(k) as i32
}

/// `get_rice` (dca_xll.c).
fn get_rice(gb: &mut GetBitContext, k: i32) -> i32 {
    let v = get_rice_un(gb, k);
    (v >> 1) ^ -(v & 1)
}

/// `get_array` (dca_xll.c).
fn get_array(gb: &mut GetBitContext, array: &mut [i32], n: i32) {
    for v in array.iter_mut() {
        *v = gb.get_bits(n) as i32;
    }
}

/// `get_linear_array` (dca_xll.c).
fn get_linear_array(gb: &mut GetBitContext, array: &mut [i32], n: i32) {
    if n == 0 {
        array.fill(0);
    } else {
        for v in array.iter_mut() {
            *v = get_linear(gb, n);
        }
    }
}

/// `get_rice_array` (dca_xll.c).
fn get_rice_array(gb: &mut GetBitContext, array: &mut [i32], k: i32) -> i32 {
    let mut i = 0usize;
    while i < array.len() && gb.bits_left() > k {
        array[i] = get_rice(gb, k);
        i += 1;
    }
    if i < array.len() {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `DCAXllBand` (dca_xll.h).
#[derive(Default, Clone)]
struct DcaXllBand {
    decor_enabled: i32,
    orig_order: [i32; DCA_XLL_CHANNELS_MAX],
    decor_coeff: [i32; DCA_XLL_CHANNELS_MAX / 2],
    adapt_pred_order: [i32; DCA_XLL_CHANNELS_MAX],
    highest_pred_order: i32,
    fixed_pred_order: [i32; DCA_XLL_CHANNELS_MAX],
    adapt_refl_coeff: [[i32; DCA_XLL_ADAPT_PRED_ORDER_MAX]; DCA_XLL_CHANNELS_MAX],
    dmix_embedded: i32,
    lsb_section_size: i32,
    nscalablelsbs: [i32; DCA_XLL_CHANNELS_MAX],
    bit_width_adjust: [i32; DCA_XLL_CHANNELS_MAX],
    /// MSB sample buffers (band 0 carries the decimator-history prefix).
    msb_sample_buffer: Vec<Vec<i32>>,
    /// LSB sample buffers (empty when no LSB section).
    lsb_sample_buffer: Vec<Vec<i32>>,
}

/// `DCAXllChSet` (dca_xll.h).
#[derive(Clone)]
struct DcaXllChSet {
    nchannels: i32,
    residual_encode: i32,
    pcm_bit_res: i32,
    storage_bit_res: i32,
    freq: i32,
    primary_chset: i32,
    dmix_coeffs_present: i32,
    dmix_embedded: i32,
    dmix_type: i32,
    hier_chset: i32,
    hier_ofs: i32,
    dmix_coeff: [i32; DCA_XLL_DMIX_COEFFS_MAX],
    dmix_scale: [i32; DCA_XLL_DMIX_SCALES_MAX],
    dmix_scale_inv: [i32; DCA_XLL_DMIX_SCALES_MAX],
    ch_mask: u32,
    ch_remap: [i32; DCA_XLL_CHANNELS_MAX],
    nfreqbands: i32,
    nabits: i32,
    bands: [DcaXllBand; DCA_XLL_BANDS_MAX],
    seg_common: i32,
    rice_code_flag: [i32; DCA_XLL_CHANNELS_MAX],
    bitalloc_hybrid_linear: [i32; DCA_XLL_CHANNELS_MAX],
    bitalloc_part_a: [i32; DCA_XLL_CHANNELS_MAX],
    bitalloc_part_b: [i32; DCA_XLL_CHANNELS_MAX],
    nsamples_part_a: [i32; DCA_XLL_CHANNELS_MAX],
    deci_history: [[i32; DCA_XLL_DECI_HISTORY_MAX]; DCA_XLL_CHANNELS_MAX],
    /// C `sample_buffer[2]`: interleaved 2x frequency-band assembly output.
    assembled: Vec<Vec<i32>>,
}

impl Default for DcaXllChSet {
    fn default() -> Self {
        Self {
            nchannels: 0,
            residual_encode: 0,
            pcm_bit_res: 0,
            storage_bit_res: 0,
            freq: 0,
            primary_chset: 0,
            dmix_coeffs_present: 0,
            dmix_embedded: 0,
            dmix_type: 0,
            hier_chset: 0,
            hier_ofs: 0,
            dmix_coeff: [0; DCA_XLL_DMIX_COEFFS_MAX],
            dmix_scale: [0; DCA_XLL_DMIX_SCALES_MAX],
            dmix_scale_inv: [0; DCA_XLL_DMIX_SCALES_MAX],
            ch_mask: 0,
            ch_remap: [0; DCA_XLL_CHANNELS_MAX],
            nfreqbands: 0,
            nabits: 0,
            bands: [DcaXllBand::default(), DcaXllBand::default()],
            seg_common: 0,
            rice_code_flag: [0; DCA_XLL_CHANNELS_MAX],
            bitalloc_hybrid_linear: [0; DCA_XLL_CHANNELS_MAX],
            bitalloc_part_a: [0; DCA_XLL_CHANNELS_MAX],
            bitalloc_part_b: [0; DCA_XLL_CHANNELS_MAX],
            nsamples_part_a: [0; DCA_XLL_CHANNELS_MAX],
            deci_history: [[0; DCA_XLL_DECI_HISTORY_MAX]; DCA_XLL_CHANNELS_MAX],
            assembled: Vec::new(),
        }
    }
}

/// The subset of `DCAContext`/`DCACoreDecoder` the XLL code touches.
#[derive(Default, Clone)]
pub struct DcaXllCore {
    /// `DCAContext.packet` flags.
    pub packet: u32,
    /// `DCAContext.request_channel_layout`.
    pub request_channel_layout: u32,
    /// `DCACoreDecoder.ch_mask`.
    pub ch_mask: u32,
    /// `DCACoreDecoder.output_rate`.
    pub output_rate: i32,
    /// `DCACoreDecoder.npcmsamples`.
    pub npcmsamples: i32,
    /// `DCACoreDecoder.output_samples` (int32 planes per speaker).
    pub output_samples: Vec<Option<Vec<i32>>>,
}

impl DcaXllCore {
    /// `ff_dca_core_map_spkr` (dca_core.h).
    #[must_use]
    pub fn map_spkr(&self, spkr: i32) -> i32 {
        if self.ch_mask & (1u32 << spkr) != 0 {
            return spkr;
        }
        if spkr == DCA_SPEAKER_Lss as i32 && self.ch_mask & DCA_SPEAKER_MASK_Ls != 0 {
            return DCA_SPEAKER_Ls as i32;
        }
        if spkr == DCA_SPEAKER_Rss as i32 && self.ch_mask & DCA_SPEAKER_MASK_Rs != 0 {
            return DCA_SPEAKER_Rs as i32;
        }
        -1
    }
}

/// `DCAXllDecoder` (dca_xll.h).
pub struct DcaXllDecoder {
    /// AVCodecContext fields the C code reads (defaults 0).
    pub err_recognition: i32,
    pub request_channel_layout: u32,
    /// The core context (residual decoding / recovery).
    pub core: DcaXllCore,

    frame_size: i32,
    nchsets: i32,
    nframesegs: i32,
    nsegsamples_log2: i32,
    nsegsamples: i32,
    nframesamples_log2: i32,
    nframesamples: i32,
    seg_size_nbits: i32,
    band_crc_present: i32,
    scalable_lsbs: i32,
    ch_mask_nbits: i32,
    fixed_lsb_width: i32,

    chset: [DcaXllChSet; DCA_XLL_CHSETS_MAX],

    navi: Vec<i32>,
    nfreqbands: i32,
    nchannels: i32,
    nreschsets: i32,
    nactivechsets: i32,

    hd_stream_id: i32,

    pbr_buffer: Vec<u8>,
    pbr_length: i32,
    pbr_delay: i32,

    x_syncword_present: i32,
    x_imax_syncword_present: i32,

    output_mask: u32,
    output_samples: Vec<Option<Vec<i32>>>,

    /// `DcaExssAsset.one_to_one_map_ch_to_spkr` (latched at parse time).
    one_to_one_map_ch_to_spkr: i32,
    /// `DcaExssAsset.representation_type` (latched at parse time).
    representation_type: i32,
}

impl Default for DcaXllDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DcaXllDecoder {
    /// `ff_dca_xll_close` + fresh init.
    #[must_use]
    pub fn new() -> Self {
        Self {
            err_recognition: 0,
            request_channel_layout: 0,
            core: DcaXllCore::default(),
            frame_size: 0,
            nchsets: 0,
            nframesegs: 0,
            nsegsamples_log2: 0,
            nsegsamples: 0,
            nframesamples_log2: 0,
            nframesamples: 0,
            seg_size_nbits: 0,
            band_crc_present: 0,
            scalable_lsbs: 0,
            ch_mask_nbits: 0,
            fixed_lsb_width: 0,
            chset: [DcaXllChSet::default(), DcaXllChSet::default(), DcaXllChSet::default()],
            navi: Vec::new(),
            nfreqbands: 0,
            nchannels: 0,
            nreschsets: 0,
            nactivechsets: 0,
            hd_stream_id: 0,
            pbr_buffer: Vec::new(),
            pbr_length: 0,
            pbr_delay: 0,
            x_syncword_present: 0,
            x_imax_syncword_present: 0,
            output_mask: 0,
            output_samples: vec![None; DCA_SPEAKER_COUNT],
            one_to_one_map_ch_to_spkr: 0,
            representation_type: 0,
        }
    }

    /// `ff_dca_xll_flush` (dca_xll.c).
    pub fn flush(&mut self) {
        self.clear_pbr();
    }

    /// `s->chset[0].freq` (dcadec.c X96 synthesis check).
    #[must_use]
    pub fn chset_freq0(&self) -> i32 {
        self.chset[0].freq
    }

    /// `s->nreschsets` (dcadec.c recovery check).
    #[must_use]
    pub fn nreschsets(&self) -> i32 {
        self.nreschsets
    }

    /// `s->nchsets` (dcadec.c recovery check).
    #[must_use]
    pub fn nchsets(&self) -> i32 {
        self.nchsets
    }

    /// Copy the DCA core context into the XLL core context (dcadec.c
    /// `dca->core` / `dca->packet` / `dca->request_channel_layout`).
    pub fn set_core_from_dca(
        &mut self,
        packet: u32,
        request_channel_layout: u32,
        ch_mask: u32,
        output_rate: i32,
        npcmsamples: i32,
        output_samples: &[Option<Vec<i32>>],
    ) {
        self.core.packet = packet;
        self.core.request_channel_layout = request_channel_layout;
        self.core.ch_mask = ch_mask;
        self.core.output_rate = output_rate;
        self.core.npcmsamples = npcmsamples;
        self.core.output_samples = output_samples.to_vec();
    }

    /// `ff_dca_xll_close` (dca_xll.c).
    pub fn close(&mut self) {
        for c in self.chset.iter_mut() {
            for b in c.bands.iter_mut() {
                b.msb_sample_buffer.clear();
                b.lsb_sample_buffer.clear();
            }
            c.assembled.clear();
        }
        self.navi.clear();
        self.pbr_buffer.clear();
        self.clear_pbr();
    }

    fn clear_pbr(&mut self) {
        self.pbr_length = 0;
        self.pbr_delay = 0;
    }

    /// `copy_to_pbr` (dca_xll.c).
    fn copy_to_pbr(&mut self, data: &[u8], delay: i32) -> i32 {
        if data.len() > DCA_XLL_PBR_BUFFER_MAX {
            return AVERROR_ENOMEM;
        }
        self.pbr_buffer.clear();
        self.pbr_buffer.extend_from_slice(data);
        self.pbr_length = data.len() as i32;
        self.pbr_delay = delay;
        0
    }

    /// `parse_dmix_coeffs` (dca_xll.c).
    fn parse_dmix_coeffs(&mut self, gb: &mut GetBitContext, ci: usize) -> i32 {
        // Size of downmix coefficient matrix
        let m = if self.chset[ci].primary_chset != 0 {
            DMIX_PRIMARY_NCH[self.chset[ci].dmix_type as usize] as i32
        } else {
            self.chset[ci].hier_ofs
        };
        let nchannels = self.chset[ci].nchannels;
        let mut coeff_ptr = 0usize;

        for i in 0..m {
            let mut scale_inv = 0i32;
            // Downmix scale (only for non-primary channel sets)
            if self.chset[ci].primary_chset == 0 {
                let code = gb.get_bits(9);
                let sign = (code >> 8) as i32 - 1;
                let index = (code & 0xff) as usize;
                if index < FF_DCA_DMIXTABLE_OFFSET || index - FF_DCA_DMIXTABLE_OFFSET >= FF_DCA_INV_DMIXTABLE_SIZE {
                    return AVERROR_INVALIDDATA;
                }
                let scale = DMIXTABLE[index] as i32;
                scale_inv = INV_DMIXTABLE[index - FF_DCA_DMIXTABLE_OFFSET] as i32;
                self.chset[ci].dmix_scale[i as usize] = (scale ^ sign) - sign;
                self.chset[ci].dmix_scale_inv[i as usize] = (scale_inv ^ sign) - sign;
            }

            // Downmix coefficients
            for _j in 0..nchannels {
                let code = gb.get_bits(9);
                let sign = (code >> 8) as i32 - 1;
                let index = (code & 0xff) as usize;
                if index >= FF_DCA_DMIXTABLE_SIZE {
                    return AVERROR_INVALIDDATA;
                }
                let mut coeff = DMIXTABLE[index] as i32;
                if self.chset[ci].primary_chset == 0 {
                    // Multiply by |InvDmixScale| to get |UndoDmixScale|
                    coeff = mul16(scale_inv, coeff);
                }
                self.chset[ci].dmix_coeff[coeff_ptr] = (coeff ^ sign) - sign;
                coeff_ptr += 1;
            }
        }
        0
    }

    /// `chs_parse_header` (dca_xll.c).
    fn chs_parse_header(&mut self, gb: &mut GetBitContext, ci: usize, asset: &DcaExssAsset) -> i32 {
        let header_pos = gb.get_bits_count();
        let nchsets = self.nchsets;

        // Size of channel set sub-header
        let header_size = (gb.get_bits(10) + 1) as i32;

        // Check CRC
        if ff_dca_check_crc(gb, header_pos, header_pos + header_size * 8) != 0 {
            return AVERROR_INVALIDDATA;
        }

        // Number of channels in the channel set
        self.chset[ci].nchannels = (gb.get_bits(4) + 1) as i32;
        if self.chset[ci].nchannels > DCA_XLL_CHANNELS_MAX as i32 {
            return AVERROR_PATCHWELCOME;
        }

        // Residual type
        self.chset[ci].residual_encode = gb.get_bits(self.chset[ci].nchannels) as i32;

        // PCM bit resolution
        self.chset[ci].pcm_bit_res = (gb.get_bits(5) + 1) as i32;

        // Storage unit width
        self.chset[ci].storage_bit_res = (gb.get_bits(5) + 1) as i32;
        if self.chset[ci].storage_bit_res != 16
            && self.chset[ci].storage_bit_res != 20
            && self.chset[ci].storage_bit_res != 24
        {
            return AVERROR_PATCHWELCOME;
        }

        if self.chset[ci].pcm_bit_res > self.chset[ci].storage_bit_res {
            return AVERROR_INVALIDDATA;
        }

        // Original sampling frequency
        self.chset[ci].freq = FF_DCA_SAMPLING_FREQS[gb.get_bits(4) as usize] as i32;
        if self.chset[ci].freq > 192000 {
            return AVERROR_PATCHWELCOME;
        }

        // Sampling frequency modifier
        if gb.get_bits(2) != 0 {
            return AVERROR_PATCHWELCOME;
        }

        // Which replacement set this channel set is member of
        if gb.get_bits(2) != 0 {
            return AVERROR_PATCHWELCOME;
        }

        if asset.one_to_one_map_ch_to_spkr != 0 {
            // Primary channel set flag
            self.chset[ci].primary_chset = gb.get_bits1() as i32;
            if self.chset[ci].primary_chset != i32::from(ci == 0) {
                return AVERROR_INVALIDDATA;
            }

            // Downmix coefficients present in stream
            self.chset[ci].dmix_coeffs_present = gb.get_bits1() as i32;

            // Downmix already performed by encoder
            self.chset[ci].dmix_embedded = if self.chset[ci].dmix_coeffs_present != 0 {
                gb.get_bits1() as i32
            } else {
                0
            };

            // Downmix type
            if self.chset[ci].dmix_coeffs_present != 0 && self.chset[ci].primary_chset != 0 {
                self.chset[ci].dmix_type = gb.get_bits(3) as i32;
                if self.chset[ci].dmix_type >= DCA_DMIX_TYPE_COUNT {
                    return AVERROR_INVALIDDATA;
                }
            }

            // Whether the channel set is part of a hierarchy
            self.chset[ci].hier_chset = gb.get_bits1() as i32;
            if self.chset[ci].hier_chset == 0 && nchsets != 1 {
                return AVERROR_PATCHWELCOME;
            }

            // Downmix coefficients
            if self.chset[ci].dmix_coeffs_present != 0 {
                let ret = self.parse_dmix_coeffs(gb, ci);
                if ret < 0 {
                    return ret;
                }
            }

            // Channel mask enabled
            if gb.get_bits1() == 0 {
                return AVERROR_PATCHWELCOME;
            }

            // Channel mask for set
            self.chset[ci].ch_mask = gb.get_bits_long(self.ch_mask_nbits);
            if av_popcount(self.chset[ci].ch_mask) != self.chset[ci].nchannels {
                return AVERROR_INVALIDDATA;
            }

            // Build the channel to speaker map
            let mut j = 0usize;
            for i in 0..self.ch_mask_nbits {
                if self.chset[ci].ch_mask & (1u32 << i) != 0 {
                    self.chset[ci].ch_remap[j] = i as i32;
                    j += 1;
                }
            }
        } else {
            // Mapping coeffs present flag
            if self.chset[ci].nchannels != 2 || nchsets != 1 || gb.get_bits1() != 0 {
                return AVERROR_PATCHWELCOME;
            }

            // Setup for LtRt decoding
            self.chset[ci].primary_chset = 1;
            self.chset[ci].dmix_coeffs_present = 0;
            self.chset[ci].dmix_embedded = 0;
            self.chset[ci].hier_chset = 0;
            self.chset[ci].ch_mask = DCA_SPEAKER_LAYOUT_STEREO;
            self.chset[ci].ch_remap[0] = DCA_SPEAKER_L as i32;
            self.chset[ci].ch_remap[1] = DCA_SPEAKER_R as i32;
        }

        if self.chset[ci].freq > 96000 {
            // Extra frequency bands flag
            if gb.get_bits1() != 0 {
                return AVERROR_PATCHWELCOME;
            }
            self.chset[ci].nfreqbands = 2;
        } else {
            self.chset[ci].nfreqbands = 1;
        }

        // Set the sampling frequency to that of the first frequency band.
        // Frequency will be doubled again after bands assembly.
        self.chset[ci].freq >>= self.chset[ci].nfreqbands - 1;

        // Verify that all channel sets have the same audio characteristics
        if ci != 0 {
            let p = &self.chset[0];
            let c = &self.chset[ci];
            if c.nfreqbands != p.nfreqbands
                || c.freq != p.freq
                || c.pcm_bit_res != p.pcm_bit_res
                || c.storage_bit_res != p.storage_bit_res
            {
                return AVERROR_PATCHWELCOME;
            }
        }

        // Determine number of bits to read bit allocation coding parameter
        if self.chset[ci].storage_bit_res > 16 {
            self.chset[ci].nabits = 5;
        } else if self.chset[ci].storage_bit_res > 8 {
            self.chset[ci].nabits = 4;
        } else {
            self.chset[ci].nabits = 3;
        }

        // Account for embedded downmix and decimator saturation
        if (nchsets > 1 || self.chset[ci].nfreqbands > 1) && self.chset[ci].nabits < 5 {
            self.chset[ci].nabits += 1;
        }

        for band in 0..self.chset[ci].nfreqbands {
            let bi = band as usize;
            // Pairwise channel decorrelation
            self.chset[ci].bands[bi].decor_enabled = gb.get_bits1() as i32;
            if self.chset[ci].bands[bi].decor_enabled != 0 && self.chset[ci].nchannels > 1 {
                let ch_nbits = av_ceil_log2(self.chset[ci].nchannels);

                // Original channel order
                for i in 0..self.chset[ci].nchannels as usize {
                    self.chset[ci].bands[bi].orig_order[i] = gb.get_bits(ch_nbits) as i32;
                    if self.chset[ci].bands[bi].orig_order[i] >= self.chset[ci].nchannels {
                        return AVERROR_INVALIDDATA;
                    }
                }

                // Pairwise channel coefficients
                for i in 0..self.chset[ci].nchannels as usize / 2 {
                    self.chset[ci].bands[bi].decor_coeff[i] = if gb.get_bits1() != 0 {
                        get_linear(gb, 7)
                    } else {
                        0
                    };
                }
            } else {
                for i in 0..self.chset[ci].nchannels as usize {
                    self.chset[ci].bands[bi].orig_order[i] = i as i32;
                }
                for i in 0..self.chset[ci].nchannels as usize / 2 {
                    self.chset[ci].bands[bi].decor_coeff[i] = 0;
                }
            }

            // Adaptive predictor order
            self.chset[ci].bands[bi].highest_pred_order = 0;
            for i in 0..self.chset[ci].nchannels as usize {
                self.chset[ci].bands[bi].adapt_pred_order[i] = gb.get_bits(4) as i32;
                if self.chset[ci].bands[bi].adapt_pred_order[i] > self.chset[ci].bands[bi].highest_pred_order {
                    self.chset[ci].bands[bi].highest_pred_order =
                        self.chset[ci].bands[bi].adapt_pred_order[i];
                }
            }
            if self.chset[ci].bands[bi].highest_pred_order > self.nsegsamples {
                return AVERROR_INVALIDDATA;
            }

            // Fixed predictor order
            for i in 0..self.chset[ci].nchannels as usize {
                self.chset[ci].bands[bi].fixed_pred_order[i] = if self.chset[ci].bands[bi].adapt_pred_order[i] != 0 {
                    0
                } else {
                    gb.get_bits(2) as i32
                };
            }

            // Adaptive predictor quantized reflection coefficients
            for i in 0..self.chset[ci].nchannels as usize {
                for j in 0..self.chset[ci].bands[bi].adapt_pred_order[i] as usize {
                    let k = get_linear(gb, 8);
                    if k == -128 {
                        return AVERROR_INVALIDDATA;
                    }
                    if k < 0 {
                        self.chset[ci].bands[bi].adapt_refl_coeff[i][j] =
                            -(XLL_REFL_COEFF[(-k) as usize] as i32);
                    } else {
                        self.chset[ci].bands[bi].adapt_refl_coeff[i][j] =
                            XLL_REFL_COEFF[k as usize] as i32;
                    }
                }
            }

            // Downmix performed by encoder in extension frequency band
            self.chset[ci].bands[bi].dmix_embedded = if self.chset[ci].dmix_embedded != 0
                && (band == 0 || gb.get_bits1() != 0)
            {
                1
            } else {
                0
            };

            // MSB/LSB split flag in extension frequency band
            let lsb_flag = (band == 0 && self.scalable_lsbs != 0)
                || (band != 0 && gb.get_bits1() != 0);
            if lsb_flag {
                // Size of LSB section in any segment
                self.chset[ci].bands[bi].lsb_section_size = gb.get_bits_long(self.seg_size_nbits) as i32;
                if self.chset[ci].bands[bi].lsb_section_size < 0
                    || self.chset[ci].bands[bi].lsb_section_size > self.frame_size
                {
                    return AVERROR_INVALIDDATA;
                }

                // Account for optional CRC bytes after LSB section
                if self.chset[ci].bands[bi].lsb_section_size != 0
                    && (self.band_crc_present > 2 || (band == 0 && self.band_crc_present > 1))
                {
                    self.chset[ci].bands[bi].lsb_section_size += 2;
                }

                // Number of bits to represent the samples in LSB part
                for i in 0..self.chset[ci].nchannels as usize {
                    self.chset[ci].bands[bi].nscalablelsbs[i] = gb.get_bits(4) as i32;
                    if self.chset[ci].bands[bi].nscalablelsbs[i] != 0
                        && self.chset[ci].bands[bi].lsb_section_size == 0
                    {
                        return AVERROR_INVALIDDATA;
                    }
                }
            } else {
                self.chset[ci].bands[bi].lsb_section_size = 0;
                for i in 0..self.chset[ci].nchannels as usize {
                    self.chset[ci].bands[bi].nscalablelsbs[i] = 0;
                }
            }

            // Scalable resolution flag in extension frequency band
            let scal_flag = (band == 0 && self.scalable_lsbs != 0)
                || (band != 0 && gb.get_bits1() != 0);
            if scal_flag {
                // Number of bits discarded by authoring
                for i in 0..self.chset[ci].nchannels as usize {
                    self.chset[ci].bands[bi].bit_width_adjust[i] = gb.get_bits(4) as i32;
                }
            } else {
                for i in 0..self.chset[ci].nchannels as usize {
                    self.chset[ci].bands[bi].bit_width_adjust[i] = 0;
                }
            }
        }

        // Reserved
        // Byte align
        // CRC16 of channel set sub-header
        if ff_dca_seek_bits(gb, header_pos + header_size * 8) != 0 {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `chs_alloc_msb_band_data` (dca_xll.c).
    fn chs_alloc_msb_band_data(&mut self, ci: usize) -> i32 {
        let ndecisamples = if self.chset[ci].nfreqbands > 1 {
            DCA_XLL_DECI_HISTORY_MAX
        } else {
            0
        };
        let nchsamples = self.nframesamples as usize + ndecisamples;
        let nch = self.chset[ci].nchannels as usize;
        let nfb = self.chset[ci].nfreqbands as usize;

        for band in 0..nfb {
            let bufs = (0..nch).map(|_| vec![0i32; nchsamples]).collect();
            self.chset[ci].bands[band].msb_sample_buffer = bufs;
        }
        0
    }

    /// `chs_alloc_lsb_band_data` (dca_xll.c).
    fn chs_alloc_lsb_band_data(&mut self, ci: usize) -> i32 {
        let nch = self.chset[ci].nchannels as usize;
        let nfb = self.chset[ci].nfreqbands as usize;
        let nframesamples = self.nframesamples as usize;

        for band in 0..nfb {
            if self.chset[ci].bands[band].lsb_section_size != 0 {
                let bufs = (0..nch).map(|_| vec![0i32; nframesamples]).collect();
                self.chset[ci].bands[band].lsb_sample_buffer = bufs;
            } else {
                self.chset[ci].bands[band].lsb_sample_buffer = Vec::new();
            }
        }
        0
    }

    /// `chs_parse_band_data` (dca_xll.c).
    fn chs_parse_band_data(
        &mut self,
        gb: &mut GetBitContext,
        ci: usize,
        band: usize,
        seg: i32,
        band_data_end: i32,
    ) -> i32 {
        let nsegsamples = self.nsegsamples;
        let nchannels = self.chset[ci].nchannels;
        let nabits = self.chset[ci].nabits;

        // Start unpacking MSB portion of the segment
        if !(seg != 0 && gb.get_bits1() != 0) {
            // Unpack segment type
            self.chset[ci].seg_common = gb.get_bits1() as i32;

            // Determine number of coding parameters encoded in segment
            let k = if self.chset[ci].seg_common != 0 { 1 } else { nchannels };

            // Unpack Rice coding parameters
            for i in 0..k as usize {
                // Unpack Rice coding flag
                self.chset[ci].rice_code_flag[i] = gb.get_bits1() as i32;
                // Unpack Hybrid Rice coding flag
                if self.chset[ci].seg_common == 0
                    && self.chset[ci].rice_code_flag[i] != 0
                    && gb.get_bits1() != 0
                {
                    // Unpack binary code length for isolated samples
                    self.chset[ci].bitalloc_hybrid_linear[i] = (gb.get_bits(nabits) + 1) as i32;
                } else {
                    self.chset[ci].bitalloc_hybrid_linear[i] = 0;
                }
            }

            // Unpack coding parameters
            for i in 0..k as usize {
                if seg == 0 {
                    // Unpack coding parameter for part A of segment 0
                    self.chset[ci].bitalloc_part_a[i] = gb.get_bits(nabits) as i32;

                    // Adjust for the linear code
                    if self.chset[ci].rice_code_flag[i] == 0 && self.chset[ci].bitalloc_part_a[i] != 0 {
                        self.chset[ci].bitalloc_part_a[i] += 1;
                    }

                    if self.chset[ci].seg_common == 0 {
                        self.chset[ci].nsamples_part_a[i] = self.chset[ci].bands[band].adapt_pred_order[i];
                    } else {
                        self.chset[ci].nsamples_part_a[i] = self.chset[ci].bands[band].highest_pred_order;
                    }
                } else {
                    self.chset[ci].bitalloc_part_a[i] = 0;
                    self.chset[ci].nsamples_part_a[i] = 0;
                }

                // Unpack coding parameter for part B of segment
                self.chset[ci].bitalloc_part_b[i] = gb.get_bits(nabits) as i32;

                // Adjust for the linear code
                if self.chset[ci].rice_code_flag[i] == 0 && self.chset[ci].bitalloc_part_b[i] != 0 {
                    self.chset[ci].bitalloc_part_b[i] += 1;
                }
            }
        }

        // Unpack entropy codes
        for i in 0..nchannels as usize {
            // Select index of coding parameters
            let k = if self.chset[ci].seg_common != 0 { 0 } else { i };

            // Slice the segment into parts A and B
            let nsamples_part_a = self.chset[ci].nsamples_part_a[k];
            let nsamples_part_b = nsegsamples - nsamples_part_a;

            if gb.bits_left() < 0 {
                return AVERROR_INVALIDDATA;
            }

            if self.chset[ci].rice_code_flag[k] == 0 {
                // Linear codes
                let off = (seg * nsegsamples) as usize;
                let a = nsamples_part_a as usize;
                let n = nsegsamples as usize;
                let buf = &mut self.chset[ci].bands[band].msb_sample_buffer[i];
                let (part_a, part_b) = buf[off..off + n].split_at_mut(a);
                get_linear_array(gb, part_a, self.chset[ci].bitalloc_part_a[k]);
                get_linear_array(gb, part_b, self.chset[ci].bitalloc_part_b[k]);
            } else {
                // Rice codes
                {
                    let off = (seg * nsegsamples) as usize;
                    let a = nsamples_part_a as usize;
                    let n = nsegsamples as usize;
                    let buf = &mut self.chset[ci].bands[band].msb_sample_buffer[i];
                    let (part_a, _) = buf[off..off + n].split_at_mut(a);
                    let ret = get_rice_array(gb, part_a, self.chset[ci].bitalloc_part_a[k]);
                    if ret < 0 {
                        return ret;
                    }
                }
                if self.chset[ci].bitalloc_hybrid_linear[k] != 0 {
                    // Hybrid Rice codes
                    // Unpack the number of isolated samples
                    let nisosamples = gb.get_bits(self.nsegsamples_log2) as i32;
                    let off = (seg * nsegsamples) as usize;
                    let a = nsamples_part_a as usize;
                    let n = nsegsamples as usize;
                    let buf = &mut self.chset[ci].bands[band].msb_sample_buffer[i];
                    let (_, part_b) = buf[off..off + n].split_at_mut(a);
                    // Set all locations to 0
                    part_b.fill(0);
                    // Extract the locations of isolated samples and flag by -1
                    for _j in 0..nisosamples {
                        let loc = gb.get_bits(self.nsegsamples_log2) as i32;
                        if loc >= nsamples_part_b {
                            return AVERROR_INVALIDDATA;
                        }
                        part_b[loc as usize] = -1;
                    }
                    // Unpack all residuals of part B of segment 0 and others
                    for j in 0..nsamples_part_b as usize {
                        if part_b[j] != 0 {
                            part_b[j] = get_linear(gb, self.chset[ci].bitalloc_hybrid_linear[k]);
                        } else {
                            part_b[j] = get_rice(gb, self.chset[ci].bitalloc_part_b[k]);
                        }
                    }
                } else {
                    // Rice codes
                    let off = (seg * nsegsamples) as usize;
                    let a = nsamples_part_a as usize;
                    let n = nsegsamples as usize;
                    let buf = &mut self.chset[ci].bands[band].msb_sample_buffer[i];
                    let (_, part_b) = buf[off..off + n].split_at_mut(a);
                    let ret = get_rice_array(gb, part_b, self.chset[ci].bitalloc_part_b[k]);
                    if ret < 0 {
                        return ret;
                    }
                }
            }
        }

        // Unpack decimator history for frequency band 1
        if seg == 0 && band == 1 {
            let nbits = gb.get_bits(5) + 1;
            for i in 0..nchannels as usize {
                for j in 1..DCA_XLL_DECI_HISTORY_MAX {
                    self.chset[ci].deci_history[i][j] = get_sbits_long(gb, nbits as i32);
                }
            }
        }

        // Start unpacking LSB portion of the segment
        if self.chset[ci].bands[band].lsb_section_size != 0 {
            // Skip to the start of LSB portion
            if ff_dca_seek_bits(gb, band_data_end - self.chset[ci].bands[band].lsb_section_size * 8) != 0 {
                return AVERROR_INVALIDDATA;
            }

            // Unpack all LSB parts of residuals of this segment
            for i in 0..nchannels as usize {
                if self.chset[ci].bands[band].nscalablelsbs[i] != 0 {
                    let off = (seg * nsegsamples) as usize;
                    let n = nsegsamples as usize;
                    let lsb = &mut self.chset[ci].bands[band].lsb_sample_buffer[i];
                    get_array(gb, &mut lsb[off..off + n], self.chset[ci].bands[band].nscalablelsbs[i]);
                }
            }
        }

        // Skip to the end of band data
        if ff_dca_seek_bits(gb, band_data_end) != 0 {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `chs_clear_band_data` (dca_xll.c).
    fn chs_clear_band_data(&mut self, ci: usize, band: usize, seg: i32) {
        let nchannels = self.chset[ci].nchannels as usize;
        let (offset, nsamples) = if seg < 0 {
            (0usize, self.nframesamples as usize)
        } else {
            ((seg * self.nsegsamples) as usize, self.nsegsamples as usize)
        };

        for i in 0..nchannels {
            let b = &mut self.chset[ci].bands[band];
            b.msb_sample_buffer[i][offset..offset + nsamples].fill(0);
            if b.lsb_section_size != 0 {
                b.lsb_sample_buffer[i][offset..offset + nsamples].fill(0);
            }
        }

        if seg <= 0 && band != 0 {
            for d in self.chset[ci].deci_history.iter_mut() {
                d.fill(0);
            }
        }

        if seg < 0 {
            let b = &mut self.chset[ci].bands[band];
            b.nscalablelsbs.fill(0);
            b.bit_width_adjust.fill(0);
        }
    }

    /// `chs_filter_band_data` (dca_xll.c).
    fn chs_filter_band_data(&mut self, ci: usize, band: usize) {
        let nsamples = self.nframesamples as usize;
        let nchannels = self.chset[ci].nchannels as usize;
        let nfreqbands = self.chset[ci].nfreqbands;

        // Inverse adaptive or fixed prediction
        for i in 0..nchannels {
            let order = self.chset[ci].bands[band].adapt_pred_order[i];
            let fpo = self.chset[ci].bands[band].fixed_pred_order[i];
            let refl = self.chset[ci].bands[band].adapt_refl_coeff[i];
            let buf = &mut self.chset[ci].bands[band].msb_sample_buffer[i];
            let data = band_data_slice_mut(buf, band, nfreqbands);
            if order > 0 {
                let mut coeff = [0i32; DCA_XLL_ADAPT_PRED_ORDER_MAX];
                // Conversion from reflection coefficients to direct form coefficients
                for j in 0..order as usize {
                    let rc = refl[j];
                    for k in 0..(j + 1) / 2 {
                        let tmp1 = coeff[k];
                        let tmp2 = coeff[j - k - 1];
                        coeff[k] = tmp1 + mul16(rc, tmp2);
                        coeff[j - k - 1] = tmp2 + mul16(rc, tmp1);
                    }
                    coeff[j] = rc;
                }
                // Inverse adaptive prediction
                for j in 0..nsamples - order as usize {
                    let mut err: i64 = 0;
                    for k in 0..order as usize {
                        err += data[j + k] as i64 * coeff[order as usize - k - 1] as i64;
                    }
                    data[j + order as usize] =
                        data[j + order as usize].wrapping_sub(clip23(norm16(err)) as u32 as i32);
                }
            } else {
                // Inverse fixed coefficient prediction
                for _j in 0..fpo {
                    for k in 1..nsamples {
                        data[k] = data[k].wrapping_add(data[k - 1] as u32 as i32);
                    }
                }
            }
        }

        // Inverse pairwise channel decorrelation
        if self.chset[ci].bands[band].decor_enabled != 0 {
            for i in 0..nchannels / 2 {
                let coeff = self.chset[ci].bands[band].decor_coeff[i];
                if coeff != 0 {
                    let (dst, src) = split_band_pair(
                        &mut self.chset[ci].bands[band].msb_sample_buffer,
                        i * 2 + 1,
                        i * 2,
                        band,
                        nfreqbands,
                    );
                    decor(dst, src, coeff, nsamples);
                }
            }

            // Reorder channel pointers to the original order
            let orig = self.chset[ci].bands[band].orig_order;
            let mut tmp: Vec<Option<Vec<i32>>> = (0..nchannels)
                .map(|i| Some(std::mem::take(&mut self.chset[ci].bands[band].msb_sample_buffer[i])))
                .collect();
            for i in 0..nchannels {
                let o = orig[i] as usize;
                self.chset[ci].bands[band].msb_sample_buffer[o] = tmp[i].take().unwrap();
            }
        }
    }

    /// `chs_get_lsb_width` (dca_xll.c).
    fn chs_get_lsb_width(&self, ci: usize, band: usize, ch: usize) -> i32 {
        let adj = self.chset[ci].bands[band].bit_width_adjust[ch];
        let mut shift = self.chset[ci].bands[band].nscalablelsbs[ch];

        if self.fixed_lsb_width != 0 {
            shift = self.fixed_lsb_width;
        } else if shift != 0 && adj != 0 {
            shift += adj - 1;
        } else {
            shift += adj;
        }
        shift
    }

    /// `chs_assemble_msbs_lsbs` (dca_xll.c).
    fn chs_assemble_msbs_lsbs(&mut self, ci: usize, band: usize) {
        let nsamples = self.nframesamples as usize;
        let nchannels = self.chset[ci].nchannels as usize;
        let nfreqbands = self.chset[ci].nfreqbands;

        for ch in 0..nchannels {
            let shift = self.chs_get_lsb_width(ci, band, ch);
            if shift != 0 {
                let nscalablelsbs = self.chset[ci].bands[band].nscalablelsbs[ch];
                let adj = self.chset[ci].bands[band].bit_width_adjust[ch];
                let lsb = if nscalablelsbs != 0 {
                    Some(self.chset[ci].bands[band].lsb_sample_buffer[ch].clone())
                } else {
                    None
                };
                let buf = &mut self.chset[ci].bands[band].msb_sample_buffer[ch];
                let data = band_data_slice_mut(buf, band, nfreqbands);
                if let Some(lsb) = lsb {
                    for n in 0..nsamples {
                        data[n] = data[n]
                            .wrapping_mul(1i32 << shift)
                            .wrapping_add(lsb[n] << adj);
                    }
                } else {
                    for n in 0..nsamples {
                        data[n] = data[n].wrapping_mul(1i32 << shift);
                    }
                }
            }
        }
    }

    /// `chs_assemble_freq_bands` (dca_xll.c).
    fn chs_assemble_freq_bands(&mut self, ci: usize) -> i32 {
        let nsamples = self.nframesamples as usize;
        let nchannels = self.chset[ci].nchannels as usize;

        // Reallocate frequency band assembly buffer
        self.chset[ci].assembled = (0..nchannels)
            .map(|_| vec![0i32; nsamples * 2])
            .collect();

        // Assemble frequency bands 0 and 1
        for ch in 0..nchannels {
            // Copy decimator history
            {
                let hist = self.chset[ci].deci_history[ch];
                let band0 = &mut self.chset[ci].bands[0].msb_sample_buffer[ch];
                band0[..DCA_XLL_DECI_HISTORY_MAX].copy_from_slice(&hist);
            }
            let mut assembled = std::mem::take(&mut self.chset[ci].assembled);
            {
                let bands = &mut self.chset[ci].bands;
                let (b0, b1) = bands.split_at_mut(1);
                let band0 = &mut b0[0].msb_sample_buffer[ch];
                let band1 = &mut b1[0].msb_sample_buffer[ch];
                assemble_freq_bands(
                    &mut assembled[ch],
                    band0,
                    band1,
                    &XLL_BAND_COEFF,
                    nsamples,
                );
            }
            self.chset[ci].assembled = assembled;
        }
        0
    }

    /// `parse_common_header` (dca_xll.c).
    fn parse_common_header(&mut self, gb: &mut GetBitContext) -> i32 {
        // XLL extension sync word
        if gb.get_bits_long(32) != DCA_SYNCWORD_XLL {
            return AVERROR_EAGAIN;
        }

        // Version number
        let stream_ver = gb.get_bits(4) + 1;
        if stream_ver > 1 {
            return AVERROR_PATCHWELCOME;
        }

        // Lossless frame header length
        let header_size = (gb.get_bits(8) + 1) as i32;

        // Check CRC
        if ff_dca_check_crc(gb, 32, header_size * 8) != 0 {
            return AVERROR_INVALIDDATA;
        }

        // Number of bits used to read frame size
        let frame_size_nbits = (gb.get_bits(5) + 1) as i32;

        // Number of bytes in a lossless frame
        self.frame_size = gb.get_bits_long(frame_size_nbits) as i32;
        if self.frame_size < 0 || self.frame_size >= DCA_XLL_PBR_BUFFER_MAX as i32 {
            return AVERROR_INVALIDDATA;
        }
        self.frame_size += 1;

        // Number of channels sets per frame
        self.nchsets = (gb.get_bits(4) + 1) as i32;
        if self.nchsets > DCA_XLL_CHSETS_MAX as i32 {
            return AVERROR_PATCHWELCOME;
        }

        // Number of segments per frame
        let nframesegs_log2 = gb.get_bits(4) as i32;
        self.nframesegs = 1 << nframesegs_log2;
        if self.nframesegs > 1024 {
            return AVERROR_INVALIDDATA;
        }

        // Samples in segment per one frequency band for the first channel set
        self.nsegsamples_log2 = gb.get_bits(4) as i32;
        if self.nsegsamples_log2 == 0 {
            return AVERROR_INVALIDDATA;
        }
        self.nsegsamples = 1 << self.nsegsamples_log2;
        if self.nsegsamples > 512 {
            return AVERROR_INVALIDDATA;
        }

        // Samples in frame per one frequency band for the first channel set
        self.nframesamples_log2 = self.nsegsamples_log2 + nframesegs_log2;
        self.nframesamples = 1 << self.nframesamples_log2;
        if self.nframesamples > 65536 {
            return AVERROR_INVALIDDATA;
        }

        // Number of bits used to read segment size
        self.seg_size_nbits = (gb.get_bits(5) + 1) as i32;

        // Presence of CRC16 within each frequency band
        self.band_crc_present = gb.get_bits(2) as i32;

        // MSB/LSB split flag
        self.scalable_lsbs = gb.get_bits1() as i32;

        // Channel position mask
        self.ch_mask_nbits = (gb.get_bits(5) + 1) as i32;

        // Fixed LSB width
        if self.scalable_lsbs != 0 {
            self.fixed_lsb_width = gb.get_bits(4) as i32;
        } else {
            self.fixed_lsb_width = 0;
        }

        // Reserved
        // Byte align
        // Header CRC16 protection
        if ff_dca_seek_bits(gb, header_size * 8) != 0 {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `is_hier_dmix_chset` (dca_xll.c).
    fn is_hier_dmix_chset(&self, ci: usize) -> bool {
        self.chset[ci].primary_chset == 0
            && self.chset[ci].dmix_embedded != 0
            && self.chset[ci].hier_chset != 0
    }

    /// `find_next_hier_dmix_chset` (dca_xll.c).
    fn find_next_hier_dmix_chset(&self, ci: usize) -> Option<usize> {
        if self.chset[ci].hier_chset != 0 {
            for j in (ci + 1)..self.nchsets as usize {
                if self.is_hier_dmix_chset(j) {
                    return Some(j);
                }
            }
        }
        None
    }

    /// `prescale_down_mix` (dca_xll.c).
    fn prescale_down_mix(&mut self, ci: usize, oi: usize) {
        let hier_ofs = self.chset[ci].hier_ofs as usize;
        let mut coeff_ptr = 0usize;
        for i in 0..hier_ofs {
            let scale = self.chset[oi].dmix_scale[i];
            let scale_inv = self.chset[oi].dmix_scale_inv[i];
            self.chset[ci].dmix_scale[i] = mul15(self.chset[ci].dmix_scale[i], scale);
            self.chset[ci].dmix_scale_inv[i] = mul16(self.chset[ci].dmix_scale_inv[i], scale_inv);
            for j in 0..self.chset[ci].nchannels as usize {
                let coeff = mul16(self.chset[ci].dmix_coeff[coeff_ptr], scale_inv);
                self.chset[ci].dmix_coeff[coeff_ptr] =
                    mul15(coeff, self.chset[oi].dmix_scale[hier_ofs + j]);
                coeff_ptr += 1;
            }
        }
    }

    /// `parse_sub_headers` (dca_xll.c).
    fn parse_sub_headers(&mut self, gb: &mut GetBitContext, asset: &DcaExssAsset) -> i32 {
        // Parse channel set headers
        self.nfreqbands = 0;
        self.nchannels = 0;
        self.nreschsets = 0;
        for i in 0..self.nchsets as usize {
            self.chset[i].hier_ofs = self.nchannels;
            let ret = self.chs_parse_header(gb, i, asset);
            if ret < 0 {
                return ret;
            }
            if self.chset[i].nfreqbands > self.nfreqbands {
                self.nfreqbands = self.chset[i].nfreqbands;
            }
            if self.chset[i].hier_chset != 0 {
                self.nchannels += self.chset[i].nchannels;
            }
            if self.chset[i].residual_encode != (1 << self.chset[i].nchannels) - 1 {
                self.nreschsets += 1;
            }
        }

        // Pre-scale downmixing coefficients for all non-primary channel sets
        for i in (1..self.nchsets as usize).rev() {
            if self.is_hier_dmix_chset(i) {
                if let Some(o) = self.find_next_hier_dmix_chset(i) {
                    self.prescale_down_mix(i, o);
                }
            }
        }

        // Determine number of active channel sets to decode
        match self.request_channel_layout {
            x if x == DCA_SPEAKER_LAYOUT_STEREO => self.nactivechsets = 1,
            x if x == DCA_SPEAKER_LAYOUT_5POINT0 || x == DCA_SPEAKER_LAYOUT_5POINT1 => {
                self.nactivechsets = if self.chset[0].nchannels < 5 && self.nchsets > 1 {
                    2
                } else {
                    1
                };
            }
            _ => self.nactivechsets = self.nchsets,
        }
        0
    }

    /// `parse_navi_table` (dca_xll.c).
    fn parse_navi_table(&mut self, gb: &mut GetBitContext) -> i32 {
        // Determine size of NAVI table
        let navi_nb = self.nfreqbands * self.nframesegs * self.nchsets;
        if navi_nb > 1024 {
            return AVERROR_INVALIDDATA;
        }

        // Reallocate NAVI table
        self.navi = vec![0i32; navi_nb as usize];

        // Parse NAVI
        let navi_pos = gb.get_bits_count();
        let mut navi_ptr = 0usize;
        for band in 0..self.nfreqbands {
            for _seg in 0..self.nframesegs {
                for chs in 0..self.nchsets {
                    let mut size = 0i32;
                    if self.chset[chs as usize].nfreqbands > band {
                        size = gb.get_bits_long(self.seg_size_nbits) as i32;
                        if size < 0 || size >= self.frame_size {
                            return AVERROR_INVALIDDATA;
                        }
                        size += 1;
                    }
                    self.navi[navi_ptr] = size;
                    navi_ptr += 1;
                }
            }
        }

        // Byte align
        // CRC16
        gb.skip_bits(-gb.get_bits_count() & 7);
        gb.skip_bits(16);

        // Check CRC
        if ff_dca_check_crc(gb, navi_pos, gb.get_bits_count()) != 0 {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `parse_band_data` (dca_xll.c).
    fn parse_band_data(&mut self, gb: &mut GetBitContext) -> i32 {
        for chs in 0..self.nactivechsets as usize {
            let ret = self.chs_alloc_msb_band_data(chs);
            if ret < 0 {
                return ret;
            }
            let ret = self.chs_alloc_lsb_band_data(chs);
            if ret < 0 {
                return ret;
            }
        }

        let mut navi_pos = gb.get_bits_count();
        let mut navi_ptr = 0usize;
        for band in 0..self.nfreqbands {
            for seg in 0..self.nframesegs {
                for chs in 0..self.nchsets {
                    if self.chset[chs as usize].nfreqbands > band {
                        navi_pos += self.navi[navi_ptr] * 8;
                        if navi_pos > gb.bits_left() + gb.get_bits_count() {
                            return AVERROR_INVALIDDATA;
                        }
                        if chs < self.nactivechsets {
                            let ret = self.chs_parse_band_data(gb, chs as usize, band as usize, seg, navi_pos);
                            if ret < 0 {
                                if self.err_recognition & AV_EF_EXPLODE != 0 {
                                    return ret;
                                }
                                self.chs_clear_band_data(chs as usize, band as usize, seg);
                            }
                        }
                        gb.skip_bits_long(navi_pos - gb.get_bits_count());
                    }
                    navi_ptr += 1;
                }
            }
        }
        0
    }

    /// `parse_frame` (dca_xll.c).
    fn parse_frame(&mut self, data: &[u8], asset: &DcaExssAsset) -> i32 {
        let mut gb = GetBitContext::init_get_bits(data);
        let ret = self.parse_common_header(&mut gb);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_sub_headers(&mut gb, asset);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_navi_table(&mut gb);
        if ret < 0 {
            return ret;
        }
        let ret = self.parse_band_data(&mut gb);
        if ret < 0 {
            return ret;
        }

        if self.frame_size * 8 > ((gb.get_bits_count() + 31) & !31) {
            // Align to dword
            gb.skip_bits_long(-gb.get_bits_count() & 31);
            let extradata_syncword = gb.show_bits_long(32);
            if extradata_syncword == DCA_SYNCWORD_XLL_X {
                self.x_syncword_present = 1;
            } else if (extradata_syncword >> 1) == (DCA_SYNCWORD_XLL_X_IMAX >> 1) {
                self.x_imax_syncword_present = 1;
            }
        }

        if ff_dca_seek_bits(&mut gb, self.frame_size * 8) != 0 {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `parse_frame_no_pbr` (dca_xll.c).
    fn parse_frame_no_pbr(&mut self, data: &[u8], asset: &DcaExssAsset) -> i32 {
        let mut ret = self.parse_frame(data, asset);

        // If XLL packet data didn't start with a sync word, we must have jumped
        // right into the middle of PBR smoothing period
        if ret == AVERROR_EAGAIN
            && asset.xll_sync_present != 0
            && asset.xll_sync_offset < data.len() as i32
        {
            let data = &data[asset.xll_sync_offset as usize..];

            // If decoding delay is set, put the frame into PBR buffer and return
            // failure code.
            if asset.xll_delay_nframes > 0 {
                let ret = self.copy_to_pbr(data, asset.xll_delay_nframes);
                if ret < 0 {
                    return ret;
                }
                return AVERROR_EAGAIN;
            }

            // No decoding delay, just parse the frame in place
            ret = self.parse_frame(data, asset);
        }

        if ret < 0 {
            return ret;
        }

        if self.frame_size > data.len() as i32 {
            return AVERROR_EINVAL;
        }

        // If the XLL decoder didn't consume full packet, start PBR smoothing period
        if self.frame_size < data.len() as i32 {
            let ret = self.copy_to_pbr(&data[self.frame_size as usize..], 0);
            if ret < 0 {
                return ret;
            }
        }
        0
    }

    /// `parse_frame_pbr` (dca_xll.c).
    fn parse_frame_pbr(&mut self, data: &[u8], asset: &DcaExssAsset) -> i32 {
        if data.len() > DCA_XLL_PBR_BUFFER_MAX - self.pbr_length as usize {
            self.clear_pbr();
            return AVERROR_ENOMEM;
        }

        self.pbr_buffer.extend_from_slice(data);
        self.pbr_length += data.len() as i32;

        // Respect decoding delay after synchronization error
        if self.pbr_delay > 0 {
            self.pbr_delay -= 1;
            if self.pbr_delay != 0 {
                return AVERROR_EAGAIN;
            }
        }

        let ret = self.parse_frame(&self.pbr_buffer.clone(), asset);
        if ret < 0 {
            self.clear_pbr();
            return ret;
        }

        if self.frame_size > self.pbr_length {
            self.clear_pbr();
            return AVERROR_EINVAL;
        }

        if self.frame_size == self.pbr_length {
            // End of PBR smoothing period
            self.clear_pbr();
        } else {
            self.pbr_length -= self.frame_size;
            let fs = self.frame_size as usize;
            self.pbr_buffer.drain(..fs);
        }
        0
    }

    /// `ff_dca_xll_parse` (dca_xll.c).
    pub fn parse(&mut self, data: &[u8], asset: &DcaExssAsset) -> i32 {
        self.one_to_one_map_ch_to_spkr = asset.one_to_one_map_ch_to_spkr;
        self.representation_type = asset.representation_type;

        if self.hd_stream_id != asset.hd_stream_id {
            self.clear_pbr();
            self.hd_stream_id = asset.hd_stream_id;
        }

        let start = asset.xll_offset.max(0) as usize;
        let size = asset.xll_size.max(0) as usize;
        if start > data.len() {
            return AVERROR_INVALIDDATA;
        }
        let end = (start + size).min(data.len());
        let xll_data = &data[start..end];

        if self.pbr_length != 0 {
            self.parse_frame_pbr(xll_data, asset)
        } else {
            self.parse_frame_no_pbr(xll_data, asset)
        }
    }

    /// `undo_down_mix` (dca_xll.c).
    fn undo_down_mix(&mut self, oi: usize, band: usize) {
        let nframesamples = self.nframesamples as usize;
        let mut nchannels = 0i32;
        let mut coeff_ptr = 0usize;
        let o_nchannels = self.chset[oi].nchannels;
        let o_hier_ofs = self.chset[oi].hier_ofs;

        'outer: for i in 0..self.nactivechsets as usize {
            if self.chset[i].hier_chset == 0 {
                continue;
            }
            let c_nchannels = self.chset[i].nchannels;
            for j in 0..c_nchannels as usize {
                for k in 0..o_nchannels as usize {
                    let coeff = self.chset[oi].dmix_coeff[coeff_ptr];
                    coeff_ptr += 1;
                    if coeff != 0 {
                        let (dst, src) = split_band_pair_bands(&mut self.chset, i, oi, j, k, band);
                        dmix_sub(dst, src, coeff, nframesamples);
                        if band != 0 {
                            let (dh, oh) = split_deci(&mut self.chset, i, oi, j, k);
                            dmix_sub(dh, oh, coeff, DCA_XLL_DECI_HISTORY_MAX);
                        }
                    }
                }
            }
            nchannels += c_nchannels;
            if nchannels >= o_hier_ofs {
                break 'outer;
            }
        }
    }

    /// `scale_down_mix` (dca_xll.c).
    fn scale_down_mix(&mut self, oi: usize, band: usize) {
        let nframesamples = self.nframesamples as usize;
        let mut nchannels = 0i32;
        let o_hier_ofs = self.chset[oi].hier_ofs;

        for i in 0..self.nactivechsets as usize {
            if self.chset[i].hier_chset == 0 {
                continue;
            }
            let c_nchannels = self.chset[i].nchannels;
            let nfb = self.chset[i].nfreqbands;
            for j in 0..c_nchannels as usize {
                let scale = self.chset[oi].dmix_scale[nchannels as usize];
                nchannels += 1;
                if scale != 1 << 15 {
                    let buf = &mut self.chset[i].bands[band].msb_sample_buffer[j];
                    let data = band_data_slice_mut(buf, band, nfb);
                    dmix_scale(data, scale, nframesamples);
                    if band != 0 {
                        let hist = &mut self.chset[i].deci_history[j];
                        dmix_scale(hist, scale, DCA_XLL_DECI_HISTORY_MAX);
                    }
                }
            }
            if nchannels >= o_hier_ofs {
                break;
            }
        }
    }

    /// `force_lossy_output` (dca_xll.c).
    fn force_lossy_output(&mut self, ci: usize) {
        for band in 0..self.chset[ci].nfreqbands as usize {
            self.chs_clear_band_data(ci, band, -1);
        }
        for ch in 0..self.chset[ci].nchannels as usize {
            if self.chset[ci].residual_encode & (1 << ch) == 0 {
                continue;
            }
            if self.core.map_spkr(self.chset[ci].ch_remap[ch]) < 0 {
                continue;
            }
            self.chset[ci].residual_encode &= !(1 << ch);
        }
    }

    /// `combine_residual_frame` (dca_xll.c).
    fn combine_residual_frame(&mut self, ci: usize) -> i32 {
        let nsamples = self.nframesamples as usize;
        let o = self.find_next_hier_dmix_chset(ci);

        // Verify that core is compatible
        if self.core.packet & DCA_PACKET_CORE == 0 {
            return AVERROR_EINVAL;
        }
        if self.chset[ci].freq != self.core.output_rate {
            return AVERROR_INVALIDDATA;
        }
        if nsamples as i32 != self.core.npcmsamples {
            return AVERROR_INVALIDDATA;
        }

        // Reduce core bit width and combine with residual
        for ch in 0..self.chset[ci].nchannels as usize {
            if self.chset[ci].residual_encode & (1 << ch) != 0 {
                continue;
            }

            // Map this channel to core speaker
            let spkr = self.core.map_spkr(self.chset[ci].ch_remap[ch]);
            if spkr < 0 {
                return AVERROR_INVALIDDATA;
            }

            // Account for LSB width
            let shift = 24 - self.chset[ci].pcm_bit_res + self.chs_get_lsb_width(ci, 0, ch);
            if shift > 24 {
                return AVERROR_INVALIDDATA;
            }
            let round = if shift > 0 { 1 << (shift - 1) } else { 0 };

            let src = self.core.output_samples[spkr as usize].clone();
            let scale_inv = o.map(|o| self.chset[o].dmix_scale_inv[self.chset[ci].hier_ofs as usize + ch]);
            let buf = &mut self.chset[ci].bands[0].msb_sample_buffer[ch];
            let data = band_data_slice_mut(buf, 0, self.chset[ci].nfreqbands);
            match (src, scale_inv) {
                (Some(src), Some(scale_inv)) => {
                    // Undo embedded core downmix pre-scaling
                    for n in 0..nsamples {
                        data[n] = data[n].wrapping_add(
                            clip23((mul16(src[n], scale_inv) + round) >> shift) as u32 as i32,
                        );
                    }
                }
                (Some(src), None) => {
                    // No downmix scaling
                    for n in 0..nsamples {
                        data[n] = data[n].wrapping_add((src[n] + round) >> shift);
                    }
                }
                _ => return AVERROR_INVALIDDATA,
            }
        }
        0
    }

    /// `ff_dca_xll_filter_frame` (dca_xll.c).
    pub fn filter_frame(&mut self) -> Result<AVFrame, i32> {
        // Safe-port guard: the C code dereferences NULL band buffers when
        // filtering after a failed/partial parse. Only a successfully parsed
        // frame has allocated MSB buffers.
        if self.chset[0].bands[0].msb_sample_buffer.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut matrix_encoding = AV_MATRIX_ENCODING_NONE;

        // Force lossy downmixed output during recovery
        if self.core.packet & DCA_PACKET_RECOVERY != 0 {
            for i in 0..self.nchsets as usize {
                if i < self.nactivechsets as usize {
                    self.force_lossy_output(i);
                }
                if self.chset[i].primary_chset == 0 {
                    self.chset[i].dmix_embedded = 0;
                }
            }
            self.scalable_lsbs = 0;
            self.fixed_lsb_width = 0;
        }

        // Filter frequency bands for active channel sets
        self.output_mask = 0;
        for i in 0..self.nactivechsets as usize {
            self.chs_filter_band_data(i, 0);

            if self.chset[i].residual_encode != (1 << self.chset[i].nchannels) - 1 {
                let ret = self.combine_residual_frame(i);
                if ret < 0 {
                    return Err(ret);
                }
            }

            if self.scalable_lsbs != 0 {
                self.chs_assemble_msbs_lsbs(i, 0);
            }

            if self.chset[i].nfreqbands > 1 {
                self.chs_filter_band_data(i, 1);
                self.chs_assemble_msbs_lsbs(i, 1);
            }

            self.output_mask |= self.chset[i].ch_mask;
        }

        // Undo hierarchial downmix and/or apply scaling
        for i in 1..self.nchsets as usize {
            if !self.is_hier_dmix_chset(i) {
                continue;
            }
            if i >= self.nactivechsets as usize {
                for j in 0..self.chset[i].nfreqbands as usize {
                    if self.chset[i].bands[j].dmix_embedded != 0 {
                        self.scale_down_mix(i, j);
                    }
                }
                break;
            }
            for j in 0..self.chset[i].nfreqbands as usize {
                if self.chset[i].bands[j].dmix_embedded != 0 {
                    self.undo_down_mix(i, j);
                }
            }
        }

        // Assemble frequency bands for active channel sets
        if self.nfreqbands > 1 {
            for i in 0..self.nactivechsets as usize {
                let ret = self.chs_assemble_freq_bands(i);
                if ret < 0 {
                    return Err(ret);
                }
            }
        }

        // Build output_samples from the final band/assemble buffers.
        self.output_samples = vec![None; DCA_SPEAKER_COUNT];
        for i in 0..self.nactivechsets as usize {
            let nfb = self.chset[i].nfreqbands;
            let nch = self.chset[i].nchannels as usize;
            for ch in 0..nch {
                let src = if nfb > 1 {
                    self.chset[i].assembled[ch].clone()
                } else {
                    let buf = &self.chset[i].bands[0].msb_sample_buffer[ch];
                    band_data_slice(buf, 0, nfb).to_vec()
                };
                let remap = self.chset[i].ch_remap[ch] as usize;
                self.output_samples[remap] = Some(src);
            }
        }

        // Normalize to regular 5.1 layout if downmixing
        if self.request_channel_layout != 0 {
            if self.output_mask & DCA_SPEAKER_MASK_Lss != 0 {
                self.output_samples[DCA_SPEAKER_Ls] = self.output_samples[DCA_SPEAKER_Lss].take();
                self.output_mask = (self.output_mask & !DCA_SPEAKER_MASK_Lss) | DCA_SPEAKER_MASK_Ls;
            }
            if self.output_mask & DCA_SPEAKER_MASK_Rss != 0 {
                self.output_samples[DCA_SPEAKER_Rs] = self.output_samples[DCA_SPEAKER_Rss].take();
                self.output_mask = (self.output_mask & !DCA_SPEAKER_MASK_Rss) | DCA_SPEAKER_MASK_Rs;
            }
        }

        // Handle downmixing to stereo request
        let p_dmix_embedded = self.chset[0].dmix_embedded;
        let p_dmix_type = self.chset[0].dmix_type;
        let request_mask = if self.request_channel_layout == DCA_SPEAKER_LAYOUT_STEREO
            && dca_has_stereo(self.output_mask)
            && p_dmix_embedded != 0
            && (p_dmix_type == DCA_DMIX_TYPE_LORO || p_dmix_type == DCA_DMIX_TYPE_LTRT)
        {
            DCA_SPEAKER_LAYOUT_STEREO
        } else {
            self.output_mask
        };
        let (ch_remap, wav_mask, nch_out) = self.set_channel_layout(request_mask);
        if nch_out == 0 {
            return Err(AVERROR_EINVAL);
        }

        let sample_rate = self.chset[0].freq << (self.nfreqbands - 1);
        let (format, shift) = match self.chset[0].storage_bit_res {
            16 => (AV_SAMPLE_FMT_S16P, 16 - self.chset[0].pcm_bit_res),
            20 | 24 => (AV_SAMPLE_FMT_S32P, 24 - self.chset[0].pcm_bit_res),
            _ => return Err(AVERROR_EINVAL),
        };

        let nsamples = self.nframesamples << (self.nfreqbands - 1);

        // Downmix primary channel set to stereo
        if request_mask != self.output_mask {
            let coeff = self.chset[0].dmix_coeff;
            downmix_to_stereo_fixed(
                &mut self.output_samples,
                &coeff,
                nsamples as usize,
                self.output_mask,
            )?;
        }

        let mut frame = AVFrame::new();
        frame.format = format;
        frame.channels = nch_out as i32;
        frame.sample_rate = sample_rate;
        frame.nb_samples = nsamples;
        frame.channel_layout = wav_mask;
        frame.time_base = AVRational::new(1, sample_rate.max(1));

        for i in 0..nch_out {
            let spkr = ch_remap[i];
            let samples = self.output_samples[spkr].as_ref().ok_or(AVERROR_EINVAL)?;
            if format == AV_SAMPLE_FMT_S16P {
                let bytes: Vec<u8> = samples
                    .iter()
                    .flat_map(|&s| {
                        let v = (s as i64 * (1i64 << shift)) as i32;
                        (clip_int16(v) as i16).to_le_bytes()
                    })
                    .collect();
                frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[i] = bytes.len() as i32;
            } else {
                let bytes: Vec<u8> = samples
                    .iter()
                    .flat_map(|&s| {
                        let v = (s as i64 * (1i64 << shift)) as i32;
                        (clip23(v) << 8).to_le_bytes()
                    })
                    .collect();
                frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[i] = bytes.len() as i32;
            }
        }

        // Matrix encoding side data (not represented).
        if self.one_to_one_map_ch_to_spkr == 0 {
            if self.representation_type == DCA_REPR_TYPE_LTRT {
                matrix_encoding = AV_MATRIX_ENCODING_DOLBY;
            } else if self.representation_type == DCA_REPR_TYPE_LHRH {
                matrix_encoding = AV_MATRIX_ENCODING_DOLBYHEADPHONE;
            }
        } else if request_mask != self.output_mask && p_dmix_type == DCA_DMIX_TYPE_LTRT {
            matrix_encoding = AV_MATRIX_ENCODING_DOLBY;
        }
        let _ = matrix_encoding;

        Ok(frame)
    }

    /// `ff_dca_set_channel_layout` (dcadec.c), default channel order.
    fn set_channel_layout(&self, dca_mask: u32) -> (Vec<usize>, u64, usize) {
        let dca2wav: &[u8; 28] = if dca_mask == DCA_SPEAKER_LAYOUT_7POINT0_WIDE
            || dca_mask == DCA_SPEAKER_LAYOUT_7POINT1_WIDE
        {
            &DCA2WAV_WIDE
        } else {
            &DCA2WAV_NORM
        };
        let mut ch_remap = Vec::new();
        let mut wav_mask: u64 = 0;
        let mut wav_map = [0usize; 18];
        for dca_ch in 0..28 {
            if dca_mask & (1 << dca_ch) != 0 {
                let wav_ch = dca2wav[dca_ch] as usize;
                if wav_mask & (1 << wav_ch) == 0 {
                    wav_map[wav_ch] = dca_ch;
                    wav_mask |= 1 << wav_ch;
                }
            }
        }
        for wav_ch in 0..18usize {
            if wav_mask & (1 << wav_ch) != 0 {
                ch_remap.push(wav_map[wav_ch]);
            }
        }
        let n = ch_remap.len();
        (ch_remap, wav_mask, n)
    }
}

// ---------------------------------------------------------------------------
// dcamath.h
// ---------------------------------------------------------------------------

fn norm_(a: i64, bits: i32) -> i32 {
    if bits > 0 {
        ((a + (1i64 << (bits - 1))) >> bits) as i32
    } else {
        a as i32
    }
}

fn norm16(a: i64) -> i32 {
    norm_(a, 16)
}

fn mul15(a: i32, b: i32) -> i32 {
    norm_((a as i64) * (b as i64), 15)
}

fn mul16(a: i32, b: i32) -> i32 {
    norm_((a as i64) * (b as i64), 16)
}

fn mul22(a: i32, b: i32) -> i32 {
    norm_((a as i64) * (b as i64), 22)
}

fn mul23(a: i32, b: i32) -> i32 {
    norm_((a as i64) * (b as i64), 23)
}

fn clip23(a: i32) -> i32 {
    a.clamp(-(1 << 23), (1 << 23) - 1)
}

fn clip_int16(a: i32) -> i32 {
    a.clamp(-(1 << 15), (1 << 15) - 1)
}

fn av_ceil_log2(x: i32) -> i32 {
    if x <= 1 {
        0
    } else {
        32 - ((x as u32) - 1).leading_zeros() as i32
    }
}

// ---------------------------------------------------------------------------
// dcadsp.c
// ---------------------------------------------------------------------------

/// `decor_c` (dcadsp.c).
fn decor(dst: &mut [i32], src: &[i32], coeff: i32, len: usize) {
    for i in 0..len {
        // (int)(src * (SUINT)coeff + 4) >> 3 — arithmetic shift on the
        // signed reinterpretation, then += as unsigned.
        let t = ((src[i] as u32)
            .wrapping_mul(coeff as u32)
            .wrapping_add(1 << 2)) as i32;
        dst[i] = dst[i].wrapping_add(t >> 3);
    }
}

/// `dmix_sub_c` (dcadsp.c).
fn dmix_sub(dst: &mut [i32], src: &[i32], coeff: i32, len: usize) {
    for i in 0..len {
        dst[i] = dst[i].wrapping_sub(mul15(src[i], coeff) as u32 as i32);
    }
}

/// `dmix_scale_c` (dcadsp.c).
fn dmix_scale(dst: &mut [i32], scale: i32, len: usize) {
    for i in 0..len {
        dst[i] = mul15(dst[i], scale);
    }
}

/// `dmix_add_c` (dcadsp.c).
fn dmix_add(dst: &mut [i32], src: &[i32], coeff: i32, len: usize) {
    for i in 0..len {
        dst[i] = dst[i].wrapping_add(mul15(src[i], coeff) as u32 as i32);
    }
}

/// `assemble_freq_bands_c` (dcadsp.c). `src0` carries the 8-sample
/// decimator-history prefix; `src1` is the band-1 data. Both are modified
/// in place; the interleaved 2x output is written to `dst`.
fn assemble_freq_bands(
    dst: &mut [i32],
    src0: &mut [i32],
    src1: &mut [i32],
    coeff: &[i32; 20],
    len: usize,
) {
    let base = DCA_XLL_DECI_HISTORY_MAX;
    // filter0(src0, src1, coeff[0], len)
    for i in 0..len {
        src0[base + i] = src0[base + i].wrapping_sub(mul22(src1[i], coeff[0]));
    }
    // filter0(src1, src0, coeff[1], len)
    for i in 0..len {
        src1[i] = src1[i].wrapping_sub(mul22(src0[base + i], coeff[1]));
    }
    // filter0(src0, src1, coeff[2], len)
    for i in 0..len {
        src0[base + i] = src0[base + i].wrapping_sub(mul22(src1[i], coeff[2]));
    }
    // filter0(src1, src0, coeff[3], len)
    for i in 0..len {
        src1[i] = src1[i].wrapping_sub(mul22(src0[base + i], coeff[3]));
    }

    let mut off = base as i32;
    for i in 0..8 {
        // filter1(src0, src1, coeff[i + 4], len)
        for j in 0..len {
            let idx = (off + j as i32) as usize;
            src0[idx] = src0[idx].wrapping_sub(mul23(src1[j], coeff[i + 4]));
        }
        // filter1(src1, src0, coeff[i + 12], len)
        for j in 0..len {
            let idx = (off + j as i32) as usize;
            src1[j] = src1[j].wrapping_sub(mul23(src0[idx], coeff[i + 12]));
        }
        // filter1(src0, src1, coeff[i + 4], len)
        for j in 0..len {
            let idx = (off + j as i32) as usize;
            src0[idx] = src0[idx].wrapping_sub(mul23(src1[j], coeff[i + 4]));
        }
        off -= 1;
    }

    // for (i = 0; i < len; i++) { *dst++ = *src1++; *dst++ = *++src0; }
    let mut o = base as i32 - 8;
    let mut d = 0usize;
    for i in 0..len {
        dst[d] = src1[i];
        d += 1;
        o += 1;
        dst[d] = src0[o as usize];
        d += 1;
    }
}

/// `ff_dca_downmix_to_stereo_fixed` (dcadec.c).
fn downmix_to_stereo_fixed(
    samples: &mut [Option<Vec<i32>>],
    coeff_l: &[i32],
    nsamples: usize,
    ch_mask: u32,
) -> Result<(), i32> {
    let max_spkr = 31 - ch_mask.leading_zeros() as usize;
    let ncoeff = av_popcount(ch_mask) as usize;
    let coeff_r = &coeff_l[ncoeff..];

    if !dca_has_stereo(ch_mask) {
        return Err(AVERROR_EINVAL);
    }

    // Scale left and right channels
    let pos = if ch_mask & DCA_SPEAKER_MASK_C != 0 { 1 } else { 0 };
    {
        let l = samples[DCA_SPEAKER_L].as_mut().ok_or(AVERROR_EINVAL)?;
        dmix_scale(l, coeff_l[pos], nsamples);
    }
    {
        let r = samples[DCA_SPEAKER_R].as_mut().ok_or(AVERROR_EINVAL)?;
        dmix_scale(r, coeff_r[pos + 1], nsamples);
    }

    // Downmix remaining channels
    let mut cli = 0usize;
    let mut cri = 0usize;
    for spkr in 0..=max_spkr {
        if ch_mask & (1u32 << spkr) == 0 {
            continue;
        }
        if coeff_l[cli] != 0 && spkr != DCA_SPEAKER_L {
            let (dst, src) = split_samples(samples, DCA_SPEAKER_L, spkr);
            dmix_add(dst, src, coeff_l[cli], nsamples);
        }
        if coeff_r[cri] != 0 && spkr != DCA_SPEAKER_R {
            let (dst, src) = split_samples(samples, DCA_SPEAKER_R, spkr);
            dmix_add(dst, src, coeff_r[cri], nsamples);
        }
        cli += 1;
        cri += 1;
    }
    Ok(())
}

/// Split two speaker planes out of the output_samples array.
fn split_samples(samples: &mut [Option<Vec<i32>>], a: usize, b: usize) -> (&mut [i32], &[i32]) {
    if a < b {
        let (l, r) = samples.split_at_mut(b);
        (
            l[a].as_mut().expect("plane"),
            r[0].as_ref().expect("plane"),
        )
    } else {
        let (l, r) = samples.split_at_mut(a);
        (
            r[0].as_mut().expect("plane"),
            l[b].as_ref().expect("plane"),
        )
    }
}

/// `dca2wav_norm` / `dca2wav_wide` (dcadec.c).
const DCA2WAV_NORM: [u8; 28] = [
    2, 0, 1, 9, 10, 3, 8, 4, 5, 9, 10, 6, 7, 12, 13, 14, 3, 6, 7, 11, 12, 14, 16, 15, 17, 8, 4, 5,
];
const DCA2WAV_WIDE: [u8; 28] = [
    2, 0, 1, 4, 5, 3, 8, 4, 5, 9, 10, 6, 7, 12, 13, 14, 3, 6, 7, 11, 12, 14, 16, 15, 17, 8, 4, 5,
];

/// `FF_DCA_DMIXTABLE_*` (dcadata.h).
const FF_DCA_DMIXTABLE_SIZE: usize = 242;
const FF_DCA_INV_DMIXTABLE_SIZE: usize = 201;
const FF_DCA_DMIXTABLE_OFFSET: usize = FF_DCA_DMIXTABLE_SIZE - FF_DCA_INV_DMIXTABLE_SIZE;

/// Band data slice: band 0 with `nfreqbands > 1` carries the 8-sample
/// decimator-history prefix; everything else starts at 0.
fn band_data_slice(buf: &[i32], band: usize, nfreqbands: i32) -> &[i32] {
    if band == 0 && nfreqbands > 1 {
        &buf[DCA_XLL_DECI_HISTORY_MAX..]
    } else {
        buf
    }
}

fn band_data_slice_mut(buf: &mut [i32], band: usize, nfreqbands: i32) -> &mut [i32] {
    if band == 0 && nfreqbands > 1 {
        &mut buf[DCA_XLL_DECI_HISTORY_MAX..]
    } else {
        buf
    }
}

/// Split two channel buffers of one band into (dst, src) data slices.
fn split_band_pair(
    bufs: &mut [Vec<i32>],
    a: usize,
    b: usize,
    band: usize,
    nfreqbands: i32,
) -> (&mut [i32], &[i32]) {
    if a < b {
        let (l, r) = bufs.split_at_mut(b);
        let dst = band_data_slice_mut(&mut l[a], band, nfreqbands);
        let src = band_data_slice(&r[0], band, nfreqbands);
        (dst, src)
    } else {
        let (l, r) = bufs.split_at_mut(a);
        let dst = band_data_slice_mut(&mut r[0], band, nfreqbands);
        let src = band_data_slice(&l[b], band, nfreqbands);
        (dst, src)
    }
}

/// Split two channel sets' band buffers into (dst, src) data slices.
fn split_band_pair_bands(
    chset: &mut [DcaXllChSet],
    ci: usize,
    oi: usize,
    j: usize,
    k: usize,
    band: usize,
) -> (&mut [i32], &[i32]) {
    if ci < oi {
        let (l, r) = chset.split_at_mut(oi);
        let nfb_l = l[ci].nfreqbands;
        let nfb_r = r[0].nfreqbands;
        let dst = band_data_slice_mut(&mut l[ci].bands[band].msb_sample_buffer[j], band, nfb_l);
        let src = band_data_slice(&r[0].bands[band].msb_sample_buffer[k], band, nfb_r);
        (dst, src)
    } else {
        let (l, r) = chset.split_at_mut(ci);
        let nfb_l = l[oi].nfreqbands;
        let nfb_r = r[0].nfreqbands;
        let src = band_data_slice(&l[oi].bands[band].msb_sample_buffer[k], band, nfb_l);
        let dst = band_data_slice_mut(&mut r[0].bands[band].msb_sample_buffer[j], band, nfb_r);
        (dst, src)
    }
}

fn split_deci(
    chset: &mut [DcaXllChSet],
    ci: usize,
    oi: usize,
    j: usize,
    k: usize,
) -> (&mut [i32; DCA_XLL_DECI_HISTORY_MAX], &[i32; DCA_XLL_DECI_HISTORY_MAX]) {
    if ci < oi {
        let (l, r) = chset.split_at_mut(oi);
        (&mut l[ci].deci_history[j], &r[0].deci_history[k])
    } else {
        let (l, r) = chset.split_at_mut(ci);
        (&mut r[0].deci_history[j], &l[oi].deci_history[k])
    }
}

impl Decoder for DcaXllDecoder {
    fn open(&mut self, _par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }
    fn send_packet(&mut self, _packet: Option<&AVPacket>) -> Result<(), i32> {
        Err(AVERROR_EAGAIN)
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        Err(rustmpeg_util::error::AVERROR_EOF)
    }
    fn flush(&mut self) {
        DcaXllDecoder::flush(self);
    }
    fn codec_id(&self) -> i32 {
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS
    }
    fn name(&self) -> &'static str {
        "dca_xll"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xll_math_helpers() {
        assert_eq!(mul15(1 << 15, 1 << 15), 1 << 15);
        assert_eq!(mul16(1 << 16, 1 << 16), 1 << 16);
        assert_eq!(clip23(1 << 24), (1 << 23) - 1);
        assert_eq!(clip23(-(1 << 24)), -(1 << 23));
        assert_eq!(norm16(1 << 20), 1 << 4);
    }

    #[test]
    fn xll_syncwords() {
        assert_eq!(DCA_SYNCWORD_XLL, 0x41A2_9547);
        assert_eq!(DCA_SYNCWORD_XLL_X, 0x0200_0850);
    }

    #[test]
    fn xll_core_map_spkr() {
        let mut core = DcaXllCore::default();
        core.ch_mask = DCA_SPEAKER_MASK_L | DCA_SPEAKER_MASK_R | DCA_SPEAKER_MASK_Ls | DCA_SPEAKER_MASK_Rs;
        assert_eq!(core.map_spkr(DCA_SPEAKER_L as i32), DCA_SPEAKER_L as i32);
        assert_eq!(core.map_spkr(DCA_SPEAKER_Lss as i32), DCA_SPEAKER_Ls as i32);
        assert_eq!(core.map_spkr(DCA_SPEAKER_Rss as i32), DCA_SPEAKER_Rs as i32);
        assert_eq!(core.map_spkr(DCA_SPEAKER_C as i32), -1);
    }

    #[test]
    fn xll_get_linear() {
        // get_linear: (v >> 1) ^ -(v & 1). 2-bit codes 00,01,10,11 ->
        // 0,-1,1,-2 packed MSB-first: 0b00011011.
        let data = [0x1Bu8];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(get_linear(&mut gb, 2), 0);
        assert_eq!(get_linear(&mut gb, 2), -1);
        assert_eq!(get_linear(&mut gb, 2), 1);
        assert_eq!(get_linear(&mut gb, 2), -2);
    }
}
