//! Oracle tests for the `mpegvideo_dec` common reconstruction engine
//! (port of `libavcodec/mpegvideo_dec.c`, FFmpeg release/9.1).
//!
//! The engine is exercised end-to-end by a compact MPEG-1 decoder harness
//! built on top of it: the harness parses the sequence/picture/slice/
//! macroblock layer of a real MPEG-1 elementary stream and drives
//! `ff_mpv_decode_init` / `ff_mpv_common_init` / `ff_mpv_frame_start` /
//! `ff_mpv_reconstruct_mb` / `ff_mpv_frame_end`.  The decoded raw YUV is
//! compared against:
//!
//!   * embedded reference frames produced by the system FFmpeg 9.1
//!     (`mpeg1_ip_ref.hex`, `mpeg1_ip_lr{1,2,3}_ref.hex` for `-lowres`), and
//!   * a live `ffmpeg`/`ffprobe` oracle discovered by walking `PATH`
//!     (skipping any binary whose `-version` mentions "rustmpeg").
//!
//! Fixtures: `mpeg1_ip_pkts.hex` is a 64x48 MPEG-1 I+P+P+P elementary stream
//! (`testsrc2`, `-bf 0 -g 4`, bitexact).  The lowres references are the same
//! stream decoded with `ffmpeg -lowres N`.
//!
//! The MPEG-1 syntax layer below is a literal port of the block/motion
//! helpers from `libavcodec/mpeg12dec.c` + `mpeg12.c` (release/9.1):
//! `ff_mpeg1_decode_block_intra`, `mpeg1_decode_block_inter`,
//! `mpeg_decode_motion`, `decode_dc`, `mpeg_get_qscale`.  For MPEG-1/2 the
//! parser performs the *full* dequantisation (intra AC `>>4`, inter AC `>>5`,
//! DC `* quant_matrix[0]`) and `mpv_reconstruct_mb_internal` runs a bare
//! `idct_put`/`idct_add` (the `IS_MPEG12_H261` branch), so no separate
//! `dct_unquantize_*` call is needed on this path.

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, avcodec_open2, AVCodecHandle};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG1VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_codecs_video::mpeg12_tables::{
    MPEG12_DC_CHR_BITS, MPEG12_DC_CHR_CODE, MPEG12_DC_LUM_BITS, MPEG12_DC_LUM_CODE,
    MPEG12_LEVEL, MPEG12_MB_ADDR_INCR, MPEG12_MB_MOTION_VECTOR, MPEG12_MB_PAT, MPEG12_RUN,
    MPEG1_DEFAULT_NON_INTRA_MATRIX, MPEG1_INTRA_MATRIX, MPEG1_RL_CODEBITS, MPEG1_RL_ESC,
    MPEG1_RL_EOB,
};
use rustmpeg_codecs_video::mpegvideo_dec as mvd;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVFrame, AVPacket};

use std::cell::RefCell;
use std::rc::Rc;

// ---------------------------------------------------------------------------
// PATH-walking ffmpeg / ffprobe oracle (skips rustmpeg binaries)
// ---------------------------------------------------------------------------

fn find_oracle(exe: &str) -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        return Some(p.into());
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = std::process::Command::new(&candidate)
            .arg("-version")
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

fn oracle_ffmpeg() -> Option<std::path::PathBuf> {
    find_oracle(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" })
}

fn oracle_ffprobe() -> Option<std::path::PathBuf> {
    find_oracle(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
}

// ---------------------------------------------------------------------------
// Compact MPEG-1 bit reader + VLC (mirrors mpeg12.rs's Gd/get_vlc)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Gd<'a> {
    data: &'a [u8],
    index: i64,
    size_in_bits: i64,
}

impl<'a> Gd<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            index: 0,
            size_in_bits: (data.len() as i64) * 8,
        }
    }
    fn bits_left(&self) -> i64 {
        self.size_in_bits - self.index
    }
    fn byte(&self, i: i64) -> u8 {
        if i >= 0 && (i as usize) < self.data.len() {
            self.data[i as usize]
        } else {
            0
        }
    }
    fn cache(&self) -> u32 {
        let byte = self.index >> 3;
        let bit = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v = (v << 8) | self.byte(byte + k) as u64;
        }
        ((v << bit) >> 32) as u32
    }
    fn show(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        self.cache() >> (32 - n as u32)
    }
    fn get(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let v = self.show(n);
        self.index += n as i64;
        v
    }
    fn get1(&mut self) -> u32 {
        let byte = self.byte(self.index >> 3);
        let shift = (self.index & 7) as u32;
        self.index += 1;
        ((byte << shift) >> 7) as u32
    }
    fn skip(&mut self, n: i32) {
        self.index += n as i64;
    }
    fn show_sbits(&self, n: i32) -> i32 {
        let v = self.show(n) as i32;
        if n > 0 && (v & (1 << (n - 1))) != 0 {
            v - (1 << n)
        } else {
            v
        }
    }
    fn get_sbits(&mut self, n: i32) -> i32 {
        let v = self.get(n) as i32;
        if n > 0 && (v & (1 << (n - 1))) != 0 {
            v - (1 << n)
        } else {
            v
        }
    }
    fn get_xbits(&mut self, n: i32) -> i32 {
        let v = self.get(n) as i32;
        if n > 0 && (v & (1 << (n - 1))) != 0 {
            v - (1 << n)
        } else {
            v
        }
    }
}

fn sign_extend(v: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    (v << shift) >> shift
}

#[derive(Clone, Copy)]
struct VlcEntry {
    code: u16,
    len: u8,
    sym: i16,
}

fn build_vlc(codes: &[u16], lens: &[u8], syms: &[i16]) -> Vec<VlcEntry> {
    codes
        .iter()
        .zip(lens)
        .zip(syms)
        .map(|((&c, &l), &s)| VlcEntry { code: c, len: l, sym: s })
        .collect()
}
fn build_vlc_flat(flat: &[u8], n: usize, syms: &[i16]) -> Vec<VlcEntry> {
    (0..n)
        .map(|i| VlcEntry { code: flat[2 * i] as u16, len: flat[2 * i + 1], sym: syms[i] })
        .collect()
}
fn get_vlc(gb: &mut Gd, tab: &[VlcEntry]) -> i32 {
    let maxlen = tab.iter().map(|e| e.len).max().unwrap_or(0) as u32;
    if maxlen == 0 {
        return -1;
    }
    let bits = gb.show(maxlen as i32);
    for len in 1..=maxlen {
        let prefix = bits >> (maxlen - len);
        for e in tab {
            if e.len as u32 == len && e.code as u32 == prefix {
                gb.skip(len as i32);
                return e.sym as i32;
            }
        }
    }
    -1
}

// P-frame macroblock_type VLC (mpeg12data.c table_mb_ptype) -> mb_type bits.
const MB_TYPE_INTRA: i32 = 1 << 0;
const MB_TYPE_16X16: i32 = 1 << 3;
const MB_TYPE_CBP: i32 = 1 << 10;
const MB_TYPE_QUANT: i32 = 1 << 11;
const MB_TYPE_FORWARD_MV: i32 = 1 << 12;
const MB_TYPE_ZERO_MV: i32 = 1 << 9;
const MB_TYPE_SKIP: i32 = 1 << 17;
const PTYPE2MB_TYPE: [i32; 7] = [
    MB_TYPE_INTRA,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP | MB_TYPE_ZERO_MV | MB_TYPE_16X16,
    MB_TYPE_FORWARD_MV,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP,
    MB_TYPE_QUANT | MB_TYPE_INTRA,
    MB_TYPE_QUANT | MB_TYPE_FORWARD_MV | MB_TYPE_CBP | MB_TYPE_ZERO_MV | MB_TYPE_16X16,
    MB_TYPE_QUANT | MB_TYPE_FORWARD_MV | MB_TYPE_CBP,
];
const TABLE_MB_PTYPE: [(u16, u8); 7] = [(3, 5), (1, 2), (1, 3), (1, 1), (1, 6), (1, 5), (2, 5)];

struct Tables {
    dc_lum: Vec<VlcEntry>,
    dc_chroma: Vec<VlcEntry>,
    mv: Vec<VlcEntry>,
    mbincr: Vec<VlcEntry>,
    mb_pat: Vec<VlcEntry>,
    mb_ptype: Vec<VlcEntry>,
    rl_mpeg1: Vec<VlcEntry>,
}

impl Tables {
    fn new() -> Self {
        let mut mv_syms = [0i16; 17];
        let mut incr_syms = [0i16; 36];
        let mut pat_syms = [0i16; 64];
        let mut pt_syms = [0i16; 7];
        for (i, s) in mv_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        for (i, s) in incr_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        for (i, s) in pat_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        for (i, s) in pt_syms.iter_mut().enumerate() {
            *s = PTYPE2MB_TYPE[i] as i16;
        }
        let mut rl1_codes = [0u16; 113];
        let mut rl1_lens = [0u8; 113];
        for i in 0..111 {
            rl1_codes[i] = MPEG1_RL_CODEBITS[2 * i];
            rl1_lens[i] = MPEG1_RL_CODEBITS[2 * i + 1] as u8;
        }
        rl1_codes[111] = MPEG1_RL_ESC.0;
        rl1_lens[111] = MPEG1_RL_ESC.1;
        rl1_codes[112] = MPEG1_RL_EOB.0;
        rl1_lens[112] = MPEG1_RL_EOB.1;
        let mut rl_syms = [0i16; 113];
        for (i, s) in rl_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        let dc_lum = build_vlc(
            &MPEG12_DC_LUM_CODE,
            &MPEG12_DC_LUM_BITS,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        );
        let dc_chroma = build_vlc(
            &MPEG12_DC_CHR_CODE,
            &MPEG12_DC_CHR_BITS,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        );
        let mu_ptype: Vec<u16> = TABLE_MB_PTYPE.iter().map(|t| t.0).collect();
        let mu_ptype_l: Vec<u8> = TABLE_MB_PTYPE.iter().map(|t| t.1).collect();
        Self {
            dc_lum,
            dc_chroma,
            mv: build_vlc_flat(&MPEG12_MB_MOTION_VECTOR, 17, &mv_syms),
            mbincr: build_vlc_flat(&MPEG12_MB_ADDR_INCR, 36, &incr_syms),
            mb_pat: build_vlc_flat(&MPEG12_MB_PAT, 64, &pat_syms),
            mb_ptype: build_vlc(&mu_ptype, &mu_ptype_l, &pt_syms),
            rl_mpeg1: build_vlc(&rl1_codes, &rl1_lens, &rl_syms),
        }
    }
}

/// `GET_RL_VLC` result: (level, run); escape = (0, 65), EOB = (127, 0).
fn get_rl(gb: &mut Gd, tab: &[VlcEntry]) -> (i32, i32) {
    let sym = get_vlc(gb, tab);
    match sym {
        0..=110 => (MPEG12_LEVEL[sym as usize] as i32, MPEG12_RUN[sym as usize] as i32 + 1),
        111 => (0, 65),
        112 => (127, 0),
        _ => (64, 65),
    }
}

// ---------------------------------------------------------------------------
// The MPEG-1 decoder harness driving the mpegvideo_dec engine
// ---------------------------------------------------------------------------

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const PICT_FRAME: i32 = 3;
const MV_DIR_FORWARD: i32 = 1;
const MV_TYPE_16X16: i32 = 0;

struct Harness {
    s: mvd::MpegEncContext,
    t: Tables,
    mb_width: i32,
    mb_height: i32,
    qscale: i32,
    pict_type: i32,
    block: [[i16; 64]; 12],
    block_last_index: [i32; 12],
    last_dc: [i32; 3],
    last_mv: [[[i32; 2]; 2]; 2],
    mv: [[[i32; 2]; 4]; 2],
    mv_dir: i32,
    mv_type: i32,
    mb_intra: bool,
    mb_skipped: bool,
    intra_matrix: [u16; 64],
    inter_matrix: [u16; 64],
    /// `s.intra_scantable.permutated` (the scan the engine places coefficients
    /// with), snapshotted after `ff_mpv_common_init`.
    zigzag: [u8; 64],
}

/// Minimal decoder instance so `avcodec_open2` sets `avctx->internal`
/// (required by `ff_get_buffer` -> `ff_decode_frame_props`).
struct DummyDecoder;
impl Decoder for DummyDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }
    fn send_packet(&mut self, _packet: Option<&AVPacket>) -> Result<(), i32> {
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        Err(AVERROR_EAGAIN)
    }
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MPEG1VIDEO
    }
    fn name(&self) -> &'static str {
        "mpegvideo_oracle_dummy"
    }
}

impl Harness {
    /// Build a fully initialised decoder context.  `lowres` mirrors
    /// `avctx->lowres`: the coded (full-res) dimensions drive the MB grid while
    /// the visible/output dimensions are `width >> lowres`.
    fn new(width: i32, height: i32, lowres: i32) -> Self {
        let mut ctx = avcodec_alloc_context3(None);
        ctx.coded_width = width;
        ctx.coded_height = height;
        ctx.set_width_height(width, height);
        ctx.set_pix_fmt(AV_PIX_FMT_YUV420P);
        let handle = AVCodecHandle::from_decoder(Box::new(DummyDecoder));
        avcodec_open2(&mut ctx, Some(handle), None).expect("avcodec_open2");
        if lowres > 0 {
            ctx.set_option_int("lowres", i64::from(lowres));
            ctx.set_width_height(width >> lowres, height >> lowres);
        }
        let avctx = Rc::new(RefCell::new(ctx));

        let mut s = mvd::MpegEncContext::new(avctx);
        s.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        s.width = width;
        s.height = height;
        s.out_format = mvd::FMT_MPEG1;
        s.dct_unquantize_intra = Some(unquant_mpeg1_intra);
        s.dct_unquantize_inter = Some(unquant_mpeg1_inter);
        for i in 0..64 {
            s.intra_matrix[i] = MPEG1_INTRA_MATRIX[i];
            s.chroma_intra_matrix[i] = MPEG1_INTRA_MATRIX[i];
            s.inter_matrix[i] = MPEG1_DEFAULT_NON_INTRA_MATRIX[i];
            s.chroma_inter_matrix[i] = MPEG1_DEFAULT_NON_INTRA_MATRIX[i];
        }
        let avctx = s.avctx.clone();
        assert_eq!(mvd::ff_mpv_decode_init(&mut s, avctx), 0);
        assert_eq!(mvd::ff_mpv_common_init(&mut s), 0);

        let mb_width = (width + 15) / 16;
        let mb_height = (height + 15) / 16;
        let zigzag = s.intra_scantable.permutated;
        Self {
            s,
            t: Tables::new(),
            mb_width,
            mb_height,
            qscale: 1,
            pict_type: AV_PICTURE_TYPE_I,
            block: [[0; 64]; 12],
            block_last_index: [-1; 12],
            last_dc: [0; 3],
            last_mv: [[[0; 2]; 2]; 2],
            mv: [[[0; 2]; 4]; 2],
            mv_dir: 0,
            mv_type: MV_TYPE_16X16,
            mb_intra: false,
            mb_skipped: false,
            intra_matrix: MPEG1_INTRA_MATRIX,
            inter_matrix: MPEG1_DEFAULT_NON_INTRA_MATRIX,
            zigzag,
        }
    }

    fn decode_sequence(&mut self, gb: &mut Gd) -> Result<(), i32> {
        let _width = gb.get(12);
        let _height = gb.get(12);
        let _aspect = gb.get(4);
        let _framerate = gb.get(4);
        let _bitrate = gb.get(18);
        let _marker = gb.get1();
        let _vbv = gb.get(10);
        let _constrained = gb.get1();
        let load_intra = gb.get1();
        let load_nonintra = gb.get1();
        if load_intra != 0 {
            for i in 0..64 {
                self.intra_matrix[i] = gb.get(8) as u16;
            }
        }
        if load_nonintra != 0 {
            for i in 0..64 {
                self.inter_matrix[i] = gb.get(8) as u16;
            }
        }
        // Keep the engine's matrices in sync with the parsed ones.
        self.s.intra_matrix = self.intra_matrix;
        self.s.chroma_intra_matrix = self.intra_matrix;
        self.s.inter_matrix = self.inter_matrix;
        self.s.chroma_inter_matrix = self.inter_matrix;
        Ok(())
    }

    fn decode_picture(&mut self, gb: &mut Gd) -> Result<(), i32> {
        let _temporal = gb.get(10);
        let pict = gb.get(3) as i32;
        if pict == 0 || pict > 3 {
            return Err(-1);
        }
        self.pict_type = pict;
        let _vbv = gb.get(16);
        if pict == AV_PICTURE_TYPE_P || pict == 3 {
            let _full_pel = gb.get1();
            let _f_code = gb.get(3);
        }
        if pict == 3 {
            let _full_pel = gb.get1();
            let _f_code = gb.get(3);
        }
        // extra information: 1-bits terminated by 0
        while gb.bits_left() > 0 {
            if gb.get1() == 0 {
                break;
            }
            gb.skip(8);
        }
        Ok(())
    }

    fn decode_dc(&mut self, gb: &mut Gd, component: usize) -> i32 {
        let code = if component == 0 {
            get_vlc(gb, &self.t.dc_lum)
        } else {
            get_vlc(gb, &self.t.dc_chroma)
        };
        if code == 0 {
            0
        } else if code > 0 {
            gb.get_xbits(code)
        } else {
            0
        }
    }

    /// `ff_mpeg1_decode_block_intra` (mpeg12.c).  Full dequant (`>>4`).
    fn decode_block_intra(&mut self, gb: &mut Gd, index: usize) -> Result<(), i32> {
        let component = if index <= 3 { 0 } else { index - 4 + 1 };
        let diff = self.decode_dc(gb, component);
        let dc = self.last_dc[component] + diff;
        self.last_dc[component] = dc;
        self.block[index][0] = (dc * self.intra_matrix[0] as i32) as i16;
        let mut i: isize = 0;
        if gb.show(2) != 0b10 {
            loop {
                let (level, run) = get_rl(gb, &self.t.rl_mpeg1);
                let mut level = level;
                let j;
                if level != 0 {
                    i += run as isize;
                    if i > 63 {
                        break;
                    }
                    j = self.zigzag[i as usize] as usize;
                    level = (level * self.qscale * self.intra_matrix[j] as i32) >> 4;
                    level = (level - 1) | 1;
                    let sb = gb.show_sbits(1);
                    level = (level ^ sb) - sb;
                    gb.skip(1);
                } else {
                    let run = gb.get(6) as isize + 1;
                    level = gb.get_sbits(8);
                    if level == -128 {
                        level = gb.get(8) as i32 - 256;
                    } else if level == 0 {
                        level = gb.get(8) as i32;
                    }
                    i += run;
                    if i > 63 {
                        break;
                    }
                    j = self.zigzag[i as usize] as usize;
                    if level < 0 {
                        level = -level;
                        level = (level * self.qscale * self.intra_matrix[j] as i32) >> 4;
                        level = (level - 1) | 1;
                        level = -level;
                    } else {
                        level = (level * self.qscale * self.intra_matrix[j] as i32) >> 4;
                        level = (level - 1) | 1;
                    }
                }
                self.block[index][j] = level as i16;
                if gb.show(2) == 0b10 {
                    break;
                }
            }
        }
        gb.skip(2);
        if i > 63 {
            return Err(-1);
        }
        self.block_last_index[index] = i as i32;
        Ok(())
    }

    /// `mpeg1_decode_block_inter` (mpeg12dec.c).  Full dequant (`>>5`).
    fn decode_block_inter(&mut self, gb: &mut Gd, n: usize) -> Result<(), i32> {
        let qscale = self.qscale;
        let quant_matrix = self.inter_matrix;
        let zigzag = self.zigzag;
        let mut i: isize = -1;
        if (gb.show(32) as i32) < 0 {
            let mut level = (3 * qscale * quant_matrix[0] as i32) >> 5;
            level = (level - 1) | 1;
            if gb.show(32) & 0x4000_0000 != 0 {
                level = -level;
            }
            self.block[n][0] = level as i16;
            i += 1;
            gb.skip(2);
            if gb.show(2) == 0b10 {
                gb.skip(2);
                self.block_last_index[n] = i as i32;
                return Ok(());
            }
        }
        loop {
            let (level, run) = get_rl(gb, &self.t.rl_mpeg1);
            let mut level = level;
            let j;
            if level != 0 {
                i += run as isize;
                if i > 63 {
                    break;
                }
                j = zigzag[i as usize] as usize;
                level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                level = (level - 1) | 1;
                let sb = gb.show_sbits(1);
                level = (level ^ sb) - sb;
                gb.skip(1);
            } else {
                let run = gb.get(6) as isize + 1;
                level = gb.get_sbits(8);
                if level == -128 {
                    level = gb.get(8) as i32 - 256;
                } else if level == 0 {
                    level = gb.get(8) as i32;
                }
                i += run;
                if i > 63 {
                    break;
                }
                j = zigzag[i as usize] as usize;
                if level < 0 {
                    level = -level;
                    level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                    level = (level - 1) | 1;
                    level = -level;
                } else {
                    level = ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5;
                    level = (level - 1) | 1;
                }
            }
            self.block[n][j] = level as i16;
            if gb.show(2) == 0b10 {
                break;
            }
        }
        gb.skip(2);
        if i > 63 {
            return Err(-1);
        }
        self.block_last_index[n] = i as i32;
        Ok(())
    }

    /// `mpeg_decode_motion` (mpeg12dec.c), f_code = 1 for MPEG-1.
    fn decode_motion(&mut self, gb: &mut Gd, fcode: i32, pred: i32) -> i32 {
        let code = get_vlc(gb, &self.t.mv);
        if code == 0 {
            return pred;
        }
        if code < 0 {
            return 0xffff;
        }
        let sign = gb.get1();
        let shift = fcode - 1;
        let mut val = code;
        if shift > 0 {
            val = (val - 1) << shift;
            val |= gb.get(shift) as i32;
            val += 1;
        }
        if sign != 0 {
            val = -val;
        }
        val += pred;
        sign_extend(val, 5 + shift)
    }

    /// Decode one slice starting at `mb_y`.  Mirrors FFmpeg's
    /// `mpeg_decode_slice` MB loop (mb_skip_run sentinel == -1).
    fn decode_slice(&mut self, mb_y: i32, buf: &[u8]) -> Result<(), i32> {
        let mut gb = Gd::new(buf);
        self.qscale = gb.get(5) as i32;
        if self.qscale == 0 {
            return Err(-1);
        }
        // extra slice info: 1-bits terminated by a 0
        if gb.bits_left() > 0 {
            loop {
                if gb.get1() == 0 {
                    break;
                }
                if gb.bits_left() <= 0 {
                    return Err(-1);
                }
            }
        }
        // first address increment
        self.s.mb_x = 0;
        loop {
            let code = get_vlc(&mut gb, &self.t.mbincr);
            if code < 0 {
                return Err(-1);
            }
            if code >= 33 {
                if code == 33 {
                    self.s.mb_x += 33;
                }
            } else {
                self.s.mb_x += code;
                break;
            }
        }
        if self.s.mb_x >= self.mb_width {
            return Err(-1);
        }
        let dc = 128;
        self.last_dc = [dc, dc, dc];
        self.last_mv = [[[0; 2]; 2]; 2];
        self.mv = [[[0; 2]; 4]; 2];
        let mut mb_skip_run: i32 = 0;
        loop {
            self.decode_mb(&mut gb, &mut mb_skip_run)?;
            // reconstruct the MB (skipped MBs copy from the reference)
            self.s.mb_y = mb_y;
            self.s.mb_intra = self.mb_intra as i32;
            self.s.mv_dir = self.mv_dir;
            self.s.mv_type = self.mv_type;
            self.s.mv = self.mv;
            self.s.qscale = self.qscale;
            self.s.block_last_index = self.block_last_index;
            self.s.mb_skipped = if mb_skip_run >= 0 && self.mb_skipped { 1 } else { 0 };
            mvd::ff_init_block_index(&mut self.s);
            mvd::ff_mpv_reconstruct_mb(&mut self.s, &mut self.block);
            self.s.mb_skipped = 0;
            self.s.mb_x += 1;
            if self.s.mb_x >= self.mb_width {
                break;
            }
            // skip mb handling: read the next address increment
            if mb_skip_run == -1 {
                mb_skip_run = 0;
                loop {
                    let code = get_vlc(&mut gb, &self.t.mbincr);
                    if code < 0 {
                        return Err(-1);
                    }
                    if code >= 33 {
                        if code == 33 {
                            mb_skip_run += 33;
                        } else if code == 35 {
                            return Err(-1);
                        }
                    } else {
                        mb_skip_run += code;
                        break;
                    }
                }
                if mb_skip_run != 0 {
                    if self.pict_type == AV_PICTURE_TYPE_I {
                        return Err(-1);
                    }
                    // skipped MB: P-frame zero-MV copy
                    self.mb_intra = false;
                    self.block_last_index = [-1; 12];
                    self.block = [[0; 64]; 12];
                    self.last_dc = [dc, dc, dc];
                    self.mv_type = MV_TYPE_16X16;
                    self.mv_dir = MV_DIR_FORWARD;
                    self.mv = [[[0; 2]; 4]; 2];
                    self.last_mv = [[[0; 2]; 2]; 2];
                    self.mb_skipped = true;
                } else {
                    self.mb_skipped = false;
                }
            }
        }
        Ok(())
    }

    fn decode_mb(&mut self, gb: &mut Gd, mb_skip_run: &mut i32) -> Result<(), i32> {
        let skip = *mb_skip_run;
        *mb_skip_run -= 1;
        if skip != 0 {
            // skipped MB (state set up by the caller)
            return Ok(());
        }
        self.mb_skipped = false;
        let mb_type: i32;
        match self.pict_type {
            AV_PICTURE_TYPE_I => {
                if gb.get1() == 0 {
                    if gb.get1() == 0 {
                        return Err(-1);
                    }
                    mb_type = MB_TYPE_QUANT | MB_TYPE_INTRA;
                } else {
                    mb_type = MB_TYPE_INTRA;
                }
            }
            AV_PICTURE_TYPE_P => {
                mb_type = get_vlc(gb, &self.t.mb_ptype);
                if mb_type < 0 {
                    return Err(-1);
                }
            }
            _ => return Err(-1),
        }
        if mb_type & 7 != 0 {
            // intra
            self.block = [[0; 64]; 12];
            self.block_last_index = [-1; 12];
            if mb_type & MB_TYPE_QUANT != 0 {
                self.qscale = gb.get(5) as i32;
            }
            self.mb_intra = true;
            for i in 0..6 {
                self.decode_block_intra(gb, i)?;
            }
        } else {
            // inter
            self.block = [[0; 64]; 12];
            self.block_last_index = [-1; 12];
            self.mb_intra = false;
            self.mv_dir = MV_DIR_FORWARD;
            if mb_type & MB_TYPE_ZERO_MV != 0 {
                self.mv_type = MV_TYPE_16X16;
                self.mv = [[[0; 2]; 4]; 2];
                if mb_type & MB_TYPE_QUANT != 0 {
                    self.qscale = gb.get(5) as i32;
                }
            } else {
                self.mv_type = MV_TYPE_16X16;
                if mb_type & MB_TYPE_QUANT != 0 {
                    self.qscale = gb.get(5) as i32;
                }
                // 16x16 forward motion (f_code = 1 for MPEG-1)
                let pred = self.last_mv[0][0][0];
                self.mv[0][0][0] = self.decode_motion(gb, 1, pred);
                self.last_mv[0][0][0] = self.mv[0][0][0];
                let pred = self.last_mv[0][0][1];
                self.mv[0][0][1] = self.decode_motion(gb, 1, pred);
                self.last_mv[0][0][1] = self.mv[0][0][1];
            }
            // cbp
            if mb_type & MB_TYPE_CBP != 0 {
                let cbp = get_vlc(gb, &self.t.mb_pat);
                if cbp < 0 {
                    return Err(-1);
                }
                let cbp = cbp as u32;
                for n in 0..6 {
                    let mask = if n < 4 { 1u32 << (3 - n) } else { 1u32 << (5 - n) };
                    if cbp & mask != 0 {
                        self.decode_block_inter(gb, n)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// `dct_unquantize_mpeg1_intra_c` (mpegvideo_unquantize.c).  Installed for
/// completeness; the MPEG-1/2 reconstruct path does not call it.
fn unquant_mpeg1_intra(s: &mvd::MpegEncContext, block: &mut [i16; 64], n: i32, qscale: i32) {
    let n_coeffs = s.block_last_index[n as usize];
    let dc = if n < 4 { s.y_dc_scale } else { s.c_dc_scale };
    block[0] = block[0].wrapping_mul(dc as i16);
    for i in 1..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = -level;
                level = (level * qscale * s.intra_matrix[j] as i32) >> 3;
                level = (level - 1) | 1;
                level = -level;
            } else {
                level = (level * qscale * s.intra_matrix[j] as i32) >> 3;
                level = (level - 1) | 1;
            }
            block[j] = level as i16;
        }
    }
}

/// `dct_unquantize_mpeg1_inter_c` (mpegvideo_unquantize.c).
fn unquant_mpeg1_inter(s: &mvd::MpegEncContext, block: &mut [i16; 64], n: i32, qscale: i32) {
    let _ = n;
    let n_coeffs = s.block_last_index[0];
    for i in 0..=n_coeffs {
        let j = s.intra_scantable.permutated[i as usize] as usize;
        let mut level = block[j] as i32;
        if level != 0 {
            if level < 0 {
                level = -level;
                level = (((level << 1) + 1) * qscale * s.inter_matrix[j] as i32) >> 4;
                level = (level - 1) | 1;
                level = -level;
            } else {
                level = (((level << 1) + 1) * qscale * s.inter_matrix[j] as i32) >> 4;
                level = (level - 1) | 1;
            }
            block[j] = level as i16;
        }
    }
}

// ---------------------------------------------------------------------------
// Fixtures + checks
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Extract the visible YUV420p planes (tightly packed) from an AVFrame.
/// `AVFrame::plane(i)` already starts at the visible origin (`data_offset`).
fn frame_yuv(f: &AVFrame, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3 / 2);
    for p in 0..3 {
        let (pw, ph) = if p == 0 { (w, h) } else { ((w + 1) / 2, (h + 1) / 2) };
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..ph {
            out.extend_from_slice(&plane[y * ls..y * ls + pw]);
        }
    }
    out
}

/// Decode the fixture and return the per-frame YUV.  A frame is emitted when
/// the next picture starts (I/P-only, no reordering).
fn decode_frames(data: &[u8], w: usize, h: usize, lowres: i32) -> Vec<Vec<u8>> {
    let mut harn = Harness::new(w as i32, h as i32, lowres);
    let vw = w >> lowres;
    let vh = h >> lowres;
    let mut frames = Vec::new();
    let mut i = 0usize;
    let mut pending = false;
    while i + 4 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let code = data[i + 3];
            if code == 0xB3 {
                let mut gb = Gd::new(&data[i + 4..]);
                let _ = harn.decode_sequence(&mut gb);
                i += 4;
                continue;
            }
            if code == 0x00 {
                // new picture: flush the previous frame
                if pending {
                    let cur = harn.s.cur_pic.ptr.clone().unwrap();
                    let c = cur.borrow();
                    frames.push(frame_yuv(&c.f, vw, vh));
                    drop(c);
                    mvd::ff_mpv_frame_end(&mut harn.s);
                }
                let mut gb = Gd::new(&data[i + 4..]);
                let _ = harn.decode_picture(&mut gb);
                harn.s.pict_type = harn.pict_type;
                let avctx = harn.s.avctx.clone();
                let _ = mvd::ff_mpv_frame_start(&mut harn.s, avctx);
                pending = true;
                i += 4;
                continue;
            }
            if (0x01..=0xAF).contains(&code) {
                let mb_y = (code - 1) as i32;
                let mut j = i + 4;
                while j + 3 < data.len() {
                    if data[j] == 0 && data[j + 1] == 0 && data[j + 2] == 1 {
                        break;
                    }
                    j += 1;
                }
                let slice = &data[i + 4..j];
                let _ = harn.decode_slice(mb_y, slice);
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if pending {
        let cur = harn.s.cur_pic.ptr.clone().unwrap();
        let c = cur.borrow();
        frames.push(frame_yuv(&c.f, vw, vh));
        drop(c);
        mvd::ff_mpv_frame_end(&mut harn.s);
    }
    frames
}

fn check_fixture(name: &str, pkts_hex: &str, ref_hex: &str, w: usize, h: usize, lowres: i32, maxdiff: i32) {
    let stream = hex_bytes(pkts_hex);
    let want = hex_bytes(ref_hex);
    let vw = w >> lowres;
    let vh = h >> lowres;
    let fsize = vw * vh * 3 / 2;
    assert_eq!(want.len() % fsize, 0, "{name}: fixture size");
    let nframes = want.len() / fsize;

    let got = decode_frames(&stream, w, h, lowres);
    eprintln!("{name}: decoded {} frames, expected {nframes}", got.len());
    assert_eq!(got.len(), nframes, "{name}: frame count");

    let mut worst = 0i32;
    for (fi, frame) in got.iter().enumerate() {
        let exp = &want[fi * fsize..(fi + 1) * fsize];
        let mut m = 0i32;
        let mut ndiff = 0usize;
        let mut first_bad = None;
        for i in 0..fsize {
            let dd = (frame[i] as i32 - exp[i] as i32).abs();
            if dd > 0 {
                ndiff += 1;
                if first_bad.is_none() {
                    first_bad = Some((i, frame[i], exp[i]));
                }
            }
            m = m.max(dd);
        }
        eprintln!("{name} frame {fi}: maxdiff={m} ndiff={ndiff} first_bad={first_bad:?}");
        if fi == 0 && name == "mpeg1_ip" {
            eprintln!("  got luma row0: {:?}", &frame[..32]);
            eprintln!("  exp luma row0: {:?}", &exp[..32]);
            eprintln!("  got luma row1: {:?}", &frame[64..96]);
            eprintln!("  exp luma row1: {:?}", &exp[64..96]);
        }
        worst = worst.max(m);
    }
    assert!(worst <= maxdiff, "{name}: worst maxdiff {worst} > {maxdiff}");
}

#[test]
fn mpeg1_ip_oracle_fullres() {
    check_fixture(
        "mpeg1_ip",
        include_str!("mpeg1_ip_pkts.hex"),
        include_str!("mpeg1_ip_ref.hex"),
        64,
        48,
        0,
        0,
    );
}

#[test]
fn mpeg1_ip_oracle_lowres1() {
    check_fixture(
        "mpeg1_ip_lr1",
        include_str!("mpeg1_ip_pkts.hex"),
        include_str!("mpeg1_ip_lr1_ref.hex"),
        64,
        48,
        1,
        0,
    );
}

#[test]
fn mpeg1_ip_oracle_lowres2() {
    check_fixture(
        "mpeg1_ip_lr2",
        include_str!("mpeg1_ip_pkts.hex"),
        include_str!("mpeg1_ip_lr2_ref.hex"),
        64,
        48,
        2,
        0,
    );
}

#[test]
fn mpeg1_ip_oracle_lowres3() {
    check_fixture(
        "mpeg1_ip_lr3",
        include_str!("mpeg1_ip_pkts.hex"),
        include_str!("mpeg1_ip_lr3_ref.hex"),
        64,
        48,
        3,
        0,
    );
}

/// Live ffmpeg oracle: re-decode the embedded stream with the system ffmpeg
/// and compare against the embedded reference (guards fixture drift), and
/// probe the stream dimensions with ffprobe.
#[test]
fn live_ffmpeg_oracle() {
    let Some(ffmpeg) = oracle_ffmpeg() else {
        eprintln!("live_ffmpeg_oracle: no system ffmpeg on PATH, skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_mvd_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let m1v = dir.join("mpeg1_ip.m1v");
    let yuv = dir.join("mpeg1_ip.yuv");
    std::fs::write(&m1v, hex_bytes(include_str!("mpeg1_ip_pkts.hex"))).unwrap();
    let out = std::process::Command::new(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&m1v)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .arg(&yuv)
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let live = std::fs::read(&yuv).unwrap();
    let want = hex_bytes(include_str!("mpeg1_ip_ref.hex"));
    assert_eq!(
        live, want,
        "live ffmpeg output differs from embedded reference"
    );
    eprintln!(
        "live_ffmpeg_oracle: ffmpeg output matches embedded reference ({} bytes)",
        live.len()
    );

    // ffprobe dimension check
    if let Some(ffprobe) = oracle_ffprobe() {
        let p = std::process::Command::new(&ffprobe)
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height"])
            .args(["-of", "csv=p=0"])
            .arg(&m1v)
            .output()
            .expect("spawn oracle ffprobe");
        let text = String::from_utf8_lossy(&p.stdout).trim().to_string();
        eprintln!("live_ffmpeg_oracle: ffprobe reports {text}");
        assert!(
            text.contains("64x48") || text.contains("64,48"),
            "unexpected ffprobe output {text}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The engine's public surface is reachable via the full crate path.
#[test]
fn public_surface_smoke() {
    let _ = mvd::FF_MPV_QSCALE_TYPE_MPEG1;
    let _ = mvd::FF_MPV_QSCALE_TYPE_MPEG2;
    let _ = mvd::FMT_MPEG1;
    let _ = mvd::FMT_H261;
    let _ = mvd::FMT_H263;
    let _ = mvd::MV_DIR_FORWARD;
    let _ = mvd::MV_DIR_BACKWARD;
    let _ = mvd::MV_TYPE_16X16;
    let _ = mvd::MV_TYPE_8X8;
    let _ = mvd::MV_TYPE_16X8;
    let _ = mvd::MV_TYPE_FIELD;
    let _ = mvd::MV_TYPE_DMV;
    let _ = mvd::CHROMA_420;
    let _ = mvd::ff_h263_round_chroma(3);
    let _ = mvd::ff_toupper4(u32::from_le_bytes(*b"abcd"));
    let _ = mvd::av_pix_fmt_get_chroma_sub_sample(AV_PIX_FMT_YUV420P);
    let _ = mvd::ff_mpv_common_defaults;
    let _ = mvd::ff_mpv_idct_init;
    let _ = mvd::ff_mpv_common_init;
    let _ = mvd::ff_mpv_common_end;
    let _ = mvd::ff_mpv_free_context_frame;
    let _ = mvd::ff_mpv_init_context_frame;
    let _ = mvd::ff_mpv_init_duplicate_contexts;
    let _ = mvd::ff_init_block_index;
    let _ = mvd::ff_set_qscale;
    let _ = mvd::ff_mpv_decode_init;
    let _ = mvd::ff_mpeg_update_thread_context;
    let _ = mvd::ff_mpv_decode_close;
    let _ = mvd::ff_mpv_common_frame_size_change;
    let _ = mvd::ff_mpv_alloc_dummy_frames;
    let _ = mvd::ff_mpv_frame_start;
    let _ = mvd::ff_mpv_frame_end;
    let _ = mvd::ff_print_debug_info;
    let _ = mvd::ff_mpv_export_qp_table;
    let _ = mvd::ff_mpeg_draw_horiz_band;
    let _ = mvd::ff_mpeg_flush;
    let _ = mvd::ff_mpv_reconstruct_mb;
    let _ = mvd::ff_mpv_motion;
    let _ = mvd::RefPic::Last;
    let _ = mvd::put_h264_chroma_mc1;
    let _ = mvd::avg_h264_chroma_mc1;
    let _ = mvd::MpegEncContext::new;
    let _ = mvd::MPVWorkPicture::default;
    let _ = mvd::MPVPicture::default;
    let _ = mvd::ScanTable::default;
    let _ = mvd::ff_init_scantable;
    let _ = mvd::ff_mpv_pic_check_linesize;
    let _ = mvd::ff_mpv_framesize_alloc;
    let _ = mvd::ff_mpv_alloc_pic_accessories;
    let _ = mvd::ff_mpv_unref_picture;
    let _ = mvd::ff_mpv_workpic_from_pic;
    let _ = mvd::ff_mpv_replace_picture;
}
