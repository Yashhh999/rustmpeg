//! Oracle tests for `rustmpeg_codecs_video::me_cmp` — `libavcodec/me_cmp.c`
//! (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! The motion-estimation comparison internals are not reachable from the
//! `ffmpeg` / `ffprobe` CLI.  The bit-exact differential oracle is a
//! gcc-compiled C harness (`tests/oracle_video_me_cmp/csrc/`) that compiles
//! the **verbatim** release/9.1 `libavcodec/me_cmp.c` together with verbatim
//! dependency excerpts (the IJG forward/inverse DCT, the simple IDCT,
//! `dct_quantize_c`, `dct_unquantize_mpeg1_*_c`, `diff_pixels_c`,
//! `ff_square_tab`, `ff_zigzag_direct`, …) against minimal stub headers for
//! the libavcodec-internal structs and the verbatim libavutil headers.  Only
//! the `CONFIG_GPL` / `CONFIG_SNOW` / `ARCH` dispatch is stubbed (pure-C
//! reference paths); every arithmetic kernel is the verbatim upstream C,
//! built with `gcc -O2 -fwrapv`.
//!
//! The harness prints a one-line-per-case transcript (1850 cases):
//! `tag stride h pat fnv1a64(p1) fnv1a64(p2) result` for the pixel/block
//! comparators, plus `nsse` / `sumabs` / `setcmp` / `init` families.  The
//! FNV-1a digests pin the regenerated inputs.  [`c_harness_transcript`]
//! replays the identical battery against the Rust port and compares
//! line-for-line; [`live_c_harness_reproduces_fixtures`] recompiles the
//! embedded C sources at test time and requires their output to equal the
//! transcript byte-for-byte (skips when no gcc/clang is on PATH), so the
//! fixtures cannot silently rot.
//!
//! # Regenerating
//!
//! ```text
//! curl -L -o ffmpeg-9.1.tar.gz https://github.com/FFmpeg/FFmpeg/archive/refs/tags/n9.1.tar.gz
//! tar -xzf ffmpeg-9.1.tar.gz
//! cd tests/oracle_video_me_cmp/csrc
//! gcc -O2 -fwrapv -std=c11 -Wall -Wextra -Wno-unused-parameter \
//!     -Wno-sign-compare -Wno-parentheses -DHAVE_AV_CONFIG_H \
//!     -I stubs -I excerpts -I . -I verbatim/libavcodec -I verbatim \
//!     -o harness.exe harness.c dep_fdct.c dep_simple_idct.c dep_jrevdct.c
//! ./harness.exe > ../transcript.txt
//! ```
//!
//! `csrc/PROVENANCE.md` records the SHA256 of every verbatim file.
//!
//! # Documented deviations
//!
//! * `CONFIG_SNOW_DECODER/ENCODER = 1` (a full build), so the `w53`/`w97`
//!   entries of `ff_set_cmp`'s table are *available*; the harness's
//!   `ff_dsputil_init_dwt` is a no-op because the crate's `ff_me_cmp_init`
//!   leaves `w53`/`w97` NULL (the Snow DWT callbacks have a different
//!   signature and cannot be wired into `me_cmp_func`).  This reproduces the
//!   crate's wiring exactly.
//! * The encoder-generated AC/DC VLC length tables and quant matrices are
//!   deterministic synthetic tables (the C only indexes them); the
//!   `dct_quantize_c` / `dct_unquantize_*` / DCT / IDCT kernels they feed
//!   are the verbatim upstream C.
//! * `av_log` is a no-op sink; `av_assert2` is compiled out (release build).
//! * The synthetic quant matrices / VLC tables / `y_dc_scale` /
//!   `c_dc_scale` / `ac_esc_length` / `max_qcoeff` values are fixed
//!   constants mirrored by the Rust battery below.

// The case battery below is a literal mirror of the C harness (same hex,
// same argument order, same buffer geometry), so the cast / range-loop lints
// are inherent here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_cast,
    clippy::unused_self
)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codecs_video::mpeg12_tables::ZIGZAG_DIRECT;
use rustmpeg_codecs_video::mpegvideo_enc::{
    Avctx, MECmpContext, MeCmpFunc, MPVEncContext, ScanTable,
};

/// The 1850-case digest transcript produced by the gcc C harness.
const TRANSCRIPT: &str = include_str!("oracle_video_me_cmp/transcript.txt");

/// Path to the self-contained C harness sources (relative to the tests dir).
const CSRC: &str = "oracle_video_me_cmp/csrc";

// ---------------------------------------------------------------------------
// Deterministic inputs (mirror csrc/harness.c exactly)
// ---------------------------------------------------------------------------

const BUFSZ: usize = 1024;
const MAXQ: usize = 32;

/// pat 0: affine ramps; pat 1: two LCG streams; pat 2: identical (zero
/// difference); pat 3: 0x00/0xFF extremes.
fn fill_pix(pat: u32, p1: &mut [u8; BUFSZ], p2: &mut [u8; BUFSZ]) {
    let mut s1 = 0x12345678u32;
    let mut s2 = 0x9abcdef0u32;
    for i in 0..BUFSZ {
        match pat {
            0 => {
                p1[i] = (i.wrapping_mul(37).wrapping_add(11)) as u8;
                p2[i] = (i.wrapping_mul(53).wrapping_add(7)) as u8;
            }
            1 => {
                s1 = s1.wrapping_mul(1664525).wrapping_add(1013904223);
                s2 = s2.wrapping_mul(1664525).wrapping_add(1013904223);
                p1[i] = (s1 >> 24) as u8;
                p2[i] = (s2 >> 24) as u8;
            }
            2 => {
                p1[i] = (i.wrapping_mul(37).wrapping_add(11)) as u8;
                p2[i] = p1[i];
            }
            _ => {
                p1[i] = if i & 1 != 0 { 0xFF } else { 0x00 };
                p2[i] = if i & 2 != 0 { 0xFF } else { 0x00 };
            }
        }
    }
}

/// FNV-1a 64-bit digest of a byte buffer (pins the regenerated inputs).
fn fnv1a64(p: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in p {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic synthetic quant matrices (mirror setup_global).
fn qmat(q: usize, i: usize, kind: u32) -> i32 {
    let v = match kind {
        0 => 1 + ((i + 1) * (q + 1) * 7) % 255,
        1 => 1 + ((i + 1) * (q + 1) * 11 + 3) % 255,
        _ => 1 + ((i + 1) * (q + 1) * 13 + 5) % 255,
    };
    v as i32
}

/// Build the global MPVEncContext exactly as the C `setup_global`.
fn setup_ctx() -> MPVEncContext {
    let mut ctx = MPVEncContext::default();
    ctx.c.avctx.nsse_weight = 8;
    ctx.c.y_dc_scale = 8;
    ctx.c.c_dc_scale = 8;
    ctx.c.h263_aic = 0;
    ctx.c.qscale = 8;
    ctx.c.mb_intra = 0;
    ctx.c.block_last_index[0] = 0;
    for i in 0..64 {
        ctx.c.intra_scantable = ScanTable {
            scantable: &ZIGZAG_DIRECT,
            permutated: ZIGZAG_DIRECT,
            raster_end: {
                let mut r = [0u8; 64];
                for (j, e) in r.iter_mut().enumerate() {
                    *e = j as u8;
                }
                r
            },
        };
        ctx.c.inter_scantable = ScanTable {
            scantable: &ZIGZAG_DIRECT,
            permutated: ZIGZAG_DIRECT,
            raster_end: {
                let mut r = [0u8; 64];
                for (j, e) in r.iter_mut().enumerate() {
                    *e = j as u8;
                }
                r
            },
        };
        ctx.c.intra_matrix[i] = (1 + (i * 13 + 5) % 255) as u16;
        ctx.c.inter_matrix[i] = (1 + (i * 29 + 7) % 255) as u16;
        ctx.c.idsp.idct_permutation[i] = i as u8;
    }
    ctx.c.idsp.perm_type = rustmpeg_codec_core::idctdsp::IdctPermutationType::FfIdctPermNone;
    ctx.ac_esc_length = 20;
    ctx.intra_ac_vlc_length = (0..8192).map(|i| ((i * 7 + 3) & 0x1F) as u8).collect();
    ctx.intra_ac_vlc_last_length = (0..8192).map(|i| ((i * 11 + 5) & 0x1F) as u8).collect();
    ctx.inter_ac_vlc_length = (0..8192).map(|i| ((i * 13 + 7) & 0x1F) as u8).collect();
    ctx.inter_ac_vlc_last_length = (0..8192).map(|i| ((i * 17 + 9) & 0x1F) as u8).collect();
    ctx.luma_dc_vlc_length = (0..8192).map(|i| ((i * 5 + 1) & 0x1F) as u8).collect();
    ctx.intra_quant_bias = 0;
    ctx.inter_quant_bias = 0;
    ctx.max_qcoeff = 2047;
    ctx.q_intra_matrix = (0..MAXQ)
        .map(|q| {
            let mut m = [0i32; 64];
            for i in 0..64 {
                m[i] = qmat(q, i, 0);
            }
            m
        })
        .collect();
    ctx.q_chroma_intra_matrix = (0..MAXQ)
        .map(|q| {
            let mut m = [0i32; 64];
            for i in 0..64 {
                m[i] = qmat(q, i, 1);
            }
            m
        })
        .collect();
    ctx.q_inter_matrix = (0..MAXQ)
        .map(|q| {
            let mut m = [0i32; 64];
            for i in 0..64 {
                m[i] = qmat(q, i, 2);
            }
            m
        })
        .collect();
    ctx.sse_cmp[0] = Some(rustmpeg_codecs_video::me_cmp::sse16_c);
    ctx.sse_cmp[1] = Some(rustmpeg_codecs_video::me_cmp::sse8_c);
    ctx.sum_abs_dctelem = Some(rustmpeg_codecs_video::me_cmp::sum_abs_dctelem_c);
    ctx
}

// ---------------------------------------------------------------------------
// Case battery (mirror csrc/harness.c main)
// ---------------------------------------------------------------------------

const CFG16: [[usize; 2]; 6] = [[16, 2], [16, 8], [16, 16], [32, 8], [32, 16], [17, 16]];
const CFG8: [[usize; 2]; 7] = [[8, 2], [8, 4], [8, 8], [8, 16], [24, 8], [24, 16], [9, 16]];
const CFG4: [[usize; 2]; 4] = [[4, 2], [4, 4], [4, 8], [20, 8]];
const QS: [i32; 6] = [1, 2, 5, 8, 16, 31];

struct Battery {
    ctx: MPVEncContext,
    mecc: MECmpContext,
    p1: [u8; BUFSZ],
    p2: [u8; BUFSZ],
    out: String,
}

impl Battery {
    fn new() -> Self {
        Self {
            ctx: setup_ctx(),
            mecc: MECmpContext::default(),
            p1: [0; BUFSZ],
            p2: [0; BUFSZ],
            out: String::new(),
        }
    }

    fn set_ctx(&mut self, qscale: i32, mb_intra: i32) {
        self.ctx.c.qscale = qscale;
        self.ctx.c.mb_intra = mb_intra;
        self.ctx.c.block_last_index[0] = 0;
    }

    /// Pixel comparison case: ctx_mode 0 = NULL context, 1 = &ctx.
    fn pix_case(&mut self, tag: &str, f: MeCmpFunc, stride: usize, h: usize, pat: u32, ctx_mode: u32) {
        fill_pix(pat, &mut self.p1, &mut self.p2);
        let d1 = fnv1a64(&self.p1);
        let d2 = fnv1a64(&self.p2);
        let c = if ctx_mode != 0 { Some(&mut self.ctx) } else { None };
        let r = f(c, &self.p1, &self.p2, stride as isize, h as i32);
        self.out
            .push_str(&format!("{tag} {stride} {h} {pat} {d1:016x} {d2:016x} {r}\n"));
    }

    /// nsse case: weight < 0 means NULL context (the C default weight 8).
    fn nsse_case(&mut self, tag: &str, f: MeCmpFunc, stride: usize, h: usize, pat: u32, weight: i32) {
        fill_pix(pat, &mut self.p1, &mut self.p2);
        let d1 = fnv1a64(&self.p1);
        let d2 = fnv1a64(&self.p2);
        let r = if weight >= 0 {
            self.ctx.c.avctx.nsse_weight = weight;
            f(Some(&mut self.ctx), &self.p1, &self.p2, stride as isize, h as i32)
        } else {
            f(None, &self.p1, &self.p2, stride as isize, h as i32)
        };
        self.out
            .push_str(&format!("{tag} {stride} {h} {pat} {weight} {d1:016x} {d2:016x} {r}\n"));
    }

    /// Context-heavy case (dct_sad / dct_max / dct264 / quant_psnr / rd / bit).
    fn ctx_case(&mut self, tag: &str, f: MeCmpFunc, stride: usize, h: usize, pat: u32, qscale: i32, mb_intra: i32) {
        fill_pix(pat, &mut self.p1, &mut self.p2);
        self.set_ctx(qscale, mb_intra);
        let d1 = fnv1a64(&self.p1);
        let d2 = fnv1a64(&self.p2);
        let r = f(Some(&mut self.ctx), &self.p1, &self.p2, stride as isize, h as i32);
        self.out.push_str(&format!(
            "{tag} {stride} {h} {pat} {qscale} {mb_intra} {d1:016x} {d2:016x} {r}\n"
        ));
    }

    fn run_pixel_group(&mut self, tag: &str, f: MeCmpFunc, cfg: &[[usize; 2]], ctx_mode: u32) {
        for c in cfg {
            for pat in 0..4u32 {
                self.pix_case(tag, f, c[0], c[1], pat, ctx_mode);
            }
        }
    }

    fn run_ctx_group(&mut self, tag: &str, f: MeCmpFunc, cfg: &[[usize; 2]], mb: i32) {
        for c in cfg {
            for &q in QS.iter() {
                for pat in 0..2u32 {
                    self.ctx_case(tag, f, c[0], c[1], pat, q, mb);
                }
            }
        }
    }

    fn run_all(&mut self) {
        use rustmpeg_codecs_video::me_cmp as m;

        // Group A: pure-pixel 8-wide (NULL context)
        self.run_pixel_group("sse4", m::sse4_c, &CFG4, 0);
        self.run_pixel_group("sse8", m::sse8_c, &CFG8, 0);
        self.run_pixel_group("sad8", m::pix_abs8_c, &CFG8, 0);
        self.run_pixel_group("sad8x2", m::pix_abs8_x2_c, &CFG8, 0);
        self.run_pixel_group("sad8y2", m::pix_abs8_y2_c, &CFG8, 0);
        self.run_pixel_group("sad8xy2", m::pix_abs8_xy2_c, &CFG8, 0);
        self.run_pixel_group("med8", m::pix_median_abs8_c, &CFG8, 0);
        self.run_pixel_group("vsad8", m::vsad8_c, &CFG8, 0);
        self.run_pixel_group("vsad8i", m::vsad_intra8_c, &CFG8, 0);
        self.run_pixel_group("vsse8", m::vsse8_c, &CFG8, 0);
        self.run_pixel_group("vsse8i", m::vsse_intra8_c, &CFG8, 0);
        self.run_pixel_group("had8", m::hadamard8_diff8x8_c, &CFG8, 0);
        self.run_pixel_group("had8i", m::hadamard8_intra8x8_c, &CFG8, 0);

        // Group B: pure-pixel 16-wide (NULL context)
        self.run_pixel_group("sse16", m::sse16_c, &CFG16, 0);
        self.run_pixel_group("sad16", m::pix_abs16_c, &CFG16, 0);
        self.run_pixel_group("sad16x2", m::pix_abs16_x2_c, &CFG16, 0);
        self.run_pixel_group("sad16y2", m::pix_abs16_y2_c, &CFG16, 0);
        self.run_pixel_group("sad16xy2", m::pix_abs16_xy2_c, &CFG16, 0);
        self.run_pixel_group("med16", m::pix_median_abs16_c, &CFG16, 0);
        self.run_pixel_group("vsad16", m::vsad16_c, &CFG16, 0);
        self.run_pixel_group("vsad16i", m::vsad_intra16_c, &CFG16, 0);
        self.run_pixel_group("vsse16", m::vsse16_c, &CFG16, 0);
        self.run_pixel_group("vsse16i", m::vsse_intra16_c, &CFG16, 0);
        self.run_pixel_group("had16", m::hadamard8_diff16_c, &CFG16, 0);
        self.run_pixel_group("had16i", m::hadamard8_intra16_c, &CFG16, 0);

        // Group C: context 8x8
        self.run_pixel_group("dctsad8", m::dct_sad8x8_c, &CFG8, 1);
        self.run_pixel_group("dct264_8", m::dct264_sad8x8_c, &CFG8, 1);
        self.run_pixel_group("dctmax8", m::dct_max8x8_c, &CFG8, 1);
        self.run_ctx_group("qpsnr8", m::quant_psnr8x8_c, &CFG8, 0);
        self.run_ctx_group("rd8", m::rd8x8_c, &CFG8, 0);
        self.run_ctx_group("rd8i", m::rd8x8_c, &CFG8, 1);
        self.run_ctx_group("bit8", m::bit8x8_c, &CFG8, 0);
        self.run_ctx_group("bit8i", m::bit8x8_c, &CFG8, 1);

        // Group D: context 16-wide
        self.run_pixel_group("dctsad16", m::dct_sad16_c, &CFG16, 1);
        self.run_pixel_group("dct264_16", m::dct264_sad16_c, &CFG16, 1);
        self.run_pixel_group("dctmax16", m::dct_max16_c, &CFG16, 1);
        self.run_ctx_group("qpsnr16", m::quant_psnr16_c, &CFG16, 0);
        self.run_ctx_group("rd16", m::rd16_c, &CFG16, 0);
        self.run_ctx_group("rd16i", m::rd16_c, &CFG16, 1);
        self.run_ctx_group("bit16", m::bit16_c, &CFG16, 0);
        self.run_ctx_group("bit16i", m::bit16_c, &CFG16, 1);

        // Group E: nsse (NULL context => weight 8, and explicit weights)
        for c in CFG8.iter() {
            for pat in 0..2u32 {
                self.nsse_case("nsse8", m::nsse8_c, c[0], c[1], pat, -1);
                self.nsse_case("nsse8", m::nsse8_c, c[0], c[1], pat, 1);
                self.nsse_case("nsse8", m::nsse8_c, c[0], c[1], pat, 8);
                self.nsse_case("nsse8", m::nsse8_c, c[0], c[1], pat, 0);
                self.nsse_case("nsse8", m::nsse8_c, c[0], c[1], pat, -3);
            }
        }
        for c in CFG16.iter() {
            for pat in 0..2u32 {
                self.nsse_case("nsse16", m::nsse16_c, c[0], c[1], pat, -1);
                self.nsse_case("nsse16", m::nsse16_c, c[0], c[1], pat, 1);
                self.nsse_case("nsse16", m::nsse16_c, c[0], c[1], pat, 8);
                self.nsse_case("nsse16", m::nsse16_c, c[0], c[1], pat, 0);
                self.nsse_case("nsse16", m::nsse16_c, c[0], c[1], pat, -3);
            }
        }

        // Group F: zero_cmp
        fill_pix(0, &mut self.p1, &mut self.p2);
        let d1 = fnv1a64(&self.p1);
        let d2 = fnv1a64(&self.p2);
        let r = m::zero_cmp(None, &self.p1, &self.p2, 16, 16);
        self.out
            .push_str(&format!("zero 16 16 0 {d1:016x} {d2:016x} {r}\n"));

        // Group G: sum_abs_dctelem_c
        let blk_ramp: [i16; 64] = [
            0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -9, 10, -10, 11, -11,
            12, -12, 13, -13, 14, -14, 15, -15, 16, -16, 17, -17, 18, -18, 19, -19, 20, -20, 21,
            -21, 22, -22, 23, -23, 24, -24, 25, -25, 26, -26, 27, -27, 28, -28, 29, -29, 30, -30,
            31, -31, 32,
        ];
        self.out
            .push_str(&format!("sumabs ramp {}\n", m::sum_abs_dctelem_c(&blk_ramp)));
        let mut blk = [0i16; 64];
        for i in 0..64 {
            blk[i] = (i as i32 * 503 - 16000) as i16;
        }
        self.out
            .push_str(&format!("sumabs lcg {}\n", m::sum_abs_dctelem_c(&blk)));
        for i in 0..64 {
            blk[i] = if i & 1 != 0 { i16::MAX } else { i16::MIN };
        }
        self.out
            .push_str(&format!("sumabs ext {}\n", m::sum_abs_dctelem_c(&blk)));
        for e in blk.iter_mut() {
            *e = 0;
        }
        self.out
            .push_str(&format!("sumabs zero {}\n", m::sum_abs_dctelem_c(&blk)));

        // Group H: ff_set_cmp
        let types: [i32; 20] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 255, 256, 257,
        ];
        for &typ in types.iter() {
            for mpvenc in 0..2i32 {
                let mut cmp: [Option<MeCmpFunc>; 6] = [None; 6];
                let ret = m::ff_set_cmp(&self.mecc, &mut cmp, typ, mpvenc != 0);
                fill_pix(0, &mut self.p1, &mut self.p2);
                self.set_ctx(8, 0);
                self.out
                    .push_str(&format!("setcmp {typ} {mpvenc} {ret}"));
                for i in 0..6 {
                    if ret == 0 && cmp[i].is_some() {
                        let r = cmp[i].unwrap()(Some(&mut self.ctx), &self.p1, &self.p2, 16, 16);
                        self.out.push_str(&format!(" {r}"));
                    } else {
                        self.out.push_str(" none");
                    }
                }
                self.out.push('\n');
            }
        }

        // Group I: ff_me_cmp_init wiring
        // (C memsets mecc to 0xFF then ff_me_cmp_init memsets it to 0; the
        // pre-state is irrelevant since ff_me_cmp_init overwrites everything,
        // and w53/w97 staying None proves the memset.)
        rustmpeg_codecs_video::me_cmp::ff_me_cmp_init(&mut self.mecc, &Avctx::default());
        let names = [
            "sad", "sse", "hadamard8_diff", "dct_sad", "quant_psnr", "bit", "rd", "vsad", "vsse",
            "nsse", "w53", "w97", "dct_max", "dct264_sad", "median_sad",
        ];
        // Copy the function-pointer arrays out (Option<MeCmpFunc> is Copy) so
        // no borrow of self.mecc is held across the mutable set_ctx / calls.
        let arrs: [[Option<MeCmpFunc>; 6]; 15] = [
            self.mecc.sad,
            self.mecc.sse,
            self.mecc.hadamard8_diff,
            self.mecc.dct_sad,
            self.mecc.quant_psnr,
            self.mecc.bit,
            self.mecc.rd,
            self.mecc.vsad,
            self.mecc.vsse,
            self.mecc.nsse,
            self.mecc.w53,
            self.mecc.w97,
            self.mecc.dct_max,
            self.mecc.dct264_sad,
            self.mecc.median_sad,
        ];
        fill_pix(0, &mut self.p1, &mut self.p2);
        self.set_ctx(8, 0);
        for ai in 0..15 {
            for i in 0..6 {
                self.out
                    .push_str(&format!("init {} {} ", names[ai], i));
                if arrs[ai][i].is_some() {
                    let r = arrs[ai][i].unwrap()(Some(&mut self.ctx), &self.p1, &self.p2, 16, 16);
                    self.out.push_str(&format!("{r}\n"));
                } else {
                    self.out.push_str("none\n");
                }
            }
        }
        for i in 0..4 {
            self.out
                .push_str(&format!("init pix_abs0 {} ", i));
            if self.mecc.pix_abs[0][i].is_some() {
                let r = self.mecc.pix_abs[0][i].unwrap()(Some(&mut self.ctx), &self.p1, &self.p2, 16, 16);
                self.out.push_str(&format!("{r}\n"));
            } else {
                self.out.push_str("none\n");
            }
            self.out
                .push_str(&format!("init pix_abs1 {} ", i));
            if self.mecc.pix_abs[1][i].is_some() {
                let r = self.mecc.pix_abs[1][i].unwrap()(Some(&mut self.ctx), &self.p1, &self.p2, 8, 16);
                self.out.push_str(&format!("{r}\n"));
            } else {
                self.out.push_str("none\n");
            }
        }
        if self.mecc.sum_abs_dctelem.is_some() {
            let mut blk = [0i16; 64];
            for i in 0..64 {
                blk[i] = (i as i32 * 321 - 10000) as i16;
            }
            let r = self.mecc.sum_abs_dctelem.unwrap()(&blk);
            self.out.push_str(&format!("init sum_abs_dctelem {r}\n"));
        } else {
            self.out.push_str("init sum_abs_dctelem none\n");
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The C-harness differential oracle: every case must match bit-for-bit.
#[test]
fn c_harness_transcript() {
    let mut b = Battery::new();
    b.run_all();
    let want: Vec<&str> = TRANSCRIPT.lines().filter(|l| !l.is_empty()).collect();
    let got: Vec<&str> = b.out.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(
        got.len(),
        want.len(),
        "case count: got {}, want {}",
        got.len(),
        want.len()
    );
    let mut first_bad = None;
    let mut nbad = 0usize;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            nbad += 1;
            if first_bad.is_none() {
                first_bad = Some((i, *g, *w));
            }
        }
    }
    if let Some((i, g, w)) = first_bad {
        panic!("first mismatch at case {i}:\n  got:  {g}\n  want: {w}\n{nbad} total mismatches");
    }
}

// ---------------------------------------------------------------------------
// live C harness recompile (self-check)
// ---------------------------------------------------------------------------

fn find_gcc() -> Option<PathBuf> {
    for name in ["gcc", "clang", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output()
            && out.status.success()
        {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// Recompile the embedded C harness and require its output to equal
/// [`TRANSCRIPT`] byte-for-byte.  Skips when no gcc/clang is on PATH.
#[test]
fn live_c_harness_reproduces_fixtures() {
    let Some(gcc) = find_gcc() else {
        eprintln!("no gcc/clang on PATH; skipping live C harness recompile");
        return;
    };
    let csrc = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(CSRC);
    let dir = std::env::temp_dir().join(format!("rustmpeg_me_cmp_live_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("harness.exe");
    let status = Command::new(gcc)
        .args([
            "-O2",
            "-fwrapv",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wno-sign-compare",
            "-Wno-parentheses",
            "-DHAVE_AV_CONFIG_H",
            "-I",
        ])
        .arg(csrc.join("stubs"))
        .args(["-I"])
        .arg(csrc.join("excerpts"))
        .args(["-I"])
        .arg(&csrc)
        .args(["-I"])
        .arg(csrc.join("verbatim").join("libavcodec"))
        .args(["-I"])
        .arg(csrc.join("verbatim"))
        .arg(csrc.join("harness.c"))
        .arg(csrc.join("dep_fdct.c"))
        .arg(csrc.join("dep_simple_idct.c"))
        .arg(csrc.join("dep_jrevdct.c"))
        .arg("-o")
        .arg(&exe)
        .status()
        .expect("gcc");
    assert!(status.success(), "gcc failed to build the harness");

    let out = Command::new(&exe).output().expect("harness");
    assert!(out.status.success(), "harness exit status");
    let got = String::from_utf8_lossy(&out.stdout);
    let gl: Vec<&str> = got.lines().collect();
    let wl: Vec<&str> = TRANSCRIPT.lines().collect();
    assert_eq!(gl.len(), wl.len(), "live harness line count");
    for (i, (a, b)) in gl.iter().zip(wl.iter()).enumerate() {
        assert_eq!(a, b, "live harness mismatch at line {i}");
    }

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Inline hex fixtures (hand-computable anchors, independent of the battery)
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// `sse16_c` on a 16x16 affine ramp (pat 0: `p1[i]=i*37+11`,
/// `p2[i]=i*53+7`, both `& 0xFF`), stride 16.  Inputs and the expected
/// result (2797568) were computed independently (Python), not from the C
/// harness, so they anchor the input generation too.
#[test]
fn sse16_hex() {
    const P1: &str = concat!(
        "0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186",
        "abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc0126",
        "4b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6",
        "eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c4166",
        "8bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce106",
        "2b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6",
        "cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc2146",
        "6b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e6",
    );
    const P2: &str = concat!(
        "073c71a6db10457aafe4194e83b8ed22578cc1f62b6095caff34699ed3083d72",
        "a7dc11467bb0e51a4f84b9ee23588dc2f72c6196cb00356a9fd4093e73a8dd12",
        "477cb1e61b5085baef24598ec3f82d6297cc01366ba0d50a3f74a9de13487db2",
        "e71c5186bbf0255a8fc4f92e6398cd02376ca1d60b4075aadf14497eb3e81d52",
        "87bcf1265b90c5fa2f6499ce03386da2d70c4176abe0154a7fb4e91e5388bdf2",
        "275c91c6fb30659acf04396ea3d80d4277ace1164b80b5ea1f5489bef3285d92",
        "c7fc31669bd0053a6fa4d90e4378ade2174c81b6eb20558abff4295e93c8fd32",
        "679cd1063b70a5da0f4479aee3184d82b7ec21568bc0f52a5f94c9fe33689dd2",
    );
    const WANT: i32 = 2797568;
    let p1 = hex_bytes(P1);
    let p2 = hex_bytes(P2);
    assert_eq!(p1.len(), 256);
    assert_eq!(p2.len(), 256);
    let got = rustmpeg_codecs_video::me_cmp::sse16_c(None, &p1, &p2, 16, 16);
    assert_eq!(got, WANT, "sse16_c ramp");
}

/// `pix_median_abs8_c` on an 8x8 affine ramp (pat 0), stride 8.  Expected
/// result (7460) computed independently (Python).
#[test]
fn median_abs8_hex() {
    const P1: &str = concat!(
        "0b30557a9fc4e90e33587da2c7ec1136",
        "5b80a5caef14395e83a8cdf2173c6186",
        "abd0f51a3f6489aed3f81d42678cb1d6",
        "fb20456a8fb4d9fe23486d92b7dc0126",
    );
    const P2: &str = concat!(
        "073c71a6db10457aafe4194e83b8ed22",
        "578cc1f62b6095caff34699ed3083d72",
        "a7dc11467bb0e51a4f84b9ee23588dc2",
        "f72c6196cb00356a9fd4093e73a8dd12",
    );
    const WANT: i32 = 7460;
    let p1 = hex_bytes(P1);
    let p2 = hex_bytes(P2);
    assert_eq!(p1.len(), 64);
    assert_eq!(p2.len(), 64);
    let got = rustmpeg_codecs_video::me_cmp::pix_median_abs8_c(None, &p1, &p2, 8, 8);
    assert_eq!(got, WANT, "pix_median_abs8_c ramp");
}

/// `sum_abs_dctelem_c` on a fixed block (includes i16::MIN / i16::MAX).
#[test]
fn sum_abs_dctelem_hex() {
    // 64 int16 little-endian: alternating i16::MIN / i16::MAX.
    let mut blk = [0i16; 64];
    for i in 0..64 {
        blk[i] = if i & 1 != 0 { i16::MAX } else { i16::MIN };
    }
    let want: i64 = blk.iter().map(|&x| (x as i64).abs()).sum();
    let got = rustmpeg_codecs_video::me_cmp::sum_abs_dctelem_c(&blk) as i64;
    assert_eq!(got, want);
    // 32 * |i16::MIN| + 32 * |i16::MAX| = 32*32768 + 32*32767
    assert_eq!(want, 32 * 32768 + 32 * 32767);
}

/// `ff_set_cmp` ZERO special case and the `& 0xFF` chroma alias.
#[test]
fn set_cmp_hex() {
    use rustmpeg_codecs_video::me_cmp::{ff_set_cmp, FF_CMP_CHROMA, FF_CMP_SAD, FF_CMP_ZERO};
    let mecc = MECmpContext::default();
    let mut cmp: [Option<MeCmpFunc>; 6] = [None; 6];
    // ZERO (7) installs zero_cmp for all six slots.
    assert_eq!(ff_set_cmp(&mecc, &mut cmp, FF_CMP_ZERO, false), 0);
    for i in 0..6 {
        assert!(cmp[i].is_some());
        assert_eq!(cmp[i].unwrap()(None, &[0u8; 64], &[0u8; 64], 16, 16), 0);
    }
    // FF_CMP_CHROMA (256) aliases FF_CMP_SAD (0) via `type &= 0xFF`.
    let mut cmp2: [Option<MeCmpFunc>; 6] = [None; 6];
    let r_chroma = ff_set_cmp(&mecc, &mut cmp2, FF_CMP_CHROMA, false);
    let mut cmp3: [Option<MeCmpFunc>; 6] = [None; 6];
    let r_sad = ff_set_cmp(&mecc, &mut cmp3, FF_CMP_SAD, false);
    assert_eq!(r_chroma, r_sad);
    assert_eq!(r_sad, 0);
    // mpv-only type (DCT=3) without mpvenc is rejected with AVERROR(EINVAL).
    let mut cmp4: [Option<MeCmpFunc>; 6] = [None; 6];
    assert_eq!(ff_set_cmp(&mecc, &mut cmp4, 3, false), -22);
    assert_eq!(ff_set_cmp(&mecc, &mut cmp4, 3, true), 0);
    // out-of-range type is rejected.
    assert_eq!(ff_set_cmp(&mecc, &mut cmp4, 16, true), -22);
}
