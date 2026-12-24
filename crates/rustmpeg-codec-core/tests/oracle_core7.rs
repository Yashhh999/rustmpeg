//! Oracle tests for the libavcodec core/framework ports of wave 320
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/cabac.c` + `libavcodec/cabac.h` +
//!   `libavcodec/cabac_functions.h` ([`rustmpeg_codec_core::cabac`])
//! * `libavcodec/audiodsp.c` + `libavcodec/audiodsp.h`
//!   ([`rustmpeg_codec_core::audiodsp`])
//! * `libavcodec/pixblockdsp.c` + `libavcodec/pixblockdsp.h`
//!   ([`rustmpeg_codec_core::pixblockdsp`])
//!
//! # Oracles
//!
//! The expected transcripts below were produced by gcc-compiled C harnesses
//! that `#include` the verbatim FFmpeg release/9.1 sources of the three
//! modules (with minimal stub headers for the unrelated libavutil types):
//!
//! * `cabac`: `libavcodec/cabac.c` and `libavcodec/cabac_functions.h` are
//!   compiled together. The transcript prints an FNV-1a digest and probes of
//!   `ff_h264_cabac_tables`, `ff_init_cabac_decoder()` on even/odd pointer
//!   alignments (including `AVERROR_INVALIDDATA`), short buffers,
//!   `get_cabac_bypass`, `get_cabac_bypass_sign`, `get_cabac_noinline` /
//!   `get_cabac` over 200 bins (both alignments), all 128 initial states,
//!   `get_cabac_terminate` (both the `0` and bytes-consumed branches),
//!   `renorm_cabac_decoder_once`, `refill`, `refill2` (two shift amounts)
//!   and `skip_bytes` (success, size failure, and init failure after the
//!   size check).
//! * `audiodsp`: `libavcodec/audiodsp.c` is compiled as-is. The transcript
//!   prints the function pointers installed by `ff_audiodsp_init()` and the
//!   results of `scalarproduct_int16_c` (including `u32` wrap),
//!   `vector_clip_int32_c` (normal, inverted bounds, full range) and
//!   `vector_clipf_c` (clamping, inverted bounds, NaN min/max, `-0.0`,
//!   `len == 0`), with floats printed as raw `f32` bit patterns.
//! * `pixblockdsp`: `libavcodec/pixblockdsp.c` is compiled as-is. The
//!   transcript prints the callback selection of `ff_pixblockdsp_init()` for
//!   `bits_per_raw_sample` in `{-1,0,8,9,10,12,16,17,32}` and the 8x8 block
//!   outputs of `get_pixels_8_c`, `get_pixels_unaligned_16_c`,
//!   `get_pixels_16_c`, `get_pixels_unaligned_16_c`, `diff_pixels_c` and
//!   `diff_pixels_unaligned_c`.
//!
//! The system `ffmpeg` CLI has no surface exposing these internal entropy and
//! DSP building blocks (their effects are observable only through full codec
//! implementations, which are outside `rustmpeg-codec-core`), so the C
//! harnesses are the differential oracle.
//!
//! # Skipped PENDING libavcodec core entries
//!
//! * Threading/scheduling: `executor.c`, `threadprogress.c`, `pthread.c`,
//!   `pthread_frame.c`, `pthread_slice.c`, `frame_thread_encoder.c`.
//! * Hardware acceleration / device interop: `hw_base_encode*.c`, `amf*`,
//!   `d3d11va.c`, `d3d12va_*.c`, `dxva2*.c`, `cuviddec.c`, `vaapi*.c`,
//!   `vdpau*.c`, `vulkan*.c`, `nvenc*.c`, `nvdec*.c`, `qsv*.c`,
//!   `mf_utils.c`, `mfenc.c`, `mmaldec.c`, `rkmpp*.c`, `v4l2_*.c`,
//!   `oh*.c`, `audiotoolbox*.c`, `videotoolbox*.c`, `mediacodec*.c`,
//!   `omx*.c`, `ffjni.c`, `jni.c`, and all architecture-specific SIMD init
//!   files (`aarch64/`, `arm/`, `mips/`, `ppc/`, `riscv/`, `x86/`,
//!   `loongarch/`, `sparc/`, `alpha/`).
//! * `get_buffer.c` - frame-pool / `get_format` / hw-frames integration
//!   (already skipped in `utils.rs` / `oracle_core6.rs`).
//! * `dsd.c`, `timecode_internal.c`, `log2_tab.c`, `file_open.c` and
//!   `float_scalarproduct.c` - one-line include shims of libavutil sources
//!   that are already ported in `rustmpeg-util` (DSD conversion additionally
//!   needs `libswresample`).
//! * `mpegutils.c` - needs `AVCodecContext.draw_horiz_band`, `slice_flags`,
//!   `hwaccel` and debug logging not present in the local codec context.
//! * `avdct.c` - depends on `IDCTDSPContext` / `FDCTDSPContext` /
//!   `PixblockDSPContext`-style DSP contexts outside codec-core.
//! * `cbs.c`, `cbs_*.c`, `bitstreamfilter.c` and `bsfgraph.c` - require the
//!   unported coded-bitstream-syntax family / legacy BSF graph; the local
//!   BSF framework lives in `bsf.rs`.
//! * Codec-specific DSP/decoder implementation files (`aac*`, `ac3*`, `bgmc.c`,
//!   `cbrt_data*.c`, `dct32_*.c`, `h264*`, `hevc*`, `mpegvideo*`, `vp9*`,
//!   ...) belong to the codec shard crates, not the codec-core framework.
//! * `libavcodec/tests/*` are upstream test programs, not library modules.
//! * Other pure-CPU shared DSP init files (`bswapdsp.c`, `blockdsp.c`,
//!   `fdctdsp.c`, `idctdsp.c`, `hpeldsp.c`, `qpeldsp.c`) remain PENDING and
//!   are outside this 3-entry batch.

use std::fmt::Write as _;

use rustmpeg_codec_core::audiodsp::{
    AudioDSPContext, av_clipf_c, ff_audiodsp_init, scalarproduct_int16_c, vector_clip_int32_c,
    vector_clipf_c,
};
use rustmpeg_codec_core::cabac::{
    CABAC_BITS, CABAC_MASK, CABACContext, FF_H264_CABAC_TABLES, FF_H264_CABAC_TABLES_LEN,
    H264_LAST_COEFF_FLAG_OFFSET_8X8_OFFSET, H264_LPS_RANGE_OFFSET, H264_MLPS_STATE_OFFSET,
    H264_NORM_SHIFT_OFFSET, ff_init_cabac_decoder,
};
use rustmpeg_codec_core::pixblockdsp::{
    DiffPixelsFn, GetPixelsFn, PIXBLOCKDSP_8BPP_GET_PIXELS_SUPPORTS_UNALIGNED, PixblockDSPContext,
    diff_pixels_c, ff_pixblockdsp_init, get_pixels_16_c, get_pixels_8_c,
    get_pixels_unaligned_16_c,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

// ===========================================================================
// libavcodec/cabac.c + cabac.h + cabac_functions.h
// ===========================================================================

const CABAC_ORACLE: &str = r#"table fnv=6336947187406554797 len=1343
table probes: 0=9 1=8 255=1 256=0 511=0 512=128 767=2 1023=2 1024=127 1151=1 1279=127 1280=0 1311=2 1342=8
init zeros_even parity=0 size=64 ret=0 low=512 range=510 pos=2
init zeros_odd parity=1 size=64 ret=0 low=2 range=510 pos=3
init pattern_even parity=0 size=64 ret=0 low=16881152 range=510 pos=2
init pattern_odd parity=1 size=64 ret=0 low=16881194 range=510 pos=3
init ff_even parity=0 size=64 ret=-1094995529 low=67108352 range=510 pos=2
init ff_odd parity=1 size=64 ret=-1094995529 low=67108862 range=510 pos=3
init fef_even parity=0 size=64 ret=0 low=66846208 range=510 pos=2
init fef_odd parity=1 size=64 ret=0 low=66845690 range=510 pos=3
init short2_even parity=0 size=2 ret=0 low=30829056 range=510 pos=2
init short3_odd parity=1 size=3 ret=0 low=40566674 range=510 pos=3
bypass48 parity=0 ret=0 bits=ab7b6f88c72a low=46839296 range=510 pos=8
bypass48 parity=1 ret=0 bits=ab7b6f88c72a low=46839626 range=510 pos=9
bypass_sign: 0 1 1 12345 -12345 2 -2 1000000 low=59548986 range=510 pos=4
get_cabac200 parity=0 ret=0 bits_lo64=6c30387838f07060 states=14,39,127,19,9,80,124,126 low=14508032 range=463 pos=14
get_cabac200 parity=1 ret=0 bits_lo64=6c30387838f07060 states=14,39,127,19,9,80,124,126 low=14501536 range=463 pos=15
get_cabac_states128 bits_lo64=5d15555555555555 state_fnv=6728344212345918249 low=29625696 range=305 pos=10
terminate first=0 low=19249664 range=508 pos=2
renorm_once low=19249664 range=508 pos=2
terminate second=0 low=19249664 range=506 pos=2
terminate high=2 low=66846208 range=508 pos=2
renorm_shift1 low=168411 range=256 pos=4
refill direct low=33234907 range=510 pos=4
refill2 direct before=65536 after=9327 range=510 pos=6
refill2 shift2 before=262144 after=189452 range=510 pos=8
skip n=0 ret=2 low=66357760 range=510 pos=2
skip n=1 ret=2 low=8986034 range=510 pos=3
skip n=2 ret=2 low=18723328 range=510 pos=2
skip n=5 ret=2 low=47934466 range=510 pos=3
skip n=30 ret=2 low=21881344 range=510 pos=2
skip n=61 ret=2 low=54001666 range=510 pos=3
skip n=62 ret=2 low=512 range=510 pos=2
skip n=63 ret=-1
skip n=64 ret=-1
skip init-fail ret=-1 low=67108274 range=510 pos=3"#;

#[repr(align(16))]
struct Aligned([u8; 256]);

fn pattern_box(parity: usize, len: usize, seed: usize) -> Box<Aligned> {
    let mut a = Box::new(Aligned([0u8; 256]));
    let off = parity & 1;
    for i in 0..len {
        a.0[off + i] = ((i * 37 + seed * 53 + 11) & 0xFF) as u8;
    }
    a
}

fn cabac_init_print(out: &mut String, name: &str, buf: &[u8], buf_size: i32) {
    let mut c = CABACContext::new();
    let ret = ff_init_cabac_decoder(&mut c, buf, buf_size);
    let parity = (buf.as_ptr() as usize) & 1;
    let _ = writeln!(
        out,
        "init {name} parity={parity} size={buf_size} ret={ret} low={} range={} pos={}",
        c.low, c.range, c.bytestream
    );
}

fn cabac_driver_output() -> String {
    let mut out = String::new();

    let _ = writeln!(
        out,
        "table fnv={} len={}",
        fnv1a(&FF_H264_CABAC_TABLES),
        FF_H264_CABAC_TABLES_LEN
    );
    let probes = [0usize, 1, 255, 256, 511, 512, 767, 1023, 1024, 1151, 1279, 1280, 1311, 1342];
    out.push_str("table probes:");
    for &i in &probes {
        let _ = write!(out, " {i}={}", FF_H264_CABAC_TABLES[i]);
    }
    out.push('\n');

    {
        let a = Box::new(Aligned([0u8; 256]));
        let b = Box::new(Aligned([0u8; 256]));
        cabac_init_print(&mut out, "zeros_even", &a.0[..64], 64);
        cabac_init_print(&mut out, "zeros_odd", &b.0[1..65], 64);
    }
    {
        let a = pattern_box(0, 64, 1);
        let b = pattern_box(1, 64, 1);
        cabac_init_print(&mut out, "pattern_even", &a.0[..64], 64);
        cabac_init_print(&mut out, "pattern_odd", &b.0[1..65], 64);
    }
    {
        let a = Box::new(Aligned([0xFFu8; 256]));
        let b = Box::new(Aligned([0xFFu8; 256]));
        cabac_init_print(&mut out, "ff_even", &a.0[..64], 64);
        cabac_init_print(&mut out, "ff_odd", &b.0[1..65], 64);
    }
    {
        let mut a = Box::new(Aligned([0xFFu8; 256]));
        let b = Box::new(Aligned([0xFEu8; 256]));
        a.0[0] = 0xFE;
        cabac_init_print(&mut out, "fef_even", &a.0[..64], 64);
        cabac_init_print(&mut out, "fef_odd", &b.0[1..65], 64);
    }
    {
        let a = pattern_box(0, 64, 2);
        cabac_init_print(&mut out, "short2_even", &a.0[..64], 2);
        cabac_init_print(&mut out, "short3_odd", &a.0[1..65], 3);
    }

    for par in 0..2usize {
        let a = pattern_box(par, 64, 3);
        let buf = &a.0[par..par + 64];
        let mut c = CABACContext::new();
        let ret = ff_init_cabac_decoder(&mut c, buf, 64);
        let mut bits: u64 = 0;
        for _ in 0..48 {
            bits = (bits << 1) | (c.get_cabac_bypass() as u64);
        }
        let _ = writeln!(
            out,
            "bypass48 parity={par} ret={ret} bits={bits:012x} low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
    }
    {
        let a = pattern_box(0, 64, 4);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        let vals = [0, 1, -1, 12345, -12345, 2, -2, 1_000_000];
        out.push_str("bypass_sign:");
        for v in vals {
            let _ = write!(out, " {}", c.get_cabac_bypass_sign(v));
        }
        let _ = writeln!(
            out,
            " low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
    }

    for par in 0..2usize {
        let a = pattern_box(par, 64, 5);
        let mut c = CABACContext::new();
        let ret = ff_init_cabac_decoder(&mut c, &a.0[par..par + 64], 64);
        let mut states: [u8; 8] = [0, 63, 127, 5, 17, 64, 100, 126];
        let mut bits: u64 = 0;
        for i in 0..200usize {
            let idx = i & 7;
            let bit = if i < 16 {
                c.get_cabac_noinline(&mut states[idx])
            } else {
                c.get_cabac(&mut states[idx])
            };
            bits = (bits << 1) | (bit as u64);
        }
        let _ = writeln!(
            out,
            "get_cabac200 parity={par} ret={ret} bits_lo64={bits:016x} states={},{},{},{},{},{},{},{} low={} range={} pos={}",
            states[0], states[1], states[2], states[3], states[4], states[5], states[6],
            states[7], c.low, c.range, c.bytestream
        );
    }
    {
        let a = pattern_box(0, 64, 9);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        let mut states = [0u8; 128];
        for (i, s) in states.iter_mut().enumerate() {
            *s = i as u8;
        }
        let mut bits: u64 = 0;
        for s in &mut states[..] {
            bits = (bits << 1) | (c.get_cabac(s) as u64);
        }
        let _ = writeln!(
            out,
            "get_cabac_states128 bits_lo64={bits:016x} state_fnv={} low={} range={} pos={}",
            fnv1a(&states),
            c.low,
            c.range,
            c.bytestream
        );
    }

    {
        let a = pattern_box(0, 64, 6);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        let t1 = c.get_cabac_terminate();
        let _ = writeln!(
            out,
            "terminate first={t1} low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
        c.renorm_cabac_decoder_once();
        let _ = writeln!(
            out,
            "renorm_once low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
        let t2 = c.get_cabac_terminate();
        let _ = writeln!(
            out,
            "terminate second={t2} low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
    }
    {
        let mut a = pattern_box(0, 64, 7);
        a.0[0..4].copy_from_slice(&[0xFE, 0xFF, 0xFF, 0xFF]);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        let t = c.get_cabac_terminate();
        let _ = writeln!(
            out,
            "terminate high={t} low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
    }
    {
        let a = pattern_box(0, 64, 7);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        c.low = 0x0001_0000;
        c.range = 0x0000_0080;
        c.renorm_cabac_decoder_once();
        let _ = writeln!(
            out,
            "renorm_shift1 low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
    }

    {
        let a = pattern_box(0, 64, 7);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        c.refill();
        let _ = writeln!(
            out,
            "refill direct low={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
        c.low = 0x0001_0000;
        let before_low = c.low;
        c.refill2();
        let _ = writeln!(
            out,
            "refill2 direct before={before_low} after={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
        c.low = 0x0004_0000;
        let before_low = c.low;
        c.refill2();
        let _ = writeln!(
            out,
            "refill2 shift2 before={before_low} after={} range={} pos={}",
            c.low, c.range, c.bytestream
        );
    }

    {
        let ns = [0i32, 1, 2, 5, 30, 61, 62, 63, 64];
        for &n in &ns {
            let a = pattern_box(0, 64, 8);
            let mut c = CABACContext::new();
            ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
            let p = c.skip_bytes(n);
            let _ = write!(out, "skip n={n} ret={}", p.map_or(-1, |v| v as i32));
            if p.is_some() {
                let _ = write!(
                    out,
                    " low={} range={} pos={}",
                    c.low,
                    c.range,
                    c.bytestream - c.bytestream_start
                );
            }
            out.push('\n');
        }
    }
    {
        let mut a = pattern_box(0, 64, 8);
        a.0[0..5].copy_from_slice(&[0x12, 0x34, 0xFF, 0xFF, 0xFF]);
        let mut c = CABACContext::new();
        ff_init_cabac_decoder(&mut c, &a.0[..64], 64);
        let p = c.skip_bytes(1);
        let _ = writeln!(
            out,
            "skip init-fail ret={} low={} range={} pos={}",
            p.map_or(-1, |v| v as i32),
            c.low,
            c.range,
            c.bytestream - c.bytestream_start
        );
    }

    out
}

#[test]
fn cabac_matches_c_oracle() {
    let got = cabac_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), CABAC_ORACLE);
}

#[test]
fn cabac_table_layout_and_edge_cases() {
    assert_eq!(CABAC_BITS, 16);
    assert_eq!(CABAC_MASK, 0xFFFF);
    assert_eq!(FF_H264_CABAC_TABLES_LEN, 1343);
    assert_eq!(FF_H264_CABAC_TABLES.len(), 1343);
    assert_eq!(H264_NORM_SHIFT_OFFSET, 0);
    assert_eq!(H264_LPS_RANGE_OFFSET, 512);
    assert_eq!(H264_MLPS_STATE_OFFSET, 1024);
    assert_eq!(H264_LAST_COEFF_FLAG_OFFSET_8X8_OFFSET, 1280);
    assert_eq!(FF_H264_CABAC_TABLES[0], 9);
    assert_eq!(FF_H264_CABAC_TABLES[511], 0);
    assert_eq!(FF_H264_CABAC_TABLES[512], 0x80);
    assert_eq!(FF_H264_CABAC_TABLES[1023], 2);
    assert_eq!(FF_H264_CABAC_TABLES[1024], 127);
    assert_eq!(FF_H264_CABAC_TABLES[1279], 127);
    assert_eq!(FF_H264_CABAC_TABLES[1280], 0);
    assert_eq!(FF_H264_CABAC_TABLES[1342], 8);
    assert_eq!(fnv1a(&FF_H264_CABAC_TABLES), 6_336_947_187_406_554_797);

    // Zero-padded short buffer: init still succeeds (C reads padding bytes).
    let a = Box::new(Aligned([0u8; 256]));
    let mut c = CABACContext::new();
    assert_eq!(ff_init_cabac_decoder(&mut c, &a.0[..64], 0), 0);
    assert_eq!(c.low, 512);
    assert_eq!(c.range, 0x1FE);
    assert_eq!(c.bytestream, 2);
    assert_eq!(c.bytestream_end, 0);
    // Safe-reader refill behaviour: bytes are read as zero, the position does
    // not advance past bytestream_end.
    let _ = c.get_cabac_bypass();
    assert_eq!(c.bytestream, 2);

    // The C invalid-state check returns AVERROR_INVALIDDATA and still updates
    // low and the bytestream position first.
    let ff = Box::new(Aligned([0xFFu8; 256]));
    let mut c = CABACContext::new();
    assert_eq!(
        ff_init_cabac_decoder(&mut c, &ff.0[..64], 64),
        AVERROR_INVALIDDATA
    );
    assert_eq!(c.low, 67_108_352);
    assert_eq!(c.bytestream, 2);
    assert_eq!(c.range, 0x1FE);
}

// ===========================================================================
// libavcodec/audiodsp.c + audiodsp.h
// ===========================================================================

const AUDIODSP_ORACLE: &str = r#"init: sp=1 clip32=1 clipf=1
sp case=basic len=4 res=-18
sp case=empty len=0 res=0
sp case=max8 res=-524280
sp case=min4 res=0
sp case=mixed128 res=-90460224
clip32 case=basic8: -100 -100 -100 -1 0 1 100 100
clip32 case=inverted16: 10 10 10 10 10 10 10 10 -10 -10 -10 -10 -10 -10 10 10
clip32 case=fullrange32: -15999993 -14999993 -13999993 -12999993 -11999993 -10999993 -9999993 -8999993 -7999993 -6999993 -5999993 -4999993 -3999993 -2999993 -1999993 -999993 7 1000007 2000007 3000007 4000007 5000007 6000007 7000007 8000007 9000007 10000007 11000007 12000007 13000007 14000007 15000007
clip32 case=clamped32: -12345678 -12345678 -12345678 -12345678 -11999993 -10999993 -9999993 -8999993 -7999993 -6999993 -5999993 -4999993 -3999993 -2999993 -1999993 -999993 7 1000007 2000007 3000007 4000007 5000007 6000007 7000007 8000007 9000007 10000007 11000007 12000007 13000007 14000007 15000007
clipf case=basic8: bfc00000 bfc00000 3fc00000 bfc00000 bf800000 00000000 3f800000 3fc00000
clipf case=clamp16: 3e800000 3e800000 3e800000 3e800000 3e800000 3e800000 3e800000 3e800000 3e800000 3ec00000 3f400000 3f400000 3f400000 3f400000 3f400000 3f400000
clipf case=inverted8: bf800000 bf800000 bf800000 bf800000 bf800000 bf800000 bf800000 bf800000
clipf case=nanmin8: 7fc00000 7fc00000 7fc00000 7fc00000 7fc00000 7fc00000 7fc00000 7fc00000
clipf case=nanmax8: bf800000 bf800000 80000000 00000000 3f000000 3f800000 40000000 bf800000
clipf case=zerosign8: 00000000 00000000 00000000 00000000 3f000000 3f800000 3f800000 00000000
clipf case=len0: c1100000 c1100000 c1100000 c1100000 c1100000 c1100000 c1100000 c1100000"#;

fn print_i32(out: &mut String, name: &str, v: &[i32]) {
    let _ = write!(out, "{name}:");
    for x in v {
        let _ = write!(out, " {x}");
    }
    out.push('\n');
}

fn print_f32(out: &mut String, name: &str, v: &[f32]) {
    let _ = write!(out, "{name}:");
    for x in v {
        let _ = write!(out, " {:08x}", x.to_bits());
    }
    out.push('\n');
}

fn audiodsp_driver_output() -> String {
    let mut out = String::new();
    let mut c = AudioDSPContext::default();
    ff_audiodsp_init(&mut c);

    let sp: fn(&[i16], &[i16], i32) -> i32 = scalarproduct_int16_c;
    let clip32: fn(&mut [i32], &[i32], i32, i32, u32) = vector_clip_int32_c;
    let clipf: fn(&mut [f32], &[f32], i32, f32, f32) = vector_clipf_c;
    let _ = writeln!(
        out,
        "init: sp={} clip32={} clipf={}",
        i32::from(std::ptr::fn_addr_eq(c.scalarproduct_int16, sp)),
        i32::from(std::ptr::fn_addr_eq(c.vector_clip_int32, clip32)),
        i32::from(std::ptr::fn_addr_eq(c.vector_clipf, clipf))
    );

    {
        let a = [1i16, 2, 3, -4];
        let b = [5i16, -6, 7, 8];
        let _ = writeln!(
            out,
            "sp case=basic len=4 res={}",
            (c.scalarproduct_int16)(&a, &b, 4)
        );
        let _ = writeln!(
            out,
            "sp case=empty len=0 res={}",
            (c.scalarproduct_int16)(&a, &b, 0)
        );
    }
    {
        let a = [32767i16; 8];
        let b = [32767i16; 8];
        let _ = writeln!(
            out,
            "sp case=max8 res={}",
            (c.scalarproduct_int16)(&a, &b, 8)
        );
    }
    {
        let a = [-32768i16; 4];
        let b = [-32768i16; 4];
        let _ = writeln!(
            out,
            "sp case=min4 res={}",
            (c.scalarproduct_int16)(&a, &b, 4)
        );
    }
    {
        let mut a = [0i16; 128];
        let mut b = [0i16; 128];
        for i in 0..128usize {
            a[i] = (((i * 911) % 65536) as i32 - 32768) as i16;
            b[i] = (((i * 3571) % 65536) as i32 - 32768) as i16;
        }
        let _ = writeln!(
            out,
            "sp case=mixed128 res={}",
            (c.scalarproduct_int16)(&a, &b, 128)
        );
    }

    {
        let src = [i32::MIN, -101, -100, -1, 0, 1, 100, 101];
        let mut dst = [0i32; 8];
        (c.vector_clip_int32)(&mut dst, &src, -100, 100, 8);
        print_i32(&mut out, "clip32 case=basic8", &dst);
    }
    {
        let src = [
            -200, -150, -100, -50, -10, -1, 0, 1, 10, 50, 100, 150, 200, 34, -34, 7,
        ];
        let mut dst = [0i32; 16];
        (c.vector_clip_int32)(&mut dst, &src, 10, -10, 16);
        print_i32(&mut out, "clip32 case=inverted16", &dst);
    }
    {
        let mut src = [0i32; 32];
        let mut dst = [0i32; 32];
        for i in 0..32i32 {
            src[i as usize] = (i - 16) * 1_000_000 + 7;
        }
        (c.vector_clip_int32)(&mut dst, &src, i32::MIN, i32::MAX, 32);
        print_i32(&mut out, "clip32 case=fullrange32", &dst);
        (c.vector_clip_int32)(&mut dst, &src, -12_345_678, 23_456_789, 32);
        print_i32(&mut out, "clip32 case=clamped32", &dst);
    }

    {
        let src = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -2.5,
            -1.0,
            0.0,
            1.0,
            2.5,
        ];
        let mut dst = [0.0f32; 8];
        (c.vector_clipf)(&mut dst, &src, 8, -1.5, 1.5);
        print_f32(&mut out, "clipf case=basic8", &dst);
    }
    {
        let mut src = [0.0f32; 16];
        let mut dst = [0.0f32; 16];
        for i in 0..16i32 {
            src[i as usize] = (i - 8) as f32 * 0.375;
        }
        (c.vector_clipf)(&mut dst, &src, 16, 0.25, 0.75);
        print_f32(&mut out, "clipf case=clamp16", &dst);
    }
    {
        let src = [
            -2.0f32,
            -1.0,
            -0.0,
            0.0,
            0.5,
            1.0,
            2.0,
            f32::NAN,
        ];
        let mut dst = [0.0f32; 8];
        (c.vector_clipf)(&mut dst, &src, 8, 1.0, -1.0);
        print_f32(&mut out, "clipf case=inverted8", &dst);
        (c.vector_clipf)(&mut dst, &src, 8, f32::NAN, 1.0);
        print_f32(&mut out, "clipf case=nanmin8", &dst);
        (c.vector_clipf)(&mut dst, &src, 8, -1.0, f32::NAN);
        print_f32(&mut out, "clipf case=nanmax8", &dst);
        (c.vector_clipf)(&mut dst, &src, 8, 0.0, 1.0);
        print_f32(&mut out, "clipf case=zerosign8", &dst);
    }
    {
        let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut dst = [-9.0f32; 8];
        (c.vector_clipf)(&mut dst, &src, 0, -1.0, 1.0);
        print_f32(&mut out, "clipf case=len0", &dst);
    }

    out
}

#[test]
fn audiodsp_matches_c_oracle() {
    let got = audiodsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), AUDIODSP_ORACLE);
}

#[test]
fn audiodsp_edge_cases() {
    // FFMIN(FFMAX(NaN, amin), amax) selects amin.
    assert_eq!(av_clipf_c(f32::NAN, -1.0, 1.0), -1.0);
    // NaN max: FFMIN(x, NaN) returns x.
    assert_eq!(av_clipf_c(0.5, -1.0, f32::NAN), 0.5);
    // -0.0 > 0.0 is false, so FFMAX returns +0.0.
    assert_eq!(av_clipf_c(-0.0, 0.0, 1.0).to_bits(), 0);

    // len is rounded up to a multiple of 8.
    let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut dst = [0.0f32; 8];
    vector_clipf_c(&mut dst, &src, 3, -1.0, 2.0);
    assert_eq!(dst, [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]);

    // len == 0 leaves dst untouched.
    let mut dst = [-9.0f32; 8];
    vector_clipf_c(&mut dst, &src, 0, -1.0, 1.0);
    assert_eq!(dst, [-9.0; 8]);

    // u32 accumulator wrap and signed reinterpretation.
    let a = [32767i16; 8];
    let b = [32767i16; 8];
    assert_eq!(scalarproduct_int16_c(&a, &b, 8), -524_280);
    let a = [-32768i16; 4];
    let b = [-32768i16; 4];
    assert_eq!(scalarproduct_int16_c(&a, &b, 4), 0);

    // Inverted bounds follow C's branch order.
    let src = [-20, 0, 20, 0, 0, 0, 0, 0];
    let mut dst = [0i32; 8];
    vector_clip_int32_c(&mut dst, &src, 10, -10, 8);
    assert_eq!(dst, [10, 10, -10, 10, 10, 10, 10, 10]);
}

// ===========================================================================
// libavcodec/pixblockdsp.c + pixblockdsp.h
// ===========================================================================

const PIXBLOCKDSP_ORACLE: &str = r#"init bprs=-1 get=8 getu=8 diff=diff_c diffu=diff_c
init bprs=0 get=8 getu=8 diff=diff_c diffu=diff_c
init bprs=8 get=8 getu=8 diff=diff_c diffu=diff_c
init bprs=9 get=16 getu=16u diff=diff_c diffu=diff_c
init bprs=10 get=16 getu=16u diff=diff_c diffu=diff_c
init bprs=12 get=16 getu=16u diff=diff_c diffu=diff_c
init bprs=16 get=16 getu=16u diff=diff_c diffu=diff_c
init bprs=17 get=8 getu=8 diff=diff_c diffu=diff_c
init bprs=32 get=8 getu=8 diff=diff_c diffu=diff_c
get8: 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 32 33 34 35 36 37 38 39 48 49 50 51 52 53 54 55 64 65 66 67 68 69 70 71 80 81 82 83 84 85 86 87 96 97 98 99 100 101 102 103 112 113 114 115 116 117 118 119
get8u: 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 32 33 34 35 36 37 38 39 48 49 50 51 52 53 54 55 64 65 66 67 68 69 70 71 80 81 82 83 84 85 86 87 96 97 98 99 100 101 102 103 112 113 114 115 116 117 118 119
get16: 0 -30719 4098 -26621 8196 -22523 12294 -18425 -28399 6418 -24301 10516 -20203 14614 -16105 18712 8738 -21981 12836 -17883 16934 -13785 21032 -9687 -19661 15156 -15563 19254 -11465 23352 -7367 27450 17476 -13243 21574 -9145 25672 -5047 29770 -949 -10923 23894 -6825 27992 -2727 32090 1371 -29348 26214 -4505 30312 -407 -31126 3691 -27028 7789 -2185 32632 1913 -28806 6011 -24708 10109 -20610
get16u: 0 -30719 4098 -26621 8196 -22523 12294 -18425 -28399 6418 -24301 10516 -20203 14614 -16105 18712 8738 -21981 12836 -17883 16934 -13785 21032 -9687 -19661 15156 -15563 19254 -11465 23352 -7367 27450 17476 -13243 21574 -9145 25672 -5047 29770 -949 -10923 23894 -6825 27992 -2727 32090 1371 -29348 26214 -4505 30312 -407 -31126 3691 -27028 7789 -2185 32632 1913 -28806 6011 -24708 10109 -20610
diff: -197 -203 -209 -215 -221 29 23 17 -185 -191 -197 -203 47 41 35 29 -173 -179 -185 65 59 53 47 41 -161 -167 83 77 71 65 59 53 -149 101 95 89 83 77 71 65 -137 113 107 101 95 89 83 77 131 125 119 113 107 101 95 89 143 137 131 125 119 113 107 101
diffu: -197 -203 -209 -215 -221 29 23 17 -185 -191 -197 -203 47 41 35 29 -173 -179 -185 65 59 53 47 41 -161 -167 83 77 71 65 59 53 -149 101 95 89 83 77 71 65 -137 113 107 101 95 89 83 77 131 125 119 113 107 101 95 89 143 137 131 125 119 113 107 101"#;

fn get_label(f: GetPixelsFn) -> &'static str {
    let f8: GetPixelsFn = get_pixels_8_c;
    let f16: GetPixelsFn = get_pixels_16_c;
    let f16u: GetPixelsFn = get_pixels_unaligned_16_c;
    if std::ptr::fn_addr_eq(f, f8) {
        "8"
    } else if std::ptr::fn_addr_eq(f, f16) {
        "16"
    } else if std::ptr::fn_addr_eq(f, f16u) {
        "16u"
    } else {
        "?"
    }
}

fn diff_label(f: DiffPixelsFn) -> &'static str {
    let fd: DiffPixelsFn = diff_pixels_c;
    if std::ptr::fn_addr_eq(f, fd) {
        "diff_c"
    } else {
        "?"
    }
}

fn print_block(out: &mut String, name: &str, block: &[i16]) {
    let _ = write!(out, "{name}:");
    for &v in block {
        let _ = write!(out, " {v}");
    }
    out.push('\n');
}

fn pixblockdsp_driver_output() -> String {
    let mut out = String::new();
    let bprs = [-1i32, 0, 8, 9, 10, 12, 16, 17, 32];
    for &b in &bprs {
        let mut c = PixblockDSPContext {
            get_pixels: get_pixels_8_c,
            get_pixels_unaligned: get_pixels_8_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut c, b);
        let _ = writeln!(
            out,
            "init bprs={b} get={} getu={} diff={} diffu={}",
            get_label(c.get_pixels),
            get_label(c.get_pixels_unaligned),
            diff_label(c.diff_pixels),
            diff_label(c.diff_pixels_unaligned)
        );
    }

    {
        let mut c = PixblockDSPContext {
            get_pixels: get_pixels_8_c,
            get_pixels_unaligned: get_pixels_8_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut c, 8);
        let mut img = [0u8; 8 * 16];
        for y in 0..8usize {
            for x in 0..16usize {
                img[y * 16 + x] = (y * 16 + x) as u8;
            }
        }
        let mut block = [0x5555i16; 64];
        (c.get_pixels)(&mut block, &img, 16);
        print_block(&mut out, "get8", &block);
        let mut block = [0x5555i16; 64];
        (c.get_pixels_unaligned)(&mut block, &img, 16);
        print_block(&mut out, "get8u", &block);
    }
    {
        let mut c = PixblockDSPContext {
            get_pixels: get_pixels_8_c,
            get_pixels_unaligned: get_pixels_8_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut c, 10);
        let mut img = [0u8; 8 * 32];
        for y in 0..8usize {
            for x in 0..16usize {
                let v = (y * 0x1111 + x * 0x0801 + ((x + y) & 1) * 0x8000) as u16;
                img[y * 32 + 2 * x] = (v & 0xff) as u8;
                img[y * 32 + 2 * x + 1] = (v >> 8) as u8;
            }
        }
        let mut block = [0x5555i16; 64];
        (c.get_pixels)(&mut block, &img, 32);
        print_block(&mut out, "get16", &block);
        let mut block = [0x5555i16; 64];
        (c.get_pixels_unaligned)(&mut block, &img, 32);
        print_block(&mut out, "get16u", &block);
    }
    {
        let mut c = PixblockDSPContext {
            get_pixels: get_pixels_8_c,
            get_pixels_unaligned: get_pixels_8_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut c, 12);
        let mut s1 = [0u8; 8 * 12];
        let mut s2 = [0u8; 8 * 12];
        for y in 0..8usize {
            for x in 0..12usize {
                s1[y * 12 + x] = (y * 23 + x * 7 + 3) as u8;
                s2[y * 12 + x] = (y * 11 + x * 13 + 200) as u8;
            }
        }
        let mut block = [0x5555i16; 64];
        (c.diff_pixels)(&mut block, &s1, &s2, 12);
        print_block(&mut out, "diff", &block);
        let mut block = [0x5555i16; 64];
        (c.diff_pixels_unaligned)(&mut block, &s1, &s2, 12);
        print_block(&mut out, "diffu", &block);
    }

    out
}

#[test]
fn pixblockdsp_matches_c_oracle() {
    let got = pixblockdsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), PIXBLOCKDSP_ORACLE);
}

#[test]
fn pixblockdsp_init_selection() {
    assert!(PIXBLOCKDSP_8BPP_GET_PIXELS_SUPPORTS_UNALIGNED);
    let f8: GetPixelsFn = get_pixels_8_c;
    let f16: GetPixelsFn = get_pixels_16_c;
    let f16u: GetPixelsFn = get_pixels_unaligned_16_c;
    let fd: DiffPixelsFn = diff_pixels_c;

    for bprs in [-100, -1, 0, 1, 7, 8, 17, 32, 100] {
        let mut c = PixblockDSPContext {
            get_pixels: get_pixels_8_c,
            get_pixels_unaligned: get_pixels_16_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut c, bprs);
        assert!(std::ptr::fn_addr_eq(c.get_pixels, f8), "bprs={bprs}");
        assert!(std::ptr::fn_addr_eq(c.get_pixels_unaligned, f8), "bprs={bprs}");
        assert!(std::ptr::fn_addr_eq(c.diff_pixels, fd));
        assert!(std::ptr::fn_addr_eq(c.diff_pixels_unaligned, fd));
    }
    for bprs in [9, 10, 11, 12, 13, 14, 15, 16] {
        let mut c = PixblockDSPContext {
            get_pixels: get_pixels_8_c,
            get_pixels_unaligned: get_pixels_8_c,
            diff_pixels: diff_pixels_c,
            diff_pixels_unaligned: diff_pixels_c,
        };
        ff_pixblockdsp_init(&mut c, bprs);
        assert!(std::ptr::fn_addr_eq(c.get_pixels, f16), "bprs={bprs}");
        assert!(std::ptr::fn_addr_eq(c.get_pixels_unaligned, f16u), "bprs={bprs}");
        assert!(std::ptr::fn_addr_eq(c.diff_pixels, fd));
        assert!(std::ptr::fn_addr_eq(c.diff_pixels_unaligned, fd));
    }
}

#[test]
#[should_panic(expected = "negative stride")]
fn pixblockdsp_negative_stride_is_rejected() {
    let img = [0u8; 64];
    let mut block = [0i16; 64];
    get_pixels_8_c(&mut block, &img, -8);
}


