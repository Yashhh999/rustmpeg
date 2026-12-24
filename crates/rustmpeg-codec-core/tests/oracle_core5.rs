//! Oracle tests for the libavcodec core/framework ports of wave 214
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/ac3.c` + `ac3.h` + `ac3defs.h`
//!   ([`rustmpeg_codec_core::ac3`])
//! * `libavcodec/audio_frame_queue.c` + `audio_frame_queue.h`
//!   ([`rustmpeg_codec_core::audio_frame_queue`])
//! * `libavcodec/gain_map.c` + `gain_map.h`
//!   ([`rustmpeg_codec_core::gain_map`])
//!
//! # Oracles
//!
//! All three expected transcripts below were produced by gcc-compiled C
//! harnesses containing the verbatim FFmpeg release/9.1 function bodies and
//! tables (the C files were compiled unchanged against minimal type/header
//! stubs for the unrelated libavcodec/libavutil dependencies):
//!
//! * `ac3`: `libavcodec/ac3.c` is compiled as-is with
//!   `ff_ac3_bit_alloc_calc_psd()` run over nine exponent/range vectors and
//!   `ff_ac3_bit_alloc_calc_mask()` over thirteen parameter/DBA vectors. The
//!   transcript includes both exported tables, the full first PSD/mask
//!   arrays and FNV-1a digests over the complete 256-entry / 50-entry outputs.
//! * `audio_frame_queue`: `libavcodec/audio_frame_queue.c` is compiled as-is
//!   with the upstream `av_fast_realloc` growth rule and the
//!   `AV_FRAME_DATA_SKIP_SAMPLES` lookup; two scenarios print every queue
//!   state and packet (PTS, duration, 10-byte skip-samples side data).
//! * `gain_map`: `libavcodec/gain_map.c` is compiled as-is against the
//!   release/9.1 `libavutil/gain_map.h` struct layout and validation rules.
//!   The transcript covers defaults, valid one-channel/base-is-HDR/
//!   scientific-notation/multi-channel cases, every validation failure and
//!   the null pointer checks. The C harness normalizes `ENOTSUP` to POSIX 95
//!   (the crate's `AVERROR_ENOTSUP`; mingw defines `ENOTSUP` as 129).
//!
//! The ffmpeg CLI oracle covers the observable part of the audio frame
//! queue: AAC encoding with `-debug_ts` prints `encoder ->` packet PTS and
//! duration, which must match the local queue fed with 48 kHz frames of
//! 1024/1024/1024/768 samples, `initial_padding = 1024` and
//! `time_base = 1/48000` (first packet `pkt_pts:-1024`, last packet
//! duration 768). AC-3 bit allocation and XMP gain-map serialization are
//! internal codec helpers with no CLI surface, so the C transcripts are the
//! oracle for them.
//!
//! # Skipped PENDING libavcodec core entries
//!
//! The following PENDING entries in `rustmpeg-codec-core`'s domain are not
//! pure-CPU/self-contained and were skipped:
//!
//! * Threading/scheduling: `pthread.c`, `pthread_frame.c`, `pthread_slice.c`,
//!   `frame_thread_encoder.c`, `threadprogress.c`, `executor.c`.
//! * Hardware acceleration / device interop: `hw_base_encode.c`,
//!   `hw_base_encode_h264.c`, `hw_base_encode_h265.c`, `amfdec.c`,
//!   `amfenc.c`, `amfenc_av1.c`, `apv_encode_vulkan.c`, `d3d11va.c`,
//!   `d3d12va_*.c`, `dxva2*.c`, `cuviddec.c`, `vaapi*.c`, `vdpau*.c`,
//!   `vulkan*.c`, `nvenc.c`, `nvdec.c`, `qsv*.c`, `mf_utils.c`, `mfenc.c`,
//!   `mmaldec.c`, `rkmppdec.c`, `rkmppenc.c`, `v4l2_*.c`, `ohcodec.c`,
//!   `ohdec.c`, `ohenc.c`, `audiotoolbox*.c`, `videotoolbox*.c`,
//!   `mediacodec*.c`, `omx*.c`, `ffjni.c`, `jni.c`, `android/*`, `wasm/*`,
//!   and all architecture-specific SIMD init files (`aarch64/`, `arm/`,
//!   `mips/`, `ppc/`, `riscv/`, `x86/`, `loongarch/`, `sparc/`,
//!   `alpha/`).
//! * `get_buffer.c` (frame-pool / `get_format` / hw-frames integration) is
//!   hardware/frame-pool glue and was skipped as well.
//!
//! The remaining pure-CPU PENDING entries (CBS, parser/BSF lists, codecs,
//! unquantize, mpegutils, ...) are outside this 2-3 entry batch.

use rustmpeg_codec_core::ac3::{
    AC3_CRITICAL_BANDS, AC3BitAllocParameters, DBA_NEW, DBA_NONE, DBA_REUSE, FF_AC3_BAND_START_TAB,
    FF_AC3_BIN_TO_BAND_TAB, ff_ac3_bit_alloc_calc_mask, ff_ac3_bit_alloc_calc_psd,
};
use rustmpeg_codec_core::audio_frame_queue::{
    AudioFrameQueue, ff_af_queue_add, ff_af_queue_close, ff_af_queue_init, ff_af_queue_remove,
};
use rustmpeg_codec_core::avcodec::{AV_PKT_DATA_SKIP_SAMPLES, avcodec_alloc_context3};
use rustmpeg_codec_core::gain_map::{
    AVERROR_ENOTSUP, FF_GAIN_MAP_VERSION, FF_GAIN_MAP_XMP_IDENT, FF_GAIN_MAP_XMP_MAX_LEN,
    FF_GAIN_MAP_XMP_NAMESPACE, ff_gain_map_params_check_xmp, ff_gain_map_params_to_xmp,
};
use rustmpeg_codec_core::packet::av_packet_get_side_data;
use rustmpeg_util::frame::frame_side_data;
use rustmpeg_util::gain_map::{AVGainMapParams, av_gain_map_params_validate};
use rustmpeg_util::intreadwrite::{av_rl32, av_wl32};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_BUG, AVERROR_INVALIDDATA, AVFrame, AVPacket, AVRational,
    av_frame_new_side_data,
};

// ===========================================================================
// libavcodec/ac3.c
// ===========================================================================

/// FNV-1a 64-bit, matching the C harness (`1469598103934665603`,
/// `1099511628211`).
fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn i16_bytes(v: &[i16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct MaskCase {
    sr_code: i32,
    sr_shift: i32,
    slow_gain: i32,
    slow_decay: i32,
    fast_decay: i32,
    db_per_bit: i32,
    floor: i32,
    cpl_fast_leak: i32,
    cpl_slow_leak: i32,
    start: i32,
    end: i32,
    fast_gain: i32,
    is_lfe: i32,
    dba_mode: i32,
    dba_nsegs: i32,
    offsets: &'static [u8],
    lengths: &'static [u8],
    values: &'static [u8],
}

const MASK_CASES: &[MaskCase] = &[
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 1,
        sr_shift: 0,
        slow_gain: 15,
        slow_decay: 18,
        fast_decay: 10,
        db_per_bit: 6,
        floor: 0,
        cpl_fast_leak: 4,
        cpl_slow_leak: 3,
        start: 0,
        end: 253,
        fast_gain: 25,
        is_lfe: 1,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 2,
        sr_shift: 1,
        slow_gain: 30,
        slow_decay: 25,
        fast_decay: 15,
        db_per_bit: 8,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 5,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 2,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 20,
        end: 200,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_REUSE,
        dba_nsegs: 2,
        offsets: &[1, 5],
        lengths: &[3, 4],
        values: &[7, 2],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NEW,
        dba_nsegs: 3,
        offsets: &[0, 10, 2],
        lengths: &[1, 5, 8],
        values: &[0, 3, 5],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NEW,
        dba_nsegs: 9,
        offsets: &[0],
        lengths: &[0],
        values: &[0],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NEW,
        dba_nsegs: 1,
        offsets: &[45],
        lengths: &[6],
        values: &[1],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 253,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NEW,
        dba_nsegs: 1,
        offsets: &[48],
        lengths: &[2],
        values: &[1],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: 0,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 0,
        end: -5,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
    MaskCase {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
        start: 10,
        end: 10,
        fast_gain: 10,
        is_lfe: 0,
        dba_mode: DBA_NONE,
        dba_nsegs: 0,
        offsets: &[],
        lengths: &[],
        values: &[],
    },
];

fn ac3_driver_output() -> String {
    let mut out = String::new();

    out.push_str("band_start:");
    for (i, v) in FF_AC3_BAND_START_TAB.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push('\n');
    out.push_str("bin_to_band:");
    for (i, v) in FF_AC3_BIN_TO_BAND_TAB.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push('\n');

    let starts = [0, 0, 0, 5, 7, 20, 27, 28, 33];
    let ends = [253, 1, 28, 30, 60, 100, 28, 32, 100];
    for c in 0..starts.len() {
        let mut exp = [0i8; 256];
        let mut psd = [0x5555i16; 256];
        let mut band_psd = [0x3333i16; 256];
        for i in 0..256 {
            exp[i] = (((i as i32 * 37 + 11 + c as i32 * 13) & 0xFF) - 128) as i8;
        }
        ff_ac3_bit_alloc_calc_psd(&exp, starts[c], ends[c], &mut psd, &mut band_psd);
        out.push_str(&format!(
            "psd case={} start={} end={} psd_hash={:016x} band_hash={:016x}\n",
            c,
            starts[c],
            ends[c],
            fnv1a(&i16_bytes(&psd)),
            fnv1a(&i16_bytes(&band_psd))
        ));
        if c == 0 {
            out.push_str("psd0:");
            for (i, v) in psd[..64].iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                out.push_str(&v.to_string());
            }
            out.push('\n');
            out.push_str("band0:");
            for (i, v) in band_psd[..50].iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                out.push_str(&v.to_string());
            }
            out.push('\n');
        }
    }

    for (c, case) in MASK_CASES.iter().enumerate() {
        let params = AC3BitAllocParameters {
            sr_code: case.sr_code,
            sr_shift: case.sr_shift,
            slow_gain: case.slow_gain,
            slow_decay: case.slow_decay,
            fast_decay: case.fast_decay,
            db_per_bit: case.db_per_bit,
            floor: case.floor,
            cpl_fast_leak: case.cpl_fast_leak,
            cpl_slow_leak: case.cpl_slow_leak,
        };
        let mut band_psd = [0i16; 64];
        for (b, v) in band_psd.iter_mut().enumerate() {
            *v = (((b as i32 * 211 + 97 + c as i32 * 17) % 4096) - 2048) as i16;
        }
        let mut mask = [0x2a2ai16; 50];
        let ret = ff_ac3_bit_alloc_calc_mask(
            &params,
            &band_psd,
            case.start,
            case.end,
            case.fast_gain,
            case.is_lfe,
            case.dba_mode,
            case.dba_nsegs,
            case.offsets,
            case.lengths,
            case.values,
            &mut mask,
        );
        out.push_str(&format!(
            "mask case={} ret={} hash={:016x}\n",
            c,
            ret,
            fnv1a(&i16_bytes(&mask))
        ));
        if c == 0 || c == 5 {
            out.push_str(&format!("mask{c}:"));
            for (i, v) in mask.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                out.push_str(&v.to_string());
            }
            out.push('\n');
        }
    }

    out
}

/// Full transcript of the C harness compiled from verbatim
/// `libavcodec/ac3.c`.
const AC3_ORACLE: &str = r##"band_start:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,31,34,37,40,43,46,49,55,61,67,73,79,85,97,109,121,133,157,181,205,229,253
bin_to_band:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,28,28,29,29,29,30,30,30,31,31,31,32,32,32,33,33,33,34,34,34,35,35,35,35,35,35,36,36,36,36,36,36,37,37,37,37,37,37,38,38,38,38,38,38,39,39,39,39,39,39,40,40,40,40,40,40,41,41,41,41,41,41,41,41,41,41,41,41,42,42,42,42,42,42,42,42,42,42,42,42,43,43,43,43,43,43,43,43,43,43,43,43,44,44,44,44,44,44,44,44,44,44,44,44,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49,49
psd case=0 start=0 end=253 psd_hash=c6aaa6d1d17a2ea5 band_hash=44552fc9db06d3f3
psd0:18048,13312,8576,3840,-896,-5632,-10368,17664,12928,8192,3456,-1280,-6016,-10752,17280,12544,7808,3072,-1664,-6400,-11136,16896,12160,7424,2688,-2048,-6784,-11520,16512,11776,7040,2304,-2432,-7168,-11904,16128,11392,6656,1920,-2816,-7552,-12288,15744,11008,6272,1536,-3200,-7936,-12672,15360,10624,5888,1152,-3584,-8320,-13056,14976,10240,5504,768,-3968,-8704,19328,14592
band0:18048,13312,8576,3840,-896,-5632,-10368,17664,12928,8192,3456,-1280,-6016,-10752,17280,12544,7808,3072,-1664,-6400,-11136,16896,12160,7424,2688,-2048,-6784,-11520,16512,2304,16128,6656,15744,11008,-3200,15360,14976,19328,18944,18560,18176,17792,17409,16641,15873,19457,18689,17153,16001,19201
psd case=1 start=0 end=1 psd_hash=048a9fe30f32d611 band_hash=40b62014ef53e95d
psd case=2 start=0 end=28 psd_hash=6b703eda038049b3 band_hash=21d3b120d108cfd3
psd case=3 start=5 end=30 psd_hash=20e9ae309f7cfb7b band_hash=177f244ee9dad25b
psd case=4 start=7 end=60 psd_hash=54149e6a34b07604 band_hash=d1a915acd45cec1b
psd case=5 start=20 end=100 psd_hash=50ca33cafc3ad44b band_hash=fa1ac0c6d5630027
psd case=6 start=27 end=28 psd_hash=2b16b66a1f1d62e5 band_hash=ac22b3433ae6a8b9
psd case=7 start=28 end=32 psd_hash=42c2e7173b63c0c5 band_hash=60bc8dbf701c54cf
psd case=8 start=33 end=100 psd_hash=4560af1805d0ef5b band_hash=343bb4b6eb7da890
mask case=0 ret=0 hash=e7c0ba1474a53057
mask0:1232,1232,1088,1024,992,960,944,944,928,928,928,928,928,912,993,1204,1415,1626,1837,2335,2270,2206,2141,2076,2011,1947,1882,1817,1752,1705,1693,1681,1669,1657,1645,1633,1621,1750,1961,2428,2363,2299,2234,2169,2104,2040,1975,2048,2112,2112
mask case=1 ret=0 hash=596690125d3d66ca
mask case=2 ret=0 hash=700107ec67af7046
mask case=3 ret=0 hash=cad5c1b67089ec61
mask case=4 ret=0 hash=413a0bd1fcc85d7b
mask case=5 ret=0 hash=b87ac5bb046c4cc6
mask5:1232,1744,1600,1536,992,960,944,944,928,672,672,672,672,912,1078,1289,1500,1711,1922,2399,2334,2269,2205,2140,2075,2010,1946,1881,1816,1790,1778,1766,1754,1742,1730,1718,1706,1835,2334,2269,2204,2139,2075,2010,1945,1880,1816,2048,2112,2112
mask case=6 ret=0 hash=f86e47f46c10d560
mask case=7 ret=-1 hash=c2f7ba8fe74b9817
mask case=8 ret=-1 hash=319237e51d982d88
mask case=9 ret=0 hash=70db0a531ce944e2
mask case=10 ret=-1094995529 hash=92ce6044ccd50e23
mask case=11 ret=-1094995529 hash=92ce6044ccd50e23
mask case=12 ret=0 hash=92ce6044ccd50e23"##;

#[test]
fn ac3_matches_c_oracle() {
    let got = ac3_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), AC3_ORACLE);
}

#[test]
fn ac3_edge_cases_and_table_invariants() {
    assert_eq!(FF_AC3_BAND_START_TAB.len(), AC3_CRITICAL_BANDS + 1);
    assert_eq!(FF_AC3_BIN_TO_BAND_TAB.len(), 253);
    assert!(FF_AC3_BAND_START_TAB.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(FF_AC3_BAND_START_TAB[AC3_CRITICAL_BANDS], 253);
    assert_eq!(FF_AC3_BIN_TO_BAND_TAB[252], 49);

    let params = AC3BitAllocParameters {
        sr_code: 0,
        sr_shift: 0,
        slow_gain: 20,
        slow_decay: 20,
        fast_decay: 12,
        db_per_bit: 4,
        floor: 0,
        cpl_fast_leak: 0,
        cpl_slow_leak: 0,
    };
    let band_psd = [0i16; 50];
    let mut mask = [0i16; 50];

    // end <= 0 is rejected before reading band_psd/start.
    assert_eq!(
        ff_ac3_bit_alloc_calc_mask(
            &params,
            &band_psd,
            0,
            0,
            10,
            0,
            DBA_NONE,
            0,
            &[],
            &[],
            &[],
            &mut mask
        ),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        ff_ac3_bit_alloc_calc_mask(
            &params,
            &band_psd,
            0,
            -5,
            10,
            0,
            DBA_NONE,
            0,
            &[],
            &[],
            &[],
            &mut mask
        ),
        AVERROR_INVALIDDATA
    );
    // More than 8 DBA segments -> -1.
    assert_eq!(
        ff_ac3_bit_alloc_calc_mask(
            &params, &band_psd, 0, 253, 10, 0, DBA_NEW, 9, &[0u8; 9], &[0u8; 9], &[0u8; 9],
            &mut mask
        ),
        -1
    );
    // DBA segment running past AC3_CRITICAL_BANDS -> -1.
    assert_eq!(
        ff_ac3_bit_alloc_calc_mask(
            &params,
            &band_psd,
            0,
            253,
            10,
            0,
            DBA_REUSE,
            1,
            &[49],
            &[2],
            &[1],
            &mut mask
        ),
        -1
    );
    // DBA_NONE ignores the DBA arrays and succeeds.
    assert_eq!(
        ff_ac3_bit_alloc_calc_mask(
            &params,
            &band_psd,
            0,
            253,
            10,
            0,
            DBA_NONE,
            15,
            &[],
            &[],
            &[],
            &mut mask
        ),
        0
    );

    // PSD with start == end writes nothing.
    let exp = [0i8; 256];
    let mut psd = [0x1234i16; 256];
    let mut bp = [0x5678i16; 50];
    ff_ac3_bit_alloc_calc_psd(&exp, 5, 5, &mut psd, &mut bp);
    assert!(psd.iter().all(|&v| v == 0x1234));
    assert!(bp.iter().all(|&v| v == 0x5678));
    // A single bin maps to the first 28-band slot.
    ff_ac3_bit_alloc_calc_psd(&exp, 3, 4, &mut psd, &mut bp);
    assert_eq!(psd[3], 3072);
    assert_eq!(bp[3], 3072);
    assert_eq!(psd[4], 0x1234);
}

// ===========================================================================
// libavcodec/audio_frame_queue.c
// ===========================================================================

fn make_frame(nb_samples: i32, pts: i64, side: Option<&[u8]>) -> AVFrame {
    let mut f = AVFrame::new();
    f.nb_samples = nb_samples;
    f.pts = pts;
    if let Some(bytes) = side {
        let sd = av_frame_new_side_data(&mut f, frame_side_data::SKIP_SAMPLES, bytes.len())
            .expect("side data allocation");
        sd.buf.make_mut().copy_from_slice(bytes);
    }
    f
}

fn print_queue(out: &mut String, tag: &str, afq: &AudioFrameQueue<'_>) {
    out.push_str(&format!(
        "{} count={} alloc={} out_delay={} rem_delay={} rem_samples={} frames=[",
        tag,
        afq.frame_count,
        afq.frame_alloc,
        afq.output_delay,
        afq.remaining_delay,
        afq.remaining_samples
    ));
    for i in 0..afq.frame_count as usize {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "({},{})",
            afq.frames[i].pts, afq.frames[i].duration
        ));
    }
    out.push_str("]\n");
}

fn print_pkt(out: &mut String, tag: &str, pkt: &AVPacket) {
    let side = av_packet_get_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES as i32);
    out.push_str(&format!(
        "{} pts={} duration={} side_size={} side=",
        tag,
        pkt.pts,
        pkt.duration,
        side.map_or(0, <[u8]>::len)
    ));
    match side {
        None => out.push_str("NULL"),
        Some(data) => {
            for (i, b) in data.iter().enumerate() {
                if i != 0 {
                    out.push(':');
                }
                out.push_str(&format!("{b:02x}"));
            }
        }
    }
    out.push('\n');
}

fn afq_driver_output() -> String {
    let mut out = String::new();

    let mut ctx = avcodec_alloc_context3(None);
    ctx.initial_padding = 1000;
    ctx.set_sample_rate(48000);
    ctx.set_time_base(AVRational::new(1, 48000));

    let mut afq = AudioFrameQueue::new(&ctx);
    ff_af_queue_init(&ctx, &mut afq);
    print_queue(&mut out, "init1", &afq);

    let f1 = make_frame(1024, 0, None);
    let r = ff_af_queue_add(&mut afq, &f1);
    out.push_str(&format!("add1 ret={r}\n"));
    print_queue(&mut out, "after_add1", &afq);

    let mut sd2 = [0u8; 10];
    sd2[4] = 0xF4;
    sd2[5] = 0x01;
    let f2 = make_frame(2048, 2048, Some(&sd2));
    let r = ff_af_queue_add(&mut afq, &f2);
    out.push_str(&format!("add2 ret={r}\n"));
    print_queue(&mut out, "after_add2", &afq);

    let sd3 = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let f3 = make_frame(500, AV_NOPTS_VALUE, Some(&sd3));
    let r = ff_af_queue_add(&mut afq, &f3);
    out.push_str(&format!("add3 ret={r}\n"));
    print_queue(&mut out, "after_add3", &afq);

    let mut pkt = AVPacket::default();
    let r = ff_af_queue_remove(&mut afq, 1000, Some(&mut pkt));
    out.push_str(&format!("remove1 ret={r}\n"));
    print_pkt(&mut out, "pkt1", &pkt);
    print_queue(&mut out, "after_remove1", &afq);

    pkt = AVPacket::default();
    let r = ff_af_queue_remove(&mut afq, 2000, Some(&mut pkt));
    out.push_str(&format!("remove2 ret={r}\n"));
    print_pkt(&mut out, "pkt2", &pkt);
    print_queue(&mut out, "after_remove2", &afq);

    pkt = AVPacket::default();
    let r = ff_af_queue_remove(&mut afq, 1072, Some(&mut pkt));
    out.push_str(&format!("remove3 ret={r}\n"));
    print_pkt(&mut out, "pkt3", &pkt);
    print_queue(&mut out, "after_remove3", &afq);

    pkt = AVPacket::default();
    let r = ff_af_queue_remove(&mut afq, 500, Some(&mut pkt));
    out.push_str(&format!("remove4 ret={r}\n"));
    print_pkt(&mut out, "pkt4", &pkt);
    print_queue(&mut out, "after_remove4", &afq);

    let r = ff_af_queue_remove(&mut afq, 300, None);
    out.push_str(&format!("remove5_null ret={r}\n"));
    print_queue(&mut out, "after_remove5", &afq);

    ff_af_queue_close(&mut afq);
    out.push_str(&format!(
        "after_close count={} alloc={} out_delay={} rem_delay={} rem_samples={}\n",
        afq.frame_count,
        afq.frame_alloc,
        afq.output_delay,
        afq.remaining_delay,
        afq.remaining_samples
    ));

    /* Scenario 2: non-identity time_base, output delay split, capacity growth */
    let mut ctx2 = avcodec_alloc_context3(None);
    ctx2.initial_padding = 900;
    ctx2.set_sample_rate(48000);
    ctx2.set_time_base(AVRational::new(1, 1000));
    let mut q2 = AudioFrameQueue::new(&ctx2);
    ff_af_queue_init(&ctx2, &mut q2);
    print_queue(&mut out, "init2", &q2);

    for i in 0..4i64 {
        let mut sd = [0u8; 10];
        if i == 1 {
            sd[4] = 0x2c;
            sd[5] = 0x01; /* 300 */
        }
        if i == 3 {
            sd[4] = 0x00;
            sd[5] = 0x08; /* 2048 == nb_samples, no trim */
        }
        let side = if i == 1 || i == 3 {
            Some(&sd[..])
        } else {
            None
        };
        let f = make_frame(1024, i * 1024, side);
        let ret = ff_af_queue_add(&mut q2, &f);
        out.push_str(&format!("s2 add{i} ret={ret}\n"));
        print_queue(&mut out, "s2 queue", &q2);
    }

    for (n, tag, ptag) in [
        (400, "s2 remove400 ret", "s2 pkt400"),
        (800, "s2 remove800 ret", "s2 pkt800"),
        (3400, "s2 remove3400 ret", "s2 pkt3400"),
        (500, "s2 remove500 ret", "s2 pkt500"),
    ] {
        let mut pkt = AVPacket::default();
        let r = ff_af_queue_remove(&mut q2, n, Some(&mut pkt));
        out.push_str(&format!("{tag}={r}\n"));
        print_pkt(&mut out, ptag, &pkt);
        print_queue(&mut out, &format!("s2 after{n}"), &q2);
    }
    ff_af_queue_close(&mut q2);

    out
}

/// Full transcript of the C harness compiled from verbatim
/// `libavcodec/audio_frame_queue.c`.
const AFQ_ORACLE: &str = r##"init1 count=0 alloc=0 out_delay=1000 rem_delay=1000 rem_samples=1000 frames=[]
add1 ret=0
after_add1 count=1 alloc=49 out_delay=1000 rem_delay=0 rem_samples=2024 frames=[(-1000,2024)]
add2 ret=0
after_add2 count=2 alloc=49 out_delay=1000 rem_delay=0 rem_samples=3572 frames=[(-1000,2024),(2048,1548)]
add3 ret=0
after_add3 count=3 alloc=49 out_delay=1000 rem_delay=0 rem_samples=4072 frames=[(-1000,2024),(2048,1548),(-9223372036854775808,500)]
remove1 ret=0
pkt1 pts=-1000 duration=1000 side_size=10 side=e8:03:00:00:00:00:00:00:00:00
after_remove1 count=3 alloc=49 out_delay=0 rem_delay=0 rem_samples=3072 frames=[(0,1024),(2048,1548),(-9223372036854775808,500)]
remove2 ret=0
pkt2 pts=0 duration=2000 side_size=0 side=NULL
after_remove2 count=2 alloc=49 out_delay=0 rem_delay=0 rem_samples=1072 frames=[(3024,572),(-9223372036854775808,500)]
remove3 ret=0
pkt3 pts=3024 duration=1072 side_size=0 side=NULL
after_remove3 count=0 alloc=49 out_delay=0 rem_delay=0 rem_samples=0 frames=[]
remove4 ret=0
pkt4 pts=3596 duration=0 side_size=10 side=00:00:00:00:f4:01:00:00:00:00
after_remove4 count=0 alloc=49 out_delay=0 rem_delay=0 rem_samples=0 frames=[]
remove5_null ret=0
after_remove5 count=0 alloc=49 out_delay=0 rem_delay=0 rem_samples=0 frames=[]
after_close count=0 alloc=0 out_delay=0 rem_delay=0 rem_samples=0
init2 count=0 alloc=0 out_delay=900 rem_delay=900 rem_samples=900 frames=[]
s2 add0 ret=0
s2 queue count=1 alloc=49 out_delay=900 rem_delay=0 rem_samples=1924 frames=[(-900,1924)]
s2 add1 ret=0
s2 queue count=2 alloc=49 out_delay=900 rem_delay=0 rem_samples=2648 frames=[(-900,1924),(49152,724)]
s2 add2 ret=0
s2 queue count=3 alloc=49 out_delay=900 rem_delay=0 rem_samples=3672 frames=[(-900,1924),(49152,724),(98304,1024)]
s2 add3 ret=0
s2 queue count=4 alloc=100 out_delay=900 rem_delay=0 rem_samples=4696 frames=[(-900,1924),(49152,724),(98304,1024),(147456,1024)]
s2 remove400 ret=0
s2 pkt400 pts=-19 duration=8 side_size=10 side=90:01:00:00:00:00:00:00:00:00
s2 after400 count=4 alloc=100 out_delay=500 rem_delay=0 rem_samples=4296 frames=[(-500,1524),(49152,724),(98304,1024),(147456,1024)]
s2 remove800 ret=0
s2 pkt800 pts=-10 duration=17 side_size=10 side=f4:01:00:00:00:00:00:00:00:00
s2 after800 count=4 alloc=100 out_delay=0 rem_delay=0 rem_samples=3496 frames=[(300,724),(49152,724),(98304,1024),(147456,1024)]
s2 remove3400 ret=0
s2 pkt3400 pts=6 duration=71 side_size=0 side=NULL
s2 after3400 count=1 alloc=100 out_delay=0 rem_delay=0 rem_samples=96 frames=[(148384,96)]
s2 remove500 ret=0
s2 pkt500 pts=3091 duration=2 side_size=10 side=00:00:00:00:94:01:00:00:00:00
s2 after500 count=0 alloc=100 out_delay=0 rem_delay=0 rem_samples=0 frames=[]"##;

#[test]
fn audio_frame_queue_matches_c_oracle() {
    let got = afq_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), AFQ_ORACLE);
}

#[test]
fn audio_frame_queue_edge_cases() {
    let mut ctx = avcodec_alloc_context3(None);
    ctx.initial_padding = 0;
    ctx.set_sample_rate(48000);
    ctx.set_time_base(AVRational::new(1, 48000));
    let mut q = AudioFrameQueue::new(&ctx);
    ff_af_queue_init(&ctx, &mut q);

    // Side data shorter than 10 bytes, discard == nb_samples, > nb_samples
    // and negative are all ignored.
    let sd_short = [0u8; 9];
    let mut sd_eq = [0u8; 10];
    sd_eq[4] = 100;
    let mut sd_big = [0u8; 10];
    sd_big[4] = 200;
    let mut sd_neg = [0u8; 10];
    sd_neg[4] = 0xFB;
    sd_neg[5] = 0xFF; // -5
    let f0 = make_frame(100, 0, Some(&sd_short));
    let f1 = make_frame(100, 100, Some(&sd_eq));
    let f2 = make_frame(100, 200, Some(&sd_big));
    let f3 = make_frame(100, 300, Some(&sd_neg));
    for f in [&f0, &f1, &f2, &f3] {
        assert_eq!(ff_af_queue_add(&mut q, f), 0);
    }
    assert_eq!(q.frame_count, 4);
    for i in 0..4 {
        assert_eq!(q.frames[i].duration, 100, "frame {i}");
    }
    assert_eq!(q.remaining_samples, 400);

    // Partial removal across a frame boundary: no skip-samples side data
    // because output_delay == 0 and discard_padding == 0.
    let mut pkt = AVPacket::default();
    assert_eq!(ff_af_queue_remove(&mut q, 150, Some(&mut pkt)), 0);
    assert_eq!(pkt.pts, 0);
    assert_eq!(pkt.duration, 150);
    assert!(av_packet_get_side_data(&pkt, AV_PKT_DATA_SKIP_SAMPLES as i32).is_none());
    assert_eq!(q.frame_count, 3);
    assert_eq!(
        q.frames[0],
        rustmpeg_codec_core::audio_frame_queue::AudioFrame {
            pts: 150,
            duration: 50
        }
    );
    assert_eq!(q.remaining_samples, 250);

    // Empty queue with initial padding: remaining_samples == remaining_delay
    // passes the C assertion; no frame samples are removed, so the whole
    // request becomes discard padding and the head PTS is NOPTS.
    let mut ctx2 = avcodec_alloc_context3(None);
    ctx2.initial_padding = 500;
    ctx2.set_sample_rate(48000);
    ctx2.set_time_base(AVRational::new(1, 48000));
    let mut q2 = AudioFrameQueue::new(&ctx2);
    ff_af_queue_init(&ctx2, &mut q2);
    let mut pkt2 = AVPacket::default();
    assert_eq!(ff_af_queue_remove(&mut q2, 200, Some(&mut pkt2)), 0);
    assert_eq!(pkt2.pts, AV_NOPTS_VALUE);
    assert_eq!(pkt2.duration, 0);
    assert_eq!(q2.output_delay, 500);
    let sd = av_packet_get_side_data(&pkt2, AV_PKT_DATA_SKIP_SAMPLES as i32).unwrap();
    assert_eq!(sd.len(), 10);
    assert_eq!(av_rl32(&sd[0..]), 0);
    assert_eq!(av_rl32(&sd[4..]), 200);
    assert_eq!(q2.remaining_samples, 500);

    // close resets every stored counter.
    ff_af_queue_close(&mut q2);
    assert_eq!(q2.frame_count, 0);
    assert_eq!(q2.frame_alloc, 0);
    assert_eq!(q2.output_delay, 0);
    assert_eq!(q2.remaining_delay, 0);
    assert_eq!(q2.remaining_samples, 0);
    assert!(q2.frames.is_empty());
}

#[test]
fn audio_frame_queue_matches_ffmpeg_aac_cli() {
    let out = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "info",
            "-debug_ts",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.08",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-f",
            "null",
            "-",
        ])
        .output();
    let Ok(out) = out else {
        return; // ffmpeg not on PATH: documented skip
    };
    if !out.status.success() {
        return;
    }
    let text = String::from_utf8_lossy(&out.stderr);
    let cli: Vec<(i64, i64)> = text
        .lines()
        .filter_map(|line| {
            if !line.contains("encoder -> type:audio") {
                return None;
            }
            let pts = line
                .split("pkt_pts:")
                .nth(1)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()?;
            let dur = line
                .split("duration:")
                .nth(1)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()?;
            Some((pts, dur))
        })
        .collect();
    assert_eq!(
        cli,
        vec![
            (-1024, 1024),
            (0, 1024),
            (1024, 1024),
            (2048, 1024),
            (3072, 768)
        ]
    );

    // The same sequence through the local queue: 48 kHz, AAC initial padding
    // 1024 samples, input frames 1024/1024/1024/768.
    let mut ctx = avcodec_alloc_context3(None);
    ctx.initial_padding = 1024;
    ctx.set_sample_rate(48000);
    ctx.set_time_base(AVRational::new(1, 48000));
    let mut q = AudioFrameQueue::new(&ctx);
    ff_af_queue_init(&ctx, &mut q);
    let mut ours = Vec::new();
    for (i, nb) in [1024, 1024, 1024, 768].iter().enumerate() {
        let f = make_frame(*nb, i as i64 * 1024, None);
        assert_eq!(ff_af_queue_add(&mut q, &f), 0);
        let mut pkt = AVPacket::default();
        assert_eq!(ff_af_queue_remove(&mut q, 1024, Some(&mut pkt)), 0);
        ours.push((pkt.pts, pkt.duration));
    }
    // Flush the 768-sample tail that the last removal left queued.
    let mut pkt = AVPacket::default();
    assert_eq!(ff_af_queue_remove(&mut q, 768, Some(&mut pkt)), 0);
    ours.push((pkt.pts, pkt.duration));
    assert_eq!(ours, cli);
}

// ===========================================================================
// libavcodec/gain_map.c
// ===========================================================================

fn q(num: i32, den: i32) -> AVRational {
    AVRational::new(num, den)
}

fn gain_map_case(name: &str, p: &AVGainMapParams, out: &mut String) {
    let mut buf = [b'Z'; FF_GAIN_MAP_XMP_MAX_LEN];
    let val = av_gain_map_params_validate(p);
    let chk = ff_gain_map_params_check_xmp(p);
    let ret = ff_gain_map_params_to_xmp(Some(p), Some(&mut buf));
    out.push_str(&format!(
        "case={name} validate={val} check={chk} ret={ret}\n"
    ));
    if ret >= 0 {
        out.push_str(&format!("case={name} xmp_len={ret}\n"));
        out.push_str(std::str::from_utf8(&buf[..ret as usize]).unwrap());
        out.push('\n');
        out.push_str(&format!("case={name} terminator={}\n", buf[ret as usize]));
    }
}

fn gain_map_driver_output() -> String {
    let mut out = String::new();
    let mut p = AVGainMapParams::default();
    gain_map_case("default", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.base_hdr_headroom = q(0, 1);
    p.alternate_hdr_headroom = q(1, 1);
    p.channels[0].gain_map_max = q(2, 1);
    gain_map_case("valid_one_channel", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.base_hdr_headroom = q(2, 1);
    p.alternate_hdr_headroom = q(1, 1);
    p.channels[0].gain_map_min = q(-1, 3);
    p.channels[0].gain_map_max = q(10, 3);
    p.channels[0].gamma = q(1, 2);
    p.channels[0].base_offset = q(3, 7);
    p.channels[0].alternate_offset = q(5, 9);
    gain_map_case("base_is_hdr", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.base_hdr_headroom = q(1, 100000);
    p.alternate_hdr_headroom = q(1, 1);
    p.channels[0].gain_map_min = q(1, 1000000);
    p.channels[0].gain_map_max = q(1234567, 1);
    gain_map_case("scientific", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.base_hdr_headroom = q(1, 1);
    p.alternate_hdr_headroom = q(1000000, 1);
    p.nb_channels = 3;
    p.channels[0].gain_map_max = q(2, 1);
    p.channels[1] = p.channels[0];
    p.channels[2] = p.channels[0];
    gain_map_case("three_identical", &p, &mut out);

    p.channels[2].gamma = q(2, 1);
    gain_map_case("three_not_identical", &p, &mut out);

    p = AVGainMapParams::default();
    p.version = 1;
    gain_map_case("bad_version", &p, &mut out);

    p = AVGainMapParams::default();
    p.nb_channels = 2;
    gain_map_case("bad_channels", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.base_hdr_headroom = q(-1, 1);
    p.alternate_hdr_headroom = q(1, 1);
    gain_map_case("bad_headroom", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.alternate_hdr_headroom = q(1, 1);
    p.channels[0].gamma = q(0, 1);
    gain_map_case("bad_gamma", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.alternate_hdr_headroom = q(1, 1);
    p.channels[0].gain_map_min = q(2, 1);
    p.channels[0].gain_map_max = q(1, 1);
    gain_map_case("bad_min_gt_max", &p, &mut out);

    p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.alternate_hdr_headroom = q(1, 0);
    gain_map_case("bad_zero_den", &p, &mut out);

    let mut buf2 = [0u8; FF_GAIN_MAP_XMP_MAX_LEN];
    out.push_str(&format!(
        "null_p={} null_buf={}\n",
        ff_gain_map_params_to_xmp(None, Some(&mut buf2)),
        ff_gain_map_params_to_xmp(Some(&p), None)
    ));

    out
}

/// Full transcript of the C harness compiled from verbatim
/// `libavcodec/gain_map.c` (the C harness normalizes `ENOTSUP` to 95).
const GAIN_MAP_ORACLE: &str = r##"case=default validate=0 check=0 ret=-95
case=valid_one_channel validate=0 check=1 ret=508
case=valid_one_channel xmp_len=508
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 5.5.0">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
     xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"
     hdrgm:Version="1.0"
     hdrgm:GainMapMin="0"
     hdrgm:GainMapMax="2"
     hdrgm:Gamma="1"
     hdrgm:OffsetSDR="0.015625"
     hdrgm:OffsetHDR="0.015625"
     hdrgm:HDRCapacityMin="0"
     hdrgm:HDRCapacityMax="1"
     hdrgm:BaseRenditionIsHDR="False"/>
  </rdf:RDF>
</x:xmpmeta>
case=valid_one_channel terminator=0
case=base_is_hdr validate=0 check=1 ret=523
case=base_is_hdr xmp_len=523
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 5.5.0">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
     xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"
     hdrgm:Version="1.0"
     hdrgm:GainMapMin="-0.333333"
     hdrgm:GainMapMax="3.33333"
     hdrgm:Gamma="0.5"
     hdrgm:OffsetSDR="0.555556"
     hdrgm:OffsetHDR="0.428571"
     hdrgm:HDRCapacityMin="1"
     hdrgm:HDRCapacityMax="2"
     hdrgm:BaseRenditionIsHDR="True"/>
  </rdf:RDF>
</x:xmpmeta>
case=base_is_hdr terminator=0
case=scientific validate=0 check=1 ret=526
case=scientific xmp_len=526
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 5.5.0">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
     xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"
     hdrgm:Version="1.0"
     hdrgm:GainMapMin="1e-06"
     hdrgm:GainMapMax="1.23457e+06"
     hdrgm:Gamma="1"
     hdrgm:OffsetSDR="0.015625"
     hdrgm:OffsetHDR="0.015625"
     hdrgm:HDRCapacityMin="1e-05"
     hdrgm:HDRCapacityMax="1"
     hdrgm:BaseRenditionIsHDR="False"/>
  </rdf:RDF>
</x:xmpmeta>
case=scientific terminator=0
case=three_identical validate=0 check=1 ret=512
case=three_identical xmp_len=512
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 5.5.0">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
     xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"
     hdrgm:Version="1.0"
     hdrgm:GainMapMin="0"
     hdrgm:GainMapMax="2"
     hdrgm:Gamma="1"
     hdrgm:OffsetSDR="0.015625"
     hdrgm:OffsetHDR="0.015625"
     hdrgm:HDRCapacityMin="1"
     hdrgm:HDRCapacityMax="1e+06"
     hdrgm:BaseRenditionIsHDR="False"/>
  </rdf:RDF>
</x:xmpmeta>
case=three_identical terminator=0
case=three_not_identical validate=0 check=0 ret=-95
case=bad_version validate=-1094995529 check=0 ret=-95
case=bad_channels validate=-1094995529 check=0 ret=-95
case=bad_headroom validate=-1094995529 check=0 ret=-95
case=bad_gamma validate=-1094995529 check=0 ret=-95
case=bad_min_gt_max validate=-1094995529 check=0 ret=-95
case=bad_zero_den validate=-1094995529 check=0 ret=-95
null_p=-22 null_buf=-22"##;

#[test]
fn gain_map_matches_c_oracle() {
    let got = gain_map_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), GAIN_MAP_ORACLE);
}

#[test]
fn gain_map_edge_cases_and_buffer_limit() {
    assert_eq!(FF_GAIN_MAP_VERSION, 0);
    assert_eq!(FF_GAIN_MAP_XMP_MAX_LEN, 1024);
    assert_eq!(FF_GAIN_MAP_XMP_IDENT, "http://ns.adobe.com/xap/1.0/");
    assert_eq!(
        FF_GAIN_MAP_XMP_NAMESPACE,
        "http://ns.adobe.com/hdr-gain-map/1.0/"
    );

    let mut p = AVGainMapParams::default();
    p.use_base_color_space = 1;
    p.alternate_hdr_headroom = AVRational::new(1, 1);
    let mut buf = [0u8; FF_GAIN_MAP_XMP_MAX_LEN];
    let n = ff_gain_map_params_to_xmp(Some(&p), Some(&mut buf));
    assert_eq!(n, 508);
    assert_eq!(buf[n as usize], 0);

    // Exactly ret + 1 bytes works and is NUL-terminated.
    let mut exact = vec![0xAAu8; n as usize + 1];
    assert_eq!(ff_gain_map_params_to_xmp(Some(&p), Some(&mut exact)), n);
    assert_eq!(exact[n as usize], 0);
    assert_eq!(exact[n as usize - 1], b'>');

    // A slice shorter than ret + 1 is rejected instead of overflowing.
    let mut short = vec![0u8; n as usize];
    assert_eq!(
        ff_gain_map_params_to_xmp(Some(&p), Some(&mut short)),
        AVERROR_BUG
    );

    // Null pointer checks: AVERROR(EINVAL).
    assert_eq!(ff_gain_map_params_to_xmp(None, Some(&mut buf)), -22);
    assert_eq!(ff_gain_map_params_to_xmp(Some(&p), None), -22);

    // check_xmp failures: invalid struct, version too new, no base color
    // space, identical headroom, or non-identical 3-channel parameters.
    let bad = AVGainMapParams::default();
    assert_eq!(av_gain_map_params_validate(&bad), 0);
    assert_eq!(ff_gain_map_params_check_xmp(&bad), 0);
    assert_eq!(
        ff_gain_map_params_to_xmp(Some(&bad), Some(&mut buf)),
        AVERROR_ENOTSUP
    );
    assert_eq!(AVERROR_ENOTSUP, -95);

    let mut p2 = AVGainMapParams::default();
    p2.version = 1;
    assert_eq!(ff_gain_map_params_check_xmp(&p2), 0);
    p2.version = 0;
    p2.use_base_color_space = 1;
    assert_eq!(ff_gain_map_params_check_xmp(&p2), 0); // equal headrooms
    p2.alternate_hdr_headroom = q(1, 1);
    assert_eq!(ff_gain_map_params_check_xmp(&p2), 1);
    p2.nb_channels = 3;
    assert_eq!(av_gain_map_params_validate(&p2), 0);
    assert_eq!(ff_gain_map_params_check_xmp(&p2), 1); // default channels all equal
    p2.channels[1].gamma = q(2, 1);
    assert_eq!(ff_gain_map_params_check_xmp(&p2), 0);
    p2.nb_channels = 1;
    assert_eq!(ff_gain_map_params_check_xmp(&p2), 1); // only channel 0 is used

    // Helper used by the C transcript: av_rl32/av_wl32 round trip.
    let mut bytes = [0u8; 4];
    av_wl32(&mut bytes, 0x1234_5678);
    assert_eq!(av_rl32(&bytes), 0x1234_5678);
}
