//! Oracle tests for the libavcodec core/framework ports of wave 303
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/version.c` + `version.h` + `version_major.h`
//!   ([`rustmpeg_codec_core::version`])
//! * `libavcodec/itut35.c` + `itut35.h`
//!   ([`rustmpeg_codec_core::itut35`])
//! * `libavcodec/null.c` ([`rustmpeg_codec_core::null`])
//!
//! # Oracles
//!
//! The expected transcripts below were produced by gcc-compiled C harnesses
//! containing the verbatim function bodies of the `FFmpeg` release/9.1 files
//! (`version.c`, `itut35.c::ff_itut_t35_parse_buffer`, `null.c::null_decode`
//! / `null_encode`), with minimal stubs for the unrelated libavcodec
//! dependencies:
//!
//! * `version`: the harness defines the released 9.1 version triple
//!   (`63.24.100`, as reported by `ffmpeg -version`), the local configuration
//!   and license strings and prints `av_codec_ffversion`, `avcodec_version()`,
//!   `avcodec_configuration()` and `avcodec_license()`. The system
//!   `ffmpeg -version` output is additionally checked live for the release
//!   version and the libavcodec triple.
//! * `itut35`: the harness implements the exact `libavcodec/bytestream.h`
//!   checked/unchecked getter semantics and runs `ff_itut_t35_parse_buffer()`
//!   over 46 vectors covering every country/provider branch, truncation,
//!   ignore (`0`), success (`1`), `AVERROR_INVALIDDATA`, and
//!   `FF_ITUT_T35_FLAG_COUNTRY_CODE`; each line prints the resulting struct and
//!   payload offset/bytes, and sentinel values when the struct is untouched.
//! * `null`: the harness calls `null_decode()` for packet sizes
//!   0/1/12345/65536 and `null_encode()` with a null and a non-null frame.
//!   The four descriptors and the `anull` sample format list are cross-checked
//!   live against `ffmpeg -h decoder/encoder=vnull/anull`, and the codecs are
//!   exercised through the local registry/framework and the ffmpeg CLI.
//!
//! # Skipped PENDING libavcodec core entries
//!
//! The following PENDING entries in `rustmpeg-codec-core`'s domain are not
//! pure-CPU/self-contained, or are already ported elsewhere:
//!
//! * Threading/scheduling: `executor.c`, `pthread.c`, `pthread_frame.c`,
//!   `pthread_slice.c`, `frame_thread_encoder.c`, `threadprogress.c`.
//! * Hardware acceleration / device interop: `hw_base_encode*.c`, `amf*`,
//!   `d3d11va.c`, `d3d12va_*.c`, `dxva2*.c`, `cuviddec.c`, `vaapi*.c`,
//!   `vdpau*.c`, `vulkan*.c`, `nvenc*.c`, `nvdec*.c`, `qsv*.c`, `mf_utils.c`,
//!   `mfenc.c`, `mmaldec.c`, `rkmpp*.c`, `v4l2_*.c`, `oh*.c`,
//!   `audiotoolbox*.c`, `videotoolbox*.c`, `mediacodec*.c`, `omx*.c`,
//!   `ffjni.c`, `jni.c`, and all architecture-specific SIMD init files.
//! * `get_buffer.c` - frame-pool / `get_format` / hw-frames integration
//!   (already skipped in `utils.rs` / `oracle_core5.rs`).
//! * `wrapped_avframe.c` - wraps a raw `AVFrame *` inside an `AVPacket`
//!   buffer and casts packet payload back to `AVFrame *`; this cannot be
//!   represented by the safe owned `AVBuffer` model without changing the
//!   aliasing contract.
//! * `dsd.c` - only contains `ff_dsd_to_pcm_init()` under
//!   `CONFIG_SWRESAMPLE && FF_API_DSD_PCM`, requiring `libswresample` (not a
//!   dependency of codec-core; deprecated upstream path).
//! * `timecode_internal.c` and `log2_tab.c` - one-line include shims of
//!   `libavutil/timecode_internal.c` and `libavutil/log2_tab.c`; their code
//!   is already ported in `rustmpeg_util::timecode` and `FF_LOG2_TAB` /
//!   `av_log2*` in `rustmpeg_util::char`.
//! * `parsers.c`, `bitstream_filters.c`, `allcodecs.c` - static descriptor
//!   registry lists referencing hundreds of parser/BSF/codec objects that
//!   live in other crates; the local `ParserRegistry` / `CodecRegistry` are
//!   trait-based registries instead.
//! * `avdct.c` - depends on `IDCTDSPContext` / `FDCTDSPContext` /
//!   `PixblockDSPContext`, which are not part of codec-core.
//! * `mpegutils.c` - needs `AVCodecContext.draw_horiz_band`, `slice_flags`,
//!   `hwaccel` and debug logging that are not part of the local codec context
//!   model.
//! * `itut35.c` payload conversion helpers (`ff_itut_t35_parse_payload_to_struct`,
//!   `ff_itut_t35_parse_payload_to_frame`, `ff_itut_t35_unref`) - depend on
//!   metadata parsers in `rustmpeg-codecs-image` / `rustmpeg-codecs-video` /
//!   `rustmpeg-bsf`; only the self-contained `ff_itut_t35_parse_buffer()` is
//!   ported in `itut35.rs`.
//! * `bgmc.c`, `cbrt_data*.c`, `dct32_*.c`, `aacps*`, `aacsbr*`,
//!   `mpegvideo*`, `h264*`, `vp9*` and the other codec-specific DSP/decoder
//!   implementation files belong to the codec shard crates, not the
//!   codec-core framework.

use std::fmt::Write as _;
use std::process::Command;

use rustmpeg_codec_core::avcodec::{AVCodecKind, avcodec_alloc_context3};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ANULL, AV_CODEC_ID_JPEGXS, AV_CODEC_ID_VNULL, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::itut35::{
    FF_ITUT_T35_FLAG_COUNTRY_CODE, FFITUTT35, ITU_T_T35_COUNTRY_CODE_CN, ITU_T_T35_COUNTRY_CODE_UK,
    ITU_T_T35_COUNTRY_CODE_US, ITU_T_T35_PROVIDER_CODE_AOM, ITU_T_T35_PROVIDER_CODE_ATSC,
    ITU_T_T35_PROVIDER_CODE_DOLBY, ITU_T_T35_PROVIDER_CODE_HDR_VIVID,
    ITU_T_T35_PROVIDER_CODE_SAMSUNG, ITU_T_T35_PROVIDER_CODE_SMPTE, ITU_T_T35_PROVIDER_CODE_VNOVA,
    ff_itut_t35_parse_buffer,
};
use rustmpeg_codec_core::null::{
    ANULL_ENCODER_SAMPLE_FMTS, AV_CODEC_CAP_DR1, AV_CODEC_CAP_PARAM_CHANGE,
    AV_CODEC_CAP_VARIABLE_FRAME_SIZE, FF_ANULL_DECODER, FF_ANULL_ENCODER, FF_VNULL_DECODER,
    FF_VNULL_ENCODER, NullDecoder, NullEncoder, new_anull_decoder, new_anull_encoder,
    new_vnull_decoder, new_vnull_encoder, null_decode, null_decoder_handle, null_encode,
    null_encoder_handle, register_null_codecs,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, CodecRegistry, Decoder, Encoder};
use rustmpeg_codec_core::version::{
    AV_CODEC_FFVERSION, LIBAVCODEC_BUILD, LIBAVCODEC_IDENT, LIBAVCODEC_VERSION,
    LIBAVCODEC_VERSION_INT, LIBAVCODEC_VERSION_MAJOR, LIBAVCODEC_VERSION_MICRO,
    LIBAVCODEC_VERSION_MINOR, avcodec_configuration, avcodec_license, avcodec_version,
};
use rustmpeg_util::version::{FFMPEG_CONFIGURATION, FFMPEG_LICENSE, FFMPEG_VERSION};
use rustmpeg_util::{
    AVChannelLayout, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, av_get_sample_fmt_name,
};

/// Locate the system FFmpeg executable, skipping the local `rustmpeg` CLI that
/// Cargo puts in `target/debug` and prepends to `PATH` while running tests.
fn system_ffmpeg() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let exe = dir.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
        if !exe.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&exe)
            .args(["-hide_banner", "-version"])
            .output()
        else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("rustmpeg") {
            continue;
        }
        return Some(exe);
    }
    None
}

// ===========================================================================
// libavcodec/version.c
// ===========================================================================

const VERSION_ORACLE: &str = r#"av_codec_ffversion=FFmpeg version 9.1
avcodec_version=4135012
avcodec_configuration=rustmpeg clean-room port of FFmpeg release/9.1
avcodec_license=LGPL version 2.1 or later"#;

fn version_driver_output() -> String {
    let mut out = String::new();
    let _ = writeln!(out, "av_codec_ffversion={AV_CODEC_FFVERSION}");
    let _ = writeln!(out, "avcodec_version={}", avcodec_version());
    let _ = writeln!(out, "avcodec_configuration={}", avcodec_configuration());
    let _ = writeln!(out, "avcodec_license={}", avcodec_license());
    out
}

#[test]
fn version_matches_c_oracle() {
    let got = version_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), VERSION_ORACLE);

    assert_eq!(LIBAVCODEC_VERSION_MAJOR, 63);
    assert_eq!(LIBAVCODEC_VERSION_MINOR, 24);
    assert_eq!(LIBAVCODEC_VERSION_MICRO, 100);
    assert_eq!(LIBAVCODEC_VERSION_INT, 4135012);
    assert_eq!(LIBAVCODEC_BUILD, LIBAVCODEC_VERSION_INT);
    assert_eq!(LIBAVCODEC_VERSION, "63.24.100");
    assert_eq!(LIBAVCODEC_IDENT, "Lavc63.24.100");
    assert_eq!(avcodec_version(), 4135012);
    assert_eq!(AV_CODEC_ID_JPEGXS, 272);

    assert_eq!(AV_CODEC_FFVERSION, "FFmpeg version 9.1");
    assert_eq!(
        AV_CODEC_FFVERSION,
        format!("FFmpeg version {FFMPEG_VERSION}").as_str()
    );
    assert_eq!(avcodec_configuration(), FFMPEG_CONFIGURATION);
    // The C `LICENSE_PREFIX` trick returns the license body, not a prefixed
    // string.
    assert_eq!(avcodec_license(), FFMPEG_LICENSE);
    assert_eq!(avcodec_license(), "LGPL version 2.1 or later");
    assert!(!avcodec_license().starts_with("libavcodec"));
}

#[test]
fn version_matches_ffmpeg_cli() {
    let Some(ffmpeg) = system_ffmpeg() else {
        return; // ffmpeg not on PATH: documented skip
    };
    let Ok(out) = Command::new(&ffmpeg)
        .args(["-hide_banner", "-version"])
        .output()
    else {
        return; // ffmpeg not on PATH: documented skip
    };
    if !out.status.success() {
        return;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next().unwrap_or("");
    assert!(
        first.starts_with("ffmpeg version "),
        "unexpected first line: {first}"
    );
    let token = first["ffmpeg version ".len()..]
        .split_whitespace()
        .next()
        .unwrap_or("");
    assert!(
        token == FFMPEG_VERSION || token.starts_with(&format!("{FFMPEG_VERSION}-")),
        "oracle version {token} vs {FFMPEG_VERSION}"
    );
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("libavcodec "))
        .expect("libavcodec line in ffmpeg -version");
    let first_part = line
        .split("libavcodec")
        .nth(1)
        .unwrap_or("")
        .split('/')
        .next()
        .unwrap_or("");
    let parts: Vec<u32> = first_part
        .split('.')
        .map(|s| s.trim().parse::<u32>().unwrap())
        .collect();
    assert_eq!(
        parts,
        vec![
            LIBAVCODEC_VERSION_MAJOR,
            LIBAVCODEC_VERSION_MINOR,
            LIBAVCODEC_VERSION_MICRO
        ]
    );
    assert_eq!(
        avcodec_version(),
        (LIBAVCODEC_VERSION_MAJOR << 16)
            | (LIBAVCODEC_VERSION_MINOR << 8)
            | LIBAVCODEC_VERSION_MICRO
    );
}

// ===========================================================================
// libavcodec/itut35.c
// ===========================================================================

const ITUT35_ORACLE: &str = r#"case=empty ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=ff_only ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=ff_ext_then_unsupported ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=country_unsupported_00 ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=country_unsupported_12 ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=us_truncated_provider ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=us_unsupported_provider ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=atsc_unknown_ident ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=atsc_dtg1_truncated_after_ident ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=atsc_dtg1_inactive ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=atsc_dtg1_active ret=1 cc=181 pc=49 poc=1146373937 psize=1 poff=8 payload=aa
case=atsc_dtg1_active_low_bits ret=1 cc=181 pc=49 poc=1146373937 psize=2 poff=8 payload=aabb
case=atsc_dtg1_no_payload ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=atsc_ga94 ret=1 cc=181 pc=49 poc=1195456820 psize=2 poff=7 payload=0102
case=atsc_ga94_no_payload ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=aom_no_poc ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=aom_poc_ok_no_payload ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=aom_poc_ok ret=1 cc=181 pc=22672 poc=1 psize=1 poff=4 payload=aa
case=aom_poc_bad ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=samsung_truncated ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=samsung_ok ret=1 cc=181 pc=60 poc=1 psize=1 poff=6 payload=aa
case=samsung_bad_app ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=samsung_bad_poc ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=dolby_truncated ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=dolby_ok ret=1 cc=181 pc=59 poc=2048 psize=1 poff=7 payload=aa
case=dolby_bad_poc ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=smpte_truncated ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=smpte_ok ret=1 cc=181 pc=144 poc=1 psize=1 poff=5 payload=aa
case=smpte_bad_poc ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=uk_truncated ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=uk_no_payload ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=uk_bad_provider ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=uk_ok ret=1 cc=180 pc=20480 poc=0 psize=2 poff=4 payload=1122
case=cn_truncated_provider ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=cn_truncated_poc ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=cn_bad_provider ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=cn_bad_poc ret=0 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=cn_no_payload ret=-1094995529 cc=4660 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=cn_ok ret=1 cc=38 pc=4 poc=5 psize=2 poff=5 payload=2233
case=flag_us_empty ret=-1094995529 cc=181 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=flag_us_ga94 ret=1 cc=181 pc=49 poc=1195456820 psize=1 poff=6 payload=77
case=flag_us_dtg1 ret=1 cc=181 pc=49 poc=1146373937 psize=1 poff=7 payload=77
case=flag_uk_vnova ret=1 cc=180 pc=20480 poc=0 psize=1 poff=3 payload=33
case=flag_cn_vivid ret=1 cc=38 pc=4 poc=5 psize=1 poff=4 payload=44
case=flag_unsupported_preset ret=0 cc=18 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-
case=flag_ff_preset ret=0 cc=255 pc=22136 poc=2596069104 psize=12345 poff=-1 payload=-"#;

fn itut35_case(out: &mut String, name: &str, buf: &[u8], flags: i32, preset_cc: i32) {
    let mut t = FFITUTT35 {
        country_code: preset_cc,
        provider_code: 0x5678,
        provider_oriented_code: 0x9ABC_DEF0,
        payload: &buf[..0],
        payload_size: 12345,
    };
    let ret = ff_itut_t35_parse_buffer(&mut t, buf, buf.len(), flags);
    let poff: i64 = if ret == 1 {
        t.payload.as_ptr() as usize as i64 - buf.as_ptr() as usize as i64
    } else {
        -1
    };
    let _ = write!(
        out,
        "case={name} ret={ret} cc={} pc={} poc={} psize={} poff={poff} payload=",
        t.country_code, t.provider_code, t.provider_oriented_code, t.payload_size
    );
    if ret == 1 {
        for b in t.payload {
            let _ = write!(out, "{b:02x}");
        }
    } else {
        out.push('-');
    }
    out.push('\n');
}

fn itut35_driver_output() -> String {
    let mut out = String::new();
    itut35_case(&mut out, "empty", &[], 0, 0x1234);
    itut35_case(&mut out, "ff_only", &[0xFF], 0, 0x1234);
    itut35_case(
        &mut out,
        "ff_ext_then_unsupported",
        &[0xFF, 0x00],
        0,
        0x1234,
    );
    itut35_case(&mut out, "country_unsupported_00", &[0x00], 0, 0x1234);
    itut35_case(
        &mut out,
        "country_unsupported_12",
        &[0x12, 0x00, 0x31, 0x00],
        0,
        0x1234,
    );
    itut35_case(&mut out, "us_truncated_provider", &[0xB5], 0, 0x1234);
    itut35_case(
        &mut out,
        "us_unsupported_provider",
        &[0xB5, 0x12, 0x34, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_unknown_ident",
        &[0xB5, 0x00, 0x31, b'X', b'X', b'X', b'X', 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_dtg1_truncated_after_ident",
        &[0xB5, 0x00, 0x31, b'D', b'T', b'G', b'1', 0x40],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_dtg1_inactive",
        &[0xB5, 0x00, 0x31, b'D', b'T', b'G', b'1', 0x00, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_dtg1_active",
        &[0xB5, 0x00, 0x31, b'D', b'T', b'G', b'1', 0x40, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_dtg1_active_low_bits",
        &[0xB5, 0x00, 0x31, b'D', b'T', b'G', b'1', 0x41, 0xAA, 0xBB],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_dtg1_no_payload",
        &[0xB5, 0x00, 0x31, b'D', b'T', b'G', b'1', 0x7F],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_ga94",
        &[0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x01, 0x02],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "atsc_ga94_no_payload",
        &[0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4'],
        0,
        0x1234,
    );
    itut35_case(&mut out, "aom_no_poc", &[0xB5, 0x58, 0x90], 0, 0x1234);
    itut35_case(
        &mut out,
        "aom_poc_ok_no_payload",
        &[0xB5, 0x58, 0x90, 0x01],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "aom_poc_ok",
        &[0xB5, 0x58, 0x90, 0x01, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "aom_poc_bad",
        &[0xB5, 0x58, 0x90, 0x02, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "samsung_truncated",
        &[0xB5, 0x00, 0x3C, 0x00, 0x01],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "samsung_ok",
        &[0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "samsung_bad_app",
        &[0xB5, 0x00, 0x3C, 0x00, 0x01, 0x03, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "samsung_bad_poc",
        &[0xB5, 0x00, 0x3C, 0x00, 0x02, 0x04, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "dolby_truncated",
        &[0xB5, 0x00, 0x3B, 0x00, 0x00],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "dolby_ok",
        &[0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "dolby_bad_poc",
        &[0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x01, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "smpte_truncated",
        &[0xB5, 0x00, 0x90, 0x00],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "smpte_ok",
        &[0xB5, 0x00, 0x90, 0x00, 0x01, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "smpte_bad_poc",
        &[0xB5, 0x00, 0x90, 0x00, 0x02, 0xAA],
        0,
        0x1234,
    );
    itut35_case(&mut out, "uk_truncated", &[0xB4, 0x00, 0x50], 0, 0x1234);
    itut35_case(
        &mut out,
        "uk_no_payload",
        &[0xB4, 0x00, 0x50, 0x00],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "uk_bad_provider",
        &[0xB4, 0x00, 0x50, 0x01, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "uk_ok",
        &[0xB4, 0xAB, 0x50, 0x00, 0x11, 0x22],
        0,
        0x1234,
    );
    itut35_case(&mut out, "cn_truncated_provider", &[0x26, 0x00], 0, 0x1234);
    itut35_case(&mut out, "cn_truncated_poc", &[0x26, 0x00, 0x04], 0, 0x1234);
    itut35_case(
        &mut out,
        "cn_bad_provider",
        &[0x26, 0x00, 0x05, 0x00, 0x05, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "cn_bad_poc",
        &[0x26, 0x00, 0x04, 0x00, 0x06, 0xAA],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "cn_no_payload",
        &[0x26, 0x00, 0x04, 0x00, 0x05],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "cn_ok",
        &[0x26, 0x00, 0x04, 0x00, 0x05, 0x22, 0x33],
        0,
        0x1234,
    );
    itut35_case(
        &mut out,
        "flag_us_empty",
        &[],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0xB5,
    );
    itut35_case(
        &mut out,
        "flag_us_ga94",
        &[0x00, 0x31, b'G', b'A', b'9', b'4', 0x77],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0xB5,
    );
    itut35_case(
        &mut out,
        "flag_us_dtg1",
        &[0x00, 0x31, b'D', b'T', b'G', b'1', 0x40, 0x77],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0xB5,
    );
    itut35_case(
        &mut out,
        "flag_uk_vnova",
        &[0x00, 0x50, 0x00, 0x33],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0xB4,
    );
    itut35_case(
        &mut out,
        "flag_cn_vivid",
        &[0x00, 0x04, 0x00, 0x05, 0x44],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0x26,
    );
    itut35_case(
        &mut out,
        "flag_unsupported_preset",
        &[0x00, 0x31, b'G', b'A', b'9', b'4', 0x77],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0x12,
    );
    itut35_case(
        &mut out,
        "flag_ff_preset",
        &[0x00, 0x31, b'G', b'A', b'9', b'4', 0x77],
        FF_ITUT_T35_FLAG_COUNTRY_CODE,
        0xFF,
    );
    out
}

#[test]
fn itut35_parse_buffer_matches_c_oracle() {
    let got = itut35_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), ITUT35_ORACLE);
}

#[test]
fn itut35_parse_buffer_edge_cases() {
    assert_eq!(ITU_T_T35_COUNTRY_CODE_CN, 0x26);
    assert_eq!(ITU_T_T35_COUNTRY_CODE_UK, 0xB4);
    assert_eq!(ITU_T_T35_COUNTRY_CODE_US, 0xB5);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_HDR_VIVID, 0x0004);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_VNOVA, 0x5000);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_ATSC, 0x0031);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_DOLBY, 0x003B);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_AOM, 0x5890);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_SAMSUNG, 0x003C);
    assert_eq!(ITU_T_T35_PROVIDER_CODE_SMPTE, 0x0090);
    assert_eq!(FF_ITUT_T35_FLAG_COUNTRY_CODE, 1);
    assert_eq!(AVERROR_INVALIDDATA, -1_094_995_529);

    let d = FFITUTT35::default();
    assert_eq!(d.country_code, 0);
    assert_eq!(d.provider_code, 0);
    assert_eq!(d.provider_oriented_code, 0);
    assert!(d.payload.is_empty());
    assert_eq!(d.payload_size, 0);

    // clamp of buf_size to the slice, and buffered parse state
    let buf = [0xB5u8, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x01, 0x02];
    let mut t = FFITUTT35::default();
    assert_eq!(
        ff_itut_t35_parse_buffer(&mut t, &buf, 7, 0),
        AVERROR_INVALIDDATA
    );
    assert_eq!(t, FFITUTT35::default());
    assert_eq!(ff_itut_t35_parse_buffer(&mut t, &buf, 8, 0), 1);
    assert_eq!(t.country_code, ITU_T_T35_COUNTRY_CODE_US);
    assert_eq!(t.provider_code, ITU_T_T35_PROVIDER_CODE_ATSC);
    assert_eq!(t.provider_oriented_code, 0x4741_3934);
    assert_eq!(t.payload, &buf[7..8]);
    assert_eq!(t.payload_size, 1);

    assert_eq!(ff_itut_t35_parse_buffer(&mut t, &buf, usize::MAX, 0), 1);
    assert_eq!(t.payload, &buf[7..]);
    assert_eq!(t.payload_size, 2);

    // a failing parse leaves the struct untouched
    let snapshot = t;
    assert_eq!(
        ff_itut_t35_parse_buffer(&mut t, &buf, 7, 0),
        AVERROR_INVALIDDATA
    );
    assert_eq!(t, snapshot);

    // FF_ITUT_T35_FLAG_COUNTRY_CODE reads the country code from the struct
    let mut f = FFITUTT35 {
        country_code: ITU_T_T35_COUNTRY_CODE_US,
        ..FFITUTT35::default()
    };
    let fbuf = [0x00u8, 0x31, b'G', b'A', b'9', b'4', 0x77];
    assert_eq!(
        ff_itut_t35_parse_buffer(&mut f, &fbuf, fbuf.len(), FF_ITUT_T35_FLAG_COUNTRY_CODE),
        1
    );
    assert_eq!(f.country_code, ITU_T_T35_COUNTRY_CODE_US);
    assert_eq!(f.provider_code, ITU_T_T35_PROVIDER_CODE_ATSC);
    assert_eq!(f.provider_oriented_code, 0x4741_3934);
    assert_eq!(f.payload, &[0x77]);
    assert_eq!(f.payload_size, 1);

    // empty input is ignored (0), not an error
    let mut e = FFITUTT35::default();
    assert_eq!(ff_itut_t35_parse_buffer(&mut e, &[], 0, 0), 0);
}

// ===========================================================================
// libavcodec/null.c
// ===========================================================================

const NULL_ORACLE: &str = r#"decode size=0 ret=0 got_frame=0
decode size=1 ret=1 got_frame=0
decode size=12345 ret=12345 got_frame=0
decode size=65536 ret=65536 got_frame=0
encode frame=null ret=0 got_packet=0
encode frame=nonnull ret=0 got_packet=0"#;

fn null_driver_output() -> String {
    let mut out = String::new();
    let mut avctx = avcodec_alloc_context3(None);
    let mut frame = AVFrame::new();
    for size in [0usize, 1, 12345, 65536] {
        let mut got_frame: i32 = 1;
        let pkt = AVPacket::new(&vec![0u8; size]);
        let ret = null_decode(&mut avctx, &mut frame, &mut got_frame, &pkt);
        let _ = writeln!(out, "decode size={size} ret={ret} got_frame={got_frame}");
    }
    for have_frame in [false, true] {
        let mut got_packet: i32 = 1;
        let mut pkt = AVPacket::default();
        let f = if have_frame { Some(&frame) } else { None };
        let ret = null_encode(&mut avctx, &mut pkt, f, &mut got_packet);
        let _ = writeln!(
            out,
            "encode frame={} ret={ret} got_packet={got_packet}",
            if have_frame { "nonnull" } else { "null" }
        );
    }
    out
}

#[test]
fn null_codec_callbacks_match_c_oracle() {
    let got = null_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), NULL_ORACLE);
}

fn ffmpeg_help(kind: &str, name: &str) -> Option<String> {
    let arg = format!("{kind}={name}");
    let ffmpeg = system_ffmpeg()?;
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-h", &arg])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn null_codec_descriptors_match_ffmpeg_cli() {
    let Some(vnull_dec) = ffmpeg_help("decoder", "vnull") else {
        return; // ffmpeg not on PATH: documented skip
    };
    let anull_dec = ffmpeg_help("decoder", "anull").unwrap();
    let vnull_enc = ffmpeg_help("encoder", "vnull").unwrap();
    let anull_enc = ffmpeg_help("encoder", "anull").unwrap();

    let check = |text: &str, title: &str, cap: &str| {
        assert_eq!(text.lines().next(), Some(title));
        assert!(
            text.lines()
                .any(|l| l.trim() == format!("General capabilities: {cap}")),
            "missing capability {cap} in:\n{text}"
        );
    };
    check(&vnull_dec, "Decoder vnull [null video]:", "dr1");
    check(&anull_dec, "Decoder anull [null audio]:", "dr1");
    check(&vnull_enc, "Encoder vnull [null video]:", "paramchange");
    check(&anull_enc, "Encoder anull [null audio]:", "variable");

    let cli_fmts = anull_enc
        .lines()
        .find(|l| l.trim_start().starts_with("Supported sample formats:"))
        .and_then(|l| l.split("Supported sample formats:").nth(1))
        .map(str::trim)
        .expect("anull encoder sample formats line");
    let our_fmts = ANULL_ENCODER_SAMPLE_FMTS
        .iter()
        .map(|&f| av_get_sample_fmt_name(f).expect("known sample fmt"))
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(our_fmts, cli_fmts);

    assert_eq!(AV_CODEC_CAP_DR1, 1 << 1);
    assert_eq!(AV_CODEC_CAP_PARAM_CHANGE, 1 << 14);
    assert_eq!(AV_CODEC_CAP_VARIABLE_FRAME_SIZE, 1 << 16);

    assert_eq!(FF_VNULL_DECODER.name, "vnull");
    assert_eq!(FF_VNULL_DECODER.long_name, "null video");
    assert_eq!(FF_VNULL_DECODER.media_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(FF_VNULL_DECODER.id, AV_CODEC_ID_VNULL);
    assert_eq!(FF_VNULL_DECODER.capabilities, 1 << 1);
    assert_eq!(FF_VNULL_DECODER.kind, AVCodecKind::Decoder);

    assert_eq!(FF_ANULL_DECODER.name, "anull");
    assert_eq!(FF_ANULL_DECODER.long_name, "null audio");
    assert_eq!(FF_ANULL_DECODER.media_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(FF_ANULL_DECODER.id, AV_CODEC_ID_ANULL);
    assert_eq!(FF_ANULL_DECODER.capabilities, 1 << 1);
    assert_eq!(FF_ANULL_DECODER.kind, AVCodecKind::Decoder);

    assert_eq!(FF_VNULL_ENCODER.name, "vnull");
    assert_eq!(FF_VNULL_ENCODER.long_name, "null video");
    assert_eq!(FF_VNULL_ENCODER.media_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(FF_VNULL_ENCODER.id, AV_CODEC_ID_VNULL);
    assert_eq!(FF_VNULL_ENCODER.capabilities, 1 << 14);
    assert_eq!(FF_VNULL_ENCODER.kind, AVCodecKind::Encoder);

    assert_eq!(FF_ANULL_ENCODER.name, "anull");
    assert_eq!(FF_ANULL_ENCODER.long_name, "null audio");
    assert_eq!(FF_ANULL_ENCODER.media_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(FF_ANULL_ENCODER.id, AV_CODEC_ID_ANULL);
    assert_eq!(FF_ANULL_ENCODER.capabilities, 1 << 16);
    assert_eq!(FF_ANULL_ENCODER.kind, AVCodecKind::Encoder);
}

#[test]
fn null_codec_traits_and_framework() {
    // Direct null_decode / null_encode semantics
    let mut avctx = avcodec_alloc_context3(None);
    let mut frame = AVFrame::new();
    let mut got_frame = 7;
    let pkt = AVPacket::new(&[1u8, 2, 3, 4, 5]);
    assert_eq!(null_decode(&mut avctx, &mut frame, &mut got_frame, &pkt), 5);
    assert_eq!(got_frame, 0);
    let mut got_packet = 9;
    let mut out_pkt = AVPacket::default();
    assert_eq!(
        null_encode(&mut avctx, &mut out_pkt, None, &mut got_packet),
        0
    );
    assert_eq!(got_packet, 0);

    // Direct Decoder/Encoder trait behavior
    let mut dec = NullDecoder::new(AV_CODEC_ID_VNULL);
    let vpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VNULL);
    dec.open(&vpar).unwrap();
    assert_eq!(dec.codec_id(), AV_CODEC_ID_VNULL);
    assert_eq!(dec.name(), "vnull");
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EAGAIN));
    dec.send_packet(Some(&pkt)).unwrap();
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EAGAIN));
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EOF));
    dec.flush();
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EAGAIN));

    let mut enc = NullEncoder::new(AV_CODEC_ID_ANULL);
    let apar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ANULL);
    enc.open(&apar).unwrap();
    assert_eq!(enc.codec_id(), AV_CODEC_ID_ANULL);
    assert_eq!(enc.name(), "anull");
    assert_eq!(enc.receive_packet().err(), Some(AVERROR_EAGAIN));
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().err(), Some(AVERROR_EAGAIN));
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().err(), Some(AVERROR_EOF));
    enc.flush();
    assert_eq!(enc.receive_packet().err(), Some(AVERROR_EAGAIN));

    // Factory helpers produce the right names/ids
    assert_eq!(new_vnull_decoder().name(), "vnull");
    assert_eq!(new_anull_decoder().name(), "anull");
    assert_eq!(new_vnull_encoder().name(), "vnull");
    assert_eq!(new_anull_encoder().name(), "anull");

    // Registry integration
    let mut registry = CodecRegistry::new();
    register_null_codecs(&mut registry);
    assert!(registry.find_decoder(AV_CODEC_ID_VNULL).is_some());
    assert!(registry.find_decoder(AV_CODEC_ID_ANULL).is_some());
    assert!(registry.find_encoder(AV_CODEC_ID_VNULL).is_some());
    assert!(registry.find_encoder(AV_CODEC_ID_ANULL).is_some());
    assert_eq!(
        registry.find_decoder_by_name("anull").map(|d| d.codec_id()),
        Some(AV_CODEC_ID_ANULL)
    );
    assert_eq!(
        registry.find_encoder_by_name("vnull").map(|e| e.codec_id()),
        Some(AV_CODEC_ID_VNULL)
    );

    // avcodec_open2 + send/receive with the framework registry handle
    let handle = rustmpeg_codec_core::avcodec::avcodec_find_decoder(&registry, AV_CODEC_ID_VNULL)
        .expect("vnull registered");
    let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
    rustmpeg_codec_core::avcodec::avcodec_open2(&mut ctx, Some(handle), None).unwrap();
    assert!(rustmpeg_codec_core::avcodec::avcodec_is_open(&ctx));
    rustmpeg_codec_core::avcodec::avcodec_send_packet(&mut ctx, Some(&pkt)).unwrap();
    let mut out_frame = AVFrame::new();
    assert_eq!(
        rustmpeg_codec_core::avcodec::avcodec_receive_frame(&mut ctx, &mut out_frame).err(),
        Some(AVERROR_EAGAIN)
    );
    rustmpeg_codec_core::avcodec::avcodec_send_packet(&mut ctx, None).unwrap();
    assert_eq!(
        rustmpeg_codec_core::avcodec::avcodec_receive_frame(&mut ctx, &mut out_frame).err(),
        Some(AVERROR_EOF)
    );

    // Encoder through the framework, with the anull descriptor's real caps
    let handle = null_encoder_handle(FF_ANULL_ENCODER);
    let mut ctx = avcodec_alloc_context3(Some(&handle.codec));
    ctx.set_sample_rate(48000);
    ctx.set_ch_layout(&AVChannelLayout::from_mask(0x1).unwrap());
    ctx.set_time_base(rustmpeg_util::AVRational::new(1, 48000));
    rustmpeg_codec_core::avcodec::avcodec_open2(&mut ctx, Some(handle), None).unwrap();
    assert!(rustmpeg_codec_core::avcodec::avcodec_send_frame(&mut ctx, Some(&frame)).is_ok());
    let mut out_pkt = AVPacket::default();
    assert_eq!(
        rustmpeg_codec_core::avcodec::avcodec_receive_packet(&mut ctx, &mut out_pkt).err(),
        Some(AVERROR_EAGAIN)
    );
    assert!(rustmpeg_codec_core::avcodec::avcodec_send_frame(&mut ctx, None).is_ok());
    assert_eq!(
        rustmpeg_codec_core::avcodec::avcodec_receive_packet(&mut ctx, &mut out_pkt).err(),
        Some(AVERROR_EOF)
    );

    // Decoder handle helper carries the upstream capability bits
    let handle = null_decoder_handle(FF_VNULL_DECODER);
    assert_eq!(handle.codec.capabilities, AV_CODEC_CAP_DR1 as i32);
}

#[test]
fn null_codecs_run_under_ffmpeg_cli() {
    let Some(ffmpeg) = system_ffmpeg() else {
        return; // ffmpeg not on PATH: documented skip
    };
    let video = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.04:size=16x16:rate=25",
            "-c:v",
            "vnull",
            "-f",
            "null",
            "-",
        ])
        .output();
    let Ok(video) = video else {
        return; // ffmpeg not on PATH: documented skip
    };
    assert!(video.status.success(), "vnull CLI failed");
    assert!(!String::from_utf8_lossy(&video.stderr).contains("Error"));

    let audio = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.02",
            "-c:a",
            "anull",
            "-f",
            "null",
            "-",
        ])
        .output();
    let Ok(audio) = audio else {
        return;
    };
    assert!(audio.status.success(), "anull CLI failed");
    assert!(!String::from_utf8_lossy(&audio.stderr).contains("Error"));
}
