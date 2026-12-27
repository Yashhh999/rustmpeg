//! Oracle tests for `rustmpeg_codecs_video::dsd` — literal port of
//! `libavcodec/dsd.c` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! * **Live ffmpeg 9.1** (skipped when no non-rustmpeg `ffmpeg` is on
//!   `PATH`): the embedded real DSF fixture (`dsf_mono_lsb.dsf`, a real DSD
//!   bitstream from the workspace DSF demuxer oracle, ffprobe 9.1-verified)
//!   and a synthetic raw u8 DSD payload are decoded with the DSD decoders.
//!   The captured stderr must contain the exact deprecation warning emitted
//!   by `ff_dsd_to_pcm_init()` (once), and `-request_sample_fmt dsd` must
//!   suppress it (raw DSD passthrough). The reported stream properties
//!   (codec, rate, channels, sample_fmt) are cross-checked against the
//!   ported model's `SwrContext`.
//! * **C-source-derived model tests**: every reachable branch of
//!   `ff_dsd_to_pcm_init()` / `swr_alloc_set_opts2()` / `swr_init()` with
//!   exact return codes and log text. The C sources (`libavcodec/dsd.c`,
//!   `libswresample/swresample.c`, `options.c`, `dither.c`,
//!   `audioconvert.c`, `libavutil/channel_layout.c`, `opt.c`) are the
//!   oracle; the live ffmpeg run confirms the warning text and the control
//!   flow (`FF_API_DSD_PCM` is live in 9.1).
//!
//! The tests never invoke C or ffmpeg except for the live oracle.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::unnecessary_literal_unwrap,
    clippy::items_after_statements
)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codecs_video::dsd::{
    ff_dsd_to_pcm_init, swr_alloc, swr_alloc_set_opts2, swr_close, swr_free,
    swr_init, swr_is_initialized, SwrContext, SWR_DITHER_NONE, SWR_DITHER_NS,
    SWR_DITHER_NS_LIPSHITZ, SWR_DITHER_TRIANGULAR_HIGHPASS, SWR_ENGINE_SOXR,
    SWR_FLAG_RESAMPLE,
};
use rustmpeg_util::log::{
    av_log_default_callback, av_log_get_level, av_log_set_callback, av_log_set_level,
    AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_WARNING,
};
use rustmpeg_util::{
    av_get_packed_sample_fmt, averror, AVChannelCustom, AVChannelLayout,
    AV_CHANNEL_ORDER_CUSTOM, AV_CHANNEL_ORDER_UNSPEC, AV_NOPTS_VALUE,
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLT,
    AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NB, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S64,
    AV_SAMPLE_FMT_U8, OptObject,
};

// ===========================================================================
// helpers
// ===========================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    // Whitespace (the fixture files end with CRLF) is ignored.
    let hex: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    hex.chunks_exact(2)
        .map(|p| {
            ((p[0] as char).to_digit(16).unwrap() as u8) << 4
                | (p[1] as char).to_digit(16).unwrap() as u8
        })
        .collect()
}

/// Locate a system tool, walking `PATH` in order and skipping this workspace's
/// own CLI shims (any binary whose `-version` mentions `rustmpeg`).
fn system_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let text = format!("{stdout}{stderr}");
        if text.contains("rustmpeg") {
            continue;
        }
        if text.contains(&format!("{name} version")) {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_dsd_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// The exact deprecation warning of ff_dsd_to_pcm_init() (C string
// concatenation, trailing newline included).
const DSD_WARNING: &str = "Converting DSD to PCM in the decoder is deprecated and will be removed. Set request_sample_fmt to AV_SAMPLE_FMT_DSD to receive the raw bitstream, and use libswresample to convert it to PCM when needed.\n";

/// The internal-format DEBUG line swr_init() logs before the warning.
fn using_fmt_line(fmt: i32) -> String {
    format!(
        "Using {} internally between filters\n",
        rustmpeg_util::av_get_sample_fmt_name(fmt).unwrap_or("(null)")
    )
}

// ---------------------------------------------------------------------------
// Log capture (static, like the other oracle tests: AVLogCallback is a fn ptr)
// ---------------------------------------------------------------------------

static LOG_LOCK: Mutex<()> = Mutex::new(());
static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

fn capture_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    CAPTURE
        .lock()
        .expect("log capture lock")
        .push((level, msg.to_string()));
}

fn capture_logs<F: FnOnce()>(f: F) -> Vec<(i32, String)> {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    CAPTURE.lock().expect("log capture lock").clear();
    let level = av_log_get_level();
    av_log_set_level(AV_LOG_TRACE);
    av_log_set_callback(Some(capture_callback));
    f();
    av_log_set_callback(Some(av_log_default_callback));
    av_log_set_level(level);
    CAPTURE.lock().expect("log capture lock").clone()
}

// ---------------------------------------------------------------------------
// context builders
// ---------------------------------------------------------------------------

/// `AVCodecContext` as the DSD decoder would configure it: channel layout,
/// sample rate and the output sample format (`avctx->sample_fmt`).
fn dsd_ctx(ch_layout: &AVChannelLayout, sample_rate: i32, sample_fmt: i32) -> AVCodecContext {
    let mut avctx = avcodec_alloc_context3(None);
    avctx.set_ch_layout(ch_layout);
    avctx.set_sample_rate(sample_rate);
    avctx.sample_fmt = sample_fmt;
    avctx
}

/// A `SwrContext` pre-configured for a direct `swr_init()` call (the
/// `swr_alloc_set_opts2` step done by field assignment).
fn init_ctx(
    in_fmt: i32,
    out_fmt: i32,
    in_rate: i32,
    out_rate: i32,
    layout: &AVChannelLayout,
) -> SwrContext {
    let mut s = swr_alloc();
    s.in_sample_fmt = in_fmt;
    s.out_sample_fmt = out_fmt;
    s.in_sample_rate = in_rate;
    s.out_sample_rate = out_rate;
    s.user_in_chlayout = layout.clone();
    s.user_out_chlayout = layout.clone();
    s
}

fn stereo() -> AVChannelLayout {
    AVChannelLayout::from_mask(0x3).unwrap()
}

// ===========================================================================
// embedded fixtures
// ===========================================================================

/// Real DSF file (dsf_lsbf_planar, 705600 Hz, mono) from the workspace DSF
/// demuxer oracle (`rustmpeg-formats-dsf/tests/data/dsf_mono_lsb.dsf`, a
/// real DSD bitstream verified against ffprobe 9.1).
const DSF_MONO_LSB: &str = include_str!("dsd/dsf_mono_lsb.hex");
/// Synthetic raw DSD payload (00 FF 55 AA repeating, 512 bytes) for the u8
/// demuxer + dsd_msbf decoder oracle. The DSD content is irrelevant to
/// `ff_dsd_to_pcm_init()` (it only configures the converter).
const RAW_U8: &str = include_str!("dsd/raw_u8.hex");

// ===========================================================================
// model tests: ff_dsd_to_pcm_init
// ===========================================================================

#[test]
fn fixtures_decode() {
    assert_eq!(hex_bytes(DSF_MONO_LSB).len(), 4188);
    assert_eq!(hex_bytes(RAW_U8).len(), 512);
    // DSF chunk layout: "DSD " chunk 28 bytes, "fmt " chunk 52 bytes
    // (28..80), "data" chunk header 12 bytes (80..92), payload at 92.
    let dsf = hex_bytes(DSF_MONO_LSB);
    assert_eq!(&dsf[0..4], b"DSD ");
    assert_eq!(&dsf[28..32], b"fmt ");
    assert_eq!(&dsf[80..84], b"data");
    assert_eq!(&dsf[92..96], &[0x55, 0x55, 0x55, 0x55]);
}

#[test]
fn ff_dsd_to_pcm_init_success_all_formats() {
    let layout = stereo();
    for out_fmt in 0..=AV_SAMPLE_FMT_NB - 1 {
        let avctx = dsd_ctx(&layout, 2822400, out_fmt);
        let mut swrp: Option<SwrContext> = None;
        let logs = capture_logs(|| {
            let ret = ff_dsd_to_pcm_init(&avctx, &mut swrp);
            assert_eq!(ret, 0, "out_fmt {out_fmt}");
        });
        // swr_init's internal-format DEBUG line, then the deprecation warning.
        let int_fmt = if out_fmt == AV_SAMPLE_FMT_DSD {
            AV_SAMPLE_FMT_S16P
        } else {
            AV_SAMPLE_FMT_FLTP
        };
        assert_eq!(
            logs,
            vec![
                (AV_LOG_DEBUG, using_fmt_line(int_fmt)),
                (AV_LOG_WARNING, DSD_WARNING.to_string()),
            ],
            "out_fmt {out_fmt}"
        );
        let swr = swrp.expect("context installed");
        assert_eq!(swr.in_sample_fmt, AV_SAMPLE_FMT_DSD, "out_fmt {out_fmt}");
        assert_eq!(swr.out_sample_fmt, out_fmt, "out_fmt {out_fmt}");
        assert_eq!(swr.in_sample_rate, 2822400);
        assert_eq!(swr.out_sample_rate, 2822400);
        assert_eq!(swr.user_in_chlayout, layout);
        assert_eq!(swr.user_out_chlayout, layout);
        assert_eq!(swr.in_ch_layout, swr.out_ch_layout);
        assert_eq!(swr.in_ch_layout.nb_channels, 2);
        assert_eq!(swr.int_sample_fmt, int_fmt);
        assert!(swr_is_initialized(&swr));
        assert_eq!(swr.in_buffer_ch_count, 2);
        assert!(!swr.rematrix);
        assert!(!swr.resample_first);
        assert_eq!(swr.firstpts, AV_NOPTS_VALUE);
        assert_eq!(swr.outpts, 0);
        assert_eq!(swr.dither_method, SWR_DITHER_NONE);
        assert_eq!(swr.log_level_offset, 0);
        assert!(swr.log_ctx.is_some());

        // full_convert only for packed FLT / DSD outputs (the direct
        // fmt_pair_to_conv_functions entries); everything else takes the
        // generic in_convert/out_convert path.
        let packed = av_get_packed_sample_fmt(out_fmt);
        if packed == AV_SAMPLE_FMT_FLT || packed == AV_SAMPLE_FMT_DSD {
            let fc = swr.full_convert.as_ref().expect("full_convert");
            assert_eq!(fc.in_sample_fmt, AV_SAMPLE_FMT_DSD);
            assert_eq!(fc.out_sample_fmt, out_fmt);
            assert_eq!(fc.channels, 2);
            assert!(fc.dsd_state);
            assert_eq!(fc.silence, 0x69);
            assert!(swr.in_convert.is_none());
            assert!(swr.out_convert.is_none());
            if out_fmt == AV_SAMPLE_FMT_DSD {
                assert_eq!(fc.copy_bytes, Some(1));
            } else {
                assert_eq!(fc.copy_bytes, None);
            }
        } else {
            assert!(swr.full_convert.is_none());
            let ic = swr.in_convert.as_ref().expect("in_convert");
            assert_eq!(ic.in_sample_fmt, AV_SAMPLE_FMT_DSD);
            assert_eq!(ic.out_sample_fmt, AV_SAMPLE_FMT_FLTP);
            assert_eq!(ic.channels, 2);
            assert!(ic.dsd_state);
            assert_eq!(ic.silence, 0x69);
            let oc = swr.out_convert.as_ref().expect("out_convert");
            assert_eq!(oc.in_sample_fmt, AV_SAMPLE_FMT_FLTP);
            assert_eq!(oc.out_sample_fmt, out_fmt);
            assert_eq!(oc.channels, 2);
            assert!(!oc.dsd_state);
        }
    }
}

#[test]
fn ff_dsd_to_pcm_init_warning_exact_bytes() {
    let avctx = dsd_ctx(&stereo(), 44100, AV_SAMPLE_FMT_S16);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), 0);
    });
    let warning = &logs[1];
    assert_eq!(warning.0, AV_LOG_WARNING);
    assert!(warning.1.ends_with('\n'));
    assert_eq!(warning.1.as_bytes(), DSD_WARNING.as_bytes());
    assert!(swrp.is_some());
}

#[test]
fn ff_dsd_to_pcm_init_replaces_existing_context() {
    let avctx = dsd_ctx(&stereo(), 44100, AV_SAMPLE_FMT_S16);
    // A stale context must be freed (swr_free(swrp)) and replaced.
    let mut swrp: Option<SwrContext> = Some(swr_alloc());
    swrp.as_mut().unwrap().out_sample_fmt = AV_SAMPLE_FMT_DBL;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), 0);
    });
    assert_eq!(logs.len(), 2);
    let swr = swrp.expect("context");
    assert_eq!(swr.out_sample_fmt, AV_SAMPLE_FMT_S16);
    assert_eq!(swr.in_sample_fmt, AV_SAMPLE_FMT_DSD);
}

#[test]
fn ff_dsd_to_pcm_init_error_sample_fmt_range() {
    // osf range is [-1, INT_MAX]: -2 fails at av_opt_set_int with ERANGE.
    let avctx = dsd_ctx(&stereo(), 44100, -2);
    let mut swrp: Option<SwrContext> = Some(swr_alloc());
    let logs = capture_logs(|| {
        assert_eq!(
            ff_dsd_to_pcm_init(&avctx, &mut swrp),
            averror(34),
            "ERANGE"
        );
    });
    assert!(swrp.is_none(), "swr_free(ps) on failure");
    assert_eq!(
        logs,
        vec![
            (
                AV_LOG_ERROR,
                "Value -2.000000 for parameter 'osf' out of range [-1 - 2.14748e+09]\n"
                    .to_string()
            ),
            (AV_LOG_ERROR, "Failed to set option\n".to_string()),
        ]
    );
}

#[test]
fn ff_dsd_to_pcm_init_error_sample_rate_range() {
    // The osr range is [0, INT_MAX]: a negative rate fails at
    // av_opt_set_int with ERANGE. The Rust AVCodecContext model cannot hold
    // a negative sample_rate (the "ar" option is range-checked and
    // set_sample_rate debug-asserts), so the C-reachable path is exercised
    // through the direct swr_alloc_set_opts2 API (as the C decoder's
    // avctx->sample_rate is a plain field).
    let layout = stereo();
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        let ret = swr_alloc_set_opts2(
            &mut swrp,
            &layout,
            AV_SAMPLE_FMT_S16,
            -1,
            &layout,
            AV_SAMPLE_FMT_DSD,
            -1,
            0,
            None,
        );
        assert_eq!(ret, averror(34), "ERANGE");
    });
    assert!(swrp.is_none());
    assert_eq!(
        logs,
        vec![
            (
                AV_LOG_ERROR,
                "Value -1.000000 for parameter 'osr' out of range [0 - 2.14748e+09]\n"
                    .to_string()
            ),
            (AV_LOG_ERROR, "Failed to set option\n".to_string()),
        ]
    );
}

#[test]
fn ff_dsd_to_pcm_init_error_zero_rate() {
    // Rate 0 passes the option range but fails swr_init (input rate first).
    let avctx = dsd_ctx(&stereo(), 0, AV_SAMPLE_FMT_S16);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(
            ff_dsd_to_pcm_init(&avctx, &mut swrp),
            averror(22),
            "EINVAL"
        );
    });
    assert!(swrp.is_none());
    assert_eq!(
        logs,
        vec![(
            AV_LOG_ERROR,
            "Requested input sample rate 0 is invalid\n".to_string()
        )]
    );
}

#[test]
fn ff_dsd_to_pcm_init_error_invalid_output_fmt() {
    for out_fmt in [AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_NB, 99] {
        let avctx = dsd_ctx(&stereo(), 44100, out_fmt);
        let mut swrp: Option<SwrContext> = None;
        let logs = capture_logs(|| {
            assert_eq!(
                ff_dsd_to_pcm_init(&avctx, &mut swrp),
                averror(22),
                "out_fmt {out_fmt}"
            );
        });
        assert!(swrp.is_none());
        assert_eq!(
            logs,
            vec![(
                AV_LOG_ERROR,
                format!("Requested output sample format {out_fmt} is invalid\n")
            )],
            "out_fmt {out_fmt}"
        );
    }
}

#[test]
fn ff_dsd_to_pcm_init_error_chlayout() {
    // Default AVCodecContext: UNSPEC, 0 channels -> ochl check fails.
    let avctx = avcodec_alloc_context3(None);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), averror(22));
    });
    assert!(swrp.is_none());
    assert_eq!(
        logs,
        vec![
            (
                AV_LOG_WARNING,
                "ochl channel layout \"\" is invalid or unsupported.\n".to_string()
            ),
            (AV_LOG_ERROR, "Failed to set option\n".to_string()),
        ]
    );

    // Invalid order (check() false, no describe).
    let bad = AVChannelLayout {
        order: 99,
        nb_channels: 2,
        mask: 0,
        map: Vec::new(),
    };
    let avctx = dsd_ctx(&bad, 44100, AV_SAMPLE_FMT_S16);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), averror(22));
    });
    assert_eq!(
        logs,
        vec![
            (
                AV_LOG_WARNING,
                "ochl channel layout \"\" is invalid or unsupported.\n".to_string()
            ),
            (AV_LOG_ERROR, "Failed to set option\n".to_string()),
        ]
    );

    // > SWR_CH_MAX channels: check() passes, describe is included.
    let too_many = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 65,
        mask: 0,
        map: Vec::new(),
    };
    let avctx = dsd_ctx(&too_many, 44100, AV_SAMPLE_FMT_S16);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), averror(22));
    });
    assert_eq!(
        logs,
        vec![
            (
                AV_LOG_WARNING,
                "ochl channel layout \"65 channels\" is invalid or unsupported.\n"
                    .to_string()
            ),
            (AV_LOG_ERROR, "Failed to set option\n".to_string()),
        ]
    );
}

// ===========================================================================
// model tests: swr_alloc_set_opts2
// ===========================================================================

#[test]
fn swr_alloc_set_opts2_reuse() {
    let layout = stereo();
    let mut swrp: Option<SwrContext> = Some(swr_alloc());
    swrp.as_mut().unwrap().out_sample_fmt = AV_SAMPLE_FMT_S16;
    swrp.as_mut().unwrap().out_sample_rate = 8000;
    let logs = capture_logs(|| {
        let ret = swr_alloc_set_opts2(
            &mut swrp,
            &layout,
            AV_SAMPLE_FMT_FLTP,
            44100,
            &layout,
            AV_SAMPLE_FMT_DSD,
            44100,
            0,
            None,
        );
        assert_eq!(ret, 0);
    });
    assert!(logs.is_empty());
    let s = swrp.expect("reused context");
    assert_eq!(s.out_sample_fmt, AV_SAMPLE_FMT_FLTP);
    assert_eq!(s.in_sample_fmt, AV_SAMPLE_FMT_DSD);
    assert_eq!(s.out_sample_rate, 44100);
    assert_eq!(s.in_sample_rate, 44100);
    assert_eq!(s.user_out_chlayout, layout);
    assert_eq!(s.user_in_chlayout, layout);
}

#[test]
fn swr_alloc_set_opts2_failure_nulls() {
    let layout = stereo();
    let mut swrp: Option<SwrContext> = Some(swr_alloc());
    let logs = capture_logs(|| {
        let ret = swr_alloc_set_opts2(
            &mut swrp,
            &layout,
            -2,
            44100,
            &layout,
            AV_SAMPLE_FMT_DSD,
            44100,
            0,
            None,
        );
        assert_eq!(ret, averror(34));
    });
    assert!(swrp.is_none());
    assert_eq!(logs.len(), 2);
    assert_eq!(logs[1].1, "Failed to set option\n");
}

#[test]
fn swr_alloc_set_opts2_isf_isr_ranges() {
    // isf/isf share the SAMPLE_FMT range [-1, INT_MAX]; isr the INT range
    // [0, INT_MAX]. The helper always passes isf = DSD (valid), so these
    // are direct-API checks.
    let layout = stereo();
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        let ret = swr_alloc_set_opts2(
            &mut swrp,
            &layout,
            AV_SAMPLE_FMT_S16,
            44100,
            &layout,
            -2,
            44100,
            0,
            None,
        );
        assert_eq!(ret, averror(34));
    });
    assert!(swrp.is_none());
    assert_eq!(
        logs[0].1,
        "Value -2.000000 for parameter 'isf' out of range [-1 - 2.14748e+09]\n"
    );

    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        let ret = swr_alloc_set_opts2(
            &mut swrp,
            &layout,
            AV_SAMPLE_FMT_S16,
            44100,
            &layout,
            AV_SAMPLE_FMT_DSD,
            -5,
            0,
            None,
        );
        assert_eq!(ret, averror(34));
    });
    assert!(swrp.is_none());
    assert_eq!(
        logs[0].1,
        "Value -5.000000 for parameter 'isr' out of range [0 - 2.14748e+09]\n"
    );
}

// ===========================================================================
// model tests: swr_init
// ===========================================================================

#[test]
fn swr_init_layout_dance() {
    let cases: &[(&str, AVChannelLayout, AVChannelLayout, AVChannelLayout)] = &[
        (
            "native",
            stereo(),
            AVChannelLayout::from_mask(0x3).unwrap(),
            AVChannelLayout::from_mask(0x3).unwrap(),
        ),
        (
            "unspec2",
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: 2,
                mask: 0,
                map: Vec::new(),
            },
            AVChannelLayout::from_mask(0x3).unwrap(),
            AVChannelLayout::from_mask(0x3).unwrap(),
        ),
        (
            "unspec15",
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: 15,
                mask: 0,
                map: Vec::new(),
            },
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: 15,
                mask: 0,
                map: Vec::new(),
            },
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: 15,
                mask: 0,
                map: Vec::new(),
            },
        ),
        (
            "custom2",
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_CUSTOM,
                nb_channels: 2,
                mask: 0,
                map: vec![
                    AVChannelCustom { id: 0, name: String::new() },
                    AVChannelCustom { id: 1, name: String::new() },
                ],
            },
            AVChannelLayout {
                order: AV_CHANNEL_ORDER_CUSTOM,
                nb_channels: 2,
                mask: 0,
                map: vec![
                    AVChannelCustom { id: 0, name: String::new() },
                    AVChannelCustom { id: 1, name: String::new() },
                ],
            },
            AVChannelLayout::from_mask(0x3).unwrap(),
        ),
    ];
    for (name, user, in_expect, used_expect) in cases {
        let mut s = init_ctx(
            AV_SAMPLE_FMT_DSD,
            AV_SAMPLE_FMT_FLTP,
            44100,
            44100,
            user,
        );
        let logs = capture_logs(|| {
            assert_eq!(swr_init(&mut s), 0, "case {name}");
        });
        assert_eq!(logs.len(), 1, "case {name}: {logs:?}");
        assert_eq!(s.in_ch_layout, *in_expect, "case {name}");
        assert_eq!(s.out_ch_layout, *in_expect, "case {name}");
        assert_eq!(s.used_ch_layout, *used_expect, "case {name}");
        assert_eq!(s.in_ch_count, user.nb_channels);
        assert_eq!(s.out_ch_count, user.nb_channels);
    }

    // user_used_chlayout valid and equal to the input count: used = it.
    // (stereo: the first 2-channel entry of channel_layout_map, so the
    // out_ch_layout default matches and rematrix stays false.)
    let mut s = swr_alloc();
    s.in_sample_fmt = AV_SAMPLE_FMT_DSD;
    s.out_sample_fmt = AV_SAMPLE_FMT_FLTP;
    s.in_sample_rate = 44100;
    s.out_sample_rate = 44100;
    let unspec2 = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 2,
        mask: 0,
        map: Vec::new(),
    };
    s.user_in_chlayout = unspec2.clone();
    s.user_out_chlayout = unspec2;
    s.user_used_chlayout = AVChannelLayout::from_mask(0x3).unwrap();
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs.len(), 1);
    assert_eq!(s.used_ch_layout, AVChannelLayout::from_mask(0x3).unwrap());
    assert_eq!(s.in_ch_layout, AVChannelLayout::from_mask(0x3).unwrap());
    assert_eq!(s.out_ch_layout, AVChannelLayout::from_mask(0x3).unwrap());
}

#[test]
fn swr_init_rematrix_needed() {
    // in = UNSPEC 15 (no default layout), out = UNSPEC 14: the defaulting
    // dance leaves in UNSPEC with used.nb != out.ch_count. default(14) is
    // 7.1.6 (0x2FE3F) — the first 14-channel entry of channel_layout_map,
    // before 9.1.4 (also 14 channels).
    let mut s = swr_alloc();
    s.in_sample_fmt = AV_SAMPLE_FMT_DSD;
    s.out_sample_fmt = AV_SAMPLE_FMT_FLTP;
    s.in_sample_rate = 44100;
    s.out_sample_rate = 44100;
    s.user_in_chlayout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 15,
        mask: 0,
        map: Vec::new(),
    };
    s.user_out_chlayout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 14,
        mask: 0,
        map: Vec::new(),
    };
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(
        logs,
        vec![(
            AV_LOG_ERROR,
            "Rematrix is needed between 15 channels and 7.1.6 but there is not enough information to do it\n"
                .to_string()
        )]
    );
}

#[test]
fn swr_init_engine_soxr() {
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.engine = SWR_ENGINE_SOXR;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(
        logs,
        vec![(
            AV_LOG_ERROR,
            "Requested resampling engine is unavailable\n".to_string()
        )]
    );
}

#[test]
fn swr_init_dsd_output_rule() {
    // in DSD + out DSD + equal rates + flags 0: allowed.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_DSD,
        2822400,
        2822400,
        &stereo(),
    );
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_S16P))]);
    assert_eq!(s.int_sample_fmt, AV_SAMPLE_FMT_S16P);
    assert!(s.full_convert.is_some());

    // SWR_FLAG_RESAMPLE breaks the rule.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_DSD,
        2822400,
        2822400,
        &stereo(),
    );
    s.flags = SWR_FLAG_RESAMPLE;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(
        logs,
        vec![(
            AV_LOG_ERROR,
            "Conversion to DSD is not supported\n".to_string()
        )]
    );

    // Non-DSD input to DSD output: not supported.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_S16,
        AV_SAMPLE_FMT_DSD,
        44100,
        44100,
        &stereo(),
    );
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(
        logs,
        vec![(
            AV_LOG_ERROR,
            "Conversion to DSD is not supported\n".to_string()
        )]
    );
}

#[test]
fn swr_init_resample_branch_limit() {
    // Differing rates: the resampler is not ported (documented limit). The
    // internal-format DEBUG line is logged before the resample branch.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        48000,
        &stereo(),
    );
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_FLTP))]);
    // SWR_FLAG_RESAMPLE with equal rates: same branch.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.flags = SWR_FLAG_RESAMPLE;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_FLTP))]);
}

#[test]
fn swr_init_rematrix_volume_limit() {
    // rematrix_volume != 1.0 enables rematrix (unported, documented limit).
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.rematrix_volume = 2.0;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert!(logs.is_empty());
    // rematrix_custom: same.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.rematrix_custom = true;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert!(logs.is_empty());
}

#[test]
fn swr_init_firstpts_async() {
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.firstpts_in_samples = 1000;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs.len(), 1);
    // async was 0 and min_compensation FLT_MAX >= FLT_MAX/2 -> async = 1,
    // min_compensation = 0.001; firstpts = outpts = 1000 * 44100.
    assert_eq!(s.async_, 1.0);
    assert_eq!(s.min_compensation, 0.001);
    assert_eq!(s.firstpts, 44_100_000);
    assert_eq!(s.outpts, 44_100_000);
    // max_soft_compensation unchanged (async == 1 <= 1.0001).
    assert_eq!(s.max_soft_compensation, 0.0);

    // async > 1.0001: max_soft_compensation = async / in_rate.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.async_ = 2.0;
    s.firstpts_in_samples = 7;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs.len(), 1);
    assert_eq!(s.max_soft_compensation, (2.0f64 / 44100.0) as f32);
    assert_eq!(s.firstpts, 7 * 44100);

    // first_pts = AV_NOPTS_VALUE (default): firstpts reset, async untouched.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    s.async_ = 2.0;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs.len(), 1);
    assert_eq!(s.firstpts, AV_NOPTS_VALUE);
    assert_eq!(s.async_, 2.0);
    assert_eq!(s.max_soft_compensation, (2.0f64 / 44100.0) as f32);
}

#[test]
fn swr_is_initialized_lifecycle() {
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    assert!(!swr_is_initialized(&s));
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs.len(), 1);
    assert!(swr_is_initialized(&s));
    assert_eq!(s.in_buffer_ch_count, 2);
    swr_close(&mut s);
    assert!(!swr_is_initialized(&s));
    // clear_context leaves in_ch_count/out_ch_count/rematrix intact (C).
    assert_eq!(s.in_ch_count, 2);
    assert_eq!(s.out_ch_count, 2);
    assert!(!s.rematrix);
    // swr_free NULLs the pointer.
    let mut swrp: Option<SwrContext> = Some(s);
    swr_free(&mut swrp);
    assert!(swrp.is_none());
}

#[test]
fn swr_init_internal_fmt_selection() {
    let layout = stereo();
    // (in, out, expected int fmt)
    let cases: &[(i32, i32, i32)] = &[
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P),
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16P),
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P),
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP),
        (AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLTP),
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP),
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P),
        (AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S32P),
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_DBLP),
        (AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_S16P),
        (AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP),
        (AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLTP),
        // S16 -> DBL: the 4th selection branch (bytes(in) <= 2, same rate)
        // wins over the bytes(in) <= 4 fallback.
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S16P),
    ];
    for &(in_fmt, out_fmt, expect) in cases {
        let mut s = init_ctx(in_fmt, out_fmt, 44100, 44100, &layout);
        let logs = capture_logs(|| {
            assert_eq!(swr_init(&mut s), 0, "in {in_fmt} out {out_fmt}");
        });
        assert_eq!(s.int_sample_fmt, expect, "in {in_fmt} out {out_fmt}");
        assert_eq!(
            logs,
            vec![(AV_LOG_DEBUG, using_fmt_line(expect))],
            "in {in_fmt} out {out_fmt}"
        );
    }

    // user_int_sample_fmt (tsf) set: selection skipped.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &layout,
    );
    s.user_int_sample_fmt = AV_SAMPLE_FMT_S16P;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(s.int_sample_fmt, AV_SAMPLE_FMT_S16P);
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_S16P))]);

    // user_int_sample_fmt invalid: "(null)" DEBUG + ERROR (C %s of NULL).
    let mut s = init_ctx(
        AV_SAMPLE_FMT_DSD,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &layout,
    );
    s.user_int_sample_fmt = 99;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(
        logs,
        vec![
            (AV_LOG_DEBUG, "Using (null) internally between filters\n".to_string()),
            (
                AV_LOG_ERROR,
                "Requested sample format (null) is not supported internally, s16p/s32p/s64p/fltp/dblp are supported\n"
                    .to_string()
            ),
        ]
    );
}

#[test]
fn swr_init_dither_method_range() {
    // dither.method is copied from user_dither_method by swr_init; values in
    // (TRIANGULAR_HIGHPASS, NS] -> EINVAL via the fail label (swr_close
    // runs: in_buffer_ch_count reset). NS_LIPSHITZ (65) is above NS (64)
    // and therefore allowed by the C check.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_S16,
        AV_SAMPLE_FMT_S16,
        44100,
        44100,
        &stereo(),
    );
    s.user_dither_method = SWR_DITHER_NS;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    // The internal-format DEBUG line precedes the dither error.
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_S16P))]);
    assert_eq!(s.in_buffer_ch_count, 0, "fail label ran swr_close");
    // method == TRIANGULAR_HIGHPASS is allowed (scale 0 -> method 0).
    let mut s = init_ctx(
        AV_SAMPLE_FMT_S16,
        AV_SAMPLE_FMT_S16,
        44100,
        44100,
        &stereo(),
    );
    s.user_dither_method = SWR_DITHER_TRIANGULAR_HIGHPASS;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_S16P))]);
    assert_eq!(s.dither_method, SWR_DITHER_NONE);
    // NS_LIPSHITZ (65) passes the range check; scale 0 resets method.
    let mut s = init_ctx(
        AV_SAMPLE_FMT_S16,
        AV_SAMPLE_FMT_S16,
        44100,
        44100,
        &stereo(),
    );
    s.user_dither_method = SWR_DITHER_NS_LIPSHITZ;
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), 0);
    });
    assert_eq!(logs, vec![(AV_LOG_DEBUG, using_fmt_line(AV_SAMPLE_FMT_S16P))]);
    assert_eq!(s.dither_method, SWR_DITHER_NONE);
}

#[test]
fn swr_init_input_fmt_invalid() {
    let mut s = init_ctx(
        AV_SAMPLE_FMT_NB,
        AV_SAMPLE_FMT_FLTP,
        44100,
        44100,
        &stereo(),
    );
    let logs = capture_logs(|| {
        assert_eq!(swr_init(&mut s), averror(22));
    });
    assert_eq!(
        logs,
        vec![(
            AV_LOG_ERROR,
            "Requested input sample format 13 is invalid\n".to_string()
        )]
    );
}

// ===========================================================================
// live ffmpeg 9.1 oracle
// ===========================================================================

/// Decode the real DSF fixture with system ffmpeg: the deprecation warning
/// must appear exactly once with the exact text, and the input stream must
/// report the DSD decoder with `fltp` (the decoder's `sample_fmt`, i.e.
/// `ff_dsd_to_pcm_init` was called).
#[test]
fn oracle_ffmpeg_dsf_deprecation_warning() {
    let Some(ff) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let dir = temp_dir("dsf");
    let dsf = dir.join("dsf_mono_lsb.dsf");
    std::fs::write(&dsf, hex_bytes(DSF_MONO_LSB)).unwrap();
    let out = Command::new(ff)
        .args(["-hide_banner", "-i"])
        .arg(&dsf)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "ffmpeg failed:\n{stderr}");

    let count = stderr
        .matches("Converting DSD to PCM in the decoder is deprecated")
        .count();
    assert_eq!(count, 1, "warning count:\n{stderr}");
    let line = stderr
        .lines()
        .find(|l| l.contains("Converting DSD to PCM"))
        .expect("warning line");
    // Strip the "[dsd_lsbf_planar @ 0x...] " log prefix.
    let msg = line.split_once("] ").map_or(line, |(_, m)| m);
    assert_eq!(format!("{msg}\n"), DSD_WARNING, "warning text");
    // The decoder reports fltp (out_sample_fmt = AV_SAMPLE_FMT_FLTP).
    assert!(
        stderr.contains("dsd_lsbf_planar, 705600 Hz, mono, fltp"),
        "stream line:\n{stderr}"
    );

    // Model cross-check: the ported helper produces the same configuration
    // the ffmpeg decoder used (mono, 705600 Hz, DSD -> FLTP).
    let mono = AVChannelLayout::from_mask(0x4).unwrap();
    let avctx = dsd_ctx(&mono, 705600, AV_SAMPLE_FMT_FLTP);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), 0);
    });
    assert_eq!(logs.len(), 2);
    let swr = swrp.unwrap();
    assert_eq!(swr.out_sample_fmt, AV_SAMPLE_FMT_FLTP);
    assert_eq!(swr.out_sample_rate, 705600);
    assert_eq!(swr.user_out_chlayout.nb_channels, 1);
    assert_eq!(swr.in_sample_fmt, AV_SAMPLE_FMT_DSD);
}

/// Raw u8 DSD payload through the dsd_msbf decoder: the warning appears by
/// default and is suppressed by `-request_sample_fmt dsd` (raw passthrough,
/// the decoder then reports `dsd`).
#[test]
fn oracle_ffmpeg_raw_u8_warning_and_passthrough() {
    let Some(ff) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let dir = temp_dir("u8");
    let raw = dir.join("raw.dsd");
    std::fs::write(&raw, hex_bytes(RAW_U8)).unwrap();
    let input = ["-hide_banner", "-f", "u8", "-ar", "2822400", "-ac", "2", "-c:a", "dsd_msbf"];
    let out = Command::new(&ff)
        .args(input)
        .arg("-i")
        .arg(&raw)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "ffmpeg failed:\n{stderr}");
    let count = stderr
        .matches("Converting DSD to PCM in the decoder is deprecated")
        .count();
    assert_eq!(count, 1, "warning count:\n{stderr}");
    assert!(
        stderr.contains("dsd_msbf, 2822400 Hz, stereo, fltp"),
        "stream line:\n{stderr}"
    );

    let out = Command::new(&ff)
        .args(input)
        .arg("-request_sample_fmt")
        .arg("dsd")
        .arg("-i")
        .arg(&raw)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "ffmpeg failed:\n{stderr}");
    let count = stderr
        .matches("Converting DSD to PCM in the decoder is deprecated")
        .count();
    assert_eq!(count, 0, "passthrough must not warn:\n{stderr}");
    assert!(
        stderr.contains("dsd_msbf, 2822400 Hz, stereo, dsd"),
        "stream line:\n{stderr}"
    );

    // Model cross-check: stereo 2822400 DSD -> FLTP (the default path).
    let avctx = dsd_ctx(&stereo(), 2822400, AV_SAMPLE_FMT_FLTP);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), 0);
    });
    assert_eq!(logs.len(), 2);
    let swr = swrp.unwrap();
    assert_eq!(swr.out_sample_fmt, AV_SAMPLE_FMT_FLTP);
    assert_eq!(swr.out_sample_rate, 2822400);
    assert_eq!(swr.user_out_chlayout.nb_channels, 2);
    // ... and DSD -> DSD (the -request_sample_fmt dsd path never calls the
    // helper; the model still configures cleanly).
    let avctx = dsd_ctx(&stereo(), 2822400, AV_SAMPLE_FMT_DSD);
    let mut swrp: Option<SwrContext> = None;
    let logs = capture_logs(|| {
        assert_eq!(ff_dsd_to_pcm_init(&avctx, &mut swrp), 0);
    });
    assert_eq!(logs.len(), 2);
    let swr = swrp.unwrap();
    assert_eq!(swr.out_sample_fmt, AV_SAMPLE_FMT_DSD);
    assert_eq!(swr.int_sample_fmt, AV_SAMPLE_FMT_S16P);
    assert!(swr.full_convert.is_some());
}

/// The DSF fixture must also decode warning-free with `-request_sample_fmt
/// dsd` (raw passthrough).
#[test]
fn oracle_ffmpeg_dsf_passthrough() {
    let Some(ff) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let dir = temp_dir("dsf2");
    let dsf = dir.join("dsf_mono_lsb.dsf");
    std::fs::write(&dsf, hex_bytes(DSF_MONO_LSB)).unwrap();
    let out = Command::new(ff)
        .args(["-hide_banner", "-request_sample_fmt", "dsd", "-i"])
        .arg(&dsf)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "ffmpeg failed:\n{stderr}");
    let count = stderr
        .matches("Converting DSD to PCM in the decoder is deprecated")
        .count();
    assert_eq!(count, 0, "passthrough must not warn:\n{stderr}");
    assert!(
        stderr.contains("dsd_lsbf_planar, 705600 Hz, mono, dsd"),
        "stream line:\n{stderr}"
    );
}
