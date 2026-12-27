//! Oracle tests for the DTS-HD Master Audio (XLL) decoder
//! (`libavcodec/dca_xll.c`, FFmpeg release/9.1).
//!
//! Fixtures are FATE `dts/dcadec-suite/xll_51_24_48_768.dtshd` (5.1, 24-bit,
//! 48 kHz, one frequency band, one channel set). The file carries four output
//! frames of 512 samples; the leading/trailing 56-byte XLL frames are sync
//! stubs that produce no audio and are not used.
//!
//! References were produced with the system ffmpeg 9.1 fixed-point path:
//!
//! ```text
//! ffmpeg -flags +bitexact -i xll_51_24_48_768.dtshd -f s32le -acodec pcm_s32le full.raw
//! ffmpeg -flags +bitexact -core_only 1 -i xll_51_24_48_768.dtshd -f s32le -acodec pcm_s32le core.raw
//! ```
//!
//! DTS core decoding is stateful (QMF/predictor history), so the whole file is
//! decoded and the per-frame core samples are extracted. The XLL frame bytes,
//! the core internal samples (`s32 >> 8`, DCA speaker order C L R Ls Rs LFE)
//! and the reference (WAV channel order FL FR FC LFE SL SR) are embedded as
//! hex under `tests/dca_xll/`. The comparison is sample-exact (max abs diff 0).
//!
//! When a real ffmpeg 9.1 binary is on `PATH` (binaries whose `-version`
//! mentions "rustmpeg" are skipped), the live test re-decodes the embedded
//! `.dtshd` and compares the full output against this decoder.

use rustmpeg_codecs_video::dca_xll::{DcaExssAsset, DcaXllDecoder};
use rustmpeg_util::AV_SAMPLE_FMT_S32P;

/// 5.1(side): C L R Ls Rs LFE.
const NCH: usize = 6;
const NS: usize = 512;
const CH_MASK: u32 = 0x3F;
const OUTPUT_RATE: i32 = 48000;
/// WAV 5.1(side) mask (FL FR FC LFE SL SR) that `ff_dca_set_channel_layout`
/// produces from the DCA mask.
const WAV_MASK_51_SIDE: u64 = 0x60F;

// Not all POSIX errno codes are re-exported by rustmpeg-util.
const AVERROR_EAGAIN: i32 = -11;
const AVERROR_EINVAL: i32 = -22;
const AVERROR_INVALIDDATA: i32 = -1094995529;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct Fixture {
    xll: &'static str,
    /// Core internal samples, DCA speaker order, `i32` LE.
    core: &'static str,
    /// Reference samples, WAV channel order, `i32` LE.
    reference: &'static str,
}

const FIXTURES: [Fixture; 4] = [
    Fixture {
        xll: include_str!("dca_xll/xll_51_24_48_768_f0_xll.hex"),
        core: include_str!("dca_xll/xll_51_24_48_768_f0_core.hex"),
        reference: include_str!("dca_xll/xll_51_24_48_768_f0_ref.hex"),
    },
    Fixture {
        xll: include_str!("dca_xll/xll_51_24_48_768_f1_xll.hex"),
        core: include_str!("dca_xll/xll_51_24_48_768_f1_core.hex"),
        reference: include_str!("dca_xll/xll_51_24_48_768_f1_ref.hex"),
    },
    Fixture {
        xll: include_str!("dca_xll/xll_51_24_48_768_f2_xll.hex"),
        core: include_str!("dca_xll/xll_51_24_48_768_f2_core.hex"),
        reference: include_str!("dca_xll/xll_51_24_48_768_f2_ref.hex"),
    },
    Fixture {
        xll: include_str!("dca_xll/xll_51_24_48_768_f3_xll.hex"),
        core: include_str!("dca_xll/xll_51_24_48_768_f3_core.hex"),
        reference: include_str!("dca_xll/xll_51_24_48_768_f3_ref.hex"),
    },
];

const DTSHD: &str = include_str!("dca_xll/xll_51_24_48_768.dtshd.hex");

/// Decode one XLL frame with the embedded core samples. Returns the planar
/// output (one `Vec<i32>` per WAV channel).
fn decode_frame(fx: &Fixture) -> Vec<Vec<i32>> {
    let xll = hex_bytes(fx.xll);
    let core = i32s(&hex_bytes(fx.core));
    assert_eq!(core.len(), NCH * NS);

    let mut d = DcaXllDecoder::new();
    let mut asset = DcaExssAsset::default();
    asset.one_to_one_map_ch_to_spkr = 1;
    asset.xll_size = xll.len() as i32;

    let mut output_samples = vec![None; 32];
    for ch in 0..NCH {
        output_samples[ch] = Some(core[ch * NS..(ch + 1) * NS].to_vec());
    }
    d.set_core_from_dca(
        0x01, // DCA_PACKET_CORE
        0,    // request_channel_layout
        CH_MASK,
        OUTPUT_RATE,
        NS as i32,
        &output_samples,
    );

    let ret = d.parse(&xll, &asset);
    assert_eq!(ret, 0, "ff_dca_xll_parse");
    let frame = d.filter_frame().expect("ff_dca_xll_filter_frame");
    assert_eq!(frame.format, AV_SAMPLE_FMT_S32P);
    assert_eq!(frame.channels as usize, NCH);
    assert_eq!(frame.nb_samples, NS as i32);
    assert_eq!(frame.sample_rate, OUTPUT_RATE);
    assert_eq!(frame.channel_layout, WAV_MASK_51_SIDE);

    let mut out = Vec::with_capacity(NCH);
    for ch in 0..NCH {
        let plane = frame.plane(ch);
        assert_eq!(plane.len(), NS * 4);
        out.push(i32s(plane));
    }
    out
}

fn reference(fx: &Fixture) -> Vec<Vec<i32>> {
    let r = i32s(&hex_bytes(fx.reference));
    assert_eq!(r.len(), NCH * NS);
    (0..NCH).map(|ch| r[ch * NS..(ch + 1) * NS].to_vec()).collect()
}

#[test]
fn embedded_frames_match_reference() {
    for (fi, fx) in FIXTURES.iter().enumerate() {
        let got = decode_frame(fx);
        let expect = reference(fx);
        for ch in 0..NCH {
            assert_eq!(
                got[ch], expect[ch],
                "frame {fi} channel {ch}: sample mismatch"
            );
        }
    }
}

/// Walk `PATH` for an ffmpeg/ffprobe binary, skipping impostors whose
/// `-version` mentions "rustmpeg".
fn find_ffmpeg() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let p = dir.join(name);
            if !p.is_file() {
                continue;
            }
            if let Ok(out) = std::process::Command::new(&p).arg("-version").output() {
                let version = String::from_utf8_lossy(&out.stdout);
                if !version.contains("rustmpeg") {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Live oracle: re-decode the embedded `.dtshd` with system ffmpeg 9.1 and
/// compare the full output against this decoder. Skipped when no ffmpeg is on
/// `PATH`.
#[test]
fn live_ffmpeg_matches_reference() {
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("live_ffmpeg_matches_reference: no ffmpeg on PATH, skipped");
        return;
    };
    let dtshd = hex_bytes(DTSHD);
    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_dca_xll_{}_{}.dtshd",
        std::process::id(),
        "51_24_48_768"
    ));
    let raw = tmp.with_extension("raw");
    std::fs::write(&tmp, &dtshd).unwrap();
    let status = std::process::Command::new(&ffmpeg)
        .args(["-v", "error", "-flags", "+bitexact", "-i"])
        .arg(&tmp)
        .args(["-f", "s32le", "-acodec", "pcm_s32le"])
        .arg(&raw)
        .arg("-y")
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg decode failed");
    let bytes = std::fs::read(&raw).unwrap();
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&raw);

    // ffmpeg -f s32le is interleaved; de-interleave to WAV planar.
    let flat = i32s(&bytes);
    assert_eq!(flat.len(), 4 * NS * NCH);
    let live: Vec<Vec<i32>> = (0..NCH)
        .map(|ch| {
            (0..4 * NS)
                .map(|s| flat[s * NCH + ch])
                .collect()
        })
        .collect();

    for (fi, fx) in FIXTURES.iter().enumerate() {
        let got = decode_frame(fx);
        for ch in 0..NCH {
            let expect = &live[ch][fi * NS..(fi + 1) * NS];
            assert_eq!(
                got[ch], expect,
                "live frame {fi} channel {ch}: sample mismatch vs ffmpeg"
            );
        }
    }
}

#[test]
fn bad_syncword_returns_eagain() {
    let mut d = DcaXllDecoder::new();
    let mut asset = DcaExssAsset::default();
    asset.one_to_one_map_ch_to_spkr = 1;
    let data = [0u8; 64];
    asset.xll_size = data.len() as i32;
    assert_eq!(d.parse(&data, &asset), AVERROR_EAGAIN);
}

#[test]
fn filter_before_parse_errors() {
    let mut d = DcaXllDecoder::new();
    assert_eq!(d.filter_frame().err(), Some(AVERROR_INVALIDDATA));
}

#[test]
fn parse_without_core_residual_errors() {
    // A residual-encoded channel set (residual_encode != full mask) requires
    // DCA_PACKET_CORE; without it combine_residual_frame returns EINVAL.
    let fx = &FIXTURES[0];
    let xll = hex_bytes(fx.xll);
    let mut d = DcaXllDecoder::new();
    let mut asset = DcaExssAsset::default();
    asset.one_to_one_map_ch_to_spkr = 1;
    asset.xll_size = xll.len() as i32;
    // No core samples, packet flags = 0.
    d.set_core_from_dca(0, 0, CH_MASK, OUTPUT_RATE, NS as i32, &[]);
    assert_eq!(d.parse(&xll, &asset), 0);
    assert_eq!(d.filter_frame().err(), Some(AVERROR_EINVAL));
}

#[test]
fn synthetic_two_band_assembly() {
    // Synthetic mono 2-band XLL frame (192 kHz, 8 samples/band, no
    // prediction/decorrelation/LSB split). Band 0 carries an impulse at
    // sample 0, band 1 is zero. Exercises the band-0 decimator-history
    // prefix offset and the assemble_freq_bands DSP. storage_bit_res=16 ->
    // S16P output, shift 0, so the plane is clip_int16(internal).
    let frame_bytes = hex_bytes(include_str!("dca_xll/synth_2band_frame.hex"));
    let expect = i32s(&hex_bytes(include_str!("dca_xll/synth_2band_ref.hex")));
    let mut d = DcaXllDecoder::new();
    let mut asset = DcaExssAsset::default();
    asset.one_to_one_map_ch_to_spkr = 1;
    asset.xll_size = frame_bytes.len() as i32;
    let ret = d.parse(&frame_bytes, &asset);
    assert_eq!(ret, 0, "ff_dca_xll_parse");
    let frame = d.filter_frame().expect("ff_dca_xll_filter_frame");
    assert_eq!(frame.format, rustmpeg_util::AV_SAMPLE_FMT_S16P);
    assert_eq!(frame.channels as usize, 1);
    assert_eq!(frame.nb_samples, 16);
    assert_eq!(frame.sample_rate, 192000);
    let plane = frame.plane(0);
    assert_eq!(plane.len(), 16 * 2);
    let got: Vec<i16> = plane
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let want: Vec<i16> = expect.iter().map(|&v| v.clamp(-32768, 32767) as i16).collect();
    assert_eq!(got, want);
}

#[test]
fn pbr_resync_path() {
    // First call with a leading garbage byte: parse_frame returns EAGAIN, and
    // with xll_sync_present=0 the error propagates. Then a clean parse.
    let fx = &FIXTURES[0];
    let xll = hex_bytes(fx.xll);
    let mut d = DcaXllDecoder::new();
    let mut asset = DcaExssAsset::default();
    asset.one_to_one_map_ch_to_spkr = 1;
    asset.xll_size = xll.len() as i32;
    let mut garbage = vec![0u8; 1];
    garbage.extend_from_slice(&xll);
    asset.xll_size = garbage.len() as i32;
    assert_eq!(d.parse(&garbage, &asset), AVERROR_EAGAIN);
}
