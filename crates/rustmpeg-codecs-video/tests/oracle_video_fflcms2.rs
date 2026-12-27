//! Oracle tests for `libavcodec/fflcms2.c` (FFmpeg release/9.1).
//!
//! The upstream file is a thin wrapper around LittleCMS 2 (lcms2).  The
//! fixtures here were produced by compiling the *real* `fflcms2.c`
//! (release/9.1) against the *real* lcms2 2.18 and the *real* FFmpeg 9.1
//! `libavutil` (Gyan shared build, libavutil 61.19.100) with MSYS2 gcc 16.2
//! UCRT64, then dumping:
//!
//! * `GEN`  — the exact ICC profile bytes emitted by
//!            `ff_icc_profile_generate` + `ff_icc_profile_attach` for every
//!            valid (primaries, transfer) combination (132 profiles).
//! * `PRIM` — the 8 rationals returned by `ff_icc_profile_read_primaries`.
//! * `DETECT` — the transfer characteristic returned by
//!            `ff_icc_profile_detect_transfer`.
//! * `SANZ` — the white point written by `ff_icc_profile_sanitize`.
//! * `ERR`  — the exact `AVERROR` return codes of the error paths.
//! * `CURVE16` / `CURVEF` — the tone-curve tables / float evaluations.
//!
//! The ICC header carries a 12-byte creation date/time at offset 24 which
//! lcms2 fills from the current UTC time; it is non-deterministic, so both
//! the fixtures and the generated profiles have that field zeroed before
//! comparison (everything else is byte-exact).
//!
//! No ffmpeg binary is needed at test time.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
#![allow(clippy::doc_markdown, clippy::trivially_copy_pass_by_ref)]

use rustmpeg_codecs_video::fflcms2::{
    cms_build_gamma, cms_build_parametric_tone_curve, cms_eval_tone_curve_16,
    cms_eval_tone_curve_float, cms_open_profile_from_mem, cms_set_header_rendering_intent,
    cms_set_profile_version, cms_write_tag, ff_icc_context_init, ff_icc_context_uninit,
    ff_icc_profile_attach, ff_icc_profile_detect_transfer, ff_icc_profile_generate,
    ff_icc_profile_read_primaries, ff_icc_profile_sanitize, CmsProfile, CmsToneCurve, FFIccContext,
    TagValue,
};
use rustmpeg_util::csp::{AVColorPrimariesDesc, AVCOL_TRC_UNSPECIFIED};
use rustmpeg_util::frame::AVFrame;

const SIG_WTPT: u32 = 0x7774_7074;

fn data_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fflcms2")
}

fn load_hex(name: &str) -> Vec<u8> {
    let s = std::fs::read_to_string(data_dir().join(name)).unwrap();
    let s: String = s.chars().filter(char::is_ascii_hexdigit).collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

/// Zero the non-deterministic 12-byte creation date/time at offset 24.
fn mask_date(b: &mut [u8]) {
    b[24..36].fill(0);
}

struct Expected {
    pri: i32,
    trc: i32,
    prim_ret: i32,
    /// r.x, r.y, g.x, g.y, b.x, b.y, wp.x, wp.y as (num, den) pairs.
    prim: [i32; 16],
    detect_ret: i32,
    detect_trc: i32,
}

fn load_expected() -> Vec<Expected> {
    let txt = std::fs::read_to_string(data_dir().join("expected.txt")).unwrap();
    let mut out = Vec::new();
    for line in txt.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: Vec<i32> = line.split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(v.len(), 21, "bad expected line: {line}");
        let mut prim = [0i32; 16];
        prim.copy_from_slice(&v[3..19]);
        out.push(Expected {
            pri: v[0],
            trc: v[1],
            prim_ret: v[2],
            prim,
            detect_ret: v[19],
            detect_trc: v[20],
        });
    }
    out
}

const VALID_PRIM: [i32; 11] = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22];
const VALID_TRC: [i32; 12] = [1, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 17];

fn gen_fixture(pri: i32, trc: i32) -> Vec<u8> {
    load_hex(&format!("gen_pri{pri:02}_trc{trc:02}.hex"))
}

/// Generate + attach a profile and return the side-data bytes.
fn generate_attach(ctx: &mut FFIccContext, pri: i32, trc: i32) -> (i32, Vec<u8>) {
    let mut profile: Option<CmsProfile> = None;
    let ret = ff_icc_profile_generate(ctx, pri, trc, &mut profile);
    assert_eq!(ret, 0, "generate pri={pri} trc={trc}");
    let profile = profile.expect("profile");
    let mut frame = AVFrame::default();
    let aret = ff_icc_profile_attach(ctx, &profile, &mut frame);
    assert_eq!(aret, 0, "attach pri={pri} trc={trc}");
    let sd = frame
        .side_data
        .iter()
        .find(|s| s.type_ == rustmpeg_util::codec_par::AV_PKT_DATA_ICC_PROFILE)
        .expect("icc side data");
    (aret, sd.data().to_vec())
}

#[test]
fn generate_attach_all_combos_byte_exact() {
    let mut ctx = FFIccContext::default();
    assert_eq!(ff_icc_context_init(&mut ctx, None), 0);
    for &pri in &VALID_PRIM {
        for &trc in &VALID_TRC {
            let (_, mut got) = generate_attach(&mut ctx, pri, trc);
            let mut want = gen_fixture(pri, trc);
            assert_eq!(got.len(), want.len(), "pri={pri} trc={trc} size");
            mask_date(&mut got);
            mask_date(&mut want);
            assert_eq!(got, want, "pri={pri} trc={trc} icc bytes");
        }
    }
    ff_icc_context_uninit(&mut ctx);
}

#[test]
fn read_primaries_all_combos_match_oracle() {
    let mut ctx = FFIccContext::default();
    assert_eq!(ff_icc_context_init(&mut ctx, None), 0);
    for e in load_expected() {
        let bytes = gen_fixture(e.pri, e.trc);
        let profile = cms_open_profile_from_mem(&bytes).expect("open profile");
        let mut desc = AVColorPrimariesDesc::default();
        let ret = ff_icc_profile_read_primaries(&mut ctx, &profile, &mut desc);
        assert_eq!(ret, e.prim_ret, "pri={} trc={} read_primaries ret", e.pri, e.trc);
        let got = [
            desc.prim.r.x.num, desc.prim.r.x.den, desc.prim.r.y.num, desc.prim.r.y.den,
            desc.prim.g.x.num, desc.prim.g.x.den, desc.prim.g.y.num, desc.prim.g.y.den,
            desc.prim.b.x.num, desc.prim.b.x.den, desc.prim.b.y.num, desc.prim.b.y.den,
            desc.wp.x.num, desc.wp.x.den, desc.wp.y.num, desc.wp.y.den,
        ];
        assert_eq!(got, e.prim, "pri={} trc={} read_primaries", e.pri, e.trc);
    }
    ff_icc_context_uninit(&mut ctx);
}

#[test]
fn detect_transfer_all_combos_match_oracle() {
    let mut ctx = FFIccContext::default();
    assert_eq!(ff_icc_context_init(&mut ctx, None), 0);
    for e in load_expected() {
        let bytes = gen_fixture(e.pri, e.trc);
        let profile = cms_open_profile_from_mem(&bytes).expect("open profile");
        let mut trc = -12345i32;
        let ret = ff_icc_profile_detect_transfer(&mut ctx, &profile, &mut trc);
        assert_eq!(ret, e.detect_ret, "pri={} trc={} detect ret", e.pri, e.trc);
        assert_eq!(trc, e.detect_trc, "pri={} trc={} detect_transfer", e.pri, e.trc);
    }
    ff_icc_context_uninit(&mut ctx);
}

/// `ff_icc_profile_sanitize` on a v4 colorimetric profile with a D65 white
/// point must rewrite it to the D50-scaled white point (oracle `SANZ`).
#[test]
fn sanitize_fixes_broken_v4_white_point() {
    let mut ctx = FFIccContext::default();
    assert_eq!(ff_icc_context_init(&mut ctx, None), 0);

    let mut profile: Option<CmsProfile> = None;
    assert_eq!(ff_icc_profile_generate(&mut ctx, 1, 1, &mut profile), 0);
    let mut profile = profile.unwrap();
    // Make it v4.3 + relative colorimetric with a wrong (D65) white point.
    cms_set_profile_version(&mut profile, 4.3);
    cms_set_header_rendering_intent(&mut profile, 1);
    cms_write_tag(&mut profile, SIG_WTPT, TagValue::Xyz([0.95047, 1.0, 1.08883]));

    assert_eq!(ff_icc_profile_sanitize(&mut ctx, &mut profile), 0);
    let wp = match rustmpeg_codecs_video::fflcms2::cms_read_tag(&profile, SIG_WTPT) {
        Some(TagValue::Xyz(x)) => x,
        _ => panic!("wtpt"),
    };
    let want = [0.96429567642956759, 1.0, 0.82510460251046025];
    for i in 0..3 {
        assert!((wp[i] - want[i]).abs() < 1e-15, "wp[{i}] = {} want {}", wp[i], want[i]);
    }

    ff_icc_context_uninit(&mut ctx);
}

#[test]
fn error_returns_match_c() {
    let mut ctx = FFIccContext::default();
    assert_eq!(ff_icc_context_init(&mut ctx, None), 0);
    let mut profile: Option<CmsProfile> = None;

    // invalid primaries
    assert_eq!(ff_icc_profile_generate(&mut ctx, 2, 1, &mut profile), -1094995529); // AVERROR_INVALIDDATA
    assert_eq!(ff_icc_profile_generate(&mut ctx, 23, 1, &mut profile), -1094995529);
    assert_eq!(ff_icc_profile_generate(&mut ctx, -1, 1, &mut profile), -1094995529);
    // invalid trc
    assert_eq!(ff_icc_profile_generate(&mut ctx, 1, 2, &mut profile), -1094995529);
    assert_eq!(ff_icc_profile_generate(&mut ctx, 1, 11, &mut profile), -1163346256); // AVERROR_PATCHWELCOME
    assert_eq!(ff_icc_profile_generate(&mut ctx, 1, 16, &mut profile), -1163346256);
    assert_eq!(ff_icc_profile_generate(&mut ctx, 1, 256, &mut profile), -1163346256);
    assert_eq!(ff_icc_profile_generate(&mut ctx, 1, 0, &mut profile), -1094995529);
    // A profile opened from garbage is rejected.
    assert!(cms_open_profile_from_mem(&[0u8; 64]).is_none());
    ff_icc_context_uninit(&mut ctx);
}

/// Rebuild the tone curve for a transfer characteristic exactly like
/// `get_curve` does.
fn curve_for_trc(trc: i32) -> Option<CmsToneCurve> {
    match trc {
        8 => cms_build_gamma(1.0),
        4 => cms_build_gamma(2.2),
        5 => cms_build_gamma(2.8),
        1 | 6 | 14 | 15 => cms_build_parametric_tone_curve(
            4,
            &[
                1.0 / 0.45,
                1.0 / 1.099296826809442,
                1.0 - 1.0 / 1.099296826809442,
                1.0 / 4.5,
                4.5 * 0.018053968510807,
            ],
        ),
        7 => cms_build_parametric_tone_curve(
            4,
            &[
                1.0 / 0.45,
                1.0 / 1.1115,
                1.0 - 1.0 / 1.1115,
                1.0 / 4.0,
                4.0 * 0.0228,
            ],
        ),
        9 => cms_build_parametric_tone_curve(8, &[1.0, 10.0, 2.0, -1.0, 0.0]),
        10 => cms_build_parametric_tone_curve(8, &[1.0, 10.0, 2.5, -1.0, 0.0]),
        13 => cms_build_parametric_tone_curve(
            4,
            &[
                2.4,
                1.0 / 1.055,
                1.0 - 1.0 / 1.055,
                1.0 / 12.92,
                12.92 * 0.0031308,
            ],
        ),
        17 => cms_build_parametric_tone_curve(2, &[2.6, (52.37 / 48.0f64).powf(1.0 / 2.6), 0.0]),
        _ => None,
    }
}

/// `CURVE16` / `CURVEF` oracle: the 16-bit table and the float evaluation of
/// every transfer curve.
#[test]
fn tone_curve_eval_matches_oracle() {
    let txt = std::fs::read_to_string(data_dir().join("curves.txt")).unwrap();
    let mut lines = txt
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let mut n = 0;
    while let Some(header) = lines.next() {
        let mut it = header.split_whitespace();
        let name = it.next().unwrap();
        let entries: usize = it.next().unwrap().parse().unwrap();
        let c16: Vec<u16> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .skip(1)
            .map(|x| x.parse().unwrap())
            .collect();
        let cf: Vec<u64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .skip(1)
            .map(|x| u64::from_str_radix(x, 16).unwrap())
            .collect();
        assert_eq!(c16.len(), 256, "{name} curve16 len");
        assert_eq!(cf.len(), 65, "{name} curvef len");
        let trc: i32 = name[3..].parse().unwrap();
        let curve = curve_for_trc(trc).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(curve.estimated_table_entries() as usize, entries, "{name} nentries");
        for i in 0..256 {
            let got = cms_eval_tone_curve_16(&curve, (i as u16) * 257);
            assert_eq!(got, c16[i], "{name} CURVE16 i={i}");
        }
        for i in 0..65 {
            let x = i as f32 / 64.0;
            let got = cms_eval_tone_curve_float(&curve, x);
            let want = f64::from_bits(cf[i]) as f32;
            assert_eq!(got.to_bits(), want.to_bits(), "{name} CURVEF i={i}");
        }
        n += 1;
    }
    assert_eq!(n, 12, "curve count");
}
