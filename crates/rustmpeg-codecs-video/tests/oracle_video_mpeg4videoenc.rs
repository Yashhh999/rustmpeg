//! Oracle test for the MPEG-4 Part 2 encoder layer — the
//! `rustmpeg_codecs_video::mpeg4videoenc` port of FFmpeg release/9.1
//! `libavcodec/mpeg4videoenc.c`.
//!
//! # Fixtures (embedded as hex, no ffmpeg needed at test time)
//!
//! * `tables_c.hex` — the unified DC / run-level / fcode tables dumped from
//!   the **actual FFmpeg release/9.1 C source** compiled with gcc:
//!   `init_uni_dc_tab()`, `init_uni_mpeg4_rl_tab()` and the `fcode_tab` loop
//!   were copied verbatim from `mpeg4videoenc.c` into a standalone C program
//!   together with the table data from `mpeg4data.h` / `h263data.c`, compiled
//!   with `gcc -O2` and run.  This is the strongest possible oracle for the
//!   table-initialisation code: it is upstream C, not a reimplementation.
//! * `<config>_extra.hex` — extradata (VOS + VO + VOL) produced by system
//!   ffmpeg 9.1 (Gyan 9.1-full_build, libavcodec 63.24.100), `mpeg4` encoder,
//!   `-threads 1 -flags +global_header+bitexact`, 64x48 `testsrc`, 1 frame,
//!   extracted with `ffprobe -show_data`.
//! * `<config>_raw.hex` — the raw `.m4v` elementary-stream prefix (VOS+VO+VOL
//!   + GOP + VOP) from the same encoder (`-f m4v`, no global header).
//!
//! `-threads 1` is used because ffmpeg's default slice threading sets
//! `rtp_mode = 1` (mpegvideo_enc.c:1050), which would flip the VOL
//! `resync_marker_disable` bit.
//!
//! # Live oracle
//!
//! `live_ffmpeg_oracle` re-runs the system ffmpeg when one is on `PATH`
//! (skipping any binary whose `-version` mentions `rustmpeg`, and honouring
//! `ORACLE_FFMPEG`).  It is skipped when no oracle is present.

use rustmpeg_codecs_video::mpeg4videoenc::mpeg4_encode_picture_header;
use rustmpeg_codecs_video::mpeg4videoenc::mpeg4_encode_vol_header;
use rustmpeg_codecs_video::mpeg4videoenc::mpeg4_tables;
use rustmpeg_codecs_video::mpeg4videoenc::encode_init;
use rustmpeg_codecs_video::mpeg4videoenc::fcode_tab;
use rustmpeg_codecs_video::mpeg4videoenc::Mpeg4AvContext;
use rustmpeg_codecs_video::mpeg4videoenc::Mpeg4EncContext;
use rustmpeg_bitstream::PutBitContext;
use rustmpeg_util::AVRational;
use std::path::PathBuf;
use std::process::Command;

const AV_CODEC_FLAG_BITEXACT: i64 = 1 << 23;
const AV_CODEC_FLAG_GLOBAL_HEADER: i64 = 1 << 22;
const AV_PROFILE_UNKNOWN: i32 = -99;
const AV_LEVEL_UNKNOWN: i32 = -99;

fn unhex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| c.is_ascii_hexdigit()).collect();
    b.chunks(2)
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap() as u8;
            let lo = (c[1] as char).to_digit(16).unwrap() as u8;
            (hi << 4) | lo
        })
        .collect()
}

fn parse_c_dump(s: &str) -> Vec<(String, String)> {
    s.lines()
        .filter(|l| l.contains('='))
        .map(|l| {
            let (name, hex) = l.split_once('=').unwrap();
            (name.trim().to_string(), hex.trim().to_string())
        })
        .collect()
}

/// Compare `nbits` bits of `ours` (MSB-first) against `ff`.
fn assert_bits_eq(ours: &[u8], ff: &[u8], nbits: usize, what: &str) {
    assert!(
        ours.len() * 8 >= nbits && ff.len() * 8 >= nbits,
        "{what}: buffer too short for {nbits} bits"
    );
    for i in 0..nbits {
        let ob = (ours[i / 8] >> (7 - i % 8)) & 1;
        let fb = (ff[i / 8] >> (7 - i % 8)) & 1;
        assert_eq!(ob, fb, "{what}: bit {i} differs");
    }
}

// ---------------------------------------------------------------------------
// Table-init oracle vs the gcc-compiled FFmpeg C source
// ---------------------------------------------------------------------------

#[test]
fn tables_match_ffmpeg_c_source() {
    let dump = parse_c_dump(include_str!("oracle_video_mpeg4videoenc/tables_c.hex"));
    let t = mpeg4_tables();
    let fc = fcode_tab();

    let mut lum_len = None;
    let mut lum_bits = None;
    let mut chrom_len = None;
    let mut chrom_bits = None;
    let mut intra_bits = None;
    let mut intra_len = None;
    let mut inter_bits = None;
    let mut inter_len = None;
    let mut fcode = None;
    for (name, hex) in &dump {
        match name.as_str() {
            "uni_DCtab_lum_len" => lum_len = Some(unhex(hex)),
            "uni_DCtab_lum_bits" => lum_bits = Some(unhex(hex)),
            "uni_DCtab_chrom_len" => chrom_len = Some(unhex(hex)),
            "uni_DCtab_chrom_bits" => chrom_bits = Some(unhex(hex)),
            "uni_mpeg4_intra_rl_bits" => intra_bits = Some(unhex(hex)),
            "uni_mpeg4_intra_rl_len" => intra_len = Some(unhex(hex)),
            "uni_mpeg4_inter_rl_bits" => inter_bits = Some(unhex(hex)),
            "uni_mpeg4_inter_rl_len" => inter_len = Some(unhex(hex)),
            "fcode_tab" => fcode = Some(unhex(hex)),
            _ => {}
        }
    }

    let lum_len = lum_len.expect("uni_DCtab_lum_len fixture");
    assert_eq!(lum_len.len(), 512);
    assert_eq!(&t.dc.lum_len[..], &lum_len[..], "uni_DCtab_lum_len");

    let chrom_len = chrom_len.expect("uni_DCtab_chrom_len fixture");
    assert_eq!(&t.dc.chrom_len[..], &chrom_len[..], "uni_DCtab_chrom_len");

    // u16 tables are dumped as 4-hex-digit big-endian words.
    let lum_bits = lum_bits.expect("uni_DCtab_lum_bits fixture");
    assert_eq!(lum_bits.len(), 512 * 2);
    for i in 0..512 {
        let want = u16::from_be_bytes([lum_bits[2 * i], lum_bits[2 * i + 1]]);
        assert_eq!(t.dc.lum_bits[i], want, "uni_DCtab_lum_bits[{i}]");
    }
    let chrom_bits = chrom_bits.expect("uni_DCtab_chrom_bits fixture");
    for i in 0..512 {
        let want = u16::from_be_bytes([chrom_bits[2 * i], chrom_bits[2 * i + 1]]);
        assert_eq!(t.dc.chrom_bits[i], want, "uni_DCtab_chrom_bits[{i}]");
    }

    // u32 tables are dumped as 8-hex-digit big-endian words.
    let intra_bits = intra_bits.expect("uni_mpeg4_intra_rl_bits fixture");
    assert_eq!(intra_bits.len(), 16384 * 4);
    for i in 0..16384 {
        let want = u32::from_be_bytes([
            intra_bits[4 * i],
            intra_bits[4 * i + 1],
            intra_bits[4 * i + 2],
            intra_bits[4 * i + 3],
        ]);
        assert_eq!(t.rl.intra_bits[i], want, "uni_mpeg4_intra_rl_bits[{i}]");
    }
    let inter_bits = inter_bits.expect("uni_mpeg4_inter_rl_bits fixture");
    for i in 0..16384 {
        let want = u32::from_be_bytes([
            inter_bits[4 * i],
            inter_bits[4 * i + 1],
            inter_bits[4 * i + 2],
            inter_bits[4 * i + 3],
        ]);
        assert_eq!(t.rl.inter_bits[i], want, "uni_mpeg4_inter_rl_bits[{i}]");
    }
    let intra_len = intra_len.expect("uni_mpeg4_intra_rl_len fixture");
    assert_eq!(&t.rl.intra_len[..], &intra_len[..], "uni_mpeg4_intra_rl_len");
    let inter_len = inter_len.expect("uni_mpeg4_inter_rl_len fixture");
    assert_eq!(&t.rl.inter_len[..], &inter_len[..], "uni_mpeg4_inter_rl_len");

    let fcode = fcode.expect("fcode_tab fixture");
    assert_eq!(fc.len(), fcode.len());
    assert_eq!(fc, &fcode[..], "fcode_tab");
}

// ---------------------------------------------------------------------------
// Header oracle vs embedded ffmpeg 9.1 output
// ---------------------------------------------------------------------------

struct Config {
    name: &'static str,
    max_b_frames: i32,
    mpeg_quant: i32,
    data_partitioning: i32,
    sar: AVRational,
}

fn configs() -> Vec<Config> {
    vec![
        Config { name: "simple_i", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(1, 1) },
        Config { name: "adv_b", max_b_frames: 2, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(1, 1) },
        Config { name: "data_part", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 1, sar: AVRational::new(1, 1) },
        Config { name: "sar_12_11", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(12, 11) },
        Config { name: "sar_10_11", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(10, 11) },
        Config { name: "sar_16_11", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(16, 11) },
        Config { name: "sar_40_33", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(40, 33) },
        Config { name: "extended_9_11", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(9, 11) },
    ]
}

/// The Gyan 9.1-full_build CLI does not emit the VOL quant matrices for
/// `-mpeg_quant 1` (observed: the VOL stays 30 bytes and `quant_type`=0 even
/// though the DCT path changes).  The mpeg_quant VOL path is therefore
/// verified against an independently Python-generated golden instead.
const MPEG_QUANT_CONFIG: Config = Config { name: "mpeg_quant", max_b_frames: 0, mpeg_quant: 1, data_partitioning: 0, sar: AVRational::new(1, 1) };

fn extra_fixture(name: &str) -> &'static str {
    match name {
        "simple_i" => include_str!("oracle_video_mpeg4videoenc/simple_i_extra.hex"),
        "adv_b" => include_str!("oracle_video_mpeg4videoenc/adv_b_extra.hex"),
        "data_part" => include_str!("oracle_video_mpeg4videoenc/data_part_extra.hex"),
        "sar_12_11" => include_str!("oracle_video_mpeg4videoenc/sar_12_11_extra.hex"),
        "sar_10_11" => include_str!("oracle_video_mpeg4videoenc/sar_10_11_extra.hex"),
        "sar_16_11" => include_str!("oracle_video_mpeg4videoenc/sar_16_11_extra.hex"),
        "sar_40_33" => include_str!("oracle_video_mpeg4videoenc/sar_40_33_extra.hex"),
        "extended_9_11" => include_str!("oracle_video_mpeg4videoenc/extended_9_11_extra.hex"),
        _ => unreachable!(),
    }
}

fn raw_fixture(name: &str) -> &'static str {
    match name {
        "simple_i" => include_str!("oracle_video_mpeg4videoenc/simple_i_raw.hex"),
        "adv_b" => include_str!("oracle_video_mpeg4videoenc/adv_b_raw.hex"),
        "data_part" => include_str!("oracle_video_mpeg4videoenc/data_part_raw.hex"),
        "sar_12_11" => include_str!("oracle_video_mpeg4videoenc/sar_12_11_raw.hex"),
        "sar_10_11" => include_str!("oracle_video_mpeg4videoenc/sar_10_11_raw.hex"),
        "sar_16_11" => include_str!("oracle_video_mpeg4videoenc/sar_16_11_raw.hex"),
        "sar_40_33" => include_str!("oracle_video_mpeg4videoenc/sar_40_33_raw.hex"),
        "extended_9_11" => include_str!("oracle_video_mpeg4videoenc/extended_9_11_raw.hex"),
        _ => unreachable!(),
    }
}

/// Build a 64x48, 1/25, bit-exact context for `cfg` (no global header).
fn build_ctx(cfg: &Config) -> Mpeg4EncContext {
    let mut m4 = Mpeg4EncContext::new();
    m4.m.max_b_frames = cfg.max_b_frames;
    m4.time_increment_bits = 5; // av_log2(25-1)+1
    let s = &mut m4.m.s;
    s.c.avctx = Mpeg4AvContext::new_mpeg4();
    s.c.avctx.width = 64;
    s.c.avctx.height = 48;
    s.c.avctx.time_base = AVRational::new(1, 25);
    s.c.avctx.sample_aspect_ratio = cfg.sar;
    s.c.avctx.profile = AV_PROFILE_UNKNOWN;
    s.c.avctx.level = AV_LEVEL_UNKNOWN;
    s.c.avctx.flags = AV_CODEC_FLAG_BITEXACT;
    s.c.progressive_sequence = 1;
    s.mpeg_quant = cfg.mpeg_quant;
    s.rtp_mode = 0;
    s.data_partitioning = cfg.data_partitioning;
    assert_eq!(encode_init(&mut m4), 0, "encode_init");
    m4
}

#[test]
fn extradata_matches_ffmpeg91() {
    for cfg in configs() {
        let mut m4 = build_ctx(&cfg);
        m4.m.s.c.avctx.flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        let ret = encode_init(&mut m4);
        assert_eq!(ret, 0, "{}: encode_init", cfg.name);
        let want = unhex(extra_fixture(cfg.name));
        let got = m4.m.s.c.avctx.extradata.clone();
        assert_eq!(
            got, want,
            "{}: extradata (VOS+VO+VOL) differs from ffmpeg 9.1",
            cfg.name
        );
        assert_eq!(
            m4.m.s.c.avctx.extradata_size,
            want.len() as i32,
            "{}: extradata_size",
            cfg.name
        );
    }
}

#[test]
fn raw_vop_header_matches_ffmpeg91() {
    for cfg in configs() {
        let mut m4 = build_ctx(&cfg);
        // First I-frame: pts 0, time 0, last_time_base 0.
        {
            let s = &mut m4.m.s;
            s.c.pict_type = 1; // AV_PICTURE_TYPE_I
            s.c.qscale = 2;
            s.c.time = 0;
            s.c.last_time_base = 0;
            s.c.no_rounding = 0;
            s.picture_number = 0;
            let mut pic = rustmpeg_codecs_video::mpeg4videoenc::MPVPicture::default();
            pic.f.pts = 0;
            s.c.cur_pic.ptr = Some(Box::new(pic));
            s.pb = rustmpeg_bitstream::PutBitContext::new();
        }
        let ret = mpeg4_encode_picture_header(&mut m4);
        assert_eq!(ret, 0, "{}: picture_header", cfg.name);
        let nbits = m4.m.s.pb.put_bits_count() as usize;
        m4.m.s.pb.flush_put_bits();
        let ours = m4.m.s.pb.output().to_vec();
        let ff = unhex(raw_fixture(cfg.name));
        assert_bits_eq(&ours, &ff, nbits, &format!("{}: VOS+VO+VOL+GOP+VOP", cfg.name));
    }
}

// ---------------------------------------------------------------------------
// mpeg_quant VOL path vs an independently Python-generated golden
// ---------------------------------------------------------------------------

/// The Gyan 9.1 CLI does not emit the VOL quant matrices, so this compares
/// against a golden built by a separate Python bit-writer that mirrors
/// `mpeg4_encode_vol_header` + `ff_write_quant_matrix` with the upstream
/// default matrices (`mpeg4data.h`) and `ff_zigzag_direct`.  That builder was
/// itself validated by reproducing the ffmpeg `simple_i` VOL byte-for-byte.
#[test]
fn mpeg_quant_vol_matches_independent_golden() {
    let mut m4 = build_ctx(&MPEG_QUANT_CONFIG);
    m4.m.s.pb = PutBitContext::new();
    mpeg4_encode_vol_header(&mut m4, 0, 0);
    let nbits = m4.m.s.pb.put_bits_count() as usize;
    m4.m.s.pb.flush_put_bits();
    let ours = m4.m.s.pb.output().to_vec();
    let want = unhex(include_str!("oracle_video_mpeg4videoenc/mpeg_quant_vol.hex"));
    assert_eq!(
        ours, want,
        "mpeg_quant VOL (quant_type=1 + default intra/inter matrices in zigzag order)"
    );
    assert!(nbits > 0);
}

// ---------------------------------------------------------------------------
// Live oracle: re-run system ffmpeg 9.1 when available
// ---------------------------------------------------------------------------

/// Locate the system ffmpeg oracle.  `cargo test` puts the workspace target
/// directory on PATH and this workspace builds its own `ffmpeg` CLI there, so
/// candidates are probed and the first whose `-version` says `ffmpeg version`
/// and does NOT say `rustmpeg` wins.  `ORACLE_FFMPEG` overrides.
fn oracle_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        return Some(p.into());
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

#[test]
fn live_ffmpeg_oracle() {
    let Some(ff) = oracle_ffmpeg() else {
        eprintln!("skipping live_ffmpeg_oracle: no system ffmpeg 9.1 on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_m4v_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let raw = dir.join("live.m4v");
    let out = Command::new(&ff)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25",
            "-frames:v", "1", "-c:v", "mpeg4",
            "-flags", "+bitexact", "-threads", "1",
            "-g", "1", "-bf", "0", "-q:v", "2",
            "-f", "m4v", "-y",
        ])
        .arg(&raw)
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(out.status.success(), "oracle ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    let ff_bytes = std::fs::read(&raw).expect("read oracle output");
    std::fs::remove_dir_all(&dir).ok();

    // Compare against the port with the simple_i configuration.
    let cfg = Config { name: "simple_i", max_b_frames: 0, mpeg_quant: 0, data_partitioning: 0, sar: AVRational::new(1, 1) };
    let mut m4 = build_ctx(&cfg);
    {
        let s = &mut m4.m.s;
        s.c.pict_type = 1;
        s.c.qscale = 2;
        s.c.time = 0;
        s.c.last_time_base = 0;
        s.c.no_rounding = 0;
        s.picture_number = 0;
        let mut pic = rustmpeg_codecs_video::mpeg4videoenc::MPVPicture::default();
        pic.f.pts = 0;
        s.c.cur_pic.ptr = Some(Box::new(pic));
        s.pb = rustmpeg_bitstream::PutBitContext::new();
    }
    let ret = mpeg4_encode_picture_header(&mut m4);
    assert_eq!(ret, 0);
    let nbits = m4.m.s.pb.put_bits_count() as usize;
    m4.m.s.pb.flush_put_bits();
    let ours = m4.m.s.pb.output().to_vec();
    assert_bits_eq(&ours, &ff_bytes, nbits, "live ffmpeg 9.1 VOS+VO+VOL+GOP+VOP");
}
