//! Oracle tests for the AC-3 / E-AC-3 floating-point decoder
//! (`libavcodec/ac3dec_float.c`, which `#include`s `ac3dec.c` and
//! `eac3dec.c`; FFmpeg release/9.1).
//!
//! # Fixtures
//!
//! Two fixture families, all real bitstreams:
//!
//! * `ac3_*` / `eac3_*` — produced by the system ffmpeg 9.1 encoder
//!   (`-f lavfi -i sine=... -c:a ac3|eac3 -b:a ...`), covering mono, stereo,
//!   5.1, 44.1/32 kHz, and low/high bitrates (coupling, rematrixing).
//! * `fate_*` — FATE samples (`ac3/monsters_inc_*`, `ac3/millers_crossing_4.0`,
//!   `eac3/csi_miami_*_spx`, `eac3/matrix2_commentary1_stereo_192`,
//!   `eac3/serenity_english_5.1_1536`, `eac3/the_great_wall_7.1`), covering
//!   spectral extension (SPX), adaptive hybrid transform (AHT), and 7.1
//!   dependent substreams (AC-3 independent + E-AC-3 dependent superframe).
//!
//! Each fixture embeds the raw bitstream, the per-superframe table, and the
//! reference decode as hex under `tests/ac3dec_float/`. The reference is the
//! ffmpeg 9.1 **C reference path** (`-cpuflags 0 -flags +bitexact -f f32le`),
//! de-interleaved to planar. The comparison is bit-exact (`f32::to_bits`).
//!
//! # Why `-cpuflags 0`
//!
//! The default x86 SIMD MDCT in the ffmpeg 9.1 CLI is **not** bit-exact with
//! the C reference path for float AC-3 (ULP-level differences, verified by
//! building release/9.1 with `--disable-asm` and diffing). The Rustmpeg port
//! targets the C reference kernels, so the oracle must force the C path.
//!
//! # Live oracle
//!
//! When a real ffmpeg 9.1 binary is on `PATH` (binaries whose `-version`
//! mentions "rustmpeg" are skipped), `live_ffmpeg_matches_reference` re-decodes
//! the embedded bitstreams with `-cpuflags 0` and compares against this
//! decoder.

use rustmpeg_codecs_video::ac3dec_float::{
    ac3_bit_alloc_calc_bap, ac3_downmix_c, ff_ac3_find_syncword, ff_ac3_parse_header,
    ff_ac3dsp_downmix, idct6, kbd_window_init, Ac3Decoder, AC3HeaderInfo, BAP_TAB,
    EAC3_MANTISSA_VQ, EAC3_VQ_OFFSETS, EAC3_VQ_SIZES,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AC3, AV_CODEC_ID_EAC3};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::char::{av_clip, av_log2};
use rustmpeg_util::AVPacket;

const AVERROR_INVALIDDATA: i32 = -1094995529;
const AVERROR_EOF: i32 = -541478725;
const AVERROR_EAGAIN: i32 = -11;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

fn f32s(s: &str) -> Vec<f32> {
    let b = hex_bytes(s);
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// One fixture: raw bitstream, per-superframe table, planar f32 reference.
struct Fixture {
    stem: &'static str,
    bitstream: &'static str,
    f32: &'static str,
    frames: &'static str,
}

macro_rules! fx {
    ($($stem:literal),* $(,)?) => {
        &[
            $(Fixture {
                stem: $stem,
                bitstream: include_str!(concat!("ac3dec_float/", $stem, ".bitstream.hex")),
                f32: include_str!(concat!("ac3dec_float/", $stem, ".f32.hex")),
                frames: include_str!(concat!("ac3dec_float/", $stem, ".frames.txt")),
            },)*
        ]
    };
}

const FIXTURES: &[Fixture] = fx!(
    // ffmpeg 9.1 encoder output
    "ac3_mono48_96",
    "ac3_stereo48_192",
    "ac3_stereo48_96",
    "ac3_stereo48_640",
    "ac3_cfr51_384",
    "ac3_cfr51_192",
    "ac3_stereo44_192",
    "ac3_stereo32_192",
    "eac3_stereo48_192",
    "eac3_stereo48_96",
    "eac3_stereo48_448",
    "eac3_cfr51_384",
    "eac3_cfr51_192",
    "eac3_cfr51_640",
    // FATE samples
    "fate_eac3_csi_miami_51_spx",
    "fate_eac3_csi_miami_stereo_spx",
    "fate_eac3_matrix2_stereo",
    "fate_eac3_serenity_51",
    "fate_eac3_great_wall_71",
    "fate_ac3_monsters_inc_20",
    "fate_ac3_millers_crossing_40",
    "fate_ac3_monsters_inc_51",
);

struct Parsed {
    nch: usize,
    sr: i32,
    nsamp: usize,
    /// (offset, size, is_eac3) superframes into the concatenated bitstream.
    frames: Vec<(usize, usize, bool)>,
}

fn parse_fixture(f: &Fixture) -> Parsed {
    let mut lines = f.frames.lines();
    let hdr = lines.next().unwrap();
    let mut it = hdr.split_whitespace();
    let nch: usize = it.next().unwrap()[4..].parse().unwrap();
    let sr: i32 = it.next().unwrap()[3..].parse().unwrap();
    let nsamp: usize = it.next().unwrap()[6..].parse().unwrap();
    let frames = lines
        .map(|l| {
            let mut it = l.split_whitespace();
            let off: usize = it.next().unwrap().parse().unwrap();
            let sz: usize = it.next().unwrap().parse().unwrap();
            let e: u8 = it.next().unwrap().parse().unwrap();
            (off, sz, e != 0)
        })
        .collect();
    Parsed { nch, sr, nsamp, frames }
}

/// Decode every superframe of a fixture sequentially (the decoder is stateful:
/// delay/overlap-add and the dither LFG carry across frames) and return the
/// planar f32 output.
fn decode_fixture(f: &Fixture) -> (Parsed, Vec<Vec<f32>>) {
    let p = parse_fixture(f);
    let bitstream = hex_bytes(f.bitstream);
    let mut dec = Ac3Decoder::new();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); p.nch];
    for (off, sz, _) in &p.frames {
        let pkt = &bitstream[*off..*off + *sz];
        let frame = dec
            .decode_packet(pkt)
            .expect("decode error")
            .expect("no frame produced");
        assert_eq!(frame.format, rustmpeg_util::AV_SAMPLE_FMT_FLTP);
        // nb_samples = num_blocks * 256 (256 for 1-block E-AC-3, 1536 for 6).
        assert!(frame.nb_samples > 0 && frame.nb_samples % 256 == 0);
        for ch in 0..p.nch {
            let plane = frame.plane(ch);
            assert_eq!(plane.len(), frame.nb_samples as usize * 4);
            out[ch].extend_from_slice(&bytes_to_f32(plane));
        }
    }
    (p, out)
}

fn reference(f: &Fixture, p: &Parsed) -> Vec<Vec<f32>> {
    let flat = f32s(f.f32);
    assert_eq!(flat.len(), p.nsamp * p.nch);
    (0..p.nch)
        .map(|ch| {
            (0..p.nsamp)
                .map(|s| flat[s * p.nch + ch])
                .collect()
        })
        .collect()
}

/// Bit-exact comparison of all embedded fixtures against the ffmpeg 9.1 C-path
/// reference.
#[test]
fn embedded_frames_match_reference() {
    for f in FIXTURES {
        let (p, got) = decode_fixture(f);
        let expect = reference(f, &p);
        for ch in 0..p.nch {
            assert_eq!(got[ch].len(), p.nsamp, "{} ch{} length", f.stem, ch);
            let mut ndiff = 0usize;
            let mut first = None;
            for i in 0..p.nsamp {
                if got[ch][i].to_bits() != expect[ch][i].to_bits() {
                    if first.is_none() {
                        first = Some(i);
                    }
                    ndiff += 1;
                }
            }
            assert_eq!(ndiff, 0, "{} ch{}: {ndiff} samples differ (first {:?})", f.stem, ch, first);
        }
    }
}

/// Walk `PATH` for an ffmpeg binary, skipping impostors whose `-version`
/// mentions "rustmpeg".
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

/// Live oracle: re-decode a representative subset of the embedded bitstreams
/// with system ffmpeg 9.1 (`-cpuflags 0` C path) and compare bit-exact.
/// Skipped when no ffmpeg is on `PATH`.
#[test]
fn live_ffmpeg_matches_reference() {
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("live_ffmpeg_matches_reference: no ffmpeg on PATH, skipped");
        return;
    };
    let live_stems = [
        "ac3_stereo48_192",
        "ac3_cfr51_384",
        "eac3_cfr51_384",
        "fate_eac3_csi_miami_51_spx",
        "fate_eac3_great_wall_71",
    ];
    for f in FIXTURES {
        if !live_stems.contains(&f.stem) {
            continue;
        }
        let p = parse_fixture(f);
        let bitstream = hex_bytes(f.bitstream);
        let tmp = std::env::temp_dir().join(format!(
            "rustmpeg_ac3dec_{}_{}.bin",
            std::process::id(),
            f.stem
        ));
        let raw = tmp.with_extension("f32");
        std::fs::write(&tmp, &bitstream).unwrap();
        let status = std::process::Command::new(&ffmpeg)
            .args(["-v", "error", "-cpuflags", "0", "-flags", "+bitexact", "-i"])
            .arg(&tmp)
            .args(["-f", "f32le", "-acodec", "pcm_f32le"])
            .arg(&raw)
            .arg("-y")
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg decode failed for {}", f.stem);
        let bytes = std::fs::read(&raw).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&raw);

        let flat = bytes_to_f32(&bytes);
        assert_eq!(flat.len(), p.nsamp * p.nch, "{} live length", f.stem);
        let (_, got) = decode_fixture(f);
        for ch in 0..p.nch {
            for i in 0..p.nsamp {
                let live = flat[i * p.nch + ch];
                assert_eq!(
                    got[ch][i].to_bits(),
                    live.to_bits(),
                    "{} ch{} sample {}: rustmpeg vs live ffmpeg",
                    f.stem, ch, i
                );
            }
        }
    }
}

/// Header parsing of the embedded fixtures (AC-3, E-AC-3, 7.1 dependent).
#[test]
fn header_parse() {
    // AC-3 mono 48 kHz 96 kbps.
    let mono = hex_bytes(include_str!("ac3dec_float/ac3_mono48_96.bitstream.hex"));
    let mut gbc = rustmpeg_bitstream::reader::GetBitContext::init_get_bits(&mono);
    let mut hdr = AC3HeaderInfo::default();
    assert_eq!(ff_ac3_parse_header(&mut gbc, &mut hdr), 0);
    assert_eq!(hdr.sync_word, 0x0B77);
    assert_eq!(hdr.bitstream_id, 8);
    assert_eq!(hdr.channel_mode, 1);
    assert_eq!(hdr.sample_rate, 48000);
    assert_eq!(hdr.channels, 1);
    assert_eq!(hdr.frame_size, 384);
    assert_eq!(hdr.num_blocks, 6);

    // E-AC-3 stereo 48 kHz 192 kbps.
    let eac3 = hex_bytes(include_str!("ac3dec_float/eac3_stereo48_192.bitstream.hex"));
    let mut gbc = rustmpeg_bitstream::reader::GetBitContext::init_get_bits(&eac3);
    let mut hdr = AC3HeaderInfo::default();
    assert_eq!(ff_ac3_parse_header(&mut gbc, &mut hdr), 0);
    assert_eq!(hdr.bitstream_id, 16);
    assert_eq!(hdr.frame_type, 0); // EAC3_FRAME_TYPE_INDEPENDENT
    assert_eq!(hdr.substreamid, 0);
    assert_eq!(hdr.channel_mode, 2);
    assert_eq!(hdr.frame_size, 768);

    // 7.1: independent AC-3 5.1 + dependent E-AC-3.
    let wall = hex_bytes(include_str!("ac3dec_float/fate_eac3_great_wall_71.bitstream.hex"));
    let mut gbc = rustmpeg_bitstream::reader::GetBitContext::init_get_bits(&wall);
    let mut hdr = AC3HeaderInfo::default();
    assert_eq!(ff_ac3_parse_header(&mut gbc, &mut hdr), 0);
    assert_eq!(hdr.bitstream_id, 6);
    assert_eq!(hdr.channels, 6);
    let mut gbc = rustmpeg_bitstream::reader::GetBitContext::init_get_bits(&wall[2304..]);
    let mut hdr = AC3HeaderInfo::default();
    assert_eq!(ff_ac3_parse_header(&mut gbc, &mut hdr), 0);
    assert_eq!(hdr.bitstream_id, 16);
    assert_eq!(hdr.frame_type, 1); // EAC3_FRAME_TYPE_DEPENDENT
    assert_eq!(hdr.channel_mode, 5);
    assert_eq!(hdr.channel_map, 6656);
}

/// `ff_ac3_find_syncword()` basic cases.
#[test]
fn find_syncword() {
    let mut buf = [0u8; 32];
    buf[4] = 0x0B;
    buf[5] = 0x77;
    assert_eq!(ff_ac3_find_syncword(&buf, 32), 4);
    let mut buf2 = [0u8; 32];
    buf2[6] = 0x77;
    buf2[7] = 0x0B;
    assert_eq!(ff_ac3_find_syncword(&buf2, 32), 6);
    let zeros = [0u8; 32];
    assert_eq!(ff_ac3_find_syncword(&zeros, 32), AVERROR_INVALIDDATA);
}

/// Error paths: bad syncword, truncated frame, dependent-without-independent,
/// flush, and the `Decoder` trait queue.
#[test]
fn error_paths() {
    // Bad syncword.
    let zeros = [0u8; 64];
    let mut dec = Ac3Decoder::new();
    let (consumed, got) = dec.s.ac3_decode_frame(&zeros);
    assert_eq!(consumed, AVERROR_INVALIDDATA);
    assert!(!got);

    // Truncated frame: a valid header claiming more bytes than present. On a
    // fresh decoder sample_rate is still 0, so ac3_decode_frame returns
    // AVERROR_INVALIDDATA (the C `if (!avctx->sample_rate)` guard).
    let stereo = hex_bytes(include_str!("ac3dec_float/ac3_stereo48_192.bitstream.hex"));
    let mut dec = Ac3Decoder::new();
    let (consumed, got) = dec.s.ac3_decode_frame(&stereo[..100]);
    assert_eq!(consumed, AVERROR_INVALIDDATA);
    assert!(!got);

    // After a successful frame, a truncated frame uses error concealment: the
    // last good block is copied and the frame is flagged
    // FF_DECODE_ERROR_INVALID_BITSTREAM.
    let mut dec = Ac3Decoder::new();
    let (c0, g0) = dec.s.ac3_decode_frame(&stereo[..768]);
    assert_eq!(c0, 768);
    assert!(g0);
    let _ = dec.s.pending_frame.take();
    let (consumed, got) = dec.s.ac3_decode_frame(&stereo[..100]);
    assert!(consumed > 0, "consumed={consumed}");
    assert!(got);
    let f = dec.s.pending_frame.take().unwrap();
    assert_eq!(f.decode_error_flags, 1); // FF_DECODE_ERROR_INVALID_BITSTREAM

    // Dependent frame without an independent frame: consumed = min(size, frame_size).
    let wall = hex_bytes(include_str!("ac3dec_float/fate_eac3_great_wall_71.bitstream.hex"));
    let mut dec = Ac3Decoder::new();
    let (consumed, got) = dec.s.ac3_decode_frame(&wall[2304..4608]);
    assert_eq!(consumed, 2304);
    assert!(!got);

    // Decoder trait: send_packet / receive_frame / flush / EOF.
    let mut dec = Ac3Decoder::new();
    let par = rustmpeg_codec_core::codec_par::AVCodecParameters::default();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(&stereo[..768]);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.nb_samples, 1536);
    // No queued frame -> EAGAIN.
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EAGAIN));
    // Flush drains the queue and resets state.
    dec.flush();
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EAGAIN));
    // send_packet(None) marks EOF.
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().err(), Some(AVERROR_EOF));
}

/// `Eac3Decoder` metadata and shared body.
#[test]
fn eac3_decoder_metadata() {
    let mut dec = rustmpeg_codecs_video::ac3dec_float::Eac3Decoder::new();
    assert_eq!(dec.codec_id(), AV_CODEC_ID_EAC3);
    assert_eq!(dec.name(), "eac3");
    let par = rustmpeg_codec_core::codec_par::AVCodecParameters::default();
    dec.open(&par).unwrap();
    let eac3 = hex_bytes(include_str!("ac3dec_float/eac3_stereo48_192.bitstream.hex"));
    let pkt = AVPacket::new(&eac3[..768]);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.sample_rate, 48000);
    assert_eq!(frame.ch_layout.nb_channels, 2);

    let mut dec = Ac3Decoder::new();
    assert_eq!(dec.codec_id(), AV_CODEC_ID_AC3);
    assert_eq!(dec.name(), "ac3");
}

/// `ff_kbd_window_init(5.0, 256)` exact bit patterns (C reference).
#[test]
fn kbd_window_exact() {
    let mut w = [0f32; 256];
    kbd_window_init(&mut w, 5.0, 256);
    assert_eq!(w[0].to_bits(), 0x390e_9922);
    assert_eq!(w[1].to_bits(), 0x397f_bf9c);
    assert_eq!(w[128].to_bits(), 0x3f36_24a4);
    assert_eq!(w[255].to_bits(), 0x3f80_0000);
    for i in 1..256 {
        assert!(w[i] >= w[i - 1], "non-monotonic at {i}");
    }
}

/// C-verified known-answer for `ac3_bit_alloc_calc_bap_c` (ac3dsp.c).
#[test]
fn bap_known_answer() {
    let txt = include_str!("ac3dec_float/bap_known_answer.txt");
    let mut mask = [0i16; 50];
    let mut psd = [0i16; 256];
    let mut want = [[0u8; 256]; 3];
    for line in txt.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let vals: Vec<i32> = parts[1..].iter().map(|v| v.parse().unwrap()).collect();
        match parts[0] {
            "MASK" => {
                for (i, &v) in vals.iter().enumerate() {
                    mask[i] = v as i16;
                }
            }
            "PSD" => {
                for (i, &v) in vals.iter().enumerate() {
                    psd[i] = v as i16;
                }
            }
            "BAP" => {
                for (i, &v) in vals.iter().enumerate() {
                    want[0][i] = v as u8;
                }
            }
            "BAP960" => {
                for (i, &v) in vals.iter().enumerate() {
                    want[1][i] = v as u8;
                }
            }
            "BAP100" => {
                for (i, &v) in vals.iter().enumerate() {
                    want[2][i] = v as u8;
                }
            }
            _ => {}
        }
    }
    let args: [(i32, i32, i32, i32); 3] = [
        (0, 253, -450, 0x2f0),
        (40, 200, -960, 0x2f0),
        (100, 253, -100, 0x170),
    ];
    for (k, &(start, end, snr, floor)) in args.iter().enumerate() {
        let mut bap = [0xffu8; 256];
        ac3_bit_alloc_calc_bap(&mask, &psd, start, end, snr, floor, &BAP_TAB, &mut bap);
        assert_eq!(bap, want[k], "case {k}");
    }
}

/// `ac3_downmix_c()` generic 1/2-channel downmix and the symmetric dispatch.
#[test]
fn downmix_kernels() {
    // Generic stereo downmix: out[i] = sum_j samples[j][i] * matrix[k][j].
    let mut matrix = [[0.0f32; 7]; 2];
    matrix[0][0] = 0.5;
    matrix[0][1] = 0.25;
    matrix[1][0] = 0.5;
    matrix[1][1] = 0.25;
    let mut samples: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let mut refs: Vec<&mut [f32]> = samples.iter_mut().map(|v| v.as_mut_slice()).collect();
    let r = refs.as_mut_slice();
    ac3_downmix_c(r, &matrix, 2, 2, 2);
    assert_eq!(samples[0], vec![1.0 * 0.5 + 3.0 * 0.25, 2.0 * 0.5 + 4.0 * 0.25]);
    assert_eq!(samples[1], vec![1.0 * 0.5 + 3.0 * 0.25, 2.0 * 0.5 + 4.0 * 0.25]);

    // 5->2 symmetric dispatch.
    let mut in_ch = 0i32;
    let mut out_ch = 0i32;
    let mut d52 = false;
    let mut d51 = false;
    let mut m52 = [[0.0f32; 7]; 2];
    m52[0][0] = 0.5;
    m52[0][1] = 0.5;
    m52[0][3] = 0.5;
    m52[1][1] = 0.5;
    m52[1][2] = 0.5;
    m52[1][4] = 0.5;
    let mut s5: Vec<Vec<f32>> = (0..5).map(|j| vec![j as f32 + 1.0; 2]).collect();
    let mut refs5: Vec<&mut [f32]> = s5.iter_mut().map(|v| v.as_mut_slice()).collect();
    let r5 = refs5.as_mut_slice();
    ff_ac3dsp_downmix(&mut in_ch, &mut out_ch, &mut d52, &mut d51, r5, &m52, 2, 5, 2);
    assert!(d52);
    assert!(!d51);
    assert_eq!(s5[0][0], 3.5);
    assert_eq!(s5[1][0], 5.0);
}

/// `idct6()` known-answer vectors (C reference, eac3dec.c).
#[test]
fn idct6_known_answer() {
    let cases: [[i32; 6]; 4] = [
        [1, 2, 3, 4, 5, 6],
        [0, 0, 0, 0, 0, 0],
        [-1000000, 2000000, -3000000, 4000000, -5000000, 6000000],
        [8388607, -8388608, 1234567, -7654321, 999999, -999999],
    ];
    let want: [[i32; 6]; 4] = [
        [15, -14, 5, -3, 2, -1],
        [0, 0, 0, 0, 0, 0],
        [718434, -1928932, 4066904, -5789502, 14071068, -17137972],
        [-8871657, 7240107, 10801536, 4365832, 6708683, 30087141],
    ];
    for (c, case) in cases.iter().enumerate() {
        let mut v = *case;
        idct6(&mut v);
        assert_eq!(v, want[c], "case {c}");
    }
}

/// `av_log2_c` / `av_clip_c` edge cases (libavutil/intmath.h, common.h).
#[test]
fn log2_clip_edges() {
    assert_eq!(av_log2(0), 0);
    assert_eq!(av_log2(1), 0);
    assert_eq!(av_log2(2), 1);
    assert_eq!(av_log2(3), 1);
    assert_eq!(av_log2(4), 2);
    assert_eq!(av_log2(0x7fff_ffff), 30);
    assert_eq!(av_log2(0x8000_0000), 31);
    assert_eq!(av_log2(0xffff_ffff), 31);
    assert_eq!(av_clip(5, 0, 10), 5);
    assert_eq!(av_clip(-5, 0, 10), 0);
    assert_eq!(av_clip(15, 0, 10), 10);
}

/// The flattened E-AC-3 VQ codebook offsets must be the *start* row of each
/// hebap (vq_hebap1..7 sizes 4,8,16,32,128,256,512).
#[test]
fn vq_offsets() {
    assert_eq!(EAC3_VQ_OFFSETS, [0, 0, 4, 12, 28, 60, 188, 444]);
    assert_eq!(EAC3_VQ_SIZES, [0, 4, 8, 16, 32, 128, 256, 512]);
    assert_eq!(EAC3_MANTISSA_VQ.len(), 956);
    assert_eq!(EAC3_MANTISSA_VQ[0], [7167, 4739, 1106, 4269, 10412, 4820]);
    assert_eq!(EAC3_MANTISSA_VQ[4], [-12073, 608, -7019, 590, 4000, 869]);
}
