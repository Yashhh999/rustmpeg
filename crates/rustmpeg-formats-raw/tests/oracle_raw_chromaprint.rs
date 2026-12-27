//! Byte-exact oracle tests against FFmpeg 9.1 (Gyan full build, `--enable-chromaprint`)
//! for the chromaprint fingerprinting muxer (`libavformat/chromaprint.c`) and the
//! self-contained libchromaprint 1.6.2 engine it wraps.
//!
//! Fixtures under `tests/chromaprint/` were captured at dev time from the system
//! `ffmpeg.exe` (version 9.1-full_build-www.gyan.dev, gcc 16.2.0 MSYS2):
//!
//! ```text
//! # 1. render deterministic PCM (lavfi aevalsrc -> pcm_s16le -> s16le)
//! ffmpeg -v error -f lavfi -i "aevalsrc=exprs='<expr>':s=<rate>:d=<dur>" \
//!        -c:a pcm_s16le -f s16le <name>.raw
//!
//! # 2. feed the raw s16le file to the chromaprint muxer
//! ffmpeg -v error -f s16le -ar <rate> -ac <ch> -i <name>.raw \
//!        -c:a pcm_s16le -f chromaprint -fp_format <raw|compressed|base64> \
//!        [-algorithm 3 -silence_threshold 100] <name>.<ext>
//! ```
//!
//! The chromaprint engine is chunk-boundary independent (libchromaprint >= 1.6.1
//! carries partial frames across `chromaprint_feed` calls), so the tests feed the
//! PCM in odd-sized packets to exercise the leftover path; the fingerprint must
//! still be byte-identical to the reference.
//!
//! Files per fixture:
//! * `<name>.pcm.hex`       - raw native-endian s16le samples fed to the muxer
//! * `<name>.raw.hex`       - `-fp_format raw` output (u32 array, native endian)
//! * `<name>.compressed.hex`- `-fp_format compressed` output
//! * `<name>.base64.txt`    - `-fp_format base64` output (URL-safe, no padding)
//!
//! The engine port covers: AudioProcessor downmix + internal avresample
//! (resample2.c, Kaiser window), AudioSlicer, kissfft real FFT, Chroma,
//! ChromaFilter, ChromaNormalizer, FingerprintCalculator (16 classifiers),
//! FingerprintCompressor (int3/int5 bit packing) and URL-safe base64.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_formats_raw::chromaprint::{
    ChromaprintMuxer, FingerprintFormat, CHROMAPRINT_ALGORITHM_DEFAULT,
    CHROMAPRINT_ALGORITHM_TEST4,
};
use rustmpeg_util::AVPacket;

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

struct Fixture {
    name: &'static str,
    pcm: &'static str,
    raw: &'static str,
    compressed: &'static str,
    base64: &'static str,
    sample_rate: i32,
    channels: i32,
    algorithm: i32,
    silence_threshold: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "tone_11025_mono",
        pcm: "tests/chromaprint/tone_11025_mono.pcm.hex",
        raw: "tests/chromaprint/tone_11025_mono.raw.hex",
        compressed: "tests/chromaprint/tone_11025_mono.compressed.hex",
        base64: "tests/chromaprint/tone_11025_mono.base64.txt",
        sample_rate: 11025,
        channels: 1,
        algorithm: CHROMAPRINT_ALGORITHM_DEFAULT,
        silence_threshold: None,
    },
    Fixture {
        name: "tone_8000_stereo",
        pcm: "tests/chromaprint/tone_8000_stereo.pcm.hex",
        raw: "tests/chromaprint/tone_8000_stereo.raw.hex",
        compressed: "tests/chromaprint/tone_8000_stereo.compressed.hex",
        base64: "tests/chromaprint/tone_8000_stereo.base64.txt",
        sample_rate: 8000,
        channels: 2,
        algorithm: CHROMAPRINT_ALGORITHM_DEFAULT,
        silence_threshold: None,
    },
    Fixture {
        name: "silence_test4",
        pcm: "tests/chromaprint/silence_test4.pcm.hex",
        raw: "tests/chromaprint/silence_test4.raw.hex",
        compressed: "tests/chromaprint/silence_test4.compressed.hex",
        base64: "tests/chromaprint/silence_test4.base64.txt",
        sample_rate: 11025,
        channels: 1,
        algorithm: CHROMAPRINT_ALGORITHM_TEST4,
        silence_threshold: Some(100),
    },
    Fixture {
        name: "short_empty",
        pcm: "tests/chromaprint/short_empty.pcm.hex",
        raw: "tests/chromaprint/short_empty.raw.hex",
        compressed: "tests/chromaprint/short_empty.compressed.hex",
        base64: "tests/chromaprint/short_empty.base64.txt",
        sample_rate: 11025,
        channels: 1,
        algorithm: CHROMAPRINT_ALGORITHM_DEFAULT,
        silence_threshold: None,
    },
    // TEST1 classifiers, same PCM as tone_11025_mono.
    Fixture {
        name: "tone_11025_mono_test1",
        pcm: "tests/chromaprint/tone_11025_mono.pcm.hex",
        raw: "tests/chromaprint/tone_11025_mono_test1.raw.hex",
        compressed: "tests/chromaprint/tone_11025_mono_test1.compressed.hex",
        base64: "tests/chromaprint/tone_11025_mono_test1.base64.txt",
        sample_rate: 11025,
        channels: 1,
        algorithm: 0,
        silence_threshold: None,
    },
    // TEST3 (chroma interpolation, frame_overlap 0), 8 s PCM.
    Fixture {
        name: "tone_11025_mono_test3",
        pcm: "tests/chromaprint/tone_11025_mono_test3.pcm.hex",
        raw: "tests/chromaprint/tone_11025_mono_test3.raw.hex",
        compressed: "tests/chromaprint/tone_11025_mono_test3.compressed.hex",
        base64: "tests/chromaprint/tone_11025_mono_test3.base64.txt",
        sample_rate: 11025,
        channels: 1,
        algorithm: 2,
        silence_threshold: None,
    },
    // TEST5 (2048-sample frames), same PCM as tone_11025_mono.
    Fixture {
        name: "tone_11025_mono_test5",
        pcm: "tests/chromaprint/tone_11025_mono.pcm.hex",
        raw: "tests/chromaprint/tone_11025_mono_test5.raw.hex",
        compressed: "tests/chromaprint/tone_11025_mono_test5.compressed.hex",
        base64: "tests/chromaprint/tone_11025_mono_test5.base64.txt",
        sample_rate: 11025,
        channels: 1,
        algorithm: 4,
        silence_threshold: None,
    },
];

/// Feed the PCM through the muxer in odd-sized (but always whole-sample)
/// packets so the AudioProcessor leftover path is exercised.
fn run_mux(f: &Fixture, format: FingerprintFormat) -> Vec<u8> {
    let pcm = load_hex(f.pcm);
    let mut ctx = AVFormatContext::new(f.name);
    let st = ctx.new_stream();
    st.codecpar.sample_rate = f.sample_rate;
    st.codecpar.ch_layout.nb_channels = f.channels;

    let mut mux = ChromaprintMuxer::new();
    mux.set_algorithm(f.algorithm);
    mux.set_fp_format(format);
    if let Some(t) = f.silence_threshold {
        mux.set_silence_threshold(t);
    }

    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));

    let mut off = 0usize;
    let mut step = 1024usize;
    while off < pcm.len() {
        let end = (off + step).min(pcm.len());
        let pkt = AVPacket::new(&pcm[off..end]);
        mux.write_packet(&mut ctx, &mut io, &pkt)
            .unwrap_or_else(|e| panic!("{}: packet at {off} error {e}", f.name));
        off = end;
        step = (step * 7 + 512) % 8192 + 2;
    }

    mux.write_trailer(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{}: trailer error {e}", f.name));
    io.into_bytes()
}

#[test]
fn oracle_chromaprint_byte_identical() {
    for f in FIXTURES {
        let raw = load_hex(f.raw);
        let compressed = load_hex(f.compressed);
        let base64 = std::fs::read_to_string(f.base64)
            .unwrap_or_else(|e| panic!("{}: {e}", f.base64));
        let base64 = base64.trim_end_matches(['\n', '\r']).as_bytes();

        assert_eq!(
            run_mux(f, FingerprintFormat::Raw),
            raw,
            "{}: raw fingerprint",
            f.name
        );
        assert_eq!(
            run_mux(f, FingerprintFormat::Compressed),
            compressed,
            "{}: compressed fingerprint",
            f.name
        );
        assert_eq!(
            run_mux(f, FingerprintFormat::Base64),
            base64,
            "{}: base64 fingerprint",
            f.name
        );
    }
}

/// The base64 reference must be the URL-safe base64 of the compressed
/// reference (guards against a fixture generation mistake), and the compressed
/// header must carry the same 24-bit size as the raw u32 array.
#[test]
fn oracle_chromaprint_references_are_consistent() {
    for f in FIXTURES {
        let raw = load_hex(f.raw);
        let compressed = load_hex(f.compressed);
        let base64 = std::fs::read_to_string(f.base64)
            .unwrap_or_else(|e| panic!("{}: {e}", f.base64));
        let base64 = base64.trim_end_matches(['\n', '\r']);
        assert_eq!(
            base64_decode(base64.as_bytes()),
            compressed,
            "{}: base64 vs compressed",
            f.name
        );
        if !compressed.is_empty() {
            let size = ((compressed[1] as usize) << 16)
                | ((compressed[2] as usize) << 8)
                | compressed[3] as usize;
            assert_eq!(size, raw.len() / 4, "{}: header size", f.name);
        }
    }
}

/// Minimal URL-safe base64 decoder (no padding).
fn base64_decode(data: &[u8]) -> Vec<u8> {
    const REV: [i8; 256] = {
        let mut rev = [-1i8; 256];
        let chars = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut i = 0usize;
        while i < chars.len() {
            rev[chars[i] as usize] = i as i8;
            i += 1;
        }
        rev
    };
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 4 <= data.len() {
        let b0 = REV[data[i] as usize] as u32;
        let b1 = REV[data[i + 1] as usize] as u32;
        let b2 = REV[data[i + 2] as usize] as u32;
        let b3 = REV[data[i + 3] as usize] as u32;
        out.push(((b0 << 2) | (b1 >> 4)) as u8);
        out.push((((b1 << 4) & 255) | (b2 >> 2)) as u8);
        out.push((((b2 << 6) & 255) | b3) as u8);
        i += 4;
    }
    match data.len() - i {
        3 => {
            let b0 = REV[data[i] as usize] as u32;
            let b1 = REV[data[i + 1] as usize] as u32;
            let b2 = REV[data[i + 2] as usize] as u32;
            out.push(((b0 << 2) | (b1 >> 4)) as u8);
            out.push((((b1 << 4) & 255) | (b2 >> 2)) as u8);
        }
        2 => {
            let b0 = REV[data[i] as usize] as u32;
            let b1 = REV[data[i + 1] as usize] as u32;
            out.push(((b0 << 2) | (b1 >> 4)) as u8);
        }
        _ => {}
    }
    out
}

/// Header/parameter errors must match the C muxer exactly.
#[test]
fn oracle_chromaprint_parameter_errors() {
    fn ctx_with(sample_rate: i32, channels: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("chromaprint");
        let st = ctx.new_stream();
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.ch_layout.nb_channels = channels;
        ctx
    }

    // > 2 channels -> AVERROR(EINVAL).
    let mut ctx = ctx_with(11025, 3);
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
        Err(-22)
    );
    assert!(io.as_bytes().is_empty());

    // sample_rate < 1000 -> AVERROR(EINVAL).
    let mut ctx = ctx_with(999, 1);
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
        Err(-22)
    );

    // sample_rate == 1000 passes the FFmpeg check but chromaprint_start
    // rejects it (AudioProcessor::Reset requires > 1000) -> AVERROR_EXTERNAL.
    let mut ctx = ctx_with(1000, 1);
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
        Err(rustmpeg_util::error::AVERROR_EXTERNAL)
    );

    // silence_threshold without algorithm 3 -> AVERROR_EXTERNAL.
    let mut ctx = ctx_with(11025, 1);
    let mut io = MemoryIo::new_writable();
    let mut mux = ChromaprintMuxer::new();
    mux.set_silence_threshold(50);
    assert_eq!(
        mux.write_header(&mut ctx, &mut io),
        Err(rustmpeg_util::error::AVERROR_EXTERNAL)
    );

    // silence_threshold with algorithm 3 -> OK.
    let mut ctx = ctx_with(11025, 1);
    let mut io = MemoryIo::new_writable();
    let mut mux = ChromaprintMuxer::new();
    mux.set_algorithm(CHROMAPRINT_ALGORITHM_TEST4);
    mux.set_silence_threshold(50);
    mux.write_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.format_name, "chromaprint");
    assert_eq!(ctx.format_long_name, "Chromaprint");

    // write_trailer before write_header -> AVERROR_EXTERNAL.
    let mut ctx = ctx_with(11025, 1);
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ChromaprintMuxer::new().write_trailer(&mut ctx, &mut io),
        Err(rustmpeg_util::error::AVERROR_EXTERNAL)
    );
}
