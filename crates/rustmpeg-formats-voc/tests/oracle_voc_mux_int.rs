//! Differential oracle tests for the VOC muxer's C `int` arithmetic
//! (`vocenc.c`, `FFmpeg` release/9.1), against the system `FFmpeg` 9.1 (Gyan
//! full build).
//!
//! `voc_write_packet` computes the block-8 rate word and the block-1 rate byte
//! with plain C `int` expressions:
//!
//! ```text
//! avio_wl16(pb, 65536 - (256000000 + sample_rate * channels / 2) /
//!                           (sample_rate * channels));
//! avio_w8 (pb, 256 - (1000000 + sample_rate / 2) / sample_rate);
//! ```
//!
//! Signed overflow wraps on the GCC/x86 build the oracle runs on, so a large
//! sample rate produces a wrapped divisor instead of the mathematical value.
//! The fixtures were produced by patching the sample-rate (and byte-rate)
//! fields of a real WAV file and remuxing it:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.01" \
//!        -c:a pcm_u8 -ac 2 base.wav
//! # patch base.wav offset 24 (sample rate, u32 LE) and 28 (byte rate)
//! ffmpeg -i patched.wav -c copy -f voc out.voc
//! ```
//!
//! - `mux_int_overflow.voc.hex`: sample rate `INT_MAX` (2147483647), stereo.
//!   `sample_rate * channels` wraps to -2, the rate word is `0x1FFF`.
//! - `mux_int_add_overflow.voc.hex`: sample rate 2000000000, stereo.
//!   `sample_rate * channels / 2 + 256000000` wraps; the rate word is
//!   `0x0000`.
//!
//! Both VOC files are 201 bytes: 26-byte header, 8-byte extended block,
//! 6-byte voice block header and the 160-byte u8 payload (plus the EOF byte).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_formats_voc::VocMuxer;
use rustmpeg_util::AVPacket;

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

/// `voc_write_header` + one `voc_write_packet` + trailer for a PCM U8 stream.
fn mux_u8(rate: i32, channels: i32, payload: &[u8]) -> Result<Vec<u8>, i32> {
    let mut ctx = AVFormatContext::new("o.voc");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8);
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.bits_per_coded_sample = 8;
    }
    let mut out = MemoryIo::new_writable();
    let mut mux = VocMuxer::new();
    mux.write_header(&mut ctx, &mut out)?;
    mux.write_packet(&mut ctx, &mut out, &AVPacket::new(payload))?;
    mux.write_trailer(&mut ctx, &mut out)?;
    Ok(out.into_bytes())
}

/// The payload of a fixture (after the block-1 header at offset 40).
fn payload(expected: &[u8]) -> &[u8] {
    assert_eq!(expected[26], 0x08, "expected an EXTENDED block");
    &expected[40..expected.len() - 1]
}

#[test]
fn oracle_voc_mux_int_mul_overflow() {
    // sample_rate = INT_MAX, channels = 2.
    let expected = load_hex("tests/fixtures/mux_int_overflow.voc.hex");
    let bytes = mux_u8(2_147_483_647, 2, payload(&expected)).unwrap();
    // Targeted check: the wrapped extended-block rate word.
    assert_eq!(u16::from_le_bytes([bytes[30], bytes[31]]), 0x1FFF);
    assert_eq!(bytes, expected, "INT_MAX stereo");
}

#[test]
fn oracle_voc_mux_int_add_overflow() {
    // sample_rate = 2000000000, channels = 2.
    let expected = load_hex("tests/fixtures/mux_int_add_overflow.voc.hex");
    let bytes = mux_u8(2_000_000_000, 2, payload(&expected)).unwrap();
    assert_eq!(u16::from_le_bytes([bytes[30], bytes[31]]), 0x0000);
    assert_eq!(bytes, expected, "2000000000 Hz stereo");
}

/// Negative rates are not rejected: the C expression is evaluated with
/// truncating division. (Not oracleable through the WAV demuxer, which
/// rejects negative sample rates; the values are the literal C result.)
#[test]
fn negative_rate_uses_c_int_math() {
    let bytes = mux_u8(-8000, 2, &[0u8; 4]).unwrap();
    // 65536 - (256000000 - 8000) / -16000 = 65536 + 15999 -> 0x3E7F.
    assert_eq!(u16::from_le_bytes([bytes[30], bytes[31]]), 0x3E7F);
    // 256 - (1000000 - 4000) / -8000 = 256 + 124 -> 0x7C.
    assert_eq!(bytes[38], 0x7C);
}

/// Upstream would divide by zero (SIGFPE) for these; the port returns
/// `AVERROR(EINVAL)` instead (documented defensive deviation).
#[test]
fn zero_denominator_is_rejected() {
    assert_eq!(mux_u8(0, 2, &[0u8; 4]).unwrap_err(), -22);
    // sample_rate * channels wraps to 0 for the extended block.
    assert_eq!(mux_u8(i32::MIN, 2, &[0u8; 4]).unwrap_err(), -22);
    // Mono skips the extended block; the voice block divides by the rate.
    assert_eq!(mux_u8(0, 1, &[0u8; 4]).unwrap_err(), -22);
}
