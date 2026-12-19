//! Differential oracle tests for the VOC compliance and unknown-codec-tag
//! fallback behaviour (`FFmpeg` release/9.1), against the system `FFmpeg`
//! 9.1 (Gyan full build).
//!
//! Feature 1 - `strict_std_compliance` in `validate_codec_tag()`
//! (`libavformat/mux.c`):
//! - `ffmpeg -i u8_mono.voc -c copy -tag:a 0x1234 -f voc out.voc` fails with
//!   `Tag 4[18][0][0] incompatible with output codec id '65541' ... Invalid
//!   data found when processing input` (the id is in the table with another
//!   tag and strictness is normal).
//! - `-strict unofficial` (-1) and `-strict experimental` (-2) succeed and
//!   write identical bytes, embedded as `strict_unofficial.voc.hex`
//!   (block 9, tag 0x1234, the u8 payload).
//! - `-strict strict` (1) fails exactly like normal.
//!
//! Feature 2 - the `s->audio_codec_id` fallback for an unknown codec tag in
//! `ff_voc_get_packet()` (`libavformat/voc_packet.c`):
//! - `unknown_block1.voc` is hand-assembled: a block-1 sound block whose
//!   codec byte (5) is absent from `ff_voc_codec_tags`. ffprobe 9.1 accepts it
//!   as a valid file.
//! - `ffmpeg -i unknown_block1.voc -f null -` logs `unknown codec tag` at
//!   error level, reports `Audio: none` and exits -22 when no decoder exists;
//!   `ffprobe -show_packets` still lists the packet (4 bytes, pts 0, pos 32)
//!   because the payload is read by the next `read_packet` call once
//!   `remaining_size` is set.
//! - `ffmpeg -acodec pcm_u8 -i unknown_block1.voc -f null -` exits 0: the
//!   demuxer only warns and the core's `force_codec_ids()` applies the
//!   caller-provided codec after the packet is read.
//! - `s8_unknown_tag.voc` (`tests/voc_extra`, block 9 tag 0x1234) shows the
//!   same two paths with a 160-byte packet at pos 42.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_voc::{
    FF_COMPLIANCE_EXPERIMENTAL, FF_COMPLIANCE_NORMAL, FF_COMPLIANCE_UNOFFICIAL, VocDemuxer,
    VocMuxer,
};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn audio_par(codec_id: i32, tag: u32, rate: i32, ch: i32, bits: i32) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("o.voc");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    st.codecpar.codec_tag = tag;
    st.codecpar.sample_rate = rate;
    st.codecpar.ch_layout.nb_channels = ch;
    st.codecpar.bits_per_coded_sample = bits;
    ctx
}

/// `ffmpeg -i u8_mono.voc -c copy -tag:a 0x1234 -strict unofficial -f voc
/// out.voc` (identical for `-strict experimental`). The stream reaching the
/// muxer has bits_per_coded_sample 8 from `avformat_find_stream_info`.
#[test]
fn oracle_compliance_mux_strict_unofficial_bytes() {
    let data = load_hex("tests/voc_compliance/strict_unofficial.voc.hex");
    assert_eq!(data[26], 0x09, "expected a NEW_VOICE_DATA block");
    let len = u32::from_le_bytes([data[27], data[28], data[29], 0]) as usize;
    let payload = data[42..42 + (len - 12)].to_vec();

    for strict in [FF_COMPLIANCE_UNOFFICIAL, FF_COMPLIANCE_EXPERIMENTAL] {
        let mut ctx = audio_par(AV_CODEC_ID_PCM_U8, 0x1234, 8000, 1, 8);
        let mut out = MemoryIo::new_writable();
        let mut mux = VocMuxer::new();
        mux.strict_std_compliance = strict;
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_packet(&mut ctx, &mut out, &AVPacket::new(&payload))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), data, "-strict {strict}");
    }

    // Normal (the default) and stricter reject the tag pair at header time.
    for strict in [FF_COMPLIANCE_NORMAL, 1] {
        let mut ctx = audio_par(AV_CODEC_ID_PCM_U8, 0x1234, 8000, 1, 8);
        let mut out = MemoryIo::new_writable();
        let mut mux = VocMuxer::new();
        mux.strict_std_compliance = strict;
        assert_eq!(
            mux.write_header(&mut ctx, &mut out).unwrap_err(),
            AVERROR_INVALIDDATA,
            "-strict {strict}"
        );
    }
}

/// Demux one packet from an unknown-codec-tag file, `audio_codec_id` as the
/// CLI would set it (`AV_CODEC_ID_NONE` = no `-acodec`).
fn read_unknown_tag(data: &[u8], audio_codec_id: i32) -> (Result<AVPacket, i32>, AVFormatContext) {
    let mut d = VocDemuxer::new();
    d.audio_codec_id = audio_codec_id;
    let mut ctx = AVFormatContext::new("unknown.voc");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).unwrap();
    let p = d.read_packet(&mut ctx, &mut io);
    (p, ctx)
}

#[test]
fn oracle_compliance_unknown_tag_block1() {
    let data = load_hex("tests/voc_compliance/unknown_block1.voc.hex");

    // No -acodec: error-level "unknown codec tag" -> EINVAL.
    let (p, ctx) = read_unknown_tag(&data, AV_CODEC_ID_NONE);
    assert_eq!(p.unwrap_err(), -22);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 1);

    // ... but a second read returns the payload (ffprobe prints the packet
    // at pos 32 even though it logged the error).
    let mut d = VocDemuxer::new();
    let mut ctx = AVFormatContext::new("unknown.voc");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -22);
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.data(), &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(p.pts, 0);
    assert_eq!(p.pos, 32);

    // -acodec pcm_u8: warning only, the packet is returned.
    let (p, ctx) = read_unknown_tag(&data, AV_CODEC_ID_PCM_U8);
    let p = p.unwrap();
    assert_eq!(p.data(), &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(p.pts, 0);
    assert_eq!(p.pos, 32);
    // force_codec_ids() lives in the core, after the demuxer returns.
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
}

/// Block 9 with sample rate `0x80000000`. `avpriv_set_pts_info(st, 64, 1,
/// 2^31)` reduces to `1/INT_MAX` ("st:0 has too large timebase, reducing" in
/// ffprobe 9.1, which reports `sample_rate=-2147483648` and
/// `time_base=1/2147483647`), then `ff_voc_get_packet` fails with
/// `AVERROR_INVALIDDATA` ("Invalid sample rate").
#[test]
fn oracle_compliance_block9_rate_int_min() {
    let data = load_hex("tests/voc_compliance/block9_rate_int_min.voc.hex");
    let mut d = VocDemuxer::new();
    let mut ctx = AVFormatContext::new("rate.voc");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(ctx.streams[0].codecpar.sample_rate, i32::MIN);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, i32::MAX));
}

/// Block 9 with sample rate `0xFFFFFFFF` (-1 as `int`, `2^32-1` as the
/// `unsigned` parameter). `av_reduce(1, 2^32-1, INT_MAX)` cannot represent the
/// time base and yields `0/1`; ffprobe 9.1 logs "st:0 has too large timebase,
/// reducing" and "Ignoring attempt to set invalid timebase 0/1", reports
/// `sample_rate=-1` with the default `time_base=1/90000`, and the demuxer
/// fails with `AVERROR_INVALIDDATA`.
#[test]
fn oracle_compliance_block9_rate_minus1() {
    let data = load_hex("tests/voc_compliance/block9_rate_minus1.voc.hex");
    let mut d = VocDemuxer::new();
    let mut ctx = AVFormatContext::new("rate.voc");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    assert_eq!(ctx.streams[0].codecpar.sample_rate, -1);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 90_000));
    assert_eq!(ctx.streams[0].pts_wrap_bits, 33);
}

#[test]
fn oracle_compliance_unknown_tag_block9() {
    let data = load_hex("tests/voc_extra/s8_unknown_tag.voc.hex");

    let (p, ctx) = read_unknown_tag(&data, AV_CODEC_ID_NONE);
    assert_eq!(p.unwrap_err(), -22);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);

    let mut d = VocDemuxer::new();
    let mut ctx = AVFormatContext::new("unknown.voc");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -22);
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.data().len(), 160);
    assert_eq!(p.pts, 0);
    assert_eq!(p.pos, 42);

    let (p, ctx) = read_unknown_tag(&data, AV_CODEC_ID_PCM_U8);
    let p = p.unwrap();
    assert_eq!(p.data().len(), 160);
    assert_eq!(p.pos, 42);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
}
