//! Byte-exact oracle test for the `framecrc` testing muxer
//! (`libavformat/framecrcenc.c`, FFmpeg release/9.1).
//!
//! # Oracle
//!
//! The reference bytes were produced by a `gcc -O2 -fwrapv` build of the
//! *verbatim* `libavformat/framecrcenc.c` + `libavformat/framehash.c`
//! against minimal stub headers (`tests/framecrcenc/harness/`), driven by
//! `harness.c`, which hand-builds the `AVFormatContext` state and dumps the
//! exact output of `ff_framecrc_muxer.write_header` / `write_packet` plus
//! the return codes:
//!
//! ```text
//! cd tests/framecrcenc/harness
//! gcc -O2 -fwrapv -I. framecrcenc.c framehash.c harness.c -o harness
//! ./harness ..
//! ```
//!
//! `tests/framecrcenc/<name>.txt` is the raw muxer output and
//! `tests/framecrcenc/retcodes.txt` holds `<name> <header> <packet>
//! <trailer> <len>` per scenario.
//!
//! The stub harness was cross-validated two ways against real FFmpeg 9.1
//! (commit 08fe207):
//!
//! * a second harness linked against the release/9.1 static libraries
//!   (`/home/vscode/ffmpeg9-inst/lib/libavformat.a`) drives the muxer
//!   through the public API (`avformat_alloc_output_context2` +
//!   `avformat_write_header` + `av_write_frame` + `av_write_trailer`).
//!   The `realapi`, `audio_api`, `bitexact`, `software`, `extradata` and
//!   `flags` scenarios are byte-identical to the stub harness.  Two
//!   public-API quirks shaped those scenarios: `prepare_input_packet`
//!   ORs `AV_PKT_FLAG_KEY` into every packet of an intra-only stream
//!   (rawvideo/PCM), so `audio_api` uses only key packets (the `video`
//!   scenario covers `flags == 0`); and a flags value with bit 0x2000
//!   (`AV_PKT_FLAG_UNCODED_FRAME`) makes the framework interpret the
//!   payload as an `AVFrame *`, so `flags` uses 0xFFF where `video`
//!   exercises -1;
//! * the live ffmpeg 9.1 CLI
//!   (`ffmpeg -v error -f rawvideo -pix_fmt yuv420p -s 16x8 -i in.yuv
//!   -c copy -f framecrc -`) matches the `cli_frames` fixture end to end
//!   (rawvideo demuxer packets replayed through [`FrameCrcMuxer`]).
//!
//! This test replays every scenario through
//! [`rustmpeg_formats_raw::framecrcenc::FrameCrcMuxer`] and compares the
//! bytes and return codes.  Tests never invoke C or ffmpeg.
//!
//! # Coverage
//!
//! * Empty context (header only, no streams).
//! * Video stream: extradata, timestamp extremes (`AV_NOPTS_VALUE`,
//!   `INT64_MIN`/`INT64_MAX`, negative), every flag combination.
//! * Audio streams: native stereo / 5.1 / 5.1(side) and UNSPEC channel
//!   layouts, mono, sample rates.
//! * Extradata lines for video / audio / data streams, one stream without.
//! * Every side-data type the little-endian switch cares about, unknown
//!   types (`(null)`), zero-size payloads, multiple entries per packet.
//! * Lines longer than 255 bytes truncated mid-entry (C `char buf[256]`).
//! * `AVFMT_FLAG_BITEXACT` suppressing the `#software:` line.
//! * Mixed video/audio/data/subtitle/attachment/unknown streams.
//! * `stream_index` printed verbatim (no validation).
//! * A 10000-byte payload (> 5552 bytes, the adler32 NMAX block size).
//! * End-to-end rawvideo demux -> framecrc mux vs the live ffmpeg CLI.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_ATTACHMENT, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE,
    AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_S16BE,
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_RAWVIDEO,
};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::flags::BITEXACT;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::framecrcenc::{
    framecrc_write_header, framecrc_write_packet, FrameCrcMuxer, FRAMECRC_MUXER_FLAGS,
};
use rustmpeg_formats_raw::RawvideoDemuxer;
use rustmpeg_util::codec_par::{
    AV_PKT_DATA_AUDIO_SERVICE_TYPE, AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
    AV_PKT_DATA_CPB_PROPERTIES, AV_PKT_DATA_DISPLAYMATRIX, AV_PKT_DATA_DYNAMIC_HDR10_PLUS,
    AV_PKT_DATA_FALLBACK_TRACK, AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
    AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
    AV_PKT_DATA_MASTERING_DISPLAY_METADATA, AV_PKT_DATA_NEW_EXTRADATA,
    AV_PKT_DATA_PALETTE, AV_PKT_DATA_PRFT, AV_PKT_DATA_REPLAYGAIN, AV_PKT_DATA_S12M_TIMECODE,
    AV_PKT_DATA_SKIP_SAMPLES, AV_PKT_DATA_SPHERICAL, AV_PKT_DATA_STEREO3D,
};
use rustmpeg_util::{
    av_adler32_update, AVPacket, AV_PIX_FMT_YUV420P, AVRational, AVERROR_EOF, AV_NOPTS_VALUE,
};

// ---------------------------------------------------------------------------
// Scenario builders (mirror tests/framecrcenc/harness/harness.c exactly)
// ---------------------------------------------------------------------------

fn add_stream(
    ctx: &mut AVFormatContext,
    codec_type: i32,
    codec_id: i32,
) -> usize {
    let idx = ctx.streams.len();
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(codec_type, codec_id);
    idx
}

fn set_native(st: &mut rustmpeg_format_core::context::AVStream, nb_channels: i32, mask: u64) {
    st.codecpar.ch_layout = ChannelLayout { mask, nb_channels };
}

fn set_unspec(st: &mut rustmpeg_format_core::context::AVStream, nb_channels: i32) {
    st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels };
}

fn set_extradata(st: &mut rustmpeg_format_core::context::AVStream, data: &[u8]) {
    st.codecpar.extradata = data.to_vec();
}

fn pkt(data: &[u8]) -> AVPacket {
    AVPacket::new(data)
}

fn sd(type_: i32, data: &[u8]) -> (i32, Vec<u8>) {
    (type_, data.to_vec())
}

/// 0: completely empty context.
fn build_empty(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let _ = ctx;
    Vec::new()
}

/// 1: one video stream, extradata, timestamp/flag extremes.
fn build_video(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    set_extradata(st, b"abc");

    let d0 = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
    let mut packets = Vec::new();

    let mut p = pkt(&d0);
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);

    let mut p = pkt(&d0);
    p.pts = 1; p.dts = 1; p.duration = 1; p.flags = 0;
    packets.push(p);

    let mut p = pkt(&d0[..5]);
    p.pts = -1; p.dts = -1; p.duration = -1; p.flags = 0x2;
    packets.push(p);

    let mut p = pkt(&[]);
    p.pts = AV_NOPTS_VALUE; p.dts = AV_NOPTS_VALUE; p.duration = AV_NOPTS_VALUE; p.flags = 0x10;
    packets.push(p);

    let mut p = pkt(&d0[..3]);
    p.pts = i64::MAX; p.dts = i64::MIN; p.duration = i64::MAX; p.flags = 0x3;
    packets.push(p);

    let mut p = pkt(&d0[..1]);
    p.pts = 123456789012345; p.dts = -987654321098765; p.duration = 0; p.flags = -1;
    packets.push(p);

    let buf: Vec<u8> = (0..100u32).map(|i| 0x10u8.wrapping_add((i * 7) as u8)).collect();
    let mut p = pkt(&buf);
    p.pts = 5; p.dts = 5; p.duration = 0; p.flags = 0x1;
    packets.push(p);

    packets
}

/// 2: audio streams: native stereo / 5.1 / 5.1(side) and UNSPEC layouts.
fn build_audio(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let i0 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    let i1 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE);
    let i2 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    let i3 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    {
        let st = &mut ctx.streams[i0];
        st.time_base = AVRational::new(1, 44100);
        st.codecpar.sample_rate = 44100;
        set_native(st, 2, 0x3);
    }
    {
        let st = &mut ctx.streams[i1];
        st.time_base = AVRational::new(1, 48000);
        st.codecpar.sample_rate = 48000;
        set_unspec(st, 2);
    }
    {
        let st = &mut ctx.streams[i2];
        st.time_base = AVRational::new(1, 48000);
        st.codecpar.sample_rate = 48000;
        set_native(st, 6, 0x3F);
    }
    {
        let st = &mut ctx.streams[i3];
        st.time_base = AVRational::new(1, 48000);
        st.codecpar.sample_rate = 48000;
        set_native(st, 6, 0x60F);
    }

    let mut packets = Vec::new();
    let mut p = pkt(b"abcd");
    p.stream_index = 0; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    let mut p = pkt(b"abcdefgh");
    p.stream_index = 1; p.pts = 0; p.dts = 0; p.duration = 2; p.flags = 0;
    packets.push(p);
    let mut p = pkt(b"abcdefghijkl");
    p.stream_index = 2; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    let mut p = pkt(&[]);
    p.stream_index = 0; p.pts = 1; p.dts = 1; p.duration = 1; p.flags = 0;
    packets.push(p);
    let buf: Vec<u8> = (0..100u32).map(|i| 0x20u8.wrapping_add((i * 7) as u8)).collect();
    let mut p = pkt(&buf);
    p.stream_index = 1; p.pts = -5; p.dts = -5; p.duration = -1; p.flags = 0x10;
    packets.push(p);
    let mut p = pkt(b"1234567890");
    p.stream_index = 3; p.pts = 7; p.dts = 7; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    packets
}

/// 3: extradata lines for video / audio / data streams, one stream without.
fn build_extradata(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let i0 = add_stream(ctx, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    let i1 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    let i2 = add_stream(ctx, AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
    let i3 = add_stream(ctx, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    {
        let st = &mut ctx.streams[i0];
        st.time_base = AVRational::new(1, 25);
        st.sample_aspect_ratio = AVRational::new(0, 1);
        st.codecpar.width = 16;
        st.codecpar.height = 8;
        set_extradata(st, &[0x42]);
    }
    {
        let st = &mut ctx.streams[i1];
        st.time_base = AVRational::new(1, 8000);
        st.codecpar.sample_rate = 8000;
        set_native(st, 1, 0x4);
        let e1: Vec<u8> = (0..100u32).map(|i| i as u8).collect();
        set_extradata(st, &e1);
    }
    {
        let st = &mut ctx.streams[i2];
        st.time_base = AVRational::new(1, 1000);
        set_extradata(st, &[0xDE, 0xAD, 0xBE, 0xEF]);
    }
    {
        let st = &mut ctx.streams[i3];
        st.time_base = AVRational::new(1, 30);
        st.sample_aspect_ratio = AVRational::new(1, 1);
        st.codecpar.width = 32;
        st.codecpar.height = 16;
    }

    let mut packets = Vec::new();
    for (i, data) in [b"v0".as_slice(), b"a0".as_slice(), b"d0".as_slice(), b"v1".as_slice()]
        .into_iter()
        .enumerate()
    {
        let mut p = pkt(data);
        p.stream_index = i as i32;
        p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
        packets.push(p);
    }
    packets
}

/// 4: every side-data type the little-endian switch cares about.
fn build_sidedata(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;

    // Mirrors the C initialisers: `{ 0x01 }` sets only the first byte and
    // zero-fills the rest.
    let sd_palette = [1u8, 2, 3, 4];
    let sd_rg = [0x10u8, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17];
    let sd_dm = [0u8; 36];
    let sd_3d = [0u8, 0, 0, 1];
    let sd_ast = [2u8];
    let sd_ft = [0xFFu8; 4];
    let mut sd_cpb = [0u8; 24];
    sd_cpb[0] = 0x01;
    let mut sd_md = [0u8; 24];
    sd_md[0] = 0x02;
    let mut sd_sph = [0u8; 20];
    sd_sph[0] = 0x03;
    let mut sd_cll = [0u8; 8];
    sd_cll[0] = 0x04;
    let mut sd_tc = [0u8; 8];
    sd_tc[0] = 0x05;
    let mut sd_hdr = [0u8; 100];
    sd_hdr[0] = 0x06;
    let mut sd_prft = [0u8; 16];
    sd_prft[0] = 0x07;
    let mut sd_iamf = [0u8; 10];
    sd_iamf[0] = 0x08;
    let sd_unk = [0x09u8, 0, 0];

    let types: [i32; 20] = [
        AV_PKT_DATA_PALETTE,
        AV_PKT_DATA_REPLAYGAIN,
        AV_PKT_DATA_DISPLAYMATRIX,
        AV_PKT_DATA_STEREO3D,
        AV_PKT_DATA_AUDIO_SERVICE_TYPE,
        AV_PKT_DATA_FALLBACK_TRACK,
        AV_PKT_DATA_CPB_PROPERTIES,
        AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
        AV_PKT_DATA_SPHERICAL,
        AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
        AV_PKT_DATA_S12M_TIMECODE,
        AV_PKT_DATA_DYNAMIC_HDR10_PLUS,
        AV_PKT_DATA_PRFT,
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
        AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
        AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
        999, // unknown type: av_packet_side_data_name() == NULL
        AV_PKT_DATA_PALETTE, // zero-size
        AV_PKT_DATA_NEW_EXTRADATA,
        AV_PKT_DATA_SKIP_SAMPLES,
    ];
    // Slices mirror the C sizes[] array: IAMF demixing is 0 bytes, recon
    // gain 5 bytes, the second palette entry 0 bytes.
    let datas: [&[u8]; 20] = [
        &sd_palette, &sd_rg, &sd_dm, &sd_3d, &sd_ast, &sd_ft, &sd_cpb, &sd_md,
        &sd_sph, &sd_cll, &sd_tc, &sd_hdr, &sd_prft, &sd_iamf, &sd_iamf[..0], &sd_iamf[..5],
        &sd_unk, &sd_palette[..0], &sd_rg, &sd_dm,
    ];

    let mut packets = Vec::new();
    for i in 0..20 {
        let mut p = pkt(&sd_palette);
        p.pts = i as i64; p.dts = i as i64; p.duration = 1; p.flags = 0x1;
        p.side_data = vec![sd(types[i], datas[i])];
        packets.push(p);
    }

    // one packet with three side-data entries
    let mut p = pkt(&sd_palette);
    p.pts = 100; p.dts = 100; p.duration = 1; p.flags = 0x1;
    p.side_data = vec![
        sd(AV_PKT_DATA_PALETTE, &sd_palette),
        sd(AV_PKT_DATA_REPLAYGAIN, &sd_rg),
        sd(AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, &sd_iamf[..2]),
    ];
    packets.push(p);

    // control: no side data at all
    let mut p = pkt(&sd_palette);
    p.pts = 101; p.dts = 101; p.duration = 1; p.flags = 0;
    packets.push(p);

    packets
}

/// 5: lines longer than 255 bytes are truncated mid-entry.
fn build_truncation(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;

    let mut packets = Vec::new();

    // 10 IAMF demixing entries: ~59 bytes each -> ~600 byte line.
    let mut p = pkt(b"x");
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..10).map(|_| sd(AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM, &[])).collect();
    packets.push(p);

    // 4 HDR10+ entries: ~65 bytes each -> ~290 byte line.
    let mut p = pkt(b"x");
    p.pts = 1; p.dts = 1; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..4).map(|_| sd(AV_PKT_DATA_DYNAMIC_HDR10_PLUS, &[])).collect();
    packets.push(p);

    // 3 HDR10+ entries: ~195 + base -> fits.
    let mut p = pkt(b"x");
    p.pts = 2; p.dts = 2; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..3).map(|_| sd(AV_PKT_DATA_DYNAMIC_HDR10_PLUS, &[])).collect();
    packets.push(p);

    // 1 HDR10+ entry + F= suffix + S= -> fits with newline.
    let mut p = pkt(b"x");
    p.pts = 3; p.dts = 3; p.duration = 1; p.flags = 0x2;
    p.side_data = vec![sd(AV_PKT_DATA_DYNAMIC_HDR10_PLUS, &[])];
    packets.push(p);

    // 5 unknown-type entries (name "(null)"): ~30 bytes each -> ~180.
    let mut p = pkt(b"x");
    p.pts = 4; p.dts = 4; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..5).map(|_| sd(999, &[])).collect();
    packets.push(p);

    // 9 unknown-type entries: ~270 -> truncation.
    let mut p = pkt(b"x");
    p.pts = 5; p.dts = 5; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..9).map(|_| sd(999, &[])).collect();
    packets.push(p);

    packets
}

/// 6: AVFMT_FLAG_BITEXACT suppresses the "#software:" line.
fn build_bitexact(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    ctx.flags = BITEXACT;
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    let mut p = pkt(b"bitexact");
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    vec![p]
}

/// 7: no BITEXACT: the "#software: Lavf63.16.100" line is emitted.
fn build_software(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    let mut p = pkt(b"software");
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    vec![p]
}

/// 8: video + audio + data + subtitle + attachment + unknown streams,
///    extradata, side data and flags all at once.
fn build_mixed(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let i0 = add_stream(ctx, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    let i1 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    let i2 = add_stream(ctx, AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
    let i3 = add_stream(ctx, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_NONE);
    let i4 = add_stream(ctx, AVMEDIA_TYPE_ATTACHMENT, AV_CODEC_ID_NONE);
    let i5 = add_stream(ctx, AVMEDIA_TYPE_UNKNOWN, AV_CODEC_ID_NONE);
    {
        let st = &mut ctx.streams[i0];
        st.time_base = AVRational::new(1, 25);
        st.sample_aspect_ratio = AVRational::new(1, 1);
        st.codecpar.width = 16;
        st.codecpar.height = 8;
        set_extradata(st, &[0x01, 0x02, 0x03, 0x04]);
    }
    {
        let st = &mut ctx.streams[i1];
        st.time_base = AVRational::new(1, 44100);
        st.codecpar.sample_rate = 44100;
        set_native(st, 2, 0x3);
    }
    for i in [i2, i3, i4, i5] {
        ctx.streams[i].time_base = AVRational::new(1, 1000);
    }

    let mut packets = Vec::new();
    let mut p = pkt(b"frame0");
    p.stream_index = 0; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    p.side_data = vec![sd(AV_PKT_DATA_PALETTE, &[0x01, 0x02, 0x03, 0x04])];
    packets.push(p);
    let mut p = pkt(b"samp0");
    p.stream_index = 1; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    let mut p = pkt(b"data0");
    p.stream_index = 2; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0;
    packets.push(p);
    let mut p = pkt(b"sub0");
    p.stream_index = 3; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    let mut p = pkt(b"att0");
    p.stream_index = 4; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0;
    packets.push(p);
    let mut p = pkt(b"unk0");
    p.stream_index = 5; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0;
    packets.push(p);
    let mut p = pkt(b"frame1");
    p.stream_index = 0; p.pts = 1; p.dts = 1; p.duration = 1; p.flags = 0;
    packets.push(p);
    packets
}

/// 9: stream_index values are printed verbatim (no validation).
fn build_streamidx(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    for _ in 0..3 {
        let st = ctx.new_stream();
        st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        st.time_base = AVRational::new(1, 25);
        st.sample_aspect_ratio = AVRational::new(1, 1);
        st.codecpar.width = 16;
        st.codecpar.height = 8;
    }
    let idx = [0i32, 1, 2, 100, -1, 0x7FFF_FFFF];
    idx.into_iter()
        .enumerate()
        .map(|(i, stream_index)| {
            let mut p = pkt(b"si");
            p.stream_index = stream_index;
            p.pts = i as i64; p.dts = i as i64; p.duration = 1; p.flags = 0x1;
            p
        })
        .collect()
}

/// 10: every AV_PKT_FLAG_* combination (the F=0x%X suffix).
fn build_flags(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
    st.time_base = AVRational::new(1, 1000);
    // 0xFFF stands in for -1: the public-API path treats bit 0x2000
    // (AV_PKT_FLAG_UNCODED_FRAME) specially, so an all-bits-set value would
    // crash there; the video scenario still exercises -1 directly.
    let flags = [0i32, 1, 2, 3, 0x10, i32::MIN, 0xFFF, 0x1E];
    flags
        .into_iter()
        .enumerate()
        .map(|(i, flags)| {
            let mut p = pkt(b"fl");
            p.pts = i as i64; p.dts = i as i64; p.duration = 1; p.flags = flags;
            p
        })
        .collect()
}

/// 11: one packet with several side-data types at once (mirrors the
///     public-API cross-validation harness exactly).
fn build_realapi(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    set_extradata(st, b"abc");
    let mut p = pkt(&[1, 2, 3, 4]);
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    p.side_data = vec![
        sd(AV_PKT_DATA_PALETTE, &[1, 2, 3, 4]),
        sd(AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, &[8u8; 10]),
        sd(999, &[9, 9, 9]),
    ];
    vec![p]
}

/// 12: API-safe audio scenario (valid timestamps/durations) mirroring the
///     public-API cross-validation harness.
fn build_audio_api(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let i0 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    let i1 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE);
    let i2 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    let i3 = add_stream(ctx, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    {
        let st = &mut ctx.streams[i0];
        st.time_base = AVRational::new(1, 44100);
        st.codecpar.sample_rate = 44100;
        set_native(st, 2, 0x3);
    }
    {
        let st = &mut ctx.streams[i1];
        st.time_base = AVRational::new(1, 48000);
        st.codecpar.sample_rate = 48000;
        set_unspec(st, 2);
    }
    {
        let st = &mut ctx.streams[i2];
        st.time_base = AVRational::new(1, 48000);
        st.codecpar.sample_rate = 48000;
        set_native(st, 6, 0x3F);
    }
    {
        let st = &mut ctx.streams[i3];
        st.time_base = AVRational::new(1, 48000);
        st.codecpar.sample_rate = 48000;
        set_native(st, 6, 0x60F);
    }
    let mut packets = Vec::new();
    let mut p = pkt(b"abcd");
    p.stream_index = 0; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    // API-safe: every packet uses AV_PKT_FLAG_KEY (the public-API path ORs
    // the key flag in for intra-only streams, so flags==0 cannot reach the
    // muxer unchanged; the video scenario covers flags==0).
    let mut p = pkt(b"abcdefgh");
    p.stream_index = 1; p.pts = 0; p.dts = 0; p.duration = 2; p.flags = 0x1;
    packets.push(p);
    let mut p = pkt(b"abcdefghijkl");
    p.stream_index = 2; p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    let mut p = pkt(b"1234567890");
    p.stream_index = 3; p.pts = 7; p.dts = 7; p.duration = 1; p.flags = 0x1;
    packets.push(p);
    packets
}

/// 13: large packet payload (> 5552 bytes exercises the adler32 NMAX
///     multi-block path).
fn build_large(ctx: &mut AVFormatContext) -> Vec<AVPacket> {
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 100;
    st.codecpar.height = 100;
    let buf: Vec<u8> = (0..10000u32).map(|i| (i * 31 + 7) as u8).collect();
    let mut p = pkt(&buf);
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    vec![p]
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    fixture: &'static str,
    /// Builds the AVFormatContext state and packets (mirrors harness.c).
    build: fn(&mut AVFormatContext) -> Vec<AVPacket>,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "empty",       fixture: "tests/framecrcenc/empty.txt",       build: build_empty },
    Fixture { name: "video",       fixture: "tests/framecrcenc/video.txt",       build: build_video },
    Fixture { name: "audio",       fixture: "tests/framecrcenc/audio.txt",       build: build_audio },
    Fixture { name: "extradata",   fixture: "tests/framecrcenc/extradata.txt",   build: build_extradata },
    Fixture { name: "sidedata",    fixture: "tests/framecrcenc/sidedata.txt",    build: build_sidedata },
    Fixture { name: "truncation",  fixture: "tests/framecrcenc/truncation.txt",  build: build_truncation },
    Fixture { name: "bitexact",    fixture: "tests/framecrcenc/bitexact.txt",    build: build_bitexact },
    Fixture { name: "software",    fixture: "tests/framecrcenc/software.txt",    build: build_software },
    Fixture { name: "mixed",       fixture: "tests/framecrcenc/mixed.txt",       build: build_mixed },
    Fixture { name: "streamidx",   fixture: "tests/framecrcenc/streamidx.txt",   build: build_streamidx },
    Fixture { name: "flags",       fixture: "tests/framecrcenc/flags.txt",       build: build_flags },
    Fixture { name: "realapi",     fixture: "tests/framecrcenc/realapi.txt",     build: build_realapi },
    Fixture { name: "audio_api",   fixture: "tests/framecrcenc/audio_api.txt",   build: build_audio_api },
    Fixture { name: "large",       fixture: "tests/framecrcenc/large.txt",       build: build_large },
];

/// Parse `retcodes.txt`: `<name> <header> <packet> <trailer> <len>`.
fn load_retcodes(path: &str) -> Vec<(String, i32, i32, i32, usize)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let name = it.next().unwrap_or_else(|| panic!("{path}: empty line"));
        let rh = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing header rc"))
            .parse::<i32>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        let rp = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing packet rc"))
            .parse::<i32>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        let rt = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing trailer rc"))
            .parse::<i32>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        let len = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing len"))
            .parse::<usize>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        out.push((name.to_string(), rh, rp, rt, len));
    }
    out
}

/// Run one scenario through the Rust muxer, returning the output bytes and
/// the three return codes as `i32` (0 on success).
fn run_muxer(f: &Fixture) -> (Vec<u8>, i32, i32, i32) {
    let mut ctx = AVFormatContext::new(f.name);
    let packets = (f.build)(&mut ctx);

    let mut mux = FrameCrcMuxer::new();
    let mut out = MemoryIo::new_writable();
    let rh = match mux.write_header(&mut ctx, &mut out) {
        Ok(()) => 0,
        Err(e) => e,
    };
    let mut rp = 0;
    for p in &packets {
        rp = match mux.write_packet(&mut ctx, &mut out, p) {
            Ok(()) => 0,
            Err(e) => e,
        };
    }
    let rt = match mux.write_trailer(&mut ctx, &mut out) {
        Ok(()) => 0,
        Err(e) => e,
    };
    (out.into_bytes(), rh, rp, rt)
}

#[test]
fn oracle_framecrcenc_byte_identical() {
    let retcodes = load_retcodes("tests/framecrcenc/retcodes.txt");
    for f in FIXTURES {
        let (bytes, rh, rp, rt) = run_muxer(f);

        let expected =
            std::fs::read(f.fixture).unwrap_or_else(|e| panic!("{}: {e}", f.fixture));
        assert_eq!(bytes, expected, "{}: mux output", f.name);

        let (_, rh_exp, rp_exp, rt_exp, len) = retcodes
            .iter()
            .find(|(name, ..)| name == f.name)
            .unwrap_or_else(|| panic!("{}: missing from retcodes.txt", f.name));
        assert_eq!((rh, rp, rt), (*rh_exp, *rp_exp, *rt_exp), "{}: return codes", f.name);
        assert_eq!(bytes.len(), *len, "{}: fixture length", f.name);
    }
}

/// End-to-end: rawvideo demuxer packets replayed through [`FrameCrcMuxer`]
/// must reproduce the live ffmpeg 9.1 CLI output byte for byte.
#[test]
fn oracle_framecrc_ffmpeg_cli_rawvideo() {
    let text = std::fs::read_to_string("tests/framecrcenc/cli_frames.yuv.hex")
        .unwrap_or_else(|e| panic!("cli_frames.yuv.hex: {e}"));
    let mut data = Vec::new();
    for tok in text.split_whitespace() {
        data.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("cli_frames.yuv.hex: {tok}: {e}")));
    }

    let mut demux = RawvideoDemuxer::new(AV_PIX_FMT_YUV420P, 16, 8, AVRational::new(25, 1));
    let mut ictx = AVFormatContext::new("cli_frames");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ictx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ictx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "cli_frames: end of stream");
                break;
            }
        }
    }
    assert_eq!(packets.len(), 4, "cli_frames: packet count");

    let mut octx = AVFormatContext::new("cli_frames");
    for st in &ictx.streams {
        octx.streams.push(st.clone());
    }
    let mut mux = FrameCrcMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut octx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut octx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut octx, &mut out).unwrap();

    let expected = std::fs::read("tests/framecrcenc/cli_frames.framecrc.txt")
        .unwrap_or_else(|e| panic!("cli_frames.framecrc.txt: {e}"));
    assert_eq!(out.into_bytes(), expected, "cli_frames: mux output");
}

/// The muxer descriptor fields (`ff_framecrc_muxer.p`).
#[test]
fn framecrcenc_descriptor() {
    let mux = FrameCrcMuxer::new();
    assert_eq!(mux.name(), "framecrc");
    assert_eq!(mux.long_name(), "framecrc testing");
    assert_eq!(
        FRAMECRC_MUXER_FLAGS,
        0x0000_0400 | 0x0002_0000 | 0x0004_0000 | 0x0000_0800
    );
}

// ---------------------------------------------------------------------------
// Unit tests for the formatting edge cases
// ---------------------------------------------------------------------------

fn mux_line(p: &AVPacket) -> Vec<u8> {
    let mut ctx = AVFormatContext::new("unit");
    let mut mux = FrameCrcMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_packet(&mut ctx, &mut out, p).unwrap();
    out.into_bytes()
}

/// The whole line is capped at 255 bytes (C `char buf[256]`), cutting the
/// trailing newline off long side-data lines.
#[test]
fn framecrcenc_truncates_at_255() {
    let mut p = pkt(b"x");
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..10).map(|_| sd(AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM, &[])).collect();
    let line = mux_line(&p);
    assert_eq!(line.len(), 255);
    assert!(!line.ends_with(b"\n"));
    // The full line would be ~600 bytes; the truncation lands mid-entry.
    assert!(line.ends_with(b"IAMF Demixing Info "));
}

/// A line that fits keeps its newline.
#[test]
fn framecrcenc_short_line_keeps_newline() {
    let mut p = pkt(b"x");
    p.pts = 2; p.dts = 2; p.duration = 1; p.flags = 0x1;
    p.side_data = (0..3).map(|_| sd(AV_PKT_DATA_DYNAMIC_HDR10_PLUS, &[])).collect();
    let line = mux_line(&p);
    assert!(line.len() < 255);
    assert!(line.ends_with(b"\n"));
}

/// The three IAMF side-data types hash as 0, not as the payload Adler-32.
#[test]
fn framecrcenc_iamf_side_data_zero_crc() {
    for type_ in [
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
        AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
        AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
    ] {
        let mut p = pkt(&[1, 2, 3, 4]);
        p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
        p.side_data = vec![sd(type_, &[8u8; 10])];
        let line = mux_line(&p);
        let text = String::from_utf8_lossy(&line);
        assert!(text.contains(", 0x00000000\n"), "{text}");
        // The packet payload CRC is still computed normally.
        assert!(text.starts_with("0,          0,          0,        1,        4, 0x0014000a"), "{text}");
    }
}

/// Unknown side-data types render the C `%s` NULL form `(null)`.
#[test]
fn framecrcenc_unknown_side_data_name() {
    let mut p = pkt(&[1, 2, 3, 4]);
    p.pts = 0; p.dts = 0; p.duration = 1; p.flags = 0x1;
    p.side_data = vec![sd(999, &[9, 9, 9])];
    let line = mux_line(&p);
    assert_eq!(
        line,
        b"0,          0,          0,        1,        4, 0x0014000a, S=1, (null),        3, 0x0036001b\n"
    );
}

/// Empty payloads hash as 0 (Adler-32 of nothing with seed 0).
#[test]
fn framecrcenc_empty_payload_zero_crc() {
    let mut p = pkt(&[]);
    p.pts = AV_NOPTS_VALUE;
    p.dts = AV_NOPTS_VALUE;
    p.duration = AV_NOPTS_VALUE;
    p.flags = 0x10;
    assert_eq!(
        mux_line(&p),
        b"0, -9223372036854775808, -9223372036854775808, -9223372036854775808,        0, 0x00000000, F=0x10\n"
    );
    assert_eq!(av_adler32_update(0, &[]), 0);
}

/// `pkt->flags != AV_PKT_FLAG_KEY` is an exact comparison: only 0x1 omits
/// the suffix; 0, 2, 3, 0x10, ... all get `, F=0x%X` (uppercase, unpadded).
#[test]
fn framecrcenc_flags_suffix() {
    let cases: [(i32, &str); 5] = [
        (0x1, ""),
        (0, ", F=0x0"),
        (0x2, ", F=0x2"),
        (0x3, ", F=0x3"),
        (-1, ", F=0xFFFFFFFF"),
    ];
    for (flags, suffix) in cases {
        let mut p = pkt(b"fl");
        p.pts = 0; p.dts = 0; p.duration = 1; p.flags = flags;
        let line = mux_line(&p);
        let text = String::from_utf8_lossy(&line);
        assert!(text.ends_with(&format!("0x013800d2{suffix}\n")), "{flags:#x}: {text}");
    }
}

/// AV_NOPTS_VALUE / wide timestamps print in full (no width clipping).
#[test]
fn framecrcenc_timestamp_formatting() {
    let mut p = pkt(b"ab");
    p.pts = i64::MAX; p.dts = i64::MIN; p.duration = -1; p.flags = 0x1;
    let line = mux_line(&p);
    let crc = av_adler32_update(0, b"ab");
    let expected = format!(
        "0, -9223372036854775808, 9223372036854775807,       -1,        2, 0x{crc:08x}\n"
    );
    assert_eq!(line, expected.as_bytes());
}

/// Extradata lines: `#extradata %d: %8d, 0x%08x` (Adler-32 of the bytes).
#[test]
fn framecrcenc_extradata_header() {
    let mut ctx = AVFormatContext::new("unit");
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    st.codecpar.extradata = b"abc".to_vec();

    let mut mux = FrameCrcMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.starts_with("#extradata 0:        3, 0x024a0126\n"), "{text}");
    assert_eq!(av_adler32_update(0, b"abc"), 0x024a0126);
}

/// `AVFMT_FLAG_BITEXACT` suppresses `#software`; without it the line is
/// `#software: Lavf63.16.100`.
#[test]
fn framecrcenc_software_line() {
    for (bitexact, expect_software) in [(false, true), (true, false)] {
        let mut ctx = AVFormatContext::new("unit");
        if bitexact {
            ctx.flags = BITEXACT;
        }
        let st = ctx.new_stream();
        st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        st.time_base = AVRational::new(1, 25);
        st.sample_aspect_ratio = AVRational::new(1, 1);
        st.codecpar.width = 16;
        st.codecpar.height = 8;
        let mut mux = FrameCrcMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(text.contains("#software: Lavf63.16.100\n"), expect_software, "{text}");
    }
}

/// The free-function form of the writers (same bytes as the trait impl).
#[test]
fn framecrcenc_free_functions() {
    let mut ctx = AVFormatContext::new("unit");
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
    st.time_base = AVRational::new(1, 25);
    st.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.width = 16;
    st.codecpar.height = 8;
    let mut p = pkt(b"hello");
    p.pts = 0; p.dts = 0; p.duration = 0; p.flags = 0x1;
    let mut out = MemoryIo::new_writable();
    framecrc_write_header(&ctx, &mut out).unwrap();
    framecrc_write_packet(&ctx, &mut out, &p).unwrap();
    let bytes = out.into_bytes();
    let text = String::from_utf8_lossy(&bytes);
    let crc = av_adler32_update(0, b"hello");
    assert!(text.starts_with("#software: Lavf63.16.100\n#tb 0: 1/25\n"));
    assert!(text.ends_with(&format!("0,          0,          0,        0,        5, 0x{crc:08x}\n")));
}
