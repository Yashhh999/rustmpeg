//! Oracle differential for the MP3 muxer (`libavformat/mp3enc.c`).
//!
//! The reference files under `tests/id3v2/ref/` were produced by the
//! reference build (`ffmpeg version 9.1-full_build-www.gyan.dev`,
//! libavformat 63.16.100) by remuxing a fixture with `-c copy -map 0
//! -fflags +bitexact -id3v2_version {3,4} -write_id3v1 1` (see
//! `tests/id3v2/README.md`). They contain the complete muxer output:
//! `ID3v2` tag, Xing/Info frame, audio packets and the `ID3v1` trailer, so
//! feeding the same demuxed packets and metadata through [`Mp3Muxer`] must
//! reproduce them byte for byte.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mp3::{Mp3Demuxer, Mp3Muxer};
use rustmpeg_util::opt::av_dict_set;

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn demux(data: &[u8]) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>) {
    let mut io = MemoryIo::from_slice(data);
    let mut ctx = AVFormatContext::new("in.mp3");
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(c) if c == rustmpeg_util::AVERROR_EOF => break,
            Err(c) => panic!("packet error {c}"),
        }
    }
    (ctx, pkts)
}

/// Remux `fixture` like the reference command line and compare the whole
/// output file with `reference`.
fn check_mux(fixture: &str, reference: &str, id3v2_version: i32, write_id3v1: bool) {
    let input = load("id3v2", fixture);
    let (in_ctx, pkts) = demux(&input);

    let mut out_ctx = AVFormatContext::new("out.mp3");
    {
        let st = out_ctx.new_stream();
        st.codecpar = in_ctx.streams[0].codecpar.clone();
        st.metadata = in_ctx.streams[0].metadata.clone();
    }
    out_ctx.metadata = in_ctx.metadata.clone();
    // mux.c under -fflags +bitexact: delete the encoder identification.
    av_dict_set(&mut out_ctx.metadata, Some("encoder"), None, 0);

    let mut mux = Mp3Muxer::new();
    mux.id3v2_version = id3v2_version;
    mux.write_id3v1 = write_id3v1;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();

    let ours = io.into_bytes();
    let expect = load("id3v2", reference);
    assert_eq!(ours.len(), expect.len(), "{fixture} -> {reference}: size");
    if ours != expect {
        let at = ours
            .iter()
            .zip(&expect)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "{fixture} -> {reference}: first difference at {at}: ours {:02x?} expected {:02x?}",
            &ours[at.saturating_sub(8)..(at + 16).min(ours.len())],
            &expect[at.saturating_sub(8)..(at + 16).min(expect.len())]
        );
    }
    // The demuxer must find the same audio again (round trip).
    let (rt_ctx, rt_pkts) = demux(&ours);
    assert_eq!(rt_pkts.len(), pkts.len());
    assert_eq!(
        rt_ctx.streams[0].codecpar.sample_rate,
        in_ctx.streams[0].codecpar.sample_rate
    );
}

#[test]
fn mux_v24_matches_reference_file() {
    check_mux("ff_v24_all_bx.mp3", "ref/v24_all_bx_v4.mp3.ref.mp3", 4, true);
}

#[test]
fn mux_v23_matches_reference_file() {
    check_mux("ff_v23_all.mp3", "ref/v23_all_v3.mp3.ref.mp3", 3, true);
}

#[test]
fn mux_v24_utf8_matches_reference_file() {
    check_mux("ff_v24_utf8.mp3", "ref/v24_utf8_v4.mp3.ref.mp3", 4, true);
}

#[test]
fn mux_v23_utf16_matches_reference_file() {
    check_mux("ff_v23_utf16.mp3", "ref/v23_utf16_v3.mp3.ref.mp3", 3, true);
}

#[test]
fn mux_padding_matches_reference_file() {
    let input = load("id3v2", "ff_v24_all_bx.mp3");
    let (in_ctx, pkts) = demux(&input);
    let mut out_ctx = AVFormatContext::new("out.mp3");
    {
        let st = out_ctx.new_stream();
        st.codecpar = in_ctx.streams[0].codecpar.clone();
        st.metadata = in_ctx.streams[0].metadata.clone();
    }
    out_ctx.metadata = in_ctx.metadata.clone();
    av_dict_set(&mut out_ctx.metadata, Some("encoder"), None, 0);

    let mut mux = Mp3Muxer::new();
    mux.id3v2_version = 4;
    mux.id3v2_padding = 100;
    mux.write_id3v1 = true;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();
    assert_eq!(
        io.into_bytes(),
        load("id3v2", "ref/v24_pad100.mp3.ref.mp3")
    );
}

/// `write_xing = false` reproduces the "not seekable / -write_xing 0" path:
/// no Xing frame, the audio starts right after the ID3v2 tag.
#[test]
fn mux_without_xing() {
    let input = load("id3v2", "ff_v24_all_bx.mp3");
    let (in_ctx, pkts) = demux(&input);
    let mut out_ctx = AVFormatContext::new("out.mp3");
    {
        let st = out_ctx.new_stream();
        st.codecpar = in_ctx.streams[0].codecpar.clone();
    }
    let mut mux = Mp3Muxer::new();
    mux.id3v2_version = 0;
    mux.write_xing = false;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();
    let out = io.into_bytes();
    let audio: Vec<u8> = pkts.iter().flat_map(|p| p.data().to_vec()).collect();
    assert_eq!(out, audio, "raw audio packets only");

    // And the demuxer reads the same packets back.
    let (_, rt) = demux(&out);
    assert_eq!(rt.len(), pkts.len());
}

/// `demux.c` turns the gapless fields of `mp3dec.c` into
/// `AV_PKT_DATA_SKIP_SAMPLES` on the first and last packet; the muxer reads
/// them back for the Xing delay/padding (validated above by byte identity).
#[test]
fn demux_injects_skip_samples_side_data() {
    use rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES;

    let input = load("id3v2", "ff_v24_all_bx.mp3");
    let (ctx, pkts) = demux(&input);
    let st = &ctx.streams[0];
    let sd = |p: &rustmpeg_util::AVPacket| {
        p.side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_SKIP_SAMPLES as i32)
            .map(|(_, d)| d.clone())
    };
    // LAME start_pad 576 -> start_skip 576 + 529 = 1105 (initial_padding).
    let first = sd(&pkts[0]).expect("first packet skip samples");
    assert_eq!(first.len(), 10);
    assert_eq!(
        u32::from_le_bytes(first[0..4].try_into().unwrap()),
        st.codecpar.initial_padding as u32
    );
    assert_eq!(u32::from_le_bytes(first[0..4].try_into().unwrap()), 1105);
    assert_eq!(u32::from_le_bytes(first[4..8].try_into().unwrap()), 0);
    // end_pad on the last packet: discard = end_pad - 529 = 1037
    // (trailing_padding).
    let last = sd(pkts.last().unwrap()).expect("last packet skip samples");
    assert_eq!(u32::from_le_bytes(last[0..4].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(last[4..8].try_into().unwrap()),
        st.codecpar.trailing_padding as u32
    );
    assert_eq!(u32::from_le_bytes(last[4..8].try_into().unwrap()), 1037);
    // Only the first and the last packet carry it.
    assert_eq!(pkts.iter().filter(|p| sd(p).is_some()).count(), 2);
}

#[test]
fn mux_stream_and_option_validation() {
    let mut io = MemoryIo::new_writable();
    let mut mux = Mp3Muxer::new();

    // No audio stream.
    let mut ctx = AVFormatContext::new("x.mp3");
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-22));

    // Only one MP3 audio stream is allowed; id3v2_version must be 0, 3 or 4.
    let mut ctx = AVFormatContext::new("x.mp3");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
    }
    mux.id3v2_version = 5;
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-22));
    mux.id3v2_version = 4;

    // Attached pictures require the ID3v2 tag.
    let mut ctx = AVFormatContext::new("x.mp3");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
    }
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_PNG;
    }
    mux.id3v2_version = 0;
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-22));

    // A second audio stream is rejected too.
    mux.id3v2_version = 4;
    let mut ctx = AVFormatContext::new("x.mp3");
    for _ in 0..2 {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
    }
    assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-22));
}
