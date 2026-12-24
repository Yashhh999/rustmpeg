//! Oracle differential for the MP3 muxer (`libavformat/mp3enc.c`).
//!
//! The `tests/mp3enc_mux/` fixtures were produced with the reference build
//! (`ffmpeg version 9.1-full_build-www.gyan.dev`, libavformat 63.16.100):
//!
//! * `a_cbr_in.mp3`, `c_vbr_in.mp3`, `e_mono_in.mp3` are raw CBR/VBR/mono
//!   MP3s without any tags (`-write_xing 0 -id3v2_version 0 -write_id3v1 0`),
//! * `b_cbr_v4_out.mp3`, `d_vbr_v4_out.mp3`, `f_mono_v3_out.mp3` and
//!   `g_pic_v4_out.mp3` are the reference muxer's output for them:
//!
//! ```text
//! ffmpeg -i a_cbr_in.mp3 -c copy -map_metadata -1 \
//!        -metadata title="Hello World" -metadata artist=Alice \
//!        -metadata album="Album X" -metadata date=2004-05-06 \
//!        -metadata comment="Nice track" -metadata track=7 \
//!        -metadata genre=Rock \
//!        -id3v2_version 4 -write_xing 1 -write_id3v1 1 -fflags +bitexact \
//!        b_cbr_v4_out.mp3
//! ffmpeg -i c_vbr_in.mp3 -c copy -map_metadata -1 \
//!        -metadata title="Hello World" -metadata artist=Alice \
//!        -id3v2_version 4 -write_xing 1 -write_id3v1 0 -fflags +bitexact \
//!        d_vbr_v4_out.mp3
//! ffmpeg -i e_mono_in.mp3 -c copy -map_metadata -1 -metadata title=Mono \
//!        -id3v2_version 3 -write_xing 1 -write_id3v1 1 -fflags +bitexact \
//!        f_mono_v3_out.mp3
//! ffmpeg -i a_cbr_in.mp3 -i cover.png -map 0:a -map 1:v -c copy \
//!        -disposition:v attached_pic -map_metadata -1 -metadata title="Pic Title" \
//!        -id3v2_version 4 -write_xing 1 -write_id3v1 1 -fflags +bitexact \
//!        g_pic_v4_out.mp3
//! ```
//!
//! `-fflags +bitexact` is what makes `mux.c` drop the `encoder` metadata key;
//! the test passes metadata that is already clean in the same way the ID3v2
//! writer tests do. `cover.png` is the 16x16 picture of the ID3v2 fixtures.
//!
//! Because the muxer output is deterministic (no timestamps or file names are
//! embedded), the whole file is compared byte for byte.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::InputFormat;
use rustmpeg_format_core::OutputFormat;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_formats_mp3::id3v2::ID3V2_DEFAULT_MAGIC;
use rustmpeg_formats_mp3::{Mp3Demuxer, Mp3Muxer};
use rustmpeg_util::opt::{AVDictionary, av_dict_set};
use rustmpeg_util::AVPacket;

fn load(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/mp3enc_mux")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn metadata(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d = None;
    for (k, v) in pairs {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

/// Demux a raw MP3 fixture: the audio packets plus the first frame header
/// parameters the muxer copies into the stream (`sample_rate`, channels,
/// bit_rate).
fn demux(name: &str) -> (Vec<AVPacket>, i32, i32, i64) {
    let data = load(name);
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new(name);
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    let par = (
        st.codecpar.sample_rate,
        st.codecpar.ch_layout.nb_channels,
        st.codecpar.bit_rate,
    );
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(_) => break,
        }
    }
    (pkts, par.0, par.1, par.2)
}

fn demux_replaygain(name: &str) -> Option<rustmpeg_format_core::replaygain::AVReplayGain> {
    let data = load(name);
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new(name);
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    d.replaygain()
}

fn new_audio_ctx(rate: i32, channels: i32, bit_rate: i64) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("out.mp3");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_MP3;
    st.codecpar.sample_rate = rate;
    st.codecpar.ch_layout.nb_channels = channels;
    st.codecpar.bit_rate = bit_rate;
    st.time_base = rustmpeg_util::AVRational::new(1, 14_112_000);
    ctx
}

struct MuxCase {
    input: &'static str,
    output: &'static str,
    id3v2_version: i32,
    write_id3v1: bool,
    write_xing: bool,
    padding: i32,
    /// `AVStream.codecpar.bit_rate` as `ffprobe 9.1` reports it after
    /// `avformat_find_stream_info` (the value the reference muxer saw; the
    /// demuxer itself only knows the first frame's bitrate without a Xing tag).
    bit_rate: i64,
    metadata: &'static [(&'static str, &'static str)],
}

const CASES: &[MuxCase] = &[
    MuxCase {
        input: "a_cbr_in.mp3",
        output: "b_cbr_v4_out.mp3",
        id3v2_version: 4,
        write_id3v1: true,
        write_xing: true,
        padding: 0,
        bit_rate: 128_000,
        metadata: &[
            ("title", "Hello World"),
            ("artist", "Alice"),
            ("album", "Album X"),
            ("date", "2004-05-06"),
            ("comment", "Nice track"),
            ("track", "7"),
            ("genre", "Rock"),
        ],
    },
    MuxCase {
        input: "c_vbr_in.mp3",
        output: "d_vbr_v4_out.mp3",
        id3v2_version: 4,
        write_id3v1: false,
        write_xing: true,
        padding: 0,
        bit_rate: 76_800,
        metadata: &[("title", "Hello World"), ("artist", "Alice")],
    },
    MuxCase {
        input: "e_mono_in.mp3",
        output: "f_mono_v3_out.mp3",
        id3v2_version: 3,
        write_id3v1: true,
        write_xing: true,
        padding: 0,
        bit_rate: 64_000,
        metadata: &[("title", "Mono")],
    },
    MuxCase {
        // write_xing=0: the audio is written directly after the ID3v2 tag.
        input: "a_cbr_in.mp3",
        output: "h_now_xing.mp3",
        id3v2_version: 4,
        write_id3v1: true,
        write_xing: false,
        padding: 0,
        bit_rate: 128_000,
        metadata: &[("title", "X")],
    },
    MuxCase {
        // ID3v2 disabled: ID3v1 is built from the raw (native) metadata keys.
        input: "a_cbr_in.mp3",
        output: "i_no_id3.mp3",
        id3v2_version: 0,
        write_id3v1: true,
        write_xing: false,
        padding: 0,
        bit_rate: 128_000,
        metadata: &[
            ("TIT2", "Native Title"),
            ("TPE1", "Native Artist"),
            ("TCON", "Rock"),
            ("comment", "Hi"),
            ("TRCK", "3"),
        ],
    },
    MuxCase {
        // metadata_header_padding 100.
        input: "a_cbr_in.mp3",
        output: "j_pad100.mp3",
        id3v2_version: 4,
        write_id3v1: false,
        write_xing: true,
        padding: 100,
        bit_rate: 128_000,
        metadata: &[("title", "Pad")],
    },
];

#[test]
fn mux_matches_reference_bytes() {
    for c in CASES {
        let (pkts, rate, channels, _) = demux(c.input);
        assert!(!pkts.is_empty(), "{}: no packets", c.input);
        let mut ctx = new_audio_ctx(rate, channels, c.bit_rate);
        ctx.metadata = metadata(c.metadata);
        let mut mux = Mp3Muxer::new();
        mux.id3v2_version = c.id3v2_version;
        mux.write_id3v1 = c.write_id3v1;
        mux.write_xing = c.write_xing;
        mux.id3v2_padding = c.padding;
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for p in &pkts {
            mux.write_packet(&mut ctx, &mut io, p).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(
            io.into_bytes(),
            load(c.output),
            "{} -> {}: muxed bytes",
            c.input,
            c.output
        );
    }
}

#[test]
fn mux_attached_picture_matches_reference() {
    let (pkts, rate, channels, bit_rate) = demux("a_cbr_in.mp3");
    let mut ctx = new_audio_ctx(rate, channels, bit_rate);
    ctx.metadata = metadata(&[("title", "Pic Title")]);
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_PNG;
    }
    let cover = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/id3v2/cover.png"),
    )
    .unwrap();

    let mut mux = Mp3Muxer::new();
    mux.id3v2_version = 4;
    mux.write_id3v1 = true;
    mux.write_xing = true;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    // The picture packet is interleaved before the audio: audio is queued
    // until the APIC frame is written (mp3_write_packet).
    let mut pic = AVPacket::new(&cover);
    pic.stream_index = 1;
    mux.write_packet(&mut ctx, &mut io, &pic).unwrap();
    for p in &pkts {
        mux.write_packet(&mut ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), load("g_pic_v4_out.mp3"));
}

/// ReplayGain in the Xing/LAME frame: `k_rg_in.mp3` is `b_cbr_v4_out.mp3`
/// with the LAME ReplayGain fields patched (peak 0x00100000, track gain
/// -35 dB, album gain +20 dB) and the tag CRC fixed; `l_rg_out.mp3` is the
/// reference muxer's remux of it. The C demuxer exports those fields as
/// `AV_PKT_DATA_REPLAYGAIN` coded side data; the local demuxer exposes them
/// through `Mp3Demuxer::replaygain()` (the local `AVCodecParameters` has no
/// `coded_side_data`), and the test feeds that value straight to the muxer.
#[test]
fn mux_replaygain_matches_reference() {
    use rustmpeg_format_core::replaygain::AVReplayGain;

    let (pkts, rate, channels, _) = demux("k_rg_in.mp3");
    let mut ctx = new_audio_ctx(rate, channels, 128_000);
    ctx.metadata = metadata(&[("title", "RG")]);
    let mut mux = Mp3Muxer::new();
    mux.id3v2_version = 4;
    mux.write_xing = true;
    // What ff_replaygain_export_raw() stored for the patched tag:
    // peak = av_rescale(0x00100000, 100000, 1 << 23) = 12500,
    // track gain = -(0x23) * 10000, album gain = 0x14 * 10000.
    let expected = AVReplayGain {
        track_gain: -350_000,
        track_peak: 12_500,
        album_gain: 200_000,
        album_peak: 0,
    };
    let demuxed = demux_replaygain("k_rg_in.mp3");
    assert_eq!(demuxed, Some(expected));
    mux.replaygain = demuxed;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), load("l_rg_out.mp3"));
}

/// `query_codec` (mp3enc.c): the muxer accepts MP3 audio and picture codecs
/// from the ID3v2 mime table.
#[test]
fn query_codec_values() {
    use rustmpeg_formats_mp3::mp3enc::query_codec;
    assert_eq!(query_codec(AV_CODEC_ID_MP3, 0), 1);
    assert_eq!(
        query_codec(AV_CODEC_ID_PNG, 0),
        i32::from_le_bytes(*b"APIC")
    );
    assert_eq!(query_codec(AV_CODEC_ID_MJPEG, 0), i32::from_le_bytes(*b"APIC"));
    assert_eq!(query_codec(AV_CODEC_ID_H264, 0), 0);
}

/// The muxed file must demux back with the same high-level parameters the
/// reference ffprobe reports (Xing/LAME frame, TOC, ID3v2 and ID3v1 tags).
#[test]
fn muxed_file_roundtrips_through_demuxer() {
    let data = load("b_cbr_v4_out.mp3");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("b_cbr_v4_out.mp3");
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.sample_rate, 44100);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
    assert_eq!(st.codecpar.bit_rate, 128_000);
    assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 14_112_000));
    // 5 frames of 1152 samples, decoder delay 529 (zero LAME pads).
    assert_eq!(st.start_time, 529 * 320);
    assert_eq!(st.duration, 5 * 1152 * 320);
    let md = ctx.metadata.as_ref().unwrap();
    let get = |k: &str| {
        md.entries()
            .iter()
            .find(|e| e.key == k)
            .and_then(|e| e.value.clone())
    };
    assert_eq!(get("title").as_deref(), Some("Hello World"));
    assert_eq!(get("genre").as_deref(), Some("Rock"));
    assert_eq!(get("track").as_deref(), Some("7"));
    // ID3v1 is not read when ID3v2 metadata exists, but it is in the file.
    assert_eq!(&data[data.len() - 128..data.len() - 125], b"TAG");
    let mut n = 0;
    while d.read_packet(&mut ctx, &mut io).is_ok() {
        n += 1;
    }
    assert_eq!(n, 5);
}

/// The ID3v2 tag written by the muxer must be the one the standalone writer
/// produces for the same metadata (the muxer adds no extra frames).
#[test]
fn muxed_id3v2_tag_matches_writer() {
    let data = load("b_cbr_v4_out.mp3");
    let tag_len = rustmpeg_formats_mp3::id3v2::id3v2_tag_len(&data) as usize;
    let mut md = vec![
        ("title".to_string(), "Hello World".to_string()),
        ("artist".to_string(), "Alice".to_string()),
        ("album".to_string(), "Album X".to_string()),
        ("date".to_string(), "2004-05-06".to_string()),
        ("comment".to_string(), "Nice track".to_string()),
        ("track".to_string(), "7".to_string()),
        ("genre".to_string(), "Rock".to_string()),
    ];
    let tag = rustmpeg_formats_mp3::id3v2enc::id3v2_write_simple(
        &mut md,
        4,
        ID3V2_DEFAULT_MAGIC,
        0,
    )
    .unwrap();
    assert_eq!(&data[..tag_len], &tag[..]);
}
