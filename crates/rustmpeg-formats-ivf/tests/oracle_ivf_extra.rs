//! Oracle differential for the IVF demuxer's codec-tag lookup.
//!
//! `ivfdec.c` declares `ff_codec_bmp_tags` as the demuxer's `codec_tag`
//! list, so `read_header` maps the header fourcc through the *whole* RIFF
//! table: an exact-match pass first, then a case-insensitive pass.
//!
//! Fixtures were generated at dev time and checked with ffprobe 9.1 (Gyan
//! full build):
//!
//! ```text
//! # tests/codec_tags/vp8_lowercase.ivf: tests/fixtures/vp8.ivf with the
//! # fourcc patched from "VP80" to lowercase "vp80".
//! # all *_header.ivf: 32-byte DKIF header, 64x48, 25/1, 0 frames, no packets.
//! ffprobe -f ivf -show_streams -show_packets <file>
//! ```
//!
//! ffprobe reports (codec_name / codec_tag_string / size / time_base):
//!
//! - `h264_header.ivf`:       h264  / H264 / 64x48 / 1/25
//! - `h264_lower_header.ivf`: h264  / h264 / 64x48 / 1/25  (second pass)
//! - `xvid_header.ivf`:       mpeg4 / XVID / 64x48 / 1/25
//! - `hevc_header.ivf`:       (none) / HEVC / 64x48 / 1/25
//!   (HEVC lives in `ff_codec_bmp_tags_unofficial`, which ivfdec does not use)
//! - `vp8_lowercase.ivf`:     vp8   / vp80 / 64x48 / 1/25, nb_frames=5,
//!   packets sizes 1626,18,18,48,18; pts 0..4; pos 32,1670,1700,1730,1790;
//!   flags K__ then ___ x4.
//!
//! `vp8_lowercase.ref.ivf` is the ffmpeg 9.1 remux
//! (`ffmpeg -f ivf -i vp8_lowercase.ivf -c copy -f ivf ...`); it differs from
//! the input only in the canonicalized tag ("vp80" -> "VP80" at bytes 8..10),
//! so the muxer output must be byte-identical to it.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_VP8, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_ivf::{IvfDemuxer, IvfMuxer};
use rustmpeg_util::{AVERROR_EOF, AVRational, pkt_flag};

const H264_HEADER: &[u8] = include_bytes!("codec_tags/h264_header.ivf");
const H264_LOWER_HEADER: &[u8] = include_bytes!("codec_tags/h264_lower_header.ivf");
const XVID_HEADER: &[u8] = include_bytes!("codec_tags/xvid_header.ivf");
const HEVC_HEADER: &[u8] = include_bytes!("codec_tags/hevc_header.ivf");
const VP8_LOWERCASE: &[u8] = include_bytes!("codec_tags/vp8_lowercase.ivf");
const VP8_LOWERCASE_REF: &[u8] = include_bytes!("codec_tags/vp8_lowercase.ref.ivf");

struct HeaderCase {
    name: &'static str,
    data: &'static [u8],
    tag: &'static [u8; 4],
    /// `ffprobe`'s `codec_name` (None = the stream has no codec id).
    ffprobe_codec: Option<&'static str>,
    codec_id: i32,
}

const HEADER_CASES: &[HeaderCase] = &[
    HeaderCase {
        name: "h264_header.ivf",
        data: H264_HEADER,
        tag: b"H264",
        ffprobe_codec: Some("h264"),
        codec_id: AV_CODEC_ID_H264,
    },
    HeaderCase {
        name: "h264_lower_header.ivf",
        data: H264_LOWER_HEADER,
        tag: b"h264",
        ffprobe_codec: Some("h264"),
        codec_id: AV_CODEC_ID_H264,
    },
    HeaderCase {
        name: "xvid_header.ivf",
        data: XVID_HEADER,
        tag: b"XVID",
        ffprobe_codec: Some("mpeg4"),
        codec_id: AV_CODEC_ID_MPEG4,
    },
    HeaderCase {
        name: "hevc_header.ivf",
        data: HEVC_HEADER,
        tag: b"HEVC",
        ffprobe_codec: None,
        codec_id: AV_CODEC_ID_NONE,
    },
];

#[test]
fn oracle_header_codec_tag_lookup() {
    for c in HEADER_CASES {
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new(c.name);
        let mut io = MemoryIo::from_slice(c.data);
        assert_eq!(d.probe(c.data), 98, "{} probe", c.name);
        d.read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} header: {e}", c.name));
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_id, c.codec_id,
            "{} codec id (ffprobe codec_name {:?})",
            c.name, c.ffprobe_codec
        );
        assert_eq!(
            st.codecpar.codec_tag,
            u32::from_le_bytes(*c.tag),
            "{} codec tag",
            c.name
        );
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{} type",
            c.name
        );
        assert_eq!(
            (st.codecpar.width, st.codecpar.height),
            (64, 48),
            "{} size",
            c.name
        );
        assert_eq!(st.time_base, AVRational::new(1, 25), "{} time_base", c.name);
        assert_eq!(st.nb_frames, 0, "{} nb_frames", c.name);
        assert_eq!(st.duration, 0, "{} duration_ts", c.name);
        // Header-only file: the demuxer hits EOF immediately.
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{} eof",
            c.name
        );
    }
}

/// Drain a demuxer, returning its packets.
fn drain(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> Vec<rustmpeg_util::AVPacket> {
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => out.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                return out;
            }
        }
    }
}

#[test]
fn oracle_vp8_lowercase_packets() {
    // ffprobe on the same file (lowercase "vp80" resolves through the
    // case-insensitive pass of ff_codec_get_id).
    let sizes = [1626usize, 18, 18, 48, 18];
    let pos = [32i64, 1670, 1700, 1730, 1790];
    let keys = [true, false, false, false, false];

    let mut d = IvfDemuxer::new();
    let mut ctx = AVFormatContext::new("vp8_lowercase.ivf");
    let mut io = MemoryIo::from_slice(VP8_LOWERCASE);
    assert_eq!(d.probe(VP8_LOWERCASE), 98);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_VP8);
    assert_eq!(
        ctx.streams[0].codecpar.codec_tag,
        u32::from_le_bytes(*b"vp80")
    );
    assert_eq!(ctx.streams[0].nb_frames, 5);
    assert_eq!(ctx.streams[0].duration, 5);

    let packets = drain(&mut d, &mut ctx, &mut io);
    assert_eq!(packets.len(), sizes.len());
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.size(), sizes[i], "pkt {i} size");
        assert_eq!(p.pts, i as i64, "pkt {i} pts");
        assert_eq!(p.dts, i as i64, "pkt {i} dts");
        assert_eq!(p.duration, 1, "pkt {i} duration");
        assert_eq!(p.pos, pos[i], "pkt {i} pos");
        assert_eq!(p.flags & pkt_flag::KEY != 0, keys[i], "pkt {i} key");
        assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "pkt {i} corrupt");
    }
}

#[test]
fn oracle_vp8_lowercase_remux_byte_identical() {
    let mut d = IvfDemuxer::new();
    let mut ctx = AVFormatContext::new("vp8_lowercase.ivf");
    let mut io = MemoryIo::from_slice(VP8_LOWERCASE);
    d.read_header(&mut ctx, &mut io).unwrap();
    let packets = drain(&mut d, &mut ctx, &mut io);

    let mut mctx = AVFormatContext::new("out.ivf");
    {
        let st = mctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_VP8;
        st.codecpar.width = 64;
        st.codecpar.height = 48;
        st.time_base = AVRational::new(1, 25);
    }
    let mut mux = IvfMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_frame_count(&mut bytes);

    assert_eq!(
        bytes,
        VP8_LOWERCASE_REF,
        "remux differs from ffmpeg 9.1 (first diff at {:?})",
        bytes
            .iter()
            .zip(VP8_LOWERCASE_REF)
            .position(|(a, b)| a != b)
    );
    // The only difference from the input is the canonicalized tag.
    let mut expected = VP8_LOWERCASE.to_vec();
    expected[8..12].copy_from_slice(b"VP80");
    assert_eq!(bytes, expected);
}
