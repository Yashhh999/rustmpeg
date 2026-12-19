//! Extra oracle tests: HDR static metadata (SMPTE ST 2086 mastering display +
//! CTA-861.3 content light level), the feature added on top of the 1:1 MXF
//! port.
//!
//! | fixture | source | covers |
//! |---------|--------|--------|
//! | `fixtures/Meridian-Apple_ProResProxy-HDR10.mxf` | FATE `mxf/` | mastering display (0x8301-0x8304) and Apple content light tags |
//! | `hdr/ref_meridian_v.mxf` | `ffmpeg 9.1 -i Meridian -map 0:v:0 -c copy -fflags +bitexact -f mxf` | byte-identical remux of the video stream with mastering display metadata |
//!
//! `hdr/meridian_side_data.txt` is the literal ffprobe 9.1 side-data dump of
//! the input; the assertions below are its values.
//!
//! Why the metadata is passed explicitly: upstream keeps it in
//! `AVCodecParameters.coded_side_data`, which the shared local codec
//! parameters do not have. The demuxer exposes it as
//! `stream_mastering_display` / `stream_content_light`; the muxer takes it
//! through `MxfMuxer::set_mastering_display`. The written bytes are the same
//! as upstream's.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, flags};
use rustmpeg_formats_mxf::MxfDemuxer;
use rustmpeg_formats_mxf::hdr::AVMasteringDisplayMetadata;
use rustmpeg_formats_mxf::mxfenc::{MxfMuxer, PRIMER_PACK_KEY};
use rustmpeg_util::opt::{AVDictionary, av_dict_set};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

const MERIDIAN: &[u8] = include_bytes!("fixtures/Meridian-Apple_ProResProxy-HDR10.mxf");
const REF_VIDEO: &[u8] = include_bytes!("hdr/ref_meridian_v.mxf");

fn demux_all(data: &[u8]) -> (AVFormatContext, MxfDemuxer, Vec<AVPacket>) {
    let mut d = MxfDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                break;
            }
        }
    }
    (ctx, d, pkts)
}

// ---------------------------------------------------------------------------
// Demux: mastering display + content light values match ffprobe 9.1
// ---------------------------------------------------------------------------

#[test]
fn mastering_display_and_content_light_demux() {
    let (ctx, d, _) = demux_all(MERIDIAN);
    assert_eq!(ctx.streams.len(), 3);

    let m = d.stream_mastering_display[0].expect("video mastering display");
    assert_eq!(m.has_primaries, 1);
    assert_eq!(m.has_luminance, 1);
    // ffprobe: red_x=34000/50000 red_y=16000/50000
    assert_eq!(
        m.display_primaries[0],
        [AVRational::new(34000, 50000), AVRational::new(16000, 50000)]
    );
    // green_x=13250/50000 green_y=34500/50000
    assert_eq!(
        m.display_primaries[1],
        [AVRational::new(13250, 50000), AVRational::new(34500, 50000)]
    );
    // blue_x=7500/50000 blue_y=3000/50000
    assert_eq!(
        m.display_primaries[2],
        [AVRational::new(7500, 50000), AVRational::new(3000, 50000)]
    );
    // white_point_x=15635/50000 white_point_y=16450/50000
    assert_eq!(
        m.white_point,
        [AVRational::new(15635, 50000), AVRational::new(16450, 50000)]
    );
    // min_luminance=0/10000 max_luminance=10000000/10000
    assert_eq!(m.min_luminance, AVRational::new(0, 10000));
    assert_eq!(m.max_luminance, AVRational::new(10_000_000, 10000));

    // ffprobe: Content light level metadata max_content=1000 max_average=100
    let c = d.stream_content_light[0].expect("video content light");
    assert_eq!((c.max_cll, c.max_fall), (1000, 100));

    // Only the video stream carries HDR metadata in this file.
    for i in 1..ctx.streams.len() {
        assert!(d.stream_mastering_display[i].is_none(), "stream {i}");
        assert!(d.stream_content_light[i].is_none(), "stream {i}");
    }
}

// ---------------------------------------------------------------------------
// Mux: byte-identical remux of the video stream
// ---------------------------------------------------------------------------

/// The CLI's global-metadata copy (dropping the keys fftools filters).
fn cli_metadata(d: &MxfDemuxer) -> Option<AVDictionary> {
    let mut meta: Option<AVDictionary> = None;
    for (k, v) in &d.metadata {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }
    for key in [
        "creation_time",
        "company_name",
        "product_name",
        "product_version",
    ] {
        av_dict_set(&mut meta, Some(key), None, 0);
    }
    meta
}

/// Demux the reference, keep the video stream, remux with the mastering
/// metadata supplied through the local extension.
fn remux_video(mastering: Option<AVMasteringDisplayMetadata>) -> Vec<u8> {
    let (in_ctx, d, pkts) = demux_all(MERIDIAN);

    let mut out_ctx = AVFormatContext::new("out.mxf");
    // The CLI maps only 0:v:0; find_stream_info fixups as in oracle_mxf_mux.
    let mut st = in_ctx.streams[0].clone();
    st.index = 0;
    st.avg_frame_rate = AVRational::new(60000, 1001);
    st.r_frame_rate = st.avg_frame_rate;
    st.codecpar.sample_aspect_ratio = AVRational::new(1, 1);
    st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV422P10LE;
    st.codecpar.profile = 0; // ProRes Proxy
    out_ctx.streams.push(st);
    out_ctx.flags |= flags::BITEXACT;

    let mut mux = MxfMuxer::new();
    mux.metadata = cli_metadata(&d);
    if let Some(m) = mastering {
        mux.set_mastering_display(0, m);
    }

    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut out).expect("write_header");
    for p in &pkts {
        if p.stream_index != 0 {
            continue;
        }
        mux.write_packet(&mut out_ctx, &mut out, p)
            .expect("write_packet");
    }
    mux.write_trailer(&mut out_ctx, &mut out)
        .expect("write_trailer");
    let mut bytes = out.into_bytes();
    mux.patch_header(&mut out_ctx, &mut bytes)
        .expect("patch_header");
    bytes
}

#[test]
fn hdr_remux_byte_identical() {
    let (_, d, _) = demux_all(MERIDIAN);
    let mastering = d.stream_mastering_display[0].unwrap();
    let got = remux_video(Some(mastering));
    let first = got
        .iter()
        .zip(REF_VIDEO)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.len().min(REF_VIDEO.len()));
    assert!(
        got == REF_VIDEO,
        "hdr remux differs: got {} bytes, want {} bytes, first diff at {first:#x}: {:02x?} vs {:02x?}",
        got.len(),
        REF_VIDEO.len(),
        &got[first..(first + 16).min(got.len())],
        &REF_VIDEO[first..(first + 16).min(REF_VIDEO.len())]
    );
}

/// The primer pack declares 0x8301-0x8304 exactly when mastering data is
/// supplied, and the descriptor carries the same values back.
#[test]
fn mastering_primer_and_roundtrip() {
    let (_, d, _) = demux_all(MERIDIAN);
    let mastering = d.stream_mastering_display[0].unwrap();

    let with = remux_video(Some(mastering));
    let without = remux_video(None);
    assert_ne!(with, without);

    let mut with_tags = primer_tags(&with);
    let mut ref_tags = primer_tags(REF_VIDEO);
    with_tags.sort_unstable();
    ref_tags.sort_unstable();
    assert_eq!(with_tags, ref_tags);
    assert!(with_tags.contains(&0x8301));
    assert!(with_tags.contains(&0x8304));
    let without_tags = primer_tags(&without);
    for tag in [0x8301u16, 0x8302, 0x8303, 0x8304] {
        assert!(!without_tags.contains(&tag), "tag {tag:#x} without data");
    }

    // Demuxing the muxed file gives the same metadata (0x8301..0x8304 are
    // written in the descriptor).
    let (_, d2, _) = demux_all(&with);
    assert_eq!(d2.stream_mastering_display[0], Some(mastering));
}

/// Read the local tags out of the primer pack.
fn primer_tags(data: &[u8]) -> Vec<u16> {
    let pos = data
        .windows(PRIMER_PACK_KEY.len())
        .position(|w| w == PRIMER_PACK_KEY)
        .expect("primer pack");
    let mut p = pos + PRIMER_PACK_KEY.len();
    let b = data[p];
    p += 1;
    let len = if b & 0x80 == 0 {
        b as usize
    } else {
        let n = (b & 0x7f) as usize;
        let mut v = 0usize;
        for _ in 0..n {
            v = (v << 8) | data[p] as usize;
            p += 1;
        }
        v
    };
    let end = p + len;
    let count = u32::from_be_bytes(data[p..p + 4].try_into().unwrap()) as usize;
    p += 4;
    let item = u32::from_be_bytes(data[p..p + 4].try_into().unwrap()) as usize;
    p += 4;
    assert_eq!(item, 18);
    let mut tags = Vec::with_capacity(count);
    while p + item <= end {
        tags.push(u16::from_be_bytes(data[p..p + 2].try_into().unwrap()));
        p += item;
    }
    assert_eq!(tags.len(), count);
    tags
}

// ---------------------------------------------------------------------------
// Unit-level behavior of the local extension
// ---------------------------------------------------------------------------

#[test]
fn mastering_rescale_helpers_match_upstream() {
    use rustmpeg_formats_mxf::hdr::{rescale_mastering_chroma, rescale_mastering_luma};
    assert_eq!(
        rescale_mastering_chroma(AVRational::new(34000, 50000)),
        34000
    );
    assert_eq!(
        rescale_mastering_luma(AVRational::new(10_000_000, 10000)),
        10_000_000
    );
    // av_clip_uint16
    assert_eq!(rescale_mastering_chroma(AVRational::new(-1, 50000)), 0);
}

#[test]
fn set_mastering_display_before_header() {
    let mut mux = MxfMuxer::new();
    let md = AVMasteringDisplayMetadata {
        has_primaries: 1,
        ..AVMasteringDisplayMetadata::default()
    };
    mux.set_mastering_display(0, md);
    mux.clear_mastering_display(0);
    // Clearing again is a no-op, and an out-of-range index is ignored.
    mux.clear_mastering_display(0);
    mux.clear_mastering_display(3);
}
