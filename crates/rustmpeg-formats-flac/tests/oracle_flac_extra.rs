//! Oracle differentials for the FLAC demuxer metadata-block processing
//! (`libavformat/flacdec.c`): VorbisComment tags / channel mask / cover art,
//! CUESHEET chapters and the SEEKTABLE seek index.
//!
//! Standalone: every FLAC and every ffprobe record is embedded under
//! `tests/metadata/` (generated with the reference ffmpeg 9.1 build, see
//! `tests/metadata/README.md`), so no ffmpeg is needed at test time. Our
//! demuxer runs on the embedded file and its fields are compared with the
//! captured `ffprobe -show_format/-show_streams/-show_chapters/-show_packets`
//! output.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::context::{disposition, flags, InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_flac::{FlacDemuxer, FlacMuxer};
use rustmpeg_util::{
    av_rescale_q, AVChannelLayout, AVRational, AVERROR_EOF, AV_NOPTS_VALUE,
};

const TAGS: &[u8] = include_bytes!("metadata/tags.flac");
const TAGS_FFPROBE: &str = include_str!("metadata/tags.ffprobe.txt");
const CHMASK: &[u8] = include_bytes!("metadata/chmask.flac");
const CHMASK_FFPROBE: &str = include_str!("metadata/chmask.ffprobe.txt");
const CUESHEET: &[u8] = include_bytes!("metadata/cuesheet.flac");
const CUESHEET_FFPROBE: &str = include_str!("metadata/cuesheet.ffprobe.txt");
const SEEKTABLE: &[u8] = include_bytes!("metadata/seektable.flac");
const SEEKTABLE_FFPROBE: &str = include_str!("metadata/seektable.ffprobe.txt");
const PIC_COMMENT: &[u8] = include_bytes!("metadata/pic_comment.flac");
const PIC_COMMENT_FFPROBE: &str = include_str!("metadata/pic_comment.ffprobe.txt");
const LAYOUT5: &[u8] = include_bytes!("metadata/layout5.flac");
const LAYOUT5_FFPROBE: &str = include_str!("metadata/layout5.ffprobe.txt");
const LAYOUT6: &[u8] = include_bytes!("metadata/layout6.flac");
const LAYOUT6_FFPROBE: &str = include_str!("metadata/layout6.ffprobe.txt");
const LAYOUT7: &[u8] = include_bytes!("metadata/layout7.flac");
const LAYOUT7_FFPROBE: &str = include_str!("metadata/layout7.ffprobe.txt");
const MASK50BACK: &[u8] = include_bytes!("metadata/mask50back.flac");
const MASK50BACK_FFPROBE: &str = include_str!("metadata/mask50back.ffprobe.txt");
const TRUNC_APP: &[u8] = include_bytes!("metadata/trunc_app.flac");
const TRUNC_APP_FFPROBE: &str = include_str!("metadata/trunc_app.ffprobe.txt");

/// One `[NAME] ... [/NAME]` record of the ffprobe default writer.
struct Section {
    name: String,
    fields: Vec<(String, String)>,
}

impl Section {
    fn get(&self, key: &str) -> &str {
        self.fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .unwrap_or_else(|| panic!("{} field {key} missing", self.name))
    }

    fn tags(&self) -> Vec<(String, String)> {
        self.fields
            .iter()
            .filter_map(|(k, v)| k.strip_prefix("TAG:").map(|k| (k.to_string(), v.clone())))
            .collect()
    }
}

fn parse_sections(text: &str) -> Vec<Section> {
    let mut out = Vec::new();
    let mut stack: Vec<Section> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.starts_with('[') && line.ends_with(']') {
            let name = &line[1..line.len() - 1];
            if let Some(n) = name.strip_prefix('/') {
                let sec = stack.pop().unwrap_or_else(|| panic!("unbalanced [{n}]"));
                assert_eq!(sec.name, n);
                if let Some(parent) = stack.last_mut() {
                    // Flatten nested records (e.g. SIDE_DATA inside STREAM).
                    for (k, v) in sec.fields {
                        parent.fields.push((format!("{}.{}", sec.name, k), v));
                    }
                } else {
                    out.push(sec);
                }
            } else {
                stack.push(Section {
                    name: name.to_string(),
                    fields: Vec::new(),
                });
            }
            continue;
        }
        if let (Some(sec), Some((k, v))) = (stack.last_mut(), line.split_once('=')) {
            sec.fields.push((k.to_string(), v.to_string()));
        }
    }
    assert!(stack.is_empty(), "unterminated section");
    out
}

/// Sections with the given name, in file order.
fn named<'a>(sections: &'a [Section], name: &str) -> Vec<&'a Section> {
    sections.iter().filter(|s| s.name == name).collect()
}

struct Demuxed {
    ctx: AVFormatContext,
    demux: FlacDemuxer,
}

fn demux_with_flags(data: &[u8], ctx_flags: i32) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("oracle.flac");
    ctx.flags = ctx_flags;
    demux.read_header(&mut ctx, &mut io).unwrap();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    Demuxed { ctx, demux }
}

fn demux(data: &[u8]) -> Demuxed {
    demux_with_flags(data, 0)
}

#[test]
fn vorbis_comment_tags_match_ffprobe() {
    let sections = parse_sections(TAGS_FFPROBE);
    let format = &named(&sections, "FORMAT")[0];
    let d = demux(TAGS);

    // The whole dictionary, order and duplicate-key merging included.
    let ours: Vec<(String, String)> = d
        .ctx
        .metadata
        .as_ref()
        .expect("metadata dictionary")
        .entries()
        .iter()
        .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
        .collect();
    assert_eq!(ours, format.tags());
    assert_eq!(
        format
            .tags()
            .iter()
            .find(|(k, _)| k == "artist")
            .map(|(_, v)| v.as_str()),
        Some("Alice;Bob")
    );

    let st = &d.ctx.streams[0];
    assert_eq!(st.codecpar.sample_rate, 44100);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(st.time_base, AVRational::new(1, 44100));
    assert_eq!(st.duration, 22050);

    // ff_replaygain_export over the tags (side data upstream): ffprobe prints
    // the SIDE_DATA record and the values derive from the TAG lines above.
    let stream = &named(&sections, "STREAM")[0];
    assert_eq!(stream.get("SIDE_DATA.side_data_type"), "Replay Gain");
    let rg = d.demux.replaygain.expect("replaygain");
    assert_eq!(rg.track_gain, -723_000); // "-7.23 dB"
    assert_eq!(rg.track_peak, 50_000); // "0.5"
    assert_eq!(rg.album_gain, i32::MIN);
    assert_eq!(rg.album_peak, 0);
}

#[test]
fn channel_mask_tag_sets_layout_and_is_removed() {
    let sections = parse_sections(CHMASK_FFPROBE);
    let stream = &named(&sections, "STREAM")[0];
    let d = demux(CHMASK);
    let par = &d.ctx.streams[0].codecpar;
    assert_eq!(par.ch_layout.mask, 0xb);
    assert_eq!(par.ch_layout.nb_channels, 3);
    let layout = AVChannelLayout::from_mask(par.ch_layout.mask).unwrap();
    assert_eq!(layout.describe(), stream.get("channel_layout"));
    assert_eq!(par.ch_layout.nb_channels.to_string(), stream.get("channels"));
    // Consumed tag: ffprobe does not list it either.
    assert!(
        d.ctx
            .metadata
            .as_ref()
            .unwrap()
            .get("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", None, 0)
            .is_none()
    );
    assert!(stream.tags().iter().all(|(k, _)| k != "WAVEFORMATEXTENSIBLE_CHANNEL_MASK"));
}

/// `compute_chapters_end()` (libavformat/demux.c), the `avformat_find_stream_info`
/// step that runs after the demuxer: ffprobe's chapter `end` values come from
/// it, while `flac_read_header` leaves `end = AV_NOPTS_VALUE`.
fn compute_chapters_end(chapters: &mut [AVChapter], duration: i64, start_time: i64) {
    if chapters.is_empty() {
        return;
    }
    let mut max_time = 0i64;
    if duration > 0 && start_time < i64::MAX - duration {
        max_time = duration + if start_time == AV_NOPTS_VALUE { 0 } else { start_time };
    }
    let mut order: Vec<usize> = (0..chapters.len()).collect();
    order.sort_by_key(|&i| chapters[i].start);
    for (k, &i) in order.iter().enumerate() {
        if chapters[i].end != AV_NOPTS_VALUE {
            continue;
        }
        let tb = chapters[i].time_base;
        let mut end = if max_time != 0 {
            av_rescale_q(max_time, AVRational::new(1, 1_000_000), tb)
        } else {
            i64::MAX
        };
        if k + 1 < order.len() {
            let next = &chapters[order[k + 1]];
            let next_start = av_rescale_q(next.start, next.time_base, tb);
            if next_start > chapters[i].start && next_start < end {
                end = next_start;
            }
        }
        chapters[i].end = if end == i64::MAX || end < chapters[i].start {
            chapters[i].start
        } else {
            end
        };
    }
}

#[test]
fn cuesheet_chapters_match_ffprobe() {
    let sections = parse_sections(CUESHEET_FFPROBE);
    let oracle = named(&sections, "CHAPTER");
    let mut d = demux(CUESHEET);
    assert_eq!(d.ctx.chapters.len(), oracle.len());
    for (ch, sec) in d.ctx.chapters.iter().zip(oracle.iter()) {
        assert_eq!(ch.id.to_string(), sec.get("id"));
        assert_eq!(ch.time_base, AVRational::new(1, 44100));
        assert_eq!(sec.get("time_base"), "1/44100");
        assert_eq!(ch.start.to_string(), sec.get("start"));
        // flacdec passes the track ISRC as the chapter title.
        let title = sec.get("TAG:title");
        assert_eq!(
            ch.metadata.iter().find(|(k, _)| k == "title").map(|(_, v)| v.as_str()),
            Some(title)
        );
        // avpriv_new_chapter() stores end = AV_NOPTS_VALUE.
        assert_eq!(ch.end, AV_NOPTS_VALUE);
    }

    // Applying the later find_stream_info step reproduces ffprobe's ends.
    compute_chapters_end(&mut d.ctx.chapters, d.ctx.duration, d.ctx.start_time);
    for (ch, sec) in d.ctx.chapters.iter().zip(oracle.iter()) {
        assert_eq!(ch.end.to_string(), sec.get("end"));
    }
}

#[test]
fn picture_from_vorbis_comment_matches_ffprobe() {
    let sections = parse_sections(PIC_COMMENT_FFPROBE);
    let streams = named(&sections, "STREAM");
    let d = demux(PIC_COMMENT);
    assert_eq!(d.ctx.streams.len(), streams.len());
    assert_eq!(d.ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLAC);

    let sec = streams
        .iter()
        .find(|s| s.get("index") == "1")
        .expect("picture stream");
    let st = &d.ctx.streams[1];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(sec.get("codec_name"), "png");
    assert_eq!(st.codecpar.width.to_string(), sec.get("width"));
    assert_eq!(st.codecpar.height.to_string(), sec.get("height"));
    assert_eq!(sec.get("DISPOSITION:attached_pic"), "1");
    assert_ne!(st.disposition & disposition::ATTACHED_PIC, 0);
    assert_eq!(
        st.metadata.iter().find(|(k, _)| k == "comment").map(|(_, v)| v.as_str()),
        Some("Other")
    );
    // Base64 comment decoded and parsed: the attached-pic payload is the PNG.
    assert!(st.codecpar.extradata.starts_with(&[0x89, b'P', b'N', b'G']));
    assert!(!st.codecpar.extradata.is_empty());
}

#[test]
fn seektable_index_and_read_seek() {
    let sections = parse_sections(SEEKTABLE_FFPROBE);
    let packets = named(&sections, "PACKET");
    assert!(!packets.is_empty());

    let d = demux_with_flags(SEEKTABLE, flags::FAST_SEEK);
    assert!(d.demux.found_seektable);
    let points = d.demux.seek_points();
    // One index entry per real packet plus the u64::MAX placeholder, which
    // ff_add_index_entry() inserts before the real entries (timestamp -1);
    // reset_index_position() adds the metadata head size to every position.
    assert_eq!(points.len(), packets.len() + 1);
    let placeholder = points[0];
    assert_eq!(placeholder.timestamp, -1);
    assert_eq!(placeholder.pos, packets[0].get("pos").parse::<i64>().unwrap());
    for (e, p) in points[1..].iter().zip(packets.iter()) {
        assert_eq!(e.timestamp.to_string(), p.get("pts"));
        assert_eq!(e.pos.to_string(), p.get("pos"));
        assert_eq!(e.flags & rustmpeg_format_core::seek::AVINDEX_KEYFRAME, 1);
    }

    // Exact seek point: the next packet is that frame.
    let mut d = d;
    let target = &packets[5];
    let ts: i64 = target.get("pts").parse().unwrap();
    let mut io = MemoryIo::from_slice(SEEKTABLE);
    d.demux.read_seek(&mut d.ctx, &mut io, ts, false).unwrap();
    let pkt = d.demux.read_packet(&mut d.ctx, &mut io).unwrap();
    assert_eq!(pkt.pts, ts);
    assert_eq!(pkt.pos.to_string(), target.get("pos"));

    // Not an exact point, no AVSEEK_FLAG_BACKWARD: first entry >= ts.
    d.demux.read_seek(&mut d.ctx, &mut io, 1500, false).unwrap();
    let pkt = d.demux.read_packet(&mut d.ctx, &mut io).unwrap();
    assert_eq!(pkt.pts, 2048);
    assert_eq!(pkt.pos.to_string(), packets[2].get("pos"));
}

#[test]
fn seektable_without_fast_seek_has_no_index() {
    let d = demux(SEEKTABLE);
    assert!(d.demux.found_seektable);
    assert!(d.demux.seek_points().is_empty());
    let mut d = d;
    let mut io = MemoryIo::from_slice(SEEKTABLE);
    assert_eq!(d.demux.read_seek(&mut d.ctx, &mut io, 0, false), Err(-1));
}

/// `flac_channel_layouts[]` (libavcodec/flac.c): without a channel mask tag the
/// decoder installs the FLAC default layout for the channel count.
#[test]
fn default_channel_layouts_match_ffprobe() {
    for (data, text) in [
        (LAYOUT5, LAYOUT5_FFPROBE),
        (LAYOUT6, LAYOUT6_FFPROBE),
        (LAYOUT7, LAYOUT7_FFPROBE),
    ] {
        let sections = parse_sections(text);
        let stream = &named(&sections, "STREAM")[0];
        let d = demux(data);
        let par = &d.ctx.streams[0].codecpar;
        assert_eq!(par.ch_layout.nb_channels.to_string(), stream.get("channels"));
        assert_eq!(
            AVChannelLayout::from_mask(par.ch_layout.mask)
                .expect("known layout")
                .describe(),
            stream.get("channel_layout")
        );
    }
}

/// `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` round trip: the demuxer consumes the
/// tag into the stream layout, the muxer writes it back for non-native orders.
#[test]
fn channel_mask_tag_roundtrips_through_muxer() {
    let sections = parse_sections(MASK50BACK_FFPROBE);
    let stream = &named(&sections, "STREAM")[0];
    let d = demux(MASK50BACK);
    let par = &d.ctx.streams[0].codecpar;
    assert_eq!(par.ch_layout.mask, 0x37); // 5.0(back)
    assert_eq!(
        AVChannelLayout::from_mask(par.ch_layout.mask)
            .expect("known layout")
            .describe(),
        stream.get("channel_layout")
    );
    // flac_read_header removed the consumed tag.
    assert!(
        d.ctx
            .metadata
            .as_ref()
            .unwrap()
            .get("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", None, 0)
            .is_none()
    );

    // 5.0(back) is not a native FLAC order, so the reference muxer wrote the
    // tag; ours must re-add it from the stream layout.
    let entries: Vec<(String, String)> = d
        .ctx
        .metadata
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
        .collect();
    let mut ctx = AVFormatContext::new("remux.flac");
    ctx.streams.clone_from(&d.ctx.streams);
    let mut mux = FlacMuxer::new();
    mux.metadata = entries;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let tag = mux
        .metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("WAVEFORMATEXTENSIBLE_CHANNEL_MASK"))
        .map(|(_, v)| v.as_str());
    assert_eq!(tag, Some("0x37"));
}

/// A non-last unsupported metadata block cut short: `avio_skip()` seeks past
/// EOF and the next header read fails. ffprobe 9.1 prints exactly this error.
#[test]
fn truncated_unsupported_block_matches_ffprobe_eof() {
    assert_eq!(TRUNC_APP_FFPROBE.trim(), "trunc_app.flac: End of file");
    let mut io = MemoryIo::from_slice(TRUNC_APP);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("trunc_app.flac");
    assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_EOF));
}
