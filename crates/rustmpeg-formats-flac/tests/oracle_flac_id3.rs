//! Oracle differentials for the FLAC 9.1 demuxer ID3v2 support:
//! `FF_INFMT_FLAG_ID3V2_AUTO` + `ff_id3v2_read_dict()` payload parsing
//! (`libavformat/id3v2.c`), the `avformat_open_input()` metadata merge rule,
//! the extra meta handlers (`ff_id3v2_parse_apic`, `ff_id3v2_parse_chapters`,
//! `ff_id3v2_parse_priv`), the raw-frame `sr_table` time base and the
//! `flac_probe()` / `raw_flac_probe()` probe heuristics.
//!
//! Standalone: every FLAC and every ffprobe record is embedded under
//! `tests/id3/` (generated with the reference ffmpeg 9.1 build, see
//! `tests/id3/README.md`), so no ffmpeg is needed at test time.
//!
//! The probe scores are compared with ffprobe's `FORMAT.probe_score` field,
//! i.e. the score `av_probe_input_buffer2()` reports for the same file,
//! through the same `av_probe_input_format3()` framework port (which strips
//! the leading ID3v2 tags before calling the demuxer probe, as upstream
//! does).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, InputFormat, AVFormatContext};
use rustmpeg_format_core::format::{av_probe_input_format3, ProbeData, ProbeInputFormat};
use rustmpeg_formats_flac::FlacDemuxer;
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AV_NOPTS_VALUE, AVRational};

const ID3_TAGS: &[u8] = include_bytes!("id3/id3_tags.flac");
const ID3_TAGS_FFPROBE: &str = include_str!("id3/id3_tags.ffprobe.txt");
const ID3_NOMETA: &[u8] = include_bytes!("id3/id3_nometa.flac");
const ID3_NOMETA_FFPROBE: &str = include_str!("id3/id3_nometa.ffprobe.txt");
const RAW_FRAMES: &[u8] = include_bytes!("id3/raw_frames.flac");
const RAW_FRAMES_FFPROBE: &str = include_str!("id3/raw_frames.ffprobe.txt");
const PROBE_LOW: &[u8] = include_bytes!("id3/probe_low.flac");
const PROBE_LOW_FFPROBE: &str = include_str!("id3/probe_low.ffprobe.txt");
const ID3_V23_FULL: &[u8] = include_bytes!("id3/id3_v23_full.flac");
const ID3_V23_FULL_FFPROBE: &str = include_str!("id3/id3_v23_full.ffprobe.txt");
const ID3_V23_FULL_LEGACY_FFPROBE: &str = include_str!("id3/id3_v23_full_legacy.ffprobe.txt");
const ID3_V22: &[u8] = include_bytes!("id3/id3_v22.flac");
const ID3_V22_FFPROBE: &str = include_str!("id3/id3_v22.ffprobe.txt");
const ID3_V24_ZLIB: &[u8] = include_bytes!("id3/id3_v24_zlib.flac");
const ID3_V24_ZLIB_FFPROBE: &str = include_str!("id3/id3_v24_zlib.ffprobe.txt");
const ID3_DISCARD_EXTRA: &[u8] = include_bytes!("id3/id3_discard_extra.flac");
const ID3_DISCARD_EXTRA_FFPROBE: &str = include_str!("id3/id3_discard_extra.ffprobe.txt");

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
                    // Flatten nested records (e.g. DISPOSITION inside STREAM).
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

/// The score the framework's probe path assigns to `data`, with the FLAC
/// demuxer registered as the only candidate (AVFMT_NOFILE clear, so
/// `is_opened` must be true like `avformat_open_input`).
fn probe_score(data: &[u8], filename: &str) -> i32 {
    let mut fmt = ProbeInputFormat::new("flac", 0);
    fmt.extensions = Some("flac");
    fmt.read_probe = Some(|pd: &ProbeData<'_>| FlacDemuxer::probe_bytes(pd.buf));
    let (idx, score) = av_probe_input_format3(
        &ProbeData {
            filename,
            buf: data,
            mime_type: None,
        },
        true,
        std::slice::from_ref(&fmt),
    );
    assert_eq!(idx, Some(0), "flac not selected for {filename}");
    score
}

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
}

fn demux(data: &[u8]) -> Demuxed {
    demux_with_flags(data, 0)
}

fn demux_with_flags(data: &[u8], ctx_flags: i32) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("oracle.flac");
    ctx.flags = ctx_flags;
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    Demuxed { ctx, packets }
}

/// Format-level metadata (AVDictionary order) vs the ffprobe TAG lines.
fn metadata_entries(ctx: &AVFormatContext) -> Vec<(String, String)> {
    ctx.metadata
        .as_ref()
        .map(|m| {
            m.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

/// Packet fields against every `[PACKET]` oracle record.
fn assert_packets(ours: &[AVPacket], oracle: &[&Section]) {
    assert_eq!(ours.len(), oracle.len(), "packet count");
    for (p, o) in ours.iter().zip(oracle) {
        assert_eq!(p.data().len().to_string(), o.get("size"));
        assert_eq!(p.pts.to_string(), o.get("pts"));
        assert_eq!(p.dts.to_string(), o.get("dts"));
        assert_eq!(p.duration.to_string(), o.get("duration"));
        // Positions are absolute file positions: the ID3v2 prefix stays in
        // the demuxer buffer, exactly like the C AVIOContext position.
        assert_eq!(p.pos.to_string(), o.get("pos"));
        assert_eq!(p.stream_index.to_string(), o.get("stream_index"));
    }
}

/// The audio packets of the oracle (`stream_index=0`): ffprobe's first packet
/// is the attached picture packet queued by `avformat_queue_attached_pictures`.
fn audio_packets(sections: &[Section]) -> Vec<&Section> {
    named(sections, "PACKET")
        .into_iter()
        .filter(|s| s.get("stream_index") == "0")
        .collect()
}

/// Stream codec parameters against the `[STREAM]` oracle record.
fn assert_stream(ctx: &AVFormatContext, stream: &Section) {
    let par = &ctx.streams[0].codecpar;
    assert_eq!(par.codec_id, AV_CODEC_ID_FLAC);
    assert_eq!(par.sample_rate.to_string(), stream.get("sample_rate"));
    assert_eq!(
        par.ch_layout.nb_channels.to_string(),
        stream.get("channels")
    );
    assert_eq!(par.bits_per_raw_sample.to_string(), stream.get("bits_per_raw_sample"));
}

/// The attached picture stream created by `ff_id3v2_parse_apic()` compared
/// with ffprobe's `[STREAM]` (index 1) and its attached-picture `[PACKET]`.
fn assert_picture_stream(d: &Demuxed, sections: &[Section], name: &str) {
    let streams = named(sections, "STREAM");
    assert_eq!(d.ctx.streams.len(), streams.len(), "{name} stream count");
    assert_eq!(streams.len(), 2, "{name} picture stream count");
    let sec = streams[1];
    let st = &d.ctx.streams[1];
    assert_eq!(sec.get("index"), "1");
    assert_eq!(sec.get("codec_type"), "video");
    assert_eq!(sec.get("codec_name"), "png");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{name} pic type");
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG, "{name} pic codec");
    assert_eq!(sec.get("DISPOSITION:attached_pic"), "1");
    assert_ne!(st.disposition & disposition::ATTACHED_PIC, 0);
    // The picture stream's metadata is exactly ffprobe's TAG lines.
    let meta: Vec<(String, String)> = st.metadata.clone();
    assert_eq!(meta, sec.tags(), "{name} pic metadata");
    // ff_id3v2_parse_apic() does not parse the image: width/height/pix_fmt
    // are only filled later by avformat_find_stream_info() decoding the
    // attached pic (ffprobe prints them).
    assert_eq!(sec.get("width"), "16");
    assert_eq!(sec.get("height"), "16");
    assert_eq!((st.codecpar.width, st.codecpar.height), (0, 0));

    // ff_add_attached_pic(): inline packet with the image, stream index, key.
    let pic = st.attached_pic.as_ref().expect("attached picture");
    let vpkt = named(sections, "PACKET")
        .into_iter()
        .find(|s| s.get("stream_index") == "1")
        .expect("video packet");
    assert_eq!(pic.data().len().to_string(), vpkt.get("size"), "{name} pic size");
    assert_eq!(pic.stream_index, 1);
    assert_ne!(pic.flags & pkt_flag::KEY, 0);
    // ff_add_attached_pic() only stores the payload on the packet; it does
    // not touch codecpar.extradata (the FLAC PICTURE-block path in this crate
    // mirrors it there as an API compatibility measure, id3v2.c does not).
    assert!(st.codecpar.extradata.is_empty());
    assert_eq!(
        section_metadata(&st.metadata, "title"),
        sec.tags()
            .into_iter()
            .find(|(k, _)| k == "title")
            .map(|(_, v)| v)
    );
}

fn section_metadata(meta: &[(String, String)], key: &str) -> Option<String> {
    meta.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
}

/// `ff_id3v2_parse_chapters()` chapters vs the ffprobe `[CHAPTER]` records.
fn assert_chapters(ctx: &AVFormatContext, sections: &[Section], name: &str) {
    let oracle = named(sections, "CHAPTER");
    assert_eq!(ctx.chapters.len(), oracle.len(), "{name} chapter count");
    for (ch, sec) in ctx.chapters.iter().zip(oracle.iter()) {
        assert_eq!(ch.id.to_string(), sec.get("id"), "{name} chap id");
        assert_eq!(sec.get("time_base"), "1/1000");
        assert_eq!(ch.time_base, AVRational::new(1, 1000));
        assert_eq!(ch.start.to_string(), sec.get("start"), "{name} chap start");
        assert_eq!(ch.end.to_string(), sec.get("end"), "{name} chap end");
        assert_eq!(ch.metadata, sec.tags(), "{name} chap tags");
    }
}

/// Full comparison of a fixture with an ID3v2-prefixed FLAC: format tags,
/// stream 0 codec params, optional picture stream, optional chapters, and the
/// audio packets.
fn check_id3_fixture(data: &[u8], text: &str, name: &str, has_picture: bool) {
    check_id3_fixture_with_flags(data, text, name, has_picture, 0);
}

fn check_id3_fixture_with_flags(
    data: &[u8],
    text: &str,
    name: &str,
    has_picture: bool,
    ctx_flags: i32,
) {
    let sections = parse_sections(text);
    let format = &named(&sections, "FORMAT")[0];
    let stream = &named(&sections, "STREAM")[0];
    let packets = audio_packets(&sections);
    let d = demux_with_flags(data, ctx_flags);

    assert_eq!(metadata_entries(&d.ctx), format.tags(), "{name} format tags");
    assert_stream(&d.ctx, stream);
    assert_eq!(d.ctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_eq!(stream.get("time_base"), "1/44100");
    assert_eq!(d.ctx.streams[0].duration.to_string(), stream.get("duration_ts"));
    if has_picture {
        assert_picture_stream(&d, &sections, name);
    } else {
        assert_eq!(d.ctx.streams.len(), 1, "{name} stream count");
    }
    assert_chapters(&d.ctx, &sections, name);
    assert_packets(&d.packets, &packets);
}

#[test]
fn probe_scores_match_ffprobe() {
    let cases: [(&[u8], &str, &str); 4] = [
        (ID3_TAGS, ID3_TAGS_FFPROBE, "id3_tags.flac"),
        (ID3_NOMETA, ID3_NOMETA_FFPROBE, "id3_nometa.flac"),
        (RAW_FRAMES, RAW_FRAMES_FFPROBE, "raw_frames.flac"),
        (PROBE_LOW, PROBE_LOW_FFPROBE, "probe_low.flac"),
    ];
    for (data, text, name) in cases {
        let sections = parse_sections(text);
        let format = &named(&sections, "FORMAT")[0];
        assert_eq!(
            probe_score(data, name).to_string(),
            format.get("probe_score"),
            "probe score of {name}"
        );
    }

    // Direct demuxer probe (no framework ID3v2 strip): 9.1 flac_probe().
    assert_eq!(FlacDemuxer::probe_bytes(ID3_TAGS), 0); // starts with "ID3"
    assert_eq!(FlacDemuxer::probe_bytes(RAW_FRAMES), 13); // AVPROBE_SCORE_EXTENSION/4 + 1
    assert_eq!(FlacDemuxer::probe_bytes(PROBE_LOW), 50); // AVPROBE_SCORE_EXTENSION
}

#[test]
fn id3_tags_demux_matches_ffprobe() {
    let sections = parse_sections(ID3_TAGS_FFPROBE);
    let format = &named(&sections, "FORMAT")[0];
    let stream = &named(&sections, "STREAM")[0];
    let packets = named(&sections, "PACKET");
    let d = demux(ID3_TAGS);

    // The FLAC has a VorbisComment, so avformat_open_input() discards the
    // ID3v2 tags: the format metadata is exactly ffprobe's.
    let ours = metadata_entries(&d.ctx);
    assert_eq!(ours, format.tags());
    assert!(ours.iter().any(|(k, _)| k == "encoder"));

    assert_stream(&d.ctx, stream);
    assert_eq!(d.ctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_eq!(stream.get("time_base"), "1/44100");
    assert_eq!(d.ctx.streams[0].duration.to_string(), stream.get("duration_ts"));
    assert_packets(&d.packets, &packets);
}

/// `id3_nometa.flac`: ID3v2.4 tag with footer, UTF-16 TIT2 and TXXX. The
/// FLAC has no VorbisComment, so the parsed ID3v2 tags become the format
/// metadata (`avformat_open_input()` merge rule).
#[test]
fn id3_nometa_parses_tag_into_metadata() {
    let sections = parse_sections(ID3_NOMETA_FFPROBE);
    let format = &named(&sections, "FORMAT")[0];
    assert_eq!(
        format.tags(),
        vec![
            ("title".to_string(), "Utf16 Title".to_string()),
            ("KEY".to_string(), "val".to_string()),
        ]
    );

    check_id3_fixture(ID3_NOMETA, ID3_NOMETA_FFPROBE, "id3_nometa.flac", false);

    // AVFormatContext.id3v2_meta was consumed by the merge rule.
    let d = demux(ID3_NOMETA);
    assert!(d.ctx.id3v2_meta.is_none());
}

/// ID3v2.3: text frames, TCON "(17)" -> "Rock", TXXX, COMM with descriptor +
/// language, USLT, TYER/TDAT/TIME -> date, PRIV -> `id3v2_priv.<owner>`,
/// APIC -> attached-picture stream, two CHAP -> chapters.
#[test]
fn id3_v23_full_matches_ffprobe() {
    check_id3_fixture(ID3_V23_FULL, ID3_V23_FULL_FFPROBE, "id3_v23_full.flac", true);

    let d = demux(ID3_V23_FULL);
    let tags = metadata_entries(&d.ctx);
    assert!(tags.contains(&("genre".to_string(), "Rock".to_string())));
    assert!(tags.contains(&("date".to_string(), "2024-03-15 11:22".to_string())));
    assert!(tags.contains(&(
        "comment-desc-eng".to_string(),
        "the comment".to_string()
    )));
    assert!(tags.contains(&("lyrics-eng".to_string(), "la la".to_string())));
    assert!(tags.contains(&(
        "id3v2_priv.com.example.owner".to_string(),
        "\\x01\\x02A\\x5c~\\x7f".to_string()
    )));
    assert_eq!(d.ctx.chapters.len(), 2);
    assert_eq!(
        d.ctx.chapters[0].metadata,
        vec![
            ("title".to_string(), "Chapter One".to_string()),
            ("album".to_string(), "Chap Album".to_string()),
        ]
    );
}

/// `AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS` (`-fflags +legacy_id3v2_comm_keys`):
/// the COMM descriptor is additionally exported as a bare metadata key with
/// `AV_DICT_DONT_OVERWRITE`, inserted right after the regular `comment-...`
/// key and before the later date merge.
#[test]
fn id3_v23_full_legacy_comm_keys_matches_ffprobe() {
    let flags = rustmpeg_format_core::options::AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS;
    check_id3_fixture_with_flags(
        ID3_V23_FULL,
        ID3_V23_FULL_LEGACY_FFPROBE,
        "id3_v23_full.flac (+legacy_id3v2_comm_keys)",
        true,
        flags,
    );
    let d = demux_with_flags(ID3_V23_FULL, flags);
    let tags = metadata_entries(&d.ctx);
    let pos = |key: &str| tags.iter().position(|(k, _)| k == key);
    assert!(pos("comment-desc-eng").unwrap() + 1 == pos("desc").unwrap());
    assert_eq!(pos("desc").unwrap() + 1, pos("MYKEY").unwrap());
    assert!(tags.contains(&("desc".to_string(), "the comment".to_string())));

    // Without the flag the bare descriptor key is absent.
    let d = demux(ID3_V23_FULL);
    assert!(metadata_entries(&d.ctx).iter().all(|(k, _)| k != "desc"));
}

/// ID3v2.2: 3-char frame ids (TT2/TP1/TAL/TCO/TRK/COM/PIC), the v2.2
/// metadata conversion table and the `PIC` (3-char "PNG" mime) picture.
#[test]
fn id3_v22_matches_ffprobe() {
    check_id3_fixture(ID3_V22, ID3_V22_FFPROBE, "id3_v22.flac", true);

    let d = demux(ID3_V22);
    let tags = metadata_entries(&d.ctx);
    assert!(tags.contains(&("genre".to_string(), "Metal".to_string())));
    assert!(tags.contains(&("track".to_string(), "3".to_string())));
    assert!(tags.contains(&(
        "comment-eng".to_string(),
        "v22 comment".to_string()
    )));
}

/// ID3v2.4 with footer: zlib-compressed frames (DATALEN|COMPRESSION), a
/// frame-level unsynchronised frame (0xFF 0x00 -> 0xFF, ISO-8859-1 -> UTF-8
/// "AÿB"), the syncsafe-vs-v3 frame-size heuristic (TXXX BIG > 0x7F bytes),
/// TDRC, TXXX and PRIV.
#[test]
fn id3_v24_zlib_unsync_matches_ffprobe() {
    check_id3_fixture(ID3_V24_ZLIB, ID3_V24_ZLIB_FFPROBE, "id3_v24_zlib.flac", false);

    let d = demux(ID3_V24_ZLIB);
    let tags = metadata_entries(&d.ctx);
    assert!(tags.contains(&("title".to_string(), "Zlib Title".to_string())));
    assert!(tags.contains(&("artist".to_string(), "Unsync Artist".to_string())));
    assert!(tags.contains(&("album_artist".to_string(), "A\u{ff}B".to_string())));
    assert!(tags.contains(&("genre".to_string(), "Blues".to_string())));
    assert!(tags.contains(&("date".to_string(), "2024-03-15".to_string())));
    assert!(tags.contains(&("BIG".to_string(), "X".repeat(190))));
}

/// The ID3v2 metadata is discarded when the FLAC has its own tags, but the
/// extra meta is still processed afterwards (`avformat_open_input()` calls
/// `ff_id3v2_parse_apic`, `ff_id3v2_parse_chapters` and
/// `ff_id3v2_parse_priv` regardless): the picture stream and chapter exist and
/// `PRIV` lands in the VorbisComment metadata dictionary.
#[test]
fn id3_discard_extra_meta_matches_ffprobe() {
    check_id3_fixture(
        ID3_DISCARD_EXTRA,
        ID3_DISCARD_EXTRA_FFPROBE,
        "id3_discard_extra.flac",
        true,
    );

    let d = demux(ID3_DISCARD_EXTRA);
    let tags = metadata_entries(&d.ctx);
    assert_eq!(
        tags,
        vec![
            ("encoder".to_string(), "Lavf63.16.100".to_string()),
            ("id3v2_priv.priv.owner".to_string(), "A\\x5c\\x00".to_string()),
        ]
    );
    assert!(tags.iter().all(|(k, _)| k != "title" && k != "DISCARDKEY"));
    assert_eq!(d.ctx.chapters.len(), 1);
    assert_eq!(d.ctx.chapters[0].metadata, vec![("title".to_string(), "Discard Chapter".to_string())]);
}

#[test]
fn raw_frames_sr_table_time_base() {
    let sections = parse_sections(RAW_FRAMES_FFPROBE);
    let stream = &named(&sections, "STREAM")[0];
    let packets = named(&sections, "PACKET");
    let d = demux(RAW_FRAMES);

    // flac_read_header's sr_table: sample rate code 9 -> 50 * 882 = 44100.
    assert_eq!(stream.get("time_base"), "1/44100");
    assert_eq!(d.ctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_stream(&d.ctx, stream);
    // No STREAMINFO: no duration (ffprobe prints N/A).
    assert_eq!(stream.get("duration_ts"), "N/A");
    assert_eq!(d.ctx.streams[0].duration, AV_NOPTS_VALUE);
    assert_packets(&d.packets, &packets);
}
