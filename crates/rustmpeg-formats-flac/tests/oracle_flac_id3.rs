//! Oracle differentials for the FLAC 9.1 demuxer gaps: ID3v2 pre-stripping
//! (`FF_INFMT_FLAG_ID3V2_AUTO` + the `avformat_open_input` metadata merge
//! rule), the raw-frame `sr_table` time base and the `flac_probe()` /
//! `raw_flac_probe()` probe heuristics.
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
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_format_core::format::{av_probe_input_format3, ProbeData, ProbeInputFormat};
use rustmpeg_formats_flac::FlacDemuxer;
use rustmpeg_util::{AVPacket, AVERROR_EOF, AV_NOPTS_VALUE, AVRational};

const ID3_TAGS: &[u8] = include_bytes!("id3/id3_tags.flac");
const ID3_TAGS_FFPROBE: &str = include_str!("id3/id3_tags.ffprobe.txt");
const ID3_NOMETA: &[u8] = include_bytes!("id3/id3_nometa.flac");
const ID3_NOMETA_FFPROBE: &str = include_str!("id3/id3_nometa.ffprobe.txt");
const RAW_FRAMES: &[u8] = include_bytes!("id3/raw_frames.flac");
const RAW_FRAMES_FFPROBE: &str = include_str!("id3/raw_frames.ffprobe.txt");
const PROBE_LOW: &[u8] = include_bytes!("id3/probe_low.flac");
const PROBE_LOW_FFPROBE: &str = include_str!("id3/probe_low.ffprobe.txt");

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
    let mut io = MemoryIo::from_slice(data);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("oracle.flac");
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
    assert!(ours.iter().any(|(k, _)| k == "encoder"));

    assert_stream(&d.ctx, stream);
    assert_eq!(d.ctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_eq!(stream.get("time_base"), "1/44100");
    assert_eq!(d.ctx.streams[0].duration.to_string(), stream.get("duration_ts"));
    assert_packets(&d.packets, &packets);
}

#[test]
fn id3_nometa_strips_tag_and_demuxes() {
    let sections = parse_sections(ID3_NOMETA_FFPROBE);
    let format = &named(&sections, "FORMAT")[0];
    let stream = &named(&sections, "STREAM")[0];
    let packets = named(&sections, "PACKET");
    let d = demux(ID3_NOMETA);

    // Documented limit: the ID3v2 payload parser (id3v2.c) is not ported, so
    // ffprobe's TAG lines have no local counterpart (the tags are only
    // stripped here). The merge rule itself is unit-tested in the crate.
    assert!(format.tags().iter().any(|(k, _)| k == "title"));
    assert!(d.ctx.metadata.is_none());

    assert_stream(&d.ctx, stream);
    assert_eq!(d.ctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_eq!(d.ctx.streams[0].duration.to_string(), stream.get("duration_ts"));
    assert_packets(&d.packets, &packets);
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
