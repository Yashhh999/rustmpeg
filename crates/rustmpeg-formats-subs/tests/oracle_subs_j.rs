//! Differential oracle tests against system `FFmpeg` 9.1 (Gyan full build)
//! for the release/9.1 audit items:
//!
//! * format registration descriptors and `AVOption` classes of every
//!   subtitle demuxer/muxer (`FFInputFormat` / `FFOutputFormat` lookup
//!   fields + the `AVOption` tables), compared against the embedded
//!   `ffmpeg -hide_banner -h demuxer=<name>` / `-h muxer=<name>` text in
//!   `tests/registration/ffmpeg_help.txt` (captured verbatim from system
//!   ffmpeg 9.1);
//! * UTF-16LE/BE text subtitle decoding through `FFTextReader`/`PUT_UTF8`
//!   (`SRT`, `ASS`, `RealText`, `MCC`), including code points on every UTF-8
//!   length boundary (U+0080, U+07FF, U+FF01, U+10000);
//! * MCC probe with a UTF-8/UTF-16 BOM (`ff_text_init_buf` sniffing);
//! * `%u`/`%d` scanf-int storage in WebVTT/SRT/ASS timestamps.
//!
//! Fixture generation (system ffmpeg 9.1):
//!
//! ```text
//! ffmpeg -hide_banner -h demuxer=<name>     -> HELP blocks (ffmpeg_help.txt)
//! ffmpeg -hide_banner -h muxer=<name>
//!
//! # u16le.srt / u16be.srt: UTF-16 SRT with payload A U+0080 U+07FF B U+FF01 C U+10000 D
//! ffmpeg -hide_banner -loglevel error -y -i u16le.srt -c copy -f srt u16le_remux.srt
//! ffmpeg -hide_banner -loglevel error -y -i u16be.srt -c copy -f srt u16be_remux.srt
//! ffmpeg -hide_banner -loglevel error -y -i u16le.ass -c copy -f ass u16le_remux.ass
//!
//! ffprobe -v error -show_streams -show_packets -show_data in.<ext>
//! ```
//!
//! The remux outputs (`u16le_remux.srt`, `u16be_remux.srt`,
//! `u16le_remux.ass`) are embedded as hex and compared byte for byte.
//! `u16le.rt` (`RealText`) and `mcc_u16le.mcc` are demux-only fixtures; their
//! packet expectations (pts/dts/duration/size/pos/data) are the ffprobe 9.1
//! values. `mcc_u16le.mcc` is `tests/mcc/basic.mcc.hex` transcoded to
//! UTF-16LE with a BOM; ffprobe auto-detects it as `mcc` (probe_score 100)
//! and decodes the same two packets as the plain file.
//!
//! `ffmpeg_help.txt` line endings are normalized to LF and trailing blank
//! lines plus the Gyan build's `Exiting with exit code 0` line are omitted.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_format_core::format::{
    AVFMT_GENERIC_INDEX, AVFMT_GLOBALHEADER, AVFMT_NOTIMESTAMPS, AVFMT_TS_NONSTRICT,
    AVFMT_VARIABLE_FPS, ProbeData, av_guess_codec, av_guess_format, media_type,
};
use rustmpeg_formats_subs::aqtitle::AqTitleDemuxer;
use rustmpeg_formats_subs::ass::{AssDemuxer, AssMuxer};
use rustmpeg_formats_subs::bintext::{
    AdfDemuxer, BintextDemuxer, IdfDemuxer, XbinDemuxer,
};
use rustmpeg_formats_subs::dvbsub::DvbsubDemuxer;
use rustmpeg_formats_subs::jacosub::JacoSubDemuxer;
use rustmpeg_formats_subs::mcc::{MccDemuxer, MccMuxer};
use rustmpeg_formats_subs::microdvd::MicroDvdDemuxer;
use rustmpeg_formats_subs::mpl2::Mpl2Demuxer;
use rustmpeg_formats_subs::mpsub::MpSubDemuxer;
use rustmpeg_formats_subs::pjs::PjsDemuxer;
use rustmpeg_formats_subs::realtext::RealTextDemuxer;
use rustmpeg_formats_subs::registration::{
    adf_demuxer_class, aqtitle_demuxer_class, ass_muxer_class, bintext_demuxer_class,
    demuxer_option_object,
    input_format_desc, input_format_descs, muxer_option_object, output_format_desc,
    output_format_descs, srt_input_format_desc, srt_output_format_desc, sbg_demuxer_class,
    webvtt_demuxer_class, xbin_demuxer_class, idf_demuxer_class, mcc_demuxer_class,
    mcc_muxer_class, dvbsub_demuxer_class, microdvd_demuxer_class,
};
use rustmpeg_formats_subs::sami::SamiDemuxer;
use rustmpeg_formats_subs::sbg::SbgDemuxer;
use rustmpeg_formats_subs::scc::{SccDemuxer, SccMuxer};
use rustmpeg_formats_subs::srt::{SrtDemuxer, SrtMuxer};
use rustmpeg_formats_subs::stl::StlDemuxer;
use rustmpeg_formats_subs::subviewer::SubViewerDemuxer;
use rustmpeg_formats_subs::subviewer1::SubViewer1Demuxer;
use rustmpeg_formats_subs::ttml::TtmlMuxer;
use rustmpeg_formats_subs::vplayer::VPlayerDemuxer;
use rustmpeg_formats_subs::webvtt::{WebVttDemuxer, WebVttMuxer};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_BSF_PARAM, AV_OPT_FLAG_DECODING_PARAM,
    AV_OPT_FLAG_DEPRECATED, AV_OPT_FLAG_ENCODING_PARAM, AV_OPT_FLAG_EXPORT,
    AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_READONLY, AV_OPT_FLAG_RUNTIME_PARAM,
    AV_OPT_FLAG_SUBTITLE_PARAM, AV_OPT_FLAG_VIDEO_PARAM, AVOptionType, OptObject, av_opt_show2,
};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, pkt_flag};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn from_hex(s: &str) -> Vec<u8> {
    s.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok:?}: {e}")))
        .collect()
}

fn probe_data<'a>(buf: &'a [u8], filename: &'a str) -> ProbeData<'a> {
    ProbeData {
        filename,
        buf,
        mime_type: None,
    }
}

// ---------------------------------------------------------------------------
// 1. Format descriptors + AVOption classes vs `ffmpeg -h`
// ---------------------------------------------------------------------------

struct HelpBlock {
    target: String,
    name: String,
    text: String,
}

fn flag_chars(flags: i32) -> String {
    let flag = |mask: i32, c: char| if flags & mask != 0 { c } else { '.' };
    let c = |ch: char, mask: i32| flag(mask, ch).to_string();
    [
        c('E', AV_OPT_FLAG_ENCODING_PARAM),
        c('D', AV_OPT_FLAG_DECODING_PARAM),
        c('F', AV_OPT_FLAG_FILTERING_PARAM),
        c('V', AV_OPT_FLAG_VIDEO_PARAM),
        c('A', AV_OPT_FLAG_AUDIO_PARAM),
        c('S', AV_OPT_FLAG_SUBTITLE_PARAM),
        c('X', AV_OPT_FLAG_EXPORT),
        c('R', AV_OPT_FLAG_READONLY),
        c('B', AV_OPT_FLAG_BSF_PARAM),
        c('T', AV_OPT_FLAG_RUNTIME_PARAM),
        c('P', AV_OPT_FLAG_DEPRECATED),
    ]
    .concat()
}

/// `av_opt_show2()` with C's empty-help separator restored.
///
/// `rustmpeg-util`'s `av_opt_show2` only writes the separator before the
/// help when `!help.is_empty()`, while C `opt_list` writes `" %s"` whenever
/// `opt->help != NULL` - including the empty string `""` used by
/// `sbg_demuxer` and `ff_raw_demuxer_class` options. Insert that one space so
/// the rendered block can be compared byte for byte with ffmpeg 9.1.
fn render_options_like_ffmpeg(obj: &OptObject, req_flags: i32) -> String {
    let mut out = String::new();
    av_opt_show2(obj, &mut out, req_flags, 0);
    let mut lines: Vec<String> = out.lines().map(str::to_string).collect();
    for opt in &obj.class().option {
        if opt.help.is_empty() && opt.type_ != AVOptionType::CONST {
            let prefix = format!("  -{:<17} ", opt.name);
            let flags = flag_chars(opt.flags);
            for line in &mut lines {
                if let Some(rest) = line.strip_prefix(&prefix) {
                    if let Some(pos) = rest.find(&flags) {
                        let split = pos + flags.len();
                        *line = format!("{prefix}{} {}", &rest[..split], &rest[split..]);
                    }
                }
            }
        }
    }
    let mut result = lines.join("\n");
    result.push('\n');
    result
}

fn load_help() -> Vec<HelpBlock> {
    let text = std::fs::read_to_string("tests/registration/ffmpeg_help.txt")
        .expect("tests/registration/ffmpeg_help.txt");
    let mut blocks = Vec::new();
    let mut cur: Option<(String, String, Vec<String>)> = None;
    for line in text.lines() {
        if cur.is_none() && (line.is_empty() || line.starts_with('#')) {
            continue;
        }
        if let Some(rest) = line.strip_prefix("HELP|") {
            let mut target = String::new();
            let mut name = String::new();
            for field in rest.split('|') {
                if let Some(v) = field.strip_prefix("target=") {
                    target = v.to_string();
                } else if let Some(v) = field.strip_prefix("name=") {
                    name = v.to_string();
                }
            }
            cur = Some((target, name, Vec::new()));
        } else if line == "HELPEND" {
            let (target, name, lines) = cur.take().expect("HELPEND without HELP");
            blocks.push(HelpBlock {
                target,
                name,
                text: lines.join("\n"),
            });
        } else if let Some((_, _, lines)) = cur.as_mut() {
            lines.push(line.to_string());
        }
    }
    assert!(cur.is_none(), "unterminated HELP block");
    blocks
}

fn demuxer_long_name(name: &str) -> &'static str {
    match name {
        "aqtitle" => InputFormat::long_name(&AqTitleDemuxer::new()),
        "ass" => InputFormat::long_name(&AssDemuxer::new()),
        "bin" => InputFormat::long_name(&BintextDemuxer::new()),
        "dvbsub" => InputFormat::long_name(&DvbsubDemuxer::new()),
        "idf" => InputFormat::long_name(&IdfDemuxer::new()),
        "jacosub" => InputFormat::long_name(&JacoSubDemuxer::new()),
        "mcc" => InputFormat::long_name(&MccDemuxer::new()),
        "microdvd" => InputFormat::long_name(&MicroDvdDemuxer::new()),
        "mpl2" => InputFormat::long_name(&Mpl2Demuxer::new()),
        "mpsub" => InputFormat::long_name(&MpSubDemuxer::new()),
        "pjs" => InputFormat::long_name(&PjsDemuxer::new()),
        "realtext" => InputFormat::long_name(&RealTextDemuxer::new()),
        "sami" => InputFormat::long_name(&SamiDemuxer::new()),
        "sbg" => InputFormat::long_name(&SbgDemuxer::new()),
        "scc" => InputFormat::long_name(&SccDemuxer::new()),
        "srt" => InputFormat::long_name(&SrtDemuxer::new()),
        "stl" => InputFormat::long_name(&StlDemuxer::new()),
        "subviewer" => InputFormat::long_name(&SubViewerDemuxer::new()),
        "subviewer1" => InputFormat::long_name(&SubViewer1Demuxer::new()),
        "vplayer" => InputFormat::long_name(&VPlayerDemuxer::new()),
        "webvtt" => InputFormat::long_name(&WebVttDemuxer::new()),
        "xbin" => InputFormat::long_name(&XbinDemuxer::new()),
        "adf" => InputFormat::long_name(&AdfDemuxer::new()),
        other => panic!("unmapped demuxer {other}"),
    }
}

fn muxer_long_name(name: &str) -> &'static str {
    match name {
        "ass" => OutputFormat::long_name(&AssMuxer::new()),
        "jacosub" => OutputFormat::long_name(&rustmpeg_formats_subs::jacosub::JacoSubMuxer::new()),
        "mcc" => OutputFormat::long_name(&MccMuxer::new()),
        "microdvd" => OutputFormat::long_name(&rustmpeg_formats_subs::microdvd::MicroDvdMuxer::new()),
        "scc" => OutputFormat::long_name(&SccMuxer::new()),
        "srt" => OutputFormat::long_name(&SrtMuxer::new()),
        "ttml" => OutputFormat::long_name(&TtmlMuxer::new()),
        "webvtt" => OutputFormat::long_name(&WebVttMuxer::new()),
        other => panic!("unmapped muxer {other}"),
    }
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_NONE => "none",
        AV_CODEC_ID_SUBRIP => "subrip",
        AV_CODEC_ID_WEBVTT => "webvtt",
        AV_CODEC_ID_ASS => "ass",
        AV_CODEC_ID_MICRODVD => "microdvd",
        AV_CODEC_ID_JACOSUB => "jacosub",
        AV_CODEC_ID_EIA_608 => "eia_608",
        AV_CODEC_ID_TTML => "ttml",
        other => panic!("unmapped codec id {other}"),
    }
}

#[allow(clippy::too_many_lines)]
#[test]
fn oracle_format_descriptors_and_options_match_ffmpeg_help() {
    let blocks = load_help();
    assert_eq!(blocks.len(), 31, "23 demuxers + 8 muxers");
    let inputs = input_format_descs();
    let outputs = output_format_descs();
    assert_eq!(inputs.len(), 23);
    assert_eq!(outputs.len(), 8);

    let mut seen_demux = 0usize;
    let mut seen_mux = 0usize;

    for block in &blocks {
        let lines: Vec<&str> = block.text.lines().collect();
        if block.target == "demuxer" {
            seen_demux += 1;
            let desc = input_format_desc(&block.name)
                .unwrap_or_else(|| panic!("missing input descriptor {}", block.name));
            assert_eq!(
                lines[0],
                format!(
                    "Demuxer {} [{}]:",
                    block.name,
                    demuxer_long_name(&block.name)
                ),
                "{} header line",
                block.name
            );

            let mut idx = 1usize;
            let ext_line = lines
                .get(idx)
                .and_then(|l| l.strip_prefix("    Common extensions: "))
                .and_then(|s| s.strip_suffix('.'));
            if let Some(ext) = ext_line {
                assert_eq!(desc.extensions, Some(ext), "{} extensions", block.name);
                idx += 1;
            } else {
                assert_eq!(desc.extensions, None, "{} extensions", block.name);
            }
            assert_eq!(
                desc.read_probe.is_some(),
                block.name != "adf",
                "{} read_probe",
                block.name
            );
            if block.name == "webvtt" {
                assert_eq!(desc.mime_type, Some("text/vtt"));
            } else {
                assert_eq!(desc.mime_type, None, "{} mime", block.name);
            }

            let has_options = idx < lines.len();
            if has_options {
                assert!(
                    lines[idx].ends_with(" AVOptions:"),
                    "{} unexpected help line {}",
                    block.name,
                    lines[idx]
                );
                let expected = lines[idx..].join("\n") + "\n";
                let obj = demuxer_option_object(&block.name)
                    .unwrap_or_else(|| panic!("missing option object {}", block.name));
                let ours = render_options_like_ffmpeg(&obj, AV_OPT_FLAG_DECODING_PARAM);
                assert_eq!(ours, expected, "{} AVOptions block", block.name);
            } else {
                assert!(
                    demuxer_option_object(&block.name).is_none(),
                    "{} has no AVOptions upstream",
                    block.name
                );
            }
        } else {
            assert_eq!(block.target, "muxer");
            seen_mux += 1;
            let desc = output_format_desc(&block.name)
                .unwrap_or_else(|| panic!("missing output descriptor {}", block.name));
            assert_eq!(
                lines[0],
                format!(
                    "Muxer {} [{}]:",
                    block.name,
                    muxer_long_name(&block.name)
                ),
                "{} header line",
                block.name
            );

            let mut idx = 1usize;
            let ext = lines[idx]
                .strip_prefix("    Common extensions: ")
                .and_then(|s| s.strip_suffix('.'))
                .unwrap_or_else(|| panic!("{}: missing extensions line", block.name));
            assert_eq!(desc.extensions, Some(ext), "{} extensions", block.name);
            idx += 1;

            if let Some(mime) = lines[idx]
                .strip_prefix("    Mime type: ")
                .and_then(|s| s.strip_suffix('.'))
            {
                assert_eq!(desc.mime_type, Some(mime), "{} mime", block.name);
                idx += 1;
            } else {
                assert_eq!(desc.mime_type, None, "{} mime", block.name);
            }

            assert_eq!(
                lines[idx],
                format!(
                    "    Default subtitle codec: {}.",
                    codec_name(desc.subtitle_codec)
                ),
                "{} default subtitle codec",
                block.name
            );
            idx += 1;
            assert_eq!(desc.video_codec, AV_CODEC_ID_NONE);
            assert_eq!(desc.audio_codec, AV_CODEC_ID_NONE);

            let has_options = idx < lines.len();
            if has_options {
                assert!(
                    lines[idx].ends_with(" AVOptions:"),
                    "{} unexpected help line {}",
                    block.name,
                    lines[idx]
                );
                let expected = lines[idx..].join("\n") + "\n";
                let obj = muxer_option_object(&block.name)
                    .unwrap_or_else(|| panic!("missing option object {}", block.name));
                let ours = render_options_like_ffmpeg(&obj, AV_OPT_FLAG_ENCODING_PARAM);
                assert_eq!(ours, expected, "{} AVOptions block", block.name);
            } else {
                assert!(
                    muxer_option_object(&block.name).is_none(),
                    "{} has no AVOptions upstream",
                    block.name
                );
            }
        }
    }
    assert_eq!(seen_demux, 23);
    assert_eq!(seen_mux, 8);

    // Registration flags / defaults (not shown by `ffmpeg -h`).
    assert_eq!(
        srt_output_format_desc().flags,
        AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT
    );
    assert_eq!(
        rustmpeg_formats_subs::registration::ass_output_format_desc().flags,
        AVFMT_GLOBALHEADER | AVFMT_NOTIMESTAMPS | AVFMT_TS_NONSTRICT
    );
    assert_eq!(
        rustmpeg_formats_subs::registration::scc_output_format_desc().flags,
        AVFMT_GLOBALHEADER | AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT
    );
    assert_eq!(
        rustmpeg_formats_subs::registration::ttml_output_format_desc().flags,
        AVFMT_GLOBALHEADER | AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT
    );
    assert_eq!(srt_input_format_desc().flags, 0);
    assert_eq!(
        rustmpeg_formats_subs::registration::dvbsub_input_format_desc().flags,
        AVFMT_GENERIC_INDEX
    );

    let class_names = [
        webvtt_demuxer_class().class_name,
        microdvd_demuxer_class().class_name,
        aqtitle_demuxer_class().class_name,
        ass_muxer_class().class_name,
        sbg_demuxer_class().class_name,
        mcc_demuxer_class().class_name,
        mcc_muxer_class().class_name,
        bintext_demuxer_class().class_name,
        xbin_demuxer_class().class_name,
        adf_demuxer_class().class_name,
        idf_demuxer_class().class_name,
        dvbsub_demuxer_class().class_name,
    ];
    assert!(class_names.contains(&"WebVTT demuxer"));
    assert!(class_names.contains(&"ass muxer"));
    assert!(class_names.contains(&"generic raw demuxer"));
    assert_eq!(class_names.len(), 12);

    // Descriptors drive av_guess_format()/av_guess_codec().
    for (i, desc) in outputs.iter().enumerate() {
        assert_eq!(
            av_guess_format(Some(desc.name), None, None, &outputs),
            Some(i),
            "{} by name",
            desc.name
        );
        let first_ext = desc.extensions.unwrap().split(',').next().unwrap();
        assert_eq!(
            av_guess_format(None, Some(&format!("x.{first_ext}")), None, &outputs),
            Some(i),
            "{} by extension",
            desc.name
        );
        assert_eq!(
            av_guess_codec(
                desc,
                Some(desc.name),
                None,
                None,
                media_type::SUBTITLE,
                &outputs
            ),
            desc.subtitle_codec
        );
    }
}

// ---------------------------------------------------------------------------
// 2. UTF-16 text conversion / MCC BOM probe / scanf int storage
// ---------------------------------------------------------------------------

/// UTF-8 of `A U+0080 U+07FF B U+FF01 C U+10000 D` (the payload used in the
/// UTF-16 fixtures).
const PAYLOAD: &[u8] = b"A\xC2\x80\xDF\xBFB\xEF\xBC\x81C\xF0\x90\x80\x80D";

fn read_packets<D: InputFormat>(
    demux: &mut D,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> Vec<AVPacket> {
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => out.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    out
}

fn mux_srt(packets: &[AVPacket]) -> Vec<u8> {
    let mut out = MemoryIo::new_writable();
    let mut mux = SrtMuxer::new();
    let mut mctx = AVFormatContext::new("out.srt");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SUBRIP);
    }
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

fn mux_ass(extradata: &[u8], packets: &[AVPacket]) -> Vec<u8> {
    let mut out = MemoryIo::new_writable();
    let mut mux = AssMuxer::new();
    let mut mctx = AVFormatContext::new("out.ass");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_ASS);
        st.codecpar.extradata = extradata.to_vec();
    }
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn oracle_utf16_srt_webvtt_like_text_conversion() {
    // ffprobe 9.1:
    //   packet|pts=1000|dts=1000|duration=1500|size=15|pos=8
    //   packet|pts=3000|dts=3000|duration=1250|size=6|pos=102
    for (input, remux) in [
        (
            "tests/registration/u16le.srt.hex",
            "tests/registration/u16le_remux.srt.hex",
        ),
        (
            "tests/registration/u16be.srt.hex",
            "tests/registration/u16be_remux.srt.hex",
        ),
    ] {
        let data = load_hex(input);
        assert_eq!(SrtDemuxer::probe_bytes(&data), 100, "{input} probe");
        let mut demux = SrtDemuxer::new();
        let mut ctx = AVFormatContext::new("in.srt");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_SUBRIP);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 1000));
        assert_eq!(ctx.streams[0].start_time, 1000);

        let packets = read_packets(&mut demux, &mut ctx, &mut io);
        assert_eq!(packets.len(), 2, "{input} packets");
        assert_eq!(
            (packets[0].pts, packets[0].duration, packets[0].pos),
            (1000, 1500, 8),
            "{input} pkt 0"
        );
        assert_eq!(packets[0].data(), PAYLOAD, "{input} pkt 0 data");
        assert_eq!(packets[0].flags, pkt_flag::KEY);
        assert_eq!(
            (packets[1].pts, packets[1].duration, packets[1].pos),
            (3000, 1250, 102),
            "{input} pkt 1"
        );
        assert_eq!(packets[1].data(), b"Second", "{input} pkt 1 data");

        let ours = mux_srt(&packets);
        let oracle = load_hex(remux);
        assert_eq!(ours, oracle, "{input}: SRT remux vs ffmpeg 9.1");
    }
}

#[test]
fn oracle_utf16_ass_and_realtext() {
    // ffprobe 9.1 (u16le.ass):
    //   packet|pts=100|dts=100|duration=150|size=35|pos=408
    //   packet|pts=300|dts=300|duration=125|size=26|pos=530
    let data = load_hex("tests/registration/u16le.ass.hex");
    assert_eq!(AssDemuxer::probe_bytes(&data), 100);
    let mut demux = AssDemuxer::new();
    let mut ctx = AVFormatContext::new("in.ass");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_ASS);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 100));
    let extradata = ctx.streams[0].codecpar.extradata.clone();
    assert!(extradata.starts_with(b"[Script Info]\r\n"));
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 2);

    let mut expected0 = b"0,0,Default,,0,0,0,,".to_vec();
    expected0.extend_from_slice(PAYLOAD);
    assert_eq!(
        (packets[0].pts, packets[0].duration, packets[0].pos),
        (100, 150, 408)
    );
    assert_eq!(packets[0].data(), expected0.as_slice());
    assert_eq!(
        (packets[1].pts, packets[1].duration, packets[1].pos),
        (300, 125, 530)
    );
    assert_eq!(packets[1].data(), b"1,0,Default,,0,0,0,,Second");

    let ours = mux_ass(&extradata, &packets);
    let oracle = load_hex("tests/registration/u16le_remux.ass.hex");
    assert_eq!(ours, oracle, "ASS remux vs ffmpeg 9.1");

    // ffprobe 9.1 (u16le.rt):
    //   packet|pts=0|dts=0|duration=N/A|size=2|pos=N/A
    //   packet|pts=100|dts=100|duration=200|size=41|pos=51
    //   packet|pts=400|dts=400|duration=105|size=34|pos=121
    let data = load_hex("tests/registration/u16le.rt.hex");
    assert_eq!(RealTextDemuxer::probe_bytes(&data), 50);
    let mut demux = RealTextDemuxer::new();
    let mut ctx = AVFormatContext::new("in.rt");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_REALTEXT);
    assert_eq!(
        ctx.streams[0].codecpar.extradata,
        b"<window duration=\"10\">\0".to_vec()
    );
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 3);
    assert_eq!(
        (packets[0].pts, packets[0].duration, packets[0].pos),
        (0, 0, -1)
    );
    assert_eq!(packets[0].data(), b"\r\n");
    let mut expected1 = b"<time begin=\"1\" end=\"3\">".to_vec();
    expected1.extend_from_slice(PAYLOAD);
    expected1.extend_from_slice(b"\r\n");
    assert_eq!(
        (packets[1].pts, packets[1].duration, packets[1].pos),
        (100, 200, 51)
    );
    assert_eq!(packets[1].data(), expected1.as_slice());
    assert_eq!(
        (packets[2].pts, packets[2].duration, packets[2].pos),
        (400, 105, 121)
    );
    assert_eq!(
        packets[2].data(),
        b"<time begin=\"4\" end=\"5.5\">Second\r\n"
    );
}

#[test]
fn oracle_mcc_bom_probe_and_utf16_demux() {
    // ffprobe 9.1 on tests/mcc/basic.mcc.hex transcoded to UTF-16LE + BOM:
    //   format_name=mcc probe_score=100
    //   packet|pts=30|dts=30|duration=1|size=36|pos=3324
    //   packet|pts=90|dts=90|duration=1|size=36|pos=3543
    let data = load_hex("tests/registration/mcc_u16le.mcc.hex");
    assert_eq!(
        MccDemuxer::probe_bytes(&data),
        100,
        "mcc_probe uses ff_text_init_buf (BOM sniffing + UTF-16 conversion)"
    );
    // UTF-8 BOM is skipped too.
    assert_eq!(
        MccDemuxer::probe_bytes(
            b"\xEF\xBB\xBFFile Format=MacCaption_MCC V2.0\n"
        ),
        100
    );
    assert_eq!(
        MccDemuxer::probe_bytes(b"File Format=MacCaption_MCC V2.0\n"),
        100
    );
    assert_eq!(MccDemuxer::probe_bytes(b"not an mcc file"), 0);

    let mut demux = MccDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mcc");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_EIA_608);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 30));

    let expected_data = from_hex(
        "fc 94 20 fc 94 20 fc 94 ae fc 94 ae fc 94 70 fc 94 70 fc c8 e5 \
         fc 93 20 fc 94 2c fc 94 2c fc 94 2f fc 94 2f",
    );
    assert_eq!(expected_data.len(), 36);
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 2);
    for (i, (pts, pos)) in [(30i64, 3324i64), (90, 3543)].iter().enumerate() {
        assert_eq!(
            (packets[i].pts, packets[i].duration, packets[i].pos),
            (*pts, 1, *pos),
            "mcc pkt {i}"
        );
        assert_eq!(packets[i].data(), expected_data.as_slice(), "mcc pkt {i}");
    }
}

#[test]
fn oracle_webvtt_scanf_uint_wraps_to_int() {
    // ffprobe 9.1:
    //   packet|pts=-3600000|dts=-3600000|duration=3602000|size=4|pos=55
    let data = load_hex("tests/registration/huge.vtt.hex");
    assert_eq!(WebVttDemuxer::probe_bytes(&data), 100);
    let mut demux = WebVttDemuxer::new();
    let mut ctx = AVFormatContext::new("huge.vtt");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].start_time, -3_600_000);
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 1);
    assert_eq!(
        (packets[0].pts, packets[0].duration, packets[0].pos),
        (-3_600_000, 3_602_000, 55)
    );
    assert_eq!(packets[0].data(), b"Huge");
}

#[test]
fn oracle_srt_and_ass_scanf_int_clamps() {
    // ffprobe 9.1 (bigts.srt):
    //   packet|pts=2147483647|dts=2147483647|duration=7730938981716353|size=5|pos=3
    //   packet|pts=7730941129200000|dts=7730941129200000|duration=3601000|size=4|pos=52
    let data = load_hex("tests/registration/bigts.srt.hex");
    assert_eq!(SrtDemuxer::probe_bytes(&data), 100);
    let mut demux = SrtDemuxer::new();
    let mut ctx = AVFormatContext::new("bigts.srt");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 2);
    assert_eq!(
        (packets[0].pts, packets[0].duration, packets[0].pos),
        (2_147_483_647, 7_730_938_981_716_353, 3)
    );
    assert_eq!(packets[0].data(), b"BigMs");
    assert_eq!(
        (packets[1].pts, packets[1].duration, packets[1].pos),
        (7_730_941_129_200_000, 3_601_000, 52)
    );
    assert_eq!(packets[1].data(), b"BigH");

    // ffprobe 9.1 (bigts.ass):
    //   packet|pts=200|dts=200|duration=100|size=26|pos=269
    //   packet|pts=773094112920000|dts=773094112920000|duration=360100|size=24|pos=203
    let data = load_hex("tests/registration/bigts.ass.hex");
    assert_eq!(AssDemuxer::probe_bytes(&data), 100);
    let mut demux = AssDemuxer::new();
    let mut ctx = AVFormatContext::new("bigts.ass");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 2);
    assert_eq!(
        (packets[0].pts, packets[0].duration, packets[0].pos),
        (200, 100, 269)
    );
    assert_eq!(packets[0].data(), b"1,0,Default,,0,0,0,,Normal");
    assert_eq!(
        (packets[1].pts, packets[1].duration, packets[1].pos),
        (773_094_112_920_000, 360_100, 203)
    );
    assert_eq!(packets[1].data(), b"0,0,Default,,0,0,0,,BigH");
}

#[test]
fn oracle_help_fixture_covers_every_descriptor() {
    // Every descriptor in the tables has a help block in the embedded
    // oracle, so the comparisons above cannot silently skip a format.
    let blocks = load_help();
    for desc in input_format_descs() {
        assert!(
            blocks
                .iter()
                .any(|b| b.target == "demuxer" && b.name == desc.name),
            "missing help block for demuxer {}",
            desc.name
        );
    }
    for desc in output_format_descs() {
        assert!(
            blocks
                .iter()
                .any(|b| b.target == "muxer" && b.name == desc.name),
            "missing help block for muxer {}",
            desc.name
        );
    }
    // ProbeData helper sanity: the descriptor probe callback matches the
    // module's probe_bytes for an srt sample.
    let pd = probe_data(b"1\n00:00:01,000 --> 00:00:02,000\nHi\n", "x.srt");
    assert_eq!(srt_input_format_desc().read_probe.unwrap()(&pd), 100);
    assert_eq!(srt_output_format_desc().subtitle_codec, AV_CODEC_ID_SUBRIP);
}
