//! Format registration descriptors and `AVOption` classes for the text
//! subtitle demuxers/muxers - the `FFInputFormat` / `FFOutputFormat` lookup
//! fields and the `AVOption` tables of the C files ported in this crate
//! (`FFmpeg` release/9.1).
//!
//! The local [`InputFormat`](rustmpeg_format_core::context::InputFormat) /
//! [`OutputFormat`](rustmpeg_format_core::context::OutputFormat) traits only
//! carry `name()` / `long_name()`. The remaining registration data lives
//! here, following the same shape as the Ogg/GXF/MMF/APE crates:
//!
//! * [`input_format_descs`] / [`output_format_descs`]: the
//!   [`ProbeInputFormat`] and [`OutputFormatDesc`] tables (`name`,
//!   `extensions`, `mime_type`, `flags`, default codecs, `read_probe`),
//!   matching `ffmpeg -h demuxer=<name>` / `ffmpeg -h muxer=<name>` and
//!   `av_guess_format()` / `av_guess_codec()`.
//! * [`webvtt_demuxer_class`], [`microdvd_demuxer_class`],
//!   [`aqtitle_demuxer_class`], [`ass_muxer_class`], [`sbg_demuxer_class`],
//!   [`mcc_demuxer_class`], [`mcc_muxer_class`], [`bintext_demuxer_class`],
//!   [`xbin_demuxer_class`], [`adf_demuxer_class`], [`idf_demuxer_class`]
//!   and [`dvbsub_demuxer_class`]: the exact upstream `AVOption` tables with
//!   the upstream class names, help strings, defaults, ranges and flag bits.
//!   The `*_option_object()` helpers return an [`OptObject`] with defaults
//!   applied, so `av_opt_show2()` reproduces the `AVOptions:` block of
//!   `ffmpeg -h demuxer=<name>` / `-h muxer=<name>` byte for byte.
//! * [`demuxer_option_class`] / [`muxer_option_class`] and
//!   [`demuxer_option_object`] / [`muxer_option_object`]: lookup by format
//!   name.
//!
//! The option values themselves are consumed by the format structs' public
//! fields (`WebVttDemuxer::kind`, `MicroDvdDemuxer::frame_rate`,
//! `AqTitleDemuxer::frame_rate`, `AssMuxer::ignore_readorder`,
//! `SbgDemuxer::sample_rate`/`frame_size`/`max_file_size`,
//! `MccDemuxer::eia608_extract`, `MccMuxer::*`, `BinDemuxState::*`,
//! `DvbsubDemuxer::raw_packet_size`); the option tables here are the
//! registration/validation metadata.
//!
//! The `subfile` protocol's option class lives in
//! [`crate::subfile::subfile_option_class`].

use std::mem::offset_of;
use std::sync::Arc;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ASS, AV_CODEC_ID_EIA_608, AV_CODEC_ID_JACOSUB, AV_CODEC_ID_MICRODVD,
    AV_CODEC_ID_NONE, AV_CODEC_ID_SUBRIP, AV_CODEC_ID_TTML, AV_CODEC_ID_WEBVTT,
};
use rustmpeg_format_core::format::{
    AVFMT_GENERIC_INDEX, AVFMT_GLOBALHEADER, AVFMT_NOTIMESTAMPS, AVFMT_TS_NONSTRICT,
    AVFMT_VARIABLE_FPS, OutputFormatDesc, ProbeData, ProbeInputFormat,
};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_DECODING_PARAM, AV_OPT_FLAG_ENCODING_PARAM, AV_OPT_FLAG_SUBTITLE_PARAM, AVClass,
    AVOption, AVOptionType, OptDefaultValue, OptObject, av_opt_set_defaults, class_category,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
use rustmpeg_util::AVRational;

// ---------------------------------------------------------------------------
// Probe callbacks (`ProbeInputFormat.read_probe`)
// ---------------------------------------------------------------------------

/// `srt_probe`.
#[must_use]
pub fn srt_probe(pd: &ProbeData<'_>) -> i32 {
    crate::srt::SrtDemuxer::probe_bytes(pd.buf)
}

/// `webvtt_probe`.
#[must_use]
pub fn webvtt_probe(pd: &ProbeData<'_>) -> i32 {
    crate::webvtt::WebVttDemuxer::probe_bytes(pd.buf)
}

/// `ass_probe`.
#[must_use]
pub fn ass_probe(pd: &ProbeData<'_>) -> i32 {
    crate::ass::AssDemuxer::probe_bytes(pd.buf)
}

/// `microdvd_probe`.
#[must_use]
pub fn microdvd_probe(pd: &ProbeData<'_>) -> i32 {
    crate::microdvd::MicroDvdDemuxer::probe_bytes(pd.buf)
}

/// `jacosub_probe`.
#[must_use]
pub fn jacosub_probe(pd: &ProbeData<'_>) -> i32 {
    crate::jacosub::JacoSubDemuxer::probe_bytes(pd.buf)
}

/// `sami_probe`.
#[must_use]
pub fn sami_probe(pd: &ProbeData<'_>) -> i32 {
    crate::sami::SamiDemuxer::probe_bytes(pd.buf)
}

/// `scc_probe`.
#[must_use]
pub fn scc_probe(pd: &ProbeData<'_>) -> i32 {
    crate::scc::SccDemuxer::probe_bytes(pd.buf)
}

/// `mpl2_probe`.
#[must_use]
pub fn mpl2_probe(pd: &ProbeData<'_>) -> i32 {
    crate::mpl2::Mpl2Demuxer::probe_bytes(pd.buf)
}

/// `pjs_probe`.
#[must_use]
pub fn pjs_probe(pd: &ProbeData<'_>) -> i32 {
    crate::pjs::PjsDemuxer::probe_bytes(pd.buf)
}

/// `realtext_probe`.
#[must_use]
pub fn realtext_probe(pd: &ProbeData<'_>) -> i32 {
    crate::realtext::RealTextDemuxer::probe_bytes(pd.buf)
}

/// `sbg_probe`.
#[must_use]
pub fn sbg_probe(pd: &ProbeData<'_>) -> i32 {
    crate::sbg::sbg_probe(pd.buf)
}

/// `stl_probe`.
#[must_use]
pub fn stl_probe(pd: &ProbeData<'_>) -> i32 {
    crate::stl::StlDemuxer::probe_bytes(pd.buf)
}

/// `aqt_probe`.
#[must_use]
pub fn aqtitle_probe(pd: &ProbeData<'_>) -> i32 {
    crate::aqtitle::AqTitleDemuxer::probe_bytes(pd.buf)
}

/// `subviewer_probe`.
#[must_use]
pub fn subviewer_probe(pd: &ProbeData<'_>) -> i32 {
    crate::subviewer::SubViewerDemuxer::probe_bytes(pd.buf)
}

/// `subviewer1_probe`.
#[must_use]
pub fn subviewer1_probe(pd: &ProbeData<'_>) -> i32 {
    crate::subviewer1::SubViewer1Demuxer::probe_bytes(pd.buf)
}

/// `vplayer_probe`.
#[must_use]
pub fn vplayer_probe(pd: &ProbeData<'_>) -> i32 {
    crate::vplayer::VPlayerDemuxer::probe_bytes(pd.buf)
}

/// `mpsub_probe`.
#[must_use]
pub fn mpsub_probe(pd: &ProbeData<'_>) -> i32 {
    crate::mpsub::MpSubDemuxer::probe_bytes(pd.buf)
}

/// `mcc_probe`.
#[must_use]
pub fn mcc_probe(pd: &ProbeData<'_>) -> i32 {
    crate::mcc::MccDemuxer::probe_bytes(pd.buf)
}

/// `dvbsub_probe`.
#[must_use]
pub fn dvbsub_probe(pd: &ProbeData<'_>) -> i32 {
    crate::dvbsub::dvbsub_probe(pd.buf)
}

/// `bin_probe` (includes the `p->filename` extension check).
#[must_use]
pub fn bin_probe(pd: &ProbeData<'_>) -> i32 {
    crate::bintext::bin_probe(pd.buf, Some(pd.filename))
}

/// `xbin_probe`.
#[must_use]
pub fn xbin_probe(pd: &ProbeData<'_>) -> i32 {
    crate::bintext::xbin_probe(pd.buf)
}

/// `idf_probe`.
#[must_use]
pub fn idf_probe(pd: &ProbeData<'_>) -> i32 {
    crate::bintext::idf_probe(pd.buf)
}

// ---------------------------------------------------------------------------
// Input format descriptors (`FFInputFormat` lookup fields)
// ---------------------------------------------------------------------------

fn input_desc(
    name: &'static str,
    extensions: Option<&'static str>,
    mime_type: Option<&'static str>,
    flags: i32,
    read_probe: Option<fn(&ProbeData<'_>) -> i32>,
) -> ProbeInputFormat {
    ProbeInputFormat {
        name,
        extensions,
        mime_type,
        flags,
        read_probe,
    }
}

/// `ff_srt_demuxer` (srtdec.c).
#[must_use]
pub fn srt_input_format_desc() -> ProbeInputFormat {
    input_desc("srt", None, None, 0, Some(srt_probe))
}

/// `ff_webvtt_demuxer` (webvttdec.c).
#[must_use]
pub fn webvtt_input_format_desc() -> ProbeInputFormat {
    input_desc("webvtt", Some("vtt,webvtt"), Some("text/vtt"), 0, Some(webvtt_probe))
}

/// `ff_ass_demuxer` (assdec.c).
#[must_use]
pub fn ass_input_format_desc() -> ProbeInputFormat {
    input_desc("ass", None, None, 0, Some(ass_probe))
}

/// `ff_microdvd_demuxer` (microdvddec.c).
#[must_use]
pub fn microdvd_input_format_desc() -> ProbeInputFormat {
    input_desc("microdvd", None, None, 0, Some(microdvd_probe))
}

/// `ff_jacosub_demuxer` (jacosubdec.c).
#[must_use]
pub fn jacosub_input_format_desc() -> ProbeInputFormat {
    input_desc("jacosub", None, None, 0, Some(jacosub_probe))
}

/// `ff_sami_demuxer` (samidec.c).
#[must_use]
pub fn sami_input_format_desc() -> ProbeInputFormat {
    input_desc("sami", Some("smi,sami"), None, 0, Some(sami_probe))
}

/// `ff_scc_demuxer` (sccdec.c).
#[must_use]
pub fn scc_input_format_desc() -> ProbeInputFormat {
    input_desc("scc", Some("scc"), None, 0, Some(scc_probe))
}

/// `ff_mpl2_demuxer` (mpl2dec.c).
#[must_use]
pub fn mpl2_input_format_desc() -> ProbeInputFormat {
    input_desc("mpl2", Some("txt,mpl2"), None, 0, Some(mpl2_probe))
}

/// `ff_pjs_demuxer` (pjsdec.c).
#[must_use]
pub fn pjs_input_format_desc() -> ProbeInputFormat {
    input_desc("pjs", Some("pjs"), None, 0, Some(pjs_probe))
}

/// `ff_realtext_demuxer` (realtextdec.c).
#[must_use]
pub fn realtext_input_format_desc() -> ProbeInputFormat {
    input_desc("realtext", Some("rt"), None, 0, Some(realtext_probe))
}

/// `ff_sbg_demuxer` (sbgdec.c).
#[must_use]
pub fn sbg_input_format_desc() -> ProbeInputFormat {
    input_desc("sbg", Some("sbg"), None, 0, Some(sbg_probe))
}

/// `ff_stl_demuxer` (stldec.c).
#[must_use]
pub fn stl_input_format_desc() -> ProbeInputFormat {
    input_desc("stl", Some("stl"), None, 0, Some(stl_probe))
}

/// `ff_aqtitle_demuxer` (aqtitledec.c).
#[must_use]
pub fn aqtitle_input_format_desc() -> ProbeInputFormat {
    input_desc("aqtitle", Some("aqt"), None, 0, Some(aqtitle_probe))
}

/// `ff_subviewer_demuxer` (subviewerdec.c).
#[must_use]
pub fn subviewer_input_format_desc() -> ProbeInputFormat {
    input_desc("subviewer", Some("sub"), None, 0, Some(subviewer_probe))
}

/// `ff_subviewer1_demuxer` (subviewer1dec.c).
#[must_use]
pub fn subviewer1_input_format_desc() -> ProbeInputFormat {
    input_desc("subviewer1", Some("sub"), None, 0, Some(subviewer1_probe))
}

/// `ff_vplayer_demuxer` (vplayerdec.c).
#[must_use]
pub fn vplayer_input_format_desc() -> ProbeInputFormat {
    input_desc("vplayer", Some("txt"), None, 0, Some(vplayer_probe))
}

/// `ff_mpsub_demuxer` (mpsubdec.c).
#[must_use]
pub fn mpsub_input_format_desc() -> ProbeInputFormat {
    input_desc("mpsub", Some("sub"), None, 0, Some(mpsub_probe))
}

/// `ff_mcc_demuxer` (mccdec.c).
#[must_use]
pub fn mcc_input_format_desc() -> ProbeInputFormat {
    input_desc("mcc", Some("mcc"), None, 0, Some(mcc_probe))
}

/// `ff_dvbsub_demuxer` (`FF_DEF_RAWSUB_DEMUXER(dvbsub, ..., AVFMT_GENERIC_INDEX)`).
#[must_use]
pub fn dvbsub_input_format_desc() -> ProbeInputFormat {
    input_desc(
        "dvbsub",
        None,
        None,
        AVFMT_GENERIC_INDEX,
        Some(dvbsub_probe),
    )
}

/// `ff_bintext_demuxer` (bintext.c).
#[must_use]
pub fn bintext_input_format_desc() -> ProbeInputFormat {
    input_desc("bin", None, None, 0, Some(bin_probe))
}

/// `ff_xbin_demuxer` (bintext.c).
#[must_use]
pub fn xbin_input_format_desc() -> ProbeInputFormat {
    input_desc("xbin", None, None, 0, Some(xbin_probe))
}

/// `ff_adf_demuxer` (bintext.c; no `read_probe` upstream).
#[must_use]
pub fn adf_input_format_desc() -> ProbeInputFormat {
    input_desc("adf", Some("adf"), None, 0, None)
}

/// `ff_idf_demuxer` (bintext.c).
#[must_use]
pub fn idf_input_format_desc() -> ProbeInputFormat {
    input_desc("idf", Some("idf"), None, 0, Some(idf_probe))
}

/// Every subtitle demuxer descriptor, in crate module order.
#[must_use]
pub fn input_format_descs() -> Vec<ProbeInputFormat> {
    vec![
        srt_input_format_desc(),
        webvtt_input_format_desc(),
        ass_input_format_desc(),
        microdvd_input_format_desc(),
        jacosub_input_format_desc(),
        sami_input_format_desc(),
        scc_input_format_desc(),
        mpl2_input_format_desc(),
        pjs_input_format_desc(),
        realtext_input_format_desc(),
        sbg_input_format_desc(),
        stl_input_format_desc(),
        aqtitle_input_format_desc(),
        subviewer_input_format_desc(),
        subviewer1_input_format_desc(),
        vplayer_input_format_desc(),
        mpsub_input_format_desc(),
        mcc_input_format_desc(),
        dvbsub_input_format_desc(),
        bintext_input_format_desc(),
        xbin_input_format_desc(),
        adf_input_format_desc(),
        idf_input_format_desc(),
    ]
}

/// Look up an input descriptor by format name.
#[must_use]
pub fn input_format_desc(name: &str) -> Option<ProbeInputFormat> {
    input_format_descs().into_iter().find(|d| d.name == name)
}

// ---------------------------------------------------------------------------
// Output format descriptors (`FFOutputFormat` lookup fields)
// ---------------------------------------------------------------------------

fn output_desc(
    name: &'static str,
    extensions: Option<&'static str>,
    mime_type: Option<&'static str>,
    flags: i32,
    subtitle_codec: i32,
) -> OutputFormatDesc {
    OutputFormatDesc {
        name,
        extensions,
        mime_type,
        flags,
        video_codec: AV_CODEC_ID_NONE,
        audio_codec: AV_CODEC_ID_NONE,
        subtitle_codec,
    }
}

/// `ff_srt_muxer` (srtenc.c).
#[must_use]
pub fn srt_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "srt",
        Some("srt"),
        Some("application/x-subrip"),
        AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT,
        AV_CODEC_ID_SUBRIP,
    )
}

/// `ff_webvtt_muxer` (webvttenc.c).
#[must_use]
pub fn webvtt_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "webvtt",
        Some("vtt"),
        Some("text/vtt"),
        AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT,
        AV_CODEC_ID_WEBVTT,
    )
}

/// `ff_ass_muxer` (assenc.c).
#[must_use]
pub fn ass_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "ass",
        Some("ass,ssa"),
        Some("text/x-ass"),
        AVFMT_GLOBALHEADER | AVFMT_NOTIMESTAMPS | AVFMT_TS_NONSTRICT,
        AV_CODEC_ID_ASS,
    )
}

/// `ff_microdvd_muxer` (microdvdenc.c).
#[must_use]
pub fn microdvd_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "microdvd",
        Some("sub"),
        Some("text/x-microdvd"),
        AVFMT_NOTIMESTAMPS,
        AV_CODEC_ID_MICRODVD,
    )
}

/// `ff_jacosub_muxer` (jacosubenc.c).
#[must_use]
pub fn jacosub_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "jacosub",
        Some("jss,js"),
        Some("text/x-jacosub"),
        AVFMT_TS_NONSTRICT,
        AV_CODEC_ID_JACOSUB,
    )
}

/// `ff_scc_muxer` (sccenc.c).
#[must_use]
pub fn scc_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "scc",
        Some("scc"),
        None,
        AVFMT_GLOBALHEADER | AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT,
        AV_CODEC_ID_EIA_608,
    )
}

/// `ff_mcc_muxer` (mccenc.c).
#[must_use]
pub fn mcc_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "mcc",
        Some("mcc"),
        None,
        AVFMT_GLOBALHEADER,
        AV_CODEC_ID_EIA_608,
    )
}

/// `ff_ttml_muxer` (ttmlenc.c).
#[must_use]
pub fn ttml_output_format_desc() -> OutputFormatDesc {
    output_desc(
        "ttml",
        Some("ttml"),
        Some("text/ttml"),
        AVFMT_GLOBALHEADER | AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT,
        AV_CODEC_ID_TTML,
    )
}

/// Every subtitle muxer descriptor, in alphabetical order.
#[must_use]
pub fn output_format_descs() -> Vec<OutputFormatDesc> {
    vec![
        ass_output_format_desc(),
        jacosub_output_format_desc(),
        mcc_output_format_desc(),
        microdvd_output_format_desc(),
        scc_output_format_desc(),
        srt_output_format_desc(),
        ttml_output_format_desc(),
        webvtt_output_format_desc(),
    ]
}

/// Look up an output descriptor by format name.
#[must_use]
pub fn output_format_desc(name: &str) -> Option<OutputFormatDesc> {
    output_format_descs().into_iter().find(|d| d.name == name)
}

// ---------------------------------------------------------------------------
// AVOption classes
// ---------------------------------------------------------------------------

const SUBTITLE_DECODE_FLAGS: i32 = AV_OPT_FLAG_SUBTITLE_PARAM | AV_OPT_FLAG_DECODING_PARAM;
const ENC_FLAGS: i32 = AV_OPT_FLAG_ENCODING_PARAM;
const DEC_FLAGS: i32 = AV_OPT_FLAG_DECODING_PARAM;

/// `webvtt_demuxer_class.class_name`.
pub const WEBVTT_DEMUXER_CLASS_NAME: &str = "WebVTT demuxer";
/// `microdvd_class.class_name`.
pub const MICRODVD_DEMUXER_CLASS_NAME: &str = "microdvddec";
/// `aqt_class.class_name`.
pub const AQTITLE_DEMUXER_CLASS_NAME: &str = "aqtdec";
/// `ass_class.class_name`.
pub const ASS_MUXER_CLASS_NAME: &str = "ass muxer";
/// `sbg_demuxer_class.class_name`.
pub const SBG_DEMUXER_CLASS_NAME: &str = "sbg_demuxer";
/// `mcc_class.class_name`.
pub const MCC_DEMUXER_CLASS_NAME: &str = "mcc demuxer";
/// `mcc_muxer_class.class_name`.
pub const MCC_MUXER_CLASS_NAME: &str = "mcc muxer";
/// `ff_raw_demuxer_class.class_name`.
pub const DVBSUB_DEMUXER_CLASS_NAME: &str = "generic raw demuxer";
/// `CLASS("Binary text demuxer").class_name`.
pub const BINTEXT_DEMUXER_CLASS_NAME: &str = "Binary text demuxer";
/// `CLASS("eXtended BINary text (XBIN) demuxer").class_name`.
pub const XBIN_DEMUXER_CLASS_NAME: &str = "eXtended BINary text (XBIN) demuxer";
/// `CLASS("Artworx Data Format demuxer").class_name`.
pub const ADF_DEMUXER_CLASS_NAME: &str = "Artworx Data Format demuxer";
/// `CLASS("iCE Draw File demuxer").class_name`.
pub const IDF_DEMUXER_CLASS_NAME: &str = "iCE Draw File demuxer";

fn make_class(name: &'static str, options: Vec<AVOption>) -> AVClass {
    let mut class = AVClass::with_options(name, options);
    class.version = LIBAVUTIL_VERSION_INT;
    class
}

fn object_from_class(class: AVClass) -> OptObject {
    let mut obj = OptObject::new(Arc::new(class));
    av_opt_set_defaults(&mut obj);
    obj
}

// ---- WebVTT demuxer (`kind`) --------------------------------------------

/// `WebVTT demuxer` option fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WebVttDemuxerOptFields {
    /// `AVClass *class` (keeps every option offset non-zero, like C).
    pub class: usize,
    /// `kind` (`AV_OPT_TYPE_INT`, default 0).
    pub kind: i32,
}

/// Constant of the `kind` option (`webvtt_kind` unit).
#[must_use]
pub fn webvtt_kind_constant(name: &str, help: &str, value: i64) -> AVOption {
    AVOption::constant(name, help, "webvtt_kind", value).flags_bits(SUBTITLE_DECODE_FLAGS)
}

/// `webvtt_demuxer_class` option table, in table order.
#[must_use]
pub fn webvtt_demuxer_options() -> Vec<AVOption> {
    vec![
        AVOption::new(
            "kind",
            "Set kind of WebVTT track",
            offset_of!(WebVttDemuxerOptFields, kind),
            AVOptionType::INT,
            OptDefaultValue::Int(0),
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(SUBTITLE_DECODE_FLAGS)
        .unit("webvtt_kind"),
        webvtt_kind_constant("subtitles", "WebVTT subtitles kind", 0),
        webvtt_kind_constant("captions", "WebVTT captions kind", 0x1_0000),
        webvtt_kind_constant("descriptions", "WebVTT descriptions kind", 0x2_0000),
        webvtt_kind_constant("metadata", "WebVTT metadata kind", 0x4_0000),
    ]
}

/// `webvtt_demuxer_class`.
#[must_use]
pub fn webvtt_demuxer_class() -> AVClass {
    make_class(WEBVTT_DEMUXER_CLASS_NAME, webvtt_demuxer_options())
}

/// `WebVTT demuxer` option object with defaults.
#[must_use]
pub fn webvtt_demuxer_option_object() -> OptObject {
    object_from_class(webvtt_demuxer_class())
}

// ---- MicroDVD demuxer (`subfps`) ---------------------------------------

/// `microdvd_class` option table.
#[must_use]
pub fn microdvd_demuxer_options() -> Vec<AVOption> {
    vec![
        AVOption::rational(
            "subfps",
            "set the movie frame rate fallback",
            8,
            0.0,
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(SUBTITLE_DECODE_FLAGS),
    ]
}

/// `microdvd_class`.
#[must_use]
pub fn microdvd_demuxer_class() -> AVClass {
    make_class(MICRODVD_DEMUXER_CLASS_NAME, microdvd_demuxer_options())
}

/// `microdvddec` option object with defaults.
#[must_use]
pub fn microdvd_demuxer_option_object() -> OptObject {
    object_from_class(microdvd_demuxer_class())
}

// ---- AQTitle demuxer (`subfps`) ----------------------------------------

/// `aqt_class` option table.
#[must_use]
pub fn aqtitle_demuxer_options() -> Vec<AVOption> {
    vec![
        AVOption::rational("subfps", "set the movie frame rate", 8, 25.0)
            .range(0.0, f64::from(i32::MAX))
            .flags_bits(SUBTITLE_DECODE_FLAGS),
    ]
}

/// `aqt_class`.
#[must_use]
pub fn aqtitle_demuxer_class() -> AVClass {
    make_class(AQTITLE_DEMUXER_CLASS_NAME, aqtitle_demuxer_options())
}

/// `aqtdec` option object with defaults.
#[must_use]
pub fn aqtitle_demuxer_option_object() -> OptObject {
    object_from_class(aqtitle_demuxer_class())
}

// ---- ASS muxer (`ignore_readorder`) ------------------------------------

/// `ass_class` option table.
#[must_use]
pub fn ass_muxer_options() -> Vec<AVOption> {
    vec![
        AVOption::boolean(
            "ignore_readorder",
            "write events immediately, even if they're out-of-order",
            8,
            0,
        )
        .flags_bits(ENC_FLAGS),
    ]
}

/// `ass_class`.
#[must_use]
pub fn ass_muxer_class() -> AVClass {
    make_class(ASS_MUXER_CLASS_NAME, ass_muxer_options())
}

/// `ass muxer` option object with defaults.
#[must_use]
pub fn ass_muxer_option_object() -> OptObject {
    object_from_class(ass_muxer_class())
}

// ---- SBG demuxer (`sample_rate`, `frame_size`, `max_file_size`) ---------

/// `sbg_demuxer` option fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SbgDemuxerOptFields {
    /// `AVClass *class` (keeps every option offset non-zero, like C).
    pub class: usize,
    /// `sample_rate` (`AV_OPT_TYPE_INT`, default 0).
    pub sample_rate: i32,
    /// `frame_size` (`AV_OPT_TYPE_INT`, default 0).
    pub frame_size: i32,
    /// `max_file_size` (`AV_OPT_TYPE_INT`, default 5000000).
    pub max_file_size: i32,
}

/// `sbg_demuxer_class` option table.
#[must_use]
pub fn sbg_demuxer_options() -> Vec<AVOption> {
    vec![
        AVOption::int(
            "sample_rate",
            "",
            offset_of!(SbgDemuxerOptFields, sample_rate),
            0,
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(DEC_FLAGS),
        AVOption::int(
            "frame_size",
            "",
            offset_of!(SbgDemuxerOptFields, frame_size),
            0,
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(DEC_FLAGS),
        AVOption::int(
            "max_file_size",
            "",
            offset_of!(SbgDemuxerOptFields, max_file_size),
            5_000_000,
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(DEC_FLAGS),
    ]
}

/// `sbg_demuxer_class`.
#[must_use]
pub fn sbg_demuxer_class() -> AVClass {
    make_class(SBG_DEMUXER_CLASS_NAME, sbg_demuxer_options())
}

/// `sbg_demuxer` option object with defaults.
#[must_use]
pub fn sbg_demuxer_option_object() -> OptObject {
    object_from_class(sbg_demuxer_class())
}

// ---- MCC demuxer (`eia608_extract`) ------------------------------------

/// `mcc_class` option table.
#[must_use]
pub fn mcc_demuxer_options() -> Vec<AVOption> {
    vec![
        AVOption::boolean(
            "eia608_extract",
            "extract EIA-608/708 captions from VANC packets",
            8,
            1,
        )
        .flags_bits(SUBTITLE_DECODE_FLAGS),
    ]
}

/// `mcc_class` (`AV_CLASS_CATEGORY_DEMUXER`).
#[must_use]
pub fn mcc_demuxer_class() -> AVClass {
    let mut class = make_class(MCC_DEMUXER_CLASS_NAME, mcc_demuxer_options());
    class.category = class_category::DEMUXER;
    class
}

/// `mcc demuxer` option object with defaults.
#[must_use]
pub fn mcc_demuxer_option_object() -> OptObject {
    object_from_class(mcc_demuxer_class())
}

// ---- MCC muxer (5 options) ---------------------------------------------

/// `mcc muxer` option fields (option offsets only; C's `MCCContext` has
/// `AVTimecode timecode` and `int64_t twenty_four_hr` between `class` and
/// `override_time_code_rate`).
#[repr(C)]
pub struct MccMuxerOptFields {
    /// `AVClass *class` (keeps every option offset non-zero, like C).
    pub class: usize,
    /// `override_time_code_rate` (`AV_OPT_TYPE_STRING`, default NULL).
    pub override_time_code_rate: usize,
    /// `use_u_alias` (`AV_OPT_TYPE_BOOL`, default 0).
    pub use_u_alias: i32,
    /// `mcc_version` (`AV_OPT_TYPE_UINT`, default 2, range 1..2).
    pub mcc_version: u32,
    /// `creation_program` (`AV_OPT_TYPE_STRING`, default NULL).
    pub creation_program: usize,
    /// `creation_time` (`AV_OPT_TYPE_STRING`, default "now").
    pub creation_time: usize,
}

/// `mcc_muxer_class` option table, in table order.
#[must_use]
pub fn mcc_muxer_options() -> Vec<AVOption> {
    vec![
        AVOption::string(
            "override_time_code_rate",
            "override the `Time Code Rate` value in the output",
            offset_of!(MccMuxerOptFields, override_time_code_rate),
            None,
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(ENC_FLAGS),
        AVOption::boolean(
            "use_u_alias",
            "use the U alias for E1h 00h 00h 00h, disabled by default because some .mcc files disagree on whether it has 2 or 3 zero bytes",
            offset_of!(MccMuxerOptFields, use_u_alias),
            0,
        )
        .flags_bits(ENC_FLAGS),
        AVOption::new(
            "mcc_version",
            "the mcc file format version",
            offset_of!(MccMuxerOptFields, mcc_version),
            AVOptionType::UINT,
            OptDefaultValue::Int(2),
        )
        .range(1.0, 2.0)
        .flags_bits(ENC_FLAGS),
        AVOption::string(
            "creation_program",
            "the creation program",
            offset_of!(MccMuxerOptFields, creation_program),
            None,
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(ENC_FLAGS),
        AVOption::string(
            "creation_time",
            "the creation time",
            offset_of!(MccMuxerOptFields, creation_time),
            Some("now"),
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(ENC_FLAGS),
    ]
}

/// `mcc_muxer_class`.
#[must_use]
pub fn mcc_muxer_class() -> AVClass {
    make_class(MCC_MUXER_CLASS_NAME, mcc_muxer_options())
}

/// `mcc muxer` option object with defaults.
#[must_use]
pub fn mcc_muxer_option_object() -> OptObject {
    object_from_class(mcc_muxer_class())
}

// ---- Binary text family (`linespeed`, `video_size`, `framerate`) --------

/// `BinDemuxContext` option fields.
#[repr(C)]
pub struct BintextOptFields {
    /// `AVClass *class` (keeps every option offset non-zero, like C).
    pub class: usize,
    /// `chars_per_frame` / `linespeed` (`AV_OPT_TYPE_INT`, default 6000).
    pub linespeed: i32,
    /// `width` (`AV_OPT_TYPE_IMAGE_SIZE` low half, default 0).
    pub width: i32,
    /// `height` (`AV_OPT_TYPE_IMAGE_SIZE` high half, default 0).
    pub height: i32,
    /// `framerate` (`AV_OPT_TYPE_VIDEO_RATE`, default "25").
    pub framerate: AVRational,
}

/// The shared `options[]` of bin/xbin/adf/idf in table order.
#[must_use]
pub fn bintext_options() -> Vec<AVOption> {
    vec![
        AVOption::int(
            "linespeed",
            "set simulated line speed (bytes per second)",
            offset_of!(BintextOptFields, linespeed),
            6000,
        )
        .range(1.0, f64::from(i32::MAX))
        .flags_bits(DEC_FLAGS),
        AVOption::new(
            "video_size",
            "set video size, such as 640x480 or hd720.",
            offset_of!(BintextOptFields, width),
            AVOptionType::IMAGE_SIZE,
            OptDefaultValue::Str(None),
        )
        .range(0.0, 0.0)
        .flags_bits(DEC_FLAGS),
        AVOption::new(
            "framerate",
            "set framerate (frames per second)",
            offset_of!(BintextOptFields, framerate),
            AVOptionType::VIDEO_RATE,
            OptDefaultValue::Str(Some("25".to_string())),
        )
        .range(0.0, f64::from(i32::MAX))
        .flags_bits(DEC_FLAGS),
    ]
}

/// `CLASS("Binary text demuxer")`.
#[must_use]
pub fn bintext_demuxer_class() -> AVClass {
    make_class(BINTEXT_DEMUXER_CLASS_NAME, bintext_options())
}

/// `CLASS("eXtended BINary text (XBIN) demuxer")`.
#[must_use]
pub fn xbin_demuxer_class() -> AVClass {
    make_class(XBIN_DEMUXER_CLASS_NAME, bintext_options())
}

/// `CLASS("Artworx Data Format demuxer")`.
#[must_use]
pub fn adf_demuxer_class() -> AVClass {
    make_class(ADF_DEMUXER_CLASS_NAME, bintext_options())
}

/// `CLASS("iCEDraw File demuxer")`.
#[must_use]
pub fn idf_demuxer_class() -> AVClass {
    make_class(IDF_DEMUXER_CLASS_NAME, bintext_options())
}

/// `Binary text demuxer` option object with defaults.
#[must_use]
pub fn bintext_demuxer_option_object() -> OptObject {
    object_from_class(bintext_demuxer_class())
}

/// `eXtended BINary text (XBIN) demuxer` option object with defaults.
#[must_use]
pub fn xbin_demuxer_option_object() -> OptObject {
    object_from_class(xbin_demuxer_class())
}

/// `Artworx Data Format demuxer` option object with defaults.
#[must_use]
pub fn adf_demuxer_option_object() -> OptObject {
    object_from_class(adf_demuxer_class())
}

/// `iCEDraw File demuxer` option object with defaults.
#[must_use]
pub fn idf_demuxer_option_object() -> OptObject {
    object_from_class(idf_demuxer_class())
}

// ---- Raw dvbsub (`raw_packet_size`) ------------------------------------

/// `ff_raw_demuxer_class` option table (`rawdec.c`).
#[must_use]
pub fn dvbsub_demuxer_options() -> Vec<AVOption> {
    vec![
        AVOption::int("raw_packet_size", "", 8, i64::from(crate::dvbsub::RAW_PACKET_SIZE))
            .range(1.0, f64::from(i32::MAX))
            .flags_bits(DEC_FLAGS),
    ]
}

/// `ff_raw_demuxer_class`.
#[must_use]
pub fn dvbsub_demuxer_class() -> AVClass {
    make_class(DVBSUB_DEMUXER_CLASS_NAME, dvbsub_demuxer_options())
}

/// `generic raw demuxer` option object with defaults.
#[must_use]
pub fn dvbsub_demuxer_option_object() -> OptObject {
    object_from_class(dvbsub_demuxer_class())
}

// ---- Lookup helpers ----------------------------------------------------

/// The option class of a demuxer, by format name (None when the format has
/// no private options).
#[must_use]
pub fn demuxer_option_class(name: &str) -> Option<AVClass> {
    match name {
        "webvtt" => Some(webvtt_demuxer_class()),
        "microdvd" => Some(microdvd_demuxer_class()),
        "aqtitle" => Some(aqtitle_demuxer_class()),
        "sbg" => Some(sbg_demuxer_class()),
        "mcc" => Some(mcc_demuxer_class()),
        "bin" => Some(bintext_demuxer_class()),
        "xbin" => Some(xbin_demuxer_class()),
        "adf" => Some(adf_demuxer_class()),
        "idf" => Some(idf_demuxer_class()),
        "dvbsub" => Some(dvbsub_demuxer_class()),
        _ => None,
    }
}

/// The option class of a muxer, by format name (None when the format has
/// no private options).
#[must_use]
pub fn muxer_option_class(name: &str) -> Option<AVClass> {
    match name {
        "ass" => Some(ass_muxer_class()),
        "mcc" => Some(mcc_muxer_class()),
        _ => None,
    }
}

/// An option object with defaults for a demuxer, by format name.
#[must_use]
pub fn demuxer_option_object(name: &str) -> Option<OptObject> {
    demuxer_option_class(name).map(object_from_class)
}

/// An option object with defaults for a muxer, by format name.
#[must_use]
pub fn muxer_option_object(name: &str) -> Option<OptObject> {
    muxer_option_class(name).map(object_from_class)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::format::{av_guess_codec, av_guess_format, media_type};
    use rustmpeg_util::opt::{
        AV_OPT_ALLOW_NULL, av_opt_get, av_opt_get_image_size, av_opt_get_int, av_opt_get_q,
        av_opt_show2, av_opt_set,
    };

    #[test]
    fn descriptors_cover_all_formats() {
        let inputs = input_format_descs();
        assert_eq!(inputs.len(), 23);
        let outputs = output_format_descs();
        assert_eq!(outputs.len(), 8);

        // av_guess_format / av_guess_codec follow the upstream descriptor.
        assert_eq!(
            av_guess_format(None, Some("x.srt"), None, &outputs),
            Some(5)
        );
        assert_eq!(
            av_guess_format(None, Some("x.vtt"), Some("text/vtt"), &outputs),
            Some(7)
        );
        assert_eq!(
            av_guess_format(Some("ass"), None, None, &outputs),
            Some(0)
        );
        assert_eq!(
            av_guess_codec(
                &outputs[5],
                Some("srt"),
                None,
                None,
                media_type::SUBTITLE,
                &outputs
            ),
            AV_CODEC_ID_SUBRIP
        );

        // Probes are wired for every demuxer except adf (upstream has no
        // read_probe for adf).
        for d in &inputs {
            assert_eq!(
                d.read_probe.is_some(),
                d.name != "adf",
                "{} read_probe",
                d.name
            );
        }
        fn pd(buf: &[u8]) -> ProbeData<'_> {
            ProbeData {
                filename: "x.srt",
                buf,
                mime_type: None,
            }
        }
        assert_eq!(
            input_format_desc("srt").unwrap().read_probe.unwrap()(&pd(
                b"1\n00:00:01,000 --> 00:00:02,000\nHi\n"
            )),
            100
        );
        assert_eq!(input_format_desc("dvbsub").unwrap().flags, AVFMT_GENERIC_INDEX);
    }

    #[test]
    fn webvtt_kind_option_constants_and_show() {
        let mut obj = webvtt_demuxer_option_object();
        assert_eq!(av_opt_get_int(&obj, "kind", 0).unwrap(), 0);
        assert_eq!(av_opt_set(&mut obj, "kind", Some("captions"), 0), 0);
        assert_eq!(av_opt_get_int(&obj, "kind", 0).unwrap(), 0x1_0000);
        assert_eq!(av_opt_set(&mut obj, "kind", Some("262144"), 0), 0);
        assert_eq!(av_opt_get_int(&obj, "kind", 0).unwrap(), 0x4_0000);
        assert_eq!(av_opt_set(&mut obj, "kind", Some("-1"), 0), -34);
        assert_eq!(av_opt_set(&mut obj, "kind", Some("bogus"), 0), -22);

        let mut text = String::new();
        av_opt_show2(&obj, &mut text, SUBTITLE_DECODE_FLAGS, 0);
        assert_eq!(
            text,
            "WebVTT demuxer AVOptions:\n\
             \x20 -kind              <int>        .D...S..... Set kind of WebVTT track (from 0 to INT_MAX) (default subtitles)\n\
             \x20    subtitles       0            .D...S..... WebVTT subtitles kind\n\
             \x20    captions        65536        .D...S..... WebVTT captions kind\n\
             \x20    descriptions    131072       .D...S..... WebVTT descriptions kind\n\
             \x20    metadata        262144       .D...S..... WebVTT metadata kind\n"
        );
    }

    #[test]
    fn microdvd_and_aqtitle_subfps_options() {
        let mut mdvd = microdvd_demuxer_option_object();
        assert_eq!(av_opt_get_q(&mdvd, "subfps", 0).unwrap().num, 0);
        assert_eq!(av_opt_get_q(&mdvd, "subfps", 0).unwrap().den, 1);
        assert_eq!(av_opt_set(&mut mdvd, "subfps", Some("30000/1001"), 0), 0);
        assert_eq!(av_opt_get_q(&mdvd, "subfps", 0).unwrap().num, 30000);
        assert_eq!(av_opt_get_q(&mdvd, "subfps", 0).unwrap().den, 1001);
        assert_eq!(av_opt_set(&mut mdvd, "subfps", Some("-1"), 0), -34);

        let mut aqt = aqtitle_demuxer_option_object();
        let q = av_opt_get_q(&aqt, "subfps", 0).unwrap();
        assert_eq!((q.num, q.den), (25, 1));
        assert_eq!(av_opt_set(&mut aqt, "subfps", Some("50/1"), 0), 0);
    }

    #[test]
    fn mcc_and_sbg_and_ass_options() {
        let mut ass = ass_muxer_option_object();
        assert_eq!(av_opt_get_int(&ass, "ignore_readorder", 0).unwrap(), 0);
        assert_eq!(av_opt_set(&mut ass, "ignore_readorder", Some("1"), 0), 0);
        assert_eq!(av_opt_get_int(&ass, "ignore_readorder", 0).unwrap(), 1);

        let mcc = mcc_demuxer_option_object();
        assert_eq!(mcc.class().category, class_category::DEMUXER);
        assert_eq!(av_opt_get_int(&mcc, "eia608_extract", 0).unwrap(), 1);

        let mut mcc_mux = mcc_muxer_option_object();
        assert_eq!(av_opt_get_int(&mcc_mux, "mcc_version", 0).unwrap(), 2);
        assert_eq!(av_opt_get_int(&mcc_mux, "use_u_alias", 0).unwrap(), 0);
        let mut s: Option<String> = Some("sentinel".to_string());
        assert_eq!(av_opt_get(&mcc_mux, "creation_time", 0, &mut s), 0);
        assert_eq!(s.as_deref(), Some("now"));
        let mut s: Option<String> = Some("sentinel".to_string());
        assert_eq!(
            av_opt_get(&mcc_mux, "override_time_code_rate", AV_OPT_ALLOW_NULL, &mut s),
            0
        );
        assert_eq!(s, None);
        assert_eq!(av_opt_set(&mut mcc_mux, "mcc_version", Some("3"), 0), -34);
        assert_eq!(av_opt_set(&mut mcc_mux, "mcc_version", Some("1"), 0), 0);
        assert_eq!(av_opt_set(&mut mcc_mux, "creation_time", Some("2020-01-02"), 0), 0);
        let mut text = String::new();
        av_opt_show2(&mcc_mux, &mut text, ENC_FLAGS, 0);
        assert!(text.contains("(default \"now\")") || text.contains("2020-01-02"));
        assert!(text.contains("(from 1 to 2)"));

        let sbg = sbg_demuxer_option_object();
        assert_eq!(av_opt_get_int(&sbg, "max_file_size", 0).unwrap(), 5_000_000);
        assert_eq!(av_opt_get_int(&sbg, "sample_rate", 0).unwrap(), 0);
    }

    #[test]
    fn bintext_and_dvbsub_options() {
        let mut bin = bintext_demuxer_option_object();
        assert_eq!(av_opt_get_int(&bin, "linespeed", 0).unwrap(), 6000);
        let mut rate: Option<String> = None;
        assert_eq!(av_opt_get(&bin, "framerate", 0, &mut rate), 0);
        assert_eq!(rate.as_deref(), Some("25/1"));
        assert_eq!(av_opt_set(&mut bin, "video_size", Some("640x480"), 0), 0);
        assert_eq!(
            av_opt_get_image_size(&bin, "video_size", 0).unwrap(),
            (640, 480)
        );
        assert_eq!(av_opt_set(&mut bin, "framerate", Some("30000/1001"), 0), 0);
        let mut rate: Option<String> = None;
        assert_eq!(av_opt_get(&bin, "framerate", 0, &mut rate), 0);
        assert_eq!(rate.as_deref(), Some("30000/1001"));
        let mut text = String::new();
        av_opt_show2(&bin, &mut text, DEC_FLAGS, 0);
        assert_eq!(
            text,
            "Binary text demuxer AVOptions:\n\
             \x20 -linespeed         <int>        .D......... set simulated line speed (bytes per second) (from 1 to INT_MAX) (default 6000)\n\
             \x20 -video_size        <image_size> .D......... set video size, such as 640x480 or hd720.\n\
             \x20 -framerate         <video_rate> .D......... set framerate (frames per second) (default \"25\")\n"
        );

        let mut dvb = dvbsub_demuxer_option_object();
        assert_eq!(av_opt_get_int(&dvb, "raw_packet_size", 0).unwrap(), 1024);
        assert_eq!(av_opt_set(&mut dvb, "raw_packet_size", Some("0"), 0), -34);

        assert!(demuxer_option_class("srt").is_none());
        assert!(demuxer_option_class("webvtt").is_some());
        assert!(muxer_option_class("srt").is_none());
        assert!(muxer_option_class("mcc").is_some());
        assert!(demuxer_option_object("ass").is_none());
        assert!(muxer_option_object("ass").is_some());
    }
}
