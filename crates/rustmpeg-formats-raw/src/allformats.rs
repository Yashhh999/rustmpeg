//! `libavformat/allformats.c` — the format registry (FFmpeg release/9.1).
//!
//! Upstream the file is nothing but data plus three small functions:
//!
//! * one `extern const FFInputFormat ff_*_demuxer;` /
//!   `extern const FFOutputFormat ff_*_muxer;` declaration per container,
//!   in a fixed (roughly alphabetical) order;
//! * `#include "libavformat/muxer_list.c"` /
//!   `#include "libavformat/demuxer_list.c"` — the generated,
//!   NULL-terminated pointer arrays (see below);
//! * `av_muxer_iterate()`, `av_demuxer_iterate()` and
//!   `avpriv_register_devices()`.
//!
//! # How the C lists are generated
//!
//! `configure` runs
//!
//! ```text
//! MUXER_LIST=$(find_things_extern muxer FFOutputFormat libavformat/allformats.c)
//! DEMUXER_LIST=$(find_things_extern demuxer FFInputFormat libavformat/allformats.c)
//! ```
//!
//! where `find_things_extern` is the sed
//!
//! ```text
//! sed -n "s/^[^#]*extern const.*$pattern *ff_\([^ ]*\)_$thing;/\1_$out/p"
//! ```
//!
//! i.e. the symbol suffixes in *file order*.  `print_enabled_components`
//! then emits
//!
//! ```c
//! static const FFOutputFormat * const muxer_list[] = {
//!     &ff_a64_muxer,
//!     ...
//!     NULL };
//! ```
//!
//! for every component `configure` left enabled.  The C iterators walk that
//! array and treat the trailing `NULL` as the end of the static part:
//!
//! ```c
//! static const uintptr_t size = sizeof(muxer_list)/sizeof(muxer_list[0]) - 1;
//! ```
//!
//! (`- 1` drops the sentinel).
//!
//! # Rust model
//!
//! * [`DEMUXER_LIST`] / [`MUXER_LIST`] hold the `AVInputFormat.name` /
//!   `AVOutputFormat.name` strings of every declaration, in the same
//!   allformats.c order.  The full declaration set is kept (as if every
//!   component were enabled, like the Gyan 9.1 full-build oracle); a
//!   configured build subsets it.  The C `NULL` sentinel is the slice end.
//! * The C `void **opaque` iterator is `&mut Option<usize>`: `None` is the
//!   C `NULL` (iteration start), `Some(i)` is the index.  When the C
//!   function returns `NULL` it does **not** touch `*opaque`; the Rust port
//!   preserves that (a second call returns `None` again).
//! * The C `_Atomic` globals are a `RwLock<Option<&'static [&'static str]>>`.
//!   C arrays are `NULL`-terminated; Rust slices are not.
//!
//! # Symbol-suffix aliasing
//!
//! Most entries keep their symbol suffix as the format name.  The
//! exceptions (commented inline) come from the definition macros:
//!
//! * `PCMDEF(name, ...)` (pcmdec.c/pcmenc.c) defines
//!   `ff_pcm_<name>_{demuxer,muxer}` with `.p.name = #name` — e.g.
//!   `ff_pcm_s16le_demuxer` is `"s16le"`.
//! * `IMAGEAUTO_DEMUXER(imgname, ...)` (img2dec.c) defines
//!   `ff_image_<imgname>_pipe_demuxer` with name `<imgname>_pipe`.
//! * `FF_DEF_RAWVIDEO_DEMUXER(2)` / `FF_DEF_RAWSUB_DEMUXER` (rawdec.h)
//!   stringize the first argument (identity here).
//! * Hand-written aliases: `ff_bintext_demuxer` = `"bin"`,
//!   `ff_fourxm_demuxer` = `"4xm"`, `ff_matroska_demuxer` =
//!   `"matroska,webm"`, `ff_mov_demuxer` = `"mov,mp4,m4a,3gp,3g2,mj2"`,
//!   `ff_mpegps_demuxer` = `"mpeg"`, `ff_msnwc_tcp_demuxer` =
//!   `"msnwctcp"`, `ff_segafilm_demuxer` = `"film_cpk"`,
//!   `ff_shorten_demuxer` = `"shn"`, `ff_smacker_demuxer` = `"smk"`,
//!   `ff_str_demuxer` = `"psxstr"`, `ff_threedostr_demuxer` = `"3dostr"`,
//!   `ff_vc1t_demuxer` = `"vc1test"`, `ff_wc3_demuxer` = `"wc3movie"`,
//!   `ff_matroska_audio_muxer` = `"matroska"` (same name as
//!   `ff_matroska_muxer`; ffprobe's `-formats` dedups it),
//!   `ff_mpeg1system_muxer` = `"mpeg"`, `ff_mpeg1vcd_muxer` = `"vcd"`,
//!   `ff_mpeg2dvd_muxer` = `"dvd"`, `ff_mpeg2svcd_muxer` = `"svcd"`,
//!   `ff_mpeg2vob_muxer` = `"vob"`, `ff_stream_segment_muxer` =
//!   `"stream_segment,ssegment"`, `ff_tg2_muxer` = `"3g2"`,
//!   `ff_tgp_muxer` = `"3gp"`.
//!
//! # Documented limits
//!
//! * The C lists carry the full `FFInputFormat` / `FFOutputFormat`
//!   descriptors (`long_name`, `extensions`, `mime_type`, `flags`,
//!   `priv_class`, callbacks).  The iteration API only exposes `name`, so
//!   the Rust registry carries the names; the per-format descriptors live
//!   in the individual modules of this crate.
//! * `avpriv_register_devices()` is the libavdevice hook; no device is
//!   linked into this crate, so it is only kept for API parity (and
//!   tested with synthetic lists).
//! * The dynamic lists are modelled as optional static slices, not as a
//!   global constructor registry.
//! * Out-of-bounds dynamic indices are bounds-checked to `None`; C would
//!   read past the `NULL` terminator (undefined behaviour).

use std::sync::RwLock;

/// The generated `demuxer_list[]` (allformats.c extern order), as
/// `AVInputFormat.name` strings.  371 entries.
pub static DEMUXER_LIST: &[&str] = &[
    "aa",
    "aac",
    "aax",
    "ac3",
    "ac4",
    "ace",
    "acm",
    "act",
    "adf",
    "adp",
    "ads",
    "adx",
    "aea",
    "afc",
    "aiff",
    "aix",
    "alp",
    "amr",
    "amrnb",
    "amrwb",
    "anm",
    "apac",
    "apc",
    "ape",
    "apm",
    "apng",
    "aptx",
    "aptx_hd",
    "apv",
    "aqtitle",
    "argo_asf",
    "argo_brp",
    "argo_cvg",
    "asf",
    "ass",
    "ast",
    "astc",
    "au",
    "av1",
    "avi",
    "avr",
    "avs",
    "avs2",
    "avs3",
    "bethsoftvid",
    "bfi",
    "bin", // ff_bintext_demuxer
    "bink",
    "binka",
    "bit",
    "bitpacked",
    "bmv",
    "bfstm",
    "brstm",
    "boa",
    "bonk",
    "c93",
    "caf",
    "cavsvideo",
    "cdg",
    "cdxl",
    "cine",
    "codec2",
    "codec2raw",
    "concat",
    "dash",
    "data",
    "daud",
    "dcstr",
    "derf",
    "dfa",
    "dfpwm",
    "dhav",
    "dirac",
    "dnxhd",
    "dsf",
    "dsicin",
    "dss",
    "dts",
    "dtshd",
    "dv",
    "dvbsub",
    "dvbtxt",
    "dxa",
    "ea",
    "ea_cdata",
    "eac3",
    "epaf",
    "evc",
    "ffmetadata",
    "filmstrip",
    "fits",
    "flac",
    "flic",
    "flv",
    "live_flv",
    "4xm", // ff_fourxm_demuxer
    "frm",
    "fsb",
    "fwse",
    "g722",
    "g723_1",
    "g726",
    "g726le",
    "g728",
    "g729",
    "gdv",
    "genh",
    "gif",
    "gsm",
    "gxf",
    "h261",
    "h263",
    "h264",
    "hca",
    "hcom",
    "hevc",
    "hls",
    "hnm",
    "hxvs",
    "iamf",
    "ico",
    "idcin",
    "idf",
    "iff",
    "ifv",
    "ilbc",
    "image2",
    "image2pipe",
    "alias_pix", // ff_image2_alias_pix_demuxer
    "brender_pix", // ff_image2_brender_pix_demuxer
    "imf",
    "ingenient",
    "ipmovie",
    "ipu",
    "ircam",
    "iss",
    "iv8",
    "ivf",
    "ivr",
    "jacosub",
    "jv",
    "jpeg_mpf",
    "jpegxl_anim",
    "ktx",
    "kux",
    "kvag",
    "laf",
    "lc3",
    "lmlm4",
    "loas",
    "luodat",
    "lrc",
    "lvf",
    "lxf",
    "m4v",
    "mca",
    "mcc",
    "matroska,webm", // ff_matroska_demuxer
    "mgsts",
    "microdvd",
    "mjpeg",
    "mjpeg_2000",
    "mlp",
    "mlv",
    "mm",
    "mmf",
    "mods",
    "moflex",
    "mov,mp4,m4a,3gp,3g2,mj2", // ff_mov_demuxer
    "mp3",
    "mpc",
    "mpc8",
    "mpeg", // ff_mpegps_demuxer
    "mpegts",
    "mpegtsraw",
    "mpegvideo",
    "mpjpeg",
    "mpl2",
    "mpsub",
    "msf",
    "msnwctcp", // ff_msnwc_tcp_demuxer
    "msp",
    "mtaf",
    "mtv",
    "musx",
    "mv",
    "mvi",
    "mvr",
    "mxf",
    "mxg",
    "nc",
    "nistsphere",
    "nsp",
    "nsv",
    "nut",
    "nuv",
    "obu",
    "ogg",
    "oma",
    "osq",
    "paf",
    "alaw", // ff_pcm_alaw_demuxer
    "mulaw", // ff_pcm_mulaw_demuxer
    "vidc", // ff_pcm_vidc_demuxer
    "f64be", // ff_pcm_f64be_demuxer
    "f64le", // ff_pcm_f64le_demuxer
    "f32be", // ff_pcm_f32be_demuxer
    "f32le", // ff_pcm_f32le_demuxer
    "s32be", // ff_pcm_s32be_demuxer
    "s32le", // ff_pcm_s32le_demuxer
    "s24be", // ff_pcm_s24be_demuxer
    "s24le", // ff_pcm_s24le_demuxer
    "s16be", // ff_pcm_s16be_demuxer
    "s16le", // ff_pcm_s16le_demuxer
    "s8", // ff_pcm_s8_demuxer
    "u32be", // ff_pcm_u32be_demuxer
    "u32le", // ff_pcm_u32le_demuxer
    "u24be", // ff_pcm_u24be_demuxer
    "u24le", // ff_pcm_u24le_demuxer
    "u16be", // ff_pcm_u16be_demuxer
    "u16le", // ff_pcm_u16le_demuxer
    "u8", // ff_pcm_u8_demuxer
    "pdv",
    "pjs",
    "pmp",
    "pp_bnk",
    "pva",
    "pvf",
    "qcp",
    "qoa",
    "r3d",
    "rawvideo",
    "rcwt",
    "realtext",
    "redspark",
    "rka",
    "rl2",
    "rm",
    "roq",
    "rpl",
    "rsd",
    "rso",
    "rtp",
    "rtsp",
    "s337m",
    "sami",
    "sap",
    "sbc",
    "sbg",
    "scc",
    "scd",
    "sdns",
    "sdp",
    "sdr2",
    "sds",
    "sdx",
    "film_cpk", // ff_segafilm_demuxer
    "ser",
    "sga",
    "shn", // ff_shorten_demuxer
    "siff",
    "simbiosis_imx",
    "sln",
    "smk", // ff_smacker_demuxer
    "smjpeg",
    "smush",
    "sol",
    "sox",
    "spdif",
    "srt",
    "psxstr", // ff_str_demuxer
    "stl",
    "subviewer1",
    "subviewer",
    "sup",
    "svag",
    "svs",
    "swf",
    "tak",
    "tedcaptions",
    "thp",
    "3dostr", // ff_threedostr_demuxer
    "tiertexseq",
    "tmv",
    "truehd",
    "tta",
    "txd",
    "tty",
    "ty",
    "usm",
    "v210",
    "v210x",
    "vag",
    "vc1",
    "vc1test", // ff_vc1t_demuxer
    "vividas",
    "vivo",
    "vmd",
    "vobsub",
    "voc",
    "vpk",
    "vplayer",
    "vqf",
    "vvc",
    "w64",
    "wady",
    "wavarc",
    "wav",
    "wc3movie", // ff_wc3_demuxer
    "webm_dash_manifest",
    "webp_anim",
    "webvtt",
    "wsaud",
    "wsd",
    "wsvqa",
    "wtv",
    "wve",
    "wv",
    "xa",
    "xbin",
    "xmd",
    "xmv",
    "xvag",
    "xwma",
    "yop",
    "yuv4mpegpipe",
    "bmp_pipe", // ff_image_bmp_pipe_demuxer
    "cri_pipe", // ff_image_cri_pipe_demuxer
    "dds_pipe", // ff_image_dds_pipe_demuxer
    "dpx_pipe", // ff_image_dpx_pipe_demuxer
    "exr_pipe", // ff_image_exr_pipe_demuxer
    "gem_pipe", // ff_image_gem_pipe_demuxer
    "gif_pipe", // ff_image_gif_pipe_demuxer
    "hdr_pipe", // ff_image_hdr_pipe_demuxer
    "j2k_pipe", // ff_image_j2k_pipe_demuxer
    "jpeg_pipe", // ff_image_jpeg_pipe_demuxer
    "jpegls_pipe", // ff_image_jpegls_pipe_demuxer
    "jpegxl_pipe", // ff_image_jpegxl_pipe_demuxer
    "jpegxs_pipe", // ff_image_jpegxs_pipe_demuxer
    "pam_pipe", // ff_image_pam_pipe_demuxer
    "pbm_pipe", // ff_image_pbm_pipe_demuxer
    "pcx_pipe", // ff_image_pcx_pipe_demuxer
    "pfm_pipe", // ff_image_pfm_pipe_demuxer
    "pgmyuv_pipe", // ff_image_pgmyuv_pipe_demuxer
    "pgm_pipe", // ff_image_pgm_pipe_demuxer
    "pgx_pipe", // ff_image_pgx_pipe_demuxer
    "phm_pipe", // ff_image_phm_pipe_demuxer
    "photocd_pipe", // ff_image_photocd_pipe_demuxer
    "pictor_pipe", // ff_image_pictor_pipe_demuxer
    "png_pipe", // ff_image_png_pipe_demuxer
    "ppm_pipe", // ff_image_ppm_pipe_demuxer
    "psd_pipe", // ff_image_psd_pipe_demuxer
    "qdraw_pipe", // ff_image_qdraw_pipe_demuxer
    "qoi_pipe", // ff_image_qoi_pipe_demuxer
    "rw2_pipe", // ff_image_rw2_pipe_demuxer
    "sgi_pipe", // ff_image_sgi_pipe_demuxer
    "svg_pipe", // ff_image_svg_pipe_demuxer
    "sunrast_pipe", // ff_image_sunrast_pipe_demuxer
    "tiff_pipe", // ff_image_tiff_pipe_demuxer
    "vbn_pipe", // ff_image_vbn_pipe_demuxer
    "webp_pipe", // ff_image_webp_pipe_demuxer
    "xbm_pipe", // ff_image_xbm_pipe_demuxer
    "xpm_pipe", // ff_image_xpm_pipe_demuxer
    "xwd_pipe", // ff_image_xwd_pipe_demuxer
    "avisynth",
    "dvdvideo",
    "libgme",
    "libmodplug",
    "libopenmpt",
    "vapoursynth",
];

/// The generated `muxer_list[]` (allformats.c extern order), as
/// `AVOutputFormat.name` strings.  189 entries (188 unique names:
/// `ff_matroska_audio_muxer` shares `"matroska"` with `ff_matroska_muxer`).
pub static MUXER_LIST: &[&str] = &[
    "a64",
    "ac3",
    "ac4",
    "adts",
    "adx",
    "aea",
    "aiff",
    "alp",
    "amr",
    "amv",
    "apm",
    "apng",
    "aptx",
    "aptx_hd",
    "apv",
    "argo_asf",
    "argo_cvg",
    "asf",
    "ass",
    "ast",
    "asf_stream",
    "astc",
    "au",
    "avi",
    "avif",
    "avm2",
    "avs2",
    "avs3",
    "bit",
    "caf",
    "cavsvideo",
    "codec2",
    "codec2raw",
    "crc",
    "dash",
    "data",
    "daud",
    "dfpwm",
    "dirac",
    "dnxhd",
    "dts",
    "dv",
    "eac3",
    "evc",
    "f4v",
    "ffmetadata",
    "fifo",
    "filmstrip",
    "fits",
    "flac",
    "flv",
    "framecrc",
    "framehash",
    "framemd5",
    "g722",
    "g723_1",
    "g726",
    "g726le",
    "gif",
    "gsm",
    "gxf",
    "h261",
    "h263",
    "h264",
    "hash",
    "hds",
    "hevc",
    "hls",
    "iamf",
    "ico",
    "ilbc",
    "image2",
    "image2pipe",
    "ipod",
    "ircam",
    "ismv",
    "iterm2",
    "ivf",
    "jacosub",
    "jpeg_mpf",
    "ktx",
    "kvag",
    "latm",
    "lc3",
    "lrc",
    "m4v",
    "mcc",
    "md5",
    "matroska",
    "matroska", // ff_matroska_audio_muxer
    "microdvd",
    "mjpeg",
    "mlp",
    "mmf",
    "mov",
    "mp2",
    "mp3",
    "mp4",
    "mpeg", // ff_mpeg1system_muxer
    "vcd", // ff_mpeg1vcd_muxer
    "mpeg1video",
    "dvd", // ff_mpeg2dvd_muxer
    "svcd", // ff_mpeg2svcd_muxer
    "mpeg2video",
    "vob", // ff_mpeg2vob_muxer
    "mpegts",
    "mpjpeg",
    "mxf",
    "mxf_d10",
    "mxf_opatom",
    "null",
    "nut",
    "obu",
    "oga",
    "ogg",
    "ogv",
    "oma",
    "opus",
    "alaw", // ff_pcm_alaw_muxer
    "mulaw", // ff_pcm_mulaw_muxer
    "vidc", // ff_pcm_vidc_muxer
    "f64be", // ff_pcm_f64be_muxer
    "f64le", // ff_pcm_f64le_muxer
    "f32be", // ff_pcm_f32be_muxer
    "f32le", // ff_pcm_f32le_muxer
    "s32be", // ff_pcm_s32be_muxer
    "s32le", // ff_pcm_s32le_muxer
    "s24be", // ff_pcm_s24be_muxer
    "s24le", // ff_pcm_s24le_muxer
    "s16be", // ff_pcm_s16be_muxer
    "s16le", // ff_pcm_s16le_muxer
    "s8", // ff_pcm_s8_muxer
    "u32be", // ff_pcm_u32be_muxer
    "u32le", // ff_pcm_u32le_muxer
    "u24be", // ff_pcm_u24be_muxer
    "u24le", // ff_pcm_u24le_muxer
    "u16be", // ff_pcm_u16be_muxer
    "u16le", // ff_pcm_u16le_muxer
    "u8", // ff_pcm_u8_muxer
    "pdv",
    "psp",
    "rawvideo",
    "rcwt",
    "rm",
    "roq",
    "rso",
    "rtp",
    "rtp_mpegts",
    "rtsp",
    "sap",
    "sbc",
    "scc",
    "film_cpk", // ff_segafilm_muxer
    "segment",
    "stream_segment,ssegment", // ff_stream_segment_muxer
    "smjpeg",
    "smoothstreaming",
    "sox",
    "spx",
    "spdif",
    "srt",
    "streamhash",
    "sup",
    "swf",
    "tee",
    "3g2", // ff_tg2_muxer
    "3gp", // ff_tgp_muxer
    "mkvtimestamp_v2",
    "truehd",
    "tta",
    "ttml",
    "uncodedframecrc",
    "vc1",
    "vc1test", // ff_vc1t_muxer
    "voc",
    "vvc",
    "w64",
    "wav",
    "webm",
    "webm_dash_manifest",
    "webm_chunk",
    "webp",
    "webvtt",
    "whip",
    "wsaud",
    "wtv",
    "wv",
    "yuv4mpegpipe",
    "chromaprint",
];

/// C: `static const FFInputFormat  * const _Atomic indev_list  = NULL;`
static INDEV_LIST: RwLock<Option<&'static [&'static str]>> = RwLock::new(None);

/// C: `static const FFOutputFormat * const _Atomic outdev_list = NULL;`
static OUTDEV_LIST: RwLock<Option<&'static [&'static str]>> = RwLock::new(None);

/// `av_muxer_iterate()`: next muxer name, or `None` at the end.
///
/// ```c
/// const AVOutputFormat *av_muxer_iterate(void **opaque)
/// {
///     static const uintptr_t size = sizeof(muxer_list)/sizeof(muxer_list[0]) - 1;
///     uintptr_t i = (uintptr_t)*opaque;
///     const FFOutputFormat *const *outdevs;
///     const FFOutputFormat *f = NULL;
///
///     if (i < size) {
///         f = muxer_list[i];
///     } else if (outdevs = atomic_load_explicit(&outdev_list, memory_order_relaxed)) {
///         f = outdevs[i - size];
///     }
///
///     if (f) {
///         *opaque = (void*)(i + 1);
///         return &f->p;
///     }
///     return NULL;
/// }
/// ```
#[must_use]
pub fn av_muxer_iterate(opaque: &mut Option<usize>) -> Option<&'static str> {
    // The generated C array ends with a NULL sentinel, so the C `size`
    // (sizeof/sizeof - 1) is the number of real entries; the Rust slice has
    // no sentinel and its len() is already that size.
    let size = MUXER_LIST.len();
    let i = opaque.unwrap_or(0);
    let f = if i < size {
        Some(MUXER_LIST[i])
    } else {
        // C: else if (outdevs = atomic_load_explicit(&outdev_list, memory_order_relaxed))
        let outdevs = OUTDEV_LIST.read().unwrap();
        match *outdevs {
            Some(outdevs) => outdevs.get(i - size).copied(),
            None => None,
        }
    };
    if let Some(name) = f {
        // C: *opaque = (void*)(i + 1);
        *opaque = Some(i + 1);
        Some(name)
    } else {
        // C returns NULL without touching *opaque.
        None
    }
}

/// `av_demuxer_iterate()`: next demuxer name, or `None` at the end.
///
/// ```c
/// const AVInputFormat *av_demuxer_iterate(void **opaque)
/// {
///     static const uintptr_t size = sizeof(demuxer_list)/sizeof(demuxer_list[0]) - 1;
///     uintptr_t i = (uintptr_t)*opaque;
///     const FFInputFormat *const *indevs;
///     const FFInputFormat *f = NULL;
///
///     if (i < size) {
///         f = demuxer_list[i];
///     } else if (indevs = atomic_load_explicit(&indev_list, memory_order_relaxed)) {
///         f = indevs[i - size];
///     }
///
///     if (f) {
///         *opaque = (void*)(i + 1);
///         return &f->p;
///     }
///     return NULL;
/// }
/// ```
#[must_use]
pub fn av_demuxer_iterate(opaque: &mut Option<usize>) -> Option<&'static str> {
    let size = DEMUXER_LIST.len();
    let i = opaque.unwrap_or(0);
    let f = if i < size {
        Some(DEMUXER_LIST[i])
    } else {
        // C: else if (indevs = atomic_load_explicit(&indev_list, memory_order_relaxed))
        let indevs = INDEV_LIST.read().unwrap();
        match *indevs {
            Some(indevs) => indevs.get(i - size).copied(),
            None => None,
        }
    };
    if let Some(name) = f {
        // C: *opaque = (void*)(i + 1);
        *opaque = Some(i + 1);
        Some(name)
    } else {
        // C returns NULL without touching *opaque.
        None
    }
}

/// `avpriv_register_devices()`: install the dynamic (external device) lists.
///
/// ```c
/// void avpriv_register_devices(const FFOutputFormat * const o[], const FFInputFormat * const i[])
/// {
///     atomic_store_explicit(&outdev_list, o, memory_order_relaxed);
///     atomic_store_explicit(&indev_list,  i, memory_order_relaxed);
/// }
/// ```
///
/// `None` models the C `NULL` pointer.  The C arrays are `NULL`-terminated;
/// the Rust slices are not.
pub fn avpriv_register_devices(
    outdevs: Option<&'static [&'static str]>,
    indevs: Option<&'static [&'static str]>,
) {
    *OUTDEV_LIST.write().unwrap() = outdevs;
    *INDEV_LIST.write().unwrap() = indevs;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes the tests that touch the process-global dynamic lists.
    static GLOBAL_LOCK: Mutex<()> = Mutex::new(());

    fn collect_demuxers() -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut opaque = None;
        while let Some(n) = av_demuxer_iterate(&mut opaque) {
            out.push(n);
        }
        out
    }

    fn collect_muxers() -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut opaque = None;
        while let Some(n) = av_muxer_iterate(&mut opaque) {
            out.push(n);
        }
        out
    }

    #[test]
    fn static_lists_are_the_full_allformats_set() {
        // 371 demuxers / 189 muxers in allformats.c extern order.
        assert_eq!(DEMUXER_LIST.len(), 371);
        assert_eq!(MUXER_LIST.len(), 189);
        assert_eq!(DEMUXER_LIST.first(), Some(&"aa"));
        assert_eq!(DEMUXER_LIST.last(), Some(&"vapoursynth"));
        assert_eq!(MUXER_LIST.first(), Some(&"a64"));
        assert_eq!(MUXER_LIST.last(), Some(&"chromaprint"));
        for n in DEMUXER_LIST.iter().chain(MUXER_LIST.iter()) {
            assert!(!n.is_empty(), "empty format name");
        }
        // The only duplicate is ff_matroska_audio_muxer (name "matroska",
        // same as ff_matroska_muxer); ffprobe's -formats dedups it.
        let mut mux = MUXER_LIST.to_vec();
        mux.sort_unstable();
        mux.dedup();
        assert_eq!(mux.len(), 188);
        let mut dem = DEMUXER_LIST.to_vec();
        dem.sort_unstable();
        dem.dedup();
        assert_eq!(dem.len(), DEMUXER_LIST.len());
    }

    #[test]
    fn demuxer_iteration_from_none() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        avpriv_register_devices(None, None);
        assert_eq!(collect_demuxers(), DEMUXER_LIST);
    }

    #[test]
    fn muxer_iteration_from_none() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        avpriv_register_devices(None, None);
        assert_eq!(collect_muxers(), MUXER_LIST);
    }

    #[test]
    fn opaque_is_untouched_on_exhaustion() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        avpriv_register_devices(None, None);
        let mut opaque = None;
        let mut n = 0;
        while av_demuxer_iterate(&mut opaque).is_some() {
            n += 1;
        }
        assert_eq!(n, DEMUXER_LIST.len());
        // C: return NULL without touching *opaque.
        assert_eq!(opaque, Some(DEMUXER_LIST.len()));
        assert_eq!(av_demuxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(DEMUXER_LIST.len()));
        // ... and the same for muxers.
        let mut opaque = None;
        while av_muxer_iterate(&mut opaque).is_some() {}
        assert_eq!(opaque, Some(MUXER_LIST.len()));
        assert_eq!(av_muxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(MUXER_LIST.len()));
    }

    #[test]
    fn opaque_index_resumes() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        avpriv_register_devices(None, None);
        let mut opaque = Some(1);
        assert_eq!(
            av_demuxer_iterate(&mut opaque),
            DEMUXER_LIST.get(1).copied()
        );
        assert_eq!(opaque, Some(2));
        // Past the end: NULL, opaque untouched.
        let mut opaque = Some(usize::MAX);
        assert_eq!(av_demuxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(usize::MAX));
    }

    #[test]
    fn dynamic_lists_append_after_static() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        static OUT: &[&str] = &["oracle_out1", "oracle_out2"];
        static IN: &[&str] = &["oracle_in1"];
        avpriv_register_devices(Some(OUT), Some(IN));

        let mut want = MUXER_LIST.to_vec();
        want.extend_from_slice(OUT);
        assert_eq!(collect_muxers(), want);

        let mut want = DEMUXER_LIST.to_vec();
        want.extend_from_slice(IN);
        assert_eq!(collect_demuxers(), want);

        avpriv_register_devices(None, None);
    }

    #[test]
    fn dynamic_lists_replace_and_clear() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        static A: &[&str] = &["a"];
        static B: &[&str] = &["b1", "b2", "b3"];
        avpriv_register_devices(Some(A), None);
        // indevs NULL: demuxer iteration stops at the static end.
        assert_eq!(collect_demuxers().len(), DEMUXER_LIST.len());
        // Replace both.
        avpriv_register_devices(Some(B), Some(A));
        assert_eq!(collect_muxers().len(), MUXER_LIST.len() + B.len());
        assert_eq!(collect_demuxers().len(), DEMUXER_LIST.len() + A.len());
        // Clear.
        avpriv_register_devices(None, None);
        assert_eq!(collect_muxers().len(), MUXER_LIST.len());
        assert_eq!(collect_demuxers().len(), DEMUXER_LIST.len());
    }

    #[test]
    fn dynamic_list_out_of_bounds_returns_none() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        static ONE: &[&str] = &["only"];
        avpriv_register_devices(Some(ONE), Some(ONE));
        // i = size + 1 is past the 1-element dynamic list.  C reads the
        // NULL terminator (outdevs[1]) and returns NULL; Rust bounds-checks.
        let mut opaque = Some(MUXER_LIST.len() + 1);
        assert_eq!(av_muxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(MUXER_LIST.len() + 1));
        let mut opaque = Some(DEMUXER_LIST.len() + 1);
        assert_eq!(av_demuxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(DEMUXER_LIST.len() + 1));
        avpriv_register_devices(None, None);
    }
}
