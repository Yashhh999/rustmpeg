//! Port of `libavformat/allformats.c` (FFmpeg release/9.1) — the format
//! registry ("Register all the formats and protocols").
//!
//! The C file is a pure registry. It declares every demuxer/muxer with
//! `extern const FFInputFormat ff_*_demuxer;` /
//! `extern const FFOutputFormat ff_*_muxer;`, includes the generated
//! `libavformat/demuxer_list.c` / `muxer_list.c` (NULL-terminated
//! arrays in the extern file order) and defines three functions:
//!
//! * [`av_demuxer_iterate`] / [`av_muxer_iterate`] — walk the static
//!   list, then the device list registered by [`avpriv_register_devices`].
//!   The C `void **opaque` iteration state is modelled by
//!   `Option<usize>` (`None` = the C NULL start, `Some(i)` = index `i`).
//! * [`avpriv_register_devices`] — stores the external (libavdevice)
//!   lists. C uses relaxed atomics; the port uses an `RwLock` because
//!   the crate forbids `unsafe` (semantics are identical: the whole
//!   list is replaced, last store wins, `None` unregisters).
//!
//! The lists carry the format *names* — the `AVInputFormat.name` /
//! `AVOutputFormat.name` fields, e.g. `"mov,mp4,m4a,3gp,3g2,mj2"` —
//! not descriptor structs. This crate has no static format descriptors
//! (each demuxer/muxer is an
//! [`InputFormat`](rustmpeg_format_core::context::InputFormat) /
//! [`OutputFormat`](rustmpeg_format_core::context::OutputFormat) trait
//! impl in its own module), and the observable behaviour of
//! allformats.c is exactly the name set and order: what
//! `ffprobe -demuxers` / `-muxers` / `-formats` print.
//!
//! # Symbol → name mapping
//!
//! The generated C lists are ordered by the `ff_*_demuxer` /
//! `ff_*_muxer` *symbol* (the extern file order), which is not the
//! format-name order. Most symbols map verbatim
//! (`ff_rawvideo_demuxer` → `"rawvideo"`); the exceptions, taken from
//! the release/9.1 sources, are:
//!
//! | symbol base | `.name` |
//! |---|---|
//! | `bintext` | `bin` |
//! | `fourxm` | `4xm` |
//! | `image2_alias_pix` / `image2_brender_pix` | `alias_pix` / `brender_pix` |
//! | `matroska` | `matroska,webm` |
//! | `mov` | `mov,mp4,m4a,3gp,3g2,mj2` |
//! | `mpegps` / `mpeg1system` | `mpeg` |
//! | `mpeg1vcd` / `mpeg2dvd` / `mpeg2svcd` / `mpeg2vob` | `vcd` / `dvd` / `svcd` / `vob` |
//! | `msnwc_tcp` | `msnwctcp` |
//! | `pcm_<fmt>` | `<fmt>` (`alaw`, `mulaw`, `vidc`, `f64be`, …) |
//! | `image_<img>_pipe` | `<img>_pipe` (`bmp_pipe`, `png_pipe`, …) |
//! | `segafilm` | `film_cpk` |
//! | `shorten` | `shn` |
//! | `smacker` | `smk` |
//! | `str` | `psxstr` |
//! | `stream_segment` | `stream_segment,ssegment` |
//! | `threedostr` | `3dostr` |
//! | `tg2` / `tgp` | `3g2` / `3gp` |
//! | `vc1t` | `vc1test` |
//! | `wc3` | `wc3movie` |
//!
//! # Device lists
//!
//! `avpriv_register_devices` is called by `avdevice_register_all()`
//! (`libavdevice/alldevices.c`) with the libavdevice indev/outdev
//! lists. The reference oracle build (Gyan 9.1 Windows full build)
//! enables `dshow`, `gdigrab`, `lavfi`, `openal`, `vfwcap`, `libcdio`
//! (demuxers) and `caca` (muxer); those are the compiled-in defaults
//! here. The full declaration set of `allformats.c` is carried,
//! including both `ff_matroska_muxer` and `ff_matroska_audio_muxer`
//! (they share the name `"matroska"`; the reference build enables only
//! the former, so `ffprobe -muxers` prints the name once).
//!
//! # Documented limits
//!
//! * C reads `*opaque` as a `uintptr_t`; a caller passing a non-NULL
//!   garbage pointer is UB upstream. The port returns `None` for
//!   out-of-range indices instead (no UB).
//! * The C registered lists are NULL-terminated arrays of descriptors;
//!   the port stores name slices. Re-registering replaces the whole
//!   list (C semantics).
//! * The device lists are build-dependent; only the reference build's
//!   enabled components are compiled in.
//! * The demuxer/muxer implementations themselves live in the crate's
//!   per-format modules; this file only carries the registry.

use std::sync::RwLock;

/// The generated `libavformat/demuxer_list.c`: the compile-time
/// libavformat demuxer list in extern order (NULL-terminated in C).
static DEMUXER_LIST_BUILTIN: &[&str] = &[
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
    "bin",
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
    "4xm",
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
    "alias_pix",
    "brender_pix",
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
    "matroska,webm",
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
    "mov,mp4,m4a,3gp,3g2,mj2",
    "mp3",
    "mpc",
    "mpc8",
    "mpeg",
    "mpegts",
    "mpegtsraw",
    "mpegvideo",
    "mpjpeg",
    "mpl2",
    "mpsub",
    "msf",
    "msnwctcp",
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
    "alaw",
    "mulaw",
    "vidc",
    "f64be",
    "f64le",
    "f32be",
    "f32le",
    "s32be",
    "s32le",
    "s24be",
    "s24le",
    "s16be",
    "s16le",
    "s8",
    "u32be",
    "u32le",
    "u24be",
    "u24le",
    "u16be",
    "u16le",
    "u8",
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
    "film_cpk",
    "ser",
    "sga",
    "shn",
    "siff",
    "simbiosis_imx",
    "sln",
    "smk",
    "smjpeg",
    "smush",
    "sol",
    "sox",
    "spdif",
    "srt",
    "psxstr",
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
    "3dostr",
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
    "vc1test",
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
    "wc3movie",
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
    "bmp_pipe",
    "cri_pipe",
    "dds_pipe",
    "dpx_pipe",
    "exr_pipe",
    "gem_pipe",
    "gif_pipe",
    "hdr_pipe",
    "j2k_pipe",
    "jpeg_pipe",
    "jpegls_pipe",
    "jpegxl_pipe",
    "jpegxs_pipe",
    "pam_pipe",
    "pbm_pipe",
    "pcx_pipe",
    "pfm_pipe",
    "pgmyuv_pipe",
    "pgm_pipe",
    "pgx_pipe",
    "phm_pipe",
    "photocd_pipe",
    "pictor_pipe",
    "png_pipe",
    "ppm_pipe",
    "psd_pipe",
    "qdraw_pipe",
    "qoi_pipe",
    "rw2_pipe",
    "sgi_pipe",
    "svg_pipe",
    "sunrast_pipe",
    "tiff_pipe",
    "vbn_pipe",
    "webp_pipe",
    "xbm_pipe",
    "xpm_pipe",
    "xwd_pipe",
    "avisynth",
    "dvdvideo",
    "libgme",
    "libmodplug",
    "libopenmpt",
    "vapoursynth",
];

/// The generated `libavformat/muxer_list.c`: the compile-time
/// libavformat muxer list in extern order (NULL-terminated in C).
///
/// Both `ff_matroska_muxer` and `ff_matroska_audio_muxer` are present
/// (they share the name `"matroska"`); the reference build enables
/// only the former.
static MUXER_LIST_BUILTIN: &[&str] = &[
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
    "matroska",
    "microdvd",
    "mjpeg",
    "mlp",
    "mmf",
    "mov",
    "mp2",
    "mp3",
    "mp4",
    "mpeg",
    "vcd",
    "mpeg1video",
    "dvd",
    "svcd",
    "mpeg2video",
    "vob",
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
    "alaw",
    "mulaw",
    "vidc",
    "f64be",
    "f64le",
    "f32be",
    "f32le",
    "s32be",
    "s32le",
    "s24be",
    "s24le",
    "s16be",
    "s16le",
    "s8",
    "u32be",
    "u32le",
    "u24be",
    "u24le",
    "u16be",
    "u16le",
    "u8",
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
    "film_cpk",
    "segment",
    "stream_segment,ssegment",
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
    "3g2",
    "3gp",
    "mkvtimestamp_v2",
    "truehd",
    "tta",
    "ttml",
    "uncodedframecrc",
    "vc1",
    "vc1test",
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

/// The `libavdevice/alldevices.c` indev_list (extern order), filtered to
/// the components enabled in the reference build (Gyan 9.1 Windows full
/// build): dshow, gdigrab, lavfi, openal, vfwcap, libcdio. The
/// Linux/macOS/Android devices (alsa, v4l2, fbdev, avfoundation, ...)
/// are absent.
static DEVICE_DEMUX_LIST: &[&str] = &["dshow", "gdigrab", "lavfi", "openal", "vfwcap", "libcdio"];

/// The `libavdevice/alldevices.c` outdev_list (extern order), filtered to
/// the components enabled in the reference build: caca (libcaca).
static DEVICE_MUX_LIST: &[&str] = &["caca"];

/// The full demuxer registry walked by [`av_demuxer_iterate`]: the
/// generated list followed by the registered device demuxers (C's
/// `demuxer_list` + `indev_list` after `avdevice_register_all()`).
///
/// This is the default post-registration view; re-registering the
/// device lists with [`avpriv_register_devices`] changes what the
/// iterators walk (C semantics) but not this static.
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
    "bin",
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
    "4xm",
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
    "alias_pix",
    "brender_pix",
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
    "matroska,webm",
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
    "mov,mp4,m4a,3gp,3g2,mj2",
    "mp3",
    "mpc",
    "mpc8",
    "mpeg",
    "mpegts",
    "mpegtsraw",
    "mpegvideo",
    "mpjpeg",
    "mpl2",
    "mpsub",
    "msf",
    "msnwctcp",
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
    "alaw",
    "mulaw",
    "vidc",
    "f64be",
    "f64le",
    "f32be",
    "f32le",
    "s32be",
    "s32le",
    "s24be",
    "s24le",
    "s16be",
    "s16le",
    "s8",
    "u32be",
    "u32le",
    "u24be",
    "u24le",
    "u16be",
    "u16le",
    "u8",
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
    "film_cpk",
    "ser",
    "sga",
    "shn",
    "siff",
    "simbiosis_imx",
    "sln",
    "smk",
    "smjpeg",
    "smush",
    "sol",
    "sox",
    "spdif",
    "srt",
    "psxstr",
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
    "3dostr",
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
    "vc1test",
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
    "wc3movie",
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
    "bmp_pipe",
    "cri_pipe",
    "dds_pipe",
    "dpx_pipe",
    "exr_pipe",
    "gem_pipe",
    "gif_pipe",
    "hdr_pipe",
    "j2k_pipe",
    "jpeg_pipe",
    "jpegls_pipe",
    "jpegxl_pipe",
    "jpegxs_pipe",
    "pam_pipe",
    "pbm_pipe",
    "pcx_pipe",
    "pfm_pipe",
    "pgmyuv_pipe",
    "pgm_pipe",
    "pgx_pipe",
    "phm_pipe",
    "photocd_pipe",
    "pictor_pipe",
    "png_pipe",
    "ppm_pipe",
    "psd_pipe",
    "qdraw_pipe",
    "qoi_pipe",
    "rw2_pipe",
    "sgi_pipe",
    "svg_pipe",
    "sunrast_pipe",
    "tiff_pipe",
    "vbn_pipe",
    "webp_pipe",
    "xbm_pipe",
    "xpm_pipe",
    "xwd_pipe",
    "avisynth",
    "dvdvideo",
    "libgme",
    "libmodplug",
    "libopenmpt",
    "vapoursynth",
    "dshow",
    "gdigrab",
    "lavfi",
    "openal",
    "vfwcap",
    "libcdio",
];

/// The full muxer registry walked by [`av_muxer_iterate`]: the
/// generated list followed by the registered device muxers (C's
/// `muxer_list` + `outdev_list` after `avdevice_register_all()`).
///
/// This is the default post-registration view; re-registering the
/// device lists with [`avpriv_register_devices`] changes what the
/// iterators walk (C semantics) but not this static.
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
    "matroska",
    "microdvd",
    "mjpeg",
    "mlp",
    "mmf",
    "mov",
    "mp2",
    "mp3",
    "mp4",
    "mpeg",
    "vcd",
    "mpeg1video",
    "dvd",
    "svcd",
    "mpeg2video",
    "vob",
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
    "alaw",
    "mulaw",
    "vidc",
    "f64be",
    "f64le",
    "f32be",
    "f32le",
    "s32be",
    "s32le",
    "s24be",
    "s24le",
    "s16be",
    "s16le",
    "s8",
    "u32be",
    "u32le",
    "u24be",
    "u24le",
    "u16be",
    "u16le",
    "u8",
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
    "film_cpk",
    "segment",
    "stream_segment,ssegment",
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
    "3g2",
    "3gp",
    "mkvtimestamp_v2",
    "truehd",
    "tta",
    "ttml",
    "uncodedframecrc",
    "vc1",
    "vc1test",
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
    "caca",
];

// ---------------------------------------------------------------------------
// C's `static const FFInputFormat * const *_Atomic indev_list = NULL;` /
// `static const FFOutputFormat * const *_Atomic outdev_list = NULL;` —
// the device lists stored by `avpriv_register_devices()`. The default is
// the compiled-in libavdevice list (the state after
// `avdevice_register_all()`).
// ---------------------------------------------------------------------------

/// C's `_Atomic indev_list`: the registered device demuxer list.
static INDEV_LIST: RwLock<Option<&'static [&'static str]>> = RwLock::new(Some(DEVICE_DEMUX_LIST));

/// C's `_Atomic outdev_list`: the registered device muxer list.
static OUTDEV_LIST: RwLock<Option<&'static [&'static str]>> = RwLock::new(Some(DEVICE_MUX_LIST));

/// C's `static const uintptr_t size = sizeof(demuxer_list)/sizeof(demuxer_list[0]) - 1;`
/// — the number of compile-time libavformat demuxers (the rest of
/// [`DEMUXER_LIST`] are the registered device demuxers).
const DEMUXER_BUILTIN_LEN: usize = DEMUXER_LIST_BUILTIN.len();

/// C's `static const uintptr_t size = sizeof(muxer_list)/sizeof(muxer_list[0]) - 1;`
/// — the number of compile-time libavformat muxers (the rest of
/// [`MUXER_LIST`] are the registered device muxers).
const MUXER_BUILTIN_LEN: usize = MUXER_LIST_BUILTIN.len();

/// `av_demuxer_iterate()` (`allformats.c`).
///
/// Walks the generated demuxer list, then the device demuxers registered
/// by [`avpriv_register_devices`]. `opaque` is the C `void **opaque`
/// iteration state: `None` starts the iteration (C NULL), `Some(i)`
/// resumes at index `i`. Returns `None` at the end (the C NULL return);
/// the state is left untouched on the final `None` (C does not advance
/// `*opaque` when the entry is NULL).
#[must_use]
pub fn av_demuxer_iterate(opaque: &mut Option<usize>) -> Option<&'static str> {
    let i = (*opaque).unwrap_or(0);
    let f = if i < DEMUXER_BUILTIN_LEN {
        DEMUXER_LIST_BUILTIN.get(i).copied()
    } else {
        // C: else if (indevs = atomic_load_explicit(&indev_list, memory_order_relaxed))
        let indevs = INDEV_LIST.read().unwrap_or_else(|e| e.into_inner());
        match *indevs {
            Some(indevs) => indevs.get(i - DEMUXER_BUILTIN_LEN).copied(),
            None => None,
        }
    };
    if f.is_some() {
        *opaque = Some(i + 1);
    }
    f
}

/// `av_muxer_iterate()` (`allformats.c`).
///
/// Walks the generated muxer list, then the device muxers registered by
/// [`avpriv_register_devices`]. See [`av_demuxer_iterate`] for the
/// `opaque` state semantics.
#[must_use]
pub fn av_muxer_iterate(opaque: &mut Option<usize>) -> Option<&'static str> {
    let i = (*opaque).unwrap_or(0);
    let f = if i < MUXER_BUILTIN_LEN {
        MUXER_LIST_BUILTIN.get(i).copied()
    } else {
        // C: else if (outdevs = atomic_load_explicit(&outdev_list, memory_order_relaxed))
        let outdevs = OUTDEV_LIST.read().unwrap_or_else(|e| e.into_inner());
        match *outdevs {
            Some(outdevs) => outdevs.get(i - MUXER_BUILTIN_LEN).copied(),
            None => None,
        }
    };
    if f.is_some() {
        *opaque = Some(i + 1);
    }
    f
}

/// `avpriv_register_devices()` (`allformats.c`).
///
/// Stores the external (device) muxer/demuxer lists that
/// [`av_demuxer_iterate`] / [`av_muxer_iterate`] walk after the static
/// lists. C uses `atomic_store_explicit(..., memory_order_relaxed)`; the
/// port uses an `RwLock` (the crate forbids `unsafe`). Passing `None`
/// unregisters (C NULL store); re-registering replaces the whole list.
///
/// In a full FFmpeg build this is called once by `avdevice_register_all()`
/// (`libavdevice/alldevices.c`) at startup; the compiled-in defaults here
/// are the reference build's enabled device lists.
pub fn avpriv_register_devices(
    out: Option<&'static [&'static str]>,
    inp: Option<&'static [&'static str]>,
) {
    *OUTDEV_LIST.write().unwrap_or_else(|e| e.into_inner()) = out;
    *INDEV_LIST.write().unwrap_or_else(|e| e.into_inner()) = inp;
}

// Compile-time consistency: the public registries are exactly the
// generated lists followed by the compiled-in device lists. (Element-wise
// equality is checked at runtime by the `lists_are_builtin_plus_devices`
// test; `&str` equality is not const-stable.)
const _: () = {
    assert!(DEMUXER_LIST.len() == DEMUXER_LIST_BUILTIN.len() + DEVICE_DEMUX_LIST.len());
    assert!(MUXER_LIST.len() == MUXER_LIST_BUILTIN.len() + DEVICE_MUX_LIST.len());
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes the registry tests: one of them re-registers the device
    /// lists, which the iterators walk read.
    static REGISTRY_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn walk_demuxers() -> Vec<&'static str> {
        let mut opaque = None;
        let mut out = Vec::new();
        while let Some(n) = av_demuxer_iterate(&mut opaque) {
            out.push(n);
        }
        out
    }

    fn walk_muxers() -> Vec<&'static str> {
        let mut opaque = None;
        let mut out = Vec::new();
        while let Some(n) = av_muxer_iterate(&mut opaque) {
            out.push(n);
        }
        out
    }

    #[test]
    fn lists_are_builtin_plus_devices() {
        let _g = lock();
        assert_eq!(
            DEMUXER_LIST.len(),
            DEMUXER_LIST_BUILTIN.len() + DEVICE_DEMUX_LIST.len()
        );
        assert_eq!(
            MUXER_LIST.len(),
            MUXER_LIST_BUILTIN.len() + DEVICE_MUX_LIST.len()
        );
        assert_eq!(
            &DEMUXER_LIST[..DEMUXER_LIST_BUILTIN.len()],
            DEMUXER_LIST_BUILTIN
        );
        assert_eq!(
            &DEMUXER_LIST[DEMUXER_LIST_BUILTIN.len()..],
            DEVICE_DEMUX_LIST
        );
        assert_eq!(&MUXER_LIST[..MUXER_LIST_BUILTIN.len()], MUXER_LIST_BUILTIN);
        assert_eq!(&MUXER_LIST[MUXER_LIST_BUILTIN.len()..], DEVICE_MUX_LIST);
    }

    #[test]
    fn iterators_walk_the_full_lists() {
        let _g = lock();
        assert_eq!(walk_demuxers(), DEMUXER_LIST);
        assert_eq!(walk_muxers(), MUXER_LIST);
    }

    #[test]
    fn iterator_opaque_state_semantics() {
        let _g = lock();
        // C: *opaque = NULL starts at index 0; the state advances only
        // on a non-NULL return; the final NULL leaves it untouched.
        let mut opaque = None;
        assert_eq!(av_demuxer_iterate(&mut opaque), Some("aa"));
        assert_eq!(opaque, Some(1));
        assert_eq!(av_demuxer_iterate(&mut opaque), Some("aac"));
        assert_eq!(opaque, Some(2));
        // Resume from an explicit index (C: *opaque = (void*)i).
        let mut opaque = Some(100);
        assert_eq!(
            av_demuxer_iterate(&mut opaque),
            DEMUXER_LIST.get(100).copied()
        );
        // Walk to the end: the last entry advances, the NULL does not.
        let mut opaque = Some(DEMUXER_LIST.len() - 1);
        assert_eq!(
            av_demuxer_iterate(&mut opaque),
            Some(DEMUXER_LIST[DEMUXER_LIST.len() - 1])
        );
        assert_eq!(opaque, Some(DEMUXER_LIST.len()));
        assert_eq!(av_demuxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(DEMUXER_LIST.len()));
        // Out-of-range index: C would read past the NULL terminator (UB);
        // the port returns None and leaves the state untouched.
        let mut opaque = Some(usize::MAX);
        assert_eq!(av_demuxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(usize::MAX));
        // Muxer side, same semantics.
        let mut opaque = None;
        assert_eq!(av_muxer_iterate(&mut opaque), Some("a64"));
        assert_eq!(opaque, Some(1));
        let mut opaque = Some(MUXER_LIST.len());
        assert_eq!(av_muxer_iterate(&mut opaque), None);
        assert_eq!(opaque, Some(MUXER_LIST.len()));
    }

    #[test]
    fn register_devices_replaces_the_device_lists() {
        let _g = lock();
        // Restore the compiled-in defaults first (idempotent; protects
        // against a previous panic leaving custom lists registered).
        avpriv_register_devices(Some(DEVICE_MUX_LIST), Some(DEVICE_DEMUX_LIST));
        // Default: the compiled-in device lists.
        assert_eq!(walk_demuxers(), DEMUXER_LIST);
        assert_eq!(walk_muxers(), MUXER_LIST);
        // Register custom device lists (C: atomic_store of caller arrays).
        avpriv_register_devices(Some(&["xxmux"]), Some(&["xxdemux", "yydemux"]));
        let demux = walk_demuxers();
        assert_eq!(demux.len(), DEMUXER_LIST_BUILTIN.len() + 2);
        assert_eq!(&demux[..DEMUXER_LIST_BUILTIN.len()], DEMUXER_LIST_BUILTIN);
        assert_eq!(
            &demux[DEMUXER_LIST_BUILTIN.len()..],
            &["xxdemux", "yydemux"]
        );
        let mux = walk_muxers();
        assert_eq!(mux.len(), MUXER_LIST_BUILTIN.len() + 1);
        assert_eq!(&mux[..MUXER_LIST_BUILTIN.len()], MUXER_LIST_BUILTIN);
        assert_eq!(&mux[MUXER_LIST_BUILTIN.len()..], &["xxmux"]);
        // Unregister (C NULL store): only the static lists remain.
        avpriv_register_devices(None, None);
        assert_eq!(walk_demuxers(), DEMUXER_LIST_BUILTIN);
        assert_eq!(walk_muxers(), MUXER_LIST_BUILTIN);
        // Restore the compiled-in defaults.
        avpriv_register_devices(Some(DEVICE_MUX_LIST), Some(DEVICE_DEMUX_LIST));
        assert_eq!(walk_demuxers(), DEMUXER_LIST);
        assert_eq!(walk_muxers(), MUXER_LIST);
    }

    #[test]
    fn muxer_list_has_exactly_one_duplicate() {
        let _g = lock();
        // ff_matroska_muxer and ff_matroska_audio_muxer share "matroska".
        let mut sorted = MUXER_LIST.to_vec();
        sorted.sort_unstable();
        assert_eq!(
            sorted.windows(2).find(|w| w[0] == w[1]).map(|w| w[0]),
            Some("matroska")
        );
        let mut unique = sorted.clone();
        unique.dedup();
        assert_eq!(unique.len(), MUXER_LIST.len() - 1);
        // Demuxer names are all unique.
        let mut sorted = DEMUXER_LIST.to_vec();
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|w| w[0] != w[1]));
        // No empty names anywhere.
        assert!(
            DEMUXER_LIST
                .iter()
                .chain(MUXER_LIST.iter())
                .all(|n| !n.is_empty())
        );
    }

    #[test]
    fn special_symbol_name_mappings() {
        let _g = lock();
        // Demuxer-only special names.
        for n in [
            "bin",
            "4xm",
            "alias_pix",
            "brender_pix",
            "matroska,webm",
            "mov,mp4,m4a,3gp,3g2,mj2",
            "mpeg",
            "msnwctcp",
            "film_cpk",
            "shn",
            "smk",
            "psxstr",
            "3dostr",
            "vc1test",
            "wc3movie",
            "alaw",
            "mulaw",
            "vidc",
            "f64be",
            "f64le",
            "f32be",
            "f32le",
            "s32be",
            "s32le",
            "s24be",
            "s24le",
            "s16be",
            "s16le",
            "s8",
            "u32be",
            "u32le",
            "u24be",
            "u24le",
            "u16be",
            "u16le",
            "u8",
            "bmp_pipe",
            "xwd_pipe",
            "pgmyuv_pipe",
            "jpegxl_pipe",
        ] {
            assert!(DEMUXER_LIST.contains(&n), "demuxer {n}");
        }
        // Muxer-only special names.
        for n in [
            "vcd",
            "dvd",
            "svcd",
            "vob",
            "3g2",
            "3gp",
            "stream_segment,ssegment",
        ] {
            assert!(MUXER_LIST.contains(&n), "muxer {n}");
        }
    }

    #[test]
    fn extern_file_order_spot_checks() {
        let _g = lock();
        // The generated lists follow the allformats.c extern order.
        assert_eq!(
            &DEMUXER_LIST[..8],
            &["aa", "aac", "aax", "ac3", "ac4", "ace", "acm", "act"]
        );
        assert_eq!(
            &MUXER_LIST[..8],
            &["a64", "ac3", "ac4", "adts", "adx", "aea", "aiff", "alp"]
        );
        // fourxm (name "4xm") sits between live_flv and frm in the extern order.
        let i = DEMUXER_LIST.iter().position(|n| *n == "live_flv").unwrap();
        assert_eq!(&DEMUXER_LIST[i..i + 3], &["live_flv", "4xm", "frm"]);
        // Both matroska muxers are adjacent in the extern order.
        let i = MUXER_LIST.iter().position(|n| *n == "matroska").unwrap();
        assert_eq!(&MUXER_LIST[i..i + 2], &["matroska", "matroska"]);
        // The device demuxers follow the alldevices.c extern order.
        assert_eq!(
            &DEMUXER_LIST[DEMUXER_LIST_BUILTIN.len()..],
            &["dshow", "gdigrab", "lavfi", "openal", "vfwcap", "libcdio"]
        );
        // First/last entries.
        assert_eq!(DEMUXER_LIST.first(), Some(&"aa"));
        assert_eq!(DEMUXER_LIST.last(), Some(&"libcdio"));
        assert_eq!(MUXER_LIST.first(), Some(&"a64"));
        assert_eq!(MUXER_LIST.last(), Some(&"caca"));
        assert_eq!(DEMUXER_LIST_BUILTIN.last(), Some(&"vapoursynth"));
        assert_eq!(MUXER_LIST_BUILTIN.last(), Some(&"chromaprint"));
    }
}
