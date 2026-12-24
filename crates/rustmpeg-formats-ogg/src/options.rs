//! Ogg format registration and muxer options (FFmpeg release/9.1).
//!
//! The local `InputFormat`/`OutputFormat` traits only carry a name and a long
//! name, so the fields of the upstream format descriptors and of the muxer
//! option class live here:
//!
//! - [`input_format_desc`]: `ff_ogg_demuxer` (`oggdec.c`): name `"ogg"`,
//!   `.extensions = "ogg"`, `.flags = AVFMT_GENERIC_INDEX | AVFMT_TS_DISCONT |
//!   AVFMT_NOBINSEARCH`, `.read_probe = ogg_probe`.
//!   [`ogg_probe`] is the literal probe: `!memcmp("OggS", p->buf, 5) &&
//!   p->buf[5] <= 0x7` where the C string literal is 5 bytes including its
//!   terminating NUL (byte 4, the version, must be 0) and the probe buffer is
//!   zero-padded past `buf_size` (`AVPROBE_PADDING_SIZE`), so a 4-byte
//!   `"OggS"` (or 5-byte `"OggS\0"`) probes 100.
//! - [`OggMuxerKind`] + [`OggMuxerKind::output_format_desc`]: the five
//!   `FFOutputFormat` entries of `oggenc.c` (`ff_ogg_muxer`, `ff_oga_muxer`,
//!   `ff_ogv_muxer`, `ff_spx_muxer`, `ff_opus_muxer`). They all share the
//!   same init/write_header/write_packet/write_trailer code; only the name,
//!   long name, MIME type, extensions, flags and default codecs differ.
//!   Values are those of the reference FFmpeg 9.1 build (Gyan build with
//!   `CONFIG_LIBVORBIS_ENCODER` and `CONFIG_LIBTHEORA_ENCODER`, so the `ogg`
//!   and `ogv` default audio/video codecs are Vorbis/Theora; and all of
//!   `CONFIG_OGV_MUXER`/`CONFIG_SPX_MUXER`/`CONFIG_OPUS_MUXER` enabled, so
//!   the `ogg` extensions stay `"ogg"`).
//! - [`ogg_muxer_options`] / [`ogg_muxer_class`]: the `options[]` table and
//!   `ogg_muxer_class` of `oggenc.c`:
//!   - `serial_offset`: `AV_OPT_TYPE_INT`, default `-1`, range `-1..INT_MAX`,
//!     flags `AV_OPT_FLAG_ENCODING_PARAM`, help `"serial number offset, -1
//!     to derive it from the stream headers"`;
//!   - `page_duration`: `AV_OPT_TYPE_INT64`, default `1000000`, range
//!     `0..I64_MAX`, flags `AV_OPT_FLAG_ENCODING_PARAM`, help `"preferred
//!     page duration, in microseconds"`.
//!
//!   The class is wired to [`crate::mux::OggMuxer`] through
//!   [`crate::mux::OggMuxer::set_option`] /
//!   [`crate::mux::OggMuxer::get_option`] (`av_opt_set`/`av_opt_get_int`
//!   over an [`OptObject`] holding the two fields), and renders with
//!   `av_opt_show2()` exactly like the `Ogg (audio/video/Speex/Opus) muxer
//!   AVOptions:` block of `ffmpeg -h muxer=ogg`.

use std::sync::Arc;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_FLAC, AV_CODEC_ID_NONE, AV_CODEC_ID_OPUS, AV_CODEC_ID_SPEEX, AV_CODEC_ID_THEORA,
    AV_CODEC_ID_VORBIS,
};
use rustmpeg_format_core::format::{
    AVFMT_GENERIC_INDEX, AVFMT_NOBINSEARCH, AVFMT_TS_DISCONT, AVFMT_TS_NEGATIVE,
    AVFMT_TS_NONSTRICT, OutputFormatDesc, ProbeData, ProbeInputFormat,
};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_ENCODING_PARAM, AVClass, AVOption, OptObject, av_opt_set_defaults,
};

/// `ff_ogg_demuxer.p.extensions`.
pub const OGG_DEMUXER_EXTENSIONS: &str = "ogg";
/// `ff_ogg_demuxer.p.flags`.
pub const OGG_DEMUXER_FLAGS: i32 = AVFMT_GENERIC_INDEX | AVFMT_TS_DISCONT | AVFMT_NOBINSEARCH;

/// `FF_OFMT_FLAG_ALLOW_FLUSH` (`libavformat/mux.h`), set in
/// `.flags_internal` of all five Ogg muxers.
pub const FF_OFMT_FLAG_ALLOW_FLUSH: i32 = 1 << 1;

/// `ogg_muxer_class.class_name`.
pub const OGG_MUXER_CLASS_NAME: &str = "Ogg (audio/video/Speex/Opus) muxer";

/// `OGGContext` fields referenced by `options[]` (layout used by the AVOption
/// offsets).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct OggMuxerOptFields {
    /// `serial_offset` (`AV_OPT_TYPE_INT`).
    pub serial_offset: i32,
    /// `pref_duration` (`AV_OPT_TYPE_INT64`).
    pub pref_duration: i64,
}

/// Default of `serial_offset` (`-1`: derive the serial from the headers).
pub const OGG_SERIAL_OFFSET_DEFAULT: i32 = -1;
/// Minimum of `serial_offset`.
pub const OGG_SERIAL_OFFSET_MIN: i32 = -1;
/// Maximum of `serial_offset`.
pub const OGG_SERIAL_OFFSET_MAX: i32 = i32::MAX;

/// Default of `page_duration` in microseconds (1 second).
pub const OGG_PAGE_DURATION_DEFAULT: i64 = 1_000_000;
/// Minimum of `page_duration` (0 disables duration-based page flushing).
pub const OGG_PAGE_DURATION_MIN: i64 = 0;
/// Maximum of `page_duration`.
pub const OGG_PAGE_DURATION_MAX: i64 = i64::MAX;

/// `ogg_probe` (`oggdec.c`): `!memcmp("OggS", p->buf, 5) && p->buf[5] <= 0x7`.
///
/// `ProbeData.buf` is an exact slice here while C guarantees
/// `AVPROBE_PADDING_SIZE` zero bytes after `buf_size`; out-of-range indices
/// therefore read 0, which is what the padding holds.
#[must_use]
pub fn ogg_probe(pd: &ProbeData<'_>) -> i32 {
    let byte = |i: usize| pd.buf.get(i).copied().unwrap_or(0);
    if byte(0) == b'O'
        && byte(1) == b'g'
        && byte(2) == b'g'
        && byte(3) == b'S'
        && byte(4) == 0
        && byte(5) <= 0x7
    {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// The `AVInputFormat` lookup fields of `ff_ogg_demuxer`.
#[must_use]
pub fn input_format_desc() -> ProbeInputFormat {
    ProbeInputFormat {
        name: "ogg",
        extensions: Some(OGG_DEMUXER_EXTENSIONS),
        mime_type: None,
        flags: OGG_DEMUXER_FLAGS,
        read_probe: Some(ogg_probe),
    }
}

/// Mime type of `ff_ogg_muxer`.
pub const OGG_MUXER_MIME_TYPE: &str = "application/ogg";
/// Mime type of `ff_oga_muxer`, `ff_spx_muxer` and `ff_opus_muxer`.
pub const AUDIO_OGG_MIME_TYPE: &str = "audio/ogg";
/// Mime type of `ff_ogv_muxer`.
pub const OGV_MUXER_MIME_TYPE: &str = "video/ogg";

/// Extensions of `ff_ogg_muxer` in the reference build (all of the
/// `ogv`/`spx`/`opus` muxers are enabled, so no extra extension is appended).
pub const OGG_MUXER_EXTENSIONS: &str = "ogg";
/// Extensions of `ff_oga_muxer`.
pub const OGA_MUXER_EXTENSIONS: &str = "oga";
/// Extensions of `ff_ogv_muxer`.
pub const OGV_MUXER_EXTENSIONS: &str = "ogv";
/// Extensions of `ff_spx_muxer`.
pub const SPX_MUXER_EXTENSIONS: &str = "spx";
/// Extensions of `ff_opus_muxer`.
pub const OPUS_MUXER_EXTENSIONS: &str = "opus";

/// Default audio codec of `ff_ogg_muxer` / `ff_ogv_muxer`
/// (`CONFIG_LIBVORBIS_ENCODER ? AV_CODEC_ID_VORBIS : AV_CODEC_ID_FLAC`).
pub const OGG_MUXER_DEFAULT_AUDIO_CODEC: i32 = AV_CODEC_ID_VORBIS;
/// Default video codec of `ff_ogg_muxer` / `ff_ogv_muxer`
/// (`CONFIG_LIBTHEORA_ENCODER ? AV_CODEC_ID_THEORA : AV_CODEC_ID_VP8`).
pub const OGG_MUXER_DEFAULT_VIDEO_CODEC: i32 = AV_CODEC_ID_THEORA;
/// Default audio codec of `ff_oga_muxer`.
pub const OGA_MUXER_DEFAULT_AUDIO_CODEC: i32 = AV_CODEC_ID_FLAC;
/// Default audio codec of `ff_spx_muxer`.
pub const SPX_MUXER_DEFAULT_AUDIO_CODEC: i32 = AV_CODEC_ID_SPEEX;
/// Default audio codec of `ff_opus_muxer`.
pub const OPUS_MUXER_DEFAULT_AUDIO_CODEC: i32 = AV_CODEC_ID_OPUS;

/// One of the five `FFOutputFormat` entries of `oggenc.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OggMuxerKind {
    /// `ff_ogg_muxer` (`-f ogg`).
    #[default]
    Ogg,
    /// `ff_oga_muxer` (`-f oga`).
    Oga,
    /// `ff_ogv_muxer` (`-f ogv`).
    Ogv,
    /// `ff_spx_muxer` (`-f spx`).
    Spx,
    /// `ff_opus_muxer` (`-f opus`).
    Opus,
}

impl OggMuxerKind {
    /// All five muxers, in the order they appear in `oggenc.c`.
    pub const ALL: [Self; 5] = [Self::Ogg, Self::Oga, Self::Ogv, Self::Spx, Self::Opus];

    /// `AVOutputFormat.name`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ogg => "ogg",
            Self::Oga => "oga",
            Self::Ogv => "ogv",
            Self::Spx => "spx",
            Self::Opus => "opus",
        }
    }

    /// `AVOutputFormat.long_name`.
    #[must_use]
    pub const fn long_name(self) -> &'static str {
        match self {
            Self::Ogg => "Ogg",
            Self::Oga => "Ogg Audio",
            Self::Ogv => "Ogg Video",
            Self::Spx => "Ogg Speex",
            Self::Opus => "Ogg Opus",
        }
    }

    /// `AVOutputFormat.extensions`.
    #[must_use]
    pub const fn extensions(self) -> &'static str {
        match self {
            Self::Ogg => OGG_MUXER_EXTENSIONS,
            Self::Oga => OGA_MUXER_EXTENSIONS,
            Self::Ogv => OGV_MUXER_EXTENSIONS,
            Self::Spx => SPX_MUXER_EXTENSIONS,
            Self::Opus => OPUS_MUXER_EXTENSIONS,
        }
    }

    /// `AVOutputFormat.mime_type`.
    #[must_use]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Ogg => OGG_MUXER_MIME_TYPE,
            Self::Oga | Self::Spx | Self::Opus => AUDIO_OGG_MIME_TYPE,
            Self::Ogv => OGV_MUXER_MIME_TYPE,
        }
    }

    /// `AVOutputFormat.flags`: `AVFMT_TS_NEGATIVE | AVFMT_TS_NONSTRICT` for
    /// `ogg` and `ogv`, `AVFMT_TS_NEGATIVE` for the three audio-only muxers.
    #[must_use]
    pub const fn flags(self) -> i32 {
        match self {
            Self::Ogg | Self::Ogv => AVFMT_TS_NEGATIVE | AVFMT_TS_NONSTRICT,
            Self::Oga | Self::Spx | Self::Opus => AVFMT_TS_NEGATIVE,
        }
    }

    /// `AVOutputFormat.video_codec`.
    #[must_use]
    pub const fn video_codec(self) -> i32 {
        match self {
            Self::Ogg | Self::Ogv => OGG_MUXER_DEFAULT_VIDEO_CODEC,
            Self::Oga | Self::Spx | Self::Opus => AV_CODEC_ID_NONE,
        }
    }

    /// `AVOutputFormat.audio_codec`.
    #[must_use]
    pub const fn audio_codec(self) -> i32 {
        match self {
            Self::Ogg | Self::Ogv => OGG_MUXER_DEFAULT_AUDIO_CODEC,
            Self::Oga => OGA_MUXER_DEFAULT_AUDIO_CODEC,
            Self::Spx => SPX_MUXER_DEFAULT_AUDIO_CODEC,
            Self::Opus => OPUS_MUXER_DEFAULT_AUDIO_CODEC,
        }
    }

    /// `AVOutputFormat.subtitle_codec` (never set by the Ogg muxers).
    #[must_use]
    pub const fn subtitle_codec(self) -> i32 {
        AV_CODEC_ID_NONE
    }

    /// `.flags_internal` (`FF_OFMT_FLAG_ALLOW_FLUSH` on all five).
    #[must_use]
    pub const fn flags_internal(self) -> i32 {
        FF_OFMT_FLAG_ALLOW_FLUSH
    }

    /// The `AVOutputFormat` lookup fields of this muxer.
    #[must_use]
    pub const fn output_format_desc(self) -> OutputFormatDesc {
        OutputFormatDesc {
            name: self.name(),
            extensions: Some(self.extensions()),
            mime_type: Some(self.mime_type()),
            flags: self.flags(),
            video_codec: self.video_codec(),
            audio_codec: self.audio_codec(),
            subtitle_codec: self.subtitle_codec(),
        }
    }
}

/// The five `AVOutputFormat` descriptors, in `oggenc.c` order.
#[must_use]
pub fn output_format_descs() -> [OutputFormatDesc; 5] {
    [
        OggMuxerKind::Ogg.output_format_desc(),
        OggMuxerKind::Oga.output_format_desc(),
        OggMuxerKind::Ogv.output_format_desc(),
        OggMuxerKind::Spx.output_format_desc(),
        OggMuxerKind::Opus.output_format_desc(),
    ]
}

/// `options[]` of `oggenc.c` (`ogg_muxer_class`), in table order.
#[must_use]
pub fn ogg_muxer_options() -> Vec<AVOption> {
    use OggMuxerOptFields as F;
    vec![
        AVOption::int(
            "serial_offset",
            "serial number offset, -1 to derive it from the stream headers",
            std::mem::offset_of!(F, serial_offset),
            i64::from(OGG_SERIAL_OFFSET_DEFAULT),
        )
        .range(
            f64::from(OGG_SERIAL_OFFSET_MIN),
            f64::from(OGG_SERIAL_OFFSET_MAX),
        )
        .flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
        AVOption::int64(
            "page_duration",
            "preferred page duration, in microseconds",
            std::mem::offset_of!(F, pref_duration),
            OGG_PAGE_DURATION_DEFAULT,
        )
        .range(
            OGG_PAGE_DURATION_MIN as f64,
            OGG_PAGE_DURATION_MAX as f64,
        )
        .flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
    ]
}

/// `ogg_muxer_class`.
#[must_use]
pub fn ogg_muxer_class() -> AVClass {
    let mut class = AVClass::with_options(OGG_MUXER_CLASS_NAME, ogg_muxer_options());
    class.version = rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
    class
}

/// An `AVOptions` object with the muxer defaults applied (the
/// `priv_data` of the Ogg muxer).
#[must_use]
pub fn ogg_muxer_option_object() -> OptObject {
    let class = Arc::new(ogg_muxer_class());
    let mut obj = OptObject::with_size(class, std::mem::size_of::<OggMuxerOptFields>());
    av_opt_set_defaults(&mut obj);
    obj
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::format::{av_guess_codec, av_guess_format, media_type};
    use rustmpeg_util::opt::{av_opt_get_int, av_opt_set, av_opt_show2};

    #[test]
    fn demuxer_descriptor_matches_oggdec() {
        let d = input_format_desc();
        assert_eq!(d.name, "ogg");
        assert_eq!(d.extensions, Some("ogg"));
        assert_eq!(d.mime_type, None);
        assert_eq!(
            d.flags,
            AVFMT_GENERIC_INDEX | AVFMT_TS_DISCONT | AVFMT_NOBINSEARCH
        );
        let probe = d.read_probe.expect("read_probe");
        fn pd(buf: &[u8]) -> ProbeData<'_> {
            ProbeData {
                filename: "x.ogg",
                buf,
                mime_type: None,
            }
        }
        assert_eq!(probe(&pd(b"OggS\x00\x02rest")), 100);
        // The 5-byte memcmp includes the NUL terminator of "OggS" and the
        // zero padding covers missing bytes.
        assert_eq!(probe(&pd(b"OggS")), 100);
        assert_eq!(probe(&pd(b"OggS\x00")), 100);
        assert_eq!(probe(&pd(b"OggS\x00\x07")), 100);
        assert_eq!(probe(&pd(b"OggS\x00\x08")), 0);
        assert_eq!(probe(&pd(b"OggS\x01\x02")), 0);
        assert_eq!(probe(&pd(b"Ogg")), 0);
        assert_eq!(probe(&pd(b"RIFF")), 0);
        assert_eq!(probe(&pd(b"")), 0);
    }

    #[test]
    fn muxer_descriptors_match_oggenc() {
        assert_eq!(OggMuxerKind::Ogg.name(), "ogg");
        assert_eq!(OggMuxerKind::Ogg.long_name(), "Ogg");
        assert_eq!(OggMuxerKind::Ogg.mime_type(), "application/ogg");
        assert_eq!(OggMuxerKind::Ogg.extensions(), "ogg");
        assert_eq!(
            OggMuxerKind::Ogg.flags(),
            AVFMT_TS_NEGATIVE | AVFMT_TS_NONSTRICT
        );
        assert_eq!(OggMuxerKind::Ogg.video_codec(), AV_CODEC_ID_THEORA);
        assert_eq!(OggMuxerKind::Ogg.audio_codec(), AV_CODEC_ID_VORBIS);

        assert_eq!(OggMuxerKind::Oga.name(), "oga");
        assert_eq!(OggMuxerKind::Oga.long_name(), "Ogg Audio");
        assert_eq!(OggMuxerKind::Oga.mime_type(), "audio/ogg");
        assert_eq!(OggMuxerKind::Oga.extensions(), "oga");
        assert_eq!(OggMuxerKind::Oga.flags(), AVFMT_TS_NEGATIVE);
        assert_eq!(OggMuxerKind::Oga.video_codec(), AV_CODEC_ID_NONE);
        assert_eq!(OggMuxerKind::Oga.audio_codec(), AV_CODEC_ID_FLAC);

        assert_eq!(OggMuxerKind::Ogv.name(), "ogv");
        assert_eq!(OggMuxerKind::Ogv.long_name(), "Ogg Video");
        assert_eq!(OggMuxerKind::Ogv.mime_type(), "video/ogg");
        assert_eq!(OggMuxerKind::Ogv.extensions(), "ogv");
        assert_eq!(
            OggMuxerKind::Ogv.flags(),
            AVFMT_TS_NEGATIVE | AVFMT_TS_NONSTRICT
        );
        assert_eq!(OggMuxerKind::Ogv.video_codec(), AV_CODEC_ID_THEORA);
        assert_eq!(OggMuxerKind::Ogv.audio_codec(), AV_CODEC_ID_VORBIS);

        assert_eq!(OggMuxerKind::Spx.name(), "spx");
        assert_eq!(OggMuxerKind::Spx.long_name(), "Ogg Speex");
        assert_eq!(OggMuxerKind::Spx.mime_type(), "audio/ogg");
        assert_eq!(OggMuxerKind::Spx.extensions(), "spx");
        assert_eq!(OggMuxerKind::Spx.flags(), AVFMT_TS_NEGATIVE);
        assert_eq!(OggMuxerKind::Spx.video_codec(), AV_CODEC_ID_NONE);
        assert_eq!(OggMuxerKind::Spx.audio_codec(), AV_CODEC_ID_SPEEX);

        assert_eq!(OggMuxerKind::Opus.name(), "opus");
        assert_eq!(OggMuxerKind::Opus.long_name(), "Ogg Opus");
        assert_eq!(OggMuxerKind::Opus.mime_type(), "audio/ogg");
        assert_eq!(OggMuxerKind::Opus.extensions(), "opus");
        assert_eq!(OggMuxerKind::Opus.flags(), AVFMT_TS_NEGATIVE);
        assert_eq!(OggMuxerKind::Opus.video_codec(), AV_CODEC_ID_NONE);
        assert_eq!(OggMuxerKind::Opus.audio_codec(), AV_CODEC_ID_OPUS);

        for k in OggMuxerKind::ALL {
            assert_eq!(k.subtitle_codec(), AV_CODEC_ID_NONE);
            assert_eq!(k.flags_internal(), FF_OFMT_FLAG_ALLOW_FLUSH);
        }

        // The descriptors drive av_guess_format()/av_guess_codec().
        let descs = output_format_descs();
        for (i, k) in OggMuxerKind::ALL.iter().enumerate() {
            assert_eq!(
                av_guess_format(Some(k.name()), None, None, &descs),
                Some(i),
                "{}",
                k.name()
            );
            assert_eq!(
                av_guess_format(None, Some(&format!("x.{}", k.extensions())), None, &descs),
                Some(i),
                "{}",
                k.name()
            );
        }
        assert_eq!(
            av_guess_format(None, Some("x.ogg"), Some("application/ogg"), &descs),
            Some(0)
        );
        assert_eq!(
            av_guess_format(None, Some("x.opus"), Some("audio/ogg"), &descs),
            Some(4)
        );
        assert_eq!(
            av_guess_codec(
                &descs[0],
                Some("ogg"),
                None,
                None,
                media_type::VIDEO,
                &descs
            ),
            AV_CODEC_ID_THEORA
        );
        assert_eq!(
            av_guess_codec(
                &descs[0],
                Some("ogg"),
                None,
                None,
                media_type::AUDIO,
                &descs
            ),
            AV_CODEC_ID_VORBIS
        );
        assert_eq!(
            av_guess_codec(
                &descs[1],
                Some("oga"),
                None,
                None,
                media_type::AUDIO,
                &descs
            ),
            AV_CODEC_ID_FLAC
        );
        assert_eq!(
            av_guess_codec(
                &descs[3],
                Some("spx"),
                None,
                None,
                media_type::AUDIO,
                &descs
            ),
            AV_CODEC_ID_SPEEX
        );
        assert_eq!(
            av_guess_codec(
                &descs[4],
                Some("opus"),
                None,
                None,
                media_type::AUDIO,
                &descs
            ),
            AV_CODEC_ID_OPUS
        );
    }

    #[test]
    fn muxer_option_table_matches_oggenc() {
        let opts = ogg_muxer_options();
        assert_eq!(opts.len(), 2);
        assert_eq!(opts[0].name, "serial_offset");
        assert_eq!(opts[0].type_, rustmpeg_util::opt::AVOptionType::INT);
        assert_eq!(opts[0].min, -1.0);
        assert_eq!(opts[0].max, f64::from(i32::MAX));
        assert_eq!(
            opts[0].default_val.as_i64(),
            i64::from(OGG_SERIAL_OFFSET_DEFAULT)
        );
        assert_eq!(opts[0].flags, AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(
            opts[0].help,
            "serial number offset, -1 to derive it from the stream headers"
        );
        assert_eq!(opts[1].name, "page_duration");
        assert_eq!(opts[1].type_, rustmpeg_util::opt::AVOptionType::INT64);
        assert_eq!(opts[1].min, 0.0);
        assert_eq!(opts[1].max, i64::MAX as f64);
        assert_eq!(opts[1].default_val.as_i64(), 1_000_000);
        assert_eq!(opts[1].flags, AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(
            opts[1].help,
            "preferred page duration, in microseconds"
        );
    }

    #[test]
    fn option_object_defaults_and_av_opt_show2() {
        let mut obj = ogg_muxer_option_object();
        assert_eq!(av_opt_get_int(&obj, "serial_offset", 0).unwrap(), -1);
        assert_eq!(av_opt_get_int(&obj, "page_duration", 0).unwrap(), 1_000_000);

        // av_opt_set() range-checks the options like the C table.
        assert_eq!(av_opt_set(&mut obj, "serial_offset", Some("3"), 0), 0);
        assert_eq!(av_opt_get_int(&obj, "serial_offset", 0).unwrap(), 3);
        // Out of range: AVERROR(ERANGE) = -34, like libavutil/opt.c.
        assert_eq!(av_opt_set(&mut obj, "serial_offset", Some("-2"), 0), -34);
        assert_eq!(av_opt_get_int(&obj, "serial_offset", 0).unwrap(), 3);
        // Not a number: AVERROR(EINVAL) = -22.
        assert_eq!(av_opt_set(&mut obj, "serial_offset", Some("x"), 0), -22);
        assert_eq!(av_opt_get_int(&obj, "serial_offset", 0).unwrap(), 3);
        assert_eq!(av_opt_set(&mut obj, "page_duration", Some("0"), 0), 0);
        assert_eq!(av_opt_get_int(&obj, "page_duration", 0).unwrap(), 0);
        assert_eq!(av_opt_set(&mut obj, "page_duration", Some("-1"), 0), -34);
        assert_eq!(
            av_opt_set(&mut obj, "no_such_option", Some("1"), 0),
            rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND
        );

        let mut text = String::new();
        av_opt_show2(&obj, &mut text, AV_OPT_FLAG_ENCODING_PARAM, 0);
        assert_eq!(
            text,
            "Ogg (audio/video/Speex/Opus) muxer AVOptions:\n\
             \x20 -serial_offset     <int>        E.......... serial number offset, -1 to derive it from the stream headers (from -1 to INT_MAX) (default -1)\n\
             \x20 -page_duration     <int64>      E.......... preferred page duration, in microseconds (from 0 to I64_MAX) (default 1000000)\n"
        );
    }
}
