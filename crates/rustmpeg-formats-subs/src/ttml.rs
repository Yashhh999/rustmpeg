//! TTML subtitle muxer - port of `libavformat/ttmlenc.c`.
//!
//! The muxer has two input modes, selected by the presence of the
//! `lavc-ttmlenc` extradata signature on the stream's codec parameters:
//!
//! - *paragraph* (signature present): `write_header` emits the XML header
//!   from [`TTML_DEFAULT_NAMESPACING`] or from the two NUL-terminated strings
//!   stored after the signature (TT element parameters, pre-body elements),
//!   each packet becomes a `<p begin=... end=...>` element and the trailer
//!   closes the document;
//! - *document* (no signature): packets are dumped verbatim; only one
//!   document packet is allowed (XML has a single root tag).
//!
//! Traps carried over from C:
//! - the time writer formats `HH:MM:SS.mmm` with `%02`/`%03` on signed
//!   `int64_t` values (negative timestamps keep the C zero-padding rules);
//! - `pkt->pts + pkt->duration` may overflow: C wraps (UB, wraps in
//!   practice), the port uses `wrapping_add`;
//! - extradata parsing rejects a value that is not NUL-terminated inside
//!   the remaining size (`additional_data_size` is a `size_t` in C, but the
//!   signature check guarantees it is non-negative here);
//! - the `language` metadata lookup is `av_dict_get(..., 0)`, i.e. the first
//!   exact key match, case-insensitively, and its value is a C string.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

use crate::text::set_pts_info;

/// `strnlen`: length of the C string in `s`, at most `max`.
fn av_strnlen(s: &[u8], max: usize) -> usize {
    s.iter()
        .take(max)
        .position(|&b| b == 0)
        .unwrap_or(max.min(s.len()))
}

/// `TTMLENC_EXTRADATA_SIGNATURE` (libavcodec/ttmlenc.h), without the NUL.
pub const TTMLENC_EXTRADATA_SIGNATURE: &[u8] = b"lavc-ttmlenc";

/// `TTMLENC_EXTRADATA_SIGNATURE_SIZE`.
pub const TTMLENC_EXTRADATA_SIGNATURE_SIZE: usize = TTMLENC_EXTRADATA_SIGNATURE.len();

/// `TTML_DEFAULT_NAMESPACING` (libavcodec/ttmlenc.h).
pub const TTML_DEFAULT_NAMESPACING: &str = "  xmlns=\"http://www.w3.org/ns/ttml\"\n  xmlns:ttm=\"http://www.w3.org/ns/ttml#metadata\"\n  xmlns:tts=\"http://www.w3.org/ns/ttml#styling\"\n  xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\"\n";

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `ff_is_ttml_stream_paragraph_based` (libavformat/ttmlenc.h).
#[must_use]
pub fn is_ttml_stream_paragraph_based(par: &AVCodecParameters) -> bool {
    par.extradata.len() >= TTMLENC_EXTRADATA_SIGNATURE_SIZE
        && par.extradata.starts_with(TTMLENC_EXTRADATA_SIGNATURE)
}

/// `av_dict_get(m, key, NULL, 0)`: first exact key match, case-insensitive,
/// in insertion order.
fn dict_get<'a>(metadata: &'a [(String, String)], key: &str) -> Option<&'a str> {
    metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

/// The `tt` element parameters and the elements before `<body>`, as C
/// strings (byte slices up to the NUL).
#[derive(Debug)]
struct HeaderParameters<'a> {
    tt_element_params: &'a [u8],
    pre_body_elements: &'a [u8],
}

/// `ttml_set_header_values_from_extradata`.
fn set_header_values_from_extradata(
    par: &AVCodecParameters,
) -> Result<HeaderParameters<'_>, i32> {
    let extradata = &par.extradata;
    let mut additional_data_size = extradata.len() - TTMLENC_EXTRADATA_SIGNATURE_SIZE;
    let mut value = &extradata[TTMLENC_EXTRADATA_SIGNATURE_SIZE..];

    if additional_data_size == 0 {
        // Old extradata format: default fall-back values.
        return Ok(HeaderParameters {
            tt_element_params: TTML_DEFAULT_NAMESPACING.as_bytes(),
            pre_body_elements: b"",
        });
    }

    let mut value_size = av_strnlen(value, additional_data_size);
    if value_size == additional_data_size || value[value_size] != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let tt_element_params = &value[..value_size];

    additional_data_size -= value_size + 1;
    value = &value[value_size + 1..];
    if additional_data_size == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    value_size = av_strnlen(value, additional_data_size);
    if value_size == additional_data_size || value[value_size] != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let pre_body_elements = &value[..value_size];

    Ok(HeaderParameters {
        tt_element_params,
        pre_body_elements,
    })
}

/// `av_escape(..., AV_ESCAPE_MODE_XML, AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES)`
/// (`av_bprint_escape` XML branch): `&`, `<`, `>` and `"` are escaped,
/// `'` is not (the single-quote flag is clear). Input stops at the first NUL
/// like the C string it came from.
#[must_use]
pub fn xml_escape(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for c in src.chars() {
        if c == '\0' {
            break;
        }
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

/// `ttml_write_time`: `tag="HH:MM:SS.mmm"` with C `%02`/`%03` formatting.
fn write_time(io: &mut dyn AvioWrite, tag: &str, millisec: i64) {
    let mut millisec = millisec;
    let mut sec = millisec / 1000;
    millisec -= 1000 * sec;
    let mut min = sec / 60;
    sec -= 60 * min;
    let hour = min / 60;
    min -= 60 * hour;
    let _ = io.avio_write(
        format!("{tag}=\"{hour:02}:{min:02}:{sec:02}.{millisec:03}\"").as_bytes(),
    );
}

/// `enum TTMLPacketType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum PacketType {
    #[default]
    Paragraph,
    Document,
}

/// `TTMLMuxContext`.
#[derive(Debug, Default)]
pub struct TtmlMuxer {
    input_type: PacketType,
    document_written: bool,
}

impl TtmlMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for TtmlMuxer {
    fn name(&self) -> &'static str {
        "ttml"
    }

    fn long_name(&self) -> &'static str {
        "TTML subtitle"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        let st = &mut ctx.streams[0];
        let language = dict_get(&st.metadata, "language").map(str::to_string);

        self.document_written = false;
        self.input_type = if is_ttml_stream_paragraph_based(&st.codecpar) {
            PacketType::Paragraph
        } else {
            PacketType::Document
        };

        // avpriv_set_pts_info(st, 64, 1, 1000)
        set_pts_info(&mut st.time_base, 1, 1000);

        if self.input_type == PacketType::Paragraph {
            let params = set_header_values_from_extradata(&st.codecpar)?;
            let printed_lang = xml_escape(language.as_deref().unwrap_or(""));

            let mut header: Vec<u8> = Vec::new();
            header.extend_from_slice(b"<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<tt\n");
            header.extend_from_slice(params.tt_element_params);
            header.extend_from_slice(format!("  xml:lang=\"{printed_lang}\">\n").as_bytes());
            header.extend_from_slice(params.pre_body_elements);
            header.extend_from_slice(b"  <body>\n    <div>\n");
            let _ = io.avio_write(&header);
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        match self.input_type {
            PacketType::Paragraph => {
                let _ = io.avio_write(b"      <p\n");
                write_time(io, "        begin", pkt.pts);
                let _ = io.avio_write(b"\n");
                write_time(io, "        end", pkt.pts.wrapping_add(pkt.duration));
                let _ = io.avio_write(b">");
                let _ = io.avio_write(pkt.data());
                let _ = io.avio_write(b"</p>\n");
            }
            PacketType::Document => {
                if self.document_written {
                    return Err(AVERROR_EINVAL);
                }
                let _ = io.avio_write(pkt.data());
                self.document_written = true;
            }
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.input_type == PacketType::Paragraph {
            let _ = io.avio_write(b"    </div>\n  </body>\n</tt>\n");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TTML;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVRational;

    fn par_with(extradata: &[u8]) -> AVCodecParameters {
        let mut par = AVCodecParameters::default();
        par.codec_id = AV_CODEC_ID_TTML;
        par.extradata = extradata.to_vec();
        par
    }

    fn mux(par: AVCodecParameters, lang: Option<&str>, packets: &[AVPacket]) -> Vec<u8> {
        let mut muxer = TtmlMuxer::new();
        let mut ctx = AVFormatContext::new("out.ttml");
        let st = ctx.new_stream();
        st.codecpar = par;
        if let Some(lang) = lang {
            st.metadata.push(("language".to_string(), lang.to_string()));
        }
        let mut io = MemoryIo::new_writable();
        muxer.write_header(&mut ctx, &mut io).unwrap();
        for p in packets {
            muxer.write_packet(&mut ctx, &mut io, p).unwrap();
        }
        muxer.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 1000));
        io.into_bytes()
    }

    fn pkt(pts: i64, duration: i64, data: &[u8]) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.duration = duration;
        p
    }

    #[test]
    fn escape_xml() {
        assert_eq!(xml_escape("a&b<c>d\"e'f"), "a&amp;b&lt;c&gt;d&quot;e'f");
        assert_eq!(xml_escape("plain"), "plain");
        assert_eq!(xml_escape("cut\0tail"), "cut");
        assert_eq!(xml_escape("ü&"), "ü&amp;");
    }

    #[test]
    fn extradata_parsing() {
        // No additional data: default namespacing, empty pre-body.
        let par = par_with(b"lavc-ttmlenc");
        let p = set_header_values_from_extradata(&par).unwrap();
        assert_eq!(p.tt_element_params, TTML_DEFAULT_NAMESPACING.as_bytes());
        assert_eq!(p.pre_body_elements, b"");

        // Two NUL-terminated strings.
        let par = par_with(b"lavc-ttmlencAA\0BB\0");
        let p = set_header_values_from_extradata(&par).unwrap();
        assert_eq!(p.tt_element_params, b"AA");
        assert_eq!(p.pre_body_elements, b"BB");

        // Unterminated first value.
        let par = par_with(b"lavc-ttmlencAA");
        assert_eq!(set_header_values_from_extradata(&par).unwrap_err(), AVERROR_INVALIDDATA);
        // First value terminated, nothing after it.
        let par = par_with(b"lavc-ttmlencAA\0");
        assert_eq!(set_header_values_from_extradata(&par).unwrap_err(), AVERROR_INVALIDDATA);
        // Second value unterminated.
        let par = par_with(b"lavc-ttmlencAA\0BB");
        assert_eq!(set_header_values_from_extradata(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn paragraph_output() {
        let par = par_with(b"lavc-ttmlencP1\0P2\0");
        let out = mux(
            par,
            Some("en\"&"),
            &[pkt(1000, 2000, b"Hello"), pkt(4500, 1750, b"World")],
        );
        let expected = concat!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<tt\n",
            "P1",
            "  xml:lang=\"en&quot;&amp;\">\n",
            "P2",
            "  <body>\n    <div>\n",
            "      <p\n        begin=\"00:00:01.000\"\n        end=\"00:00:03.000\">Hello</p>\n",
            "      <p\n        begin=\"00:00:04.500\"\n        end=\"00:00:06.250\">World</p>\n",
            "    </div>\n  </body>\n</tt>\n",
        );
        assert_eq!(out, expected.as_bytes());
    }

    #[test]
    fn paragraph_default_namespacing_and_negative_time() {
        let par = par_with(b"lavc-ttmlenc");
        let out = mux(par, None, &[pkt(-1500, 500, b"neg")]);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("  xmlns=\"http://www.w3.org/ns/ttml\"\n"));
        assert!(s.contains("  xml:lang=\"\">\n"));
        assert!(s.contains("begin=\"00:00:-1.-500\""), "{s}");
        assert!(s.contains("end=\"00:00:-1.000\""), "{s}");
    }

    #[test]
    fn document_mode_single_packet() {
        let par = par_with(b"");
        let mut muxer = TtmlMuxer::new();
        let mut ctx = AVFormatContext::new("out.ttml");
        ctx.new_stream().codecpar = par;
        let mut io = MemoryIo::new_writable();
        muxer.write_header(&mut ctx, &mut io).unwrap();
        muxer.write_packet(&mut ctx, &mut io, &pkt(0, 0, b"<tt/>")).unwrap();
        assert_eq!(
            muxer
                .write_packet(&mut ctx, &mut io, &pkt(0, 0, b"<tt/>"))
                .unwrap_err(),
            AVERROR_EINVAL
        );
        muxer.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(io.into_bytes(), b"<tt/>");
    }

    #[test]
    fn language_key_is_case_insensitive_and_first_wins() {
        let par = par_with(b"lavc-ttmlenc");
        let mut muxer = TtmlMuxer::new();
        let mut ctx = AVFormatContext::new("out.ttml");
        let st = ctx.new_stream();
        st.codecpar = par;
        st.metadata.push(("Language".to_string(), "de".to_string()));
        st.metadata.push(("language".to_string(), "fr".to_string()));
        let mut io = MemoryIo::new_writable();
        muxer.write_header(&mut ctx, &mut io).unwrap();
        let out = io.into_bytes();
        assert!(String::from_utf8(out).unwrap().contains("xml:lang=\"de\""));
    }
}
