//! TTML subtitle encoder (`libavcodec/ttmlenc.c`, FFmpeg release/9.1).
//!
//! Literal port of the `ttml` subtitle encoder. The encoder consumes
//! `SUBTITLE_ASS` rects (ASS dialogue lines), walks the ASS override codes and
//! emits the TTML body (`<span region="...">`, escaped text, `<br/>`), and
//! builds the codec `extradata` (TTML namespacing + `<head>`/`<layout>` region
//! table) at init time.
//!
//! The ASS header parser, dialogue splitter and override-code walker are the
//! shared ones from [`crate::subtitle_enc`] (a port of `libavcodec/ass_split.c`);
//! this module only adds the TTML-specific callbacks and the region/extradata
//! writer.
//!
//! # C mapping
//!
//! | C | Rust |
//! | --- | --- |
//! | `ttml_encode_init` | [`TtmlEncoder::new`] |
//! | `ttml_encode_frame` | [`TtmlEncoder::encode`] |
//! | `ttml_encode_close` | `Drop` (frees the ASS split context) |
//! | `avctx->err_recognition` | [`TtmlEncoder::err_recognition`] |
//! | `avctx->extradata` | [`TtmlEncoder::extradata`] |
//! | `avctx->extradata_size` | [`TtmlEncoder::extradata_size`] |
//!
//! # Traps carried over from the C source
//!
//! * `dialog->style` is never `NULL` after a successful `ff_ass_split_dialog`
//!   (the C parser `av_strdup`s every field, even an empty one), so the
//!   `<span region="...">` wrapper is always emitted.
//! * The text callback escapes with `AV_ESCAPE_MODE_XML` and flags `0`
//!   (quotes are *not* escaped); the region/style escapes use
//!   `AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES`.
//! * `ttml_get_origin`/`ttml_get_extent` compute their `int` arguments with
//!   32-bit wrapping arithmetic (`play_res_x - margin_r`) before `av_rescale`
//!   and truncate the `int64_t` result back to `int`.
//! * `ttml_encode_frame` returns the *total* buffer length. A truncated
//!   (too-small) output is `AVERROR_BUFFER_TOO_SMALL`; an empty body is `0`
//!   (not an error).
//! * The extradata allocation is `SIGNATURE + 1 + AV_INPUT_BUFFER_PADDING_SIZE
//!   + buffer.len` bytes, zero-filled; only the first `extradata_size` bytes
//!   are logical.
//!
//! # Porting limits
//!
//! * `av_log` diagnostics are dropped (return codes are preserved).
//! * `AVERROR(ENOMEM)` allocation failures are not representable: Rust's
//!   allocator aborts instead of returning an error.
//! * The ASS parser shared with [`crate::subtitle_enc`] lossy-converts
//!   non-UTF-8 header/dialog bytes; the C code is byte-oriented.
//! * On `AVERROR_BUFFER_TOO_SMALL` the caller's buffer is left untouched
//!   (the C encoder has already written the truncated prefix into it).

use rustmpeg_util::avstring::{
    AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES, AV_ESCAPE_FLAG_XML_SINGLE_QUOTES,
};
use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_UNLIMITED};
use rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL;
use rustmpeg_util::mathematics::av_rescale;
use rustmpeg_util::AVERROR_INVALIDDATA;

use crate::subtitle_enc::{
    AssCodesCallbacks, AssScriptInfo, AssSplitContext, AssStyle, Subtitle, AVERROR_EINVAL,
    AVERROR_ENOMEM, SUBTITLE_ASS, split_override_codes,
};

/// `AV_EF_EXPLODE` (libavcodec/defs.h): abort on minor error detection.
pub const AV_EF_EXPLODE: i32 = 1 << 3;

/// `TTMLENC_EXTRADATA_SIGNATURE` (`"lavc-ttmlenc"`).
pub const TTMLENC_EXTRADATA_SIGNATURE: &[u8] = b"lavc-ttmlenc";
/// `TTMLENC_EXTRADATA_SIGNATURE_SIZE` (`sizeof(TTMLENC_EXTRADATA_SIGNATURE) - 1`).
///
/// `"lavc-ttmlenc"` is 12 bytes (the C macro subtracts the trailing NUL).
pub const TTMLENC_EXTRADATA_SIGNATURE_SIZE: usize = TTMLENC_EXTRADATA_SIGNATURE.len();

/// `TTML_DEFAULT_NAMESPACING` (the root `tt` element attributes).
pub const TTML_DEFAULT_NAMESPACING: &str = concat!(
    "  xmlns=\"http://www.w3.org/ns/ttml\"\n",
    "  xmlns:ttm=\"http://www.w3.org/ns/ttml#metadata\"\n",
    "  xmlns:tts=\"http://www.w3.org/ns/ttml#styling\"\n",
    "  xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\"\n",
);

/// `av_bprint_escape(dst, src, NULL, AV_ESCAPE_MODE_XML, flags)` for raw
/// bytes.
///
/// The C loop is byte-oriented and stops at the first NUL; every other byte
/// is copied verbatim except `&`, `<`, `>` and (optionally) the quotes.
fn bprint_escape_xml(buf: &mut AVBPrint, src: &[u8], flags: i32) {
    for &c in src {
        if c == 0 {
            break;
        }
        match c {
            b'&' => buf.av_bprint_append_data(b"&amp;"),
            b'<' => buf.av_bprint_append_data(b"&lt;"),
            b'>' => buf.av_bprint_append_data(b"&gt;"),
            b'\'' if flags & AV_ESCAPE_FLAG_XML_SINGLE_QUOTES != 0 => {
                buf.av_bprint_append_data(b"&apos;")
            }
            b'"' if flags & AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES != 0 => {
                buf.av_bprint_append_data(b"&quot;")
            }
            _ => buf.av_bprint_chars(c, 1),
        }
    }
}

/// `ttml_get_display_alignment()`.
fn ttml_get_display_alignment(alignment: i32) -> Option<&'static str> {
    match alignment {
        1 | 2 | 3 => Some("after"),
        4 | 5 | 6 => Some("center"),
        7 | 8 | 9 => Some("before"),
        _ => None,
    }
}

/// `ttml_get_text_alignment()`.
fn ttml_get_text_alignment(alignment: i32) -> Option<&'static str> {
    match alignment {
        1 | 4 | 7 => Some("left"),
        2 | 5 | 8 => Some("center"),
        3 | 6 | 9 => Some("right"),
        _ => None,
    }
}

/// `ttml_get_origin()`: returns `(origin_left, origin_top)`.
fn ttml_get_origin(script_info: &AssScriptInfo, style: &AssStyle) -> (i32, i32) {
    let origin_left =
        av_rescale(i64::from(style.margin_l), 100, i64::from(script_info.play_res_x)) as i32;
    let margin_v = if style.alignment >= 7 { style.margin_v } else { 0 };
    let origin_top =
        av_rescale(i64::from(margin_v), 100, i64::from(script_info.play_res_y)) as i32;
    (origin_left, origin_top)
}

/// `ttml_get_extent()`: returns `(width, height)`.
fn ttml_get_extent(script_info: &AssScriptInfo, style: &AssStyle) -> (i32, i32) {
    // The C arguments are `int` expressions: `play_res_x - margin_r` wraps in
    // 32 bits (and is then sign-extended to int64_t for av_rescale).
    let width_arg = script_info.play_res_x.wrapping_sub(style.margin_r);
    let width = av_rescale(i64::from(width_arg), 100, i64::from(script_info.play_res_x)) as i32;
    let height_arg = if style.alignment <= 3 {
        script_info.play_res_y.wrapping_sub(style.margin_v)
    } else {
        script_info.play_res_y
    };
    let height = av_rescale(i64::from(height_arg), 100, i64::from(script_info.play_res_y)) as i32;
    (width, height)
}

/// `ttml_write_region()`.
fn ttml_write_region(
    buf: &mut AVBPrint,
    script_info: &AssScriptInfo,
    style: &AssStyle,
) -> Result<(), i32> {
    let Some(name) = style.name.as_deref() else {
        // av_log(AV_LOG_ERROR, "Subtitle style name not set!\n");
        return Err(AVERROR_INVALIDDATA);
    };

    if style.font_size < 0 {
        // av_log(AV_LOG_ERROR, "Invalid font size for TTML: %d!\n", ...);
        return Err(AVERROR_INVALIDDATA);
    }

    if style.margin_l < 0 || style.margin_r < 0 || style.margin_v < 0 {
        // av_log(AV_LOG_ERROR, "One or more negative margin values ...");
        return Err(AVERROR_INVALIDDATA);
    }

    let Some(display_alignment) = ttml_get_display_alignment(style.alignment) else {
        // av_log(AV_LOG_ERROR, "Failed to convert ASS style alignment ...");
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(text_alignment) = ttml_get_text_alignment(style.alignment) else {
        return Err(AVERROR_INVALIDDATA);
    };

    let (origin_left, origin_top) = ttml_get_origin(script_info, style);
    let (width, height) = ttml_get_extent(script_info, style);

    buf.av_bprintf(format_args!("      <region xml:id=\""));
    bprint_escape_xml(buf, name.as_bytes(), AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES);
    buf.av_bprintf(format_args!("\"\n"));

    buf.av_bprintf(format_args!(
        "        tts:origin=\"{origin_left}% {origin_top}%\"\n"
    ));
    buf.av_bprintf(format_args!("        tts:extent=\"{width}% {height}%\"\n"));

    buf.av_bprintf(format_args!("        tts:displayAlign=\""));
    bprint_escape_xml(
        buf,
        display_alignment.as_bytes(),
        AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES,
    );
    buf.av_bprintf(format_args!("\"\n"));

    buf.av_bprintf(format_args!("        tts:textAlign=\""));
    bprint_escape_xml(
        buf,
        text_alignment.as_bytes(),
        AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES,
    );
    buf.av_bprintf(format_args!("\"\n"));

    // If we set cell resolution to our script reference resolution, then a
    // single line is a single "point" on our canvas. Thus, by setting our
    // font size to font size in cells, we should gain a similar enough scale
    // without resorting to explicit pixel based font sizing, which is
    // frowned upon in the TTML community.
    buf.av_bprintf(format_args!("        tts:fontSize=\"{}c\"\n", style.font_size));

    if let Some(font_name) = style.font_name.as_deref() {
        buf.av_bprintf(format_args!("        tts:fontFamily=\""));
        bprint_escape_xml(buf, font_name.as_bytes(), AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES);
        buf.av_bprintf(format_args!("\"\n"));
    }

    buf.av_bprintf(format_args!("        tts:overflow=\"visible\" />\n"));

    Ok(())
}

/// TTML subtitle encoder (`libavcodec/ttmlenc.c`).
///
/// The C `TTMLContext` holds the ASS split context, the reusable `AVBPrint`
/// and the `AVCodecContext` back-pointer. The Rust port keeps the parsed ASS
/// header, the print buffer, the `err_recognition` knob and the extradata
/// produced by [`TtmlEncoder::new`].
#[derive(Clone, Debug)]
pub struct TtmlEncoder {
    /// `ASSSplitContext *ass_ctx`.
    ass_ctx: AssSplitContext,
    /// `AVBPrint buffer` (reused by init and every frame).
    buffer: AVBPrint,
    /// `avctx->err_recognition` (only `AV_EF_EXPLODE` is consulted).
    pub err_recognition: i32,
    /// `avctx->extradata`: the full zero-padded allocation.
    extradata: Vec<u8>,
    /// `avctx->extradata_size`: the logical (non-padding) size.
    extradata_size: usize,
}

impl TtmlEncoder {
    /// `ttml_encode_init()`: parse the ASS `subtitle_header` and build the
    /// TTML extradata.
    ///
    /// Returns `AVERROR_INVALIDDATA` when the ASS header cannot be parsed or
    /// when the reference resolution / styles are unusable (the C
    /// `ttml_write_header_content()` error paths).
    pub fn new(subtitle_header: &str) -> Result<Self, i32> {
        // ff_ass_split(avctx->subtitle_header); NULL on failure -> EINVAL.
        let ass_ctx = AssSplitContext::new(subtitle_header)?;
        let mut s = Self {
            ass_ctx,
            buffer: AVBPrint::default(),
            err_recognition: 0,
            extradata: Vec::new(),
            extradata_size: 0,
        };
        s.write_header_content()?;
        Ok(s)
    }

    /// `ttml_write_header_content()`: fill `self.extradata`.
    fn write_header_content(&mut self) -> Result<(), i32> {
        let script_info = self.ass_ctx.script_info.clone();
        let base_extradata_size =
            TTMLENC_EXTRADATA_SIGNATURE_SIZE + 1 + rustmpeg_util::AV_INPUT_BUFFER_PADDING_SIZE;

        if script_info.play_res_x <= 0 || script_info.play_res_y <= 0 {
            // av_log(AV_LOG_ERROR, "Invalid subtitle reference resolution %dx%d!\n", ...);
            return Err(AVERROR_INVALIDDATA);
        }

        // av_bprint_init(&s->buffer, 0, INT_MAX - base_extradata_size);
        self.buffer
            .av_bprint_init(0, i32::MAX as u32 - base_extradata_size as u32);

        // Write the first string in extradata, attributes in the base "tt"
        // element.
        self.buffer.av_bprintf(format_args!("{TTML_DEFAULT_NAMESPACING}"));
        // The cell resolution is in character cells, so not exactly 1:1
        // against a pixel based resolution, but as the tts:extent in the root
        // "tt" element is frowned upon (and disallowed in the EBU-TT profile),
        // we mimic the reference resolution by setting it as the cell
        // resolution.
        self.buffer.av_bprintf(format_args!(
            "  ttp:cellResolution=\"{} {}\"\n",
            script_info.play_res_x, script_info.play_res_y
        ));
        self.buffer.av_bprint_chars(0, 1);

        // Write the second string in extradata, head element containing the
        // styles.
        self.buffer.av_bprintf(format_args!("  <head>\n"));
        self.buffer.av_bprintf(format_args!("    <layout>\n"));

        for style in &self.ass_ctx.styles {
            // C: `if (ret < 0) goto fail;` -> av_bprint_finalize(&s->buffer, NULL)
            if let Err(ret) = ttml_write_region(&mut self.buffer, &script_info, style) {
                self.buffer.av_bprint_finalize(None);
                return Err(ret);
            }
        }

        self.buffer.av_bprintf(format_args!("    </layout>\n"));
        self.buffer.av_bprintf(format_args!("  </head>\n"));
        self.buffer.av_bprint_chars(0, 1);

        if !self.buffer.av_bprint_is_complete() {
            // av_bprint_finalize(&s->buffer, NULL);
            self.buffer.av_bprint_finalize(None);
            return Err(AVERROR_ENOMEM);
        }

        let additional_extradata_size = usize::try_from(self.buffer.len()).unwrap();

        // av_mallocz(base_extradata_size + additional_extradata_size)
        let mut extradata = vec![0u8; base_extradata_size + additional_extradata_size];
        extradata[..TTMLENC_EXTRADATA_SIGNATURE_SIZE]
            .copy_from_slice(TTMLENC_EXTRADATA_SIGNATURE);
        extradata[TTMLENC_EXTRADATA_SIGNATURE_SIZE..]
            [..additional_extradata_size]
            .copy_from_slice(self.buffer.as_bytes());

        self.extradata = extradata;
        self.extradata_size = TTMLENC_EXTRADATA_SIGNATURE_SIZE + additional_extradata_size;

        // av_bprint_finalize(&s->buffer, NULL);
        self.buffer.av_bprint_finalize(None);
        Ok(())
    }

    /// `ttml_encode_frame()`: encode one `AVSubtitle` into `buf`.
    ///
    /// On success returns the number of bytes written (the C `buffer.len`);
    /// `0` when the subtitle produced no output. `AVERROR(EINVAL)` for a
    /// non-`SUBTITLE_ASS` rect, `AVERROR_BUFFER_TOO_SMALL` when `buf` is too
    /// small, and the override-walker error when `err_recognition` has
    /// `AV_EF_EXPLODE` set.
    ///
    /// Like the C encoder (which prints straight into `buf`), the byte at
    /// `buf[len]` is NUL-terminated on success and on the zero-length result.
    pub fn encode(&mut self, sub: &Subtitle, buf: &mut [u8]) -> Result<usize, i32> {
        // av_bprint_init_for_buffer(&s->buffer, buf, bufsize);
        self.buffer
            .av_bprint_init_for_buffer(u32::try_from(buf.len()).unwrap_or(u32::MAX));

        for rect in &sub.rects {
            if rect.rect_type != SUBTITLE_ASS {
                // av_log(AV_LOG_ERROR, "Only SUBTITLE_ASS type supported.\n");
                return Err(AVERROR_EINVAL);
            }

            let ass = rect.ass.as_deref().unwrap_or("");
            // ff_ass_split_dialog() only fails on allocation failure, which
            // Rust reports by aborting; the returned dialog is always valid.
            let dialog = self.ass_ctx.split_dialog(ass);

            if let Some(style) = &dialog.style {
                self.buffer.av_bprintf(format_args!("<span region=\""));
                bprint_escape_xml(
                    &mut self.buffer,
                    style.as_bytes(),
                    AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES,
                );
                self.buffer.av_bprintf(format_args!("\">"));
            }

            let text = dialog.text.clone().unwrap_or_default();
            let ret = split_override_codes(self, text.as_bytes());
            if let Err(ret) = ret {
                let log_level_error =
                    ret != AVERROR_INVALIDDATA || self.err_recognition & AV_EF_EXPLODE != 0;
                if log_level_error {
                    return Err(ret);
                }
                // else: AV_LOG_WARNING, keep the partial output.
            }

            if dialog.style.is_some() {
                self.buffer.av_bprintf(format_args!("</span>"));
            }
        }

        if self.buffer.len() == 0 {
            // C's av_bprint_init_for_buffer() zeroed buf[0] up front.
            if let Some(first) = buf.first_mut() {
                *first = 0;
            }
            return Ok(0);
        }
        if !self.buffer.av_bprint_is_complete() {
            // av_log(AV_LOG_ERROR, "Buffer too small for TTML event.\n");
            return Err(AVERROR_BUFFER_TOO_SMALL);
        }

        let len = usize::try_from(self.buffer.len()).unwrap();
        buf[..len].copy_from_slice(self.buffer.as_bytes());
        // C prints straight into the caller's buf and keeps a NUL terminator
        // at buf[len] (av_bprint_grow()); mirror it so the result can be
        // treated as a C string. `len < buf.len()` holds because the buffer
        // is complete.
        buf[len] = 0;
        Ok(len)
    }

    /// `avctx->extradata`: the full zero-padded allocation (logical size plus
    /// `1 + AV_INPUT_BUFFER_PADDING_SIZE`).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    /// `avctx->extradata_size`: the logical extradata size (signature plus the
    /// two NUL-terminated strings).
    #[must_use]
    pub fn extradata_size(&self) -> usize {
        self.extradata_size
    }
}

impl AssCodesCallbacks for TtmlEncoder {
    /// `ttml_text_cb()`: XML-escape one run of dialogue text.
    fn text(&mut self, text: &[u8]) {
        let mut cur_line = AVBPrint::default();
        let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
        cur_line.av_bprint_init(len, AV_BPRINT_SIZE_UNLIMITED);
        cur_line.av_bprint_append_data(text);
        if !cur_line.av_bprint_is_complete() {
            // av_log(AV_LOG_ERROR, "Failed to move the current subtitle dialog to AVBPrint!\n");
            cur_line.av_bprint_finalize(None);
            return;
        }

        bprint_escape_xml(&mut self.buffer, cur_line.as_bytes(), 0);

        cur_line.av_bprint_finalize(None);
    }

    /// `ttml_new_line_cb()`.
    fn new_line(&mut self, _forced: bool) {
        self.buffer.av_bprintf(format_args!("<br/>"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttmlenc_alignment_tables() {
        for a in 1..=9 {
            assert!(ttml_get_display_alignment(a).is_some(), "display {a}");
            assert!(ttml_get_text_alignment(a).is_some(), "text {a}");
        }
        assert_eq!(ttml_get_display_alignment(0), None);
        assert_eq!(ttml_get_display_alignment(10), None);
        assert_eq!(ttml_get_text_alignment(0), None);
        assert_eq!(ttml_get_text_alignment(-1), None);
        assert_eq!(ttml_get_display_alignment(1), Some("after"));
        assert_eq!(ttml_get_display_alignment(5), Some("center"));
        assert_eq!(ttml_get_display_alignment(9), Some("before"));
        assert_eq!(ttml_get_text_alignment(1), Some("left"));
        assert_eq!(ttml_get_text_alignment(5), Some("center"));
        assert_eq!(ttml_get_text_alignment(9), Some("right"));
    }

    #[test]
    fn ttmlenc_origin_extent() {
        let info = AssScriptInfo {
            play_res_x: 200,
            play_res_y: 100,
            ..AssScriptInfo::default()
        };
        let bottom = AssStyle {
            alignment: 2,
            margin_l: 10,
            margin_r: 20,
            margin_v: 30,
            ..AssStyle::default()
        };
        // av_rescale(10, 100, 200) = 5; alignment < 7 -> top = 0.
        assert_eq!(ttml_get_origin(&info, &bottom), (5, 0));
        // width = (200 - 20) * 100 / 200 = 90; alignment <= 3 -> (100 - 30).
        assert_eq!(ttml_get_extent(&info, &bottom), (90, 70));

        let top = AssStyle {
            alignment: 7,
            margin_l: 0,
            margin_r: 0,
            margin_v: 25,
            ..AssStyle::default()
        };
        assert_eq!(ttml_get_origin(&info, &top), (0, 25));
        assert_eq!(ttml_get_extent(&info, &top), (100, 100));
    }

    #[test]
    fn ttmlenc_escape_xml() {
        let mut b = AVBPrint::default();
        b.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        bprint_escape_xml(
            &mut b,
            b"a&b<c>d\"e'f\0tail",
            AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES,
        );
        assert_eq!(b.to_string_lossy(), "a&amp;b&lt;c&gt;d&quot;e'f");
    }

    #[test]
    fn ttmlenc_encode_smoke() {
        let header = "[Script Info]\n\
                      ScriptType: v4.00+\n\
                      PlayResX: 384\n\
                      PlayResY: 288\n\
                      \n\
                      [V4+ Styles]\n\
                      Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
                      Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n\
                      \n\
                      [Events]\n\
                      Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";
        let mut enc = TtmlEncoder::new(header).unwrap();
        assert!(enc.extradata().starts_with(TTMLENC_EXTRADATA_SIGNATURE));
        assert_eq!(
            enc.extradata_size(),
            enc.extradata().len() - rustmpeg_util::AV_INPUT_BUFFER_PADDING_SIZE - 1
        );

        let sub = Subtitle {
            rects: vec![crate::subtitle_enc::SubtitleRect::from_ass(
                "1,0,Default,,0,0,0,,Hi",
            )],
            ..Subtitle::default()
        };
        let mut buf = vec![0u8; 4096];
        let n = enc.encode(&sub, &mut buf).unwrap();
        assert_eq!(
            &buf[..n],
            b"<span region=\"Default\">Hi</span>"
        );
    }
}
