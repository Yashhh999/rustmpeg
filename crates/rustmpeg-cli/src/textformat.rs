//! Literal port of `fftools/textformat/avtextformat.c` and
//! `fftools/textformat/tf_flat.c` from FFmpeg release/9.1.
//!
//! Mapping onto this workspace:
//! * `AVTextFormatContext` + `AVTextFormatter` -> [`TextFormat`] holding a
//!   [`TextFormatContext`] plus a [`Formatter`] enum.  The C code stores a
//!   formatter vtable in the context and calls it through
//!   `tctx->formatter->...`; Rust cannot do that while the vtable method also
//!   needs `&mut tctx`, so the formatter lives beside the context and is
//!   dispatched by the framework (same call order, same data).
//! * `AVTextWriterContext` / `AVIOContext` -> the output [`String`].  The
//!   ffprobe binary decides how the string reaches the user (stdout in text
//!   mode = CRLF on Windows, `-o` files in binary mode = LF), exactly like
//!   `tw_stdout.c` / `tw_avio.c` do upstream.
//! * `AVDictionary` formatter args (the `-of flat=...` tail) -> parsed by
//!   [`FlatContext::from_args`].
//! * `AVOption` tables -> plain struct fields initialised with the upstream
//!   defaults (`sep_char="."`, `hierarchical=1`).
//! * `AVBPrint` -> [`String`].
//! * `get_type` section callback -> the optional `type_str` argument of
//!   [`TextFormat::print_section_header`] (tf_flat.c ignores it anyway).
//! * `is_key_selected` -> [`Options::is_key_selected`] (`fn(&str) -> bool`).
//!   ffprobe's section-aware callback is mapped by the ffprobe model layer,
//!   which pre-filters the fields it feeds here.
//! * `validate_string` uses `rustmpeg_util::av_utf8_decode` (the same
//!   libavutil algorithm) so the invalid-sequence paths are literal even
//!   though Rust `&str` input is always valid UTF-8.
//!
//! The same framework also carries literal ports of `fftools/textformat/
//! tf_json.c` ([`JsonContext`]), `tf_compact.c` ([`CompactContext`], used by
//! both the `compact` and the `csv` formatter exactly like upstream),
//! `tf_ini.c` ([`IniContext`]), `tf_default.c` ([`DefaultContext`]) and
//! `tf_xml.c` ([`XmlContext`]).
//!
//! Not ported (documented limits): AVClass/AVOption logging, the hash
//! context for `-show_data_hash` (avtext_print_data_hash is a no-op without
//! one, as upstream), the mermaid formatters (upstream ffprobe rejects those
//! as diagram formatters before opening the context; the local ffprobe keeps
//! its unknown-format fallback), and the `av_get_token()` quoting of
//! formatter args (a backslash-escaped separator is not honoured; plain
//! `key=value:key=value` is).

use rustmpeg_util::{
    av_base64_encode, av_escape, av_utf8_decode, AVEscapeMode, AVRational,
    AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES, AV_NOPTS_VALUE,
    AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES,
};

pub const SECTION_MAX_NB_LEVELS: usize = 12;
pub const SECTION_MAX_NB_SECTIONS: usize = 100;

// AV_TEXTFORMAT_SECTION_FLAG_*
pub const SECTION_FLAG_IS_WRAPPER: i32 = 1;
pub const SECTION_FLAG_IS_ARRAY: i32 = 2;
pub const SECTION_FLAG_HAS_VARIABLE_FIELDS: i32 = 4;
pub const SECTION_FLAG_HAS_TYPE: i32 = 8;
pub const SECTION_FLAG_NUMBERING_BY_TYPE: i32 = 16;
pub const SECTION_FLAG_IS_SHAPE: i32 = 32;
pub const SECTION_FLAG_HAS_LINKS: i32 = 64;
pub const SECTION_PRINT_TAGS: i32 = 128;
pub const SECTION_FLAG_IS_SUBGRAPH: i32 = 256;

// AV_TEXTFORMAT_FLAG_*
pub const FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS: i32 = 1;
pub const FORMATTER_FLAG_SUPPORTS_MIXED_ARRAY_CONTENT: i32 = 2;
pub const FORMATTER_FLAG_IS_DIAGRAM_FORMATTER: i32 = 4;

// AV_TEXTFORMAT_PRINT_STRING_*
pub const PRINT_STRING_OPTIONAL: i32 = 1;
pub const PRINT_STRING_VALIDATE: i32 = 2;

// SHOW_OPTIONAL_FIELDS_*
pub const SHOW_OPTIONAL_FIELDS_AUTO: i32 = -1;
pub const SHOW_OPTIONAL_FIELDS_NEVER: i32 = 0;
pub const SHOW_OPTIONAL_FIELDS_ALWAYS: i32 = 1;

/// `AVTextFormatDataDump`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataDump {
    Xxd,
    Base64,
}

/// `StringValidation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringValidation {
    Fail,
    Replace,
    Ignore,
}

/// `AVTextFormatValueFormat` (the discriminants are compared with `<`/`>=`
/// against `AV_TEXTFORMAT_VALUE_FMT_DOUBLE` upstream).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ValueFormat {
    Int = 0,
    Byte = 1,
    Double = 0x100,
    Second = 0x101,
    Decibel = 0x102,
}

/// `AVTextFormatSection` for the sections this port can print.  `get_type`
/// is passed per call to [`TextFormat::print_section_header`].
#[derive(Clone, Copy, Debug)]
pub struct Section {
    pub id: i32,
    pub name: &'static str,
    pub flags: i32,
    pub children_ids: &'static [i32],
    pub element_name: Option<&'static str>,
    pub unique_name: Option<&'static str>,
}

impl Section {
    pub const fn new(
        id: i32,
        name: &'static str,
        flags: i32,
        children_ids: &'static [i32],
        element_name: Option<&'static str>,
        unique_name: Option<&'static str>,
    ) -> Self {
        Self { id, name, flags, children_ids, element_name, unique_name }
    }
}

/// `AVTextFormatOptions`.
#[derive(Clone)]
pub struct Options {
    pub show_optional_fields: i32,
    pub show_value_unit: bool,
    pub use_value_prefix: bool,
    pub use_byte_value_binary_prefix: bool,
    pub use_value_sexagesimal_format: bool,
    pub data_dump_format: DataDump,
    pub is_key_selected: Option<fn(&str) -> bool>,
}

impl Default for Options {
    fn default() -> Self {
        // ffprobe.c initialises every value-display flag to 0; `-pretty`
        // turns them on.
        Self {
            show_optional_fields: SHOW_OPTIONAL_FIELDS_AUTO,
            show_value_unit: false,
            use_value_prefix: false,
            use_byte_value_binary_prefix: false,
            use_value_sexagesimal_format: false,
            data_dump_format: DataDump::Xxd,
            is_key_selected: None,
        }
    }
}

/// `AVTextFormatContext` (the shared per-level state).
pub struct TextFormatContext<'a> {
    pub sections: &'a [Section],
    pub level: i32,
    pub nb_item: [u32; SECTION_MAX_NB_LEVELS],
    pub nb_item_type: [[u32; SECTION_MAX_NB_SECTIONS]; SECTION_MAX_NB_LEVELS],
    pub section: [Option<&'a Section>; SECTION_MAX_NB_LEVELS],
    pub section_pbuf: [String; SECTION_MAX_NB_LEVELS],
    pub opts: Options,
    pub output: String,
    pub string_validation: StringValidation,
    pub string_validation_replacement: String,
    pub string_validation_utf8_flags: u32,
}

impl<'a> TextFormatContext<'a> {
    fn new(sections: &'a [Section], opts: Options) -> Self {
        Self {
            sections,
            level: -1,
            nb_item: [0; SECTION_MAX_NB_LEVELS],
            nb_item_type: [[0; SECTION_MAX_NB_SECTIONS]; SECTION_MAX_NB_LEVELS],
            section: [None; SECTION_MAX_NB_LEVELS],
            section_pbuf: std::array::from_fn(|_| String::new()),
            opts,
            output: String::new(),
            // av_opt_set_defaults applies the two aliases in table order:
            // string_validation_replacement="" then svr="\xEF\xBF\xBD",
            // so the replacement character is the effective default.
            string_validation: StringValidation::Replace,
            string_validation_replacement: "\u{FFFD}".to_string(),
            string_validation_utf8_flags: 0,
        }
    }

    /// `tf_get_section()`: bounds-checked section at `level`.
    pub fn section_at(&self, level: i32) -> Option<&'a Section> {
        if level < 0 || level as usize >= SECTION_MAX_NB_LEVELS {
            return None;
        }
        self.section[level as usize]
    }

    /// `tf_get_parent_section()`: NULL at level <= 0.
    pub fn parent_section_at(&self, level: i32) -> Option<&'a Section> {
        if level <= 0 {
            return None;
        }
        self.section_at(level - 1)
    }

}

/// One `si_prefixes[]` row: (binary value, decimal value, binary string,
/// decimal string).
const SI_PREFIXES: [(f64, f64, &str, &str); 6] = [
    (1.0, 1.0, "", ""),
    (1.024e3, 1e3, "Ki", "K"),
    (1.048576e6, 1e6, "Mi", "M"),
    (1.073741824e9, 1e9, "Gi", "G"),
    (1.099511627776e12, 1e12, "Ti", "T"),
    (1.125899906842624e15, 1e15, "Pi", "P"),
];

/// `struct unit_value` (the C union collapses to both fields).
struct UnitValue<'u> {
    d: f64,
    i: i64,
    fmt: ValueFormat,
    unit: Option<&'u str>,
}

/// `FlatContext` from tf_flat.c.
#[derive(Debug, Clone)]
pub struct FlatContext {
    pub sep_str: String,
    pub sep: u8,
    pub hierarchical: bool,
}

impl Default for FlatContext {
    fn default() -> Self {
        Self { sep_str: ".".to_string(), sep: b'.', hierarchical: true }
    }
}

impl FlatContext {
    /// Parse the `-of flat=<args>` tail like `av_dict_parse_string(opts,
    /// args, "=", ":", 0)` followed by `av_opt_set()` per entry.
    pub fn from_args(args: &str) -> Result<Self, String> {
        let mut ctx = Self::default();
        for entry in args.split(':') {
            if entry.is_empty() {
                continue;
            }
            let (key, value) = match entry.split_once('=') {
                Some((k, v)) => (k, v),
                None => (entry, ""),
            };
            match key {
                "sep_char" | "s" => ctx.sep_str = value.to_string(),
                "hierarchical" | "h" => ctx.hierarchical = parse_opt_bool(value)?,
                _ => {
                    return Err(format!(
                        "Failed to set option '{key}' with value '{value}' provided to textformat context"
                    ))
                }
            }
        }
        Ok(ctx)
    }

    /// `flat_init()`.
    pub fn init(&mut self) -> Result<(), String> {
        if self.sep_str.len() != 1 {
            return Err(format!(
                "Item separator '{}' specified, but must contain a single character",
                self.sep_str
            ));
        }
        self.sep = self.sep_str.as_bytes()[0];
        Ok(())
    }

    /// `flat_escape_key_str()`: every non-alphanumeric *byte* becomes `_`
    /// (the C `sep` argument is unused).
    fn escape_key_str(dst: &mut String, src: &str) {
        for b in src.bytes() {
            if b.is_ascii_alphanumeric() {
                dst.push(b as char);
            } else {
                dst.push('_');
            }
        }
    }

    /// `flat_escape_value_str()`: C-style escapes for newline, CR,
    /// backslash, quote, backtick and dollar.
    fn escape_value_str(dst: &mut String, src: &str) {
        for c in src.chars() {
            match c {
                '\n' => dst.push_str("\\n"),
                '\r' => dst.push_str("\\r"),
                '\\' => dst.push_str("\\\\"),
                '"' => dst.push_str("\\\""),
                '`' => dst.push_str("\\`"),
                '$' => dst.push_str("\\$"),
                c => dst.push(c),
            }
        }
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext) {
        let level = ctx.level as usize;
        let Some(sec) = ctx.section[level] else {
            return;
        };
        let (sec_name, sec_flags, sec_id) = (sec.name, sec.flags, sec.id);

        ctx.section_pbuf[level].clear();
        if level == 0 {
            return;
        }
        let parent_flags = match ctx.section[level - 1] {
            Some(p) => p.flags,
            None => return,
        };

        let prev = ctx.section_pbuf[level - 1].clone();
        ctx.section_pbuf[level].push_str(&prev);

        if self.hierarchical
            || (sec_flags & (SECTION_FLAG_IS_ARRAY | SECTION_FLAG_IS_WRAPPER)) == 0
        {
            ctx.section_pbuf[level].push_str(sec_name);
            ctx.section_pbuf[level].push(self.sep as char);

            if parent_flags & SECTION_FLAG_IS_ARRAY != 0 {
                let n = if parent_flags & SECTION_FLAG_NUMBERING_BY_TYPE != 0 {
                    ctx.nb_item_type[level - 1][sec_id as usize]
                } else {
                    ctx.nb_item[level - 1]
                };
                ctx.section_pbuf[level].push_str(&format!("{n}{}", self.sep as char));
            }
        }
    }

    fn print_int(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        let prefix = &ctx.section_pbuf[ctx.level as usize];
        ctx.output.push_str(&format!("{prefix}{key}={value}\n"));
    }

    fn print_str(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        ctx.output.push_str(&ctx.section_pbuf[ctx.level as usize]);
        let mut key_buf = String::new();
        Self::escape_key_str(&mut key_buf, key);
        ctx.output.push_str(&format!("{key_buf}="));
        let mut val_buf = String::new();
        Self::escape_value_str(&mut val_buf, value);
        ctx.output.push_str(&format!("\"{val_buf}\"\n"));
    }
}

fn parse_opt_bool(value: &str) -> Result<bool, String> {
    // av_opt_set() on AV_OPT_TYPE_BOOL: accepts "true"/"false", then falls
    // back to integer parsing.
    match value {
        "true" | "yes" => Ok(true),
        "false" | "no" => Ok(false),
        _ => value
            .parse::<i64>()
            .map(|v| v != 0)
            .map_err(|_| format!("Unable to parse option value \"{value}\" as boolean")),
    }
}

/// `av_dict_parse_string(opts, args, "=", ":", 0)` followed by the
/// `av_dict_set()` calls: split on ':', key/value on the first '=', a bare
/// key removes a previous entry (av_dict_set with a NULL value), and a
/// repeated key keeps the position of its first occurrence.
fn parse_opt_entries(args: &str) -> Vec<(String, String)> {
    let mut entries: Vec<(String, String)> = Vec::new();
    for part in args.split(':') {
        if part.is_empty() {
            continue;
        }
        let (key, val) = match part.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (part, None),
        };
        if let Some(e) = entries.iter_mut().find(|(k, _)| k == key) {
            match val {
                Some(v) => e.1 = v.to_string(),
                None => entries.retain(|(k, _)| k != key),
            }
        } else if let Some(v) = val {
            entries.push((key.to_string(), v.to_string()));
        }
    }
    entries
}

fn opt_set_error(key: &str, value: &str) -> String {
    format!("Failed to set option '{key}' with value '{value}' provided to textformat context")
}

// --------------------------------------------------------------- default

/// `DefaultContext` from tf_default.c.
#[derive(Debug, Clone, Default)]
pub struct DefaultContext {
    pub nokey: bool,
    pub noprint_wrappers: bool,
}

impl DefaultContext {
    /// `default_options[]`: `noprint_wrappers`/`nw`, `nokey`/`nk`.
    pub fn from_args(args: &str) -> Result<Self, String> {
        let mut ctx = Self::default();
        for (key, value) in parse_opt_entries(args) {
            match key.as_str() {
                "noprint_wrappers" | "nw" => {
                    ctx.noprint_wrappers = parse_opt_bool(&value)
                        .map_err(|_| opt_set_error(&key, &value))?
                }
                "nokey" | "nk" => {
                    ctx.nokey = parse_opt_bool(&value).map_err(|_| opt_set_error(&key, &value))?
                }
                _ => return Err(opt_set_error(&key, &value)),
            }
        }
        Ok(ctx)
    }

    /// `upcase_string()`: upper-case the first dst_size-1 bytes.
    fn upcase_string(src: &str) -> String {
        src.bytes()
            .take(31)
            .map(|b| (b as char).to_ascii_uppercase())
            .collect()
    }

    /// `default_is_nested()`: parent is neither wrapper nor array.
    fn is_nested(&self, ctx: &TextFormatContext) -> bool {
        ctx.parent_section_at(ctx.level)
            .is_some_and(|p| p.flags & (SECTION_FLAG_IS_WRAPPER | SECTION_FLAG_IS_ARRAY) == 0)
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext) {
        let level = ctx.level as usize;
        let Some(section) = ctx.section_at(ctx.level) else {
            return;
        };
        let nested = self.is_nested(ctx);

        ctx.section_pbuf[level].clear();
        if nested {
            let parent_buf = ctx.section_pbuf[level - 1].clone();
            let name = section.element_name.unwrap_or(section.name);
            ctx.section_pbuf[level] =
                format!("{parent_buf}{}:", Self::upcase_string(name));
        }

        if self.noprint_wrappers || nested {
            return;
        }
        if section.flags
            & (SECTION_FLAG_IS_WRAPPER | SECTION_FLAG_IS_ARRAY)
            == 0
        {
            ctx.output
                .push_str(&format!("[{}]\n", Self::upcase_string(section.name)));
        }
    }

    fn print_section_footer(&mut self, ctx: &mut TextFormatContext) {
        let Some(section) = ctx.section_at(ctx.level) else {
            return;
        };
        if self.noprint_wrappers || self.is_nested(ctx) {
            return;
        }
        if section.flags
            & (SECTION_FLAG_IS_WRAPPER | SECTION_FLAG_IS_ARRAY)
            == 0
        {
            ctx.output
                .push_str(&format!("[/{}]\n", Self::upcase_string(section.name)));
        }
    }

    fn print_str(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        if !self.nokey {
            ctx.output.push_str(&ctx.section_pbuf[ctx.level as usize]);
            ctx.output.push_str(key);
            ctx.output.push('=');
        }
        ctx.output.push_str(value);
        ctx.output.push('\n');
    }

    fn print_int(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        self.print_str(ctx, key, &value.to_string());
    }
}

// -------------------------------------------------------------------- xml

/// `XMLContext` from tf_xml.c.
#[derive(Debug, Clone, Default)]
pub struct XmlContext {
    pub within_tag: bool,
    pub indent_level: i32,
    pub fully_qualified: bool,
    pub xsd_strict: bool,
}

impl XmlContext {
    /// `xml_options[]`: `fully_qualified`/`q`, `xsd_strict`/`x`.
    pub fn from_args(args: &str) -> Result<Self, String> {
        let mut ctx = Self::default();
        for (key, value) in parse_opt_entries(args) {
            match key.as_str() {
                "fully_qualified" | "q" => {
                    ctx.fully_qualified = parse_opt_bool(&value)
                        .map_err(|_| opt_set_error(&key, &value))?
                }
                "xsd_strict" | "x" => {
                    ctx.xsd_strict = parse_opt_bool(&value)
                        .map_err(|_| opt_set_error(&key, &value))?
                }
                _ => return Err(opt_set_error(&key, &value)),
            }
        }
        Ok(ctx)
    }

    /// `xml_init()`: XSD strict implies fully qualified and refuses the
    /// value-display options that would make the output non-compliant.
    pub fn init(&mut self, opts: &Options) -> Result<(), String> {
        if self.xsd_strict {
            self.fully_qualified = true;
            if opts.show_value_unit {
                return Err(
                    "XSD-compliant output selected but option 'unit' was selected, XML output may be non-compliant.\nYou need to disable such option with '-nounit'"
                        .to_string(),
                );
            }
            if opts.use_value_prefix {
                return Err(
                    "XSD-compliant output selected but option 'prefix' was selected, XML output may be non-compliant.\nYou need to disable such option with '-noprefix'"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    fn indent(&self, out: &mut String) {
        for _ in 0..self.indent_level * 4 {
            out.push(' ');
        }
    }

    fn escape(s: &str) -> String {
        // av_bprint_escape(buf, s, NULL, AV_ESCAPE_MODE_XML,
        //                   AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES)
        av_escape(s, None, AVEscapeMode::Xml, AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES)
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext, type_str: Option<&str>) {
        let Some(section) = ctx.section_at(ctx.level) else {
            return;
        };
        let parent = ctx.parent_section_at(ctx.level);

        if ctx.level == 0 {
            ctx.output
                .push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
            if self.fully_qualified {
                ctx.output.push_str(
                    "<ffprobe:ffprobe xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
                     xmlns:ffprobe=\"http://www.ffmpeg.org/schema/ffprobe\" \
                     xsi:schemaLocation=\"http://www.ffmpeg.org/schema/ffprobe ffprobe.xsd\">\n",
                );
            } else {
                ctx.output.push_str("<ffprobe>\n");
            }
            return;
        }

        if self.within_tag {
            self.within_tag = false;
            ctx.output.push_str(">\n");
        }

        if let Some(p) = parent {
            if p.flags & SECTION_FLAG_IS_WRAPPER != 0 && ctx.nb_item[(ctx.level - 1) as usize] != 0
            {
                ctx.output.push('\n');
            }
        }
        self.indent_level += 1;

        if section.flags & (SECTION_FLAG_IS_ARRAY | SECTION_FLAG_HAS_VARIABLE_FIELDS) != 0 {
            self.indent(&mut ctx.output);
            ctx.output.push_str(&format!("<{}", section.name));
            if section.flags & SECTION_FLAG_HAS_TYPE != 0 {
                let escaped = Self::escape(type_str.unwrap_or(""));
                ctx.output.push_str(&format!(" type=\"{escaped}\""));
            }
            ctx.output.push_str(">\n");
        } else {
            self.indent(&mut ctx.output);
            ctx.output.push_str(&format!("<{} ", section.name));
            self.within_tag = true;
        }
    }

    fn print_section_footer(&mut self, ctx: &mut TextFormatContext) {
        let Some(section) = ctx.section_at(ctx.level) else {
            return;
        };
        if ctx.level == 0 {
            if self.fully_qualified {
                ctx.output.push_str("</ffprobe:ffprobe>\n");
            } else {
                ctx.output.push_str("</ffprobe>\n");
            }
        } else if self.within_tag {
            self.within_tag = false;
            ctx.output.push_str("/>\n");
            self.indent_level -= 1;
        } else {
            self.indent(&mut ctx.output);
            ctx.output.push_str(&format!("</{}>\n", section.name));
            self.indent_level -= 1;
        }
    }

    fn print_value(
        &mut self,
        ctx: &mut TextFormatContext,
        key: &str,
        str_val: Option<&str>,
        num: i64,
        is_int: bool,
    ) {
        let Some(section) = ctx.section_at(ctx.level) else {
            return;
        };

        if section.flags & SECTION_FLAG_HAS_VARIABLE_FIELDS != 0 {
            self.indent_level += 1;
            self.indent(&mut ctx.output);
            let kesc = Self::escape(key);
            let element_name = section.element_name.unwrap_or(section.name);
            ctx.output.push_str(&format!("<{element_name} key=\"{kesc}\""));
            if is_int {
                ctx.output.push_str(&format!(" value=\"{num}\"/>\n"));
            } else {
                let vesc = Self::escape(str_val.unwrap_or(""));
                ctx.output.push_str(&format!(" value=\"{vesc}\"/>\n"));
            }
            self.indent_level -= 1;
        } else {
            if ctx.nb_item[ctx.level as usize] != 0 {
                ctx.output.push(' ');
            }
            if is_int {
                ctx.output.push_str(&format!("{key}=\"{num}\""));
            } else {
                let vesc = Self::escape(str_val.unwrap_or(""));
                ctx.output.push_str(&format!("{key}=\"{vesc}\""));
            }
        }
    }

    fn print_str(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        self.print_value(ctx, key, Some(value), 0, false);
    }

    fn print_int(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        self.print_value(ctx, key, None, value, true);
    }
}

// ------------------------------------------------------------------ json

/// `JSONContext` from tf_json.c.
#[derive(Debug, Clone)]
pub struct JsonContext {
    pub indent_level: i32,
    pub compact: bool,
    pub item_sep: &'static str,
    pub item_start_end: &'static str,
}

impl Default for JsonContext {
    fn default() -> Self {
        // av_opt_set_defaults: compact = 0; item_sep/item_start_end are set
        // by json_init().
        Self { indent_level: 0, compact: false, item_sep: ",\n", item_start_end: "\n" }
    }
}

impl JsonContext {
    pub fn from_args(args: &str) -> Result<Self, String> {
        let mut ctx = Self::default();
        for (key, value) in parse_opt_entries(args) {
            match key.as_str() {
                "compact" | "c" => ctx.compact = parse_opt_bool(&value)?,
                _ => return Err(opt_set_error(&key, &value)),
            }
        }
        Ok(ctx)
    }

    /// `json_init()`.
    pub fn init(&mut self) {
        self.item_sep = if self.compact { ", " } else { ",\n" };
        self.item_start_end = if self.compact { " " } else { "\n" };
    }

    /// `JSON_INDENT()`: `%*c` with width indent_level*4.
    fn indent(&self, out: &mut String) {
        for _ in 0..self.indent_level * 4 {
            out.push(' ');
        }
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext) {
        let level = ctx.level;
        let Some(section) = ctx.section_at(level) else {
            return;
        };
        let parent = ctx.parent_section_at(level);
        if level != 0 && ctx.nb_item[(level - 1) as usize] != 0 {
            ctx.output.push_str(",\n");
        }
        if section.flags & SECTION_FLAG_IS_WRAPPER != 0 {
            ctx.output.push_str("{\n");
            self.indent_level += 1;
        } else {
            let name = json_escape_str(section.name);
            self.indent(&mut ctx.output);
            self.indent_level += 1;
            if section.flags & SECTION_FLAG_IS_ARRAY != 0 {
                ctx.output.push_str(&format!("\"{name}\": [\n"));
            } else if parent.is_some_and(|p| p.flags & SECTION_FLAG_IS_ARRAY == 0) {
                ctx.output.push_str(&format!("\"{name}\": {{{}", self.item_start_end));
            } else {
                ctx.output.push('{');
                ctx.output.push_str(self.item_start_end);
                // required so the parser can distinguish packets and frames
                if parent.is_some_and(|p| p.flags & SECTION_FLAG_NUMBERING_BY_TYPE != 0) {
                    if !self.compact {
                        self.indent(&mut ctx.output);
                    }
                    ctx.output.push_str(&format!("\"type\": \"{name}\""));
                    ctx.nb_item[level as usize] += 1;
                }
            }
        }
    }

    fn print_section_footer(&mut self, ctx: &mut TextFormatContext) {
        let level = ctx.level;
        let Some(section) = ctx.section_at(level) else {
            return;
        };
        if level == 0 {
            self.indent_level -= 1;
            ctx.output.push_str("\n}\n");
        } else if section.flags & SECTION_FLAG_IS_ARRAY != 0 {
            ctx.output.push('\n');
            self.indent_level -= 1;
            self.indent(&mut ctx.output);
            ctx.output.push(']');
        } else {
            ctx.output.push_str(self.item_start_end);
            self.indent_level -= 1;
            if !self.compact {
                self.indent(&mut ctx.output);
            }
            ctx.output.push('}');
        }
    }

    /// `json_print_item_str()`.
    fn print_item_str(&self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        ctx.output.push_str(&format!("\"{}\":", json_escape_str(key)));
        ctx.output.push_str(&format!(" \"{}\"", json_escape_str(value)));
    }

    fn print_str(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        let level = ctx.level;
        if ctx.section_at(level).is_none() {
            return;
        }
        let parent = ctx.parent_section_at(level);
        if ctx.nb_item[level as usize] != 0
            || parent.is_some_and(|p| p.flags & SECTION_FLAG_NUMBERING_BY_TYPE != 0)
        {
            ctx.output.push_str(self.item_sep);
        }
        if !self.compact {
            self.indent(&mut ctx.output);
        }
        self.print_item_str(ctx, key, value);
    }

    fn print_int(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        let level = ctx.level;
        if ctx.section_at(level).is_none() {
            return;
        }
        let parent = ctx.parent_section_at(level);
        if ctx.nb_item[level as usize] != 0
            || parent.is_some_and(|p| p.flags & SECTION_FLAG_NUMBERING_BY_TYPE != 0)
        {
            ctx.output.push_str(self.item_sep);
        }
        if !self.compact {
            self.indent(&mut ctx.output);
        }
        ctx.output.push_str(&format!("\"{}\": {value}", json_escape_str(key)));
    }
}

/// `json_escape_str()`: only quote, backslash, the C escapes and other
/// control characters below 32 are escaped (`\u00xx`, lower-case hex);
/// everything else passes through byte for byte.
pub fn json_escape_str(src: &str) -> String {
    let mut dst = String::new();
    for c in src.chars().take_while(|&c| c != '\0') {
        match c {
            '"' => dst.push_str("\\\""),
            '\\' => dst.push_str("\\\\"),
            '\u{08}' => dst.push_str("\\b"),
            '\u{0c}' => dst.push_str("\\f"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            '\t' => dst.push_str("\\t"),
            c if (c as u32) < 32 => dst.push_str(&format!("\\u00{:02x}", c as u32)),
            c => dst.push(c),
        }
    }
    dst
}

// --------------------------------------------------------------- compact

/// The escape mode selected by tf_compact.c's `escape` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeMode {
    None,
    C,
    Csv,
}

/// `CompactContext` from tf_compact.c (shared by the `compact` and `csv`
/// formatters; only the AVOption defaults differ).
#[derive(Debug, Clone)]
pub struct CompactContext {
    pub item_sep_str: String,
    pub item_sep: char,
    pub nokey: bool,
    pub print_section: bool,
    pub escape_mode_str: String,
    pub escape: EscapeMode,
    /// level of the row whose line the fields at this level belong to, -1 for none
    pub row_level: [i32; SECTION_MAX_NB_LEVELS],
    /// number of fields written to the row at this level
    pub nb_fields: [i32; SECTION_MAX_NB_LEVELS],
    /// the line of the row at this level
    pub line: [String; SECTION_MAX_NB_LEVELS],
    /// the lines of the rows nested in the row at this level
    pub rows: [String; SECTION_MAX_NB_LEVELS],
}

impl CompactContext {
    fn base() -> Self {
        // av_mallocz: row_level/nb_fields zeroed (each section header
        // assigns row_level before any field is printed), bprints empty.
        Self {
            item_sep_str: String::new(),
            item_sep: '\0',
            nokey: false,
            print_section: true,
            escape_mode_str: String::new(),
            escape: EscapeMode::C,
            row_level: [0; SECTION_MAX_NB_LEVELS],
            nb_fields: [0; SECTION_MAX_NB_LEVELS],
            line: std::array::from_fn(|_| String::new()),
            rows: std::array::from_fn(|_| String::new()),
        }
    }

    /// compact_options[] defaults: sep "|", key printed, escape "c".
    pub fn compact_default() -> Self {
        Self { item_sep_str: "|".to_string(), escape_mode_str: "c".to_string(), ..Self::base() }
    }

    /// csv_options[] defaults: sep ",", no key, escape "csv".
    pub fn csv_default() -> Self {
        Self {
            item_sep_str: ",".to_string(),
            nokey: true,
            escape_mode_str: "csv".to_string(),
            escape: EscapeMode::Csv,
            ..Self::base()
        }
    }

    fn from_args_with(mut self, args: &str) -> Result<Self, String> {
        for (key, value) in parse_opt_entries(args) {
            match key.as_str() {
                "item_sep" | "s" => self.item_sep_str = value,
                "nokey" | "nk" => self.nokey = parse_opt_bool(&value)?,
                "escape" | "e" => self.escape_mode_str = value,
                "print_section" | "p" => self.print_section = parse_opt_bool(&value)?,
                _ => return Err(opt_set_error(&key, &value)),
            }
        }
        Ok(self)
    }

    pub fn compact_from_args(args: &str) -> Result<Self, String> {
        Self::compact_default().from_args_with(args)
    }

    pub fn csv_from_args(args: &str) -> Result<Self, String> {
        Self::csv_default().from_args_with(args)
    }

    /// `compact_init()`.
    pub fn init(&mut self) -> Result<(), String> {
        if self.item_sep_str.len() != 1 {
            return Err(format!(
                "Item separator '{}' specified, but must contain a single character",
                self.item_sep_str
            ));
        }
        self.item_sep = self.item_sep_str.chars().next().unwrap_or('\0');
        self.escape = match self.escape_mode_str.as_str() {
            "none" => EscapeMode::None,
            "c" => EscapeMode::C,
            "csv" => EscapeMode::Csv,
            other => return Err(format!("Unknown escape mode '{other}'")),
        };
        Ok(())
    }

    fn escape_str(&self, src: &str) -> String {
        match self.escape {
            EscapeMode::None => none_escape_str(src),
            EscapeMode::C => c_escape_str(src, self.item_sep),
            EscapeMode::Csv => csv_escape_str(src, self.item_sep),
        }
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext, type_str: Option<&str>) {
        let level = ctx.level;
        let Some(section) = ctx.section_at(level) else {
            return;
        };
        let parent = ctx.parent_section_at(level);
        ctx.section_pbuf[level as usize].clear();
        self.row_level[level as usize] =
            if level != 0 { self.row_level[(level - 1) as usize] } else { -1 };

        if let Some(parent) = parent {
            if section.flags & SECTION_FLAG_HAS_TYPE != 0
                || (section.flags & SECTION_FLAG_IS_ARRAY == 0
                    && parent.flags & (SECTION_FLAG_IS_WRAPPER | SECTION_FLAG_IS_ARRAY) == 0)
            {
                // define a prefix for elements not contained in an array or
                // in a wrapper, or for array elements with a type, their
                // fields continue the line of the enclosing row
                let element_name = section.element_name.unwrap_or(section.name);
                let mut pbuf = ctx.section_pbuf[(level - 1) as usize].clone();
                pbuf.push_str(element_name);
                if section.flags & SECTION_FLAG_HAS_TYPE != 0 {
                    // add /TYPE to prefix, normalize: non-alnum -> '_', lowercase
                    pbuf.push('/');
                    for b in type_str.unwrap_or("").bytes() {
                        let c = if b.is_ascii_alphanumeric() {
                            (b as char).to_ascii_lowercase()
                        } else {
                            '_'
                        };
                        pbuf.push(c);
                    }
                }
                pbuf.push(':');
                ctx.section_pbuf[level as usize] = pbuf;
                return;
            }
        }

        if section.flags & (SECTION_FLAG_IS_WRAPPER | SECTION_FLAG_IS_ARRAY) != 0 {
            return;
        }

        // a row, printed as one line once the section ends
        self.row_level[level as usize] = level;
        self.nb_fields[level as usize] = 0;
        self.line[level as usize].clear();
        self.rows[level as usize].clear();
        if self.print_section {
            self.line[level as usize].push_str(section.name);
        }
    }

    fn print_section_footer(&mut self, ctx: &mut TextFormatContext) {
        let level = ctx.level;
        if ctx.section_at(level).is_none() || self.row_level[level as usize] != level {
            return;
        }
        // the row's line, followed by the lines of the rows nested in it
        self.line[level as usize].push('\n');
        let rows = self.rows[level as usize].clone();
        self.line[level as usize].push_str(&rows);

        let parent_row = if level != 0 { self.row_level[(level - 1) as usize] } else { -1 };
        if parent_row >= 0 {
            let line = self.line[level as usize].clone();
            self.rows[parent_row as usize].push_str(&line);
        } else {
            let line = self.line[level as usize].clone();
            ctx.output.push_str(&line);
        }
    }

    fn print_field(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        let level = ctx.level as usize;
        let row = self.row_level[level];
        if row >= 0 {
            let row = row as usize;
            let n = self.nb_fields[row];
            self.nb_fields[row] = n + 1;
            if n != 0 || self.print_section {
                self.line[row].push(self.item_sep);
            }
            if !self.nokey {
                self.line[row].push_str(&ctx.section_pbuf[level]);
                self.line[row].push_str(key);
                self.line[row].push('=');
            }
            self.line[row].push_str(value);
        } else {
            // a field outside of any row
            let mut tmp = String::new();
            if !self.nokey {
                tmp.push_str(&ctx.section_pbuf[level]);
                tmp.push_str(key);
                tmp.push('=');
            }
            tmp.push_str(value);
            ctx.output.push_str(&tmp);
        }
    }

    fn print_str(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        let escaped = self.escape_str(value);
        self.print_field(ctx, key, &escaped);
    }

    fn print_int(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        self.print_field(ctx, key, &value.to_string());
    }
}

/// `c_escape_str()`: C-style escapes, and the separator is backslash-escaped.
fn c_escape_str(src: &str, sep: char) -> String {
    let mut dst = String::new();
    for c in src.chars().take_while(|&c| c != '\0') {
        match c {
            '\u{08}' => dst.push_str("\\b"),
            '\u{0c}' => dst.push_str("\\f"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            '\\' => dst.push_str("\\\\"),
            c => {
                if c == sep {
                    dst.push('\\');
                }
                dst.push(c);
            }
        }
    }
    dst
}

/// `csv_escape_str()`: RFC4180 quoting when the value contains the separator,
/// a double quote, CR or LF (embedded quotes are doubled).
fn csv_escape_str(src: &str, sep: char) -> String {
    let needs_quoting = src.chars().any(|c| c == sep || c == '"' || c == '\n' || c == '\r');
    let mut dst = String::new();
    if needs_quoting {
        dst.push('"');
    }
    for c in src.chars().take_while(|&c| c != '\0') {
        if c == '"' {
            dst.push('"');
        }
        dst.push(c);
    }
    if needs_quoting {
        dst.push('"');
    }
    dst
}

fn none_escape_str(src: &str) -> String {
    src.to_string()
}

// -------------------------------------------------------------------- ini

/// `INIContext` from tf_ini.c.
#[derive(Debug, Clone)]
pub struct IniContext {
    pub hierarchical: bool,
}

impl Default for IniContext {
    fn default() -> Self {
        Self { hierarchical: true }
    }
}

impl IniContext {
    pub fn from_args(args: &str) -> Result<Self, String> {
        let mut ctx = Self::default();
        for (key, value) in parse_opt_entries(args) {
            match key.as_str() {
                "hierarchical" | "h" => ctx.hierarchical = parse_opt_bool(&value)?,
                _ => return Err(opt_set_error(&key, &value)),
            }
        }
        Ok(ctx)
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext) {
        let level = ctx.level;
        let Some(section) = ctx.section_at(level) else {
            return;
        };
        let parent = ctx.parent_section_at(level);
        ctx.section_pbuf[level as usize].clear();
        let Some(parent) = parent else {
            ctx.output.push_str("# ffprobe output\n\n");
            return;
        };

        if ctx.nb_item[(level - 1) as usize] != 0 {
            ctx.output.push('\n');
        }

        let mut buf = ctx.section_pbuf[(level - 1) as usize].clone();
        if self.hierarchical
            || section.flags & (SECTION_FLAG_IS_ARRAY | SECTION_FLAG_IS_WRAPPER) == 0
        {
            if !buf.is_empty() {
                buf.push('.');
            }
            buf.push_str(section.name);
            if parent.flags & SECTION_FLAG_IS_ARRAY != 0 {
                let n = if parent.flags & SECTION_FLAG_NUMBERING_BY_TYPE != 0 {
                    ctx.nb_item_type[(level - 1) as usize][section.id as usize]
                } else {
                    ctx.nb_item[(level - 1) as usize]
                };
                buf.push_str(&format!(".{n}"));
            }
        }
        ctx.section_pbuf[level as usize] = buf.clone();

        if section.flags & (SECTION_FLAG_IS_ARRAY | SECTION_FLAG_IS_WRAPPER) == 0 {
            ctx.output.push_str(&format!("[{buf}]\n"));
        }
    }

    fn print_str(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        ctx.output.push_str(&format!("{}={}\n", ini_escape_str(key), ini_escape_str(value)));
    }

    fn print_int(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        ctx.output.push_str(&format!("{key}={value}\n"));
    }
}

/// `ini_escape_str()`: C escapes plus `\\`, `#`, `=` and `:` backslash-escaped;
/// other control characters become `\x00xx`.
pub fn ini_escape_str(src: &str) -> String {
    let mut dst = String::new();
    for c in src.chars().take_while(|&c| c != '\0') {
        match c {
            '\u{08}' => dst.push_str("\\b"),
            '\u{0c}' => dst.push_str("\\f"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            '\t' => dst.push_str("\\t"),
            '\\' | '#' | '=' | ':' => {
                dst.push('\\');
                dst.push(c);
            }
            c if (c as u32) < 32 => dst.push_str(&format!("\\x00{:02x}", c as u32)),
            c => dst.push(c),
        }
    }
    dst
}

/// The formatters registered in this port (`registered_formatters[]` subset).
#[derive(Debug, Clone)]
pub enum Formatter {
    Default(DefaultContext),
    Flat(FlatContext),
    Json(JsonContext),
    Compact(CompactContext),
    Csv(CompactContext),
    Ini(IniContext),
    Xml(XmlContext),
}

impl Formatter {
    pub fn flags(&self) -> i32 {
        match self {
            // tf_default.c: SUPPORTS_OPTIONAL_FIELDS
            Self::Default(_) => FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS,
            // tf_flat.c: SUPPORTS_OPTIONAL_FIELDS | SUPPORTS_MIXED_ARRAY_CONTENT
            Self::Flat(_) => {
                FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS | FORMATTER_FLAG_SUPPORTS_MIXED_ARRAY_CONTENT
            }
            // tf_json.c: SUPPORTS_MIXED_ARRAY_CONTENT
            Self::Json(_) => FORMATTER_FLAG_SUPPORTS_MIXED_ARRAY_CONTENT,
            // tf_compact.c: SUPPORTS_OPTIONAL_FIELDS (compact and csv)
            Self::Compact(_) | Self::Csv(_) => FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS,
            // tf_ini.c: SUPPORTS_OPTIONAL_FIELDS | SUPPORTS_MIXED_ARRAY_CONTENT
            Self::Ini(_) => {
                FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS | FORMATTER_FLAG_SUPPORTS_MIXED_ARRAY_CONTENT
            }
            // tf_xml.c: SUPPORTS_MIXED_ARRAY_CONTENT
            Self::Xml(_) => FORMATTER_FLAG_SUPPORTS_MIXED_ARRAY_CONTENT,
        }
    }

    /// `avtext_context_open()`: parse the `name[=args]` spec, apply the
    /// formatter's AVOption defaults and the args dictionary, then run
    /// its init().
    pub fn from_spec(spec: &str, opts: &Options) -> Result<Self, String> {
        let (name, args) = match spec.split_once('=') {
            Some((n, a)) => (n, a),
            None => (spec, ""),
        };
        match name {
            "default" => Ok(Self::Default(DefaultContext::from_args(args)?)),
            "flat" => {
                let mut c = FlatContext::from_args(args)?;
                c.init()?;
                Ok(Self::Flat(c))
            }
            "json" => {
                let mut c = JsonContext::from_args(args)?;
                c.init();
                Ok(Self::Json(c))
            }
            "compact" => {
                let mut c = CompactContext::compact_from_args(args)?;
                c.init()?;
                Ok(Self::Compact(c))
            }
            "csv" => {
                let mut c = CompactContext::csv_from_args(args)?;
                c.init()?;
                Ok(Self::Csv(c))
            }
            "ini" => Ok(Self::Ini(IniContext::from_args(args)?)),
            "xml" => {
                let mut c = XmlContext::from_args(args)?;
                c.init(opts)?;
                Ok(Self::Xml(c))
            }
            _ => Err(format!("Unknown output format with name '{name}'")),
        }
    }

    fn print_section_header(&mut self, ctx: &mut TextFormatContext, type_str: Option<&str>) {
        match self {
            Self::Default(d) => d.print_section_header(ctx),
            Self::Flat(f) => f.print_section_header(ctx),
            Self::Json(j) => j.print_section_header(ctx),
            Self::Compact(c) | Self::Csv(c) => c.print_section_header(ctx, type_str),
            Self::Ini(i) => i.print_section_header(ctx),
            Self::Xml(x) => x.print_section_header(ctx, type_str),
        }
    }

    /// avtext_print_section_footer() dispatches through the vtable; the flat
    /// and ini formatters define no footer.
    fn print_section_footer(&mut self, ctx: &mut TextFormatContext) {
        match self {
            Self::Default(d) => d.print_section_footer(ctx),
            Self::Flat(_) | Self::Ini(_) => {}
            Self::Json(j) => j.print_section_footer(ctx),
            Self::Compact(c) | Self::Csv(c) => c.print_section_footer(ctx),
            Self::Xml(x) => x.print_section_footer(ctx),
        }
    }

    fn print_integer(&mut self, ctx: &mut TextFormatContext, key: &str, value: i64) {
        match self {
            Self::Default(d) => d.print_int(ctx, key, value),
            Self::Flat(f) => f.print_int(ctx, key, value),
            Self::Json(j) => j.print_int(ctx, key, value),
            Self::Compact(c) | Self::Csv(c) => c.print_int(ctx, key, value),
            Self::Ini(i) => i.print_int(ctx, key, value),
            Self::Xml(x) => x.print_int(ctx, key, value),
        }
    }

    fn print_string(&mut self, ctx: &mut TextFormatContext, key: &str, value: &str) {
        match self {
            Self::Default(d) => d.print_str(ctx, key, value),
            Self::Flat(f) => f.print_str(ctx, key, value),
            Self::Json(j) => j.print_str(ctx, key, value),
            Self::Compact(c) | Self::Csv(c) => c.print_str(ctx, key, value),
            Self::Ini(i) => i.print_str(ctx, key, value),
            Self::Xml(x) => x.print_str(ctx, key, value),
        }
    }
}

/// `avtext_get_formatter_by_name()` for the registry subset in this port.
pub fn get_formatter_by_name(name: &str) -> Option<Formatter> {
    let n = name.split('=').next().unwrap_or(name);
    match n {
        "compact" => Some(Formatter::Compact(CompactContext::compact_default())),
        "csv" => Some(Formatter::Csv(CompactContext::csv_default())),
        "default" => Some(Formatter::Default(DefaultContext::default())),
        "flat" => Some(Formatter::Flat(FlatContext::default())),
        "ini" => Some(Formatter::Ini(IniContext::default())),
        "json" => Some(Formatter::Json(JsonContext::default())),
        "xml" => Some(Formatter::Xml(XmlContext::default())),
        _ => None,
    }
}

/// The framework (`AVTextFormatContext` driver) plus its formatter.
pub struct TextFormat<'a> {
    pub ctx: TextFormatContext<'a>,
    formatter: Formatter,
}

impl<'a> TextFormat<'a> {
    /// `avtext_context_open()`: open `spec` (`name[=args]`) on `sections`.
    pub fn open(sections: &'a [Section], spec: &str, opts: Options) -> Result<Self, String> {
        let formatter = Formatter::from_spec(spec, &opts)?;
        let mut ctx = TextFormatContext::new(sections, opts);
        // ffprobe.c: if (f == &avtextformatter_xml)
        //     tctx->string_validation_utf8_flags |=
        //         AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES;
        if matches!(&formatter, Formatter::Xml(_)) {
            ctx.string_validation_utf8_flags |= AV_UTF8_FLAG_EXCLUDE_XML_INVALID_CONTROL_CODES;
        }
        Ok(Self { ctx, formatter })
    }

    pub fn formatter_flags(&self) -> i32 {
        self.formatter.flags()
    }

    /// `avtext_print_section_header()`.  `type_str` is the `get_type()`
    /// callback result for sections with `HAS_TYPE`.
    pub fn print_section_header(&mut self, section_id: i32, type_str: Option<&str>) {
        let nb_sections = self.ctx.sections.len() as i32;
        if section_id < 0 || section_id >= nb_sections {
            // upstream: av_log(ERROR, "Invalid section_id for section_header")
            return;
        }
        self.ctx.level += 1;
        assert!((self.ctx.level as usize) < SECTION_MAX_NB_LEVELS);
        let level = self.ctx.level as usize;
        self.ctx.nb_item[level] = 0;
        self.ctx.nb_item_type[level] = [0; SECTION_MAX_NB_SECTIONS];
        self.ctx.section[level] = Some(&self.ctx.sections[section_id as usize]);
        self.formatter.print_section_header(&mut self.ctx, type_str);
    }

    /// `avtext_print_section_footer()`.
    pub fn print_section_footer(&mut self) {
        if self.ctx.level < 0 || self.ctx.level as usize >= SECTION_MAX_NB_LEVELS {
            return;
        }
        let level = self.ctx.level as usize;
        let section_id = self.ctx.section[level].map_or(-1, |s| s.id);
        let parent_section_id = if level > 0 {
            self.ctx.section[level - 1].map_or(-1, |s| s.id)
        } else {
            -1
        };
        if parent_section_id != -1 {
            self.ctx.nb_item[level - 1] += 1;
            if section_id >= 0 && (section_id as usize) < SECTION_MAX_NB_SECTIONS {
                self.ctx.nb_item_type[level - 1][section_id as usize] += 1;
            }
        }
        self.formatter.print_section_footer(&mut self.ctx);
        self.ctx.level -= 1;
    }

    /// `avtext_print_integer()`.
    pub fn print_integer(&mut self, key: &str, val: i64, flags: i32) {
        if self.ctx.opts.show_optional_fields == SHOW_OPTIONAL_FIELDS_NEVER {
            return;
        }
        if self.ctx.opts.show_optional_fields == SHOW_OPTIONAL_FIELDS_AUTO
            && (flags & PRINT_STRING_OPTIONAL) != 0
            && (self.formatter.flags() & FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS) == 0
        {
            return;
        }
        assert!(self.ctx.level >= 0 && (self.ctx.level as usize) < SECTION_MAX_NB_LEVELS);
        let selected = match self.ctx.opts.is_key_selected {
            None => true,
            Some(f) => f(key),
        };
        if selected {
            self.formatter.print_integer(&mut self.ctx, key, val);
            self.ctx.nb_item[self.ctx.level as usize] += 1;
        }
    }

    /// `avtext_print_string()`.  Returns the validation error (upstream
    /// returns AVERROR_INVALIDDATA and logs).
    pub fn print_string(&mut self, key: &str, val: &str, flags: i32) -> Result<(), String> {
        if self.ctx.opts.show_optional_fields == SHOW_OPTIONAL_FIELDS_NEVER {
            return Ok(());
        }
        if self.ctx.opts.show_optional_fields == SHOW_OPTIONAL_FIELDS_AUTO
            && (flags & PRINT_STRING_OPTIONAL) != 0
            && (self.formatter.flags() & FORMATTER_FLAG_SUPPORTS_OPTIONAL_FIELDS) == 0
        {
            return Ok(());
        }
        assert!(self.ctx.level >= 0 && (self.ctx.level as usize) < SECTION_MAX_NB_LEVELS);
        let selected = match self.ctx.opts.is_key_selected {
            None => true,
            Some(f) => f(key),
        };
        if selected {
            if flags & PRINT_STRING_VALIDATE != 0 {
                let key1 = self.validate_string(key)?;
                let val1 = self.validate_string(val);
                self.ctx.nb_item[self.ctx.level as usize] += 1;
                let val1 = match val1 {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(format!(
                            "{e}\nInvalid key=value string combination {key}={val} in section {}",
                            self.ctx.section[self.ctx.level as usize]
                                .map_or("", |s| s.unique_name.unwrap_or(s.name))
                        ))
                    }
                };
                self.formatter.print_string(&mut self.ctx, &key1, &val1);
            } else {
                self.formatter.print_string(&mut self.ctx, key, val);
                self.ctx.nb_item[self.ctx.level as usize] += 1;
            }
        }
        Ok(())
    }

    /// `validate_string()`: walks the bytes with `av_utf8_decode`, replacing
    /// or dropping invalid sequences according to `string_validation`.
    fn validate_string(&self, src: &str) -> Result<String, String> {
        let bytes = src.as_bytes();
        let mut dst = String::new();
        let mut p = 0usize;
        // C stops at the NUL terminator (`for (p = srcp; *p;)`).
        while p < bytes.len() && bytes[p] != 0 {
            let p0 = p;
            let mut code = 0i32;
            let invalid = av_utf8_decode(
                &mut code,
                bytes,
                &mut p,
                self.ctx.string_validation_utf8_flags,
            ) < 0;
            if invalid {
                match self.ctx.string_validation {
                    StringValidation::Fail => {
                        return Err(format!("Invalid UTF-8 sequence found in string '{src}'"))
                    }
                    StringValidation::Replace => {
                        dst.push_str(&self.ctx.string_validation_replacement)
                    }
                    StringValidation::Ignore => {}
                }
            }
            if !invalid || self.ctx.string_validation == StringValidation::Ignore {
                dst.push_str(&String::from_utf8_lossy(&bytes[p0..p]));
            }
        }
        Ok(dst)
    }

    /// `avtext_print_unit_integer()`.
    pub fn print_unit_integer(&mut self, key: &str, val: i64, fmt: ValueFormat, unit: &str) {
        assert!((fmt as i32) < (ValueFormat::Double as i32));
        let uv = UnitValue { d: 0.0, i: val, fmt, unit: Some(unit) };
        let s = self.value_string(uv);
        let _ = self.print_string(key, &s, 0);
    }

    /// `avtext_print_unit_double()`.
    pub fn print_unit_double(&mut self, key: &str, val: f64, fmt: ValueFormat, unit: Option<&str>) {
        assert!((fmt as i32) >= (ValueFormat::Double as i32));
        let uv = UnitValue { d: val, i: 0, fmt, unit };
        let s = self.value_string(uv);
        let _ = self.print_string(key, &s, 0);
    }

    /// `avtext_print_rational()`.
    pub fn print_rational(&mut self, key: &str, q: AVRational, sep: char) {
        let buf = format!("{}{}{}", q.num, sep, q.den);
        let _ = self.print_string(key, &buf, 0);
    }

    /// `avtext_print_time()`.
    pub fn print_time(&mut self, key: &str, ts: i64, time_base: AVRational, is_duration: bool) {
        if (!is_duration && ts == AV_NOPTS_VALUE) || (is_duration && ts == 0) {
            let _ = self.print_string(key, "N/A", PRINT_STRING_OPTIONAL);
        } else {
            let d = (time_base.num as f64 / time_base.den as f64) * ts as f64;
            let uv = UnitValue { d, i: 0, fmt: ValueFormat::Second, unit: Some("s") };
            let buf = self.value_string(uv);
            let _ = self.print_string(key, &buf, 0);
        }
    }

    /// `avtext_print_ts()`.
    pub fn print_ts(&mut self, key: &str, ts: i64, is_duration: bool) {
        if (!is_duration && ts == AV_NOPTS_VALUE) || (is_duration && ts == 0) {
            let _ = self.print_string(key, "N/A", PRINT_STRING_OPTIONAL);
        } else {
            self.print_integer(key, ts, 0);
        }
    }

    /// `avtext_print_data()`: xxd or base64 dump, prefixed by a newline.
    pub fn print_data(&mut self, key: &str, data: &[u8]) {
        let mut bp = String::new();
        match self.ctx.opts.data_dump_format {
            DataDump::Xxd => print_data_xxd(&mut bp, data),
            DataDump::Base64 => print_data_base64(&mut bp, data),
        }
        let _ = self.print_string(key, &bp, 0);
    }

    /// `avtext_print_data_hash()`: no hash context exists in this port, so
    /// this is a no-op exactly like upstream when `tctx->hash` is NULL.
    pub fn print_data_hash(&mut self, _key: &str, _data: &[u8]) {}

    /// The `value_string()` helper (static in avtextformat.c).
    fn value_string(&self, uv: UnitValue<'_>) -> String {
        let mut vald: f64;
        let mut vali: i64 = 0;
        let mut float_fmt: Option<u8> = None;

        if uv.fmt == ValueFormat::Decibel {
            vald = 20.0 * uv.d.log10();
            float_fmt = Some(1);
        } else if (uv.fmt as i32) >= (ValueFormat::Double as i32) {
            vald = uv.d;
            float_fmt = Some(6);
        } else {
            vald = uv.i as f64;
            vali = uv.i;
        }

        if uv.fmt == ValueFormat::Second && self.ctx.opts.use_value_sexagesimal_format {
            let secs = vald;
            let mut mins = (secs as i32) / 60;
            let secs = secs - f64::from(mins) * 60.0;
            let hours = mins / 60;
            mins %= 60;
            return format!("{hours}:{mins:02}:{secs:09.6}");
        }

        let mut prefix_string = "";
        if self.ctx.opts.use_value_prefix && vald > 1.0 {
            let index: i64;
            if uv.fmt == ValueFormat::Byte && self.ctx.opts.use_byte_value_binary_prefix {
                index = ((vald.log2() / 10.0) as i64).clamp(0, SI_PREFIXES.len() as i64 - 1);
                vald /= SI_PREFIXES[index as usize].0;
                prefix_string = SI_PREFIXES[index as usize].2;
            } else {
                index = ((vald.log10() / 3.0) as i64).clamp(0, SI_PREFIXES.len() as i64 - 1);
                vald /= SI_PREFIXES[index as usize].1;
                prefix_string = SI_PREFIXES[index as usize].3;
            }
            vali = vald as i64;
        }

        let mut buf = if let Some(prec) = float_fmt {
            if prec == 1 {
                format!("{vald:.1}")
            } else {
                format!("{vald:.6}")
            }
        } else if self.ctx.opts.use_value_prefix && vald != vali as f64 {
            format!("{vald:.6}")
        } else {
            format!("{vali}")
        };

        let unit = uv.unit.unwrap_or("");
        let need_space = !prefix_string.is_empty()
            || (self.ctx.opts.show_value_unit && !unit.is_empty());
        if need_space {
            buf.push(' ');
        }
        buf.push_str(prefix_string);
        if self.ctx.opts.show_value_unit {
            buf.push_str(unit);
        }
        buf
    }

    /// `avtextwriter_context_close()` + `avtext_context_close()`: the output
    /// buffer is the writer, so closing just yields it.
    pub fn finish(self) -> String {
        self.ctx.output
    }
}

/// `print_data_xxd()`.
fn print_data_xxd(bp: &mut String, data: &[u8]) {
    let mut offset: u32 = 0;
    let mut data = data;
    bp.push('\n');
    while !data.is_empty() {
        bp.push_str(&format!("{offset:08x}: "));
        let l = data.len().min(16);
        for (i, &b) in data[..l].iter().enumerate() {
            bp.push_str(&format!("{b:02x}"));
            if i & 1 != 0 {
                bp.push(' ');
            }
        }
        let pad = 41usize.saturating_sub(2 * l + l / 2);
        bp.extend(std::iter::repeat_n(' ', pad));
        for &b in &data[..l] {
            bp.push(if b.wrapping_sub(32) < 95 { b as char } else { '.' });
        }
        bp.push('\n');
        offset = offset.wrapping_add(l as u32);
        data = &data[l..];
    }
}

/// `print_data_base64()`.
fn print_data_base64(bp: &mut String, data: &[u8]) {
    bp.push('\n');
    let mut data = data;
    while !data.is_empty() {
        let l = data.len().min(60);
        let mut buf = vec![0u8; rustmpeg_util::av_base64_size(l)];
        if let Some(n) = av_base64_encode(&mut buf, &data[..l]) {
            bp.push_str(&String::from_utf8_lossy(&buf[..n]));
            bp.push('\n');
        }
        data = &data[l..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: i32 = 0;
    const ITEMS: i32 = 1;
    const ITEM: i32 = 2;
    const TAGS: i32 = 3;

    static CHILDREN_ROOT: [i32; 2] = [ITEMS, -1];
    static CHILDREN_ITEMS: [i32; 2] = [ITEM, -1];
    static CHILDREN_ITEM: [i32; 2] = [TAGS, -1];

    fn sections() -> Vec<Section> {
        vec![
            Section::new(ROOT, "root", SECTION_FLAG_IS_WRAPPER, &CHILDREN_ROOT, None, None),
            Section::new(ITEMS, "items", SECTION_FLAG_IS_ARRAY, &CHILDREN_ITEMS, None, None),
            Section::new(ITEM, "item", 0, &CHILDREN_ITEM, None, None),
            Section::new(
                TAGS,
                "tags",
                SECTION_FLAG_HAS_VARIABLE_FIELDS,
                &[],
                Some("tag"),
                Some("item_tags"),
            ),
        ]
    }

    fn flat(sections: &[Section]) -> TextFormat<'_> {
        let mut tf = TextFormat::open(sections, "flat", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf
    }

    #[test]
    fn flat_prefixes_and_numbering() {
        let secs = sections();
        let mut tf = flat(&secs);
        tf.print_section_header(ITEMS, None);
        for _ in 0..2 {
            tf.print_section_header(ITEM, None);
            tf.print_integer("index", 7, 0);
            tf.print_string("name", "a b", 0).unwrap();
            tf.print_section_header(TAGS, None);
            tf.print_string("k", "v", 0).unwrap();
            tf.print_section_footer();
            tf.print_section_footer();
        }
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(
            tf.finish(),
            "items.item.0.index=7\nitems.item.0.name=\"a b\"\nitems.item.0.tags.k=\"v\"\n\
             items.item.1.index=7\nitems.item.1.name=\"a b\"\nitems.item.1.tags.k=\"v\"\n"
        );
    }

    #[test]
    fn flat_hierarchical_off_skips_wrappers() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "flat=hierarchical=0", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_integer("x", 1, 0);
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        // items is an array and item is not a wrapper/array: only "item."
        // survives (the streams prefix disappears).
        assert_eq!(tf.finish(), "item.0.x=1\n");
    }

    #[test]
    fn flat_escaping() {
        let secs = sections();
        let mut tf = flat(&secs);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_string("a.b-c", "line1\nline2\t\"q\" \\ ` $", 0).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(
            tf.finish(),
            "items.item.0.a_b_c=\"line1\\nline2\t\\\"q\\\" \\\\ \\` \\$\"\n"
        );
    }

    #[test]
    fn value_string_units_and_prefixes() {
        let secs = sections();
        let tf = flat(&secs);
        // plain integer
        assert_eq!(
            tf.value_string(UnitValue { d: 0.0, i: 42, fmt: ValueFormat::Int, unit: None }),
            "42"
        );
        // seconds without unit/prefix flags
        assert_eq!(
            tf.value_string(UnitValue { d: 0.125, i: 0, fmt: ValueFormat::Second, unit: Some("s") }),
            "0.125000"
        );

        let mut opts = Options::default();
        opts.show_value_unit = true;
        opts.use_value_prefix = true;
        opts.use_byte_value_binary_prefix = true;
        let mut tf = TextFormat::open(&secs, "flat", opts).unwrap();
        tf.print_section_header(ROOT, None);
        assert_eq!(
            tf.value_string(UnitValue { d: 0.0, i: 2048, fmt: ValueFormat::Byte, unit: Some("byte") }),
            "2 Kibyte"
        );
        // decimal prefix for non-byte values (prefix and unit concatenate;
        // a fractional scaled value prints with %f, i.e. 6 decimals)
        assert_eq!(
            tf.value_string(UnitValue { d: 0.0, i: 1500, fmt: ValueFormat::Int, unit: Some("bit/s") }),
            "1.500000 Kbit/s"
        );
        // sexagesimal seconds
        let mut opts = Options::default();
        opts.use_value_sexagesimal_format = true;
        let tf = TextFormat::open(&secs, "flat", opts).unwrap();
        assert_eq!(
            tf.value_string(UnitValue { d: 3661.5, i: 0, fmt: ValueFormat::Second, unit: Some("s") }),
            "1:01:01.500000"
        );
    }

    #[test]
    fn xxd_dump_matches_upstream_layout() {
        let mut out = String::new();
        print_data_xxd(&mut out, b"Hello, world! 0123456789abcdef");
        // 16 bytes on the first line: 8 pair spaces + 1 pad space; the
        // 14-byte tail: 7 pair spaces + 6 pad spaces (41 - 2*i - i/2).
        assert_eq!(
            out,
            "\n00000000: 4865 6c6c 6f2c 2077 6f72 6c64 2120 3031  Hello, world! 01\n\
             00000010: 3233 3435 3637 3839 6162 6364 6566       23456789abcdef\n"
        );
    }

    #[test]
    fn base64_dump_wraps_at_60_bytes() {
        let mut out = String::new();
        let data: Vec<u8> = (0u8..61).collect();
        print_data_base64(&mut out, &data);
        let lines: Vec<&str> = out.trim_start_matches('\n').lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].len(), 80); // 60 bytes -> 80 base64 chars
        assert_eq!(lines[1].len(), 4); // 1 byte -> 4 chars incl. padding
    }

    #[test]
    fn optional_fields_respect_formatter_flags() {
        let secs = sections();
        let mut tf = flat(&secs);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        // flat supports optional fields, so AUTO keeps them
        tf.print_string("opt", "N/A", PRINT_STRING_OPTIONAL).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(tf.finish(), "items.item.0.opt=\"N/A\"\n");
    }

    #[test]
    fn key_selection_filters_fields() {
        fn only_x(key: &str) -> bool {
            key == "x"
        }
        let secs = sections();
        let mut opts = Options::default();
        opts.is_key_selected = Some(only_x);
        let mut tf = TextFormat::open(&secs, "flat", opts).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_integer("x", 1, 0);
        tf.print_integer("y", 2, 0);
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(tf.finish(), "items.item.0.x=1\n");
    }

    #[test]
    fn numbering_by_type_is_per_child_section() {
        const ROOT2: i32 = 0;
        const MIX: i32 = 1;
        const X: i32 = 2;
        const Y: i32 = 3;
        static CH_ROOT2: [i32; 2] = [MIX, -1];
        static CH_MIX: [i32; 3] = [X, Y, -1];
        let secs = vec![
            Section::new(ROOT2, "root", SECTION_FLAG_IS_WRAPPER, &CH_ROOT2, None, None),
            Section::new(
                MIX,
                "mix",
                SECTION_FLAG_IS_ARRAY | SECTION_FLAG_NUMBERING_BY_TYPE,
                &CH_MIX,
                None,
                None,
            ),
            Section::new(X, "x", 0, &[], None, None),
            Section::new(Y, "y", 0, &[], None, None),
        ];
        let mut tf = TextFormat::open(&secs, "flat", Options::default()).unwrap();
        tf.print_section_header(ROOT2, None);
        tf.print_section_header(MIX, None);
        tf.print_section_header(X, None);
        tf.print_integer("v", 0, 0);
        tf.print_section_footer();
        tf.print_section_header(Y, None);
        tf.print_integer("v", 0, 0);
        tf.print_section_footer();
        tf.print_section_header(X, None);
        tf.print_integer("v", 1, 0);
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(tf.finish(), "mix.x.0.v=0\nmix.y.0.v=0\nmix.x.1.v=1\n");
    }

    // -------------------------------------------------- json/compact/ini

    fn fill_simple(tf: &mut TextFormat<'_>) {
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_integer("index", 7, 0);
        tf.print_string("name", "a b", 0).unwrap();
        tf.print_section_header(TAGS, None);
        tf.print_string("k", "v", 0).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
    }

    #[test]
    fn json_formatter_matches_upstream_layout() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "json", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(
            tf.finish(),
            concat!(
                "{\n",
                "    \"items\": [\n",
                "        {\n",
                "            \"index\": 7,\n",
                "            \"name\": \"a b\",\n",
                "            \"tags\": {\n",
                "                \"k\": \"v\"\n",
                "            }\n",
                "        }\n",
                "    ]\n",
                "}\n",
            )
        );
    }

    #[test]
    fn json_escaping_matches_upstream() {
        assert_eq!(json_escape_str("plain"), "plain");
        assert_eq!(json_escape_str("a\"b\\c"), "a\\\"b\\\\c");
        assert_eq!(json_escape_str("b\u{8}f\u{c}n\nr\rt\t"), "b\\bf\\fn\\nr\\rt\\t");
        assert_eq!(json_escape_str("\u{1}"), "\\u0001");
        // non-ASCII bytes pass through untouched
        assert_eq!(json_escape_str("é☃"), "é☃");
    }

    #[test]
    fn json_compact_option() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "json=c=1", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(
            tf.finish(),
            concat!(
                "{\n",
                "    \"items\": [\n",
                "        { \"index\": 7, \"name\": \"a b\",\n",
                "            \"tags\": { \"k\": \"v\" } }\n",
                "    ]\n",
                "}\n",
            )
        );
    }

    #[test]
    fn json_drops_optional_fields_compact_keeps_them() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "json", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_string("opt", "N/A", PRINT_STRING_OPTIONAL).unwrap();
        tf.print_string("kept", "x", 0).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(tf.finish(), "{\n    \"items\": [\n        {\n            \"kept\": \"x\"\n        }\n    ]\n}\n");

        let mut tf = TextFormat::open(&secs, "compact", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(tf.finish(), "item|index=7|name=a b|tag:k=v\n");
    }

    #[test]
    fn compact_options_and_escapes() {
        let secs = sections();
        // print_section off + keys off: a bare value list
        let mut tf = TextFormat::open(&secs, "compact=p=0:nk=1", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(tf.finish(), "7|a b|v\n");

        // escape modes: c escapes the separator, csv quotes, none passes through
        let mut tf = TextFormat::open(&secs, "compact", Options::default()).unwrap();
        fill_simple_with(&mut tf, "a|b");
        assert_eq!(tf.finish(), "item|index=7|name=a\\|b|tag:k=v\n");
        let mut tf = TextFormat::open(&secs, "compact=e=csv", Options::default()).unwrap();
        fill_simple_with(&mut tf, "a|b\"c");
        assert_eq!(tf.finish(), "item|index=7|name=\"a|b\"\"c\"|tag:k=v\n");
        let mut tf = TextFormat::open(&secs, "compact=e=none:s=;", Options::default()).unwrap();
        fill_simple_with(&mut tf, "a|b");
        assert_eq!(tf.finish(), "item;index=7;name=a|b;tag:k=v\n");

        // invalid separator / escape mode are init errors
        assert!(TextFormat::open(&secs, "compact=s=ab", Options::default()).is_err());
        assert!(TextFormat::open(&secs, "compact=e=bogus", Options::default()).is_err());
        assert!(TextFormat::open(&secs, "compact=bogus=1", Options::default()).is_err());
    }

    fn fill_simple_with(tf: &mut TextFormat<'_>, name: &str) {
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_integer("index", 7, 0);
        tf.print_string("name", name, 0).unwrap();
        tf.print_section_header(TAGS, None);
        tf.print_string("k", "v", 0).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
    }

    #[test]
    fn ini_formatter_matches_upstream_layout() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "ini", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(
            tf.finish(),
            "# ffprobe output\n\n[items.item.0]\nindex=7\nname=a b\n\n[items.item.0.tags]\nk=v\n"
        );

        // hierarchical=0 keeps the parent prefix but drops wrapper/array names
        let mut tf = TextFormat::open(&secs, "ini=h=0", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(
            tf.finish(),
            "# ffprobe output\n\n[item.0]\nindex=7\nname=a b\n\n[item.0.tags]\nk=v\n"
        );
    }

    #[test]
    fn ini_escaping_matches_upstream() {
        assert_eq!(ini_escape_str("plain"), "plain");
        assert_eq!(ini_escape_str("a=b:c#d\\e"), "a\\=b\\:c\\#d\\\\e");
        assert_eq!(ini_escape_str("t\tn\nr\r"), "t\\tn\\nr\\r");
        assert_eq!(ini_escape_str("\u{1}"), "\\x0001");
    }

    #[test]
    fn csv_formatter_reuses_the_compact_context() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "csv", Options::default()).unwrap();
        fill_simple_with(&mut tf, "a,b");
        // csv defaults: ',' separator, no keys, section name printed
        assert_eq!(tf.finish(), "item,7,\"a,b\",v\n");
    }

    #[test]
    fn formatter_registry_names() {
        assert!(matches!(get_formatter_by_name("default"), Some(Formatter::Default(_))));
        assert!(matches!(get_formatter_by_name("json"), Some(Formatter::Json(_))));
        assert!(matches!(get_formatter_by_name("json=c=1"), Some(Formatter::Json(_))));
        assert!(matches!(get_formatter_by_name("compact"), Some(Formatter::Compact(_))));
        assert!(matches!(get_formatter_by_name("csv"), Some(Formatter::Csv(_))));
        assert!(matches!(get_formatter_by_name("ini"), Some(Formatter::Ini(_))));
        assert!(matches!(get_formatter_by_name("flat"), Some(Formatter::Flat(_))));
        assert!(matches!(get_formatter_by_name("xml"), Some(Formatter::Xml(_))));
        assert!(matches!(get_formatter_by_name("xml=q=1"), Some(Formatter::Xml(_))));
        assert!(get_formatter_by_name("jsonx").is_none());
        assert!(get_formatter_by_name("mermaid").is_none());
    }

    // ------------------------------------------------- default/xml formatters

    #[test]
    fn default_formatter_matches_upstream_layout() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "default", Options::default()).unwrap();
        fill_simple(&mut tf);
        // items is an array (no header); tags is nested under item so it
        // prints no header and prefixes its fields with its element name.
        assert_eq!(tf.finish(), "[ITEM]\nindex=7\nname=a b\nTAG:k=v\n[/ITEM]\n");
    }

    #[test]
    fn default_formatter_nesting_and_options() {
        let secs = sections();
        // nested non-wrapper/non-array parent prefixes keys with ELEMENT:
        let mut tf = TextFormat::open(&secs, "default", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_section_header(TAGS, None);
        tf.print_string("k", "v", 0).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(tf.finish(), "[ITEM]\nTAG:k=v\n[/ITEM]\n");

        // noprint_wrappers: no headers/footers
        let mut tf = TextFormat::open(&secs, "default=nw=1", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(tf.finish(), "index=7\nname=a b\nTAG:k=v\n");
        // nokey: no keys, only values (also suppresses the nested prefix)
        let mut tf = TextFormat::open(&secs, "default=nk=1", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(tf.finish(), "[ITEM]\n7\na b\nv\n[/ITEM]\n");
        // noprint_wrappers+nokey together
        let mut tf = TextFormat::open(&secs, "default=nw=1:nk=1", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(tf.finish(), "7\na b\nv\n");
        // unknown option / bad bool
        assert!(TextFormat::open(&secs, "default=bogus=1", Options::default()).is_err());
        assert!(TextFormat::open(&secs, "default=nw=maybe", Options::default()).is_err());
    }

    #[test]
    fn default_formatter_supports_optional_fields() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "default", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_string("opt", "N/A", PRINT_STRING_OPTIONAL).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(tf.finish(), "[ITEM]\nopt=N/A\n[/ITEM]\n");
    }

    #[test]
    fn xml_formatter_matches_upstream_layout() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "xml", Options::default()).unwrap();
        fill_simple(&mut tf);
        assert_eq!(
            tf.finish(),
            concat!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
                "<ffprobe>\n",
                "    <items>\n",
                "        <item index=\"7\" name=\"a b\">\n",
                "            <tags>\n",
                "                <tag key=\"k\" value=\"v\"/>\n",
                "            </tags>\n",
                "        </item>\n",
                "    </items>\n",
                "</ffprobe>\n",
            )
        );
    }

    #[test]
    fn xml_fully_qualified_and_xsd_strict() {
        let secs = sections();
        let fq = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                  <ffprobe:ffprobe xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
                  xmlns:ffprobe=\"http://www.ffmpeg.org/schema/ffprobe\" \
                  xsi:schemaLocation=\"http://www.ffmpeg.org/schema/ffprobe ffprobe.xsd\">\n\
                  </ffprobe:ffprobe>\n";
        for spec in ["xml=fully_qualified=1", "xml=q=1", "xml=xsd_strict=1", "xml=x=1"] {
            let mut tf = TextFormat::open(&secs, spec, Options::default()).unwrap();
            tf.print_section_header(ROOT, None);
            tf.print_section_footer();
            assert_eq!(tf.finish(), fq, "spec {spec}");
        }
        let mut tf = TextFormat::open(&secs, "xml=fully_qualified=0", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_footer();
        assert_eq!(tf.finish(), "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ffprobe>\n</ffprobe>\n");

        // xsd_strict rejects value-display options (xml_init CHECK_COMPLIANCE)
        let mut opts = Options::default();
        opts.show_value_unit = true;
        let err = TextFormat::open(&secs, "xml=xsd_strict=1", opts).err().unwrap();
        assert!(err.contains("option 'unit' was selected"), "{err}");
        let mut opts = Options::default();
        opts.use_value_prefix = true;
        let err = TextFormat::open(&secs, "xml=xsd_strict=1", opts).err().unwrap();
        assert!(err.contains("option 'prefix' was selected"), "{err}");
        // without xsd_strict the same options are accepted
        let mut opts = Options::default();
        opts.show_value_unit = true;
        assert!(TextFormat::open(&secs, "xml", opts).is_ok());

        assert!(TextFormat::open(&secs, "xml=bogus=1", Options::default()).is_err());
        assert!(TextFormat::open(&secs, "xml=q=maybe", Options::default()).is_err());
    }

    #[test]
    fn xml_formatter_escaping_and_variable_fields() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "xml", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_string("name", "a&b<c>d\"e'f", 0).unwrap();
        tf.print_section_header(TAGS, None);
        tf.print_string("k&\"", "v<&'", 0).unwrap();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        // av_bprint_escape XML with XML_DOUBLE_QUOTES escapes & < > " but not '
        assert_eq!(
            tf.finish(),
            concat!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
                "<ffprobe>\n",
                "    <items>\n",
                "        <item name=\"a&amp;b&lt;c&gt;d&quot;e'f\">\n",
                "            <tags>\n",
                "                <tag key=\"k&amp;&quot;\" value=\"v&lt;&amp;'\"/>\n",
                "            </tags>\n",
                "        </item>\n",
                "    </items>\n",
                "</ffprobe>\n",
            )
        );
    }

    #[test]
    fn xml_formatter_drops_optional_fields_and_keeps_trailing_empty_tag() {
        let secs = sections();
        let mut tf = TextFormat::open(&secs, "xml", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_string("opt", "N/A", PRINT_STRING_OPTIONAL).unwrap();
        tf.print_integer("x", 1, 0);
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        // xml has no SUPPORTS_OPTIONAL_FIELDS -> AUTO drops opt
        assert_eq!(
            tf.finish(),
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ffprobe>\n    <items>\n        <item x=\"1\"/>\n    </items>\n</ffprobe>\n"
        );

        // A section with no fields closes as a self-closing tag.
        let mut tf = TextFormat::open(&secs, "xml", Options::default()).unwrap();
        tf.print_section_header(ROOT, None);
        tf.print_section_header(ITEMS, None);
        tf.print_section_header(ITEM, None);
        tf.print_section_footer();
        tf.print_section_footer();
        tf.print_section_footer();
        assert_eq!(
            tf.finish(),
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ffprobe>\n    <items>\n        <item />\n    </items>\n</ffprobe>\n"
        );
    }
}
