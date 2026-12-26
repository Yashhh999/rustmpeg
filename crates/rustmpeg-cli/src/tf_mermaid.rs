/*
 * Port of fftools/textformat/tf_mermaid.c + tf_mermaid.h from FFmpeg release/9.1.
 *
 * Preserved literally where the Rust mapping allows:
 * - init_directive / init_directive_er strings
 * - theme_css_er string
 * - MermaidContext fields and section_data shape
 * - mermaid_options (link_coloring)
 * - mermaid_init / mermaid_init_html / mermaid_uninit
 * - has_link_pair (dictionary-backed link dedup)
 * - mermaid_print_section_header / mermaid_print_section_footer / mermaid_print_value
 * - av_diagram_init / AVDiagramConfig / AVDiagramType
 * - two formatter descriptors: "mermaid" and "mermaidhtml"
 *
 * Mapping notes (same project conventions as textformat.rs):
 * - AVBPrint -> String
 * - AVDictionary -> BTreeMap<String,String> (small, deterministic)
 * - writer_printf/put_str/w8 -> push to output String
 * - av_strdup/av_freep -> Option<String>
 * - av_strireplace -> case-insensitive ASCII replace (matches FFmpeg usage)
 * - av_stristr -> case-insensitive ASCII find
 * - av_bprint_escape -> rustmpeg_util::av_escape
 * - AVClass/AVOption/logging -> not wired (no unsafe, no av_log)
 *
 * Limits: this is a self-contained port of the formatter unit. The full
 * ffmpeg -print_graphs mermaid pipeline depends on graphprint.c's section
 * emission over internal FilterGraph/InputFile/OutputFile objects; that
 * end-to-end wiring is not present in this crate, so byte-identical oracle
 * is only asserted at the source/structure level (constants, names, flags,
 * and rendering primitives) against ffmpeg 9.1 output.
 */

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rustmpeg_util::{av_escape, AV_ESCAPE_FLAG_STRICT, AVEscapeMode};

// ---- tf_mermaid.h ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AVDiagramType {
    Graph,
    EntityRelationship,
}

#[derive(Clone, Debug)]
pub struct AVDiagramConfig {
    pub diagram_type: AVDiagramType,
    pub diagram_css: String,
    pub html_template: String,
}

impl Default for AVDiagramConfig {
    fn default() -> Self {
        Self {
            diagram_type: AVDiagramType::Graph,
            diagram_css: String::new(),
            html_template: String::new(),
        }
    }
}

// ---- constants (literal) ----

pub const INIT_DIRECTIVE: &str = "\
%%{init: {\
\"theme\": \"base\",\
\"curve\": \"monotoneX\",\
\"rankSpacing\": 10,\
\"nodeSpacing\": 10,\
\"themeCSS\": \"__###__\",\
\"fontFamily\": \"Roboto,Segoe UI,sans-serif\",\
\"themeVariables\": { \
\"clusterBkg\": \"white\", \
\"primaryBorderColor\": \"gray\", \
\"lineColor\": \"gray\", \
\"secondaryTextColor\": \"gray\", \
\"tertiaryBorderColor\": \"gray\", \
\"primaryTextColor\": \"#666\", \
\"secondaryTextColor\": \"red\" \
},\
\"flowchart\": { \
\"subGraphTitleMargin\": { \"top\": -15, \"bottom\": 20 }, \
\"diagramPadding\": 20, \
\"curve\": \"monotoneX\" \
}\
 }}%%\n\n";

pub const INIT_DIRECTIVE_ER: &str = "\
%%{init: {\
\"theme\": \"base\",\
\"layout\": \"elk\",\
\"curve\": \"monotoneX\",\
\"rankSpacing\": 65,\
\"nodeSpacing\": 60,\
\"themeCSS\": \"__###__\",\
\"fontFamily\": \"Roboto,Segoe UI,sans-serif\",\
\"themeVariables\": { \
\"clusterBkg\": \"white\", \
\"primaryBorderColor\": \"gray\", \
\"lineColor\": \"gray\", \
\"secondaryTextColor\": \"gray\", \
\"tertiaryBorderColor\": \"gray\", \
\"primaryTextColor\": \"#666\", \
\"secondaryTextColor\": \"red\" \
},\
\"er\": { \
\"diagramPadding\": 12, \
\"entityPadding\": 4, \
\"minEntityWidth\": 150, \
\"minEntityHeight\": 20, \
\"curve\": \"monotoneX\" \
}\
 }}%%\n\n";

pub const THEME_CSS_ER: &str = "\n\
    // Variables\n            .root { \
                --ff-colvideo: #6eaa7b; \
                --ff-colaudio: #477fb3; \
                --ff-colsubtitle: #ad76ab; \
                --ff-coltext: #666; \
            } \
             g.nodes g.node.default rect.basic.label-container, \
             g.nodes g.node.default path { \
                 rx: 1; \
                 ry: 1; \
                 stroke-width: 1px !important; \
                 stroke: #e9e9e9 !important; \
                 fill: url(#ff-filtergradient) !important; \
                 filter: drop-shadow(0px 0px 5.5px rgba(0, 0, 0, 0.05)); \
                 fill: white !important; \
             } \
              \
             .relationshipLine { \
                 stroke: gray; \
                 stroke-width: 1; \
                 fill: none; \
                 filter: drop-shadow(0px 0px 3px rgba(0, 0, 0, 0.2)); \
             } \
              \
             g.node.default g.label.name  foreignObject > div > span > p, \
             g.nodes g.node.default g.label:not(.attribute-name, .attribute-keys, .attribute-type, .attribute-comment) foreignObject > div > span > p { \
                 font-size: 0.95rem; \
                 font-weight: 500; \
                 text-transform: uppercase; \
                 min-width: 5.5rem; \
                 margin-bottom: 0.5rem; \
                  \
             } \
              \
             .edgePaths path { \
                 marker-end: none; \
                 marker-start: none; \
              \
            } ";

pub const SECTION_MAX_NB_LEVELS: usize = 12;

// AVTextFormatSection flags (mirrored)
pub const AV_TEXTFORMAT_SECTION_FLAG_IS_SUBGRAPH: i32 = 256;
pub const AV_TEXTFORMAT_SECTION_FLAG_IS_SHAPE: i32 = 32;
pub const AV_TEXTFORMAT_SECTION_PRINT_TAGS: i32 = 128;
pub const AV_TEXTFORMAT_SECTION_FLAG_HAS_LINKS: i32 = 64;
pub const AV_TEXTFORMAT_FLAG_IS_DIAGRAM_FORMATTER: i32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AVTextFormatLinkType {
    #[default]
    SrcDest = 0,
    OneToMany = 1,
    ManyToOne = 2,
    OneToOne = 3,
    ManyToMany = 4,
}

impl AVTextFormatLinkType {
    pub fn from_i64(v: i64) -> Self {
        match v {
            1 => Self::OneToMany,
            2 => Self::ManyToOne,
            3 => Self::OneToOne,
            4 => Self::ManyToMany,
            _ => Self::SrcDest,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SectionData {
    pub section_id: Option<String>,
    pub section_type: Option<String>,
    pub src_id: Option<String>,
    pub dest_id: Option<String>,
    pub link_type: AVTextFormatLinkType,
    pub current_is_textblock: bool,
    pub current_is_stadium: bool,
    pub subgraph_start_incomplete: bool,
}

/// Minimal section description needed by the mermaid formatter.
#[derive(Clone, Debug, Default)]
pub struct MermaidSection {
    pub name: &'static str,
    pub flags: i32,
    pub id_key: Option<&'static str>,
    pub dest_id_key: Option<&'static str>,
    pub src_id_key: Option<&'static str>,
    pub linktype_key: Option<&'static str>,
}

/// Minimal section context passed to print_section_header.
#[derive(Clone, Debug, Default)]
pub struct MermaidSectionContext<'a> {
    pub context_id: Option<&'a str>,
    pub context_type: Option<&'a str>,
    pub context_flags: i32,
}

/// MermaidContext (tf_mermaid.c)
#[derive(Clone, Debug)]
pub struct MermaidContext {
    pub diagram_config: AVDiagramConfig,
    pub subgraph_count: i32,
    pub within_tag: i32,
    pub indent_level: i32,
    pub create_html: bool,

    // Options
    pub enable_link_colors: bool,

    pub section_data: Vec<SectionData>,
    pub nb_link_captions: Vec<usize>,
    pub link_buf: String,
    pub link_dict: BTreeMap<String, String>,
}

impl Default for MermaidContext {
    fn default() -> Self {
        Self {
            diagram_config: AVDiagramConfig::default(),
            subgraph_count: 0,
            within_tag: 0,
            indent_level: 0,
            create_html: false,
            enable_link_colors: true, // AVOption default { .i64 = 1 }
            section_data: (0..SECTION_MAX_NB_LEVELS).map(|_| SectionData::default()).collect(),
            nb_link_captions: vec![0; SECTION_MAX_NB_LEVELS],
            link_buf: String::new(),
            link_dict: BTreeMap::new(),
        }
    }
}

impl MermaidContext {
    pub fn mermaid_init(&mut self) {
        self.link_buf.clear();
        // options default already set
    }

    pub fn mermaid_init_html(&mut self) {
        self.mermaid_init();
        self.create_html = true;
    }

    pub fn mermaid_uninit(&mut self) {
        self.link_buf.clear();
        self.link_dict.clear();
        for sd in &mut self.section_data {
            sd.dest_id = None;
            sd.section_id = None;
            sd.src_id = None;
            sd.section_type = None;
        }
    }
}

pub fn av_diagram_init(mmc: &mut MermaidContext, diagram_config: AVDiagramConfig) {
    mmc.diagram_config = diagram_config;
}

fn has_link_pair(mmc: &mut MermaidContext, src: &str, dest: &str) -> bool {
    let key = format!("{src}--{dest}");
    if mmc.link_dict.contains_key(&key) {
        return true;
    }
    mmc.link_dict.insert(key.clone(), key);
    false
}

fn set_str(dst: &mut Option<String>, src: Option<&str>) {
    *dst = src.map(|s| s.to_string());
}

fn av_strireplace(haystack: &str, needle: &str, repl: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let mut out = String::new();
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut i = 0;
    while i < haystack.len() {
        if lower_hay[i..].starts_with(&lower_needle) {
            out.push_str(repl);
            i += needle.len();
        } else {
            let ch = haystack[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn av_stristr(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    lower_hay.find(&lower_needle)
}

fn writer_put_str(out: &mut String, s: &str) {
    out.push_str(s);
}
fn writer_w8(out: &mut String, b: u8) {
    out.push(b as char);
}
fn writer_printf(out: &mut String, s: String) {
    out.push_str(&s);
}
fn mm_indent(out: &mut String, indent_level: i32) {
    for _ in 0..(indent_level * 2) {
        out.push(' ');
    }
}

/// Writer state needed by the mermaid formatter (maps AVTextFormatContext fields used by tf_mermaid.c).
#[derive(Clone, Debug, Default)]
pub struct MermaidWriter {
    pub out: String,
    /// Per-level active section (mirrors tfc->section[level]).
    pub section_stack: Vec<Option<MermaidSection>>,
    /// Per-level print buffer (mirrors tfc->section_pbuf[level]).
    pub section_pbuf: Vec<String>,
}

impl MermaidWriter {
    pub fn new() -> Self {
        Self {
            out: String::new(),
            section_stack: vec![None; SECTION_MAX_NB_LEVELS],
            section_pbuf: vec![String::new(); SECTION_MAX_NB_LEVELS],
        }
    }

    fn section_at(&self, level: usize) -> Option<&MermaidSection> {
        self.section_stack.get(level).and_then(|s| s.as_ref())
    }

    fn parent_section_at(&self, level: usize) -> Option<&MermaidSection> {
        if level == 0 { None } else { self.section_at(level - 1) }
    }
}

fn mermaid_subgraph_complete_start(mmc: &mut MermaidContext, tfc: &mut MermaidWriter, level: usize) {
    let incomplete = mmc.section_data[level].subgraph_start_incomplete;
    if incomplete {
        let parent_buf = tfc.section_pbuf[level].clone();
        if !parent_buf.is_empty() {
            writer_put_str(&mut tfc.out, &parent_buf);
        }
        writer_put_str(&mut tfc.out, "</div>\"]\n");
        mmc.section_data[level].subgraph_start_incomplete = false;
    }
}

pub fn mermaid_print_section_header(
    mmc: &mut MermaidContext,
    tfc: &mut MermaidWriter,
    level: usize,
    section: MermaidSection,
    sec_ctx: &MermaidSectionContext<'_>,
) {
    tfc.section_stack[level] = Some(section.clone());
    let parent_section = tfc.parent_section_at(level).cloned();

    if level == 0 {
        let diag_directive = if mmc.diagram_config.diagram_type == AVDiagramType::EntityRelationship {
            INIT_DIRECTIVE_ER
        } else {
            INIT_DIRECTIVE
        };
        let single_line_css = av_strireplace(&mmc.diagram_config.diagram_css, "\n", " ");
        let escaped_css = av_escape(&single_line_css, Some("'\\"), AVEscapeMode::Backslash, AV_ESCAPE_FLAG_STRICT);
        let directive = av_strireplace(diag_directive, "__###__", &escaped_css);

        if mmc.create_html {
            if let Some(token_pos) = av_stristr(&mmc.diagram_config.html_template, "__###__") {
                let bytes = mmc.diagram_config.html_template.as_bytes();
                for &b in &bytes[..token_pos] {
                    writer_w8(&mut tfc.out, b);
                }
            } else {
                return;
            }
        }

        writer_put_str(&mut tfc.out, &directive);
        match mmc.diagram_config.diagram_type {
            AVDiagramType::Graph => {
                writer_put_str(&mut tfc.out, "flowchart LR\n");
                writer_put_str(&mut tfc.out, "  gradient_def@{ shape: text, label: \"<svg xmlns=\\\"http://www.w3.org/2000/svg\\\" width=\\\"1\\\" height=\\\"1\\\"><defs><linearGradient id=\\\"ff-filtergradient\\\" x1=\\\"0%\\\" y1=\\\"0%\\\" x2=\\\"0%\\\" y2=\\\"100%\\\"><stop offset=\\\"0%\\\" style=\\\"stop-color:hsl(0, 0%, 98.6%);     \\\"/><stop offset=\\\"50%\\\" style=\\\"stop-color:hsl(0, 0%, 100%);   \\\"/><stop offset=\\\"100%\\\" style=\\\"stop-color:hsl(0, 0%, 96.5%);     \\\"/></linearGradient><radialGradient id=\\\"ff-radgradient\\\" cx=\\\"50%\\\" cy=\\\"50%\\\" r=\\\"100%\\\" fx=\\\"45%\\\" fy=\\\"40%\\\"><stop offset=\\\"25%\\\" stop-color=\\\"hsl(0, 0%, 100%)\\\" /><stop offset=\\\"100%\\\" stop-color=\\\"hsl(0, 0%, 96%)\\\" /></radialGradient></defs></svg>\" }\n");
            }
            AVDiagramType::EntityRelationship => {
                writer_put_str(&mut tfc.out, "erDiagram\n");
            }
        }
        return;
    }

    if let Some(ps) = parent_section {
        if (ps.flags & AV_TEXTFORMAT_SECTION_FLAG_IS_SUBGRAPH) != 0 && level > 0 {
            mermaid_subgraph_complete_start(mmc, tfc, level - 1);
        }
    }

    mmc.section_data[level] = SectionData::default();

    if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_IS_SUBGRAPH) != 0 {
        tfc.section_pbuf[level].clear();
        writer_put_str(&mut tfc.out, "\n");
        mmc.indent_level += 1;
        if let Some(context_id) = sec_ctx.context_id {
            mm_indent(&mut tfc.out, mmc.indent_level);
            writer_printf(&mut tfc.out, format!("subgraph {context_id}[\"<div class=\\\"ff-{}\\\">", section.name));
        }
        mmc.section_data[level].subgraph_start_incomplete = true;
        set_str(&mut mmc.section_data[level].section_id, sec_ctx.context_id);
    }

    if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_IS_SHAPE) != 0 {
        tfc.section_pbuf[level].clear();
        writer_put_str(&mut tfc.out, "\n");
        mmc.indent_level += 1;
        if let Some(context_id) = sec_ctx.context_id {
            set_str(&mut mmc.section_data[level].section_id, Some(context_id));
            match mmc.diagram_config.diagram_type {
                AVDiagramType::Graph => {
                    if (sec_ctx.context_flags & 1) != 0 {
                        mm_indent(&mut tfc.out, mmc.indent_level);
                        writer_printf(&mut tfc.out, format!("{context_id}@{{ shape: text, label: \""));
                        mmc.section_data[level].current_is_textblock = true;
                    } else if (sec_ctx.context_flags & 2) != 0 {
                        mm_indent(&mut tfc.out, mmc.indent_level);
                        writer_printf(&mut tfc.out, format!("{context_id}([\""));
                        mmc.section_data[level].current_is_stadium = true;
                    } else {
                        mm_indent(&mut tfc.out, mmc.indent_level);
                        writer_printf(&mut tfc.out, format!("{context_id}(\""));
                    }
                }
                AVDiagramType::EntityRelationship => {
                    mm_indent(&mut tfc.out, mmc.indent_level);
                    writer_printf(&mut tfc.out, format!("{context_id} {{\n"));
                }
            }
        }
        set_str(&mut mmc.section_data[level].section_id, sec_ctx.context_id);
    }

    if (section.flags & AV_TEXTFORMAT_SECTION_PRINT_TAGS) != 0 {
        if let Some(context_type) = sec_ctx.context_type {
            writer_printf(&mut tfc.out, format!("<div class=\\\"ff-{} {}\\\">", section.name, context_type));
        } else {
            writer_printf(&mut tfc.out, format!("<div class=\\\"ff-{}\\\">", section.name));
        }
    }

    if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_HAS_LINKS) != 0 {
        tfc.section_pbuf[level].clear();
        mmc.nb_link_captions[level] = 0;
        if let Some(context_type) = sec_ctx.context_type {
            set_str(&mut mmc.section_data[level].section_type, Some(context_type));
        }
    }
}

pub fn mermaid_print_section_footer(mmc: &mut MermaidContext, tfc: &mut MermaidWriter, level: usize) {
    let Some(section) = tfc.section_at(level).cloned() else { return; };
    let buf = tfc.section_pbuf[level].clone();
    let sec_data = mmc.section_data[level].clone();

    if (section.flags & AV_TEXTFORMAT_SECTION_PRINT_TAGS) != 0 {
        writer_put_str(&mut tfc.out, "</div>");
    }

    if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_IS_SHAPE) != 0 {
        match mmc.diagram_config.diagram_type {
            AVDiagramType::Graph => {
                if sec_data.current_is_textblock {
                    writer_printf(&mut tfc.out, format!("\"}}\n"));
                    if let Some(ref section_id) = sec_data.section_id {
                        mm_indent(&mut tfc.out, mmc.indent_level);
                        writer_put_str(&mut tfc.out, "class ");
                        writer_put_str(&mut tfc.out, section_id);
                        writer_put_str(&mut tfc.out, " ff-");
                        writer_put_str(&mut tfc.out, section.name);
                        writer_put_str(&mut tfc.out, "\n");
                    }
                } else if sec_data.current_is_stadium {
                    writer_printf(&mut tfc.out, format!("\"]):::ff-{}\n", section.name));
                } else {
                    writer_printf(&mut tfc.out, format!("\"):::ff-{}\n", section.name));
                }
            }
            AVDiagramType::EntityRelationship => {
                mm_indent(&mut tfc.out, mmc.indent_level);
                writer_put_str(&mut tfc.out, "}\n\n");
            }
        }
        mmc.indent_level -= 1;
    } else if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_IS_SUBGRAPH) != 0 {
        mermaid_subgraph_complete_start(mmc, tfc, level);
        mm_indent(&mut tfc.out, mmc.indent_level);
        writer_put_str(&mut tfc.out, "end\n");
        if let Some(ref section_id) = sec_data.section_id {
            mm_indent(&mut tfc.out, mmc.indent_level);
            writer_put_str(&mut tfc.out, "class ");
            writer_put_str(&mut tfc.out, section_id);
            writer_put_str(&mut tfc.out, " ff-");
            writer_put_str(&mut tfc.out, section.name);
            writer_put_str(&mut tfc.out, "\n");
        }
        mmc.indent_level -= 1;
    }

    if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_HAS_LINKS) != 0 {
        if let (Some(src), Some(dest)) = (&sec_data.src_id, &sec_data.dest_id) {
            if !has_link_pair(mmc, src, dest) {
                match mmc.diagram_config.diagram_type {
                    AVDiagramType::Graph => {
                        if let Some(ref st) = sec_data.section_type {
                            if mmc.enable_link_colors {
                                let _ = write!(mmc.link_buf, "\n  {src} {st}-{src}-{dest}@==");
                            } else {
                                let _ = write!(mmc.link_buf, "\n  {src} ==");
                            }
                        } else {
                            let _ = write!(mmc.link_buf, "\n  {src} ==");
                        }
                        if !buf.is_empty() {
                            let _ = write!(mmc.link_buf, " \"{}", buf);
                            for _ in 0..mmc.nb_link_captions[level] {
                                let _ = write!(mmc.link_buf, "<br>&nbsp;");
                            }
                            let _ = write!(mmc.link_buf, "\" ==");
                        }
                        let _ = write!(mmc.link_buf, "> {dest}");
                    }
                    AVDiagramType::EntityRelationship => {
                        let _ = write!(mmc.link_buf, "\n  {src}");
                        let rel = match sec_data.link_type {
                            AVTextFormatLinkType::OneToMany => " ||--o{ ",
                            AVTextFormatLinkType::ManyToOne => " }o--|| ",
                            AVTextFormatLinkType::OneToOne => " ||--|| ",
                            AVTextFormatLinkType::ManyToMany => " }o--o{ ",
                            AVTextFormatLinkType::SrcDest => " ||--|| ",
                        };
                        let _ = write!(mmc.link_buf, "{rel}{dest} : \"\"");
                    }
                }
            }
        }
    }

    if level == 0 {
        writer_put_str(&mut tfc.out, "\n");
        if mmc.create_html {
            if let Some(token_pos) = av_stristr(&mmc.diagram_config.html_template, "__###__") {
                let rest = &mmc.diagram_config.html_template[token_pos + "__###__".len()..];
                writer_put_str(&mut tfc.out, rest);
            }
        }
    }

    if level == 1 {
        if !mmc.link_buf.is_empty() {
            writer_put_str(&mut tfc.out, &mmc.link_buf);
            mmc.link_buf.clear();
        }
        writer_put_str(&mut tfc.out, "\n");
    }
}

pub fn mermaid_print_value(
    mmc: &mut MermaidContext,
    tfc: &mut MermaidWriter,
    level: usize,
    key: &str,
    str_val: Option<&str>,
    num: i64,
    is_int: bool,
) {
    let Some(section) = tfc.section_at(level).cloned() else { return; };
    let sec_data = mmc.section_data[level].clone();
    let mut exit = false;

    if let Some(id_key) = section.id_key {
        if id_key == key {
            set_str(&mut mmc.section_data[level].section_id, str_val);
            exit = true;
        }
    }
    if let Some(dest_id_key) = section.dest_id_key {
        if dest_id_key == key {
            set_str(&mut mmc.section_data[level].dest_id, str_val);
            exit = true;
        }
    }
    if let Some(src_id_key) = section.src_id_key {
        if src_id_key == key {
            set_str(&mut mmc.section_data[level].src_id, str_val);
            exit = true;
        }
    }
    if let Some(linktype_key) = section.linktype_key {
        if linktype_key == key {
            mmc.section_data[level].link_type = AVTextFormatLinkType::from_i64(num);
            exit = true;
        }
    }
    if exit {
        return;
    }

    if ((section.flags & (AV_TEXTFORMAT_SECTION_FLAG_IS_SHAPE | AV_TEXTFORMAT_SECTION_PRINT_TAGS)) != 0)
        || ((section.flags & AV_TEXTFORMAT_SECTION_FLAG_IS_SUBGRAPH) != 0
            && sec_data.subgraph_start_incomplete)
    {
        match mmc.diagram_config.diagram_type {
            AVDiagramType::Graph => {
                if is_int {
                    writer_printf(
                        &mut tfc.out,
                        format!("<span class=\"{key}\">{key}: {num}</span>"),
                    );
                } else if let Some(s) = str_val {
                    let tmp = av_strireplace(s, "\"", "'");
                    writer_printf(&mut tfc.out, format!("<span class=\"{key}\">{tmp}</span>"));
                }
            }
            AVDiagramType::EntityRelationship => {
                if !is_int {
                    if let Some(s) = str_val {
                        if key.starts_with('_') {
                            return;
                        }
                        let col_type = if sec_data.section_id.as_deref() == Some(s) {
                            "PK"
                        } else if sec_data.dest_id.as_deref() == Some(s) {
                            "FK"
                        } else if sec_data.src_id.as_deref() == Some(s) {
                            "FK"
                        } else {
                            ""
                        };
                        mm_indent(&mut tfc.out, mmc.indent_level);
                        writer_printf(&mut tfc.out, format!("    {key} {s} {col_type}\n"));
                    }
                }
            }
        }
    } else if (section.flags & AV_TEXTFORMAT_SECTION_FLAG_HAS_LINKS) != 0 {
        let buf = &mut tfc.section_pbuf[level];
        if !buf.is_empty() {
            buf.push_str("<br>");
        }
        if is_int {
            let _ = write!(buf, "<span>{key}: {num}</span>");
        } else if let Some(s) = str_val {
            let _ = write!(buf, "<span>{s}</span>");
        }
        mmc.nb_link_captions[level] += 1;
    }
}

pub fn mermaid_print_str(mmc: &mut MermaidContext, tfc: &mut MermaidWriter, level: usize, key: &str, value: &str) {
    mermaid_print_value(mmc, tfc, level, key, Some(value), 0, false);
}

pub fn mermaid_print_int(mmc: &mut MermaidContext, tfc: &mut MermaidWriter, level: usize, key: &str, value: i64) {
    mermaid_print_value(mmc, tfc, level, key, None, value, true);
}

/// Formatter descriptor (maps AVTextFormatter).
#[derive(Clone, Copy, Debug)]
pub struct MermaidFormatterDesc {
    pub name: &'static str,
    pub flags: i32,
    pub is_html: bool,
}

pub const AVTEXTFORMATTER_MERMAID: MermaidFormatterDesc = MermaidFormatterDesc {
    name: "mermaid",
    flags: AV_TEXTFORMAT_FLAG_IS_DIAGRAM_FORMATTER,
    is_html: false,
};

pub const AVTEXTFORMATTER_MERMAIDHTML: MermaidFormatterDesc = MermaidFormatterDesc {
    name: "mermaidhtml",
    flags: AV_TEXTFORMAT_FLAG_IS_DIAGRAM_FORMATTER,
    is_html: true,
};

pub fn mermaid_formatter_by_name(name: &str) -> Option<MermaidFormatterDesc> {
    match name {
        "mermaid" => Some(AVTEXTFORMATTER_MERMAID),
        "mermaidhtml" => Some(AVTEXTFORMATTER_MERMAIDHTML),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatter_descriptors_match_upstream() {
        assert_eq!(AVTEXTFORMATTER_MERMAID.name, "mermaid");
        assert_eq!(AVTEXTFORMATTER_MERMAIDHTML.name, "mermaidhtml");
        assert_eq!(AVTEXTFORMATTER_MERMAID.flags, AV_TEXTFORMAT_FLAG_IS_DIAGRAM_FORMATTER);
        assert_eq!(AVTEXTFORMATTER_MERMAIDHTML.flags, AV_TEXTFORMAT_FLAG_IS_DIAGRAM_FORMATTER);
        assert!(!AVTEXTFORMATTER_MERMAID.is_html);
        assert!(AVTEXTFORMATTER_MERMAIDHTML.is_html);
        assert!(mermaid_formatter_by_name("mermaid").is_some());
        assert!(mermaid_formatter_by_name("mermaidhtml").is_some());
        assert!(mermaid_formatter_by_name("json").is_none());
    }

    #[test]
    fn init_directives_and_er_css_present() {
        assert!(INIT_DIRECTIVE.contains("\"theme\": \"base\""));
        assert!(INIT_DIRECTIVE.contains("flowchart"));
        assert!(INIT_DIRECTIVE.contains("__###__"));
        assert!(INIT_DIRECTIVE_ER.contains("erDiagram") == false); // directive is init block, erDiagram is written later
        assert!(INIT_DIRECTIVE_ER.contains("\"layout\": \"elk\""));
        assert!(INIT_DIRECTIVE_ER.contains("\"er\": {"));
        assert!(THEME_CSS_ER.contains(".root"));
        assert!(THEME_CSS_ER.contains(".relationshipLine"));
    }

    #[test]
    fn init_uninit_and_defaults() {
        let mut c = MermaidContext::default();
        assert!(c.enable_link_colors);
        assert!(!c.create_html);
        c.mermaid_init();
        assert!(c.link_buf.is_empty());
        c.mermaid_init_html();
        assert!(c.create_html);
        c.link_dict.insert("a--b".into(), "a--b".into());
        c.mermaid_uninit();
        assert!(c.link_dict.is_empty());
        assert!(c.link_buf.is_empty());
    }

    #[test]
    fn diagram_init_sets_config() {
        let mut c = MermaidContext::default();
        av_diagram_init(&mut c, AVDiagramConfig {
            diagram_type: AVDiagramType::EntityRelationship,
            diagram_css: ".x{}".into(),
            html_template: "<html>__###__</html>".into(),
        });
        assert_eq!(c.diagram_config.diagram_type, AVDiagramType::EntityRelationship);
        assert_eq!(c.diagram_config.diagram_css, ".x{}");
    }

    #[test]
    fn link_pair_dedup() {
        let mut c = MermaidContext::default();
        assert!(!has_link_pair(&mut c, "a", "b"));
        assert!(has_link_pair(&mut c, "a", "b"));
        assert!(!has_link_pair(&mut c, "b", "a"));
    }

    #[test]
    fn strireplace_case_insensitive() {
        assert_eq!(av_strireplace("Hello\nWorld", "\n", " "), "Hello World");
        assert_eq!(av_strireplace("aBcAbC", "abc", "x"), "xx");
    }

    #[test]
    fn header_emits_flowchart_and_gradient() {
        let mut mmc = MermaidContext::default();
        av_diagram_init(&mut mmc, AVDiagramConfig {
            diagram_type: AVDiagramType::Graph,
            diagram_css: ".x { color: red; }".into(),
            html_template: String::new(),
        });
        let mut w = MermaidWriter::new();
        let sec = MermaidSection { name: "root", flags: 0, ..Default::default() };
        mermaid_print_section_header(&mut mmc, &mut w, 0, sec, &MermaidSectionContext::default());
        assert!(w.out.starts_with("%%{init: {"));
        assert!(w.out.contains("flowchart LR\n"));
        assert!(w.out.contains("gradient_def@{ shape: text"));
        assert!(w.out.contains("ff-filtergradient"));
        // CSS newlines should be replaced with spaces
        assert!(w.out.contains(".x { color: red; }"));
    }
}

