//! `dash` — Dynamic Adaptive Streaming over HTTP demuxer.
//!
//! Literal clean-room Rust port of `libavformat/dashdec.c` (FFmpeg
//! release/9.1): [`DashDemuxer::probe`] (`dash_probe`), the MPD manifest
//! parser (`parse_manifest` and friends), the SegmentTimeline / SegmentList
//! / SegmentTemplate segment selection (`calc_cur_seg_no`,
//! `calc_max_seg_no`, `get_current_fragment`, ...), the per-representation
//! nested demuxer (`open_demux_for_component`, `reopen_demux_for_component`,
//! `read_data`, `seek_data`), `dash_read_header`, `dash_read_packet`,
//! `dash_seek`, `dash_read_seek` and `dash_close`.
//!
//! The demuxer reads an MPD (XML) manifest from its own AVIO, then opens the
//! media fragments (init section + media segments) itself and splices the
//! packets of the per-representation nested demuxers onto one timeline.
//!
//! # Rust model / documented limits
//!
//! * **XML**: the C file uses libxml2. This port carries a small self-contained
//!   XML DOM parser (`xml` module) reproducing exactly the operations
//!   `dashdec.c` performs: `xmlReadMemory` (a well-formedness-strict subset:
//!   elements, attributes, text, CDATA, the five predefined entities and
//!   numeric character references; comments/PIs/DOCTYPE are skipped, `xmlns`
//!   declarations are dropped and element/attribute prefixes are stripped,
//!   matching libxml2's SAX2 `node->name` local-name semantics). Undefined
//!   entities and mismatched tags are fatal (`AVERROR_INVALIDDATA`), as
//!   `xmlReadMemory(..., 0)` returning NULL. Entity content is stored
//!   verbatim by `xmlNodeSetContent` (no re-parsing), which reproduces the
//!   upstream multi-escaping quirk of `resolve_content_path` across
//!   representations. `xmlNodeGetContent` concatenates descendant text.
//!   `xmlCopyNode`/`xmlFreeNode` are arena operations; the MPD BaseURL copy
//!   lives in the same arena as the document and is dropped with it.
//! * **Nested demuxer registry**: FFmpeg probes the fragment bytes against the
//!   full demuxer registry. This crate only knows its own demuxers, so the
//!   fragment format is probed against [`SUB_DEMUXERS`] (a local set of
//!   probe-able demuxers from this crate: `yuv4mpegpipe`, `gif`, `ico`, `adx`,
//!   `tak`, `vqf`, `wsd`, `siff`, `smjpeg`, `msf`, `pvf`, `rso`, `sox`, `ast`,
//!   `aea`, `filmstrip`). A DASH manifest whose fragments are in a format
//!   outside that set (e.g. `mp4`, `webm`, `ts`) fails with
//!   `AVERROR_DEMUXER_NOT_FOUND` at `reopen_demux_for_component`.
//! * **Protocols**: only `file:` and the Rust-side `mem:` (hex) protocol can be
//!   opened (the local URL layer has no network). `open_url` keeps the
//!   upstream protocol/extension validation (`allowed_extensions`); http(s)
//!   URLs pass validation but cannot be opened. `av_opt_get(in, "location")`
//!   is not modelled: `c->base_url` is always the manifest URL (no redirect
//!   tracking). `ffio_copy_url_options` is skipped (the manifest AVIO is a
//!   `dyn AvioRead` without the local `url_opts` table), so `c->avio_opts`
//!   starts empty.
//! * **AVIO buffering**: the component AVIO (`pls->pb`) is a real
//!   [`AVIOContext`] (32 KiB buffer, `read_data`/`seek_data` callbacks,
//!   `seekable = 0`), so probe rewind (`ffio_rewind_with_probe_data`),
//!   `avio_seek`/`avio_tell`/`avio_feof` and short-read semantics are the
//!   ported ones. The opaque payload is [`PlsRef`] (the representation state
//!   plus the shared [`DashCtx`]); the callbacks are plain `fn` items, so no
//!   `unsafe`/raw pointers are needed. The representation runtime (nested
//!   `AVFormatContext`, demuxer and `AVIOContext`) lives in [`Comp`] *outside*
//!   the `RefCell` so the nested demuxer call and the read callback never
//!   double-borrow. `DashDemuxer` is therefore `!Send` (the C original is
//!   single-threaded).
//! * **Interrupt callback**: `ff_check_interrupt` is modelled as a constant 0
//!   (the local `AVFormatContext` has no `interrupt_callback`); the
//!   `AVERROR_EXIT` paths are kept but unreachable.
//! * **Stream info**: `avformat_find_stream_info` is modelled by
//!   [`AVFormatContext::deduce_timing`] (only called when `n_fragments`, as
//!   upstream). `probesize`/`max_analyze_duration` are not carried by the
//!   local context; the probe uses `max_probe_size = 0` (PROBE_BUF_MAX).
//!   `FFStream.need_parsing` and the LCEVC stream-group copying are not
//!   modelled (no local counterpart); `nested_io_open` (external file opens
//!   from a fragment) is not modelled.
//! * **cenc**: `cenc_decryption_key`/`cenc_decryption_keys` are stored as
//!   options but the `decryption_key`/`decryption_keys` fragment options are
//!   not forwarded (no cenc support in the local demuxers).
//! * **Seeking**: the local `InputFormat::read_seek` passes only the timestamp
//!   (first stream time base) and a `by_bytes` flag; `dash_read_seek` is
//!   adapted with `stream_index = 0` and `flags = by_bytes ? AVSEEK_FLAG_BYTE
//!   : 0` (the `AVSEEK_FLAG_BACKWARD` bit is not carried, so `AV_ROUND_UP`
//!   is always used).
//! * `strtoll`/`atoi` use [`c_strtol`] (host `c_long` width) and a saturating
//!   `i32` parse; POSIX errno values use the asm-generic table (workspace
//!   convention).
//! * `av_log` diagnostics are not emitted (no log context).
//! * Allocation-failure (`AVERROR(ENOMEM)`) paths are unreachable with Rust
//!   `Vec`s/`String`s.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    clippy::unnecessary_map_or,
    clippy::manual_midpoint,
    clippy::trivially_copy_pass_by_ref,
    clippy::default_constructed_unit_structs,
    clippy::unnecessary_cast,
    clippy::needless_range_loop,
    clippy::struct_field_names,
    clippy::fn_params_excessive_bools,
    unused_assignments,
    dead_code
)]

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::avcodec_parameters_copy;
use rustmpeg_format_core::avformat::{
    av_new_program, av_program_add_stream_index, avpriv_set_pts_info,
};
use rustmpeg_format_core::avio::{AvioRead, FileIo, MemoryIo, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::aviobuf::{AVIOContext, ReadPacketFn, SeekFn};
use rustmpeg_format_core::context::{
    AV_TIME_BASE, AVFormatContext, AVStream, InputFormat, probe_score,
};
use rustmpeg_format_core::format::{
    ProbeData, ProbeInputFormat, av_match_ext, av_probe_input_buffer2,
};
use rustmpeg_util::error::{
    AVERROR_DEMUXER_NOT_FOUND, AVERROR_EOF, AVERROR_EXIT, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, fferrtag,
};
use rustmpeg_util::mathematics::{av_rescale, av_rescale_rnd, AvRounding};
use rustmpeg_util::opt::{
    AVDictionary, av_dict_copy, av_dict_set, av_dict_set_int, av_parse_video_rate, c_strtol,
};
use rustmpeg_util::parseutils::{Tm, av_timegm};
use rustmpeg_util::{
    AVPacket, AVRational, av_clip64, av_gettime, av_strcasecmp, av_stristr, av_strireplace,
};

use crate::adx::AdxDemuxer;
use crate::aea::AeaDemuxer;
use crate::ast::AstDemuxer;
use crate::filmstrip::FilmstripDemuxer;
use crate::gif::GifDemuxer;
use crate::ico::IcoDemuxer;
use crate::msf::MsfDemuxer;
use crate::pvf::PvfDemuxer;
use crate::rso::RsoDemuxer;
use crate::siff::SiffDemuxer;
use crate::smjpeg::SmjpegDemuxer;
use crate::sox::SoxDemuxer;
use crate::tak::TakDemuxer;
use crate::vqf::VqfDemuxer;
use crate::wsd::WsdDemuxer;
use crate::yuv4mpeg::Yuv4mpegDemuxer;

// ---------------------------------------------------------------------------
// Constants (dashdec.c)
// ---------------------------------------------------------------------------

/// `INITIAL_BUFFER_SIZE`.
const INITIAL_BUFFER_SIZE: i32 = 32768;
/// `MAX_TIMELINE_SEGMENTS`.
const MAX_TIMELINE_SEGMENTS: i64 = 1 << 24;
/// `MAX_URL_SIZE` (libavformat/avio.h).
const MAX_URL_SIZE: i32 = 4096;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// POSIX errno values (asm-generic table, workspace convention).
const EPERM: i32 = 1;
const EINVAL: i32 = 22;
const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;
const ERANGE: i32 = 34;
const EAGAIN: i32 = 11;

const AVERROR_EPERM: i32 = -EPERM;
const AVERROR_EINVAL: i32 = -EINVAL;
const AVERROR_ENOMEM: i32 = -ENOMEM;
const AVERROR_ENOSYS: i32 = -ENOSYS;
const AVERROR_ERANGE: i32 = -ERANGE;
const AVERROR_EAGAIN: i32 = -EAGAIN;

/// `FFERROR_REDO` (libavformat/internal.h).
const FFERROR_REDO: i32 = fferrtag(b'R', b'E', b'D', b'O');

/// `AVFMT_FLAG_CUSTOM_IO` / `AVFMT_NO_BYTE_SEEK`.
const AVFMT_FLAG_CUSTOM_IO: i32 = 0x0080;
const AVFMT_NO_BYTE_SEEK: i32 = 0x8000;

/// `AVSEEK_FLAG_*` (avio.h).
const AVSEEK_FLAG_ANY_: i32 = 4;

/// `AV_ROUND_*` (mathematics.h).
const AV_ROUND_DOWN: AvRounding = AvRounding::Down;
const AV_ROUND_UP: AvRounding = AvRounding::Up;

/// `AV_OPT_SEARCH_CHILDREN` (opt.h).
const AV_OPT_SEARCH_CHILDREN: i32 = 1 << 12;

// ---------------------------------------------------------------------------
// Minimal XML DOM (libxml2-compatible subset)
// ---------------------------------------------------------------------------

/// `enum xmlNodeType` values used here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
enum XmlNodeType {
    /// `XML_ELEMENT_NODE`.
    #[default]
    Element = 1,
    /// `XML_TEXT_NODE`.
    Text = 3,
    /// `XML_CDATA_SECTION_NODE`.
    CData = 4,
}

/// `xmlAttr` (a name/value pair, in document order).
#[derive(Debug, Clone, Default)]
struct XmlAttr {
    name: String,
    value: String,
}

/// `xmlNode` (arena element). `parent` links siblings; `children` holds the
/// element/text/CDATA children in document order.
#[derive(Debug, Clone, Default)]
struct XmlNode {
    node_type: XmlNodeType,
    /// Element local name (prefix stripped) or empty for text/CDATA.
    name: String,
    /// Element attributes (document order, `xmlns` dropped, prefixes stripped).
    attrs: Vec<XmlAttr>,
    /// Child node indices.
    children: Vec<usize>,
    /// Parent node index (arena root has none).
    parent: Option<usize>,
    /// Text/CDATA content.
    content: String,
}

/// `xmlDoc` arena.
#[derive(Debug, Clone, Default)]
struct XmlDoc {
    nodes: Vec<XmlNode>,
    /// `xmlDocGetRootElement`.
    root: Option<usize>,
}

impl XmlDoc {
    fn new_node(&mut self, node: XmlNode) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// `xmlFirstElementChild`.
    fn xml_first_element_child(&self, node: usize) -> Option<usize> {
        self.nodes[node]
            .children
            .iter()
            .copied()
            .find(|&c| self.nodes[c].node_type == XmlNodeType::Element)
    }

    /// `xmlNextElementSibling`.
    fn xml_next_element_sibling(&self, node: usize) -> Option<usize> {
        let parent = self.nodes[node].parent?;
        let siblings = &self.nodes[parent].children;
        let pos = siblings.iter().position(|&c| c == node)?;
        siblings[pos + 1..]
            .iter()
            .copied()
            .find(|&c| self.nodes[c].node_type == XmlNodeType::Element)
    }

    /// `xmlGetProp` (case-sensitive attribute name match, first wins).
    fn xml_get_prop(&self, node: usize, name: &str) -> Option<String> {
        self.nodes[node]
            .attrs
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.value.clone())
    }

    /// `xmlNodeGetContent`: text/CDATA content verbatim; element content is
    /// the concatenation of all descendant text/CDATA.
    fn xml_node_get_content(&self, node: usize) -> Option<String> {
        let n = &self.nodes[node];
        match n.node_type {
            XmlNodeType::Text | XmlNodeType::CData => Some(n.content.clone()),
            XmlNodeType::Element => {
                let mut out = String::new();
                self.collect_text(node, &mut out);
                Some(out)
            }
        }
    }

    fn collect_text(&self, node: usize, out: &mut String) {
        for &c in &self.nodes[node].children {
            match self.nodes[c].node_type {
                XmlNodeType::Text | XmlNodeType::CData => out.push_str(&self.nodes[c].content),
                XmlNodeType::Element => self.collect_text(c, out),
            }
        }
    }

    /// `xmlNodeSetContent`: replace the children with a single text node whose
    /// content is the string verbatim (no entity re-parsing).
    fn xml_node_set_content(&mut self, node: usize, content: &str) {
        let old_children = std::mem::take(&mut self.nodes[node].children);
        for c in old_children {
            self.nodes[c].parent = None;
        }
        let text = XmlNode {
            node_type: XmlNodeType::Text,
            name: String::new(),
            attrs: Vec::new(),
            children: Vec::new(),
            parent: Some(node),
            content: content.to_string(),
        };
        let text_id = self.new_node(text);
        self.nodes[node].children.push(text_id);
    }

    /// `xmlCopyNode(node, 1)`: deep copy into the same arena; returns the copy
    /// root index.
    fn xml_copy_node(&mut self, node: usize) -> usize {
        let src = self.nodes[node].clone();
        let copy_id = self.new_node(XmlNode {
            node_type: src.node_type,
            name: src.name.clone(),
            attrs: src.attrs.clone(),
            children: Vec::new(),
            parent: None,
            content: src.content.clone(),
        });
        let children = src.children.clone();
        for c in children {
            let child_copy = self.xml_copy_node(c);
            self.nodes[child_copy].parent = Some(copy_id);
            self.nodes[copy_id].children.push(child_copy);
        }
        copy_id
    }

    /// `xmlNewNode(NULL, name)`.
    fn xml_new_node(&mut self, name: &str) -> usize {
        self.new_node(XmlNode {
            node_type: XmlNodeType::Element,
            name: name.to_string(),
            attrs: Vec::new(),
            children: Vec::new(),
            parent: None,
            content: String::new(),
        })
    }
}

/// `xmlEncodeSpecialChars(NULL, string)`: escape `<`, `>`, `&`, `"`, `'` and
/// `\r` (as `&#13;`).
fn xml_encode_special_chars(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\r' => out.push_str("&#13;"),
            _ => out.push(c),
        }
    }
    out
}

/// Decode the five predefined XML entities and numeric character references.
/// Returns `None` for an undefined entity (a well-formedness error).
fn xml_decode_entities(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            let semi = bytes[i..].iter().position(|&b| b == b';')?;
            let ent = &s[i + 1..i + semi];
            let ch = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => {
                    if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                    } else if let Some(dec) = ent.strip_prefix('#') {
                        dec.parse::<u32>().ok().and_then(char::from_u32)
                    } else {
                        None
                    }
                }
            }?;
            out.push(ch);
            i += semi + 1;
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Some(out)
}

/// `xmlReadMemory(buf, len, url, NULL, 0)` (well-formedness-strict subset).
/// Returns the document arena or `AVERROR_INVALIDDATA`.
fn xml_read_memory(src: &[u8]) -> Result<XmlDoc, i32> {
    eprintln!("DBG xml_read_memory: len={}", src.len());
    let mut p = XmlParser {
        doc: XmlDoc::default(),
        src,
        pos: 0,
    };
    p.parse()?;
    eprintln!("DBG xml_read_memory: parse ok, nodes={}", p.doc.nodes.len());
    Ok(p.doc)
}

struct XmlParser<'a> {
    doc: XmlDoc,
    src: &'a [u8],
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.src[self.pos..].starts_with(pat)
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn skip_bom(&mut self) {
        if self.starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.pos += 3;
        }
    }

    /// Skip `<? ... ?>`, `<!-- ... -->` and `<!DOCTYPE ...>` (with internal
    /// subset). Returns true if something was skipped.
    fn skip_misc(&mut self) -> Result<bool, i32> {
        loop {
            self.skip_ws();
            if self.starts_with(b"<?") {
                // processing instruction
                let rest = &self.src[self.pos + 2..];
                let end = find_subslice(rest, b"?>").ok_or(AVERROR_INVALIDDATA)?;
                self.pos += 2 + end + 2;
            } else if self.starts_with(b"<!--") {
                let rest = &self.src[self.pos + 4..];
                let end = find_subslice(rest, b"-->").ok_or(AVERROR_INVALIDDATA)?;
                self.pos += 4 + end + 3;
            } else if self.starts_with(b"<!DOCTYPE") {
                self.pos += 9;
                // optional internal subset
                let mut depth = 0i32;
                loop {
                    let c = self.peek().ok_or(AVERROR_INVALIDDATA)?;
                    self.pos += 1;
                    match c {
                        b'[' => depth += 1,
                        b']' => depth -= 1,
                        b'>' if depth <= 0 => break,
                        _ => {}
                    }
                }
            } else {
                return Ok(false);
            }
        }
    }

    fn parse(&mut self) -> Result<(), i32> {
        self.skip_bom();
        self.skip_misc()?;
        if self.peek() != Some(b'<') {
            return Err(AVERROR_INVALIDDATA);
        }
        let root = self.parse_element(None)?;
        self.doc.root = Some(root);
        // epilog: only misc allowed
        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                break;
            }
            if !self.skip_misc()? {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    /// Parse one element (and its subtree). `parent` is the arena parent.
    fn parse_element(&mut self, parent: Option<usize>) -> Result<usize, i32> {
        // self.src[self.pos] == b'<'
        self.pos += 1;
        let name = self.parse_name()?;
        let local = strip_prefix(&name);
        let mut attrs: Vec<XmlAttr> = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'>') => {
                    self.pos += 1;
                    break;
                }
                Some(b'/') => {
                    self.pos += 1;
                    if self.peek() != Some(b'>') {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.pos += 1;
                    let id = self.doc.new_node(XmlNode {
                        node_type: XmlNodeType::Element,
                        name: local,
                        attrs,
                        children: Vec::new(),
                        parent,
                        content: String::new(),
                    });
                    if let Some(p) = parent {
                        self.doc.nodes[p].children.push(id);
                    }
                    return Ok(id);
                }
                Some(_) => {
                    let aname = self.parse_name()?;
                    self.skip_ws();
                    if self.peek() != Some(b'=') {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.pos += 1;
                    self.skip_ws();
                    let quote = self.peek().ok_or(AVERROR_INVALIDDATA)?;
                    if quote != b'"' && quote != b'\'' {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.pos += 1;
                    let start = self.pos;
                    while self.peek().is_some_and(|b| b != quote) {
                        self.pos += 1;
                    }
                    if self.peek() != Some(quote) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let raw = std::str::from_utf8(&self.src[start..self.pos])
                        .map_err(|_| AVERROR_INVALIDDATA)?;
                    let value = xml_decode_entities(raw).ok_or(AVERROR_INVALIDDATA)?;
                    self.pos += 1;
                    // xmlns declarations are namespace decls in libxml2, not
                    // regular attributes; drop them.
                    if aname == "xmlns" || aname.starts_with("xmlns:") {
                        continue;
                    }
                    attrs.push(XmlAttr {
                        name: strip_prefix(&aname),
                        value,
                    });
                }
                None => return Err(AVERROR_INVALIDDATA),
            }
        }
        let id = self.doc.new_node(XmlNode {
            node_type: XmlNodeType::Element,
            name: local,
            attrs,
            children: Vec::new(),
            parent,
            content: String::new(),
        });
        if let Some(p) = parent {
            self.doc.nodes[p].children.push(id);
        }
        // children
        loop {
            if self.peek().is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.starts_with(b"</") {
                self.pos += 2;
                let close = self.parse_name()?;
                if strip_prefix(&close) != self.doc.nodes[id].name {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.skip_ws();
                if self.peek() != Some(b'>') {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.pos += 1;
                return Ok(id);
            } else if self.starts_with(b"<!--") {
                let rest = &self.src[self.pos + 4..];
                let end = find_subslice(rest, b"-->").ok_or(AVERROR_INVALIDDATA)?;
                self.pos += 4 + end + 3;
            } else if self.starts_with(b"<![CDATA[") {
                self.pos += 9;
                let rest = &self.src[self.pos..];
                let end = find_subslice(rest, b"]]>").ok_or(AVERROR_INVALIDDATA)?;
                let raw = std::str::from_utf8(&self.src[self.pos..self.pos + end])
                    .map_err(|_| AVERROR_INVALIDDATA)?;
                let text = XmlNode {
                    node_type: XmlNodeType::CData,
                    name: String::new(),
                    attrs: Vec::new(),
                    children: Vec::new(),
                    parent: Some(id),
                    content: raw.to_string(),
                };
                let tid = self.doc.new_node(text);
                self.doc.nodes[id].children.push(tid);
                self.pos += end + 3;
            } else if self.starts_with(b"<?") {
                let rest = &self.src[self.pos + 2..];
                let end = find_subslice(rest, b"?>").ok_or(AVERROR_INVALIDDATA)?;
                self.pos += 2 + end + 2;
            } else if self.peek() == Some(b'<') {
                let child = self.parse_element(Some(id))?;
                self.doc.nodes[id].children.push(child);
            } else {
                // text run
                let start = self.pos;
                while self.peek().is_some_and(|b| b != b'<') {
                    self.pos += 1;
                }
                let raw = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| AVERROR_INVALIDDATA)?;
                let text = xml_decode_entities(raw).ok_or(AVERROR_INVALIDDATA)?;
                let text_node = XmlNode {
                    node_type: XmlNodeType::Text,
                    name: String::new(),
                    attrs: Vec::new(),
                    children: Vec::new(),
                    parent: Some(id),
                    content: text,
                };
                let tid = self.doc.new_node(text_node);
                self.doc.nodes[id].children.push(tid);
            }
        }
    }

    fn parse_name(&mut self) -> Result<String, i32> {
        let start = self.pos;
        while self.peek().is_some_and(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':' | 0x80..=0xff)
        }) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(AVERROR_INVALIDDATA);
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .map(str::to_string)
            .map_err(|_| AVERROR_INVALIDDATA)
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

/// Strip a namespace prefix (`prefix:local` -> `local`), libxml2 SAX2 style.
fn strip_prefix(name: &str) -> String {
    match name.rfind(':') {
        Some(i) => name[i + 1..].to_string(),
        None => name.to_string(),
    }
}

// ---------------------------------------------------------------------------
// URL helpers (ff_url_decompose / ff_make_absolute_url2), ported from the
// concatdec.c port (libavformat/url.c). Self-contained copy.
// ---------------------------------------------------------------------------

/// `URLComponents` (libavformat/url.h) as byte offsets into the URL.
#[derive(Debug, Clone, Copy)]
struct UrlComponents {
    url: usize,
    scheme: usize,
    authority: usize,
    userinfo: usize,
    host: usize,
    port: usize,
    path: usize,
    query: usize,
    fragment: usize,
    end: usize,
}

impl UrlComponents {
    fn scheme_end(&self) -> usize {
        self.authority
    }
    fn authority_end(&self) -> usize {
        self.userinfo
    }
    fn authority_full_end(&self) -> usize {
        self.path
    }
    fn path_end(&self) -> usize {
        self.query
    }
    fn query_end(&self) -> usize {
        self.fragment
    }
    fn fragment_end(&self) -> usize {
        self.end
    }
    fn have_scheme(&self) -> bool {
        self.scheme_end() > self.scheme
    }
    fn have_authority(&self) -> bool {
        self.authority_end() > self.authority
    }
    fn have_path(&self) -> bool {
        self.path_end() > self.path
    }
    fn have_query(&self) -> bool {
        self.query_end() > self.query
    }
    fn have_fragment(&self) -> bool {
        self.fragment_end() > self.fragment
    }
}

/// `find_delim()`: first offset in `[cur, end)` whose byte is in `delim`.
fn find_delim(delim: &[u8], cur: usize, end: usize, url: &[u8]) -> usize {
    let mut c = cur;
    while c < end && !delim.contains(&url[c]) {
        c += 1;
    }
    c
}

/// `ff_url_decompose()` (libavformat/url.c).
fn ff_url_decompose(url: &[u8], end: Option<usize>) -> Result<UrlComponents, i32> {
    let end = end.unwrap_or(url.len());
    let mut uc = UrlComponents {
        url: 0,
        scheme: 0,
        authority: 0,
        userinfo: 0,
        host: 0,
        port: 0,
        path: 0,
        query: 0,
        fragment: 0,
        end,
    };
    let mut cur = 0usize;

    /* scheme */
    uc.scheme = cur;
    let p = find_delim(b":/?#", cur, end, url);
    if p < end && url[p] == b':' {
        cur = p + 1;
    }

    /* authority */
    uc.authority = cur;
    if end - cur >= 2 && url[cur] == b'/' && url[cur + 1] == b'/' {
        cur += 2;
        let aend = find_delim(b"/?#", cur, end, url);

        /* userinfo */
        uc.userinfo = cur;
        let p = find_delim(b"@", cur, aend, url);
        if p < aend && url[p] == b'@' {
            cur = p + 1;
        }

        /* host */
        uc.host = cur;
        if cur < end && url[cur] == b'[' {
            let p = find_delim(b"]", cur, aend, url);
            if p >= aend || url[p] != b']' {
                return Err(AVERROR_EINVAL);
            }
            if p + 1 < aend && url[p + 1] != b':' {
                return Err(AVERROR_EINVAL);
            }
            cur = p + 1;
        } else {
            cur = find_delim(b":", cur, aend, url);
        }

        /* port */
        uc.port = cur;
        cur = aend;
    } else {
        uc.userinfo = cur;
        uc.host = cur;
        uc.port = cur;
    }

    /* path */
    uc.path = cur;
    cur = find_delim(b"?#", cur, end, url);

    /* query */
    uc.query = cur;
    if cur < end && url[cur] == b'?' {
        cur = find_delim(b"#", cur, end, url);
    }

    /* fragment */
    uc.fragment = cur;

    uc.end = end;
    Ok(uc)
}

/// `is_fq_dos_path()` (libavformat/url.c).
fn is_fq_dos_path(path: &[u8]) -> bool {
    let b = |i: usize| path.get(i).copied().unwrap_or(0);
    if b(0).is_ascii_alphabetic() && b(1) == b':' && (b(2) == b'/' || b(2) == b'\\') {
        return true;
    }
    if (b(0) == b'/' || b(0) == b'\\') && (b(1) == b'/' || b(1) == b'\\') {
        return true;
    }
    false
}

/// `append_path()` (libavformat/url.c).
fn append_path(
    out: &mut Vec<u8>,
    root: usize,
    in_start: usize,
    in_end: usize,
    url: &[u8],
) -> Result<(), i32> {
    let mut in_ = in_start;
    if in_ < in_end && url[in_] == b'/' {
        in_ += 1;
    }
    while in_ < in_end {
        let d = find_delim(b"/", in_, in_end, url);
        let next = d + usize::from(d < in_end && url[d] == b'/');
        if d - in_ == 1 && url[in_] == b'.' {
            /* skip */
        } else if d - in_ == 2 && url[in_] == b'.' && url[in_ + 1] == b'.' {
            if out.len() > root + 1 {
                while out.len() > root {
                    out.pop();
                    if out.last() == Some(&b'/') {
                        break;
                    }
                }
            }
        } else {
            out.extend_from_slice(&url[in_..next]);
        }
        in_ = next;
    }
    Ok(())
}

/// `ff_make_absolute_url2()` (libavformat/url.c). The C `size` bound is not
/// enforced (unbounded `String`); malformed URLs produce the C error-buffer
/// text `invalid:syntax_error`.
fn ff_make_absolute_url2(base_in: &str, rel: &str, handle_dos_paths: bool) -> String {
    let mut base: &str = base_in;
    let mut base_separators: &[u8] = b"/";

    if handle_dos_paths {
        let bb = base.as_bytes();
        let ub0 = match ff_url_decompose(bb, None) {
            Ok(u) => u,
            Err(_) => return "invalid:syntax_error".to_string(),
        };
        if is_fq_dos_path(bb) || base.starts_with("file:") || ub0.path == ub0.url {
            base_separators = b"/\\";
            if is_fq_dos_path(rel.as_bytes()) {
                base = "";
            }
        }
    }

    let ub = match ff_url_decompose(base.as_bytes(), None) {
        Ok(u) => u,
        Err(_) => return "invalid:syntax_error".to_string(),
    };
    let uc = match ff_url_decompose(rel.as_bytes(), None) {
        Ok(u) => u,
        Err(_) => return "invalid:syntax_error".to_string(),
    };
    let base_bytes = base.as_bytes();
    let rel_bytes = rel.as_bytes();

    let mut keep = ub.url;
    let mut simplify_path = false;
    if uc.scheme_end() == uc.url && ub.scheme_end() > keep {
        keep = ub.scheme_end();
    }
    if uc.authority_full_end() == uc.url && ub.authority_full_end() > keep {
        keep = ub.authority_full_end();
        simplify_path = true;
    }
    if uc.path_end() == uc.url && ub.path_end() > keep {
        keep = ub.path_end();
    }
    if uc.query_end() == uc.url && ub.query_end() > keep {
        keep = ub.query_end();
    }
    if uc.fragment_end() == uc.url && ub.fragment_end() > keep {
        keep = ub.fragment_end();
    }

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&base_bytes[ub.url..keep]);
    out.extend_from_slice(&rel_bytes[uc.url..uc.path]);

    let mut use_base_path = ub.have_path() && keep <= ub.path;
    if uc.path > uc.url {
        use_base_path = false;
    }
    if uc.have_path() && rel_bytes[uc.path] == b'/' {
        use_base_path = false;
    }
    let mut base_path_end = ub.path_end();
    if use_base_path && uc.have_path() {
        while base_path_end > ub.path && !base_separators.contains(&base_bytes[base_path_end - 1])
        {
            base_path_end -= 1;
        }
    }
    if keep > ub.path {
        simplify_path = false;
    }
    if uc.have_scheme() {
        simplify_path = false;
    }
    if uc.have_authority() {
        simplify_path = true;
    }
    if !use_base_path && !uc.have_path() {
        simplify_path = false;
    }

    if simplify_path {
        out.push(b'/');
        let root = out.len();
        if use_base_path {
            let _ = append_path(&mut out, root, ub.path, base_path_end, base_bytes);
        }
        if uc.have_path() {
            let _ = append_path(&mut out, root, uc.path, uc.path_end(), rel_bytes);
        }
    } else {
        if use_base_path {
            out.extend_from_slice(&base_bytes[ub.path..base_path_end]);
        }
        out.extend_from_slice(&rel_bytes[uc.path..uc.path_end()]);
    }

    out.extend_from_slice(&rel_bytes[uc.path_end()..uc.end]);
    String::from_utf8_lossy(&out).into_owned()
}

/// `ff_make_absolute_url()` with `handle_dos_paths = HAVE_DOS_PATHS`.
fn make_absolute_url(base: &str, rel: &str) -> String {
    ff_make_absolute_url2(base, rel, cfg!(windows))
}

// ---------------------------------------------------------------------------
// DASH structs
// ---------------------------------------------------------------------------

/// `struct fragment` (dashdec.c).
#[derive(Debug, Clone, Default)]
struct Fragment {
    url_offset: i64,
    size: i64,
    url: Option<String>,
}

/// `struct timeline` (dashdec.c).
#[derive(Debug, Clone, Copy, Default)]
struct Timeline {
    starttime: i64,
    repeat: i64,
    duration: i64,
}

/// Shared `DASHContext` (the C `priv_data`). The representation lists live
/// here so the nested-IO read callback can reach them (`refresh_manifest`).
#[derive(Debug, Default)]
struct DashCtx {
    base_url: Option<String>,
    /// The manifest URL (`s->url`), needed by `refresh_manifest`.
    manifest_url: String,

    media_presentation_duration: i64,
    suggested_presentation_delay: i64,
    availability_start_time: i64,
    availability_end_time: i64,
    publish_time: i64,
    minimum_update_period: i64,
    time_shift_buffer_depth: i64,
    min_buffer_time: i64,

    period_duration: u64,
    period_start: u64,

    adaptionset_lang: Option<String>,

    is_live: bool,
    /// `AVIOInterruptCB` is modelled as a constant-0 flag (see module docs).
    interrupted: bool,
    allowed_extensions: String,
    avio_opts: Option<AVDictionary>,
    max_url_size: i32,
    max_reload: i32,
    cenc_decryption_key: Option<String>,
    cenc_decryption_keys: Option<String>,

    is_init_section_common_video: bool,
    is_init_section_common_audio: bool,
    is_init_section_common_subtitle: bool,

    /// `AVFormatContext.metadata` analogue (ProgramInformation Title/Source/
    /// Copyright). Kept here so `refresh_manifest` (reachable only from the
    /// nested-IO callback, without the `AVFormatContext`) can parse it;
    /// `dash_read_header` merges it into `ctx.metadata`.
    metadata: Option<AVDictionary>,

    videos: Vec<PlsIoRef>,
    audios: Vec<PlsIoRef>,
    subtitles: Vec<PlsIoRef>,
}

type CtxRef = Rc<RefCell<DashCtx>>;
type PlsIoRef = Rc<RefCell<PlsIo>>;

/// `struct representation` (dashdec.c), minus the nested demuxer runtime
/// (`pb`, `ctx`, `demux`) which lives in [`Comp`].
#[derive(Default)]
struct PlsIo {
    url_template: Option<String>,
    /// `AVIOContext *input` (the opened fragment/init URL).
    input: Option<Box<dyn AvioRead + Send>>,
    stream_index: i32,

    id: Option<String>,
    lang: Option<String>,
    bandwidth: i32,
    dependencyid: Option<String>,
    codecs: Option<String>,
    framerate: AVRational,
    assoc_stream: Vec<usize>,
    nb_assoc_stream: i32,

    fragments: Vec<Fragment>,
    timelines: Vec<Timeline>,

    first_seq_no: i64,
    last_seq_no: i64,
    start_number: i64,

    fragment_duration: i64,
    fragment_timescale: i64,

    presentation_timeoffset: i64,

    cur_seq_no: i64,
    cur_seg_offset: i64,
    cur_seg_size: i64,
    cur_seg: Option<Fragment>,
    n_open_failures: i32,

    init_section: Option<Fragment>,
    init_sec_buf: Option<Vec<u8>>,
    init_sec_buf_size: u32,
    init_sec_data_len: u32,
    init_sec_buf_read_offset: u32,
    cur_timestamp: i64,
    is_restart_needed: i32,
}

impl std::fmt::Debug for PlsIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlsIo")
            .field("url_template", &self.url_template)
            .field("has_input", &self.input.is_some())
            .field("stream_index", &self.stream_index)
            .field("id", &self.id)
            .field("lang", &self.lang)
            .field("bandwidth", &self.bandwidth)
            .field("dependencyid", &self.dependencyid)
            .field("codecs", &self.codecs)
            .field("framerate", &self.framerate)
            .field("nb_assoc_stream", &self.nb_assoc_stream)
            .field("n_fragments", &self.n_fragments())
            .field("n_timelines", &self.n_timelines())
            .field("first_seq_no", &self.first_seq_no)
            .field("last_seq_no", &self.last_seq_no)
            .field("start_number", &self.start_number)
            .field("fragment_duration", &self.fragment_duration)
            .field("fragment_timescale", &self.fragment_timescale)
            .field("presentation_timeoffset", &self.presentation_timeoffset)
            .field("cur_seq_no", &self.cur_seq_no)
            .field("cur_seg_offset", &self.cur_seg_offset)
            .field("cur_seg_size", &self.cur_seg_size)
            .field("cur_seg", &self.cur_seg)
            .field("n_open_failures", &self.n_open_failures)
            .field("init_section", &self.init_section)
            .field("init_sec_buf_size", &self.init_sec_buf_size)
            .field("init_sec_data_len", &self.init_sec_data_len)
            .field("init_sec_buf_read_offset", &self.init_sec_buf_read_offset)
            .field("cur_timestamp", &self.cur_timestamp)
            .field("is_restart_needed", &self.is_restart_needed)
            .finish()
    }
}

impl PlsIo {
    fn n_fragments(&self) -> i32 {
        i32::try_from(self.fragments.len()).unwrap_or(i32::MAX)
    }
    fn n_timelines(&self) -> i32 {
        i32::try_from(self.timelines.len()).unwrap_or(i32::MAX)
    }
}

/// Opaque payload of the component `AVIOContext` (C `pls` pointer): the
/// representation state plus the shared `DASHContext`.
struct PlsRef {
    pls: PlsIoRef,
    ctx: CtxRef,
}

/// Per-representation nested demuxer runtime (C `pls->pb`, `pls->ctx` and the
/// format registry entry). Kept outside the `RefCell` so the nested demuxer
/// call and the read callback never double-borrow.
struct Comp {
    pls: PlsIoRef,
    ctx: Option<AVFormatContext>,
    demux: Option<Box<dyn InputFormat + Send>>,
    pb: Option<Rc<RefCell<AVIOContext<PlsRef>>>>,
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `ishttp()` (dashdec.c).
fn ishttp(url: &str) -> bool {
    url.starts_with("http")
}

/// `add_url_size()` (dashdec.c).
fn add_url_size(url_size: &mut i32, len: u64) -> i32 {
    let cur = *url_size as u64;
    if len > i32::MAX as u64 - 0x3F - cur {
        return AVERROR_ERANGE;
    }
    // FFALIGN(*url_size + len, 64)
    let new_size = cur + len;
    let aligned = (new_size + 63) & !63;
    if aligned > i32::MAX as u64 {
        return AVERROR_ERANGE;
    }
    *url_size = aligned as i32;
    0
}

/// `get_current_time_in_sec()` (dashdec.c).
fn get_current_time_in_sec() -> i64 {
    av_gettime() / 1_000_000
}

/// `get_utc_date_time_insec()` (dashdec.c): ISO-8601 `%d-%d-%dT%d:%d:%fZ`.
fn get_utc_date_time_insec(datetime: &str) -> i64 {
    let mut year: i32 = 0;
    let mut month: i32 = 0;
    let mut day: i32 = 0;
    let mut hour: i32 = 0;
    let mut minute: i32 = 0;
    let mut second: f64 = 0.0;

    // sscanf(datetime, "%d-%d-%dT%d:%d:%fZ", ...): on a short read the C code
    // logs a warning but still builds a tm from the (zero) fields.
    if let Some((y, mo, d, h, mi, s)) = sscanf_utc(datetime) {
        year = y;
        month = mo;
        day = d;
        hour = h;
        minute = mi;
        second = s;
    }

    let tm = Tm {
        tm_year: year - 1900,
        tm_mon: month - 1,
        tm_mday: day,
        tm_hour: hour,
        tm_min: minute,
        tm_sec: second as i32,
        ..Tm::default()
    };
    av_timegm(&tm)
}

/// `sscanf(datetime, "%d-%d-%dT%d:%d:%fZ")`: returns None unless all six
/// conversions succeed (the C `ret != 6` warning path).
fn sscanf_utc(datetime: &str) -> Option<(i32, i32, i32, i32, i32, f64)> {
    let b = datetime.as_bytes();
    let mut p = 0usize;
    fn scan_int(b: &[u8], p: &mut usize) -> Option<i64> {
        let start = *p;
        while *p < b.len() && b[*p].is_ascii_digit() {
            *p += 1;
        }
        if *p == start {
            return None;
        }
        std::str::from_utf8(&b[start..*p]).ok()?.parse().ok()
    }
    fn scan_float(b: &[u8], p: &mut usize) -> Option<f64> {
        let start = *p;
        while *p < b.len() && (b[*p].is_ascii_digit() || b[*p] == b'.') {
            *p += 1;
        }
        if *p == start {
            return None;
        }
        std::str::from_utf8(&b[start..*p]).ok()?.parse().ok()
    }
    let year = scan_int(b, &mut p)?;
    if b.get(p) != Some(&b'-') {
        return None;
    }
    p += 1;
    let month = scan_int(b, &mut p)?;
    if b.get(p) != Some(&b'-') {
        return None;
    }
    p += 1;
    let day = scan_int(b, &mut p)?;
    if b.get(p) != Some(&b'T') {
        return None;
    }
    p += 1;
    let hour = scan_int(b, &mut p)?;
    if b.get(p) != Some(&b':') {
        return None;
    }
    p += 1;
    let minute = scan_int(b, &mut p)?;
    if b.get(p) != Some(&b':') {
        return None;
    }
    p += 1;
    let second = scan_float(b, &mut p)?;
    if b.get(p) != Some(&b'Z') {
        return None;
    }
    p += 1;
    if p != b.len() {
        // sscanf ignores trailing garbage; the C code only checks ret == 6.
    }
    Some((
        year as i32,
        month as i32,
        day as i32,
        hour as i32,
        minute as i32,
        second,
    ))
}

/// `get_duration_insec()` (dashdec.c): ISO-8601 duration parser.
fn get_duration_insec(duration: &str) -> u32 {
    let mut days: u32 = 0;
    let mut hours: u32 = 0;
    let mut mins: u32 = 0;
    let mut secs: u32 = 0;
    let mut ptr = duration;

    while !ptr.is_empty() {
        let c = ptr.as_bytes()[0];
        if c == b'P' || c == b'T' {
            ptr = &ptr[1..];
            continue;
        }
        // sscanf(ptr, "%f%c%n", &value, &type, &size)
        let (value, type_, size) = match sscanf_float_char(ptr) {
            Some(x) => x,
            None => {
                // av_log warning; return 0 (parser error)
                return 0;
            }
        };
        match type_ {
            b'D' => days = value as u32,
            b'H' => hours = value as u32,
            b'M' => mins = value as u32,
            b'S' => secs = value as u32,
            _ => {}
        }
        ptr = &ptr[size..];
    }
    ((days.wrapping_mul(24).wrapping_add(hours))
        .wrapping_mul(60)
        .wrapping_add(mins))
        .wrapping_mul(60)
        .wrapping_add(secs)
}

/// `sscanf(ptr, "%f%c%n")`: parse a float then one char; returns
/// `(value, type, consumed)`.
fn sscanf_float_char(s: &str) -> Option<(f64, u8, usize)> {
    let b = s.as_bytes();
    let mut i = 0usize;
    // strtod-like: [+-]?digits[.digits][eE[+-]digits]
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut any_digit = false;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        any_digit = true;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            any_digit = true;
        }
    }
    if !any_digit {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let mut exp_digit = false;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
            exp_digit = true;
        }
        if exp_digit {
            i = j;
        }
    }
    let num_str = &s[start..i];
    let value: f64 = num_str.parse().ok()?;
    if i >= b.len() {
        return None;
    }
    let type_ = b[i];
    let size = i + 1;
    Some((value, type_, size))
}

/// C `strtoll(s, NULL, 10)` over the whole string (saturating).
fn strtoll10(s: &str) -> i64 {
    let (v, _) = c_strtol(s, 10);
    v as i64
}

/// C `atoi(s)` (saturating i32).
fn atoi(s: &str) -> i32 {
    let (v, _) = c_strtol(s, 10);
    let v = i64::from(v as i32);
    v as i32
}

/// `ff_check_interrupt()` — modelled as constant 0 (see module docs).
fn ff_check_interrupt(_c: &DashCtx) -> i32 {
    0
}

// ---------------------------------------------------------------------------
// Segment math (dashdec.c)
// ---------------------------------------------------------------------------

/// `get_segment_start_time_based_on_timeline()`.
fn get_segment_start_time_based_on_timeline(pls: &PlsIo, cur_seq_no_in: i64) -> i64 {
    let mut start_time: i64 = 0;
    let mut num: i64 = 0;
    let cur_seq_no = cur_seq_no_in - pls.first_seq_no;

    if pls.n_timelines() != 0 {
        for i in 0..pls.n_timelines() as usize {
            let tl = pls.timelines[i];
            if tl.starttime > 0 {
                start_time = tl.starttime;
            }
            if num == cur_seq_no {
                return start_time;
            }
            start_time = start_time.wrapping_add(tl.duration);
            if tl.repeat == -1 {
                start_time = tl.duration.wrapping_mul(cur_seq_no);
                return start_time;
            }
            let mut j = 0i64;
            while j < tl.repeat {
                num += 1;
                if num == cur_seq_no {
                    return start_time;
                }
                start_time = start_time.wrapping_add(tl.duration);
                j += 1;
            }
            num += 1;
        }
    }
    start_time
}

/// `calc_next_seg_no_from_timelines()`.
fn calc_next_seg_no_from_timelines(pls: &PlsIo, cur_time: i64) -> i64 {
    let mut num: i64 = 0;
    let mut start_time: i64 = 0;

    for i in 0..pls.n_timelines() as usize {
        let tl = pls.timelines[i];
        if tl.starttime > 0 {
            start_time = tl.starttime;
        }
        if start_time > cur_time {
            return num + pls.first_seq_no;
        }
        start_time = start_time.wrapping_add(tl.duration);
        let mut j = 0i64;
        while j < tl.repeat {
            num += 1;
            if start_time > cur_time {
                return num + pls.first_seq_no;
            }
            start_time = start_time.wrapping_add(tl.duration);
            j += 1;
        }
        num += 1;
    }
    -1
}

/// `calc_cur_seg_no()`.
fn calc_cur_seg_no(c: &DashCtx, pls: &PlsIo) -> i64 {
    let mut num: i64 = 0;
    let mut start_time_offset: i64 = 0;

    if c.is_live {
        if pls.n_fragments() != 0 {
            num = pls.first_seq_no;
        } else if pls.n_timelines() != 0 {
            start_time_offset = get_segment_start_time_based_on_timeline(pls, 0xFFFF_FFFF)
                .wrapping_sub(60 * pls.fragment_timescale); // 60 seconds before end
            num = calc_next_seg_no_from_timelines(pls, start_time_offset);
            if num == -1 {
                num = pls.first_seq_no;
            }
        } else if pls.fragment_duration != 0 {
            if pls.presentation_timeoffset != 0 {
                num = pls.first_seq_no
                    + ((get_current_time_in_sec().wrapping_sub(c.availability_start_time))
                        .wrapping_mul(pls.fragment_timescale)
                        / pls.fragment_duration)
                    - c.min_buffer_time;
            } else if c.publish_time > 0 && c.availability_start_time == 0 {
                if c.min_buffer_time != 0 {
                    num = pls.first_seq_no
                        + (((c.publish_time.wrapping_add(pls.fragment_duration))
                            .wrapping_sub(c.suggested_presentation_delay))
                            .wrapping_mul(pls.fragment_timescale)
                            / pls.fragment_duration)
                        - c.min_buffer_time;
                } else {
                    num = pls.first_seq_no
                        + (((c.publish_time
                            .wrapping_sub(c.time_shift_buffer_depth)
                            .wrapping_add(pls.fragment_duration))
                            .wrapping_sub(c.suggested_presentation_delay))
                            .wrapping_mul(pls.fragment_timescale)
                            / pls.fragment_duration);
                }
            } else {
                num = pls.first_seq_no
                    + (((get_current_time_in_sec()
                        .wrapping_sub(c.availability_start_time))
                        .wrapping_sub(c.suggested_presentation_delay))
                        .wrapping_mul(pls.fragment_timescale)
                        / pls.fragment_duration);
            }
        }
    } else {
        num = pls.first_seq_no;
    }
    num
}

/// `calc_min_seg_no()`.
fn calc_min_seg_no(c: &DashCtx, pls: &PlsIo) -> i64 {
    let mut num: i64 = 0;

    if c.is_live && pls.fragment_duration != 0 {
        num = pls.first_seq_no
            + (((get_current_time_in_sec().wrapping_sub(c.availability_start_time))
                .wrapping_sub(c.time_shift_buffer_depth))
                .wrapping_mul(pls.fragment_timescale)
                / pls.fragment_duration);
    } else {
        num = pls.first_seq_no;
    }
    num
}

/// `calc_max_seg_no()`.
fn calc_max_seg_no(pls: &PlsIo, c: &DashCtx) -> i64 {
    let mut num: i64 = 0;

    if pls.n_fragments() != 0 {
        num = pls.first_seq_no + pls.n_fragments() as i64 - 1;
    } else if pls.n_timelines() != 0 {
        num = pls.first_seq_no + pls.n_timelines() as i64 - 1;
        for i in 0..pls.n_timelines() as usize {
            let tl = pls.timelines[i];
            if tl.repeat == -1 {
                num = if tl.duration != 0 {
                    av_rescale(c.period_duration as i64, pls.fragment_timescale, tl.duration)
                } else {
                    pls.first_seq_no
                };
            } else {
                num += tl.repeat;
            }
        }
    } else if c.is_live && pls.fragment_duration != 0 {
        num = pls.first_seq_no
            + ((get_current_time_in_sec().wrapping_sub(c.availability_start_time))
                .wrapping_mul(pls.fragment_timescale)
                / pls.fragment_duration);
    } else if pls.fragment_duration != 0 {
        num = pls.first_seq_no
            + av_rescale_rnd(
                1,
                c.media_presentation_duration.wrapping_mul(pls.fragment_timescale),
                pls.fragment_duration,
                AV_ROUND_UP,
            );
    }
    num
}

// ---------------------------------------------------------------------------
// Fragment / timeline list management (free_* are no-ops on drop)
// ---------------------------------------------------------------------------

/// `free_fragment_list()`: clear the fragments (C frees each and the array).
fn free_fragment_list(pls: &mut PlsIo) {
    pls.fragments.clear();
}

/// `free_timelines_list()`.
fn free_timelines_list(pls: &mut PlsIo) {
    pls.timelines.clear();
}

// ---------------------------------------------------------------------------
// open_url / get_content_url / node helpers
// ---------------------------------------------------------------------------

/// `open_url()` (dashdec.c). Only `file:` and `mem:` can be opened (see module
/// docs). Returns the opened AVIO in `*pb`.
fn open_url(
    c: &DashCtx,
    pb: &mut Option<Box<dyn AvioRead + Send>>,
    url: &str,
    opts: &Option<AVDictionary>,
    opts2: &Option<AVDictionary>,
    is_http: Option<&mut bool>,
) -> i32 {
    let mut proto_name: Option<&'static str> = None;

    if url.starts_with("crypto") {
        let b = url.as_bytes();
        if b.len() > 6 && (b[6] == b'+' || b[6] == b':') {
            proto_name = avio_find_protocol_name_dash(&url[7..]);
        }
    }

    let proto_name = match proto_name {
        Some(p) => p,
        None => match avio_find_protocol_name_dash(url) {
            Some(p) => p,
            None => return AVERROR_INVALIDDATA,
        },
    };

    // only http(s) & file are allowed
    if proto_name.starts_with("file") {
        if c.allowed_extensions != "ALL"
            && av_match_ext(Some(url), &c.allowed_extensions) == 0
        {
            // av_log error
            return AVERROR_INVALIDDATA;
        }
    } else if !proto_name.starts_with("http") {
        return AVERROR_INVALIDDATA;
    }

    let proto_name_len = proto_name.len();
    let url_b = url.as_bytes();
    let prefix_ok = url_b.len() > proto_name_len
        && url_b[..proto_name_len] == *proto_name.as_bytes()
        && url_b[proto_name_len] == b':';
    let crypto_ok = url.starts_with("crypto")
        && url_b.len() > 7 + proto_name_len
        && url_b[7..7 + proto_name_len] == *proto_name.as_bytes()
        && url_b[7 + proto_name_len] == b':';
    // C: `strcmp(proto_name, "file") || !strncmp(url, "file,", 5)`
    if !prefix_ok && !crypto_ok && (proto_name != "file" || url.starts_with("file,")) {
        return AVERROR_INVALIDDATA;
    }

    // av_freep(pb)
    *pb = None;

    // av_dict_copy(&tmp, *opts, 0); av_dict_copy(&tmp, opts2, 0);
    let mut tmp: Option<AVDictionary> = None;
    let _ = av_dict_copy(&mut tmp, opts.as_ref(), 0);
    let _ = av_dict_copy(&mut tmp, opts2.as_ref(), 0);

    // s->io_open(s, pb, url, AVIO_FLAG_READ, &tmp)
    let ret = open_url_io(url);
    match ret {
        Ok(io) => *pb = Some(io),
        Err(e) => return e,
    }

    // cookies update is not modelled (no AVOption tree on the local AVIO).
    if let Some(is_http) = is_http {
        *is_http = proto_name.starts_with("http");
    }
    0
}

/// `avio_find_protocol_name()` restricted to the protocols the local URL layer
/// models plus the ones `open_url` validates (`file`, `http`, `https`,
/// `crypto`, `mem`). Returns `None` for unknown schemes (the C
/// `avio_find_protocol_name` returning NULL). A URL without a scheme (or a DOS
/// path) resolves to `file`, matching `url_find_protocol`'s `use_file` rule.
fn avio_find_protocol_name_dash(url: &str) -> Option<&'static str> {
    const URL_SCHEME_CHARS: &[u8] =
        b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-.";
    let bytes = url.as_bytes();
    let proto_len = bytes
        .iter()
        .take_while(|c| URL_SCHEME_CHARS.contains(c))
        .count();
    let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
    let is_dos_path = cfg!(windows) && at(0) != 0 && at(1) == b':';
    let use_file = (at(proto_len) != b':') || is_dos_path;
    if use_file {
        return Some("file");
    }
    let scheme = &url[..proto_len.min(url.len())];
    match scheme {
        "file" => Some("file"),
        "http" => Some("http"),
        "https" => Some("https"),
        "crypto" => Some("crypto"),
        "mem" => Some("mem"),
        _ => None,
    }
}

/// Open a URL with the local protocol layer (`file:` / `mem:` only).
fn open_url_io(url: &str) -> Result<Box<dyn AvioRead + Send>, i32> {
    if let Some(payload) = url.strip_prefix("mem:") {
        let mut data = Vec::new();
        let hb = payload.as_bytes();
        if hb.len() % 2 != 0 {
            return Err(AVERROR_EINVAL);
        }
        for pair in hb.chunks_exact(2) {
            let hi = (pair[0] as char).to_digit(16).ok_or(AVERROR_EINVAL)?;
            let lo = (pair[1] as char).to_digit(16).ok_or(AVERROR_EINVAL)?;
            data.push((hi * 16 + lo) as u8);
        }
        return Ok(Box::new(MemoryIo::from_slice(&data)));
    }
    let path = url
        .strip_prefix("file:")
        .unwrap_or(url)
        .trim_start_matches('/');
    // Windows drive letters: `file:C:/...` or `file:///C:/...`.
    let path = if path.len() >= 2 && path.as_bytes()[1] == b':' {
        path
    } else {
        path
    };
    match FileIo::open(path) {
        Ok(f) => Ok(Box::new(f)),
        Err(_) => Err(AVERROR_EINVAL),
    }
}

/// `get_content_url()` (dashdec.c). `baseurl_nodes[i]` is `None` where C has
/// a NULL `xmlNodePtr`.
fn get_content_url(
    doc: &XmlDoc,
    baseurl_nodes: &[Option<usize>],
    max_url_size: i32,
    rep_id_val: Option<&str>,
    rep_bandwidth_val: Option<&str>,
    val: Option<&str>,
) -> Option<String> {
    let _ = max_url_size;
    let mut tmp_str = String::new();

    for node in baseurl_nodes.iter().flatten() {
        // baseurl_nodes[i]->children && children->type == XML_TEXT_NODE
        let first_text = doc.nodes[*node]
            .children
            .first()
            .copied()
            .filter(|&c| doc.nodes[c].node_type == XmlNodeType::Text);
        if let Some(child) = first_text {
            if let Some(text) = doc.xml_node_get_content(child) {
                tmp_str.clear();
                // ff_make_absolute_url(tmp_str, max_url_size, "", text)
                tmp_str = make_absolute_url("", &text);
            }
        }
    }

    if let Some(val) = val {
        // ff_make_absolute_url(tmp_str, max_url_size, tmp_str, val)
        tmp_str = make_absolute_url(&tmp_str, val);
    }

    let mut url: Option<String> = None;
    if let Some(rep_id_val) = rep_id_val {
        url = av_strireplace(&tmp_str, "$RepresentationID$", rep_id_val);
        if let Some(u) = &url {
            tmp_str = u.clone();
        }
    }
    if rep_bandwidth_val.is_some() && !tmp_str.is_empty() {
        // free any previously assigned url before reassigning
        url = av_strireplace(&tmp_str, "$Bandwidth$", rep_bandwidth_val.unwrap());
    }
    url
}

/// `get_val_from_nodes_tab()` (dashdec.c).
fn get_val_from_nodes_tab(doc: &XmlDoc, nodes: &[usize], attrname: &str) -> Option<String> {
    for &node in nodes {
        if let Some(val) = doc.xml_get_prop(node, attrname) {
            return Some(val);
        }
    }
    None
}

/// `find_child_node_by_name()` (dashdec.c).
fn find_child_node_by_name(doc: &XmlDoc, rootnode: Option<usize>, nodename: &str) -> Option<usize> {
    let mut node = rootnode?;
    eprintln!("DBG find_child_node_by_name({nodename}): root={node}");
    node = doc.xml_first_element_child(node)?;
    eprintln!("DBG find_child_node_by_name: first child={node}");
    loop {
        eprintln!("DBG find_child_node_by_name: check node={} name={}", node, doc.nodes[node].name);
        if av_strcasecmp(&doc.nodes[node].name, nodename) == 0 {
            return Some(node);
        }
        node = doc.xml_next_element_sibling(node)?;
    }
}

/// `get_content_type()` (dashdec.c).
fn get_content_type(doc: &XmlDoc, node: Option<usize>) -> i32 {
    let mut type_ = AVMEDIA_TYPE_UNKNOWN;
    let Some(node) = node else {
        return type_;
    };
    for i in 0..2 {
        let attr = if i != 0 { "mimeType" } else { "contentType" };
        if let Some(val) = doc.xml_get_prop(node, attr) {
            if av_stristr(&val, "video").is_some() {
                type_ = AVMEDIA_TYPE_VIDEO;
            } else if av_stristr(&val, "audio").is_some() {
                type_ = AVMEDIA_TYPE_AUDIO;
            } else if av_stristr(&val, "text").is_some() {
                type_ = AVMEDIA_TYPE_SUBTITLE;
            }
        }
    }
    type_
}

/// `get_fragment()` (dashdec.c): parse a `range` (`"start-end"`) into a
/// fragment. `size` is -1 when no range is given. Returns `None` where C
/// returns NULL (allocation failure or a malformed range).
fn get_fragment(range: Option<&str>) -> Option<Fragment> {
    let mut seg = Fragment {
        url_offset: 0,
        size: -1,
        url: None,
    };
    if let Some(range) = range {
        // av_strtok(range, "-", &str_end_offset): str_end_offset is the
        // saveptr (the remainder after the first token), used directly.
        let mut save: Option<&[u8]> = None;
        let rb = range.as_bytes();
        let str_offset = rustmpeg_util::avstring::av_strtok(Some(rb), b"-", &mut save)?;
        let str_end_offset = save?;
        let so = std::str::from_utf8(str_offset).ok()?;
        let eo = std::str::from_utf8(str_end_offset).ok()?;
        seg.url_offset = strtoll10(so);
        seg.size = strtoll10(eo)
            .wrapping_sub(seg.url_offset)
            .wrapping_add(1);
    }
    Some(seg)
}

// ---------------------------------------------------------------------------
// Manifest parsing (dashdec.c)
// ---------------------------------------------------------------------------

/// `parse_manifest_segmenturlnode()`.
fn parse_manifest_segmenturlnode(
    c: &DashCtx,
    doc: &XmlDoc,
    rep: &mut PlsIo,
    fragmenturl_node: usize,
    baseurl_nodes: &[Option<usize>],
    rep_id_val: Option<&str>,
    rep_bandwidth_val: Option<&str>,
) -> i32 {
    let max_url_size = if c.max_url_size != 0 { c.max_url_size } else { MAX_URL_SIZE };

    if av_strcasecmp(&doc.nodes[fragmenturl_node].name, "Initialization") == 0 {
        let initialization_val = doc.xml_get_prop(fragmenturl_node, "sourceURL");
        let range_val = doc.xml_get_prop(fragmenturl_node, "range");
        if initialization_val.is_some() || range_val.is_some() {
            // free_fragment(&rep->init_section)
            rep.init_section = None;
            rep.init_section = get_fragment(range_val.as_deref());
            if rep.init_section.is_none() {
                return AVERROR_ENOMEM;
            }
            let url = get_content_url(
                doc,
                baseurl_nodes,
                max_url_size,
                rep_id_val,
                rep_bandwidth_val,
                initialization_val.as_deref(),
            );
            match url {
                Some(u) => rep.init_section.as_mut().unwrap().url = Some(u),
                None => {
                    rep.init_section = None;
                    return AVERROR_ENOMEM;
                }
            }
        }
    } else if av_strcasecmp(&doc.nodes[fragmenturl_node].name, "SegmentURL") == 0 {
        let media_val = doc.xml_get_prop(fragmenturl_node, "media");
        let range_val = doc.xml_get_prop(fragmenturl_node, "mediaRange");
        if media_val.is_some() || range_val.is_some() {
            let mut seg = match get_fragment(range_val.as_deref()) {
                Some(s) => s,
                None => return AVERROR_ENOMEM,
            };
            let url = get_content_url(
                doc,
                baseurl_nodes,
                max_url_size,
                rep_id_val,
                rep_bandwidth_val,
                media_val.as_deref(),
            );
            match url {
                Some(u) => seg.url = Some(u),
                None => return AVERROR_ENOMEM,
            }
            rep.fragments.push(seg);
        }
    }
    0
}

/// `parse_manifest_segmenttimeline()`.
fn parse_manifest_segmenttimeline(
    doc: &XmlDoc,
    rep: &mut PlsIo,
    fragment_timeline_node: usize,
) -> i32 {
    if av_strcasecmp(&doc.nodes[fragment_timeline_node].name, "S") != 0 {
        return 0;
    }
    let mut tml = Timeline::default();
    // attr = fragment_timeline_node->properties; while (attr) { ... }
    for attr in &doc.nodes[fragment_timeline_node].attrs {
        let val = &attr.value;
        if av_strcasecmp(&attr.name, "t") == 0 {
            tml.starttime = strtoll10(val);
        } else if av_strcasecmp(&attr.name, "r") == 0 {
            tml.repeat = strtoll10(val);
        } else if av_strcasecmp(&attr.name, "d") == 0 {
            tml.duration = strtoll10(val);
        }
    }
    rep.timelines.push(tml);
    0
}

/// `resolve_content_path()` (dashdec.c). Mutates the baseurl nodes in place
/// (the C `xmlNodeSetContent`), reproducing the multi-escaping quirk.
/// `baseurl_nodes[i]` is `None` where C has a NULL `xmlNodePtr`.
fn resolve_content_path(
    doc: &mut XmlDoc,
    url: &str,
    max_url_size: &mut i32,
    baseurl_nodes: &[Option<usize>],
    n_baseurl_nodes: usize,
) -> i32 {
    let mut path = String::new();
    let mut root_url: String;
    let mut is_root_http = false;
    let token: u8 = b'/';
    let mut updated = 0i32;
    let mut url_len: u64 = url.len() as u64;

    let mut i = n_baseurl_nodes as i32 - 1;
    while i >= 0 {
        let Some(node) = baseurl_nodes[i as usize] else {
            i -= 1;
            continue;
        };
        let text = match doc.xml_node_get_content(node) {
            Some(t) => t,
            None => {
                i -= 1;
                continue;
            }
        };
        url_len = url_len.wrapping_add(text.len() as u64);
        if ishttp(&text) {
            break;
        }
        i -= 1;
    }

    let mut tmp_max_url_size: i32 = 0;
    updated = add_url_size(&mut tmp_max_url_size, url_len);
    if updated < 0 {
        if tmp_max_url_size > *max_url_size {
            *max_url_size = tmp_max_url_size;
        }
        return updated;
    }

    // path = av_mallocz(tmp_max_url_size + 2) (zeroed scratch buffer)
    path.clear();

    if ishttp(url) {
        // const char *colon = strchr(url, ':'); if (colon && colon[1]=='/' && colon[2]=='/')
        if let Some(colon) = url.find(':') {
            let b = url.as_bytes();
            if colon + 2 < b.len() && b[colon + 1] == b'/' && b[colon + 2] == b'/' {
                // ff_make_absolute_url(path, ..., url, ".")
                path = make_absolute_url(url, ".");
            }
        }
    }

    let mut root_id: i32 = n_baseurl_nodes as i32 - 1;
    while root_id > 0 {
        let Some(node) = baseurl_nodes[root_id as usize] else {
            root_id -= 1;
            continue;
        };
        let text = match doc.xml_node_get_content(node) {
            Some(t) => t,
            None => {
                updated = AVERROR_ENOMEM;
                if tmp_max_url_size > *max_url_size {
                    *max_url_size = tmp_max_url_size;
                }
                return updated;
            }
        };
        if ishttp(&text) {
            break;
        }
        root_id -= 1;
    }

    let node = match baseurl_nodes[root_id as usize] {
        Some(n) => n,
        None => {
            updated = AVERROR_ENOMEM;
            if tmp_max_url_size > *max_url_size {
                *max_url_size = tmp_max_url_size;
            }
            return updated;
        }
    };
    let baseurl = match doc.xml_node_get_content(node) {
        Some(b) => b,
        None => {
            updated = AVERROR_ENOMEM;
            if tmp_max_url_size > *max_url_size {
                *max_url_size = tmp_max_url_size;
            }
            return updated;
        }
    };
    // xmlRealloc(baseurl, xmlStrlen(baseurl) + 2) only reserves room for the
    // trailing '/' + NUL; the C string value is unchanged.
    root_url = if av_strcasecmp(&baseurl, "") != 0 {
        baseurl
    } else {
        path.clone()
    };
    // xmlNodeSetContent(node, xmlEncodeSpecialChars(NULL, root_url))
    let escaped = xml_encode_special_chars(&root_url);
    doc.xml_node_set_content(node, &escaped);
    updated = 1;

    let size = root_url.len();
    is_root_http = ishttp(&root_url);

    if size > 0 && root_url.as_bytes()[size - 1] != token {
        root_url.push('/');
    }

    for i in 0..n_baseurl_nodes {
        if i == root_id as usize {
            continue;
        }
        let Some(node) = baseurl_nodes[i] else {
            continue;
        };
        let text = match doc.xml_node_get_content(node) {
            Some(t) => t,
            None => continue,
        };
        if !text.starts_with('/') {
            // memset(tmp_str, 0, strlen(tmp_str)) -> clear
            let mut tmp_str = String::new();
            if !ishttp(&text) && is_root_http {
                tmp_str = root_url.clone();
            }
            let start = usize::from(text.as_bytes()[0] == token);
            if start != 0 && av_stristr(&tmp_str, &text).is_some() {
                let mut p = 0usize;
                if tmp_str.len() >= 7 && tmp_str[..7].eq_ignore_ascii_case("http://") {
                    p += 7;
                } else if tmp_str.len() >= 8 && tmp_str[..8].eq_ignore_ascii_case("https://") {
                    p += 8;
                }
                // p = strchr(p, '/'); memset(p + 1, 0, strlen(p));
                if let Some(slash) = tmp_str[p..].find('/') {
                    let cut = p + slash + 1;
                    tmp_str.truncate(cut);
                }
            }
            // av_strlcat(tmp_str, text + start, ...)
            tmp_str.push_str(&text[start..]);
            let escaped = xml_encode_special_chars(&tmp_str);
            doc.xml_node_set_content(node, &escaped);
            updated = 1;
        }
    }

    if tmp_max_url_size > *max_url_size {
        *max_url_size = tmp_max_url_size;
    }
    updated
}

/// `SET_REPRESENTATION_SEQUENCE_BASE_INFO(arg, cnt)` (dashdec.c): read
/// `duration`, `timescale` and `startNumber` from the first node in `arg`
/// that has the attribute. Negative values are clamped to 0.
fn set_representation_sequence_base_info(doc: &XmlDoc, rep: &mut PlsIo, arg: &[Option<usize>]) {
    if let Some(val) = get_val_from_nodes_tab_opt(doc, arg, "duration") {
        let mut fragment_duration = strtoll10(&val);
        if fragment_duration < 0 {
            fragment_duration = 0;
        }
        rep.fragment_duration = fragment_duration;
    }
    if let Some(val) = get_val_from_nodes_tab_opt(doc, arg, "timescale") {
        let mut fragment_timescale = strtoll10(&val);
        if fragment_timescale < 0 {
            fragment_timescale = 0;
        }
        rep.fragment_timescale = fragment_timescale;
    }
    if let Some(val) = get_val_from_nodes_tab_opt(doc, arg, "startNumber") {
        let mut start_number = strtoll10(&val);
        if start_number < 0 {
            start_number = 0;
        }
        rep.start_number = start_number;
        rep.first_seq_no = start_number;
    }
}

/// `get_val_from_nodes_tab()` over `Option<usize>` nodes.
fn get_val_from_nodes_tab_opt(
    doc: &XmlDoc,
    nodes: &[Option<usize>],
    attrname: &str,
) -> Option<String> {
    for node in nodes.iter().flatten() {
        if let Some(val) = doc.xml_get_prop(*node, attrname) {
            return Some(val);
        }
    }
    None
}

/// Iterate the element children of `parent` (the C `xmlFirstElementChild` /
/// `xmlNextElementSibling` loop), calling `f` on each. Returns the first
/// negative `f` result, or 0.
fn for_each_element_child(
    doc: &XmlDoc,
    parent: Option<usize>,
    mut f: impl FnMut(&XmlDoc, usize) -> i32,
) -> i32 {
    let mut node = match parent {
        Some(p) => match doc.xml_first_element_child(p) {
            Some(c) => c,
            None => return 0,
        },
        None => return 0,
    };
    loop {
        let ret = f(doc, node);
        if ret < 0 {
            return ret;
        }
        node = match doc.xml_next_element_sibling(node) {
            Some(n) => n,
            None => return 0,
        };
    }
}

/// Iterate the `S` children of a `SegmentTimeline` node (dashdec.c).
fn parse_segment_timeline_children(
    doc: &XmlDoc,
    rep: &mut PlsIo,
    timeline_node: Option<usize>,
) -> i32 {
    let Some(timeline_node) = timeline_node else {
        return 0;
    };
    for_each_element_child(doc, Some(timeline_node), |doc, n| {
        parse_manifest_segmenttimeline(doc, rep, n)
    })
}

/// `parse_manifest_representation()` (dashdec.c).
#[allow(clippy::too_many_arguments)]
fn parse_manifest_representation(
    doc: &mut XmlDoc,
    c: &mut DashCtx,
    url: &str,
    node: usize,
    adaptionset_node: Option<usize>,
    mpd_baseurl_node: Option<usize>,
    period_baseurl_node: Option<usize>,
    period_segmenttemplate_node: Option<usize>,
    period_segmentlist_node: Option<usize>,
    fragment_template_node: Option<usize>,
    content_component_node: Option<usize>,
    adaptionset_baseurl_node: Option<usize>,
    adaptionset_segmentlist_node: Option<usize>,
    adaptionset_supplementalproperty_node: Option<usize>,
) -> i32 {
    eprintln!("DBG parse_manifest_representation({node}): start");
    let mut ret: i32 = 0;
    let representation_node = node;
    let mut type_ = AVMEDIA_TYPE_UNKNOWN;

    // try get information from representation
    if type_ == AVMEDIA_TYPE_UNKNOWN {
        type_ = get_content_type(doc, Some(representation_node));
    }
    // try get information from contentComponent
    if type_ == AVMEDIA_TYPE_UNKNOWN {
        type_ = get_content_type(doc, content_component_node);
    }
    // try get information from adaption set
    if type_ == AVMEDIA_TYPE_UNKNOWN {
        type_ = get_content_type(doc, adaptionset_node);
    }
    eprintln!("DBG parse_manifest_representation: type={type_}");
    if type_ != AVMEDIA_TYPE_VIDEO
        && type_ != AVMEDIA_TYPE_AUDIO
        && type_ != AVMEDIA_TYPE_SUBTITLE
    {
        // "Parsing '%s' - skip not supported representation type"
        return 0;
    }

    // convert selected representation to our internal struct
    let mut rep = PlsIo::default();
    rep.framerate = AVRational::new(0, 0);
    if let Some(lang) = &c.adaptionset_lang {
        rep.lang = Some(lang.clone());
    }
    let representation_segmenttemplate_node =
        find_child_node_by_name(doc, Some(representation_node), "SegmentTemplate");
    let representation_baseurl_node =
        find_child_node_by_name(doc, Some(representation_node), "BaseURL");
    let representation_segmentlist_node =
        find_child_node_by_name(doc, Some(representation_node), "SegmentList");
    let rep_bandwidth_val = doc.xml_get_prop(representation_node, "bandwidth");
    let rep_dependencyid_val = doc.xml_get_prop(representation_node, "dependencyId");
    let mut rep_codecs_val = doc.xml_get_prop(representation_node, "codecs");
    if rep_codecs_val.is_none() {
        rep_codecs_val = adaptionset_node.and_then(|n| doc.xml_get_prop(n, "codecs"));
    }
    if let Some(val) = doc.xml_get_prop(representation_node, "id") {
        rep.id = Some(val);
    }

    let baseurl_nodes: [Option<usize>; 4] = [
        mpd_baseurl_node,
        period_baseurl_node,
        adaptionset_baseurl_node,
        representation_baseurl_node,
    ];

    ret = resolve_content_path(doc, url, &mut c.max_url_size, &baseurl_nodes, 4);
    eprintln!("DBG parse_manifest_representation: resolve_content_path ret={ret}");
    if ret <= 0 {
        return ret;
    }
    let id_len = rep.id.as_ref().map_or(0, |s| s.len()) as u64;
    let bw_len = rep_bandwidth_val.as_ref().map_or(0, |s| s.len()) as u64;
    ret = add_url_size(&mut c.max_url_size, id_len.wrapping_add(bw_len));
    if ret < 0 {
        return ret;
    }

    if representation_segmenttemplate_node.is_some()
        || fragment_template_node.is_some()
        || period_segmenttemplate_node.is_some()
    {
        let fragment_templates_tab: [Option<usize>; 5] = [
            representation_segmenttemplate_node,
            adaptionset_segmentlist_node,
            fragment_template_node,
            period_segmenttemplate_node,
            period_segmentlist_node,
        ];

        if let Some(val) =
            get_val_from_nodes_tab_opt(doc, &fragment_templates_tab, "initialization")
        {
            rep.init_section = Some(Fragment::default());
            let init = rep.init_section.as_mut().unwrap();
            ret = add_url_size(&mut c.max_url_size, val.len() as u64);
            if ret < 0 {
                return ret;
            }
            let url = get_content_url(
                doc,
                &baseurl_nodes,
                c.max_url_size,
                rep.id.as_deref(),
                rep_bandwidth_val.as_deref(),
                Some(&val),
            );
            match url {
                Some(u) => init.url = Some(u),
                None => return AVERROR_ENOMEM,
            }
            init.size = -1;
        }
        if let Some(val) = get_val_from_nodes_tab_opt(doc, &fragment_templates_tab, "media") {
            ret = add_url_size(&mut c.max_url_size, val.len() as u64);
            if ret < 0 {
                return ret;
            }
            rep.url_template = get_content_url(
                doc,
                &baseurl_nodes,
                c.max_url_size,
                rep.id.as_deref(),
                rep_bandwidth_val.as_deref(),
                Some(&val),
            );
        }
        if let Some(val) =
            get_val_from_nodes_tab_opt(doc, &fragment_templates_tab, "presentationTimeOffset")
        {
            let mut presentation_timeoffset = strtoll10(&val);
            if presentation_timeoffset < 0 {
                presentation_timeoffset = 0;
            }
            rep.presentation_timeoffset = presentation_timeoffset;
        }

        set_representation_sequence_base_info(doc, &mut rep, &fragment_templates_tab);
        if let Some(sup) = adaptionset_supplementalproperty_node {
            if let Some(scheme_id_uri) = doc.xml_get_prop(sup, "schemeIdUri") {
                let is_last_segment_number = av_strcasecmp(
                    &scheme_id_uri,
                    "http://dashif.org/guidelines/last-segment-number",
                ) == 0;
                if is_last_segment_number {
                    if let Some(val) = doc.xml_get_prop(sup, "value") {
                        rep.last_seq_no = strtoll10(&val).wrapping_sub(1);
                    } else {
                        // "Missing value attribute in adaptionset_supplementalproperty_node"
                    }
                }
            }
        }

        let mut fragment_timeline_node =
            find_child_node_by_name(doc, representation_segmenttemplate_node, "SegmentTimeline");
        if fragment_timeline_node.is_none() {
            fragment_timeline_node =
                find_child_node_by_name(doc, fragment_template_node, "SegmentTimeline");
        }
        if fragment_timeline_node.is_none() {
            fragment_timeline_node =
                find_child_node_by_name(doc, adaptionset_segmentlist_node, "SegmentTimeline");
        }
        if fragment_timeline_node.is_none() {
            fragment_timeline_node =
                find_child_node_by_name(doc, period_segmentlist_node, "SegmentTimeline");
        }
        ret = parse_segment_timeline_children(doc, &mut rep, fragment_timeline_node);
        if ret < 0 {
            return ret;
        }
    } else if representation_baseurl_node.is_some() && representation_segmentlist_node.is_none() {
        let seg = Fragment::default();
        rep.fragments.push(seg);
        let url = get_content_url(
            doc,
            &baseurl_nodes,
            c.max_url_size,
            rep.id.as_deref(),
            rep_bandwidth_val.as_deref(),
            None,
        );
        match url {
            Some(u) => rep.fragments.last_mut().unwrap().url = Some(u),
            None => return AVERROR_ENOMEM,
        }
        rep.fragments.last_mut().unwrap().size = -1;
    } else if let Some(representation_segmentlist_node) = representation_segmentlist_node {
        // TODO: https://www.brendanlong.com/the-structure-of-an-mpeg-dash-mpd.html
        let segmentlists_tab: [Option<usize>; 3] = [
            Some(representation_segmentlist_node),
            adaptionset_segmentlist_node,
            period_segmentlist_node,
        ];
        set_representation_sequence_base_info(doc, &mut rep, &segmentlists_tab);
        let mut fragmenturl_node = doc.xml_first_element_child(representation_segmentlist_node);
        while let Some(fun) = fragmenturl_node {
            let rep_id = rep.id.clone();
            ret = parse_manifest_segmenturlnode(
                c,
                doc,
                &mut rep,
                fun,
                &baseurl_nodes,
                rep_id.as_deref(),
                rep_bandwidth_val.as_deref(),
            );
            if ret < 0 {
                return ret;
            }
            fragmenturl_node = doc.xml_next_element_sibling(fun);
        }

        let mut fragment_timeline_node =
            find_child_node_by_name(doc, adaptionset_segmentlist_node, "SegmentTimeline");
        if fragment_timeline_node.is_none() {
            fragment_timeline_node =
                find_child_node_by_name(doc, period_segmentlist_node, "SegmentTimeline");
        }
        ret = parse_segment_timeline_children(doc, &mut rep, fragment_timeline_node);
        if ret < 0 {
            return ret;
        }
    } else {
        // "Unknown format of Representation node id '%s'"
        return 0;
    }

    let mut nb_timeline_segments: i64 = 0;
    for i in 0..rep.n_timelines() as usize {
        nb_timeline_segments = nb_timeline_segments
            .wrapping_add(av_clip64(rep.timelines[i].repeat, 0, i64::from(i32::MAX)).wrapping_add(1));
        if nb_timeline_segments > MAX_TIMELINE_SEGMENTS {
            // "Too many segments in SegmentTimeline"
            return AVERROR_INVALIDDATA;
        }
    }

    if rep.fragment_duration > 0 && rep.fragment_timescale == 0 {
        rep.fragment_timescale = 1;
    }
    rep.bandwidth = rep_bandwidth_val.as_deref().map_or(0, atoi);
    if let Some(dep) = &rep_dependencyid_val {
        rep.dependencyid = Some(dep.clone());
    }
    if let Some(codecs) = &rep_codecs_val {
        rep.codecs = Some(codecs.clone());
    }
    rep.framerate = AVRational::new(0, 0);
    if type_ == AVMEDIA_TYPE_VIDEO {
        if let Some(rep_framerate_val) = doc.xml_get_prop(representation_node, "frameRate") {
            match av_parse_video_rate(&rep_framerate_val) {
                Ok(r) => rep.framerate = r,
                Err(_) => {
                    // "Ignoring invalid frame rate '%s'"
                }
            }
        }
    }

    match type_ {
        AVMEDIA_TYPE_VIDEO => c.videos.push(Rc::new(RefCell::new(rep))),
        AVMEDIA_TYPE_AUDIO => c.audios.push(Rc::new(RefCell::new(rep))),
        AVMEDIA_TYPE_SUBTITLE => c.subtitles.push(Rc::new(RefCell::new(rep))),
        _ => {}
    }
    ret
}

/// `parse_manifest_adaptationset_attr()`.
fn parse_manifest_adaptationset_attr(
    doc: &XmlDoc,
    c: &mut DashCtx,
    adaptionset_node: Option<usize>,
) -> i32 {
    let Some(adaptionset_node) = adaptionset_node else {
        // "Cannot get AdaptionSet"
        return AVERROR_EINVAL;
    };
    c.adaptionset_lang = doc.xml_get_prop(adaptionset_node, "lang");
    0
}

/// `parse_manifest_adaptationset()`.
fn parse_manifest_adaptationset(
    doc: &mut XmlDoc,
    c: &mut DashCtx,
    url: &str,
    adaptionset_node: usize,
    mpd_baseurl_node: Option<usize>,
    period_baseurl_node: Option<usize>,
    period_segmenttemplate_node: Option<usize>,
    period_segmentlist_node: Option<usize>,
) -> i32 {
    let mut ret: i32 = 0;
    let mut fragment_template_node: Option<usize> = None;
    let mut content_component_node: Option<usize> = None;
    let mut adaptionset_baseurl_node: Option<usize> = None;
    let mut adaptionset_segmentlist_node: Option<usize> = None;
    let mut adaptionset_supplementalproperty_node: Option<usize> = None;

    ret = parse_manifest_adaptationset_attr(doc, c, Some(adaptionset_node));
    if ret < 0 {
        return ret;
    }

    let mut node = doc.xml_first_element_child(adaptionset_node);
    eprintln!("DBG parse_manifest_adaptationset({adaptionset_node}): loop start first={:?}", node);
    while let Some(n) = node {
        let name = doc.nodes[n].name.clone();
        eprintln!("DBG parse_manifest_adaptationset: node {} name={}", n, name);
        if av_strcasecmp(&name, "SegmentTemplate") == 0 {
            fragment_template_node = Some(n);
        } else if av_strcasecmp(&name, "ContentComponent") == 0 {
            content_component_node = Some(n);
        } else if av_strcasecmp(&name, "BaseURL") == 0 {
            adaptionset_baseurl_node = Some(n);
        } else if av_strcasecmp(&name, "SegmentList") == 0 {
            adaptionset_segmentlist_node = Some(n);
        } else if av_strcasecmp(&name, "SupplementalProperty") == 0 {
            adaptionset_supplementalproperty_node = Some(n);
        } else if av_strcasecmp(&name, "Representation") == 0 {
            eprintln!("DBG parse_manifest_adaptationset: -> representation({n})");
            ret = parse_manifest_representation(
                doc,
                c,
                url,
                n,
                Some(adaptionset_node),
                mpd_baseurl_node,
                period_baseurl_node,
                period_segmenttemplate_node,
                period_segmentlist_node,
                fragment_template_node,
                content_component_node,
                adaptionset_baseurl_node,
                adaptionset_segmentlist_node,
                adaptionset_supplementalproperty_node,
            );
            eprintln!("DBG parse_manifest_adaptationset: <- representation ret={ret}");
            if ret < 0 {
                break;
            }
        }
        node = doc.xml_next_element_sibling(n);
    }

    c.adaptionset_lang = None;
    ret
}

/// `av_dict_set(&c.metadata, key, val, 0)` on the `Option<AVDictionary>`.
fn metadata_set(c: &mut DashCtx, key: &str, val: &str) {
    let _ = av_dict_set(&mut c.metadata, Some(key), Some(val), 0);
}

/// `parse_programinformation()`.
fn parse_programinformation(doc: &XmlDoc, c: &mut DashCtx, node: usize) -> i32 {
    let mut node = doc.xml_first_element_child(node);
    while let Some(n) = node {
        let name = doc.nodes[n].name.clone();
        if av_strcasecmp(&name, "Title") == 0 {
            if let Some(val) = doc.xml_node_get_content(n) {
                metadata_set(c, "Title", &val);
            }
        } else if av_strcasecmp(&name, "Source") == 0 {
            if let Some(val) = doc.xml_node_get_content(n) {
                metadata_set(c, "Source", &val);
            }
        } else if av_strcasecmp(&name, "Copyright") == 0 {
            if let Some(val) = doc.xml_node_get_content(n) {
                metadata_set(c, "Copyright", &val);
            }
        }
        node = doc.xml_next_element_sibling(n);
    }
    0
}

/// Read the whole manifest AVIO into `data`. Returns 0 on a clean EOF, or the
/// read error / `AVERROR_INVALIDDATA` (the C `avio_read_to_bprint` +
/// `avio_feof` check).
fn read_manifest_all(io: &mut dyn AvioRead, data: &mut Vec<u8>) -> i32 {
    loop {
        let mut buf = [0u8; 4096];
        match io.avio_read(&mut buf) {
            Ok(0) => return 0,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if e == AVERROR_EOF => return 0,
            Err(e) => return e,
        }
    }
}

/// `parse_manifest()` (dashdec.c). `in_io` is the manifest AVIO (the caller's
/// `s->pb`); when `None` the manifest URL is opened with the local protocol
/// layer (the C `s->io_open`).
fn parse_manifest(
    c: &mut DashCtx,
    url: &str,
    in_io: Option<&mut dyn AvioRead>,
) -> i32 {
    let mut ret: i32 = 0;
    let mut close_in = false;
    let mut owned_io: Option<Box<dyn AvioRead + Send>> = None;

    let io: &mut dyn AvioRead = match in_io {
        Some(io) => io,
        None => {
            close_in = true;
            // av_dict_copy(&opts, c->avio_opts, 0); s->io_open(...)
            let mut opts: Option<AVDictionary> = None;
            let _ = av_dict_copy(&mut opts, c.avio_opts.as_ref(), 0);
            match open_url_io(url) {
                Ok(io) => {
                    owned_io = Some(io);
                    owned_io.as_mut().unwrap().as_mut()
                }
                Err(e) => return e,
            }
        }
    };

    // av_opt_get(in, "location", ...) < 0 -> c->base_url = av_strdup(url)
    // (location tracking is not modelled; see module docs).
    c.base_url = Some(url.to_string());
    c.manifest_url = url.to_string();

    let mut data: Vec<u8> = Vec::new();
    ret = read_manifest_all(io, &mut data);
    eprintln!("DBG parse_manifest: read_manifest_all ret={ret} len={}", data.len());
    if ret < 0 {
        // "Unable to read to manifest '%s'"
        if close_in {
            owned_io = None;
        }
        return ret;
    }
    if !io.avio_eof() {
        // "Unable to read to manifest '%s'"
        if close_in {
            owned_io = None;
        }
        return AVERROR_INVALIDDATA;
    }

    // xmlReadMemory(buf.str, buf.len, c->base_url, NULL, 0)
    let mut doc = match xml_read_memory(&data) {
        Ok(d) => d,
        Err(_) => {
            if close_in {
                owned_io = None;
            }
            return AVERROR_INVALIDDATA;
        }
    };
    eprintln!("DBG parse_manifest: xml_read_memory ok, nodes={}", doc.nodes.len());

    let root_element = doc.root;
    let mut node = root_element;
    if node.is_none() {
        // "Unable to parse '%s' - missing root node"
        if close_in {
            owned_io = None;
        }
        return AVERROR_INVALIDDATA;
    }
    let root = node.unwrap();
    if doc.nodes[root].node_type != XmlNodeType::Element
        || av_strcasecmp(&doc.nodes[root].name, "MPD") != 0
    {
        // "Unable to parse '%s' - wrong root node name"
        if close_in {
            owned_io = None;
        }
        return AVERROR_INVALIDDATA;
    }
    eprintln!("DBG parse_manifest: root ok, name={}", doc.nodes[root].name);

    let val = doc.xml_get_prop(root, "type");
    let Some(val) = val else {
        // "Unable to parse '%s' - missing type attrib"
        if close_in {
            owned_io = None;
        }
        return AVERROR_INVALIDDATA;
    };
    eprintln!("DBG parse_manifest: type={}", val);
    if av_strcasecmp(&val, "dynamic") == 0 {
        c.is_live = true;
    }

    // MPD attributes
    for attr in &doc.nodes[root].attrs {
        let name = attr.name.clone();
        let val = attr.value.clone();
        eprintln!("DBG parse_manifest: mpd attr {}={}", name, val);
        if av_strcasecmp(&name, "availabilityStartTime") == 0 {
            c.availability_start_time = get_utc_date_time_insec(&val);
        } else if av_strcasecmp(&name, "availabilityEndTime") == 0 {
            c.availability_end_time = get_utc_date_time_insec(&val);
        } else if av_strcasecmp(&name, "publishTime") == 0 {
            c.publish_time = get_utc_date_time_insec(&val);
        } else if av_strcasecmp(&name, "minimumUpdatePeriod") == 0 {
            c.minimum_update_period = i64::from(get_duration_insec(&val));
        } else if av_strcasecmp(&name, "timeShiftBufferDepth") == 0 {
            c.time_shift_buffer_depth = i64::from(get_duration_insec(&val));
        } else if av_strcasecmp(&name, "minBufferTime") == 0 {
            c.min_buffer_time = i64::from(get_duration_insec(&val));
        } else if av_strcasecmp(&name, "suggestedPresentationDelay") == 0 {
            c.suggested_presentation_delay = i64::from(get_duration_insec(&val));
        } else if av_strcasecmp(&name, "mediaPresentationDuration") == 0 {
            c.media_presentation_duration = i64::from(get_duration_insec(&val));
        }
    }

    eprintln!("DBG parse_manifest: -> find_child_node_by_name BaseURL");
    let tmp_node = find_child_node_by_name(&doc, Some(root), "BaseURL");
    eprintln!("DBG parse_manifest: <- find_child_node_by_name BaseURL = {:?}", tmp_node);
    let mpd_baseurl_node: usize = match tmp_node {
        Some(t) => doc.xml_copy_node(t),
        None => doc.xml_new_node("BaseURL"),
    };
    eprintln!("DBG parse_manifest: mpd_baseurl_node={mpd_baseurl_node}");

    // at now we can handle only one period, with the longest duration
    let mut period_node: Option<usize> = None;
    let mut period_duration_sec: u32 = 0;
    let mut period_start_sec: u32 = 0;
    node = doc.xml_first_element_child(root);
    eprintln!("DBG parse_manifest: period loop start, first child={:?}", node);
    while let Some(n) = node {
        let name = doc.nodes[n].name.clone();
        eprintln!("DBG parse_manifest: period-loop node {} name={}", n, name);
        if av_strcasecmp(&name, "Period") == 0 {
            period_duration_sec = 0;
            period_start_sec = 0;
            for attr in &doc.nodes[n].attrs {
                let aname = attr.name.clone();
                let aval = attr.value.clone();
                if av_strcasecmp(&aname, "duration") == 0 {
                    period_duration_sec = get_duration_insec(&aval);
                } else if av_strcasecmp(&aname, "start") == 0 {
                    period_start_sec = get_duration_insec(&aval);
                }
            }
            if period_duration_sec as u64 >= c.period_duration {
                period_node = Some(n);
                c.period_duration = u64::from(period_duration_sec);
                c.period_start = u64::from(period_start_sec);
                if c.period_start > 0 {
                    c.media_presentation_duration = c.period_duration as i64;
                }
            }
        } else if av_strcasecmp(&name, "ProgramInformation") == 0 {
            parse_programinformation(&doc, c, n);
        }
        node = doc.xml_next_element_sibling(n);
    }
    let Some(period_node) = period_node else {
        // "Unable to parse '%s' - missing Period node"
        if close_in {
            owned_io = None;
        }
        return AVERROR_INVALIDDATA;
    };

    let mut period_baseurl_node: Option<usize> = None;
    let mut period_segmenttemplate_node: Option<usize> = None;
    let mut period_segmentlist_node: Option<usize> = None;
    let mut adaptionset_node = doc.xml_first_element_child(period_node);
    eprintln!("DBG parse_manifest: adaptionset loop start, first={:?}", adaptionset_node);
    while let Some(an) = adaptionset_node {
        let name = doc.nodes[an].name.clone();
        eprintln!("DBG parse_manifest: adaptionset-loop node {} name={}", an, name);
        if av_strcasecmp(&name, "BaseURL") == 0 {
            period_baseurl_node = Some(an);
        } else if av_strcasecmp(&name, "SegmentTemplate") == 0 {
            period_segmenttemplate_node = Some(an);
        } else if av_strcasecmp(&name, "SegmentList") == 0 {
            period_segmentlist_node = Some(an);
        } else if av_strcasecmp(&name, "AdaptationSet") == 0 {
            eprintln!("DBG parse_manifest: -> parse_manifest_adaptationset({})", an);
            ret = parse_manifest_adaptationset(
                &mut doc,
                c,
                url,
                an,
                Some(mpd_baseurl_node),
                period_baseurl_node,
                period_segmenttemplate_node,
                period_segmentlist_node,
            );
            eprintln!("DBG parse_manifest: <- parse_manifest_adaptationset ret={ret}");
        }
        adaptionset_node = doc.xml_next_element_sibling(an);
    }

    // cleanup: xmlFreeDoc(doc) / xmlFreeNode(mpd_baseurl_node) — the arena is
    // dropped here; the mpd_baseurl copy lives in it.
    let _ = mpd_baseurl_node;
    if close_in {
        owned_io = None;
    }
    ret
}

/// `move_timelines()` (dashdec.c): move the timeline list from `src` to
/// `dest` (the C array-pointer move).
fn move_timelines(src: &mut PlsIo, dest: &mut PlsIo, c: &DashCtx) {
    free_timelines_list(dest);
    dest.timelines = std::mem::take(&mut src.timelines);
    dest.first_seq_no = src.first_seq_no;
    dest.last_seq_no = calc_max_seg_no(dest, c);
    src.timelines.clear();
    dest.cur_seq_no = src.cur_seq_no;
}

/// `move_segments()` (dashdec.c): move the fragment list from `src` to
/// `dest`.
fn move_segments(src: &mut PlsIo, dest: &mut PlsIo, c: &DashCtx) {
    free_fragment_list(dest);
    if src.start_number > dest.start_number.wrapping_add(dest.n_fragments() as i64) {
        dest.cur_seq_no = 0;
    } else {
        dest.cur_seq_no = dest
            .cur_seq_no
            .wrapping_add(src.start_number - dest.start_number);
        if dest.cur_seq_no < 0 {
            dest.cur_seq_no = 0;
        }
    }
    dest.fragments = std::mem::take(&mut src.fragments);
    // rep_dest->parent = rep_src->parent (not modelled)
    dest.last_seq_no = calc_max_seg_no(dest, c);
    src.fragments.clear();
}

/// `refresh_manifest()` (dashdec.c): re-parse the manifest and move the new
/// timelines/fragments into the live representations.
fn refresh_manifest(c: &mut DashCtx) -> i32 {
    let mut ret: i32 = 0;
    let n_videos = c.videos.len();
    let old_videos = std::mem::take(&mut c.videos);
    let n_audios = c.audios.len();
    let old_audios = std::mem::take(&mut c.audios);
    let n_subtitles = c.subtitles.len();
    let old_subtitles = std::mem::take(&mut c.subtitles);
    let base_url = c.base_url.take();

    c.base_url = None;
    let url = c.manifest_url.clone();
    ret = parse_manifest(c, &url, None);
    if ret != 0 {
        // goto finish
        return refresh_manifest_finish(c, ret, base_url, old_videos, old_audios, old_subtitles);
    }

    if c.videos.len() != n_videos {
        // "new manifest has mismatched no. of video representations"
        return AVERROR_INVALIDDATA;
    }
    if c.audios.len() != n_audios {
        // "new manifest has mismatched no. of audio representations"
        return AVERROR_INVALIDDATA;
    }
    if c.subtitles.len() != n_subtitles {
        // "new manifest has mismatched no. of subtitles representations"
        return AVERROR_INVALIDDATA;
    }

    for i in 0..n_videos {
        let new_rep = c.videos[i].clone();
        let old_rep = old_videos[i].clone();
        move_manifest_component(&new_rep, &old_rep, c);
    }
    for i in 0..n_audios {
        let new_rep = c.audios[i].clone();
        let old_rep = old_audios[i].clone();
        move_manifest_component(&new_rep, &old_rep, c);
    }
    for i in 0..n_subtitles {
        let new_rep = c.subtitles[i].clone();
        let old_rep = old_subtitles[i].clone();
        move_manifest_component(&new_rep, &old_rep, c);
    }

    refresh_manifest_finish(c, ret, base_url, old_videos, old_audios, old_subtitles)
}

/// The `finish:` label of `refresh_manifest`: restore the saved context.
fn refresh_manifest_finish(
    c: &mut DashCtx,
    ret: i32,
    base_url: Option<String>,
    old_videos: Vec<PlsIoRef>,
    old_audios: Vec<PlsIoRef>,
    old_subtitles: Vec<PlsIoRef>,
) -> i32 {
    if c.base_url.is_some() {
        // av_free(base_url)
        drop(base_url);
    } else {
        c.base_url = base_url;
    }
    if !c.subtitles.is_empty() {
        c.subtitles.clear();
    }
    if !c.audios.is_empty() {
        c.audios.clear();
    }
    if !c.videos.is_empty() {
        c.videos.clear();
    }
    c.subtitles = old_subtitles;
    c.audios = old_audios;
    c.videos = old_videos;
    ret
}

/// The per-component body of `refresh_manifest`'s move loops (videos, audios
/// and subtitles are identical).
fn move_manifest_component(new_rep: &PlsIoRef, old_rep: &PlsIoRef, c: &mut DashCtx) {
    {
        let cur = old_rep.borrow();
        if !cur.timelines.is_empty() && cur.fragment_timescale > 0 {
            let current_time = get_segment_start_time_based_on_timeline(&cur, cur.cur_seq_no)
                / cur.fragment_timescale;
            drop(cur);
            let mut ccur = new_rep.borrow_mut();
            let ft = ccur.fragment_timescale;
            let _ = ft;
            // ccur_video->cur_seq_no = calc_next_seg_no_from_timelines(ccur_video,
            //     currentTime * cur_video->fragment_timescale - 1);
            let cur_ft = old_rep.borrow().fragment_timescale;
            ccur.cur_seq_no = calc_next_seg_no_from_timelines(
                &ccur,
                current_time.wrapping_mul(cur_ft).wrapping_sub(1),
            );
            if ccur.cur_seq_no >= 0 {
                drop(ccur);
                let mut ccur = new_rep.borrow_mut();
                let mut cur = old_rep.borrow_mut();
                move_timelines(&mut ccur, &mut cur, c);
            }
        }
    }
    {
        let cur = old_rep.borrow();
        if !cur.fragments.is_empty() {
            drop(cur);
            let mut ccur = new_rep.borrow_mut();
            let mut cur = old_rep.borrow_mut();
            move_segments(&mut ccur, &mut cur, c);
        }
    }
}

/// `get_current_fragment()` (dashdec.c).
fn get_current_fragment(pls: &mut PlsIo, c: &mut DashCtx) -> Option<Fragment> {
    let mut reload_count = 0;

    while ff_check_interrupt(c) == 0 && pls.n_fragments() > 0 {
        if pls.cur_seq_no >= 0 && pls.cur_seq_no < pls.n_fragments() as i64 {
            let seg_ptr = pls.fragments[pls.cur_seq_no as usize].clone();
            let mut seg = Fragment::default();
            seg.url = seg_ptr.url.clone();
            seg.size = seg_ptr.size;
            seg.url_offset = seg_ptr.url_offset;
            return Some(seg);
        } else if c.is_live {
            if reload_count >= c.max_reload {
                // "Reached max manifest reloads (%d) at seq %"PRId64
                return None;
            }
            reload_count += 1;
            refresh_manifest(c);
        } else {
            break;
        }
    }
    let mut seg: Option<Fragment> = None;
    if c.is_live {
        let min_seq_no = calc_min_seg_no(c, pls);
        let max_seq_no = calc_max_seg_no(pls, c);

        if !pls.timelines.is_empty() || !pls.fragments.is_empty() {
            refresh_manifest(c);
        }
        if pls.cur_seq_no <= min_seq_no {
            // "old fragment: cur[%d] min[%d] max[%d]"
            pls.cur_seq_no = calc_cur_seg_no(c, pls);
        } else if pls.cur_seq_no > max_seq_no {
            // "new fragment: min[%d] max[%d]"
        }
        seg = Some(Fragment::default());
    } else if pls.cur_seq_no <= pls.last_seq_no {
        seg = Some(Fragment::default());
    }
    if let Some(seg) = seg.as_mut() {
        let Some(url_template) = pls.url_template.clone() else {
            // "Cannot get fragment, missing template URL"
            return None;
        };
        let start_time = get_segment_start_time_based_on_timeline(pls, pls.cur_seq_no);
        // ff_dash_fill_tmpl_params(tmpfilename, c->max_url_size, pls->url_template,
        //     0, pls->cur_seq_no, 0, start_time)
        let tmpfilename = dash_fill_tmpl_params(
            &url_template,
            0,
            pls.cur_seq_no as i32,
            0,
            start_time,
        );
        // seg->url = av_strireplace(pls->url_template, pls->url_template, tmpfilename)
        match av_strireplace(&url_template, &url_template, &tmpfilename) {
            Some(u) => seg.url = Some(u),
            None => {
                // "Unable to resolve template url '%s', try to use origin template"
                seg.url = Some(url_template);
            }
        }
        seg.size = -1;
    }
    seg
}

/// `ff_dash_fill_tmpl_params()` (libavformat/dash.c): substitute `$$`,
/// `$RepresentationID$`, `$Number$`, `$Bandwidth$` and `$Time$` (with optional
/// `%0[width]d` format tags) in the template. The C `buffer_size` truncation
/// is not enforced (unbounded `String`).
fn dash_fill_tmpl_params(
    template: &str,
    rep_id: i32,
    number: i32,
    bit_rate: i32,
    time: i64,
) -> String {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum TmplId {
        Escape,
        RepId,
        Number,
        Bandwidth,
        Time,
        Undefined,
    }

    /// `dash_read_tmpl_id()`: returns `(id_type, format_tag, next_pos)`.
    /// `format_tag` is `(zero_pad_width: Option<u32>, is_long)`.
    fn read_tmpl_id(
        template: &str,
        pos: usize,
    ) -> (TmplId, Option<u32>, bool, usize) {
        let bytes = template.as_bytes();
        // pos points at '$'
        if template[pos..].starts_with("$$") {
            return (TmplId::Escape, None, false, pos + 2);
        }
        if template[pos..].starts_with("$RepresentationID$") {
            return (TmplId::RepId, None, false, pos + 18);
        }
        let (id_type, prefix_len) = if template[pos..].starts_with("$Number") {
            (TmplId::Number, 7)
        } else if template[pos..].starts_with("$Bandwidth") {
            (TmplId::Bandwidth, 10)
        } else if template[pos..].starts_with("$Time") {
            (TmplId::Time, 5)
        } else {
            (TmplId::Undefined, 0)
        };
        if id_type == TmplId::Undefined {
            return (TmplId::Undefined, None, false, pos);
        }
        let after = pos + prefix_len;
        let is_long = id_type == TmplId::Time;
        if bytes.get(after) == Some(&b'$') {
            // no format tag
            return (id_type, None, is_long, after + 1);
        }
        // format tag: "%0" <digit> "d$"
        if template[after..].starts_with("%0") && bytes.get(after + 2).is_some_and(|b| b.is_ascii_digit()) {
            let width = (bytes[after + 2] - b'0') as u32;
            if template[after + 3..].starts_with("d$") {
                return (id_type, Some(width), is_long, after + 5);
            }
        }
        // "Failed to parse format-tag" warning
        (TmplId::Undefined, None, false, pos)
    }

    fn format_value(v: i64, width: Option<u32>) -> String {
        match width {
            Some(w) => format!("{v:0>width$}", width = w as usize),
            None => v.to_string(),
        }
    }

    let mut dst = String::new();
    let bytes = template.as_bytes();
    let mut t_cur = 0usize;
    while t_cur < bytes.len() {
        // t_next = strchr(t_cur, '$')
        let Some(rel) = template[t_cur..].find('$') else {
            dst.push_str(&template[t_cur..]);
            break;
        };
        let t_next = t_cur + rel;
        // copy everything up to the first '$'
        dst.push_str(&template[t_cur..t_next]);
        t_cur = t_next;
        if t_cur >= bytes.len() {
            break;
        }
        let (id_type, width, is_long, next_pos) = read_tmpl_id(template, t_cur);
        match id_type {
            TmplId::Escape => {
                dst.push('$');
            }
            TmplId::RepId => dst.push_str(&format_value(i64::from(rep_id), width)),
            TmplId::Number => dst.push_str(&format_value(i64::from(number), width)),
            TmplId::Bandwidth => dst.push_str(&format_value(i64::from(bit_rate), width)),
            TmplId::Time => dst.push_str(&format_value(time, width)),
            TmplId::Undefined => {
                // copy over one byte ('$') and advance
                dst.push('$');
            }
        }
        let _ = is_long;
        t_cur = if id_type == TmplId::Undefined {
            t_cur + 1
        } else {
            next_pos
        };
    }
    dst
}

/// `read_from_url()` (dashdec.c).
fn read_from_url(pls: &mut PlsIo, seg: &Fragment, buf: &mut [u8]) -> i32 {
    let mut buf_size = i32::try_from(buf.len()).unwrap_or(i32::MAX);
    /* limit read if the fragment was only a part of a file */
    if seg.size >= 0 {
        // FFMIN(buf_size, pls->cur_seg_size - pls->cur_seg_offset) (i64 -> i32)
        let limit = pls.cur_seg_size - pls.cur_seg_offset;
        buf_size = if i64::from(buf_size) < limit {
            buf_size
        } else {
            limit as i32
        };
        if buf_size <= 0 {
            return AVERROR_EOF;
        }
    }
    let Some(input) = pls.input.as_mut() else {
        return AVERROR_EOF;
    };
    // C avio_read returns AVERROR_EOF at EOF; the local AvioRead returns Ok(0).
    let ret = match input.avio_read(&mut buf[..buf_size.max(0) as usize]) {
        Ok(0) => AVERROR_EOF,
        Ok(n) => i32::try_from(n).unwrap_or(i32::MAX),
        Err(e) => e,
    };
    if ret > 0 {
        pls.cur_seg_offset += i64::from(ret);
    }
    ret
}

/// `open_input()` (dashdec.c).
fn open_input(c: &DashCtx, pls: &mut PlsIo, seg: &Fragment) -> i32 {
    let mut opts: Option<AVDictionary> = None;
    if seg.size >= 0 {
        /* try to restrict the HTTP request to the part we want */
        let _ = av_dict_set_int(&mut opts, Some("offset"), seg.url_offset, 0);
        let _ = av_dict_set_int(&mut opts, Some("end_offset"), seg.url_offset + seg.size, 0);
    }
    let base_url = c.base_url.clone().unwrap_or_default();
    let seg_url = seg.url.clone().unwrap_or_default();
    // ff_make_absolute_url(url, c->max_url_size, c->base_url, seg->url)
    let url = make_absolute_url(&base_url, &seg_url);
    let avio_opts = c.avio_opts.clone();
    let ret = open_url(c, &mut pls.input, &url, &avio_opts, &opts, None);
    pls.cur_seg_offset = 0;
    pls.cur_seg_size = seg.size;
    ret
}

/// `update_init_section()` (dashdec.c).
fn update_init_section(c: &DashCtx, pls: &mut PlsIo) -> i32 {
    const MAX_INIT_SECTION_SIZE: i64 = 1024 * 1024;
    if pls.init_section.is_none() || pls.init_sec_buf.is_some() {
        return 0;
    }
    let init_section = pls.init_section.clone().unwrap();
    let ret = open_input(c, pls, &init_section);
    if ret < 0 {
        // "Failed to open an initialization section"
        return ret;
    }
    let sec_size: i64;
    if init_section.size >= 0 {
        sec_size = init_section.size;
    } else {
        let urlsize = pls.input.as_mut().map_or(-1, |i| i.avio_size());
        if urlsize >= 0 {
            sec_size = urlsize;
        } else {
            sec_size = MAX_INIT_SECTION_SIZE;
        }
    }
    let sec_size = sec_size.min(MAX_INIT_SECTION_SIZE);
    // av_fast_malloc(&pls->init_sec_buf, &pls->init_sec_buf_size, sec_size)
    let mut buf: Option<Vec<u8>> = None;
    let mut size: u32 = 0;
    rustmpeg_util::av_fast_malloc(&mut buf, &mut size, sec_size.max(0) as usize);
    pls.init_sec_buf = buf;
    pls.init_sec_buf_size = size;
    let mut init_buf = pls.init_sec_buf.take().unwrap();
    let ret = read_from_url(pls, &init_section, &mut init_buf);
    pls.init_sec_buf = Some(init_buf);
    // ff_format_io_close(pls->parent, &pls->input)
    pls.input = None;
    if ret < 0 {
        return ret;
    }
    pls.init_sec_data_len = ret as u32;
    pls.init_sec_buf_read_offset = 0;
    0
}

/// `seek_data()` (dashdec.c): the component AVIO seek callback.
fn seek_data(pls: &mut PlsIo, offset: i64, whence: i32) -> i64 {
    if pls.n_fragments() != 0 && pls.init_sec_data_len == 0 {
        if let Some(input) = pls.input.as_mut() {
            return match input.avio_seek(offset, whence) {
                Ok(v) => v,
                Err(e) => i64::from(e),
            };
        }
    }
    i64::from(AVERROR_ENOSYS)
}

/// `read_data()` (dashdec.c): the component AVIO read callback.
fn read_data(pls: &mut PlsIo, c: &mut DashCtx, buf: &mut [u8]) -> i32 {
    let mut ret: i32 = 0;
    loop {
        if pls.input.is_none() {
            // free_fragment(&v->cur_seg)
            pls.cur_seg = None;
            pls.cur_seg = get_current_fragment(pls, c);
            if pls.cur_seg.is_none() {
                ret = AVERROR_EOF;
                break;
            }
            /* load/update Media Initialization Section, if any */
            ret = update_init_section(c, pls);
            if ret != 0 {
                break;
            }
            let seg = pls.cur_seg.clone().unwrap();
            ret = open_input(c, pls, &seg);
            if ret < 0 {
                if ff_check_interrupt(c) != 0 {
                    ret = AVERROR_EXIT;
                    break;
                }
                // "Failed to open fragment of playlist"
                pls.n_open_failures += 1;
                if pls.n_open_failures > c.max_reload {
                    // "Reached max consecutive fragment open failures (%d), giving up"
                    ret = AVERROR_EOF;
                    break;
                }
                pls.cur_seq_no += 1;
                continue;
            }
            pls.n_open_failures = 0;
        }

        if pls.init_sec_buf_read_offset < pls.init_sec_data_len {
            /* Push init section out first before first actual fragment */
            let copy_size = (pls.init_sec_data_len - pls.init_sec_buf_read_offset)
                .min(buf.len() as u32) as usize;
            let off = pls.init_sec_buf_read_offset as usize;
            {
                let b = pls.init_sec_buf.as_ref().unwrap();
                buf[..copy_size].copy_from_slice(&b[off..off + copy_size]);
            }
            pls.init_sec_buf_read_offset += copy_size as u32;
            ret = i32::try_from(copy_size).unwrap_or(i32::MAX);
            break;
        }

        /* check the v->cur_seg, if it is null, get current and double check */
        if pls.cur_seg.is_none() {
            pls.cur_seg = get_current_fragment(pls, c);
        }
        if pls.cur_seg.is_none() {
            ret = AVERROR_EOF;
            break;
        }
        let seg = pls.cur_seg.clone().unwrap();
        ret = read_from_url(pls, &seg, buf);
        if ret > 0 {
            break;
        }
        if c.is_live || pls.cur_seq_no < pls.last_seq_no {
            if pls.is_restart_needed == 0 {
                pls.cur_seq_no += 1;
            }
            pls.is_restart_needed = 1;
        }
        break;
    }
    ret
}

/// `read_data` as the component AVIO read_packet callback.
fn read_data_cb(opaque: &mut PlsRef, buf: &mut [u8]) -> i32 {
    let mut pls = opaque.pls.borrow_mut();
    let mut c = opaque.ctx.borrow_mut();
    read_data(&mut pls, &mut c, buf)
}

/// `seek_data` as the component AVIO seek callback.
fn seek_data_cb(opaque: &mut PlsRef, offset: i64, whence: i32) -> i64 {
    let mut pls = opaque.pls.borrow_mut();
    seek_data(&mut pls, offset, whence)
}

/// `nested_io_open()` (dashdec.c): external file opens from a fragment are
/// forbidden. Not modelled (the local demuxers do not call `io_open`); kept
/// for documentation.
fn nested_io_open(_s: &AVFormatContext, _url: &str) -> i32 {
    // "A DASH playlist item '%s' referred to an external file '%s'. Opening
    // this file was forbidden for security reasons"
    AVERROR_EPERM
}

/// `close_demux_for_component()` (dashdec.c).
fn close_demux_for_component(comp: &mut Comp) {
    // av_freep(&pls->pb.pub.buffer); memset(&pls->pb, 0, ...);
    comp.pb = None;
    // pls->ctx->pb = NULL; avformat_close_input(&pls->ctx);
    comp.ctx = None;
    comp.demux = None;
}

/// `DashIo`: `AvioRead` adapter over the component `AVIOContext`.
struct DashIo {
    pb: Rc<RefCell<AVIOContext<PlsRef>>>,
}

impl AvioRead for DashIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let r = self.pb.borrow_mut().avio_read(buf);
        if r == AVERROR_EOF {
            Ok(0)
        } else if r < 0 {
            Err(r)
        } else {
            Ok(r as usize)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            let r = self.pb.borrow_mut().avio_read(&mut b);
            if r == AVERROR_EOF {
                break;
            }
            if r < 0 {
                return Err(r);
            }
            if r == 0 {
                break;
            }
            buf[n] = b[0];
            n += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let r = self.pb.borrow_mut().avio_seek(offset, whence);
        if r < 0 {
            Err(r as i32)
        } else {
            Ok(r)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.pb.borrow_mut().avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.pb.borrow_mut().avio_size()
    }

    fn avio_eof(&self) -> bool {
        self.pb.borrow().eof_reached
    }
}

/// `reopen_demux_for_component()` (dashdec.c).
fn reopen_demux_for_component(
    s: &mut AVFormatContext,
    ctx_ref: &CtxRef,
    comp: &mut Comp,
) -> i32 {
    if comp.ctx.is_some() {
        close_demux_for_component(comp);
    }
    {
        let c = ctx_ref.borrow();
        if ff_check_interrupt(&c) != 0 {
            return AVERROR_EXIT;
        }
    }

    let mut nested_ctx = AVFormatContext::new("");
    let is_live = ctx_ref.borrow().is_live;

    // ffio_init_context(&pls->pb, avio_ctx_buffer, INITIAL_BUFFER_SIZE, 0,
    //     pls, read_data, NULL, c->is_live ? NULL : seek_data)
    let read_packet: ReadPacketFn<PlsRef> = Box::new(read_data_cb);
    let seek: Option<SeekFn<PlsRef>> = if is_live {
        None
    } else {
        Some(Box::new(seek_data_cb))
    };
    let mut pb = AVIOContext::ffio_init_context(
        vec![0u8; INITIAL_BUFFER_SIZE as usize],
        INITIAL_BUFFER_SIZE,
        false,
        PlsRef {
            pls: comp.pls.clone(),
            ctx: ctx_ref.clone(),
        },
        Some(read_packet),
        None,
        seek,
    );
    pb.seekable = 0;

    // ff_copy_whiteblacklists(pls->ctx, s)
    let ret = rustmpeg_format_core::avformat::ff_copy_whiteblacklists(&mut nested_ctx, s);
    if ret < 0 {
        return ret;
    }
    nested_ctx.flags = AVFMT_FLAG_CUSTOM_IO;
    // probesize / max_analyze_duration are not carried by the local context
    // (the C defaults 1024*4 / 4*AV_TIME_BASE are used by the probe path).

    // av_probe_input_buffer(&pls->pb.pub, &in_fmt, "", NULL, 0, 0)
    let mut fmt_idx: Option<usize> = None;
    let formats = sub_probe_formats();
    let ret = av_probe_input_buffer2(&mut pb, &mut fmt_idx, Some(""), 0, 0, &formats);
    if ret < 0 {
        // "Error when loading first fragment of playlist"
        return ret;
    }
    let Some(fmt_idx) = fmt_idx else {
        return AVERROR_INVALIDDATA;
    };
    let Some(fmt_name) = formats.get(fmt_idx).map(|f| f.name) else {
        return AVERROR_INVALIDDATA;
    };

    // pls->ctx->pb = &pls->pb.pub; pls->ctx->io_open = nested_io_open;
    // (the local AVFormatContext has no pb/io_open; the demuxer reads through
    // the DashIo adapter instead)
    let Some(ctor) = sub_demuxer_ctor(fmt_name) else {
        return AVERROR_DEMUXER_NOT_FOUND;
    };
    comp.demux = Some(ctor());
    comp.pb = Some(Rc::new(RefCell::new(pb)));
    comp.ctx = Some(nested_ctx);

    // avformat_open_input(&pls->ctx, "", in_fmt, &in_fmt_opts)
    let ret = {
        let demux = comp.demux.as_mut().unwrap();
        let ctx = comp.ctx.as_mut().unwrap();
        let mut io = DashIo {
            pb: comp.pb.clone().unwrap(),
        };
        demux.read_header(ctx, &mut io)
    };
    if let Err(e) = ret {
        return e;
    }
    let n_fragments = comp.pls.borrow().n_fragments();
    if n_fragments != 0 {
        let framerate = comp.pls.borrow().framerate;
        if framerate.den != 0 {
            for st in &mut comp.ctx.as_mut().unwrap().streams {
                st.r_frame_rate = framerate;
            }
        }
        // avformat_find_stream_info(pls->ctx, NULL)
        comp.ctx.as_mut().unwrap().deduce_timing();
    }
    0
}

/// `open_demux_for_component()` (dashdec.c).
fn open_demux_for_component(
    s: &mut AVFormatContext,
    ctx_ref: &CtxRef,
    comp: &mut Comp,
) -> i32 {
    comp.pls.borrow_mut().cur_seq_no = {
        let c = ctx_ref.borrow();
        let pls = comp.pls.borrow();
        calc_cur_seg_no(&c, &pls)
    };
    {
        let mut pls = comp.pls.borrow_mut();
        if pls.last_seq_no == 0 {
            let c = ctx_ref.borrow();
            pls.last_seq_no = calc_max_seg_no(&pls, &c);
        }
    }
    let ret = reopen_demux_for_component(s, ctx_ref, comp);
    if ret < 0 {
        return ret;
    }
    let stream_index = comp.pls.borrow().stream_index;
    let nb_streams = comp.ctx.as_ref().map_or(0, |c| c.streams.len());
    for i in 0..nb_streams {
        let ist = &comp.ctx.as_ref().unwrap().streams[i];
        let st = s.new_stream();
        st.id = i as i32 + stream_index;
        let ret = avcodec_parameters_copy(&mut st.codecpar, &ist.codecpar);
        if let Err(e) = ret {
            return e;
        }
        avpriv_set_pts_info(
            st,
            ist.pts_wrap_bits,
            ist.time_base.num as u32,
            ist.time_base.den as u32,
        );
        // copy disposition; FFStream.need_parsing is not modelled
        st.disposition = ist.disposition;
    }
    // LCEVC stream groups are not modelled (see module docs).
    0
}

/// `is_common_init_section_exist()` (dashdec.c).
fn is_common_init_section_exist(pls: &[PlsIoRef], n_pls: usize) -> i32 {
    if n_pls == 0 {
        return 0;
    }
    let first_init_section = match pls[0].borrow().init_section.clone() {
        Some(s) => s,
        None => return 0,
    };
    let url = first_init_section.url.clone();
    let url_offset = first_init_section.url_offset;
    let size = first_init_section.size;
    for i in 0..n_pls {
        let Some(init_section) = pls[i].borrow().init_section.clone() else {
            continue;
        };
        if init_section.url != url
            || init_section.url_offset != url_offset
            || init_section.size != size
        {
            return 0;
        }
    }
    1
}

/// `copy_init_section()` (dashdec.c).
fn copy_init_section(rep_dest: &mut PlsIo, rep_src: &PlsIo) -> i32 {
    let src_buf = rep_src.init_sec_buf.clone();
    let Some(src_buf) = src_buf else {
        // "Cannot alloc memory for init_sec_buf"
        return AVERROR_ENOMEM;
    };
    rep_dest.init_sec_buf = Some(src_buf);
    rep_dest.init_sec_buf_size = rep_src.init_sec_buf_size;
    rep_dest.init_sec_data_len = rep_src.init_sec_data_len;
    rep_dest.cur_timestamp = rep_src.cur_timestamp;
    0
}

/// `move_metadata()` (dashdec.c): move a `char **` into the stream metadata.
fn move_metadata(st: &mut AVStream, key: &str, value: &mut Option<String>) {
    if let Some(v) = value.take() {
        // av_dict_set(&st->metadata, key, v, AV_DICT_DONT_STRDUP_VAL): an
        // existing key is removed (swap-with-last) and the new entry appended.
        if let Some(pos) = st
            .metadata
            .iter()
            .position(|(k, _)| k.eq_ignore_ascii_case(key))
        {
            st.metadata.swap_remove(pos);
        }
        st.metadata.push((key.to_string(), v));
    }
}

// ---------------------------------------------------------------------------
// Sub-demuxer registry (the fragment formats this crate can demux)
// ---------------------------------------------------------------------------

/// One registered fragment demuxer: name, probe callback and constructor.
struct SubDemuxer {
    name: &'static str,
    probe: fn(&ProbeData<'_>) -> i32,
    ctor: fn() -> Box<dyn InputFormat + Send>,
}

fn probe_adx(pd: &ProbeData<'_>) -> i32 {
    AdxDemuxer::new().probe(pd.buf)
}
fn probe_aea(pd: &ProbeData<'_>) -> i32 {
    AeaDemuxer::new().probe(pd.buf)
}
fn probe_ast(pd: &ProbeData<'_>) -> i32 {
    AstDemuxer::new().probe(pd.buf)
}
fn probe_filmstrip(pd: &ProbeData<'_>) -> i32 {
    FilmstripDemuxer::new().probe(pd.buf)
}
fn probe_gif(pd: &ProbeData<'_>) -> i32 {
    GifDemuxer::new().probe(pd.buf)
}
fn probe_ico(pd: &ProbeData<'_>) -> i32 {
    IcoDemuxer::new().probe(pd.buf)
}
fn probe_msf(pd: &ProbeData<'_>) -> i32 {
    MsfDemuxer::new().probe(pd.buf)
}
fn probe_pvf(pd: &ProbeData<'_>) -> i32 {
    PvfDemuxer::new().probe(pd.buf)
}
fn probe_rso(pd: &ProbeData<'_>) -> i32 {
    RsoDemuxer::new().probe(pd.buf)
}
fn probe_siff(pd: &ProbeData<'_>) -> i32 {
    SiffDemuxer::new().probe(pd.buf)
}
fn probe_smjpeg(pd: &ProbeData<'_>) -> i32 {
    SmjpegDemuxer::new().probe(pd.buf)
}
fn probe_sox(pd: &ProbeData<'_>) -> i32 {
    SoxDemuxer::new().probe(pd.buf)
}
fn probe_tak(pd: &ProbeData<'_>) -> i32 {
    TakDemuxer::new().probe(pd.buf)
}
fn probe_vqf(pd: &ProbeData<'_>) -> i32 {
    VqfDemuxer::new().probe(pd.buf)
}
fn probe_wsd(pd: &ProbeData<'_>) -> i32 {
    WsdDemuxer::new().probe(pd.buf)
}
fn probe_yuv4mpeg(pd: &ProbeData<'_>) -> i32 {
    Yuv4mpegDemuxer::new().probe(pd.buf)
}

/// The local fragment demuxer registry, in probe order (ties keep the first,
/// like `probe_input_format_internal`'s `score > score_max`).
const SUB_DEMUXERS: &[SubDemuxer] = &[
    SubDemuxer {
        name: "yuv4mpegpipe",
        probe: probe_yuv4mpeg,
        ctor: || Box::new(Yuv4mpegDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "gif",
        probe: probe_gif,
        ctor: || Box::new(GifDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "ico",
        probe: probe_ico,
        ctor: || Box::new(IcoDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "adx",
        probe: probe_adx,
        ctor: || Box::new(AdxDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "tak",
        probe: probe_tak,
        ctor: || Box::new(TakDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "vqf",
        probe: probe_vqf,
        ctor: || Box::new(VqfDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "wsd",
        probe: probe_wsd,
        ctor: || Box::new(WsdDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "siff",
        probe: probe_siff,
        ctor: || Box::new(SiffDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "smjpeg",
        probe: probe_smjpeg,
        ctor: || Box::new(SmjpegDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "msf",
        probe: probe_msf,
        ctor: || Box::new(MsfDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "pvf",
        probe: probe_pvf,
        ctor: || Box::new(PvfDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "rso",
        probe: probe_rso,
        ctor: || Box::new(RsoDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "sox",
        probe: probe_sox,
        ctor: || Box::new(SoxDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "ast",
        probe: probe_ast,
        ctor: || Box::new(AstDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "aea",
        probe: probe_aea,
        ctor: || Box::new(AeaDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
    SubDemuxer {
        name: "filmstrip",
        probe: probe_filmstrip,
        ctor: || Box::new(FilmstripDemuxer::new()) as Box<dyn InputFormat + Send>,
    },
];

/// Build the [`ProbeInputFormat`] list for `av_probe_input_buffer2`.
fn sub_probe_formats() -> Vec<ProbeInputFormat> {
    SUB_DEMUXERS
        .iter()
        .map(|sd| ProbeInputFormat {
            name: sd.name,
            extensions: None,
            mime_type: None,
            flags: 0,
            read_probe: Some(sd.probe),
        })
        .collect()
}

/// Look up a fragment demuxer constructor by name.
fn sub_demuxer_ctor(name: &str) -> Option<fn() -> Box<dyn InputFormat + Send>> {
    SUB_DEMUXERS
        .iter()
        .find(|sd| sd.name == name)
        .map(|sd| sd.ctor)
}

// ---------------------------------------------------------------------------
// DashDemuxer
// ---------------------------------------------------------------------------

/// Which representation list a [`Comp`] belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListKind {
    Video,
    Audio,
    Subtitle,
}

/// The `dash` demuxer (`DASHContext` + the per-representation runtimes).
///
/// The AVOptions are public fields so callers can set them like `av_opt_set`
/// before `read_header`.
pub struct DashDemuxer {
    /// `allowed_extensions` (default `"aac,m4a,m4s,m4v,mov,mp4,webm,ts"`).
    pub allowed_extensions: String,
    /// `cenc_decryption_key` (default NULL).
    pub cenc_decryption_key: Option<String>,
    /// `cenc_decryption_keys` (default NULL).
    pub cenc_decryption_keys: Option<String>,
    /// `max_reload` (default 100).
    pub max_reload: i32,

    ctx: CtxRef,
    videos: Vec<Comp>,
    audios: Vec<Comp>,
    subtitles: Vec<Comp>,
}

impl DashDemuxer {
    /// `avformat_alloc_context` + the AVOption defaults.
    #[must_use]
    pub fn new() -> Self {
        let ctx = Rc::new(RefCell::new(DashCtx {
            allowed_extensions: "aac,m4a,m4s,m4v,mov,mp4,webm,ts".to_string(),
            max_reload: 100,
            max_url_size: MAX_URL_SIZE,
            ..Default::default()
        }));
        Self {
            allowed_extensions: "aac,m4a,m4s,m4v,mov,mp4,webm,ts".to_string(),
            cenc_decryption_key: None,
            cenc_decryption_keys: None,
            max_reload: 100,
            ctx,
            videos: Vec::new(),
            audios: Vec::new(),
            subtitles: Vec::new(),
        }
    }

    fn comps(&self, kind: ListKind) -> &Vec<Comp> {
        match kind {
            ListKind::Video => &self.videos,
            ListKind::Audio => &self.audios,
            ListKind::Subtitle => &self.subtitles,
        }
    }
    fn comps_mut(&mut self, kind: ListKind) -> &mut Vec<Comp> {
        match kind {
            ListKind::Video => &mut self.videos,
            ListKind::Audio => &mut self.audios,
            ListKind::Subtitle => &mut self.subtitles,
        }
    }
    fn get_comp(&self, kind: ListKind, i: usize) -> &Comp {
        &self.comps(kind)[i]
    }
    fn get_comp_mut(&mut self, kind: ListKind, i: usize) -> &mut Comp {
        &mut self.comps_mut(kind)[i]
    }
    fn get_pls(&self, kind: ListKind, i: usize) -> PlsIoRef {
        let c = self.ctx.borrow();
        match kind {
            ListKind::Video => c.videos[i].clone(),
            ListKind::Audio => c.audios[i].clone(),
            ListKind::Subtitle => c.subtitles[i].clone(),
        }
    }
    fn get_pls_mut(&self, kind: ListKind, i: usize) -> PlsIoRef {
        self.get_pls(kind, i)
    }
    fn comp_len(&self, kind: ListKind) -> usize {
        self.comps(kind).len()
    }

    /// `dash_read_header()` body.
    fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // c->interrupt_callback = &s->interrupt_callback (modelled as a
        // constant-0 flag); ffio_copy_url_options is not modelled.
        {
            let mut c = self.ctx.borrow_mut();
            c.allowed_extensions = self.allowed_extensions.clone();
            c.cenc_decryption_key = self.cenc_decryption_key.clone();
            c.cenc_decryption_keys = self.cenc_decryption_keys.clone();
            c.max_reload = self.max_reload;
            c.max_url_size = MAX_URL_SIZE;
            c.manifest_url = ctx.url.clone();
        }
        {
            let url = ctx.url.clone();
            let mut c = self.ctx.borrow_mut();
            let ret = parse_manifest(&mut c, &url, Some(io));
            if ret < 0 {
                return Err(ret);
            }
        }

        // Build the per-representation runtimes ([`Comp`]) from the parsed
        // representation lists. The C `struct representation` carries the
        // nested demuxer runtime inline; this port splits it out so the
        // read callback and the nested demuxer call never double-borrow.
        {
            let (videos, audios, subtitles) = {
                let c = self.ctx.borrow();
                (
                    c.videos.iter().map(|p| p.clone()).collect::<Vec<_>>(),
                    c.audios.iter().map(|p| p.clone()).collect::<Vec<_>>(),
                    c.subtitles.iter().map(|p| p.clone()).collect::<Vec<_>>(),
                )
            };
            self.videos = videos
                .into_iter()
                .map(|pls| Comp {
                    pls,
                    ctx: None,
                    demux: None,
                    pb: None,
                })
                .collect();
            self.audios = audios
                .into_iter()
                .map(|pls| Comp {
                    pls,
                    ctx: None,
                    demux: None,
                    pb: None,
                })
                .collect();
            self.subtitles = subtitles
                .into_iter()
                .map(|pls| Comp {
                    pls,
                    ctx: None,
                    demux: None,
                    pb: None,
                })
                .collect();
        }

        /* If this isn't a live stream, fill the total duration of the stream. */
        {
            let c = self.ctx.borrow();
            if !c.is_live {
                ctx.duration = c.media_presentation_duration.wrapping_mul(AV_TIME_BASE);
            }
            // else: av_dict_set(&c->avio_opts, "seekable", "0", 0) — not modelled
        }

        let n_videos = self.ctx.borrow().videos.len();
        if n_videos != 0 {
            let common = {
                let c = self.ctx.borrow();
                is_common_init_section_exist(&c.videos, n_videos)
            };
            self.ctx.borrow_mut().is_init_section_common_video = common != 0;
        }
        let n_audios = self.ctx.borrow().audios.len();
        if n_audios != 0 {
            let common = {
                let c = self.ctx.borrow();
                is_common_init_section_exist(&c.audios, n_audios)
            };
            self.ctx.borrow_mut().is_init_section_common_audio = common != 0;
        }
        let n_subtitles = self.ctx.borrow().subtitles.len();
        if n_subtitles != 0 {
            let common = {
                let c = self.ctx.borrow();
                is_common_init_section_exist(&c.subtitles, n_subtitles)
            };
            self.ctx.borrow_mut().is_init_section_common_subtitle = common != 0;
        }

        let mut stream_index: i32 = 0;
        for (kind, n) in [
            (ListKind::Video, n_videos),
            (ListKind::Audio, n_audios),
            (ListKind::Subtitle, n_subtitles),
        ] {
            let common = match kind {
                ListKind::Video => self.ctx.borrow().is_init_section_common_video,
                ListKind::Audio => self.ctx.borrow().is_init_section_common_audio,
                ListKind::Subtitle => self.ctx.borrow().is_init_section_common_subtitle,
            };
            for i in 0..n {
                if i > 0 && common {
                    // copy_init_section(rep, list[0])
                    let src = self.get_pls(kind, 0);
                    let dest = self.get_pls(kind, i);
                    let ret = copy_init_section(&mut dest.borrow_mut(), &src.borrow());
                    if ret < 0 {
                        return Err(ret);
                    }
                }
                self.get_pls_mut(kind, i).borrow_mut().stream_index = stream_index;
                let ret = {
                    let ctx_ref = self.ctx.clone();
                    open_demux_for_component(ctx, &ctx_ref, self.get_comp_mut(kind, i))
                };
                if ret < 0 {
                    return Err(ret);
                }
                let nb = self
                    .get_comp(kind, i)
                    .ctx
                    .as_ref()
                    .map_or(0, |c| c.streams.len()) as i32;
                if nb == 0 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                stream_index += nb;
            }
        }

        if stream_index == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        /* Create a program */
        if av_new_program(ctx, 0).is_none() {
            return Err(AVERROR_ENOMEM);
        }

        for (kind, n) in [
            (ListKind::Video, n_videos),
            (ListKind::Audio, n_audios),
            (ListKind::Subtitle, n_subtitles),
        ] {
            for i in 0..n {
                let nb = self
                    .get_comp(kind, i)
                    .ctx
                    .as_ref()
                    .map_or(0, |c| c.streams.len());
                let stream_index = self.get_pls(kind, i).borrow().stream_index;
                let mut assoc: Vec<usize> = Vec::with_capacity(nb);
                for j in 0..nb {
                    let idx = stream_index.wrapping_add(j as i32);
                    av_program_add_stream_index(ctx, 0, idx as u32);
                    assoc.push(idx as usize);
                }
                {
                    let pls_rc = self.get_pls_mut(kind, i);
                    let mut pls = pls_rc.borrow_mut();
                    pls.assoc_stream = assoc.clone();
                    pls.nb_assoc_stream = nb as i32;
                }
                let bandwidth = self.get_pls(kind, i).borrow().bandwidth;
                if bandwidth > 0 {
                    // av_dict_set_int(&rep->assoc_stream[0]->metadata, "variant_bitrate", bandwidth, 0)
                    stream_metadata_set_int(
                        &mut ctx.streams[assoc[0]],
                        "variant_bitrate",
                        i64::from(bandwidth),
                    );
                }
                // move_metadata(rep->assoc_stream[0], "id", &rep->id)
                let mut id = self.get_pls_mut(kind, i).borrow_mut().id.take();
                move_metadata(&mut ctx.streams[assoc[0]], "id", &mut id);
                if kind != ListKind::Video {
                    // move_metadata(..., "language", &rep->lang)
                    let mut lang = self.get_pls_mut(kind, i).borrow_mut().lang.take();
                    move_metadata(&mut ctx.streams[assoc[0]], "language", &mut lang);
                }
            }
        }

        // LCEVC stream groups are not modelled (see module docs).
        Ok(())
    }

    /// `recheck_discard_flags()`.
    fn recheck_discard_flags(&mut self, ctx: &mut AVFormatContext, kind: ListKind) {
        let n = self.comp_len(kind);
        for i in 0..n {
            let needed = {
                let pls = self.get_pls(kind, i);
                let pls = pls.borrow();
                let mut needed = pls.nb_assoc_stream == 0;
                for &a in &pls.assoc_stream {
                    if ctx.streams[a].discard < rustmpeg_format_core::context::discard::ALL {
                        needed = true;
                    }
                }
                needed
            };
            let has_ctx = self.get_comp(kind, i).ctx.is_some();
            if needed && !has_ctx {
                {
                    let pls_rc = self.get_pls_mut(kind, i);
                    let mut pls = pls_rc.borrow_mut();
                    pls.cur_seg_offset = 0;
                    pls.init_sec_buf_read_offset = 0;
                    /* Catch up */
                    let mut max_seq = pls.cur_seq_no;
                    for j in 0..n {
                        let seq = self.get_pls(kind, j).borrow().cur_seq_no;
                        if seq > max_seq {
                            max_seq = seq;
                        }
                    }
                    pls.cur_seq_no = max_seq;
                }
                let ctx_ref = self.ctx.clone();
                let _ = reopen_demux_for_component(ctx, &ctx_ref, self.get_comp_mut(kind, i));
            } else if !needed && has_ctx {
                close_demux_for_component(self.get_comp_mut(kind, i));
                self.get_pls_mut(kind, i).borrow_mut().input = None;
            }
        }
    }

    /// `dash_read_packet()`.
    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.recheck_discard_flags(ctx, ListKind::Video);
        self.recheck_discard_flags(ctx, ListKind::Audio);
        self.recheck_discard_flags(ctx, ListKind::Subtitle);

        // Pick the representation with the smallest cur_timestamp.
        let mut cur: Option<(ListKind, usize)> = None;
        let mut mints: i64 = 0;
        for kind in [ListKind::Video, ListKind::Audio, ListKind::Subtitle] {
            let n = self.comp_len(kind);
            for i in 0..n {
                if self.get_comp(kind, i).ctx.is_none() {
                    continue;
                }
                let ts = self.get_pls(kind, i).borrow().cur_timestamp;
                if cur.is_none() || ts < mints {
                    cur = Some((kind, i));
                    mints = ts;
                }
            }
        }
        let Some((kind, idx)) = cur else {
            return Err(AVERROR_EOF);
        };

        let mut ret: i32 = 0;
        while ff_check_interrupt(&self.ctx.borrow()) == 0 && ret == 0 {
            let read = {
                let comp = self.get_comp_mut(kind, idx);
                let mut io = DashIo {
                    pb: comp.pb.clone().expect("component pb"),
                };
                comp.demux
                    .as_mut()
                    .expect("component demux")
                    .read_packet(comp.ctx.as_mut().expect("component ctx"), &mut io)
            };
            match read {
                Ok(pkt) => {
                    let tb = self
                        .get_comp(kind, idx)
                        .ctx
                        .as_ref()
                        .expect("component ctx")
                        .streams[0]
                        .time_base;
                    let cur_timestamp = av_rescale(
                        pkt.pts,
                        i64::from(tb.num).wrapping_mul(90000),
                        i64::from(tb.den),
                    );
                    self.get_pls_mut(kind, idx).borrow_mut().cur_timestamp = cur_timestamp;
                    let stream_index = self.get_pls(kind, idx).borrow().stream_index;
                    let mut pkt = pkt;
                    pkt.stream_index = pkt.stream_index.wrapping_add(stream_index);
                    return Ok(pkt);
                }
                Err(e) => {
                    ret = e;
                    let is_restart = self.get_pls(kind, idx).borrow().is_restart_needed != 0;
                    if is_restart {
                        {
                            let pls_rc = self.get_pls_mut(kind, idx);
                            let mut pls = pls_rc.borrow_mut();
                            pls.cur_seg_offset = 0;
                            pls.init_sec_buf_read_offset = 0;
                            pls.is_restart_needed = 0;
                            pls.input = None;
                        }
                        let ctx_ref = self.ctx.clone();
                        ret = reopen_demux_for_component(ctx, &ctx_ref, self.get_comp_mut(kind, idx));
                    } else if ret == AVERROR_EOF {
                        close_demux_for_component(self.get_comp_mut(kind, idx));
                        self.get_pls_mut(kind, idx).borrow_mut().input = None;
                        // prevent recheck_discard_flags() from re-enabling the component
                        let assoc = self.get_pls(kind, idx).borrow().assoc_stream.clone();
                        for a in assoc {
                            ctx.streams[a].discard = rustmpeg_format_core::context::discard::ALL;
                        }
                        return Err(FFERROR_REDO);
                    }
                }
            }
        }
        Err(ret)
    }

    /// `dash_seek()` (single-representation helper). `flags` is only used by
    /// the C single-fragment `av_seek_frame(..., flags)`; the local
    /// `InputFormat::read_seek` carries no flags (see module docs).
    fn dash_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        kind: ListKind,
        idx: usize,
        seek_pos_msec: i64,
        _flags: i32,
        dry_run: bool,
    ) -> Result<(), i32> {
        let mut duration: i64 = 0;
        // single fragment mode
        {
            let pls = self.get_pls(kind, idx);
            let pls = pls.borrow();
            if pls.n_fragments() == 1 {
                drop(pls);
                {
                    let pls_rc = self.get_pls_mut(kind, idx);
                    let mut pls = pls_rc.borrow_mut();
                    pls.cur_timestamp = 0;
                    pls.cur_seg_offset = 0;
                }
                if dry_run {
                    return Ok(());
                }
                // ff_read_frame_flush(pls->ctx); av_seek_frame(pls->ctx, -1, seek_pos_msec*1000, flags)
                let comp = self.get_comp_mut(kind, idx);
                if let Some(c) = comp.ctx.as_mut() {
                    let _ = c;
                    // The local InputFormat::read_seek carries no flags; seek
                    // the nested demuxer to the millisecond position.
                    let ts = seek_pos_msec.wrapping_mul(1000);
                    let pb = comp.pb.clone().expect("component pb");
                    let mut io = DashIo { pb };
                    let demux = comp.demux.as_mut().expect("component demux");
                    demux.read_seek(c, &mut io, ts, false)?;
                }
                return Ok(());
            }
        }
        // ff_format_io_close(pls->parent, &pls->input)
        self.get_pls_mut(kind, idx).borrow_mut().input = None;

        let (n_timelines, fragment_timescale, fragment_duration, first_seq_no, last_seq_no) = {
            let pls = self.get_pls(kind, idx);
            let pls = pls.borrow();
            (
                pls.n_timelines(),
                pls.fragment_timescale,
                pls.fragment_duration,
                pls.first_seq_no,
                pls.last_seq_no,
            )
        };

        let mut cur_seq_no;
        if n_timelines > 0 && fragment_timescale > 0 {
            let mut num = first_seq_no;
            let pls = self.get_pls(kind, idx);
            let pls_b = pls.borrow();
            let mut found = false;
            'outer: for i in 0..n_timelines as usize {
                let tl = pls_b.timelines[i];
                if tl.starttime > 0 {
                    duration = tl.starttime;
                }
                duration = duration.wrapping_add(tl.duration);
                if seek_pos_msec < duration.wrapping_mul(1000) / fragment_timescale {
                    found = true;
                    break 'outer;
                }
                let mut j = 0i64;
                while j < tl.repeat {
                    duration = duration.wrapping_add(tl.duration);
                    num += 1;
                    if seek_pos_msec < duration.wrapping_mul(1000) / fragment_timescale {
                        found = true;
                        break 'outer;
                    }
                    j += 1;
                }
                num += 1;
            }
            let _ = found;
            drop(pls_b);
            cur_seq_no = if num > last_seq_no { last_seq_no } else { num };
        } else if fragment_duration > 0 {
            cur_seq_no = first_seq_no
                + (seek_pos_msec.wrapping_mul(fragment_timescale) / fragment_duration) / 1000;
            let c = cur_seq_no;
            cur_seq_no = c.max(first_seq_no);
        } else {
            // "dash_seek missing timeline or fragment_duration"
            cur_seq_no = first_seq_no;
        }
        {
            let pls_rc = self.get_pls_mut(kind, idx);
            let mut pls = pls_rc.borrow_mut();
            pls.cur_seq_no = cur_seq_no;
            pls.cur_timestamp = 0;
            pls.cur_seg_offset = 0;
            pls.init_sec_buf_read_offset = 0;
        }
        if !dry_run {
            let ctx_ref = self.ctx.clone();
            let r = reopen_demux_for_component(ctx, &ctx_ref, self.get_comp_mut(kind, idx));
            if r < 0 {
                return Err(r);
            }
        }
        Ok(())
    }
}

/// `av_dict_set_int(&st.metadata, key, value, 0)` on the `Vec<(String,String)>`
/// stream metadata stand-in.
fn stream_metadata_set_int(st: &mut AVStream, key: &str, value: i64) {
    let val = value.to_string();
    if let Some(pos) = st
        .metadata
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        st.metadata.swap_remove(pos);
    }
    st.metadata.push((key.to_string(), val));
}

/// `dash_probe()` (dashdec.c) as a free function.
fn dash_probe(data: &[u8]) -> i32 {
    let text = String::from_utf8_lossy(data);
    if !text.to_ascii_lowercase().contains("<mpd") {
        return 0;
    }
    let lower = text.to_ascii_lowercase();
    if lower.contains("dash:profile:isoff-on-demand:2011")
        || lower.contains("dash:profile:isoff-live:2011")
        || lower.contains("dash:profile:isoff-live:2012")
        || lower.contains("dash:profile:isoff-main:2011")
        || lower.contains("3gpp:pss:profile:dash1")
    {
        return probe_score::MAX;
    }
    if lower.contains("dash:profile") {
        return probe_score::MAX;
    }
    0
}

impl Default for DashDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for DashDemuxer {
    /// `dash_probe()`.
    fn probe(&self, data: &[u8]) -> i32 {
        dash_probe(data)
    }

    fn name(&self) -> &'static str {
        "dash"
    }

    fn long_name(&self) -> &'static str {
        "Dynamic Adaptive Streaming over HTTP"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        ctx.format_name = "dash".to_string();
        ctx.format_long_name = "Dynamic Adaptive Streaming over HTTP".to_string();
        self.read_header_impl(ctx, io)
    }

    /// `dash_read_packet()`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.read_packet_impl(ctx, io)
    }

    /// `dash_read_seek()` adapted to the local trait (stream_index = 0,
    /// flags = by_bytes ? AVSEEK_FLAG_BYTE : 0; see module docs).
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags: i32 = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        let tb_den = ctx
            .streams
            .first()
            .map_or(1, |s| s.time_base.den);
        let backward = flags & AVSEEK_FLAG_BACKWARD != 0;
        let seek_pos_msec = av_rescale_rnd(
            ts,
            1000,
            i64::from(tb_den),
            if backward { AV_ROUND_DOWN } else { AV_ROUND_UP },
        );
        if by_bytes {
            return Err(AVERROR_ENOSYS);
        }
        let is_live = self.ctx.borrow().is_live;
        if is_live {
            return Err(AVERROR_ENOSYS);
        }
        let n_videos = self.comp_len(ListKind::Video);
        let n_audios = self.comp_len(ListKind::Audio);
        let n_subtitles = self.comp_len(ListKind::Subtitle);
        let mut ret: i32 = 0;
        for i in 0..n_videos {
            if ret == 0 {
                let dry = self.get_comp(ListKind::Video, i).ctx.is_none();
                ret = match self.dash_seek(ctx, ListKind::Video, i, seek_pos_msec, flags, dry) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
            }
        }
        for i in 0..n_audios {
            if ret == 0 {
                let dry = self.get_comp(ListKind::Audio, i).ctx.is_none();
                ret = match self.dash_seek(ctx, ListKind::Audio, i, seek_pos_msec, flags, dry) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
            }
        }
        for i in 0..n_subtitles {
            if ret == 0 {
                let dry = self.get_comp(ListKind::Subtitle, i).ctx.is_none();
                ret = match self.dash_seek(ctx, ListKind::Subtitle, i, seek_pos_msec, flags, dry) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
            }
        }
        if ret < 0 {
            Err(ret)
        } else {
            Ok(())
        }
    }

    /// `dash_close()`.
    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.videos.clear();
        self.audios.clear();
        self.subtitles.clear();
        {
            let mut c = self.ctx.borrow_mut();
            c.avio_opts = None;
            c.base_url = None;
            c.videos.clear();
            c.audios.clear();
            c.subtitles.clear();
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;

    fn tl(starttime: i64, repeat: i64, duration: i64) -> Timeline {
        Timeline {
            starttime,
            repeat,
            duration,
        }
    }

    #[test]
    fn duration_insec_iso8601() {
        assert_eq!(get_duration_insec("PT1M30S"), 90);
        assert_eq!(get_duration_insec("PT1H"), 3600);
        assert_eq!(get_duration_insec("P1D"), 86400);
        assert_eq!(get_duration_insec("PT0S"), 0);
        assert_eq!(get_duration_insec("P1DT2H3M4S"), 93784);
        assert_eq!(get_duration_insec("PT1.5S"), 1);
        assert_eq!(get_duration_insec("PT"), 0);
        assert_eq!(get_duration_insec("garbage"), 0);
        assert_eq!(get_duration_insec("P0D"), 0);
    }

    #[test]
    fn utc_date_time_insec() {
        assert_eq!(get_utc_date_time_insec("1970-01-01T00:00:00Z"), 0);
        assert_eq!(get_utc_date_time_insec("2024-01-01T00:00:00Z"), 1_704_067_200);
        assert_eq!(get_utc_date_time_insec("2000-02-29T12:00:00Z"), 951_825_600);
        // wrong format: the C code logs and builds a tm from zeros (year 0).
        let _ = get_utc_date_time_insec("not-a-date");
    }

    #[test]
    fn segment_start_time_based_on_timeline() {
        // Two S elements: {t=0,d=10} then {t=20,d=10,r=2}. The second S's
        // starttime overrides the accumulated time (a discontinuity).
        let mut pls = PlsIo::default();
        pls.first_seq_no = 0;
        pls.timelines = vec![tl(0, 0, 10), tl(20, 2, 10)];
        assert_eq!(get_segment_start_time_based_on_timeline(&pls, 0), 0);
        assert_eq!(get_segment_start_time_based_on_timeline(&pls, 1), 20);
        assert_eq!(get_segment_start_time_based_on_timeline(&pls, 2), 30);
        assert_eq!(get_segment_start_time_based_on_timeline(&pls, 3), 40);
        // beyond the end: the C loop falls through and returns the last start_time
        assert_eq!(get_segment_start_time_based_on_timeline(&pls, 4), 50);
        assert_eq!(get_segment_start_time_based_on_timeline(&pls, 9), 50);
        // repeat == -1 mode
        let mut pls2 = PlsIo::default();
        pls2.first_seq_no = 0;
        pls2.timelines = vec![tl(0, -1, 10)];
        assert_eq!(get_segment_start_time_based_on_timeline(&pls2, 3), 30);
        // first_seq_no offset
        let mut pls3 = PlsIo::default();
        pls3.first_seq_no = 5;
        pls3.timelines = vec![tl(0, 0, 10)];
        assert_eq!(get_segment_start_time_based_on_timeline(&pls3, 5), 0);
        assert_eq!(get_segment_start_time_based_on_timeline(&pls3, 6), 10);
    }

    #[test]
    fn next_seg_no_from_timelines() {
        let mut pls = PlsIo::default();
        pls.first_seq_no = 0;
        pls.timelines = vec![tl(0, 0, 10), tl(20, 2, 10)];
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 0), 1);
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 5), 1);
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 15), 1);
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 25), 2);
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 35), 3);
        // past the end: -1
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 45), -1);
        assert_eq!(calc_next_seg_no_from_timelines(&pls, 1000), -1);
    }

    #[test]
    fn max_seg_no() {
        // n_fragments mode
        let mut pls = PlsIo::default();
        pls.first_seq_no = 5;
        pls.fragments = vec![Fragment::default(); 3];
        let c = DashCtx::default();
        assert_eq!(calc_max_seg_no(&pls, &c), 7);
        // n_timelines mode
        let mut pls = PlsIo::default();
        pls.first_seq_no = 0;
        pls.timelines = vec![tl(0, 0, 10), tl(20, 2, 10)];
        assert_eq!(calc_max_seg_no(&pls, &c), 3);
        // fragment_duration mode (VOD)
        let mut pls = PlsIo::default();
        pls.first_seq_no = 0;
        pls.fragment_duration = 10;
        pls.fragment_timescale = 1;
        let mut c = DashCtx::default();
        c.media_presentation_duration = 100;
        assert_eq!(calc_max_seg_no(&pls, &c), 10);
        // repeat == -1 mode uses av_rescale(period_duration, timescale, duration)
        let mut pls = PlsIo::default();
        pls.first_seq_no = 0;
        pls.timelines = vec![tl(0, -1, 10)];
        pls.fragment_timescale = 1;
        let mut c = DashCtx::default();
        c.period_duration = 100;
        assert_eq!(calc_max_seg_no(&pls, &c), 10);
    }

    #[test]
    fn probe_scores() {
        assert_eq!(dash_probe(b"<MPD></MPD>"), 0);
        assert_eq!(
            dash_probe(b"<MPD profiles=\"urn:mpeg:dash:profile:isoff-live:2011\"></MPD>"),
            100
        );
        assert_eq!(
            dash_probe(b"<MPD profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\"></MPD>"),
            100
        );
        assert_eq!(dash_probe(b"<MPD profiles=\"dash:profile:x\"></MPD>"), 100);
        assert_eq!(dash_probe(b"<mpd profiles=\"DASH:PROFILE:x\"></mpd>"), 100);
        assert_eq!(dash_probe(b"not a manifest"), 0);
    }

    #[test]
    fn fragment_range_parsing() {
        let f = get_fragment(None).unwrap();
        assert_eq!(f.size, -1);
        assert_eq!(f.url_offset, 0);
        let f = get_fragment(Some("100-200")).unwrap();
        assert_eq!(f.url_offset, 100);
        assert_eq!(f.size, 101);
        // no '-' -> NULL (the C av_strtok saveptr is NULL)
        assert!(get_fragment(Some("100")).is_none());
        assert!(get_fragment(Some("")).is_none());
        // trailing '-' -> saveptr is the empty string (size wraps negative)
        let f = get_fragment(Some("100-")).unwrap();
        assert_eq!(f.url_offset, 100);
        assert_eq!(f.size, -122);
    }

    #[test]
    fn fill_tmpl_params() {
        assert_eq!(
            dash_fill_tmpl_params("seg$Number$.m4s", 0, 5, 0, 0),
            "seg5.m4s"
        );
        assert_eq!(
            dash_fill_tmpl_params("seg$Number%05d$.m4s", 0, 5, 0, 0),
            "seg00005.m4s"
        );
        assert_eq!(
            dash_fill_tmpl_params("seg$Time$.m4s", 0, 0, 0, 12345),
            "seg12345.m4s"
        );
        assert_eq!(
            dash_fill_tmpl_params("seg$Time%03d$.m4s", 0, 0, 0, 42),
            "seg042.m4s"
        );
        assert_eq!(
            dash_fill_tmpl_params("seg$$Number$.m4s", 0, 5, 0, 0),
            "seg$Number$.m4s"
        );
        assert_eq!(
            dash_fill_tmpl_params("seg$Bandwidth$.m4s", 0, 0, 0, 0),
            "seg0.m4s"
        );
        assert_eq!(
            dash_fill_tmpl_params("seg$RepresentationID$.m4s", 7, 0, 0, 0),
            "seg7.m4s"
        );
        assert_eq!(dash_fill_tmpl_params("plain", 0, 0, 0, 0), "plain");
    }

    #[test]
    fn xml_parse_simple() {
        let doc = xml_read_memory(b"<MPD type=\"static\"><Period><BaseURL>http://x/</BaseURL></Period></MPD>")
            .unwrap();
        let root = doc.root.unwrap();
        assert_eq!(doc.nodes[root].name, "MPD");
        assert_eq!(doc.xml_get_prop(root, "type").as_deref(), Some("static"));
        let period = doc.xml_first_element_child(root).unwrap();
        assert_eq!(doc.nodes[period].name, "Period");
        let base = doc.xml_first_element_child(period).unwrap();
        assert_eq!(doc.nodes[base].name, "BaseURL");
        assert_eq!(
            doc.xml_node_get_content(base).as_deref(),
            Some("http://x/")
        );
    }

    #[test]
    fn xml_entities_and_cdata() {
        let doc = xml_read_memory(b"<a>x&amp;y&#65;&#x42;<![CDATA[raw<&]]></a>").unwrap();
        let root = doc.root.unwrap();
        assert_eq!(
            doc.xml_node_get_content(root).as_deref(),
            Some("x&yABraw<&")
        );
    }

    #[test]
    fn xml_malformed() {
        assert!(xml_read_memory(b"<a><b></a>").is_err());
        assert!(xml_read_memory(b"not xml").is_err());
        assert!(xml_read_memory(b"<a>&undefined;</a>").is_err());
        assert!(xml_read_memory(b"").is_err());
    }

    #[test]
    fn xml_node_set_content_verbatim() {
        let mut doc = xml_read_memory(b"<a>&amp;</a>").unwrap();
        let root = doc.root.unwrap();
        // parser decodes &amp; -> &
        assert_eq!(doc.xml_node_get_content(root).as_deref(), Some("&"));
        // xmlNodeSetContent stores the escaped string verbatim (no re-parse)
        doc.xml_node_set_content(root, "&amp;");
        assert_eq!(doc.xml_node_get_content(root).as_deref(), Some("&amp;"));
    }

    #[test]
    fn make_absolute_url_cases() {
        assert_eq!(
            make_absolute_url("http://example.com/dash/", "seg.m4s"),
            "http://example.com/dash/seg.m4s"
        );
        assert_eq!(
            make_absolute_url("http://example.com/dash/", "/seg.m4s"),
            "http://example.com/seg.m4s"
        );
        assert_eq!(
            make_absolute_url("http://example.com/dash/", "http://other.com/x"),
            "http://other.com/x"
        );
        assert_eq!(
            make_absolute_url("http://example.com/dash/", "../up.m4s"),
            "http://example.com/up.m4s"
        );
        assert_eq!(make_absolute_url("", "a/b"), "/a/b");
    }

    #[test]
    fn add_url_size_aligns() {
        let mut sz = 0i32;
        assert_eq!(add_url_size(&mut sz, 1), 0);
        assert_eq!(sz, 64);
        assert_eq!(add_url_size(&mut sz, 1), 0);
        assert_eq!(sz, 128);
        // overflow -> ERANGE
        let mut sz = i32::MAX;
        assert_eq!(add_url_size(&mut sz, 1), AVERROR_ERANGE);
    }

    /// A full VOD manifest parse: SegmentTemplate, 2 representations (video +
    /// audio), checking the parsed representation fields.
    #[test]
    fn parse_manifest_vod_segmenttemplate() {
        let mpd = b"<?xml version=\"1.0\"?>
<MPD xmlns=\"urn:mpeg:DASH:schema:MPD:2011\" type=\"static\" mediaPresentationDuration=\"PT10S\" minBufferTime=\"PT1S\" profiles=\"urn:mpeg:dash:profile:isoff-live:2011\">
  <Period>
    <AdaptationSet mimeType=\"video/raw\">
      <Representation id=\"v1\" bandwidth=\"1000\">
        <SegmentTemplate media=\"video$Number$.m4s\" startNumber=\"0\" duration=\"5\" timescale=\"1\"/>
      </Representation>
    </AdaptationSet>
    <AdaptationSet mimeType=\"audio/raw\">
      <Representation id=\"a1\" bandwidth=\"2000\">
        <SegmentTemplate media=\"audio$Number$.m4s\" startNumber=\"0\" duration=\"5\" timescale=\"1\"/>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>";
        let mut ctx = AVFormatContext::new("manifest.mpd");
        let mut c = DashCtx::default();
        c.max_url_size = MAX_URL_SIZE;
        let mut io = MemoryIo::from_slice(mpd);
        let ret = parse_manifest(&mut c, "manifest.mpd", Some(&mut io));
        assert_eq!(ret, 0);
        assert!(!c.is_live);
        assert_eq!(c.media_presentation_duration, 10);
        assert_eq!(c.min_buffer_time, 1);
        assert_eq!(c.videos.len(), 1);
        assert_eq!(c.audios.len(), 1);
        {
            let v = c.videos[0].borrow();
            assert_eq!(v.id.as_deref(), Some("v1"));
            assert_eq!(v.bandwidth, 1000);
            assert_eq!(v.fragment_duration, 5);
            assert_eq!(v.fragment_timescale, 1);
            assert_eq!(v.first_seq_no, 0);
            assert_eq!(v.url_template.as_deref(), Some("video$Number$.m4s"));
        }
        {
            let a = c.audios[0].borrow();
            assert_eq!(a.id.as_deref(), Some("a1"));
            assert_eq!(a.bandwidth, 2000);
            assert_eq!(a.url_template.as_deref(), Some("audio$Number$.m4s"));
        }
    }

    /// SegmentTimeline parsing: `<S t="0" d="10" r="2"/>`.
    #[test]
    fn parse_manifest_segment_timeline() {
        let mpd = b"<MPD type=\"static\" mediaPresentationDuration=\"PT10S\">
  <Period>
    <AdaptationSet mimeType=\"video/raw\">
      <Representation id=\"v1\" bandwidth=\"1\">
        <SegmentTemplate media=\"v$Number$.m4s\" startNumber=\"0\" timescale=\"1\">
          <SegmentTimeline><S t=\"0\" d=\"10\" r=\"2\"/></SegmentTimeline>
        </SegmentTemplate>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>";
        let mut ctx = AVFormatContext::new("manifest.mpd");
        let mut c = DashCtx::default();
        c.max_url_size = MAX_URL_SIZE;
        let mut io = MemoryIo::from_slice(mpd);
        let ret = parse_manifest(&mut c, "manifest.mpd", Some(&mut io));
        assert_eq!(ret, 0);
        assert_eq!(c.videos.len(), 1);
        let v = c.videos[0].borrow();
        assert_eq!(v.n_timelines(), 1);
        assert_eq!(v.timelines[0].starttime, 0);
        assert_eq!(v.timelines[0].repeat, 2);
        assert_eq!(v.timelines[0].duration, 10);
        // calc_max_seg_no: first + n_timelines - 1 + repeat = 0 + 1 - 1 + 2 = 2
        assert_eq!(calc_max_seg_no(&v, &c), 2);
    }

    /// SegmentList with Initialization + SegmentURL media ranges.
    #[test]
    fn parse_manifest_segment_list() {
        let mpd = b"<MPD type=\"static\" mediaPresentationDuration=\"PT10S\">
  <Period>
    <AdaptationSet mimeType=\"video/raw\">
      <Representation id=\"v1\" bandwidth=\"1\">
        <SegmentList timescale=\"1\" duration=\"5\">
          <Initialization sourceURL=\"init.mp4\"/>
          <SegmentURL media=\"seg0.m4s\" mediaRange=\"0-99\"/>
          <SegmentURL media=\"seg1.m4s\"/>
        </SegmentList>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>";
        let mut ctx = AVFormatContext::new("manifest.mpd");
        let mut c = DashCtx::default();
        c.max_url_size = MAX_URL_SIZE;
        let mut io = MemoryIo::from_slice(mpd);
        let ret = parse_manifest(&mut c, "manifest.mpd", Some(&mut io));
        assert_eq!(ret, 0);
        assert_eq!(c.videos.len(), 1);
        let v = c.videos[0].borrow();
        assert_eq!(v.n_fragments(), 2);
        assert!(v.init_section.is_some());
        let init = v.init_section.as_ref().unwrap();
        assert_eq!(init.url.as_deref(), Some("init.mp4"));
        assert_eq!(v.fragments[0].url.as_deref(), Some("seg0.m4s"));
        assert_eq!(v.fragments[0].url_offset, 0);
        assert_eq!(v.fragments[0].size, 100);
        assert_eq!(v.fragments[1].url.as_deref(), Some("seg1.m4s"));
        assert_eq!(v.fragments[1].size, -1);
    }

    /// resolve_content_path / get_content_url: BaseURL resolution and the
    /// $RepresentationID$ / $Bandwidth$ substitution.
    #[test]
    fn resolve_content_path_and_content_url() {
        let mpd = b"<MPD type=\"static\" mediaPresentationDuration=\"PT10S\">
  <BaseURL>http://example.com/dash/</BaseURL>
  <Period>
    <AdaptationSet mimeType=\"video/raw\">
      <Representation id=\"v1\" bandwidth=\"1000\">
        <SegmentTemplate media=\"$RepresentationID$/$Bandwidth$/seg$Number$.m4s\" startNumber=\"0\" duration=\"5\" timescale=\"1\"/>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>";
        let mut ctx = AVFormatContext::new("manifest.mpd");
        let mut c = DashCtx::default();
        c.max_url_size = MAX_URL_SIZE;
        let mut io = MemoryIo::from_slice(mpd);
        let ret = parse_manifest(&mut c, "manifest.mpd", Some(&mut io));
        assert_eq!(ret, 0);
        assert_eq!(c.videos.len(), 1);
        let v = c.videos[0].borrow();
        // The template had $RepresentationID$/$Bandwidth$ substituted by
        // get_content_url (against the resolved BaseURL).
        let tmpl = v.url_template.as_deref().unwrap();
        assert!(tmpl.contains("v1/1000/seg$Number$.m4s"), "template: {tmpl}");
    }
}



