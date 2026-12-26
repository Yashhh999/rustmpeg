/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! Port of `fftools/graph/graphprint.c` / `graphprint.h` from FFmpeg release/9.1.
//!
//! C original: prints filtergraph details as structured sections
//! (default/compact/flat/ini/json/xml/mermaid) via the AVTextFormat/
//! AVTextWriter infrastructure.
//!
//! ## Differences / limits
//!
//! * No `unsafe`.
//! * The full C implementation depends on ffmpeg's internal FilterGraph/
//!   InputFilter/OutputFilter/Stream/InputFile/OutputFile objects and on the
//!   AVTextFormat section machinery. This Rust port preserves the section ID
//!   schema and provides a feasible textual/mermaid-like printer for simple
//!   graph descriptions (names, filters, links) so the data model is testable
//!   without binding to ffmpeg-internal structs.
//! * The record/replay mechanism from C is not ported because this port prints
//!   directly from the Rust graph model.
//! * Options (`GraphPrintOptions`) are ported as a data structure.

use std::fmt::Write as _;

/// `SectionID` (graphprint.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SectionId {
    Root = 0,
    Filtergraphs,
    Filtergraph,
    GraphInputs,
    GraphInput,
    GraphOutputs,
    GraphOutput,
    Filters,
    Filter,
    FilterInputs,
    FilterInput,
    FilterOutputs,
    FilterOutput,
    HwFramesContext,
    InputFiles,
    InputFile,
    InputStreams,
    InputStream,
    OutputFiles,
    OutputFile,
    OutputStreams,
    OutputStream,
    StreamLinks,
    StreamLink,
    Decoders,
    Decoder,
    Encoders,
    Encoder,
}

impl SectionId {
    /// C `sections[].name`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Root => "root",
            Self::Filtergraphs => "graphs",
            Self::Filtergraph => "graph",
            Self::GraphInputs => "graph_inputs",
            Self::GraphInput => "graph_input",
            Self::GraphOutputs => "graph_outputs",
            Self::GraphOutput => "graph_output",
            Self::Filters => "filters",
            Self::Filter => "filter",
            Self::FilterInputs => "filter_inputs",
            Self::FilterInput => "filter_input",
            Self::FilterOutputs => "filter_outputs",
            Self::FilterOutput => "filter_output",
            Self::HwFramesContext => "hw_frames_context",
            Self::InputFiles => "inputfiles",
            Self::InputFile => "inputfile",
            Self::InputStreams => "inputstreams",
            Self::InputStream => "inputstream",
            Self::OutputFiles => "outputfiles",
            Self::OutputFile => "outputfile",
            Self::OutputStreams => "outputstreams",
            Self::OutputStream => "outputstream",
            Self::StreamLinks => "streamlinks",
            Self::StreamLink => "streamlink",
            Self::Decoders => "decoders",
            Self::Decoder => "decoder",
            Self::Encoders => "encoders",
            Self::Encoder => "encoder",
        }
    }

    pub const fn all() -> &'static [SectionId] {
        &[
            Self::Root,
            Self::Filtergraphs,
            Self::Filtergraph,
            Self::GraphInputs,
            Self::GraphInput,
            Self::GraphOutputs,
            Self::GraphOutput,
            Self::Filters,
            Self::Filter,
            Self::FilterInputs,
            Self::FilterInput,
            Self::FilterOutputs,
            Self::FilterOutput,
            Self::HwFramesContext,
            Self::InputFiles,
            Self::InputFile,
            Self::InputStreams,
            Self::InputStream,
            Self::OutputFiles,
            Self::OutputFile,
            Self::OutputStreams,
            Self::OutputStream,
            Self::StreamLinks,
            Self::StreamLink,
            Self::Decoders,
            Self::Decoder,
            Self::Encoders,
            Self::Encoder,
        ]
    }
}

/// `GraphPrintOptions` (graphprint.h), simplified.
#[derive(Debug, Clone, Default)]
pub struct GraphPrintOptions {
    pub target: Option<String>,
    /// "default", "compact", "flat", "ini", "json", "xml", "mermaid*" etc.
    pub format: Option<String>,
    pub show_value_unit: bool,
    pub is_diagram: bool,
    pub skip_buffer_filters: bool,
    pub print_sws_layout: bool,
}

/// `GraphPrintContext` (graphprint.c), simplified.
#[derive(Debug, Clone, Default)]
pub struct GraphPrintContext {
    pub id_prefix_num: i32,
    pub is_diagram: bool,
    pub opt_flags: i32,
    pub show_value_unit: bool,
    pub skip_buffer_filters: bool,
    pub options: GraphPrintOptions,
}

impl GraphPrintContext {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Minimal graph description for feasible printing.
#[derive(Debug, Clone, Default)]
pub struct GraphPrintFilter {
    pub name: String,
    pub filter: String,
}

#[derive(Debug, Clone, Default)]
pub struct GraphPrintLink {
    pub src_filter: usize,
    pub src_pad: usize,
    pub dst_filter: usize,
    pub dst_pad: usize,
    pub media_type: String,
}

#[derive(Debug, Clone, Default)]
pub struct GraphPrintGraph {
    pub name: String,
    pub filters: Vec<GraphPrintFilter>,
    pub links: Vec<GraphPrintLink>,
}

/// Print a filter graph in a simple textual form (feasible port).
///
/// Mirrors the intent of `print_filtergraph()` by emitting graph,
/// filter and link information. Deterministic output for tests.
pub fn print_filtergraph_text(graph: &GraphPrintGraph) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "graph {} ({} filters, {} links)",
        graph.name,
        graph.filters.len(),
        graph.links.len()
    );

    for (i, f) in graph.filters.iter().enumerate() {
        let _ = writeln!(out, "  filter[{}] name={} filter={}", i, f.name, f.filter);
    }

    for (li, l) in graph.links.iter().enumerate() {
        let _ = writeln!(
            out,
            "  link[{}] {}.{} -> {}.{} type={}",
            li, l.src_filter, l.src_pad, l.dst_filter, l.dst_pad, l.media_type
        );
    }
    out
}

/// Mermaid-like graph print (feasible subset of graphprint mermaid mode).
pub fn print_filtergraph_mermaid(graph: &GraphPrintGraph) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "flowchart LR");
    let _ = writeln!(out, "  %% graph: {}", graph.name);
    for (i, f) in graph.filters.iter().enumerate() {
        let _ = writeln!(out, "  n{}[\"{}:{}\"]", i, f.name, f.filter);
    }
    for l in &graph.links {
        let _ = writeln!(out, "  n{} --> n{}", l.src_filter, l.dst_filter);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_names_match_c() {
        assert_eq!(SectionId::Root.name(), "root");
        assert_eq!(SectionId::Filtergraphs.name(), "graphs");
        assert_eq!(SectionId::Filtergraph.name(), "graph");
        assert_eq!(SectionId::Filters.name(), "filters");
        assert_eq!(SectionId::Filter.name(), "filter");
        assert_eq!(SectionId::FilterInputs.name(), "filter_inputs");
        assert_eq!(SectionId::FilterOutputs.name(), "filter_outputs");
        assert_eq!(SectionId::StreamLinks.name(), "streamlinks");
        assert_eq!(SectionId::HwFramesContext.name(), "hw_frames_context");
        assert_eq!(SectionId::Decoders.name(), "decoders");
        assert_eq!(SectionId::Encoders.name(), "encoders");
        assert_eq!(SectionId::all().len(), 28);
    }

    #[test]
    fn print_simple_graph_text_and_mermaid() {
        let g = GraphPrintGraph {
            name: "test".to_string(),
            filters: vec![
                GraphPrintFilter { name: "src".into(), filter: "abuffer".into() },
                GraphPrintFilter { name: "mid".into(), filter: "anull".into() },
                GraphPrintFilter { name: "dst".into(), filter: "abuffersink".into() },
            ],
            links: vec![
                GraphPrintLink { src_filter: 0, src_pad: 0, dst_filter: 1, dst_pad: 0, media_type: "audio".into() },
                GraphPrintLink { src_filter: 1, src_pad: 0, dst_filter: 2, dst_pad: 0, media_type: "audio".into() },
            ],
        };
        let text = print_filtergraph_text(&g);
        assert!(text.contains("graph test (3 filters, 2 links)"));
        assert!(text.contains("filter=abuffer"));
        assert!(text.contains("filter=anull"));
        assert!(text.contains("filter=abuffersink"));
        assert!(text.contains("link[0] 0.0 -> 1.0 type=audio"));
        assert!(text.contains("link[1] 1.0 -> 2.0 type=audio"));

        let mermaid = print_filtergraph_mermaid(&g);
        assert!(mermaid.contains("flowchart LR"));
        assert!(mermaid.contains("n0 --> n1"));
        assert!(mermaid.contains("n1 --> n2"));
    }
}
