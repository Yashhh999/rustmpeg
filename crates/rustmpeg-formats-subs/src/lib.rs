//! Text subtitle formats - ports of the `libavformat` subtitle
//! demuxers/muxers.
//!
//! Scaffold only; implementations by Agent-Subs-A / Agent-Subs-B (wave-58).
#![forbid(unsafe_code)]

pub mod aqtitle;
pub mod ass;
pub mod bintext;
pub mod dvbsub;
pub mod jacosub;
pub mod mcc;
pub mod microdvd;
pub mod mpl2;
pub mod mpsub;
pub mod pjs;
pub mod realtext;
pub mod sami;
pub mod sbg;
pub mod scc;
pub mod srt;
pub mod stl;
pub mod subfile;
pub mod subviewer;
pub mod subviewer1;
pub mod ttml;
pub mod vplayer;
pub mod webvtt;

mod text;
