//! Text subtitle formats - ports of the `libavformat` subtitle
//! demuxers/muxers (FFmpeg release/9.1).
//!
//! SubRip, WebVTT, ASS/SSA, MicroDVD, JACOsub, SAMI, SCC, MPL2, PJS,
//! RealText, SBG, STL, AQTitle, SubViewer, SubViewer v1, VPlayer, MPSUB,
//! MCC, raw DVB subtitles and the bin/xbin/adf/idf family, plus the TTML
//! muxer and the `subfile` protocol. Format registration descriptors and the
//! upstream `AVOption` classes live in [`registration`].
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
pub mod registration;
pub mod sami;
pub mod sbg;
pub mod scc;
pub mod seek;
pub mod srt;
pub mod stl;
pub mod subfile;
pub mod subviewer;
pub mod subviewer1;
pub mod ttml;
pub mod vplayer;
pub mod webvtt;

mod text;
