//! libavformat/asf dec + enc - ASF/WMV/WMA container.
//!
//! Literal ports of the ASF container code from FFmpeg release/9.1:
//! - [`asf`]: shared definitions from `asf.h` / `asf.c` (main header, index
//!   entries, metadata conversion, UTF-16 helpers).
//! - [`guid`]: the GUID object identifiers from `asf_tags.c`.
//! - [`riff`]: the ASF-relevant paths of `riffdec.c` / `riffenc.c` / `riff.c`
//!   (WAVEFORMATEX and BITMAPINFOHEADER handling, codec tag tables).
//! - [`lang`]: `avlanguage.c` (RFC1766 <-> ISO 639 conversion).
//! - [`asfdec`]: `asfdec_f.c` - header objects, packet parsing, index and
//!   seeking.
//! - [`asfenc`]: `asfenc.c` - header objects, data packets, index writing
//!   and the seek-back header patch.
//! - [`asfcrypt`]: `asfcrypt.c` - ASF DRM payload decryption (MultiSwap
//!   around RC4 and DES from `rustmpeg-util`).
//! - [`xwma`]: `xwma.c` - the RIFF/XWMA (XAudio 2) WMA demuxer.

#![forbid(unsafe_code)]
// The port mirrors C integer conversions with explicit `as` casts; the
// pedantic cast lints flag exactly those intentional narrowings.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod asf;
pub mod asfcrypt;
pub mod asfdec;
pub mod asfenc;
pub mod guid;
pub mod lang;
pub mod reader;
pub mod riff;
pub mod xwma;

pub use asfdec::AsfDemuxer;
pub use asfenc::{AsfMuxer, AsfMuxerOptions};
pub use xwma::XwmaDemuxer;
