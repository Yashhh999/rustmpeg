//! Port of `libavformat/tests/auenc.c` (FFmpeg `release/9.1`).
//!
//! The upstream program is a self-contained AU muxer/demuxer round trip: it
//! muxes a G.726LE stream with a given channel count / bits per sample / bit
//! rate into a dynamic buffer, demuxes it back and prints the tag bytes plus
//! the codec parameters the demuxer derived. `rejected` is printed when
//! `au_write_header` refuses the parameters.
//!
//! Mapping notes (same conventions as the crate root):
//! - `avio_open_dyn_buf` returns a seekable buffer upstream, so
//!   `au_write_trailer` patches the data size at offset 8. `AvioWrite` here is
//!   write-only, so [`AuMuxer::patch_sizes`] is applied to the finished buffer.
//! - `avformat_open_input` with the AU demuxer forced is
//!   `AuDemuxer::read_header`.
//! - `av_channel_layout_default` only records a channel count in this port's
//!   `AVCodecParameters`.

use crate::{AuDemuxer, AuMuxer};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_G726LE, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::AVPacket;

/// `AU_PAYLOAD` (auenc.c).
pub const AU_PAYLOAD: usize = 80;

/// `cases[][]` from `main` (all-int upstream, `bit_rate` widened on use).
pub const CASES: [[i32; 3]; 12] = [
    [1, 2, 0],
    [1, 3, 0],
    [1, 4, 0],
    [1, 5, 0],
    [1, 0, 16000],
    [1, 0, 40000],
    [1, 1, 0],
    [1, 0, 0],
    [2, 2, 32000],
    [2, 0, 32000],
    [2, 4, 64000],
    [2, 0, 64000],
];

/// Codec parameters the AU demuxer derived, plus the tag bytes `buf[12..16]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DemuxedAu {
    pub tag: [u8; 4],
    pub read_bps: i32,
    pub read_bit_rate: i64,
    pub duration: i64,
}

/// One `run_case` outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseResult {
    /// `avformat_write_header` failed (the `rejected` print).
    Rejected,
    /// The round trip succeeded; fields are what `run_case` prints.
    Accepted(DemuxedAu),
}

impl CaseResult {
    /// The exact line `run_case` prints for this outcome.
    #[must_use]
    pub fn line(&self, channels: i32, bps: i32, bit_rate: i64) -> String {
        match self {
            Self::Rejected => {
                format!("channels={channels} bps={bps} bit_rate={bit_rate} rejected")
            }
            Self::Accepted(d) => format!(
                "channels={channels} bps={bps} bit_rate={bit_rate} \
                 tag={:02x} {:02x} {:02x} {:02x} read_bps={} read_bit_rate={} duration={}",
                d.tag[0], d.tag[1], d.tag[2], d.tag[3], d.read_bps, d.read_bit_rate, d.duration
            ),
        }
    }
}

/// Mux half of `run_case`: one 80-byte zero packet through [`AuMuxer`].
///
/// Returns the finished buffer with the trailer's data-size patch applied.
///
/// # Errors
///
/// The `au_write_header` error (`-EINVAL`) when the G.726LE parameters are
/// rejected, or a mux write error.
pub fn mux_case(channels: i32, bps: i32, bit_rate: i64) -> Result<Vec<u8>, i32> {
    mux_case_with_payload(channels, bps, bit_rate, &[0u8; AU_PAYLOAD])
}

/// [`mux_case`] with an explicit payload, for header-only comparisons against
/// real muxer output (the encoded payload itself is out of scope here).
///
/// # Errors
///
/// Same as [`mux_case`].
pub fn mux_case_with_payload(
    channels: i32,
    bps: i32,
    bit_rate: i64,
    payload: &[u8],
) -> Result<Vec<u8>, i32> {
    let mut mux = AuMuxer::new();
    let mut ctx = AVFormatContext::new("au");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_G726LE);
    st.codecpar.sample_rate = 8000;
    st.codecpar.bits_per_coded_sample = bps;
    st.codecpar.bit_rate = bit_rate;
    // av_channel_layout_default(&st->codecpar->ch_layout, channels)
    st.codecpar.ch_layout.nb_channels = channels;

    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out)?;
    let pkt = AVPacket::new(payload);
    mux.write_packet(&mut ctx, &mut out, &pkt)?;
    mux.write_trailer(&mut ctx, &mut out)?;
    let mut buf = out.into_bytes();
    mux.patch_sizes(&mut buf);
    Ok(buf)
}

/// Demux half of `run_case`: open the buffer as AU and read the stream fields
/// the upstream test prints (`codecpar->bits_per_coded_sample`, `bit_rate`,
/// `st->duration`).
///
/// # Errors
///
/// The AU header parse error (e.g. `AVERROR_INVALIDDATA`).
pub fn demux_case(buf: &[u8]) -> Result<DemuxedAu, i32> {
    let mut d = AuDemuxer::new();
    let mut ctx = AVFormatContext::new("au");
    let mut io = MemoryIo::from_slice(buf);
    d.read_header(&mut ctx, &mut io)?;
    let st = &ctx.streams[0];
    Ok(DemuxedAu {
        tag: [buf[12], buf[13], buf[14], buf[15]],
        read_bps: st.codecpar.bits_per_coded_sample,
        read_bit_rate: st.codecpar.bit_rate,
        duration: st.duration,
    })
}

/// Literal `run_case`: mux, demux, classify.
///
/// # Panics
///
/// If the demuxer cannot open the buffer the muxer just produced (the C code
/// returns a failure from `main` in that case).
#[must_use]
pub fn run_case(channels: i32, bps: i32, bit_rate: i64) -> CaseResult {
    let Ok(buf) = mux_case(channels, bps, bit_rate) else {
        return CaseResult::Rejected;
    };
    assert!(
        buf.len() >= 16,
        "avio_close_dyn_buf returned {} bytes",
        buf.len()
    );
    match demux_case(&buf) {
        Ok(d) => CaseResult::Accepted(d),
        Err(e) => panic!("avformat_open_input failed: {e}"),
    }
}

/// `main`: run every case and collect the printed lines in order.
#[must_use]
pub fn run_all() -> Vec<String> {
    CASES
        .iter()
        .map(|c| run_case(c[0], c[1], i64::from(c[2])).line(c[0], c[1], i64::from(c[2])))
        .collect()
}
