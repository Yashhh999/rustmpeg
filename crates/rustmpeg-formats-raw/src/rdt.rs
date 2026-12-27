//! Realmedia RTSP protocol (RDT) support - port of `libavformat/rdt.c`
//! (FFmpeg release/9.1).
//!
//! Upstream `rdt.c` is **not** a stand-alone file demuxer: it is the RTSP
//! dynamic payload-handler layer for RealMedia streams (`x-pn-realvideo`,
//! `x-pn-realaudio` and the two `-live` multirate variants).  The RTSP
//! demuxer (`libavformat/rtsp.c`) installs one of the four
//! `RTPDynamicProtocolHandler`s below, feeds it SDP `a=` lines and then
//! hands it RTP/RDT datagrams; the `ff_rdt_demuxer` stub itself lives in
//! `libavformat/rmdec.c` (it is `AVFMT_NOFILE`, only `read_close`) and is
//! modelled in [`crate::rmdec::RdtDemuxer`].
//!
//! # Rust model
//!
//! * [`RdtDemuxContext`] (`RDTDemuxContext`) owns the per-stream-set state.
//!   The C `AVFormatContext *ic` back-pointer and the `AVStream **streams`
//!   window are replaced by an explicit `&mut AVFormatContext` argument on
//!   [`ff_rdt_parse_packet`] (the crate's `AVFormatContext` owns its
//!   `Vec<AVStream>`, so a self-referential `streams` slice is impossible).
//!   `first_stream_idx` + `n_streams` reproduce the
//!   `&ic->streams[first_stream_of_set_idx]` window.
//! * [`PayloadContext`] (`PayloadContext`) keeps the RM demuxer context
//!   (`rmctx`), the per-stream [`RMStream`] table (`rmst`), the decoded
//!   `OpaqueData` MLTI blob and the AAC reassembly buffer.  The C
//!   `rmctx->priv_data` (`RMDemuxContext`) is modelled by the separate
//!   [`rm`] field because the crate's `AVFormatContext.priv_data` is an
//!   opaque byte buffer.
//! * The C `rmctx->pb` (`AVIOContext *`) is modelled by
//!   [`PayloadContext::rm_pb`]: a [`MemoryIo`] that is only ever set for
//!   AAC VBR audio (the `avio_alloc_context(rdt->buffer, ...)` in
//!   `rdt_parse_packet`).  For every other codec `ff_rm_retrieve_cache`
//!   never reads from `pb`, so an empty scratch IO is passed instead.
//! * `ffstream(st)->first_dts` (the `StartTime:integer;` SDP value) does not
//!   exist on the crate's `AVStream` (it lives in the demux-core
//!   `DemuxStream`); it is stored in the stream's public `metadata` under
//!   the reserved key `rdt:first_dts` (see [`first_dts_get`]/
//!   [`first_dts_set`]).
//! * `rdt.c` calls `ff_rm_parse_packet`, `ff_rm_retrieve_cache`,
//!   `ff_rm_read_mdpr_codecdata`, `ff_rm_alloc_rmstream` and
//!   `ff_rm_free_rmstream` from `libavformat/rmdec.c`.  The crate's
//!   [`crate::rmdec`] port keeps the first three **private** (and
//!   `crate::pcm::av_get_packet` lives in a private module), so this module
//!   carries literal inlined copies of them (see the `rm` section below).
//!   They are byte-for-byte ports of the `rmdec.c` bodies, adapted only to
//!   take `&mut AVStream` directly instead of `(ctx, stream_index)`.
//!
//! # The [`RdtDemuxer`] file adapter
//!
//! Upstream has no file-based RDT demuxer (the RTSP demuxer feeds datagrams
//! straight from the network).  [`RdtDemuxer`] is a Rust-side adapter that
//! demuxes a **raw RDT packet dump**: the concatenation of the UDP datagrams
//! of one RTSP/RDT session.  Each packet must be self-delimiting, i.e. its
//! RDT header has `len_included = 1` and the 16-bit `packet_len` field is
//! the total packet length *including* the header (the same convention the
//! status-packet skip in [`ff_rdt_parse_header`] uses).  Status packets
//! (`buf[1] == 0xFF`) are skipped.
//!
//! * `probe` is a Rust-side heuristic (upstream has no `read_probe`): the
//!   first packet must carry `len_included`, a sane `packet_len` that fits
//!   in the probe buffer, and a parseable header.
//! * `read_header` buffers the whole dump (RDT dumps are small; upstream
//!   receives bounded datagrams anyway), pre-scans it to discover the
//!   `(set_id, stream_id)` pairs, creates one `AVStream` per pair (in
//!   first-seen set order, contiguous `stream_id`s per set, `time_base`
//!   1/1000 like the RM demuxer) and builds one [`RdtDemuxContext`] per
//!   `set_id`.
//! * `read_packet` dispatches each packet to its set's
//!   [`ff_rdt_parse_packet`].  Without an MLTI/SDP description the streams
//!   have no codec parameters, so the RM payload parser takes its raw
//!   `av_get_packet` branch and the packet payload is the raw RDT payload
//!   with `pts`/`stream_index`/`KEY` from the RDT header.
//!
//! # Documented skips / limits
//!
//! * `ff_copy_whiteblacklists` (rdt_init) is a no-op: the crate's
//!   `AVFormatContext` has no separate whitelist copy helper and the RM
//!   context is only used for its metadata (dead in the RDT path, see
//!   below).
//! * `avformat_open_input(&rdt->rmctx, "", &ff_rdt_demuxer.p, NULL)` is
//!   modelled by creating an empty [`AVFormatContext`]: the `rdt` format is
//!   `AVFMT_NOFILE` with no `read_header`, so opening it only allocates the
//!   context.
//! * The `logical-fileinfo` MDPR branch (`mime == "logical-fileinfo"`) is
//!   unreachable from RDT: `rdt_load_mdpr` always passes `mime = NULL`.
//!   It is still ported for completeness.
//! * `avpriv_request_sample` / `av_log` are logging only.
//! * `s->error_recognition & AV_EF_EXPLODE` (invalid framerate rejection in
//!   the video MDPR branch) is skipped: the local `AVFormatContext` has no
//!   `error_recognition` field (same skip as `crate::rmdec`).
//! * Allocation failures (`AVERROR(ENOMEM)`) are not representable with
//!   Rust `Vec`/`Option`; the checks that would observe them always succeed.
//!
//! # Traps
//!
//! * `ff_rdt_parse_header`'s status-packet skip tests `buf[1] == 0xFF`,
//!   which is the top byte of `seq_no`: a *data* packet with
//!   `seq_no >= 0xFF00` is misparsed as a status packet (the RDT spec
//!   reserves `seq_no >= 0xFF00` for status packets, so this is benign in
//!   practice).  A status packet with `pkt_len == 0` would loop forever in
//!   C; the Rust port returns -1 defensively.
//! * The extended-stream-id test is `stream_id == 0x1f` (the header comment
//!   says `0x3F`, the code says `0x1f`).
//! * `rdt_parse_b64buf` sets `*target_len = len * 3 / 4` (the *estimated*
//!   decoded size), not the actual `av_base64_decode` return value; the
//!   buffer is zero-padded, so `rdt_load_mdpr`'s MLTI reader sees zeroes
//!   past the decoded prefix.
//! * `rdt_parse_sdp_line` ignores `rdt_load_mdpr`'s return value, and
//!   `ff_rm_read_mdpr_codecdata` rejects streams whose `codec_type` is
//!   already set (the "Duplicate tags" check) - which is every stream the
//!   SDP demuxer creates - so the MLTI codec data is *not* applied on the
//!   plain SDP path in FFmpeg 9.1.  The port reproduces this exactly.
//! * `real_parse_asm_rule`'s `sscanf` matches `averagebandwidth=` /
//!   `AverageBandwidth=` (only the first letter of each word is
//!   case-insensitive) and stops at the first non-digit; the rulebook's
//!   odd/even duplication means only every other `;`-separated rule is
//!   parsed.
//! * `ff_rdt_parse_packet` returns 1 when cached audio packets remain
//!   (the caller must call again with `buf = NULL`), 0 on a produced
//!   packet and <0 on error.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::use_self
)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_format_core::rmsipr::ff_rm_reorder_sipr_data;
use rustmpeg_util::error::mktag;
use rustmpeg_util::hashes::{av_base64_decode, av_md5_sum};
use rustmpeg_util::opt::AVDictionary;
use rustmpeg_util::{
    av_dict_set, av_reduce, AVRational, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF,
    AVERROR_INVALIDDATA, pkt_flag,
};

use crate::rm::{codec_get_id, FF_RM_METADATA};
use crate::rmdec::{
    ff_rm_alloc_rmstream, ff_rm_free_rmstream, RMStream, RMDemuxContext, DEINT_ID_GENR,
    DEINT_ID_INT0, DEINT_ID_INT4, DEINT_ID_SIPR, DEINT_ID_VBRF, DEINT_ID_VBRS,
};

/// `RTP_MAX_PACKET_LENGTH` (libavformat/rtpdec.h).
const RTP_MAX_PACKET_LENGTH: usize = 8192;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `RTP_FLAG_KEY` (libavformat/rtpdec.h).
const RTP_FLAG_KEY: i32 = 0x1;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVPROBE_SCORE_EXTENSION / 2` - the Rust-side probe score.
const RDT_PROBE_SCORE: i32 = 25;
/// `XOR_TABLE_SIZE` (rdt.c).
const XOR_TABLE_SIZE: usize = 37;
/// `xor_table` (rdt.c).
const XOR_TABLE: [u8; XOR_TABLE_SIZE] = [
    0x05, 0x18, 0x74, 0xd0, 0x0d, 0x09, 0x02, 0x53, 0xc0, 0x01, 0x05, 0x05, 0x67, 0x03,
    0x19, 0x70, 0x08, 0x27, 0x66, 0x10, 0x10, 0x72, 0x08, 0x09, 0x63, 0x11, 0x03, 0x71,
    0x08, 0x08, 0x70, 0x02, 0x10, 0x57, 0x05, 0x18, 0x54,
];
/// `ff_data_to_hex` lowercase table.
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
/// `SANE_CHUNK_SIZE` (libavformat/aviobuf.c), used by the inlined
/// `av_get_packet`.
const SANE_CHUNK_SIZE: i32 = 1 << 20;

// ---------------------------------------------------------------------------
// small AVIO helpers (libavformat/aviobuf.c integer readers)
// ---------------------------------------------------------------------------

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avio_read` filling as much of `buf` as possible.
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ffio_read_size` (aviobuf.c): exactly `buf.len()` bytes or an error.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `avio_get_str` (aviobuf.c): read a NUL-terminated string of at most
/// `maxlen` bytes into `buf`; returns the number of input bytes consumed.
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    let buflen = (buf.len() as i64 - 1).min(i64::from(maxlen));
    let mut i: i32 = 0;
    while i64::from(i) < buflen {
        let c = avio_r8(io);
        buf[i as usize] = c as u8;
        if c == 0 {
            return i + 1;
        }
        i += 1;
    }
    buf[i as usize] = 0;
    while i < maxlen {
        if avio_r8(io) == 0 {
            return i + 1;
        }
        i += 1;
    }
    maxlen
}

/// `get_strl` (rmdec.c): read a `len`-byte string, skipping the remainder.
fn get_strl(io: &mut dyn AvioRead, buf: &mut [u8], len: i32) {
    let read = avio_get_str(io, len, buf);
    if read > 0 {
        avio_skip(io, i64::from(len - read));
    }
}

/// `get_str8` (rmdec.c): length-prefixed (u8) string.
fn get_str8(io: &mut dyn AvioRead, buf: &mut [u8]) {
    let len = avio_r8(io);
    get_strl(io, buf, len as i32);
}

/// C-string view of a NUL-terminated buffer (up to the first NUL).
fn cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// `ffio_limit` (libavformat/aviobuf.c), stateless local form.
fn ffio_limit(io: &mut dyn AvioRead, size: i32) -> i32 {
    let mut maxsize: i64 = 0;
    let mut size = size;
    if maxsize >= 0 {
        let pos = io.avio_tell();
        let mut remaining = maxsize - pos;
        if remaining < i64::from(size) {
            let newsize = io.avio_size();
            if maxsize == 0 || maxsize < newsize {
                maxsize = newsize - i64::from(newsize == 0);
            }
            if pos > maxsize && maxsize >= 0 {
                maxsize = -5; // AVERROR(EIO)
            }
            if maxsize >= 0 {
                remaining = maxsize - pos;
            }
        }
        if maxsize >= 0 && remaining < i64::from(size) && size > 1 {
            size = (remaining + i64::from(remaining == 0)) as i32;
        }
    }
    size
}

/// `av_get_packet` (libavformat/utils.c), inlined from `crate::pcm`.
fn av_get_packet(io: &mut dyn AvioRead, size: i32) -> Result<AVPacket, i32> {
    let pos = io.avio_tell();
    let mut data: Vec<u8> = Vec::new();
    let mut remaining = size;
    let mut ret: i32;
    loop {
        let mut read_size = remaining;
        if read_size > SANE_CHUNK_SIZE / 10 {
            read_size = ffio_limit(io, read_size);
            read_size = read_size.min(SANE_CHUNK_SIZE);
        }
        let prev = data.len();
        if read_size < 0 {
            ret = -22;
            break;
        }
        if data.try_reserve_exact(read_size as usize).is_err() {
            ret = AVERROR_ENOMEM;
            break;
        }
        data.resize(prev + read_size as usize, 0);
        ret = match io.avio_read(&mut data[prev..]) {
            Ok(0) if read_size > 0 => AVERROR_EOF,
            Ok(n) => n as i32,
            Err(e) => e,
        };
        if ret != read_size {
            data.truncate(prev + ret.max(0) as usize);
            break;
        }
        remaining -= read_size;
        if remaining <= 0 {
            break;
        }
    }
    let corrupt = remaining > 0;
    let mut pkt = AVPacket::new(&data);
    pkt.pos = pos;
    if corrupt {
        pkt.flags |= pkt_flag::CORRUPT;
    }
    if data.is_empty() && ret < 0 {
        Err(ret)
    } else {
        Ok(pkt)
    }
}

// ---------------------------------------------------------------------------
// RTPDynamicProtocolHandler (rdt.c)
// ---------------------------------------------------------------------------

/// `struct RTPDynamicProtocolHandler` (rtpdec.h), RDT subset: the four
/// RealMedia payload handlers registered by `rdt.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdtHandler {
    /// `.enc_name`
    pub enc_name: &'static str,
    /// `.codec_type`
    pub codec_type: i32,
}

/// `ff_rdt_live_video_handler` (`x-pn-multirate-realvideo-live`).
pub const FF_RDT_LIVE_VIDEO_HANDLER: RdtHandler = RdtHandler {
    enc_name: "x-pn-multirate-realvideo-live",
    codec_type: AVMEDIA_TYPE_VIDEO,
};
/// `ff_rdt_live_audio_handler` (`x-pn-multirate-realaudio-live`).
pub const FF_RDT_LIVE_AUDIO_HANDLER: RdtHandler = RdtHandler {
    enc_name: "x-pn-multirate-realaudio-live",
    codec_type: AVMEDIA_TYPE_AUDIO,
};
/// `ff_rdt_video_handler` (`x-pn-realvideo`).
pub const FF_RDT_VIDEO_HANDLER: RdtHandler = RdtHandler {
    enc_name: "x-pn-realvideo",
    codec_type: AVMEDIA_TYPE_VIDEO,
};
/// `ff_rdt_audio_handler` (`x-pn-realaudio`).
pub const FF_RDT_AUDIO_HANDLER: RdtHandler = RdtHandler {
    enc_name: "x-pn-realaudio",
    codec_type: AVMEDIA_TYPE_AUDIO,
};

/// All four RDT handlers, in registration order.
pub const FF_RDT_HANDLERS: [RdtHandler; 4] = [
    FF_RDT_LIVE_VIDEO_HANDLER,
    FF_RDT_LIVE_AUDIO_HANDLER,
    FF_RDT_VIDEO_HANDLER,
    FF_RDT_AUDIO_HANDLER,
];

/// `ff_rtp_handler_find_by_name` over the RDT handlers (case-sensitive
/// `enc_name`, `codec_type` must match).
#[must_use]
pub fn rdt_handler_find_by_name(name: &str, codec_type: i32) -> Option<&'static RdtHandler> {
    FF_RDT_HANDLERS
        .iter()
        .find(|h| h.enc_name == name && h.codec_type == codec_type)
}

// ---------------------------------------------------------------------------
// PayloadContext / RDTDemuxContext
// ---------------------------------------------------------------------------

/// `struct PayloadContext` (rdt.c): per-RTSP-stream private state.
#[derive(Debug)]
pub struct PayloadContext {
    /// `rmctx`: the empty RM demuxer context opened by `rdt_init`
    /// (`avformat_open_input("", &ff_rdt_demuxer.p, NULL)`).
    pub rmctx: Option<AVFormatContext>,
    /// `rmctx->priv_data` (`RMDemuxContext`), modelled separately because
    /// the crate's `AVFormatContext.priv_data` is an opaque byte buffer.
    pub rm: RMDemuxContext,
    /// `nb_rmst`.
    pub nb_rmst: usize,
    /// `rmst`: per-stream `RMStream` (`st->index`-indexed).
    pub rmst: Vec<Option<RMStream>>,
    /// `mlti_data`: the decoded `OpaqueData:buffer;` MLTI blob (zero-padded
    /// to `mlti_data_size`, see [`rdt_parse_b64buf`]).
    pub mlti_data: Option<Vec<u8>>,
    /// `mlti_data_size`.
    pub mlti_data_size: u32,
    /// `buffer[RTP_MAX_PACKET_LENGTH + AV_INPUT_BUFFER_PADDING_SIZE]`:
    /// AAC reassembly backing store.
    pub buffer: Vec<u8>,
    /// `audio_pkt_cnt`: remaining audio packets in rmdec.
    pub audio_pkt_cnt: i32,
    /// Rust model of `rmctx->pb`: the read-only memory AVIO over
    /// [`PayloadContext::buffer`], set only for AAC VBR audio.
    pub rm_pb: Option<MemoryIo>,
}

impl Default for PayloadContext {
    fn default() -> Self {
        Self {
            rmctx: None,
            rm: RMDemuxContext::default(),
            nb_rmst: 0,
            rmst: Vec::new(),
            mlti_data: None,
            mlti_data_size: 0,
            buffer: vec![0u8; RTP_MAX_PACKET_LENGTH + AV_INPUT_BUFFER_PADDING_SIZE],
            audio_pkt_cnt: 0,
            rm_pb: None,
        }
    }
}

impl PayloadContext {
    /// `rdt_init` (rdt.c): allocate the RM demuxer context and "open" the
    /// `rdt` format (a no-op for `AVFMT_NOFILE`).  This is the
    /// `RTPDynamicProtocolHandler.init` callback.
    pub fn rdt_init(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        let mut rmctx = AVFormatContext::new("");
        // ff_copy_whiteblacklists(rdt->rmctx, s)
        rmctx.codec_whitelist.clone_from(&s.codec_whitelist);
        rmctx.format_whitelist.clone_from(&s.format_whitelist);
        rmctx.protocol_whitelist.clone_from(&s.protocol_whitelist);
        rmctx.protocol_blacklist.clone_from(&s.protocol_blacklist);
        // avformat_open_input(&rdt->rmctx, "", &ff_rdt_demuxer.p, NULL):
        // the rdt format has no read_header, so this only allocates.
        self.rmctx = Some(rmctx);
        Ok(())
    }

    /// `rdt_close_context` (rdt.c).
    fn rdt_close_context(&mut self) {
        for rmst in &mut self.rmst {
            if let Some(r) = rmst {
                ff_rm_free_rmstream(r);
            }
            *rmst = None;
        }
        self.rmst.clear();
        self.nb_rmst = 0;
        self.rmctx = None;
        self.mlti_data = None;
        self.rm_pb = None;
    }
}

/// `struct RDTDemuxContext` (rdt.c): one stream-set's RDT parse state.
#[derive(Debug)]
pub struct RdtDemuxContext {
    /// Index of the first stream of the set in the containing
    /// `AVFormatContext.streams` (the C `streams` window start).
    pub first_stream_idx: i32,
    /// `n_streams`: streams with identical content in this set.
    pub n_streams: i32,
    /// `dynamic_protocol_context`.
    pub payload: PayloadContext,
    /// `parse_packet != NULL` (true for all four RDT handlers).
    pub has_parse_packet: bool,
    /// `prev_timestamp` (u32 -1 initial).
    pub prev_timestamp: u32,
    /// `prev_set_id` (-1 initial).
    pub prev_set_id: i32,
    /// `prev_stream_id` (-1 initial).
    pub prev_stream_id: i32,
}

impl RdtDemuxContext {
    /// `ff_rdt_parse_open` (rdt.c).  `handler = None` models a NULL
    /// `RTPDynamicProtocolHandler` (no `parse_packet`).
    #[must_use]
    pub fn ff_rdt_parse_open(
        ctx: &AVFormatContext,
        first_stream_of_set_idx: i32,
        payload: PayloadContext,
        handler: Option<&RdtHandler>,
    ) -> Self {
        let first = first_stream_of_set_idx;
        let mut n_streams: i32 = 0;
        if first >= 0 && (first as usize) < ctx.streams.len() {
            let first_id = ctx.streams[first as usize].id;
            loop {
                n_streams += 1;
                let next = first + n_streams;
                if next < ctx.streams.len() as i32
                    && ctx.streams[next as usize].id == first_id
                {
                    continue;
                }
                break;
            }
        }
        Self {
            first_stream_idx: first,
            n_streams,
            payload,
            has_parse_packet: handler.is_some(),
            prev_timestamp: u32::MAX,
            prev_set_id: -1,
            prev_stream_id: -1,
        }
    }

    /// `ff_rdt_parse_close` (rdt.c).
    pub fn ff_rdt_parse_close(&mut self) {
        self.payload.rdt_close_context();
    }
}

/// `ff_rdt_calc_response_and_checksum` (rdt.c): the RealChallenge2
/// response to a server's RealChallenge1, plus its 8-character checksum.
///
/// `response` must be at least 41 bytes (40 data + NUL), `chksum` at least
/// 9 bytes (8 data + NUL).
pub fn ff_rdt_calc_response_and_checksum(
    response: &mut [u8; 41],
    chksum: &mut [u8; 9],
    challenge: &str,
) {
    let mut ch_len = challenge.len();
    if ch_len == 40 {
        // what a hack...
        ch_len = 32;
    } else if ch_len > 56 {
        ch_len = 56;
    }
    let mut buf = [0u8; 64];
    buf[..8].copy_from_slice(&[0xa1, 0xe9, 0x14, 0x9d, 0x0e, 0x6b, 0x3b, 0x59]);
    let cb = challenge.as_bytes();
    buf[8..8 + ch_len].copy_from_slice(&cb[..ch_len]);

    // xor challenge bytewise with xor_table
    for i in 0..XOR_TABLE_SIZE {
        buf[8 + i] ^= XOR_TABLE[i];
    }

    let mut zres = [0u8; 16];
    av_md5_sum(&mut zres, &buf);
    // ff_data_to_hex(response, zres, 16, 1)
    for i in 0..16 {
        response[2 * i] = HEX_LOWER[(zres[i] >> 4) as usize];
        response[2 * i + 1] = HEX_LOWER[(zres[i] & 0xf) as usize];
    }

    // add tail
    response[32..40].copy_from_slice(b"01d0a8e3");
    response[40] = 0;

    // calculate checksum
    for i in 0..8 {
        chksum[i] = response[i * 4];
    }
    chksum[8] = 0;
}

/// `ff_rdt_subscribe_rule` (rdt.c): append the Subscribe parameter string.
/// `cmd` is truncated so its total length stays below `size` (C
/// `av_strlcatf`).
pub fn ff_rdt_subscribe_rule(cmd: &mut String, size: usize, stream_nr: i32, rule_nr: i32) {
    let s = format!(
        "stream={stream_nr};rule={},stream={stream_nr};rule={}",
        rule_nr * 2,
        rule_nr * 2 + 1
    );
    let room = size.saturating_sub(cmd.len() + 1);
    cmd.push_str(&s[..s.len().min(room)]);
}

// ---------------------------------------------------------------------------
// first_dts (FFStream.first_dts) storage on AVStream.priv_data
// ---------------------------------------------------------------------------

/// Read `FFStream.first_dts` for the RDT SDP path.  The crate's `AVStream`
/// does not expose `FFStream.first_dts` (it lives in the demux-core
/// `DemuxStream`), so the value is kept in the stream's public `metadata`
/// under the reserved key `rdt:first_dts` (decimal).  `AV_NOPTS_VALUE` when
/// absent.
fn first_dts_get(st: &AVStream) -> i64 {
    st.metadata
        .iter()
        .find(|(k, _)| k == "rdt:first_dts")
        .and_then(|(_, v)| v.parse::<i64>().ok())
        .unwrap_or(AV_NOPTS_VALUE)
}

/// Write `FFStream.first_dts` into the stream metadata (see
/// [`first_dts_get`]).
fn first_dts_set(st: &mut AVStream, v: i64) {
    st.metadata
        .retain(|(k, _)| k != "rdt:first_dts");
    st.metadata
        .push(("rdt:first_dts".to_string(), v.to_string()));
}

// ---------------------------------------------------------------------------
// rdt_load_mdpr + the inlined rmdec.c MDPR codec-data parser
// ---------------------------------------------------------------------------

/// `rdt_load_mdpr` (rdt.c): parse the MLTI chunk and forward the selected
/// MDPR chunk to the RM codec-data parser.
fn rdt_load_mdpr(rdt: &mut PayloadContext, st: &mut AVStream, rule_nr: i32) -> i32 {
    if rdt.mlti_data.is_none() {
        return -1;
    }
    let mlti = rdt.mlti_data.as_ref().unwrap();
    let mut pb = MemoryIo::from_slice(mlti);
    let tag = avio_rl32(&mut pb);
    let size: u32;
    if tag == mktag(b'M', b'L', b'T', b'I') as u32 {
        // Layout of the MLTI chunk:
        //   4: MLTI
        //   2: number of streams
        //   [number_of_streams] x 2: mdpr index
        //   2: number of mdpr chunks
        //   [number_of_mdpr_chunks] x (4: size, [size]: data)
        let num = avio_rb16(&mut pb) as i32;
        if rule_nr < 0 || rule_nr >= num {
            return -1;
        }
        avio_skip(&mut pb, i64::from(rule_nr * 2));
        let chunk_nr = avio_rb16(&mut pb) as i32;
        avio_skip(&mut pb, i64::from((num - 1 - rule_nr) * 2));

        let num = avio_rb16(&mut pb) as i32;
        if chunk_nr >= num {
            return -1;
        }
        let mut chunk_nr = chunk_nr;
        while chunk_nr > 0 {
            chunk_nr -= 1;
            let skip = avio_rb32(&mut pb);
            avio_skip(&mut pb, i64::from(skip));
        }
        size = avio_rb32(&mut pb);
    } else {
        size = rdt.mlti_data_size;
        pb.avio_seek(0, 0).ok();
    }

    let idx = st.index as usize;
    if idx >= rdt.rmst.len() {
        return -1;
    }
    let Some(rmst) = rdt.rmst.get_mut(idx) else {
        return -1;
    };
    let Some(rmst) = rmst.as_mut() else {
        return -1;
    };
    // The RM context metadata is only read by the logical-fileinfo branch,
    // which is unreachable from RDT (mime == NULL).  A scratch dictionary
    // is passed instead of borrowing rdt.rmctx mutably.
    let mut scratch_metadata: Option<AVDictionary> = None;
    if ff_rm_read_mdpr_codecdata(
        &mut scratch_metadata,
        &mut pb,
        st,
        rmst,
        size,
        None,
    )
    .is_err()
    {
        return -1;
    }
    0
}

/// `rm_read_extradata` (rmdec.c) + `ff_get_extradata` (utils.c).
fn rm_read_extradata(
    io: &mut dyn AvioRead,
    par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
    size: u32,
) -> Result<(), i32> {
    if size >= 1 << 24 {
        return Err(-1);
    }
    let size = size as usize;
    let mut buf = vec![0u8; size];
    let n = avio_read_full(io, &mut buf)?;
    if n != size {
        return Err(AVERROR_INVALIDDATA);
    }
    par.extradata = buf;
    Ok(())
}

/// `rm_read_metadata` (rmdec.c): the four CONT metadata strings.
fn rm_read_metadata(
    metadata: &mut Option<AVDictionary>,
    io: &mut dyn AvioRead,
    wide: bool,
) {
    for key in &FF_RM_METADATA {
        let len = if wide { avio_rb16(io) } else { avio_r8(io) };
        if len > 0 {
            let mut buf = [0u8; 1024];
            get_strl(io, &mut buf, len as i32);
            let value = cstr(&buf);
            av_dict_set(metadata, Some(key), Some(&value), 0);
        }
    }
}

/// `rm_read_audio_stream_info` (rmdec.c), inlined from `crate::rmdec`
/// (private there).  `read_all` is the C flag.
fn rm_read_audio_stream_info(
    metadata: &mut Option<AVDictionary>,
    io: &mut dyn AvioRead,
    st: &mut AVStream,
    ast: &mut RMStream,
    read_all: bool,
) -> Result<(), i32> {
    // ra type header
    let version = avio_rb16(io);
    if version == 3 {
        let header_size = i64::from(avio_rb16(io));
        let startpos = io.avio_tell();
        avio_skip(io, 8);
        let bytes_per_minute = avio_rb16(io);
        avio_skip(io, 4);
        rm_read_metadata(metadata, io, false);
        if startpos + header_size >= io.avio_tell() + 2 {
            // fourcc (should always be "lpcJ")
            avio_r8(io);
            let mut buf = [0u8; 256];
            get_str8(io, &mut buf);
        }
        // Skip extra header crap (this should never happen)
        if startpos + header_size > io.avio_tell() {
            let tell = io.avio_tell();
            avio_skip(io, header_size + startpos - tell);
        }
        if bytes_per_minute != 0 {
            st.codecpar.bit_rate = 8i64 * i64::from(bytes_per_minute) / 60;
        }
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4); // AV_CHANNEL_LAYOUT_MONO
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_RA_144;
        ast.deint_id = DEINT_ID_INT0;
    } else {
        // old version (4) / 5
        let mut buf = [0u8; 256];
        avio_skip(io, 2); // unused
        avio_rb32(io); // .ra4
        avio_rb32(io); // data size
        avio_rb16(io); // version2
        avio_rb32(io); // header size
        let flavor = avio_rb16(io); // add codec info / flavor
        let coded_framesize = avio_rb32(io) as i32; // coded frame size
        if coded_framesize < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ast.coded_framesize = coded_framesize;

        avio_rb32(io); // ???
        let bytes_per_minute = avio_rb32(io);
        if version == 4 && bytes_per_minute != 0 {
            st.codecpar.bit_rate = 8i64 * i64::from(bytes_per_minute) / 60;
        }
        avio_rb32(io); // ???
        let sub_packet_h = avio_rb16(io) as i32; // 1
        ast.sub_packet_h = sub_packet_h;
        st.codecpar.block_align = avio_rb16(io) as i32; // frame size
        let sub_packet_size = avio_rb16(io); // sub packet size
        ast.sub_packet_size = sub_packet_size as i32;
        avio_rb16(io); // ???
        if version == 5 {
            avio_rb16(io);
            avio_rb16(io);
            avio_rb16(io);
        }
        st.codecpar.sample_rate = avio_rb16(io) as i32;
        avio_rb32(io);
        st.codecpar.ch_layout.nb_channels = avio_rb16(io) as i32;
        if version == 5 {
            ast.deint_id = avio_rl32(io) as i32;
            ffio_read_size(io, &mut buf[..4])?;
            buf[4] = 0;
        } else {
            buf[0] = 0;
            buf[1] = 0;
            buf[2] = 0;
            buf[3] = 0;
            get_str8(io, &mut buf); // desc
            ast.deint_id = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            get_str8(io, &mut buf); // desc
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u32;
        st.codecpar.codec_id = codec_get_id(st.codecpar.codec_tag);

        match st.codecpar.codec_id {
            AV_CODEC_ID_AC3 => {
                // sti->need_parsing = AVSTREAM_PARSE_FULL (demux-core concern)
            }
            AV_CODEC_ID_RA_288 => {
                st.codecpar.extradata.clear();
                ast.audio_framesize = st.codecpar.block_align;
                st.codecpar.block_align = coded_framesize;
            }
            AV_CODEC_ID_COOK => {
                // sti->need_parsing = AVSTREAM_PARSE_HEADERS (demux-core concern)
                // fallthrough
                let codecdata_length;
                if read_all {
                    codecdata_length = 0;
                } else {
                    avio_rb16(io);
                    avio_r8(io);
                    if version == 5 {
                        avio_r8(io);
                    }
                    codecdata_length = avio_rb32(io);
                    if codecdata_length > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                        return Err(-1);
                    }
                }
                ast.audio_framesize = st.codecpar.block_align;
                if st.codecpar.codec_id == AV_CODEC_ID_SIPR {
                    if flavor > 3 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = i32::from(
                        rustmpeg_format_core::rmsipr::FF_SIPR_SUBPK_SIZE[flavor as usize],
                    );
                    // sti->need_parsing = AVSTREAM_PARSE_FULL_RAW
                } else {
                    if sub_packet_size == 0 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = ast.sub_packet_size;
                }
                rm_read_extradata(io, &mut st.codecpar, codecdata_length)?;
            }
            AV_CODEC_ID_ATRAC3 | AV_CODEC_ID_SIPR => {
                let codecdata_length;
                if read_all {
                    codecdata_length = 0;
                } else {
                    avio_rb16(io);
                    avio_r8(io);
                    if version == 5 {
                        avio_r8(io);
                    }
                    codecdata_length = avio_rb32(io);
                    if codecdata_length > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                        return Err(-1);
                    }
                }
                ast.audio_framesize = st.codecpar.block_align;
                if st.codecpar.codec_id == AV_CODEC_ID_SIPR {
                    if flavor > 3 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = i32::from(
                        rustmpeg_format_core::rmsipr::FF_SIPR_SUBPK_SIZE[flavor as usize],
                    );
                    // sti->need_parsing = AVSTREAM_PARSE_FULL_RAW
                } else {
                    if sub_packet_size == 0 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = ast.sub_packet_size;
                }
                rm_read_extradata(io, &mut st.codecpar, codecdata_length)?;
            }
            AV_CODEC_ID_AAC => {
                avio_rb16(io);
                avio_r8(io);
                if version == 5 {
                    avio_r8(io);
                }
                let codecdata_length = avio_rb32(io);
                if codecdata_length > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                    return Err(-1);
                }
                if codecdata_length >= 1 {
                    avio_r8(io);
                    rm_read_extradata(io, &mut st.codecpar, codecdata_length - 1)?;
                }
            }
            _ => {}
        }
        match ast.deint_id {
            DEINT_ID_INT4 => {
                if ast.coded_framesize > ast.audio_framesize
                    || sub_packet_h <= 1
                    || i64::from(ast.coded_framesize) * i64::from(sub_packet_h)
                        > (2 + i64::from(sub_packet_h & 1)) * i64::from(ast.audio_framesize)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if i64::from(ast.coded_framesize) * i64::from(sub_packet_h)
                    != 2 * i64::from(ast.audio_framesize)
                {
                    // avpriv_request_sample(s, "mismatching interleaver parameters")
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            DEINT_ID_GENR => {
                if ast.sub_packet_size <= 0 || ast.sub_packet_size > ast.audio_framesize {
                    return Err(AVERROR_INVALIDDATA);
                }
                if ast.audio_framesize % ast.sub_packet_size != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            DEINT_ID_SIPR | DEINT_ID_INT0 | DEINT_ID_VBRS | DEINT_ID_VBRF => {}
            _ => {
                // av_log(s, AV_LOG_ERROR, "Unknown interleaver %"PRIX32"\n", ...)
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if ast.deint_id == DEINT_ID_INT4
            || ast.deint_id == DEINT_ID_GENR
            || ast.deint_id == DEINT_ID_SIPR
        {
            if st.codecpar.block_align <= 0
                || i64::from(ast.audio_framesize) * i64::from(sub_packet_h) > i64::from(i32::MAX)
                || ast.audio_framesize * sub_packet_h < st.codecpar.block_align
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = ast.audio_framesize * sub_packet_h;
            if size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            ast.pkt = AVPacket::with_capacity(size as usize);
        }

        if read_all {
            avio_r8(io);
            avio_r8(io);
            avio_r8(io);
            rm_read_metadata(metadata, io, false);
        }
    }
    Ok(())
}

/// `ff_rm_read_mdpr_codecdata` (rmdec.c), inlined from `crate::rmdec`
/// (private there) and adapted to take `&mut AVStream` directly.
/// Returns `Ok(true)` when the stream must be removed (the
/// `logical-fileinfo` pseudo-stream).
fn ff_rm_read_mdpr_codecdata(
    metadata: &mut Option<AVDictionary>,
    io: &mut dyn AvioRead,
    st: &mut AVStream,
    rst: &mut RMStream,
    codec_data_size: u32,
    mime: Option<&str>,
) -> Result<bool, i32> {
    if codec_data_size > i32::MAX as u32 {
        return Err(AVERROR_INVALIDDATA);
    }
    if codec_data_size == 0 {
        return Ok(false);
    }

    // Duplicate tags
    if st.codecpar.codec_type != AVMEDIA_TYPE_UNKNOWN
        && st.codecpar.codec_type != AVMEDIA_TYPE_DATA
    {
        return Err(AVERROR_INVALIDDATA);
    }

    avpriv_set_pts_info(st, 64, 1, 1000);
    let codec_pos = io.avio_tell();
    let v = avio_rb32(io);

    if v == mktag(0xfd, b'a', b'r', b'.') as u32 {
        // ra type header
        if rm_read_audio_stream_info(metadata, io, st, rst, false).is_err() {
            return Err(-1);
        }
    } else if v == mktag(b'L', b'S', b'D', b':') as u32 {
        io.avio_seek(-4, 1)?;
        rm_read_extradata(io, &mut st.codecpar, codec_data_size)?;

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = {
            let ed = &st.codecpar.extradata;
            u32::from_le_bytes([ed[0], ed[1], ed[2], ed[3]])
        };
        let tag = st.codecpar.codec_tag;
        st.codecpar.codec_id = codec_get_id(tag);
    } else if mime == Some("logical-fileinfo") {
        // ff_remove_stream(s, st): the caller removes the stream (and its
        // RMStream) after this function returns.
        let property_count;
        if avio_rb16(io) != 0 {
            // av_log(s, AV_LOG_WARNING, "Unsupported version\n")
            // goto skip
            property_count = 0;
        } else {
            let stream_count = avio_rb16(io);
            avio_skip(io, 6 * i64::from(stream_count));
            let rule_count = avio_rb16(io);
            avio_skip(io, 2 * i64::from(rule_count));
            property_count = avio_rb16(io);
        }
        for _ in 0..property_count {
            let mut name = [0u8; 128];
            let mut val = [0u8; 128];
            avio_rb32(io);
            if avio_rb16(io) != 0 {
                // av_log(s, AV_LOG_WARNING, "Unsupported Name value property version\n")
                // goto skip (skip just this one)
                continue;
            }
            get_str8(io, &mut name);
            match avio_rb32(io) {
                2 => {
                    let len = avio_rb16(io);
                    get_strl(io, &mut val, len as i32);
                    let key = cstr(&name);
                    let value = cstr(&val);
                    av_dict_set(metadata, Some(&key), Some(&value), 0);
                }
                _ => {
                    let len = avio_rb16(io);
                    avio_skip(io, i64::from(len));
                }
            }
        }
        return Ok(true);
    } else {
        let fps;
        if avio_rl32(io) != mktag(b'V', b'I', b'D', b'O') as u32 {
            // fail1:
            // av_log(s, AV_LOG_WARNING, "Unsupported stream type %08x\n", v)
            // goto skip
            let size = io.avio_tell() - codec_pos;
            if codec_data_size >= size as u32 {
                avio_skip(io, i64::from(codec_data_size) - size);
            }
            return Ok(false);
        }
        st.codecpar.codec_tag = avio_rl32(io);
        let tag = st.codecpar.codec_tag;
        st.codecpar.codec_id = codec_get_id(tag);
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            // fail1:
            let size = io.avio_tell() - codec_pos;
            if codec_data_size >= size as u32 {
                avio_skip(io, i64::from(codec_data_size) - size);
            }
            return Ok(false);
        }
        st.codecpar.width = avio_rb16(io) as i32;
        st.codecpar.height = avio_rb16(io) as i32;
        avio_skip(io, 2); // looks like bits per sample
        avio_skip(io, 4); // always zero?
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_TIMESTAMPS
        fps = avio_rb32(io) as i32;

        let consumed = io.avio_tell() - codec_pos;
        rm_read_extradata(io, &mut st.codecpar, codec_data_size - consumed as u32)?;

        if fps > 0 {
            let (num_out, den_out, _exact) = av_reduce(0x10000, i64::from(fps), (1 << 30) - 1);
            st.avg_frame_rate = AVRational::new(den_out, num_out);
            let avg = st.avg_frame_rate;
            st.r_frame_rate = avg;
        }
        // else if (s->error_recognition & AV_EF_EXPLODE) -> skipped: the local
        // AVFormatContext has no error_recognition field.
    }

    // skip: skip codec info
    let size = io.avio_tell() - codec_pos;
    if codec_data_size >= size as u32 {
        avio_skip(io, i64::from(codec_data_size) - size);
    }
    // else av_log(s, AV_LOG_WARNING, "codec_data_size %u < size %d\n", ...)
    Ok(false)
}

// ---------------------------------------------------------------------------
// ff_rdt_parse_header
// ---------------------------------------------------------------------------

/// `ff_rdt_parse_header` (rdt.c): parse an RDT packet header.
///
/// Returns the number of header bytes consumed (including any skipped
/// status packets), or a negative error.  The output parameters are only
/// written on success (C semantics: the C code writes them unconditionally
/// after the length check, so a failure leaves them untouched here too).
pub fn ff_rdt_parse_header(
    buf: &[u8],
    len: i32,
    pset_id: &mut i32,
    pseq_no: &mut i32,
    pstream_id: &mut i32,
    pis_keyframe: &mut i32,
    ptimestamp: &mut u32,
) -> i32 {
    let mut consumed = 0i32;
    let mut pos = 0usize;
    let mut len = len;

    // skip status packets
    while len >= 5 && buf.get(pos + 1) == Some(&0xFF) {
        let flags = buf.get(pos).copied().unwrap_or(0);
        if flags & 0x80 == 0 {
            return -1; // not followed by a data packet
        }
        let pkt_len = u32::from(buf.get(pos + 3).copied().unwrap_or(0)) << 8
            | u32::from(buf.get(pos + 4).copied().unwrap_or(0));
        if pkt_len > len as u32 {
            return AVERROR_INVALIDDATA;
        }
        if pkt_len == 0 {
            // C would spin forever here; defensive.
            return -1;
        }
        pos += pkt_len as usize;
        len -= pkt_len as i32;
        consumed += pkt_len as i32;
    }
    if len < 16 {
        return -1;
    }
    let end = pos.saturating_add(len as usize).min(buf.len());
    let data = &buf[pos.min(end)..end];
    let mut gb = GetBitContext::init_get_bits(data);
    let len_included = gb.get_bits1();
    let need_reliable = gb.get_bits1();
    let mut set_id = gb.get_bits(5) as i32;
    gb.skip_bits(1);
    let seq_no = gb.get_bits(16) as i32;
    if len_included != 0 {
        gb.skip_bits(16);
    }
    gb.skip_bits(2);
    let mut stream_id = gb.get_bits(5) as i32;
    let is_keyframe = i32::from(gb.get_bits1() == 0);
    let timestamp = gb.get_bits_long(32);
    if set_id == 0x1f {
        set_id = gb.get_bits(16) as i32;
    }
    if need_reliable != 0 {
        gb.skip_bits(16);
    }
    if stream_id == 0x1f {
        stream_id = gb.get_bits(16) as i32;
    }

    *pset_id = set_id;
    *pseq_no = seq_no;
    *pstream_id = stream_id;
    *pis_keyframe = is_keyframe;
    *ptimestamp = timestamp;

    consumed + (gb.get_bits_count() >> 3)
}

// ---------------------------------------------------------------------------
// rdt_parse_packet / ff_rdt_parse_packet
// ---------------------------------------------------------------------------

/// Retrieve one cached audio packet (`get_cache` label of `rdt_parse_packet`).
/// Returns `audio_pkt_cnt > 0`.
fn rdt_get_cache(
    rdt: &mut PayloadContext,
    st: &mut AVStream,
    pkt: &mut AVPacket,
    idx: usize,
) -> i32 {
    let PayloadContext {
        rm,
        rmst,
        rm_pb,
        audio_pkt_cnt,
        ..
    } = rdt;
    let Some(rmst) = rmst.get_mut(idx).and_then(Option::as_mut) else {
        return AVERROR_INVALIDDATA;
    };
    let is_aac = st.codecpar.codec_id == AV_CODEC_ID_AAC;
    let mut scratch = MemoryIo::from_slice(&[]);
    let io: &mut dyn AvioRead = if is_aac {
        rm_pb.as_mut().unwrap_or(&mut scratch)
    } else {
        &mut scratch
    };
    *audio_pkt_cnt = ff_rm_retrieve_cache(rm, io, st, rmst, pkt);
    if *audio_pkt_cnt == 0 && is_aac {
        *rm_pb = None;
    }
    i32::from(*audio_pkt_cnt > 0)
}

/// `rdt_parse_packet` (rdt.c): the RDT payload handler.  The C `ctx`
/// argument is unused by the body (it is only part of the
/// `DynamicPayloadPacketHandlerProc` signature) and is dropped here.
///
/// Returns <0 on error, 0 when a packet was produced and 1 when cached
/// audio packets remain (call again with `buf = None`).
fn rdt_parse_packet(
    rdt: &mut PayloadContext,
    st: &mut AVStream,
    pkt: &mut AVPacket,
    timestamp: &mut u32,
    buf: Option<&[u8]>,
    len: i32,
    _rtp_seq: u16,
    flags: i32,
) -> i32 {
    let idx = st.index as usize;
    if idx >= rdt.nb_rmst || rdt.rmst.get(idx).is_none_or(Option::is_none) {
        return AVERROR_INVALIDDATA;
    }

    let ret;
    if rdt.audio_pkt_cnt == 0 {
        let data = buf.unwrap_or(&[]);
        let mut pb = MemoryIo::from_slice(data);
        let rmflags = if flags & RTP_FLAG_KEY != 0 { 2 } else { 0 };
        let mut seq = 1i32;
        let rmst = rdt.rmst.get_mut(idx).and_then(Option::as_mut).unwrap();
        let res = ff_rm_parse_packet(
            &mut rdt.rm,
            &mut pb,
            st,
            rmst,
            len,
            pkt,
            &mut seq,
            rmflags,
            i64::from(*timestamp),
        );
        let pos = pb.avio_tell();
        if res < 0 {
            return res;
        }
        if res > 0 {
            if st.codecpar.codec_id == AV_CODEC_ID_AAC {
                let n = len - pos as i32;
                if n > (RTP_MAX_PACKET_LENGTH + AV_INPUT_BUFFER_PADDING_SIZE) as i32 {
                    return AVERROR_INVALIDDATA;
                }
                if n > 0 {
                    let start = (pos as usize).min(data.len());
                    let end = (start + n as usize).min(data.len());
                    rdt.buffer[..end - start].copy_from_slice(&data[start..end]);
                    let backing = rdt.buffer[..end - start].to_vec();
                    rdt.rm_pb = Some(MemoryIo::from_slice(&backing));
                } else {
                    rdt.rm_pb = Some(MemoryIo::from_slice(&[]));
                }
            }
            ret = rdt_get_cache(rdt, st, pkt, idx);
        } else {
            ret = 0;
        }
    } else {
        ret = rdt_get_cache(rdt, st, pkt, idx);
    }
    pkt.stream_index = st.index;
    pkt.pts = i64::from(*timestamp);
    ret
}

/// `ff_rdt_parse_packet` (rdt.c): parse one RDT packet (header + payload).
///
/// `buf = None` models the C `bufptr = NULL` continuation call (return the
/// next cached audio packet).  Returns <0 on error, 0 on a produced packet
/// and 1 when more cached packets follow.
pub fn ff_rdt_parse_packet(
    s: &mut RdtDemuxContext,
    ctx: &mut AVFormatContext,
    pkt: &mut AVPacket,
    buf: Option<&[u8]>,
    len: i32,
) -> i32 {
    if !s.has_parse_packet {
        return -1;
    }

    if buf.is_none() && s.prev_stream_id != -1 {
        // return the next packets, if any
        let mut timestamp = 0u32; // not used when buf is NULL
        let idx = s.first_stream_idx + s.prev_stream_id;
        if idx < 0 || idx as usize >= ctx.streams.len() {
            return -1;
        }
        let st = &mut ctx.streams[idx as usize];
        return rdt_parse_packet(
            &mut s.payload,
            st,
            pkt,
            &mut timestamp,
            None,
            0,
            0,
            0,
        );
    }

    if len < 12 {
        return -1;
    }
    let data = buf.unwrap_or(&[]);
    let mut set_id = 0i32;
    let mut seq_no = 0i32;
    let mut stream_id = 0i32;
    let mut is_keyframe = 0i32;
    let mut timestamp = 0u32;
    let rv = ff_rdt_parse_header(
        data,
        len,
        &mut set_id,
        &mut seq_no,
        &mut stream_id,
        &mut is_keyframe,
        &mut timestamp,
    );
    if rv < 0 {
        return rv;
    }
    let mut flags = 0i32;
    if is_keyframe != 0
        && (set_id != s.prev_set_id
            || timestamp != s.prev_timestamp
            || stream_id != s.prev_stream_id)
    {
        flags |= RTP_FLAG_KEY;
        s.prev_set_id = set_id;
        s.prev_timestamp = timestamp;
    }
    s.prev_stream_id = stream_id;
    if s.prev_stream_id >= s.n_streams {
        s.prev_stream_id = -1;
        return -1;
    }
    let idx = s.first_stream_idx + s.prev_stream_id;
    if idx < 0 || idx as usize >= ctx.streams.len() {
        return -1;
    }
    let hdr = rv as usize;
    let payload_len = len - rv;
    let payload: &[u8] = if hdr <= data.len() {
        let rest = &data[hdr..];
        &rest[..(payload_len.max(0) as usize).min(rest.len())]
    } else {
        &[]
    };
    let st = &mut ctx.streams[idx as usize];
    rdt_parse_packet(
        &mut s.payload,
        st,
        pkt,
        &mut timestamp,
        Some(payload),
        payload_len,
        0,
        flags,
    )
}

// ---------------------------------------------------------------------------
// SDP line parsing
// ---------------------------------------------------------------------------

/// `rdt_parse_b64buf` (rdt.c): decode an `OpaqueData:buffer;` base64 blob.
/// Returns the zero-padded buffer (`mlti_data_size` bytes, see the module
/// docs).  The C `NULL` return is the `av_mallocz` failure path, which is
/// not representable with Rust `Vec`.
fn rdt_parse_b64buf(target_len: &mut u32, p: &str) -> Vec<u8> {
    let mut len = p.len() as i32;
    let mut p = p;
    if p.starts_with('"') {
        p = &p[1..];
        len -= 2; // skip embracing " at start/end
    }
    *target_len = (len * 3 / 4) as u32;
    let tl = *target_len as usize;
    let mut target = vec![0u8; tl];
    // C av_base64_decode takes a NUL-terminated string.
    let input = p.as_bytes();
    let nul = input.iter().position(|&b| b == 0).unwrap_or(input.len());
    let _ = av_base64_decode(&mut target, &input[..nul]);
    target
}

/// `rdt_parse_sdp_line` (rdt.c): the RDT dynamic handler's
/// `parse_sdp_a_line`.  `line` is the SDP `a=` line content *after* the
/// `a=` prefix (as the RTSP demuxer passes it).
pub fn rdt_parse_sdp_line(
    ctx: &mut AVFormatContext,
    st_index: i32,
    rdt: &mut PayloadContext,
    line: &str,
) -> i32 {
    let st_index_us = st_index as usize;
    if st_index_us >= ctx.streams.len() {
        return 0;
    }
    let stream_id = ctx.streams[st_index_us].id;

    if let Some(rest) = line.strip_prefix("OpaqueData:buffer;") {
        let data = rdt_parse_b64buf(&mut rdt.mlti_data_size, rest);
        rdt.mlti_data = Some(data);
    } else if let Some(rest) = line.strip_prefix("StartTime:integer;") {
        // ffstream(stream)->first_dts = atoi(p)
        let v = c_atoi(rest);
        first_dts_set(&mut ctx.streams[st_index_us], v);
    } else if line.starts_with("ASMRuleBook:string;") {
        // The rulebook string itself is not used here: this branch only
        // allocates the RMStreams and forwards the MLTI MDPR chunk.  (The
        // rulebook is parsed by real_parse_asm_rulebook on the
        // ff_real_parse_sdp_a_line path.)
        let mut first = -1i32;
        let nb = ctx.streams.len();
        for n in 0..nb {
            if ctx.streams[n].id == stream_id {
                let count = ctx.streams[n].index + 1;
                if first == -1 {
                    first = n as i32;
                }
                if rdt.nb_rmst < count as usize {
                    rdt.rmst.resize(count as usize, None);
                    rdt.nb_rmst = count as usize;
                }
                if rdt.rmst[ctx.streams[n].index as usize].is_some() {
                    continue;
                }
                rdt.rmst[ctx.streams[n].index as usize] = Some(ff_rm_alloc_rmstream());
                let rule_nr = (n as i32 - first) * 2;
                let st = &mut ctx.streams[n];
                rdt_load_mdpr(rdt, st, rule_nr);
            }
        }
    }
    0
}

/// C `atoi`: optional whitespace, optional sign, decimal digits; stops at
/// the first non-digit; the result is an `int` (i32) in C, so it is
/// clamped to the i32 range here.
fn c_atoi(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add(i64::from(b[i] - b'0'));
        i += 1;
    }
    let v = v.min(i64::from(i32::MAX));
    if neg {
        -v
    } else {
        v
    }
}

/// `real_parse_asm_rule` (rmdec.c/rdt.c): find
/// `averagebandwidth=<i64>` / `AverageBandwidth=<i64>` in the comma-separated
/// statements of `p[..end]` and assign it to `st->codecpar->bit_rate`.
fn real_parse_asm_rule(st: &mut AVStream, p: &str, end: usize) {
    let rule = &p[..end.min(p.len())];
    for stmt in rule.split(',') {
        if let Some(v) = sscanf_averagebandwidth(stmt) {
            st.codecpar.bit_rate = v;
            return;
        }
    }
}

/// The `sscanf(p, " %*1[Aa]verage%*1[Bb]andwidth=%"SCNd64, ...)` match.
fn sscanf_averagebandwidth(stmt: &str) -> Option<i64> {
    let b = stmt.as_bytes();
    let mut i = 0usize;
    // " " skips whitespace
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    // %*1[Aa]verage
    if i >= b.len() || !(b[i] == b'a' || b[i] == b'A') {
        return None;
    }
    i += 1;
    if !stmt[i..].starts_with("verage") {
        return None;
    }
    i += "verage".len();
    // %*1[Bb]andwidth=
    if i >= b.len() || !(b[i] == b'b' || b[i] == b'B') {
        return None;
    }
    i += 1;
    if !stmt[i..].starts_with("andwidth=") {
        return None;
    }
    i += "andwidth=".len();
    // %lld skips whitespace, optional sign, decimal digits
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let digits = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    stmt[start..i].parse::<i64>().ok()
}

/// `add_dstream` (rdt.c): `avformat_new_stream` + copy id/codec_type/first_dts.
/// The original stream is addressed by index (the C pointer survives the
/// `avformat_new_stream` realloc; Rust must re-borrow).  Returns the new
/// stream index.
fn add_dstream(ctx: &mut AVFormatContext, orig_idx: usize) -> usize {
    let id = ctx.streams[orig_idx].id;
    let codec_type = ctx.streams[orig_idx].codecpar.codec_type;
    let fd = first_dts_get(&ctx.streams[orig_idx]);
    let idx = ctx.streams.len();
    let st = ctx.new_stream();
    st.id = id;
    st.codecpar.codec_type = codec_type;
    first_dts_set(st, fd);
    idx
}

/// `real_parse_asm_rulebook` (rdt.c): parse the `ASMRuleBook:string;` value,
/// creating one stream per even rule.  `orig_idx` is the index of the
/// stream the rulebook belongs to.
fn real_parse_asm_rulebook(ctx: &mut AVFormatContext, orig_idx: usize, p: &str) {
    let mut p = p;
    if p.starts_with('"') {
        p = &p[1..];
    }
    let mut n_rules = 0i32;
    let mut odd = 0i32;
    while let Some(end_rel) = p.find(';') {
        if odd == 0 && end_rel != 0 {
            let st_idx = if n_rules > 0 {
                add_dstream(ctx, orig_idx)
            } else {
                orig_idx
            };
            real_parse_asm_rule(&mut ctx.streams[st_idx], p, end_rel);
            n_rules += 1;
        }
        p = &p[end_rel + 1..];
        odd ^= 1;
    }
}

/// `ff_real_parse_sdp_a_line` (rdt.c): dispatch a Real server SDP `a=` line.
pub fn ff_real_parse_sdp_a_line(ctx: &mut AVFormatContext, stream_index: i32, line: &str) {
    if let Some(rest) = line.strip_prefix("ASMRuleBook:string;") {
        if stream_index >= 0 && (stream_index as usize) < ctx.streams.len() {
            real_parse_asm_rulebook(ctx, stream_index as usize, rest);
        }
    }
}

// ---------------------------------------------------------------------------
// inlined rmdec.c packet helpers (private in crate::rmdec)
// ---------------------------------------------------------------------------

/// `get_num` (rmdec.c).
fn get_num(io: &mut dyn AvioRead, len: &mut i32) -> i32 {
    let mut n = avio_rb16(io);
    *len -= 2;
    n &= 0x7FFF;
    if n >= 0x4000 {
        (n - 0x4000) as i32
    } else {
        let n1 = avio_rb16(io);
        *len -= 2;
        ((n << 16) | n1) as i32
    }
}

/// `readfull` (rmdec.c): read `dst.len()` bytes, zero-filling a short read.
fn readfull(io: &mut dyn AvioRead, dst: &mut [u8]) {
    let mut filled = 0usize;
    while filled < dst.len() {
        match io.avio_read(&mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => break,
        }
    }
    if filled < dst.len() {
        dst[filled..].fill(0);
    }
}

/// `rm_assemble_video_frame` (rmdec.c). Returns 0 when a frame is complete,
/// 1 for a partial frame, <0 on error.
fn rm_assemble_video_frame(
    rm: &mut RMDemuxContext,
    io: &mut dyn AvioRead,
    vst: &mut RMStream,
    pkt: &mut AVPacket,
    len: i32,
    pseq: &mut i32,
    timestamp: &mut i64,
) -> i32 {
    let mut len = len;
    let hdr = avio_r8(io);
    len -= 1;
    let type_ = hdr >> 6;

    let mut seq = 0i32;
    let mut pic_num = 0i32;
    let mut len2 = 0i32;
    let mut pos = 0i32;
    if type_ != 3 {
        // not frame as a part of packet
        seq = avio_r8(io) as i32;
        len -= 1;
    }
    if type_ != 1 {
        // not whole frame
        len2 = get_num(io, &mut len);
        pos = get_num(io, &mut len);
        pic_num = avio_r8(io) as i32;
        len -= 1;
    }
    if len < 0 {
        // av_log(s, AV_LOG_ERROR, "Insufficient data\n")
        return -1;
    }
    rm.remaining_len = len;
    if type_ & 1 != 0 {
        // frame, not slice
        if type_ == 3 {
            // frame as a part of packet
            len = len2;
            *timestamp = i64::from(pos);
        }
        if rm.remaining_len < len {
            // av_log(s, AV_LOG_ERROR, "Insufficient remaining len\n")
            return -1;
        }
        rm.remaining_len -= len;
        if len + 9 < 0 {
            return AVERROR_ENOMEM;
        }
        *pkt = AVPacket::with_capacity((len + 9) as usize);
        {
            let data = pkt.make_writable();
            data[0] = 0;
            data[1..5].copy_from_slice(&1u32.to_le_bytes());
            data[5..9].copy_from_slice(&0u32.to_le_bytes());
            if ffio_read_size(io, &mut data[9..9 + len as usize]).is_err() {
                // av_packet_unref(pkt); av_log "Failed to read %d bytes"
                *pkt = AVPacket::default();
                return AVERROR_INVALIDDATA;
            }
        }
        return 0;
    }
    // now we have to deal with single slice
    *pseq = seq;
    if (seq & 0x7F) == 1 || vst.curpic_num != pic_num {
        if len2 > ffio_limit(io, len2) {
            // av_log(s, AV_LOG_ERROR, "Impossibly sized packet\n")
            return AVERROR_INVALIDDATA;
        }
        vst.slices = (((hdr & 0x3F) << 1) + 1) as i32;
        vst.videobufsize = len2 + 8 * vst.slices + 1;
        vst.pkt = AVPacket::default(); // av_packet_unref
        if vst.videobufsize < 0 {
            return AVERROR_ENOMEM;
        }
        vst.pkt = AVPacket::with_capacity(vst.videobufsize as usize);
        vst.videobufpos = 8 * vst.slices + 1;
        vst.cur_slice = 0;
        vst.curpic_num = pic_num;
        vst.pktpos = io.avio_tell();
    }

    if type_ == 2 {
        len = len.min(pos);
    }

    vst.cur_slice += 1;
    if vst.cur_slice > vst.slices {
        // av_log(s, AV_LOG_ERROR, "cur slice %d, too large\n")
        return 1;
    }
    if vst.pkt.buf.is_none() {
        return AVERROR_ENOMEM;
    }
    {
        let data = vst.pkt.make_writable();
        let off = (8 * vst.cur_slice - 7) as usize;
        data[off..off + 4].copy_from_slice(&1u32.to_le_bytes());
        let off2 = (8 * vst.cur_slice - 3) as usize;
        let val = vst.videobufpos - 8 * vst.slices - 1;
        data[off2..off2 + 4].copy_from_slice(&val.to_le_bytes());
        if vst.videobufpos + len > vst.videobufsize {
            // av_log(s, AV_LOG_ERROR, "outside videobufsize\n")
            return 1;
        }
        let dst = vst.videobufpos as usize;
        if ffio_read_size(io, &mut data[dst..dst + len as usize]).is_err() {
            return AVERROR_INVALIDDATA;
        }
    }
    vst.videobufpos += len;
    rm.remaining_len -= len;

    if type_ == 2 || vst.videobufpos == vst.videobufsize {
        {
            let data = vst.pkt.make_writable();
            data[0] = (vst.cur_slice - 1) as u8;
        }
        // av_packet_move_ref(pkt, &vst->pkt)
        *pkt = std::mem::take(&mut vst.pkt);
        if vst.slices != vst.cur_slice {
            // FIXME find out how to set slices correct from the begin
            let data = pkt.make_writable();
            let src_off = 1 + 8 * vst.slices as usize;
            let dst_off = 1 + 8 * vst.cur_slice as usize;
            let n = vst.videobufpos as usize - 1 - 8 * vst.slices as usize;
            data.copy_within(src_off..src_off + n, dst_off);
        }
        // av_shrink_packet(pkt, vst->videobufpos + 8*(vst->cur_slice - vst->slices))
        let new_size = (vst.videobufpos + 8 * (vst.cur_slice - vst.slices)) as usize;
        {
            let pts = pkt.pts;
            let dts = pkt.dts;
            let duration = pkt.duration;
            let stream_index = pkt.stream_index;
            let fl = pkt.flags;
            let pos = pkt.pos;
            let time_base = pkt.time_base;
            let side_data = std::mem::take(&mut pkt.side_data);
            let data = pkt.data()[..new_size].to_vec();
            *pkt = AVPacket::new(&data);
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = duration;
            pkt.stream_index = stream_index;
            pkt.flags = fl;
            pkt.pos = pos;
            pkt.time_base = time_base;
            pkt.side_data = side_data;
        }
        pkt.pts = AV_NOPTS_VALUE;
        pkt.pos = vst.pktpos;
        vst.slices = 0;
        return 0;
    }

    1
}

/// `rm_ac3_swap_bytes` (rmdec.c): AC-3 payloads are stored byte-swapped.
fn rm_ac3_swap_bytes(st: &AVStream, pkt: &mut AVPacket) {
    if st.codecpar.codec_id == AV_CODEC_ID_AC3 {
        let data = pkt.make_writable();
        let mut j = 0usize;
        while j + 1 < data.len() {
            data.swap(j, j + 1);
            j += 2;
        }
    }
}

/// `ff_rm_parse_packet` (rmdec.c), inlined from `crate::rmdec` (private
/// there).  Returns <0 on error, 0 when a packet was placed in `pkt`, >0
/// when cached audio packets are available.
fn ff_rm_parse_packet(
    rm: &mut RMDemuxContext,
    io: &mut dyn AvioRead,
    st: &mut AVStream,
    ast: &mut RMStream,
    len: i32,
    pkt: &mut AVPacket,
    seq: &mut i32,
    flags: i32,
    timestamp: i64,
) -> i32 {
    let mut timestamp = timestamp;
    if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
        rm.current_stream = st.id;
        let ret = rm_assemble_video_frame(rm, io, ast, pkt, len, seq, &mut timestamp);
        if ret != 0 {
            return if ret < 0 { ret } else { -1 }; // got partial frame or error
        }
    } else if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
        if ast.deint_id == DEINT_ID_GENR
            || ast.deint_id == DEINT_ID_INT4
            || ast.deint_id == DEINT_ID_SIPR
        {
            let sps = ast.sub_packet_size;
            let cfs = ast.coded_framesize;
            let h = ast.sub_packet_h;
            let mut y = ast.sub_packet_cnt;
            let w = ast.audio_framesize;

            if flags & 2 != 0 {
                y = 0;
                ast.sub_packet_cnt = 0;
            }
            if y == 0 {
                ast.audiotimestamp = timestamp;
            }

            let deint_id = ast.deint_id;
            {
                let buf = ast.pkt.make_writable();
                match deint_id {
                    DEINT_ID_INT4 => {
                        for x in 0..h / 2 {
                            let off = (x * 2 * w + y * cfs) as usize;
                            readfull(io, &mut buf[off..off + cfs as usize]);
                        }
                    }
                    DEINT_ID_GENR => {
                        for x in 0..w / sps {
                            let off =
                                (sps * (h * x + ((h + 1) / 2) * (y & 1) + (y >> 1))) as usize;
                            readfull(io, &mut buf[off..off + sps as usize]);
                        }
                    }
                    DEINT_ID_SIPR => {
                        let off = (y * w) as usize;
                        readfull(io, &mut buf[off..off + w as usize]);
                    }
                    _ => {}
                }
            }

            ast.sub_packet_cnt += 1;
            if ast.sub_packet_cnt < h {
                return -1;
            }
            if ast.deint_id == DEINT_ID_SIPR {
                let data = ast.pkt.make_writable();
                ff_rm_reorder_sipr_data(data, h, w);
            }

            ast.sub_packet_cnt = 0;
            rm.audio_stream_num = st.index;
            if st.codecpar.block_align <= 0 {
                // av_log(s, AV_LOG_ERROR, "Invalid block alignment %d\n")
                return AVERROR_INVALIDDATA;
            }
            rm.audio_pkt_cnt = h * w / st.codecpar.block_align;
        } else if ast.deint_id == DEINT_ID_VBRF || ast.deint_id == DEINT_ID_VBRS {
            rm.audio_stream_num = st.index;
            ast.sub_packet_cnt = ((avio_rb16(io) & 0xf0) >> 4) as i32;
            if ast.sub_packet_cnt != 0 {
                for x in 0..ast.sub_packet_cnt as usize {
                    ast.sub_packet_lengths[x] = avio_rb16(io) as i32;
                }
                rm.audio_pkt_cnt = ast.sub_packet_cnt;
                ast.audiotimestamp = timestamp;
            } else {
                return -1;
            }
        } else {
            match av_get_packet(io, len) {
                Ok(p) => *pkt = p,
                Err(e) => return e,
            }
            rm_ac3_swap_bytes(st, pkt);
        }
    } else {
        match av_get_packet(io, len) {
            Ok(p) => *pkt = p,
            Err(e) => return e,
        }
    }

    pkt.stream_index = st.index;

    pkt.pts = timestamp;
    if flags & 2 != 0 {
        pkt.flags |= pkt_flag::KEY;
    }

    if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
        rm.audio_pkt_cnt
    } else {
        0
    }
}

/// `ff_rm_retrieve_cache` (rmdec.c), inlined from `crate::rmdec` (private
/// there): retrieve one cached audio packet.
fn ff_rm_retrieve_cache(
    rm: &mut RMDemuxContext,
    io: &mut dyn AvioRead,
    st: &mut AVStream,
    ast: &mut RMStream,
    pkt: &mut AVPacket,
) -> i32 {
    // av_assert0(rm->audio_pkt_cnt > 0)
    if rm.audio_pkt_cnt <= 0 {
        return AVERROR_INVALIDDATA;
    }

    if ast.deint_id == DEINT_ID_VBRF || ast.deint_id == DEINT_ID_VBRS {
        let idx = (ast.sub_packet_cnt - rm.audio_pkt_cnt) as usize;
        let size = ast.sub_packet_lengths[idx];
        match av_get_packet(io, size) {
            Ok(p) => *pkt = p,
            Err(e) => return e,
        }
    } else {
        let ba = st.codecpar.block_align;
        if ba < 0 {
            return AVERROR_ENOMEM;
        }
        *pkt = AVPacket::with_capacity(ba as usize);
        let off = i64::from(ba)
            * (i64::from(ast.sub_packet_h) * i64::from(ast.audio_framesize) / i64::from(ba)
                - i64::from(rm.audio_pkt_cnt));
        if off >= 0 {
            let data = pkt.make_writable();
            let src = ast.pkt.data();
            let off = off as usize;
            if off + ba as usize <= src.len() && ba as usize <= data.len() {
                data[..ba as usize].copy_from_slice(&src[off..off + ba as usize]);
            }
        }
    }
    rm.audio_pkt_cnt -= 1;
    pkt.pts = ast.audiotimestamp;
    if pkt.pts != AV_NOPTS_VALUE {
        ast.audiotimestamp = AV_NOPTS_VALUE;
        pkt.flags = pkt_flag::KEY;
    } else {
        pkt.flags = 0;
    }
    pkt.stream_index = st.index;

    rm.audio_pkt_cnt
}

// ---------------------------------------------------------------------------
// RdtDemuxer: the raw-RDT-packet-dump file adapter (see module docs)
// ---------------------------------------------------------------------------

/// One stream set of a raw RDT dump.
#[derive(Debug)]
struct RdtSet {
    set_id: i32,
    ctx: RdtDemuxContext,
}

/// `ff_rdt_demuxer` file adapter: demux a raw RDT packet dump.
///
/// See the module documentation for the file format.  Upstream has no
/// file-based RDT demuxer; this is a Rust-side adapter over the literal
/// [`ff_rdt_parse_header`]/[`ff_rdt_parse_packet`] port.
#[derive(Debug)]
pub struct RdtDemuxer {
    data: Vec<u8>,
    pos: usize,
    sets: Vec<RdtSet>,
    /// `Some(set_idx)` when the previous packet returned 1 (cached audio
    /// packets remain): the next call continues with `buf = None`.
    pending: Option<usize>,
}

impl Default for RdtDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl RdtDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
            sets: Vec::new(),
            pending: None,
        }
    }

    /// Read the total length of the self-delimiting packet at `pos`
    /// (`len_included` is the MSB of the first header byte; the 16-bit
    /// `packet_len` field is bytes 3..5 big-endian), or `None`.
    fn packet_len_at(data: &[u8], pos: usize) -> Option<i32> {
        if pos + 5 > data.len() {
            return None;
        }
        if data[pos] & 0x80 == 0 {
            // len_included == 0: not self-delimiting, unsupported in a file
            return None;
        }
        let pkt_len = (u32::from(data[pos + 3]) << 8) | u32::from(data[pos + 4]);
        if pkt_len < 16 {
            return None;
        }
        Some(pkt_len as i32)
    }
}

impl InputFormat for RdtDemuxer {
    /// Rust-side probe heuristic (upstream `ff_rdt_demuxer` has no
    /// `read_probe`): the first packet must be self-delimiting with a sane
    /// length and a parseable header.
    fn probe(&self, data: &[u8]) -> i32 {
        let Some(pkt_len) = Self::packet_len_at(data, 0) else {
            return 0;
        };
        if pkt_len as usize > data.len() {
            return 0;
        }
        let mut set_id = 0i32;
        let mut seq_no = 0i32;
        let mut stream_id = 0i32;
        let mut is_keyframe = 0i32;
        let mut timestamp = 0u32;
        if ff_rdt_parse_header(
            data,
            pkt_len,
            &mut set_id,
            &mut seq_no,
            &mut stream_id,
            &mut is_keyframe,
            &mut timestamp,
        ) < 0
        {
            return 0;
        }
        RDT_PROBE_SCORE
    }

    fn name(&self) -> &'static str {
        "rdt"
    }

    fn long_name(&self) -> &'static str {
        "RDT demuxer"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Buffer the whole dump (RDT dumps are small; upstream receives
        // bounded datagrams anyway).
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match io.avio_read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(AVERROR_EOF) => break,
                Err(e) => return Err(e),
            }
        }
        self.data = buf;
        self.pos = 0;
        self.pending = None;

        // Pre-scan: discover the (set_id, stream_id) pairs.
        let mut seen: Vec<(i32, i32)> = Vec::new(); // (set_id, stream_id), first-seen order
        let mut pos = 0usize;
        while pos < self.data.len() {
            let Some(pkt_len) = Self::packet_len_at(&self.data, pos) else {
                return Err(AVERROR_INVALIDDATA);
            };
            if pos + pkt_len as usize > self.data.len() {
                // truncated packet
                return Err(AVERROR_INVALIDDATA);
            }
            let end = pos + pkt_len as usize;
            let mut set_id = 0i32;
            let mut seq_no = 0i32;
            let mut stream_id = 0i32;
            let mut is_keyframe = 0i32;
            let mut timestamp = 0u32;
            if ff_rdt_parse_header(
                &self.data[pos..end],
                pkt_len,
                &mut set_id,
                &mut seq_no,
                &mut stream_id,
                &mut is_keyframe,
                &mut timestamp,
            ) < 0
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if !seen.contains(&(set_id, stream_id)) {
                seen.push((set_id, stream_id));
            }
            pos = end;
        }

        // Group by set_id (first-seen order); streams are contiguous
        // stream_id runs per set.
        let mut set_order: Vec<i32> = Vec::new();
        let mut set_max: Vec<(i32, i32)> = Vec::new(); // (set_id, max stream_id)
        for &(set_id, stream_id) in &seen {
            if let Some(entry) = set_max.iter_mut().find(|e| e.0 == set_id) {
                entry.1 = entry.1.max(stream_id);
            } else {
                set_order.push(set_id);
                set_max.push((set_id, stream_id));
            }
        }

        self.sets.clear();
        for (set_id, max_sid) in set_max {
            let first_stream_idx = ctx.streams.len() as i32;
            let n_streams = max_sid + 1;
            for _sid in 0..n_streams {
                let st = ctx.new_stream();
                // All streams of a set share the same id (the RTSP demuxer
                // sets st->id to the RTSP stream index; add_dstream copies
                // it).  ff_rdt_parse_open identifies the set by scanning
                // consecutive equal ids.
                st.id = set_id;
                st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
                st.codecpar.codec_id = AV_CODEC_ID_NONE;
                st.time_base = AVRational::new(1, 1000);
            }
            let mut payload = PayloadContext::default();
            payload.rdt_init(ctx)?;
            // Allocate the RMStreams (rdt_parse_sdp_line's ASMRuleBook
            // branch does this on the RTSP path).
            payload.rmst.resize(ctx.streams.len(), None);
            payload.nb_rmst = ctx.streams.len();
            for idx in first_stream_idx as usize..ctx.streams.len() {
                payload.rmst[idx] = Some(ff_rm_alloc_rmstream());
            }
            let ctx_demux = RdtDemuxContext::ff_rdt_parse_open(
                ctx,
                first_stream_idx,
                payload,
                Some(&FF_RDT_VIDEO_HANDLER),
            );
            self.sets.push(RdtSet { set_id, ctx: ctx_demux });
        }

        ctx.format_name = "rdt".to_string();
        ctx.format_long_name = "RDT demuxer".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if let Some(set_idx) = self.pending {
            self.pending = None;
            let mut pkt = AVPacket::default();
            let rv = ff_rdt_parse_packet(&mut self.sets[set_idx].ctx, ctx, &mut pkt, None, 0);
            if rv < 0 {
                return Err(rv);
            }
            if rv > 0 {
                self.pending = Some(set_idx);
            }
            return Ok(pkt);
        }
        if self.pos >= self.data.len() {
            return Err(AVERROR_EOF);
        }
        let Some(pkt_len) = Self::packet_len_at(&self.data, self.pos) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let end = (self.pos + pkt_len as usize).min(self.data.len());
        let packet = &self.data[self.pos..end];
        // Parse the header once more to find the set (ff_rdt_parse_packet
        // parses it again; this is the file adapter's dispatch).
        let mut set_id = 0i32;
        let mut seq_no = 0i32;
        let mut stream_id = 0i32;
        let mut is_keyframe = 0i32;
        let mut timestamp = 0u32;
        if ff_rdt_parse_header(
            packet,
            pkt_len,
            &mut set_id,
            &mut seq_no,
            &mut stream_id,
            &mut is_keyframe,
            &mut timestamp,
        ) < 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let Some(set_idx) = self.sets.iter().position(|s| s.set_id == set_id) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut pkt = AVPacket::default();
        let rv = ff_rdt_parse_packet(
            &mut self.sets[set_idx].ctx,
            ctx,
            &mut pkt,
            Some(packet),
            pkt_len,
        );
        self.pos = end;
        if rv < 0 {
            return Err(rv);
        }
        if rv > 0 {
            self.pending = Some(set_idx);
        }
        Ok(pkt)
    }

    fn read_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        for set in &mut self.sets {
            set.ctx.ff_rdt_parse_close();
        }
        self.sets.clear();
        self.data.clear();
        self.pos = 0;
        self.pending = None;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn hdr(pkt: &[u8]) -> (i32, i32, i32, i32, u32, i32) {
        let mut set_id = 0i32;
        let mut seq_no = 0i32;
        let mut stream_id = 0i32;
        let mut is_keyframe = 0i32;
        let mut timestamp = 0u32;
        let consumed = ff_rdt_parse_header(
            pkt,
            pkt.len() as i32,
            &mut set_id,
            &mut seq_no,
            &mut stream_id,
            &mut is_keyframe,
            &mut timestamp,
        );
        (set_id, seq_no, stream_id, is_keyframe, timestamp, consumed)
    }

    /// Build a data packet header (bit packed) + payload, mirroring the
    /// Python reference `make_rdt_packet`.
    fn make_packet(
        set_id: i32,
        seq_no: i32,
        stream_id: i32,
        is_keyframe: bool,
        timestamp: u32,
        payload: &[u8],
        len_included: bool,
        need_reliable: bool,
        ext_set_id: Option<i32>,
        ext_stream_id: Option<i32>,
        reliable_seq: Option<i32>,
    ) -> Vec<u8> {
        let mut bits: Vec<u8> = Vec::new();
        let mut put = |v: u32, n: u32| {
            for i in (0..n).rev() {
                bits.push(((v >> i) & 1) as u8);
            }
        };
        put(len_included as u32, 1);
        put(need_reliable as u32, 1);
        put(set_id as u32 & 0x1F, 5);
        put(0, 1);
        put(seq_no as u32 & 0xFFFF, 16);
        if len_included {
            put(0, 16); // packet_len placeholder
        }
        put(0, 2);
        put(stream_id as u32 & 0x1F, 5);
        put(if is_keyframe { 0 } else { 1 }, 1);
        put(timestamp, 32);
        if set_id == 0x1F {
            put(ext_set_id.unwrap_or(set_id) as u32, 16);
        }
        if need_reliable {
            put(reliable_seq.unwrap_or(seq_no) as u32, 16);
        }
        if stream_id == 0x1F {
            put(ext_stream_id.unwrap_or(stream_id) as u32, 16);
        }
        let hdr_len = (bits.len() + 7) / 8;
        let total = hdr_len + payload.len();
        if len_included {
            // packet_len is the 16-bit field after len_included(1) +
            // need_reliable(1) + set_id(5) + is_reliable(1) + seq_no(16)
            // = 24 bits.
            for i in 0..16 {
                bits[24 + i] = ((total >> (15 - i)) & 1) as u8;
            }
        }
        let mut out = Vec::with_capacity(total);
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for (i, &bit) in chunk.iter().enumerate() {
                b |= bit << (7 - i);
            }
            out.push(b);
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn parse_header_basic() {
        // Vectors generated by the independent Python reference (ref_rdt.py).
        let p = make_packet(0, 1, 0, true, 1000, b"hello", true, true, None, None, None);
        let (s, q, st, k, ts, c) = hdr(&p);
        assert_eq!((s, q, st, k, ts, c), (0, 1, 0, 1, 1000, 12));

        let p = make_packet(5, 2, 3, false, 0xDEAD_BEEF, b"hello", true, true, None, None, None);
        let (s, q, st, k, ts, c) = hdr(&p);
        assert_eq!((s, q, st, k, ts, c), (5, 2, 3, 0, 0xDEAD_BEEF, 12));

        let p = make_packet(30, 0xFEFF, 30, true, 42, b"hello", true, true, None, None, None);
        let (s, q, st, k, ts, c) = hdr(&p);
        assert_eq!((s, q, st, k, ts, c), (30, 0xFEFF, 30, 1, 42, 12));
    }

    #[test]
    fn parse_header_len_not_included() {
        // 10-byte header (no packet_len) + 6 payload bytes = 16 bytes.
        let p = make_packet(0, 1, 0, true, 1000, b"hellow", false, true, None, None, None);
        let (s, q, st, k, ts, c) = hdr(&p);
        assert_eq!((s, q, st, k, ts, c), (0, 1, 0, 1, 1000, 10));
    }

    #[test]
    fn parse_header_extended_ids() {
        let p = make_packet(
            0x1F, 3, 0x1F, true, 9, b"z", true, true, Some(0x1234), Some(0x5678),
            Some(0x9ABC),
        );
        let (s, q, st, k, ts, c) = hdr(&p);
        assert_eq!((s, q, st, k, ts, c), (0x1234, 3, 0x5678, 1, 9, 16));
    }

    #[test]
    fn parse_header_status_prefix() {
        // status packet (8 bytes) followed by a data packet
        let status = [0x80u8, 0xFF, 0x00, 0x00, 0x08, 0xAA, 0xBB, 0xCC];
        let data = make_packet(1, 2, 0, true, 7, b"xyzw", true, true, None, None, None);
        let mut pkt = status.to_vec();
        pkt.extend_from_slice(&data);
        let (s, q, st, k, ts, c) = hdr(&pkt);
        assert_eq!((s, q, st, k, ts, c), (1, 2, 0, 1, 7, 20));
    }

    #[test]
    fn parse_header_status_not_followed() {
        // buf[1] == 0xFF but buf[0] & 0x80 == 0 -> -1
        let pkt = [0x00u8, 0xFF, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut set_id = 0i32;
        let mut seq_no = 0i32;
        let mut stream_id = 0i32;
        let mut is_keyframe = 0i32;
        let mut timestamp = 0u32;
        let r = ff_rdt_parse_header(
            &pkt,
            pkt.len() as i32,
            &mut set_id,
            &mut seq_no,
            &mut stream_id,
            &mut is_keyframe,
            &mut timestamp,
        );
        assert_eq!(r, -1);
    }

    #[test]
    fn parse_header_too_short() {
        let pkt = [0u8; 15];
        let mut set_id = 0i32;
        let mut seq_no = 0i32;
        let mut stream_id = 0i32;
        let mut is_keyframe = 0i32;
        let mut timestamp = 0u32;
        let r = ff_rdt_parse_header(
            &pkt,
            pkt.len() as i32,
            &mut set_id,
            &mut seq_no,
            &mut stream_id,
            &mut is_keyframe,
            &mut timestamp,
        );
        assert_eq!(r, -1);
    }

    #[test]
    fn parse_header_seq_no_ff00_is_status() {
        // A data packet with seq_no >= 0xFF00 is misparsed as a status
        // packet prefix (the RDT spec reserves that range).  Here the
        // garbage pkt_len (17) consumes the whole buffer, leaving len < 16.
        let p = make_packet(0, 0xFF00, 0, true, 1, b"hello", true, true, None, None, None);
        let mut set_id = 0i32;
        let mut seq_no = 0i32;
        let mut stream_id = 0i32;
        let mut is_keyframe = 0i32;
        let mut timestamp = 0u32;
        let r = ff_rdt_parse_header(
            &p,
            p.len() as i32,
            &mut set_id,
            &mut seq_no,
            &mut stream_id,
            &mut is_keyframe,
            &mut timestamp,
        );
        assert_eq!(r, -1);
    }

    #[test]
    fn calc_response_vectors() {
        // Vectors generated by the independent Python reference (hashlib).
        let cases: &[(&str, &str, &str)] = &[
            (
                "12345678901234567890123456789012",
                "18ddcd16b2e7a6085b35520a9360446901d0a8e3",
                "1cba5594",
            ),
            ("abc", "da2ceabb9b867a86a224595dc80399a601d0a8e3", "de97a5c9"),
            (
                "",
                "b3d3bdb047de2d62e097e10d8444ada101d0a8e3",
                "bb42ee8a",
            ),
        ];
        for &(challenge, resp, chk) in cases {
            let mut response = [0u8; 41];
            let mut chksum = [0u8; 9];
            ff_rdt_calc_response_and_checksum(&mut response, &mut chksum, challenge);
            let r = String::from_utf8_lossy(&response[..40]).into_owned();
            let c = String::from_utf8_lossy(&chksum[..8]).into_owned();
            assert_eq!(r, resp, "challenge {challenge:?}");
            assert_eq!(c, chk, "challenge {challenge:?}");
            assert_eq!(response[40], 0);
            assert_eq!(chksum[8], 0);
        }
    }

    #[test]
    fn calc_response_challenge_lengths() {
        // 40-char challenge is truncated to 32; >56 to 56.
        let challenge40 = "0123456789012345678901234567890123456789";
        let mut a = [0u8; 41];
        let mut b = [0u8; 9];
        ff_rdt_calc_response_and_checksum(&mut a, &mut b, challenge40);
        let mut c = [0u8; 41];
        let mut d = [0u8; 9];
        ff_rdt_calc_response_and_checksum(&mut c, &mut d, &challenge40[..32]);
        assert_eq!(a, c);
        assert_eq!(b, d);

        let challenge60 = "012345678901234567890123456789012345678901234567890123456789";
        let mut e = [0u8; 41];
        let mut f = [0u8; 9];
        ff_rdt_calc_response_and_checksum(&mut e, &mut f, challenge60);
        let mut g = [0u8; 41];
        let mut h = [0u8; 9];
        ff_rdt_calc_response_and_checksum(&mut g, &mut h, &challenge60[..56]);
        assert_eq!(e, g);
        assert_eq!(f, h);
    }

    #[test]
    fn subscribe_rule_vectors() {
        let mut s = String::new();
        ff_rdt_subscribe_rule(&mut s, 64, 3, 7);
        assert_eq!(s, "stream=3;rule=14,stream=3;rule=15");
        let mut s = String::new();
        ff_rdt_subscribe_rule(&mut s, 64, 0, 0);
        assert_eq!(s, "stream=0;rule=0,stream=0;rule=1");
        // truncation (av_strlcatf): total length stays below size (10).
        let mut s = String::from("x");
        ff_rdt_subscribe_rule(&mut s, 10, 3, 7);
        assert_eq!(s, "xstream=3");
        assert!(s.len() < 10);
    }

    #[test]
    fn parse_b64buf_vectors() {
        let mut len = 0u32;
        let data = rdt_parse_b64buf(&mut len, "\"aGVsbG8=\"");
        assert_eq!(len, 6);
        assert_eq!(&data[..5], b"hello");
        assert_eq!(data.len(), 6); // zero padded to the estimated size

        let mut len = 0u32;
        let data = rdt_parse_b64buf(&mut len, "aGVsbG8=");
        assert_eq!(len, 6);
        assert_eq!(&data[..5], b"hello");
    }

    #[test]
    fn asm_rulebook_vectors() {
        // Python reference: [1000] for a single rule with two statements.
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        real_parse_asm_rulebook(
            &mut ctx,
            0,
            "\"averagebandwidth=1000,averagebandwidth=2000;\"",
        );
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 1000);

        // Two rules (each duplicated): only the even ones are parsed.
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        real_parse_asm_rulebook(
            &mut ctx,
            0,
            "\"averagebandwidth=1000,averagebandwidth=2000;\
             averagebandwidth=1000,averagebandwidth=2000;\
             averagebandwidth=3000,averagebandwidth=4000;\
             averagebandwidth=3000,averagebandwidth=4000;\"",
        );
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 1000);
        assert_eq!(ctx.streams[1].codecpar.bit_rate, 3000);
        // add_dstream copies id / codec_type / first_dts
        assert_eq!(ctx.streams[1].id, 0);
        assert_eq!(ctx.streams[1].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    }

    #[test]
    fn asm_rule_case_sensitivity() {
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        real_parse_asm_rulebook(
            &mut ctx,
            0,
            "\"AverageBandwidth=42;AverageBandwidth=42;\"",
        );
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 42);
        // Only the first letter of each word is case-insensitive.
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        real_parse_asm_rulebook(
            &mut ctx,
            0,
            "\"AVERAGEBANDWIDTH=42;AVERAGEBANDWIDTH=42;\"",
        );
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 0);
    }

    #[test]
    fn sdp_line_opaque_and_start() {
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        let mut rdt = PayloadContext::default();
        // OpaqueData before any ASMRuleBook: just stores the blob.
        let b64 = "TUxUSQABAAAAAQAAACIAAAAiVklET1JWMjABQADwABkAAAAAABkAAAAAAAggEDAB";
        let line = format!("OpaqueData:buffer;\"{b64}\"");
        assert_eq!(rdt_parse_sdp_line(&mut ctx, 0, &mut rdt, &line), 0);
        assert!(rdt.mlti_data.is_some());
        // 64 base64 chars * 3 / 4 = 48 (the estimated size; the decoded
        // MLTI blob is 48 bytes here).
        assert_eq!(rdt.mlti_data_size, 48);
        // StartTime
        assert_eq!(
            rdt_parse_sdp_line(&mut ctx, 0, &mut rdt, "StartTime:integer;1234"),
            0
        );
        assert_eq!(first_dts_get(&ctx.streams[0]), 1234);
        // Unknown line
        assert_eq!(
            rdt_parse_sdp_line(&mut ctx, 0, &mut rdt, "rtpmap:96 x-pn-realvideo/1000"),
            0
        );
    }

    #[test]
    fn sdp_line_asm_rulebook_duplicate_tags() {
        // The ASMRuleBook branch allocates RMStreams and calls rdt_load_mdpr,
        // which fails the "Duplicate tags" check (codec_type already set) -
        // exactly like FFmpeg 9.1 on the plain SDP path.
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        let mut rdt = PayloadContext::default();
        let b64 = "TUxUSQABAAAAAQAAACIAAAAiVklET1JWMjABQADwABkAAAAAABkAAAAAAAggEDAB";
        let _ = rdt_parse_sdp_line(
            &mut ctx,
            0,
            &mut rdt,
            &format!("OpaqueData:buffer;\"{b64}\""),
        );
        assert_eq!(
            rdt_parse_sdp_line(
                &mut ctx,
                0,
                &mut rdt,
                "ASMRuleBook:string;\"averagebandwidth=1000;\"",
            ),
            0
        );
        // RMStream allocated, codec data NOT applied.
        assert_eq!(rdt.nb_rmst, 1);
        assert!(rdt.rmst[0].is_some());
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
        assert_eq!(ctx.streams[0].codecpar.width, 0);
    }

    #[test]
    fn sdp_line_asm_rulebook_unknown_type() {
        // With codec_type UNKNOWN the MDPR parse succeeds and applies the
        // MLTI codec data (video VIDO branch).
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        let mut rdt = PayloadContext::default();
        let b64 = "TUxUSQABAAAAAQAAACIAAAAiVklET1JWMjABQADwABkAAAAAABkAAAAAAAggEDAB";
        let _ = rdt_parse_sdp_line(
            &mut ctx,
            0,
            &mut rdt,
            &format!("OpaqueData:buffer;\"{b64}\""),
        );
        assert_eq!(
            rdt_parse_sdp_line(
                &mut ctx,
                0,
                &mut rdt,
                "ASMRuleBook:string;\"averagebandwidth=1000;\"",
            ),
            0
        );
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RV20);
        assert_eq!(ctx.streams[0].codecpar.width, 320);
        assert_eq!(ctx.streams[0].codecpar.height, 240);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        // The parser consumes 26 of the 34 MDPR bytes (u32 size, "VIDO",
        // "RV20", w, h, u16, u32, u32 fps); the remaining 8 bytes become
        // extradata.  fps = 0x00190000 -> av_reduce(0x10000, fps) = (1, 25).
        assert_eq!(
            ctx.streams[0].codecpar.extradata,
            [0x00, 0x00, 0x00, 0x08, 0x20, 0x10, 0x30, 0x01]
        );
        assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(25, 1));
        // time_base set to 1/1000 by avpriv_set_pts_info
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 1000));
    }

    #[test]
    fn real_parse_sdp_a_line_dispatch() {
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        ff_real_parse_sdp_a_line(
            &mut ctx,
            0,
            "ASMRuleBook:string;\"averagebandwidth=7;\"",
        );
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 7);
        // non-ASMRuleBook line: no-op
        ff_real_parse_sdp_a_line(&mut ctx, 0, "control:rtsp://x/");
        assert_eq!(ctx.streams.len(), 1);
    }

    #[test]
    fn parse_open_counts_set() {
        let mut ctx = AVFormatContext::new("t");
        for i in 0..4 {
            let st = ctx.new_stream();
            st.id = if i < 2 { 5 } else { 9 };
        }
        let s = RdtDemuxContext::ff_rdt_parse_open(
            &ctx,
            0,
            PayloadContext::default(),
            Some(&FF_RDT_VIDEO_HANDLER),
        );
        assert_eq!(s.n_streams, 2);
        assert_eq!(s.first_stream_idx, 0);
        assert!(s.has_parse_packet);
        assert_eq!(s.prev_set_id, -1);
        assert_eq!(s.prev_stream_id, -1);
        assert_eq!(s.prev_timestamp, u32::MAX);

        let s = RdtDemuxContext::ff_rdt_parse_open(
            &ctx,
            2,
            PayloadContext::default(),
            None,
        );
        assert_eq!(s.n_streams, 2);
        assert!(!s.has_parse_packet);
    }

    #[test]
    fn parse_packet_raw() {
        // A stream set with one UNKNOWN-codec stream: the RM parser takes
        // the raw av_get_packet branch.
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        st.time_base = AVRational::new(1, 1000);
        let mut payload = PayloadContext::default();
        payload.rdt_init(&ctx).unwrap();
        payload.rmst.resize(1, None);
        payload.nb_rmst = 1;
        payload.rmst[0] = Some(ff_rm_alloc_rmstream());
        let mut s = RdtDemuxContext::ff_rdt_parse_open(
            &ctx,
            0,
            payload,
            Some(&FF_RDT_VIDEO_HANDLER),
        );

        let pkt_bytes = make_packet(0, 1, 0, true, 1000, b"hello", true, true, None, None, None);
        let mut pkt = AVPacket::default();
        let rv = ff_rdt_parse_packet(&mut s, &mut ctx, &mut pkt, Some(&pkt_bytes), pkt_bytes.len() as i32);
        assert_eq!(rv, 0);
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.pts, 1000);
        assert_eq!(pkt.data(), b"hello");
        assert!(pkt.is_key());

        // Second packet, non-keyframe: no KEY flag.
        let pkt_bytes = make_packet(0, 2, 0, false, 2000, b"world", true, true, None, None, None);
        let mut pkt = AVPacket::default();
        let rv = ff_rdt_parse_packet(&mut s, &mut ctx, &mut pkt, Some(&pkt_bytes), pkt_bytes.len() as i32);
        assert_eq!(rv, 0);
        assert_eq!(pkt.pts, 2000);
        assert_eq!(pkt.data(), b"world");
        assert!(!pkt.is_key());

        // len < 12 -> -1
        let mut pkt = AVPacket::default();
        let rv = ff_rdt_parse_packet(&mut s, &mut ctx, &mut pkt, Some(&[0u8; 4]), 4);
        assert_eq!(rv, -1);
    }

    #[test]
    fn parse_packet_stream_id_out_of_range() {
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        let mut payload = PayloadContext::default();
        payload.rdt_init(&ctx).unwrap();
        payload.rmst.resize(1, None);
        payload.nb_rmst = 1;
        payload.rmst[0] = Some(ff_rm_alloc_rmstream());
        let mut s = RdtDemuxContext::ff_rdt_parse_open(
            &ctx,
            0,
            payload,
            Some(&FF_RDT_VIDEO_HANDLER),
        );
        // stream_id 1 >= n_streams 1
        let pkt_bytes = make_packet(0, 1, 1, true, 1000, b"x", true, true, None, None, None);
        let mut pkt = AVPacket::default();
        let rv = ff_rdt_parse_packet(&mut s, &mut ctx, &mut pkt, Some(&pkt_bytes), pkt_bytes.len() as i32);
        assert_eq!(rv, -1);
        assert_eq!(s.prev_stream_id, -1);
    }

    #[test]
    fn parse_packet_no_rmstream() {
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.id = 0;
        st.index = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        let payload = PayloadContext::default(); // nb_rmst == 0
        let mut s = RdtDemuxContext::ff_rdt_parse_open(
            &ctx,
            0,
            payload,
            Some(&FF_RDT_VIDEO_HANDLER),
        );
        let pkt_bytes = make_packet(0, 1, 0, true, 1000, b"xxxx", true, true, None, None, None);
        let mut pkt = AVPacket::default();
        let rv = ff_rdt_parse_packet(&mut s, &mut ctx, &mut pkt, Some(&pkt_bytes), pkt_bytes.len() as i32);
        assert_eq!(rv, AVERROR_INVALIDDATA);
    }

    #[test]
    fn demuxer_roundtrip() {
        // Two sets, two streams in set 0, one in set 1.  Payloads are 4
        // bytes so every packet is >= 16 bytes (ff_rdt_parse_header's
        // minimum) and self-delimiting.
        let mut data = Vec::new();
        let p1 = make_packet(0, 1, 0, true, 1000, b"aaaa", true, true, None, None, None);
        let p2 = make_packet(0, 2, 1, true, 1100, b"bbbb", true, true, None, None, None);
        let p3 = make_packet(1, 1, 0, true, 2000, b"cccc", true, true, None, None, None);
        let p4 = make_packet(0, 3, 0, false, 1200, b"dddd", true, true, None, None, None);
        for p in [&p1, &p2, &p3, &p4] {
            data.extend_from_slice(p);
        }

        let mut demux = RdtDemuxer::new();
        assert_eq!(demux.probe(&data), RDT_PROBE_SCORE);
        let mut ctx = AVFormatContext::new("t.rdt");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "rdt");
        assert_eq!(ctx.format_long_name, "RDT demuxer");
        assert_eq!(ctx.streams.len(), 3);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 1000));
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_UNKNOWN);

        let mut got = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => got.push((pkt.stream_index, pkt.pts, pkt.data().to_vec(), pkt.is_key())),
                Err(AVERROR_EOF) => break,
                Err(e) => panic!("read_packet error {e}"),
            }
        }
        assert_eq!(
            got,
            vec![
                (0, 1000, b"aaaa".to_vec(), true),
                (1, 1100, b"bbbb".to_vec(), true),
                (2, 2000, b"cccc".to_vec(), true),
                (0, 1200, b"dddd".to_vec(), false),
            ]
        );
        demux.read_trailer(&mut ctx, &mut io).unwrap();
    }

    #[test]
    fn demuxer_probe_rejects() {
        let demux = RdtDemuxer::new();
        assert_eq!(demux.probe(&[]), 0);
        assert_eq!(demux.probe(&[0u8; 32]), 0);
        // len_included == 0
        let p = make_packet(0, 1, 0, true, 1, b"x", false, true, None, None, None);
        assert_eq!(demux.probe(&p), 0);
    }

    #[test]
    fn demuxer_status_packet_skipped() {
        let status = [0x80u8, 0xFF, 0x00, 0x00, 0x08, 0xAA, 0xBB, 0xCC];
        let data = make_packet(0, 1, 0, true, 5, b"hi", true, true, None, None, None);
        let mut buf = status.to_vec();
        buf.extend_from_slice(&data);
        // The status packet is not self-delimiting at bit 0 (0x80 & 1 == 0),
        // so the file adapter rejects the dump at the first packet.
        let demux = RdtDemuxer::new();
        assert_eq!(demux.probe(&buf), 0);
    }

    #[test]
    fn demuxer_short_header_rejects() {
        let mut demux = RdtDemuxer::new();
        let mut ctx = AVFormatContext::new("t");
        let mut io = MemoryIo::from_slice(&[0x80u8, 0, 0, 0, 20]);
        assert!(demux.read_header(&mut ctx, &mut io).is_err());
    }

    #[test]
    fn handlers_registered() {
        assert_eq!(FF_RDT_HANDLERS.len(), 4);
        assert_eq!(FF_RDT_VIDEO_HANDLER.enc_name, "x-pn-realvideo");
        assert_eq!(FF_RDT_AUDIO_HANDLER.enc_name, "x-pn-realaudio");
        assert_eq!(
            FF_RDT_LIVE_VIDEO_HANDLER.enc_name,
            "x-pn-multirate-realvideo-live"
        );
        assert_eq!(
            FF_RDT_LIVE_AUDIO_HANDLER.enc_name,
            "x-pn-multirate-realaudio-live"
        );
        assert_eq!(rdt_handler_find_by_name("x-pn-realvideo", AVMEDIA_TYPE_VIDEO), Some(&FF_RDT_VIDEO_HANDLER));
        assert_eq!(rdt_handler_find_by_name("x-pn-realvideo", AVMEDIA_TYPE_AUDIO), None);
        assert_eq!(rdt_handler_find_by_name("nope", AVMEDIA_TYPE_VIDEO), None);
    }

    #[test]
    fn first_dts_storage() {
        let mut st = AVStream::new(0);
        assert_eq!(first_dts_get(&st), AV_NOPTS_VALUE);
        first_dts_set(&mut st, 42);
        assert_eq!(first_dts_get(&st), 42);
        first_dts_set(&mut st, AV_NOPTS_VALUE);
        assert_eq!(first_dts_get(&st), AV_NOPTS_VALUE);
    }
}
