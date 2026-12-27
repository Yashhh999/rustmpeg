//! `libavformat/demux_utils.c` -- various utility demuxing functions
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`avpriv_new_chapter`]
//! - [`avformat_queue_attached_pictures`]
//! - [`ff_add_attached_pic`]
//! - [`ff_add_param_change`]
//! - [`ff_generate_avci_extradata`]
//! - [`ff_get_extradata`]
//! - [`ff_find_stream_index`]
//! - [`ff_itunes_parse_smpb`]
//!
//! # Documented skips
//!
//! The following upstream functions depend on state the local `AVStream` /
//! `AVFormatContext` do not model and are intentionally not ported:
//!
//! * `av_stream_get_parser` (`FFStream.parser` is not a field of the local
//!   `AVStream`).
//! * `avpriv_stream_set_need_parsing` (`FFStream.need_parsing` is not a
//!   field of the local `AVStream`).
//! * `av_read_play` / `av_read_pause` (the local `AVFormatContext` has
//!   neither the demuxer vtable `iformat->read_set_state` nor `s->pb`).
//! * `avformat_send_command` / `avformat_receive_command_reply`
//!   (`iformat->handle_command` is not modelled).
//!
//! # Rust model
//!
//! * `avpriv_new_chapter` takes the `FormatContextInternal`
//!   `chapter_ids_monotonic` flag as an explicit `&mut bool` (the local
//!   `AVFormatContext` has no internal struct) and returns the chapter index
//!   instead of the `AVChapter *`. The C `av_mallocz` /
//!   `av_dynarray_add_nofree` allocation-failure branches cannot occur with
//!   Rust `Vec`s.
//! * `ff_add_attached_pic` models the C `AVStream *st0` by index into
//!   `s.streams` (`None` = `avformat_new_stream`) and takes the
//!   `AVBufferRef **buf` ownership by value (`Option<AVBufferRef>`, the C
//!   `*buf = NULL` is the move). The local `AVPacket.buf` is an
//!   `Arc<Vec<u8>>` pool rather than a view, so the payload is copied out of
//!   the `AVBufferRef` view (first `size - AV_INPUT_BUFFER_PADDING_SIZE`
//!   bytes); C's unsigned underflow for `size < PADDING` is replaced by
//!   saturation (upstream is UB there). `av_assert1(*buf)` is a
//!   `debug_assert!`. The C NULL `pb` (only valid when `buf` is non-NULL) is
//!   `None`; the `av_get_packet` path requires `Some`.
//! * `ff_add_param_change`'s `AVPacket *pkt` null check is not representable
//!   (Rust references are never null). In 9.1 the `channels` and
//!   `channel_layout` arguments are *unused* by the C body; they are kept as
//!   parameters for signature fidelity. The local `av_packet_new_side_data`
//!   replaces an existing entry of the same type (the C array model is not
//!   reproduced).
//! * `ff_get_extradata`'s `void *logctx` is modelled as
//!   `Option<&OptObject>` (the local `av_log` signature); the C
//!   `AVIOContext *pb` is the `AvioRead` trait. The local `extradata` keeps
//!   only the logical `size` bytes (the C `AV_INPUT_BUFFER_PADDING_SIZE`
//!   zero tail is not represented).
//! * `av_log()` output is not modelled beyond the message formatting; the
//!   context argument is `None` where C passes `s`.
//!
//! # Traps kept from C
//!
//! * `ff_itunes_parse_smpb` is a literal `sscanf("%16"SCNx64"%n ...")`
//!   port: leading whitespace is skipped, the 16-character field width
//!   includes an optional sign and `0x` prefix, a prefix without a following
//!   hex digit is a matching failure, negative values wrap to `u64`, and a
//!   field cut short at 16 digits is rejected by the trailing `av_isxdigit`
//!   check.
//! * `ff_add_param_change` emits a bare 4-byte zero flags word when only
//!   `sample_rate == 0` and `width == height == 0`.
//! * `avpriv_new_chapter` reuses an existing chapter with the same id (the
//!   replacement keeps its slot in the array) and only overwrites the
//!   `title` metadata entry; other metadata is left untouched.
//! * `avformat_queue_attached_pictures` treats a missing (`None`) attached
//!   picture like C's zeroed embedded `AVPacket` (size 0): it logs the
//!   warning and skips the stream.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::module_name_repetitions
)]

use rustmpeg_codec_core::codec_par::field_order;
use rustmpeg_codec_core::packet::{
    av_packet_alloc, av_packet_new_side_data, av_packet_ref, av_packet_unref,
};
use rustmpeg_codec_core::AVCodecParameters;
use rustmpeg_format_core::avformat::{ff_remove_stream, AVChapter};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{discard, disposition, AVFormatContext, AVStream};
use rustmpeg_format_core::format::media_type;
use rustmpeg_format_core::packet_list::ff_packet_list_put;
use rustmpeg_util::buffer::AVBufferRef;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, averror};
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational, pkt_flag, AVPacket};

use crate::pcm::av_get_packet;

/// `AV_SIDE_DATA_PARAM_CHANGE_CHANNEL_COUNT` (avpacket.h).
pub const AV_SIDE_DATA_PARAM_CHANGE_CHANNEL_COUNT: u32 = 0x0001;
/// `AV_SIDE_DATA_PARAM_CHANGE_CHANNEL_LAYOUT` (avpacket.h).
pub const AV_SIDE_DATA_PARAM_CHANGE_CHANNEL_LAYOUT: u32 = 0x0002;
/// `AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE` (avpacket.h).
pub const AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE: u32 = 0x0004;
/// `AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS` (avpacket.h).
pub const AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS: u32 = 0x0008;

/// Over nine months at 44.1 kHz; keeps sums and rescalings in range.
/// `SMPB_MAX_SAMPLES` in C.
pub const SMPB_MAX_SAMPLES: i64 = 1i64 << 40;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);

/// `av_isxdigit()` in the C locale.
fn av_isxdigit(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

/// One `%16"SCNx64` conversion of C `sscanf` (`ff_itunes_parse_smpb` in
/// `libavformat/demux_utils.c` calls libc `sscanf`):
///
/// * leading whitespace is skipped and does not count towards the width;
/// * the 16-character field width includes the optional sign and the
///   optional `0x`/`0X` prefix, exactly like C;
/// * an optional `+`/`-` sign is accepted; negative values wrap to `u64`
///   (two's complement), matching `strtoul`/`scanf` of `%llx`;
/// * `0x`/`0X` is only accepted as a prefix at the start of the field and
///   only when a hexadecimal digit follows it (`sscanf("0x", "%llx", ...)`
///   fails to match).
///
/// Returns `(value, position after the field)`.
fn scan_hex16(b: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut i = start;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let field_start = i;
    // Width 16 counts every character of the conversion's input field after
    // the skipped whitespace: sign, 0x prefix and digits.
    let limit = field_start.saturating_add(16).min(b.len());
    let mut neg = false;
    if i < limit && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    if i + 1 < limit && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
        // A prefix without a following hexadecimal digit is a matching failure.
        if i + 2 >= limit || !b[i + 2].is_ascii_hexdigit() {
            return None;
        }
        i += 2;
    }
    let mut v: u64 = 0;
    let mut n = 0usize;
    while i < limit && b[i].is_ascii_hexdigit() {
        v = v
            .wrapping_mul(16)
            .wrapping_add(u64::from((b[i] as char).to_digit(16).unwrap()));
        i += 1;
        n += 1;
    }
    if n == 0 {
        return None;
    }
    if neg {
        v = v.wrapping_neg();
    }
    Some((v, i))
}

/// `ff_itunes_parse_smpb()`: parse an iTunes SMPB metadata value of the form
/// `"00000000 00000840 000001E4 000000000028B400"` (four hex fields).
///
/// Returns 0 and fills `priming` / `remainder` / `samples`, or
/// `AVERROR_INVALIDDATA`.
pub fn ff_itunes_parse_smpb(
    value: &str,
    priming: &mut i64,
    remainder: &mut i64,
    samples: &mut i64,
) -> i32 {
    let bytes = value.as_bytes();
    let mut vals = [0u64; 4];
    let mut ends = [0usize; 4];
    let mut pos = 0usize;

    // 16 digits is the widest an uint64_t can take, and what the tag writes.
    for (idx, val) in vals.iter_mut().enumerate() {
        let Some((v, end)) = scan_hex16(bytes, pos) else {
            return AVERROR_INVALIDDATA;
        };
        *val = v;
        ends[idx] = end;
        pos = end;
    }

    // A field cut short at 16 digits would shift every field after it.
    for &e in &ends {
        if e < bytes.len() && av_isxdigit(bytes[e]) {
            return AVERROR_INVALIDDATA;
        }
    }

    let p = vals[1];
    let r = vals[2];
    let s = vals[3];
    if p > SMPB_MAX_SAMPLES as u64 || r > SMPB_MAX_SAMPLES as u64 || s > SMPB_MAX_SAMPLES as u64 {
        return AVERROR_INVALIDDATA;
    }

    *priming = p as i64;
    *remainder = r as i64;
    *samples = s as i64;
    0
}

/// `av_dict_set(&chapter->metadata, "title", title, 0)` over the crate's
/// `Vec<(String, String)>` metadata representation: an existing key is
/// swap-removed and the new entry appended (C `*tag = m->elems[--m->count]`
/// then push); a `None` value deletes.
fn dict_set(m: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    if let Some(i) = m
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        m.swap_remove(i);
    }
    if let Some(v) = value {
        m.push((key.to_string(), v.to_string()));
    }
}

/// `avpriv_new_chapter()`: create (or, for a repeated id, reuse and
/// overwrite) a chapter, storing `title` in its metadata.
///
/// Returns the chapter index, or `None` for the C `NULL` returns (`start >
/// end`; the allocation failure cannot happen in Rust).
///
/// The C `FormatContextInternal.chapter_ids_monotonic` is the explicit
/// `chapter_ids_monotonic` argument (see the module docs).
pub fn avpriv_new_chapter(
    s: &mut AVFormatContext,
    chapter_ids_monotonic: &mut bool,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) -> Option<usize> {
    if end != AV_NOPTS_VALUE && start > end {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Chapter end time {end} before start {start}\n"),
        );
        return None;
    }

    let mut chapter: Option<usize> = None;
    if s.chapters.is_empty() {
        *chapter_ids_monotonic = true;
    } else if !*chapter_ids_monotonic || s.chapters[s.chapters.len() - 1].id >= id {
        for (i, ch) in s.chapters.iter().enumerate() {
            if ch.id == id {
                chapter = Some(i);
            }
        }
        if chapter.is_none() {
            *chapter_ids_monotonic = false;
        }
    }

    let idx = match chapter {
        Some(i) => i,
        None => {
            // av_mallocz(sizeof(*chapter)) + av_dynarray_add_nofree(): the
            // zeroed AVChapter is appended (allocation failure is not
            // representable with Rust Vecs).
            s.chapters.push(AVChapter::default());
            s.chapters.len() - 1
        }
    };
    // av_dict_set(&chapter->metadata, "title", title, 0)
    dict_set(&mut s.chapters[idx].metadata, "title", title);
    let ch = &mut s.chapters[idx];
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
    Some(idx)
}

/// `avformat_queue_attached_pictures()`: reference every attached picture
/// into the raw packet buffer.
pub fn avformat_queue_attached_pictures(s: &mut AVFormatContext) -> i32 {
    for i in 0..s.streams.len() {
        let is_pic = s.streams[i].disposition & disposition::ATTACHED_PIC != 0;
        let not_discarded = s.streams[i].discard < discard::ALL;
        if is_pic && not_discarded {
            // C: s->streams[i]->attached_pic.size <= 0 (a missing picture is
            // the zeroed embedded AVPacket, i.e. size 0).
            if s.streams[i]
                .attached_pic
                .as_ref()
                .map_or(true, |p| p.size() == 0)
            {
                av_log(
                    None,
                    AV_LOG_WARNING,
                    &format!("Attached picture on stream {i} has invalid size, ignoring\n"),
                );
                continue;
            }

            // ff_packet_list_put(..., av_packet_ref, 0): the copy callback
            // shares the Arc-backed payload (refcount bump).
            let ret = ff_packet_list_put(
                &mut s.raw_packet_buffer,
                s.streams[i]
                    .attached_pic
                    .as_mut()
                    .expect("attached picture checked above"),
                Some(av_packet_ref),
                0,
            );
            if ret < 0 {
                return ret;
            }
        }
    }
    0
}

/// `ff_add_attached_pic()`: store an attached picture on a stream.
///
/// `st0` is the C `AVStream *st0` modelled as an index into `s.streams`
/// (`None` allocates a new stream). `buf` is the C `AVBufferRef **buf`
/// ownership taken by value; when `None`, `size` bytes are read from `pb`.
///
/// Returns 0, or the `av_get_packet` error (the C `fail:` label removes the
/// stream again when it was allocated here).
pub fn ff_add_attached_pic(
    s: &mut AVFormatContext,
    st0: Option<usize>,
    pb: Option<&mut dyn AvioRead>,
    buf: Option<AVBufferRef>,
    size: i32,
) -> i32 {
    // if (!st && !(st = avformat_new_stream(s, NULL)))
    //     return AVERROR(ENOMEM);
    let st_index = match st0 {
        Some(i) => i,
        None => {
            s.new_stream();
            s.streams.len() - 1
        }
    };

    if let Some(b) = buf {
        // av_assert1(*buf);
        debug_assert!(
            b.size() >= AV_INPUT_BUFFER_PADDING_SIZE,
            "AVBufferRef must carry the AV_INPUT_BUFFER_PADDING_SIZE tail"
        );
        // av_packet_unref(pkt);
        // pkt->buf  = *buf;
        // pkt->data = (*buf)->data;
        // pkt->size = (*buf)->size - AV_INPUT_BUFFER_PADDING_SIZE;
        // *buf = NULL;
        let payload_len = b.size().saturating_sub(AV_INPUT_BUFFER_PADDING_SIZE);
        let mut pkt = av_packet_alloc();
        av_packet_unref(&mut pkt);
        pkt.buf = Some(AVBuffer::from_bytes(&b.data()[..payload_len]));
        pkt.offset = 0;
        s.streams[st_index].attached_pic = Some(pkt);
    } else {
        // ret = av_get_packet(pb, pkt, size);
        let pb = pb.expect("pb is required when buf is NULL");
        let pkt = match av_get_packet(pb, size) {
            Ok(pkt) => pkt,
            Err(e) => {
                // goto fail
                if st0.is_none() {
                    ff_remove_stream(s, st_index);
                }
                return e;
            }
        };
        s.streams[st_index].attached_pic = Some(pkt);
    }

    // st->disposition         |= AV_DISPOSITION_ATTACHED_PIC;
    // st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    s.streams[st_index].disposition |= disposition::ATTACHED_PIC;
    s.streams[st_index].codecpar.codec_type = media_type::VIDEO;

    // pkt->stream_index = st->index;
    // pkt->flags       |= AV_PKT_FLAG_KEY;
    let st_index_val = s.streams[st_index].index;
    let pkt = s.streams[st_index]
        .attached_pic
        .as_mut()
        .expect("attached picture set above");
    pkt.stream_index = st_index_val;
    pkt.flags |= pkt_flag::KEY;

    0
}

/// `ff_add_param_change()`: append an `AV_PKT_DATA_PARAM_CHANGE` side data
/// payload to `pkt`.
///
/// In 9.1 the `channels` and `channel_layout` arguments are unused by the C
/// body (only `sample_rate`, `width` and `height` contribute); they are kept
/// for signature fidelity.
///
/// Returns 0, `AVERROR(ENOMEM)` (the local side-data allocation is infallible
/// except for the 45-entry limit) or `AVERROR(EINVAL)` (not reachable: the C
/// `!pkt` check has no Rust counterpart).
pub fn ff_add_param_change(
    pkt: &mut AVPacket,
    channels: i32,
    channel_layout: u64,
    sample_rate: i32,
    width: i32,
    height: i32,
) -> i32 {
    let _ = (channels, channel_layout);
    let mut flags: u32 = 0;
    let mut size: usize = 4;
    if sample_rate != 0 {
        size += 4;
        flags |= AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE;
    }
    if width != 0 || height != 0 {
        size += 8;
        flags |= AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS;
    }
    let Some(data) = av_packet_new_side_data(pkt, rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE, size)
    else {
        return AVERROR_ENOMEM;
    };
    // bytestream_put_le32(&data, flags);
    data[..4].copy_from_slice(&flags.to_le_bytes());
    let mut off = 4;
    if sample_rate != 0 {
        // bytestream_put_le32(&data, sample_rate);
        data[off..off + 4].copy_from_slice(&sample_rate.to_le_bytes());
        off += 4;
    }
    if width != 0 || height != 0 {
        // bytestream_put_le32(&data, width);
        // bytestream_put_le32(&data, height);
        data[off..off + 4].copy_from_slice(&width.to_le_bytes());
        data[off + 4..off + 8].copy_from_slice(&height.to_le_bytes());
    }
    0
}

/// `ff_alloc_extradata()` (libavformat/utils.c): reset and size extradata.
///
/// The local `extradata` keeps only the logical `size` bytes (the C
/// `AV_INPUT_BUFFER_PADDING_SIZE` zero tail is not represented).
fn ff_alloc_extradata(par: &mut AVCodecParameters, size: i32) -> i32 {
    if size < 0 || size >= i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32 {
        return AVERROR_EINVAL;
    }
    par.extradata = vec![0u8; size as usize];
    0
}

/// `ffio_read_size()` (aviobuf.c): read exactly `buf.len()` bytes.
///
/// Returns the byte count on success, `AVERROR_INVALIDDATA` on EOF/short read
/// and the hard error otherwise.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let size = buf.len() as i32;
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return e,
        }
    }
    if filled == buf.len() {
        size
    } else {
        AVERROR_INVALIDDATA
    }
}

/// `ff_generate_avci_extradata()`: install the AVC-Intra SPS/PPS extradata
/// selected by the stream width and field order.
///
/// Returns 0 when no table matches (C `!size`), the `ff_alloc_extradata`
/// error, or 0 on success.
pub fn ff_generate_avci_extradata(st: &mut AVStream) -> i32 {
    static AVCI100_1080P: &[u8] = &[
        // SPS
        0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29, 0xb6, 0xd4, 0x20, 0x22, 0x33, 0x19, 0xc6,
        0x63, 0x23, 0x21, 0x01, 0x11, 0x98, 0xce, 0x33, 0x19, 0x18, 0x21, 0x02, 0x56, 0xb9, 0x3d,
        0x7d, 0x7e, 0x4f, 0xe3, 0x3f, 0x11, 0xf1, 0x9e, 0x08, 0xb8, 0x8c, 0x54, 0x43, 0xc0, 0x78,
        0x02, 0x27, 0xe2, 0x70, 0x1e, 0x30, 0x10, 0x10, 0x14, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00,
        0x00, 0x03, 0x00, 0xca, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // PPS
        0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x33, 0x48, 0xd0,
    ];
    static AVCI100_1080I: &[u8] = &[
        // SPS
        0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29, 0xb6, 0xd4, 0x20, 0x22, 0x33, 0x19, 0xc6,
        0x63, 0x23, 0x21, 0x01, 0x11, 0x98, 0xce, 0x33, 0x19, 0x18, 0x21, 0x03, 0x3a, 0x46, 0x65,
        0x6a, 0x65, 0x24, 0xad, 0xe9, 0x12, 0x32, 0x14, 0x1a, 0x26, 0x34, 0xad, 0xa4, 0x41, 0x82,
        0x23, 0x01, 0x50, 0x2b, 0x1a, 0x24, 0x69, 0x48, 0x30, 0x40, 0x2e, 0x11, 0x12, 0x08, 0xc6,
        0x8c, 0x04, 0x41, 0x28, 0x4c, 0x34, 0xf0, 0x1e, 0x01, 0x13, 0xf2, 0xe0, 0x3c, 0x60, 0x20,
        0x20, 0x28, 0x00, 0x00, 0x03, 0x00, 0x08, 0x00, 0x00, 0x03, 0x01, 0x94, 0x20,
        // PPS
        0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x33, 0x48, 0xd0,
    ];
    static AVCI50_1080P: &[u8] = &[
        // SPS
        0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x28, 0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71,
        0x18, 0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c, 0x44, 0x30, 0x21, 0x02, 0x56, 0x4e,
        0x6f, 0x37, 0xcd, 0xf9, 0xbf, 0x81, 0x6b, 0xf3, 0x7c, 0xde, 0x6e, 0x6c, 0xd3, 0x3c, 0x05,
        0xa0, 0x22, 0x7e, 0x5f, 0xfc, 0x00, 0x0c, 0x00, 0x13, 0x8c, 0x04, 0x04, 0x05, 0x00, 0x00,
        0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x84, 0x00, 0x00, 0x00,
        // PPS
        0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x31, 0x12, 0x11,
    ];
    static AVCI50_1080I: &[u8] = &[
        // SPS
        0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x28, 0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71,
        0x18, 0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c, 0x44, 0x30, 0x21, 0x02, 0x56, 0x4e,
        0x6e, 0x61, 0x87, 0x3e, 0x73, 0x4d, 0x98, 0x0c, 0x03, 0x06, 0x9c, 0x0b, 0x73, 0xe6, 0xc0,
        0xb5, 0x18, 0x63, 0x0d, 0x39, 0xe0, 0x5b, 0x02, 0xd4, 0xc6, 0x19, 0x1a, 0x79, 0x8c, 0x32,
        0x34, 0x24, 0xf0, 0x16, 0x81, 0x13, 0xf7, 0xff, 0x80, 0x02, 0x00, 0x01, 0xf1, 0x80, 0x80,
        0x80, 0xa0, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x06, 0x50, 0x80, 0x00,
        // PPS
        0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x31, 0x12, 0x11,
    ];
    static AVCI100_720P: &[u8] = &[
        // SPS
        0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29, 0xb6, 0xd4, 0x20, 0x2a, 0x33, 0x1d, 0xc7,
        0x62, 0xa1, 0x08, 0x40, 0x54, 0x66, 0x3b, 0x8e, 0xc5, 0x42, 0x02, 0x10, 0x25, 0x64, 0x2c,
        0x89, 0xe8, 0x85, 0xe4, 0x21, 0x4b, 0x90, 0x83, 0x06, 0x95, 0xd1, 0x06, 0x46, 0x97, 0x20,
        0xc8, 0xd7, 0x43, 0x08, 0x11, 0xc2, 0x1e, 0x4c, 0x91, 0x0f, 0x01, 0x40, 0x16, 0xec, 0x07,
        0x8c, 0x04, 0x04, 0x05, 0x00, 0x00, 0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x64, 0x84,
        0x00, 0x00, 0x00, 0x00, 0x00,
        // PPS
        0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x31, 0x12, 0x11,
    ];
    static AVCI50_720P: &[u8] = &[
        // SPS
        0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x20, 0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71,
        0x18, 0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c, 0x44, 0x30, 0x21, 0x02, 0x56, 0x4e,
        0x6f, 0x37, 0xcd, 0xf9, 0xbf, 0x81, 0x6b, 0xf3, 0x7c, 0xde, 0x6e, 0x6c, 0xd3, 0x3c, 0x0f,
        0x01, 0x6e, 0xff, 0xc0, 0x00, 0xc0, 0x01, 0x38, 0xc0, 0x40, 0x40, 0x50, 0x00, 0x00, 0x03,
        0x00, 0x10, 0x00, 0x00, 0x06, 0x48, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00,
        // PPS
        0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x31, 0x12, 0x11,
    ];

    let mut data: &[u8] = &[];
    let mut size: i32 = 0;

    if st.codecpar.width == 1920 {
        if st.codecpar.field_order == field_order::PROGRESSIVE {
            data = AVCI100_1080P;
            size = AVCI100_1080P.len() as i32;
        } else {
            data = AVCI100_1080I;
            size = AVCI100_1080I.len() as i32;
        }
    } else if st.codecpar.width == 1440 {
        if st.codecpar.field_order == field_order::PROGRESSIVE {
            data = AVCI50_1080P;
            size = AVCI50_1080P.len() as i32;
        } else {
            data = AVCI50_1080I;
            size = AVCI50_1080I.len() as i32;
        }
    } else if st.codecpar.width == 1280 {
        data = AVCI100_720P;
        size = AVCI100_720P.len() as i32;
    } else if st.codecpar.width == 960 {
        data = AVCI50_720P;
        size = AVCI50_720P.len() as i32;
    }

    if size == 0 {
        return 0;
    }

    let ret = ff_alloc_extradata(&mut st.codecpar, size);
    if ret < 0 {
        return ret;
    }
    st.codecpar.extradata.copy_from_slice(data);

    0
}

/// `ff_get_extradata()`: read exactly `size` bytes into `par.extradata`.
///
/// Returns `size` on success (the C `ret` from `ffio_read_size`), or the
/// error. On failure the extradata is freed (emptied) exactly like C.
pub fn ff_get_extradata(
    logctx: Option<&OptObject>,
    par: &mut AVCodecParameters,
    pb: &mut dyn AvioRead,
    size: i32,
) -> i32 {
    let ret = ff_alloc_extradata(par, size);
    if ret < 0 {
        return ret;
    }
    let ret = ffio_read_size(pb, &mut par.extradata);
    if ret < 0 {
        // av_freep(&par->extradata);
        // par->extradata_size = 0;
        par.extradata.clear();
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("Failed to read extradata of size {size}\n"),
        );
        return ret;
    }

    ret
}

/// `ff_find_stream_index()`: first stream index whose `id` matches, or -1.
pub fn ff_find_stream_index(s: &AVFormatContext, id: i32) -> i32 {
    for (i, st) in s.streams.iter().enumerate() {
        if st.id == id {
            return i as i32;
        }
    }
    -1
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::{AvioRead, MemoryIo};

    fn parse(value: &str) -> Result<(i64, i64, i64), i32> {
        let mut p = 0;
        let mut r = 0;
        let mut s = 0;
        let ret = ff_itunes_parse_smpb(value, &mut p, &mut r, &mut s);
        if ret < 0 {
            Err(ret)
        } else {
            Ok((p, r, s))
        }
    }

    #[test]
    fn itunes_smpb_valid() {
        assert_eq!(
            parse("00000000 00000840 000001E4 000000000028B400"),
            Ok((0x840, 0x1E4, 0x28B400))
        );
        assert_eq!(
            parse("0000000000000001 0000000000000002 0000000000000003 0000000000000004"),
            Ok((2, 3, 4))
        );
        // Leading whitespace, signs, 0x prefixes and mixed case.
        assert_eq!(
            parse("  0x0  +0x0  -0x0  0X10"),
            Ok((0, 0, 0x10))
        );
        // sscanf does not require consuming the whole string.
        assert_eq!(
            parse("00000000 00000000 00000000 0000000000000001 trailing"),
            Ok((0, 0, 1))
        );
        // Negative fields wrap to u64 and are rejected by the range check.
        assert_eq!(
            parse("0 0 0 -1"),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn itunes_smpb_invalid() {
        for bad in [
            "",
            "bad",
            "00000000 00000000 00000000",
            "ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff",
            "00000000000000001 0 0 0",
            "0x 0 0 0",
            "0 0 0 0x",
            "0 0 0 1000000000001",
        ] {
            assert_eq!(parse(bad), Err(AVERROR_INVALIDDATA), "{bad:?}");
        }
    }

    #[test]
    fn param_change_payload() {
        let mut pkt = AVPacket::new(&[]);
        assert_eq!(ff_add_param_change(&mut pkt, 2, 3, 48000, 0, 0), 0);
        let sd = rustmpeg_codec_core::packet::av_packet_get_side_data(
            &pkt,
            rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE,
        )
        .unwrap();
        assert_eq!(sd, [0x04, 0x00, 0x00, 0x00, 0x80, 0xbb, 0x00, 0x00]);

        let mut pkt = AVPacket::new(&[]);
        assert_eq!(ff_add_param_change(&mut pkt, 0, 0, 0, 1920, 1080), 0);
        let sd = rustmpeg_codec_core::packet::av_packet_get_side_data(
            &pkt,
            rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE,
        )
        .unwrap();
        assert_eq!(
            sd,
            [0x08, 0x00, 0x00, 0x00, 0x80, 0x07, 0x00, 0x00, 0x38, 0x04, 0x00, 0x00]
        );

        // 9.1 ignores channels/channel_layout: a bare zero flags word.
        let mut pkt = AVPacket::new(&[]);
        assert_eq!(ff_add_param_change(&mut pkt, 2, 3, 0, 0, 0), 0);
        let sd = rustmpeg_codec_core::packet::av_packet_get_side_data(
            &pkt,
            rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE,
        )
        .unwrap();
        assert_eq!(sd, [0x00, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn avci_tables() {
        let mut st = AVStream::new(0);
        st.codecpar.width = 640;
        assert_eq!(ff_generate_avci_extradata(&mut st), 0);
        assert!(st.codecpar.extradata.is_empty());

        st.codecpar.width = 1920;
        st.codecpar.field_order = field_order::PROGRESSIVE;
        assert_eq!(ff_generate_avci_extradata(&mut st), 0);
        assert_eq!(st.codecpar.extradata.len(), 81);
        assert_eq!(&st.codecpar.extradata[..4], &[0, 0, 0, 1]);
        assert_eq!(st.codecpar.extradata[4], 0x67);

        st.codecpar.field_order = field_order::TT;
        assert_eq!(ff_generate_avci_extradata(&mut st), 0);
        assert_eq!(st.codecpar.extradata.len(), 97);

        st.codecpar.width = 1280;
        assert_eq!(ff_generate_avci_extradata(&mut st), 0);
        assert_eq!(st.codecpar.extradata.len(), 89);
    }

    #[test]
    fn find_stream_index_works() {
        let mut s = AVFormatContext::new("x");
        s.new_stream().id = 10;
        s.new_stream().id = 20;
        s.new_stream().id = 30;
        assert_eq!(ff_find_stream_index(&s, 20), 1);
        assert_eq!(ff_find_stream_index(&s, 99), -1);
    }

    #[test]
    fn get_extradata_roundtrip() {
        let mut par = AVCodecParameters::default();
        let data = [1u8, 2, 3, 4];
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(ff_get_extradata(None, &mut par, &mut io, 4), 4);
        assert_eq!(par.extradata, data);

        // Short read: extradata freed, AVERROR_INVALIDDATA.
        let mut par = AVCodecParameters::default();
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(ff_get_extradata(None, &mut par, &mut io, 8), AVERROR_INVALIDDATA);
        assert!(par.extradata.is_empty());

        // Negative size: AVERROR(EINVAL).
        let mut par = AVCodecParameters::default();
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(ff_get_extradata(None, &mut par, &mut io, -1), AVERROR_EINVAL);
    }

    #[test]
    fn new_chapter_reuses_and_monotonic() {
        let mut s = AVFormatContext::new("x");
        let mut monotonic = false;
        let tb = AVRational::new(1, 1000);
        assert_eq!(
            avpriv_new_chapter(&mut s, &mut monotonic, 1, tb, 0, 10, Some("a")),
            Some(0)
        );
        assert!(monotonic);
        // Out of order id (0 < last id 1): monotonic flag clears, appended.
        assert_eq!(
            avpriv_new_chapter(&mut s, &mut monotonic, 0, tb, 10, 20, Some("b")),
            Some(1)
        );
        assert!(!monotonic);
        // Repeated id reuses the slot (and keeps other metadata).
        s.chapters[1].metadata.push(("keep".into(), "me".into()));
        assert_eq!(
            avpriv_new_chapter(&mut s, &mut monotonic, 0, tb, 10, 20, Some("c")),
            Some(1)
        );
        assert_eq!(s.chapters.len(), 2);
        assert_eq!(s.chapters[1].id, 0);
        assert!(s.chapters[1]
            .metadata
            .iter()
            .any(|(k, v)| k == "title" && v == "c"));
        assert!(s.chapters[1]
            .metadata
            .iter()
            .any(|(k, v)| k == "keep" && v == "me"));
        // start > end is rejected.
        assert_eq!(
            avpriv_new_chapter(&mut s, &mut monotonic, 9, tb, 20, 10, None),
            None
        );
        // AV_NOPTS_VALUE end is allowed.
        assert_eq!(
            avpriv_new_chapter(&mut s, &mut monotonic, 9, tb, 20, AV_NOPTS_VALUE, None),
            Some(2)
        );
        assert_eq!(s.chapters[2].id, 9);
    }

    #[test]
    fn queue_attached_pictures_works() {
        let mut s = AVFormatContext::new("x");
        let st = s.new_stream();
        st.disposition = disposition::ATTACHED_PIC;
        st.attached_pic = Some(AVPacket::new(&[1, 2, 3]));
        let st = s.new_stream();
        st.disposition = disposition::ATTACHED_PIC;
        // size 0 -> warning + skip
        st.attached_pic = Some(AVPacket::new(&[]));
        let st = s.new_stream();
        st.disposition = disposition::ATTACHED_PIC;
        st.discard = discard::ALL;
        st.attached_pic = Some(AVPacket::new(&[4]));
        assert_eq!(avformat_queue_attached_pictures(&mut s), 0);
        assert_eq!(s.raw_packet_buffer.len(), 1);
        let pkt = s.raw_packet_buffer.front().unwrap();
        assert_eq!(pkt.data(), &[1, 2, 3]);
    }

    #[test]
    fn add_attached_pic_buf_and_packet_paths() {
        // buf path: new stream, payload copied without the padding tail.
        let mut s = AVFormatContext::new("x");
        let mut raw = vec![0xAAu8; 16 + AV_INPUT_BUFFER_PADDING_SIZE];
        raw[..16].copy_from_slice(&[0x11; 16]);
        let buf = rustmpeg_util::av_buffer_create(raw, None, None, 0).unwrap();
        assert_eq!(
            ff_add_attached_pic(&mut s, None, None, Some(buf), 0),
            0
        );
        assert_eq!(s.streams.len(), 1);
        let st = &s.streams[0];
        assert_eq!(st.disposition & disposition::ATTACHED_PIC, disposition::ATTACHED_PIC);
        assert_eq!(st.codecpar.codec_type, media_type::VIDEO);
        let pic = st.attached_pic.as_ref().unwrap();
        assert_eq!(pic.data(), &[0x11; 16]);
        assert_eq!(pic.stream_index, 0);
        assert!(pic.flags & pkt_flag::KEY != 0);

        // packet path: existing stream, av_get_packet from the AVIO.
        let mut s = AVFormatContext::new("x");
        let st = s.new_stream();
        st.id = 7;
        let data = [0xDE, 0xAD, 0xBE, 0xEF];
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            ff_add_attached_pic(&mut s, Some(0), Some(&mut io), None, 4),
            0
        );
        let pic = s.streams[0].attached_pic.as_ref().unwrap();
        assert_eq!(pic.data(), &data);
        assert_eq!(pic.stream_index, 0);
        assert_eq!(io.avio_tell(), 4);

        // packet path failure removes the freshly created stream.
        let mut s = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&[]);
        assert_eq!(
            ff_add_attached_pic(&mut s, None, Some(&mut io), None, 4),
            AVERROR_EOF
        );
        assert!(s.streams.is_empty());
    }
}
