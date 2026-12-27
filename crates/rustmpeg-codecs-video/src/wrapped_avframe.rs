//! `libavcodec/wrapped_avframe.c` — literal port of the `wrapped_avframe`
//! encoder/decoder pair (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * `wrapped_avframe_release_buffer()` — the packet-buffer release callback
//!   that frees the `AVFrame` stored in the packet payload.
//! * `wrapped_avframe_encode()` — clones the input frame, stores it in a
//!   zeroed `sizeof(AVFrame) + AV_INPUT_BUFFER_PADDING_SIZE` allocation wrapped
//!   in a read-only `AVBufferRef`, and emits it as a key packet.
//! * `wrapped_avframe_decode()` — rejects untrusted packets (`AVERROR(EPERM)`)
//!   and short packets (`AVERROR(EINVAL)`), casts the payload back to an
//!   `AVFrame`, `av_frame_ref()`s it and applies `ff_decode_frame_props()`.
//! * The two static `FFCodec` descriptors ([`FF_WRAPPED_AVFRAME_ENCODER`],
//!   [`FF_WRAPPED_AVFRAME_DECODER`]), the local [`Encoder`]/[`Decoder`]
//!   adapters and [`register_wrapped_avframe_codecs`].
//!
//! # Mapping onto the local model
//!
//! The C code stores a *live* `AVFrame` struct inside the packet byte buffer
//! and casts the packet data back to `AVFrame *`; the frame's plane buffers
//! are shared by refcount.  `#![forbid(unsafe_code)]` forbids the pointer
//! cast, so the payload is a deterministic, self-contained **serialization**
//! of the frame:
//!
//! * The first [`SIZEOF_AVFRAME`] bytes are a field-for-field image of the
//!   x86-64 `AVFrame` ABI (offset/size verified against the release/9.1
//!   headers with a gcc `offsetof` harness).  Every pointer-sized field holds
//!   a `u64` **offset into the payload** (0 = NULL) instead of a process
//!   address.
//! * After the image come a `b"WAVF"` magic, a `u32` format version and the
//!   referenced records: the `buf[]`/`extended_buf[]` byte pools, the
//!   `extended_data` pointer array, the side-data array and entries, the
//!   metadata dictionary and the custom channel map.
//! * The decoder validates the magic and every offset (C trusts the packet
//!   and would read out of bounds / crash on malformed input) and rebuilds an
//!   `AVFrame` whose `buf[]`/`extended_buf[]` share the deserialized pools,
//!   then runs the literal `av_frame_ref()` + `ff_decode_frame_props()`
//!   steps.
//!
//! # Documented limits
//!
//! * **Deep copy.** C shares the plane buffers between the input frame and
//!   the packet (refcount bump); the Rust payload owns a copy of every byte,
//!   so the decoded frame does not alias the input frame.  All *observable*
//!   frame content (fields, side data, metadata, plane bytes) is identical.
//! * **`opaque` is not serializable.** The C `void *opaque` is a
//!   process-local owner pointer; the local `AVOpaque` is a type-erased
//!   `Arc<dyn Any>`.  It is emitted as NULL (0) and the decoded frame's
//!   `opaque` is `None`.  `opaque_ref`, `hw_frames_ctx` and `private_ref`
//!   are serialized as buffer records.
//! * **`pkt->size`.** C sets `pkt->size = sizeof(AVFrame)` and keeps the
//!   plane data out of line; the local `AVPacket` derives its size from the
//!   buffer, so `pkt->size` is the full serialized image length (always
//!   `>= SIZEOF_AVFRAME`).  The decoder's `pkt->size < sizeof(AVFrame)`
//!   check is preserved verbatim.
//! * **`AV_INPUT_BUFFER_PADDING_SIZE`.** C allocates
//!   `sizeof(AVFrame) + 64` zeroed bytes; the local `AVPacket` has no
//!   padding concept (readers bounds-check), so the 64-byte tail is not
//!   represented.
//! * **`AVChannelLayout.opaque`** is not modeled by `rustmpeg-util` and is
//!   emitted as NULL.  Custom channel names are truncated to the C 16-byte
//!   field at a UTF-8 boundary (the `rustmpeg-util` rule).
//! * **Metadata entries with a NULL value** are dropped on decode:
//!   `av_dict_set()` (the only public dictionary constructor) does not
//!   insert them.
//! * **Malformed payloads** return `AVERROR_INVALIDDATA` instead of C's
//!   undefined behaviour.
//! * **Allocation failures.** `av_frame_clone()` returning NULL is modeled
//!   (`AVERROR(ENOMEM)`); the `av_mallocz()` / `av_buffer_create()` OOM
//!   paths abort like every Rust allocation in this crate.
//!
//! # Traps
//!
//! * `sizeof(AVFrame)` is **424** on x86-64: the `AVChannelLayout` is 24
//!   bytes (`order` + `nb_channels` + 8-byte union + `opaque`) and there are
//!   4-byte padding holes after `sample_aspect_ratio`, `quality`,
//!   `nb_extended_buf`, `chroma_location` and `decode_error_flags`.
//! * The encoder sets only `AV_PKT_FLAG_KEY`; `AV_PKT_FLAG_TRUSTED` is the
//!   *caller's* responsibility, so an encoder→decoder round trip through the
//!   raw packet flags is rejected with `AVERROR(EPERM)` unless the caller
//!   ORs in `AV_PKT_FLAG_TRUSTED`.
//! * `av_frame_clone()` of a frame without `buf[0]` deep-copies through
//!   `av_frame_get_buffer()` + `av_frame_copy()`; a frame with no buffers
//!   and no valid geometry makes the clone fail with `AVERROR(ENOMEM)`.
//! * `av_frame_ref()` copies `opaque` / `opaque_ref` / `private_ref` and the
//!   side data, but skips `AV_FRAME_DATA_PANSCAN` when the dimensions differ.
//! * `ff_decode_frame_props()` dereferences `avctx->internal`
//!   (`last_pkt_props`); the public callback therefore requires an *open*
//!   decoder context (a non-open context returns `AVERROR(EINVAL)` here
//!   instead of C's NULL dereference).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::collections::VecDeque;

use rustmpeg_codec_core::avcodec::{
    av_image_check_sar, avcodec_alloc_context3, AVCodec, AVCodecContext, AVCodecKind,
};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WRAPPED_AVFRAME};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::decode::{
    av_packet_alloc, fill_frame_props, ff_decode_frame_props, ff_decode_frame_props_from_pkt,
    AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE, AV_CODEC_CAP_PARAM_CHANGE,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, CodecRegistry, Decoder, Encoder};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA};
use rustmpeg_util::frame::{
    av_frame_clone, av_frame_ref, AVBuffer, AVChannelCustom, AVChannelLayout, AVFrame,
    AVFrameSideData, AV_NUM_DATA_POINTERS, AV_CHANNEL_ORDER_CUSTOM, pkt_flag,
};
use rustmpeg_util::opt::{av_dict_set, AVDictionary, AV_DICT_MULTIKEY};
use rustmpeg_util::{AVRational, AV_INPUT_BUFFER_PADDING_SIZE};

/// POSIX `ENOMEM`.
const ENOMEM: i32 = -12;
/// POSIX `EPERM`.
const EPERM: i32 = -1;
/// POSIX `EINVAL`.
const EINVAL: i32 = -22;

/// `sizeof(AVFrame)` on x86-64 (release/9.1 ABI, gcc-verified).
pub const SIZEOF_AVFRAME: usize = 424;

/// Serialized-image magic (`b"WAVF"`).
const IMAGE_MAGIC: u32 = u32::from_le_bytes(*b"WAVF");
/// Serialized-image format version.
const IMAGE_VERSION: u32 = 1;

/// Field offsets of the x86-64 `AVFrame` ABI (release/9.1), verified with a
/// gcc `offsetof` harness against the upstream headers.
#[allow(dead_code)]
mod off {
    pub const DATA: usize = 0;
    pub const LINESIZE: usize = 64;
    pub const EXTENDED_DATA: usize = 96;
    pub const WIDTH: usize = 104;
    pub const HEIGHT: usize = 108;
    pub const NB_SAMPLES: usize = 112;
    pub const FORMAT: usize = 116;
    pub const PICT_TYPE: usize = 120;
    pub const SAMPLE_ASPECT_RATIO: usize = 124;
    pub const PTS: usize = 136;
    pub const PKT_DTS: usize = 144;
    pub const TIME_BASE: usize = 152;
    pub const QUALITY: usize = 160;
    pub const OPAQUE: usize = 168;
    pub const REPEAT_PICT: usize = 176;
    pub const SAMPLE_RATE: usize = 180;
    pub const BUF: usize = 184;
    pub const EXTENDED_BUF: usize = 248;
    pub const NB_EXTENDED_BUF: usize = 256;
    pub const SIDE_DATA: usize = 264;
    pub const NB_SIDE_DATA: usize = 272;
    pub const FLAGS: usize = 276;
    pub const COLOR_RANGE: usize = 280;
    pub const COLOR_PRIMARIES: usize = 284;
    pub const COLOR_TRC: usize = 288;
    pub const COLORSPACE: usize = 292;
    pub const CHROMA_LOCATION: usize = 296;
    pub const BEST_EFFORT_TIMESTAMP: usize = 304;
    pub const METADATA: usize = 312;
    pub const DECODE_ERROR_FLAGS: usize = 320;
    pub const HW_FRAMES_CTX: usize = 328;
    pub const OPAQUE_REF: usize = 336;
    pub const CROP_TOP: usize = 344;
    pub const CROP_BOTTOM: usize = 352;
    pub const CROP_LEFT: usize = 360;
    pub const CROP_RIGHT: usize = 368;
    pub const PRIVATE_REF: usize = 376;
    pub const CH_LAYOUT: usize = 384;
    pub const DURATION: usize = 408;
    pub const ALPHA_MODE: usize = 416;
    /// `AVChannelLayout` sub-offsets (relative to [`CH_LAYOUT`]).
    pub const CH_ORDER: usize = 0;
    pub const CH_NB_CHANNELS: usize = 4;
    pub const CH_U: usize = 8;
    pub const CH_OPAQUE: usize = 16;
}

// ---------------------------------------------------------------------------
// Byte access helpers
// ---------------------------------------------------------------------------

/// Bounds-checked little-endian readers over the payload.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new_at(data: &'a [u8], pos: usize) -> Result<Self, i32> {
        if pos > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(Self { data, pos })
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], i32> {
        let end = self.pos.checked_add(n).ok_or(AVERROR_INVALIDDATA)?;
        if end > self.data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, i32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, i32> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64, i32> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().expect("8-byte slice")))
    }
}

/// Read a `u64` at an absolute payload offset.
fn rd_u64(data: &[u8], pos: usize) -> Result<u64, i32> {
    let b = data.get(pos..pos.wrapping_add(8)).ok_or(AVERROR_INVALIDDATA)?;
    Ok(u64::from_le_bytes(b.try_into().expect("8-byte slice")))
}

/// Read an `i32` at an absolute payload offset.
fn rd_i32(data: &[u8], pos: usize) -> Result<i32, i32> {
    Ok(rd_u64(data, pos)? as i32)
}

/// Read an `i64` at an absolute payload offset.
fn rd_i64(data: &[u8], pos: usize) -> Result<i64, i32> {
    Ok(rd_u64(data, pos)? as i64)
}

// ---------------------------------------------------------------------------
// Serializer
// ---------------------------------------------------------------------------

/// Record writer: the 424-byte header, the magic/version and the referenced
/// records, all 8-byte aligned.
struct ImageWriter {
    buf: Vec<u8>,
}

impl ImageWriter {
    fn new() -> Self {
        let mut buf = vec![0u8; SIZEOF_AVFRAME];
        buf.extend_from_slice(&IMAGE_MAGIC.to_le_bytes());
        buf.extend_from_slice(&IMAGE_VERSION.to_le_bytes());
        Self { buf }
    }

    fn align8(&mut self) {
        while self.buf.len() % 8 != 0 {
            self.buf.push(0);
        }
    }

    /// Append raw bytes, returning their payload offset.
    fn push_bytes(&mut self, data: &[u8]) -> u64 {
        self.align8();
        let off = self.buf.len() as u64;
        self.buf.extend_from_slice(data);
        off
    }

    /// Append a buffer record (`u64 len` + bytes), returning its offset.
    fn push_buffer(&mut self, data: &[u8]) -> u64 {
        self.align8();
        let off = self.buf.len() as u64;
        self.buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(data);
        off
    }

    /// Append a `u64` array record (`u64 count` + entries), returning its offset.
    fn push_u64_array(&mut self, vals: &[u64]) -> u64 {
        let mut bytes = Vec::with_capacity(8 + vals.len() * 8);
        bytes.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_bytes(&bytes)
    }

    fn put_u64(&mut self, pos: usize, v: u64) {
        self.buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn put_i32(&mut self, pos: usize, v: i32) {
        self.buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_i64(&mut self, pos: usize, v: i64) {
        self.buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
    }
}

/// The backing buffer slot (`buf[i]` for `i < 8`, `extended_buf[i - 8]`
/// otherwise) and the plane offset inside it, mirroring `AVFrame::plane()`.
fn plane_backing(frame: &AVFrame, i: usize) -> Option<(usize, usize)> {
    if i < AV_NUM_DATA_POINTERS {
        if frame.buf[i].is_some() {
            Some((i, frame.data_offset[i]))
        } else if frame.nb_samples == 0
            && (i == 0 || frame.data_offset[i] != 0)
            && frame.buf[0].is_some()
        {
            Some((0, frame.data_offset[i]))
        } else {
            None
        }
    } else {
        let j = i - AV_NUM_DATA_POINTERS;
        if j < frame.extended_buf.len() {
            Some((
                AV_NUM_DATA_POINTERS + j,
                frame.extended_data_offset.get(j).copied().unwrap_or(0),
            ))
        } else {
            None
        }
    }
}

/// Serialize an `AVDictionary` as `u64 count` + per-entry
/// `u64 key_len, u64 value_len (u64::MAX = NULL), key, value`.
fn write_dict(w: &mut ImageWriter, dict: &AVDictionary) -> u64 {
    let entries = dict.entries();
    let mut bytes = Vec::with_capacity(8 + entries.len() * 16);
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for e in entries {
        let key = e.key.as_bytes();
        let val = e.value.as_deref().map(str::as_bytes);
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        match val {
            Some(v) => bytes.extend_from_slice(&(v.len() as u64).to_le_bytes()),
            None => bytes.extend_from_slice(&u64::MAX.to_le_bytes()),
        }
        bytes.extend_from_slice(key);
        if let Some(v) = val {
            bytes.extend_from_slice(v);
        }
    }
    w.push_bytes(&bytes)
}

/// Serialize `frame` into the self-contained packet payload.
fn frame_to_image(frame: &AVFrame) -> Vec<u8> {
    let mut w = ImageWriter::new();

    // ---- scalar fields ----
    for i in 0..AV_NUM_DATA_POINTERS {
        w.put_i32(off::LINESIZE + i * 4, frame.linesize[i]);
    }
    w.put_i32(off::WIDTH, frame.width);
    w.put_i32(off::HEIGHT, frame.height);
    w.put_i32(off::NB_SAMPLES, frame.nb_samples);
    w.put_i32(off::FORMAT, frame.format);
    w.put_i32(off::PICT_TYPE, frame.pict_type);
    w.put_i32(off::SAMPLE_ASPECT_RATIO, frame.sample_aspect_ratio.num);
    w.put_i32(off::SAMPLE_ASPECT_RATIO + 4, frame.sample_aspect_ratio.den);
    w.put_i64(off::PTS, frame.pts);
    w.put_i64(off::PKT_DTS, frame.pkt_dts);
    w.put_i32(off::TIME_BASE, frame.time_base.num);
    w.put_i32(off::TIME_BASE + 4, frame.time_base.den);
    w.put_i32(off::QUALITY, frame.quality);
    // off::OPAQUE is left NULL: the type-erased owner pointer is not
    // serializable (documented limit).
    w.put_i32(off::REPEAT_PICT, frame.repeat_pict);
    w.put_i32(off::SAMPLE_RATE, frame.sample_rate);
    w.put_i32(off::NB_EXTENDED_BUF, frame.extended_buf.len() as i32);
    w.put_i32(off::NB_SIDE_DATA, frame.side_data.len() as i32);
    w.put_i32(off::FLAGS, frame.flags);
    w.put_i32(off::COLOR_RANGE, frame.color_range);
    w.put_i32(off::COLOR_PRIMARIES, frame.color_primaries);
    w.put_i32(off::COLOR_TRC, frame.color_trc);
    w.put_i32(off::COLORSPACE, frame.colorspace);
    w.put_i32(off::CHROMA_LOCATION, frame.chroma_location);
    w.put_i64(off::BEST_EFFORT_TIMESTAMP, frame.best_effort_timestamp);
    w.put_i32(off::DECODE_ERROR_FLAGS, frame.decode_error_flags);
    w.put_u64(off::CROP_TOP, frame.crop_top as u64);
    w.put_u64(off::CROP_BOTTOM, frame.crop_bottom as u64);
    w.put_u64(off::CROP_LEFT, frame.crop_left as u64);
    w.put_u64(off::CROP_RIGHT, frame.crop_right as u64);
    w.put_i64(off::DURATION, frame.duration);
    w.put_i32(off::ALPHA_MODE, frame.alpha_mode);

    // ---- channel layout ----
    w.put_i32(off::CH_LAYOUT + off::CH_ORDER, frame.ch_layout.order);
    w.put_i32(off::CH_LAYOUT + off::CH_NB_CHANNELS, frame.ch_layout.nb_channels);
    if frame.ch_layout.order == AV_CHANNEL_ORDER_CUSTOM {
        let mut bytes = Vec::with_capacity(8 + frame.ch_layout.map.len() * 32);
        bytes.extend_from_slice(&(frame.ch_layout.map.len() as u64).to_le_bytes());
        for c in &frame.ch_layout.map {
            bytes.extend_from_slice(&(c.id as u32).to_le_bytes());
            let mut name = [0u8; 16];
            let nb = c.name.as_bytes();
            let n = nb.len().min(15);
            name[..n].copy_from_slice(&nb[..n]);
            bytes.extend_from_slice(&name);
            bytes.extend_from_slice(&0u64.to_le_bytes()); // ch_layout.opaque
        }
        let o = w.push_bytes(&bytes);
        w.put_u64(off::CH_LAYOUT + off::CH_U, o);
    } else {
        w.put_u64(off::CH_LAYOUT + off::CH_U, frame.ch_layout.mask);
    }
    // off::CH_LAYOUT + off::CH_OPAQUE is left NULL (not modeled).

    // ---- buf[0..8] / extended_buf byte pools (deduplicated by Arc) ----
    let mut unique: Vec<(*const u8, u64)> = Vec::new();
    let mut buf_offsets = [0u64; AV_NUM_DATA_POINTERS];
    for i in 0..AV_NUM_DATA_POINTERS {
        let Some(b) = &frame.buf[i] else { continue };
        let ptr = b.data_ptr();
        let o = match unique.iter().find(|(p, _)| *p == ptr) {
            Some((_, o)) => *o,
            None => {
                let o = w.push_buffer(b.as_slice());
                unique.push((ptr, o));
                o
            }
        };
        buf_offsets[i] = o;
        w.put_u64(off::BUF + i * 8, o);
    }
    let mut ext_offsets: Vec<u64> = Vec::new();
    for b in &frame.extended_buf {
        let ptr = b.data_ptr();
        let o = match unique.iter().find(|(p, _)| *p == ptr) {
            Some((_, o)) => *o,
            None => {
                let o = w.push_buffer(b.as_slice());
                unique.push((ptr, o));
                o
            }
        };
        ext_offsets.push(o);
    }
    if !ext_offsets.is_empty() {
        let a = w.push_u64_array(&ext_offsets);
        w.put_u64(off::EXTENDED_BUF, a);
    }

    // ---- opaque_ref / hw_frames_ctx / private_ref ----
    for (field, opt) in [
        (off::OPAQUE_REF, &frame.opaque_ref),
        (off::HW_FRAMES_CTX, &frame.hw_frames_ctx),
        (off::PRIVATE_REF, &frame.private_ref),
    ] {
        if let Some(b) = opt {
            let o = w.push_buffer(b.as_slice());
            w.put_u64(field, o);
        }
    }

    // ---- metadata ----
    if let Some(md) = &frame.metadata {
        let o = write_dict(&mut w, md);
        w.put_u64(off::METADATA, o);
    }

    // ---- side data ----
    let mut sd_offsets: Vec<u64> = Vec::new();
    for sd in &frame.side_data {
        let md_off = match &sd.metadata {
            Some(m) => write_dict(&mut w, m),
            None => 0,
        };
        w.align8();
        let rec = w.buf.len() as u64;
        w.buf.extend_from_slice(&(sd.type_ as u32).to_le_bytes());
        w.buf.extend_from_slice(&0u32.to_le_bytes()); // padding
        w.buf.extend_from_slice(&(sd.size() as u64).to_le_bytes());
        w.buf.extend_from_slice(sd.data());
        w.buf.extend_from_slice(&md_off.to_le_bytes());
        sd_offsets.push(rec);
    }
    if !sd_offsets.is_empty() {
        let a = w.push_u64_array(&sd_offsets);
        w.put_u64(off::SIDE_DATA, a);
    }

    // ---- extended_data array + data[] offsets ----
    let nb_planes = AV_NUM_DATA_POINTERS + frame.extended_buf.len();
    let mut data_offsets = vec![0u64; nb_planes];
    for i in 0..nb_planes {
        let Some((slot, within)) = plane_backing(frame, i) else {
            continue;
        };
        let (buf_off, buf_len) = if slot < AV_NUM_DATA_POINTERS {
            (
                buf_offsets[slot],
                frame.buf[slot].as_ref().map_or(0, |b| b.len()),
            )
        } else {
            (
                ext_offsets[slot - AV_NUM_DATA_POINTERS],
                frame.extended_buf[slot - AV_NUM_DATA_POINTERS].len(),
            )
        };
        // AVFrame::plane() clamps the offset to the buffer length.
        let clamped = within.min(buf_len);
        data_offsets[i] = buf_off + 8 + clamped as u64; // +8: length prefix
    }
    let a = w.push_u64_array(&data_offsets);
    w.put_u64(off::EXTENDED_DATA, a);
    for i in 0..AV_NUM_DATA_POINTERS {
        w.put_u64(off::DATA + i * 8, data_offsets[i]);
    }

    w.buf
}

// ---------------------------------------------------------------------------
// Deserializer
// ---------------------------------------------------------------------------

/// Read a buffer record (`u64 len` + bytes) at `off`; returns the pool and
/// the `[start, end)` payload range of its data bytes.
fn read_buffer(data: &[u8], off: u64) -> Result<(AVBuffer, u64, u64), i32> {
    let mut r = Reader::new_at(data, off as usize)?;
    let len = r.u64()? as usize;
    let bytes = r.take(len)?;
    let start = off + 8;
    let end = start + len as u64;
    Ok((AVBuffer::from_bytes(bytes), start, end))
}

/// Deserialize a dictionary record.
fn read_dict(data: &[u8], off: u64) -> Result<Option<AVDictionary>, i32> {
    let mut r = Reader::new_at(data, off as usize)?;
    let count = r.u64()? as usize;
    let mut dict: Option<AVDictionary> = None;
    for _ in 0..count {
        let klen = r.u64()? as usize;
        let vlen = r.u64()?;
        let key = r.take(klen)?;
        let val = if vlen == u64::MAX {
            None
        } else {
            Some(r.take(vlen as usize)?)
        };
        let key = String::from_utf8_lossy(key).into_owned();
        let val = val.map(|v| String::from_utf8_lossy(v).into_owned());
        // AV_DICT_MULTIKEY preserves duplicate keys; NULL-valued entries are
        // dropped by av_dict_set() (documented limit).
        let _ = av_dict_set(&mut dict, Some(&key), val.as_deref(), AV_DICT_MULTIKEY);
    }
    Ok(dict)
}

/// Rebuild an `AVFrame` from a serialized packet payload.
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` for a malformed payload (bad magic/version, out of
/// range offsets, inconsistent array counts).
fn frame_from_image(pkt: &rustmpeg_util::AVPacket) -> Result<AVFrame, i32> {
    let data = pkt.data();
    if data.len() < SIZEOF_AVFRAME + 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    if u32::from_le_bytes(data[SIZEOF_AVFRAME..SIZEOF_AVFRAME + 4].try_into().expect("4 bytes"))
        != IMAGE_MAGIC
    {
        return Err(AVERROR_INVALIDDATA);
    }
    if u32::from_le_bytes(
        data[SIZEOF_AVFRAME + 4..SIZEOF_AVFRAME + 8]
            .try_into()
            .expect("4 bytes"),
    ) != IMAGE_VERSION
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut frame = AVFrame::new();

    // ---- scalar fields ----
    for i in 0..AV_NUM_DATA_POINTERS {
        frame.linesize[i] = rd_i32(data, off::LINESIZE + i * 4)?;
    }
    frame.width = rd_i32(data, off::WIDTH)?;
    frame.height = rd_i32(data, off::HEIGHT)?;
    frame.nb_samples = rd_i32(data, off::NB_SAMPLES)?;
    frame.format = rd_i32(data, off::FORMAT)?;
    frame.pict_type = rd_i32(data, off::PICT_TYPE)?;
    frame.sample_aspect_ratio = AVRational::new(
        rd_i32(data, off::SAMPLE_ASPECT_RATIO)?,
        rd_i32(data, off::SAMPLE_ASPECT_RATIO + 4)?,
    );
    frame.pts = rd_i64(data, off::PTS)?;
    frame.pkt_dts = rd_i64(data, off::PKT_DTS)?;
    frame.time_base = AVRational::new(
        rd_i32(data, off::TIME_BASE)?,
        rd_i32(data, off::TIME_BASE + 4)?,
    );
    frame.quality = rd_i32(data, off::QUALITY)?;
    frame.repeat_pict = rd_i32(data, off::REPEAT_PICT)?;
    frame.sample_rate = rd_i32(data, off::SAMPLE_RATE)?;
    frame.flags = rd_i32(data, off::FLAGS)?;
    frame.color_range = rd_i32(data, off::COLOR_RANGE)?;
    frame.color_primaries = rd_i32(data, off::COLOR_PRIMARIES)?;
    frame.color_trc = rd_i32(data, off::COLOR_TRC)?;
    frame.colorspace = rd_i32(data, off::COLORSPACE)?;
    frame.chroma_location = rd_i32(data, off::CHROMA_LOCATION)?;
    frame.best_effort_timestamp = rd_i64(data, off::BEST_EFFORT_TIMESTAMP)?;
    frame.decode_error_flags = rd_i32(data, off::DECODE_ERROR_FLAGS)?;
    frame.crop_top = rd_u64(data, off::CROP_TOP)? as usize;
    frame.crop_bottom = rd_u64(data, off::CROP_BOTTOM)? as usize;
    frame.crop_left = rd_u64(data, off::CROP_LEFT)? as usize;
    frame.crop_right = rd_u64(data, off::CROP_RIGHT)? as usize;
    frame.duration = rd_i64(data, off::DURATION)?;
    frame.alpha_mode = rd_i32(data, off::ALPHA_MODE)?;

    // ---- channel layout ----
    let order = rd_i32(data, off::CH_LAYOUT + off::CH_ORDER)?;
    let nb_channels = rd_i32(data, off::CH_LAYOUT + off::CH_NB_CHANNELS)?;
    let u = rd_u64(data, off::CH_LAYOUT + off::CH_U)?;
    let mut ch_layout = AVChannelLayout {
        order,
        nb_channels,
        mask: 0,
        map: Vec::new(),
    };
    if order == AV_CHANNEL_ORDER_CUSTOM {
        let mut r = Reader::new_at(data, u as usize)?;
        let count = r.u64()? as usize;
        if count != nb_channels.max(0) as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..count {
            let id = r.i32()?;
            let name = r.take(16)?;
            let _opaque = r.u64()?;
            let nul = name.iter().position(|&b| b == 0).unwrap_or(16);
            let name = String::from_utf8_lossy(&name[..nul]).into_owned();
            ch_layout.map.push(AVChannelCustom { id, name });
        }
    } else {
        ch_layout.mask = u;
    }
    frame.ch_layout = ch_layout;

    // ---- buf[0..8] / extended_buf ----
    let mut buf_values: [Option<AVBuffer>; AV_NUM_DATA_POINTERS] = Default::default();
    let mut slot_records: Vec<Option<(u64, u64)>> = Vec::with_capacity(AV_NUM_DATA_POINTERS);
    for i in 0..AV_NUM_DATA_POINTERS {
        let o = rd_u64(data, off::BUF + i * 8)?;
        if o != 0 {
            let (b, start, end) = read_buffer(data, o)?;
            buf_values[i] = Some(b);
            slot_records.push(Some((start, end)));
        } else {
            slot_records.push(None);
        }
    }
    let ext_array = rd_u64(data, off::EXTENDED_BUF)?;
    let nb_ext = rd_i32(data, off::NB_EXTENDED_BUF)?;
    let mut ext_values: Vec<AVBuffer> = Vec::new();
    if ext_array != 0 {
        let mut r = Reader::new_at(data, ext_array as usize)?;
        let count = r.u64()? as usize;
        if count != nb_ext.max(0) as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..count {
            let o = r.u64()?;
            let (b, start, end) = read_buffer(data, o)?;
            ext_values.push(b);
            slot_records.push(Some((start, end)));
        }
    } else if nb_ext != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    // ---- extended_data array + data[] offsets ----
    let mut data_offs: Vec<u64> = Vec::with_capacity(AV_NUM_DATA_POINTERS + ext_values.len());
    for i in 0..AV_NUM_DATA_POINTERS {
        data_offs.push(rd_u64(data, off::DATA + i * 8)?);
    }
    let ext_data = rd_u64(data, off::EXTENDED_DATA)?;
    if ext_data != 0 {
        let mut r = Reader::new_at(data, ext_data as usize)?;
        let count = r.u64()? as usize;
        if count < AV_NUM_DATA_POINTERS {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut all = Vec::with_capacity(count);
        for _ in 0..count {
            all.push(r.u64()?);
        }
        for i in 0..AV_NUM_DATA_POINTERS {
            if all[i] != data_offs[i] {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        data_offs.extend_from_slice(&all[AV_NUM_DATA_POINTERS..]);
    } else if !ext_values.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }

    // Reconstruct data_offset / extended_data_offset relative to the buffer
    // slot AVFrame::plane() will use.
    let is_video = frame.nb_samples == 0;
    for i in 0..data_offs.len() {
        let doff = data_offs[i];
        if doff == 0 {
            if i < AV_NUM_DATA_POINTERS {
                frame.data_offset[i] = 0;
            } else {
                frame.extended_data_offset.push(0);
            }
            continue;
        }
        let slot = if i < AV_NUM_DATA_POINTERS {
            if buf_values[i].is_some() {
                Some(i)
            } else if is_video && buf_values[0].is_some() {
                Some(0)
            } else {
                None
            }
        } else {
            let j = i - AV_NUM_DATA_POINTERS;
            if j < ext_values.len() {
                Some(AV_NUM_DATA_POINTERS + j)
            } else {
                None
            }
        };
        let Some(slot) = slot else {
            return Err(AVERROR_INVALIDDATA);
        };
        let Some(Some((start, end))) = slot_records.get(slot) else {
            return Err(AVERROR_INVALIDDATA);
        };
        if doff < *start || doff > *end {
            return Err(AVERROR_INVALIDDATA);
        }
        let within = (doff - start) as usize;
        if i < AV_NUM_DATA_POINTERS {
            frame.data_offset[i] = within;
        } else {
            frame.extended_data_offset.push(within);
        }
    }
    frame.buf = buf_values;
    frame.extended_buf = ext_values;

    // ---- side data ----
    let sd_array = rd_u64(data, off::SIDE_DATA)?;
    let nb_sd = rd_i32(data, off::NB_SIDE_DATA)?;
    if sd_array != 0 {
        let mut r = Reader::new_at(data, sd_array as usize)?;
        let count = r.u64()? as usize;
        if count != nb_sd.max(0) as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..count {
            let o = r.u64()?;
            let mut sr = Reader::new_at(data, o as usize)?;
            let type_ = sr.i32()?;
            let _pad = sr.u32()?;
            let len = sr.u64()? as usize;
            let bytes = sr.take(len)?;
            let md_off = sr.u64()?;
            let metadata = if md_off != 0 {
                read_dict(data, md_off)?
            } else {
                None
            };
            frame.side_data.push(AVFrameSideData {
                type_,
                buf: AVBuffer::from_bytes(bytes),
                metadata,
            });
        }
    } else if nb_sd != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    // ---- metadata ----
    let md_off = rd_u64(data, off::METADATA)?;
    if md_off != 0 {
        frame.metadata = read_dict(data, md_off)?;
    }

    // ---- opaque_ref / hw_frames_ctx / private_ref ----
    for field in [off::OPAQUE_REF, off::HW_FRAMES_CTX, off::PRIVATE_REF] {
        let o = rd_u64(data, field)?;
        if o != 0 {
            let (b, _, _) = read_buffer(data, o)?;
            match field {
                f if f == off::OPAQUE_REF => frame.opaque_ref = Some(b),
                f if f == off::HW_FRAMES_CTX => frame.hw_frames_ctx = Some(b),
                _ => frame.private_ref = Some(b),
            }
        }
    }

    // off::OPAQUE stays NULL (documented limit).
    Ok(frame)
}

// ---------------------------------------------------------------------------
// C callbacks
// ---------------------------------------------------------------------------

/// `static int wrapped_avframe_encode(AVCodecContext *avctx, AVPacket *pkt,
/// const AVFrame *frame, int *got_packet)`.
///
/// `avctx` is unused upstream (the encoder is a pure passthrough).
pub fn wrapped_avframe_encode(
    _avctx: &mut AVCodecContext,
    pkt: &mut rustmpeg_util::AVPacket,
    frame: &AVFrame,
    got_packet: &mut i32,
) -> i32 {
    // AVFrame *wrapped = av_frame_clone(frame);
    let Some(wrapped) = av_frame_clone(frame) else {
        return ENOMEM;
    };

    // data = av_mallocz(sizeof(*wrapped) + AV_INPUT_BUFFER_PADDING_SIZE);
    // The serialized image replaces the raw struct + its out-of-line planes.
    let image = frame_to_image(&wrapped);

    // pkt->buf = av_buffer_create(data, size, wrapped_avframe_release_buffer,
    //                             NULL, AV_BUFFER_FLAG_READONLY);
    // The AVBuffer drop is the release callback: it frees the serialized
    // frame (C frees the AVFrame struct and its references).
    let buf = AVBuffer::from_bytes(&image);
    *pkt = rustmpeg_util::AVPacket {
        buf: Some(buf),
        offset: 0,
        ..av_packet_alloc()
    };

    // pkt->data = data; pkt->size = sizeof(*wrapped);
    // (local AVPacket derives data/size from buf; see module docs)

    // pkt->flags |= AV_PKT_FLAG_KEY;
    pkt.flags |= pkt_flag::KEY;
    *got_packet = 1;
    0
}

/// `static int wrapped_avframe_decode(AVCodecContext *avctx, AVFrame *out,
/// int *got_frame, AVPacket *pkt)`.
///
/// # Errors
///
/// `AVERROR(EPERM)` for a packet without `AV_PKT_FLAG_TRUSTED`,
/// `AVERROR(EINVAL)` for a short packet or a non-open `avctx`,
/// `AVERROR_INVALIDDATA` for a malformed payload, or the `av_frame_ref()` /
/// `ff_decode_frame_props()` error.
pub fn wrapped_avframe_decode(
    avctx: &mut AVCodecContext,
    out: &mut AVFrame,
    got_frame: &mut i32,
    pkt: &rustmpeg_util::AVPacket,
) -> i32 {
    if pkt.flags & pkt_flag::TRUSTED == 0 {
        // This decoder is not usable with untrusted input.
        return EPERM;
    }

    if pkt.size() < SIZEOF_AVFRAME {
        return EINVAL;
    }

    // in = (AVFrame*)pkt->data;
    let in_frame = match frame_from_image(pkt) {
        Ok(f) => f,
        Err(e) => return e,
    };

    // err = av_frame_ref(out, in);
    let err = av_frame_ref(out, &in_frame);
    if err < 0 {
        return err;
    }

    // err = ff_decode_frame_props(avctx, out);
    if !avctx.is_open() {
        // C dereferences avctx->internal (NULL dereference); modeled as EINVAL.
        return EINVAL;
    }
    if let Err(err) = ff_decode_frame_props(avctx, out) {
        return err;
    }

    *got_frame = 1;
    0
}

// ---------------------------------------------------------------------------
// FFCodec descriptors
// ---------------------------------------------------------------------------

/// `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE | AV_CODEC_CAP_PARAM_CHANGE`.
pub const WRAPPED_AVFRAME_ENCODER_CAPS: i32 =
    (AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE | AV_CODEC_CAP_PARAM_CHANGE) as i32;

/// `ff_wrapped_avframe_encoder` (`AV_CODEC_ID_WRAPPED_AVFRAME`).
pub const FF_WRAPPED_AVFRAME_ENCODER: AVCodec = AVCodec {
    name: "wrapped_avframe",
    long_name: "AVFrame to AVPacket passthrough",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WRAPPED_AVFRAME,
    capabilities: WRAPPED_AVFRAME_ENCODER_CAPS,
    kind: AVCodecKind::Encoder,
};

/// `ff_wrapped_avframe_decoder` (`AV_CODEC_ID_WRAPPED_AVFRAME`).
pub const FF_WRAPPED_AVFRAME_DECODER: AVCodec = AVCodec {
    name: "wrapped_avframe",
    long_name: "AVPacket to AVFrame passthrough",
    media_type: AVMEDIA_TYPE_VIDEO,
    id: AV_CODEC_ID_WRAPPED_AVFRAME,
    capabilities: 0,
    kind: AVCodecKind::Decoder,
};

// ---------------------------------------------------------------------------
// Local Encoder / Decoder adapters
// ---------------------------------------------------------------------------

/// `wrapped_avframe` encoder (`ff_wrapped_avframe_encoder`).
#[derive(Debug)]
pub struct WrappedAvframeEncoder {
    avctx: AVCodecContext,
    queue: VecDeque<rustmpeg_util::AVPacket>,
    flushed: bool,
    opened: bool,
}

impl WrappedAvframeEncoder {
    /// New encoder (not yet opened).
    #[must_use]
    pub fn new() -> Self {
        Self {
            avctx: avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER)),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Default for WrappedAvframeEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for WrappedAvframeEncoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                let mut pkt = av_packet_alloc();
                let mut got_packet: i32 = 0;
                let ret = wrapped_avframe_encode(&mut self.avctx, &mut pkt, f, &mut got_packet);
                if ret < 0 {
                    return Err(ret);
                }
                if got_packet != 0 {
                    self.queue.push_back(pkt);
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<rustmpeg_util::AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => Err(if self.flushed { AVERROR_EOF } else { AVERROR_EAGAIN }),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WRAPPED_AVFRAME
    }

    fn name(&self) -> &'static str {
        "wrapped_avframe"
    }
}

/// `wrapped_avframe` decoder (`ff_wrapped_avframe_decoder`).
#[derive(Debug)]
pub struct WrappedAvframeDecoder {
    avctx: AVCodecContext,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl WrappedAvframeDecoder {
    /// New decoder (not yet opened).
    #[must_use]
    pub fn new() -> Self {
        Self {
            avctx: avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_DECODER)),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Default for WrappedAvframeDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for WrappedAvframeDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&rustmpeg_util::AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if pkt.flags & pkt_flag::TRUSTED == 0 {
                    return Err(EPERM);
                }
                if pkt.size() < SIZEOF_AVFRAME {
                    return Err(EINVAL);
                }
                let mut frame = match frame_from_image(pkt) {
                    Ok(f) => f,
                    Err(e) => return Err(e),
                };
                // ff_decode_frame_props() with the actual packet: the local
                // trait hands the packet to send_packet() directly, and
                // avctx->internal->last_pkt_props is a property-only copy of
                // it.  The body below is ff_decode_frame_props() verbatim.
                ff_decode_frame_props_from_pkt(&self.avctx, &mut frame, pkt)?;
                fill_frame_props(&self.avctx, &mut frame)?;
                if self.avctx.codec_type == AVMEDIA_TYPE_VIDEO
                    && frame.width != 0
                    && frame.height != 0
                    && av_image_check_sar(
                        frame.width as u32,
                        frame.height as u32,
                        frame.sample_aspect_ratio,
                    ) < 0
                {
                    frame.sample_aspect_ratio = AVRational::new(0, 1);
                }
                self.queue.push_back(frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => Err(if self.flushed { AVERROR_EOF } else { AVERROR_EAGAIN }),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WRAPPED_AVFRAME
    }

    fn name(&self) -> &'static str {
        "wrapped_avframe"
    }
}

// ---------------------------------------------------------------------------
// Factories / registration
// ---------------------------------------------------------------------------

/// Factory for the `wrapped_avframe` decoder.
#[must_use]
pub fn new_wrapped_avframe_decoder() -> Box<dyn Decoder + Send> {
    Box::new(WrappedAvframeDecoder::new())
}

/// Factory for the `wrapped_avframe` encoder.
#[must_use]
pub fn new_wrapped_avframe_encoder() -> Box<dyn Encoder + Send> {
    Box::new(WrappedAvframeEncoder::new())
}

/// Register the `wrapped_avframe` decoder and encoder on `registry`.
pub fn register_wrapped_avframe_codecs(registry: &mut CodecRegistry) {
    registry.register_decoder(AV_CODEC_ID_WRAPPED_AVFRAME, new_wrapped_avframe_decoder);
    registry.register_encoder(AV_CODEC_ID_WRAPPED_AVFRAME, new_wrapped_avframe_encoder);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::traits::AVERROR_EAGAIN as EAGAIN;
    use rustmpeg_util::frame::frame_side_data;
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;

    /// Open a decoder `AVCodecContext` carrying the real
    /// `ff_wrapped_avframe_decoder` descriptor (so `avcodec_open2`'s codec
    /// equality check passes) with a live `WrappedAvframeDecoder` instance.
    fn open_decoder_ctx() -> AVCodecContext {
        let mut ctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_DECODER));
        let handle = rustmpeg_codec_core::avcodec::AVCodecHandle {
            codec: FF_WRAPPED_AVFRAME_DECODER,
            instance: rustmpeg_codec_core::avcodec::AVCodecInstance::Decoder(Box::new(
                WrappedAvframeDecoder::new(),
            )),
        };
        rustmpeg_codec_core::avcodec::avcodec_open2(&mut ctx, Some(handle), None).unwrap();
        ctx
    }

    /// A 64x48 yuv420p frame with two planes of deterministic bytes.
    fn test_frame() -> AVFrame {
        let mut f = AVFrame::new();
        f.width = 64;
        f.height = 48;
        f.format = AV_PIX_FMT_YUV420P;
        f.pts = 12345;
        f.pkt_dts = 12340;
        f.time_base = AVRational::new(1, 25);
        f.sample_aspect_ratio = AVRational::new(1, 1);
        f.pict_type = 1;
        f.quality = -6_553_600; // 0xFF9C_0000 as i32 (FF_LAMBDA_MAX)
        f.flags = 2;
        f.color_range = 1;
        f.color_primaries = 1;
        f.color_trc = 1;
        f.colorspace = 1;
        f.best_effort_timestamp = 12345;
        f.duration = 1;
        f.linesize[0] = 64;
        f.linesize[1] = 32;
        f.linesize[2] = 32;
        let y: Vec<u8> = (0..64 * 48).map(|i| (i * 7) as u8).collect();
        let u: Vec<u8> = (0..32 * 24).map(|i| (i * 13) as u8).collect();
        let v: Vec<u8> = (0..32 * 24).map(|i| (i * 29) as u8).collect();
        f.buf[0] = Some(AVBuffer::from_bytes(&y));
        f.buf[1] = Some(AVBuffer::from_bytes(&u));
        f.buf[2] = Some(AVBuffer::from_bytes(&v));
        f.data_offset[0] = 0;
        f.data_offset[1] = 0;
        f.data_offset[2] = 0;
        f
    }

    fn assert_frame_eq(a: &AVFrame, b: &AVFrame) {
        assert_eq!(a.width, b.width);
        assert_eq!(a.height, b.height);
        assert_eq!(a.format, b.format);
        assert_eq!(a.pts, b.pts);
        assert_eq!(a.pkt_dts, b.pkt_dts);
        assert_eq!(a.time_base, b.time_base);
        assert_eq!(a.sample_aspect_ratio, b.sample_aspect_ratio);
        assert_eq!(a.pict_type, b.pict_type);
        assert_eq!(a.quality, b.quality);
        assert_eq!(a.flags, b.flags);
        assert_eq!(a.color_range, b.color_range);
        assert_eq!(a.color_primaries, b.color_primaries);
        assert_eq!(a.color_trc, b.color_trc);
        assert_eq!(a.colorspace, b.colorspace);
        assert_eq!(a.best_effort_timestamp, b.best_effort_timestamp);
        assert_eq!(a.duration, b.duration);
        assert_eq!(a.linesize, b.linesize);
        assert_eq!(a.ch_layout, b.ch_layout);
        assert_eq!(a.crop_top, b.crop_top);
        assert_eq!(a.crop_bottom, b.crop_bottom);
        assert_eq!(a.crop_left, b.crop_left);
        assert_eq!(a.crop_right, b.crop_right);
        for i in 0..AV_NUM_DATA_POINTERS {
            assert_eq!(a.plane(i), b.plane(i), "plane {i}");
        }
    }

    #[test]
    fn sizeof_avframe_is_424() {
        assert_eq!(SIZEOF_AVFRAME, 424);
        assert_eq!(SIZEOF_AVFRAME + AV_INPUT_BUFFER_PADDING_SIZE, 488);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let f = test_frame();
        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut enc_avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        let ret = wrapped_avframe_encode(&mut enc_avctx, &mut pkt, &f, &mut got);
        assert_eq!(ret, 0);
        assert_eq!(got, 1);
        assert!(pkt.is_key());
        assert!(pkt.size() >= SIZEOF_AVFRAME);

        // Open the context so ff_decode_frame_props() can read internal.
        let mut dec_avctx = open_decoder_ctx();

        let mut trusted = pkt.clone();
        trusted.flags |= pkt_flag::TRUSTED;
        let mut out = AVFrame::new();
        let mut got = 0;
        let ret = wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &trusted);
        assert_eq!(ret, 0);
        assert_eq!(got, 1);
        // ff_decode_frame_props() overwrites pts/duration with the packet's.
        assert_eq!(out.pts, trusted.pts);
        assert_eq!(out.duration, trusted.duration);
        let mut expect = f.clone();
        expect.pts = trusted.pts;
        expect.duration = trusted.duration;
        assert_frame_eq(&out, &expect);
    }

    #[test]
    fn decode_rejects_untrusted_and_short() {
        let f = test_frame();
        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut enc_avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        assert_eq!(wrapped_avframe_encode(&mut enc_avctx, &mut pkt, &f, &mut got), 0);

        let mut dec_avctx = open_decoder_ctx();

        let mut out = AVFrame::new();
        let mut got = 0;
        assert_eq!(
            wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &pkt),
            EPERM
        );
        assert_eq!(got, 0);

        let mut short = pkt.clone();
        short.flags |= pkt_flag::TRUSTED;
        // Truncate the payload below sizeof(AVFrame).
        let small = AVBuffer::from_bytes(&pkt.data()[..SIZEOF_AVFRAME - 1]);
        short.buf = Some(small);
        short.offset = 0;
        assert_eq!(
            wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &short),
            EINVAL
        );
        assert_eq!(got, 0);
    }

    #[test]
    fn encode_clone_oom_returns_enomem() {
        // A frame with no buffers and format < 0 makes av_frame_clone() fail.
        let f = AVFrame::new();
        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        assert_eq!(wrapped_avframe_encode(&mut avctx, &mut pkt, &f, &mut got), ENOMEM);
        assert_eq!(got, 0);
    }

    #[test]
    fn trait_encoder_decoder_roundtrip() {
        let f = test_frame();
        let mut enc = WrappedAvframeEncoder::new();
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WRAPPED_AVFRAME);
        enc.open(&par).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), EAGAIN);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert!(pkt.is_key());
        assert_eq!(enc.receive_packet().unwrap_err(), EAGAIN);
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);

        let mut dec = WrappedAvframeDecoder::new();
        dec.open(&par).unwrap();
        let mut trusted = pkt;
        trusted.flags |= pkt_flag::TRUSTED;
        dec.send_packet(Some(&trusted)).unwrap();
        let out = dec.receive_frame().unwrap();
        assert_eq!(out.pts, trusted.pts);
        for i in 0..AV_NUM_DATA_POINTERS {
            assert_eq!(out.plane(i), f.plane(i), "plane {i}");
        }
        assert_eq!(dec.receive_frame().unwrap_err(), EAGAIN);
        dec.send_packet(None).unwrap();
        assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn side_data_and_metadata_roundtrip() {
        let mut f = test_frame();
        let mut md: Option<AVDictionary> = None;
        let _ = av_dict_set(&mut md, Some("encoder"), Some("Lavc63.24.100"), 0);
        let _ = av_dict_set(&mut md, Some("title"), Some("wrapped",), 0);
        f.metadata = md;
        let sd = rustmpeg_util::av_frame_new_side_data(&mut f, frame_side_data::A53_CC, 4).unwrap();
        sd.buf.make_mut().copy_from_slice(&[1, 2, 3, 4]);

        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut enc_avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        assert_eq!(wrapped_avframe_encode(&mut enc_avctx, &mut pkt, &f, &mut got), 0);

        let mut dec_avctx = open_decoder_ctx();
        let mut trusted = pkt;
        trusted.flags |= pkt_flag::TRUSTED;
        let mut out = AVFrame::new();
        let mut got = 0;
        assert_eq!(wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &trusted), 0);
        assert_eq!(out.metadata.as_ref().and_then(|m| m.get("encoder", None, 0)).map(|e| e.value.clone()), Some(Some("Lavc63.24.100".to_string())));
        let sd = rustmpeg_util::av_frame_get_side_data(&out, frame_side_data::A53_CC).unwrap();
        assert_eq!(sd.data(), &[1, 2, 3, 4]);
    }

    #[test]
    fn malformed_payload_rejected() {
        let mut pkt = av_packet_alloc();
        pkt.buf = Some(AVBuffer::from_bytes(&vec![0u8; SIZEOF_AVFRAME + 8]));
        pkt.offset = 0;
        pkt.flags = pkt_flag::TRUSTED;
        let mut avctx = open_decoder_ctx();
        let mut out = AVFrame::new();
        let mut got = 0;
        assert_eq!(wrapped_avframe_decode(&mut avctx, &mut out, &mut got, &pkt), AVERROR_INVALIDDATA);
        assert_eq!(got, 0);
    }

    #[test]
    fn registration() {
        let mut registry = CodecRegistry::new();
        register_wrapped_avframe_codecs(&mut registry);
        let d = registry.find_decoder(AV_CODEC_ID_WRAPPED_AVFRAME).unwrap();
        assert_eq!(d.codec_id(), AV_CODEC_ID_WRAPPED_AVFRAME);
        assert_eq!(d.name(), "wrapped_avframe");
        let e = registry.find_encoder(AV_CODEC_ID_WRAPPED_AVFRAME).unwrap();
        assert_eq!(e.codec_id(), AV_CODEC_ID_WRAPPED_AVFRAME);
        assert_eq!(e.name(), "wrapped_avframe");
    }

    #[test]
    fn descriptors() {
        assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.name, "wrapped_avframe");
        assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.long_name, "AVFrame to AVPacket passthrough");
        assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.capabilities, 0x10_4000);
        assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.kind, AVCodecKind::Encoder);
        assert_eq!(FF_WRAPPED_AVFRAME_DECODER.long_name, "AVPacket to AVFrame passthrough");
        assert_eq!(FF_WRAPPED_AVFRAME_DECODER.capabilities, 0);
        assert_eq!(FF_WRAPPED_AVFRAME_DECODER.kind, AVCodecKind::Decoder);
        assert_eq!(WRAPPED_AVFRAME_ENCODER_CAPS, 0x10_4000);
    }

    #[test]
    fn audio_frame_roundtrip() {
        // Planar stereo s16 with 8 samples: one buffer per channel.
        let mut f = AVFrame::new();
        f.nb_samples = 8;
        f.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
        f.sample_rate = 48000;
        f.ch_layout = AVChannelLayout::from_mask(0x3).unwrap();
        f.pts = 77;
        f.time_base = AVRational::new(1, 48000);
        let a: Vec<u8> = (0..16).map(|i| (i * 3) as u8).collect();
        let b: Vec<u8> = (0..16).map(|i| (i * 5) as u8).collect();
        f.buf[0] = Some(AVBuffer::from_bytes(&a));
        f.buf[1] = Some(AVBuffer::from_bytes(&b));
        f.linesize[0] = 16;
        f.linesize[1] = 16;

        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut enc_avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        assert_eq!(wrapped_avframe_encode(&mut enc_avctx, &mut pkt, &f, &mut got), 0);
        let mut dec_avctx = open_decoder_ctx();
        let mut trusted = pkt;
        trusted.flags |= pkt_flag::TRUSTED;
        let mut out = AVFrame::new();
        let mut got = 0;
        assert_eq!(wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &trusted), 0);
        assert_eq!(out.nb_samples, 8);
        assert_eq!(out.ch_layout, f.ch_layout);
        assert_eq!(out.plane(0), f.plane(0));
        assert_eq!(out.plane(1), f.plane(1));
    }

    #[test]
    fn extended_channel_layout_roundtrip() {
        // 9-channel custom layout exercises extended_buf / extended_data.
        let mut f = AVFrame::new();
        f.nb_samples = 4;
        f.format = rustmpeg_util::AV_SAMPLE_FMT_U8P;
        f.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_CUSTOM,
            nb_channels: 9,
            mask: 0,
            map: (0..9)
                .map(|i| AVChannelCustom { id: i, name: format!("ch{i}") })
                .collect(),
        };
        for i in 0..9 {
            let data = vec![i as u8; 4];
            if i < AV_NUM_DATA_POINTERS {
                f.buf[i] = Some(AVBuffer::from_bytes(&data));
            } else {
                f.extended_buf.push(AVBuffer::from_bytes(&data));
                f.extended_data_offset.push(0);
            }
        }
        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut enc_avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        assert_eq!(wrapped_avframe_encode(&mut enc_avctx, &mut pkt, &f, &mut got), 0);
        let mut dec_avctx = open_decoder_ctx();
        let mut trusted = pkt;
        trusted.flags |= pkt_flag::TRUSTED;
        let mut out = AVFrame::new();
        let mut got = 0;
        assert_eq!(wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &trusted), 0);
        assert_eq!(out.ch_layout.order, AV_CHANNEL_ORDER_CUSTOM);
        assert_eq!(out.ch_layout.nb_channels, 9);
        assert_eq!(out.ch_layout.map.len(), 9);
        for i in 0..9 {
            assert_eq!(out.plane(i), f.plane(i), "plane {i}");
        }
    }

    #[test]
    fn single_buffer_video_layout_roundtrip() {
        // The canonical frame.c video layout: one buf[0], planes at offsets.
        let mut f = AVFrame::new();
        f.width = 8;
        f.height = 8;
        f.format = AV_PIX_FMT_YUV420P;
        let data = vec![0x5Au8; 64 + 16 + 16];
        f.buf[0] = Some(AVBuffer::from_bytes(&data));
        f.data_offset[0] = 0;
        f.data_offset[1] = 64;
        f.data_offset[2] = 80;
        f.linesize[0] = 8;
        f.linesize[1] = 4;
        f.linesize[2] = 4;

        let mut pkt = av_packet_alloc();
        let mut got = 0;
        let mut enc_avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
        assert_eq!(wrapped_avframe_encode(&mut enc_avctx, &mut pkt, &f, &mut got), 0);
        let mut dec_avctx = open_decoder_ctx();
        let mut trusted = pkt;
        trusted.flags |= pkt_flag::TRUSTED;
        let mut out = AVFrame::new();
        let mut got = 0;
        assert_eq!(wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &trusted), 0);
        assert_eq!(out.buf[0].as_ref().unwrap().as_slice(), f.buf[0].as_ref().unwrap().as_slice());
        assert_eq!(out.data_offset[0], 0);
        assert_eq!(out.data_offset[1], 64);
        assert_eq!(out.data_offset[2], 80);
        for i in 0..3 {
            assert_eq!(out.plane(i), f.plane(i), "plane {i}");
        }
    }
}
