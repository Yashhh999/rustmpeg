//! Creative Voice (VOC) demuxer & muxer - port of `libavformat/voc.c`,
//! `voc_packet.c` (`ff_voc_get_packet`), `vocdec.c` (`voc_probe`,
//! `voc_read_header`, `voc_read_packet`, `voc_read_seek`) and `vocenc.c`
//! (`voc_write_header`, `voc_write_packet`, `voc_write_trailer`).
//!
//! Scope notes (all upstream behaviour, faithfully preserved):
//! - The demuxer header only validates `header_size - 22 == 4` (else
//!   `AVERROR(ENOSYS)`); the 20-byte magic is skipped without re-checking
//!   (probing already matched it).
//! - Streams are created lazily: `voc_read_header` produces no `AVStream`,
//!   the first `read_packet` call does (upstream `AVFMTCTX_NOHEADER`).
//! - Packetization is capped at 2048 bytes (`max_size` is always 0 here and
//!   only ever decreases), splitting both at block boundaries and inside
//!   large sound-data blocks.
//! - Block types 3 (silence), 4 (marker), 5 (ASCII), 6/7 (repetition) are
//!   skipped. Upstream exposes no metadata for text blocks, so neither do we.
//! - Block 8 (extended) only records the sample rate and channel count; its
//!   codec byte is ignored (the following block 1's codec byte wins).
//! - A block length field of 0 means "rest of the file" (seekable input
//!   assumed; this port's `AvioRead` has no seekable flag).
//! - Sample timestamps use `time_base = 1/sample_rate`. When the packet
//!   duration cannot be derived (`av_get_audio_frame_duration2` returns 0,
//!   e.g. ADPCM SBPRO), upstream sets `pts` to `AV_NOPTS_VALUE` after the
//!   first packet - kept as-is.
//! - `AVFormatContext.audio_code_id` has no home in the shared context;
//!   [`VocDemuxer::audio_codec_id`] (default `AV_CODEC_ID_NONE`) is the
//!   stand-in. With an unknown codec tag it decides between upstream's
//!   `AVERROR(EINVAL)` (none) and the warning that lets the packet through
//!   (the caller's `force_codec_ids()` then fills the codec).
//! - `st.duration` / `ctx.duration` are left at `AV_NOPTS_VALUE`: upstream's
//!   VOC demuxer never sets them. ffprobe's numeric stream duration comes
//!   from `avformat_find_stream_info`'s bitrate estimate, which is outside
//!   this crate.
//! - Seeks use the `AVIndexEntry` analogue built by `ff_voc_get_packet`
//!   (one entry per packet read, keyed by the pts at read time).
//!   [`VocDemuxer::read_seek_flags`] mirrors `voc_read_seek` exactly and
//!   returns -1 where upstream defers to `seek_frame_generic`; the trait only
//!   carries `by_bytes`, so it exposes the raw `flags` word of upstream's
//!   `read_seek` callback (`AVSEEK_FLAG_BACKWARD` selects the last index
//!   entry at or before the requested timestamp instead of the first one at
//!   or after it). The full `av_seek_frame`/`avformat_seek_file` flow -
//!   including the `seek_frame_generic` fallback from the literal
//!   `libavformat/seek.c` port - is [`VocDemuxer::read_seek_frame`],
//!   [`VocDemuxer::read_seek_file`] and [`VocDemuxer::read_seek_time`] (the
//!   exact call ffprobe's `-read_intervals` makes); see the `seek` module.
//! - `avpriv_set_pts_info(st, 64, 1, sample_rate)` reduces the time base
//!   with `av_reduce(..., INT_MAX)` and also sets `st.pts_wrap_bits = 64`;
//!   the demuxer mirrors that next to every `time_base` assignment (an
//!   invalid rate is ignored, as upstream does). Streams start with
//!   `avformat_new_stream`'s default `1/90000` time base and wrap bits 33.
//! - `st.start_time` is set to 0 when the lazily-created stream appears
//!   (`avformat_find_stream_info` would derive the same from packet 0).
//! - The muxer writes no patch/sample-count fields: upstream `vocenc.c`
//!   writes every block length inline and only terminates with a 0 byte in
//!   `voc_write_trailer`. Codec tags follow `init_muxer()`
//!   (`libavformat/mux.c`): a caller-provided tag is kept when
//!   `validate_codec_tag()` accepts it (and `AVERROR_INVALIDDATA` is
//!   returned otherwise), while a zero tag is resolved from the codec id
//!   through the VOC tag list.
//! - The muxer's rate/channel arithmetic is the C `int` expression of
//!   `vocenc.c`, wrapping exactly like two's complement `int` on overflow
//!   (e.g. a sample rate of `INT_MAX` with stereo input wraps the block 8
//!   divisor word to `0x1FFF`); the 16-bit/8-bit fields truncate like
//!   `avio_wl16`/`avio_w8`.
//! - Defensive deviation: upstream `vocenc.c` would divide by zero (SIGFPE)
//!   when `sample_rate * channels == 0` for the extended block or
//!   `sample_rate == 0` for the voice block; this port returns
//!   `AVERROR(EINVAL)` instead. Negative rates are *not* rejected - they
//!   take the same wrapping `int` arithmetic as upstream.
//!
//! ## Port audit (`FFmpeg` release/9.1)
//!
//! Every function of the four VOC files is accounted for:
//!
//! | Upstream (file) | Here | Status |
//! | --- | --- | --- |
//! | `ff_voc_codec_tags` (voc.c) | [`VOC_CODEC_TAGS`] | ported (data) |
//! | `ff_voc_magic` (voc.c) | [`VOC_MAGIC`] | ported (data) |
//! | `ff_voc_codec_tags_list` (voc.c) | [`VOC_CODEC_TAGS`] | not modelled: registration-time array, no runtime behaviour |
//! | `ff_voc_get_packet` (`voc_packet.c`) | `VocDemuxer::get_packet` | ported |
//! | `voc_probe` (vocdec.c) | [`VocDemuxer::probe_bytes`] | ported |
//! | `voc_read_header` (vocdec.c) | `VocDemuxer::read_header` | ported |
//! | `voc_read_packet` (vocdec.c) | `VocDemuxer::read_packet` | ported |
//! | `voc_read_seek` (vocdec.c) | [`VocDemuxer::read_seek_flags`], `VocDemuxer::read_seek` | ported |
//! | `voc_write_header` (vocenc.c) | `VocMuxer::write_header` | ported |
//! | `voc_write_packet` (vocenc.c) | `VocMuxer::write_packet` | ported |
//! | `voc_write_trailer` (vocenc.c) | `VocMuxer::write_trailer` | ported |
//!
//! Helpers those files call, ported in full or specialised to what VOC can
//! reach:
//!
//! | Upstream | Here |
//! | --- | --- |
//! | `av_get_packet`/`append_packet_chunked` (utils.c) | `av_get_packet` |
//! | `av_add_index_entry`/`ff_add_index_entry` (seek.c) | `VocDemuxer::add_index_entry` |
//! | `ff_index_search_timestamp` (seek.c) | [`VocDemuxer::index_search_timestamp`] |
//! | `avpriv_set_pts_info` (avformat.c) | `pts_info_time_base` and its two call sites |
//! | `av_seek_frame`, `avformat_seek_file`, `seek_frame_generic`, `ff_read_frame_flush` (seek.c) | `seek` module (over `rustmpeg_format_core::seek`) |
//! | `validate_codec_tag` (mux.c) | [`validate_codec_tag_strict`] |
//! | `av_get_bits_per_sample`, `av_get_exact_bits_per_sample`, `av_get_audio_frame_duration2` (libavcodec) | [`av_get_bits_per_sample`], [`audio_frame_duration`] |
//!
//! Audit notes on the specialised helpers:
//! - `av_get_packet` reads in one loop instead of `append_packet_chunked`'s
//!   `SANE_CHUNK_SIZE` growth loop (same payload for VOC's bounded sizes),
//!   keeps a partial payload when `avio_read` fails after some bytes, and
//!   flags a short read `CORRUPT` only when the packet is non-empty
//!   (`av_packet_unref` clears the flag on an empty packet).
//! - `av_add_index_entry` relies on VOC entries always being keyframes with
//!   `min_distance = 0`, so `ff_wrap_timestamp`/`is_relative` are no-ops
//!   (timestamps start at 0, `pts_wrap_bits` is 64 after the first block) and
//!   only the allocation-failure paths are not modelled.
//! - `ff_index_search_timestamp`'s discard / non-keyframe loops are omitted:
//!   every VOC entry is `AVINDEX_KEYFRAME` without `AVINDEX_DISCARD_FRAME`.
//! - `avpriv_set_pts_info` uses the literal `av_reduce(..., INT_MAX)`; of the
//!   fields it writes, the shared `AVStream` has `time_base` and
//!   `pts_wrap_bits` (the decoder's `pkt_timebase` is outside this crate).
//!   Stream creation mirrors `avformat_new_stream`'s default
//!   `avpriv_set_pts_info(st, 33, 1, 90000)`.
//! - `voc_read_header`'s `AVFMTCTX_NOHEADER` is modelled by lazy stream
//!   creation (the shared context has no `ctx_flags`); `s->audio_codec_id`
//!   and `s->strict_std_compliance` are the crate's
//!   [`VocDemuxer::audio_codec_id`] and [`VocMuxer::strict_std_compliance`].
//! - `pkt.duration`, the `KEY` flag and `st.start_time` model the
//!   `compute_pkt_fields`/`avformat_find_stream_info` steps that run after the
//!   demuxer in C.
//! - The muxer does not model `init_muxer`'s `sample_rate <= 0` rejection
//!   (the C rate arithmetic stays reachable for tests); `write_packet`
//!   returns `AVERROR(EINVAL)` exactly where C would divide by zero.

#![forbid(unsafe_code)]

mod seek;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_CT, AV_CODEC_ID_ADPCM_SBPRO_2, AV_CODEC_ID_ADPCM_SBPRO_3,
    AV_CODEC_ID_ADPCM_SBPRO_4, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_MULAW,
    AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_U8,
    AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE, AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::intreadwrite::{av_rl16, av_rl24, av_rl32, av_wl16, av_wl24, av_wl32};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    av_reduce, pkt_flag,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `ff_voc_magic` without the trailing NUL (`sizeof(ff_voc_magic) - 1`).
pub const VOC_MAGIC: &[u8] = b"Creative Voice File\x1a";

/// Header size the demuxer expects (`voc_read_header`: `header_size - 22 == 4`).
pub const VOC_HEADER_SIZE: u16 = 26;

/// Version written by the muxer (`vocenc.c`: `version = 0x0114`).
pub const VOC_VERSION: u16 = 0x0114;

/// `voc.h` `VocType` block ids.
pub mod voc_type {
    pub const EOF: u8 = 0x00;
    pub const VOICE_DATA: u8 = 0x01;
    pub const VOICE_DATA_CONT: u8 = 0x02;
    pub const SILENCE: u8 = 0x03;
    pub const MARKER: u8 = 0x04;
    pub const ASCII: u8 = 0x05;
    pub const REPETITION_START: u8 = 0x06;
    pub const REPETITION_END: u8 = 0x07;
    pub const EXTENDED: u8 = 0x08;
    pub const NEW_VOICE_DATA: u8 = 0x09;
}

/// `ff_voc_codec_tags` (upstream order; terminated by `AV_CODEC_ID_NONE`).
pub const VOC_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_U8, 0x00),
    (AV_CODEC_ID_ADPCM_SBPRO_4, 0x01),
    (AV_CODEC_ID_ADPCM_SBPRO_3, 0x02),
    (AV_CODEC_ID_ADPCM_SBPRO_2, 0x03),
    (AV_CODEC_ID_PCM_S16LE, 0x04),
    (AV_CODEC_ID_PCM_ALAW, 0x06),
    (AV_CODEC_ID_PCM_MULAW, 0x07),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id(ff_voc_codec_tags, tag)`.
#[must_use]
pub fn voc_codec_get_id(tag: u32) -> i32 {
    for &(codec_id, t) in VOC_CODEC_TAGS {
        if codec_id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return codec_id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(ff_voc_codec_tags, codec_id)`.
#[must_use]
pub fn voc_codec_get_tag(codec_id: i32) -> u32 {
    for &(id, tag) in VOC_CODEC_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == codec_id {
            return tag;
        }
    }
    0
}

/// `av_toupper` for one byte of a fourcc (ASCII letters only).
fn av_toupper(c: u32) -> u32 {
    if (u32::from(b'a')..=u32::from(b'z')).contains(&c) {
        c - u32::from(b'a') + u32::from(b'A')
    } else {
        c
    }
}

/// `ff_toupper4` (`libavformat/internal.h`): uppercase each fourcc byte.
#[must_use]
pub fn ff_toupper4(x: u32) -> u32 {
    av_toupper(x & 0xFF)
        | (av_toupper((x >> 8) & 0xFF) << 8)
        | (av_toupper((x >> 16) & 0xFF) << 16)
        | (av_toupper((x >> 24) & 0xFF) << 24)
}

/// `FF_COMPLIANCE_NORMAL` (`libavcodec/defs.h`), typed like the C `int`.
pub const FF_COMPLIANCE_NORMAL: i32 = 0;

/// `FF_COMPLIANCE_UNOFFICIAL` (`libavcodec/defs.h`).
pub const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;

/// `FF_COMPLIANCE_EXPERIMENTAL` (`libavcodec/defs.h`).
pub const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

/// `validate_codec_tag()` (`libavformat/mux.c`) restricted to the single VOC
/// tag list. Returns `true` when the tag may be used.
///
/// Rules: tag + id in the table -> OK; tag in the table with another id ->
/// fail; id in the table with another tag -> fail when
/// `strict_std_compliance >= FF_COMPLIANCE_NORMAL`, OK below it
/// (`-strict unofficial` / `-strict experimental`); neither in the table ->
/// OK.
#[must_use]
pub fn validate_codec_tag_strict(
    codec_id: i32,
    codec_tag: u32,
    strict_std_compliance: i32,
) -> bool {
    let uppercase_tag = ff_toupper4(codec_tag);
    let mut id = AV_CODEC_ID_NONE;
    let mut tag: i64 = -1;
    for &(cid, t) in VOC_CODEC_TAGS {
        if cid == AV_CODEC_ID_NONE {
            break;
        }
        if ff_toupper4(t) == uppercase_tag {
            id = cid;
            if cid == codec_id {
                return true;
            }
        }
        if cid == codec_id {
            tag = i64::from(t);
        }
    }
    if id != AV_CODEC_ID_NONE {
        return false;
    }
    // "id is in the table with another tag -> FAIL unless strict is set"
    if tag >= 0 && strict_std_compliance >= FF_COMPLIANCE_NORMAL {
        return false;
    }
    true
}

/// [`validate_codec_tag_strict`] with the default `strict_std_compliance`
/// (`FF_COMPLIANCE_NORMAL`).
#[must_use]
pub fn validate_codec_tag(codec_id: i32, codec_tag: u32) -> bool {
    validate_codec_tag_strict(codec_id, codec_tag, FF_COMPLIANCE_NORMAL)
}

/// `av_get_exact_bits_per_sample` subset for the codecs VOC can carry
/// (libavcodec/utils.c table).
fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_CT => 4,
        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => 16,
        _ => 0,
    }
}

/// `av_get_bits_per_sample` subset (libavcodec/utils.c), used by
/// `ff_voc_get_packet` for block 1. In practice it is called with
/// `par->codec_id == AV_CODEC_ID_NONE` (the codec byte is processed after
/// this assignment), which returns 0 - exactly like upstream.
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_SBPRO_2 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4 => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_get_audio_frame_duration2` restricted to the codecs VOC can carry:
/// exact-bits codecs (PCM u8/s16le/a-law/mu-law, `ADPCM_CT`) divide by
/// `bits*channels`; ADPCM SBPRO has no matching upstream case and returns 0.
#[must_use]
pub fn audio_frame_duration(par: &AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return frame_bytes as i64 * 8 / (i64::from(bps) * i64::from(ch));
    }
    0
}

/// `avpriv_set_pts_info()`'s new time base (`libavformat/avformat.c`):
/// `av_reduce(num, den, INT_MAX)`, `None` when the reduced time base is
/// invalid (upstream logs "Ignoring attempt to set invalid timebase" and
/// returns without touching the stream). Callers assign the result plus their
/// `pts_wrap_bits` to the stream on `Some`.
///
/// VOC calls it with `(pts_wrap_bits, 1, sample_rate)` where `sample_rate` is
/// an `int` passed to the `unsigned` parameter: for a positive rate this is
/// exactly `1/rate`; zero and negative rates reduce to an invalid time base,
/// leaving the stream's default `1/90000` (set at stream creation) intact.
#[must_use]
fn pts_info_time_base(pts_num: u32, pts_den: u32) -> Option<AVRational> {
    let (num, den, _exact) = av_reduce(
        i64::from(pts_num),
        i64::from(pts_den),
        i64::from(i32::MAX),
    );
    if num <= 0 || den <= 0 {
        return None;
    }
    Some(AVRational::new(num, den))
}

// ---------------------------------------------------------------- AVIO glue

/// `avio_r8`: EOF (or a read error) yields 0, like upstream's byte reader.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u16 {
    let b = [avio_r8(io), avio_r8(io)];
    av_rl16(&b)
}

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let b = [avio_r8(io), avio_r8(io), avio_r8(io)];
    av_rl24(&b)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b = [avio_r8(io), avio_r8(io), avio_r8(io), avio_r8(io)];
    av_rl32(&b)
}

/// `avio_skip`: best effort, mirroring upstream callers that ignore errors.
fn avio_skip(io: &mut dyn AvioRead, n: i64) {
    if n <= 0 {
        return;
    }
    let pos = io.avio_tell();
    if io.avio_seek(pos.saturating_add(n), 0).is_err() {
        // Non-seekable fallback: read and discard.
        let mut left = n;
        let mut buf = [0u8; 4096];
        while left > 0 {
            let want = left.min(buf.len() as i64) as usize;
            match io.avio_read(&mut buf[..want]) {
                Ok(0) | Err(_) => break,
                Ok(k) => left -= k as i64,
            }
        }
    }
}

/// `av_get_packet` / `append_packet_chunked` (libavformat/utils.c).
///
/// Returns `(payload, pos, corrupt)`. A short read keeps the partial payload
/// and flags it corrupt; a zero-byte read yields an empty payload (upstream
/// returns 0 with an unref'd packet, which also clears the corrupt flag it
/// set). A read error after some bytes keeps those bytes (`avio_read`
/// reports a partial read as its length); with no bytes at all it is
/// propagated. Negative sizes are `AVERROR(EINVAL)` (`av_grow_packet`).
fn av_get_packet(io: &mut dyn AvioRead, size: i64) -> Result<(Vec<u8>, i64, bool), i32> {
    let pos = io.avio_tell();
    if size < 0 {
        return Err(-22); // AVERROR(EINVAL)
    }
    if size == 0 {
        return Ok((Vec::new(), pos, false));
    }
    let mut buf = vec![0u8; size as usize];
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => {
                if filled == 0 {
                    return Err(e);
                }
                break;
            }
        }
    }
    // append_packet_chunked flags a short read CORRUPT, but av_packet_unref()
    // on an empty packet clears it again.
    let corrupt = filled > 0 && filled < buf.len();
    buf.truncate(filled);
    Ok((buf, pos, corrupt))
}

// ---------------------------------------------------------------- demuxer

/// One `AVIndexEntry` analogue (all VOC entries are keyframes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocIndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub size: i64,
}

/// VOC demuxer state (`VocDecContext` + the stream's index entries).
#[derive(Debug, Default)]
pub struct VocDemuxer {
    remaining_size: i64,
    pts: i64,
    index: Vec<VocIndexEntry>,
    /// `AVFormatContext.data_offset`: position after `read_header`, recorded
    /// by `avformat_open_input` (26 for a valid VOC header).
    data_offset: i64,
    /// `AVFormatContext.audio_codec_id` stand-in (the shared context has no
    /// such field): set by the caller before reading, `AV_CODEC_ID_NONE` by
    /// default. Only consulted by `ff_voc_get_packet` when a codec tag is
    /// unknown to the VOC tag list.
    pub audio_codec_id: i32,
}

impl VocDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `voc_probe`: magic + version/check word consistency. Upstream reads
    /// the probe buffer as if it were zero-padded, reproduced here.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut buf = [0u8; 26];
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        if &buf[..VOC_MAGIC.len()] != VOC_MAGIC {
            return 0;
        }
        let version = av_rl16(&buf[22..]);
        let check = av_rl16(&buf[24..]);
        // C: `~version + 0x1234 != check` in `int` arithmetic. No 16-bit
        // mask: for version > 0x1233 the expression is negative and can
        // never equal the unsigned 16-bit check value.
        let expected = (!i32::from(version)).wrapping_add(0x1234);
        if expected != i32::from(check) {
            return 10;
        }
        AVPROBE_SCORE_MAX
    }

    /// `ff_voc_get_packet` (`libavformat/voc_packet.c`).
    fn get_packet(&mut self, st: &mut AVStream, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let par = &mut st.codecpar;
        let _ = self.add_index_entry(io.avio_tell(), self.pts, self.remaining_size);

        let mut tmp_codec: i32 = -1;
        let mut sample_rate: i32 = 0;
        let mut channels: i32 = 1;
        let mut max_size: i64 = 0;

        while self.remaining_size == 0 {
            if max_size < 4 {
                max_size = 0;
            }
            let block_type = avio_r8(io);
            if block_type == voc_type::EOF {
                return Err(AVERROR_EOF);
            }
            self.remaining_size = i64::from(avio_rl24(io));
            if self.remaining_size == 0 {
                // Length 0 means "up to the end of the file".
                let filesize = io.avio_size();
                if filesize - io.avio_tell() > i64::from(i32::MAX) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.remaining_size = filesize - io.avio_tell();
            }
            max_size -= 4;

            match block_type {
                voc_type::VOICE_DATA => {
                    if self.remaining_size < 2 {
                        self.remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        let rate_byte = avio_r8(io);
                        par.sample_rate = 1_000_000 / (256 - i32::from(rate_byte));
                        if sample_rate != 0 {
                            par.sample_rate = sample_rate;
                        }
                        // avpriv_set_pts_info(st, 64, 1, par->sample_rate):
                        // the rate is an int passed to an unsigned parameter.
                        if let Some(tb) = pts_info_time_base(1, par.sample_rate as u32) {
                            st.time_base = tb;
                            st.pts_wrap_bits = 64;
                        }
                        par.ch_layout.nb_channels = channels;
                        par.bits_per_coded_sample = av_get_bits_per_sample(par.codec_id);
                    } else {
                        avio_r8(io);
                    }
                    tmp_codec = i32::from(avio_r8(io));
                    self.remaining_size -= 2;
                    max_size -= 2;
                    channels = 1;
                }
                voc_type::VOICE_DATA_CONT => {}
                voc_type::EXTENDED => {
                    sample_rate = i32::from(avio_rl16(io));
                    avio_r8(io); // codec, ignored by upstream
                    channels = i32::from(avio_r8(io)) + 1;
                    // int: 256000000 / (channels * (65536 - sample_rate)).
                    // The rate is a u16 (so 65536 - rate is 1..=65536) and
                    // channels is 1..=256: the divisor is 1..=16777216 and
                    // the C division can never trap.
                    sample_rate = 256_000_000 / (channels * (65536 - sample_rate));
                    self.remaining_size = 0;
                    max_size -= 4;
                }
                voc_type::NEW_VOICE_DATA => {
                    if self.remaining_size < 12 {
                        self.remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        par.sample_rate = avio_rl32(io) as i32;
                        // avpriv_set_pts_info(st, 64, 1, par->sample_rate).
                        if let Some(tb) = pts_info_time_base(1, par.sample_rate as u32) {
                            st.time_base = tb;
                            st.pts_wrap_bits = 64;
                        }
                        par.bits_per_coded_sample = i32::from(avio_r8(io));
                        channels = i32::from(avio_r8(io));
                        par.ch_layout.nb_channels = channels;
                    } else {
                        avio_skip(io, 6);
                    }
                    tmp_codec = i32::from(avio_rl16(io));
                    avio_skip(io, 4);
                    self.remaining_size -= 12;
                    max_size -= 12;
                }
                _ => {
                    // Silence / marker / text / repetition: skipped.
                    avio_skip(io, self.remaining_size);
                    max_size -= self.remaining_size;
                    self.remaining_size = 0;
                }
            }
        }

        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if tmp_codec >= 0 {
            let codec = voc_codec_get_id(tmp_codec as u32);
            if par.codec_id == AV_CODEC_ID_NONE {
                par.codec_id = codec;
            } else if par.codec_id != codec {
                // Upstream logs "Ignoring mid-stream change in audio codec".
            }
            if par.codec_id == AV_CODEC_ID_NONE {
                if self.audio_codec_id == AV_CODEC_ID_NONE {
                    // av_log(error, "unknown codec tag") + AVERROR(EINVAL).
                    return Err(-22);
                }
                // av_log(warning, "unknown codec tag"): the packet is still
                // returned; force_codec_ids() in the core then fills the
                // stream codec from AVFormatContext.audio_codec_id.
            }
        }

        par.bit_rate = i64::from(par.sample_rate)
            * i64::from(par.ch_layout.nb_channels)
            * i64::from(par.bits_per_coded_sample);

        if max_size <= 0 {
            max_size = 2048;
        }
        let size = self.remaining_size.min(max_size);
        self.remaining_size -= size;

        // Upstream assigns pkt->dts/pts, then advances voc->pts, even when
        // av_get_packet() fails; only its return value is propagated.
        let pts = self.pts;
        let ret = av_get_packet(io, size);
        let duration = audio_frame_duration(par, size as usize);
        if duration > 0 && self.pts != AV_NOPTS_VALUE {
            self.pts += duration;
        } else {
            self.pts = AV_NOPTS_VALUE;
        }
        let (data, pos, corrupt) = ret?;

        let mut pkt = AVPacket::new(&data);
        pkt.dts = pts;
        pkt.pts = pts;
        pkt.pos = pos;
        pkt.stream_index = st.index;
        pkt.time_base = st.time_base;
        pkt.flags = pkt_flag::KEY;
        if corrupt {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        // compute_pkt_fields fills the packet duration from the codecpar.
        pkt.duration = audio_frame_duration(par, data.len());
        Ok(pkt)
    }

    /// `av_add_index_entry` analogue: entries stay sorted by timestamp;
    /// duplicate timestamps update the existing entry.
    fn add_index_entry(&mut self, pos: i64, timestamp: i64, size: i64) -> i32 {
        if timestamp == AV_NOPTS_VALUE {
            return -22; // AVERROR(EINVAL)
        }
        // C truncates `size` to int before the range check.
        let size32 = size as i32;
        if size32 < 0 || size32 > 0x3FFF_FFFF {
            return -22;
        }
        let size = i64::from(size32);
        match self.index.binary_search_by_key(&timestamp, |e| e.timestamp) {
            Ok(i) => {
                self.index[i].pos = pos;
                self.index[i].size = size;
                i as i32
            }
            Err(i) => {
                self.index.insert(
                    i,
                    VocIndexEntry {
                        pos,
                        timestamp,
                        size,
                    },
                );
                i as i32
            }
        }
    }

    /// `ff_index_search_timestamp` (all entries are keyframes, so the
    /// keyframe filter is a no-op).
    #[must_use]
    pub fn index_search_timestamp(&self, wanted: i64, backward: bool) -> i32 {
        let n = self.index.len() as i64;
        let mut a: i64 = -1;
        let mut b: i64 = n;
        if n > 0 && self.index[(n - 1) as usize].timestamp < wanted {
            a = n - 1;
        }
        while b - a > 1 {
            let m = (a + b) >> 1;
            let ts = self.index[m as usize].timestamp;
            if ts >= wanted {
                b = m;
            }
            if ts <= wanted {
                a = m;
            }
        }
        let m = if backward { a } else { b };
        if m == n { -1 } else { m as i32 }
    }

    /// Index entries accumulated so far (dev/test introspection).
    #[must_use]
    pub fn index_entries(&self) -> &[VocIndexEntry] {
        &self.index
    }
}

impl InputFormat for VocDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "voc"
    }

    fn long_name(&self) -> &'static str {
        "Creative Voice"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 20);
        let header_size = i32::from(avio_rl16(io)) - 22;
        if header_size != 4 {
            return Err(-38); // AVERROR(ENOSYS)
        }
        avio_skip(io, i64::from(header_size));
        self.remaining_size = 0;
        // avformat_open_input(): s->data_offset = avio_tell(pb) after
        // read_header.
        self.data_offset = io.avio_tell();
        ctx.format_name = self.name().to_string();
        ctx.format_long_name = self.long_name().to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if ctx.streams.is_empty() {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            // avformat_new_stream() gives demuxer streams the MPEG-like
            // default time base (avpriv_set_pts_info(st, 33, 1, 90000)); a
            // block with an invalid sample rate leaves it untouched.
            if let Some(tb) = pts_info_time_base(1, 90_000) {
                st.time_base = tb;
                st.pts_wrap_bits = 33;
            }
            // avformat_find_stream_info sets start_time from the first
            // packet; the first VOC packet always has pts 0.
            st.start_time = 0;
        }
        let st = &mut ctx.streams[0];
        self.get_packet(st, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // `voc_read_seek` only sees the flags word; AVSEEK_FLAG_BYTE is
        // handled before read_seek upstream, and the index search ignores it
        // (same precedent as the TTA port's tta_read_seek).
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.read_seek_flags(ctx, io, ts, flags)
    }
}

impl VocDemuxer {
    /// `voc_read_seek` with upstream's raw `flags` word:
    /// `av_index_search_timestamp(st, timestamp, flags)` only reacts to
    /// `AVSEEK_FLAG_BACKWARD` (all VOC index entries are keyframes, so
    /// `AVSEEK_FLAG_ANY` changes nothing): without it the first entry at or
    /// after `ts` is selected, with it the last entry at or before `ts`.
    ///
    /// # Errors
    /// `AVERROR(EINVAL)` when no stream exists yet; `-1` when upstream would
    /// fall back to `seek_frame_generic()` (no entry at or after `ts`, or
    /// the last entry selected).
    pub fn read_seek_flags(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22); // AVERROR(EINVAL)
        }
        let backward = flags & AVSEEK_FLAG_BACKWARD != 0;
        let index = self.index_search_timestamp(ts, backward);
        let n = self.index.len();
        if index >= 0 && (index as usize) < n.saturating_sub(1) {
            let e = self.index[index as usize];
            io.avio_seek(e.pos, 0)?;
            self.pts = e.timestamp;
            self.remaining_size = e.size;
            Ok(())
        } else {
            if n > 0 && self.index[0].timestamp <= ts {
                // Upstream prepares the context for seek_frame_generic().
                let e = self.index[n - 1];
                self.pts = e.timestamp;
                self.remaining_size = e.size;
            }
            Err(-1)
        }
    }
}

// ---------------------------------------------------------------- muxer

/// VOC muxer state (`VocEncContext`).
#[derive(Debug, Default)]
pub struct VocMuxer {
    param_written: bool,
    /// `AVFormatContext.strict_std_compliance` stand-in: 0 =
    /// `FF_COMPLIANCE_NORMAL`, negative values relax `validate_codec_tag`.
    pub strict_std_compliance: i32,
}

impl VocMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn w8(io: &mut dyn AvioWrite, v: u8) -> Result<(), i32> {
        io.avio_write(&[v]).map(|_| ())
    }

    fn wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
        let mut b = [0u8; 2];
        av_wl16(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wl24(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 3];
        av_wl24(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 4];
        av_wl32(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }
}

impl OutputFormat for VocMuxer {
    fn name(&self) -> &'static str {
        "voc"
    }

    fn long_name(&self) -> &'static str {
        "Creative Voice"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.len() != 1 || ctx.streams[0].codecpar.codec_type != AVMEDIA_TYPE_AUDIO {
            return Err(AVERROR_PATCHWELCOME);
        }
        // init_muxer(): keep an acceptable caller tag, otherwise derive it
        // from the VOC tag list.
        let par = &mut ctx.streams[0].codecpar;
        if par.codec_tag != 0 {
            if !validate_codec_tag_strict(
                par.codec_id,
                par.codec_tag,
                self.strict_std_compliance,
            ) {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            par.codec_tag = voc_codec_get_tag(par.codec_id);
        }
        if par.codec_tag == 0 && par.codec_id != AV_CODEC_ID_PCM_U8 {
            return Err(-22); // AVERROR(EINVAL)
        }
        io.avio_write(VOC_MAGIC)?;
        Self::wl16(io, VOC_HEADER_SIZE)?;
        Self::wl16(io, VOC_VERSION)?;
        let check = (!i32::from(VOC_VERSION)).wrapping_add(0x1234) as u16;
        Self::wl16(io, check)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let par = &ctx.streams[0].codecpar;
        let rate = par.sample_rate;
        let channels = par.ch_layout.nb_channels;
        let tag = par.codec_tag;
        let size = pkt.size() as u32;

        if self.param_written {
            Self::w8(io, voc_type::VOICE_DATA_CONT)?;
            Self::wl24(io, size)?;
        } else {
            if tag > 3 {
                Self::w8(io, voc_type::NEW_VOICE_DATA)?;
                Self::wl24(io, size.wrapping_add(12))?;
                Self::wl32(io, rate as u32)?;
                Self::w8(io, par.bits_per_coded_sample as u8)?;
                Self::w8(io, channels as u8)?;
                Self::wl16(io, tag as u16)?;
                Self::wl32(io, 0)?;
            } else {
                if channels > 1 {
                    // C int arithmetic: par->sample_rate * nb_channels.
                    let rate_ch = rate.wrapping_mul(channels);
                    if rate_ch == 0 {
                        return Err(-22); // upstream would divide by zero
                    }
                    // (256000000 + rate_ch / 2) / rate_ch, wrapping like int.
                    let divisor = 256_000_000i32.wrapping_add(rate_ch / 2) / rate_ch;
                    Self::w8(io, voc_type::EXTENDED)?;
                    Self::wl24(io, 4)?;
                    Self::wl16(io, 65536i32.wrapping_sub(divisor) as u16)?;
                    Self::w8(io, tag as u8)?;
                    Self::w8(io, channels.wrapping_sub(1) as u8)?;
                }
                if rate == 0 {
                    return Err(-22); // upstream would divide by zero
                }
                // 256 - (1000000 + sample_rate / 2) / sample_rate.
                let divisor = 1_000_000i32.wrapping_add(rate / 2) / rate;
                Self::w8(io, voc_type::VOICE_DATA)?;
                Self::wl24(io, size.wrapping_add(2))?;
                Self::w8(io, 256i32.wrapping_sub(divisor) as u8)?;
                Self::w8(io, tag as u8)?;
            }
            self.param_written = true;
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_write(&[voc_type::EOF])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF};

    fn header_bytes() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(VOC_MAGIC);
        v.extend_from_slice(&VOC_HEADER_SIZE.to_le_bytes());
        v.extend_from_slice(&VOC_VERSION.to_le_bytes());
        v.extend_from_slice(&0x111Fu16.to_le_bytes());
        v
    }

    #[test]
    fn probe_scores() {
        let h = header_bytes();
        assert_eq!(VocDemuxer::probe_bytes(&h), AVPROBE_SCORE_MAX);
        // Wrong check word -> 10 (still positive, like upstream).
        let mut bad = h.clone();
        bad[24] ^= 0xFF;
        assert_eq!(VocDemuxer::probe_bytes(&bad), 10);
        // Wrong magic -> 0.
        let mut nomagic = h.clone();
        nomagic[0] = b'X';
        assert_eq!(VocDemuxer::probe_bytes(&nomagic), 0);
        // Zero padding for short probe buffers, like AVProbeData.
        assert_eq!(VocDemuxer::probe_bytes(&h[..20]), 10);
        assert_eq!(VocDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn probe_uses_c_int_arithmetic() {
        // C compares `~version + 0x1234` (int) with the 16-bit check word:
        // it can only match while the expression is non-negative.
        let with = |version: u16, check: u16| {
            let mut h = header_bytes();
            h[22..24].copy_from_slice(&version.to_le_bytes());
            h[24..26].copy_from_slice(&check.to_le_bytes());
            VocDemuxer::probe_bytes(&h)
        };
        // 0x1233 is the last version with a non-negative expression (0).
        assert_eq!(with(0x1233, 0), AVPROBE_SCORE_MAX);
        // 0x1234 -> -1: the low 16 bits are 0xFFFF but the int is negative.
        assert_eq!(with(0x1234, 0xFFFF), 10);
        // 0xFFFF -> -60876, whose low 16 bits are 0x1234: no match in C.
        assert_eq!(with(0xFFFF, 0x1234), 10);
        assert_eq!(with(0x0114, 0x111F), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn pts_info_time_base_reduction() {
        assert_eq!(pts_info_time_base(1, 8000), Some(AVRational::new(1, 8000)));
        assert_eq!(
            pts_info_time_base(1, i32::MAX as u32),
            Some(AVRational::new(1, i32::MAX))
        );
        // 0 and -1 reduce to an invalid time base (0/1), -2^31 to 1/INT_MAX.
        assert_eq!(pts_info_time_base(1, 0), None);
        assert_eq!(pts_info_time_base(1, u32::MAX), None);
        assert_eq!(
            pts_info_time_base(1, 0x8000_0000),
            Some(AVRational::new(1, i32::MAX))
        );
    }

    #[test]
    fn codec_tags_roundtrip() {
        assert_eq!(voc_codec_get_id(0x00), AV_CODEC_ID_PCM_U8);
        assert_eq!(voc_codec_get_id(0x04), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(voc_codec_get_id(0x0200), AV_CODEC_ID_ADPCM_CT);
        assert_eq!(voc_codec_get_id(0x05), AV_CODEC_ID_NONE);
        assert_eq!(voc_codec_get_tag(AV_CODEC_ID_PCM_ALAW), 0x06);
        assert_eq!(voc_codec_get_tag(AV_CODEC_ID_ADPCM_SBPRO_2), 0x03);
        assert_eq!(voc_codec_get_tag(AV_CODEC_ID_PCM_S8), 0);
    }

    #[test]
    fn header_size_check() {
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&header_bytes());
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(ctx.streams.is_empty());
        assert_eq!(AvioRead::avio_tell(&mut io), 26);

        let mut bad = header_bytes();
        bad[20..22].copy_from_slice(&24u16.to_le_bytes());
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&bad);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), -38);
    }

    #[test]
    fn block1_packet_and_eof() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 0]);
        f.extend_from_slice(&[1, 2, 3, 4]);
        f.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 4);
        assert_eq!(p.pos, 32);
        assert_eq!(p.flags & pkt_flag::KEY, pkt_flag::KEY);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        // Block-1 path calls av_get_bits_per_sample(AV_CODEC_ID_NONE) -> 0.
        assert_eq!(st.codecpar.bits_per_coded_sample, 0);
        assert_eq!(st.codecpar.bit_rate, 0);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        assert_eq!(st.start_time, 0);
        assert_eq!(st.duration, AV_NOPTS_VALUE);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        // The EOF attempt still added an index entry (upstream does).
        assert_eq!(d.index_entries().len(), 2);
        assert_eq!(d.index_entries()[1].timestamp, 4);
    }

    #[test]
    fn adpcm_sets_nopts_after_first_packet() {
        let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_SBPRO_4);
        assert_eq!(audio_frame_duration(&par, 2048), 0);
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 1]);
        f.extend_from_slice(&[0u8; 9]);
        f.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 0);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_ADPCM_SBPRO_4);
        // pts becomes AV_NOPTS_VALUE; the next index insertion is rejected,
        // but the packet itself has pts NOPTS.
        // (9 bytes fit in one block; force a second packet via a continuation.)
        let mut f2 = header_bytes();
        f2.extend_from_slice(&[voc_type::VOICE_DATA, 2, 8, 0, 131, 1]);
        f2.extend_from_slice(&[0u8; 2048]);
        f2.extend_from_slice(&[voc_type::VOICE_DATA_CONT, 4, 0, 0]);
        f2.extend_from_slice(&[0u8; 4]);
        f2.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f2);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.data().len(), 2048);
        let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.pts, AV_NOPTS_VALUE);
        assert_eq!(p2.data().len(), 4);
    }

    #[test]
    fn invalid_block_lengths() {
        // Block 1 declaring less than its 2-byte rate/codec header.
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 1, 0, 0, 131]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Block 9 declaring less than its 12-byte header.
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::NEW_VOICE_DATA, 4, 0, 0, 1, 2, 3, 4]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // A continuation block before any sound data leaves sample_rate 0.
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA_CONT, 4, 0, 0, 1, 2, 3, 4]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Unknown codec tag -> AVERROR(EINVAL) (no codec configured).
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 5]);
        f.extend_from_slice(&[0u8; 4]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn block9_invalid_sample_rates() {
        // ffprobe 9.1 warnings for these files: "Ignoring attempt to set
        // invalid timebase 0/1" for 0 and 0xFFFFFFFF, none for 0x80000000
        // (av_reduce(1, 2^31) = 1/INT_MAX). The demuxer then fails with
        // AVERROR_INVALIDDATA ("Invalid sample rate").
        for (rate, tb) in [
            (0u32, AVRational::new(1, 90_000)),
            (0xFFFF_FFFF, AVRational::new(1, 90_000)),
            (0x8000_0000, AVRational::new(1, i32::MAX)),
        ] {
            // One payload byte after the 12-byte header: remaining_size must
            // stay nonzero so the loop reaches the sample-rate check (a
            // header-only block would continue and hit EOF first).
            let mut f = header_bytes();
            f.extend_from_slice(&[voc_type::NEW_VOICE_DATA, 13, 0, 0]);
            f.extend_from_slice(&rate.to_le_bytes());
            f.extend_from_slice(&[8, 1, 4, 0, 0, 0, 0, 0, 0]);
            let mut d = VocDemuxer::new();
            let mut ctx = AVFormatContext::new("t.voc");
            let mut io = MemoryIo::from_slice(&f);
            d.read_header(&mut ctx, &mut io).unwrap();
            assert_eq!(
                d.read_packet(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA,
                "{rate:#x}"
            );
            assert_eq!(ctx.streams[0].time_base, tb, "{rate:#x}");
        }
    }

    /// Memory IO whose `avio_read` delivers the bytes before `fail_at` and
    /// then fails once (a protocol error in the middle of a buffered read);
    /// after the error it behaves like EOF.
    struct FailingIo {
        data: Vec<u8>,
        pos: usize,
        fail_at: usize,
        failed: bool,
    }

    impl FailingIo {
        fn new(data: Vec<u8>, fail_at: usize) -> Self {
            Self {
                data,
                pos: 0,
                fail_at,
                failed: false,
            }
        }
    }

    impl AvioRead for FailingIo {
        fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            if self.pos >= self.fail_at {
                if !self.failed {
                    self.failed = true;
                    return Err(-5); // EIO
                }
                return Ok(0);
            }
            let n = buf
                .len()
                .min(self.fail_at - self.pos)
                .min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.avio_read(buf)
        }

        fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
            let base = match whence {
                0 => 0,
                1 => self.pos as i64,
                2 => self.data.len() as i64,
                _ => return Err(-22),
            };
            let target = base + offset;
            if target < 0 {
                return Err(-22);
            }
            self.pos = target as usize;
            Ok(target)
        }

        fn avio_tell(&mut self) -> i64 {
            self.pos as i64
        }

        fn avio_size(&self) -> i64 {
            self.data.len() as i64
        }

        fn avio_eof(&self) -> bool {
            self.pos >= self.data.len()
        }
    }

    /// A read error after some payload bytes keeps the partial payload
    /// (`avio_read` reports a partial read as its length) and flags it
    /// corrupt; the pts still advances by the requested size.
    #[test]
    fn read_error_keeps_partial_payload() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 10, 0, 0, 131, 0]);
        f.extend_from_slice(&[7u8; 10]);
        f.push(voc_type::EOF);
        // Fail after 4 payload bytes (header 26 + block header 4 + 2 + 4).
        let mut io = FailingIo::new(f, 36);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[7u8; 4]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 4);
        assert_eq!(p.flags, pkt_flag::KEY | pkt_flag::CORRUPT);
        // The next read indexes the advanced pts (the requested 8 payload
        // bytes) and hits EOF.
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        let ts: Vec<i64> = d.index_entries().iter().map(|e| e.timestamp).collect();
        assert_eq!(ts, vec![0, 8]);
    }

    /// No payload byte at all: the IO error is propagated, but voc->pts is
    /// still advanced by the requested size before returning, like upstream.
    #[test]
    fn read_error_still_advances_pts() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 10, 0, 0, 131, 0]);
        f.extend_from_slice(&[0u8; 10]);
        let mut io = FailingIo::new(f, 32);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -5);
        // The next read's index entry is keyed by the advanced pts.
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        let ts: Vec<i64> = d.index_entries().iter().map(|e| e.timestamp).collect();
        assert_eq!(ts, vec![0, 8]);
    }

    #[test]
    fn mid_stream_codec_change_is_ignored() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 4]); // pcm_s16le
        f.extend_from_slice(&[0u8; 4]);
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 0]); // pcm_u8
        f.extend_from_slice(&[0u8; 4]);
        f.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        d.read_packet(&mut ctx, &mut io).unwrap();
        d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    }

    #[test]
    fn mux_header_and_blocks() {
        let mut mux = VocMuxer::new();
        let mut ctx = AVFormatContext::new("o.voc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.bits_per_coded_sample = 16;
        }
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 4]))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[1u8; 2]))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let b = io.into_bytes();
        assert_eq!(&b[..20], VOC_MAGIC);
        assert_eq!(u16::from_le_bytes([b[20], b[21]]), 26);
        assert_eq!(&b[26..30], &[voc_type::NEW_VOICE_DATA, 16, 0, 0]);
        assert_eq!(u32::from_le_bytes([b[30], b[31], b[32], b[33]]), 8000);
        assert_eq!(b[34], 16); // bits
        assert_eq!(b[35], 1); // channels
        assert_eq!(u16::from_le_bytes([b[36], b[37]]), 4); // tag s16le
        assert_eq!(&b[38..42], &[0, 0, 0, 0]);
        assert_eq!(&b[42..46], &[0u8; 4]);
        assert_eq!(&b[46..50], &[voc_type::VOICE_DATA_CONT, 2, 0, 0]);
        assert_eq!(&b[50..52], &[1, 1]);
        assert_eq!(b[52], voc_type::EOF);
    }

    #[test]
    fn mux_rejects_unlisted_codec() {
        let mut mux = VocMuxer::new();
        let mut ctx = AVFormatContext::new("o.voc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S8);
        }
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn mux_u8_stereo_extended_block() {
        let mut mux = VocMuxer::new();
        let mut ctx = AVFormatContext::new("o.voc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8);
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 2;
        }
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 8]))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let b = io.into_bytes();
        // Block 8: rate word 0xC180 for 8000 Hz stereo.
        assert_eq!(&b[26..30], &[voc_type::EXTENDED, 4, 0, 0]);
        assert_eq!(u16::from_le_bytes([b[30], b[31]]), 0xC180);
        assert_eq!(&b[32..36], &[0, 1, voc_type::VOICE_DATA, 10]);
        assert_eq!(&b[38..40], &[131, 0]);
    }

    #[test]
    fn strict_compliance_tag_rules() {
        // id in the table with another tag: rejected at normal or stricter,
        // accepted below normal (`-strict unofficial` / `-strict experimental`).
        assert!(!validate_codec_tag_strict(
            AV_CODEC_ID_PCM_U8,
            0x1234,
            FF_COMPLIANCE_NORMAL
        ));
        assert!(!validate_codec_tag_strict(AV_CODEC_ID_PCM_U8, 0x1234, 1));
        assert!(validate_codec_tag_strict(
            AV_CODEC_ID_PCM_U8,
            0x1234,
            FF_COMPLIANCE_UNOFFICIAL
        ));
        assert!(validate_codec_tag_strict(
            AV_CODEC_ID_PCM_U8,
            0x1234,
            FF_COMPLIANCE_EXPERIMENTAL
        ));
        // tag in the table with another id: always rejected.
        for strict in [
            FF_COMPLIANCE_EXPERIMENTAL,
            FF_COMPLIANCE_UNOFFICIAL,
            FF_COMPLIANCE_NORMAL,
            1,
        ] {
            assert!(!validate_codec_tag_strict(
                AV_CODEC_ID_PCM_S16LE,
                0x06,
                strict
            ));
        }
        // unknown tag for a known id: rejected at normal, accepted below it.
        assert!(!validate_codec_tag_strict(
            AV_CODEC_ID_PCM_S16LE,
            0x05,
            FF_COMPLIANCE_NORMAL
        ));
        assert!(validate_codec_tag_strict(
            AV_CODEC_ID_PCM_S16LE,
            0x05,
            FF_COMPLIANCE_UNOFFICIAL
        ));
        // Neither in the table: always accepted.
        for strict in [
            FF_COMPLIANCE_EXPERIMENTAL,
            FF_COMPLIANCE_UNOFFICIAL,
            FF_COMPLIANCE_NORMAL,
            1,
        ] {
            assert!(validate_codec_tag_strict(
                AV_CODEC_ID_PCM_S8,
                0x1234,
                strict
            ));
        }
    }

    fn tagged_u8_ctx() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("o.voc");
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8);
        st.codecpar.codec_tag = 0x1234;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout.nb_channels = 1;
        ctx
    }

    #[test]
    fn mux_strict_compliance_accepts_mismatched_tag() {
        let mut ctx = tagged_u8_ctx();
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            VocMuxer::new().write_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let mut ctx = tagged_u8_ctx();
        let mut io = MemoryIo::new_writable();
        let mut mux = VocMuxer::new();
        mux.strict_std_compliance = FF_COMPLIANCE_UNOFFICIAL;
        mux.write_header(&mut ctx, &mut io).unwrap();
    }

    #[test]
    fn unknown_tag_falls_back_to_audio_codec_id() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 5]);
        f.extend_from_slice(&[1, 2, 3, 4]);
        f.push(voc_type::EOF);

        // Default audio_codec_id (AV_CODEC_ID_NONE): EINVAL on the read that
        // sees the tag; the payload is returned by the following read.
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -22);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);

        // Caller-provided codec: the unknown tag is only a warning.
        let mut d = VocDemuxer::new();
        d.audio_codec_id = AV_CODEC_ID_PCM_U8;
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        // ff_voc_get_packet leaves the codec unset; the core's
        // force_codec_ids() applies audio_codec_id after the read.
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
    }
}
