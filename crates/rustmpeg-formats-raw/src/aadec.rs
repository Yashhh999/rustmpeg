//! Audible AA demuxer — literal port of `libavformat/aadec.c` (FFmpeg
//! release/9.1).
//!
//! Audible `.aa` is a big-endian, TEA-encrypted audio container:
//!
//! ```text
//! 0x00 u32be file size                       (ignored)
//! 0x04 u32be magic 0x57907536                (probe only)
//! 0x08 u32be TOC size                        (2..=16)
//! 0x0C u32be unidentified
//! 0x10 TOC[size]: { u32be index, u32be offset, u32be size }
//! ..   24 bytes header termination block     (ignored)
//! ..   u32be dictionary pair count           (<= 128)
//! pairs: u8 unidentified, u32be nkey, u32be nval, key bytes, val bytes
//!        (NUL-terminated C strings; nkey/nval include the NUL)
//! ```
//!
//! Dictionary keys: `codec` (`mp332` / `acelp16` / `acelp85`),
//! `HeaderSeed` (decimal `atoi`), `HeaderKey` (four space-separated `%u`
//! words, `sscanf("%u%u%u%u")`), everything else becomes metadata.
//!
//! The file key is derived by TEA-encrypting (16 rounds, ECB) the six
//! big-endian words `HeaderSeed + 0 .. HeaderSeed + 5` with the fixed
//! 16-byte `aa_fixed_key` AVOption, then XOR-ing `buf[2..18]` with the 16
//! big-endian header-key bytes. The audio payload is TEA-ECB decrypted
//! with that file key.
//!
//! Audio content starts at the offset of the largest TOC entry *after*
//! entry 0 (entry 0 is skipped). It is a sequence of chapters
//! `{ u32be size, u32be data_start_offset, size bytes }`. Each chapter is
//! read in `codec_second_size` packets (3982 / 2000 / 1045 bytes for
//! mp332 / acelp16 / acelp85); the last packet of a chapter is the
//! remainder. Every packet is decrypted independently in
//! `size / 8` TEA blocks — the trailing `size % 8` bytes are left
//! untouched (a per-packet tail, so TEA block boundaries do not align
//! across packets).
//!
//! Stream time base is `8 / (rate * 1000)` reduced (bit-oriented: the
//! codecs are constant bit rate). Chapter timestamps are
//! `byte_position * 1000` in that time base; `st->duration` is
//! `(largest_size - 8 * nb_chapters) * 1000`.
//!
//! # Rust model / documented limits
//!
//! * `sti->need_parsing = AVSTREAM_PARSE_FULL_RAW` is not modelled (the
//!   local `AVStream` has no `need_parsing` field; the MP3/SIPR parsers
//!   live in libavcodec).
//! * `avpriv_update_cur_dts()` is a no-op (no `cur_dts` field).
//! * The `aa_fixed_key` AVOption is the public [`AaDemuxer::aa_fixed_key`]
//!   vector (default `"77214d4b196a87cd520045fd2a51d673"`); the
//!   `aa_fixed_key_len != 16` check reads its length.
//! * `AVFMT_NO_BYTE_SEEK | AVFMT_NOGENSEARCH`, `extensions = "aa"`,
//!   `FF_INFMT_FLAG_INIT_CLEANUP`, the `AVClass`/`AVOption` table and
//!   `aa_read_close` (the `AVTEA` is dropped with the demuxer) are not
//!   modelled.
//! * `AVERROR(ENOMEM)` paths are unreachable (Rust allocation is
//!   infallible); `av_tea_alloc` is modelled by a zeroed `AVTEA`.
//! * `read_seek` (the `InputFormat` trait) cannot carry
//!   `AVSEEK_FLAG_BACKWARD`; use [`AaDemuxer::read_seek_flags`] for the
//!   literal C flags. The trait passes `AVSEEK_FLAG_BYTE` through (which
//!   `aa_read_seek` ignores, like every flag but BACKWARD).
//! * `sscanf("%u%u%u%u")` and `atoi` are modelled with Windows UCRT
//!   semantics (32-bit `unsigned long` / `long`): `%u` saturates at
//!   `UINT_MAX`, `atoi` saturates at `LONG_MAX`/`LONG_MIN`. The oracle
//!   ffprobe is a MinGW-w64 build, so this matches.
//! * Metadata keys/values are converted with `String::from_utf8_lossy`
//!   (non-UTF-8 dictionary strings are lossy; the C API is byte-oriented).
//!
//! # Traps kept from C
//!
//! * The TOC walk starts at entry 1; entry 0 is never the audio start.
//! * `chapter_pos -= start + 8 * chapter_idx` uses 32-bit unsigned
//!   arithmetic for `start + 8 * chapter_idx` (wrapping); the timestamp
//!   subtraction is 64-bit.
//! * `avio_skip(pb, 4 + chapter_size)` adds in 32-bit unsigned arithmetic.
//! * `st->duration` subtracts `8 * nb_chapters` in 32-bit unsigned
//!   arithmetic before the 64-bit subtraction.
//! * `avio_get_str` drains up to `maxlen` bytes even when the destination
//!   buffer is full (the NUL may be consumed by the next call).
//! * `HeaderKey` with fewer than four `%u` conversions is
//!   `AVERROR_INVALIDDATA`; a missing `HeaderKey` leaves the header key
//!   all-zero (valid).
//! * The probe only checks the magic at offset 4; `read_header` never
//!   re-checks it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::too_many_lines,
    clippy::single_match_else,
    clippy::items_after_statements,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    // Literal C loop structure (TOC walk) and C comparison.
    clippy::needless_range_loop,
    clippy::manual_range_contains
)]

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3, AV_CODEC_ID_SIPR};
use rustmpeg_format_core::avformat::{avpriv_set_pts_info, AVChapter};
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::intreadwrite::{av_rn64, av_wn64, av_wb32};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR};
use rustmpeg_util::mathematics::{av_rescale_rnd, AvRounding};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::tea::{av_tea_alloc, av_tea_crypt_inplace, av_tea_init, AVTEA};
use rustmpeg_util::{
    averror, av_strlcpy, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational,
};

use crate::avio_ext::{avio_r8, avio_rb32, avio_skip};
use crate::pcm::av_get_packet;

/// `AA_MAGIC` (aadec.c): the big-endian magic at offset 4.
const AA_MAGIC: u32 = 1_469_084_982;
/// `MAX_TOC_ENTRIES` (aadec.c).
const MAX_TOC_ENTRIES: u32 = 16;
/// `MAX_DICTIONARY_ENTRIES` (aadec.c).
const MAX_DICTIONARY_ENTRIES: u32 = 128;
/// `TEA_BLOCK_SIZE` (aadec.c).
const TEA_BLOCK_SIZE: i32 = 8;
/// `CHAPTER_HEADER_SIZE` (aadec.c).
const CHAPTER_HEADER_SIZE: i32 = 8;
/// `TIMEPREC` (aadec.c).
const TIMEPREC: i32 = 1000;
/// `MP3_FRAME_SIZE` (aadec.c).
const MP3_FRAME_SIZE: i32 = 104;
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// Default `aa_fixed_key` AVOption (hex string `77214d4b196a87cd520045fd2a51d673`).
const DEFAULT_AA_FIXED_KEY: [u8; 16] = [
    0x77, 0x21, 0x4d, 0x4b, 0x19, 0x6a, 0x87, 0xcd, 0x52, 0x00, 0x45, 0xfd, 0x2a, 0x51,
    0xd6, 0x73,
];

/// `avio_get_str` (aviobuf.c): read a NUL-terminated string of at most
/// `maxlen` bytes into `buf` (which reserves one byte for the terminator),
/// returning the number of bytes consumed. A negative `maxlen` (C `uint32_t`
/// -> `int` wrap) reads nothing and returns `maxlen`.
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return AVERROR_EINVAL;
    }
    // reserve 1 byte for terminating 0
    let buflen = (buf.len() as i32 - 1).min(maxlen);
    let mut i = 0i32;
    while i < buflen {
        let c = avio_r8(io) as u8;
        buf[i as usize] = c;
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

/// C-string view: bytes up to the first NUL.
fn cstr_bytes(buf: &[u8]) -> &[u8] {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    &buf[..end]
}

/// C-string view as a (lossy) UTF-8 string, for logging / metadata.
fn cstr(buf: &[u8]) -> String {
    String::from_utf8_lossy(cstr_bytes(buf)).into_owned()
}

/// C `atoi` on Windows (32-bit `long` `strtol`): skip leading whitespace,
/// optional sign, decimal digits, saturating at `LONG_MAX` / `LONG_MIN`.
fn c_atoi(s: &[u8]) -> i32 {
    let mut i = 0usize;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if neg {
        (-v).max(i64::from(i32::MIN)) as i32
    } else {
        v.min(i64::from(i32::MAX)) as i32
    }
}

/// One `%u` conversion of C `sscanf` (Windows UCRT `strtoul`, 32-bit
/// `unsigned long`): leading whitespace, optional sign, decimal digits,
/// saturating at `UINT_MAX` on overflow, negative values wrap. Returns
/// `None` on a matching failure (no digits).
fn scan_u32(s: &[u8], pos: &mut usize) -> Option<u32> {
    let mut i = *pos;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut v: u64 = 0;
    let mut any = false;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add(u64::from(s[i] - b'0'));
        if v > u64::from(u32::MAX) {
            v = u64::from(u32::MAX);
        }
        any = true;
        i += 1;
    }
    if !any {
        return None;
    }
    *pos = i;
    let v = v as u32;
    Some(if neg { v.wrapping_neg() } else { v })
}

/// `sscanf(val, "%u%u%u%u", ...)`: the number of successful conversions
/// (0..=4).
fn scan_u32x4(s: &[u8], parts: &mut [u32; 4]) -> i32 {
    let mut pos = 0usize;
    let mut ret = 0i32;
    for part in parts.iter_mut() {
        match scan_u32(s, &mut pos) {
            Some(v) => {
                *part = v;
                ret += 1;
            }
            None => break,
        }
    }
    ret
}

/// `get_second_size` (aadec.c).
fn get_second_size(codec_name: &[u8]) -> i32 {
    if cstr_bytes(codec_name) == b"mp332" {
        3982
    } else if cstr_bytes(codec_name) == b"acelp16" {
        2000
    } else if cstr_bytes(codec_name) == b"acelp85" {
        1045
    } else {
        -1
    }
}

/// `avpriv_new_chapter()` (`libavformat/demux_utils.c`): append (or reuse
/// by monotonic-id dedup) the chapter with `id`. Returns its index, or
/// `None` for the C `NULL` returns (`start > end`; the allocation failure
/// cannot happen with Rust `Vec`s). `title` is always `None` here (aadec
/// passes NULL), so the `av_dict_set` call only ever deletes a stale
/// "title" entry on a reused chapter.
///
/// The C `FormatContextInternal.chapter_ids_monotonic` is the explicit
/// `chapter_ids_monotonic` argument (the local `AVFormatContext` has no
/// internal struct). Inlined like `ffmetadec.rs` because the shared
/// `crate::demux_utils` port is not always present.
fn avpriv_new_chapter(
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
        // The C loop does not break: the last match wins.
        chapter = s.chapters.iter().rposition(|c| c.id == id);
        if chapter.is_none() {
            *chapter_ids_monotonic = false;
        }
    }

    let idx = match chapter {
        Some(i) => i,
        None => {
            // av_mallocz(sizeof(*chapter)) + av_dynarray_add_nofree(): the
            // zeroed AVChapter is appended.
            s.chapters.push(AVChapter::default());
            s.chapters.len() - 1
        }
    };
    // av_dict_set(&chapter->metadata, "title", title, 0) over the
    // Vec<(String, String)> stand-in: an existing key is swap-removed and a
    // Some value appended.
    {
        let ch = &mut s.chapters[idx];
        if let Some(i) = ch
            .metadata
            .iter()
            .position(|(k, _)| k.eq_ignore_ascii_case("title"))
        {
            ch.metadata.swap_remove(i);
        }
        if let Some(v) = title {
            ch.metadata.push(("title".to_string(), v.to_string()));
        }
    }
    let ch = &mut s.chapters[idx];
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
    Some(idx)
}

/// `ff_data_to_hex` (avstring.c): hex dump of `src` (2 chars per byte).
/// C writes into a caller buffer with a NUL terminator; only used for
/// debug logging here.
fn data_to_hex(src: &[u8], lower_case: bool) -> String {
    const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
    const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let h = if lower_case { HEX_LOWER } else { HEX_UPPER };
    let mut out = String::with_capacity(2 * src.len());
    for &b in src {
        out.push(char::from(h[usize::from(b >> 4)]));
        out.push(char::from(h[usize::from(b & 0x0f)]));
    }
    out
}

/// `AADemuxContext` + `ff_aa_demuxer` (aadec.c).
#[derive(Debug)]
pub struct AaDemuxer {
    /// `aa_fixed_key` AVOption (`AV_OPT_TYPE_BINARY`, 16 bytes by default).
    pub aa_fixed_key: Vec<u8>,
    /// `codec_second_size`.
    codec_second_size: i32,
    /// `current_codec_second_size`.
    current_codec_second_size: i32,
    /// `chapter_idx`.
    chapter_idx: i32,
    /// `tea_ctx` (`None` until `read_header` derives the file key).
    tea_ctx: Option<AVTEA>,
    /// `file_key`.
    file_key: [u8; 16],
    /// `current_chapter_size`.
    current_chapter_size: i64,
    /// `content_start`.
    content_start: i64,
    /// `content_end`.
    content_end: i64,
    /// `seek_offset`.
    seek_offset: i32,
    /// `FormatContextInternal.chapter_ids_monotonic` (the explicit argument
    /// of the local `avpriv_new_chapter`).
    chapter_ids_monotonic: bool,
}

impl Default for AaDemuxer {
    fn default() -> Self {
        Self {
            aa_fixed_key: DEFAULT_AA_FIXED_KEY.to_vec(),
            codec_second_size: 0,
            current_codec_second_size: 0,
            chapter_idx: 0,
            tea_ctx: None,
            file_key: [0; 16],
            current_chapter_size: 0,
            content_start: 0,
            content_end: 0,
            seek_offset: 0,
            chapter_ids_monotonic: false,
        }
    }
}

impl AaDemuxer {
    /// `avformat_alloc_context` + zeroed `priv_data` (the `aa_fixed_key`
    /// AVOption default).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `aa_read_seek` (aadec.c): literal port, including the C return value
    /// (1 on success, -1 when there are no chapters). `flags` is the
    /// `AVSEEK_FLAG_*` bitmask; only `AVSEEK_FLAG_BACKWARD` is inspected
    /// (it selects `AV_ROUND_DOWN` over `AV_ROUND_UP`).
    pub fn read_seek_flags(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        _stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        let mut timestamp = timestamp;
        let mut chapter_idx: i32 = 0;

        // find chapter containing seek timestamp
        if timestamp < 0 {
            timestamp = 0;
        }

        while chapter_idx < ctx.chapters.len() as i32
            && timestamp >= ctx.chapters[chapter_idx as usize].end
        {
            chapter_idx += 1;
        }

        if chapter_idx >= ctx.chapters.len() as i32 {
            chapter_idx = ctx.chapters.len() as i32 - 1;
            if chapter_idx < 0 {
                return -1; // there is no chapter.
            }
            timestamp = ctx.chapters[chapter_idx as usize].end;
        }

        let ch_start = ctx.chapters[chapter_idx as usize].start;
        let ch_end = ctx.chapters[chapter_idx as usize].end;

        // sync by clamping timestamp to nearest valid block position in its chapter
        let chapter_size = ch_end / i64::from(TIMEPREC) - ch_start / i64::from(TIMEPREC);
        let rnd = if flags & AVSEEK_FLAG_BACKWARD != 0 {
            AvRounding::Down
        } else {
            AvRounding::Up
        };
        let mut chapter_pos = av_rescale_rnd(
            (timestamp - ch_start) / i64::from(TIMEPREC),
            1,
            i64::from(self.codec_second_size),
            rnd,
        ) * i64::from(self.codec_second_size);
        if chapter_pos >= chapter_size {
            chapter_pos = chapter_size;
        }
        let chapter_start = self.content_start
            + ch_start / i64::from(TIMEPREC)
            + i64::from(CHAPTER_HEADER_SIZE) * (1 + i64::from(chapter_idx));

        // reinit read state
        let _ = io.avio_seek(chapter_start + chapter_pos, 0);
        self.current_codec_second_size = self.codec_second_size;
        self.current_chapter_size = chapter_size - chapter_pos;
        self.chapter_idx = 1 + chapter_idx;

        // for unaligned frames, estimate offset of first frame in block (assume no padding)
        if ctx.streams[0].codecpar.codec_id == AV_CODEC_ID_MP3 {
            self.seek_offset = ((i64::from(MP3_FRAME_SIZE)
                - chapter_pos % i64::from(MP3_FRAME_SIZE))
                % i64::from(MP3_FRAME_SIZE)) as i32;
        }

        // avpriv_update_cur_dts(s, s->streams[0],
        //     ch->start + (chapter_pos + c->seek_offset) * TIMEPREC):
        // no cur_dts field (not modelled).

        1
    }
}

/// `aa_probe` (aadec.c).
///
/// The C probe buffer is zero-padded (`AVPROBE_PADDING_SIZE`), so reads past
/// `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };

    // first 4 bytes are file size, next 4 bytes are the magic
    if rb32(4) != AA_MAGIC {
        return 0;
    }

    AVPROBE_SCORE_MAX / 2
}

impl InputFormat for AaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "aa"
    }

    fn long_name(&self) -> &'static str {
        "Audible AA format files"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut largest_idx: i32 = -1;
        let mut toc = [(0u32, 0u32); MAX_TOC_ENTRIES as usize];
        let mut codec_name = [0u8; 64];
        let mut header_key = [0u8; 16];
        let mut header_seed: u32 = 0;

        // parse .aa header
        avio_skip(io, 4); // file size
        avio_skip(io, 4); // magic string
        let toc_size = avio_rb32(io); // TOC size
        avio_skip(io, 4); // unidentified integer
        if !(2..=MAX_TOC_ENTRIES).contains(&toc_size) {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..toc_size as usize {
            // read TOC
            avio_skip(io, 4); // TOC entry index
            toc[i].0 = avio_rb32(io); // block offset
            toc[i].1 = avio_rb32(io); // block size
        }
        avio_skip(io, 24); // header termination block (ignored)
        let npairs = avio_rb32(io); // read dictionary entries
        if npairs > MAX_DICTIONARY_ENTRIES {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..npairs {
            let mut key = [0u8; 128];
            let mut val = [0u8; 128];

            avio_skip(io, 1); // unidentified integer
            let nkey = avio_rb32(io); // key string length
            let nval = avio_rb32(io); // value string length
            avio_get_str(io, nkey as i32, &mut key);
            avio_get_str(io, nval as i32, &mut val);
            if cstr_bytes(&key) == b"codec" {
                av_log(None, AV_LOG_DEBUG, &format!("Codec is <{}>\n", cstr(&val)));
                av_strlcpy(&mut codec_name, cstr_bytes(&val));
            } else if cstr_bytes(&key) == b"HeaderSeed" {
                av_log(None, AV_LOG_DEBUG, &format!("HeaderSeed is <{}>\n", cstr(&val)));
                header_seed = c_atoi(cstr_bytes(&val)) as u32;
            } else if cstr_bytes(&key) == b"HeaderKey" {
                // this looks like "1234567890 1234567890 1234567890 1234567890"
                let mut header_key_part = [0u32; 4];
                av_log(None, AV_LOG_DEBUG, &format!("HeaderKey is <{}>\n", cstr(&val)));

                let ret = scan_u32x4(cstr_bytes(&val), &mut header_key_part);
                if ret != 4 {
                    return Err(AVERROR_INVALIDDATA);
                }

                for (idx, part) in header_key_part.iter().enumerate() {
                    av_wb32(&mut header_key[idx * 4..], *part); // convert each part to BE!
                }
                av_log(
                    None,
                    AV_LOG_DEBUG,
                    &format!(
                        "Processed HeaderKey is {}\n",
                        data_to_hex(&header_key, true)
                    ),
                );
            } else {
                let k = cstr(&key);
                let v = cstr(&val);
                av_dict_set(&mut ctx.metadata, Some(&k), Some(&v), 0);
            }
        }

        // verify fixed key
        if self.aa_fixed_key.len() != 16 {
            av_log(
                None,
                AV_LOG_ERROR,
                "aa_fixed_key value needs to be 16 bytes!\n",
            );
            return Err(AVERROR_EINVAL);
        }

        // verify codec
        self.codec_second_size = get_second_size(&codec_name);
        if self.codec_second_size == -1 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("unknown codec <{}>!\n", cstr(&codec_name)),
            );
            return Err(AVERROR_EINVAL);
        }

        // decryption key derivation
        let mut tea_ctx = av_tea_alloc();
        av_tea_init(&mut tea_ctx, &self.aa_fixed_key, 16);
        let mut buf = [0u8; 24];
        for i in 0..6 {
            av_wb32(&mut buf[i * 4..], header_seed.wrapping_add(i as u32));
        }
        av_tea_crypt_inplace(&tea_ctx, &mut buf, 3, None, false);
        let mut file_key = [0u8; 16];
        av_wn64(
            &mut file_key[..8],
            av_rn64(&buf[2..]) ^ av_rn64(&header_key[..8]),
        );
        av_wn64(
            &mut file_key[8..],
            av_rn64(&buf[10..]) ^ av_rn64(&header_key[8..]),
        );
        av_log(
            None,
            AV_LOG_DEBUG,
            &format!("File key is {}\n", data_to_hex(&file_key, true)),
        );
        av_tea_init(&mut tea_ctx, &file_key, 16);
        self.file_key = file_key;
        self.tea_ctx = Some(tea_ctx);

        // decoder setup
        ctx.new_stream();
        let st = ctx.streams.last_mut().unwrap();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        if cstr_bytes(&codec_name) == b"mp332" {
            st.codecpar.codec_id = AV_CODEC_ID_MP3;
            st.codecpar.sample_rate = 22050;
            // sti->need_parsing = AVSTREAM_PARSE_FULL_RAW; (not modelled)
            avpriv_set_pts_info(st, 64, 8, (32000 * TIMEPREC) as u32);
            // encoded audio frame is MP3_FRAME_SIZE bytes (+1 with padding, unlikely)
        } else if cstr_bytes(&codec_name) == b"acelp85" {
            st.codecpar.codec_id = AV_CODEC_ID_SIPR;
            st.codecpar.block_align = 19;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.sample_rate = 8500;
            st.codecpar.bit_rate = 8500;
            avpriv_set_pts_info(st, 64, 8, (8500 * TIMEPREC) as u32);
        } else if cstr_bytes(&codec_name) == b"acelp16" {
            st.codecpar.codec_id = AV_CODEC_ID_SIPR;
            st.codecpar.block_align = 20;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.sample_rate = 16000;
            st.codecpar.bit_rate = 16000;
            avpriv_set_pts_info(st, 64, 8, (16000 * TIMEPREC) as u32);
        }

        // determine, and jump to audio start offset
        let mut largest_size: i64 = -1;
        for i in 1..toc_size as usize {
            // skip the first entry!
            let current_size = i64::from(toc[i].1);
            if current_size > largest_size {
                largest_idx = i as i32;
                largest_size = current_size;
            }
        }
        let start = toc[largest_idx as usize].0;
        let _ = io.avio_seek(i64::from(start), 0);

        // extract chapter positions. since all formats have constant bit rate,
        // use it as time base in bytes/s, for easy stream position <->
        // timestamp conversion
        let st_time_base = ctx.streams[0].time_base;
        ctx.streams[0].start_time = 0;
        self.content_start = i64::from(start);
        self.content_end = i64::from(start) + largest_size;

        loop {
            let chapter_pos = io.avio_tell();
            if chapter_pos < 0 || chapter_pos >= self.content_end {
                break;
            }
            let chapter_idx = ctx.chapters.len() as u32;
            let chapter_size = avio_rb32(io);
            if chapter_size == 0 || io.avio_eof() {
                break;
            }
            let chapter_pos = chapter_pos
                - i64::from(start.wrapping_add((CHAPTER_HEADER_SIZE as u32).wrapping_mul(chapter_idx)));
            avio_skip(io, i64::from(4u32.wrapping_add(chapter_size)));
            if avpriv_new_chapter(
                ctx,
                &mut self.chapter_ids_monotonic,
                i64::from(chapter_idx),
                st_time_base,
                chapter_pos.wrapping_mul(i64::from(TIMEPREC)),
                (chapter_pos + i64::from(chapter_size)).wrapping_mul(i64::from(TIMEPREC)),
                None,
            )
            .is_none()
            {
                return Err(AVERROR_ENOMEM);
            }
        }

        let nb_chapters = ctx.chapters.len() as u32;
        ctx.streams[0].duration = (largest_size
            - i64::from((CHAPTER_HEADER_SIZE as u32).wrapping_mul(nb_chapters)))
        .wrapping_mul(i64::from(TIMEPREC));

        // avpriv_update_cur_dts(s, st, 0): no cur_dts field (not modelled)
        let _ = io.avio_seek(i64::from(start), 0);
        self.current_chapter_size = 0;
        self.seek_offset = 0;

        ctx.format_name = "aa".to_string();
        ctx.format_long_name = "Audible AA format files".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell() as u64;

        // are we at the end of the audio content?
        if pos >= self.content_end as u64 {
            return Err(AVERROR_EOF);
        }

        // are we at the start of a chapter?
        if self.current_chapter_size == 0 {
            self.current_chapter_size = i64::from(avio_rb32(io));
            if self.current_chapter_size == 0 {
                return Err(AVERROR_EOF);
            }
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!(
                    "Chapter {} ({} bytes)\n",
                    self.chapter_idx, self.current_chapter_size
                ),
            );
            self.chapter_idx += 1;
            avio_skip(io, 4); // data start offset
            self.current_codec_second_size = self.codec_second_size;
        }

        if self.current_codec_second_size <= 0 {
            // Upstream would divide by zero; reject instead (unreachable
            // after a successful read_header).
            return Err(AVERROR_INVALIDDATA);
        }

        // is this the last block in this chapter?
        if self.current_chapter_size / i64::from(self.current_codec_second_size) == 0 {
            self.current_codec_second_size = (self.current_chapter_size
                % i64::from(self.current_codec_second_size)) as i32;
        }

        let size = self.current_codec_second_size;
        let Ok(mut pkt) = av_get_packet(io, size) else {
            return Err(AVERROR_EOF);
        };
        if pkt.size() as i32 != size {
            return Err(AVERROR_EOF);
        }

        // decrypt c->current_codec_second_size bytes in blocks of TEA_BLOCK_SIZE
        // trailing bytes are left unencrypted!
        let count = (size / TEA_BLOCK_SIZE) as usize;
        if count > 0 {
            if let Some(tea_ctx) = self.tea_ctx.as_ref() {
                let data = pkt.make_writable();
                av_tea_crypt_inplace(tea_ctx, data, count, None, true);
            }
        }

        // update state
        self.current_chapter_size -= i64::from(self.current_codec_second_size);
        if self.current_chapter_size <= 0 {
            self.current_chapter_size = 0;
        }

        if self.seek_offset > self.current_codec_second_size {
            self.seek_offset = 0; // ignore wrong estimate
        }
        pkt.offset += self.seek_offset as usize;
        self.seek_offset = 0;

        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // aa_read_seek only inspects AVSEEK_FLAG_BACKWARD; the local trait
        // cannot carry it, so AVSEEK_FLAG_BYTE is passed through (and
        // ignored, like upstream ignores every flag but BACKWARD).
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        match self.read_seek_flags(ctx, io, 0, ts, flags) {
            1 => Ok(()),
            ret => Err(ret),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::hashes::{av_md5_alloc, av_md5_final, av_md5_init, av_md5_update};

    /// BE32 helper.
    fn be32(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }

    /// Derive the file key exactly like `read_header` (used to encrypt the
    /// fixture payload; the derivation itself is pinned by
    /// `tea_key_derivation`).
    fn derive_file_key(seed: u32, hk: [u32; 4]) -> [u8; 16] {
        let mut tea = av_tea_alloc();
        av_tea_init(&mut tea, &DEFAULT_AA_FIXED_KEY, 16);
        let mut buf = [0u8; 24];
        for i in 0..6 {
            av_wb32(&mut buf[i * 4..], seed.wrapping_add(i as u32));
        }
        av_tea_crypt_inplace(&tea, &mut buf, 3, None, false);
        let mut header_key = [0u8; 16];
        for i in 0..4 {
            av_wb32(&mut header_key[i * 4..], hk[i]);
        }
        let mut file_key = [0u8; 16];
        av_wn64(
            &mut file_key[..8],
            av_rn64(&buf[2..]) ^ av_rn64(&header_key[..8]),
        );
        av_wn64(
            &mut file_key[8..],
            av_rn64(&buf[10..]) ^ av_rn64(&header_key[8..]),
        );
        file_key
    }

    /// TEA-ECB encrypt one packet (floor(len/8)*8 bytes; tail plaintext).
    fn encrypt_packet(pkt: &[u8], file_key: &[u8; 16]) -> Vec<u8> {
        let mut e = pkt.to_vec();
        let mut tea = av_tea_alloc();
        av_tea_init(&mut tea, file_key, 16);
        let n = e.len() / 8;
        av_tea_crypt_inplace(&mut tea, &mut e, n, None, false);
        e
    }

    /// Dictionary pair: u8 0, BE32 nkey, BE32 nval, key NUL, val NUL.
    fn pair(key: &str, val: &str) -> Vec<u8> {
        let mut out = vec![0u8];
        out.extend_from_slice(&be32((key.len() + 1) as u32));
        out.extend_from_slice(&be32((val.len() + 1) as u32));
        out.extend_from_slice(key.as_bytes());
        out.push(0);
        out.extend_from_slice(val.as_bytes());
        out.push(0);
        out
    }

    /// Build a minimal .aa file. `chapters` are plaintext packets groups;
    /// each chapter is encrypted per `second`-byte packet.
    fn build_aa(codec: &str, seed: u32, hk: [u32; 4], chapters: &[&[u8]]) -> Vec<u8> {
        let second: usize = match codec {
            "mp332" => 3982,
            "acelp16" => 2000,
            _ => 1045,
        };
        let file_key = derive_file_key(seed, hk);
        let mut content = Vec::new();
        for ch in chapters {
            let mut enc = Vec::new();
            for pkt in ch.chunks(second) {
                enc.extend_from_slice(&encrypt_packet(pkt, &file_key));
            }
            content.extend_from_slice(&be32(ch.len() as u32));
            content.extend_from_slice(&be32(0));
            content.extend_from_slice(&enc);
        }

        let mut dict = Vec::new();
        dict.extend_from_slice(&pair("codec", codec));
        dict.extend_from_slice(&pair("HeaderSeed", &seed.to_string()));
        dict.extend_from_slice(&pair(
            "HeaderKey",
            &hk.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" "),
        ));
        dict.extend_from_slice(&pair("title", "Test"));

        let header_len = 16 + 12 * 2 + 24 + 4 + dict.len();
        let mut out = Vec::new();
        out.extend_from_slice(&be32(0)); // file size (patched)
        out.extend_from_slice(&be32(AA_MAGIC));
        out.extend_from_slice(&be32(2)); // toc size
        out.extend_from_slice(&be32(0));
        // TOC entry 0 (ignored), entry 1 (audio content)
        out.extend_from_slice(&be32(0));
        out.extend_from_slice(&be32(0));
        out.extend_from_slice(&be32(0));
        out.extend_from_slice(&be32(1));
        out.extend_from_slice(&be32(header_len as u32));
        out.extend_from_slice(&be32(content.len() as u32));
        out.extend_from_slice(&[0u8; 24]); // termination
        out.extend_from_slice(&be32(4)); // npairs
        out.extend_from_slice(&dict);
        out.extend_from_slice(&content);
        let total = out.len() as u32;
        out[..4].copy_from_slice(&be32(total));
        out
    }

    fn pattern(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| seed.wrapping_add((7 * i) as u8)).collect()
    }

    /// Offset of the audio content (TOC entry 1 offset) in a built file.
    fn content_offset(data: &[u8]) -> i64 {
        // TOC entry 1 is at 16 + 12; its offset field is at 16 + 12 + 4.
        i64::from(u32::from_be_bytes([data[32], data[33], data[34], data[35]]))
    }

    fn md5_hex(data: &[u8]) -> String {
        let mut ctx = av_md5_alloc();
        av_md5_init(&mut ctx);
        av_md5_update(&mut ctx, data);
        let mut digest = [0u8; 16];
        av_md5_final(&mut ctx, &mut digest);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn probe_edges() {
        let mut ok = vec![0u8; 64];
        ok[4..8].copy_from_slice(&be32(AA_MAGIC));
        assert_eq!(probe_bytes(&ok), AVPROBE_SCORE_MAX / 2);
        let mut bad = ok.clone();
        bad[4] ^= 0xff;
        assert_eq!(probe_bytes(&bad), 0);
        // zero-padded short buffer: magic incomplete -> 0
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&ok[..4]), 0);
        assert_eq!(probe_bytes(&ok[..7]), 0);
        assert_eq!(probe_bytes(&ok[..8]), AVPROBE_SCORE_MAX / 2);
    }

    #[test]
    fn helper_math() {
        assert_eq!(get_second_size(b"mp332"), 3982);
        assert_eq!(get_second_size(b"acelp16"), 2000);
        assert_eq!(get_second_size(b"acelp85"), 1045);
        assert_eq!(get_second_size(b"flac"), -1);

        assert_eq!(c_atoi(b"123"), 123);
        assert_eq!(c_atoi(b"  -42xyz"), -42);
        assert_eq!(c_atoi(b"+7"), 7);
        assert_eq!(c_atoi(b""), 0);
        assert_eq!(c_atoi(b"2147483648"), i32::MAX);
        assert_eq!(c_atoi(b"-2147483649"), i32::MIN);

        let mut parts = [0u32; 4];
        assert_eq!(scan_u32x4(b"1 2 3 4", &mut parts), 4);
        assert_eq!(parts, [1, 2, 3, 4]);
        assert_eq!(scan_u32x4(b"1 2 3", &mut parts), 3);
        assert_eq!(scan_u32x4(b"a b c d", &mut parts), 0);
        assert_eq!(scan_u32x4(b"4294967296 1 2 3", &mut parts), 4);
        assert_eq!(parts[0], u32::MAX); // saturation
        assert_eq!(scan_u32x4(b"-1 2 3 4", &mut parts), 4);
        assert_eq!(parts[0], u32::MAX); // wrap
        assert_eq!(scan_u32x4(b"  10   20  30   40 ", &mut parts), 4);
        assert_eq!(parts, [10, 20, 30, 40]);

        assert_eq!(data_to_hex(&[0xde, 0xad, 0xbe, 0xef], true), "deadbeef");
        assert_eq!(data_to_hex(&[0xde, 0xad], false), "DEAD");
    }

    #[test]
    fn avio_get_str_edges() {
        let data = b"hello\0world\0";
        let mut io = MemoryIo::from_slice(data);
        let mut buf = [0u8; 8];
        assert_eq!(avio_get_str(&mut io, 5, &mut buf), 5);
        assert_eq!(&buf[..5], b"hello");
        // maxlen larger than the buffer: drains to NUL
        let mut io = MemoryIo::from_slice(data);
        let mut buf = [0u8; 8];
        assert_eq!(avio_get_str(&mut io, 100, &mut buf), 6);
        assert_eq!(&buf[..5], b"hello");
        assert_eq!(io.avio_tell(), 6);
        // negative maxlen (uint32 -> int wrap): nothing read
        let mut io = MemoryIo::from_slice(data);
        let mut buf = [0u8; 8];
        assert_eq!(avio_get_str(&mut io, -1, &mut buf), -1);
        assert_eq!(io.avio_tell(), 0);
    }

    #[test]
    fn tea_key_derivation() {
        // Independent reference (Python TEA, libavutil/tea.c semantics) for
        // HeaderSeed 0x12345678 and HeaderKey 1111111111 2222222222
        // 3333333333 444444444.
        let key = derive_file_key(0x1234_5678, [1111111111, 2222222222, 3333333333, 444444444]);
        assert_eq!(
            key,
            [0xd7, 0xd1, 0x3e, 0xe9, 0xc0, 0xe0, 0xf4, 0x40, 0x40, 0x75, 0x84, 0xff, 0xe1, 0x51, 0xcb, 0xba]
        );
        // Zero header key (no HeaderKey pair) -> buf[2..18] unchanged.
        let key0 = derive_file_key(0x1234_5678, [0, 0, 0, 0]);
        assert_ne!(key0, key); // sanity: the header key matters
        let mut tea = av_tea_alloc();
        av_tea_init(&mut tea, &DEFAULT_AA_FIXED_KEY, 16);
        let mut buf = [0u8; 24];
        for i in 0..6 {
            av_wb32(&mut buf[i * 4..], 0x1234_5678u32.wrapping_add(i as u32));
        }
        av_tea_crypt_inplace(&tea, &mut buf, 3, None, false);
        assert_eq!(&key0[..], &buf[2..18]);
    }

    #[test]
    fn smoke_demux_acelp16() {
        let plain = pattern(2 * 2000, 0x11);
        let data = build_aa("acelp16", 0x0BADF00D, [123456789, 987654321, 555555555, 777777777], &[&plain]);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX / 2);

        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap_or_else(|e| panic!("read_header: {e}"));

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SIPR);
        assert_eq!(st.codecpar.sample_rate, 16000);
        assert_eq!(st.codecpar.block_align, 20);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.bit_rate, 16000);
        assert_eq!(st.time_base, AVRational::new(1, 2000000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.start_time, 0);
        // (2*2000 + 8 - 8) * 1000
        assert_eq!(st.duration, 4_000_000);
        assert_eq!(ctx.chapters.len(), 1);
        assert_eq!(ctx.chapters[0].start, 0);
        assert_eq!(ctx.chapters[0].end, 4_000_000);
        assert_eq!(ctx.format_name, "aa");
        assert_eq!(ctx.format_long_name, "Audible AA format files");
        assert_eq!(ctx.metadata.as_ref().unwrap().entries().len(), 1); // title
        // seeked back to the audio content start (TOC entry 1 offset)
        assert_eq!(io.avio_tell(), content_offset(&data));

        let mut all = Vec::new();
        for i in 0..2 {
            let pkt = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("read_packet {i}: {e}"));
            assert_eq!(pkt.stream_index, 0);
            assert_eq!(pkt.size(), 2000);
            assert_eq!(pkt.pos, 8 + i as i64 * 2000 + content_offset(&data));
            all.extend_from_slice(pkt.data());
        }
        assert_eq!(all, plain);
        assert_eq!(md5_hex(&all), md5_hex(&plain));
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
    }

    #[test]
    fn smoke_demux_mp332_tail() {
        // 3982-byte packets: 497 TEA blocks + 6 plaintext tail bytes.
        let plain = pattern(2 * 3982, 0x33);
        let data = build_aa("mp332", 0x1234_5678, [1111111111, 2222222222, 3333333333, 444444444], &[&plain]);
        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap_or_else(|e| panic!("read_header: {e}"));
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MP3);
        assert_eq!(st.codecpar.sample_rate, 22050);
        assert_eq!(st.time_base, AVRational::new(1, 4000000));
        assert_eq!(st.codecpar.ch_layout.nb_channels, 0); // not set for mp3
        assert_eq!(st.duration, 7_964_000);

        let mut all = Vec::new();
        for _ in 0..2 {
            let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!(pkt.size(), 3982);
            all.extend_from_slice(pkt.data());
        }
        assert_eq!(all, plain);
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
    }

    #[test]
    fn smoke_demux_acelp85_tail() {
        // 1045 bytes: 130 TEA blocks + 5 plaintext tail bytes.
        let plain = pattern(1045, 0x22);
        let data = build_aa("acelp85", 42, [1, 2, 3, 4], &[&plain]);
        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("read_header: {e}"));
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.block_align, 19);
        assert_eq!(st.codecpar.sample_rate, 8500);
        assert_eq!(st.time_base, AVRational::new(1, 1062500));
        assert_eq!(st.duration, 1_045_000);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.size(), 1045);
        assert_eq!(pkt.data(), &plain[..]);
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
    }

    #[test]
    fn multichapter_and_seek() {
        let chapters: Vec<Vec<u8>> = (0..3).map(|k| pattern(2 * 2000, 0x30 + k as u8)).collect();
        let refs: Vec<&[u8]> = chapters.iter().map(|c| c.as_slice()).collect();
        let data = build_aa("acelp16", 0x1234_5678, [1111111111, 2222222222, 3333333333, 444444444], &refs);
        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.chapters.len(), 3);
        for (i, ch) in ctx.chapters.iter().enumerate() {
            assert_eq!(ch.id, i as i64);
            assert_eq!(ch.start, i as i64 * 4_000_000);
            assert_eq!(ch.end, (i as i64 + 1) * 4_000_000);
        }
        assert_eq!(ctx.streams[0].duration, 12_000_000);

        // Seek into chapter 1, packet 0 (timestamp 4_000_000).
        assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, 4_000_000, 0), 1);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.data(), &chapters[1][..2000]);
        // Seek forward within chapter 1 (rounds up to the next packet).
        assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, 4_000_000 + 1000, 0), 1);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.data(), &chapters[1][2000..]);
        // BACKWARD rounds down instead.
        assert_eq!(
            demux.read_seek_flags(&mut ctx, &mut io, 0, 4_000_000 + 1000, AVSEEK_FLAG_BACKWARD),
            1
        );
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.data(), &chapters[1][..2000]);
        // Seek past the end clamps to the last chapter end -> EOF.
        assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, 99_000_000, 0), 1);
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
        // Negative timestamp clamps to 0.
        assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, -5, 0), 1);
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.data(), &chapters[0][..2000]);
        // Trait read_seek maps 1 -> Ok(()).
        assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Ok(()));
    }

    #[test]
    fn header_errors() {
        // toc_size < 2
        let mut data = build_aa("acelp16", 1, [1, 2, 3, 4], &[&pattern(2000, 1)]);
        data[8..12].copy_from_slice(&be32(1));
        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // toc_size > 16
        let mut data = build_aa("acelp16", 1, [1, 2, 3, 4], &[&pattern(2000, 1)]);
        data[8..12].copy_from_slice(&be32(17));
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // npairs > 128
        let mut data = build_aa("acelp16", 1, [1, 2, 3, 4], &[&pattern(2000, 1)]);
        // npairs lives at 16 + 24 + 24 = 64
        data[64..68].copy_from_slice(&be32(129));
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // unknown codec
        let data = build_aa("flac", 1, [1, 2, 3, 4], &[&pattern(2000, 1)]);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_EINVAL));
        // HeaderKey with only 3 numbers
        let mut dict = Vec::new();
        dict.extend_from_slice(&pair("codec", "acelp16"));
        dict.extend_from_slice(&pair("HeaderSeed", "1"));
        dict.extend_from_slice(&pair("HeaderKey", "1 2 3"));
        let header_len = 16 + 24 + 24 + 4 + dict.len();
        let mut data = Vec::new();
        data.extend_from_slice(&be32(0));
        data.extend_from_slice(&be32(AA_MAGIC));
        data.extend_from_slice(&be32(2));
        data.extend_from_slice(&be32(0));
        data.extend_from_slice(&be32(0));
        data.extend_from_slice(&be32(0));
        data.extend_from_slice(&be32(0));
        data.extend_from_slice(&be32(1));
        data.extend_from_slice(&be32(header_len as u32));
        data.extend_from_slice(&be32(2000));
        data.extend_from_slice(&[0u8; 24]);
        data.extend_from_slice(&be32(3));
        data.extend_from_slice(&dict);
        data.extend_from_slice(&[0u8; 2000]);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // wrong aa_fixed_key length
        let data = build_aa("acelp16", 1, [1, 2, 3, 4], &[&pattern(2000, 1)]);
        let mut demux = AaDemuxer::new();
        demux.aa_fixed_key = vec![0u8; 15];
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_EINVAL));
    }

    #[test]
    fn trunc_eof() {
        // chapter claims 4000 bytes, only 1000 present
        let plain = pattern(4000, 0x77);
        let mut data = build_aa("acelp16", 1, [1, 2, 3, 4], &[&plain]);
        data.truncate(data.len() - 3000);
        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
    }

    #[test]
    fn empty_chapter() {
        let data = build_aa("acelp16", 1, [1, 2, 3, 4], &[&[]]);
        let mut demux = AaDemuxer::new();
        let mut ctx = AVFormatContext::new("aa");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.chapters.len(), 0);
        // largest_size = 8 (the zero chapter header), nb_chapters = 0.
        assert_eq!(ctx.streams[0].duration, 8_000);
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
    }
}
