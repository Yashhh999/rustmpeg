//! `concat` — the virtual concatenation script demuxer.
//!
//! Literal clean-room Rust port of `libavformat/concatdec.c` (FFmpeg
//! release/9.1): [`ConcatDemuxer::probe`] (`concat_probe`), the
//! `ffconcat version 1.0` directive parser (`concat_parse_script`),
//! `add_file`, `copy_stream_props`, `detect_stream_specific`,
//! `match_streams` / `match_streams_one_to_one` / `match_streams_exact_id`,
//! `get_best_effort_duration`, `probe_file`, `open_file`,
//! `concat_read_header`, `open_next_file`, `filter_packet`,
//! `packet_after_outpoint`, `concat_read_packet`, `try_seek`, `real_seek`,
//! `concat_seek` and `concat_read_close`.
//!
//! The demuxer reads a small text script from its own AVIO, then opens each
//! script `file` as an independent media file and splices their packets onto
//! one timeline (timestamps shifted by the per-file `start_time`).
//!
//! # Rust model / documented limits
//!
//! * Each script file is opened with the *local* demuxer registry
//!   ([`open_sub_file`]): a small set of `rustmpeg-formats-raw` demuxers
//!   (`yuv4mpegpipe`, `gif`, `ico`, `adx`, `tak`, `vqf`, `wsd`, `siff`,
//!   `smjpeg`, `rawvideo`) probed from the leading bytes, plus extension
//!   matching for `rawvideo` (`.yuv`). FFmpeg's full demuxer registry is not
//!   available in this crate; an unknown format fails with
//!   `AVERROR_DEMUXER_NOT_FOUND`. Only the `file:` protocol and the
//!   Rust-side `mem:` (hex) protocol can be opened; other schemes are
//!   resolved as relative paths (matching `avio_find_protocol_name`
//!   returning NULL for them). The probe window is 4096 bytes (the C
//!   `av_probe_input_buffer2` grows to 1 MiB); enough for the registered
//!   formats' headers, but a format whose probe reads further would not be
//!   detected.
//! * `avformat_find_stream_info` is modelled by
//!   [`AVFormatContext::deduce_timing`] (the same analogue
//!   `ffmpeg_demux.rs::ifile_open` uses). Formats whose duration is only
//!   known after packet probing therefore report `AV_NOPTS_VALUE` durations
//!   where C would know them; scripts that need exact durations should carry
//!   explicit `duration` / `outpoint` directives.
//! * `auto_convert`'s `h264_mp4toannexb` bitstream filter is **not** ported:
//!   `rustmpeg-bsf` is not a dependency of this crate. The early-return
//!   checks (no extradata / already Annex-B) are ported; an H.264 stream
//!   that would need the filter makes `read_header` fail with
//!   `AVERROR_BSF_NOT_FOUND`. Consequently [`ConcatDemuxer::filter_packet`]
//!   is a no-op (no BSF state is kept in [`ConcatStream`]).
//! * `sti->cur_dts` (`FFStream`) is not modelled by the local `AVStream`;
//!   the unknown-duration `next_dts` estimate uses the last packet's
//!   `dts + duration` in the stream time base instead of the running
//!   `cur_dts`.
//! * Sub-file seeking keeps the `try_seek` offset (`start_time -
//!   file_inpoint`), the `ff_rescale_interval` rescale for `stream >= 0`,
//!   the file-selection binary search, the `ts <= 0` start shortcut and the
//!   `eof` reset literal. The final `avformat_seek_file` is reduced to the
//!   local [`InputFormat::read_seek`] (no `read_seek2`, no interval): the
//!   C old-API fallback's `dir = (ts - min_ts) > (max_ts - ts) ?
//!   AVSEEK_FLAG_BACKWARD : 0` heuristic is kept, and the
//!   `AVSEEK_FLAG_BACKWARD` clamp (timestamp - 1, as frame-based demuxers
//!   like yuv4mpeg do) is *emulated* in [`ConcatDemuxer::seek_sub_file`]
//!   because the local `read_seek` cannot carry flags. This matches C for
//!   the `inpoint` seek (whose `ts == max_ts` always derives BACKWARD) and
//!   for frame-based sub-demuxers; a sub-demuxer whose `read_seek` does a
//!   keyframe binary search on BACKWARD would diverge. One C leak is *not*
//!   reproduced: when the seek fallback (`left + 1`) also fails, C leaks the
//!   previous sub-context and restores it, while this port drops it (a later
//!   read then returns `AVERROR(EIO)` instead of continuing).
//! * `ff_make_absolute_url` / `ff_url_decompose` are ported in full
//!   (including DOS path handling on Windows); the C fixed output buffer
//!   size (`strlen(base) + strlen(rel) + 16`) is not enforced (a Rust
//!   `Vec` is unbounded), so the `AVERROR(ENOMEM)` truncation path is
//!   unreachable.
//! * Script lines are read as UTF-8 (`String::from_utf8_lossy`); the C
//!   parser is byte-oriented, so non-UTF-8 filenames are lossy.
//! * `safe_filename` only accepts `/` separators (upstream behaviour); on
//!   Windows, scripts in safe mode must use forward slashes.
//! * `AVStream.metadata` is a `Vec<(String, String)>` here, not an
//!   `AVDictionary`; the `av_dict_*` calls on stream metadata are adapted
//!   ([`dict_set_vec`] / [`dict_copy_vec`]).
//! * `avformat_new_stream` is [`AVFormatContext::new_stream`] (the local
//!   model sets `id = index`).
//! * `avpriv_new_chapter` is inlined ([`new_chapter`]) with the same
//!   monotonic-id bookkeeping the wav crate uses.
//! * `strtol` uses [`rustmpeg_util::opt::c_strtol`] (host `c_long` width,
//!   matching the Windows oracle build).
//! * POSIX errno values use the asm-generic table (the workspace convention,
//!   see `rustmpeg-format-core`'s private `errno` module); `ENOMEM` is 12
//!   here while the Windows C build uses 14, but the `ENOMEM` paths are
//!   unreachable with Rust `Vec`s.
//! * `chapter_per_file` opens every file up front, like C.
//! * The `file_packet_metadata` (deprecated) warning and all `av_log`
//!   diagnostics are not emitted (the port has no log context).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    clippy::unnecessary_map_or,
    clippy::manual_midpoint,
    clippy::trivially_copy_pass_by_ref,
    clippy::default_constructed_unit_structs,
    clippy::unnecessary_cast,
    clippy::needless_range_loop
)]

use rustmpeg_codec_core::codec_desc::avcodec_descriptor_get_by_name;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_NONE};
use rustmpeg_codec_core::codec_par::avcodec_parameters_copy;
use rustmpeg_codec_core::packet::av_packet_pack_dictionary;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, FileIo, AVSEEK_FLAG_BYTE, AVSEEK_FLAG_FRAME};
use rustmpeg_format_core::context::{
    AV_TIME_BASE, AV_TIME_BASE_Q, AVFormatContext, AVStream, InputFormat, probe_score,
};
use rustmpeg_format_core::url::{UrlProtocolRegistry, avio_find_protocol_name};
use rustmpeg_format_core::utils::ff_hex_to_data;
use rustmpeg_util::error::{AVERROR_BSF_NOT_FOUND, AVERROR_DECODER_NOT_FOUND, AVERROR_DEMUXER_NOT_FOUND};
use rustmpeg_util::opt::{
    AVDictionary, av_dict_get, av_dict_parse_string, av_dict_set, av_dict_set_int, av_get_token,
    c_strtol, AV_DICT_DONT_STRDUP_VAL,
};
use rustmpeg_util::parseutils::av_parse_time;
use rustmpeg_util::{
    AVERROR_BUG, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational,
    av_compare_ts, av_rescale_q, av_sat_add64, av_sat_sub64,
};

use crate::adx::AdxDemuxer;
use crate::gif::GifDemuxer;
use crate::ico::IcoDemuxer;
use crate::rawvideo::RawvideoDemuxer;
use crate::siff::SiffDemuxer;
use crate::smjpeg::SmjpegDemuxer;
use crate::tak::TakDemuxer;
use crate::vqf::VqfDemuxer;
use crate::wsd::WsdDemuxer;
use crate::yuv4mpeg::Yuv4mpegDemuxer;

// ---------------------------------------------------------------------------
// POSIX errno / AVERROR aliases (asm-generic values, workspace convention)
// ---------------------------------------------------------------------------

const EPERM: i32 = 1;
const EIO: i32 = 5;
const ENOMEM: i32 = 12;
const EINVAL: i32 = 22;
const ESPIPE: i32 = 29;
const ENOSYS: i32 = 38;

const AVERROR_EPERM: i32 = -EPERM;
const AVERROR_EIO: i32 = -EIO;
const AVERROR_ENOMEM: i32 = -ENOMEM;
const AVERROR_EINVAL: i32 = -EINVAL;
const AVERROR_ESPIPE: i32 = -ESPIPE;
const AVERROR_ENOSYS: i32 = -ENOSYS;

/// `SPACE_CHARS` (libavformat/internal.h).
const SPACE_CHARS: &[u8] = b" \t\r\n";
/// `SPACE_CHARS` as a `&str` for [`av_get_token`].
const SPACE_CHARS_STR: &str = " \t\r\n";

/// `MAX_ARGS`.
const MAX_ARGS: usize = 3;
/// `NEEDS_UNSAFE`.
const NEEDS_UNSAFE: u8 = 1 << 0;
/// `NEEDS_FILE`.
const NEEDS_FILE: u8 = 1 << 1;
/// `NEEDS_STREAM`.
const NEEDS_STREAM: u8 = 1 << 2;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `INT64_MAX` as u64 (for the `(uint64_t)` overflow comparisons).
const INT64_MAX_U64: u64 = i64::MAX as u64;

/// `ConcatMatchMode` (concatdec.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcatMatchMode {
    /// `MATCH_ONE_TO_ONE`.
    OneToOne,
    /// `MATCH_EXACT_ID`.
    ExactId,
}

/// `ConcatStream` (concatdec.c). The `bsf` field is not modelled (no BSF
/// crate in this workspace's dependency set; see module docs).
#[derive(Debug, Clone, Copy, Default)]
struct ConcatStream {
    /// `out_stream_index` (-1 = drop the packet).
    out_stream_index: i32,
}

/// `ConcatFile` (concatdec.c).
#[derive(Debug, Clone)]
struct ConcatFile {
    /// `url`.
    url: String,
    /// `start_time` (AV_TIME_BASE units).
    start_time: i64,
    /// `file_start_time` (zeroed by C's `memset`, not `AV_NOPTS_VALUE`).
    file_start_time: i64,
    /// `file_inpoint`.
    file_inpoint: i64,
    /// `duration`.
    duration: i64,
    /// `user_duration`.
    user_duration: i64,
    /// `next_dts`.
    next_dts: i64,
    /// `streams` (grown by `match_streams`).
    streams: Vec<ConcatStream>,
    /// `inpoint`.
    inpoint: i64,
    /// `outpoint`.
    outpoint: i64,
    /// `metadata`.
    metadata: Option<AVDictionary>,
    /// `options`.
    options: Option<AVDictionary>,
    /// `nb_streams` (number of initialised `streams` entries).
    nb_streams: usize,
}

impl ConcatFile {
    /// `memset(file, 0, ...)` + the `AV_NOPTS_VALUE` fields of `add_file`.
    fn new(url: String) -> Self {
        Self {
            url,
            start_time: AV_NOPTS_VALUE,
            file_start_time: 0,
            file_inpoint: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            user_duration: AV_NOPTS_VALUE,
            next_dts: AV_NOPTS_VALUE,
            streams: Vec::new(),
            inpoint: AV_NOPTS_VALUE,
            outpoint: AV_NOPTS_VALUE,
            metadata: None,
            options: None,
            nb_streams: 0,
        }
    }
}

/// `FormatContextInternal.chapter_ids_monotonic` of `avpriv_new_chapter()`
/// (the local context does not carry the internal state, so the demuxer owns
/// it; same model as `rustmpeg-formats-wav`'s `chapters.rs`).
#[derive(Debug, Clone, Copy, Default)]
struct ChapterIdState {
    monotonic: bool,
}

/// `av_dict_set(&metadata, key, value, 0)` over the crate's
/// `Vec<(String, String)>` stand-in for `AVDictionary` (flat-array
/// AVDictionary behaviour: an overwritten entry is removed by swapping the
/// last entry into its slot, then the new entry is appended).
fn dict_set_vec(metadata: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    if let Some(pos) = metadata
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        metadata.swap_remove(pos);
    }
    if let Some(v) = value {
        metadata.push((key.to_string(), v.to_string()));
    }
}

/// `av_dict_copy(&dst, src, 0)` over `Vec<(String, String)>`.
fn dict_copy_vec(dst: &mut Vec<(String, String)>, src: &[(String, String)]) {
    for (k, v) in src {
        dict_set_vec(dst, k, Some(v));
    }
}

/// `avpriv_new_chapter()` (`libavformat/demux_utils.c`): append a chapter,
/// or update the existing chapter with the same id (keeping its slot).
/// Returns the chapter index, or `None` where C returns `NULL` (end before
/// start; allocation failure cannot happen in Rust).
fn new_chapter(
    ctx: &mut AVFormatContext,
    state: &mut ChapterIdState,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) -> Option<usize> {
    if end != AV_NOPTS_VALUE && start > end {
        return None;
    }

    let mut chapter: Option<usize> = None;
    if ctx.chapters.is_empty() {
        state.monotonic = true;
    } else if !state.monotonic || ctx.chapters[ctx.chapters.len() - 1].id >= id {
        for (i, ch) in ctx.chapters.iter().enumerate() {
            if ch.id == id {
                chapter = Some(i);
            }
        }
        if chapter.is_none() {
            state.monotonic = false;
        }
    }

    let idx = match chapter {
        Some(i) => i,
        None => {
            ctx.chapters.push(Default::default());
            ctx.chapters.len() - 1
        }
    };
    let ch = &mut ctx.chapters[idx];
    dict_set_vec(&mut ch.metadata, "title", title);
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
    Some(idx)
}

// ---------------------------------------------------------------------------
// URL helpers: ff_url_decompose / ff_make_absolute_url2 / safe_filename
// ---------------------------------------------------------------------------

/// `URLComponents` (libavformat/url.h) as byte offsets into the URL. The
/// `url_component_end_*` macros map to the next component's start:
/// `scheme_end == authority`, `authority_end == userinfo`,
/// `authority_full_end == path`, `path_end == query`, `query_end == fragment`,
/// `fragment_end == end`.
#[derive(Debug, Clone, Copy)]
struct UrlComponents {
    url: usize,
    scheme: usize,
    authority: usize,
    userinfo: usize,
    host: usize,
    port: usize,
    path: usize,
    query: usize,
    fragment: usize,
    end: usize,
}

impl UrlComponents {
    fn scheme_end(&self) -> usize {
        self.authority
    }
    fn authority_end(&self) -> usize {
        self.userinfo
    }
    fn authority_full_end(&self) -> usize {
        self.path
    }
    fn path_end(&self) -> usize {
        self.query
    }
    fn query_end(&self) -> usize {
        self.fragment
    }
    fn fragment_end(&self) -> usize {
        self.end
    }
    fn have_scheme(&self) -> bool {
        self.scheme_end() > self.scheme
    }
    fn have_authority(&self) -> bool {
        self.authority_end() > self.authority
    }
    fn have_path(&self) -> bool {
        self.path_end() > self.path
    }
    fn have_query(&self) -> bool {
        self.query_end() > self.query
    }
    fn have_fragment(&self) -> bool {
        self.fragment_end() > self.fragment
    }
}

/// `find_delim()`: first offset in `[cur, end)` whose byte is in `delim`.
fn find_delim(delim: &[u8], cur: usize, end: usize, url: &[u8]) -> usize {
    let mut c = cur;
    while c < end && !delim.contains(&url[c]) {
        c += 1;
    }
    c
}

/// `ff_url_decompose()` (libavformat/url.c).
fn ff_url_decompose(url: &[u8], end: Option<usize>) -> Result<UrlComponents, i32> {
    let end = end.unwrap_or(url.len());
    let mut uc = UrlComponents {
        url: 0,
        scheme: 0,
        authority: 0,
        userinfo: 0,
        host: 0,
        port: 0,
        path: 0,
        query: 0,
        fragment: 0,
        end,
    };
    let mut cur = 0usize;

    /* scheme */
    uc.scheme = cur;
    let p = find_delim(b":/?#", cur, end, url);
    if p < end && url[p] == b':' {
        cur = p + 1;
    }

    /* authority */
    uc.authority = cur;
    if end - cur >= 2 && url[cur] == b'/' && url[cur + 1] == b'/' {
        cur += 2;
        let aend = find_delim(b"/?#", cur, end, url);

        /* userinfo */
        uc.userinfo = cur;
        let p = find_delim(b"@", cur, aend, url);
        if p < aend && url[p] == b'@' {
            cur = p + 1;
        }

        /* host */
        uc.host = cur;
        if cur < end && url[cur] == b'[' {
            /* hello IPv6, thanks for using colons! */
            let p = find_delim(b"]", cur, aend, url);
            if p >= aend || url[p] != b']' {
                return Err(AVERROR_EINVAL);
            }
            if p + 1 < aend && url[p + 1] != b':' {
                return Err(AVERROR_EINVAL);
            }
            cur = p + 1;
        } else {
            cur = find_delim(b":", cur, aend, url);
        }

        /* port */
        uc.port = cur;
        cur = aend;
    } else {
        uc.userinfo = cur;
        uc.host = cur;
        uc.port = cur;
    }

    /* path */
    uc.path = cur;
    cur = find_delim(b"?#", cur, end, url);

    /* query */
    uc.query = cur;
    if cur < end && url[cur] == b'?' {
        cur = find_delim(b"#", cur, end, url);
    }

    /* fragment */
    uc.fragment = cur;

    uc.end = end;
    Ok(uc)
}

/// `is_fq_dos_path()` (libavformat/url.c).
fn is_fq_dos_path(path: &[u8]) -> bool {
    let b = |i: usize| path.get(i).copied().unwrap_or(0);
    if b(0).is_ascii_alphabetic() && b(1) == b':' && (b(2) == b'/' || b(2) == b'\\') {
        return true;
    }
    if (b(0) == b'/' || b(0) == b'\\') && (b(1) == b'/' || b(1) == b'\\') {
        return true;
    }
    false
}

/// `append_path()` (libavformat/url.c): append the path slice
/// `url[in_start..in_end]` to `out`, resolving `.` / `..` components.
/// `root` is the output index just past the leading `/` (the C `root`
/// argument). Returns `AVERROR(ENOMEM)` where C's size check fails (never
/// with an unbounded `Vec`).
fn append_path(
    out: &mut Vec<u8>,
    root: usize,
    in_start: usize,
    in_end: usize,
    url: &[u8],
) -> Result<(), i32> {
    let mut in_ = in_start;
    if in_ < in_end && url[in_] == b'/' {
        in_ += 1; /* already taken care of */
    }
    while in_ < in_end {
        let d = find_delim(b"/", in_, in_end, url);
        let next = d + usize::from(d < in_end && url[d] == b'/');
        if d - in_ == 1 && url[in_] == b'.' {
            /* skip */
        } else if d - in_ == 2 && url[in_] == b'.' && url[in_ + 1] == b'.' {
            /* pop: the C loop is `while (out > root && (--out)[-1] != '/')` */
            if out.len() > root + 1 {
                while out.len() > root {
                    out.pop();
                    if out.last() == Some(&b'/') {
                        break;
                    }
                }
            }
        } else {
            out.extend_from_slice(&url[in_..next]);
        }
        in_ = next;
    }
    Ok(())
}

/// `ff_make_absolute_url2()` (libavformat/url.c). The C `size` bound is not
/// enforced (unbounded `Vec`); malformed URLs produce the C error-buffer
/// text `invalid:syntax_error`.
fn ff_make_absolute_url2(base_in: &str, rel: &str, handle_dos_paths: bool) -> String {
    let mut base: &str = base_in;
    let mut base_separators: &[u8] = b"/";

    if handle_dos_paths {
        let bb = base.as_bytes();
        let ub0 = match ff_url_decompose(bb, None) {
            Ok(u) => u,
            Err(_) => return "invalid:syntax_error".to_string(),
        };
        if is_fq_dos_path(bb) || base.starts_with("file:") || ub0.path == ub0.url {
            base_separators = b"/\\";
            if is_fq_dos_path(rel.as_bytes()) {
                base = "";
            }
        }
    }

    let ub = match ff_url_decompose(base.as_bytes(), None) {
        Ok(u) => u,
        Err(_) => return "invalid:syntax_error".to_string(),
    };
    let uc = match ff_url_decompose(rel.as_bytes(), None) {
        Ok(u) => u,
        Err(_) => return "invalid:syntax_error".to_string(),
    };
    let base_bytes = base.as_bytes();
    let rel_bytes = rel.as_bytes();

    /* KEEP(component, also) */
    let mut keep = ub.url;
    let mut simplify_path = false;
    if uc.scheme_end() == uc.url && ub.scheme_end() > keep {
        keep = ub.scheme_end();
    }
    if uc.authority_full_end() == uc.url && ub.authority_full_end() > keep {
        keep = ub.authority_full_end();
        simplify_path = true;
    }
    if uc.path_end() == uc.url && ub.path_end() > keep {
        keep = ub.path_end();
    }
    if uc.query_end() == uc.url && ub.query_end() > keep {
        keep = ub.query_end();
    }
    if uc.fragment_end() == uc.url && ub.fragment_end() > keep {
        keep = ub.fragment_end();
    }

    let mut out: Vec<u8> = Vec::new();
    /* COPY(ub.url, keep); COPY(uc.url, uc.path); */
    out.extend_from_slice(&base_bytes[ub.url..keep]);
    out.extend_from_slice(&rel_bytes[uc.url..uc.path]);

    let mut use_base_path = ub.have_path() && keep <= ub.path;
    if uc.path > uc.url {
        use_base_path = false;
    }
    if uc.have_path() && rel_bytes[uc.path] == b'/' {
        use_base_path = false;
    }
    let mut base_path_end = ub.path_end();
    if use_base_path && uc.have_path() {
        while base_path_end > ub.path && !base_separators.contains(&base_bytes[base_path_end - 1])
        {
            base_path_end -= 1;
        }
    }
    if keep > ub.path {
        simplify_path = false;
    }
    if uc.have_scheme() {
        simplify_path = false;
    }
    if uc.have_authority() {
        simplify_path = true;
    }
    /* No path at all, leave it */
    if !use_base_path && !uc.have_path() {
        simplify_path = false;
    }

    if simplify_path {
        out.push(b'/'); /* COPY(root, root + 1) */
        let root = out.len(); /* path = out */
        if use_base_path {
            let _ = append_path(&mut out, root, ub.path, base_path_end, base_bytes);
        }
        if uc.have_path() {
            let _ = append_path(&mut out, root, uc.path, uc.path_end(), rel_bytes);
        }
    } else {
        if use_base_path {
            out.extend_from_slice(&base_bytes[ub.path..base_path_end]);
        }
        out.extend_from_slice(&rel_bytes[uc.path..uc.path_end()]);
    }

    /* COPY(uc.url_component_end_path, uc.end); *out = 0; */
    out.extend_from_slice(&rel_bytes[uc.path_end()..uc.end]);
    String::from_utf8_lossy(&out).into_owned()
}

/// `ff_make_absolute_url()` with `handle_dos_paths = HAVE_DOS_PATHS`.
fn make_absolute_url(base: &str, rel: &str) -> String {
    ff_make_absolute_url2(base, rel, cfg!(windows))
}

/// `safe_filename()` (concatdec.c): `A-Za-z0-9_-` plus `.` and `/` (the
/// latter two only after the first byte of a path component).
fn safe_filename(f: &str) -> bool {
    let bytes = f.as_bytes();
    let mut start = 0usize;
    for (i, &c) in bytes.iter().enumerate() {
        /* A-Za-z0-9_- */
        let lower = c | 32;
        let ok = lower.wrapping_sub(b'a') < 26
            || c.wrapping_sub(b'0') < 10
            || c == b'_'
            || c == b'-';
        if !ok {
            if i == start {
                return false;
            } else if c == b'/' {
                start = i + 1;
            } else if c != b'.' {
                return false;
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Script line reading / tokenising
// ---------------------------------------------------------------------------

/// `ff_read_line_to_bprint_overwrite(pb, &bp)` in line mode: read one line
/// up to (excluding) CR / LF / NUL. A CR not followed by LF is pushed back
/// (CRLF is consumed as one terminator). Returns `Ok(None)` at EOF with no
/// data, `Ok(Some(line))` otherwise (an empty line is `Some("")`).
fn read_script_line(io: &mut dyn AvioRead) -> Result<Option<String>, i32> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        let mut b = [0u8; 1];
        let n = io.avio_read(&mut b)?;
        if n == 0 {
            if out.is_empty() {
                return Ok(None);
            }
            break;
        }
        let c = b[0];
        if c == b'\r' || c == b'\n' || c == 0 {
            if c == b'\r' {
                let mut nb = [0u8; 1];
                let nn = io.avio_read(&mut nb)?;
                if nn != 0 && nb[0] != b'\n' {
                    // push back the non-LF byte (best effort, like avio_skip(-1))
                    let _ = io.avio_seek(-1, 1);
                }
            }
            break;
        }
        out.push(c);
    }
    Ok(Some(String::from_utf8_lossy(&out).into_owned()))
}

/// `get_keyword(uint8_t **cursor)`: skip `SPACE_CHARS`, return the next
/// token (up to `SPACE_CHARS`) and advance the cursor past the token, its
/// delimiter and the following `SPACE_CHARS`. The C version NUL-terminates
/// the token in place; slices make that a no-op here.
fn get_keyword<'a>(line: &'a str, pos: &mut usize) -> &'a str {
    let bytes = line.as_bytes();
    while *pos < bytes.len() && SPACE_CHARS.contains(&bytes[*pos]) {
        *pos += 1;
    }
    let start = *pos;
    while *pos < bytes.len() && !SPACE_CHARS.contains(&bytes[*pos]) {
        *pos += 1;
    }
    let tok = &line[start..*pos];
    if *pos < bytes.len() {
        *pos += 1; /* the NUL write + cursor increment */
        while *pos < bytes.len() && SPACE_CHARS.contains(&bytes[*pos]) {
            *pos += 1;
        }
    }
    tok
}

// ---------------------------------------------------------------------------
// Directive syntax table
// ---------------------------------------------------------------------------

/// `ParseSyntax` (concatdec.c). `args` is the `char[MAX_ARGS]` argument
/// specifier string (`d`uration, `i`nteger, k`eyword`, `s`tring).
#[derive(Debug, Clone, Copy)]
struct ParseSyntax {
    keyword: &'static str,
    args: &'static str,
    flags: u8,
}

/// `DIR_*` — identified by keyword (the C table is indexed by the enum).
const SYNTAX: &[ParseSyntax] = &[
    ParseSyntax {
        keyword: "ffconcat",
        args: "kk",
        flags: 0,
    },
    ParseSyntax {
        keyword: "file",
        args: "s",
        flags: 0,
    },
    ParseSyntax {
        keyword: "duration",
        args: "d",
        flags: NEEDS_FILE,
    },
    ParseSyntax {
        keyword: "inpoint",
        args: "d",
        flags: NEEDS_FILE,
    },
    ParseSyntax {
        keyword: "outpoint",
        args: "d",
        flags: NEEDS_FILE,
    },
    ParseSyntax {
        keyword: "file_packet_meta",
        args: "ks",
        flags: NEEDS_FILE,
    },
    ParseSyntax {
        keyword: "file_packet_metadata",
        args: "s",
        flags: NEEDS_FILE,
    },
    ParseSyntax {
        keyword: "option",
        args: "ks",
        flags: NEEDS_FILE | NEEDS_UNSAFE,
    },
    ParseSyntax {
        keyword: "stream",
        args: "",
        flags: 0,
    },
    ParseSyntax {
        keyword: "exact_stream_id",
        args: "i",
        flags: NEEDS_STREAM,
    },
    ParseSyntax {
        keyword: "stream_meta",
        args: "ks",
        flags: NEEDS_STREAM,
    },
    ParseSyntax {
        keyword: "stream_codec",
        args: "k",
        flags: NEEDS_STREAM,
    },
    ParseSyntax {
        keyword: "stream_extradata",
        args: "k",
        flags: NEEDS_STREAM,
    },
    ParseSyntax {
        keyword: "chapter",
        args: "idd",
        flags: 0,
    },
];

// ---------------------------------------------------------------------------
// Sub-file registry (the local demuxer set)
// ---------------------------------------------------------------------------

/// One open sub-file (`cat->avf` in C): the demuxer instance, its context
/// and its AVIO.
struct SubInput {
    demux: Box<dyn InputFormat + Send>,
    ctx: AVFormatContext,
    io: Box<dyn AvioRead + Send>,
}

/// Constructor of a registered sub-file demuxer.
type SubDemuxerCtor = fn() -> Box<dyn InputFormat + Send>;

/// The local sub-file demuxer registry, in probe order (ties keep the
/// first, like `probe_input_format_internal`'s `score > score_max`).
const SUB_DEMUXERS: &[(&str, SubDemuxerCtor)] = &[
    (
        "yuv4mpegpipe",
        || Box::new(Yuv4mpegDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "gif",
        || Box::new(GifDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "ico",
        || Box::new(IcoDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "adx",
        || Box::new(AdxDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "tak",
        || Box::new(TakDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "vqf",
        || Box::new(VqfDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "wsd",
        || Box::new(WsdDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "siff",
        || Box::new(SiffDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
    (
        "smjpeg",
        || Box::new(SmjpegDemuxer::new()) as Box<dyn InputFormat + Send>,
    ),
];

/// Probe the sub-file bytes against the local registry (simplified
/// `av_probe_input_format3`: highest score wins, ties keep the first).
fn probe_sub_format(data: &[u8]) -> Option<&'static str> {
    let mut best: Option<(i32, &'static str)> = None;
    for (name, ctor) in SUB_DEMUXERS {
        let d = ctor();
        let s = d.probe(data);
        if s > 0 && best.map_or(true, |(bs, _)| s > bs) {
            best = Some((s, *name));
        }
    }
    best.map(|(_, n)| n)
}

/// `av_parse_image_size`-style `WxH` parse (used for the rawvideo
/// `video_size` option).
fn parse_image_size(s: &str) -> Option<(i32, i32)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

/// Construct the `rawvideo` demuxer from the script `option` dictionary
/// (`video_size`, `pixel_format`, `framerate`), mirroring the AVOptions the
/// C rawvideo demuxer reads from the `avformat_open_input` options dict.
fn rawvideo_from_options(options: Option<&AVDictionary>) -> RawvideoDemuxer {
    let mut width = 0i32;
    let mut height = 0i32;
    let mut pix_fmt = -1i32; // AV_PIX_FMT_NONE
    let mut fps = AVRational::new(0, 0);
    if let Some(opts) = options {
        for e in opts.entries() {
            match e.key.as_str() {
                "video_size" => {
                    if let Some(v) = &e.value {
                        if let Some((w, h)) = parse_image_size(v) {
                            width = w;
                            height = h;
                        }
                    }
                }
                "pixel_format" => {
                    if let Some(v) = &e.value {
                        if let Some(p) = rustmpeg_util::av_pix_fmt_from_name(v) {
                            pix_fmt = p;
                        }
                    }
                }
                "framerate" => {
                    if let Some(v) = &e.value {
                        if let Ok(r) = rustmpeg_util::opt::av_parse_video_rate(v) {
                            fps = r;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    RawvideoDemuxer::new(pix_fmt, width, height, fps)
}

/// Open a script file URL with the local demuxer set (`avformat_open_input`
/// + `avformat_find_stream_info` analogue). Only `file:` / plain paths and
/// the Rust-side `mem:` (hex) protocol are supported.
fn open_sub_file(
    url: &str,
    options: Option<&AVDictionary>,
    outer: &AVFormatContext,
) -> Result<SubInput, i32> {
    let mut io: Box<dyn AvioRead + Send> = if let Some(payload) = url.strip_prefix("mem:") {
        // Rust-side mem protocol: hex-decoded payload (url.rs `mem_open`).
        let mut data = Vec::new();
        let hb = payload.as_bytes();
        if hb.len() % 2 != 0 {
            return Err(AVERROR_EINVAL);
        }
        for pair in hb.chunks_exact(2) {
            let hi = (pair[0] as char).to_digit(16).ok_or(AVERROR_EINVAL)?;
            let lo = (pair[1] as char).to_digit(16).ok_or(AVERROR_EINVAL)?;
            data.push((hi * 16 + lo) as u8);
        }
        Box::new(rustmpeg_format_core::avio::MemoryIo::from_slice(&data))
    } else {
        let path = url.strip_prefix("file:").unwrap_or(url);
        Box::new(FileIo::open(path).map_err(|_| AVERROR_EIO)?)
    };

    // av_probe_input_buffer2: read the probe window, then rewind.
    let mut probe_buf = vec![0u8; 4096];
    let n = io
        .as_mut()
        .avio_read(&mut probe_buf)
        .map_err(|_| AVERROR_EIO)?;
    probe_buf.truncate(n);
    io.as_mut()
        .avio_seek(0, 0)
        .map_err(|_| AVERROR_EIO)?;

    // Probe, then extension matching (rawvideo has no read_probe upstream).
    let fmt_name = probe_sub_format(&probe_buf).or_else(|| {
        if rustmpeg_format_core::format::av_match_ext(Some(url), "yuv") != 0 {
            Some("rawvideo")
        } else {
            None
        }
    });
    let mut demux: Box<dyn InputFormat + Send> = match fmt_name {
        Some("rawvideo") => Box::new(rawvideo_from_options(options)),
        Some(name) => SUB_DEMUXERS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, ctor)| ctor())
            .ok_or(AVERROR_DEMUXER_NOT_FOUND)?,
        None => return Err(AVERROR_DEMUXER_NOT_FOUND),
    };

    let mut ctx = AVFormatContext::new(url);
    // cat->avf->flags |= avf->flags & ~AVFMT_FLAG_CUSTOM_IO
    ctx.flags = outer.flags & !rustmpeg_format_core::context::flags::CUSTOM_IO;
    // ff_copy_whiteblacklists(cat->avf, avf): protocol/codec/format
    // whitelists + recursion_limit - 1 (returns AVERROR_INVALIDDATA when the
    // recursion limit is exhausted).
    let ret = rustmpeg_format_core::avformat::ff_copy_whiteblacklists(&mut ctx, outer);
    if ret < 0 {
        return Err(ret);
    }

    demux.read_header(&mut ctx, &mut *io)?;
    // avformat_find_stream_info analogue (see module docs).
    ctx.deduce_timing();
    Ok(SubInput { demux, ctx, io })
}

// ---------------------------------------------------------------------------
// ConcatDemuxer
// ---------------------------------------------------------------------------

/// The `concat` demuxer (`ConcatContext`). The AVOptions are public fields
/// so callers (and tests) can set them like `av_opt_set`.
pub struct ConcatDemuxer {
    /// `safe` (default 1).
    pub safe: bool,
    /// `auto_convert` (default 1).
    pub auto_convert: bool,
    /// `segment_time_metadata` (default 0).
    pub segment_time_metadata: bool,
    /// `chapter_per_file` (default 0).
    pub chapter_per_file: bool,

    files: Vec<ConcatFile>,
    /// `cur_file` (index into `files`; C keeps a pointer).
    cur_file: usize,
    /// `avf` (the currently open sub-file).
    avf: Option<SubInput>,
    eof: bool,
    seekable: bool,
    stream_match_mode: ConcatMatchMode,
    chapter_ids: ChapterIdState,
}

impl ConcatDemuxer {
    /// `avformat_alloc_context` + the AVOption defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            safe: true,
            auto_convert: true,
            segment_time_metadata: false,
            chapter_per_file: false,
            files: Vec::new(),
            cur_file: 0,
            avf: None,
            eof: false,
            seekable: false,
            stream_match_mode: ConcatMatchMode::OneToOne,
            chapter_ids: ChapterIdState::default(),
        }
    }

    /// `add_file()`: safe-check, URL resolution and zeroed `ConcatFile`
    /// append. Returns the new file index.
    fn add_file(&mut self, ctx: &mut AVFormatContext, filename: String) -> Result<usize, i32> {
        if self.safe && !safe_filename(&filename) {
            return Err(AVERROR_EPERM);
        }

        let url = {
            let registry = UrlProtocolRegistry::with_default_protocols();
            let proto = avio_find_protocol_name(&filename, &registry);
            let is_proto = proto.is_some_and(|p| {
                filename.starts_with(p)
                    && filename[p.len()..]
                        .starts_with([':', ','])
            });
            if is_proto {
                filename
            } else {
                make_absolute_url(&ctx.url, &filename)
            }
        };

        self.files.push(ConcatFile::new(url));
        Ok(self.files.len() - 1)
    }

    /// `copy_stream_props()`.
    fn copy_stream_props(st: &mut AVStream, source_st: &AVStream) -> Result<(), i32> {
        if st.codecpar.codec_id != AV_CODEC_ID_NONE || source_st.codecpar.codec_id == AV_CODEC_ID_NONE
        {
            if st.codecpar.extradata.len() < source_st.codecpar.extradata.len() {
                st.codecpar.extradata = vec![0u8; source_st.codecpar.extradata.len()];
            }
            st.codecpar.extradata[..source_st.codecpar.extradata.len()]
                .copy_from_slice(&source_st.codecpar.extradata);
            return Ok(());
        }
        avcodec_parameters_copy(&mut st.codecpar, &source_st.codecpar)?;
        st.r_frame_rate = source_st.r_frame_rate;
        st.avg_frame_rate = source_st.avg_frame_rate;
        st.sample_aspect_ratio = source_st.sample_aspect_ratio;
        avpriv_set_pts_info(
            st,
            64,
            source_st.time_base.num as u32,
            source_st.time_base.den as u32,
        );
        dict_copy_vec(&mut st.metadata, &source_st.metadata);
        Ok(())
    }

    /// `detect_stream_specific()`. The `h264_mp4toannexb` auto-conversion is
    /// not available (no BSF crate); see module docs.
    fn detect_stream_specific(&mut self, _ctx: &mut AVFormatContext, idx: usize) -> Result<(), i32> {
        let st = &self.avf.as_ref().unwrap().ctx.streams[idx];
        if self.auto_convert && st.codecpar.codec_id == AV_CODEC_ID_H264 {
            let ed = &st.codecpar.extradata;
            let already_annexb = ed.is_empty()
                || (ed.len() >= 3
                    && u32::from_be_bytes([0, ed[0], ed[1], ed[2]]) == 1)
                || (ed.len() >= 4
                    && u32::from_be_bytes([ed[0], ed[1], ed[2], ed[3]]) == 1);
            if already_annexb {
                return Ok(());
            }
            // av_bsf_get_by_name("h264_mp4toannexb") + the conversion are not
            // ported (rustmpeg-bsf is not a dependency of this crate).
            return Err(AVERROR_BSF_NOT_FOUND);
        }
        Ok(())
    }

    /// `match_streams_one_to_one()`.
    fn match_streams_one_to_one(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let sub_nb = self.avf.as_ref().unwrap().ctx.streams.len();
        let cur = self.cur_file;
        let start = self.files[cur].nb_streams;
        for i in start..sub_nb {
            if ctx.streams.len() <= i {
                ctx.new_stream();
            }
            {
                let sub_st = &self.avf.as_ref().unwrap().ctx.streams[i];
                let st = &mut ctx.streams[i];
                Self::copy_stream_props(st, sub_st)?;
            }
            self.files[cur].streams[i].out_stream_index = i as i32;
        }
        Ok(())
    }

    /// `match_streams_exact_id()`.
    fn match_streams_exact_id(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let sub_nb = self.avf.as_ref().unwrap().ctx.streams.len();
        let cur = self.cur_file;
        let start = self.files[cur].nb_streams;
        for i in start..sub_nb {
            let sub_id = self.avf.as_ref().unwrap().ctx.streams[i].id;
            for j in 0..ctx.streams.len() {
                if ctx.streams[j].id == sub_id {
                    {
                        let sub_st = &self.avf.as_ref().unwrap().ctx.streams[i];
                        let st = &mut ctx.streams[j];
                        Self::copy_stream_props(st, sub_st)?;
                    }
                    self.files[cur].streams[i].out_stream_index = j as i32;
                }
            }
        }
        Ok(())
    }

    /// `match_streams()`.
    fn match_streams(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let sub_nb = self.avf.as_ref().map_or(0, |s| s.ctx.streams.len());
        let cur = self.cur_file;
        if self.files[cur].nb_streams >= sub_nb {
            return Ok(());
        }
        // av_realloc + memset: the new ConcatStream entries start at
        // out_stream_index = -1 (the C loop sets them before matching).
        while self.files[cur].streams.len() < sub_nb {
            self.files[cur].streams.push(ConcatStream {
                out_stream_index: -1,
            });
        }
        for i in self.files[cur].nb_streams..sub_nb {
            self.detect_stream_specific(ctx, i)?;
        }
        match self.stream_match_mode {
            ConcatMatchMode::OneToOne => self.match_streams_one_to_one(ctx)?,
            ConcatMatchMode::ExactId => self.match_streams_exact_id(ctx)?,
        }
        self.files[cur].nb_streams = sub_nb;
        Ok(())
    }

    /// `get_best_effort_duration()`.
    fn get_best_effort_duration(file: &ConcatFile, avf: &AVFormatContext) -> i64 {
        if file.user_duration != AV_NOPTS_VALUE {
            return file.user_duration;
        }
        if file.outpoint != AV_NOPTS_VALUE {
            return av_sat_sub64(file.outpoint, file.file_inpoint);
        }
        if avf.duration > 0 {
            return av_sat_sub64(
                avf.duration,
                file.file_inpoint.wrapping_sub(file.file_start_time),
            );
        }
        if file.next_dts != AV_NOPTS_VALUE {
            return file.next_dts.wrapping_sub(file.file_inpoint);
        }
        AV_NOPTS_VALUE
    }

    /// `probe_file()`: open the sub-file and place it on the timeline
    /// (leaving the output streams alone).
    fn probe_file(&mut self, ctx: &mut AVFormatContext, fileno: usize) -> Result<(), i32> {
        // if (cat->avf) avformat_close_input(&cat->avf);
        self.avf = None;

        let url = self.files[fileno].url.clone();
        let options = self.files[fileno].options.clone();
        let sub = open_sub_file(&url, options.as_ref(), &*ctx)?;
        self.avf = Some(sub);
        self.cur_file = fileno;

        let start_time = if fileno == 0 {
            0
        } else {
            let prev = &self.files[fileno - 1];
            prev.start_time.wrapping_add(prev.duration)
        };
        let (file_start_time, file_inpoint, duration) = {
            let sub = self.avf.as_ref().unwrap();
            let file_start_time = if sub.ctx.start_time == AV_NOPTS_VALUE {
                0
            } else {
                sub.ctx.start_time
            };
            let file_inpoint = {
                let f = &self.files[fileno];
                if f.inpoint == AV_NOPTS_VALUE {
                    file_start_time
                } else {
                    f.inpoint
                }
            };
            let duration = Self::get_best_effort_duration(&self.files[fileno], &sub.ctx);
            (file_start_time, file_inpoint, duration)
        };
        let f = &mut self.files[fileno];
        f.start_time = start_time;
        f.file_start_time = file_start_time;
        f.file_inpoint = file_inpoint;
        f.duration = duration;
        Ok(())
    }

    /// `try_seek()` / `avformat_seek_file()` on the current sub-file.
    ///
    /// The interval (`min_ts`/`ts`/`max_ts`, AV_TIME_BASE units) is offset by
    /// `start_time - file_inpoint` and, for `stream >= 0`, rescaled to the
    /// sub-file stream's time base with `ff_rescale_interval` (literal). The
    /// final `avformat_seek_file` is reduced to the local
    /// `InputFormat::read_seek` in [`Self::seek_sub_file`].
    fn try_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        stream: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let (start_time, file_inpoint) = {
            let f = &self.files[self.cur_file];
            (f.start_time, f.file_inpoint)
        };
        let t0 = start_time.wrapping_sub(file_inpoint);
        let ts = ts.wrapping_sub(t0);
        let min_ts = if min_ts == i64::MIN {
            i64::MIN
        } else {
            min_ts.wrapping_sub(t0)
        };
        let max_ts = if max_ts == i64::MAX {
            i64::MAX
        } else {
            max_ts.wrapping_sub(t0)
        };
        let mut min_ts = min_ts;
        let mut ts = ts;
        let mut max_ts = max_ts;
        if stream >= 0 {
            let sub_nb = self.avf.as_ref().map_or(0, |s| s.ctx.streams.len()) as i32;
            if stream >= sub_nb {
                return Err(AVERROR_EIO);
            }
            let tb = self.avf.as_ref().unwrap().ctx.streams[stream as usize].time_base;
            rustmpeg_format_core::seek::ff_rescale_interval(
                AV_TIME_BASE_Q,
                tb,
                &mut min_ts,
                &mut ts,
                &mut max_ts,
            );
        }
        self.seek_sub_file(stream, min_ts, ts, max_ts, flags)
    }

    /// `avformat_seek_file(cat->avf, stream, min_ts, ts, max_ts, flags)`
    /// reduced to the local [`InputFormat::read_seek`] (see module docs).
    ///
    /// The C old-API fallback (the sub-demuxer has no `read_seek2`) derives
    /// `dir = (ts - min_ts) > (max_ts - ts) ? AVSEEK_FLAG_BACKWARD : 0` and
    /// hands it to the demuxer's `read_seek`; frame-based demuxers
    /// (yuv4mpeg) clamp the timestamp back one tick on
    /// `AVSEEK_FLAG_BACKWARD`. The local `read_seek` cannot carry flags, so
    /// that clamp is emulated here. `stream < 0` rescales the timestamp
    /// from AV_TIME_BASE to the default (first) stream's time base, like
    /// `seek_frame_internal`.
    fn seek_sub_file(
        &mut self,
        stream: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let _ = flags;
        let backward = (ts as u64).wrapping_sub(min_ts as u64)
            > (max_ts as u64).wrapping_sub(ts as u64);
        let sub = self.avf.as_mut().ok_or(AVERROR_EIO)?;
        let mut timestamp = ts;
        if stream < 0 {
            let tb = sub
                .ctx
                .streams
                .first()
                .map_or(AV_TIME_BASE_Q, |s| s.time_base);
            timestamp = rustmpeg_util::av_rescale(
                timestamp,
                i64::from(tb.den),
                AV_TIME_BASE * i64::from(tb.num),
            );
        }
        if backward {
            timestamp = timestamp.wrapping_sub(1).max(0);
        }
        sub.demux
            .read_seek(&mut sub.ctx, &mut *sub.io, timestamp, false)
    }

    /// `real_seek()`. `cur_avf` is the saved sub-context (C passes it so
    /// the same-file path can restore it without re-opening).
    fn real_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        stream: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
        cur_avf: &mut Option<SubInput>,
    ) -> Result<(), i32> {
        if stream >= 0 {
            if stream >= ctx.streams.len() as i32 {
                return Err(AVERROR_EINVAL);
            }
        }

        let mut left = 0usize;
        let mut right = self.files.len();

        /* Always support seek to start */
        if ts <= 0 {
            right = 1;
        } else if !self.seekable {
            return Err(AVERROR_ESPIPE); /* XXX: can we use it? */
        }

        while right - left > 1 {
            let mid = (left + right) / 2;
            if ts < self.files[mid].start_time {
                right = mid;
            } else {
                left = mid;
            }
        }

        if self.cur_file != left {
            self.open_file(ctx, left)?;
        } else {
            self.avf = std::mem::take(cur_avf);
        }

        let mut ret = self.try_seek(ctx, stream, min_ts, ts, max_ts, flags);
        if ret.is_err() && left + 1 < self.files.len() && self.files[left + 1].start_time < max_ts
        {
            if self.cur_file == left {
                // C sets cat->avf = NULL here to leak the old context (so a
                // failed fallback can restore it); this port drops it (see
                // module docs).
                self.avf = None;
            }
            self.open_file(ctx, left + 1)?;
            ret = self.try_seek(ctx, stream, min_ts, ts, max_ts, flags);
        }
        ret
    }

    /// `concat_seek()`.
    fn concat_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        stream: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let cur_file_saved = self.cur_file;
        let mut cur_avf_saved = self.avf.take();

        if flags & (AVSEEK_FLAG_BYTE | AVSEEK_FLAG_FRAME) != 0 {
            return Err(AVERROR_ENOSYS);
        }

        let ret = self.real_seek(
            ctx,
            stream,
            min_ts,
            ts,
            max_ts,
            flags,
            &mut cur_avf_saved,
        );
        if ret.is_err() {
            if self.cur_file != cur_file_saved {
                self.avf = None; // avformat_close_input(&cat->avf)
            }
            // C's `cat->avf = cur_avf_saved` is a self-assignment no-op on
            // the same-file path (real_seek already restored it); only
            // restore when the saved context is still owned here.
            if cur_avf_saved.is_some() {
                self.avf = cur_avf_saved;
            }
            self.cur_file = cur_file_saved;
        } else {
            if self.cur_file != cur_file_saved {
                drop(cur_avf_saved); // avformat_close_input(&cur_avf_saved)
            }
            self.eof = false;
        }
        ret
    }

    /// `open_file()`.
    fn open_file(&mut self, ctx: &mut AVFormatContext, fileno: usize) -> Result<(), i32> {
        self.probe_file(ctx, fileno)?;

        if self.segment_time_metadata {
            let (start_time, duration) = {
                let f = &self.files[fileno];
                (f.start_time, f.duration)
            };
            let f = &mut self.files[fileno];
            av_dict_set_int(
                &mut f.metadata,
                Some("lavf.concatdec.start_time"),
                start_time,
                0,
            );
            if duration != AV_NOPTS_VALUE {
                av_dict_set_int(
                    &mut f.metadata,
                    Some("lavf.concatdec.duration"),
                    duration,
                    0,
                );
            }
        }

        self.match_streams(ctx)?;

        let inpoint = self.files[fileno].inpoint;
        if inpoint != AV_NOPTS_VALUE {
            // avformat_seek_file(cat->avf, -1, INT64_MIN, inpoint, inpoint, 0)
            self.seek_sub_file(-1, i64::MIN, inpoint, inpoint, 0)?;
        }
        Ok(())
    }

    /// `open_next_file()`.
    fn open_next_file(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let cur = self.cur_file;
        // cat->cur_file->duration = get_best_effort_duration(cat->cur_file, cat->avf);
        let duration = {
            let sub = self.avf.as_ref().unwrap();
            Self::get_best_effort_duration(&self.files[cur], &sub.ctx)
        };
        self.files[cur].duration = duration;

        let fileno = cur + 1;
        if fileno >= self.files.len() {
            self.eof = true;
            return Err(AVERROR_EOF);
        }
        self.open_file(ctx, fileno)
    }

    /// `filter_packet()` — no-op: the `h264_mp4toannexb` BSF is not ported
    /// (see module docs).
    fn filter_packet(&mut self, _ctx: &mut AVFormatContext, _cs: &ConcatStream, _pkt: &mut AVPacket) -> Result<(), i32> {
        Ok(())
    }

    /// `packet_after_outpoint()`.
    fn packet_after_outpoint(&self, pkt: &AVPacket) -> bool {
        let cur = self.cur_file;
        let outpoint = self.files[cur].outpoint;
        if outpoint != AV_NOPTS_VALUE && pkt.dts != AV_NOPTS_VALUE {
            let tb = self.avf.as_ref().unwrap().ctx.streams[pkt.stream_index as usize].time_base;
            return av_compare_ts(pkt.dts, tb, outpoint, AV_TIME_BASE_Q) >= 0;
        }
        false
    }

    /// One `av_read_frame(cat->avf, pkt)`.
    fn sub_read_packet(&mut self) -> Result<AVPacket, i32> {
        let sub = self.avf.as_mut().ok_or(AVERROR_EIO)?;
        sub.demux.read_packet(&mut sub.ctx, &mut *sub.io)
    }

    /// `add_file_chapters()` (`chapter_per_file`).
    fn add_file_chapters(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let mut id: i64 = 0;
        for ch in &ctx.chapters {
            id = id.max(av_sat_add64(ch.id, 1));
        }
        for i in 0..self.files.len() {
            // probe_file(avf, i)
            self.probe_file(ctx, i)?;
            let (start_time, duration, url) = {
                let f = &self.files[i];
                (f.start_time, f.duration, f.url.clone())
            };
            let end = if duration != AV_NOPTS_VALUE {
                av_sat_add64(start_time, duration)
            } else {
                AV_NOPTS_VALUE
            };
            if end == i64::MAX
                || id == i64::MAX
                || (end != AV_NOPTS_VALUE && end < start_time)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            self.files[i].user_duration = duration;
            // title = av_dict_get(cat->avf->metadata, "title", NULL, 0);
            // chapter title = title ? title->value : av_basename(file->url)
            // (a present-but-valueless "title" stays NULL, like C).
            let title: Option<String> = {
                let sub = self.avf.as_ref().unwrap();
                match av_dict_get(sub.ctx.metadata.as_ref(), "title", None, 0) {
                    Some(e) => e.value.clone(),
                    None => Some(av_basename(&url)),
                }
            };
            let chapter = new_chapter(
                ctx,
                &mut self.chapter_ids,
                id,
                AV_TIME_BASE_Q,
                start_time,
                end,
                title.as_deref(),
            );
            let chapter = match chapter {
                Some(c) => c,
                None => return Err(AVERROR_ENOMEM),
            };
            // av_dict_copy(&chapter->metadata, cat->avf->metadata, AV_DICT_DONT_OVERWRITE)
            let sub_meta = self
                .avf
                .as_ref()
                .unwrap()
                .ctx
                .metadata
                .as_ref()
                .map(|m| m.entries().to_vec());
            if let Some(entries) = sub_meta {
                for e in entries {
                    let key = e.key.clone();
                    let val = e.value.clone();
                    let ch = &mut ctx.chapters[chapter];
                    if !ch.metadata.iter().any(|(k, _)| k.eq_ignore_ascii_case(&key)) {
                        if let Some(v) = val {
                            ch.metadata.push((key, v));
                        }
                    }
                }
            }
            if end == AV_NOPTS_VALUE {
                // "Duration of '%s' unknown, no chapters for the files after it"
                break;
            }
            id = av_sat_add64(id, 1);
        }
        // qsort(avf->chapters, ..., compare_chapter_starts)
        ctx.chapters
            .sort_by(|a, b| av_compare_ts(a.start, a.time_base, b.start, b.time_base).cmp(&0));
        Ok(())
    }

    /// `concat_parse_script()`.
    #[allow(unused_assignments)] // line_no is only read by the (unported) av_log diagnostics
    fn parse_script(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut line_no: u32 = 0;
        let mut stream_idx: Option<usize> = None;
        let mut read_err: Option<i32> = None;

        loop {
            let line = match read_script_line(io) {
                Ok(Some(l)) => l,
                Ok(None) => break,
                Err(e) => {
                    read_err = Some(e);
                    break;
                }
            };
            line_no += 1;

            let mut pos = 0usize;
            let keyword = get_keyword(&line, &mut pos);
            if keyword.is_empty() || keyword.starts_with('#') {
                continue;
            }
            let dir = match SYNTAX.iter().find(|d| d.keyword == keyword) {
                Some(d) => *d,
                None => {
                    // "Line %d: unknown keyword '%s'"
                    return Err(AVERROR_INVALIDDATA);
                }
            };

            /* Flags check */
            if dir.flags & NEEDS_UNSAFE != 0 && self.safe {
                // "Line %d: %s not allowed if safe"
                return Err(AVERROR_INVALIDDATA);
            }
            if dir.flags & NEEDS_FILE != 0 && self.files.is_empty() {
                // "Line %d: %s without file"
                return Err(AVERROR_INVALIDDATA);
            }
            if dir.flags & NEEDS_STREAM != 0 && ctx.streams.is_empty() {
                // "Line %d: %s without stream"
                return Err(AVERROR_INVALIDDATA);
            }

            /* Arguments parsing */
            let mut arg_kw: [Option<&str>; MAX_ARGS] = [None; MAX_ARGS];
            let mut arg_int: [i64; MAX_ARGS] = [0; MAX_ARGS];
            let mut arg_str: [Option<String>; MAX_ARGS] = [None, None, None];

            let mut arg = 0usize;
            while arg < MAX_ARGS && arg < dir.args.len() {
                match dir.args.as_bytes()[arg] {
                    b'd' => {
                        let kw = get_keyword(&line, &mut pos);
                        arg_kw[arg] = Some(kw);
                        let mut t = 0i64;
                        if av_parse_time(&mut t, kw, true) < 0 {
                            // "Line %d: invalid duration '%s'"
                            return Err(AVERROR_INVALIDDATA);
                        }
                        arg_int[arg] = t;
                    }
                    b'i' => {
                        let kw = get_keyword(&line, &mut pos);
                        arg_kw[arg] = Some(kw);
                        arg_int[arg] = c_strtol(kw, 0).0 as i64;
                    }
                    b'k' => {
                        let kw = get_keyword(&line, &mut pos);
                        arg_kw[arg] = Some(kw);
                    }
                    b's' => {
                        // av_assert0(!arg_str[arg])
                        let s = av_get_token(&line, &mut pos, SPACE_CHARS_STR);
                        if s.is_empty() {
                            // "Line %d: string required"
                            return Err(AVERROR_INVALIDDATA);
                        }
                        arg_str[arg] = Some(s);
                    }
                    _ => return Err(AVERROR_BUG),
                }
                arg += 1;
            }

            /* Directive action */
            match dir.keyword {
                "ffconcat" => {
                    if arg_kw[0] != Some("version") || arg_kw[1] != Some("1.0") {
                        // "Line %d: invalid version"
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                "file" => {
                    let filename = arg_str[0].take().unwrap_or_default();
                    self.add_file(ctx, filename)?;
                }
                "duration" => {
                    let f = self.files.last_mut().unwrap();
                    f.user_duration = arg_int[0];
                }
                "inpoint" => {
                    let f = self.files.last_mut().unwrap();
                    f.inpoint = arg_int[0];
                }
                "outpoint" => {
                    let f = self.files.last_mut().unwrap();
                    f.outpoint = arg_int[0];
                }
                "file_packet_meta" => {
                    let key = arg_kw[0].unwrap();
                    let val = arg_str[1].take().unwrap_or_default();
                    let f = self.files.last_mut().unwrap();
                    let ret = av_dict_set(
                        &mut f.metadata,
                        Some(key),
                        Some(&val),
                        AV_DICT_DONT_STRDUP_VAL,
                    );
                    if ret < 0 {
                        return Err(ret);
                    }
                }
                "file_packet_metadata" => {
                    let s = arg_str[0].take().unwrap_or_default();
                    let f = self.files.last_mut().unwrap();
                    if av_dict_parse_string(&mut f.metadata, Some(&s), "=", "", 0) < 0 {
                        // "Line %d: failed to parse metadata string"
                        return Err(AVERROR_INVALIDDATA);
                    }
                    // "'file_packet_metadata key=value:key=value' is deprecated, ..."
                }
                "option" => {
                    let key = arg_kw[0].unwrap();
                    let val = arg_str[1].take().unwrap_or_default();
                    let f = self.files.last_mut().unwrap();
                    let ret = av_dict_set(
                        &mut f.options,
                        Some(key),
                        Some(&val),
                        AV_DICT_DONT_STRDUP_VAL,
                    );
                    if ret < 0 {
                        return Err(ret);
                    }
                }
                "stream" => {
                    ctx.new_stream();
                    stream_idx = Some(ctx.streams.len() - 1);
                }
                "exact_stream_id" => {
                    let st = &mut ctx.streams[stream_idx.unwrap()];
                    st.id = arg_int[0] as i32;
                }
                "stream_meta" => {
                    let key = arg_kw[0].unwrap();
                    let val = arg_str[1].take().unwrap_or_default();
                    let st = &mut ctx.streams[stream_idx.unwrap()];
                    dict_set_vec(&mut st.metadata, key, Some(&val));
                }
                "stream_codec" => {
                    let name = arg_kw[0].unwrap();
                    let codec = match avcodec_descriptor_get_by_name(name) {
                        Some(c) => c,
                        None => {
                            // "Line %d: codec '%s' not found"
                            return Err(AVERROR_DECODER_NOT_FOUND);
                        }
                    };
                    let st = &mut ctx.streams[stream_idx.unwrap()];
                    st.codecpar.codec_type = codec.media_type;
                    st.codecpar.codec_id = codec.id;
                }
                "stream_extradata" => {
                    let hex = arg_kw[0].unwrap();
                    let size = ff_hex_to_data(None, hex);
                    let st = &mut ctx.streams[stream_idx.unwrap()];
                    if size < 0 || size >= i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32 {
                        return Err(AVERROR_EINVAL);
                    }
                    let size = size as usize;
                    st.codecpar.extradata = vec![0u8; size];
                    ff_hex_to_data(Some(&mut st.codecpar.extradata), hex);
                }
                "chapter" => {
                    let chapter = new_chapter(
                        ctx,
                        &mut self.chapter_ids,
                        arg_int[0],
                        AV_TIME_BASE_Q,
                        arg_int[1],
                        arg_int[2],
                        None,
                    );
                    if chapter.is_none() {
                        return Err(AVERROR_ENOMEM);
                    }
                }
                _ => return Err(AVERROR_BUG),
            }
        }

        if self.files.is_empty() {
            // "No files to concat" is read_header's job; the C parser only
            // checks that at least one `file` directive ran.
            return Err(AVERROR_INVALIDDATA);
        }

        let last = self.files.last().unwrap();
        if last.inpoint != AV_NOPTS_VALUE && last.outpoint != AV_NOPTS_VALUE {
            if last.inpoint > last.outpoint
                || (last.outpoint as u64).wrapping_sub(last.inpoint as u64) > INT64_MAX_U64
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if let Some(e) = read_err {
            return Err(e);
        }
        let _ = line_no; // read by the (unported) av_log diagnostics
        Ok(())
    }

    /// `concat_read_header()` body (split out so the trait method stays
    /// small).
    fn read_header_impl(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.parse_script(ctx, io)?;
        if self.files.is_empty() {
            // "No files to concat"
            return Err(AVERROR_INVALIDDATA);
        }
        self.stream_match_mode = if !ctx.streams.is_empty() {
            ConcatMatchMode::ExactId
        } else {
            ConcatMatchMode::OneToOne
        };
        if self.chapter_per_file {
            self.add_file_chapters(ctx)?;
        }

        let mut time: i64 = 0;
        let mut i = 0usize;
        while i < self.files.len() {
            if self.files[i].start_time == AV_NOPTS_VALUE {
                self.files[i].start_time = time;
            } else {
                time = self.files[i].start_time;
            }
            if self.files[i].user_duration == AV_NOPTS_VALUE {
                let f = &self.files[i];
                if f.inpoint == AV_NOPTS_VALUE
                    || f.outpoint == AV_NOPTS_VALUE
                    || (f.outpoint as u64).wrapping_sub(f.inpoint as u64)
                        != av_sat_sub64(f.outpoint, f.inpoint) as u64
                {
                    break;
                }
                self.files[i].user_duration = f.outpoint.wrapping_sub(f.inpoint);
            }
            self.files[i].duration = self.files[i].user_duration;
            if (time as u64).wrapping_add(self.files[i].user_duration as u64) > INT64_MAX_U64 {
                return Err(AVERROR_INVALIDDATA);
            }
            time = time.wrapping_add(self.files[i].user_duration);
            i += 1;
        }
        if i == self.files.len() {
            ctx.duration = time;
            self.seekable = true;
        }

        self.open_file(ctx, 0)?;
        Ok(())
    }
}

/// `av_basename()` (libavutil/avstring.c): the part after the last `/`.
fn av_basename(path: &str) -> String {
    match path.rfind('/') {
        Some(i) => path[i + 1..].to_string(),
        None => path.to_string(),
    }
}

impl Default for ConcatDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for ConcatDemuxer {
    /// `concat_probe()`: `memcmp(buf, "ffconcat version 1.0", 20)`.
    fn probe(&self, data: &[u8]) -> i32 {
        if data.len() >= 20 && &data[..20] == b"ffconcat version 1.0" {
            probe_score::MAX
        } else {
            0
        }
    }

    fn name(&self) -> &'static str {
        "concat"
    }

    fn long_name(&self) -> &'static str {
        "Virtual concatenation script"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        ctx.format_name = "concat".to_string();
        ctx.format_long_name = "Virtual concatenation script".to_string();
        self.read_header_impl(ctx, io)
    }

    /// `concat_read_packet()`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.eof {
            return Err(AVERROR_EOF);
        }
        if self.avf.is_none() {
            return Err(AVERROR_EIO);
        }

        loop {
            let pkt_res = self.sub_read_packet();
            let mut pkt = match pkt_res {
                Ok(p) => p,
                Err(e) if e == AVERROR_EOF => {
                    self.open_next_file(ctx)?;
                    continue;
                }
                Err(e) => return Err(e),
            };
            self.match_streams(ctx)?;
            if self.packet_after_outpoint(&pkt) {
                // av_packet_unref(pkt); open_next_file(avf);
                self.open_next_file(ctx)?;
                continue;
            }
            let (out_stream_index, cs) = {
                let cur = self.cur_file;
                let idx = pkt.stream_index as usize;
                let cs = self.files[cur]
                    .streams
                    .get(idx)
                    .copied()
                    .unwrap_or(ConcatStream {
                        out_stream_index: -1,
                    });
                (cs.out_stream_index, cs)
            };
            if out_stream_index < 0 {
                // av_packet_unref(pkt); continue;
                continue;
            }

            self.filter_packet(ctx, &cs, &mut pkt)?;

            // av_log(... "file:%d stream:%d pts:%s ...") — no log context.

            let delta = {
                let cur = self.cur_file;
                let file = &self.files[cur];
                let tb = self.avf.as_ref().unwrap().ctx.streams
                    [pkt.stream_index as usize]
                    .time_base;
                av_rescale_q(
                    file.start_time.wrapping_sub(file.file_inpoint),
                    AV_TIME_BASE_Q,
                    tb,
                )
            };
            if pkt.pts != AV_NOPTS_VALUE {
                pkt.pts = pkt.pts.wrapping_add(delta);
            }
            if pkt.dts != AV_NOPTS_VALUE {
                pkt.dts = pkt.dts.wrapping_add(delta);
            }
            // av_log(... " -> pts:%s ...") — no log context.

            if self.files[self.cur_file].metadata.is_some() {
                let packed_metadata = av_packet_pack_dictionary(
                    self.files[self.cur_file].metadata.as_ref(),
                )
                .ok_or(AVERROR_ENOMEM)?;
                pkt.side_data
                    .push((rustmpeg_util::AV_PKT_DATA_STRINGS_METADATA, packed_metadata));
            }

            // if (cat->cur_file->duration == AV_NOPTS_VALUE && sti->cur_dts != AV_NOPTS_VALUE)
            // sti->cur_dts is not modelled; use the packet's dts + duration
            // (see module docs).
            if self.files[self.cur_file].duration == AV_NOPTS_VALUE && pkt.dts != AV_NOPTS_VALUE {
                let cur_dts = pkt.dts.wrapping_add(pkt.duration);
                let tb = self.avf.as_ref().unwrap().ctx.streams
                    [pkt.stream_index as usize]
                    .time_base;
                let next_dts = av_rescale_q(cur_dts, tb, AV_TIME_BASE_Q);
                let f = &mut self.files[self.cur_file];
                if f.next_dts == AV_NOPTS_VALUE || next_dts > f.next_dts {
                    f.next_dts = next_dts;
                }
            }

            pkt.stream_index = out_stream_index;
            return Ok(pkt);
        }
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // concat_seek rejects AVSEEK_FLAG_BYTE / AVSEEK_FLAG_FRAME.
        if by_bytes {
            return Err(AVERROR_ENOSYS);
        }
        // The local trait passes the timestamp in the first stream's time
        // base; concat_seek works in AV_TIME_BASE units (stream = -1).
        let tb = ctx
            .streams
            .first()
            .map_or(AV_TIME_BASE_Q, |s| s.time_base);
        let ts_us = av_rescale_q(ts, tb, AV_TIME_BASE_Q);
        self.concat_seek(ctx, -1, i64::MIN, ts_us, i64::MAX, 0)
    }

    /// `concat_read_close()`.
    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.avf = None;
        self.files.clear();
        Ok(())
    }
}

/// `concat_probe()` as a free function (the other raw demuxers expose
/// `probe_bytes`).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= 20 && &data[..20] == b"ffconcat version 1.0" {
        probe_score::MAX
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO;
    use rustmpeg_format_core::avio::MemoryIo;

    /// Tiny YUV4MPEG2 file: 2x2 YUV420p, 25 fps, `frames` frames.
    /// Header is 36 bytes; each frame is `FRAME\n` + 6 payload bytes.
    fn y4m(frames: usize, seed: u8) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"YUV4MPEG2 W2 H2 F25:1 Ip A1:1 C420\n");
        for f in 0..frames {
            v.extend_from_slice(b"FRAME\n");
            for i in 0..6 {
                v.push(
                    seed.wrapping_add((f as u8).wrapping_mul(6)).wrapping_add(i as u8),
                );
            }
        }
        v
    }

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn mem_url(bytes: &[u8]) -> String {
        format!("mem:{}", hex(bytes))
    }

    fn open(script_text: &str, safe: bool) -> (ConcatDemuxer, AVFormatContext, MemoryIo) {
        let mut d = ConcatDemuxer::new();
        d.safe = safe;
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(script_text.as_bytes());
        d.read_header(&mut ctx, &mut io).unwrap_or_else(|e| {
            panic!("read_header error {e}");
        });
        (d, ctx, io)
    }

    fn packets(d: &mut ConcatDemuxer, ctx: &mut AVFormatContext, io: &mut MemoryIo) -> Vec<AVPacket> {
        let mut out = Vec::new();
        loop {
            match d.read_packet(ctx, io) {
                Ok(p) => out.push(p),
                Err(e) if e == AVERROR_EOF => break,
                Err(e) => panic!("read_packet error {e}"),
            }
        }
        out
    }

    #[test]
    fn probe_magic() {
        let d = ConcatDemuxer::new();
        assert_eq!(d.probe(b"ffconcat version 1.0\nfile x"), probe_score::MAX);
        assert_eq!(d.probe(b"ffconcat version 1.0"), probe_score::MAX);
        assert_eq!(d.probe(b"ffconcat version 1.1"), 0);
        // memcmp checks exactly 20 bytes: a 21st byte does not matter.
        assert_eq!(d.probe(b"ffconcat version 1.0x"), probe_score::MAX);
        assert_eq!(d.probe(b""), 0);
        assert_eq!(d.probe(b"ffconcat version 1."), 0);
        assert_eq!(probe_bytes(b"ffconcat version 1.0"), probe_score::MAX);
        assert_eq!(d.name(), "concat");
        assert_eq!(d.long_name(), "Virtual concatenation script");
    }

    #[test]
    fn safe_filename_cases() {
        assert!(safe_filename("abc"));
        assert!(safe_filename("a-b_c.1"));
        assert!(safe_filename("dir/sub/file.avi"));
        assert!(safe_filename("")); // empty: the C loop body never runs
        assert!(safe_filename("a..b"));
        assert!(!safe_filename(".hidden")); // leading dot
        assert!(!safe_filename("/abs")); // leading slash
        assert!(!safe_filename("a//b")); // empty component
        assert!(!safe_filename("a\\b")); // backslash
        assert!(!safe_filename("a b")); // space
        assert!(!safe_filename("a:b")); // colon
        assert!(!safe_filename("..")); // leading dot
    }

    #[test]
    fn get_keyword_cases() {
        let line = "  file  foo bar".to_string();
        let mut pos = 0;
        assert_eq!(get_keyword(&line, &mut pos), "file");
        assert_eq!(pos, 8);
        assert_eq!(get_keyword(&line, &mut pos), "foo");
        assert_eq!(get_keyword(&line, &mut pos), "bar");
        assert_eq!(get_keyword(&line, &mut pos), "");
        // comments / blank lines
        let mut pos = 0;
        assert_eq!(get_keyword("# comment", &mut pos), "#");
        let mut pos = 0;
        assert_eq!(get_keyword("   ", &mut pos), "");
        // tab separated
        let mut pos = 0;
        assert_eq!(get_keyword("file\tfoo", &mut pos), "file");
        assert_eq!(get_keyword("file\tfoo", &mut pos), "foo");
    }

    #[test]
    fn make_absolute_url_cases() {
        // Plain relative path: join the base directory (no . / .. resolution
        // for filesystem paths, like C).
        assert_eq!(
            make_absolute_url("/dir/script.txt", "seg1.y4m"),
            "/dir/seg1.y4m"
        );
        assert_eq!(
            make_absolute_url("/dir/script.txt", "./seg.y4m"),
            "/dir/./seg.y4m"
        );
        assert_eq!(
            make_absolute_url("/dir/script.txt", "sub/../seg.y4m"),
            "/dir/sub/../seg.y4m"
        );
        // Absolute path: used verbatim.
        assert_eq!(
            make_absolute_url("/dir/script.txt", "/abs/seg.y4m"),
            "/abs/seg.y4m"
        );
        // URL with authority: . / .. ARE resolved.
        assert_eq!(
            make_absolute_url("http://server/site/page", "../media/file"),
            "http://server/media/file"
        );
        assert_eq!(
            make_absolute_url("http://server/site/page", "media/file"),
            "http://server/site/media/file"
        );
        // DOS path (Windows): backslash separators are honoured.
        assert_eq!(
            make_absolute_url("C:/dir/script.txt", "seg.y4m"),
            "C:/dir/seg.y4m"
        );
        // A fully-qualified DOS relative path replaces the base.
        assert_eq!(
            make_absolute_url("C:/dir/script.txt", "D:/other/seg.y4m"),
            "D:/other/seg.y4m"
        );
        // file: base keeps the scheme.
        assert_eq!(
            make_absolute_url("file:/dir/script.txt", "seg.y4m"),
            "file:/dir/seg.y4m"
        );
    }

    #[test]
    fn read_script_line_cases() {
        // LF terminator, CR terminator, CRLF, final line without newline,
        // empty lines, NUL termination.
        let mut io = MemoryIo::from_slice(b"a\nb\rc\r\nd");
        assert_eq!(read_script_line(&mut io).unwrap(), Some("a".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), Some("b".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), Some("c".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), Some("d".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), None);

        let mut io = MemoryIo::from_slice(b"\n\nx");
        assert_eq!(read_script_line(&mut io).unwrap(), Some("".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), Some("".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), Some("x".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), None);

        let mut io = MemoryIo::from_slice(b"ab\0cd\n");
        assert_eq!(read_script_line(&mut io).unwrap(), Some("ab".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), Some("cd".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), None);

        // CR at EOF is not pushed back.
        let mut io = MemoryIo::from_slice(b"a\r");
        assert_eq!(read_script_line(&mut io).unwrap(), Some("a".into()));
        assert_eq!(read_script_line(&mut io).unwrap(), None);
    }

    #[test]
    fn two_files_duration() {
        let a = mem_url(&y4m(2, 0));
        let b = mem_url(&y4m(3, 10));
        let text = format!(
            "ffconcat version 1.0\nfile {a}\nduration 1000000us\nfile {b}\nduration 2000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        assert_eq!(ctx.format_name, "concat");
        assert_eq!(ctx.format_long_name, "Virtual concatenation script");
        assert_eq!(ctx.duration, 3000000);
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        assert_eq!(st.codecpar.width, 2);
        assert_eq!(st.codecpar.height, 2);
        assert_eq!(st.time_base, AVRational::new(1, 25));

        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 5);
        // File 0: pts 0,1 (delta 0). File 1: +25 frames (1000000 us @ 25 fps).
        let pts: Vec<i64> = pkts.iter().map(|p| p.pts).collect();
        assert_eq!(pts, vec![0, 1, 25, 26, 27]);
        for p in &pkts {
            assert_eq!(p.dts, p.pts);
            assert_eq!(p.size(), 6);
            assert_eq!(p.stream_index, 0);
            assert_eq!(p.duration, 1);
            assert!(p.is_key());
            assert_eq!(p.time_base, AVRational::new(1, 25));
        }
        // pos is the sub-file position (repeats across files). The Y4M
        // header is 35 bytes, so frame N starts at 35 + 12*N and pos is
        // off + 6 (the FRAME\n length).
        let pos: Vec<i64> = pkts.iter().map(|p| p.pos).collect();
        assert_eq!(pos, vec![41, 53, 41, 53, 65]);
    }

    #[test]
    fn single_file_no_duration() {
        // Without a duration directive the sub-file duration is unknown in
        // the local model (deduce_timing), so the format duration stays
        // NOPTS and seekable is false — but packets still flow.
        let a = mem_url(&y4m(2, 0));
        let text = format!("ffconcat version 1.0\nfile {a}\n");
        let (mut d, mut ctx, mut io) = open(&text, false);
        assert_eq!(ctx.duration, AV_NOPTS_VALUE);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 2);
        assert_eq!(pkts[0].pts, 0);
        assert_eq!(pkts[1].pts, 1);
    }

    #[test]
    fn inpoint_outpoint() {
        // outpoint 40000 us = 1 frame @ 25 fps: only frame 0 of file 0 is
        // emitted, then file 1 starts at 40000 us (1 frame).
        let a = mem_url(&y4m(2, 0));
        let b = mem_url(&y4m(2, 10));
        let text = format!(
            "ffconcat version 1.0\nfile {a}\ninpoint 0\noutpoint 40000us\nfile {b}\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        // The pre-pass derives file 0's duration from outpoint-inpoint but
        // breaks at file 1 (no inpoint/outpoint), so no format duration.
        assert_eq!(ctx.duration, AV_NOPTS_VALUE);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 3);
        let pts: Vec<i64> = pkts.iter().map(|p| p.pts).collect();
        assert_eq!(pts, vec![0, 1, 2]);
    }

    #[test]
    fn inpoint_seek() {
        // inpoint 40000 us = 1 frame: file 0 starts reading at frame 1.
        let a = mem_url(&y4m(3, 0));
        let text = format!("ffconcat version 1.0\nfile {a}\ninpoint 40000us\nduration 1000000us\n");
        let (mut d, mut ctx, mut io) = open(&text, false);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        // The C inpoint seek is avformat_seek_file(..., INT64_MIN, inpoint,
        // inpoint, 0): ts sits at the max edge, so the old-API fallback
        // derives AVSEEK_FLAG_BACKWARD and yuv4_read_seek clamps pts-1. The
        // seek therefore lands on frame 0 (not frame 1), and all 3 frames
        // are read, shifted by delta = start_time - file_inpoint = -40000 us
        // (-1 frame).
        assert_eq!(pkts.len(), 3);
        let pts: Vec<i64> = pkts.iter().map(|p| p.pts).collect();
        assert_eq!(pts, vec![-1, 0, 1]);
    }

    #[test]
    fn file_packet_meta() {
        let a = mem_url(&y4m(1, 0));
        let text = format!(
            "ffconcat version 1.0\nfile {a}\nfile_packet_meta key1 value1\nfile_packet_meta key2 value2\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
        let sd = &pkts[0].side_data;
        assert_eq!(sd.len(), 1);
        assert_eq!(sd[0].0, rustmpeg_util::AV_PKT_DATA_STRINGS_METADATA);
        assert_eq!(sd[0].1, b"key1\0value1\0key2\0value2\0".to_vec());
    }

    #[test]
    fn file_packet_metadata_deprecated() {
        let a = mem_url(&y4m(1, 0));
        let text = format!(
            "ffconcat version 1.0\nfile {a}\nfile_packet_metadata key1=value1\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
        let sd = &pkts[0].side_data;
        assert_eq!(sd.len(), 1);
        assert_eq!(sd[0].1, b"key1\0value1\0".to_vec());
        // The deprecated form passes pairs_sep = "" to av_dict_parse_string,
        // so everything after the first '=' is one value: "key1=value1:key2=value2"
        // parses as the single entry key1 = "value1:key2=value2" (C behaviour).
        let b = mem_url(&y4m(1, 0));
        let text = format!(
            "ffconcat version 1.0\nfile {b}\nfile_packet_metadata key1=value1:key2=value2\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
        assert_eq!(
            pkts[0].side_data[0].1,
            b"key1\0value1:key2=value2\0".to_vec()
        );
    }

    #[test]
    fn segment_time_metadata() {
        let a = mem_url(&y4m(1, 0));
        let text = format!("ffconcat version 1.0\nfile {a}\nduration 1000000us\n");
        let mut d = ConcatDemuxer::new();
        d.safe = false;
        d.segment_time_metadata = true;
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(text.as_bytes());
        d.read_header(&mut ctx, &mut io).unwrap();
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
        let sd = &pkts[0].side_data;
        assert_eq!(sd.len(), 1);
        let mut expected = Vec::new();
        expected.extend_from_slice(b"lavf.concatdec.start_time\0");
        expected.extend_from_slice(b"0\0");
        expected.extend_from_slice(b"lavf.concatdec.duration\0");
        expected.extend_from_slice(b"1000000\0");
        assert_eq!(sd[0].1, expected);
    }

    #[test]
    fn stream_exact_id_match() {
        let a = mem_url(&y4m(2, 0));
        let b = mem_url(&y4m(2, 10));
        let text = format!(
            "ffconcat version 1.0\nstream\nexact_stream_id 0\nfile {a}\nduration 1000000us\nfile {b}\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 25));
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 4);
        let pts: Vec<i64> = pkts.iter().map(|p| p.pts).collect();
        assert_eq!(pts, vec![0, 1, 25, 26]);
    }

    #[test]
    fn stream_exact_id_no_match() {
        // exact_stream_id 5 matches no sub-file stream: every packet is
        // dropped (out_stream_index stays -1).
        let a = mem_url(&y4m(2, 0));
        let text = format!(
            "ffconcat version 1.0\nstream\nexact_stream_id 5\nfile {a}\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert!(pkts.is_empty());
    }

    #[test]
    fn stream_codec_and_extradata() {
        let a = mem_url(&y4m(1, 0));
        let text = format!(
            "ffconcat version 1.0\nstream\nstream_codec rawvideo\nstream_extradata 0102\nexact_stream_id 0\nfile {a}\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
        // copy_stream_props keeps the existing codec_id and only copies
        // extradata (the C `st->codecpar->codec_id ||` branch).
        assert_eq!(st.codecpar.extradata, vec![0x01, 0x02]);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
    }

    #[test]
    fn stream_meta() {
        let a = mem_url(&y4m(1, 0));
        let text = format!(
            "ffconcat version 1.0\nstream\nstream_meta title hello\nexact_stream_id 0\nfile {a}\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        // copy_stream_props runs av_dict_copy(&st->metadata, source, 0),
        // which does NOT clear the destination: the script's stream_meta
        // title survives (the Y4M sub-file has no metadata to overwrite it).
        assert_eq!(
            ctx.streams[0].metadata,
            vec![("title".to_string(), "hello".to_string())]
        );
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
    }

    #[test]
    fn chapter_directive() {
        let a = mem_url(&y4m(1, 0));
        let text = format!(
            "ffconcat version 1.0\nchapter 0 0 1000000us\nchapter 1 1000000us 2000000us\nfile {a}\nduration 2000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].id, 0);
        assert_eq!(ctx.chapters[0].start, 0);
        assert_eq!(ctx.chapters[0].end, 1000000);
        assert_eq!(ctx.chapters[0].time_base, AV_TIME_BASE_Q);
        assert_eq!(ctx.chapters[1].id, 1);
        assert_eq!(ctx.chapters[1].start, 1000000);
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
    }

    #[test]
    fn chapter_per_file() {
        let a = mem_url(&y4m(2, 0));
        let b = mem_url(&y4m(2, 10));
        let text = format!(
            "ffconcat version 1.0\nfile {a}\nduration 1000000us\nfile {b}\nduration 2000000us\n"
        );
        let mut d = ConcatDemuxer::new();
        d.safe = false;
        d.chapter_per_file = true;
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(text.as_bytes());
        d.read_header(&mut ctx, &mut io).unwrap();
        // One chapter per file, titled with the file's basename (mem: URL).
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].start, 0);
        assert_eq!(ctx.chapters[0].end, 1000000);
        assert_eq!(ctx.chapters[1].start, 1000000);
        assert_eq!(ctx.chapters[1].end, 3000000);
        let title0 = ctx.chapters[0]
            .metadata
            .iter()
            .find(|(k, _)| k == "title")
            .map(|(_, v)| v.as_str());
        assert!(title0.is_some());
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 4);
    }

    #[test]
    fn seek_to_start() {
        let a = mem_url(&y4m(2, 0));
        let b = mem_url(&y4m(2, 10));
        let text = format!(
            "ffconcat version 1.0\nfile {a}\nduration 1000000us\nfile {b}\nduration 1000000us\n"
        );
        let (mut d, mut ctx, mut io) = open(&text, false);
        // Burn one packet, then seek back to 0 (AV_TIME_BASE units).
        let first = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(first.pts, 0);
        d.read_seek(&mut ctx, &mut io, 0, false).unwrap();
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 4);
        let pts: Vec<i64> = pkts.iter().map(|p| p.pts).collect();
        assert_eq!(pts, vec![0, 1, 25, 26]);
    }

    #[test]
    fn seek_byte_flag_rejected() {
        let a = mem_url(&y4m(1, 0));
        let text = format!("ffconcat version 1.0\nfile {a}\nduration 1000000us\n");
        let (mut d, mut ctx, mut io) = open(&text, false);
        assert_eq!(
            d.read_seek(&mut ctx, &mut io, 0, true),
            Err(AVERROR_ENOSYS)
        );
    }

    #[test]
    fn error_cases() {
        // Empty script: no file directive.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // Only the version line.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // Wrong version.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.1\nfile x\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // Unknown keyword.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nbogus x\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // option is not allowed in safe mode.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nfile x\noption foo bar\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // option IS allowed with safe=0 (but the file then fails to open).
        let mut d = ConcatDemuxer::new();
        d.safe = false;
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nfile x\noption foo bar\n");
        assert!(d.read_header(&mut ctx, &mut io).is_err());

        // string required (file with no argument).
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nfile\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // inpoint > outpoint.
        let mut d = ConcatDemuxer::new();
        d.safe = false;
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nfile x\ninpoint 100us\noutpoint 50us\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // duration without file.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nduration 100us\nfile x\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // exact_stream_id without stream.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nexact_stream_id 0\nfile x\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // stream_codec with an unknown codec.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nstream\nstream_codec nope\nfile x\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io),
            Err(AVERROR_DECODER_NOT_FOUND)
        );

        // invalid duration.
        let mut d = ConcatDemuxer::new();
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(b"ffconcat version 1.0\nfile x\nduration notanumber\n");
        assert_eq!(d.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));

        // comment lines and blank lines are skipped.
        let a = mem_url(&y4m(1, 0));
        let text = format!(
            "# a comment\n\nffconcat version 1.0\n\nfile {a} # trailing comment\nduration 1000000us\n"
        );
        let mut d = ConcatDemuxer::new();
        d.safe = false;
        let mut ctx = AVFormatContext::new("concat.txt");
        let mut io = MemoryIo::from_slice(text.as_bytes());
        d.read_header(&mut ctx, &mut io).unwrap();
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
    }

    #[test]
    fn url_resolution_in_script() {
        // Relative file names are resolved against the script URL (ctx.url).
        let a = mem_url(&y4m(1, 0));
        let text = format!("ffconcat version 1.0\nfile {a}\nduration 1000000us\n");
        let mut d = ConcatDemuxer::new();
        d.safe = false;
        let mut ctx = AVFormatContext::new("/some/dir/concat.txt");
        let mut io = MemoryIo::from_slice(text.as_bytes());
        d.read_header(&mut ctx, &mut io).unwrap();
        // The mem: URL is a protocol URL, used verbatim (no resolution).
        let pkts = packets(&mut d, &mut ctx, &mut io);
        assert_eq!(pkts.len(), 1);
    }
}
