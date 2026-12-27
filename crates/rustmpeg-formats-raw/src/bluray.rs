//! `BluRay` (libbluray) protocol - port of `libavformat/bluray.c`
//! (`FFmpeg` release/9.1).
//!
//! Upstream this file is *not* a demuxer: it is the `bluray:` `URLProtocol`
//! (url.h) that wraps the external [libbluray] library. It opens a disc
//! (or disc image), picks the longest playlist, and exposes the raw
//! HDMV byte stream (`bd_read`/`bd_seek`) to the caller (normally the
//! MPEG-TS demuxer). The whole file is the `BlurayContext` private state,
//! its `AVOption` table (`playlist`/`angle`/`chapter`), and the five
//! protocol callbacks.
//!
//! [libbluray]: https://www.videolan.org/developers/libbluray.html
//!
//! # Rust model
//!
//! libbluray is a C library that cannot be linked here (no external
//! crates, `#![forbid(unsafe_code)]`), so the `BLURAY` handle and its
//! API are modelled as the [`BdApi`] trait. The protocol logic
//! ([`check_disc_info`], [`bluray_close`], [`bluray_open`],
//! [`bluray_read`], [`bluray_seek`]) is generic over the host handle and
//! is a literal port of the C control flow; a host implements [`BdApi`]
//! on top of real libbluray (or a mock, as the oracle tests do).
//!
//! * `BlurayContext.bd` (`BLURAY *`, nullable) is `Option<B>`; the C
//!   `!bd->bd` checks become `None` checks. The C `!bd` (NULL
//!   `priv_data`) checks are unreachable in Rust (a `&mut` reference is
//!   never null) and are documented at the call sites.
//! * The libbluray public structs used by the API (`BLURAY_DISC_INFO`,
//!   `BLURAY_TITLE_INFO`, `BLURAY_TITLE`, `BLURAY_CLIP_INFO`,
//!   `BLURAY_STREAM_INFO`, `BLURAY_TITLE_CHAPTER`, `BLURAY_TITLE_MARK`)
//!   are ported in full with owned Rust fields. `BLURAY_DISC_INFO.titles`
//!   (C: `const BLURAY_TITLE *const *`, an array of `num_titles + 2`
//!   pointers indexed by title number) is a `Vec<BlurayTitle>` indexed
//!   `0..N` for title numbers `1..=N`; `top_menu`/`first_play` are
//!   separate fields as in C.
//! * `bd_get_title_info` returns an owned [`BlurayTitleInfo`]; the C
//!   `bd_free_title_info()` is the trait method [`BdApi::bd_free_title_info`]
//!   (default: drop the value).
//! * `AVOption` table: [`bluray_option_class`] (`bluray_context_class`),
//!   [`bluray_options`] (`options[]`), [`bluray_option_object`] (an
//!   `OptObject` with `av_opt_set_defaults` applied, i.e. the state
//!   `url_alloc_for_protocol` hands to `bluray_open`). The option-object
//!   layout is the synthetic three-`int` layout used by the other option
//!   tables of this workspace (subfile/ogg); the C `OFFSET()` values are
//!   16/20/24 because the real `BlurayContext` starts with the `class`
//!   and `bd` pointers.
//!
//! # Documented skips / deviations
//!
//! * `ff_bluray_protocol` is **not** registered in
//!   `rustmpeg-format-core::url::UrlProtocolRegistry`: `URLPrivData` is a
//!   closed enum without a `BlurayContext` variant (the same limit
//!   documented by `rustmpeg-format-core::data_uri` and
//!   `rustmpeg-formats-subs::subfile`). The descriptor's observable
//!   scalar fields are exposed as constants ([`BLURAY_PROTOCOL_NAME`],
//!   [`BLURAY_PROTOCOL_FLAGS`], [`BLURAY_PRIV_DATA_SIZE`]) and the
//!   callbacks as the generic functions above.
//! * `av_log(h, ...)` is emitted through `rustmpeg_util::log::av_log`
//!   with a `None` class context (the port has no `URLContext` `AVClass`
//!   object); the C `[bluray @ 0x...]` prefix is the default log
//!   callback's job, so the captured message body is the C format string
//!   expanded. All eight C log sites are kept (see the `av_log` calls).
//! * C NULL-dereference UB is modelled as an error instead: C
//!   `bluray_open` dereferences `bd_get_title_info()` without a NULL
//!   check, and `check_disc_info` passes a NULL `bd->bd` straight to
//!   libbluray. The port returns `AVERROR(EIO)` (and logs) where C would
//!   crash.
//! * `bluray_close` clears the handle after `bd_close`. C leaves
//!   `bd->bd` dangling (a second close / a read after close is
//!   use-after-free); the port makes those safe no-ops / `EFAULT`.
//! * `BLURAY_PRIV_DATA_SIZE` is the LP64 `sizeof(BlurayContext)`
//!   (8 + 8 + 3 * 4, padded to 32); it is platform dependent in C.
//! * No `AvioRead` implementation: the protocol is not wired into the
//!   AVIO layer (see above), so the callbacks are driven directly.
//!
//! # Traps kept from C
//!
//! * `bluray_seek` **ignores `whence`** for `SEEK_SET`/`SEEK_CUR`/
//!   `SEEK_END`: all three call `bd_seek(bd, pos)`, an *absolute* byte
//!   seek. Consequently C `avio_tell()` (`ffurl_seek(h, 0, SEEK_CUR)`)
//!   would seek the disc to byte 0 - the protocol has no relative seek
//!   and no position query. Only `AVSEEK_SIZE` is special-cased (it
//!   returns `bd_get_title_size()`).
//! * `bluray_read` maps a 0-byte read to `AVERROR_EOF` (not 0) and
//!   passes negative `bd_read` errors through unchanged.
//! * Playlist auto-selection uses a strict `>`: on equal durations the
//!   *first* title wins. The initial `duration` is 0, so a disc whose
//!   every title has duration 0 keeps `playlist = -1` and then fails
//!   `bd_select_playlist(-1)`.
//! * `playlist` is `int` in the context but `uint32_t` in
//!   `BLURAY_TITLE_INFO` (and `bd_select_playlist` takes `uint32_t`):
//!   the assignments are wrapping casts in both directions.
//! * The duration log arithmetic is `((int)(duration / 90000) / 3600)`
//!   etc.: the u64 tick count is divided by 90000 *first*, then truncated
//!   to i32, then divided/modded (C truncation toward zero).
//! * `angle >= 0` is always true for the option range (min 0), so
//!   `bd_select_angle` is always called; `chapter > 1` gates
//!   `bd_seek_chapter(chapter - 1)`. Both return values are ignored.
//! * Every open failure is `AVERROR(EIO)`; a NULL handle in read/seek is
//!   `AVERROR(EFAULT)`; an unsupported whence is `AVERROR(EINVAL)`.

use std::sync::Arc;

use rustmpeg_format_core::avio::AVSEEK_SIZE;
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};
use rustmpeg_util::error::{AVERROR_EOF, averror};
use rustmpeg_util::log::{AV_LOG_ERROR, AV_LOG_INFO, av_log};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_DECODING_PARAM, AVClass, AVOption, OptObject, av_opt_set_defaults,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

// ---------------------------------------------------------------------------
// libbluray API surface (include/libbluray/bluray.h)
// ---------------------------------------------------------------------------

/// `BLURAY_PROTO_PREFIX` (bluray.c).
pub const BLURAY_PROTO_PREFIX: &str = "bluray:";
/// `MIN_PLAYLIST_LENGTH` (bluray.c): 3 minutes.
pub const MIN_PLAYLIST_LENGTH: u32 = 180;

/// `TITLES_ALL` (bluray.h).
pub const TITLES_ALL: u8 = 0;
/// `TITLES_FILTER_DUP_TITLE` (bluray.h).
pub const TITLES_FILTER_DUP_TITLE: u8 = 0x01;
/// `TITLES_FILTER_DUP_CLIP` (bluray.h).
pub const TITLES_FILTER_DUP_CLIP: u8 = 0x02;
/// `TITLES_RELEVANT` = `TITLES_FILTER_DUP_TITLE | TITLES_FILTER_DUP_CLIP`.
pub const TITLES_RELEVANT: u8 = TITLES_FILTER_DUP_TITLE | TITLES_FILTER_DUP_CLIP;

/// POSIX `EIO` (5). `rustmpeg_format_core::errno` is private outside
/// format-core, so the C `AVERROR(EIO)` operands are defined here.
const EIO: i32 = 5;
/// POSIX `EFAULT` (14).
const EFAULT: i32 = 14;
/// POSIX `EINVAL` (22).
const EINVAL: i32 = 22;
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = averror(EIO);
/// `AVERROR(EFAULT)`.
const AVERROR_EFAULT: i32 = averror(EFAULT);
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(EINVAL);

/// `BLURAY_TITLE` (bluray.h): HDMV / BD-J title information.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlurayTitle {
    /// `const char *name` (NULL = no name).
    pub name: Option<String>,
    /// `uint8_t interactive`.
    pub interactive: u8,
    /// `uint8_t accessible`.
    pub accessible: u8,
    /// `uint8_t hidden`.
    pub hidden: u8,
    /// `uint8_t bdj` (0 = HDMV, 1 = BD-J).
    pub bdj: u8,
    /// `uint32_t id_ref`.
    pub id_ref: u32,
}

/// `BLURAY_DISC_INFO` (bluray.h): full disc information block.
///
/// `Default` is manual because `bdj_disc_id: [u8; 33]` has no `Default`
/// impl (the standard library only implements `Default` for arrays up to
/// length 32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlurayDiscInfo {
    /// `uint8_t bluray_detected`.
    pub bluray_detected: u8,
    /// `const char *disc_name` (NULL = none).
    pub disc_name: Option<String>,
    /// `const char *udf_volume_id` (NULL = none).
    pub udf_volume_id: Option<String>,
    /// `uint8_t disc_id[20]`.
    pub disc_id: [u8; 20],
    /// `uint8_t no_menu_support`.
    pub no_menu_support: u8,
    /// `uint8_t first_play_supported`.
    pub first_play_supported: u8,
    /// `uint8_t top_menu_supported`.
    pub top_menu_supported: u8,
    /// `uint32_t num_titles`.
    pub num_titles: u32,
    /// C: `const BLURAY_TITLE *const *titles`, an array of
    /// `num_titles + 2` pointers indexed by title number (`titles[0]` =
    /// top menu, `titles[1..=N]` = the titles, `titles[N+1]` = first
    /// play). The port keeps the N titles in a `Vec` indexed `0..N`
    /// (title number `i + 1`); `top_menu`/`first_play` are separate
    /// fields as in C.
    pub titles: Vec<BlurayTitle>,
    /// `const BLURAY_TITLE *first_play` (NULL = not present).
    pub first_play: Option<BlurayTitle>,
    /// `const BLURAY_TITLE *top_menu` (NULL = not present).
    pub top_menu: Option<BlurayTitle>,
    /// `uint32_t num_hdmv_titles`.
    pub num_hdmv_titles: u32,
    /// `uint32_t num_bdj_titles`.
    pub num_bdj_titles: u32,
    /// `uint32_t num_unsupported_titles`.
    pub num_unsupported_titles: u32,
    /// `uint8_t bdj_detected`.
    pub bdj_detected: u8,
    /// `uint8_t bdj_supported` (deprecated).
    pub bdj_supported: u8,
    /// `uint8_t libjvm_detected`.
    pub libjvm_detected: u8,
    /// `uint8_t bdj_handled`.
    pub bdj_handled: u8,
    /// `char bdj_org_id[9]` (NUL-terminated).
    pub bdj_org_id: [u8; 9],
    /// `char bdj_disc_id[33]` (NUL-terminated).
    pub bdj_disc_id: [u8; 33],
    /// `uint8_t video_format` (`bd_video_format_e`).
    pub video_format: u8,
    /// `uint8_t frame_rate` (`bd_video_rate_e`).
    pub frame_rate: u8,
    /// `uint8_t content_exist_3D` (C field name kept).
    #[allow(non_snake_case)]
    pub content_exist_3D: u8,
    /// `uint8_t initial_output_mode_preference` (0 = 2D, 1 = 3D).
    pub initial_output_mode_preference: u8,
    /// `uint8_t provider_data[32]`.
    pub provider_data: [u8; 32],
    /// `uint8_t aacs_detected`.
    pub aacs_detected: u8,
    /// `uint8_t libaacs_detected`.
    pub libaacs_detected: u8,
    /// `uint8_t aacs_handled`.
    pub aacs_handled: u8,
    /// `int aacs_error_code` (`BD_AACS_*`).
    pub aacs_error_code: i32,
    /// `int aacs_mkbv`.
    pub aacs_mkbv: i32,
    /// `uint8_t bdplus_detected`.
    pub bdplus_detected: u8,
    /// `uint8_t libbdplus_detected`.
    pub libbdplus_detected: u8,
    /// `uint8_t bdplus_handled`.
    pub bdplus_handled: u8,
    /// `uint8_t bdplus_gen`.
    pub bdplus_gen: u8,
    /// `uint32_t bdplus_date` (`(year<<16)|(month<<8)|day`).
    pub bdplus_date: u32,
    /// `uint8_t initial_dynamic_range_type` (libbluray > 1.2.0).
    pub initial_dynamic_range_type: u8,
}

impl Default for BlurayDiscInfo {
    fn default() -> Self {
        Self {
            bluray_detected: 0,
            disc_name: None,
            udf_volume_id: None,
            disc_id: [0; 20],
            no_menu_support: 0,
            first_play_supported: 0,
            top_menu_supported: 0,
            num_titles: 0,
            titles: Vec::new(),
            first_play: None,
            top_menu: None,
            num_hdmv_titles: 0,
            num_bdj_titles: 0,
            num_unsupported_titles: 0,
            bdj_detected: 0,
            bdj_supported: 0,
            libjvm_detected: 0,
            bdj_handled: 0,
            bdj_org_id: [0; 9],
            bdj_disc_id: [0; 33],
            video_format: 0,
            frame_rate: 0,
            content_exist_3D: 0,
            initial_output_mode_preference: 0,
            provider_data: [0; 32],
            aacs_detected: 0,
            libaacs_detected: 0,
            aacs_handled: 0,
            aacs_error_code: 0,
            aacs_mkbv: 0,
            bdplus_detected: 0,
            libbdplus_detected: 0,
            bdplus_handled: 0,
            bdplus_gen: 0,
            bdplus_date: 0,
            initial_dynamic_range_type: 0,
        }
    }
}

/// `BLURAY_STREAM_INFO` (bluray.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlurayStreamInfo {
    /// `uint8_t coding_type` (`bd_stream_type_e`).
    pub coding_type: u8,
    /// `uint8_t format`.
    pub format: u8,
    /// `uint8_t rate`.
    pub rate: u8,
    /// `uint8_t char_code`.
    pub char_code: u8,
    /// `uint8_t lang[4]`.
    pub lang: [u8; 4],
    /// `uint16_t pid`.
    pub pid: u16,
    /// `uint8_t aspect`.
    pub aspect: u8,
    /// `uint8_t subpath_id`.
    pub subpath_id: u8,
}

/// `BLURAY_CLIP_INFO` (bluray.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlurayClipInfo {
    /// `uint32_t pkt_count`.
    pub pkt_count: u32,
    /// `uint8_t still_mode` (`bd_still_mode_e`).
    pub still_mode: u8,
    /// `uint16_t still_time`.
    pub still_time: u16,
    /// `uint8_t video_stream_count`.
    pub video_stream_count: u8,
    /// `uint8_t audio_stream_count`.
    pub audio_stream_count: u8,
    /// `uint8_t pg_stream_count`.
    pub pg_stream_count: u8,
    /// `uint8_t ig_stream_count`.
    pub ig_stream_count: u8,
    /// `uint8_t sec_audio_stream_count`.
    pub sec_audio_stream_count: u8,
    /// `uint8_t sec_video_stream_count`.
    pub sec_video_stream_count: u8,
    /// C: `BLURAY_STREAM_INFO *video_streams`.
    pub video_streams: Vec<BlurayStreamInfo>,
    /// C: `BLURAY_STREAM_INFO *audio_streams`.
    pub audio_streams: Vec<BlurayStreamInfo>,
    /// C: `BLURAY_STREAM_INFO *pg_streams`.
    pub pg_streams: Vec<BlurayStreamInfo>,
    /// C: `BLURAY_STREAM_INFO *ig_streams`.
    pub ig_streams: Vec<BlurayStreamInfo>,
    /// C: `BLURAY_STREAM_INFO *sec_audio_streams`.
    pub sec_audio_streams: Vec<BlurayStreamInfo>,
    /// C: `BLURAY_STREAM_INFO *sec_video_streams`.
    pub sec_video_streams: Vec<BlurayStreamInfo>,
    /// `uint64_t start_time` (90 kHz).
    pub start_time: u64,
    /// `uint64_t in_time` (90 kHz).
    pub in_time: u64,
    /// `uint64_t out_time` (90 kHz).
    pub out_time: u64,
    /// `char clip_id[6]`.
    pub clip_id: [u8; 6],
}

/// `BLURAY_TITLE_CHAPTER` (bluray.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlurayTitleChapter {
    /// `uint32_t idx`.
    pub idx: u32,
    /// `uint64_t start` (90 kHz).
    pub start: u64,
    /// `uint64_t duration` (90 kHz).
    pub duration: u64,
    /// `uint64_t offset` (bytes from title start).
    pub offset: u64,
    /// C: `unsigned clip_ref`.
    pub clip_ref: u32,
}

/// `BLURAY_TITLE_MARK` (bluray.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlurayTitleMark {
    /// `uint32_t idx`.
    pub idx: u32,
    /// C: `int type` (`bd_mark_type_e`).
    pub type_: i32,
    /// `uint64_t start` (90 kHz).
    pub start: u64,
    /// `uint64_t duration` (90 kHz).
    pub duration: u64,
    /// `uint64_t offset` (bytes from title start).
    pub offset: u64,
    /// C: `unsigned clip_ref`.
    pub clip_ref: u32,
}

/// `BLURAY_TITLE_INFO` (bluray.h): playlist information.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlurayTitleInfo {
    /// `uint32_t idx`.
    pub idx: u32,
    /// `uint32_t playlist` (mpls file name).
    pub playlist: u32,
    /// `uint64_t duration` (90 kHz).
    pub duration: u64,
    /// `uint32_t clip_count`.
    pub clip_count: u32,
    /// `uint8_t angle_count`.
    pub angle_count: u8,
    /// `uint32_t chapter_count`.
    pub chapter_count: u32,
    /// `uint32_t mark_count`.
    pub mark_count: u32,
    /// C: `BLURAY_CLIP_INFO *clips`.
    pub clips: Vec<BlurayClipInfo>,
    /// C: `BLURAY_TITLE_CHAPTER *chapters`.
    pub chapters: Vec<BlurayTitleChapter>,
    /// C: `BLURAY_TITLE_MARK *marks`.
    pub marks: Vec<BlurayTitleMark>,
    /// `uint8_t mvc_base_view_r_flag`.
    pub mvc_base_view_r_flag: u8,
}

/// The libbluray API surface used by `bluray.c`, as a Rust trait.
///
/// A host implements this on top of the real `BLURAY` handle (or a mock
/// for the oracle tests). The semantics mirror the C functions exactly;
/// the ported protocol logic is generic over `B: BdApi`.
pub trait BdApi: Sized {
    /// `BLURAY *bd_open(const char *device_path, const char *keyfile_path)`.
    ///
    /// `keyfile_path` is always `NULL` in bluray.c. Returns `None` on
    /// error (C returns NULL).
    fn bd_open(device_path: &str, keyfile_path: Option<&str>) -> Option<Self>;

    /// `void bd_close(BLURAY *bd)`.
    ///
    /// The C function frees the handle; the port calls this and then drops
    /// the value (see [`bluray_close`]).
    fn bd_close(&mut self);

    /// `const BLURAY_DISC_INFO *bd_get_disc_info(BLURAY *bd)`.
    ///
    /// The C returns a pointer into the handle (borrow). `None` models
    /// the C NULL return.
    fn bd_get_disc_info(&self) -> Option<&BlurayDiscInfo>;

    /// `uint32_t bd_get_titles(BLURAY *bd, uint8_t flags, uint32_t min_title_length)`.
    fn bd_get_titles(&mut self, flags: u8, min_title_length: u32) -> u32;

    /// `BLURAY_TITLE_INFO *bd_get_title_info(BLURAY *bd, uint32_t title_idx, unsigned angle)`.
    ///
    /// `None` models the C NULL return (which `bluray_open` dereferences
    /// without a check - see the module docs).
    fn bd_get_title_info(&mut self, title_idx: u32, angle: u32) -> Option<BlurayTitleInfo>;

    /// `void bd_free_title_info(BLURAY_TITLE_INFO *title_info)`.
    ///
    /// The trait returns owned values, so the default implementation just
    /// drops the info; hosts may override to observe the free.
    fn bd_free_title_info(&mut self, info: BlurayTitleInfo) {
        drop(info);
    }

    /// `int bd_select_playlist(BLURAY *bd, uint32_t playlist)`.
    fn bd_select_playlist(&mut self, playlist: u32) -> i32;

    /// `int bd_select_angle(BLURAY *bd, unsigned angle)`.
    fn bd_select_angle(&mut self, angle: u32) -> i32;

    /// `int64_t bd_seek_chapter(BLURAY *bd, unsigned chapter)`.
    fn bd_seek_chapter(&mut self, chapter: u32) -> i64;

    /// `int bd_read(BLURAY *bd, unsigned char *buf, int len)`.
    ///
    /// The C `int len` is the slice length (clamped to `i32::MAX`);
    /// returns 0 at EOF, negative on error.
    fn bd_read(&mut self, buf: &mut [u8]) -> i32;

    /// `int64_t bd_seek(BLURAY *bd, uint64_t pos)`.
    ///
    /// Absolute byte seek (the C code passes `pos` through unchanged for
    /// `SEEK_SET`/`SEEK_CUR`/`SEEK_END`).
    fn bd_seek(&mut self, pos: u64) -> i64;

    /// `uint64_t bd_get_title_size(BLURAY *bd)`.
    fn bd_get_title_size(&self) -> u64;
}

// ---------------------------------------------------------------------------
// BlurayContext + AVOption table
// ---------------------------------------------------------------------------

/// `BlurayContext` fields referenced by `options[]` (the synthetic
/// option-object layout; the C `OFFSET()` values are 16/20/24 because the
/// real struct starts with the `class` and `bd` pointers).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct BlurayOptFields {
    /// `playlist` (`AV_OPT_TYPE_INT`, default -1).
    pub playlist: i32,
    /// `angle` (`AV_OPT_TYPE_INT`, default 0).
    pub angle: i32,
    /// `chapter` (`AV_OPT_TYPE_INT`, default 1).
    pub chapter: i32,
}

/// `options[0]` range: -1 .. 99999.
pub const PLAYLIST_MIN: i32 = -1;
/// `options[0]` range max.
pub const PLAYLIST_MAX: i32 = 99999;
/// `options[1]` range: 0 .. 0xfe.
pub const ANGLE_MIN: i32 = 0;
/// `options[1]` range max (0xfe).
pub const ANGLE_MAX: i32 = 0xfe;
/// `options[2]` range: 1 .. 0xfffe.
pub const CHAPTER_MIN: i32 = 1;
/// `options[2]` range max (0xfffe).
pub const CHAPTER_MAX: i32 = 0xfffe;

/// `options[]` of bluray.c (`bluray_context_class.option`), in table order.
///
/// All three are `AV_OPT_TYPE_INT` with empty help, the ranges/defaults
/// above and `AV_OPT_FLAG_DECODING_PARAM`.
#[must_use]
pub fn bluray_options() -> Vec<AVOption> {
    use BlurayOptFields as F;
    vec![
        AVOption::int(
            "playlist",
            "",
            std::mem::offset_of!(F, playlist),
            i64::from(PLAYLIST_MIN),
        )
        .range(f64::from(PLAYLIST_MIN), f64::from(PLAYLIST_MAX))
        .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
        AVOption::int(
            "angle",
            "",
            std::mem::offset_of!(F, angle),
            i64::from(ANGLE_MIN),
        )
        .range(f64::from(ANGLE_MIN), f64::from(ANGLE_MAX))
        .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
        AVOption::int(
            "chapter",
            "",
            std::mem::offset_of!(F, chapter),
            i64::from(CHAPTER_MIN),
        )
        .range(f64::from(CHAPTER_MIN), f64::from(CHAPTER_MAX))
        .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
    ]
}

/// `av_default_item_name`: the class name.
fn bluray_default_item_name(obj: &OptObject) -> String {
    obj.class().class_name.to_string()
}

/// `bluray_context_class` (bluray.c): class name `"bluray"`,
/// `av_default_item_name`, the three options and
/// `LIBAVUTIL_VERSION_INT`.
#[must_use]
pub fn bluray_option_class() -> AVClass {
    let mut class = AVClass::with_options("bluray", bluray_options());
    class.version = LIBAVUTIL_VERSION_INT;
    class.item_name = Some(bluray_default_item_name);
    class
}

/// An `AVOptions` object with the bluray defaults applied (the
/// `priv_data` state `url_alloc_for_protocol` hands to `bluray_open`).
#[must_use]
pub fn bluray_option_object() -> OptObject {
    let class = Arc::new(bluray_option_class());
    let mut obj = OptObject::with_size(class, std::mem::size_of::<BlurayOptFields>());
    av_opt_set_defaults(&mut obj);
    obj
}

/// `BlurayContext` (bluray.c): the protocol private data.
///
/// C zero-allocates the struct (`av_mallocz`) and then applies
/// `av_opt_set_defaults`, so the observable initial state is the option
/// defaults below (not zeros).
#[derive(Debug)]
pub struct BlurayContext<B: BdApi> {
    /// `BLURAY *bd` (NULL before open / after close).
    pub bd: Option<B>,
    /// `int playlist` (default -1 = auto-select longest).
    pub playlist: i32,
    /// `int angle` (default 0).
    pub angle: i32,
    /// `int chapter` (default 1; 1-based, `> 1` seeks).
    pub chapter: i32,
}

impl<B: BdApi> Default for BlurayContext<B> {
    fn default() -> Self {
        Self {
            bd: None,
            playlist: PLAYLIST_MIN,
            angle: ANGLE_MIN,
            chapter: CHAPTER_MIN,
        }
    }
}

impl<B: BdApi> BlurayContext<B> {
    /// A context with the `AVOption` defaults applied.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// bluray.c
// ---------------------------------------------------------------------------

/// `check_disc_info()` (bluray.c): reject unreadable discs.
///
/// Returns 0 when the disc is playable, -1 otherwise (the C returns -1,
/// not an AVERROR; `bluray_open` maps it to `AVERROR(EIO)`). The C log
/// sites are kept.
///
/// # Errors
///
/// Returns -1 (and logs) when `bd_get_disc_info()` fails, the disc is not
/// detected, AACS-encrypted media cannot be decrypted (with or without
/// libaacs), or BD+ encrypted media cannot be decrypted.
pub fn check_disc_info<B: BdApi>(ctx: &BlurayContext<B>) -> i32 {
    // BlurayContext *bd = h->priv_data; const BLURAY_DISC_INFO *disc_info;
    // disc_info = bd_get_disc_info(bd->bd);
    // The C passes a NULL bd->bd straight to libbluray (UB); the port
    // models it as a NULL disc info.
    let Some(bd) = &ctx.bd else {
        av_log(None, AV_LOG_ERROR, "bd_get_disc_info() failed\n");
        return -1;
    };
    let Some(disc_info) = bd.bd_get_disc_info() else {
        av_log(None, AV_LOG_ERROR, "bd_get_disc_info() failed\n");
        return -1;
    };

    if disc_info.bluray_detected == 0 {
        av_log(None, AV_LOG_ERROR, "BluRay disc not detected\n");
        return -1;
    }

    /* AACS */
    if disc_info.aacs_detected != 0 && disc_info.aacs_handled == 0 {
        if disc_info.libaacs_detected == 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                "Media stream encrypted with AACS, install and configure libaacs\n",
            );
        } else {
            av_log(
                None,
                AV_LOG_ERROR,
                "Your libaacs can't decrypt this media\n",
            );
        }
        return -1;
    }

    /* BD+ */
    if disc_info.bdplus_detected != 0 && disc_info.bdplus_handled == 0 {
        // The C has the libbdplus_detected branch commented out; only the
        // "Unable to decrypt BD+ encrypted media" log remains.
        av_log(
            None,
            AV_LOG_ERROR,
            "Unable to decrypt BD+ encrypted media\n",
        );
        return -1;
    }

    0
}

/// `bluray_close()` (bluray.c): close the disc.
///
/// Returns 0. C leaves `bd->bd` dangling after `bd_close`; the port
/// clears the handle so a second close is a no-op and a later read/seek
/// returns `AVERROR(EFAULT)` instead of using freed memory.
#[must_use]
pub fn bluray_close<B: BdApi>(ctx: &mut BlurayContext<B>) -> i32 {
    if let Some(bd) = ctx.bd.as_mut() {
        bd.bd_close();
    }
    ctx.bd = None;
    0
}

/// `bluray_open()` (bluray.c): open the disc and select the playlist.
///
/// `path` is the full URL; the `bluray:` prefix is stripped with
/// `av_strstart` semantics (left unchanged when absent). `flags` is
/// accepted but unused, exactly like the C.
///
/// # Errors
///
/// Returns `AVERROR(EIO)` when `bd_open` fails, the disc fails
/// [`check_disc_info`], there are no usable playlists, a title info
/// lookup fails (C would dereference NULL), or `bd_select_playlist`
/// returns <= 0. Returns 0 on success.
///
/// # Panics
///
/// Panics if the host's [`BdApi::bd_open`] returned a handle but
/// `ctx.bd` is `None` afterwards (an invariant violation; the C would
/// have a dangling `bd->bd`).
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)] // C integer conversions are part of the bit-exact port
pub fn bluray_open<B: BdApi>(ctx: &mut BlurayContext<B>, path: &str, _flags: i32) -> i32 {
    // const char *diskname = path;
    // av_strstart(path, BLURAY_PROTO_PREFIX, &diskname);
    let diskname = path.strip_prefix(BLURAY_PROTO_PREFIX).unwrap_or(path);

    // bd->bd = bd_open(diskname, NULL);
    let Some(bd) = B::bd_open(diskname, None) else {
        av_log(None, AV_LOG_ERROR, "bd_open() failed\n");
        return AVERROR_EIO;
    };
    ctx.bd = Some(bd);

    /* check if disc can be played */
    if check_disc_info(ctx) < 0 {
        return AVERROR_EIO;
    }

    // The handle is Some from here until bluray_close; the C never
    // re-checks it inside bluray_open.
    let bd = ctx
        .bd
        .as_mut()
        .expect("bluray_open: bd handle set by bd_open");

    /* setup player registers */
    /* region code has no effect without menus
    if (bd->region > 0 && bd->region < 5) {
        ...
    }
    */

    /* load title list */
    // int num_title_idx = bd_get_titles(bd->bd, TITLES_RELEVANT,
    // MIN_PLAYLIST_LENGTH);  (uint32_t -> int, wrapping)
    let num_title_idx: i32 = bd.bd_get_titles(TITLES_RELEVANT, MIN_PLAYLIST_LENGTH) as i32;
    // av_log(h, AV_LOG_INFO, "%d usable playlists:\n", num_title_idx);
    av_log(
        None,
        AV_LOG_INFO,
        &format!("{num_title_idx} usable playlists:\n"),
    );
    if num_title_idx < 1 {
        return AVERROR_EIO;
    }

    /* if playlist was not given, select longest playlist */
    if ctx.playlist < 0 {
        let mut duration: u64 = 0;
        for i in 0..num_title_idx {
            // BLURAY_TITLE_INFO *info = bd_get_title_info(bd->bd, i, 0);
            // (int i -> uint32_t)
            let Some(info) = bd.bd_get_title_info(i as u32, 0) else {
                // C dereferences info without a NULL check (UB); the port
                // fails closed.
                av_log(None, AV_LOG_ERROR, "bd_get_title_info() failed\n");
                return AVERROR_EIO;
            };

            // av_log(h, AV_LOG_INFO, "playlist %05d.mpls (%d:%02d:%02d)\n", ...);
            av_log(
                None,
                AV_LOG_INFO,
                &playlist_log_line(info.playlist, info.duration),
            );

            if info.duration > duration {
                // bd->playlist = info->playlist (uint32_t -> int, wrapping).
                // Disjoint field borrow: bd holds ctx.bd, this writes
                // ctx.playlist.
                ctx.playlist = info.playlist as i32;
                duration = info.duration;
            }

            // bd_free_title_info(info);
            bd.bd_free_title_info(info);
        }
        // av_log(h, AV_LOG_INFO, "selected %05d.mpls\n", bd->playlist);
        av_log(
            None,
            AV_LOG_INFO,
            &format!("selected {:05}.mpls\n", ctx.playlist),
        );
    }

    /* select playlist */
    // if (bd_select_playlist(bd->bd, bd->playlist) <= 0) { ... }
    if bd.bd_select_playlist(ctx.playlist as u32) <= 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("bd_select_playlist({:05}.mpls) failed\n", ctx.playlist),
        );
        return AVERROR_EIO;
    }

    /* select angle */
    if ctx.angle >= 0 {
        bd.bd_select_angle(ctx.angle as u32);
    }

    /* select chapter */
    if ctx.chapter > 1 {
        bd.bd_seek_chapter((ctx.chapter - 1) as u32);
    }

    0
}

/// `bluray_read()` (bluray.c): read the HDMV byte stream.
///
/// Returns the byte count, `AVERROR_EOF` for a 0-byte read (C maps 0 to
/// EOF, not 0) or a negative `bd_read` error unchanged.
///
/// # Errors
///
/// Returns `AVERROR(EFAULT)` when the handle is NULL (the C `!bd`
/// `priv_data` check is unreachable in Rust).
pub fn bluray_read<B: BdApi>(ctx: &mut BlurayContext<B>, buf: &mut [u8]) -> i32 {
    // if (!bd || !bd->bd) return AVERROR(EFAULT);
    let Some(bd) = ctx.bd.as_mut() else {
        return AVERROR_EFAULT;
    };

    // len = bd_read(bd->bd, buf, size);
    let len = bd.bd_read(buf);

    // return len == 0 ? AVERROR_EOF : len;
    if len == 0 { AVERROR_EOF } else { len }
}

/// `bluray_seek()` (bluray.c): seek the HDMV byte stream.
///
/// **Trap:** `SEEK_SET`/`SEEK_CUR`/`SEEK_END` all call `bd_seek(bd, pos)`,
/// an *absolute* byte seek - `whence` is otherwise ignored. `AVSEEK_SIZE`
/// returns `bd_get_title_size()`. Any other whence logs and returns
/// `AVERROR(EINVAL)`.
///
/// # Errors
///
/// Returns `AVERROR(EFAULT)` when the handle is NULL, the (possibly
/// negative) `bd_seek` result, the title size for `AVSEEK_SIZE`, or
/// `AVERROR(EINVAL)` for an unsupported whence.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)] // C integer conversions are part of the bit-exact port
pub fn bluray_seek<B: BdApi>(ctx: &mut BlurayContext<B>, pos: i64, whence: i32) -> i64 {
    // if (!bd || !bd->bd) return AVERROR(EFAULT);
    let Some(bd) = ctx.bd.as_mut() else {
        return i64::from(AVERROR_EFAULT);
    };

    match whence {
        SEEK_SET | SEEK_CUR | SEEK_END => {
            // return bd_seek(bd->bd, pos);  (pos: int64_t -> uint64_t)
            bd.bd_seek(pos as u64)
        }
        AVSEEK_SIZE => {
            // return bd_get_title_size(bd->bd);  (uint64_t -> int64_t)
            bd.bd_get_title_size() as i64
        }
        _ => {
            // av_log(h, AV_LOG_ERROR, "Unsupported whence operation %d\n", whence);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Unsupported whence operation {whence}\n"),
            );
            i64::from(AVERROR_EINVAL)
        }
    }
}

/// The `av_log(h, AV_LOG_INFO, "playlist %05d.mpls (%d:%02d:%02d)\n", ...)`
/// line of `bluray_open`, kept as a pure function so the exact C
/// arithmetic is testable (the port emits it through
/// `rustmpeg_util::log::av_log`).
///
/// The duration is 90 kHz ticks: `((int)(duration / 90000) / 3600)`,
/// `((int)(duration / 90000) % 3600) / 60`, `((int)(duration / 90000) % 60)`
/// - u64 division first, then an i32 truncation, then C truncating
///   division/remainder.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)] // C integer conversions are part of the bit-exact port
pub fn playlist_log_line(playlist: u32, duration: u64) -> String {
    // (int)(info->duration / 90000): u64 divide, then truncate to i32.
    let secs = (duration / 90000) as i32;
    format!(
        "playlist {:05}.mpls ({}:{:02}:{:02})\n",
        // %05d of the uint32_t playlist (C passes it to %d: the bits are
        // the int value).
        playlist as i32,
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

// ---------------------------------------------------------------------------
// ff_bluray_protocol (url.h) - observable scalar fields
// ---------------------------------------------------------------------------

/// `ff_bluray_protocol.name`.
pub const BLURAY_PROTOCOL_NAME: &str = "bluray";
/// `ff_bluray_protocol.flags` (no `URL_PROTOCOL_FLAG_*`).
pub const BLURAY_PROTOCOL_FLAGS: i32 = 0;
/// `ff_bluray_protocol.priv_data_size` = `sizeof(BlurayContext)` on LP64
/// (8-byte `class` + 8-byte `bd` + three 4-byte ints, padded to 32).
/// Platform dependent in C.
pub const BLURAY_PRIV_DATA_SIZE: usize = 32;

// ---------------------------------------------------------------------------
// unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]

    use super::*;
    use rustmpeg_util::opt::{av_opt_get_int, av_opt_show2};

    use std::cell::RefCell;

    // A tiny inline mock: one disc info, a title list, a payload. The
    // call log uses a RefCell so the &self accessors can record too.
    #[derive(Debug, Default)]
    struct MockBd {
        disc_info: Option<BlurayDiscInfo>,
        titles: Vec<BlurayTitleInfo>,
        payload: Vec<u8>,
        pos: u64,
        title_size: u64,
        select_playlist_ret: i32,
        calls: RefCell<Vec<String>>,
    }

    impl MockBd {
        fn new(flags: u8, titles: &[(u32, u64)], payload: Vec<u8>) -> Self {
            let disc_info = BlurayDiscInfo {
                bluray_detected: flags & 1,
                aacs_detected: (flags >> 1) & 1,
                aacs_handled: (flags >> 2) & 1,
                libaacs_detected: (flags >> 3) & 1,
                bdplus_detected: (flags >> 4) & 1,
                bdplus_handled: (flags >> 5) & 1,
                ..Default::default()
            };
            let titles = titles
                .iter()
                .enumerate()
                .map(|(i, &(playlist, duration))| BlurayTitleInfo {
                    idx: i as u32,
                    playlist,
                    duration,
                    ..Default::default()
                })
                .collect();
            Self {
                disc_info: Some(disc_info),
                titles,
                title_size: payload.len() as u64,
                payload,
                select_playlist_ret: 1,
                ..Default::default()
            }
        }

        fn record(&self, call: &str) {
            self.calls.borrow_mut().push(call.to_string());
        }

        fn calls(&self) -> Vec<String> {
            self.calls.borrow().clone()
        }
    }

    thread_local! {
        /// The disc `bd_open` hands out (set by the test before
        /// `bluray_open`).
        static NEXT_DISC: RefCell<Option<MockBd>> = const { RefCell::new(None) };
    }

    impl BdApi for MockBd {
        fn bd_open(_device_path: &str, _keyfile_path: Option<&str>) -> Option<Self> {
            NEXT_DISC.with(|d| d.borrow_mut().take())
        }
        fn bd_close(&mut self) {
            self.record("close");
        }
        fn bd_get_disc_info(&self) -> Option<&BlurayDiscInfo> {
            self.record("get_disc_info");
            self.disc_info.as_ref()
        }
        fn bd_get_titles(&mut self, flags: u8, min_title_length: u32) -> u32 {
            self.record(&format!("get_titles({flags:#x},{min_title_length})"));
            self.titles.len() as u32
        }
        fn bd_get_title_info(&mut self, title_idx: u32, angle: u32) -> Option<BlurayTitleInfo> {
            self.record(&format!("get_title_info({title_idx},{angle})"));
            self.titles.get(title_idx as usize).cloned()
        }
        fn bd_free_title_info(&mut self, info: BlurayTitleInfo) {
            self.record(&format!("free_title_info({})", info.playlist));
            drop(info);
        }
        fn bd_select_playlist(&mut self, playlist: u32) -> i32 {
            self.record(&format!("select_playlist({playlist})"));
            self.select_playlist_ret
        }
        fn bd_select_angle(&mut self, angle: u32) -> i32 {
            self.record(&format!("select_angle({angle})"));
            1
        }
        fn bd_seek_chapter(&mut self, chapter: u32) -> i64 {
            self.record(&format!("seek_chapter({chapter})"));
            0
        }
        fn bd_read(&mut self, buf: &mut [u8]) -> i32 {
            self.record(&format!("read({})", buf.len()));
            if self.pos >= self.payload.len() as u64 {
                return 0;
            }
            let n = buf.len().min(self.payload.len() - self.pos as usize);
            buf[..n].copy_from_slice(&self.payload[self.pos as usize..self.pos as usize + n]);
            self.pos += n as u64;
            n as i32
        }
        fn bd_seek(&mut self, pos: u64) -> i64 {
            self.record(&format!("seek({pos})"));
            self.pos = pos;
            pos as i64
        }
        fn bd_get_title_size(&self) -> u64 {
            self.record("get_title_size");
            self.title_size
        }
    }

    const T: u64 = 90000;

    #[test]
    fn constants_match_bluray_h() {
        assert_eq!(BLURAY_PROTO_PREFIX, "bluray:");
        assert_eq!(MIN_PLAYLIST_LENGTH, 180);
        assert_eq!(TITLES_ALL, 0);
        assert_eq!(TITLES_FILTER_DUP_TITLE, 0x01);
        assert_eq!(TITLES_FILTER_DUP_CLIP, 0x02);
        assert_eq!(TITLES_RELEVANT, 0x03);
        assert_eq!(BLURAY_PROTOCOL_NAME, "bluray");
        assert_eq!(BLURAY_PROTOCOL_FLAGS, 0);
        assert_eq!(BLURAY_PRIV_DATA_SIZE, 32);
        assert_eq!(AVERROR_EIO, -5);
        assert_eq!(AVERROR_EFAULT, -14);
        assert_eq!(AVERROR_EINVAL, -22);
        assert_eq!(AVERROR_EOF, rustmpeg_util::AVERROR_EOF);
    }

    #[test]
    fn option_class_shape() {
        let class = bluray_option_class();
        assert_eq!(class.class_name, "bluray");
        assert_eq!(class.version, LIBAVUTIL_VERSION_INT);
        assert_eq!(
            class.item_name.map(|f| f(&bluray_option_object())),
            Some("bluray".to_string())
        );
        assert_eq!(class.option.len(), 3);
        let names: Vec<&str> = class.option.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["playlist", "angle", "chapter"]);
        for o in &class.option {
            assert_eq!(o.type_, rustmpeg_util::opt::AVOptionType::INT);
            assert_eq!(o.flags, AV_OPT_FLAG_DECODING_PARAM);
            assert_eq!(o.help, "");
        }
        assert_eq!(class.option[0].default_val.as_i64(), -1);
        assert_eq!(class.option[1].default_val.as_i64(), 0);
        assert_eq!(class.option[2].default_val.as_i64(), 1);
        assert_eq!(class.option[0].min, -1.0);
        assert_eq!(class.option[0].max, 99999.0);
        assert_eq!(class.option[1].min, 0.0);
        assert_eq!(class.option[1].max, 254.0);
        assert_eq!(class.option[2].min, 1.0);
        assert_eq!(class.option[2].max, 65534.0);
        // Synthetic option-object layout (C OFFSET() values are 16/20/24).
        assert_eq!(class.option[0].offset, 0);
        assert_eq!(class.option[1].offset, 4);
        assert_eq!(class.option[2].offset, 8);
    }

    #[test]
    fn option_object_defaults_and_show2() {
        let obj = bluray_option_object();
        assert_eq!(av_opt_get_int(&obj, "playlist", 0).unwrap(), -1);
        assert_eq!(av_opt_get_int(&obj, "angle", 0).unwrap(), 0);
        assert_eq!(av_opt_get_int(&obj, "chapter", 0).unwrap(), 1);
        let mut text = String::new();
        av_opt_show2(&obj, &mut text, AV_OPT_FLAG_DECODING_PARAM, 0);
        // The block ffprobe 9.1 -h full prints, except for one space before
        // "(from": the C opt_list prints " %s" for help even when the help
        // is the empty string (non-NULL), while rustmpeg-util's opt_list
        // skips the help space for empty help. The oracle test normalizes
        // that single rustmpeg-util discrepancy; everything else is
        // byte-exact.
        assert_eq!(
            text,
            "bluray AVOptions:\n  \
             -playlist          <int>        .D......... (from -1 to 99999) (default -1)\n  \
             -angle             <int>        .D......... (from 0 to 254) (default 0)\n  \
             -chapter           <int>        .D......... (from 1 to 65534) (default 1)\n"
        );
    }

    #[test]
    fn context_defaults() {
        let ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert!(ctx.bd.is_none());
        assert_eq!(ctx.playlist, -1);
        assert_eq!(ctx.angle, 0);
        assert_eq!(ctx.chapter, 1);
    }

    #[test]
    fn playlist_log_line_arithmetic() {
        assert_eq!(
            playlist_log_line(1, 100 * T),
            "playlist 00001.mpls (0:01:40)\n"
        );
        assert_eq!(
            playlist_log_line(2, 3600 * T),
            "playlist 00002.mpls (1:00:00)\n"
        );
        assert_eq!(
            playlist_log_line(3, 7200 * T),
            "playlist 00003.mpls (2:00:00)\n"
        );
        assert_eq!(playlist_log_line(0, 0), "playlist 00000.mpls (0:00:00)\n");
        // u64 -> i32 truncation before the /3600 (C cast semantics).
        assert_eq!(
            playlist_log_line(0x10001, u64::MAX),
            "playlist 65537.mpls (-168405:-8:-15)\n"
        );
    }

    #[test]
    fn check_disc_info_matrix() {
        // flags: bit0 detected, bit1 aacs_detected, bit2 aacs_handled,
        // bit3 libaacs_detected, bit4 bdplus_detected, bit5 bdplus_handled.
        let cases: &[(u8, i32)] = &[
            (0x01, 0),  // plain disc
            (0x00, -1), // not detected
            (0x03, -1), // AACS, no libaacs
            (0x0b, -1), // AACS, libaacs present but cannot decrypt
            (0x07, 0),  // AACS handled
            (0x11, -1), // BD+ unhandled
            (0x31, 0),  // BD+ handled
            (0x3f, 0),  // everything handled
        ];
        for &(flags, want) in cases {
            let bd = MockBd::new(flags, &[(1, 100 * T)], Vec::new());
            let ctx: BlurayContext<MockBd> = BlurayContext {
                bd: Some(bd),
                ..Default::default()
            };
            assert_eq!(check_disc_info(&ctx), want, "flags {flags:#x}");
        }
        // NULL handle / NULL disc info both fail.
        let ctx: BlurayContext<MockBd> = BlurayContext::default();
        assert_eq!(check_disc_info(&ctx), -1);
        let mut bd = MockBd::new(0x01, &[], Vec::new());
        bd.disc_info = None;
        let ctx: BlurayContext<MockBd> = BlurayContext {
            bd: Some(bd),
            ..Default::default()
        };
        assert_eq!(check_disc_info(&ctx), -1);
    }

    #[test]
    fn open_selects_longest_playlist() {
        let bd = MockBd::new(
            0x01,
            &[(1, 100 * T), (2, 3600 * T), (3, 7200 * T)],
            b"xyz".to_vec(),
        );
        NEXT_DISC.with(|d| *d.borrow_mut() = Some(bd));
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "bluray:/disc", 1), 0);
        assert_eq!(ctx.playlist, 3);
        let calls = ctx.bd.as_ref().unwrap().calls();
        assert_eq!(
            calls,
            vec![
                "get_disc_info",
                "get_titles(0x3,180)",
                "get_title_info(0,0)",
                "free_title_info(1)",
                "get_title_info(1,0)",
                "free_title_info(2)",
                "get_title_info(2,0)",
                "free_title_info(3)",
                "select_playlist(3)",
                "select_angle(0)",
            ]
        );
        assert_eq!(bluray_close(&mut ctx), 0);
        assert!(ctx.bd.is_none());
    }

    #[test]
    fn open_tie_keeps_first_playlist() {
        let bd = MockBd::new(0x01, &[(1, 3600 * T), (2, 3600 * T)], Vec::new());
        NEXT_DISC.with(|d| *d.borrow_mut() = Some(bd));
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "bluray:/disc", 0), 0);
        assert_eq!(ctx.playlist, 1, "strict > keeps the first on ties");
    }

    #[test]
    fn open_explicit_playlist_angle_chapter() {
        let bd = MockBd::new(0x01, &[(1, 100 * T), (2, 3600 * T)], Vec::new());
        NEXT_DISC.with(|d| *d.borrow_mut() = Some(bd));
        let mut ctx: BlurayContext<MockBd> = BlurayContext {
            playlist: 2,
            angle: 1,
            chapter: 3,
            ..Default::default()
        };
        // The "bluray:" prefix is stripped (av_strstart); flags unused.
        assert_eq!(bluray_open(&mut ctx, "bluray:/disc", 0), 0);
        let calls = ctx.bd.as_ref().unwrap().calls();
        assert_eq!(
            calls,
            vec![
                "get_disc_info",
                "get_titles(0x3,180)",
                "select_playlist(2)",
                "select_angle(1)",
                "seek_chapter(2)",
            ]
        );
        // No prefix: the path is passed through unchanged.
        NEXT_DISC.with(|d| *d.borrow_mut() = Some(MockBd::new(0x01, &[(1, 100 * T)], Vec::new())));
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "/disc", 0), 0);
    }

    #[test]
    fn open_failure_paths() {
        // bd_open returns NULL (unknown disc): AVERROR(EIO).
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "bluray:/missing", 0), AVERROR_EIO);
        assert!(ctx.bd.is_none());

        // check_disc_info failure: AVERROR(EIO).
        NEXT_DISC.with(|d| *d.borrow_mut() = Some(MockBd::new(0x00, &[(1, 100 * T)], Vec::new())));
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "bluray:/disc", 0), AVERROR_EIO);

        // No usable playlists: AVERROR(EIO).
        NEXT_DISC.with(|d| *d.borrow_mut() = Some(MockBd::new(0x01, &[], Vec::new())));
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "bluray:/disc", 0), AVERROR_EIO);

        // bd_select_playlist <= 0: AVERROR(EIO).
        NEXT_DISC.with(|d| {
            let mut bd = MockBd::new(0x01, &[(1, 100 * T)], Vec::new());
            bd.select_playlist_ret = 0;
            *d.borrow_mut() = Some(bd);
        });
        let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
        assert_eq!(bluray_open(&mut ctx, "bluray:/disc", 0), AVERROR_EIO);
    }

    #[test]
    fn read_eof_and_seek_semantics() {
        let bd = MockBd::new(0x01, &[(1, 100 * T)], b"abcdef".to_vec());
        let mut ctx: BlurayContext<MockBd> = BlurayContext {
            bd: Some(bd),
            ..Default::default()
        };
        // read
        let mut buf = [0u8; 4];
        assert_eq!(bluray_read(&mut ctx, &mut buf), 4);
        assert_eq!(&buf, b"abcd");
        assert_eq!(bluray_read(&mut ctx, &mut buf), 2);
        assert_eq!(&buf[..2], b"ef");
        assert_eq!(bluray_read(&mut ctx, &mut buf), AVERROR_EOF);
        // seek: absolute, whence ignored
        assert_eq!(bluray_seek(&mut ctx, 2, SEEK_SET), 2);
        assert_eq!(bluray_seek(&mut ctx, 0, SEEK_CUR), 0);
        assert_eq!(bluray_seek(&mut ctx, -1, SEEK_END), -1);
        assert_eq!(bluray_seek(&mut ctx, 0, AVSEEK_SIZE), 6);
        assert_eq!(bluray_seek(&mut ctx, 0, 12345), i64::from(AVERROR_EINVAL));
        // NULL handle
        let mut closed: BlurayContext<MockBd> = BlurayContext::default();
        assert_eq!(bluray_read(&mut closed, &mut buf), AVERROR_EFAULT);
        assert_eq!(
            bluray_seek(&mut closed, 0, SEEK_SET),
            i64::from(AVERROR_EFAULT)
        );
        assert_eq!(bluray_close(&mut closed), 0);
        // close clears the handle
        assert_eq!(bluray_close(&mut ctx), 0);
        assert!(ctx.bd.is_none());
        assert_eq!(bluray_read(&mut ctx, &mut buf), AVERROR_EFAULT);
    }
}
