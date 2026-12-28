//! `DVD-Video` demuxer - port of `libavformat/dvdvideodec.c`
//! (`ff_dvdvideo_demuxer`, FFmpeg release/9.1, commit `08fe207`).
//!
//! Upstream this demuxer is powered by the external [libdvdnav] and
//! [libdvdread] C libraries: it opens a DVD-Video volume, parses the IFO
//! structures, drives the DVD navigation VM and demuxes the resulting
//! MPEG-PS blocks through an inner `mpegps` demuxer.
//!
//! [libdvdnav]: https://www.videolan.org/developers/libdvdnav.html
//! [libdvdread]: https://www.videolan.org/developers/libdvdread.html
//!
//! # Rust model
//!
//! Neither library can be linked here (no external crates,
//! `#![forbid(unsafe_code)]`), so the whole external surface is modelled
//! as Rust traits and the control flow is a literal port:
//!
//! * [`DvdVideoBackend`] replaces libdvdread + libdvdnav. It owns the
//!   `dvd_reader_t` / `dvdnav_t` / `dvd_file_t` handles (the C context
//!   stores them as pointers; the port stores `bool` "is open" flags and
//!   the backend owns the handles). `ifo_open` returns an owned
//!   [`IfoHandle`] (the C stores an `ifo_handle_t *`; the port stores the
//!   value). `nav_get_current_nav_pci` / `nav_get_current_nav_dsi` return
//!   owned [`Pci`] / [`Dsi`] clones (the C returns pointers into dvdnav
//!   internal state). `nav_describe_title_chapters` fills a `Vec<u64>`
//!   (the C `malloc`s an array the demuxer `free`s in `play_close`).
//! * [`SubDemuxer`] replaces the inner MPEG-PS demuxer (`avformat_open_input`
//!   with `ff_mpegps_demuxer` over a custom `AVIOContext`).
//!   `rustmpeg-formats-raw` does not depend on `rustmpeg-formats-mpegps`,
//!   so the host supplies the sub-demuxer; [`dvdvideo_subdemux_read_data`]
//!   (the C `AVIOContext.read_packet` callback) is ported standalone for
//!   direct testing.
//! * The libdvdread / libdvdnav public structs used by the demuxer
//!   (`video_attr_t`, `audio_attr_t`, `subp_attr_t`, `cell_playback_t`,
//!   `pgc_t`, `ifo_handle_t`, `pci_t`, `dsi_t`, the dvdnav event structs,
//!   ...) are ported in full with owned Rust fields. C bitfields become
//!   plain `u8` fields holding the same logical values.
//! * `navRead_PCI` / `navRead_DSI` (libdvdread `nav_read.c`) are ported as
//!   [`nav_read_pci`] / [`nav_read_dsi`] with the libdvdread `getbits`
//!   bit reader inlined; out-of-bounds reads return 0 (the C reads past
//!   the buffer; only the unused DSI zero-padding is affected).
//! * `ff_dvdvideo_demuxer` is **not** registered in any demuxer registry
//!   (the demuxer opens a DVD by URL, it does not probe bytes); the
//!   descriptor's observable scalar fields are exposed as
//!   [`FF_DVDVIDEO_DEMUXER`] / [`DVDVIDEO_PRIV_DATA_SIZE`] and the option
//!   table as [`DVDVIDEO_OPTIONS`].
//!
//! # Documented skips / deviations
//!
//! * `av_log(s, ...)` is emitted through `rustmpeg_util::log::av_log` with
//!   a `None` class context (the port has no `AVFormatContext` `AVClass`
//!   object); the C `[dvdvideo @ 0x...]` prefix is the default log
//!   callback's job. All C log sites are kept.
//! * `ffstream(st)->request_probe` / `need_parsing` /
//!   `display_aspect_ratio` are not modelled: the local `AVStream` has no
//!   such fields (the same limit documented by
//!   `rustmpeg-format-core::s337m`). The `AVSTREAM_PARSE_HEADERS` value is
//!   exposed as [`AVSTREAM_PARSE_HEADERS`] for hosts that track it.
//! * `avpriv_new_chapter` is not ported in `rustmpeg-format-core`; the
//!   port appends an [`AVChapter`] directly (the C helper only allocates
//!   and appends for the non-`AV_NOPTS_VALUE` end used here).
//! * `av_dict_set(&st->metadata, "language", ...)` appends to the local
//!   `AVStream.metadata: Vec<(String, String)>`.
//! * `ff_check_interrupt` is not modelled (the local `AVFormatContext`
//!   has no `interrupt_callback`); the C poll returns 0 here.
//! * C NULL-dereference UB (e.g. a missing mandatory IFO sub-structure)
//!   is modelled as a panic with a clear message instead of a segfault.
//! * The sub-demuxer `AVIOContext` (`mpeg_buf` / `mpeg_pb`) is not
//!   modelled byte-for-byte: the backend's [`SubDemuxer`] owns the block
//!   source. `mpeg_buf` is kept as the `DVDVIDEO_BLOCK_SIZE` scratch buffer
//!   the C allocates.
//! * The C `dvdvideo_play_open` sets `state->dvdnav` from the
//!   `dvdnav_open2` out-pointer; the port sets the `dvdnav` flag from the
//!   status return (the backend does not expose the pointer).
//!
//! # Traps kept from C
//!
//! * `dvdvideo_menu_next_ps_block` rejects a NAV packet whose
//!   `PCI_START_BYTE-4` / `DSI_START_BYTE-4` bytes equal the PES
//!   private_stream_1 header `00 00 01 BF` (the check is `!memcmp(...)`,
//!   i.e. it fires when the header *is* present) and requires
//!   `read_buf[44] == 0x00` / `read_buf[1030] == 0x01`.
//! * `dvdvideo_read_packet` discards (returns `FFERROR_REDO`) packets that
//!   are unmapped, have unset PTS/DTS, arrive before the first video
//!   keyframe, have negative PTS, or (for AC3) fail
//!   `av_ac3_parse_header` / have a size mismatch; it also drops AC3
//!   packets whose PTS is not strictly increasing.
//! * `dvdvideo_read_seek` returns `AVERROR_PATCHWELCOME` for menus /
//!   chapter extraction, `AVERROR(ENOSYS)` for `AVSEEK_FLAG_BYTE`,
//!   `AVERROR(EINVAL)` out of range, and skips 3 VOBUs after a
//!   multi-angle seek.
//! * `dvdvideo_play_next_ps_block` returns `AVERROR_EOF` on `DVDNAV_STOP`,
//!   on navigating to a menu, on leaving the PGC, on a PTT regression and
//!   on `DVDNAV_STILL_FRAME` / `DVDNAV_HOP_CHANNEL` / `DVDNAV_HIGHLIGHT`
//!   while in the PS; it returns `AVERROR_INPUT_CHANGED` on an unexpected
//!   angle change.
//!
//! # Oracle
//!
//! `crates/rustmpeg-formats-raw/tests/oracle_raw_dvdvideodec.rs` +
//! `tests/oracle_raw_dvdvideodec/` compile the verbatim C with
//! `gcc -O2 -fwrapv` against the configured FFmpeg 9.1 tree and scripted
//! libdvdread/libdvdnav mocks, then replay the same scenarios through
//! this port and compare the transcript byte-for-byte.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avformat::{avpriv_set_pts_info, AVChapter};
use rustmpeg_format_core::avlanguage::{ff_convert_lang_to, AV_LANG_ISO639_2_BIBL};
use rustmpeg_format_core::context::{AVFormatContext, AV_TIME_BASE_Q};
use rustmpeg_format_core::dvdclut::{ff_dvdclut_palette_extradata_cat, ff_dvdclut_yuv_to_rgb};
use rustmpeg_codecs_audio::ac3_parser::av_ac3_parse_header;
use rustmpeg_util::error::{
    AVERROR_EXTERNAL, AVERROR_EXIT, AVERROR_INPUT_CHANGED, AVERROR_STREAM_NOT_FOUND,
};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NONE, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32,
};
use rustmpeg_util::{
    av_log, av_rescale_q, AVRational, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AV_NOPTS_VALUE, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_INFO,
    AV_LOG_TRACE, AV_LOG_VERBOSE, AV_LOG_WARNING,
};

/// `DVDVIDEO_MAX_PS_SEARCH_BLOCKS`.
pub const DVDVIDEO_MAX_PS_SEARCH_BLOCKS: i32 = 128;
/// `DVDVIDEO_BLOCK_SIZE`.
pub const DVDVIDEO_BLOCK_SIZE: i32 = 2048;
/// `DVDVIDEO_TIME_BASE_Q` (`{ 1, 90000 }`).
pub const DVDVIDEO_TIME_BASE_Q: AVRational = AVRational { num: 1, den: 90000 };
/// `DVDVIDEO_PTS_WRAP_BITS` (VOBUs use 32, PES allows 33).
pub const DVDVIDEO_PTS_WRAP_BITS: i32 = 32;
/// `DVDVIDEO_LIBDVDX_LOG_BUFFER_SIZE`.
pub const DVDVIDEO_LIBDVDX_LOG_BUFFER_SIZE: usize = 1024;

/// `PCI_START_BYTE` (complement of dvdread's `DSI_START_BYTE`).
pub const PCI_START_BYTE: i32 = 45;
/// `DSI_START_BYTE` (libdvdread `nav_types.h`).
pub const DSI_START_BYTE: i32 = 1031;
/// `dvdvideo_nav_header` (`{ 0x00, 0x00, 0x01, 0xBF }`).
pub const DVDVIDEO_NAV_HEADER: [u8; 4] = [0x00, 0x00, 0x01, 0xBF];
/// `SRI_END_OF_CELL`.
pub const SRI_END_OF_CELL: u32 = 0x3fff_ffff;

/// `FF_DVDCLUT_CLUT_LEN` (libavformat/dvdclut.h).
pub const FF_DVDCLUT_CLUT_LEN: usize = 16;
/// `FF_DVDCLUT_CLUT_SIZE`.
pub const FF_DVDCLUT_CLUT_SIZE: usize = FF_DVDCLUT_CLUT_LEN * core::mem::size_of::<u32>();

/// `AVSTREAM_PARSE_HEADERS` (libavformat/avformat.h).
pub const AVSTREAM_PARSE_HEADERS: i32 = 2;
/// `AVFMT_SHOW_IDS`.
pub const AVFMT_SHOW_IDS: i32 = 0x0008;
/// `AVFMT_TS_DISCONT`.
pub const AVFMT_TS_DISCONT: i32 = 0x0200;
/// `AVFMT_SEEK_TO_PTS`.
pub const AVFMT_SEEK_TO_PTS: i32 = 0x0400_0000;
/// `AVFMT_NOFILE`.
pub const AVFMT_NOFILE: i32 = 0x0001;
/// `AVFMT_NO_BYTE_SEEK`.
pub const AVFMT_NO_BYTE_SEEK: i32 = 0x8000;
/// `AVFMT_NOGENSEARCH`.
pub const AVFMT_NOGENSEARCH: i32 = 0x4000;
/// `AVFMT_NOBINSEARCH`.
pub const AVFMT_NOBINSEARCH: i32 = 0x2000;
/// `AVFMT_FLAG_CUSTOM_IO`.
pub const AVFMT_FLAG_CUSTOM_IO: i32 = 0x0080;
/// `AVFMT_FLAG_GENPTS`.
pub const AVFMT_FLAG_GENPTS: i32 = 0x0001;
/// `AVFMTCTX_UNSEEKABLE`.
pub const AVFMTCTX_UNSEEKABLE: i32 = 0x0002;
/// `AV_PKT_FLAG_KEY`.
pub const AV_PKT_FLAG_KEY: i32 = 0x0001;
/// `AVSEEK_FLAG_BYTE`.
pub const AVSEEK_FLAG_BYTE: i32 = 0x0002;
/// `AV_OPT_FLAG_DECODING_PARAM`.
pub const AV_OPT_FLAG_DECODING_PARAM: i32 = 1 << 1;
/// `AV_OPT_TYPE_INT`.
pub const AV_OPT_TYPE_INT: i32 = 2;
/// `AV_OPT_TYPE_BOOL`.
pub const AV_OPT_TYPE_BOOL: i32 = 18;

/// `FFERROR_REDO` (`FFERRTAG('R','E','D','O')`).
pub const FFERROR_REDO: i32 = -0x4f44_4552;
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = -38;

/// `DVDNAV_STATUS_OK`.
pub const DVDNAV_STATUS_OK: i32 = 1;
/// `DVDNAV_STATUS_ERR`.
pub const DVDNAV_STATUS_ERR: i32 = 0;

/// `DVDNAV_BLOCK_OK`.
pub const DVDNAV_BLOCK_OK: i32 = 0;
/// `DVDNAV_NOP`.
pub const DVDNAV_NOP: i32 = 1;
/// `DVDNAV_STILL_FRAME`.
pub const DVDNAV_STILL_FRAME: i32 = 2;
/// `DVDNAV_SPU_STREAM_CHANGE`.
pub const DVDNAV_SPU_STREAM_CHANGE: i32 = 3;
/// `DVDNAV_AUDIO_STREAM_CHANGE`.
pub const DVDNAV_AUDIO_STREAM_CHANGE: i32 = 4;
/// `DVDNAV_VTS_CHANGE`.
pub const DVDNAV_VTS_CHANGE: i32 = 5;
/// `DVDNAV_CELL_CHANGE`.
pub const DVDNAV_CELL_CHANGE: i32 = 6;
/// `DVDNAV_NAV_PACKET`.
pub const DVDNAV_NAV_PACKET: i32 = 7;
/// `DVDNAV_STOP`.
pub const DVDNAV_STOP: i32 = 8;
/// `DVDNAV_HIGHLIGHT`.
pub const DVDNAV_HIGHLIGHT: i32 = 9;
/// `DVDNAV_SPU_CLUT_CHANGE`.
pub const DVDNAV_SPU_CLUT_CHANGE: i32 = 10;
/// `DVDNAV_HOP_CHANNEL`.
pub const DVDNAV_HOP_CHANNEL: i32 = 12;
/// `DVDNAV_WAIT`.
pub const DVDNAV_WAIT: i32 = 13;

/// `DVD_READ_MENU_VOBS` (libdvdread `dvd_read_domain_t`).
pub const DVD_READ_MENU_VOBS: i32 = 2;

/// `DVD_DOMAIN_FirstPlay`.
pub const DVD_DOMAIN_FIRST_PLAY: i32 = 1;
/// `DVD_DOMAIN_VTSTitle`.
pub const DVD_DOMAIN_VTS_TITLE: i32 = 2;
/// `DVD_DOMAIN_VMGM`.
pub const DVD_DOMAIN_VMGM: i32 = 4;
/// `DVD_DOMAIN_VTSMenu`.
pub const DVD_DOMAIN_VTS_MENU: i32 = 8;

/// `AV_CHANNEL_LAYOUT_MONO` (FL/FC mask).
pub const AV_CHANNEL_LAYOUT_MONO: ChannelLayout = ChannelLayout { mask: 0x4, nb_channels: 1 };
/// `AV_CHANNEL_LAYOUT_STEREO`.
pub const AV_CHANNEL_LAYOUT_STEREO: ChannelLayout = ChannelLayout { mask: 0x3, nb_channels: 2 };
/// `AV_CHANNEL_LAYOUT_5POINT1`.
pub const AV_CHANNEL_LAYOUT_5POINT1: ChannelLayout = ChannelLayout { mask: 0x60f, nb_channels: 6 };
/// `AV_CHANNEL_LAYOUT_6POINT1`.
pub const AV_CHANNEL_LAYOUT_6POINT1: ChannelLayout = ChannelLayout { mask: 0x70f, nb_channels: 7 };
/// `AV_CHANNEL_LAYOUT_7POINT1`.
pub const AV_CHANNEL_LAYOUT_7POINT1: ChannelLayout = ChannelLayout { mask: 0x63f, nb_channels: 8 };

/// `AV_PIX_FMT_YUV420P`.
pub const AV_PIX_FMT_YUV420P: i32 = 0;
/// `AVCOL_RANGE_MPEG`.
pub const AVCOL_RANGE_MPEG: i32 = 1;

/// `AV_DISPOSITION_KARAOKE`.
pub const AV_DISPOSITION_KARAOKE: i32 = 0x0020;
/// `AV_DISPOSITION_VISUAL_IMPAIRED`.
pub const AV_DISPOSITION_VISUAL_IMPAIRED: i32 = 0x0100;
/// `AV_DISPOSITION_COMMENT`.
pub const AV_DISPOSITION_COMMENT: i32 = 0x0008;
/// `AV_DISPOSITION_FORCED`.
pub const AV_DISPOSITION_FORCED: i32 = 0x0040;

// ---------------------------------------------------------------------------
// libdvdread types (ifo_types.h, nav_types.h, dvd_reader.h)
// ---------------------------------------------------------------------------

/// `dvd_time_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DvdTime {
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub frame_u: u8,
}

/// `vm_cmd_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmCmd {
    pub bytes: [u8; 8],
}

/// `video_attr_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoAttr {
    pub mpeg_version: u8,
    pub video_format: u8,
    pub display_aspect_ratio: u8,
    pub permitted_df: u8,
    pub line21_cc_1: u8,
    pub line21_cc_2: u8,
    pub unknown1: u8,
    pub bit_rate: u8,
    pub picture_size: u8,
    pub letterboxed: u8,
    pub film_mode: u8,
}

/// `audio_attr_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioAttr {
    pub audio_format: u8,
    pub multichannel_extension: u8,
    pub lang_type: u8,
    pub application_mode: u8,
    pub quantization: u8,
    pub sample_frequency: u8,
    pub unknown1: u8,
    pub channels: u8,
    pub lang_code: u16,
    pub lang_extension: u8,
    pub code_extension: u8,
    pub unknown3: u8,
}

/// `subp_attr_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubpAttr {
    pub code_mode: u8,
    pub zero1: u8,
    #[allow(non_snake_case)]
    pub type_: u8,
    pub zero2: u8,
    pub lang_code: u16,
    pub lang_extension: u8,
    pub code_extension: u8,
}

/// `cell_playback_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CellPlayback {
    pub block_mode: u8,
    pub block_type: u8,
    pub seamless_play: u8,
    pub interleaved: u8,
    pub stc_discontinuity: u8,
    pub seamless_angle: u8,
    pub zero_1: u8,
    pub playback_mode: u8,
    pub restricted: u8,
    pub cell_type: u8,
    pub still_time: u8,
    pub cell_cmd_nr: u8,
    pub playback_time: DvdTime,
    pub first_sector: u32,
    pub first_ilvu_end_sector: u32,
    pub last_vobu_start_sector: u32,
    pub last_sector: u32,
}

/// `cell_position_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CellPosition {
    pub vob_id_nr: u16,
    pub zero_1: u8,
    pub cell_nr: u8,
}

/// `user_ops_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UserOps {
    pub zero: u8,
    pub video_pres_mode_change: u8,
    pub karaoke_audio_pres_mode_change: u8,
    pub angle_change: u8,
    pub subpic_stream_change: u8,
    pub audio_stream_change: u8,
    pub pause_on: u8,
    pub still_off: u8,
    pub button_select_or_activate: u8,
    pub resume: u8,
    pub chapter_menu_call: u8,
    pub angle_menu_call: u8,
    pub audio_menu_call: u8,
    pub subpic_menu_call: u8,
    pub root_menu_call: u8,
    pub title_menu_call: u8,
    pub backward_scan: u8,
    pub forward_scan: u8,
    pub next_pg_search: u8,
    pub prev_or_top_pg_search: u8,
    pub time_or_chapter_search: u8,
    pub go_up: u8,
    pub stop: u8,
    pub title_play: u8,
    pub chapter_search_or_play: u8,
    pub title_or_time_play: u8,
}

/// `pgc_command_tbl_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PgcCommandTbl {
    pub nr_of_pre: u16,
    pub nr_of_post: u16,
    pub nr_of_cell: u16,
    pub last_byte: u16,
    pub pre_cmds: Vec<VmCmd>,
    pub post_cmds: Vec<VmCmd>,
    pub cell_cmds: Vec<VmCmd>,
}

/// `pgc_t` (the pointers become owned `Vec`s).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pgc {
    pub zero_1: u16,
    pub nr_of_programs: u8,
    pub nr_of_cells: u8,
    pub playback_time: DvdTime,
    pub prohibited_ops: UserOps,
    pub audio_control: [u16; 8],
    pub subp_control: [u32; 32],
    pub next_pgc_nr: u16,
    pub prev_pgc_nr: u16,
    pub goup_pgc_nr: u16,
    pub pg_playback_mode: u8,
    pub still_time: u8,
    pub palette: [u32; 16],
    pub command_tbl_offset: u16,
    pub program_map_offset: u16,
    pub cell_playback_offset: u16,
    pub cell_position_offset: u16,
    pub command_tbl: Option<PgcCommandTbl>,
    pub program_map: Vec<u8>,
    pub cell_playback: Vec<CellPlayback>,
    pub cell_position: Vec<CellPosition>,
    pub ref_count: i32,
}

/// `pgci_srp_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PgciSrp {
    pub entry_id: u8,
    pub block_mode: u8,
    pub block_type: u8,
    pub zero_1: u8,
    pub ptl_id_mask: u16,
    pub pgc_start_byte: u32,
    pub pgc: Option<Pgc>,
}

/// `pgcit_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pgcit {
    pub nr_of_pgci_srp: u16,
    pub zero_1: u16,
    pub last_byte: u32,
    pub pgci_srp: Vec<PgciSrp>,
    pub ref_count: i32,
}

/// `pgci_lu_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PgciLu {
    pub lang_code: u16,
    pub lang_extension: u8,
    pub exists: u8,
    pub lang_start_byte: u32,
    pub pgcit: Option<Pgcit>,
}

/// `pgci_ut_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PgciUt {
    pub nr_of_lus: u16,
    pub zero_1: u16,
    pub last_byte: u32,
    pub lu: Vec<PgciLu>,
}

/// `cell_adr_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CellAdr {
    pub vob_id: u16,
    pub cell_id: u8,
    pub zero_1: u8,
    pub start_sector: u32,
    pub last_sector: u32,
}

/// `c_adt_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CAdt {
    pub nr_of_vobs: u16,
    pub zero_1: u16,
    pub last_byte: u32,
    pub cell_adr_table: Vec<CellAdr>,
}

/// `vobu_admap_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VobuAdmap {
    pub last_byte: u32,
    pub vobu_start_sectors: Vec<u32>,
}

/// `vmgi_mat_t` (only the fields the demuxer reads are populated by hosts;
/// the rest keep the C layout as zeroed placeholders).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmgiMat {
    pub vmg_identifier: [u8; 12],
    pub vmg_last_sector: u32,
    pub zero_1: [u8; 12],
    pub vmgi_last_sector: u32,
    pub zero_2: u8,
    pub specification_version: u8,
    pub vmg_category: u32,
    pub vmg_nr_of_volumes: u16,
    pub vmg_this_volume_nr: u16,
    pub disc_side: u8,
    pub zero_3: [u8; 19],
    pub vmg_nr_of_title_sets: u16,
    pub provider_identifier: [u8; 32],
    pub vmg_pos_code: u64,
    pub zero_4: [u8; 24],
    pub vmgi_last_byte: u32,
    pub first_play_pgc: u32,
    pub zero_5: [u8; 56],
    pub vmgm_vobs: u32,
    pub tt_srpt: u32,
    pub vmgm_pgci_ut: u32,
    pub ptl_mait: u32,
    pub vts_atrt: u32,
    pub txtdt_mgi: u32,
    pub vmgm_c_adt: u32,
    pub vmgm_vobu_admap: u32,
    pub zero_6: [u8; 32],
    pub vmgm_video_attr: VideoAttr,
    pub zero_7: u8,
    pub nr_of_vmgm_audio_streams: u8,
    pub vmgm_audio_attr: AudioAttr,
    pub zero_8: [AudioAttr; 7],
    pub zero_9: [u8; 17],
    pub nr_of_vmgm_subp_streams: u8,
    pub vmgm_subp_attr: SubpAttr,
    pub zero_10: [SubpAttr; 27],
}

/// `playback_type_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaybackType {
    pub zero_1: u8,
    pub multi_or_random_pgc_title: u8,
    pub jlc_exists_in_cell_cmd: u8,
    pub jlc_exists_in_prepost_cmd: u8,
    pub jlc_exists_in_button_cmd: u8,
    pub jlc_exists_in_tt_dom: u8,
    pub chapter_search_or_play: u8,
    pub title_or_time_play: u8,
}

/// `title_info_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TitleInfo {
    pub pb_ty: PlaybackType,
    pub nr_of_angles: u8,
    pub nr_of_ptts: u16,
    pub parental_id: u16,
    pub title_set_nr: u8,
    pub vts_ttn: u8,
    pub title_set_sector: u32,
}

/// `tt_srpt_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TtSrpt {
    pub nr_of_srpts: u16,
    pub zero_1: u16,
    pub last_byte: u32,
    pub title: Vec<TitleInfo>,
}

/// `vtsi_mat_t` (only the fields the demuxer reads are populated by hosts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VtsiMat {
    pub vts_identifier: [u8; 12],
    pub vts_last_sector: u32,
    pub zero_1: [u8; 12],
    pub vtsi_last_sector: u32,
    pub zero_2: u8,
    pub specification_version: u8,
    pub vts_category: u32,
    pub zero_3: u16,
    pub zero_4: u16,
    pub zero_5: u8,
    pub zero_6: [u8; 19],
    pub zero_7: u16,
    pub zero_8: [u8; 32],
    pub zero_9: u64,
    pub zero_10: [u8; 24],
    pub vtsi_last_byte: u32,
    pub zero_11: u32,
    pub zero_12: [u8; 56],
    pub vtsm_vobs: u32,
    pub vtstt_vobs: u32,
    pub vts_ptt_srpt: u32,
    pub vts_pgcit: u32,
    pub vtsm_pgci_ut: u32,
    pub vts_tmapt: u32,
    pub vtsm_c_adt: u32,
    pub vtsm_vobu_admap: u32,
    pub vts_c_adt: u32,
    pub vts_vobu_admap: u32,
    pub zero_13: [u8; 24],
    pub vtsm_video_attr: VideoAttr,
    pub zero_14: u8,
    pub nr_of_vtsm_audio_streams: u8,
    pub vtsm_audio_attr: AudioAttr,
    pub zero_15: [AudioAttr; 7],
    pub zero_16: [u8; 17],
    pub nr_of_vtsm_subp_streams: u8,
    pub vtsm_subp_attr: SubpAttr,
    pub zero_17: [SubpAttr; 27],
    pub zero_18: [u8; 2],
    pub vts_video_attr: VideoAttr,
    pub zero_19: u8,
    pub nr_of_vts_audio_streams: u8,
    pub vts_audio_attr: [AudioAttr; 8],
    pub zero_20: [u8; 17],
    pub nr_of_vts_subp_streams: u8,
    pub vts_subp_attr: [SubpAttr; 32],
    pub zero_21: u16,
}

// Manual `Default` for the two IFO management tables: `[u8; 56]` has no
// `Default` impl (the standard library only covers arrays up to 32).
impl Default for VmgiMat {
    fn default() -> Self {
        Self {
            vmg_identifier: [0; 12],
            vmg_last_sector: 0,
            zero_1: [0; 12],
            vmgi_last_sector: 0,
            zero_2: 0,
            specification_version: 0,
            vmg_category: 0,
            vmg_nr_of_volumes: 0,
            vmg_this_volume_nr: 0,
            disc_side: 0,
            zero_3: [0; 19],
            vmg_nr_of_title_sets: 0,
            provider_identifier: [0; 32],
            vmg_pos_code: 0,
            zero_4: [0; 24],
            vmgi_last_byte: 0,
            first_play_pgc: 0,
            zero_5: [0; 56],
            vmgm_vobs: 0,
            tt_srpt: 0,
            vmgm_pgci_ut: 0,
            ptl_mait: 0,
            vts_atrt: 0,
            txtdt_mgi: 0,
            vmgm_c_adt: 0,
            vmgm_vobu_admap: 0,
            zero_6: [0; 32],
            vmgm_video_attr: VideoAttr::default(),
            zero_7: 0,
            nr_of_vmgm_audio_streams: 0,
            vmgm_audio_attr: AudioAttr::default(),
            zero_8: [AudioAttr::default(); 7],
            zero_9: [0; 17],
            nr_of_vmgm_subp_streams: 0,
            vmgm_subp_attr: SubpAttr::default(),
            zero_10: [SubpAttr::default(); 27],
        }
    }
}

impl Default for VtsiMat {
    fn default() -> Self {
        Self {
            vts_identifier: [0; 12],
            vts_last_sector: 0,
            zero_1: [0; 12],
            vtsi_last_sector: 0,
            zero_2: 0,
            specification_version: 0,
            vts_category: 0,
            zero_3: 0,
            zero_4: 0,
            zero_5: 0,
            zero_6: [0; 19],
            zero_7: 0,
            zero_8: [0; 32],
            zero_9: 0,
            zero_10: [0; 24],
            vtsi_last_byte: 0,
            zero_11: 0,
            zero_12: [0; 56],
            vtsm_vobs: 0,
            vtstt_vobs: 0,
            vts_ptt_srpt: 0,
            vts_pgcit: 0,
            vtsm_pgci_ut: 0,
            vts_tmapt: 0,
            vtsm_c_adt: 0,
            vtsm_vobu_admap: 0,
            vts_c_adt: 0,
            vts_vobu_admap: 0,
            zero_13: [0; 24],
            vtsm_video_attr: VideoAttr::default(),
            zero_14: 0,
            nr_of_vtsm_audio_streams: 0,
            vtsm_audio_attr: AudioAttr::default(),
            zero_15: [AudioAttr::default(); 7],
            zero_16: [0; 17],
            nr_of_vtsm_subp_streams: 0,
            vtsm_subp_attr: SubpAttr::default(),
            zero_17: [SubpAttr::default(); 27],
            zero_18: [0; 2],
            vts_video_attr: VideoAttr::default(),
            zero_19: 0,
            nr_of_vts_audio_streams: 0,
            vts_audio_attr: [AudioAttr::default(); 8],
            zero_20: [0; 17],
            nr_of_vts_subp_streams: 0,
            vts_subp_attr: [SubpAttr::default(); 32],
            zero_21: 0,
        }
    }
}

/// `ptt_info_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PttInfo {
    pub pgcn: u16,
    pub pgn: u16,
}

/// `ttu_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ttu {
    pub nr_of_ptts: u16,
    pub ptt: Vec<PttInfo>,
}

/// `vts_ptt_srpt_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VtsPttSrpt {
    pub nr_of_srpts: u16,
    pub zero_1: u16,
    pub last_byte: u32,
    pub title: Vec<Ttu>,
}

/// `ifo_handle_t` (the C pointers become owned values).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IfoHandle {
    pub vmgi_mat: Option<VmgiMat>,
    pub tt_srpt: Option<TtSrpt>,
    pub first_play_pgc: Option<Pgc>,
    pub pgci_ut: Option<PgciUt>,
    pub menu_c_adt: Option<CAdt>,
    pub menu_vobu_admap: Option<VobuAdmap>,
    pub vtsi_mat: Option<VtsiMat>,
    pub vts_ptt_srpt: Option<VtsPttSrpt>,
    pub vts_pgcit: Option<Pgcit>,
    pub vts_c_adt: Option<CAdt>,
    pub vts_vobu_admap: Option<VobuAdmap>,
}

/// `pci_gi_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PciGi {
    pub nv_pck_lbn: u32,
    pub vobu_cat: u16,
    pub zero1: u16,
    pub vobu_uop_ctl: UserOps,
    pub vobu_s_ptm: u32,
    pub vobu_e_ptm: u32,
    pub vobu_se_e_ptm: u32,
    pub e_eltm: DvdTime,
    pub vobu_isrc: [u8; 32],
}

/// `nsml_agli_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NsmlAgli {
    pub nsml_agl_dsta: [u32; 9],
}

/// `hl_gi_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HlGi {
    pub hli_ss: u16,
    pub hli_s_ptm: u32,
    pub hli_e_ptm: u32,
    pub btn_se_e_ptm: u32,
    pub zero1: u8,
    pub btngr_ns: u8,
    pub zero2: u8,
    pub btngr1_dsp_ty: u8,
    pub zero3: u8,
    pub btngr2_dsp_ty: u8,
    pub zero4: u8,
    pub btngr3_dsp_ty: u8,
    pub btn_ofn: u8,
    pub btn_ns: u8,
    pub nsl_btn_ns: u8,
    pub zero5: u8,
    pub fosl_btnn: u8,
    pub foac_btnn: u8,
}

/// `btn_colit_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BtnColit {
    pub btn_coli: [[u32; 2]; 3],
}

/// `btni_t` (C bitfields as plain fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Btni {
    pub btn_coln: u8,
    pub x_start: u16,
    pub zero1: u8,
    pub x_end: u16,
    pub auto_action_mode: u8,
    pub y_start: u16,
    pub zero2: u8,
    pub y_end: u16,
    pub zero3: u8,
    pub up: u8,
    pub zero4: u8,
    pub down: u8,
    pub zero5: u8,
    pub left: u8,
    pub zero6: u8,
    pub right: u8,
    pub cmd: VmCmd,
}

/// `hli_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hli {
    pub hl_gi: HlGi,
    pub btn_colit: BtnColit,
    pub btnit: [Btni; 36],
}

impl Default for Hli {
    fn default() -> Self {
        Self {
            hl_gi: HlGi::default(),
            btn_colit: BtnColit::default(),
            btnit: [Btni::default(); 36],
        }
    }
}

/// `pci_t`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pci {
    pub pci_gi: PciGi,
    pub nsml_agli: NsmlAgli,
    pub hli: Hli,
    pub zero1: [u8; 189],
}

impl Default for Pci {
    fn default() -> Self {
        Self {
            pci_gi: PciGi::default(),
            nsml_agli: NsmlAgli::default(),
            hli: Hli::default(),
            zero1: [0; 189],
        }
    }
}

/// `dsi_gi_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsiGi {
    pub nv_pck_scr: u32,
    pub nv_pck_lbn: u32,
    pub vobu_ea: u32,
    pub vobu_1stref_ea: u32,
    pub vobu_2ndref_ea: u32,
    pub vobu_3rdref_ea: u32,
    pub vobu_vob_idn: u16,
    pub zero1: u8,
    pub vobu_c_idn: u8,
    pub c_eltm: DvdTime,
}

/// `sml_pbi_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmlPbi {
    pub category: u16,
    pub ilvu_ea: u32,
    pub ilvu_sa: u32,
    pub size: u16,
    pub vob_v_s_s_ptm: u32,
    pub vob_v_e_e_ptm: u32,
    pub vob_a: [[u32; 4]; 8],
}

/// `sml_agl_data_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmlAglData {
    pub address: u32,
    pub size: u16,
}

/// `sml_agli_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmlAgli {
    pub data: [SmlAglData; 9],
}

/// `vobu_sri_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VobuSri {
    pub next_video: u32,
    pub fwda: [u32; 19],
    pub next_vobu: u32,
    pub prev_vobu: u32,
    pub bwda: [u32; 19],
    pub prev_video: u32,
}

/// `synci_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Synci {
    pub a_synca: [u16; 8],
    pub sp_synca: [u32; 32],
}

/// `dsi_t`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dsi {
    pub dsi_gi: DsiGi,
    pub sml_pbi: SmlPbi,
    pub sml_agli: SmlAgli,
    pub vobu_sri: VobuSri,
    pub synci: Synci,
    pub zero1: [u8; 471],
}

impl Default for Dsi {
    fn default() -> Self {
        Self {
            dsi_gi: DsiGi::default(),
            sml_pbi: SmlPbi::default(),
            sml_agli: SmlAgli::default(),
            vobu_sri: VobuSri::default(),
            synci: Synci::default(),
            zero1: [0; 471],
        }
    }
}

// ---------------------------------------------------------------------------
// libdvdnav types (dvd_types.h, dvdnav_events.h)
// ---------------------------------------------------------------------------

/// `dvdnav_vts_change_event_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DvdnavVtsChangeEvent {
    pub old_vtsn: i32,
    pub old_domain: i32,
    pub new_vtsn: i32,
    pub new_domain: i32,
}

/// `dvdnav_cell_change_event_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DvdnavCellChangeEvent {
    pub celln: i32,
    pub pgn: i32,
    pub cell_length: i64,
    pub pg_length: i64,
    pub pgc_length: i64,
    pub cell_start: i64,
    pub pg_start: i64,
}

/// `DVD_MENU_Escape`.
pub const DVD_MENU_ESCAPE: i32 = 0;
/// `DVD_MENU_Title`.
pub const DVD_MENU_TITLE: i32 = 2;
/// `DVD_MENU_Root`.
pub const DVD_MENU_ROOT: i32 = 3;
/// `DVD_MENU_Subpicture`.
pub const DVD_MENU_SUBPICTURE: i32 = 4;
/// `DVD_MENU_Audio`.
pub const DVD_MENU_AUDIO: i32 = 5;
/// `DVD_MENU_Angle`.
pub const DVD_MENU_ANGLE: i32 = 6;
/// `DVD_MENU_Part`.
pub const DVD_MENU_PART: i32 = 7;

// ---------------------------------------------------------------------------
// libdvdread bit reader + navRead_PCI / navRead_DSI (nav_read.c, bitreader.c)
// ---------------------------------------------------------------------------

/// `getbits_state_t`.
#[derive(Debug, Clone, Copy)]
struct GetBitsState<'a> {
    start: &'a [u8],
    byte_position: u32,
    bit_position: u32,
}

/// `dvdread_getbits_init`.
fn getbits_init<'a>(state: &mut GetBitsState<'a>, start: &'a [u8]) -> bool {
    state.start = start;
    state.bit_position = 0;
    state.byte_position = 0;
    true
}

/// `dvdread_getbits` (verbatim algorithm; out-of-bounds reads return 0,
/// the C reads past the buffer — only the unused DSI zero-padding is
/// affected).
#[allow(unused_assignments)] // the C sets number_of_bits = 0 before returning
fn getbits(state: &mut GetBitsState<'_>, number_of_bits: u32) -> u32 {
    let mut result: u32 = 0;
    let mut byte: u32;
    let mut number_of_bits = number_of_bits;
    debug_assert!(number_of_bits <= 32);
    let start = state.start;
    let read = |pos: u32| -> u32 { start.get(pos as usize).copied().unwrap_or(0) as u32 };

    if state.bit_position > 0 {
        /* Last getbits left us in the middle of a byte. */
        if number_of_bits > 8 - state.bit_position {
            /* this getbits will span 2 or more bytes. */
            byte = read(state.byte_position) << state.bit_position;
            byte >>= state.bit_position;
            result = byte;
            number_of_bits -= 8 - state.bit_position;
            state.bit_position = 0;
            state.byte_position += 1;
        } else {
            byte = read(state.byte_position) << state.bit_position;
            byte >>= 8 - number_of_bits;
            result = byte;
            state.bit_position += number_of_bits;
            if state.bit_position == 8 {
                state.bit_position = 0;
                state.byte_position += 1;
            }
            number_of_bits = 0;
        }
    }
    if state.bit_position == 0 {
        while number_of_bits > 7 {
            result = (result << 8) + read(state.byte_position);
            state.byte_position += 1;
            number_of_bits -= 8;
        }
        if number_of_bits > 0 {
            /* number_of_bits < 8 */
            byte = read(state.byte_position) << state.bit_position;
            state.bit_position += number_of_bits;
            byte >>= 8 - number_of_bits;
            result = (result << number_of_bits) + byte;
            number_of_bits = 0;
        }
    }

    result
}

/// `navRead_PCI` (libdvdread `nav_read.c`, verbatim field order).
pub fn nav_read_pci(pci: &mut Pci, buffer: &[u8]) {
    let mut state = GetBitsState { start: buffer, byte_position: 0, bit_position: 0 };
    if !getbits_init(&mut state, buffer) {
        panic!("navRead_PCI: NULL buffer");
    }

    /* pci pci_gi */
    pci.pci_gi.nv_pck_lbn = getbits(&mut state, 32);
    pci.pci_gi.vobu_cat = getbits(&mut state, 16) as u16;
    pci.pci_gi.zero1 = getbits(&mut state, 16) as u16;
    pci.pci_gi.vobu_uop_ctl.zero = getbits(&mut state, 7) as u8;
    pci.pci_gi.vobu_uop_ctl.video_pres_mode_change = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.karaoke_audio_pres_mode_change = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.angle_change = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.subpic_stream_change = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.audio_stream_change = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.pause_on = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.still_off = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.button_select_or_activate = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.resume = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.chapter_menu_call = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.angle_menu_call = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.audio_menu_call = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.subpic_menu_call = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.root_menu_call = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.title_menu_call = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.backward_scan = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.forward_scan = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.next_pg_search = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.prev_or_top_pg_search = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.time_or_chapter_search = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.go_up = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.stop = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.title_play = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.chapter_search_or_play = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_uop_ctl.title_or_time_play = getbits(&mut state, 1) as u8;
    pci.pci_gi.vobu_s_ptm = getbits(&mut state, 32);
    pci.pci_gi.vobu_e_ptm = getbits(&mut state, 32);
    pci.pci_gi.vobu_se_e_ptm = getbits(&mut state, 32);
    pci.pci_gi.e_eltm.hour = getbits(&mut state, 8) as u8;
    pci.pci_gi.e_eltm.minute = getbits(&mut state, 8) as u8;
    pci.pci_gi.e_eltm.second = getbits(&mut state, 8) as u8;
    pci.pci_gi.e_eltm.frame_u = getbits(&mut state, 8) as u8;
    for i in 0..32 {
        pci.pci_gi.vobu_isrc[i] = getbits(&mut state, 8) as u8;
    }

    /* pci nsml_agli */
    for i in 0..9 {
        pci.nsml_agli.nsml_agl_dsta[i] = getbits(&mut state, 32);
    }

    /* pci hli hli_gi */
    pci.hli.hl_gi.hli_ss = getbits(&mut state, 16) as u16;
    pci.hli.hl_gi.hli_s_ptm = getbits(&mut state, 32);
    pci.hli.hl_gi.hli_e_ptm = getbits(&mut state, 32);
    pci.hli.hl_gi.btn_se_e_ptm = getbits(&mut state, 32);
    pci.hli.hl_gi.zero1 = getbits(&mut state, 2) as u8;
    pci.hli.hl_gi.btngr_ns = getbits(&mut state, 2) as u8;
    pci.hli.hl_gi.zero2 = getbits(&mut state, 1) as u8;
    pci.hli.hl_gi.btngr1_dsp_ty = getbits(&mut state, 3) as u8;
    pci.hli.hl_gi.zero3 = getbits(&mut state, 1) as u8;
    pci.hli.hl_gi.btngr2_dsp_ty = getbits(&mut state, 3) as u8;
    pci.hli.hl_gi.zero4 = getbits(&mut state, 1) as u8;
    pci.hli.hl_gi.btngr3_dsp_ty = getbits(&mut state, 3) as u8;
    pci.hli.hl_gi.btn_ofn = getbits(&mut state, 8) as u8;
    pci.hli.hl_gi.btn_ns = getbits(&mut state, 8) as u8;
    pci.hli.hl_gi.nsl_btn_ns = getbits(&mut state, 8) as u8;
    pci.hli.hl_gi.zero5 = getbits(&mut state, 8) as u8;
    pci.hli.hl_gi.fosl_btnn = getbits(&mut state, 8) as u8;
    pci.hli.hl_gi.foac_btnn = getbits(&mut state, 8) as u8;

    /* pci hli btn_colit */
    for i in 0..3 {
        for j in 0..2 {
            pci.hli.btn_colit.btn_coli[i][j] = getbits(&mut state, 32);
        }
    }

    /* pci hli btni */
    for i in 0..36 {
        pci.hli.btnit[i].btn_coln = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].x_start = getbits(&mut state, 10) as u16;
        pci.hli.btnit[i].zero1 = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].x_end = getbits(&mut state, 10) as u16;
        pci.hli.btnit[i].auto_action_mode = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].y_start = getbits(&mut state, 10) as u16;
        pci.hli.btnit[i].zero2 = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].y_end = getbits(&mut state, 10) as u16;
        pci.hli.btnit[i].zero3 = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].up = getbits(&mut state, 6) as u8;
        pci.hli.btnit[i].zero4 = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].down = getbits(&mut state, 6) as u8;
        pci.hli.btnit[i].zero5 = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].left = getbits(&mut state, 6) as u8;
        pci.hli.btnit[i].zero6 = getbits(&mut state, 2) as u8;
        pci.hli.btnit[i].right = getbits(&mut state, 6) as u8;
        /* pci vm_cmd */
        for j in 0..8 {
            pci.hli.btnit[i].cmd.bytes[j] = getbits(&mut state, 8) as u8;
        }
    }
}

/// `navRead_DSI` (libdvdread `nav_read.c`, verbatim field order).
pub fn nav_read_dsi(dsi: &mut Dsi, buffer: &[u8]) {
    let mut state = GetBitsState { start: buffer, byte_position: 0, bit_position: 0 };
    if !getbits_init(&mut state, buffer) {
        panic!("navRead_DSI: NULL buffer");
    }

    /* dsi dsi gi */
    dsi.dsi_gi.nv_pck_scr = getbits(&mut state, 32);
    dsi.dsi_gi.nv_pck_lbn = getbits(&mut state, 32);
    dsi.dsi_gi.vobu_ea = getbits(&mut state, 32);
    dsi.dsi_gi.vobu_1stref_ea = getbits(&mut state, 32);
    dsi.dsi_gi.vobu_2ndref_ea = getbits(&mut state, 32);
    dsi.dsi_gi.vobu_3rdref_ea = getbits(&mut state, 32);
    dsi.dsi_gi.vobu_vob_idn = getbits(&mut state, 16) as u16;
    dsi.dsi_gi.zero1 = getbits(&mut state, 8) as u8;
    dsi.dsi_gi.vobu_c_idn = getbits(&mut state, 8) as u8;
    dsi.dsi_gi.c_eltm.hour = getbits(&mut state, 8) as u8;
    dsi.dsi_gi.c_eltm.minute = getbits(&mut state, 8) as u8;
    dsi.dsi_gi.c_eltm.second = getbits(&mut state, 8) as u8;
    dsi.dsi_gi.c_eltm.frame_u = getbits(&mut state, 8) as u8;

    /* dsi sml pbi */
    dsi.sml_pbi.category = getbits(&mut state, 16) as u16;
    dsi.sml_pbi.ilvu_ea = getbits(&mut state, 32);
    dsi.sml_pbi.ilvu_sa = getbits(&mut state, 32);
    dsi.sml_pbi.size = getbits(&mut state, 16) as u16;
    dsi.sml_pbi.vob_v_s_s_ptm = getbits(&mut state, 32);
    dsi.sml_pbi.vob_v_e_e_ptm = getbits(&mut state, 32);
    for i in 0..8 {
        dsi.sml_pbi.vob_a[i][0] = getbits(&mut state, 32);
        dsi.sml_pbi.vob_a[i][1] = getbits(&mut state, 32);
        dsi.sml_pbi.vob_a[i][2] = getbits(&mut state, 32);
        dsi.sml_pbi.vob_a[i][3] = getbits(&mut state, 32);
    }

    /* dsi sml agli */
    for i in 0..9 {
        dsi.sml_agli.data[i].address = getbits(&mut state, 32);
        dsi.sml_agli.data[i].size = getbits(&mut state, 16) as u16;
    }

    /* dsi vobu sri */
    dsi.vobu_sri.next_video = getbits(&mut state, 32);
    for i in 0..19 {
        dsi.vobu_sri.fwda[i] = getbits(&mut state, 32);
    }
    dsi.vobu_sri.next_vobu = getbits(&mut state, 32);
    dsi.vobu_sri.prev_vobu = getbits(&mut state, 32);
    for i in 0..19 {
        dsi.vobu_sri.bwda[i] = getbits(&mut state, 32);
    }
    dsi.vobu_sri.prev_video = getbits(&mut state, 32);

    /* dsi synci */
    for i in 0..8 {
        dsi.synci.a_synca[i] = getbits(&mut state, 16) as u16;
    }
    for i in 0..32 {
        dsi.synci.sp_synca[i] = getbits(&mut state, 32);
    }
}

// ---------------------------------------------------------------------------
// external-library traits
// ---------------------------------------------------------------------------

/// The inner MPEG-PS sub-demuxer (upstream `avformat_open_input` with
/// `ff_mpegps_demuxer` over a custom `AVIOContext`).
///
/// `rustmpeg-formats-raw` does not depend on `rustmpeg-formats-mpegps`,
/// so the host supplies the sub-demuxer. The C `AVIOContext.read_packet`
/// callback ([`dvdvideo_subdemux_read_data`]) is ported standalone; a real
/// host wires it into its `SubDemuxer`. The stream-table accessors mirror
/// `c->mpeg_ctx->streams[idx]` (the C reads them in `dvdvideo_read_packet`).
pub trait SubDemuxer: std::fmt::Debug {
    /// `avformat_open_input(&ctx, "", &ff_mpegps_demuxer.p, NULL)`.
    fn open(&mut self) -> i32;
    /// `av_read_frame(ctx, pkt)`.
    fn read_frame(&mut self, pkt: &mut AVPacket) -> i32;
    /// `avformat_close_input(&ctx)`.
    fn close(&mut self);
    /// `c->mpeg_ctx->streams[idx]->id`.
    fn stream_id(&mut self, idx: i32) -> i32;
    /// `c->mpeg_ctx->streams[idx]->codecpar->codec_type`.
    fn stream_codec_type(&mut self, idx: i32) -> i32;
    /// `c->mpeg_ctx->streams[idx]->codecpar->codec_id`.
    fn stream_codec_id(&mut self, idx: i32) -> i32;
}

/// libdvdread + libdvdnav backend. The C context stores the
/// `dvd_reader_t` / `dvdnav_t` / `dvd_file_t` handles as pointers; the
/// backend owns them and the context mirrors the NULL checks with `bool`s.
///
/// Status-returning methods use the C `DVDNAV_STATUS_OK` /
/// `DVDNAV_STATUS_ERR` convention and out-parameters, exactly like the C
/// API.
pub trait DvdVideoBackend: Default {
    // ---- libdvdread ----

    /// `DVDOpen2(priv, &logcb, url)`: `true` on success.
    fn open2(&mut self, url: &str) -> bool;
    /// `DVDClose(dvd)`.
    fn close(&mut self);
    /// `ifoOpen(dvd, title)`: owned IFO (title 0 = VMG).
    fn ifo_open(&mut self, title: i32) -> Option<IfoHandle>;
    /// `DVDOpenFile(dvd, titlenum, domain)`: `true` on success.
    fn file_open(&mut self, titlenum: i32, domain: i32) -> bool;
    /// `DVDCloseFile(file)`.
    fn file_close(&mut self);
    /// `DVDReadBlocks(file, offset, block_count, data)`: blocks read, -1
    /// on error.
    fn read_blocks(&mut self, offset: i32, block_count: usize, data: &mut [u8]) -> i64;

    // ---- libdvdnav ----

    /// `dvdnav_open2(&dvdnav, priv, &logcb, url)`.
    fn nav_open2(&mut self, url: &str) -> i32;
    /// `dvdnav_close(dvdnav)`.
    fn nav_close(&mut self) -> i32;
    /// `dvdnav_err_to_string(dvdnav)`.
    fn nav_err_to_string(&mut self) -> String;
    /// `dvdnav_set_readahead_flag(dvdnav, flag)`.
    fn nav_set_readahead_flag(&mut self, flag: i32) -> i32;
    /// `dvdnav_set_PGC_positioning_flag(dvdnav, flag)`.
    fn nav_set_pgc_positioning_flag(&mut self, flag: i32) -> i32;
    /// `dvdnav_get_region_mask(dvdnav, &mask)`.
    fn nav_get_region_mask(&mut self, mask: &mut i32) -> i32;
    /// `dvdnav_set_region_mask(dvdnav, mask)`.
    fn nav_set_region_mask(&mut self, mask: i32) -> i32;
    /// `dvdnav_program_play(dvdnav, title, pgcn, pgn)`.
    fn nav_program_play(&mut self, title: i32, pgcn: i32, pgn: i32) -> i32;
    /// `dvdnav_part_play(dvdnav, title, part)`.
    fn nav_part_play(&mut self, title: i32, part: i32) -> i32;
    /// `dvdnav_current_title_program(dvdnav, &title, &pgcn, &pgn)`.
    fn nav_current_title_program(&mut self, title: &mut i32, pgcn: &mut i32, pgn: &mut i32) -> i32;
    /// `dvdnav_angle_change(dvdnav, angle)`.
    fn nav_angle_change(&mut self, angle: i32) -> i32;
    /// `dvdnav_describe_title_chapters(dvdnav, title, &times, &duration)`:
    /// the number of PGs (0 = error).
    fn nav_describe_title_chapters(&mut self, title: i32, times: &mut Vec<u64>, duration: &mut u64) -> u32;
    /// `dvdnav_get_current_time(dvdnav)`.
    fn nav_get_current_time(&mut self) -> i64;
    /// `dvdnav_get_next_block(dvdnav, buf, &event, &len)`.
    fn nav_get_next_block(&mut self, buf: &mut [u8], event: &mut i32, len: &mut i32) -> i32;
    /// `dvdnav_current_title_info(dvdnav, &title, &part)`.
    fn nav_current_title_info(&mut self, title: &mut i32, part: &mut i32) -> i32;
    /// `dvdnav_is_domain_vts(dvdnav)`.
    fn nav_is_domain_vts(&mut self) -> bool;
    /// `dvdnav_get_angle_info(dvdnav, &angle, &nb_angles)`.
    fn nav_get_angle_info(&mut self, angle: &mut i32, nb_angles: &mut i32) -> i32;
    /// `dvdnav_get_current_nav_pci(dvdnav)`: owned clone (C returns a
    /// pointer into dvdnav internal state).
    fn nav_get_current_nav_pci(&mut self) -> Option<Pci>;
    /// `dvdnav_get_current_nav_dsi(dvdnav)`: owned clone.
    fn nav_get_current_nav_dsi(&mut self) -> Option<Dsi>;
    /// `dvdnav_wait_skip(dvdnav)`.
    fn nav_wait_skip(&mut self) -> i32;
    /// `dvdnav_still_skip(dvdnav)`.
    fn nav_still_skip(&mut self) -> i32;
    /// `dvdnav_time_search(dvdnav, time)`.
    fn nav_time_search(&mut self, time: u64) -> i32;
    /// Create the inner MPEG-PS sub-demuxer (the C hardcodes
    /// `ff_mpegps_demuxer`).
    fn make_subdemuxer(&mut self) -> Box<dyn SubDemuxer>;
}

// ---------------------------------------------------------------------------
// demuxer state
// ---------------------------------------------------------------------------

/// `DVDVideoVTSVideoStreamEntry`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DvdVideoVtsVideoStreamEntry {
    pub startcode: i32,
    pub codec_id: i32,
    pub width: i32,
    pub height: i32,
    pub dar: AVRational,
    pub framerate: AVRational,
}

/// `DVDVideoPGCAudioStreamEntry`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DvdVideoPgcAudioStreamEntry {
    pub startcode: i32,
    pub codec_id: i32,
    pub sample_fmt: i32,
    pub sample_rate: i32,
    pub bit_depth: i32,
    pub nb_channels: i32,
    pub ch_layout: ChannelLayout,
    pub disposition: i32,
    pub lang_iso: Option<&'static str>,
}

/// `DVDVideoPGCSubtitleStreamEntry`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DvdVideoPgcSubtitleStreamEntry {
    pub startcode: i32,
    pub viewport: i32,
    pub disposition: i32,
    pub clut: [u32; FF_DVDCLUT_CLUT_LEN],
    pub lang_iso: Option<&'static str>,
}

/// `enum DVDVideoSubpictureViewport`.
pub mod subp_viewport {
    pub const FULLSCREEN: i32 = 0;
    pub const WIDESCREEN: i32 = 1;
    pub const LETTERBOX: i32 = 2;
    pub const PANSCAN: i32 = 3;
}

/// `dvdvideo_subp_viewport_labels`.
pub const DVDVIDEO_SUBP_VIEWPORT_LABELS: [&str; 4] =
    ["Fullscreen", "Widescreen", "Letterbox", "Pan and Scan"];

/// `DVDVideoPlaybackState`.
#[derive(Debug, Clone, Default)]
pub struct DvdVideoPlaybackState {
    pub celln: i32,
    pub entry_pgn: i32,
    pub in_pgc: i32,
    pub in_ps: i32,
    pub in_vts: i32,
    pub is_seeking: i32,
    pub nav_pts: i64,
    pub nb_vobu_skip: i32,
    pub pgc_duration_est: u64,
    pub pgc_elapsed: u64,
    pub pgc_nb_pg_est: i32,
    pub pgcn: i32,
    pub pgn: i32,
    pub ptm_discont: i32,
    pub ptm_offset: i64,
    pub ptt: i32,
    pub vobu_duration: u32,
    pub vobu_e_ptm: u32,
    pub vtsn: i32,
    /// `uint64_t *pgc_pg_times_est` (C `malloc`s, `play_close` `free`s).
    pub pgc_pg_times_est: Vec<u64>,
    /// `pgc_t *pgc` (C points into the IFO; the port owns a clone).
    pub pgc: Option<Pgc>,
    /// `dvdnav_t *dvdnav` (backend owns the handle; `false` = NULL).
    pub dvdnav: bool,
    pub celln_start: i32,
    pub celln_end: i32,
    pub sector_offset: i32,
    pub sector_end: u32,
    pub vobu_next: u32,
    pub vobu_remaining: u32,
    /// `dvd_file_t *vob_file` (backend owns the handle; `false` = NULL).
    pub vob_file: bool,
}

/// One scripted sub-demux packet (the host's `SubDemuxer` replay queue).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubDemuxPacket {
    pub stream_index: i32,
    pub pts: i64,
    pub dts: i64,
    pub flags: i32,
    pub data: Vec<u8>,
}

/// `DVDVideoDemuxContext` (`s->priv_data`).
#[derive(Debug)]
pub struct DvdVideoDemuxContext<B: DvdVideoBackend> {
    // options
    pub opt_angle: i32,
    pub opt_chapter_end: i32,
    pub opt_chapter_start: i32,
    pub opt_menu: i32,
    pub opt_menu_lu: i32,
    pub opt_menu_vts: i32,
    pub opt_pg: i32,
    pub opt_pgc: i32,
    pub opt_preindex: i32,
    pub opt_region: i32,
    pub opt_title: i32,
    pub opt_trim: i32,

    // subdemux
    /// `AVFormatContext *mpeg_ctx` (the inner MPEG-PS demuxer).
    pub mpeg_ctx: Option<Box<dyn SubDemuxer>>,
    /// `uint8_t *mpeg_buf` (the C `av_mallocz(DVDVIDEO_BLOCK_SIZE)`).
    pub mpeg_buf: Vec<u8>,

    // volume
    pub vmg_ifo: Option<IfoHandle>,
    pub vts_ifo: Option<IfoHandle>,

    // playback control
    pub first_pts: i64,
    pub nb_angles: i32,
    pub play_started: bool,
    pub play_state: DvdVideoPlaybackState,
    /// `int64_t *prev_pts` (C `av_malloc`s in `read_header`).
    pub prev_pts: Vec<i64>,
    pub pts_offset: i64,
    pub seek_warned: bool,
    pub subdemux_reset: bool,

    /// The libdvdread/libdvdnav backend (the C handles live here).
    pub backend: B,
}

impl<B: DvdVideoBackend> Default for DvdVideoDemuxContext<B> {
    fn default() -> Self {
        Self {
            opt_angle: 1,
            opt_chapter_end: 0,
            opt_chapter_start: 1,
            opt_menu: 0,
            opt_menu_lu: 1,
            opt_menu_vts: 1,
            opt_pg: 1,
            opt_pgc: 0,
            opt_preindex: 0,
            opt_region: 0,
            opt_title: 0,
            opt_trim: 1,
            mpeg_ctx: None,
            mpeg_buf: Vec::new(),
            vmg_ifo: None,
            vts_ifo: None,
            first_pts: 0,
            nb_angles: 0,
            play_started: false,
            play_state: DvdVideoPlaybackState::default(),
            prev_pts: Vec::new(),
            pts_offset: 0,
            seek_warned: false,
            subdemux_reset: false,
            backend: B::default(),
        }
    }
}

impl<B: DvdVideoBackend> DvdVideoDemuxContext<B> {
    /// `av_mallocz(DVDVIDEO_BLOCK_SIZE)` + option defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// logging (the C passes s; the port has no AVFormatContext AVClass object)
// ---------------------------------------------------------------------------

/// `dvdvideo_libdvdread_log` level mapping (the message formatting is the
/// backend's job; the C `vsnprintf` + `av_log` is not reproducible here).
#[must_use]
pub fn libdvdread_log_level(level: i32) -> i32 {
    // DVD_LOGGER_LEVEL_ERROR = 1, DVD_LOGGER_LEVEL_WARN = 2
    if level == 1 {
        AV_LOG_ERROR
    } else if level == 2 {
        AV_LOG_WARNING
    } else {
        AV_LOG_DEBUG
    }
}

/// `dvdvideo_libdvdnav_log` level mapping.
#[must_use]
pub fn libdvdnav_log_level(level: i32, msg: &str) -> i32 {
    // DVDNAV_LOGGER_LEVEL_ERROR = 1, DVDNAV_LOGGER_LEVEL_WARN = 2
    if level == 1 {
        AV_LOG_ERROR
    } else if level == 2 && !msg.starts_with("Language") {
        AV_LOG_WARNING
    } else {
        AV_LOG_DEBUG
    }
}

// ---------------------------------------------------------------------------
// ifo open/close
// ---------------------------------------------------------------------------

/// `dvdvideo_ifo_close`.
pub fn dvdvideo_ifo_close<B: DvdVideoBackend>(c: &mut DvdVideoDemuxContext<B>) {
    c.vts_ifo = None;
    c.vmg_ifo = None;
    c.backend.close();
}

/// `dvdvideo_ifo_open`.
pub fn dvdvideo_ifo_open<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    if !c.backend.open2(&s.url) {
        av_log(None, AV_LOG_ERROR, "Unable to open the DVD-Video structure\n");
        return AVERROR_EXTERNAL;
    }

    let vmg_ifo = match c.backend.ifo_open(0) {
        Some(ifo) => ifo,
        None => {
            av_log(None, AV_LOG_ERROR, "Unable to open the VMG (VIDEO_TS.IFO)\n");
            return AVERROR_EXTERNAL;
        }
    };
    c.vmg_ifo = Some(vmg_ifo);

    if c.opt_menu != 0 {
        if c.opt_menu_vts > 0 {
            match c.backend.ifo_open(c.opt_menu_vts) {
                Some(ifo) => c.vts_ifo = Some(ifo),
                None => {
                    av_log(None, AV_LOG_ERROR,
                           &format!("Unable to open IFO structure for VTS {}\n", c.opt_menu_vts));
                    return AVERROR_EXTERNAL;
                }
            }
        }

        let too_many = if c.opt_menu_vts == 0 {
            c.vmg_ifo.as_ref().map_or(0, |i| {
                i.vmgi_mat.as_ref().map_or(0, |m| m.nr_of_vmgm_audio_streams)
            })
        } else {
            c.vts_ifo.as_ref().map_or(0, |i| {
                i.vtsi_mat.as_ref().map_or(0, |m| m.nr_of_vtsm_audio_streams)
            })
        };
        if too_many > 8 {
            av_log(None, AV_LOG_ERROR,
                   "Menu has invalid headers (too many audio streams)\n");
            return AVERROR_INVALIDDATA;
        }

        return 0;
    }

    let nr_srpts = c.vmg_ifo.as_ref().and_then(|i| i.tt_srpt.as_ref()).map_or(0, |t| t.nr_of_srpts);
    if c.opt_title > i32::from(nr_srpts) {
        av_log(None, AV_LOG_ERROR, &format!("Title {} not found\n", c.opt_title));
        return AVERROR_STREAM_NOT_FOUND;
    }

    let title_info = {
        let ifo = c.vmg_ifo.as_ref().expect("vmg_ifo");
        let tt = ifo.tt_srpt.as_ref().expect("tt_srpt");
        tt.title.get((c.opt_title - 1) as usize).copied().expect("title_info")
    };
    if c.opt_angle > i32::from(title_info.nr_of_angles) {
        av_log(None, AV_LOG_ERROR, &format!("Angle {} not found\n", c.opt_angle));
        return AVERROR_STREAM_NOT_FOUND;
    }

    if title_info.nr_of_ptts < 1 {
        av_log(None, AV_LOG_ERROR,
               &format!("Title {} has invalid headers (no PTTs found)\n", c.opt_title));
        return AVERROR_INVALIDDATA;
    }

    if c.opt_chapter_start > i32::from(title_info.nr_of_ptts)
        || (c.opt_chapter_end > 0 && c.opt_chapter_end > i32::from(title_info.nr_of_ptts))
    {
        av_log(None, AV_LOG_ERROR,
               &format!("Chapter (PTT) range [{}, {}] is invalid\n",
                        c.opt_chapter_start, c.opt_chapter_end));
        return AVERROR_INVALIDDATA;
    }

    match c.backend.ifo_open(i32::from(title_info.title_set_nr)) {
        Some(ifo) => c.vts_ifo = Some(ifo),
        None => {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to process IFO structure for VTS {}\n", title_info.title_set_nr));
            return AVERROR_EXTERNAL;
        }
    }

    let (vts_ttn_ok, nr_audio, nr_subp) = {
        let ifo = c.vts_ifo.as_ref().expect("vts_ifo");
        let vtt = ifo.vts_ptt_srpt.as_ref().map_or(0, |p| p.nr_of_srpts);
        let mat = ifo.vtsi_mat.as_ref().expect("vtsi_mat");
        (title_info.vts_ttn >= 1 && title_info.vts_ttn <= 99 && u16::from(title_info.vts_ttn) <= vtt,
         mat.nr_of_vts_audio_streams, mat.nr_of_vts_subp_streams)
    };
    if !vts_ttn_ok || nr_audio > 8 || nr_subp > 32 {
        av_log(None, AV_LOG_ERROR,
               &format!("Title {} has invalid headers in VTS\n", c.opt_title));
        return AVERROR_INVALIDDATA;
    }

    c.nb_angles = i32::from(title_info.nr_of_angles);

    0
}

// ---------------------------------------------------------------------------
// promising cells
// ---------------------------------------------------------------------------

/// `dvdvideo_is_cell_promising`.
#[must_use]
pub fn dvdvideo_is_cell_promising(pgc: &Pgc, celln: i32) -> i32 {
    let cell_duration = pgc.cell_playback[(celln - 1) as usize].playback_time;
    (cell_duration.second >= 1 || cell_duration.minute >= 1 || cell_duration.hour >= 1) as i32
}

/// `dvdvideo_is_pgc_promising`.
#[must_use]
pub fn dvdvideo_is_pgc_promising(pgc: &Pgc) -> i32 {
    for i in 1..=i32::from(pgc.nr_of_cells) {
        if dvdvideo_is_cell_promising(pgc, i) != 0 {
            return 1;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// menu playback
// ---------------------------------------------------------------------------

/// `dvdvideo_menu_close`.
pub fn dvdvideo_menu_close<B: DvdVideoBackend>(
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
) {
    if state.vob_file {
        state.vob_file = false;
        c.backend.file_close();
    }
}

/// `dvdvideo_menu_open`.
pub fn dvdvideo_menu_open<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
) -> i32 {
    let pgci_ut = if c.opt_menu_vts != 0 {
        c.vts_ifo.as_ref().and_then(|i| i.pgci_ut.clone())
    } else {
        c.vmg_ifo.as_ref().and_then(|i| i.pgci_ut.clone())
    };
    let pgci_ut = match pgci_ut {
        Some(u) => u,
        None => {
            av_log(None, AV_LOG_ERROR,
                   &format!("Invalid PGC table for menu [LU {}, PGC {}]\n", c.opt_menu_lu, c.opt_pgc));
            return AVERROR_INVALIDDATA;
        }
    };

    let lu_pgcit_nr = pgci_ut.lu.get((c.opt_menu_lu - 1) as usize)
        .and_then(|l| l.pgcit.as_ref()).map_or(0, |p| p.nr_of_pgci_srp);
    if c.opt_pgc < 1
        || c.opt_menu_lu < 1
        || c.opt_menu_lu > i32::from(pgci_ut.nr_of_lus)
        || c.opt_pgc > i32::from(lu_pgcit_nr)
    {
        av_log(None, AV_LOG_ERROR,
               &format!("Menu [LU {}, PGC {}] not found\n", c.opt_menu_lu, c.opt_pgc));
        return AVERROR_EINVAL;
    }

    /* make sure the PGC is valid */
    state.pgcn = c.opt_pgc;
    let pgc = pgci_ut.lu[(c.opt_menu_lu - 1) as usize]
        .pgcit.as_ref().expect("pgcit")
        .pgci_srp[(c.opt_pgc - 1) as usize]
        .pgc.clone();
    let pgc = match pgc {
        Some(p) => p,
        None => {
            av_log(None, AV_LOG_ERROR,
                   &format!("Invalid PGC structure for menu [LU {}, PGC {}]\n", c.opt_menu_lu, c.opt_pgc));
            return AVERROR_INVALIDDATA;
        }
    };
    if pgc.program_map.is_empty() || pgc.cell_playback.is_empty() {
        av_log(None, AV_LOG_ERROR,
               &format!("Invalid PGC structure for menu [LU {}, PGC {}]\n", c.opt_menu_lu, c.opt_pgc));
        return AVERROR_INVALIDDATA;
    }
    state.pgc = Some(pgc);

    /* make sure the PG is valid */
    state.entry_pgn = c.opt_pg;
    let pgc = state.pgc.as_ref().expect("pgc");
    if state.entry_pgn < 1 || state.entry_pgn > i32::from(pgc.nr_of_programs) {
        av_log(None, AV_LOG_ERROR,
               &format!("Entry PG {} not found\n", state.entry_pgn));
        return AVERROR_EINVAL;
    }

    /* make sure the program map isn't leading us to nowhere */
    state.celln_start = pgc.program_map[(state.entry_pgn - 1) as usize] as i32;
    state.celln_end = i32::from(pgc.nr_of_cells);
    state.celln = state.celln_start;
    if state.celln_start < 1 || state.celln_start > i32::from(pgc.nr_of_cells) {
        av_log(None, AV_LOG_ERROR,
               "Invalid PGC structure: program map points to unknown cell\n");
        return AVERROR_INVALIDDATA;
    }

    state.sector_end = pgc.cell_playback[(state.celln - 1) as usize].last_sector;
    state.vobu_next = pgc.cell_playback[(state.celln - 1) as usize].first_sector;
    state.sector_offset = state.vobu_next as i32;

    if c.opt_menu_vts > 0 {
        state.in_vts = 1;
    }

    if !c.backend.file_open(c.opt_menu_vts, DVD_READ_MENU_VOBS) {
        if c.opt_menu_vts == 0 {
            av_log(None, AV_LOG_ERROR, "Unable to open main menu VOB (VIDEO_TS.VOB)\n");
        } else {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to open menu VOBs for VTS {}\n", c.opt_menu_vts));
        }
        return AVERROR_EXTERNAL;
    }
    state.vob_file = true;

    let _ = s;
    0
}

/// `dvdvideo_menu_next_ps_block`.
pub fn dvdvideo_menu_next_ps_block<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
    buf: &mut [u8],
    buf_size: i32,
    p_is_nav_packet: &mut bool,
) -> i32 {
    let mut read_buf = [0u8; DVDVIDEO_BLOCK_SIZE as usize];
    let mut pci = Pci::default();
    let mut dsi = Dsi::default();

    *p_is_nav_packet = false;
    state.ptm_discont = 0;

    if buf_size != DVDVIDEO_BLOCK_SIZE {
        av_log(None, AV_LOG_ERROR,
               &format!("Invalid buffer size (expected={} actual={})\n", DVDVIDEO_BLOCK_SIZE, buf_size));
        return AVERROR_EINVAL;
    }

    /* we were at the end of a vobu, so now go to the next one or EOF */
    if state.vobu_remaining == 0 && state.in_pgc != 0 {
        if state.vobu_next == SRI_END_OF_CELL {
            let pgc = state.pgc.as_ref().expect("pgc");
            if state.celln >= i32::from(pgc.nr_of_cells) {
                return AVERROR_EOF;
            }

            state.celln += 1;
            state.sector_offset = pgc.cell_playback[(state.celln - 1) as usize].first_sector as i32;
            state.sector_end = pgc.cell_playback[(state.celln - 1) as usize].last_sector;
        } else {
            state.sector_offset = state.vobu_next as i32;
        }
    }

    /* continue reading the VOBU */
    av_log(None, AV_LOG_TRACE,
           &format!("reading block at offset {}\n", state.sector_offset));

    let blocks_read = c.backend.read_blocks(state.sector_offset, 1, &mut read_buf);
    if blocks_read != 1 {
        av_log(None, AV_LOG_ERROR,
               &format!("Unable to read VOB block: offset={} blocks_read={}\n",
                        state.sector_offset, blocks_read));
        return AVERROR_INVALIDDATA;
    }

    /* we are at the start of a VOBU, so we are expecting a NAV packet */
    if state.vobu_remaining == 0 {
        if read_buf[(PCI_START_BYTE - 4) as usize..PCI_START_BYTE as usize] == DVDVIDEO_NAV_HEADER
            || read_buf[(DSI_START_BYTE - 4) as usize..DSI_START_BYTE as usize] == DVDVIDEO_NAV_HEADER
            || read_buf[(PCI_START_BYTE - 1) as usize] != 0x00
            || read_buf[(DSI_START_BYTE - 1) as usize] != 0x01
        {
            av_log(None, AV_LOG_ERROR,
                   &format!("Invalid NAV packet at offset {}: PCI or DSI header mismatch\n",
                            state.sector_offset));
            return AVERROR_INVALIDDATA;
        }

        nav_read_pci(&mut pci, &read_buf[PCI_START_BYTE as usize..]);
        nav_read_dsi(&mut dsi, &read_buf[DSI_START_BYTE as usize..]);

        if pci.pci_gi.vobu_s_ptm == 0
            || pci.pci_gi.vobu_e_ptm == 0
            || pci.pci_gi.vobu_s_ptm > pci.pci_gi.vobu_e_ptm
        {
            av_log(None, AV_LOG_ERROR,
                   &format!("Invalid NAV packet at offset {}: PCI header is invalid\n",
                            state.sector_offset));
            return AVERROR_INVALIDDATA;
        }

        state.vobu_remaining = dsi.dsi_gi.vobu_ea;
        state.vobu_next = if dsi.vobu_sri.next_vobu == SRI_END_OF_CELL {
            SRI_END_OF_CELL
        } else {
            dsi.dsi_gi.nv_pck_lbn.wrapping_add(dsi.vobu_sri.next_vobu & 0x7fff_ffff)
        };
        state.sector_offset += 1;

        if state.in_pgc != 0 {
            if state.vobu_e_ptm != pci.pci_gi.vobu_s_ptm {
                state.ptm_discont = 1;
                state.ptm_offset += i64::from(state.vobu_e_ptm) - i64::from(pci.pci_gi.vobu_s_ptm);
            }
        } else {
            state.in_pgc = 1;
            state.in_ps = 1;
        }

        state.vobu_e_ptm = pci.pci_gi.vobu_e_ptm;
        state.vobu_duration = pci.pci_gi.vobu_e_ptm - pci.pci_gi.vobu_s_ptm;

        av_log(None, AV_LOG_DEBUG,
               &format!("NAV packet: sector={} vobu_s_ptm={} vobu_e_ptm={} ptm_offset={}\n",
                        dsi.dsi_gi.nv_pck_lbn, pci.pci_gi.vobu_s_ptm, pci.pci_gi.vobu_e_ptm,
                        state.ptm_offset));

        *p_is_nav_packet = true;

        return 0;
    }

    /* we are in the middle of a VOBU, so pass on the PS packet */
    buf.copy_from_slice(&read_buf);
    state.sector_offset += 1;
    state.vobu_remaining -= 1;

    let _ = s;
    DVDVIDEO_BLOCK_SIZE
}

// ---------------------------------------------------------------------------
// title playback
// ---------------------------------------------------------------------------

/// `dvdvideo_play_close`.
pub fn dvdvideo_play_close<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
) {
    if !state.dvdnav {
        return;
    }

    /* the C free()s the malloc'd array; the Rust Vec drops here */
    state.pgc_pg_times_est.clear();

    if c.backend.nav_close() != DVDNAV_STATUS_OK {
        av_log(None, AV_LOG_ERROR,
               &format!("Unable to close dvdnav successfully, dvdnav error: {}\n",
                        c.backend.nav_err_to_string()));
    }
    state.dvdnav = false;
    let _ = s;
}

/// `dvdvideo_play_open`'s `end_dvdnav_error` label.
pub fn dvdvideo_play_open_error<B: DvdVideoBackend>(
    c: &mut DvdVideoDemuxContext<B>,
    state: &DvdVideoPlaybackState,
) -> i32 {
    if state.dvdnav {
        av_log(None, AV_LOG_ERROR,
               &format!("dvdnav error: {}\n", c.backend.nav_err_to_string()));
    } else {
        av_log(None, AV_LOG_ERROR, "dvdnav could not be initialized\n");
    }
    AVERROR_EXTERNAL
}

/// `dvdvideo_play_open`.
pub fn dvdvideo_play_open<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
) -> i32 {
    let mut disc_region_mask = 0;
    if c.backend.nav_open2(&s.url) != DVDNAV_STATUS_OK
        || c.backend.nav_set_readahead_flag(0) != DVDNAV_STATUS_OK
        || c.backend.nav_set_pgc_positioning_flag(1) != DVDNAV_STATUS_OK
        || c.backend.nav_get_region_mask(&mut disc_region_mask) != DVDNAV_STATUS_OK
    {
        av_log(None, AV_LOG_ERROR, "Unable to open the DVD for playback\n");
        return dvdvideo_play_open_error(c, state);
    }
    state.dvdnav = true;

    let player_region_mask = if c.opt_region > 0 {
        1 << (c.opt_region - 1)
    } else {
        disc_region_mask
    };
    if c.backend.nav_set_region_mask(player_region_mask) != DVDNAV_STATUS_OK {
        av_log(None, AV_LOG_ERROR,
               &format!("Unable to set the playback region code {}\n", c.opt_region));
        return dvdvideo_play_open_error(c, state);
    }

    if c.opt_pgc > 0 {
        if c.backend.nav_program_play(c.opt_title, c.opt_pgc, c.opt_pg) != DVDNAV_STATUS_OK {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to start playback at title {}, PGC {}, PG {}\n",
                            c.opt_title, c.opt_pgc, c.opt_pg));
            return dvdvideo_play_open_error(c, state);
        }

        state.pgcn = c.opt_pgc;
        state.entry_pgn = c.opt_pg;
    } else {
        if c.backend.nav_part_play(c.opt_title, c.opt_chapter_start) != DVDNAV_STATUS_OK {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to start playback at title {}, chapter (PTT) {}\n",
                            c.opt_title, c.opt_chapter_start));
            return dvdvideo_play_open_error(c, state);
        }
        let mut cur_title = 0;
        let mut cur_pgcn = 0;
        let mut cur_pgn = 0;
        if c.backend.nav_current_title_program(&mut cur_title, &mut cur_pgcn, &mut cur_pgn)
            != DVDNAV_STATUS_OK
        {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to start playback at title {}, chapter (PTT) {}\n",
                            c.opt_title, c.opt_chapter_start));
            return dvdvideo_play_open_error(c, state);
        }

        state.pgcn = cur_pgcn;
        state.entry_pgn = cur_pgn;
    }

    let pgc = {
        let ifo = c.vts_ifo.as_ref().expect("vts_ifo");
        let pgcit = ifo.vts_pgcit.as_ref().expect("vts_pgcit");
        pgcit.pgci_srp[(state.pgcn - 1) as usize].pgc.clone().expect("pgc")
    };

    if pgc.pg_playback_mode != 0 {
        av_log(None, AV_LOG_ERROR,
               "Non-sequential PGCs, such as shuffles, are not supported\n");
        return AVERROR_PATCHWELCOME;
    }

    if c.opt_trim != 0 && dvdvideo_is_pgc_promising(&pgc) == 0 {
        av_log(None, AV_LOG_ERROR,
               &format!("Title {}, PGC {} looks empty (may consist of padding cells), if you want to try anyway, disable the -trim option\n",
                        c.opt_title, state.pgcn));
        return AVERROR_INVALIDDATA;
    }

    if c.backend.nav_angle_change(c.opt_angle) != DVDNAV_STATUS_OK {
        av_log(None, AV_LOG_ERROR,
               &format!("Unable to start playback at angle {}\n", c.opt_angle));
        return dvdvideo_play_open_error(c, state);
    }

    /* dvdnav_describe_title_chapters() performs several validations on the title structure */
    /* take advantage of this side effect to increase chances of a safe navigation path */
    let mut times = Vec::new();
    let mut duration = 0u64;
    state.pgc_nb_pg_est =
        c.backend.nav_describe_title_chapters(c.opt_title, &mut times, &mut duration) as i32;
    state.pgc_pg_times_est = times;
    state.pgc_duration_est = duration;

    /* dvdnav returning 0 PGs is documented as an error condition */
    if state.pgc_nb_pg_est == 0 {
        av_log(None, AV_LOG_ERROR,
               &format!("Unable to read chapter information for title {}\n", c.opt_title));
        return dvdvideo_play_open_error(c, state);
    }

    state.nav_pts = c.backend.nav_get_current_time();
    state.vtsn = c
        .vmg_ifo
        .as_ref()
        .and_then(|i| i.tt_srpt.as_ref())
        .and_then(|t| t.title.get((c.opt_title - 1) as usize))
        .map_or(0, |t| i32::from(t.title_set_nr));
    state.pgc = Some(pgc);

    0
}

/// `dvdvideo_play_next_ps_block`'s `end_dvdnav_error` label.
pub fn dvdvideo_play_next_error<B: DvdVideoBackend>(
    c: &mut DvdVideoDemuxContext<B>,
    state: &DvdVideoPlaybackState,
    cur_title: i32,
    cur_pgcn: i32,
    cur_pgn: i32,
) -> i32 {
    av_log(None, AV_LOG_ERROR,
           &format!("dvdnav error (title={} pgc={} pg={} cell={}): {}\n",
                    cur_title, cur_pgcn, cur_pgn, state.celln, c.backend.nav_err_to_string()));
    AVERROR_EXTERNAL
}

/// `ff_check_interrupt` (the local AVFormatContext has no interrupt_callback;
/// the C poll returns 0).
pub fn ff_check_interrupt(_s: &AVFormatContext) -> i32 {
    0
}

/// `dvdvideo_play_next_ps_block`.
#[allow(clippy::too_many_lines)]
pub fn dvdvideo_play_next_ps_block<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
    buf: &mut [u8],
    buf_size: i32,
    p_is_nav_packet: &mut bool,
) -> i32 {
    let mut nav_buf = [0u8; DVDVIDEO_BLOCK_SIZE as usize];
    let mut cur_title = 0;
    let mut cur_pgcn = 0;
    let mut cur_pgn = 0;
    let mut cur_angle = 0;
    let mut cur_title_unused = 0;
    let mut cur_ptt = 0;
    let mut cur_nb_angles = 0;

    *p_is_nav_packet = false;
    state.ptm_discont = 0;

    if buf_size != DVDVIDEO_BLOCK_SIZE {
        av_log(None, AV_LOG_ERROR,
               &format!("Invalid buffer size (expected={} actual={})\n", DVDVIDEO_BLOCK_SIZE, buf_size));
        return AVERROR_EINVAL;
    }

    for i in 0..DVDVIDEO_MAX_PS_SEARCH_BLOCKS {
        if ff_check_interrupt(s) != 0 {
            return AVERROR_EXIT;
        }

        let mut nav_event = 0;
        let mut nav_len = 0;
        if c.backend.nav_get_next_block(&mut nav_buf, &mut nav_event, &mut nav_len)
            != DVDNAV_STATUS_OK
        {
            av_log(None, AV_LOG_ERROR, "Unable to read next block of PGC\n");
            return dvdvideo_play_next_error(c, state, cur_title, cur_pgcn, cur_pgn);
        }

        /* STOP event can come at any time and should be honored */
        if nav_event == DVDNAV_STOP {
            return AVERROR_EOF;
        }

        if nav_len > DVDVIDEO_BLOCK_SIZE {
            av_log(None, AV_LOG_ERROR,
                   &format!("Invalid block size (expected<={} actual={})\n",
                            DVDVIDEO_BLOCK_SIZE, nav_len));
            return AVERROR_INVALIDDATA;
        }

        if c.backend.nav_current_title_info(&mut cur_title, &mut cur_ptt) != DVDNAV_STATUS_OK {
            av_log(None, AV_LOG_ERROR, "Unable to determine current title coordinates\n");
            return dvdvideo_play_next_error(c, state, cur_title, cur_pgcn, cur_pgn);
        }

        /* we somehow navigated to a menu */
        if cur_title == 0 || !c.backend.nav_is_domain_vts() {
            return AVERROR_EOF;
        }

        if c.backend.nav_current_title_program(&mut cur_title_unused, &mut cur_pgcn, &mut cur_pgn)
            != DVDNAV_STATUS_OK
        {
            av_log(None, AV_LOG_ERROR, "Unable to determine current PGC coordinates\n");
            return dvdvideo_play_next_error(c, state, cur_title, cur_pgcn, cur_pgn);
        }

        /* we somehow left the PGC */
        if state.in_pgc != 0 && cur_pgcn != state.pgcn {
            return AVERROR_EOF;
        }

        if c.backend.nav_get_angle_info(&mut cur_angle, &mut cur_nb_angles) != DVDNAV_STATUS_OK {
            av_log(None, AV_LOG_ERROR, "Unable to determine current video angle\n");
            return dvdvideo_play_next_error(c, state, cur_title, cur_pgcn, cur_pgn);
        }

        av_log(None, if nav_event == DVDNAV_BLOCK_OK { AV_LOG_TRACE } else { AV_LOG_DEBUG },
               &format!("new block: i={} nav_event={} nav_len={} cur_title={} cur_ptt={} cur_angle={} cur_celln={} cur_pgcn={} cur_pgn={} play_in_vts={} play_in_pgc={} play_in_ps={}\n",
                        i, nav_event, nav_len, cur_title, cur_ptt, cur_angle, state.celln,
                        cur_pgcn, cur_pgn, state.in_vts, state.in_pgc, state.in_ps));

        match nav_event {
            DVDNAV_VTS_CHANGE => {
                if state.in_vts != 0 {
                    return AVERROR_EOF;
                }

                let e_vts = DvdnavVtsChangeEvent {
                    old_vtsn: i32::from_ne_bytes(nav_buf[0..4].try_into().unwrap()),
                    old_domain: i32::from_ne_bytes(nav_buf[4..8].try_into().unwrap()),
                    new_vtsn: i32::from_ne_bytes(nav_buf[8..12].try_into().unwrap()),
                    new_domain: i32::from_ne_bytes(nav_buf[12..16].try_into().unwrap()),
                };

                if e_vts.new_vtsn == state.vtsn && e_vts.new_domain == DVD_DOMAIN_VTS_TITLE {
                    state.in_vts = 1;
                }

                continue;
            }
            DVDNAV_CELL_CHANGE => {
                if state.in_vts == 0 {
                    continue;
                }

                let e_cell = DvdnavCellChangeEvent {
                    celln: i32::from_ne_bytes(nav_buf[0..4].try_into().unwrap()),
                    pgn: i32::from_ne_bytes(nav_buf[4..8].try_into().unwrap()),
                    cell_length: i64::from_ne_bytes(nav_buf[8..16].try_into().unwrap()),
                    pg_length: i64::from_ne_bytes(nav_buf[16..24].try_into().unwrap()),
                    pgc_length: i64::from_ne_bytes(nav_buf[24..32].try_into().unwrap()),
                    cell_start: i64::from_ne_bytes(nav_buf[32..40].try_into().unwrap()),
                    pg_start: i64::from_ne_bytes(nav_buf[40..48].try_into().unwrap()),
                };

                av_log(None, AV_LOG_DEBUG,
                       &format!("new cell: prev={} new={}\n", state.celln, e_cell.celln));

                if state.in_ps == 0 && state.in_pgc == 0 {
                    if cur_title == c.opt_title
                        && (c.opt_pgc != 0 || cur_ptt == c.opt_chapter_start)
                        && cur_pgcn == state.pgcn
                        && cur_pgn == state.entry_pgn
                    {
                        state.in_pgc = 1;
                    }
                } else if state.is_seeking == 0
                    && (state.celln >= e_cell.celln || state.pgn > cur_pgn)
                {
                    return AVERROR_EOF;
                }

                state.celln = e_cell.celln;
                state.ptt = cur_ptt;
                state.pgn = cur_pgn;

                continue;
            }
            DVDNAV_NAV_PACKET => {
                if state.in_pgc == 0 {
                    continue;
                }

                if (state.is_seeking == 0 && state.ptt > 0 && state.ptt > cur_ptt)
                    || (c.opt_chapter_end > 0 && cur_ptt > c.opt_chapter_end)
                {
                    return AVERROR_EOF;
                }

                if nav_len != DVDVIDEO_BLOCK_SIZE {
                    av_log(None, AV_LOG_ERROR,
                           &format!("Invalid NAV packet size (expected={} actual={})\n",
                                    DVDVIDEO_BLOCK_SIZE, nav_len));
                    return AVERROR_INVALIDDATA;
                }

                let e_pci = c.backend.nav_get_current_nav_pci();
                let e_dsi = c.backend.nav_get_current_nav_dsi();
                let (e_pci, e_dsi) = match (e_pci, e_dsi) {
                    (Some(p), Some(d)) => (p, d),
                    _ => {
                        av_log(None, AV_LOG_ERROR, "Invalid NAV packet\n");
                        return AVERROR_INVALIDDATA;
                    }
                };

                if e_pci.pci_gi.vobu_s_ptm > e_pci.pci_gi.vobu_e_ptm {
                    av_log(None, AV_LOG_ERROR, "Invalid NAV packet\n");
                    return AVERROR_INVALIDDATA;
                }

                if state.nb_vobu_skip > 0 {
                    av_log(None, AV_LOG_VERBOSE,
                           &format!("Skipping VOBU at SCR {}\n", e_dsi.dsi_gi.nv_pck_scr));
                    state.nb_vobu_skip -= 1;
                    continue;
                }

                state.vobu_duration = e_pci.pci_gi.vobu_e_ptm - e_pci.pci_gi.vobu_s_ptm;
                state.pgc_elapsed += u64::from(state.vobu_duration);
                state.nav_pts = c.backend.nav_get_current_time();
                state.ptt = cur_ptt;
                state.pgn = cur_pgn;

                av_log(None, AV_LOG_DEBUG,
                       &format!("NAV packet: s_ptm={} e_ptm={} scr={} lbn={} vobu_duration={} nav_pts={}\n",
                                e_pci.pci_gi.vobu_s_ptm, e_pci.pci_gi.vobu_e_ptm,
                                e_dsi.dsi_gi.nv_pck_scr, e_pci.pci_gi.nv_pck_lbn,
                                state.vobu_duration, state.nav_pts));

                if state.in_ps == 0 {
                    let pgc = state.pgc.as_ref().expect("pgc");
                    if c.opt_trim != 0 && dvdvideo_is_cell_promising(pgc, state.celln) == 0 {
                        av_log(None, AV_LOG_INFO,
                               &format!("Skipping padding cell #{}\n", state.celln));

                        continue;
                    }

                    av_log(None, AV_LOG_DEBUG, "navigation: locked to program stream\n");

                    state.in_ps = 1;
                } else {
                    if state.vobu_e_ptm != e_pci.pci_gi.vobu_s_ptm {
                        state.ptm_discont = 1;
                        state.ptm_offset +=
                            i64::from(state.vobu_e_ptm) - i64::from(e_pci.pci_gi.vobu_s_ptm);
                    }
                }

                state.vobu_e_ptm = e_pci.pci_gi.vobu_e_ptm;

                *p_is_nav_packet = true;

                return 0;
            }
            DVDNAV_BLOCK_OK => {
                if state.in_ps == 0 {
                    if state.in_pgc != 0 {
                        /* necessary in case we are skipping junk cells at the beginning */
                        continue;
                    }
                    continue;
                }

                if nav_len != DVDVIDEO_BLOCK_SIZE {
                    av_log(None, AV_LOG_ERROR,
                           &format!("Invalid MPEG block size (expected={} actual={})\n",
                                    DVDVIDEO_BLOCK_SIZE, nav_len));
                    return AVERROR_INVALIDDATA;
                }

                if cur_angle != c.opt_angle {
                    av_log(None, AV_LOG_ERROR,
                           &format!("Unexpected angle change (expected={} new={})\n",
                                    c.opt_angle, cur_angle));
                    return AVERROR_INPUT_CHANGED;
                }

                if state.pgn != cur_pgn {
                    av_log(None, AV_LOG_WARNING,
                           &format!("Unexpected PG change (expected={} actual={}); this could be due to a missed NAV packet\n",
                                    state.pgn, cur_pgn));
                }

                buf[..nav_len as usize].copy_from_slice(&nav_buf[..nav_len as usize]);

                state.is_seeking = 0;

                return nav_len;
            }
            DVDNAV_WAIT => {
                if c.backend.nav_wait_skip() != DVDNAV_STATUS_OK {
                    av_log(None, AV_LOG_ERROR, "Unable to skip WAIT event\n");
                    return dvdvideo_play_next_error(c, state, cur_title, cur_pgcn, cur_pgn);
                }

                continue;
            }
            DVDNAV_STILL_FRAME | DVDNAV_HOP_CHANNEL | DVDNAV_HIGHLIGHT => {
                if state.in_ps != 0 {
                    return AVERROR_EOF;
                }

                if nav_event == DVDNAV_STILL_FRAME {
                    if c.backend.nav_still_skip() != DVDNAV_STATUS_OK {
                        av_log(None, AV_LOG_ERROR, "Unable to skip still image\n");
                        return dvdvideo_play_next_error(c, state, cur_title, cur_pgcn, cur_pgn);
                    }
                }

                continue;
            }
            _ => continue,
        }
    }

    av_log(None, AV_LOG_ERROR, "Unable to find next program stream block\n");

    AVERROR_INVALIDDATA
}

// ---------------------------------------------------------------------------
// chapters
// ---------------------------------------------------------------------------

/// `avpriv_new_chapter` (the local port appends directly; the C helper
/// only allocates and appends for the non-NOPTS end used here).
pub fn avpriv_new_chapter(
    s: &mut AVFormatContext,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
) -> bool {
    s.chapters.push(AVChapter {
        id,
        time_base,
        start,
        end,
        metadata: Vec::new(),
    });
    true
}

/// `dvdvideo_chapters_setup_simple`.
pub fn dvdvideo_chapters_setup_simple<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    let mut time_prev: u64 = 0;
    let mut total_duration: i64 = 0;

    let chapter_start = c.opt_chapter_start;
    let chapter_end = if c.opt_chapter_end > 0 {
        c.opt_chapter_end
    } else {
        c.play_state.pgc_nb_pg_est
    };

    /* dvdnav_describe_title_chapters() describes PGs rather than PTTs, so validate our range */
    if c.play_state.pgc_nb_pg_est == 1
        || chapter_start > c.play_state.pgc_nb_pg_est
        || chapter_end > c.play_state.pgc_nb_pg_est
    {
        s.duration = av_rescale_q(
            c.play_state.pgc_duration_est as i64,
            DVDVIDEO_TIME_BASE_Q,
            AV_TIME_BASE_Q,
        );
        return 0;
    }

    for i in (chapter_start - 1)..chapter_end {
        let time_effective = c.play_state.pgc_pg_times_est[i as usize]
            .wrapping_sub(c.play_state.nav_pts as u64);

        if time_effective.wrapping_sub(time_prev) == 0 {
            continue;
        }

        if chapter_start != chapter_end
            && !avpriv_new_chapter(
                s,
                i as i64,
                DVDVIDEO_TIME_BASE_Q,
                time_prev as i64,
                time_effective as i64,
            )
        {
            return AVERROR_ENOMEM;
        }

        time_prev = time_effective;
        total_duration = time_effective as i64;
    }

    if c.opt_chapter_start == 1 && c.opt_chapter_end == 0 {
        s.duration = av_rescale_q(
            c.play_state.pgc_duration_est as i64,
            DVDVIDEO_TIME_BASE_Q,
            AV_TIME_BASE_Q,
        );
    } else {
        s.duration = av_rescale_q(total_duration, DVDVIDEO_TIME_BASE_Q, AV_TIME_BASE_Q);
    }

    0
}

/// `dvdvideo_chapters_setup_preindex`'s `end_close` label.
pub fn dvdvideo_chapters_preindex_close<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    state: &mut DvdVideoPlaybackState,
    ret: i32,
) -> i32 {
    if c.opt_menu != 0 {
        dvdvideo_menu_close(c, state);
    } else {
        dvdvideo_play_close(s, c, state);
    }
    ret
}

/// `dvdvideo_chapters_setup_preindex`.
pub fn dvdvideo_chapters_setup_preindex<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    let mut ret;
    let mut last_partn;
    let mut interrupt;
    let mut nb_chapters = 0;
    let mut cur_chapter_offset: u64 = 0;
    let mut cur_chapter_duration: u64 = 0;
    let mut state = DvdVideoPlaybackState::default();

    let mut nav_buf = [0u8; DVDVIDEO_BLOCK_SIZE as usize];
    let mut is_nav_packet = false;

    if c.opt_chapter_start == c.opt_chapter_end {
        return 0;
    }

    if c.opt_menu != 0 {
        ret = dvdvideo_menu_open(s, c, &mut state);
        if ret < 0 {
            return ret;
        }
        last_partn = state.celln;
    } else {
        ret = dvdvideo_play_open(s, c, &mut state);
        if ret < 0 {
            return ret;
        }
        last_partn = c.opt_chapter_start;
    }

    let pgc_nr_programs = state.pgc.as_ref().expect("pgc").nr_of_programs;
    if pgc_nr_programs == 1 {
        return dvdvideo_chapters_preindex_close(s, c, &mut state, 0);
    }

    av_log(None, AV_LOG_INFO,
           "Indexing chapter markers, this will take a long time. Please wait...\n");

    loop {
        interrupt = ff_check_interrupt(s);
        if interrupt != 0 {
            break;
        }

        if c.opt_menu != 0 {
            ret = dvdvideo_menu_next_ps_block(s, c, &mut state, &mut nav_buf,
                                              DVDVIDEO_BLOCK_SIZE, &mut is_nav_packet);
        } else {
            ret = dvdvideo_play_next_ps_block(s, c, &mut state, &mut nav_buf,
                                              DVDVIDEO_BLOCK_SIZE, &mut is_nav_packet);
        }

        if ret < 0 && ret != AVERROR_EOF {
            return dvdvideo_chapters_preindex_close(s, c, &mut state, ret);
        }

        if !is_nav_packet && ret != AVERROR_EOF {
            continue;
        }

        let partn = if c.opt_menu != 0 { state.celln } else { state.ptt };

        if partn == last_partn {
            cur_chapter_duration += u64::from(state.vobu_duration);
            /* ensure we add the last chapter */
            if ret != AVERROR_EOF {
                continue;
            }
        }

        if cur_chapter_duration > 0 {
            if !avpriv_new_chapter(
                s,
                nb_chapters as i64,
                DVDVIDEO_TIME_BASE_Q,
                cur_chapter_offset as i64,
                (cur_chapter_offset + cur_chapter_duration) as i64,
            ) {
                ret = AVERROR_ENOMEM;
                return dvdvideo_chapters_preindex_close(s, c, &mut state, ret);
            }

            nb_chapters += 1;
        }

        cur_chapter_offset += cur_chapter_duration;
        cur_chapter_duration = u64::from(state.vobu_duration);
        last_partn = partn;

        if ret == AVERROR_EOF {
            break;
        }
    }

    if interrupt != 0 {
        ret = AVERROR_EXIT;
        return dvdvideo_chapters_preindex_close(s, c, &mut state, ret);
    }

    if ret < 0 && ret != AVERROR_EOF {
        return dvdvideo_chapters_preindex_close(s, c, &mut state, ret);
    }

    s.duration = av_rescale_q(state.pgc_elapsed as i64, DVDVIDEO_TIME_BASE_Q, AV_TIME_BASE_Q);

    av_log(None, AV_LOG_INFO, "Chapter marker indexing complete\n");
    ret = 0;

    dvdvideo_chapters_preindex_close(s, c, &mut state, ret)
}

// ---------------------------------------------------------------------------
// stream analysis / setup
// ---------------------------------------------------------------------------

/// `dvdvideo_video_stream_analyze`.
pub fn dvdvideo_video_stream_analyze(
    s: &mut AVFormatContext,
    video_attr: VideoAttr,
    entry: &mut DvdVideoVtsVideoStreamEntry,
) -> i32 {
    let is_pal = video_attr.video_format == 1;

    let framerate = if is_pal {
        AVRational { num: 25, den: 1 }
    } else {
        AVRational { num: 30000, den: 1001 }
    };
    let mut height: i32 = if is_pal { 576 } else { 480 };
    let mut width: i32 = 0;

    if height > 0 {
        match video_attr.picture_size {
            0 => { /* D1 */
                width = 720;
            }
            1 => { /* 4CIF */
                width = 704;
            }
            2 => { /* Half D1 */
                width = 352;
            }
            3 => { /* CIF */
                width = 352;
                height /= 2;
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 {
        av_log(None, AV_LOG_ERROR,
               &format!("Invalid video stream parameters in the IFO headers, this could be an authoring error or empty title (video_format={} picture_size={})\n",
                        video_attr.video_format, video_attr.picture_size));
        return AVERROR_INVALIDDATA;
    }

    entry.startcode = 0x1E0;
    entry.codec_id = if video_attr.mpeg_version == 0 {
        AV_CODEC_ID_MPEG1VIDEO
    } else {
        AV_CODEC_ID_MPEG2VIDEO
    };
    entry.width = width;
    entry.height = height;
    entry.dar = if video_attr.display_aspect_ratio != 0 {
        AVRational { num: 16, den: 9 }
    } else {
        AVRational { num: 4, den: 3 }
    };
    entry.framerate = framerate;

    let _ = s;
    0
}

/// `dvdvideo_video_stream_add`.
pub fn dvdvideo_video_stream_add(
    s: &mut AVFormatContext,
    entry: &DvdVideoVtsVideoStreamEntry,
) -> i32 {
    let st = s.new_stream();
    st.id = entry.startcode;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = entry.codec_id;
    st.codecpar.width = entry.width;
    st.codecpar.height = entry.height;
    st.codecpar.format = AV_PIX_FMT_YUV420P;
    st.codecpar.color_range = AVCOL_RANGE_MPEG;

    st.r_frame_rate = entry.framerate;
    st.avg_frame_rate = entry.framerate;

    // ffstream(st)->request_probe = 0;  // not modelled (see module docs)
    // ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS;  // not modelled
    // ffstream(st)->display_aspect_ratio = entry.dar;  // not modelled

    avpriv_set_pts_info(st, DVDVIDEO_PTS_WRAP_BITS,
                        DVDVIDEO_TIME_BASE_Q.num as u32, DVDVIDEO_TIME_BASE_Q.den as u32);

    0
}

/// `dvdvideo_video_stream_setup`.
pub fn dvdvideo_video_stream_setup<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    let mut entry = DvdVideoVtsVideoStreamEntry::default();
    let video_attr = if c.opt_menu != 0 {
        if c.opt_menu_vts == 0 {
            c.vmg_ifo.as_ref().and_then(|i| i.vmgi_mat.as_ref())
                .map_or(VideoAttr::default(), |m| m.vmgm_video_attr)
        } else {
            c.vts_ifo.as_ref().and_then(|i| i.vtsi_mat.as_ref())
                .map_or(VideoAttr::default(), |m| m.vtsm_video_attr)
        }
    } else {
        c.vts_ifo.as_ref().and_then(|i| i.vtsi_mat.as_ref())
            .map_or(VideoAttr::default(), |m| m.vts_video_attr)
    };

    let ret = dvdvideo_video_stream_analyze(s, video_attr, &mut entry);
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Unable to add video stream\n");
        return ret;
    }
    let ret = dvdvideo_video_stream_add(s, &entry);
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Unable to add video stream\n");
        return ret;
    }

    0
}

/// `dvdvideo_audio_stream_analyze`.
#[allow(clippy::too_many_lines)]
pub fn dvdvideo_audio_stream_analyze(
    s: &mut AVFormatContext,
    audio_attr: AudioAttr,
    audio_control: u16,
    entry: &mut DvdVideoPgcAudioStreamEntry,
) -> i32 {
    let mut startcode: i32 = 0;
    let mut codec_id: i32 = AV_CODEC_ID_NONE;
    let mut sample_fmt: i32 = AV_SAMPLE_FMT_NONE;
    let mut sample_rate: i32 = 0;
    let mut bit_depth: i32 = 0;

    let position = ((audio_control & 0x7F00) >> 8) as i32;

    /* XXX(PATCHWELCOME): SDDS is not supported due to lack of sample material */
    match audio_attr.audio_format {
        0 => { /* AC3 */
            codec_id = AV_CODEC_ID_AC3;
            sample_fmt = AV_SAMPLE_FMT_FLTP;
            sample_rate = 48000;
            startcode = 0x80 + position;
        }
        2 => { /* MP1 */
            codec_id = AV_CODEC_ID_MP1;
            sample_fmt = if audio_attr.quantization != 0 { AV_SAMPLE_FMT_S32 } else { AV_SAMPLE_FMT_S16 };
            sample_rate = 48000;
            bit_depth = if audio_attr.quantization != 0 { 20 } else { 16 };
            startcode = 0x1C0 + position;
        }
        3 => { /* MP2 */
            codec_id = AV_CODEC_ID_MP2;
            sample_fmt = if audio_attr.quantization != 0 { AV_SAMPLE_FMT_S32 } else { AV_SAMPLE_FMT_S16 };
            sample_rate = 48000;
            bit_depth = if audio_attr.quantization != 0 { 20 } else { 16 };
            startcode = 0x1C0 + position;
        }
        4 => { /* DVD PCM */
            codec_id = AV_CODEC_ID_PCM_DVD;
            sample_fmt = if audio_attr.quantization != 0 { AV_SAMPLE_FMT_S32 } else { AV_SAMPLE_FMT_S16 };
            sample_rate = if audio_attr.sample_frequency != 0 { 96000 } else { 48000 };
            bit_depth = if audio_attr.quantization == 2 {
                24
            } else if audio_attr.quantization != 0 {
                20
            } else {
                16
            };
            startcode = 0xA0 + position;
        }
        6 => { /* DCA */
            codec_id = AV_CODEC_ID_DTS;
            sample_fmt = AV_SAMPLE_FMT_FLTP;
            sample_rate = 48000;
            bit_depth = if audio_attr.quantization == 2 {
                24
            } else if audio_attr.quantization != 0 {
                20
            } else {
                16
            };
            startcode = 0x88 + position;
        }
        _ => {}
    }

    let nb_channels = audio_attr.channels as i32 + 1;

    if codec_id == AV_CODEC_ID_NONE
        || startcode == 0
        || sample_fmt == AV_SAMPLE_FMT_NONE
        || sample_rate == 0
        || nb_channels == 0
    {
        av_log(None, AV_LOG_ERROR,
               &format!("Invalid audio stream parameters in the IFO headers, this could be an authoring error or dummy title (stream position {} in IFO)\n", position));
        return AVERROR_INVALIDDATA;
    }

    let ch_layout = if nb_channels == 1 {
        AV_CHANNEL_LAYOUT_MONO
    } else if nb_channels == 2 {
        AV_CHANNEL_LAYOUT_STEREO
    } else if nb_channels == 6 {
        AV_CHANNEL_LAYOUT_5POINT1
    } else if nb_channels == 7 {
        AV_CHANNEL_LAYOUT_6POINT1
    } else if nb_channels == 8 {
        AV_CHANNEL_LAYOUT_7POINT1
    } else {
        ChannelLayout::default()
    };

    /* XXX(PATCHWELCOME): IFO structures have metadata on karaoke tracks for additional features */
    if audio_attr.application_mode == 1 {
        entry.disposition |= AV_DISPOSITION_KARAOKE;

        av_log(None, AV_LOG_WARNING,
               &format!("Extended karaoke metadata is not supported at this time (stream id={})\n", startcode));
    }

    if audio_attr.code_extension == 2 {
        entry.disposition |= AV_DISPOSITION_VISUAL_IMPAIRED;
    }
    if audio_attr.code_extension == 3 || audio_attr.code_extension == 4 {
        entry.disposition |= AV_DISPOSITION_COMMENT;
    }

    let lang_iso = dvd_lang_iso(audio_attr.lang_code);

    entry.startcode = startcode;
    entry.codec_id = codec_id;
    entry.sample_rate = sample_rate;
    entry.bit_depth = bit_depth;
    entry.nb_channels = nb_channels;
    entry.ch_layout = ch_layout;
    entry.lang_iso = lang_iso;

    let _ = s;
    0
}

/// `AV_WB16(lang_dvd, lang_code)` + `ff_convert_lang_to(lang_dvd, AV_LANG_ISO639_2_BIBL)`.
pub fn dvd_lang_iso(lang_code: u16) -> Option<&'static str> {
    let lang_dvd = [(lang_code >> 8) as u8, lang_code as u8, 0u8];
    let s = std::str::from_utf8(&lang_dvd).unwrap_or("");
    ff_convert_lang_to(s, AV_LANG_ISO639_2_BIBL)
}

/// `dvdvideo_audio_stream_add`.
pub fn dvdvideo_audio_stream_add(
    s: &mut AVFormatContext,
    entry: &DvdVideoPgcAudioStreamEntry,
) -> i32 {
    let st = s.new_stream();
    st.id = entry.startcode;
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = entry.codec_id;
    st.codecpar.format = entry.sample_fmt;
    st.codecpar.sample_rate = entry.sample_rate;
    st.codecpar.bits_per_coded_sample = entry.bit_depth;
    st.codecpar.bits_per_raw_sample = entry.bit_depth;
    st.codecpar.ch_layout = entry.ch_layout;
    st.codecpar.ch_layout.nb_channels = entry.nb_channels;
    st.disposition = entry.disposition;

    if let Some(lang) = entry.lang_iso {
        st.metadata.push(("language".to_string(), lang.to_string()));
    }

    // ffstream(st)->request_probe = 0;  // not modelled
    // ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS;  // not modelled

    avpriv_set_pts_info(st, DVDVIDEO_PTS_WRAP_BITS,
                        DVDVIDEO_TIME_BASE_Q.num as u32, DVDVIDEO_TIME_BASE_Q.den as u32);

    0
}

/// `dvdvideo_audio_stream_add_all`.
pub fn dvdvideo_audio_stream_add_all<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    let nb_streams = if c.opt_menu != 0 {
        if c.opt_menu_vts == 0 {
            c.vmg_ifo.as_ref().and_then(|i| i.vmgi_mat.as_ref())
                .map_or(0, |m| m.nr_of_vmgm_audio_streams)
        } else {
            c.vts_ifo.as_ref().and_then(|i| i.vtsi_mat.as_ref())
                .map_or(0, |m| m.nr_of_vtsm_audio_streams)
        }
    } else {
        c.vts_ifo.as_ref().and_then(|i| i.vtsi_mat.as_ref())
            .map_or(0, |m| m.nr_of_vts_audio_streams)
    };

    for i in 0..nb_streams {
        let mut entry = DvdVideoPgcAudioStreamEntry::default();
        let audio_attr = if c.opt_menu != 0 {
            if c.opt_menu_vts == 0 {
                c.vmg_ifo.as_ref().and_then(|x| x.vmgi_mat.as_ref())
                    .map_or(AudioAttr::default(), |m| m.vmgm_audio_attr)
            } else {
                c.vts_ifo.as_ref().and_then(|x| x.vtsi_mat.as_ref())
                    .map_or(AudioAttr::default(), |m| m.vtsm_audio_attr)
            }
        } else {
            let mat = c.vts_ifo.as_ref().and_then(|x| x.vtsi_mat.as_ref());
            mat.map_or(AudioAttr::default(), |m| m.vts_audio_attr[i as usize])
        };

        let audio_control = {
            let pgc = c.play_state.pgc.as_ref().expect("pgc");
            pgc.audio_control[i as usize]
        };
        if audio_control & 0x8000 == 0 {
            continue;
        }

        let ret = dvdvideo_audio_stream_analyze(s, audio_attr, audio_control, &mut entry);
        if ret < 0 {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to add audio stream at position {}\n", i));
            return ret;
        }

        /* IFO structures can declare duplicate entries for the same startcode */
        let mut dup = false;
        for j in 0..s.streams.len() {
            if s.streams[j].id == entry.startcode {
                dup = true;
                break;
            }
        }
        if dup {
            continue;
        }

        let ret = dvdvideo_audio_stream_add(s, &entry);
        if ret < 0 {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to add audio stream at position {}\n", i));
            return ret;
        }
    }

    0
}

/// `dvdvideo_subp_stream_analyze`.
pub fn dvdvideo_subp_stream_analyze<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    offset: u32,
    subp_attr: SubpAttr,
    entry: &mut DvdVideoPgcSubtitleStreamEntry,
    c: &DvdVideoDemuxContext<B>,
) -> i32 {
    entry.startcode = 0x20 + (offset & 0x1F) as i32;

    if subp_attr.lang_extension == 9 {
        entry.disposition |= AV_DISPOSITION_FORCED;
    }

    let pgc = c.play_state.pgc.as_ref().expect("pgc");
    entry.clut = pgc.palette;

    /* dvdsub palettes currently have no colorspace tagging and all muxers only support RGB */
    /* this is not a lossless conversion, but no use cases are supported for the original YUV */
    let ret = ff_dvdclut_yuv_to_rgb(&mut entry.clut);
    if ret < 0 {
        return ret;
    }

    entry.lang_iso = dvd_lang_iso(subp_attr.lang_code);

    let _ = s;
    0
}

/// `dvdvideo_subp_stream_add`.
pub fn dvdvideo_subp_stream_add(
    s: &mut AVFormatContext,
    entry: &DvdVideoPgcSubtitleStreamEntry,
) -> i32 {
    let st = s.new_stream();
    st.id = entry.startcode;
    st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
    st.codecpar.codec_id = AV_CODEC_ID_DVD_SUBTITLE;

    let ret = ff_dvdclut_palette_extradata_cat(&entry.clut, &mut st.codecpar);
    if ret < 0 {
        return ret;
    }

    if let Some(lang) = entry.lang_iso {
        st.metadata.push(("language".to_string(), lang.to_string()));
    }

    st.metadata.push((
        "VIEWPORT".to_string(),
        DVDVIDEO_SUBP_VIEWPORT_LABELS[entry.viewport as usize].to_string(),
    ));

    st.disposition = entry.disposition;

    // ffstream(st)->request_probe = 0;  // not modelled
    // ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS;  // not modelled

    avpriv_set_pts_info(st, DVDVIDEO_PTS_WRAP_BITS,
                        DVDVIDEO_TIME_BASE_Q.num as u32, DVDVIDEO_TIME_BASE_Q.den as u32);

    0
}

/// `dvdvideo_subp_stream_add_internal`.
pub fn dvdvideo_subp_stream_add_internal<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    offset: u32,
    subp_attr: SubpAttr,
    viewport: i32,
) -> i32 {
    let mut entry = DvdVideoPgcSubtitleStreamEntry::default();
    entry.viewport = viewport;

    let ret = dvdvideo_subp_stream_analyze(s, offset, subp_attr, &mut entry, c);
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Unable to add subtitle stream\n");
        return ret;
    }

    /* IFO structures can declare duplicate entries for the same startcode */
    for i in 0..s.streams.len() {
        if s.streams[i].id == entry.startcode {
            return 0;
        }
    }

    let ret = dvdvideo_subp_stream_add(s, &entry);
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Unable to add subtitle stream\n");
        return ret;
    }

    0
}

/// `dvdvideo_subp_stream_add_all`.
pub fn dvdvideo_subp_stream_add_all<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    let nb_streams = if c.opt_menu != 0 {
        if c.opt_menu_vts == 0 {
            c.vmg_ifo.as_ref().and_then(|i| i.vmgi_mat.as_ref())
                .map_or(0, |m| m.nr_of_vmgm_subp_streams)
        } else {
            c.vts_ifo.as_ref().and_then(|i| i.vtsi_mat.as_ref())
                .map_or(0, |m| m.nr_of_vtsm_subp_streams)
        }
    } else {
        c.vts_ifo.as_ref().and_then(|i| i.vtsi_mat.as_ref())
            .map_or(0, |m| m.nr_of_vts_subp_streams)
    };

    for i in 0..nb_streams {
        let subp_control = {
            let pgc = c.play_state.pgc.as_ref().expect("pgc");
            pgc.subp_control[i as usize]
        };
        if subp_control & 0x8000_0000 == 0 {
            continue;
        }

        /* there can be several presentations for one SPU */
        /* the DAR check is flexible in order to support weird authoring */
        let (video_attr, subp_attr) = if c.opt_menu != 0 {
            let va = if c.opt_menu_vts == 0 {
                c.vmg_ifo.as_ref().and_then(|x| x.vmgi_mat.as_ref())
                    .map_or(VideoAttr::default(), |m| m.vmgm_video_attr)
            } else {
                c.vts_ifo.as_ref().and_then(|x| x.vtsi_mat.as_ref())
                    .map_or(VideoAttr::default(), |m| m.vtsm_video_attr)
            };
            let sa = if c.opt_menu_vts == 0 {
                c.vmg_ifo.as_ref().and_then(|x| x.vmgi_mat.as_ref())
                    .map_or(SubpAttr::default(), |m| m.vmgm_subp_attr)
            } else {
                c.vts_ifo.as_ref().and_then(|x| x.vtsi_mat.as_ref())
                    .map_or(SubpAttr::default(), |m| m.vtsm_subp_attr)
            };
            (va, sa)
        } else {
            let mat = c.vts_ifo.as_ref().and_then(|x| x.vtsi_mat.as_ref());
            let va = mat.map_or(VideoAttr::default(), |m| m.vts_video_attr);
            let sa = mat.map_or(SubpAttr::default(), |m| m.vts_subp_attr[i as usize]);
            (va, sa)
        };

        /* 4:3 */
        if video_attr.display_aspect_ratio == 0 {
            let ret = dvdvideo_subp_stream_add_internal(
                s, c, subp_control >> 24, subp_attr, subp_viewport::FULLSCREEN);
            if ret < 0 {
                return ret;
            }

            continue;
        }

        /* 16:9 */
        let ret = dvdvideo_subp_stream_add_internal(
            s, c, subp_control >> 16, subp_attr, subp_viewport::WIDESCREEN);
        if ret < 0 {
            return ret;
        }

        /* 16:9 letterbox */
        if video_attr.permitted_df == 2 || video_attr.permitted_df == 0 {
            let ret = dvdvideo_subp_stream_add_internal(
                s, c, subp_control >> 8, subp_attr, subp_viewport::LETTERBOX);
            if ret < 0 {
                return ret;
            }
        }

        /* 16:9 pan-and-scan */
        if video_attr.permitted_df == 1 || video_attr.permitted_df == 0 {
            let ret = dvdvideo_subp_stream_add_internal(
                s, c, subp_control, subp_attr, subp_viewport::PANSCAN);
            if ret < 0 {
                return ret;
            }
        }
    }

    0
}

// ---------------------------------------------------------------------------
// sub-demuxer
// ---------------------------------------------------------------------------

/// `dvdvideo_subdemux_read_data` (the C `AVIOContext.read_packet`
/// callback; ported standalone — a real `SubDemuxer` wires it in).
pub fn dvdvideo_subdemux_read_data<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    buf: &mut [u8],
    buf_size: i32,
) -> i32 {
    let mut is_nav_packet = false;
    let ret = if c.opt_menu != 0 {
        let mut state = core::mem::take(&mut c.play_state);
        let r = dvdvideo_menu_next_ps_block(s, c, &mut state, buf, buf_size, &mut is_nav_packet);
        c.play_state = state;
        r
    } else {
        let mut state = core::mem::take(&mut c.play_state);
        let r = dvdvideo_play_next_ps_block(s, c, &mut state, buf, buf_size, &mut is_nav_packet);
        c.play_state = state;
        r
    };

    if ret < 0 {
        return subdemux_eof(c, ret);
    }

    if is_nav_packet {
        if c.play_state.ptm_discont != 0 {
            c.subdemux_reset = true;
            return subdemux_eof(c, AVERROR_EOF);
        }

        return FFERROR_REDO;
    }

    ret
}

/// `dvdvideo_subdemux_read_data`'s `subdemux_eof` label. The C sets
/// `mpeg_pb.pub.{eof_reached,error,read_packet,buf_end,buf_ptr}`; the
/// `AVIOContext` is owned by the `SubDemuxer` in the Rust model.
pub fn subdemux_eof<B: DvdVideoBackend>(_c: &mut DvdVideoDemuxContext<B>, ret: i32) -> i32 {
    ret
}

/// `dvdvideo_subdemux_close`.
pub fn dvdvideo_subdemux_close<B: DvdVideoBackend>(c: &mut DvdVideoDemuxContext<B>) {
    c.mpeg_buf.clear();
    if let Some(mut sub) = c.mpeg_ctx.take() {
        sub.close();
    }
}

/// `dvdvideo_subdemux_open`.
pub fn dvdvideo_subdemux_open<B: DvdVideoBackend>(c: &mut DvdVideoDemuxContext<B>) -> i32 {
    c.mpeg_buf = vec![0u8; DVDVIDEO_BLOCK_SIZE as usize];

    let mut sub = c.backend.make_subdemuxer();
    // c->mpeg_ctx->flags = AVFMT_FLAG_CUSTOM_IO | AVFMT_FLAG_GENPTS;
    // c->mpeg_ctx->ctx_flags |= AVFMTCTX_UNSEEKABLE;
    // c->mpeg_ctx->probesize = 0; max_analyze_duration = 0;
    // c->mpeg_ctx->interrupt_callback = s->interrupt_callback;
    // c->mpeg_ctx->pb = &c->mpeg_pb.pub; io_open = NULL;
    // (the SubDemuxer owns the AVFormatContext; the flags are its business)
    let ret = sub.open();
    if ret < 0 {
        return ret;
    }
    c.mpeg_ctx = Some(sub);
    0
}

/// `dvdvideo_subdemux_reset`.
pub fn dvdvideo_subdemux_reset<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    av_log(None, AV_LOG_VERBOSE, "Resetting sub-demuxer\n");

    dvdvideo_subdemux_close(c);
    let ret = dvdvideo_subdemux_open(c);
    if ret < 0 {
        return ret;
    }

    let _ = s;
    0
}

// ---------------------------------------------------------------------------
// read_header / read_packet / close / read_seek
// ---------------------------------------------------------------------------

/// `dvdvideo_read_header`'s `end_ready` label.
pub fn dvdvideo_read_header_ready<B: DvdVideoBackend>(
    s: &AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    c.prev_pts = vec![AV_NOPTS_VALUE; s.streams.len()];
    0
}

/// `dvdvideo_read_header`.
pub fn dvdvideo_read_header<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    if c.opt_menu != 0 {
        if c.opt_region != 0
            || c.opt_title > 1
            || c.opt_chapter_start > 1
            || c.opt_chapter_end > 0
        {
            av_log(None, AV_LOG_ERROR,
                   "-menu is not compatible with the -region, -title, or -chapter_start/-chapter_end options\n");
            return AVERROR_EINVAL;
        }

        if c.opt_pgc == 0 {
            av_log(None, AV_LOG_ERROR,
                   "If -menu is enabled, -pgc must be set to a non-zero value\n");
            return AVERROR_EINVAL;
        }

        let mut ret = dvdvideo_ifo_open(s, c);
        if ret < 0 {
            return ret;
        }
        if c.opt_preindex != 0 {
            ret = dvdvideo_chapters_setup_preindex(s, c);
            if ret < 0 {
                return ret;
            }
        }
        ret = {
            let mut state = core::mem::take(&mut c.play_state);
            let r = dvdvideo_menu_open(s, c, &mut state);
            c.play_state = state;
            r
        };
        if ret < 0 {
            return ret;
        }
        ret = dvdvideo_video_stream_setup(s, c);
        if ret < 0 {
            return ret;
        }
        ret = dvdvideo_audio_stream_add_all(s, c);
        if ret < 0 {
            return ret;
        }
        ret = dvdvideo_subdemux_open(c);
        if ret < 0 {
            return ret;
        }

        return dvdvideo_read_header_ready(s, c);
    }

    if c.opt_pgc != 0 && (c.opt_chapter_start > 1 || c.opt_chapter_end > 0 || c.opt_preindex != 0) {
        av_log(None, AV_LOG_ERROR,
               "PGC extraction not compatible with chapter or preindex options\n");
        return AVERROR_EINVAL;
    }

    if c.opt_pgc == 0 && (c.opt_chapter_end != 0 && c.opt_chapter_start > c.opt_chapter_end) {
        av_log(None, AV_LOG_ERROR,
               &format!("Chapter (PTT) range [{}, {}] is invalid\n",
                        c.opt_chapter_start, c.opt_chapter_end));
        return AVERROR_EINVAL;
    }

    if c.opt_title == 0 {
        av_log(None, AV_LOG_INFO,
               "Defaulting to title #1. This is not always the main feature, validation suggested.\n");

        c.opt_title = 1;
    }

    let mut ret = dvdvideo_ifo_open(s, c);
    if ret < 0 {
        return ret;
    }

    if c.opt_pgc == 0 && c.opt_preindex != 0 {
        ret = dvdvideo_chapters_setup_preindex(s, c);
        if ret < 0 {
            return ret;
        }
    }

    ret = {
        let mut state = core::mem::take(&mut c.play_state);
        let r = dvdvideo_play_open(s, c, &mut state);
        c.play_state = state;
        r
    };
    if ret < 0 {
        return ret;
    }
    if c.opt_pgc == 0 && c.opt_preindex == 0 {
        ret = dvdvideo_chapters_setup_simple(s, c);
        if ret < 0 {
            return ret;
        }
    }
    ret = dvdvideo_video_stream_setup(s, c);
    if ret < 0 {
        return ret;
    }
    ret = dvdvideo_audio_stream_add_all(s, c);
    if ret < 0 {
        return ret;
    }
    ret = dvdvideo_subp_stream_add_all(s, c);
    if ret < 0 {
        return ret;
    }
    ret = dvdvideo_subdemux_open(c);
    if ret < 0 {
        return ret;
    }

    dvdvideo_read_header_ready(s, c)
}

/// `dvdvideo_read_packet`'s `discard` label.
pub fn dvdvideo_read_packet_discard<B: DvdVideoBackend>(
    c: &mut DvdVideoDemuxContext<B>,
    pkt: &mut AVPacket,
    is_key: bool,
    st_mapped: bool,
) -> i32 {
    av_log(None, if st_mapped { AV_LOG_VERBOSE } else { AV_LOG_DEBUG },
           &format!("Discarding frame @ st={} pts={} dts={} is_key={} st_mapped={}\n",
                    if st_mapped { pkt.stream_index } else { -1 }, pkt.pts, pkt.dts,
                    is_key as i32, st_mapped as i32));

    if st_mapped {
        c.prev_pts[pkt.stream_index as usize] = pkt.pts;
    }

    FFERROR_REDO
}

/// `dvdvideo_read_packet`.
#[allow(clippy::too_many_lines)]
pub fn dvdvideo_read_packet<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    pkt: &mut AVPacket,
) -> i32 {
    let mut st_mapped = false;

    let mut ret = {
        let sub = c.mpeg_ctx.as_mut().expect("mpeg_ctx");
        sub.read_frame(pkt)
    };
    if ret < 0 {
        if c.subdemux_reset && ret == AVERROR_EOF {
            c.subdemux_reset = false;
            c.pts_offset = c.play_state.ptm_offset;

            ret = dvdvideo_subdemux_reset(s, c);
            if ret < 0 {
                return ret;
            }

            return FFERROR_REDO;
        }

        return ret;
    }

    let (sub_id, sub_codec_type, sub_codec_id) = {
        // st_subdemux = c->mpeg_ctx->streams[pkt->stream_index]
        let sub = c.mpeg_ctx.as_mut().expect("mpeg_ctx");
        let idx = pkt.stream_index;
        (sub.stream_id(idx), sub.stream_codec_type(idx), sub.stream_codec_id(idx))
    };
    let is_key = pkt.flags & AV_PKT_FLAG_KEY != 0;

    /* map the subdemuxer stream to the parent demuxer's stream (by startcode) */
    for i in 0..s.streams.len() {
        if s.streams[i].id == sub_id {
            pkt.stream_index = s.streams[i].index;
            st_mapped = true;
            break;
        }
    }

    if !st_mapped || pkt.pts == AV_NOPTS_VALUE || pkt.dts == AV_NOPTS_VALUE {
        return dvdvideo_read_packet_discard(c, pkt, is_key, st_mapped);
    }

    if !c.play_started {
        /* try to start at the beginning of a GOP */
        if sub_codec_type != AVMEDIA_TYPE_VIDEO || !is_key {
            return dvdvideo_read_packet_discard(c, pkt, is_key, st_mapped);
        }

        c.first_pts = pkt.pts;
        c.play_started = true;
    }

    pkt.pts += c.pts_offset - c.first_pts;
    pkt.dts += c.pts_offset - c.first_pts;

    if pkt.pts < 0 {
        return dvdvideo_read_packet_discard(c, pkt, is_key, st_mapped);
    }

    /* clean up after DVD muxers which end seamless PGs on duplicate or partial AC3 samples */
    if sub_codec_type == AVMEDIA_TYPE_AUDIO && sub_codec_id == AV_CODEC_ID_AC3 {
        if pkt.pts <= c.prev_pts[pkt.stream_index as usize] {
            return dvdvideo_read_packet_discard(c, pkt, is_key, st_mapped);
        }

        match av_ac3_parse_header(pkt.data()) {
            Ok((_bitstream_id, ac3_frame_size)) => {
                if pkt.size() != ac3_frame_size as usize {
                    return dvdvideo_read_packet_discard(c, pkt, is_key, st_mapped);
                }
            }
            Err(_) => return dvdvideo_read_packet_discard(c, pkt, is_key, st_mapped),
        }
    }

    av_log(None, AV_LOG_TRACE,
           &format!("st={} pts={} dts={} pts_offset={} first_pts={}\n",
                    pkt.stream_index, pkt.pts, pkt.dts, c.pts_offset, c.first_pts));

    c.prev_pts[pkt.stream_index as usize] = pkt.pts;

    let _ = s;
    0
}

/// `dvdvideo_close`.
pub fn dvdvideo_close<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
) -> i32 {
    dvdvideo_subdemux_close(c);

    if c.opt_menu != 0 {
        let mut state = core::mem::take(&mut c.play_state);
        dvdvideo_menu_close(c, &mut state);
        c.play_state = state;
    } else {
        let mut state = core::mem::take(&mut c.play_state);
        dvdvideo_play_close(s, c, &mut state);
        c.play_state = state;
    }

    dvdvideo_ifo_close(c);

    c.prev_pts.clear();

    0
}

/// `dvdvideo_read_seek`.
pub fn dvdvideo_read_seek<B: DvdVideoBackend>(
    s: &mut AVFormatContext,
    c: &mut DvdVideoDemuxContext<B>,
    stream_index: i32,
    timestamp: i64,
    flags: i32,
) -> i32 {
    let mut seek_failed = false;

    if c.opt_menu != 0 || c.opt_chapter_start > 1 {
        av_log(None, AV_LOG_ERROR,
               "Seeking is not compatible with menus or chapter extraction\n");
        return AVERROR_PATCHWELCOME;
    }

    if flags & AVSEEK_FLAG_BYTE != 0 {
        return AVERROR_ENOSYS;
    }

    if timestamp < 0 || timestamp > s.duration {
        return AVERROR_EINVAL;
    }

    if !c.seek_warned {
        av_log(None, AV_LOG_WARNING,
               "Seeking is inherently unreliable and will result in imprecise timecodes from this point\n");
        c.seek_warned = true;
    }

    /* dvdnav loses NAV packets when seeking on multi-angle discs, so enforce angle 1 then revert */
    if c.nb_angles > 1 {
        if c.backend.nav_angle_change(1) != DVDNAV_STATUS_OK {
            av_log(None, AV_LOG_ERROR, "Unable to open angle 1 for seeking\n");
            return AVERROR_EXTERNAL;
        }
    }

    /* XXX(PATCHWELCOME): use dvdnav_jump_to_sector_by_time(...) when available */
    if c.backend.nav_time_search(timestamp as u64) != DVDNAV_STATUS_OK {
        seek_failed = true;
    }

    if c.nb_angles > 1 {
        if c.backend.nav_angle_change(c.opt_angle) != DVDNAV_STATUS_OK {
            av_log(None, AV_LOG_ERROR,
                   &format!("Unable to revert to angle {} after seeking\n", c.opt_angle));
            return AVERROR_EXTERNAL;
        }
    }

    if seek_failed {
        av_log(None, AV_LOG_ERROR,
               &format!("libdvdnav: seeking to {} failed\n", timestamp));
        return AVERROR_EXTERNAL;
    }

    let new_nav_pts = c.backend.nav_get_current_time();
    let new_nav_pci = c.backend.nav_get_current_nav_pci();
    let new_nav_dsi = c.backend.nav_get_current_nav_dsi();

    if new_nav_pci.is_none() || new_nav_dsi.is_none() {
        av_log(None, AV_LOG_ERROR, "Invalid NAV packet after seeking\n");
        return AVERROR_INVALIDDATA;
    }

    c.play_state.in_pgc = 1;
    c.play_state.in_ps = 0;
    c.play_state.is_seeking = 1;
    c.play_state.nav_pts = timestamp;
    c.play_state.ptm_offset = timestamp;
    c.play_state.ptm_discont = 0;
    c.play_state.vobu_e_ptm = new_nav_pci.as_ref().expect("pci").pci_gi.vobu_s_ptm;

    /* if there are multiple angles, skip the next 3 VOBUs as dvdnav will be at the wrong angle */
    c.play_state.nb_vobu_skip = if c.nb_angles > 1 { 3 } else { 0 };

    c.first_pts = 0;
    c.play_started = false;
    c.pts_offset = timestamp;
    c.subdemux_reset = false;

    let ret = dvdvideo_subdemux_reset(s, c);
    if ret < 0 {
        return ret;
    }

    av_log(None, AV_LOG_DEBUG,
           &format!("seeking: requested_nav_pts={} new_nav_pts={}\n", timestamp, new_nav_pts));

    let _ = stream_index;
    0
}

// ---------------------------------------------------------------------------
// option table / class / descriptor
// ---------------------------------------------------------------------------

/// `AVOption` (the subset the DVD-Video table uses).
#[derive(Debug, Clone, Copy)]
pub struct DvdVideoOption {
    pub name: &'static str,
    pub help: &'static str,
    /// C `OFFSET()` value (offsetof into `DVDVideoDemuxContext`).
    pub offset: i32,
    pub type_: i32,
    pub default: i64,
    pub min: f64,
    pub max: f64,
    pub flags: i32,
}

/// `dvdvideo_options` (the C `OFFSET()` values are the LP64 offsetof
/// into `DVDVideoDemuxContext`; the Rust struct layout differs).
pub const DVDVIDEO_OPTIONS: [DvdVideoOption; 12] = [
    DvdVideoOption { name: "angle", help: "playback angle number", offset: 8, type_: AV_OPT_TYPE_INT, default: 1, min: 1.0, max: 9.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "chapter_end", help: "exit chapter (PTT) number (0=end)", offset: 12, type_: AV_OPT_TYPE_INT, default: 0, min: 0.0, max: 99.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "chapter_start", help: "entry chapter (PTT) number", offset: 16, type_: AV_OPT_TYPE_INT, default: 1, min: 1.0, max: 99.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "menu", help: "demux menu domain", offset: 20, type_: AV_OPT_TYPE_BOOL, default: 0, min: 0.0, max: 1.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "menu_lu", help: "menu language unit", offset: 24, type_: AV_OPT_TYPE_INT, default: 1, min: 1.0, max: 99.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "menu_vts", help: "menu VTS (0=VMG root menu)", offset: 28, type_: AV_OPT_TYPE_INT, default: 1, min: 0.0, max: 99.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "pg", help: "entry PG number (when paired with PGC number)", offset: 32, type_: AV_OPT_TYPE_INT, default: 1, min: 1.0, max: 255.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "pgc", help: "entry PGC number (0=auto)", offset: 36, type_: AV_OPT_TYPE_INT, default: 0, min: 0.0, max: 999.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "preindex", help: "enable for accurate chapter markers, slow (2-pass read)", offset: 40, type_: AV_OPT_TYPE_BOOL, default: 0, min: 0.0, max: 1.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "region", help: "playback region number (0=free)", offset: 44, type_: AV_OPT_TYPE_INT, default: 0, min: 0.0, max: 8.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "title", help: "title number (0=auto)", offset: 48, type_: AV_OPT_TYPE_INT, default: 0, min: 0.0, max: 99.0, flags: AV_OPT_FLAG_DECODING_PARAM },
    DvdVideoOption { name: "trim", help: "trim padding cells from start", offset: 52, type_: AV_OPT_TYPE_BOOL, default: 1, min: 0.0, max: 1.0, flags: AV_OPT_FLAG_DECODING_PARAM },
];

/// `dvdvideo_class.class_name`.
pub const DVDVIDEO_CLASS_NAME: &str = "DVD-Video demuxer";

/// `ff_dvdvideo_demuxer.p.name`.
pub const DVDVIDEO_NAME: &str = "dvdvideo";
/// `ff_dvdvideo_demuxer.p.long_name`.
pub const DVDVIDEO_LONG_NAME: &str = "DVD-Video";
/// `ff_dvdvideo_demuxer.p.flags`.
pub const DVDVIDEO_FLAGS: i32 = AVFMT_SHOW_IDS | AVFMT_TS_DISCONT | AVFMT_SEEK_TO_PTS
    | AVFMT_NOFILE | AVFMT_NO_BYTE_SEEK | AVFMT_NOGENSEARCH | AVFMT_NOBINSEARCH;
/// `ff_dvdvideo_demuxer.flags_internal` (`FF_INFMT_FLAG_INIT_CLEANUP`).
pub const DVDVIDEO_FLAGS_INTERNAL: i32 = 0x1;
/// `ff_dvdvideo_demuxer.priv_data_size` (LP64 `sizeof(DVDVideoDemuxContext)`).
pub const DVDVIDEO_PRIV_DATA_SIZE: usize = 568;

/// `ff_dvdvideo_demuxer` descriptor (the observable scalar fields).
#[derive(Debug, Clone, Copy)]
pub struct DvdVideoInputFormat {
    pub name: &'static str,
    pub long_name: &'static str,
    pub flags: i32,
    pub priv_data_size: usize,
    pub flags_internal: i32,
}

/// `ff_dvdvideo_demuxer`.
pub const FF_DVDVIDEO_DEMUXER: DvdVideoInputFormat = DvdVideoInputFormat {
    name: DVDVIDEO_NAME,
    long_name: DVDVIDEO_LONG_NAME,
    flags: DVDVIDEO_FLAGS,
    priv_data_size: DVDVIDEO_PRIV_DATA_SIZE,
    flags_internal: DVDVIDEO_FLAGS_INTERNAL,
};
