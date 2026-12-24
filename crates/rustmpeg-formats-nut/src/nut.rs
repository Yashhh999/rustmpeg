//! Shared NUT container definitions - port of `libavformat/nut.h` and
//! `libavformat/nut.c` (FFmpeg release/9.1).
//!
//! Contains the start codes, frame-code flags, `FrameCode` /
//! `StreamContext` / `NUTContext` state, the syncpoint list (the C code
//! keeps an AVL tree; a sorted vector reproduces the same find/insert
//! semantics), the NUT codec tag tables and the metadata / disposition
//! conversion tables.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_util::{AVRational, AvRounding, av_rescale_rnd};

// ---------------------------------------------------------------------------
// Start codes (nut.h)
// ---------------------------------------------------------------------------

pub const MAIN_STARTCODE: u64 = 0x7A56_1F5F_04AD + ((((b'N' as u64) << 8) + b'M' as u64) << 48);
pub const STREAM_STARTCODE: u64 = 0x1140_5BF2_F9DB + ((((b'N' as u64) << 8) + b'S' as u64) << 48);
pub const SYNCPOINT_STARTCODE: u64 =
    0xE4AD_EECA_4569 + ((((b'N' as u64) << 8) + b'K' as u64) << 48);
pub const INDEX_STARTCODE: u64 = 0xDD67_2F23_E64E + ((((b'N' as u64) << 8) + b'X' as u64) << 48);
pub const INFO_STARTCODE: u64 = 0xAB68_B596_BA78 + ((((b'N' as u64) << 8) + b'I' as u64) << 48);

/// `ID_STRING`: the explicit `\0` is part of the literal; the muxer writes
/// `strlen(ID_STRING)` = 24 bytes, then one more zero byte.
pub const ID_STRING: &[u8] = b"nut/multimedia container\0";

pub const MAX_DISTANCE: u32 = 1024 * 32 - 1;

pub const NUT_MAX_VERSION: i32 = 4;
pub const NUT_STABLE_VERSION: i32 = 3;
pub const NUT_MIN_VERSION: i32 = 2;

/// `NUT_BROADCAST | NUT_PIPE` option values.
pub const NUT_BROADCAST: i32 = 1;
pub const NUT_PIPE: i32 = 2;

// ---------------------------------------------------------------------------
// Frame flags (nut.h `Flag` enum)
// ---------------------------------------------------------------------------

pub mod flag {
    pub const KEY: u32 = 1;
    pub const EOR: u32 = 2;
    pub const CODED_PTS: u32 = 8;
    pub const STREAM_ID: u32 = 16;
    pub const SIZE_MSB: u32 = 32;
    pub const CHECKSUM: u32 = 64;
    pub const RESERVED: u32 = 128;
    pub const SM_DATA: u32 = 256;
    pub const HEADER_IDX: u32 = 1024;
    pub const MATCH_TIME: u32 = 2048;
    pub const CODED: u32 = 4096;
    pub const INVALID: u32 = 8192;
}

/// `AVINDEX_KEYFRAME` / `AVINDEX_DISCARD_FRAME` (avformat.h).
pub const AVINDEX_KEYFRAME: i32 = 0x0001;
pub const AVINDEX_DISCARD_FRAME: i32 = 0x0002;

// ---------------------------------------------------------------------------
// Contexts (nut.h)
// ---------------------------------------------------------------------------

/// `FrameCode` - field widths are the C struct's, so assignments truncate
/// exactly like the C implicit conversions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameCode {
    pub flags: u16,
    pub stream_id: i32,
    pub size_mul: u16,
    pub size_lsb: u16,
    pub pts_delta: i16,
    pub reserved_count: u8,
    pub header_idx: u8,
}

/// `Syncpoint` (`pos`/`back_ptr` are `uint64_t` upstream).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Syncpoint {
    pub pos: u64,
    pub back_ptr: u64,
    pub ts: i64,
    /// `NUT_BROADCAST` wallclock field of the syncpoint, in the units of the
    /// syncpoint's time base (the value before the time-base index is folded
    /// in by `put_tt`). `None` when the syncpoint has none. Upstream only
    /// reads it for the verbose log; keeping it lets a demuxed broadcast
    /// stream be re-muxed byte-identically (see
    /// `NutMuxerOptions::broadcast_wallclock`). The time-base index is not
    /// kept: FFmpeg writes the wallclock with the same stream time base as
    /// the syncpoint timestamp, which is what the muxer replays.
    pub wallclock: Option<i64>,
}

/// `AVIndexEntry`-shaped record. Upstream stores these in `FFStream`;
/// this workspace's `AVStream` has no index, so they live here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub flags: i32,
    pub size: i32,
    pub min_distance: i32,
}

/// `StreamContext` (plus the per-stream index/keyframe bookkeeping that
/// upstream keeps in `FFStream`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamContext {
    pub last_flags: i32,
    pub skip_until_key_frame: bool,
    pub last_pts: i64,
    pub time_base_id: usize,
    pub time_base: AVRational,
    pub msb_pts_shift: i32,
    pub max_pts_distance: i32,
    pub decode_delay: i32,
    pub keyframe_pts: Vec<i64>,
    pub index_entries: Vec<IndexEntry>,
}

impl StreamContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_pts: 0,
            ..Default::default()
        }
    }
}

/// `NUTContext`.
#[derive(Debug)]
pub struct NutContext {
    pub frame_code: [FrameCode; 256],
    pub header_len: [u8; 128],
    pub header: [Vec<u8>; 128],
    /// Already-parsed start code (non-seekable streams).
    pub next_startcode: u64,
    pub stream: Vec<StreamContext>,
    pub max_distance: u32,
    pub time_base_count: u32,
    pub last_syncpoint_pos: i64,
    pub last_resync_pos: i64,
    pub header_count: i32,
    pub time_base: Vec<AVRational>,
    /// `AVTreeNode *syncpoints`: sorted by `pos`, unique positions.
    pub syncpoints: Vec<Syncpoint>,
    pub sp_count: i32,
    pub write_index: bool,
    pub max_pts: i64,
    pub max_pts_tb: Option<AVRational>,
    pub flags: i32,
    pub version: i32,
    pub minor_version: i32,
}

impl Default for NutContext {
    fn default() -> Self {
        Self {
            frame_code: [FrameCode::default(); 256],
            header_len: [0; 128],
            header: core::array::from_fn(|_| Vec::new()),
            next_startcode: 0,
            stream: Vec::new(),
            max_distance: 0,
            time_base_count: 0,
            last_syncpoint_pos: 0,
            last_resync_pos: 0,
            header_count: 0,
            time_base: Vec::new(),
            syncpoints: Vec::new(),
            sp_count: 0,
            write_index: true,
            max_pts: 0,
            max_pts_tb: None,
            flags: 0,
            version: 0,
            minor_version: 0,
        }
    }
}

impl NutContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_nut_reset_ts`: rescale `val` into every stream's time base and
    /// store it as the stream's `last_pts`.
    pub fn reset_ts(&mut self, time_base: AVRational, val: i64) {
        for st in &mut self.stream {
            st.last_pts = av_rescale_rnd(
                val,
                i64::from(time_base.num) * i64::from(st.time_base.den),
                i64::from(time_base.den) * i64::from(st.time_base.num),
                AvRounding::Down,
            );
        }
    }

    /// `ff_lsb2full`.
    #[must_use]
    pub fn lsb2full(stream: &StreamContext, lsb: i64) -> i64 {
        let mask = (1i64 << stream.msb_pts_shift) - 1;
        let delta = stream.last_pts.wrapping_sub(mask / 2);
        (lsb.wrapping_sub(delta) & mask).wrapping_add(delta)
    }

    /// `ff_nut_sp_pos_cmp` - the C comparator's exact 32-bit-truncating form.
    #[must_use]
    pub fn sp_pos_cmp(a: u64, b: u64) -> i32 {
        let x = a.wrapping_sub(b) >> 32;
        let y = b.wrapping_sub(a) >> 32;
        x.wrapping_sub(y) as i32
    }

    /// `ff_nut_sp_pts_cmp` (signed timestamps, same wrapping form).
    #[must_use]
    pub fn sp_pts_cmp(a: i64, b: i64) -> i32 {
        let x = a.wrapping_sub(b) >> 32;
        let y = b.wrapping_sub(a) >> 32;
        x.wrapping_sub(y) as i32
    }

    /// `ff_nut_add_sp` (av_tree_insert semantics: a duplicate position keeps
    /// the already present element).
    pub fn add_sp(&mut self, pos: u64, back_ptr: u64, ts: i64, wallclock: Option<i64>) {
        self.sp_count += 1;
        let sp = Syncpoint {
            pos,
            back_ptr,
            ts,
            wallclock,
        };
        match self
            .syncpoints
            .binary_search_by(|e| match Self::sp_pos_cmp(e.pos, pos) {
                v if v < 0 => core::cmp::Ordering::Less,
                0 => core::cmp::Ordering::Equal,
                _ => core::cmp::Ordering::Greater,
            }) {
            Ok(_) => {}
            Err(i) => self.syncpoints.insert(i, sp),
        }
    }

    /// `av_tree_find(..., ff_nut_sp_pos_cmp, next)`: returns the nearest
    /// elements strictly below and strictly above `pos`.
    #[must_use]
    pub fn sp_neighbors_pos(&self, pos: u64) -> (Option<Syncpoint>, Option<Syncpoint>) {
        let lower = self
            .syncpoints
            .iter()
            .take_while(|e| e.pos < pos)
            .last()
            .copied();
        let upper = self.syncpoints.iter().find(|e| e.pos > pos).copied();
        (lower, upper)
    }

    /// `av_tree_find(..., ff_nut_sp_pts_cmp, next)`.
    #[must_use]
    pub fn sp_neighbors_ts(&self, ts: i64) -> (Option<Syncpoint>, Option<Syncpoint>) {
        let lower = self
            .syncpoints
            .iter()
            .filter(|e| Self::sp_pts_cmp(e.ts, ts) < 0)
            .last()
            .copied();
        let upper = self
            .syncpoints
            .iter()
            .find(|e| Self::sp_pts_cmp(e.ts, ts) > 0)
            .copied();
        (lower, upper)
    }

    /// `av_tree_find(..., ff_nut_sp_pos_cmp, NULL)` exact lookup.
    #[must_use]
    pub fn find_sp_pos(&self, pos: u64) -> Option<Syncpoint> {
        self.syncpoints.iter().find(|e| e.pos == pos).copied()
    }

    /// `ff_nut_free_sp` equivalent: clear the tree.
    pub fn free_sp(&mut self) {
        self.syncpoints.clear();
    }
}

// ---------------------------------------------------------------------------
// Variable-length integers (avio_internal.h helpers)
// ---------------------------------------------------------------------------

/// `get_v_length`: number of bytes needed to store `val` as a varint.
#[must_use]
pub fn get_v_length(mut val: u64) -> i32 {
    let mut i = 1;
    while {
        val >>= 7;
        val != 0
    } {
        i += 1;
    }
    i
}

/// `put_v` into a dynamic buffer.
pub fn put_v(out: &mut Vec<u8>, val: u64) {
    let mut i = get_v_length(val);
    while {
        i -= 1;
        i > 0
    } {
        out.push(0x80 | ((val >> (7 * i)) as u8));
    }
    out.push((val & 127) as u8);
}

/// `put_s`.
pub fn put_s(out: &mut Vec<u8>, val: i64) {
    // 2*FFABS(val) - (val > 0); unsigned_abs is defined for i64::MIN.
    put_v(
        out,
        2u64.wrapping_mul(val.unsigned_abs())
            .wrapping_sub(u64::from(val > 0)),
    );
}

/// `put_str`.
pub fn put_str(out: &mut Vec<u8>, s: &str) {
    put_v(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

/// `put_tt`: timestamp plus time-base index.
pub fn put_tt(out: &mut Vec<u8>, time_base_count: u32, tb_index: usize, val: i64) {
    let mut v = (val as u64).wrapping_mul(u64::from(time_base_count));
    v = v.wrapping_add(tb_index as u64);
    put_v(out, v);
}

// ---------------------------------------------------------------------------
// Codec tag tables (nut.c plus the riff tables it references)
// ---------------------------------------------------------------------------

/// `MKTAG(a,b,c,d)` for fourcc literals.
const fn tg(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `ff_nut_subtitle_tags` (verbatim).
pub const NUT_SUBTITLE_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_TEXT, tg(b'U', b'T', b'F', b'8')),
    (AV_CODEC_ID_ASS, tg(b'S', b'S', b'A', 0)),
    (AV_CODEC_ID_ASS, tg(b'A', b'S', b'S', 0)),
    (AV_CODEC_ID_DVD_SUBTITLE, tg(b'D', b'V', b'D', b'S')),
    (AV_CODEC_ID_DVB_SUBTITLE, tg(b'D', b'V', b'B', b'S')),
    (AV_CODEC_ID_DVB_TELETEXT, tg(b'D', b'V', b'B', b'T')),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_nut_data_tags` (verbatim).
pub const NUT_DATA_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_TEXT, tg(b'U', b'T', b'F', b'8')),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_nut_video_tags` (verbatim).
pub const NUT_VIDEO_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_GIF, tg(b'G', b'I', b'F', 0)),
    (AV_CODEC_ID_XFACE, tg(b'X', b'F', b'A', b'C')),
    (AV_CODEC_ID_VP9, tg(b'V', b'P', b'9', b'0')),
    (AV_CODEC_ID_HEVC, tg(b'H', b'E', b'V', b'C')),
    (AV_CODEC_ID_CPIA, tg(b'C', b'P', b'i', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 15)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 15)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(15, b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, tg(15, b'R', b'G', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(16, b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, tg(16, b'R', b'G', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, tg(12, b'R', b'G', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 0)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 0)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'A', b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, tg(0, b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'A', b'R', b'G', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(0, b'R', b'G', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 24)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 24)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'1', b'1', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'2', b'2', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'2', b'2', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'4', b'0', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'4', b'0', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'4', b'4', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'4', b'4', b'4', b'P')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'1', b'W', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'0', b'W', b'1')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 4)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 4)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'4', b'B', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'4', b'B', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'G', b'R', 48)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', 48)),
    (AV_CODEC_ID_RAWVIDEO, tg(48, b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, tg(48, b'R', b'G', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'B', b'A', 64)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'B', b'R', b'A', 64)),
    (AV_CODEC_ID_RAWVIDEO, tg(64, b'R', b'B', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(64, b'B', b'R', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 11, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 11, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 10, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 10, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 0, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 0, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 11, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 11, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 10, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 10, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 0, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 0, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 11, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 11, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 10, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 10, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 0, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 0, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 11, 14)),
    (AV_CODEC_ID_RAWVIDEO, tg(14, 11, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 10, 14)),
    (AV_CODEC_ID_RAWVIDEO, tg(14, 10, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 0, 14)),
    (AV_CODEC_ID_RAWVIDEO, tg(14, 0, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'1', 0, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 0, b'1', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 11, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 11, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 10, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 10, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'3', 0, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 0, b'3', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 11, 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 10, 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 0, 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'2', 0, 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'1', 0, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 0, b'1', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 11, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 11, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 10, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 10, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 0, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 0, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'1', 0, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 0, b'1', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 11, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 11, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 10, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 10, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 0, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 0, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 0, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 0, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 10, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 10, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'1', 0, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 0, b'1', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'1', 0, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 0, b'1', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 11, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 11, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 10, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 10, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', 0, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 0, b'4', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'1', 0, 14)),
    (AV_CODEC_ID_RAWVIDEO, tg(14, 0, b'1', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 9)),
    (AV_CODEC_ID_RAWVIDEO, tg(9, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 14)),
    (AV_CODEC_ID_RAWVIDEO, tg(14, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 17)),
    (AV_CODEC_ID_RAWVIDEO, tg(17, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'3', 0, 33)),
    (AV_CODEC_ID_RAWVIDEO, tg(33, 0, b'3', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 10)),
    (AV_CODEC_ID_RAWVIDEO, tg(10, 0, b'4', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 12)),
    (AV_CODEC_ID_RAWVIDEO, tg(12, 0, b'4', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 14)),
    (AV_CODEC_ID_RAWVIDEO, tg(14, 0, b'4', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, 0, b'4', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 17)),
    (AV_CODEC_ID_RAWVIDEO, tg(17, 0, b'4', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'4', 0, 33)),
    (AV_CODEC_ID_RAWVIDEO, tg(33, 0, b'4', b'G')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'X', b'Y', b'Z', 36)),
    (AV_CODEC_ID_RAWVIDEO, tg(36, b'Z', b'Y', b'X')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'P', b'A', b'L', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'B', b'G', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'B', b'G', 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, b'G', b'B', 0xBA)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'R', b'G', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'R', b'G', 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, b'G', b'R', 0xBA)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'G', b'B', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'G', b'B', 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, b'B', b'G', 0xBA)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'G', b'R', 8)),
    (AV_CODEC_ID_RAWVIDEO, tg(0xBA, b'G', b'R', 16)),
    (AV_CODEC_ID_RAWVIDEO, tg(16, b'R', b'G', 0xBA)),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_nut_audio_extra_tags` (verbatim).
pub const NUT_AUDIO_EXTRA_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_COMFORT_NOISE, tg(b'3', b'3', b'8', b'9')),
    (AV_CODEC_ID_PCM_ALAW, tg(b'A', b'L', b'A', b'W')),
    (AV_CODEC_ID_PCM_MULAW, tg(b'U', b'L', b'A', b'W')),
    (AV_CODEC_ID_MP3, tg(b'M', b'P', b'3', b' ')),
    (AV_CODEC_ID_OPUS, tg(b'O', b'p', b'u', b's')),
    (AV_CODEC_ID_WAVPACK, tg(b'w', b'v', b'p', b'k')),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_nut_audio_tags` (verbatim).
pub const NUT_AUDIO_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_F32BE, tg(32, b'D', b'F', b'P')),
    (AV_CODEC_ID_PCM_F32LE, tg(b'P', b'F', b'D', 32)),
    (AV_CODEC_ID_PCM_F64BE, tg(64, b'D', b'F', b'P')),
    (AV_CODEC_ID_PCM_F64LE, tg(b'P', b'F', b'D', 64)),
    (AV_CODEC_ID_PCM_S16BE, tg(16, b'D', b'S', b'P')),
    (AV_CODEC_ID_PCM_S16LE, tg(b'P', b'S', b'D', 16)),
    (AV_CODEC_ID_PCM_S24BE, tg(24, b'D', b'S', b'P')),
    (AV_CODEC_ID_PCM_S24LE, tg(b'P', b'S', b'D', 24)),
    (AV_CODEC_ID_PCM_S32BE, tg(32, b'D', b'S', b'P')),
    (AV_CODEC_ID_PCM_S32LE, tg(b'P', b'S', b'D', 32)),
    (AV_CODEC_ID_PCM_S64BE, tg(64, b'D', b'S', b'P')),
    (AV_CODEC_ID_PCM_S64LE, tg(b'P', b'S', b'D', 64)),
    (AV_CODEC_ID_PCM_S8, tg(b'P', b'S', b'D', 8)),
    (AV_CODEC_ID_PCM_U16BE, tg(16, b'D', b'U', b'P')),
    (AV_CODEC_ID_PCM_U16LE, tg(b'P', b'U', b'D', 16)),
    (AV_CODEC_ID_PCM_U24BE, tg(24, b'D', b'U', b'P')),
    (AV_CODEC_ID_PCM_U24LE, tg(b'P', b'U', b'D', 24)),
    (AV_CODEC_ID_PCM_U32BE, tg(32, b'D', b'U', b'P')),
    (AV_CODEC_ID_PCM_U32LE, tg(b'P', b'U', b'D', 32)),
    (AV_CODEC_ID_PCM_U8, tg(b'P', b'U', b'D', 8)),
    (AV_CODEC_ID_PCM_S8_PLANAR, tg(b'P', b'S', b'P', 8)),
    (AV_CODEC_ID_PCM_S16BE_PLANAR, tg(16, b'P', b'S', b'P')),
    (AV_CODEC_ID_PCM_S16LE_PLANAR, tg(b'P', b'S', b'P', 16)),
    (AV_CODEC_ID_PCM_S24LE_PLANAR, tg(b'P', b'S', b'P', 24)),
    (AV_CODEC_ID_PCM_S32LE_PLANAR, tg(b'P', b'S', b'P', 32)),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_bmp_tags` (riff.c) - the complete upstream table, in
/// upstream order (the NUT codec list searches it after `ff_nut_video_tags`).
pub const BMP_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_H264, tg(b'H', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'h', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'X', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'x', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'a', b'v', b'c', b'1')),
    (AV_CODEC_ID_H264, tg(b'D', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, tg(b'S', b'M', b'V', b'2')),
    (AV_CODEC_ID_H264, tg(b'V', b'S', b'S', b'H')),
    (AV_CODEC_ID_H264, tg(b'Q', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'V', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, tg(b'G', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, tg(b'U', b'M', b'S', b'V')),
    (AV_CODEC_ID_H264, tg(b't', b's', b'h', b'd')),
    (AV_CODEC_ID_H264, tg(b'I', b'N', b'M', b'C')),
    (AV_CODEC_ID_H263, tg(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'X', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'T', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'L', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'V', b'X', b'1', b'K')),
    (AV_CODEC_ID_H263, tg(b'Z', b'y', b'G', b'o')),
    (AV_CODEC_ID_H263, tg(b'M', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'l', b's', b'v', b'm')),
    (AV_CODEC_ID_H263P, tg(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263I, tg(b'I', b'2', b'6', b'3')),
    (AV_CODEC_ID_H261, tg(b'H', b'2', b'6', b'1')),
    (AV_CODEC_ID_H263, tg(b'U', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, tg(b'V', b'S', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'F', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'I', b'V', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'X', b'5', b'0')),
    (AV_CODEC_ID_MPEG4, tg(b'X', b'V', b'I', b'D')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'P', b'4', b'S')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'4', b'S', b'2')),
    (AV_CODEC_ID_MPEG4, tg(4, 0, 0, 0)),
    (AV_CODEC_ID_MPEG4, tg(b'Z', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'I', b'V', b'1')),
    (AV_CODEC_ID_MPEG4, tg(b'B', b'L', b'Z', b'0')),
    (AV_CODEC_ID_MPEG4, tg(b'm', b'p', b'4', b'v')),
    (AV_CODEC_ID_MPEG4, tg(b'U', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'W', b'V', b'1', b'F')),
    (AV_CODEC_ID_MPEG4, tg(b'S', b'E', b'D', b'G')),
    (AV_CODEC_ID_MPEG4, tg(b'R', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'3', b'I', b'V', b'2')),
    (AV_CODEC_ID_MPEG4, tg(b'W', b'A', b'W', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'F', b'F', b'D', b'S')),
    (AV_CODEC_ID_MPEG4, tg(b'F', b'V', b'F', b'W')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'C', b'O', b'D')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'V', b'X', b'M')),
    (AV_CODEC_ID_MPEG4, tg(b'P', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'S', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'X', b'G', b'M')),
    (AV_CODEC_ID_MPEG4, tg(b'V', b'I', b'D', b'M')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'4', b'T', b'3')),
    (AV_CODEC_ID_MPEG4, tg(b'G', b'E', b'O', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'G', b'2', b'6', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'H', b'D', b'X', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'M', b'K', b'2')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'Y', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'I', b'G', b'I')),
    (AV_CODEC_ID_MPEG4, tg(b'E', b'P', b'H', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'E', b'M', b'4', b'A')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'4', b'C', b'C')),
    (AV_CODEC_ID_MPEG4, tg(b'S', b'N', b'4', b'0')),
    (AV_CODEC_ID_MPEG4, tg(b'V', b'S', b'P', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'U', b'L', b'D', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'G', b'E', b'O', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'S', b'I', b'P', b'P')),
    (AV_CODEC_ID_MPEG4, tg(b'S', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, tg(b'X', b'V', b'I', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'D', b'r', b'e', b'X')),
    (AV_CODEC_ID_MPEG4, tg(b'Q', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'P', b'L', b'V', b'1')),
    (AV_CODEC_ID_MPEG4, tg(b'G', b'L', b'V', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'G', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'M', b'N', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, tg(b'G', b'T', b'M', b'4')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'M', b'P', b'4', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'M', b'P', b'G', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'5')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'6')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'4')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'V', b'X', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'A', b'P', b'4', b'1')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'C', b'O', b'L', b'1')),
    (AV_CODEC_ID_MSMPEG4V3, tg(b'C', b'O', b'L', b'0')),
    (AV_CODEC_ID_MSMPEG4V2, tg(b'M', b'P', b'4', b'2')),
    (AV_CODEC_ID_MSMPEG4V2, tg(b'D', b'I', b'V', b'2')),
    (AV_CODEC_ID_MSMPEG4V1, tg(b'M', b'P', b'G', b'4')),
    (AV_CODEC_ID_MSMPEG4V1, tg(b'M', b'P', b'4', b'1')),
    (AV_CODEC_ID_WMV1, tg(b'W', b'M', b'V', b'1')),
    (AV_CODEC_ID_WMV2, tg(b'W', b'M', b'V', b'2')),
    (AV_CODEC_ID_WMV2, tg(b'G', b'X', b'V', b'E')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b's', b'd')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'h', b'd')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'h', b'1')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b's', b'l')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'5', b'0')),
    (AV_CODEC_ID_DVVIDEO, tg(b'c', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, tg(b'C', b'D', b'V', b'H')),
    (AV_CODEC_ID_DVVIDEO, tg(b'C', b'D', b'V', b'5')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'c', b' ')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'c', b's')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'h', b'1')),
    (AV_CODEC_ID_DVVIDEO, tg(b'd', b'v', b'i', b's')),
    (AV_CODEC_ID_DVVIDEO, tg(b'p', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, tg(b'S', b'L', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, tg(b'S', b'L', b'D', b'V')),
    (AV_CODEC_ID_DVVIDEO, tg(b'A', b'V', b'd', b'1')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(b'm', b'p', b'g', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'm', b'p', b'g', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'P', b'E', b'G')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(b'P', b'I', b'M', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'P', b'I', b'M', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'V', b'C', b'R', b'2')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(1, 0, 0, 16)),
    (AV_CODEC_ID_MPEG2VIDEO, tg(2, 0, 0, 16)),
    (AV_CODEC_ID_MPEG4, tg(4, 0, 0, 16)),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'D', b'V', b'R', b' ')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'M', b'E', b'S')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'L', b'M', b'P', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b's', b'l', b'i', b'f')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'E', b'M', b'2', b'V')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'7', b'0', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'7', b'0', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'7', b'0', b'3')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'7', b'0', b'4')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'7', b'0', b'5')),
    (AV_CODEC_ID_MPEG2VIDEO, tg(b'm', b'p', b'g', b'v')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(b'B', b'W', b'1', b'0')),
    (AV_CODEC_ID_MPEG1VIDEO, tg(b'X', b'M', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'S', b'C', b'2')),
    (AV_CODEC_ID_MJPEG, tg(b'L', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'd', b'm', b'b', b'1')),
    (AV_CODEC_ID_MJPEG, tg(b'm', b'j', b'p', b'a')),
    (AV_CODEC_ID_MJPEG, tg(b'J', b'R', b'2', b'4')),
    (AV_CODEC_ID_LJPEG, tg(b'L', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'J', b'P', b'G', b'L')),
    (AV_CODEC_ID_JPEGLS, tg(b'M', b'J', b'L', b'S')),
    (AV_CODEC_ID_JPEGLS, tg(b'M', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'J', b'L', b'S')),
    (AV_CODEC_ID_MJPEG, tg(b'j', b'p', b'e', b'g')),
    (AV_CODEC_ID_MJPEG, tg(b'I', b'J', b'P', b'G')),
    (AV_CODEC_ID_AVRN, tg(b'A', b'V', b'R', b'n')),
    (AV_CODEC_ID_MJPEG, tg(b'A', b'C', b'D', b'V')),
    (AV_CODEC_ID_MJPEG, tg(b'Q', b'I', b'V', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'S', b'L', b'M', b'J')),
    (AV_CODEC_ID_MJPEG, tg(b'C', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'I', b'J', b'L', b'V')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'V', b'J', b'P')),
    (AV_CODEC_ID_MJPEG, tg(b'A', b'V', b'I', b'1')),
    (AV_CODEC_ID_MJPEG, tg(b'A', b'V', b'I', b'2')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'T', b'S', b'J')),
    (AV_CODEC_ID_MJPEG, tg(b'Z', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, tg(b'M', b'M', b'J', b'P')),
    (AV_CODEC_ID_HUFFYUV, tg(b'H', b'F', b'Y', b'U')),
    (AV_CODEC_ID_FFVHUFF, tg(b'F', b'F', b'V', b'H')),
    (AV_CODEC_ID_CYUV, tg(b'C', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(0, 0, 0, 0)),
    (AV_CODEC_ID_RAWVIDEO, tg(3, 0, 0, 0)),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'Y', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'2', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'2', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'V', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'U', b'Y', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'U', b'Y', b'N', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'u', b'y', b'v', b'1')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'2', b'V', b'u', b'1')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'2', b'v', b'u', b'y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'y', b'u', b'v', b's')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'y', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'P', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'U', b'Y', b'V', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'V', b'Y', b'U', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'A', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'8', b'0', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'8', b' ', b' ')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'H', b'D', b'Y', b'C')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'U', b'9')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'V', b'D', b'T', b'Z')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'1', b'1')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'N', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'N', b'V', b'2', b'1')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'1', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'4', b'2', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'V', b'9')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'U', b'9')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'a', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'Y', b'U')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'Y', b'V')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'1', b'1')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'4', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'4', b'4')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'J', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'J', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'J', b'4', b'4', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'J', b'4', b'4', b'4')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'V', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'0', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'2', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'1', b'5')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'V', b'3', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'R', b'G', b'B', b'A')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'A', b'V', b'3', b'2')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'G', b'R', b'E', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'2', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'2', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'2', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'2', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'F', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'F', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'2', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'2', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'4', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'F', b'L')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'I', b'0', b'F', b'B')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'v', b'3', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'v', b'4', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'v', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, tg(b'y', b'4', b'0', b'8')),
    (AV_CODEC_ID_FRWU, tg(b'F', b'R', b'W', b'U')),
    (AV_CODEC_ID_R10K, tg(b'R', b'1', b'0', b'k')),
    (AV_CODEC_ID_R210, tg(b'r', b'2', b'1', b'0')),
    (AV_CODEC_ID_V210, tg(b'v', b'2', b'1', b'0')),
    (AV_CODEC_ID_V210, tg(b'C', b'2', b'1', b'0')),
    (AV_CODEC_ID_YUV4, tg(b'y', b'u', b'v', b'4')),
    (AV_CODEC_ID_INDEO3, tg(b'I', b'V', b'3', b'1')),
    (AV_CODEC_ID_INDEO3, tg(b'I', b'V', b'3', b'2')),
    (AV_CODEC_ID_INDEO4, tg(b'I', b'V', b'4', b'1')),
    (AV_CODEC_ID_INDEO5, tg(b'I', b'V', b'5', b'0')),
    (AV_CODEC_ID_VP3, tg(b'V', b'P', b'3', b'1')),
    (AV_CODEC_ID_VP3, tg(b'V', b'P', b'3', b'0')),
    (AV_CODEC_ID_VP4, tg(b'V', b'P', b'4', b'0')),
    (AV_CODEC_ID_VP5, tg(b'V', b'P', b'5', b'0')),
    (AV_CODEC_ID_VP6, tg(b'V', b'P', b'6', b'0')),
    (AV_CODEC_ID_VP6, tg(b'V', b'P', b'6', b'1')),
    (AV_CODEC_ID_VP6, tg(b'V', b'P', b'6', b'2')),
    (AV_CODEC_ID_VP6A, tg(b'V', b'P', b'6', b'A')),
    (AV_CODEC_ID_VP6F, tg(b'V', b'P', b'6', b'F')),
    (AV_CODEC_ID_VP6F, tg(b'F', b'L', b'V', b'4')),
    (AV_CODEC_ID_VP7, tg(b'V', b'P', b'7', b'0')),
    (AV_CODEC_ID_VP7, tg(b'V', b'P', b'7', b'1')),
    (AV_CODEC_ID_VP8, tg(b'V', b'P', b'8', b'0')),
    (AV_CODEC_ID_VP9, tg(b'V', b'P', b'9', b'0')),
    (AV_CODEC_ID_ASV1, tg(b'A', b'S', b'V', b'1')),
    (AV_CODEC_ID_ASV2, tg(b'A', b'S', b'V', b'2')),
    (AV_CODEC_ID_VCR1, tg(b'V', b'C', b'R', b'1')),
    (AV_CODEC_ID_FFV1, tg(b'F', b'F', b'V', b'1')),
    (AV_CODEC_ID_XAN_WC4, tg(b'X', b'x', b'a', b'n')),
    (AV_CODEC_ID_MIMIC, tg(b'L', b'M', b'2', b'0')),
    (AV_CODEC_ID_MSRLE, tg(b'm', b'r', b'l', b'e')),
    (AV_CODEC_ID_MSRLE, tg(1, 0, 0, 0)),
    (AV_CODEC_ID_MSRLE, tg(2, 0, 0, 0)),
    (AV_CODEC_ID_MSVIDEO1, tg(b'M', b'S', b'V', b'C')),
    (AV_CODEC_ID_MSVIDEO1, tg(b'm', b's', b'v', b'c')),
    (AV_CODEC_ID_MSVIDEO1, tg(b'C', b'R', b'A', b'M')),
    (AV_CODEC_ID_MSVIDEO1, tg(b'c', b'r', b'a', b'm')),
    (AV_CODEC_ID_MSVIDEO1, tg(b'W', b'H', b'A', b'M')),
    (AV_CODEC_ID_MSVIDEO1, tg(b'w', b'h', b'a', b'm')),
    (AV_CODEC_ID_CINEPAK, tg(b'c', b'v', b'i', b'd')),
    (AV_CODEC_ID_TRUEMOTION1, tg(b'D', b'U', b'C', b'K')),
    (AV_CODEC_ID_TRUEMOTION1, tg(b'P', b'V', b'E', b'Z')),
    (AV_CODEC_ID_MSZH, tg(b'M', b'S', b'Z', b'H')),
    (AV_CODEC_ID_ZLIB, tg(b'Z', b'L', b'I', b'B')),
    (AV_CODEC_ID_SNOW, tg(b'S', b'N', b'O', b'W')),
    (AV_CODEC_ID_4XM, tg(b'4', b'X', b'M', b'V')),
    (AV_CODEC_ID_FLV1, tg(b'F', b'L', b'V', b'1')),
    (AV_CODEC_ID_FLV1, tg(b'S', b'2', b'6', b'3')),
    (AV_CODEC_ID_FLASHSV, tg(b'F', b'S', b'V', b'1')),
    (AV_CODEC_ID_SVQ1, tg(b's', b'v', b'q', b'1')),
    (AV_CODEC_ID_TSCC, tg(b't', b's', b'c', b'c')),
    (AV_CODEC_ID_ULTI, tg(b'U', b'L', b'T', b'I')),
    (AV_CODEC_ID_VIXL, tg(b'V', b'I', b'X', b'L')),
    (AV_CODEC_ID_QPEG, tg(b'Q', b'P', b'E', b'G')),
    (AV_CODEC_ID_QPEG, tg(b'Q', b'1', b'.', b'0')),
    (AV_CODEC_ID_QPEG, tg(b'Q', b'1', b'.', b'1')),
    (AV_CODEC_ID_WMV3, tg(b'W', b'M', b'V', b'3')),
    (AV_CODEC_ID_WMV3IMAGE, tg(b'W', b'M', b'V', b'P')),
    (AV_CODEC_ID_VC1, tg(b'W', b'V', b'C', b'1')),
    (AV_CODEC_ID_VC1, tg(b'W', b'M', b'V', b'A')),
    (AV_CODEC_ID_VC1IMAGE, tg(b'W', b'V', b'P', b'2')),
    (AV_CODEC_ID_LOCO, tg(b'L', b'O', b'C', b'O')),
    (AV_CODEC_ID_WNV1, tg(b'W', b'N', b'V', b'1')),
    (AV_CODEC_ID_WNV1, tg(b'Y', b'U', b'V', b'8')),
    (AV_CODEC_ID_AASC, tg(b'A', b'A', b'S', b'4')),
    (AV_CODEC_ID_AASC, tg(b'A', b'A', b'S', b'C')),
    (AV_CODEC_ID_INDEO2, tg(b'R', b'T', b'2', b'1')),
    (AV_CODEC_ID_FRAPS, tg(b'F', b'P', b'S', b'1')),
    (AV_CODEC_ID_THEORA, tg(b't', b'h', b'e', b'o')),
    (AV_CODEC_ID_TRUEMOTION2, tg(b'T', b'M', b'2', b'0')),
    (AV_CODEC_ID_TRUEMOTION2RT, tg(b'T', b'R', b'2', b'0')),
    (AV_CODEC_ID_CSCD, tg(b'C', b'S', b'C', b'D')),
    (AV_CODEC_ID_ZMBV, tg(b'Z', b'M', b'B', b'V')),
    (AV_CODEC_ID_KMVC, tg(b'K', b'M', b'V', b'C')),
    (AV_CODEC_ID_CAVS, tg(b'C', b'A', b'V', b'S')),
    (AV_CODEC_ID_AVS2, tg(b'A', b'V', b'S', b'2')),
    (AV_CODEC_ID_JPEG2000, tg(b'm', b'j', b'p', b'2')),
    (AV_CODEC_ID_JPEG2000, tg(b'M', b'J', b'2', b'C')),
    (AV_CODEC_ID_JPEG2000, tg(b'L', b'J', b'2', b'C')),
    (AV_CODEC_ID_JPEG2000, tg(b'L', b'J', b'2', b'K')),
    (AV_CODEC_ID_JPEG2000, tg(b'I', b'P', b'J', b'2')),
    (AV_CODEC_ID_JPEG2000, tg(b'A', b'V', b'j', b'2')),
    (AV_CODEC_ID_VMNC, tg(b'V', b'M', b'n', b'c')),
    (AV_CODEC_ID_TARGA, tg(b't', b'g', b'a', b' ')),
    (AV_CODEC_ID_PNG, tg(b'M', b'P', b'N', b'G')),
    (AV_CODEC_ID_PNG, tg(b'P', b'N', b'G', b'1')),
    (AV_CODEC_ID_PNG, tg(b'p', b'n', b'g', b' ')),
    (AV_CODEC_ID_CLJR, tg(b'C', b'L', b'J', b'R')),
    (AV_CODEC_ID_DIRAC, tg(b'd', b'r', b'a', b'c')),
    (AV_CODEC_ID_RPZA, tg(b'a', b'z', b'p', b'r')),
    (AV_CODEC_ID_RPZA, tg(b'R', b'P', b'Z', b'A')),
    (AV_CODEC_ID_RPZA, tg(b'r', b'p', b'z', b'a')),
    (AV_CODEC_ID_SP5X, tg(b'S', b'P', b'5', b'4')),
    (AV_CODEC_ID_AURA, tg(b'A', b'U', b'R', b'A')),
    (AV_CODEC_ID_AURA2, tg(b'A', b'U', b'R', b'2')),
    (AV_CODEC_ID_DPX, tg(b'd', b'p', b'x', b' ')),
    (AV_CODEC_ID_KGV1, tg(b'K', b'G', b'V', b'1')),
    (AV_CODEC_ID_LAGARITH, tg(b'L', b'A', b'G', b'S')),
    (AV_CODEC_ID_AMV, tg(b'A', b'M', b'V', b'F')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'Y', b'0')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'Y', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'H', b'0')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'H', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'L', b'H', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'Y', b'0')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'Q', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'H', b'2')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'Y', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'H', b'4')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, tg(b'U', b'M', b'R', b'G')),
    (AV_CODEC_ID_VBLE, tg(b'V', b'B', b'L', b'E')),
    (AV_CODEC_ID_ESCAPE130, tg(b'E', b'1', b'3', b'0')),
    (AV_CODEC_ID_DXTORY, tg(b'x', b't', b'o', b'r')),
    (AV_CODEC_ID_ZEROCODEC, tg(b'Z', b'E', b'C', b'O')),
    (AV_CODEC_ID_Y41P, tg(b'Y', b'4', b'1', b'P')),
    (AV_CODEC_ID_FLIC, tg(b'A', b'F', b'L', b'C')),
    (AV_CODEC_ID_MSS1, tg(b'M', b'S', b'S', b'1')),
    (AV_CODEC_ID_MSA1, tg(b'M', b'S', b'A', b'1')),
    (AV_CODEC_ID_TSCC2, tg(b'T', b'S', b'C', b'2')),
    (AV_CODEC_ID_MTS2, tg(b'M', b'T', b'S', b'2')),
    (AV_CODEC_ID_CLLC, tg(b'C', b'L', b'L', b'C')),
    (AV_CODEC_ID_MSS2, tg(b'M', b'S', b'S', b'2')),
    (AV_CODEC_ID_SVQ3, tg(b'S', b'V', b'Q', b'3')),
    (AV_CODEC_ID_012V, tg(b'0', b'1', b'2', b'v')),
    (AV_CODEC_ID_012V, tg(b'a', b'1', b'2', b'v')),
    (AV_CODEC_ID_G2M, tg(b'G', b'2', b'M', b'2')),
    (AV_CODEC_ID_G2M, tg(b'G', b'2', b'M', b'3')),
    (AV_CODEC_ID_G2M, tg(b'G', b'2', b'M', b'4')),
    (AV_CODEC_ID_G2M, tg(b'G', b'2', b'M', b'5')),
    (AV_CODEC_ID_FIC, tg(b'F', b'I', b'C', b'V')),
    (AV_CODEC_ID_HQX, tg(b'C', b'H', b'Q', b'X')),
    (AV_CODEC_ID_TDSC, tg(b'T', b'D', b'S', b'C')),
    (AV_CODEC_ID_HQ_HQA, tg(b'C', b'U', b'V', b'C')),
    (AV_CODEC_ID_RV40, tg(b'R', b'V', b'4', b'0')),
    (AV_CODEC_ID_SCREENPRESSO, tg(b'S', b'P', b'V', b'1')),
    (AV_CODEC_ID_RSCC, tg(b'R', b'S', b'C', b'C')),
    (AV_CODEC_ID_RSCC, tg(b'I', b'S', b'C', b'C')),
    (AV_CODEC_ID_CFHD, tg(b'C', b'F', b'H', b'D')),
    (AV_CODEC_ID_M101, tg(b'M', b'1', b'0', b'1')),
    (AV_CODEC_ID_M101, tg(b'M', b'1', b'0', b'2')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'A', b'G', b'Y')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'G', b'0')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'Y', b'0')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'Y', b'2')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'Y', b'4')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'8', b'Y', b'A')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'0', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'0', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'0', b'G', b'0')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'0', b'Y', b'0')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'0', b'Y', b'2')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'0', b'Y', b'4')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'2', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'2', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'4', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, tg(b'M', b'4', b'R', b'G')),
    (AV_CODEC_ID_YLC, tg(b'Y', b'L', b'C', b'0')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'0')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'1')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'2')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'3')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'4')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'5')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'7')),
    (AV_CODEC_ID_SPEEDHQ, tg(b'S', b'H', b'Q', b'9')),
    (AV_CODEC_ID_FMVC, tg(b'F', b'M', b'V', b'C')),
    (AV_CODEC_ID_SCPR, tg(b'S', b'C', b'P', b'R')),
    (AV_CODEC_ID_CLEARVIDEO, tg(b'U', b'C', b'O', b'D')),
    (AV_CODEC_ID_AV1, tg(b'A', b'V', b'0', b'1')),
    (AV_CODEC_ID_MSCC, tg(b'M', b'S', b'C', b'C')),
    (AV_CODEC_ID_SRGC, tg(b'S', b'R', b'G', b'C')),
    (AV_CODEC_ID_IMM4, tg(b'I', b'M', b'M', b'4')),
    (AV_CODEC_ID_PROSUMER, tg(b'B', b'T', b'2', b'0')),
    (AV_CODEC_ID_MWSC, tg(b'M', b'W', b'S', b'C')),
    (AV_CODEC_ID_WCMV, tg(b'W', b'C', b'M', b'V')),
    (AV_CODEC_ID_RASC, tg(b'R', b'A', b'S', b'C')),
    (AV_CODEC_ID_HYMT, tg(b'H', b'Y', b'M', b'T')),
    (AV_CODEC_ID_ARBC, tg(b'A', b'R', b'B', b'C')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'0')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'1')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'2')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'3')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'4')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'5')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'6')),
    (AV_CODEC_ID_AGM, tg(b'A', b'G', b'M', b'7')),
    (AV_CODEC_ID_LSCR, tg(b'L', b'S', b'C', b'R')),
    (AV_CODEC_ID_IMM5, tg(b'I', b'M', b'M', b'5')),
    (AV_CODEC_ID_IMM6, tg(b'I', b'M', b'M', b'6')),
    (AV_CODEC_ID_MVDV, tg(b'M', b'V', b'D', b'V')),
    (AV_CODEC_ID_MVHA, tg(b'M', b'V', b'H', b'A')),
    (AV_CODEC_ID_MV30, tg(b'M', b'V', b'3', b'0')),
    (AV_CODEC_ID_NOTCHLC, tg(b'n', b'l', b'c', b'1')),
    (AV_CODEC_ID_VQC, tg(b'V', b'Q', b'C', b'1')),
    (AV_CODEC_ID_VQC, tg(b'V', b'Q', b'C', b'2')),
    (AV_CODEC_ID_RTV1, tg(b'R', b'T', b'V', b'1')),
    (AV_CODEC_ID_VMIX, tg(b'V', b'M', b'X', b'1')),
    (AV_CODEC_ID_LEAD, tg(b'L', b'E', b'A', b'D')),
    (AV_CODEC_ID_EVC, tg(b'e', b'v', b'c', b'1')),
    (AV_CODEC_ID_RV60, tg(b'R', b'V', b'6', b'0')),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_wav_tags` as carried by the W64 reader in this workspace
/// (riff.c order; first match wins).
pub const WAV_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    (AV_CODEC_ID_PCM_U8, 0x0001),
    (AV_CODEC_ID_PCM_S24LE, 0x0001),
    (AV_CODEC_ID_PCM_S32LE, 0x0001),
    (AV_CODEC_ID_PCM_S64LE, 0x0001),
    (AV_CODEC_ID_ADPCM_MS, 0x0002),
    (AV_CODEC_ID_PCM_F32LE, 0x0003),
    (AV_CODEC_ID_PCM_F64LE, 0x0003),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_WMAVOICE, 0x000A),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (AV_CODEC_ID_ADPCM_ZORK, 0x0011),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0017),
    (AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (AV_CODEC_ID_TRUESPEECH, 0x0022),
    (AV_CODEC_ID_GSM_MS, 0x0031),
    (AV_CODEC_ID_GSM_MS, 0x0032),
    (AV_CODEC_ID_AMR_NB, 0x0038),
    (AV_CODEC_ID_G723_1, 0x0042),
    (AV_CODEC_ID_ADPCM_G726, 0x0045),
    (AV_CODEC_ID_ADPCM_G726, 0x0014),
    (AV_CODEC_ID_ADPCM_G726, 0x0040),
    (AV_CODEC_ID_G728, 0x0041),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_AMR_NB, 0x0057),
    (AV_CODEC_ID_AMR_WB, 0x0058),
    (AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    (AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_ADPCM_G726, 0x0064),
    (AV_CODEC_ID_ADPCM_IMA_XBOX, 0x0069),
    (AV_CODEC_ID_METASOUND, 0x0075),
    (AV_CODEC_ID_G729, 0x0083),
    (AV_CODEC_ID_AAC, 0x00FF),
    (AV_CODEC_ID_ADPCM_RHETOREX, 0x0100),
    (AV_CODEC_ID_G723_1, 0x0111),
    (AV_CODEC_ID_ADPCM_SANYO, 0x0125),
    (AV_CODEC_ID_SIPR, 0x0130),
    (AV_CODEC_ID_ACELP_KELVIN, 0x0135),
    (AV_CODEC_ID_WMAV1, 0x0160),
    (AV_CODEC_ID_WMAV2, 0x0161),
    (AV_CODEC_ID_WMAPRO, 0x0162),
    (AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (AV_CODEC_ID_XMA1, 0x0165),
    (AV_CODEC_ID_XMA2, 0x0166),
    (AV_CODEC_ID_FTR, 0x0180),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_DVAUDIO, 0x0215),
    (AV_CODEC_ID_DVAUDIO, 0x0216),
    (AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_MSNSIREN, 0x028E),
    (AV_CODEC_ID_ADPCM_G722, 0x028F),
    (AV_CODEC_ID_MISC4, 0x0350),
    (AV_CODEC_ID_ADPCM_IMA_CITRIX, 0x0400),
    (AV_CODEC_ID_IMC, 0x0401),
    (AV_CODEC_ID_IAC, 0x0402),
    (AV_CODEC_ID_ON2AVC, 0x0500),
    (AV_CODEC_ID_ON2AVC, 0x0501),
    (AV_CODEC_ID_GSM_MS, 0x1500),
    (AV_CODEC_ID_TRUESPEECH, 0x1501),
    (AV_CODEC_ID_AAC, 0x1600),
    (AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (AV_CODEC_ID_AC3, 0x2000),
    (AV_CODEC_ID_EAC3, 0x2000),
    (AV_CODEC_ID_DTS, 0x2001),
    (AV_CODEC_ID_SONIC, 0x2048),
    (AV_CODEC_ID_SONIC_LS, 0x2048),
    (AV_CODEC_ID_G729, 0x2222),
    (AV_CODEC_ID_PCM_MULAW, 0x6C75),
    (AV_CODEC_ID_AAC, 0x706D),
    (AV_CODEC_ID_AAC, 0x4143),
    (AV_CODEC_ID_FTR, 0x4180),
    (AV_CODEC_ID_XAN_DPCM, 0x594A),
    (AV_CODEC_ID_G729, 0x729A),
    (AV_CODEC_ID_FTR, 0x8180),
    (AV_CODEC_ID_G723_1, 0xA100),
    (AV_CODEC_ID_AAC, 0xA106),
    (AV_CODEC_ID_SPEEX, 0xA109),
    (AV_CODEC_ID_G728, 0xCD02),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    (AV_CODEC_ID_DFPWM, 0xFFFE),
    (AV_CODEC_ID_ADPCM_SWF, ((b'S' as u32) << 8) | (b'F' as u32)),
    (AV_CODEC_ID_VORBIS, ((b'V' as u32) << 8) | (b'o' as u32)),
    (AV_CODEC_ID_NONE, 0),
];

/// `AVPacketSideDataType` values used by NUT side data (libavcodec/packet.h).
pub mod side_data {
    pub const PALETTE: i32 = 0;
    pub const NEW_EXTRADATA: i32 = 1;
    pub const PARAM_CHANGE: i32 = 2;
    pub const QUALITY_STATS: i32 = 8;
    pub const SKIP_SAMPLES: i32 = 11;
    pub const STRINGS_METADATA: i32 = 13;
    pub const MATROSKA_BLOCKADDITIONAL: i32 = 15;
    pub const METADATA_UPDATE: i32 = 18;
    pub const IAMF_MIX_GAIN_PARAM: i32 = 32;
    pub const IAMF_DEMIXING_INFO_PARAM: i32 = 33;
    pub const IAMF_RECON_GAIN_INFO_PARAM: i32 = 34;

    /// `AVSideDataParamChangeFlags`.
    pub const PARAM_CHANGE_SAMPLE_RATE: u32 = 0x0004;
    pub const PARAM_CHANGE_DIMENSIONS: u32 = 0x0008;
}

/// `avpriv_toupper4`.
#[must_use]
pub fn toupper4(tag: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4 {
        let c = ((tag >> (8 * i)) & 0xFF) as u8;
        out |= u32::from(c.to_ascii_uppercase()) << (8 * i);
    }
    out
}

/// `ff_codec_get_id`: exact match first, then case-insensitive.
#[must_use]
pub fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return id;
        }
    }
    let upper = toupper4(tag);
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if toupper4(t) == upper {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag`: first id match.
#[must_use]
pub fn codec_get_tag(tags: &[(i32, u32)], codec_id: i32) -> u32 {
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == codec_id {
            return t;
        }
    }
    0
}

/// `av_codec_get_id` over the NUT table list for class 0 (video).
#[must_use]
pub fn nut_video_get_id(tag: u32) -> i32 {
    for tags in [NUT_VIDEO_TAGS, BMP_TAGS] {
        let id = codec_get_id(tags, tag);
        if id != AV_CODEC_ID_NONE {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `av_codec_get_id` over the NUT table list for class 1 (audio).
#[must_use]
pub fn nut_audio_get_id(tag: u32) -> i32 {
    for tags in [NUT_AUDIO_TAGS, WAV_TAGS, NUT_AUDIO_EXTRA_TAGS] {
        let id = codec_get_id(tags, tag);
        if id != AV_CODEC_ID_NONE {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `av_codec_get_tag` over the NUT table list (first table wins).
#[must_use]
pub fn nut_codec_get_tag(codec_id: i32) -> u32 {
    for tags in [
        NUT_VIDEO_TAGS,
        NUT_AUDIO_TAGS,
        NUT_SUBTITLE_TAGS,
        BMP_TAGS,
        WAV_TAGS,
        NUT_AUDIO_EXTRA_TAGS,
        NUT_DATA_TAGS,
    ] {
        let t = codec_get_tag(tags, codec_id);
        if t != 0 {
            return t;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Metadata conversion and dispositions (nut.c)
// ---------------------------------------------------------------------------

/// `ff_nut_metadata_conv`: (native, generic) pairs.
pub const NUT_METADATA_CONV: &[(&str, &str)] = &[
    ("Author", "artist"),
    ("X-CreationTime", "date"),
    ("CreationTime", "date"),
    ("SourceFilename", "filename"),
    ("X-Language", "language"),
    ("X-Disposition", "disposition"),
    ("X-Replaces", "replaces"),
    ("X-Depends", "depends"),
    ("X-Uses", "uses"),
    ("X-UsesFont", "usesfont"),
];

/// `AVSTREAM_EVENT_FLAG_METADATA_UPDATED` (libavformat/avformat.h).
pub const AVSTREAM_EVENT_FLAG_METADATA_UPDATED: i32 = 0x0001;

/// `ff_nut_dispositions`.
pub const NUT_DISPOSITIONS: &[(&str, i32)] = &[
    (
        "default",
        rustmpeg_format_core::context::disposition::DEFAULT,
    ),
    ("dub", rustmpeg_format_core::context::disposition::DUB),
    (
        "original",
        rustmpeg_format_core::context::disposition::ORIGINAL,
    ),
    (
        "comment",
        rustmpeg_format_core::context::disposition::COMMENT,
    ),
    ("lyrics", rustmpeg_format_core::context::disposition::LYRICS),
    (
        "karaoke",
        rustmpeg_format_core::context::disposition::KARAOKE,
    ),
];

/// `avpriv_set_pts_info` (shared by demuxer and muxer): reduce and assign the
/// time base and store `pts_wrap_bits`. The C function also resets live
/// timestamp fields, which this workspace's `AVStream` does not carry.
pub fn set_pts_info(
    st: &mut rustmpeg_format_core::context::AVStream,
    pts_wrap_bits: i32,
    pts_num: i32,
    pts_den: i32,
) {
    let (new_tb, _exact) =
        AVRational::reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if new_tb.num <= 0 || new_tb.den <= 0 {
        return;
    }
    st.time_base = new_tb;
    st.pts_wrap_bits = pts_wrap_bits;
}

/// `av_dict_set` semantics for the in-memory dictionary analogue
/// (replace value in place; append when absent).
pub fn dict_set(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(e) = dict.iter_mut().find(|(k, _)| k == key) {
        e.1 = value.to_string();
    } else {
        dict.push((key.to_string(), value.to_string()));
    }
}

/// `av_dict_set(..., AV_DICT_MULTIKEY | AV_DICT_DEDUP)` used by
/// `ff_metadata_conv` when rebuilding a dictionary.
pub fn dict_set_multikey_dedup(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if dict.iter().any(|(k, v)| k == key && v == value) {
        return;
    }
    dict.push((key.to_string(), value.to_string()));
}

/// `ff_metadata_conv(&dict, d_conv, s_conv)`.
///
/// Entries are rebuilt in iteration order: with `s_conv`, a key matching a
/// table's native name becomes its generic name; with `d_conv`, a key
/// matching a generic name becomes the native name (case-insensitive).
pub fn metadata_conv(
    dict: &mut Vec<(String, String)>,
    d_conv: Option<&[(&str, &str)]>,
    s_conv: Option<&[(&str, &str)]>,
) {
    if d_conv == s_conv {
        return;
    }
    let mut dst: Vec<(String, String)> = Vec::new();
    for (key, value) in dict.iter() {
        let mut new_key: &str = key;
        if let Some(sc) = s_conv {
            for &(native, generic) in sc {
                if new_key.eq_ignore_ascii_case(native) {
                    new_key = generic;
                    break;
                }
            }
        }
        if let Some(dc) = d_conv {
            for &(native, generic) in dc {
                if new_key.eq_ignore_ascii_case(generic) {
                    new_key = native;
                    break;
                }
            }
        }
        dict_set_multikey_dedup(&mut dst, new_key, value);
    }
    *dict = dst;
}
