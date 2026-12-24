//! WebM DASH Manifest demuxer - the `webm_dash_manifest` demuxer half of
//! `libavformat/matroskadec.c` (FFmpeg release/9.1).
//!
//! [`WebmDashManifestDemuxer`] runs the regular Matroska header parser and
//! then [`MatroskaDemuxer::webm_dash_manifest_read_header`], which fills the
//! `webm_dash_manifest_*` stream metadata consumed by
//! [`crate::webmdashenc`]:
//!
//! - `webm_dash_manifest_duration`: `av_asprintf("%g", matroska->duration)`
//!   (`%g` via `rustmpeg_util::opt::format_g`).
//! - `webm_dash_manifest_initialization_range`: `avio_tell(pb) - 5` after
//!   `matroska_read_header()` (the first Cluster id position minus one).
//! - `webm_dash_manifest_file_name`: basename of the URL.
//! - `webm_dash_manifest_track_number`: the first track's TrackNumber.
//! - `webm_dash_manifest_cues_start` / `webm_dash_manifest_cues_end`: the
//!   Cues element range (from the SeekHead entry, end inclusive).
//! - `webm_dash_manifest_bandwidth`: computed by
//!   `webm_dash_manifest_compute_bandwidth()` /
//!   `buffer_size_after_time_downloaded()` / `get_cue_desc()`.
//! - `webm_dash_manifest_cluster_keyframe`:
//!   `webm_clusters_start_with_keyframe()`.
//! - `webm_dash_manifest_cue_timestamps`: comma-separated CuePoint timestamps.
//!
//! Options mirror the upstream AVOptions: `live` (default 0) and `bandwidth`
//! (default 0, 0..=INT_MAX). `webm_dash_manifest_read_packet()` returns
//! `AVERROR_EOF` exactly like upstream.
//!
//! The distance between `matroska->is_live` and a normal file is the
//! boolean option; live mode skips the duration/initialization-range and
//! cues metadata, and only writes the filename and track number (plus an
//! explicit bandwidth when the option is > 0).

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

use crate::demux::MatroskaDemuxer;

/// `webm_dash_manifest_initialization_range` (matroska.h `INITIALIZATION_RANGE`).
pub const INITIALIZATION_RANGE: &str = "webm_dash_manifest_initialization_range";
/// `webm_dash_manifest_cues_start` (`CUES_START`).
pub const CUES_START: &str = "webm_dash_manifest_cues_start";
/// `webm_dash_manifest_cues_end` (`CUES_END`).
pub const CUES_END: &str = "webm_dash_manifest_cues_end";
/// `webm_dash_manifest_file_name` (`FILENAME`).
pub const FILENAME: &str = "webm_dash_manifest_file_name";
/// `webm_dash_manifest_bandwidth` (`BANDWIDTH`).
pub const BANDWIDTH: &str = "webm_dash_manifest_bandwidth";
/// `webm_dash_manifest_duration` (`DURATION`).
pub const DURATION: &str = "webm_dash_manifest_duration";
/// `webm_dash_manifest_cluster_keyframe` (`CLUSTER_KEYFRAME`).
pub const CLUSTER_KEYFRAME: &str = "webm_dash_manifest_cluster_keyframe";
/// `webm_dash_manifest_cue_timestamps` (`CUE_TIMESTAMPS`).
pub const CUE_TIMESTAMPS: &str = "webm_dash_manifest_cue_timestamps";
/// `webm_dash_manifest_track_number` (`TRACK_NUMBER`).
pub const TRACK_NUMBER: &str = "webm_dash_manifest_track_number";

/// The `webm_dash_manifest` demuxer (`ff_webm_dash_manifest_demuxer`).
#[derive(Debug, Default)]
pub struct WebmDashManifestDemuxer {
    /// Underlying Matroska demuxer state.
    pub matroska: MatroskaDemuxer,
    /// `live` option (default 0): the input is a live file that only has
    /// the headers.
    pub is_live: bool,
    /// `bandwidth` option (default 0): bandwidth of this stream to be
    /// specified in the DASH manifest (0 = computed).
    pub bandwidth: i32,
}

impl WebmDashManifestDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `live` AVOption.
    pub fn set_live(&mut self, live: bool) {
        self.is_live = live;
    }

    /// `bandwidth` AVOption.
    pub fn set_bandwidth(&mut self, bandwidth: i32) {
        self.bandwidth = bandwidth;
    }
}

impl InputFormat for WebmDashManifestDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // ff_webm_dash_manifest_demuxer has no read_probe callback.
        0
    }

    fn name(&self) -> &'static str {
        "webm_dash_manifest"
    }

    fn long_name(&self) -> &'static str {
        "WebM DASH Manifest"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.matroska
            .webm_dash_manifest_read_header(ctx, io, self.is_live, self.bandwidth)
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        Err(AVERROR_EOF)
    }
}
