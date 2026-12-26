//! Silicon Graphics Movie demuxer - port of `libavformat/mvdec.c`
//! (`ff_mv_demuxer`, FFmpeg release/9.1).
//!
//! SGI Movie is the native movie container of Silicon Graphics IRIX
//! workstations. Two header generations are understood:
//!
//! * **version 2** (big-endian): a fixed 592-byte header holding the frame
//!   count, the video codec/geometry, an optional audio track (sample rate,
//!   bytes per sample, format, channel count) and 0x80/0x100-byte title and
//!   comment fields, followed by one 20-byte index record per frame
//!   (`pos`, `asize`, `vsize`, 8 skipped bytes). Frame data is laid out as
//!   the audio bytes then the video bytes at `pos` / `pos + asize`.
//! * **version 3** (`version == 0` followed by the word `3`): a sequence of
//!   variable tables (global, then audio, then video). Each table is
//!   `4 skipped + u32 count + 4 skipped` followed by `count` records of a
//!   16-byte NUL-padded name, a `u32` value size and the value bytes. The
//!   global table carries `__NUM_I_TRACKS` / `__NUM_A_TRACKS`; the audio
//!   table carries `__DIR_COUNT`, `AUDIO_FORMAT`, `COMPRESSION`,
//!   `DEFAULT_VOL`, `NUM_CHANNELS`, `SAMPLE_RATE`, `SAMPLE_WIDTH`; the video
//!   table carries `__DIR_COUNT`, `COMPRESSION`, `FPS`, `HEIGHT`,
//!   `PIXEL_ASPECT`, `WIDTH`, `ORIENTATION`, `Q_SPATIAL`, `Q_TEMPORAL`,
//!   `INTERLACING`, `PACKING`. Two 16-byte-per-frame index tables (audio
//!   then video, `pos` + `size` + 8 skipped) close the header.
//!
//! The demuxer keeps a per-stream packet index (upstream
//! `AVStream.index_entries`) and serves packets round-robin over the streams,
//! seeking to each index position. Every packet is flagged `KEY`. Audio
//! timestamps advance by `size / (channels * bytes_per_sample)` (v2) or
//! `size / (channels * 2)` (v3); video timestamps are the frame number.
//!
//! There is no MV muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.
//!
//! # Documented limits
//!
//! * `AVStream.index_entries` is not part of the local `AVStream`; the index
//!   lives in the demuxer (`StreamIndex`, the shared `ff_add_index_entry` /
//!   `ff_index_search_timestamp` port) with the same entries and order.
//! * `pb->seekable & AVIO_SEEKABLE_NORMAL`: the local `AvioRead` sources are
//!   seekable, so the two `AVERROR(ENOSYS)` branches are unreachable.
//! * `read_seek`: the local `InputFormat` trait has no stream index and no
//!   seek flags. Stream 0's index is searched (as the RL2 port does),
//!   `by_bytes` models `AVSEEK_FLAG_BYTE`, and `AVSEEK_FLAG_FRAME` is not
//!   expressible. Upstream searches the caller's stream index and passes the
//!   raw seek flags to `av_index_search_timestamp`.
//! * `avpriv_request_sample()` / `av_log()` are log-only; the port ignores
//!   them (the surrounding control flow is unchanged).
//! * `var_read_string()` returns `None` where C returns `NULL` (size < 0 or
//!   size == INT_MAX); the callers' subsequent `avio_skip(pb, size)` is
//!   reproduced faithfully, including the resulting double-skip of a value
//!   whose parse function already consumed it.
//! * Metadata values are Rust `String`s (UTF-8 lossy); C strings are raw
//!   bytes. Variable names are matched as byte slices, so non-UTF-8 names
//!   still dispatch exactly like `strcmp`.
//! * `avio_feof()` / `avio_skip()` buffer-state modelling: the local
//!   `EofTracked` flag plus the seek-first `avio_skip` approximate C's
//!   buffered `AVIOContext`. For truncated files whose skip lands inside the
//!   AVIO buffer, C's read-forward skip can leave `eof_reached` set where the
//!   local seek clears it; the `read_table` / `read_index` EOF return paths
//!   are therefore only approximated (truncated name/size reads still fail
//!   with `AVERROR_INVALIDDATA` exactly like C).
//! * The v2 audio timestamp divisor `channels * bytes_per_sample` is
//!   guaranteed non-zero by the header validation; the zero guard is
//!   defensive.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{
    probe_score, AVFormatContext, AVStream, InputFormat,
};
use rustmpeg_util::opt::{av_dict_set, c_strtol, AV_DICT_DONT_STRDUP_VAL};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_ABGR, AV_PIX_FMT_ARGB};
use rustmpeg_util::{
    av_d2q, av_reduce, av_strtod, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVERROR_EOF,
    AVPacket, AVRational, pkt_flag,
};

use crate::avio_ext::{avio_r8, avio_rb16, avio_rb32, avio_skip, EofTracked};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;
use crate::sox::int2double;
use crate::xmd::channel_layout_default;

/// `MOVIE_SOUND` (moviefile.h): the movie has a sound track.
const MOVIE_SOUND: u32 = 1;
/// `MOVIE_SILENT` (moviefile.h): the movie has no sound track.
const MOVIE_SILENT: u32 = 2;
/// `AUDIO_FORMAT_SIGNED` (moviefile.h).
const AUDIO_FORMAT_SIGNED: i32 = 401;
/// `MKBETAG('M', 'O', 'V', 'I')`.
const MOVI_TAG: u32 = u32::from_be_bytes(*b"MOVI");
/// `AVERROR(ENOSYS)` (POSIX errno).
const AVERROR_ENOSYS: i32 = -38;

/// `avio_rb64`.
fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    let hi = u64::from(avio_rb32(io));
    let lo = u64::from(avio_rb32(io));
    (hi << 32) | lo
}

/// `avio_get_str`: read a NUL-terminated string, at most `maxlen` bytes
/// consumed and `buf.len()` bytes stored (including the terminator).
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    // reserve 1 byte for terminating 0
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

/// `var_read_string`: read a `size`-byte variable string. Returns `None`
/// where C returns `NULL` (size < 0 or size == INT_MAX).
fn var_read_string(io: &mut dyn AvioRead, size: i32) -> Option<String> {
    if size < 0 || size == i32::MAX {
        return None;
    }
    let mut buf = vec![0u8; size as usize + 1];
    let n = avio_get_str(io, size, &mut buf);
    if n < size {
        avio_skip(io, i64::from(size - n));
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

/// `var_read_int`: C `strtol(s, NULL, 10)` truncated to `int`.
fn var_read_int(io: &mut dyn AvioRead, size: i32) -> i32 {
    match var_read_string(io, size) {
        Some(s) => c_strtol(&s, 10).0 as i32,
        None => 0,
    }
}

/// `var_read_float`: `av_d2q(av_strtod(s, NULL), INT_MAX)`.
fn var_read_float(io: &mut dyn AvioRead, size: i32) -> AVRational {
    match var_read_string(io, size) {
        Some(s) => av_d2q(av_strtod(&s, None), i32::MAX),
        None => AVRational::new(0, 0),
    }
}

/// `var_read_metadata`: set the format metadata key `tag` to the variable
/// string value.
fn var_read_metadata(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, tag: &str, size: i32) {
    if let Some(value) = var_read_string(io, size) {
        av_dict_set(
            &mut ctx.metadata,
            Some(tag),
            Some(&value),
            AV_DICT_DONT_STRDUP_VAL,
        );
    }
}

/// `set_channels`: `av_channel_layout_default`, error for channels <= 0.
fn set_channels(st: &mut AVStream, channels: i32) -> Result<(), i32> {
    if channels <= 0 {
        // av_log(avctx, AV_LOG_ERROR, "Channel count %d invalid.\n", channels);
        return Err(AVERROR_INVALIDDATA);
    }
    st.codecpar.ch_layout = channel_layout_default(channels);
    Ok(())
}

/// Which variable table `read_table` is parsing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TableKind {
    Global,
    Audio,
    Video,
}

/// `parse_global_var`: return `Err` for an unknown variable name.
fn parse_global_var(
    ctx: &mut AVFormatContext,
    mv: &mut MvDemuxer,
    io: &mut dyn AvioRead,
    name: &[u8],
    size: i32,
) -> Result<(), i32> {
    match name {
        b"__NUM_I_TRACKS" => {
            mv.nb_video_tracks = var_read_int(io, size);
        }
        b"__NUM_A_TRACKS" => {
            mv.nb_audio_tracks = var_read_int(io, size);
        }
        b"COMMENT" => {
            var_read_metadata(ctx, io, "COMMENT", size);
        }
        b"TITLE" => {
            var_read_metadata(ctx, io, "TITLE", size);
        }
        b"LOOP_MODE" | b"NUM_LOOPS" | b"OPTIMIZED" => {
            avio_skip(io, i64::from(size)); // ignore
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

/// `parse_audio_var`: return `Err` for an unknown variable name (and for the
/// invalid values upstream reports through the same channel).
fn parse_audio_var(
    ctx: &mut AVFormatContext,
    mv: &mut MvDemuxer,
    io: &mut dyn AvioRead,
    name: &[u8],
    size: i32,
    st_idx: usize,
) -> Result<(), i32> {
    match name {
        b"__DIR_COUNT" => {
            let nb_frames = var_read_int(io, size);
            ctx.streams[st_idx].nb_frames = i64::from(nb_frames);
        }
        b"AUDIO_FORMAT" => {
            mv.aformat = var_read_int(io, size);
        }
        b"COMPRESSION" => {
            mv.acompression = var_read_int(io, size);
        }
        b"DEFAULT_VOL" => {
            var_read_metadata(ctx, io, "DEFAULT_VOL", size);
        }
        b"NUM_CHANNELS" => {
            let channels = var_read_int(io, size);
            return set_channels(&mut ctx.streams[st_idx], channels);
        }
        b"SAMPLE_RATE" => {
            let sample_rate = var_read_int(io, size);
            if sample_rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[st_idx].codecpar.sample_rate = sample_rate;
            avpriv_set_pts_info(&mut ctx.streams[st_idx], 33, 1, sample_rate as u32);
        }
        b"SAMPLE_WIDTH" => {
            // uint64_t bpc = var_read_int(pb, size) * (uint64_t)8;
            let bpc = (var_read_int(io, size) as u64).wrapping_mul(8);
            if bpc > 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[st_idx].codecpar.bits_per_coded_sample = bpc as i32;
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

/// `parse_video_var`: return `Err` for an unknown variable name.
fn parse_video_var(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    name: &[u8],
    size: i32,
    st_idx: usize,
) -> Result<(), i32> {
    match name {
        b"__DIR_COUNT" => {
            let nb_frames = var_read_int(io, size);
            ctx.streams[st_idx].nb_frames = i64::from(nb_frames);
            ctx.streams[st_idx].duration = i64::from(nb_frames);
        }
        b"COMPRESSION" => {
            let Some(s) = var_read_string(io, size) else {
                return Err(AVERROR_INVALIDDATA);
            };
            match s.as_str() {
                "1" => ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_MVC1,
                "2" => {
                    ctx.streams[st_idx].codecpar.format = AV_PIX_FMT_ABGR;
                    ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
                }
                "3" => ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_SGIRLE,
                "10" => ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_MJPEG,
                "MVC2" => ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_MVC2,
                _ => {
                    // avpriv_request_sample(avctx, "Video compression %s", str);
                }
            }
        }
        b"FPS" => {
            let fps = var_read_float(io, size);
            avpriv_set_pts_info(&mut ctx.streams[st_idx], 64, fps.den as u32, fps.num as u32);
            ctx.streams[st_idx].avg_frame_rate = fps;
        }
        b"HEIGHT" => {
            ctx.streams[st_idx].codecpar.height = var_read_int(io, size);
        }
        b"PIXEL_ASPECT" => {
            let sar = var_read_float(io, size);
            ctx.streams[st_idx].sample_aspect_ratio = sar;
            let (num, den, _exact) =
                av_reduce(i64::from(sar.num), i64::from(sar.den), i64::from(i32::MAX));
            ctx.streams[st_idx].sample_aspect_ratio = AVRational::new(num, den);
        }
        b"WIDTH" => {
            ctx.streams[st_idx].codecpar.width = var_read_int(io, size);
        }
        b"ORIENTATION" => {
            if var_read_int(io, size) == 1101
                && ctx.streams[st_idx].codecpar.extradata.is_empty()
            {
                // av_strdup("BottomUp"); extradata_size = 9 (NUL included).
                ctx.streams[st_idx].codecpar.extradata = b"BottomUp\0".to_vec();
            }
        }
        b"Q_SPATIAL" => {
            var_read_metadata(ctx, io, "Q_SPATIAL", size);
        }
        b"Q_TEMPORAL" => {
            var_read_metadata(ctx, io, "Q_TEMPORAL", size);
        }
        b"INTERLACING" | b"PACKING" => {
            avio_skip(io, i64::from(size)); // ignore
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

/// `read_table`: parse one variable table. A negative `parse` result means
/// "unknown variable" upstream: log it and skip the value bytes.
fn read_table(
    ctx: &mut AVFormatContext,
    mv: &mut MvDemuxer,
    io: &mut dyn AvioRead,
    st_idx: Option<usize>,
    kind: TableKind,
) -> Result<(), i32> {
    avio_skip(io, 4);
    let count = avio_rb32(io);
    avio_skip(io, 4);
    for _ in 0..count {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let mut name = [0u8; 16];
        if !matches!(io.avio_read(&mut name), Ok(16)) {
            return Err(AVERROR_INVALIDDATA);
        }
        // name[16] = 0 upstream; strcmp stops at the first NUL.
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let name = &name[..end];
        let size = avio_rb32(io) as i32;
        if size < 0 {
            // av_log(avctx, AV_LOG_ERROR, "entry size %d is invalid\n", size);
            return Err(AVERROR_INVALIDDATA);
        }
        let r = match kind {
            TableKind::Global => parse_global_var(ctx, mv, io, name, size),
            TableKind::Audio => {
                parse_audio_var(ctx, mv, io, name, size, st_idx.expect("audio stream"))
            }
            TableKind::Video => {
                parse_video_var(ctx, io, name, size, st_idx.expect("video stream"))
            }
        };
        if r.is_err() {
            // avpriv_request_sample(avctx, "Variable %s", name);
            avio_skip(io, i64::from(size));
        }
    }
    Ok(())
}

/// `mv_probe`: "MOVI" magic and a version word below 3.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| u32::from_be_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    let rb16 = |off: usize| u16::from_be_bytes([b(off), b(off + 1)]);
    if rb32(0) == MOVI_TAG && rb16(4) < 3 {
        return probe_score::MAX;
    }
    0
}

/// Silicon Graphics Movie demuxer (`ff_mv_demuxer`).
///
/// Upstream keeps the per-stream packet index in `AVStream.index_entries`;
/// the local `AVStream` has no index storage, so it lives in the demuxer
/// (same entries, same order, used only to read packets back).
#[derive(Debug, Default)]
pub struct MvDemuxer {
    nb_video_tracks: i32,
    nb_audio_tracks: i32,
    /// Number of streams that have finished (upstream `eof_count`).
    eof_count: i32,
    /// Current stream index (round-robin over the streams).
    stream_index: i32,
    /// Frame number for each stream (upstream `frame[2]`).
    frame: [i32; 2],
    /// Compression level for the audio stream (v3 `COMPRESSION`).
    acompression: i32,
    /// Audio format (v3 `AUDIO_FORMAT`).
    aformat: i32,
    /// Per-stream packet index (`AVStream.index_entries` upstream).
    indexes: [StreamIndex; 2],
}

impl MvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mv_read_header` version 2 branch.
    fn read_header_v2(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 10);

        let fps = av_d2q(int2double(avio_rb64(io)), i32::MAX);

        // Allocate the audio track first to prevent unnecessary seeking
        // (audio packet always precede video packet for a given frame).
        let v = avio_rb16(io);
        let mut ast: Option<usize> = None;
        if v == MOVIE_SOUND {
            let st = ctx.new_stream();
            ast = Some(st.index as usize);
        } else if v != MOVIE_SILENT {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 2);

        let vst = ctx.new_stream();
        let vst_idx = vst.index as usize;
        avpriv_set_pts_info(&mut ctx.streams[vst_idx], 64, fps.den as u32, fps.num as u32);
        ctx.streams[vst_idx].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        ctx.streams[vst_idx].avg_frame_rate = fps;
        let nb_frames = i64::from(avio_rb32(io));
        ctx.streams[vst_idx].duration = nb_frames;
        ctx.streams[vst_idx].nb_frames = nb_frames;
        let v = avio_rb32(io) as i32;
        match v {
            1 => ctx.streams[vst_idx].codecpar.codec_id = AV_CODEC_ID_MVC1,
            2 => {
                ctx.streams[vst_idx].codecpar.format = AV_PIX_FMT_ARGB;
                ctx.streams[vst_idx].codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
            }
            _ => {
                // avpriv_request_sample(avctx, "Video compression %i", v);
            }
        }
        ctx.streams[vst_idx].codecpar.codec_tag = 0;
        ctx.streams[vst_idx].codecpar.width = avio_rb32(io) as i32;
        ctx.streams[vst_idx].codecpar.height = avio_rb32(io) as i32;
        avio_skip(io, 12);

        let mut bytes_per_sample: u32 = 0;
        if let Some(ast_idx) = ast {
            ctx.streams[ast_idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ctx.streams[ast_idx].nb_frames = ctx.streams[vst_idx].nb_frames;
            let sample_rate = avio_rb32(io) as i32;
            if sample_rate <= 0 {
                // av_log(avctx, AV_LOG_ERROR, "Invalid sample rate %d\n", sample_rate);
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.streams[ast_idx].codecpar.sample_rate = sample_rate;
            avpriv_set_pts_info(&mut ctx.streams[ast_idx], 33, 1, sample_rate as u32);

            bytes_per_sample = avio_rb32(io);
            let v = avio_rb32(io) as i32;
            if v == AUDIO_FORMAT_SIGNED {
                match bytes_per_sample {
                    1 => ctx.streams[ast_idx].codecpar.codec_id = AV_CODEC_ID_PCM_S8,
                    2 => ctx.streams[ast_idx].codecpar.codec_id = AV_CODEC_ID_PCM_S16BE,
                    _ => {
                        // avpriv_request_sample(avctx, "Audio sample size %i bytes", bytes_per_sample);
                    }
                }
            } else {
                // avpriv_request_sample(avctx, "Audio compression (format %i)", v);
            }

            if bytes_per_sample == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            let channels = avio_rb32(io) as i32;
            set_channels(&mut ctx.streams[ast_idx], channels)?;
            avio_skip(io, 8);
        } else {
            avio_skip(io, 24); // skip meaningless audio metadata
        }

        var_read_metadata(ctx, io, "title", 0x80);
        var_read_metadata(ctx, io, "comment", 0x100);
        avio_skip(io, 0x80);

        let mut timestamp: u64 = 0;
        for i in 0..ctx.streams[vst_idx].nb_frames {
            let pos = avio_rb32(io);
            let asize = avio_rb32(io);
            let vsize = avio_rb32(io);
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 8);
            if let Some(ast_idx) = ast {
                self.indexes[ast_idx].add(
                    i64::from(pos),
                    timestamp as i64,
                    asize as i32,
                    0,
                    AVINDEX_KEYFRAME,
                );
                // timestamp += asize / (nb_channels * (uint64_t)bytes_per_sample);
                // The divisor is guaranteed non-zero by the header validation;
                // checked_div models C's division without a Rust panic on the
                // unreachable zero case.
                let nb_channels = ctx.streams[ast_idx].codecpar.ch_layout.nb_channels;
                let denom = (nb_channels as u64).wrapping_mul(u64::from(bytes_per_sample));
                if let Some(inc) = u64::from(asize).checked_div(denom) {
                    timestamp = timestamp.wrapping_add(inc);
                }
            }
            self.indexes[vst_idx].add(
                i64::from(pos.wrapping_add(asize)),
                i,
                vsize as i32,
                0,
                AVINDEX_KEYFRAME,
            );
        }
        Ok(())
    }

    /// `mv_read_header` version 3 branch.
    fn read_header_v3(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);

        read_table(ctx, self, io, None, TableKind::Global)?;

        if self.nb_audio_tracks < 0
            || self.nb_video_tracks < 0
            || (self.nb_audio_tracks == 0 && self.nb_video_tracks == 0)
        {
            // av_log(avctx, AV_LOG_ERROR, "Stream count is invalid.\n");
            return Err(AVERROR_INVALIDDATA);
        }

        let mut ast: Option<usize> = None;
        let mut vst: Option<usize> = None;

        if self.nb_audio_tracks > 1 {
            // avpriv_request_sample(avctx, "Multiple audio streams support");
            return Err(AVERROR_PATCHWELCOME);
        } else if self.nb_audio_tracks != 0 {
            let st = ctx.new_stream();
            let idx = st.index as usize;
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            read_table(ctx, self, io, Some(idx), TableKind::Audio)?;
            if self.acompression == 100
                && self.aformat == AUDIO_FORMAT_SIGNED
                && ctx.streams[idx].codecpar.bits_per_coded_sample == 16
            {
                ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_PCM_S16BE;
            } else {
                // avpriv_request_sample(avctx, "Audio compression %i (format %i, sr %i)", ...);
                ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_NONE;
            }
            if ctx.streams[idx].codecpar.ch_layout.nb_channels <= 0 {
                // av_log(avctx, AV_LOG_ERROR, "No valid channel count found.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            ast = Some(idx);
        }

        if self.nb_video_tracks > 1 {
            // avpriv_request_sample(avctx, "Multiple video streams support");
            return Err(AVERROR_PATCHWELCOME);
        } else if self.nb_video_tracks != 0 {
            let st = ctx.new_stream();
            let idx = st.index as usize;
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            read_table(ctx, self, io, Some(idx), TableKind::Video)?;
            vst = Some(idx);
        }

        if let Some(ast_idx) = ast {
            self.read_index(ctx, io, ast_idx);
        }
        if let Some(vst_idx) = vst {
            self.read_index(ctx, io, vst_idx);
        }
        Ok(())
    }

    /// `read_index`: build the per-stream packet index from the frame table.
    fn read_index(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioRead, st_idx: usize) {
        let st = &ctx.streams[st_idx];
        let is_audio = st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO;
        let nb_channels = st.codecpar.ch_layout.nb_channels;
        let nb_frames = st.nb_frames;
        let mut timestamp: u64 = 0;
        for _ in 0..nb_frames {
            let pos = avio_rb32(io);
            let size = avio_rb32(io);
            avio_skip(io, 8);
            if io.avio_eof() {
                return;
            }
            self.indexes[st_idx].add(
                i64::from(pos),
                timestamp as i64,
                size as i32,
                0,
                AVINDEX_KEYFRAME,
            );
            if is_audio {
                // timestamp += size / (nb_channels * 2LL);
                let denom = i64::from(nb_channels) * 2;
                if denom > 0 {
                    timestamp = timestamp.wrapping_add((i64::from(size) / denom) as u64);
                }
            } else {
                timestamp = timestamp.wrapping_add(1);
            }
        }
    }

    /// `mv_read_header` (probe + header parse shared entry point).
    fn read_header_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        avio_skip(io, 4);

        let version = avio_rb16(io);
        if version == 2 {
            self.read_header_v2(ctx, io)?;
        } else if version == 0 && avio_rb16(io) == 3 {
            self.read_header_v3(ctx, io)?;
        } else {
            // avpriv_request_sample(avctx, "Version %i", version);
            return Err(AVERROR_PATCHWELCOME);
        }

        ctx.format_name = "mv".to_string();
        ctx.format_long_name = "Silicon Graphics Movie".to_string();
        Ok(())
    }
}

impl InputFormat for MvDemuxer {
    /// `mv_probe`.
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mv"
    }

    fn long_name(&self) -> &'static str {
        "Silicon Graphics Movie"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // C priv_data is zeroed at open; reset for demuxer reuse.
        *self = Self::default();

        // C's sticky AVIOContext.eof_reached flag, checked by read_table,
        // read_index and the v2 frame loop via avio_feof().
        let mut eof = false;
        let mut io = EofTracked::new(io, &mut eof);
        self.read_header_inner(ctx, &mut io)
    }

    /// `mv_read_packet`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let stream_index = self.stream_index;
        let frame = self.frame[stream_index as usize];
        let nb_entries = self.indexes[stream_index as usize].entries().len() as i64;

        let mut pkt;
        if i64::from(frame) < nb_entries {
            let index = *self.indexes[stream_index as usize]
                .get(frame)
                .expect("frame < nb_index_entries");
            let pos = io.avio_tell();
            if index.pos > pos {
                avio_skip(io, index.pos - pos);
            } else if index.pos < pos {
                // if (!(pb->seekable & AVIO_SEEKABLE_NORMAL)) return AVERROR(ENOSYS);
                // The local AVIO sources are seekable.
                io.avio_seek(index.pos, 0)?;
            }
            pkt = av_get_packet(io, index.size)?;

            pkt.stream_index = stream_index;
            pkt.pts = index.timestamp;
            pkt.flags |= pkt_flag::KEY;

            self.frame[stream_index as usize] += 1;
            self.eof_count = 0;
        } else {
            self.eof_count += 1;
            if self.eof_count >= ctx.streams.len() as i32 {
                return Err(AVERROR_EOF);
            }
            // avoid returning 0 without a packet
            return Err(AVERROR_EAGAIN);
        }

        self.stream_index += 1;
        if self.stream_index >= ctx.streams.len() as i32 {
            self.stream_index = 0;
        }
        Ok(pkt)
    }

    /// `mv_read_seek`.
    ///
    /// The C `read_seek` takes a stream index and seek flags; the local trait
    /// has neither. Stream 0's index is searched, `by_bytes` models
    /// `AVSEEK_FLAG_BYTE`, and `AVSEEK_FLAG_FRAME` is not expressible.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            return Err(AVERROR_ENOSYS);
        }
        // if (!(avctx->pb->seekable & AVIO_SEEKABLE_NORMAL)) return AVERROR(ENOSYS);
        // The local AVIO sources are seekable.
        let frame = self.indexes[0].search(ts, 0);
        if frame < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        for slot in self.frame.iter_mut().take(ctx.streams.len()) {
            *slot = frame;
        }
        Ok(())
    }
}
