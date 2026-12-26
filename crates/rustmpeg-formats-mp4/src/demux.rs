//! ISOBMFF demuxer core (mov_read_header subset).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{color, field_order, ChannelLayout};
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{
    AVChannelLayout, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC,
};
use rustmpeg_util::opt::{av_dict_set, av_dict_set_int, AVDictionary};
use rustmpeg_util::{
    av_reduce, av_rescale, av_rescale_q, av_rescale_rnd, av_sat_add64, av_sat_sub64, AVPacket,
    AVRational, AvRounding, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AV_NOPTS_VALUE,
};

use crate::isom::{
    ff_codec_get_id, ff_codec_movsubtitle_tags, ff_mov_lang_to_iso639,
};
use crate::isom_tags::{ff_codec_movaudio_tags, ff_codec_movvideo_tags};
use crate::mov_chan::{ff_mov_read_chan, ff_mov_read_chnl};
use crate::mov_udta::{
    av_fourcc_make_string, mov_metadata_creation_time, mov_read_hdlr, parse_meta, parse_udta,
    CoverArt, SmpbStream, UdtaState,
};

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}
fn be16(d: &[u8], p: usize) -> u16 {
    u16::from_be_bytes(d[p..p + 2].try_into().unwrap())
}
fn be64(d: &[u8], p: usize) -> u64 {
    u64::from_be_bytes(d[p..p + 8].try_into().unwrap())
}

/// Bytes of a C string (up to the first NUL) as lossy UTF-8.
fn c_str_value(d: &[u8]) -> String {
    let nul = d.iter().position(|&c| c == 0).unwrap_or(d.len());
    String::from_utf8_lossy(&d[..nul]).into_owned()
}

struct BoxHdr {
    typ: [u8; 4],
    start: usize,
    size: usize,
    header: usize,
}

fn read_box(data: &[u8], pos: usize, limit: usize) -> Option<BoxHdr> {
    if pos + 8 > limit || pos + 8 > data.len() {
        return None;
    }
    let mut sz = be32(data, pos) as usize;
    let typ = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
    let mut header = 8usize;
    if sz == 1 {
        if pos + 16 > data.len() {
            return None;
        }
        sz = be64(data, pos + 8) as usize;
        header = 16;
    } else if sz == 0 {
        sz = limit - pos;
    }
    if sz < header {
        return None;
    }
    Some(BoxHdr {
        typ,
        start: pos,
        size: sz,
        header,
    })
}

fn box_end(b: &BoxHdr) -> usize {
    b.start + b.size
}

/// `AVINDEX_*` flags of an `AVIndexEntry`.
const AVINDEX_KEYFRAME: i32 = 0x0001;
const AVINDEX_DISCARD_FRAME: i32 = 0x0002;
/// `AVSEEK_FLAG_*` used by `av_index_search_timestamp()`.
const AVSEEK_FLAG_BACKWARD: i32 = 1;
const AVSEEK_FLAG_ANY: i32 = 2;
/// `AV_PKT_DATA_SKIP_SAMPLES` side-data type.
const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;
/// `AV_PKT_DATA_NEW_EXTRADATA` side-data type.
const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;

/// `MOVElst`: one edit list entry.
#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
struct MovElst {
    duration: i64,
    time: i64,
    rate: f32,
}

/// `MOVTimeToSample`: one merged time-to-sample entry (after
/// `mov_merge_tts_data()` each entry describes one sample, `count == 1`).
#[derive(Debug, Clone, Copy, Default)]
struct TimeToSample {
    count: u32,
    offset: i32,
    duration: u32,
}

/// `AVIndexEntry`: one sample position/timestamp in the demuxer index.
#[derive(Debug, Clone, Copy, Default)]
struct IndexEntry {
    pos: i64,
    timestamp: i64,
    size: i32,
    min_distance: i32,
    flags: i32,
}

#[derive(Debug, Clone, Default)]
struct Track {
    track_id: i64,
    codec_id: i32,
    codec_tag: u32,
    width: i32,
    height: i32,
    sample_rate: i32,
    channels: i32,
    timescale: i64,
    duration: i64,
    handler: [u8; 4],
    stts: Vec<(i32, i32)>,
    ctts: Vec<(i32, i32)>,
    stsc: Vec<(i32, i32, i32)>,
    stsz: Vec<i32>,
    stco: Vec<i64>,
    stss: Vec<i32>,
    /// `MOVStreamContext.stps_data` (partial sync samples, 1-based).
    stps: Vec<i32>,
    /// `MOVStreamContext.sdtp_data` (sample dependency byte per sample).
    sdtp: Vec<u8>,
    /// `MOVStreamContext.rap_group` (`sbgp` grouping_type `rap `):
    /// `(sample_count, group_description_index)`.
    rap_group: Vec<(u32, u32)>,
    /// `MOVStreamContext.sample_size` (bytes per PCM sample frame).
    sample_size: i32,
    /// `MOVStreamContext.samples_per_frame` (stsd v1/v2 or codec default).
    samples_per_frame: i32,
    /// `MOVStreamContext.bytes_per_frame` (stsd v1/v2 or codec default).
    bytes_per_frame: i32,
    /// `AVCodecParameters.bits_per_coded_sample` set by mov_read_stsd.
    bits_per_coded_sample: i32,
    extradata: Vec<u8>,
    sample_fmt: i32,
    pix_fmt: i32,
    profile: i32,
    level: i32,
    field_order: i32,
    /// `MOVStreamContext.h_spacing` / `v_spacing` from `pasp`.
    h_spacing: i32,
    v_spacing: i32,
    /// `MOVStreamContext.width` / `height` from `tkhd` (16.16 >> 16).
    tkhd_width: i32,
    tkhd_height: i32,
    /// `AVStream.sample_aspect_ratio` computed in `mov_read_trak()`.
    sample_aspect_ratio: AVRational,
    /// `AVCodecParameters.color_*` from `colr` / `vpcC`.
    color_range: i32,
    color_primaries: i32,
    color_trc: i32,
    color_space: i32,
    /// `AVCodecParameters.ch_layout` from `chan` / `chnl` / `dac3` /
    /// `dec3` (when absent, derived from `channels`).
    ch_layout: Option<ChannelLayout>,
    bits_per_raw_sample: i32,
    bit_rate: i64,
    /// `AVStream.metadata` entries in upstream insertion order.
    metadata: Option<AVDictionary>,
    /// `AVStream.attached_pic` (cover-art stream created by `mov_read_covr`).
    attached_pic: Option<AVPacket>,
    /// `AVCodecParameters.initial_padding` (from `----`/`iTunSMPB`, then
    /// overwritten by `mov_fix_index()` from `FFStream.skip_samples`).
    initial_padding: i32,
    /// `stss` atom present (even with zero entries): sets `keyframe_absent`.
    stss_present: bool,
    /// `MOVStreamContext.dts_shift` (largest negated negative `ctts` offset).
    dts_shift: i32,
    /// `MOVStreamContext.elst_data` (`edts/elst` entries).
    elst: Vec<MovElst>,
    /// `MOVStreamContext.tts_data` after the merge / `mov_fix_index()`.
    tts: Vec<TimeToSample>,
    /// `FFStream.index_entries` after `mov_build_index()`/`mov_fix_index()`.
    index: Vec<IndexEntry>,
    /// `FFStream.skip_samples` (becomes `initial_padding`).
    skip_samples: i64,
    /// `MOVStreamContext.min_corrected_pts` (initialised to -1).
    min_corrected_pts: i64,
    /// `AVStream.start_time` as written by `mov_fix_index()`.
    start_time: i64,
    /// `MOVStreamContext.current_sample`: read position in `index`.
    current_sample: usize,
    /// `MOVStreamContext.tts_index` / `tts_sample`.
    tts_index: usize,
    tts_sample: u32,
    /// `MOVStreamContext.ctts_count != 0` / `stts_count != 0` after the merge.
    has_ctts: bool,
    has_stts: bool,
    /// `FFStream.first_discard_sample` / `last_discard_sample` (audio tail,
    /// consumed by the `AV_PKT_DATA_SKIP_SAMPLES` layer).
    first_discard_sample: i64,
    last_discard_sample: i64,
    /// Read packets from `index`/`tts` (an edit list was applied) instead of
    /// the legacy per-`stsz` cursor.
    index_ready: bool,
    /// `AVCodecParameters.video_delay` from `mov_estimate_video_delay()`.
    video_delay: i32,
    /// `MOVStreamContext.stsd_count` (number of sample descriptions).
    stsd_count: usize,
    /// `MOVStreamContext.pseudo_stream_id` (set while reading each stsd entry).
    pseudo_stream_id: i32,
    /// Extradata per sample description (`MOVStreamContext.extradata`).
    stsd_extradata: Vec<Vec<u8>>,
    /// `MOVStreamContext.last_stsd_index`, used to decide when a packet needs
    /// `AV_PKT_DATA_NEW_EXTRADATA`.
    last_stsd_index: usize,
    /// `MOVStreamContext.stsc_index` at packet-read time.
    stsc_index: usize,
    /// `MOVStreamContext.stsc_sample` at packet-read time.
    stsc_sample: u32,
    /// `MOVStreamContext.stsd_version` (full box version of `stsd`).
    stsd_version: u8,
    /// `MOVStreamContext.sgpd_sync` (NAL unit types from `sgpd` grouping
    /// type `sync`).
    sgpd_sync: Vec<u8>,
    /// `MOVStreamContext.sync_group` (`sbgp` grouping type `sync`):
    /// `(sample_count, group_description_index)`.
    sync_group: Vec<(u32, u32)>,
    /// `MOVStreamContext.sample_offsets` (unrolled CTTS offsets used by the
    /// HEVC open-GOP key point check).
    sample_offsets: Vec<i32>,
    /// `MOVStreamContext.open_key_samples` (0-based sample ids of open-GOP
    /// CRA key samples).
    open_key_samples: Vec<i32>,
    /// `MOVStreamContext.min_sample_duration` (smallest `stts` duration).
    min_sample_duration: u32,
}

/// The stream `mov_read_covr()` creates for one cover picture.
fn cover_track(c: CoverArt) -> Track {
    let mut pkt = AVPacket::new(&c.data);
    pkt.pos = c.pos;
    pkt.flags = rustmpeg_util::pkt_flag::KEY;
    Track {
        sample_fmt: -1,
        codec_id: c.codec_id,
        attached_pic: Some(pkt),
        ..Track::default()
    }
}

/// The `----`/`iTunSMPB` target fields of a track as seen at `time_base`
/// (the stream's `AVStream.time_base` at the point the atom is parsed).
fn track_smpb(track: &Track, time_base: AVRational) -> SmpbStream {
    SmpbStream {
        time_base,
        duration: track.duration,
        sample_rate: track.sample_rate,
        initial_padding: track.initial_padding,
        first_discard_sample: 0,
        last_discard_sample: 0,
    }
}

/// Demuxer options (`MOVContext` fields that change the read path plus the
/// `AVFormatContext.video_codec_id` field consulted by `mov_skip_multiple_stsd`).
#[derive(Debug, Clone, Copy)]
pub struct MovDemuxOptions {
    /// `ignore_editlist`: skip `edts/elst` entirely (packets stay in media
    /// time and no index is rebuilt).
    pub ignore_editlist: bool,
    /// `seek_streams_individually` (default true): seek each stream to the
    /// closest point independently in `mov_read_seek()`.
    pub seek_streams_individually: bool,
    /// `AVFormatContext.video_codec_id` (`AV_CODEC_ID_NONE` = 0): when set,
    /// `mov_skip_multiple_stsd()` keeps stsd entries whose `movvideo_tags`
    /// mapping matches this codec id instead of skipping every non-matching
    /// fourcc.
    pub video_codec_id: i32,
}

impl Default for MovDemuxOptions {
    fn default() -> Self {
        Self {
            ignore_editlist: false,
            seek_streams_individually: true,
            video_codec_id: AV_CODEC_ID_NONE,
        }
    }
}

#[derive(Debug)]
pub struct MovDemuxer {
    data: Vec<u8>,
    tracks: Vec<Track>,
    cursors: Vec<Cursor>,
    done: bool,
    /// `AVFormatContext.metadata`.
    metadata: Option<AVDictionary>,
    /// `MOVContext.isom` (major brand is not "qt  ").
    isom: bool,
    /// `MOVContext` metadata-parser state (meta keys, hdlr mdta flag, ...).
    udta: UdtaState,
    /// `AVFormatContext.chapters` created while walking `udta` (`chpl`).
    chapters: Vec<AVChapter>,
    /// `MOVContext.ignore_editlist`.
    ignore_editlist: bool,
    /// `MOVContext.seek_streams_individually`.
    seek_streams_individually: bool,
    /// `AVFormatContext.video_codec_id`.
    video_codec_id: i32,
    /// `MOVContext.time_scale` (`mvhd` timescale).
    movie_timescale: i64,
    /// The compatible brands string stored in metadata (`parse_ftyp`), used
    /// by mov_parse_stsd_audio's QuickTime-version check.
    compatible_brands: String,
}

#[derive(Debug, Clone, Default)]
struct Cursor {
    sample_index: usize,
    chunk_index: usize,
    sample_in_chunk: usize,
}

impl Default for MovDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MovDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(MovDemuxOptions::default())
    }

    /// Construct with explicit options (e.g. `ignore_editlist`).
    #[must_use]
    pub fn with_options(opts: MovDemuxOptions) -> Self {
        Self {
            data: Vec::new(),
            tracks: Vec::new(),
            cursors: Vec::new(),
            done: false,
            metadata: None,
            isom: false,
            udta: UdtaState::default(),
            chapters: Vec::new(),
            ignore_editlist: opts.ignore_editlist,
            seek_streams_individually: opts.seek_streams_individually,
            video_codec_id: opts.video_codec_id,
            movie_timescale: 0,
            compatible_brands: String::new(),
        }
    }

    /// `mov_read_seek()` / `av_seek_frame()` with an explicit stream index:
    /// `sample_time` is in `ctx.streams[stream_index].time_base` units and
    /// `flags` are `AVSEEK_FLAG_*`.
    ///
    /// # Errors
    ///
    /// Returns `AVERROR_INVALIDDATA` for an invalid stream index or when no
    /// sample could be found.
    pub fn read_seek_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        stream_index: i32,
        sample_time: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let _ = ctx;
        if stream_index < 0 || stream_index as usize >= self.tracks.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let si = stream_index as usize;
        let sample = seek_track_stream(&mut self.tracks[si], sample_time, flags)?;

        if self.seek_streams_individually {
            // adjust seek timestamp to found sample timestamp
            let seek_timestamp = self.tracks[si]
                .index
                .get(sample as usize)
                .map_or(0, |e| e.timestamp);
            self.tracks[si].skip_samples = mov_get_skip_samples(&self.tracks[si], sample as usize);
            let target_tb = stream_tb(&self.tracks[si]);
            for i in 0..self.tracks.len() {
                if i == si {
                    continue;
                }
                let timestamp = av_rescale_q(seek_timestamp, target_tb, stream_tb(&self.tracks[i]));
                if let Ok(s) = seek_track_stream(&mut self.tracks[i], timestamp, flags) {
                    self.tracks[i].skip_samples = mov_get_skip_samples(&self.tracks[i], s as usize);
                }
            }
        } else {
            for t in &mut self.tracks {
                t.current_sample = 0;
            }
            loop {
                let Some(i) = find_next_sample_index(&self.tracks) else {
                    return Err(AVERROR_INVALIDDATA);
                };
                if i == si && self.tracks[i].current_sample as i64 == sample {
                    break;
                }
                self.tracks[i].current_sample += 1;
            }
        }

        // The legacy (non-edit-list) read path tracks its position in
        // `cursors`; mirror the chosen sample there too.
        for i in 0..self.tracks.len() {
            if !self.tracks[i].index_ready {
                let sample = self.tracks[i].current_sample;
                set_cursor_for_sample(&self.tracks[i], &mut self.cursors[i], sample);
            }
        }
        Ok(())
    }

    /// `avformat_seek_file()` for the MOV demuxer: `min_ts`/`ts`/`max_ts` are
    /// in `AV_TIME_BASE` units when `stream_index == -1`, otherwise in that
    /// stream's time base.
    ///
    /// # Errors
    ///
    /// Returns `-1` when the interval is invalid, `AVERROR(EINVAL)` for an
    /// invalid stream index, or the demuxer's seek error.
    pub fn read_seek_file(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        if min_ts > ts || max_ts < ts {
            return Err(-1);
        }
        if stream_index < -1 || stream_index >= self.tracks.len() as i32 {
            return Err(averror(22));
        }
        let dir =
            if (ts as u64).wrapping_sub(min_ts as u64) > (max_ts as u64).wrapping_sub(ts as u64) {
                AVSEEK_FLAG_BACKWARD
            } else {
                0
            };
        let mut seek_frame =
            |this: &mut Self, io: &mut dyn AvioRead, ts: i64, flags: i32| -> Result<(), i32> {
                if stream_index < 0 {
                    let default = default_stream_index(ctx);
                    if default < 0 {
                        return Err(-1);
                    }
                    let tb = ctx.streams[default as usize].time_base;
                    let converted = av_rescale(
                        ts,
                        i64::from(tb.den),
                        rustmpeg_format_core::context::AV_TIME_BASE.wrapping_mul(i64::from(tb.num)),
                    );
                    this.read_seek_stream(ctx, io, default, converted, flags)
                } else {
                    this.read_seek_stream(ctx, io, stream_index, ts, flags)
                }
            };
        let mut ret = seek_frame(self, io, ts, flags | dir);
        if ret.is_err() && ts != min_ts && max_ts != ts {
            ret = seek_frame(
                self,
                io,
                if dir != 0 { max_ts } else { min_ts },
                flags | dir,
            );
            if ret.is_ok() {
                ret = seek_frame(self, io, ts, flags | (dir ^ AVSEEK_FLAG_BACKWARD));
            }
        }
        ret
    }

    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 12 {
            return 0;
        }
        let sz = be32(data, 0) as usize;
        if sz < 8 || sz > data.len() {
            return 0;
        }
        if &data[4..8] != b"ftyp"
            && &data[4..8] != b"styp"
            && &data[4..8] != b"moov"
            && &data[4..8] != b"mdat"
            && &data[4..8] != b"free"
            && &data[4..8] != b"skip"
        {
            return 0;
        }
        if data.windows(4).any(|w| w == b"moov") {
            return 100;
        }
        50
    }

    fn read_all(io: &mut dyn AvioRead) -> Result<Vec<u8>, i32> {
        let mut out = Vec::new();
        let mut buf = [0u8; 16384];
        loop {
            let n = io.avio_read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        Ok(out)
    }

    /// `mov_read_ftyp()`: brand metadata plus the `isom` flag.
    fn parse_ftyp(&mut self, data: &[u8], b: &BoxHdr, end: usize) {
        let start = b.start + b.header;
        if start + 4 > end {
            return;
        }
        let typ: [u8; 4] = data[start..start + 4].try_into().unwrap();
        if typ != *b"qt  " {
            self.isom = true;
        }
        let brand = c_str_value(&typ);
        av_dict_set(&mut self.metadata, Some("major_brand"), Some(&brand), 0);
        if start + 8 <= end {
            let minor = be32(data, start + 4);
            av_dict_set_int(
                &mut self.metadata,
                Some("minor_version"),
                i64::from(minor),
                0,
            );
            let brands = c_str_value(&data[start + 8..end]);
            self.compatible_brands = brands.clone();
            av_dict_set(
                &mut self.metadata,
                Some("compatible_brands"),
                Some(&brands),
                0,
            );
        }
    }

    /// `mov_skip_multiple_stsd()`: skip an stsd entry whose format differs
    /// from the already selected codec tag (with the AVID/ProRes/DV/JPEG
    /// exceptions of FFmpeg release/9.1). When `video_codec_id` is set the
    /// final clause becomes
    /// `ff_codec_get_id(ff_codec_movvideo_tags, format) != video_codec_id`.
    fn mov_skip_multiple_stsd(video_codec_id: i32, codec_tag: u32, format: u32) -> bool {
        let mktag = |s: &[u8; 4]| u32::from_le_bytes(*s);
        codec_tag != 0
            && codec_tag != format
            && (codec_tag != mktag(b"AV1x") || format != mktag(b"AVup"))
            && codec_tag != mktag(b"apcn")
            && codec_tag != mktag(b"apch")
            && codec_tag != mktag(b"dvpp")
            && codec_tag != mktag(b"dvcp")
            && (if video_codec_id != 0 {
                ff_codec_get_id(ff_codec_movvideo_tags, format) != video_codec_id
            } else {
                codec_tag != mktag(b"jpeg")
            })
    }

    /// `mov_read_stsd()` + `ff_mov_read_stsd_entries()`: parse every sample
    /// description, keeping one extradata buffer per entry and restoring the
    /// first one as the primary extradata (the caller may replace it from the
    /// first stsc entry, like mov_read_header does).
    fn parse_stsd(
        &self,
        data: &[u8],
        start: usize,
        end: usize,
        track: &mut Track,
    ) -> Result<(), i32> {
        if start + 8 > end {
            return Ok(());
        }
        // mov_read_stsd(): a second stsd box in the same track is rejected.
        if !track.stsd_extradata.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        track.stsd_version = data[start];
        let atom_size = end - start;
        let entries = be32(data, start + 4);
        if entries == 0 || entries as usize > atom_size / 8 || entries > 1024 {
            return Err(AVERROR_INVALIDDATA);
        }

        track.stsd_extradata = vec![Vec::new(); entries as usize];
        track.stsd_count = 0;
        let mut p = start + 8;
        for pseudo_stream_id in 0..entries {
            if p + 8 > end {
                return Err(AVERROR_EOF);
            }
            let e = p;
            let size = be32(data, e) as usize;
            let fmt = [data[e + 4], data[e + 5], data[e + 6], data[e + 7]];
            if size >= 16 {
                if e + 16 > end {
                    return Err(AVERROR_EOF);
                }
                // reserved(4) + reserved(2) + dref_id(2) are consumed.
            } else if size <= 7 {
                return Err(AVERROR_INVALIDDATA);
            }
            let entry_end = if size > end - e { end } else { e + size };
            let format = u32::from_le_bytes(fmt);
            let prev_tag = track.codec_tag;

            if Self::mov_skip_multiple_stsd(self.video_codec_id, prev_tag, format) {
                track.stsd_count += 1;
                p = entry_end;
                continue;
            }

            // ff_mov_read_stsd_entries(): this is evaluated before
            // mov_codec_id() overwrites codec_tag, so only the first parsed
            // entry keeps its pseudo_stream_id (the rest become -1).
            track.pseudo_stream_id = if prev_tag != 0 {
                -1
            } else {
                pseudo_stream_id as i32
            };
            track.codec_tag = format; // MKTAG packing, as upstream
            track.codec_id = mov_codec_id(format, &fmt);

            if is_audio_tag(&fmt) || ff_codec_get_id(ff_codec_movaudio_tags, format) > 0 {
                if e + 36 <= end {
                    track.channels = be16(data, e + 24) as i32;
                    track.bits_per_coded_sample = be16(data, e + 26) as i32;
                    track.sample_rate = (be32(data, e + 32) >> 16) as i32;
                    // mov_parse_stsd_audio: QuickTime vendor field.
                    if !self.isom && e + 24 <= end {
                        let vendor = u32::from_le_bytes([
                            data[e + 20],
                            data[e + 21],
                            data[e + 22],
                            data[e + 23],
                        ]);
                        av_dict_set(
                            &mut track.metadata,
                            Some("vendor_id"),
                            Some(&av_fourcc_make_string(vendor)),
                            0,
                        );
                    }
                    let ver = be16(data, e + 8);
                    // mov_parse_stsd_audio(): QuickTime sound description
                    // v1/v2 extension fields. Version 0 has none.
                    if !self.isom
                        || self.compatible_brands.contains("qt  ")
                        || (track.stsd_version == 0 && ver > 0)
                    {
                        if ver == 1 && e + 52 <= end {
                            track.samples_per_frame = be32(data, e + 36) as i32;
                            track.bytes_per_frame = be32(data, e + 44) as i32;
                        } else if ver == 2 && e + 72 <= end {
                            let sample_rate = f64::from_bits(be64(data, e + 40));
                            if sample_rate >= 0.0
                                && sample_rate <= f64::from(i32::MAX)
                                && !sample_rate.is_nan()
                            {
                                track.sample_rate = sample_rate as i32;
                            }
                            track.channels = be32(data, e + 48) as i32;
                            track.bits_per_coded_sample = be32(data, e + 56) as i32;
                            let lpcm_flags = be32(data, e + 60) as i32;
                            track.bytes_per_frame = be32(data, e + 64) as i32;
                            track.samples_per_frame = be32(data, e + 68) as i32;
                            if track.codec_tag == u32::from_le_bytes(*b"lpcm") {
                                let bps = track.bits_per_coded_sample;
                                track.codec_id = ff_get_pcm_codec_id(
                                    bps,
                                    lpcm_flags & 1 != 0,
                                    lpcm_flags & 2 != 0,
                                    if lpcm_flags & 4 != 0 { -1 } else { 0 },
                                );
                            }
                        }
                    }

                    // mov_parse_stsd_audio(): old PCM sample-size fallbacks and
                    // the codec-id adjustments driven by bits_per_coded_sample.
                    if track.codec_tag == 0 {
                        if track.bits_per_coded_sample == 8 {
                            track.codec_id = mov_codec_id(u32::from_le_bytes(*b"raw "), b"raw ");
                        } else if track.bits_per_coded_sample == 16 {
                            track.codec_id = mov_codec_id(u32::from_le_bytes(*b"twos"), b"twos");
                        }
                    }
                    match track.codec_id {
                        AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_U8 => {
                            if track.bits_per_coded_sample == 16 {
                                track.codec_id = AV_CODEC_ID_PCM_S16BE;
                            }
                        }
                        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => {
                            if track.bits_per_coded_sample == 8 {
                                track.codec_id = AV_CODEC_ID_PCM_S8;
                            } else if track.bits_per_coded_sample == 24 {
                                track.codec_id = if track.codec_id == AV_CODEC_ID_PCM_S16BE {
                                    AV_CODEC_ID_PCM_S24BE
                                } else {
                                    AV_CODEC_ID_PCM_S24LE
                                };
                            } else if track.bits_per_coded_sample == 32 {
                                track.codec_id = if track.codec_id == AV_CODEC_ID_PCM_S16BE {
                                    AV_CODEC_ID_PCM_S32BE
                                } else {
                                    AV_CODEC_ID_PCM_S32LE
                                };
                            }
                        }
                        _ => {}
                    }
                    // Fixed codec defaults from mov_parse_stsd_audio().
                    match track.codec_id {
                        AV_CODEC_ID_MACE3 => {
                            track.samples_per_frame = 6;
                            track.bytes_per_frame = 2 * track.channels;
                        }
                        AV_CODEC_ID_MACE6 => {
                            track.samples_per_frame = 6;
                            track.bytes_per_frame = track.channels;
                        }
                        AV_CODEC_ID_ADPCM_IMA_QT => {
                            track.samples_per_frame = 64;
                            track.bytes_per_frame = 34 * track.channels;
                        }
                        AV_CODEC_ID_GSM => {
                            track.samples_per_frame = 160;
                            track.bytes_per_frame = 33;
                        }
                        _ => {}
                    }
                    let bits = av_get_bits_per_sample_local(track.codec_id);
                    if bits > 0
                        && ((bits >> 3) as u64 * track.channels.max(0) as u64) <= i32::MAX as u64
                    {
                        track.bits_per_coded_sample = bits;
                        track.sample_size = (bits >> 3) * track.channels;
                    }

                    // Trailing atoms after the SoundDescription fixed part:
                    // upstream leaves them to mov_read_default(), which
                    // dispatches esds/dOps/dfLa/pcmC/alac/chan/chnl/dac3/
                    // dec3/wave/pasp/colr/fiel/... in one recursive walk.
                    let child = match ver {
                        1 => e + 52,
                        2 => e + 72,
                        _ => e + 36,
                    };
                    self.parse_sample_entry_atoms(data, child, entry_end, track)?;
                }
            } else if track.codec_id != AV_CODEC_ID_NONE && track.codec_id != 0 {
                // video sample entry (VisualSampleEntry): width/height at +32/+34
                if e + 36 <= end {
                    track.width = be16(data, e + 32) as i32;
                    track.height = be16(data, e + 34) as i32;
                }
                // mov_parse_stsd_video: QuickTime vendor field.
                if !self.isom && e + 24 <= end {
                    let vendor = u32::from_le_bytes([
                        data[e + 20],
                        data[e + 21],
                        data[e + 22],
                        data[e + 23],
                    ]);
                    av_dict_set(
                        &mut track.metadata,
                        Some("vendor_id"),
                        Some(&av_fourcc_make_string(vendor)),
                        0,
                    );
                }
                // compressor name (Pascal string, 1+31 bytes at fixed offset
                // 42 of the VisualSampleEntry body) -> "encoder" metadata,
                // like mov.c's mov_read_stsd.
                let mut codec_name = Vec::new();
                if e + 50 <= end {
                    let clen = (data[e + 50] as usize).min(31);
                    if clen > 0 && e + 51 + clen <= end {
                        codec_name = data[e + 51..e + 51 + clen].to_vec();
                        if let Ok(name) = std::str::from_utf8(&codec_name) {
                            av_dict_set(&mut track.metadata, Some("encoder"), Some(name), 0);
                        }
                    }
                }
                // mov_parse_stsd_video(): depth at +82 and two legacy tag fixes.
                if e + 84 <= end {
                    track.bits_per_coded_sample = be16(data, e + 82) as i32;
                }
                if codec_name == b"Planar Y'CbCr 8-bit 4:2:0" {
                    track.codec_tag = u32::from_le_bytes(*b"I420");
                    track.width &= !1;
                    track.height &= !1;
                }
                if track.codec_tag == u32::from_le_bytes(*b"H263")
                    && codec_name.starts_with(b"Sorenson H263")
                {
                    track.codec_id = AV_CODEC_ID_FLV1;
                }
                // Trailing atoms after the VisualSampleEntry fixed part
                // (avcC/hvcC/esds/colr/pasp/fiel/...).
                self.parse_sample_entry_atoms(data, e + 86, entry_end, track)?;
            }

            // Move this entry's extradata to the per-description table and
            // clear it so the next entry starts clean (like upstream).
            track.stsd_extradata[pseudo_stream_id as usize] = std::mem::take(&mut track.extradata);
            track.stsd_count += 1;
            p = entry_end;
        }

        // mov_finalize_stsd_codec(): ALAC's 36-byte magic cookie carries the
        // channel count and sample rate.
        if track.codec_id == AV_CODEC_ID_ALAC && track.extradata.len() == 36 {
            let channel_count = track.extradata[21] as i32;
            if track.channels != channel_count {
                track.channels = channel_count;
                track.ch_layout = None;
            }
            track.sample_rate = be32(&track.extradata, 32) as i32;
        }
        if track.sample_rate == 0 {
            track.sample_rate = 44100;
        }
        if track.channels == 0 && track.codec_id == AV_CODEC_ID_AAC {
            track.channels = 2;
        }
        // Restore the primary extradata (entry 0) by default; mov_read_header
        // may select another entry based on the first stsc id.
        track.extradata = track.stsd_extradata.first().cloned().unwrap_or_default();
        Ok(())
    }

    /// The `mov_read_default()` walk over a sample entry's trailing atoms
    /// (`wave` recursion included): dispatches every codec-configuration and
    /// color/aspect/field box the local model can carry.
    fn parse_sample_entry_atoms(
        &self,
        data: &[u8],
        start: usize,
        end: usize,
        track: &mut Track,
    ) -> Result<(), i32> {
        let mut p = start;
        while p < end {
            let b = match read_box(data, p, end) {
                Some(b) => b,
                None => break,
            };
            let bend = box_end(&b).min(end);
            if bend <= b.start + b.header {
                break;
            }
            self.parse_sample_entry_atom(data, &b, bend, track)?;
            p = bend;
        }
        Ok(())
    }

    fn parse_sample_entry_atom(
        &self,
        data: &[u8],
        b: &BoxHdr,
        end: usize,
        track: &mut Track,
    ) -> Result<(), i32> {
        let payload_start = b.start + b.header;
        let payload_end = end.min(b.start + b.size);
        let payload = &data[payload_start..payload_end];
        match &b.typ {
            b"wave" => self.parse_wave(data, payload_start, payload_end, track),
            b"sinf" | b"schi" => {
                self.parse_sample_entry_atoms(data, payload_start, payload_end, track)
            }
            b"esds" => {
                track.extradata = parse_esds(payload);
                if let Some(br) = parse_esds_avg_bitrate(payload) {
                    track.bit_rate = br as i64;
                }
                Ok(())
            }
            b"btrt" => {
                if track.bit_rate == 0 && payload.len() >= 12 {
                    track.bit_rate = be32(payload, 8) as i64;
                }
                Ok(())
            }
            b"dOps" => {
                track.extradata = parse_dops(payload);
                Ok(())
            }
            b"dfLa" => {
                track.extradata = parse_dfla(payload);
                let si = track.extradata.clone();
                apply_flac_streaminfo(track, &si);
                Ok(())
            }
            b"pcmC" => {
                parse_pcmc(track, payload);
                Ok(())
            }
            b"alac" => mov_read_extradata(track, b"alac", payload, AV_CODEC_ID_ALAC),
            b"avcC" => {
                track.extradata = payload.to_vec();
                if payload.len() >= 4 {
                    track.profile = payload[1] as i32;
                    track.level = payload[3] as i32;
                }
                if let Some((fmt, fo)) = parse_avcc_sps_format(payload) {
                    track.pix_fmt = fmt;
                    track.field_order = fo;
                }
                Ok(())
            }
            b"hvcC" => {
                mov_read_glbl(track, b"hvcC", payload, self);
                if payload.len() >= 2 {
                    track.profile = (payload[1] & 0x1F) as i32;
                }
                Ok(())
            }
            b"av1C" | b"glbl" | b"evcC" | b"lvcc" | b"apvC" | b"vvcc" => {
                mov_read_glbl(track, &b.typ, payload, self)
            }
            b"vpcC" => {
                parse_vpcc(track, payload);
                Ok(())
            }
            b"pasp" => {
                let num = if payload.len() >= 4 {
                    be32(payload, 0) as i32
                } else {
                    0
                };
                let den = if payload.len() >= 8 {
                    be32(payload, 4) as i32
                } else {
                    0
                };
                if den != 0 {
                    track.h_spacing = num;
                    track.v_spacing = den;
                }
                Ok(())
            }
            b"colr" => parse_colr(track, payload),
            b"fiel" => parse_fiel(track, payload),
            b"clap" => {
                // `mov_read_clap()` stores AV_PKT_DATA_FRAME_CROPPING in
                // coded_side_data, which the local AVCodecParameters does not
                // model. Invalid values are only a warning by default
                // (AV_EF_EXPLODE unset), so the box is ignored.
                Ok(())
            }
            b"dac3" => {
                parse_dac3(track, payload);
                Ok(())
            }
            b"dec3" => parse_dec3(track, payload),
            b"chan" => {
                parse_chan(track, payload);
                Ok(())
            }
            b"chnl" => {
                parse_chnl(track, payload);
                Ok(())
            }
            b"srat" => {
                if payload.len() >= 8
                    && self.isom
                    && track_codec_type(track) == AVMEDIA_TYPE_AUDIO
                {
                    let sample_rate = be32(payload, 4) as i32;
                    if sample_rate > 0 {
                        track.sample_rate = sample_rate;
                    }
                }
                Ok(())
            }
            b"enda" => {
                let little_endian = if payload.len() >= 2 {
                    be16(payload, 0) & 0xFF
                } else {
                    0
                };
                if little_endian == 1 {
                    set_curr_stream_little_endian(track);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// `mov_read_wave()`: QuickTime `wave` wrapper. QDM2/QDMC/SPEEX keep the
    /// whole payload as extradata; ALAC has a raw 24-byte magic-cookie
    /// fallback; everything else is parsed recursively.
    fn parse_wave(
        &self,
        data: &[u8],
        start: usize,
        end: usize,
        track: &mut Track,
    ) -> Result<(), i32> {
        let payload = &data[start..end];
        if payload.len() > (1 << 30) {
            return Err(AVERROR_INVALIDDATA);
        }
        if matches!(
            track.codec_id,
            AV_CODEC_ID_QDM2 | AV_CODEC_ID_QDMC | AV_CODEC_ID_SPEEX
        ) {
            track.extradata = payload.to_vec();
            return Ok(());
        }
        if payload.len() > 8 {
            if track.codec_id == AV_CODEC_ID_ALAC && payload.len() >= 24 {
                let buffer = be64(payload, 0);
                let atom_size = payload.len() as i64 - 8;
                let size = (buffer >> 32) as i64;
                let typ = (buffer & 0xFFFF_FFFF) as u32;
                if !(typ == u32::from_be_bytes(*b"frma") && size <= atom_size && size >= 8)
                    && track.extradata.is_empty()
                {
                    let mut ed = vec![0u8; 36];
                    ed[0..4].copy_from_slice(&36u32.to_be_bytes());
                    ed[4..8].copy_from_slice(b"alac");
                    ed[12..20].copy_from_slice(&buffer.to_be_bytes());
                    ed[20..36].copy_from_slice(&payload[8..24]);
                    track.extradata = ed;
                    return Ok(());
                }
            }
            return self.parse_sample_entry_atoms(data, start, end, track);
        }
        Ok(())
    }

    fn parse_trak(&mut self, data: &[u8], start: usize, end: usize) -> Result<(), i32> {
        let mut track = Track::default();
        track.sample_fmt = -1;
        // MOVStreamContext is zero-initialised upstream; mov_fix_index() resets
        // min_corrected_pts to -1 when it rebuilds the index.
        track.min_corrected_pts = 0;
        track.start_time = AV_NOPTS_VALUE;
        let trak_index = self.tracks.len() as i32;
        let mut covers: Vec<CoverArt> = Vec::new();
        let mut p = start;
        while p < end {
            let b = match read_box(data, p, end) {
                Some(b) => b,
                None => break,
            };
            let bend = box_end(&b).min(end);
            match &b.typ {
                b"tkhd" => {
                    let ver = data[b.start + b.header];
                    let off = if ver == 1 {
                        b.start + b.header + 20
                    } else {
                        b.start + b.header + 12
                    };
                    if off + 4 <= bend {
                        track.track_id = be32(data, off) as i64;
                    }
                    // mov_read_tkhd(): display width/height (16.16 fixed point)
                    // -> sc->width/sc->height, used for the SAR fallback.
                    let wh = if ver == 1 {
                        b.start + b.header + 88
                    } else {
                        b.start + b.header + 76
                    };
                    if wh + 8 <= bend {
                        track.tkhd_width = (be32(data, wh) >> 16) as i32;
                        track.tkhd_height = (be32(data, wh + 4) >> 16) as i32;
                    }
                }
                b"mdia" => {
                    let mut q = b.start + b.header;
                    while q < bend {
                        let mb = match read_box(data, q, bend) {
                            Some(x) => x,
                            None => break,
                        };
                        let mend = box_end(&mb).min(bend);
                        match &mb.typ {
                            b"mdhd" => {
                                let ver = data[mb.start + mb.header];
                                if ver <= 1 {
                                    // mov_metadata_creation_time(): 4 bytes of
                                    // version/flags precede the times.
                                    mov_metadata_creation_time(
                                        &mut track.metadata,
                                        data,
                                        mb.start + mb.header + 4,
                                        ver,
                                    );
                                }
                                let base = mb.start + mb.header + if ver == 1 { 20 } else { 12 };
                                if base + 8 <= mend {
                                    track.timescale = be32(data, base) as i64;
                                    track.duration = be32(data, base + 4) as i64;
                                }
                                // mov_read_mdhd: ff_mov_lang_to_iso639() sets the
                                // "language" metadata only when it succeeds.
                                let lang_off = base + if ver == 1 { 8 } else { 4 } + 4;
                                if lang_off + 2 <= mend {
                                    let lc = be16(data, lang_off);
                                    let mut language = [0u8; 4];
                                    if ff_mov_lang_to_iso639(u32::from(lc), &mut language) != 0 {
                                        let n = language.iter().position(|&c| c == 0).unwrap_or(4);
                                        let lang =
                                            std::str::from_utf8(&language[..n]).unwrap_or("");
                                        av_dict_set(
                                            &mut track.metadata,
                                            Some("language"),
                                            Some(lang),
                                            0,
                                        );
                                    }
                                }
                            }
                            b"hdlr" => {
                                if mb.start + mb.header + 12 <= mend {
                                    track.handler.copy_from_slice(
                                        &data[mb.start + mb.header + 8..mb.start + mb.header + 12],
                                    );
                                }
                                mov_read_hdlr(
                                    data,
                                    mb.start + mb.header,
                                    mend,
                                    &mut self.udta,
                                    &mut track.metadata,
                                    trak_index,
                                    self.isom,
                                );
                            }
                            b"minf" => {
                                let mut r = mb.start + mb.header;
                                while r < mend {
                                    let nb = match read_box(data, r, mend) {
                                        Some(x) => x,
                                        None => break,
                                    };
                                    let nend = box_end(&nb).min(mend);
                                    if &nb.typ == b"stbl" {
                                        let mut s = nb.start + nb.header;
                                        while s < nend {
                                            let sb = match read_box(data, s, nend) {
                                                Some(x) => x,
                                                None => break,
                                            };
                                            let send = box_end(&sb).min(nend);
                                            self.parse_stbl_box(data, &sb, send, &mut track)?;
                                            s = send;
                                        }
                                    }
                                    r = nend;
                                }
                            }
                            _ => {}
                        }
                        q = mend;
                    }
                }
                b"edts" => {
                    // mov_read_elst(): the edit list lives in trak/edts.
                    let mut q = b.start + b.header;
                    while q < bend {
                        let eb = match read_box(data, q, bend) {
                            Some(x) => x,
                            None => break,
                        };
                        let eend = box_end(&eb).min(bend);
                        if &eb.typ == b"elst" {
                            self.parse_elst(data, &eb, eend, &mut track)?;
                        }
                        q = eend;
                    }
                }
                b"udta" => {
                    // Inside a trak the stream's time base is still the
                    // avformat_new_stream() default (1/90000): mov_read_trak
                    // calls avpriv_set_pts_info() after its children.
                    let mut smpb = track_smpb(&track, AVRational::new(1, 90000));
                    parse_udta(
                        data,
                        b.start + b.header,
                        bend,
                        &mut self.udta,
                        &mut self.metadata,
                        &mut track.metadata,
                        &mut covers,
                        Some(&mut smpb),
                        &mut self.chapters,
                        trak_index,
                        self.isom,
                    )?;
                    track.initial_padding = smpb.initial_padding;
                }
                b"meta" => {
                    let mut smpb = track_smpb(&track, AVRational::new(1, 90000));
                    parse_meta(
                        data,
                        b.start + b.header,
                        bend,
                        &mut self.udta,
                        &mut self.metadata,
                        &mut track.metadata,
                        &mut covers,
                        Some(&mut smpb),
                        &mut self.chapters,
                        trak_index,
                        self.isom,
                    )?;
                    track.initial_padding = smpb.initial_padding;
                }
                _ => {}
            }
            p = bend;
        }
        if track.codec_id == AV_CODEC_ID_AAC {
            track.sample_fmt = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        }
        // mov_read_trak(): mov_build_index() (which applies mov_fix_index()
        // when an edit list is present), then mov_update_sample_durations().
        let codec_type = track_codec_type(&track);
        self.build_index_and_fix(&mut track, codec_type);
        // mov_read_header(): set the primary extradata from the stsd entry
        // referenced by the first sample when it is not entry 0.
        if !track.stsc.is_empty() && !track.stsd_extradata.is_empty() {
            let id = track.stsc[0].2;
            if id > 1 && (id as i64) <= track.stsd_count as i64 {
                let idx = (id - 1) as usize;
                track.last_stsd_index = idx;
                track.extradata = track.stsd_extradata.get(idx).cloned().unwrap_or_default();
            }
        }
        // mov_read_trak(): sample aspect ratio from `pasp` (h_spacing/v_spacing)
        // or, when absent, from the tkhd display dimensions.
        if codec_type == AVMEDIA_TYPE_VIDEO {
            let mut sar = AVRational::new(0, 1);
            if track.h_spacing != 0 && track.v_spacing != 0 {
                let (num, den, _) = av_reduce(
                    i64::from(track.h_spacing),
                    i64::from(track.v_spacing),
                    i64::from(i32::MAX),
                );
                sar = AVRational::new(num, den);
            }
            if sar.num == 0
                && track.width != 0
                && track.height != 0
                && track.tkhd_width != 0
                && track.tkhd_height != 0
                && (track.width != track.tkhd_width || track.height != track.tkhd_height)
            {
                let (num, den, _) = av_reduce(
                    i64::from(track.height) * i64::from(track.tkhd_width),
                    i64::from(track.width) * i64::from(track.tkhd_height),
                    i64::from(i32::MAX),
                );
                sar = AVRational::new(num, den);
            }
            track.sample_aspect_ratio = sar;
        }
        self.tracks.push(track);
        // mov_read_covr() creates the attached-picture stream right after the
        // stream of the trak being parsed.
        for c in covers {
            self.tracks.push(cover_track(c));
        }
        Ok(())
    }

    fn parse_stbl_box(
        &self,
        data: &[u8],
        b: &BoxHdr,
        end: usize,
        track: &mut Track,
    ) -> Result<(), i32> {
        let body = b.start + b.header + 4;
        match &b.typ {
            b"stsd" => self.parse_stsd(data, b.start + b.header, end, track)?,
            b"stts" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 8 > end {
                            break;
                        }
                        track
                            .stts
                            .push((be32(data, p) as i32, be32(data, p + 4) as i32));
                        p += 8;
                    }
                }
            }
            b"ctts" => {
                // mov_read_ctts(): entries with count <= 0 are dropped, and
                // every offset but the last two feeds mov_update_dts_shift().
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for i in 0..n {
                        if p + 8 > end {
                            break;
                        }
                        let count = be32(data, p) as i32;
                        let offset = be32(data, p + 4) as i32;
                        p += 8;
                        if i + 2 < n {
                            mov_update_dts_shift(track, offset);
                        }
                        if count <= 0 {
                            continue;
                        }
                        track.ctts.push((count, offset));
                    }
                }
            }
            b"stsc" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 12 > end {
                            break;
                        }
                        track.stsc.push((
                            be32(data, p) as i32,
                            be32(data, p + 4) as i32,
                            be32(data, p + 8) as i32,
                        ));
                        p += 12;
                    }
                }
            }
            b"stsz" => {
                if body + 8 <= end {
                    let sample_size = be32(data, body) as i32;
                    let count = be32(data, body + 4) as usize;
                    // mov_read_stsz(): do not overwrite the value computed in
                    // mov_parse_stsd_audio().
                    if track.sample_size == 0 {
                        track.sample_size = sample_size;
                    }
                    if sample_size != 0 {
                        track.stsz = vec![sample_size; count];
                    } else {
                        let mut p = body + 8;
                        for _ in 0..count {
                            if p + 4 > end {
                                break;
                            }
                            track.stsz.push(be32(data, p) as i32);
                            p += 4;
                        }
                    }
                }
            }
            b"stz2" => {
                // mov_read_stsz() compact branch: version/flags,
                // reserved(3), field_size(1), entry_count(4), packed sizes.
                if body + 8 <= end {
                    let field_size = data[body + 3] as u32;
                    let entries = be32(data, body + 4) as usize;
                    if matches!(field_size, 4 | 8 | 16 | 32) && entries > 0 {
                        let num_bytes =
                            ((entries as u64 * u64::from(field_size) + 4) >> 3) as usize;
                        let avail = (end - (body + 8)).min(num_bytes);
                        if avail >= num_bytes {
                            let buf = &data[body + 8..body + 8 + num_bytes];
                            let mut bitpos = 0usize;
                            for _ in 0..entries {
                                let mut v = 0u32;
                                for _ in 0..field_size {
                                    let bit = (buf[bitpos >> 3] >> (7 - (bitpos & 7))) & 1;
                                    v = (v << 1) | u32::from(bit);
                                    bitpos += 1;
                                }
                                track.stsz.push(v as i32);
                            }
                        }
                        // A truncated STSZ atom leaves sample_count = 0
                        // upstream (warning only).
                    }
                }
            }
            b"stco" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 4 > end {
                            break;
                        }
                        track.stco.push(be32(data, p) as i64);
                        p += 4;
                    }
                }
            }
            b"co64" => {
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 8 > end {
                            break;
                        }
                        track.stco.push(be64(data, p) as i64);
                        p += 8;
                    }
                }
            }
            b"stss" => {
                // mov_read_stss(): an empty stss sets keyframe_absent.
                track.stss_present = true;
                track.stss.clear();
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 4 > end {
                            break;
                        }
                        track.stss.push(be32(data, p) as i32);
                        p += 4;
                    }
                }
            }
            b"stps" => {
                // mov_read_stps(): partial sync samples (1-based).
                track.stps.clear();
                if body + 4 <= end {
                    let n = be32(data, body) as usize;
                    let mut p = body + 4;
                    for _ in 0..n {
                        if p + 4 > end {
                            break;
                        }
                        track.stps.push(be32(data, p) as i32);
                        p += 4;
                    }
                }
            }
            b"sdtp" => {
                // mov_read_sdtp(): version/flags then one byte per sample.
                track.sdtp.clear();
                if body <= end {
                    track.sdtp = data[body..end].to_vec();
                }
            }
            b"sbgp" => {
                // mov_read_sbgp(): `rap ` feeds the sample index directly and
                // `sync` is used by build_open_gop_key_points() for HEVC.
                if body >= 4 && body + 4 <= end {
                    let version = data[body - 4];
                    let grouping_type = &data[body..body + 4];
                    let kind = if grouping_type == b"rap " {
                        Some(false)
                    } else if grouping_type == b"sync" {
                        Some(true)
                    } else {
                        None
                    };
                    if let Some(is_sync) = kind {
                        let mut p = body + 4;
                        if version == 1 {
                            p += 4; // grouping_type_parameter
                        }
                        if p + 4 <= end {
                            let n = be32(data, p) as usize;
                            p += 4;
                            if n > 0 {
                                let mut table: Vec<(u32, u32)> = Vec::with_capacity(n);
                                let mut eof = false;
                                for _ in 0..n {
                                    if p + 8 > end {
                                        eof = true;
                                        break;
                                    }
                                    table.push((be32(data, p), be32(data, p + 4)));
                                    p += 8;
                                }
                                if is_sync {
                                    track.sync_group = table;
                                } else {
                                    track.rap_group = table;
                                }
                                if eof {
                                    return Err(AVERROR_EOF);
                                }
                            }
                        }
                    }
                }
            }
            b"sgpd" => {
                // mov_read_sgpd(): only grouping_type `sync` is consumed by
                // build_open_gop_key_points(); other grouping types are ignored
                // without touching the existing table.
                let payload = b.start + b.header;
                if payload + 8 <= end && &data[payload + 4..payload + 8] == b"sync" {
                    let version = data[payload];
                    let mut p = payload + 8;
                    let default_length = if version >= 1 {
                        if p + 4 > end {
                            return Err(AVERROR_EOF);
                        }
                        let v = be32(data, p);
                        p += 4;
                        v
                    } else {
                        0
                    };
                    if version >= 2 {
                        if p + 4 > end {
                            return Err(AVERROR_EOF);
                        }
                        p += 4; // default_group_description_index
                    }
                    if p + 4 > end {
                        return Err(AVERROR_EOF);
                    }
                    let entry_count = be32(data, p);
                    p += 4;
                    if u64::from(entry_count) > (end - payload) as u64 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut table = vec![0u8; entry_count as usize];
                    let mut eof = false;
                    for slot in &mut table {
                        let mut description_length = default_length;
                        if version >= 1 && default_length == 0 {
                            if p + 4 > end {
                                eof = true;
                                break;
                            }
                            description_length = be32(data, p);
                            p += 4;
                        }
                        if p >= end {
                            eof = true;
                            break;
                        }
                        *slot = data[p] & 0x3f;
                        p += 1;
                        description_length = description_length.wrapping_sub(1);
                        let skip = description_length as usize;
                        if skip > end - p {
                            p = end;
                        } else {
                            p += skip;
                        }
                    }
                    track.sgpd_sync = table;
                    if eof {
                        return Err(AVERROR_EOF);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// `mov_read_elst()`: parse one edit-list entry array into the track.
    fn parse_elst(
        &self,
        data: &[u8],
        b: &BoxHdr,
        end: usize,
        track: &mut Track,
    ) -> Result<(), i32> {
        if self.ignore_editlist {
            return Ok(());
        }
        let body = b.start + b.header;
        if body + 8 > end {
            return Ok(());
        }
        let version = data[body];
        let mut edit_count = be32(data, body + 4) as i64;
        let mut atom_size = (end - body - 8) as i64;
        let elst_entry_size: i64 = if version == 1 { 20 } else { 12 };
        if atom_size != edit_count * elst_entry_size {
            // Default strict_std_compliance is NORMAL: shrink to the atom.
            edit_count = atom_size / elst_entry_size;
        }
        if edit_count == 0 {
            return Ok(());
        }
        track.elst.clear();
        let mut p = body + 8;
        let mut i: i64 = 0;
        while i < edit_count && atom_size > 0 && p < end {
            let (duration, time) = if version == 1 {
                if p + 16 > end {
                    break;
                }
                let d = be64(data, p) as i64;
                let t = be64(data, p + 8) as i64;
                p += 16;
                atom_size -= 16;
                (d, t)
            } else {
                if p + 8 > end {
                    break;
                }
                let d = be32(data, p) as i64; // unsigned in C
                let t = be32(data, p + 4) as i32 as i64; // (int32_t) cast
                p += 8;
                atom_size -= 8;
                (d, t)
            };
            let rate = if p + 4 <= end {
                let r = f64::from(be32(data, p)) / 65536.0;
                p += 4;
                atom_size -= 4;
                r
            } else {
                0.0
            };
            // Strict compliance rejects a negative media time (other than
            // -1); the default NORMAL compliance only warns.
            if duration < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            track.elst.push(MovElst {
                duration,
                time,
                rate: rate as f32,
            });
            i += 1;
        }
        Ok(())
    }

    /// `mov_build_index()` followed by `build_open_gop_key_points()`,
    /// `mov_fix_index()` (when the track carries an edit list),
    /// `mov_estimate_video_delay()` and `mov_update_sample_durations()`.
    ///
    /// The "old uncompressed audio chunk demuxing" branch (stts with a single
    /// entry of duration 1, e.g. PCM in MOV/MP4) is built from the chunks
    /// here too, so edit lists apply to PCM as well.
    fn build_index_and_fix(&mut self, track: &mut Track, codec_type: i32) {
        // mov_build_index() starts with build_open_gop_key_points(); a negative
        // return aborts the index build silently (mov_build_index is void).
        if build_open_gop_key_points(track).is_err() {
            return;
        }
        let uncompressed_audio =
            codec_type == AVMEDIA_TYPE_AUDIO && track.stts.len() == 1 && track.stts[0].1 == 1;
        if uncompressed_audio {
            if !build_audio_chunk_index(track) {
                return;
            }
            // mov_merge_tts_data(MOV_MERGE_CTTS) only: PCM has no stts
            // entries in tts_data, its duration comes from the index.
            track.has_ctts = !track.ctts.is_empty();
            track.has_stts = !track.stts.is_empty();
            if !track.ctts.is_empty() {
                let sample_count = track.stsz.len();
                let mut tts = Vec::new();
                for &(count, offset) in &track.ctts {
                    for _ in 0..count {
                        if tts.len() >= sample_count {
                            break;
                        }
                        tts.push(TimeToSample {
                            count: 1,
                            offset,
                            duration: 0,
                        });
                    }
                }
                track.tts = tts;
            }
            finish_index(track, codec_type, self.movie_timescale);
            return;
        }

        let sample_count = track.stsz.len();
        if sample_count == 0 {
            return;
        }

        // mov_merge_tts_data(MOV_MERGE_CTTS | MOV_MERGE_STTS): expand the
        // run-length tables to one entry per sample.
        let mut tts = vec![TimeToSample::default(); sample_count];
        let mut idx = 0usize;
        for &(count, offset) in &track.ctts {
            for _ in 0..count {
                if idx >= sample_count {
                    break;
                }
                tts[idx].offset = offset;
                tts[idx].count = 1;
                idx += 1;
            }
        }
        let tts_count = idx;
        let mut idx = 0usize;
        for &(count, duration) in &track.stts {
            for _ in 0..count {
                if idx >= sample_count {
                    break;
                }
                tts[idx].duration = duration as u32;
                tts[idx].count = 1;
                idx += 1;
            }
        }
        let tts_count = tts_count.max(idx);
        track.has_ctts = !track.ctts.is_empty();
        track.has_stts = !track.stts.is_empty();
        if tts_count == 0 {
            return;
        }
        // The merged table stays on the stream even when the index build
        // bails out early (upstream assigned it before the chunk loop).
        track.tts = tts.clone();

        let keyframe_absent = track.stss_present && track.stss.is_empty();
        let key_off = i32::from(
            (!track.stss.is_empty() && track.stss[0] > 0)
                || (!track.stps.is_empty() && track.stps[0] > 0),
        );
        let mut stss_index = 0usize;
        let mut stps_index = 0usize;
        let mut rap_group_index = 0usize;
        let mut rap_group_sample = 0u32;
        let rap_group_present = !track.rap_group.is_empty();
        let mut distance = 0i32;
        let mut current_sample = 0usize;
        let mut current_dts = 0i64.wrapping_sub(track.dts_shift as i64);
        let mut stts_index = 0usize;
        let mut stts_sample = 0u32;
        let mut stsc_index = 0usize;
        let mut stream_size: u64 = 0;

        for i in 0..track.stco.len() {
            let mut current_offset = track.stco[i];
            while stsc_index + 1 < track.stsc.len()
                && (i as i32 + 1) == track.stsc[stsc_index + 1].0
            {
                stsc_index += 1;
            }
            let chunk_samples = track.stsc.get(stsc_index).map_or(0, |e| e.1);
            for j in 0..chunk_samples {
                if current_sample >= sample_count {
                    // "wrong sample count": keep the partial index.
                    return;
                }
                let mut keyframe = false;
                if !keyframe_absent
                    && (track.stss.is_empty()
                        || (current_sample as i32 + key_off) == track.stss[stss_index])
                {
                    keyframe = true;
                    if stss_index + 1 < track.stss.len() {
                        stss_index += 1;
                    }
                } else if !track.stps.is_empty()
                    && (current_sample as i32 + key_off) == track.stps[stps_index]
                {
                    keyframe = true;
                    if stps_index + 1 < track.stps.len() {
                        stps_index += 1;
                    }
                }
                if rap_group_present && rap_group_index < track.rap_group.len() {
                    if track.rap_group[rap_group_index].1 > 0 {
                        keyframe = true;
                    }
                    rap_group_sample += 1;
                    if rap_group_sample == track.rap_group[rap_group_index].0 {
                        rap_group_sample = 0;
                        rap_group_index += 1;
                    }
                }
                if keyframe_absent
                    && track.stps.is_empty()
                    && !rap_group_present
                    && (codec_type == AVMEDIA_TYPE_AUDIO || (i == 0 && j == 0))
                {
                    keyframe = true;
                }
                if keyframe {
                    distance = 0;
                }
                let sample_size = track.stsz[current_sample];
                if sample_size > 0x3FFF_FFFF {
                    return;
                }
                if current_offset > i64::MAX - i64::from(sample_size) {
                    return;
                }
                if track.pseudo_stream_id == -1
                    || track
                        .stsc
                        .get(stsc_index)
                        .map_or(1, |e| e.2.wrapping_sub(1))
                        == track.pseudo_stream_id
                {
                    track.index.push(IndexEntry {
                        pos: current_offset,
                        timestamp: current_dts,
                        size: sample_size,
                        min_distance: distance,
                        flags: if keyframe { AVINDEX_KEYFRAME } else { 0 },
                    });
                }
                current_offset += i64::from(sample_size);
                stream_size += sample_size as u64;
                let dur = tts.get(stts_index).map_or(0, |t| t.duration) as i64;
                if current_dts > i64::MAX - dur {
                    return;
                }
                current_dts += dur;
                distance += 1;
                stts_sample += 1;
                current_sample += 1;
                if stts_index + 1 < tts.len() && stts_sample == tts[stts_index].count {
                    stts_sample = 0;
                    stts_index += 1;
                }
            }
        }
        track.tts = tts;
        if track.duration > 0 {
            let time_scale = if track.timescale > 0 {
                track.timescale
            } else {
                1
            };
            let br = (stream_size as i128) * 8 * (time_scale as i128) / (track.duration as i128);
            track.bit_rate = br as i64;
        }

        finish_index(track, codec_type, self.movie_timescale);
    }

    fn next_sample(&mut self, ti: usize, finalize: bool) -> Option<AVPacket> {
        let track = self.tracks[ti].clone();
        let (mut sample_index, mut chunk_index, mut sample_in_chunk) = {
            let c = &self.cursors[ti];
            (c.sample_index, c.chunk_index, c.sample_in_chunk)
        };
        if sample_index >= track.stsz.len() {
            return None;
        }
        if sample_in_chunk == 0 && chunk_index >= track.stco.len() {
            return None;
        }
        let spc = samples_per_chunk(&track, chunk_index);
        if spc == 0 {
            return None;
        }
        let sz = track.stsz[sample_index] as usize;
        let chunk_first_sample = {
            let mut s = 0usize;
            for c in 0..chunk_index {
                s += samples_per_chunk(&track, c);
            }
            s
        };
        let mut abs_off = track.stco[chunk_index] as usize;
        for i in chunk_first_sample..sample_index {
            abs_off += track.stsz[i] as usize;
        }
        if abs_off + sz > self.data.len() {
            return None;
        }
        let payload = self.data[abs_off..abs_off + sz].to_vec();
        let (dts, dur) = dts_for_sample(&track, sample_index);
        let cto = ctts_offset_for(&track, sample_index);
        let mut pkt = AVPacket::new(&payload);
        pkt.stream_index = ti as i32;
        pkt.dts = dts;
        pkt.pts = dts + cto as i64;
        pkt.duration = dur as i64;
        pkt.pos = abs_off as i64;
        pkt.time_base = stream_tb(&track);
        pkt.flags = if track.stss.is_empty() || track.stss.contains(&((sample_index + 1) as i32)) {
            rustmpeg_util::pkt_flag::KEY
        } else {
            0
        };
        sample_index += 1;
        sample_in_chunk += 1;
        if sample_in_chunk >= spc {
            sample_in_chunk = 0;
            chunk_index += 1;
        }
        self.cursors[ti].sample_index = sample_index;
        self.cursors[ti].chunk_index = chunk_index;
        self.cursors[ti].sample_in_chunk = sample_in_chunk;
        if finalize {
            mov_finalize_extra_data(&mut self.tracks[ti], &mut pkt);
        }
        Some(pkt)
    }

    /// `mov_finalize_packet()` for an index-based track, plus the
    /// `AV_PKT_DATA_SKIP_SAMPLES` side data that `libavformat/demux.c` derives
    /// from `skip_samples` / `first_discard_sample` / `last_discard_sample`.
    fn take_index_packet(&mut self, ti: usize) -> Option<AVPacket> {
        let sample = *self.tracks[ti].index.get(self.tracks[ti].current_sample)?;
        let pos = sample.pos;
        let size = sample.size as usize;
        if pos < 0 || (pos as usize).checked_add(size)? > self.data.len() {
            return None;
        }
        let payload = self.data[pos as usize..pos as usize + size].to_vec();
        let codec_type = track_codec_type(&self.tracks[ti]);
        let sample_rate = self.tracks[ti].sample_rate.max(1);
        let tb = stream_tb(&self.tracks[ti]);
        let sr_tb = AVRational::new(1, sample_rate);

        let mut pkt = AVPacket::new(&payload);
        pkt.stream_index = ti as i32;
        pkt.dts = sample.timestamp;
        pkt.time_base = tb;
        if sample.flags & AVINDEX_DISCARD_FRAME != 0 {
            pkt.flags |= rustmpeg_util::pkt_flag::DISCARD;
        }

        let track = &mut self.tracks[ti];
        track.current_sample += 1;
        if track.has_stts && track.tts_index < track.tts.len() {
            pkt.duration = i64::from(track.tts[track.tts_index].duration);
        }
        if track.has_ctts && track.tts_index < track.tts.len() {
            pkt.pts = av_sat_add64(
                pkt.dts,
                av_sat_add64(
                    i64::from(track.dts_shift),
                    i64::from(track.tts[track.tts_index].offset),
                ),
            );
        } else {
            if pkt.duration == 0 {
                let next_dts = if track.current_sample < track.index.len() {
                    track.index[track.current_sample].timestamp
                } else {
                    track.duration
                };
                if next_dts >= pkt.dts {
                    pkt.duration = next_dts - pkt.dts;
                }
            }
            pkt.pts = pkt.dts;
        }
        // libavformat/demux.c compute_pkt_fields(): a still-zero audio
        // duration is derived from the packet size (compute_frame_duration ->
        // av_get_audio_frame_duration2), e.g. the last PCM packet of an edit.
        if pkt.duration == 0 && codec_type == AVMEDIA_TYPE_AUDIO {
            let dur = audio_duration_from_size(track, size);
            if dur > 0 {
                pkt.duration = dur;
            }
        }

        // mov_finalize_packet(): sdtp sample dependency: is_depended_on == NO
        // marks the packet disposable.
        if !track.sdtp.is_empty() && track.current_sample as usize <= track.sdtp.len() {
            let sample_flags = track.sdtp[track.current_sample as usize - 1];
            let sample_is_depended_on = (sample_flags >> 2) & 0x3;
            if sample_is_depended_on == 2 {
                pkt.flags |= rustmpeg_util::pkt_flag::DISPOSABLE;
            }
        }

        // mov_finalize_packet(): audio tail bookkeeping for the discard
        // padding computed in libavformat/demux.c. The local `duration` is
        // never written back to pkt->duration upstream either.
        if codec_type == AVMEDIA_TYPE_AUDIO && track.current_sample >= track.index.len() {
            let pts = av_rescale_q(pkt.pts, tb, sr_tb);
            let total = av_rescale_q(track.duration, tb, sr_tb);
            let mut duration = pkt.duration;
            if track.duration < pkt.pts {
                duration = 0;
            } else {
                duration = duration.min(track.duration - pkt.pts);
            }
            duration = av_rescale_q(duration, tb, sr_tb);
            if track.first_discard_sample == 0 {
                track.first_discard_sample = av_sat_add64(pts, duration);
            }
            if track.last_discard_sample == 0 {
                track.last_discard_sample = total;
            }
        }

        // Update the tts context for the next sample.
        if track.tts_index < track.tts.len() {
            track.tts_sample += 1;
            if track.tts[track.tts_index].count == track.tts_sample {
                track.tts_index += 1;
                track.tts_sample = 0;
            }
        }

        if sample.flags & AVINDEX_KEYFRAME != 0 {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        pkt.pos = sample.pos;

        mov_finalize_extra_data(track, &mut pkt);

        // libavformat/demux.c: turn the mov.c skip/discard bookkeeping into
        // AV_PKT_DATA_SKIP_SAMPLES (10 bytes: u32 skip, u32 discard, 2 zero).
        let mut discard_padding = 0i64;
        if track.first_discard_sample != 0 && pkt.pts != AV_NOPTS_VALUE {
            let sample_n = av_rescale_q(pkt.pts, tb, sr_tb);
            // AVCodecParameters.frame_size is not parsed by this demuxer.
            let frame_size = 0i64;
            let duration = frame_size.max(av_rescale_q(pkt.duration, tb, sr_tb));
            let end_sample = av_sat_add64(sample_n, duration);
            if duration > 0
                && end_sample >= track.first_discard_sample
                && sample_n < track.last_discard_sample
            {
                discard_padding = (end_sample - track.first_discard_sample).min(duration);
            }
        }
        track.skip_samples = track.skip_samples.max(0);
        if track.skip_samples != 0 || discard_padding != 0 {
            let mut sd = Vec::with_capacity(10);
            sd.extend_from_slice(&(track.skip_samples as u32).to_le_bytes());
            sd.extend_from_slice(&(discard_padding as u32).to_le_bytes());
            sd.push(0);
            sd.push(0);
            pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES, sd));
            track.skip_samples = 0;
        }
        Some(pkt)
    }
}

/// `mov_finalize_packet()`'s multiple-stsd handling + `mov_change_extradata()`:
/// when the sample's chunk references a different stsd entry than the last
/// one, attach its extradata as `AV_PKT_DATA_NEW_EXTRADATA`, then advance the
/// stsc cursor for the next sample.
fn mov_finalize_extra_data(track: &mut Track, pkt: &mut AVPacket) {
    if track.stsc.is_empty() || track.stsc_index >= track.stsc.len() {
        return;
    }
    let id = track.stsc[track.stsc_index].2;
    if id > 0
        && (id as i64 - 1) < track.stsd_count as i64
        && (id - 1) as usize != track.last_stsd_index
    {
        let idx = (id - 1) as usize;
        track.last_stsd_index = idx;
        if let Some(extra) = track.stsd_extradata.get(idx) {
            if !extra.is_empty() {
                pkt.side_data
                    .push((AV_PKT_DATA_NEW_EXTRADATA, extra.clone()));
            }
        }
    }

    track.stsc_sample = track.stsc_sample.wrapping_add(1);
    if track.stsc_index + 1 < track.stsc.len() {
        // mov_get_stsc_samples() for a non-last stsc entry:
        // count * (next.first - first).
        let chunks = track.stsc[track.stsc_index + 1]
            .0
            .wrapping_sub(track.stsc[track.stsc_index].0);
        let chunk_samples =
            u64::from(track.stsc[track.stsc_index].1 as u32) * u64::from(chunks as u32);
        if chunk_samples == u64::from(track.stsc_sample) {
            track.stsc_index += 1;
            track.stsc_sample = 0;
        }
    }
}

fn stream_tb(track: &Track) -> AVRational {
    if track.timescale > 0 {
        AVRational::new(1, track.timescale as i32)
    } else {
        AVRational::new(1, 1000)
    }
}

fn samples_per_chunk(track: &Track, chunk_idx: usize) -> usize {
    let mut spc = 0usize;
    for &(first, per, _) in &track.stsc {
        if (first as usize) <= chunk_idx + 1 {
            spc = per as usize;
        } else {
            break;
        }
    }
    spc
}

/// `mov_get_stsc_samples()`: number of samples covered by one `stsc` entry.
fn mov_get_stsc_samples(track: &Track, index: usize) -> i64 {
    let Some(&(first, count, _id)) = track.stsc.get(index) else {
        return 0;
    };
    let chunk_count: i64 = if index + 1 < track.stsc.len() {
        i64::from(track.stsc[index + 1].0).wrapping_sub(i64::from(first))
    } else {
        (track.stco.len() as i64).wrapping_sub(i64::from(first) - 1)
    };
    i64::from(count).wrapping_mul(chunk_count)
}

/// `mov_current_sample_set()` for the legacy cursor path: position the
/// `stsz`/`stsc`/`stco` cursor on `sample`.
fn set_cursor_for_sample(track: &Track, cursor: &mut Cursor, sample: usize) {
    cursor.sample_index = sample;
    let mut acc = 0usize;
    for c in 0..track.stco.len() {
        let spc = samples_per_chunk(track, c);
        if spc == 0 {
            break;
        }
        if sample < acc + spc {
            cursor.chunk_index = c;
            cursor.sample_in_chunk = sample - acc;
            return;
        }
        acc += spc;
    }
    cursor.chunk_index = track.stco.len();
    cursor.sample_in_chunk = 0;
}

/// `mov_get_skip_samples()`: audio skip samples for a seek position.
fn mov_get_skip_samples(track: &Track, sample: usize) -> i64 {
    if track_codec_type(track) != AVMEDIA_TYPE_AUDIO {
        return 0;
    }
    if track.index.is_empty() || sample >= track.index.len() {
        return 0;
    }
    let first_ts = track.index[0].timestamp;
    let ts = track.index[sample].timestamp;
    let off = av_rescale_q(
        ts - first_ts,
        stream_tb(track),
        AVRational::new(1, track.sample_rate.max(1)),
    );
    (i64::from(track.initial_padding) - off).max(0)
}

/// The `mov_find_next_sample()` selection used by the
/// `seek_streams_individually == 0` path of `mov_read_seek()`.
fn find_next_sample_index(tracks: &[Track]) -> Option<usize> {
    const TIME_BASE: i64 = 1_000_000;
    let mut best: Option<(usize, i64, i64)> = None;
    for (i, t) in tracks.iter().enumerate() {
        if t.current_sample >= t.index.len() {
            continue;
        }
        let e = &t.index[t.current_sample];
        let ts = if t.timescale > 0 { t.timescale } else { 1 };
        let dts = av_rescale(e.timestamp, TIME_BASE, ts);
        match best {
            None => best = Some((i, dts, e.pos)),
            Some((_, best_dts, best_pos)) => {
                let dtsdiff = if best_dts > dts {
                    (best_dts as u64).wrapping_sub(dts as u64)
                } else {
                    (dts as u64).wrapping_sub(best_dts as u64)
                };
                if (dtsdiff <= TIME_BASE as u64 && e.pos < best_pos)
                    || (dtsdiff > TIME_BASE as u64 && dts < best_dts)
                {
                    best = Some((i, dts, e.pos));
                }
            }
        }
    }
    best.map(|(i, _, _)| i)
}

/// `av_find_default_stream_index()` over the local stream list.
fn default_stream_index(ctx: &AVFormatContext) -> i32 {
    if ctx.streams.is_empty() {
        return -1;
    }
    let mut best_stream: i32 = 0;
    let mut best_score: i32 = i32::MIN;
    for (i, st) in ctx.streams.iter().enumerate() {
        let mut score = 0i32;
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            if st.disposition & rustmpeg_format_core::context::disposition::ATTACHED_PIC != 0 {
                score -= 400;
            }
            if st.codecpar.width != 0 && st.codecpar.height != 0 {
                score += 50;
            }
            score += 25;
        }
        if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.codecpar.sample_rate != 0 {
            score += 50;
        }
        if st.codec_info_nb_frames != 0 {
            score += 12;
        }
        if st.discard != rustmpeg_format_core::context::discard::ALL {
            score += 200;
        }
        if score > best_score {
            best_score = score;
            best_stream = i as i32;
        }
    }
    best_stream
}

/// `mov_seek_stream()` for a single track: find the key sample to start at
/// (respecting HEVC open-GOP CRA key points) and reset the per-track read
/// cursors. Returns the chosen sample index.
fn seek_track_stream(track: &mut Track, timestamp_in: i64, flags: i32) -> Result<i64, i32> {
    // mov_seek_fragment(): fragmented MP4 reading is not modelled here.
    let mut timestamp = timestamp_in
        .wrapping_sub(track.min_corrected_pts)
        .wrapping_sub(i64::from(track.dts_shift));
    let sample: i64 = loop {
        let mut sample = ff_index_search_timestamp(&track.index, timestamp, flags);
        if sample < 0 && !track.index.is_empty() && timestamp < track.index[0].timestamp {
            sample = 0;
        }
        if sample < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if sample == 0 || can_seek_to_key_sample(track, sample, timestamp) {
            break sample;
        }
        let next_ts = timestamp.wrapping_sub(i64::from(track.min_sample_duration.max(1)));
        let requested_sample = ff_index_search_timestamp(&track.index, next_ts, flags);
        if requested_sample < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if sample != requested_sample && !can_seek_to_key_sample(track, requested_sample, next_ts) {
            break sample;
        }
        timestamp = next_ts;
    };

    track.current_sample = sample as usize;
    if !track.tts.is_empty() {
        let mut time_sample: i64 = 0;
        for (i, t) in track.tts.iter().enumerate() {
            let next = time_sample + i64::from(t.count);
            if next > sample {
                track.tts_index = i;
                track.tts_sample = (sample - time_sample) as u32;
                break;
            }
            time_sample = next;
        }
    }
    if !track.stco.is_empty() && !track.stsc.is_empty() {
        let mut time_sample: i64 = 0;
        for i in 0..track.stsc.len() {
            let next = time_sample + mov_get_stsc_samples(track, i);
            if next > sample {
                track.stsc_index = i;
                track.stsc_sample = (sample - time_sample) as u32;
                break;
            }
            time_sample = next;
        }
    }
    Ok(sample)
}

/// `libavformat/demux.c` `compute_frame_duration()` for audio: derive a
/// packet's duration in stream ticks from its byte size via the ported
/// `av_get_audio_frame_duration2()`.
fn audio_duration_from_size(track: &Track, size: usize) -> i64 {
    let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::default();
    par.codec_id = track.codec_id;
    par.codec_tag = track.codec_tag;
    par.sample_rate = track.sample_rate;
    par.ch_layout = track.ch_layout.unwrap_or(ChannelLayout {
        mask: 0,
        nb_channels: track.channels,
    });
    par.bits_per_coded_sample = track.bits_per_coded_sample;
    par.bit_rate = track.bit_rate;
    let frame_size = rustmpeg_codec_core::utils::av_get_audio_frame_duration2(&par, size as i32);
    if frame_size <= 0 || track.sample_rate <= 0 {
        return 0;
    }
    let tb = stream_tb(track);
    av_rescale_rnd(
        1,
        i64::from(frame_size).saturating_mul(i64::from(tb.den)),
        i64::from(track.sample_rate).saturating_mul(i64::from(tb.num)),
        AvRounding::Down,
    )
}

/// `av_get_bits_per_sample()` subset covering the PCM codec ids that
/// mov_parse_stsd_audio() consults to derive `sc->sample_size`.
fn av_get_bits_per_sample_local(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_S8_PLANAR
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_SGA => 8,
        AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_S16BE_PLANAR
        | AV_CODEC_ID_PCM_U16LE
        | AV_CODEC_ID_PCM_U16BE => 16,
        AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S24LE_PLANAR
        | AV_CODEC_ID_PCM_U24LE
        | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_S24DAUD => 24,
        AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S32LE_PLANAR
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F16LE
        | AV_CODEC_ID_PCM_F24LE => 32,
        AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_S64LE
        | AV_CODEC_ID_PCM_S64BE => 64,
        _ => 0,
    }
}

/// The media type mov.c derives from `hdlr`/sample entries.
fn track_codec_type(track: &Track) -> i32 {
    if track.handler == *b"vide" || is_video_tag(&track.codec_tag.to_be_bytes()) {
        AVMEDIA_TYPE_VIDEO
    } else if track.handler == *b"soun"
        || matches!(track.codec_id, AV_CODEC_ID_AAC | AV_CODEC_ID_PCM_S16LE)
    {
        AVMEDIA_TYPE_AUDIO
    } else {
        AVMEDIA_TYPE_DATA
    }
}

/// `mov_update_dts_shift()`.
fn mov_update_dts_shift(track: &mut Track, duration: i32) {
    if duration < 0 {
        let duration = if duration == i32::MIN {
            i32::MAX
        } else {
            -duration
        };
        track.dts_shift = track.dts_shift.max(duration);
    }
}

/// `ff_index_search_timestamp()` (libavformat/seek.c).
fn ff_index_search_timestamp(entries: &[IndexEntry], wanted_timestamp: i64, flags: i32) -> i64 {
    let nb_entries = entries.len() as i64;
    let mut a: i64 = -1;
    let mut b: i64 = nb_entries;

    // Optimize appending index entries at the end.
    if b != 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
        a = b - 1;
    }

    while b - a > 1 {
        let mut m = (a + b) >> 1;

        // Search for the next non-discarded packet.
        while (entries[m as usize].flags & AVINDEX_DISCARD_FRAME) != 0
            && m < b
            && m < nb_entries - 1
        {
            m += 1;
            if m == b && entries[m as usize].timestamp >= wanted_timestamp {
                m = b - 1;
                break;
            }
        }

        let timestamp = entries[m as usize].timestamp;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let mut m = if flags & AVSEEK_FLAG_BACKWARD != 0 {
        a
    } else {
        b
    };

    if flags & AVSEEK_FLAG_ANY == 0 {
        while m >= 0 && m < nb_entries && (entries[m as usize].flags & AVINDEX_KEYFRAME) == 0 {
            m += if flags & AVSEEK_FLAG_BACKWARD != 0 {
                -1
            } else {
                1
            };
        }
    }

    if m == nb_entries {
        return -1;
    }
    m
}

/// `find_prev_closest_index()`: return `(index, tts_index, tts_sample)`.
fn find_prev_closest_index(
    e_old: &[IndexEntry],
    tts_data: &[TimeToSample],
    timestamp_pts: i64,
    flag: i32,
    dts_shift: i32,
    has_ctts: bool,
) -> Option<(i64, i64, i64)> {
    let mut timestamp_pts = timestamp_pts;
    // Index timestamps are DTS; decrement the searched PTS by dts_shift.
    if dts_shift > 0 {
        timestamp_pts -= i64::from(dts_shift);
    }

    let mut index = ff_index_search_timestamp(e_old, timestamp_pts, flag | AVSEEK_FLAG_BACKWARD);

    // Keep going backwards until the timestamp is the same.
    if index >= 0 {
        let mut i = index;
        while i > 0 && e_old[i as usize].timestamp == e_old[(i - 1) as usize].timestamp {
            if (flag & AVSEEK_FLAG_ANY) != 0
                || (e_old[(i - 1) as usize].flags & AVINDEX_KEYFRAME) != 0
            {
                index = i - 1;
            }
            i -= 1;
        }
    }

    // Refine the search over PTS (index timestamp + ctts offset).
    let mut tts_index: i64 = 0;
    let mut tts_sample: i64 = 0;
    if has_ctts && !tts_data.is_empty() && index >= 0 {
        tts_index = index.min(tts_data.len() as i64);
        tts_sample = 0;
        while index >= 0 && tts_index >= 0 && tts_index < tts_data.len() as i64 {
            if e_old[index as usize]
                .timestamp
                .wrapping_add(i64::from(tts_data[tts_index as usize].offset))
                <= timestamp_pts
                && (e_old[index as usize].flags & AVINDEX_KEYFRAME) != 0
            {
                break;
            }
            index -= 1;
            if tts_sample == 0 {
                tts_index -= 1;
                if tts_index >= 0 {
                    tts_sample = i64::from(tts_data[tts_index as usize].count) - 1;
                }
            } else {
                tts_sample -= 1;
            }
        }
    }

    if index >= 0 {
        Some((index, tts_index, tts_sample))
    } else {
        None
    }
}

/// `fix_index_entry_timestamps()`: rewrite timestamps of the last
/// `frame_duration_buffer.len()` entries ending at `end_index`.
fn fix_index_entry_timestamps(
    index: &mut [IndexEntry],
    mut end_ts: i64,
    frame_duration_buffer: &[i64],
) {
    let end_index = index.len();
    for i in 0..frame_duration_buffer.len() {
        end_ts = end_ts.wrapping_sub(frame_duration_buffer[frame_duration_buffer.len() - 1 - i]);
        if let Some(e) = index.get_mut(end_index.wrapping_sub(1 + i)) {
            e.timestamp = end_ts;
        }
    }
}

/// `mov_build_index()`'s "old uncompressed audio chunk demuxing" branch:
/// builds one index entry per chunk slice (up to 1024 samples) for PCM tracks
/// whose stts is a single entry with duration 1.
fn build_audio_chunk_index(track: &mut Track) -> bool {
    if track.stco.is_empty() || !track.tts.is_empty() || track.stsc.is_empty() {
        return false;
    }
    let stsc_count = track.stsc.len();
    let mut total: u32 = 0;
    for i in 0..stsc_count {
        let chunk_samples = track.stsc[i].1 as u32;
        if i != stsc_count - 1
            && track.samples_per_frame != 0
            && chunk_samples % track.samples_per_frame as u32 != 0
        {
            return false;
        }
        let count: u32 = if track.samples_per_frame >= 160 {
            chunk_samples / track.samples_per_frame as u32
        } else if track.samples_per_frame > 1 {
            let samples = (1024 / track.samples_per_frame as u32) * track.samples_per_frame as u32;
            (chunk_samples + samples - 1) / samples
        } else {
            (chunk_samples + 1023) / 1024
        };
        let chunk_count: u32 = if i + 1 < stsc_count {
            track.stsc[i + 1].0.wrapping_sub(track.stsc[i].0) as u32
        } else {
            (track.stco.len() as u32).wrapping_sub(track.stsc[i].0 as u32 - 1)
        };
        total = total.wrapping_add(chunk_count.wrapping_mul(count));
    }

    let mut current_dts = 0i64;
    let mut stsc_index = 0usize;
    for i in 0..track.stco.len() {
        let mut current_offset = track.stco[i];
        if stsc_index + 1 < stsc_count && (i as i32 + 1) == track.stsc[stsc_index + 1].0 {
            stsc_index += 1;
        }
        let mut chunk_samples = track.stsc[stsc_index].1 as u32;
        while chunk_samples > 0 {
            if track.samples_per_frame > 1 && track.bytes_per_frame == 0 {
                return false;
            }
            let samples: u32;
            let size: u32;
            if track.samples_per_frame >= 160 {
                samples = track.samples_per_frame as u32;
                size = track.bytes_per_frame as u32;
            } else if track.samples_per_frame > 1 {
                let maxs = (1024 / track.samples_per_frame as u32) * track.samples_per_frame as u32;
                samples = maxs.min(chunk_samples);
                size = (samples / track.samples_per_frame as u32)
                    .wrapping_mul(track.bytes_per_frame as u32);
            } else {
                samples = 1024.min(chunk_samples);
                size = samples.wrapping_mul(track.sample_size as u32);
            }
            if track.index.len() as u64 >= u64::from(total) {
                return false;
            }
            if size > 0x3FFF_FFFF {
                return false;
            }
            track.index.push(IndexEntry {
                pos: current_offset,
                timestamp: current_dts,
                size: size as i32,
                min_distance: 0,
                flags: AVINDEX_KEYFRAME,
            });
            current_offset = current_offset.wrapping_add(i64::from(size));
            if current_dts > i64::MAX - i64::from(samples) {
                return false;
            }
            current_dts += i64::from(samples);
            chunk_samples -= samples;
        }
    }
    true
}

/// The tail of `mov_build_index()` plus `mov_update_sample_durations()`
/// (called from `mov_read_trak()` right after `mov_build_index()`).
fn finish_index(track: &mut Track, codec_type: i32, movie_timescale: i64) {
    if !track.elst.is_empty() {
        mov_fix_index(track, movie_timescale, codec_type);
        // Even an empty rebuilt index is authoritative (an edit list with
        // only empty entries drops every sample upstream).
        track.index_ready = true;
    }

    // Update start time of the stream (mov_build_index tail).
    if track.start_time == AV_NOPTS_VALUE
        && codec_type == AVMEDIA_TYPE_VIDEO
        && !track.index.is_empty()
    {
        track.start_time = av_sat_add64(track.index[0].timestamp, i64::from(track.dts_shift));
        if let Some(t) = track.tts.first() {
            track.start_time = av_sat_add64(track.start_time, i64::from(t.offset));
        }
    }

    mov_estimate_video_delay(track);
    mov_update_sample_durations(track, codec_type);
}

/// `MAX_REORDER_DELAY` (libavformat/mov.c).
const MAX_REORDER_DELAY: usize = 16;

/// `mov_estimate_video_delay()`: compute the H.264 reorder depth
/// (`AVCodecParameters.video_delay`) from the index DTS and the merged CTTS
/// offsets using the upstream circular-buffer swap count.
fn mov_estimate_video_delay(track: &mut Track) {
    if track.video_delay > 0 || track.ctts.is_empty() || track.codec_id != AV_CODEC_ID_H264 {
        return;
    }
    track.video_delay = 0;
    let mut pts_buf = [i64::MIN; MAX_REORDER_DELAY + 1];
    let mut buf_start = 0usize;
    let mut ctts_ind = 0usize;
    let mut ctts_sample = 0u32;
    for ind in 0..track.index.len() {
        if ctts_ind >= track.tts.len() {
            break;
        }
        let j = buf_start;
        buf_start += 1;
        if buf_start == MAX_REORDER_DELAY + 1 {
            buf_start = 0;
        }
        pts_buf[j] = track.index[ind]
            .timestamp
            .wrapping_add(i64::from(track.tts[ctts_ind].offset));
        let mut num_swaps = 0i32;
        let mut jj = j;
        while jj != buf_start {
            let r = if jj == 0 { MAX_REORDER_DELAY } else { jj - 1 };
            if pts_buf[jj] < pts_buf[r] {
                pts_buf.swap(jj, r);
                num_swaps += 1;
            } else {
                break;
            }
            jj = r;
        }
        track.video_delay = track.video_delay.max(num_swaps);
        ctts_sample += 1;
        if ctts_sample == track.tts[ctts_ind].count {
            ctts_ind += 1;
            ctts_sample = 0;
        }
    }
}

/// `HEVC_NAL_CRA_NUT` (Clean Random Access).
const HEVC_NAL_CRA_NUT: u8 = 21;

/// `get_sgpd_sync_index()`: 1-based index of the `sgpd` sync entry whose NAL
/// unit type matches, or 0.
fn get_sgpd_sync_index(track: &Track, nal_unit_type: u8) -> u32 {
    for (i, &v) in track.sgpd_sync.iter().enumerate() {
        if v == nal_unit_type {
            return i as u32 + 1;
        }
    }
    0
}

/// `build_open_gop_key_points()`: for HEVC with a `sbgp`/`sync` table, record
/// the CTTS offsets and the 0-based sample ids that are CRA (open-GOP) key
/// samples, plus the smallest `stts` duration.
fn build_open_gop_key_points(track: &mut Track) -> Result<(), i32> {
    if track.codec_id != AV_CODEC_ID_HEVC || track.sync_group.is_empty() {
        return Ok(());
    }

    // Build an unrolled index of the samples (CTTS offsets).
    let mut sample_offsets_count: i32 = 0;
    for &(count, _offset) in &track.ctts {
        if count > i32::MAX - sample_offsets_count {
            return Err(averror(12));
        }
        sample_offsets_count += count;
    }
    let mut sample_offsets: Vec<i32> = Vec::with_capacity(sample_offsets_count as usize);
    for &(count, offset) in &track.ctts {
        for _ in 0..count {
            sample_offsets.push(offset);
        }
    }
    track.sample_offsets = sample_offsets;

    // The following HEVC NAL type reveals the use of open GOP sync points
    // (BLA types may also be concerned upstream).
    let cra_index = get_sgpd_sync_index(track, HEVC_NAL_CRA_NUT);
    if cra_index == 0 {
        return Ok(());
    }

    // Build a list of open-GOP key samples.
    let mut open_key_samples_count: i32 = 0;
    for &(count, index) in &track.sync_group {
        if index == cra_index {
            if count > (i32::MAX - open_key_samples_count) as u32 {
                return Err(averror(12));
            }
            open_key_samples_count += count as i32;
        }
    }
    let mut open_key_samples = Vec::with_capacity(open_key_samples_count as usize);
    let mut sample_id: i32 = 0;
    for &(count, index) in &track.sync_group {
        if index == cra_index {
            for _ in 0..count {
                open_key_samples.push(sample_id);
            }
        }
        if count > (i32::MAX - sample_id) as u32 {
            return Err(AVERROR_PATCHWELCOME);
        }
        sample_id += count as i32;
    }
    track.open_key_samples = open_key_samples;

    // Identify the minimal time step between samples.
    let mut min_sample_duration = u32::MAX;
    for &(_count, duration) in &track.stts {
        min_sample_duration = min_sample_duration.min(duration as u32);
    }
    track.min_sample_duration = min_sample_duration;
    Ok(())
}

/// `is_open_key_sample()`: linear scan of the monotonically increasing list.
fn is_open_key_sample(track: &Track, sample: i32) -> bool {
    for &oks in &track.open_key_samples {
        if oks == sample {
            return true;
        }
        if oks > sample {
            break;
        }
    }
    false
}

/// `can_seek_to_key_sample()`: a CRA key sample whose PTS is after the
/// requested timestamp is not a valid random access point.
fn can_seek_to_key_sample(track: &Track, sample: i64, requested_pts: i64) -> bool {
    if track.codec_id != AV_CODEC_ID_HEVC {
        return true;
    }
    if sample < 0 || sample as usize >= track.sample_offsets.len() {
        return true;
    }
    let key_sample_dts = track.index.get(sample as usize).map_or(0, |e| e.timestamp);
    let key_sample_pts = key_sample_dts
        .wrapping_add(i64::from(track.sample_offsets[sample as usize]))
        .wrapping_add(i64::from(track.dts_shift));
    if is_open_key_sample(track, sample as i32) && key_sample_pts > requested_pts {
        return false;
    }
    true
}

/// `mov_update_sample_durations()`: for VFR video with composition offsets,
/// derive each sample's duration from adjacent presentation timestamps and
/// store them one-per-sample in `tts_data`.
fn mov_update_sample_durations(track: &mut Track, codec_type: i32) {
    let count = track.index.len();
    if codec_type != AVMEDIA_TYPE_VIDEO
        || track.ctts.is_empty()
        || track.stts.len() < 2
        || track.tts.is_empty()
        || count < 2
    {
        return;
    }

    #[derive(Clone, Copy)]
    struct PresentationSample {
        index: usize,
        pts: i64,
    }

    let mut samples: Vec<PresentationSample> = Vec::with_capacity(count);
    let mut tts_data: Vec<TimeToSample> = Vec::with_capacity(count);
    let mut tts_index = 0usize;
    let mut tts_sample = 0u32;
    for i in 0..count {
        if tts_index >= track.tts.len() || track.tts[tts_index].count == 0 {
            return;
        }
        let mut t = track.tts[tts_index];
        t.count = 1;
        tts_data.push(t);

        let dts = track.index[i].timestamp;
        let offset = i64::from(track.dts_shift) + i64::from(t.offset);
        if dts == AV_NOPTS_VALUE
            || (offset > 0 && dts > i64::MAX - offset)
            || (offset < 0 && dts < i64::MIN - offset)
        {
            return;
        }
        samples.push(PresentationSample {
            index: i,
            pts: dts.wrapping_add(offset),
        });

        tts_sample += 1;
        if tts_sample == track.tts[tts_index].count {
            tts_index += 1;
            tts_sample = 0;
        }
    }
    if tts_index != track.tts.len() || tts_sample != 0 {
        return;
    }

    samples.sort_by(|a, b| a.pts.cmp(&b.pts).then(a.index.cmp(&b.index)));

    for i in 0..count - 1 {
        if samples[i].pts >= samples[i + 1].pts {
            return;
        }
        let duration = (samples[i + 1].pts as i128 - samples[i].pts as i128) as u64;
        if duration == 0 || duration > u64::from(u32::MAX) {
            return;
        }
        tts_data[samples[i].index].duration = duration as u32;
    }

    track.tts = tts_data;
}

/// `mov_fix_index()` (libavformat/mov.c, release/9.1): rebuild the sample index
/// from the edit list, keeping only the entries needed by the edit ranges and
/// rewriting their timestamps to the edited timeline.
fn mov_fix_index(track: &mut Track, movie_timescale: i64, codec_type: i32) {
    let e_old = std::mem::take(&mut track.index);
    let nb_old = e_old.len() as i64;
    let tts_data_old = std::mem::take(&mut track.tts);
    let tts_count_old = tts_data_old.len() as i64;
    let has_ctts = track.has_ctts;
    let time_scale = if track.timescale > 0 {
        track.timescale
    } else {
        1
    };

    if track.elst.is_empty() || nb_old <= 0 {
        track.index = e_old;
        track.tts = tts_data_old;
        return;
    }

    let max_entries = nb_old * 16 + (1 << 16);
    let mut tts_index_old: i64;
    let mut tts_sample_old: i64;
    track.tts_index = 0;
    track.tts_sample = 0;
    track.min_corrected_pts = -1;

    let mut edit_list_dts_counter: i64;
    let mut edit_list_dts_entry_end = 0i64;
    if track.dts_shift > 0 {
        edit_list_dts_entry_end -= i64::from(track.dts_shift);
    }
    let start_dts = edit_list_dts_entry_end;
    let mut empty_edits_sum_duration = 0i64;
    let mut edit_list_index = 0usize;
    let mut found_non_empty_edit = false;
    let mut first_non_zero_audio_edit = -1i32;
    let mut frame_duration_buffer: Vec<i64> = Vec::new();
    let mut index_ranges: Vec<(i64, i64)> = Vec::new();
    let mut cur_range: Option<usize> = None;

    'edits: while edit_list_index < track.elst.len() {
        let edit_list_media_time = track.elst[edit_list_index].time;
        let mut edit_list_duration = track.elst[edit_list_index].duration;
        // get_edit_list_entry(): duration is in the movie timescale.
        if movie_timescale == 0 {
            break;
        }
        edit_list_duration = av_rescale(edit_list_duration, time_scale, movie_timescale);
        if edit_list_duration < 0 || edit_list_media_time > i64::MAX - edit_list_duration {
            edit_list_duration = 0;
        }
        edit_list_index += 1;
        edit_list_dts_counter = edit_list_dts_entry_end;
        edit_list_dts_entry_end = av_sat_add64(edit_list_dts_entry_end, edit_list_duration);
        if edit_list_dts_entry_end == i64::MAX {
            break;
        }
        if edit_list_media_time == -1 {
            if !found_non_empty_edit {
                empty_edits_sum_duration =
                    empty_edits_sum_duration.wrapping_add(edit_list_duration);
            }
            continue;
        }
        found_non_empty_edit = true;

        if codec_type == AVMEDIA_TYPE_AUDIO {
            if first_non_zero_audio_edit < 0 {
                first_non_zero_audio_edit = 1;
            } else {
                first_non_zero_audio_edit = 0;
            }
            if first_non_zero_audio_edit > 0 {
                track.skip_samples = 0;
                track.initial_padding = 0;
            }
        }

        let mut search_timestamp = edit_list_media_time;
        if codec_type == AVMEDIA_TYPE_AUDIO {
            search_timestamp = av_sat_sub64(search_timestamp, time_scale).max(e_old[0].timestamp);
        }
        let (mut index, ti_found, ts_found) = match find_prev_closest_index(
            &e_old,
            &tts_data_old,
            search_timestamp,
            0,
            track.dts_shift,
            has_ctts,
        ) {
            Some(v) => v,
            None => match find_prev_closest_index(
                &e_old,
                &tts_data_old,
                search_timestamp,
                AVSEEK_FLAG_ANY,
                track.dts_shift,
                has_ctts,
            ) {
                Some(v) => v,
                None => (0, 0, 0),
            },
        };
        tts_index_old = ti_found;
        tts_sample_old = ts_found;
        let mut edit_list_start_tts_sample = tts_sample_old;
        let mut edit_list_start_encountered = false;
        let mut found_keyframe_after_edit = false;

        while index < nb_old {
            if track.index.len() as i64 >= max_entries {
                break 'edits;
            }
            let cur = e_old[index as usize];
            let frame_duration = if index + 1 < nb_old {
                e_old[index as usize + 1]
                    .timestamp
                    .wrapping_sub(cur.timestamp)
            } else {
                edit_list_duration
            };
            let mut flags = cur.flags;
            let mut curr_cts = cur.timestamp.wrapping_add(i64::from(track.dts_shift));
            let mut curr_ctts = 0i64;
            if !tts_data_old.is_empty() && tts_index_old < tts_count_old {
                let t = tts_data_old[tts_index_old as usize];
                curr_ctts = i64::from(t.offset);
                curr_cts = curr_cts.wrapping_add(curr_ctts);
                tts_sample_old += 1;
                if tts_sample_old == i64::from(t.count) {
                    let count = tts_sample_old - edit_list_start_tts_sample;
                    track.tts.push(TimeToSample {
                        count: count as u32,
                        offset: t.offset,
                        duration: t.duration,
                    });
                    tts_index_old += 1;
                    tts_sample_old = 0;
                    edit_list_start_tts_sample = 0;
                }
            }

            if curr_cts < edit_list_media_time
                || curr_cts >= edit_list_duration.wrapping_add(edit_list_media_time)
            {
                if codec_type == AVMEDIA_TYPE_AUDIO
                    && track.codec_id != AV_CODEC_ID_VORBIS
                    && curr_cts < edit_list_media_time
                    && curr_cts.wrapping_add(frame_duration) > edit_list_media_time
                    && first_non_zero_audio_edit > 0
                {
                    let packet_skip_samples = edit_list_media_time - curr_cts;
                    track.skip_samples = track.skip_samples.wrapping_add(packet_skip_samples);
                    edit_list_dts_counter = edit_list_dts_counter.wrapping_sub(packet_skip_samples);
                    if !edit_list_start_encountered {
                        edit_list_start_encountered = true;
                        if !frame_duration_buffer.is_empty() {
                            fix_index_entry_timestamps(
                                &mut track.index,
                                edit_list_dts_counter,
                                &frame_duration_buffer,
                            );
                            frame_duration_buffer.clear();
                        }
                    }
                } else {
                    flags |= AVINDEX_DISCARD_FRAME;
                    if !edit_list_start_encountered {
                        frame_duration_buffer.push(frame_duration);
                        if codec_type == AVMEDIA_TYPE_AUDIO
                            && first_non_zero_audio_edit > 0
                            && track.codec_id != AV_CODEC_ID_VORBIS
                        {
                            track.skip_samples = track.skip_samples.wrapping_add(frame_duration);
                        }
                    }
                }
            } else {
                let corrected = edit_list_dts_counter
                    .wrapping_add(curr_ctts)
                    .wrapping_add(i64::from(track.dts_shift));
                if track.min_corrected_pts < 0 {
                    track.min_corrected_pts = corrected;
                } else {
                    track.min_corrected_pts = track.min_corrected_pts.min(corrected);
                }
                if !edit_list_start_encountered {
                    edit_list_start_encountered = true;
                    if !frame_duration_buffer.is_empty() {
                        fix_index_entry_timestamps(
                            &mut track.index,
                            edit_list_dts_counter,
                            &frame_duration_buffer,
                        );
                        frame_duration_buffer.clear();
                    }
                }
            }

            track.index.push(IndexEntry {
                pos: cur.pos,
                timestamp: edit_list_dts_counter,
                size: cur.size,
                min_distance: cur.min_distance,
                flags,
            });

            let need_new_range = match cur_range {
                None => true,
                Some(r) => index != index_ranges[r].1,
            };
            if need_new_range {
                index_ranges.push((index, 0));
                cur_range = Some(index_ranges.len() - 1);
            }
            index_ranges[cur_range.unwrap()].1 = index + 1;

            if edit_list_start_encountered {
                edit_list_dts_counter = edit_list_dts_counter.wrapping_add(frame_duration);
            }

            // Break when the first key frame after the edit entry completion
            // is found.
            if curr_cts.wrapping_add(frame_duration)
                >= edit_list_duration.wrapping_add(edit_list_media_time)
                && ((flags & AVINDEX_KEYFRAME) != 0 || codec_type == AVMEDIA_TYPE_AUDIO)
            {
                if has_ctts {
                    if codec_type != AVMEDIA_TYPE_AUDIO && !found_keyframe_after_edit {
                        found_keyframe_after_edit = true;
                        index += 1;
                        continue;
                    }
                    if tts_sample_old != 0 {
                        if let Some(t) = tts_data_old.get(tts_index_old as usize) {
                            track.tts.push(TimeToSample {
                                count: (tts_sample_old - edit_list_start_tts_sample) as u32,
                                offset: t.offset,
                                duration: t.duration,
                            });
                        }
                    }
                }
                break;
            }
            index += 1;
        }
    }

    // Empty edits may make min_corrected_pts positive on purpose.
    track.min_corrected_pts = track
        .min_corrected_pts
        .wrapping_sub(empty_edits_sum_duration);
    if codec_type == AVMEDIA_TYPE_VIDEO && track.min_corrected_pts > 0 {
        for e in &mut track.index {
            e.timestamp = e.timestamp.wrapping_sub(track.min_corrected_pts);
        }
    }
    // Start time is zero or the duration of any empty edits.
    track.start_time = empty_edits_sum_duration;
    track.duration = track
        .duration
        .min(edit_list_dts_entry_end.wrapping_sub(start_dts));
    track.initial_padding = track.skip_samples as i32;
}

fn dts_for_sample(track: &Track, idx: usize) -> (i64, i32) {
    let mut ts = 0i64;
    let mut rem = idx as i64;
    let mut dur = 0i32;
    for &(count, delta) in &track.stts {
        if rem < count as i64 {
            dur = delta;
            ts += rem * delta as i64;
            break;
        }
        rem -= count as i64;
        ts += count as i64 * delta as i64;
        dur = delta;
    }
    (ts, dur)
}

fn ctts_offset_for(track: &Track, idx: usize) -> i32 {
    let mut acc = 0usize;
    for &(count, off) in &track.ctts {
        if idx < acc + count as usize {
            return off;
        }
        acc += count as usize;
    }
    0
}

/// Parse the first SPS in an avcC record -> (pix_fmt, field_order).
/// Enough of the SPS syntax to reach chroma_format_idc and
/// frame_mbs_only_flag (mirrors ff_h264_decode_seq_parameter_set subset).
fn parse_avcc_sps_format(avcc: &[u8]) -> Option<(i32, i32)> {
    if avcc.len() < 7 {
        return None;
    }
    let num_sps = avcc[5] & 0x1F;
    if num_sps == 0 || avcc.len() < 8 {
        return None;
    }
    let sps_len = be16(avcc, 6) as usize;
    let sps = avcc.get(8..8 + sps_len)?;
    // strip emulation-prevention bytes (00 00 03 -> 00 00)
    let mut rbsp: Vec<u8> = Vec::with_capacity(sps.len());
    let mut zeros = 0;
    for &b in sps.iter().skip(1) {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        rbsp.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    use rustmpeg_bitstream::reader::GetBitContext;
    let mut gb = GetBitContext::init_get_bits(&rbsp);
    let profile_idc = gb.get_bits(8) as i32;
    let _constraint = gb.get_bits(8);
    let _level = gb.get_bits(8);
    let _sps_id = read_ue(&mut gb)?;
    let mut chroma = 1i32;
    let mut bit_depth = 8i32;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma = read_ue(&mut gb)?;
        if chroma == 3 {
            let _ = gb.get_bits1();
        }
        bit_depth = read_ue(&mut gb)? + 8;
        let _bd_chroma = read_ue(&mut gb)?;
        let _qpprime = gb.get_bits1();
        let scaling = gb.get_bits1();
        if scaling != 0 {
            return None; // scaling lists: bail to defaults
        }
    }
    let _log2_max_frame_num = read_ue(&mut gb)?;
    let poc_type = read_ue(&mut gb)?;
    match poc_type {
        0 => {
            read_ue(&mut gb)?;
        }
        1 => {
            let _dc = gb.get_bits1();
            let _dx = gb.get_sbits(1);
            let _dy = gb.get_sbits(1);
            let cyc = read_ue(&mut gb)?;
            for _ in 0..cyc {
                read_se(&mut gb)?;
            }
        }
        _ => {}
    }
    read_ue(&mut gb)?; // max_num_ref_frames
    let _gaps = gb.get_bits1();
    read_ue(&mut gb)?; // pic_width_in_mbs_minus1
    read_ue(&mut gb)?; // pic_height_in_map_units_minus1
    let frame_mbs_only = gb.get_bits1();
    let pix_fmt = match (chroma, bit_depth) {
        (1, 8) => rustmpeg_util::AV_PIX_FMT_YUV420P,
        (1, 10) => rustmpeg_util::AV_PIX_FMT_YUV420P10LE,
        (2, 8) => rustmpeg_util::AV_PIX_FMT_YUV422P,
        (2, 10) => rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE,
        (3, 8) => rustmpeg_util::AV_PIX_FMT_YUV444P,
        (3, 10) => rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P10LE,
        _ => rustmpeg_util::AV_PIX_FMT_YUV420P,
    };
    let field_order = if frame_mbs_only != 0 {
        rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE
    } else {
        0
    };
    Some((pix_fmt, field_order))
}

fn read_ue(gb: &mut rustmpeg_bitstream::reader::GetBitContext) -> Option<i32> {
    let mut zeros = 0;
    loop {
        if gb.bits_left() <= 0 {
            return None;
        }
        if gb.get_bits1() != 0 {
            break;
        }
        zeros += 1;
        if zeros > 31 {
            return None;
        }
    }
    let mut v = (1i64 << zeros) - 1;
    if zeros > 0 {
        v += gb.get_bits(zeros) as i64;
    }
    Some(v as i32)
}

fn read_se(gb: &mut rustmpeg_bitstream::reader::GetBitContext) -> Option<i32> {
    let u = read_ue(gb)?;
    Some(if u % 2 == 0 { u / 2 } else { -(u / 2) - 1 })
}

fn codec_id_for_tag(tag: &[u8; 4]) -> i32 {
    match tag {
        b"mp4a" => AV_CODEC_ID_AAC,
        b"mp4v" => AV_CODEC_ID_MPEG4,
        b"avc1" | b"avc3" => AV_CODEC_ID_H264,
        b"hev1" | b"hvc1" => AV_CODEC_ID_HEVC,
        b"alac" => AV_CODEC_ID_ALAC,
        b"sowt" | b"twos" => AV_CODEC_ID_PCM_S16LE,
        b"in24" => AV_CODEC_ID_PCM_S24LE,
        b"in32" => AV_CODEC_ID_PCM_S32LE,
        b"fl32" => AV_CODEC_ID_PCM_F32LE,
        b"fLaC" => AV_CODEC_ID_FLAC,
        b"Opus" => AV_CODEC_ID_OPUS,
        b"ac-3" => AV_CODEC_ID_AC3,
        b"ec-3" => AV_CODEC_ID_EAC3,
        b"ipcm" => AV_CODEC_ID_PCM_S16LE,
        b"fpcm" => AV_CODEC_ID_PCM_F32LE,
        b"av01" => AV_CODEC_ID_AV1,
        b"vp09" => AV_CODEC_ID_VP9,
        b"png " => AV_CODEC_ID_PNG,
        b"jpeg" | b"mjpa" | b"mjpb" => AV_CODEC_ID_MJPEG,
        _ => {
            if is_video_tag(tag) {
                AV_CODEC_ID_RAWVIDEO
            } else {
                0
            }
        }
    }
}

/// `mov_codec_id()`: resolve the codec from the generated MOV tag tables
/// (`ff_codec_movaudio_tags`, `ff_codec_movvideo_tags`,
/// `ff_codec_movsubtitle_tags`), falling back to the small local tag map.
fn mov_codec_id(format: u32, tag: &[u8; 4]) -> i32 {
    let mut id = ff_codec_get_id(ff_codec_movaudio_tags, format);
    if id <= 0 {
        id = ff_codec_get_id(ff_codec_movvideo_tags, format);
    }
    if id <= 0 {
        id = ff_codec_get_id(ff_codec_movsubtitle_tags, format);
    }
    if id <= 0 {
        id = codec_id_for_tag(tag);
    }
    id
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat/utils.c).
fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be {
                    AV_CODEC_ID_PCM_F64BE
                } else {
                    AV_CODEC_ID_PCM_F64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    match bps {
        1 => AV_CODEC_ID_PCM_U8,
        2 => {
            if be {
                AV_CODEC_ID_PCM_U16BE
            } else {
                AV_CODEC_ID_PCM_U16LE
            }
        }
        3 => {
            if be {
                AV_CODEC_ID_PCM_U24BE
            } else {
                AV_CODEC_ID_PCM_U24LE
            }
        }
        4 => {
            if be {
                AV_CODEC_ID_PCM_U32BE
            } else {
                AV_CODEC_ID_PCM_U32LE
            }
        }
        _ => AV_CODEC_ID_NONE,
    }
}

/// `mov_read_extradata()`: merge the whole atom (size+fourcc+payload) into
/// the track extradata when the current codec matches.
fn mov_read_extradata(
    track: &mut Track,
    atom_type: &[u8; 4],
    payload: &[u8],
    codec_id: i32,
) -> Result<(), i32> {
    if track.codec_id != codec_id {
        return Ok(());
    }
    let size = track.extradata.len() as u64 + payload.len() as u64 + 8 + 64;
    if size > i32::MAX as u64 || payload.len() as u64 > i32::MAX as u64 {
        return Err(AVERROR_INVALIDDATA);
    }
    let original = track.extradata.len();
    track.extradata.resize(original + 8 + payload.len(), 0);
    let atom_size = (payload.len() as u32).wrapping_add(8);
    track.extradata[original..original + 4].copy_from_slice(&atom_size.to_be_bytes());
    track.extradata[original + 4..original + 8].copy_from_slice(atom_type);
    track.extradata[original + 8..].copy_from_slice(payload);
    Ok(())
}

/// `mov_read_glbl()`: raw config atom extradata (`av1C`, `glbl`, `evcC`,
/// `lvcc`, `apvC`, `vvcc`) with the legacy `fiel`-inside-`glbl` workaround.
fn mov_read_glbl(
    track: &mut Track,
    atom_type: &[u8; 4],
    payload_in: &[u8],
    demux: &MovDemuxer,
) -> Result<(), i32> {
    if payload_in.len() > (1 << 30) {
        return Err(AVERROR_INVALIDDATA);
    }
    let payload = if atom_type == b"vvcc" {
        if payload_in.len() < 4 {
            return Ok(());
        }
        &payload_in[4..]
    } else {
        payload_in
    };
    if payload.len() >= 10 {
        let size = be32(payload, 0) as usize;
        let typ = u32::from_le_bytes(payload[4..8].try_into().unwrap());
        if typ == u32::from_le_bytes(*b"fiel") && size == payload.len() {
            return demux.parse_sample_entry_atoms(payload, 0, payload.len(), track);
        }
    }
    if track.extradata.len() > 1 {
        return Ok(());
    }
    track.extradata = payload.to_vec();
    if atom_type == b"hvcC" && track.codec_tag == u32::from_le_bytes(*b"dvh1") {
        track.codec_id = AV_CODEC_ID_HEVC;
    }
    Ok(())
}

/// `set_curr_stream_little_endian()`: flip the big-endian PCM codec id.
fn set_curr_stream_little_endian(track: &mut Track) {
    track.codec_id = match track.codec_id {
        AV_CODEC_ID_PCM_S16BE => AV_CODEC_ID_PCM_S16LE,
        AV_CODEC_ID_PCM_S24BE => AV_CODEC_ID_PCM_S24LE,
        AV_CODEC_ID_PCM_S32BE => AV_CODEC_ID_PCM_S32LE,
        AV_CODEC_ID_PCM_F32BE => AV_CODEC_ID_PCM_F32LE,
        AV_CODEC_ID_PCM_F64BE => AV_CODEC_ID_PCM_F64LE,
        other => other,
    };
}

fn valid_color_primaries(v: i32) -> bool {
    matches!(v, 0..=12 | 22 | 256)
}

fn valid_color_trc(v: i32) -> bool {
    matches!(v, 0..=18 | 256)
}

fn valid_color_space(v: i32) -> bool {
    matches!(v, 0..=17)
}

fn rb8_at(d: &[u8], p: usize) -> u8 {
    d.get(p).copied().unwrap_or(0)
}

fn rb16_at(d: &[u8], p: usize) -> u16 {
    u16::from_be_bytes([rb8_at(d, p), rb8_at(d, p + 1)])
}

fn rb32_at(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes([
        rb8_at(d, p),
        rb8_at(d, p + 1),
        rb8_at(d, p + 2),
        rb8_at(d, p + 3),
    ])
}

/// `mov_read_colr()`: nclc / nclx color metadata (ICC `prof` needs
/// `coded_side_data`, which the local AVCodecParameters does not model).
fn parse_colr(track: &mut Track, payload: &[u8]) -> Result<(), i32> {
    if payload.len() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let typ = &payload[0..4];
    if typ != b"nclx" && typ != b"nclc" && typ != b"prof" {
        return Ok(());
    }
    if typ == b"prof" {
        return Ok(());
    }
    let mut color_primaries = rb16_at(payload, 4) as i32;
    let mut color_trc = rb16_at(payload, 6) as i32;
    let mut color_matrix = rb16_at(payload, 8) as i32;
    if typ == b"nclx" {
        let color_range = rb8_at(payload, 10) >> 7;
        track.color_range = if color_range != 0 {
            color::RANGE_JPEG
        } else {
            color::RANGE_MPEG
        };
    }
    if !valid_color_primaries(color_primaries) {
        color_primaries = color::PRIM_UNSPECIFIED;
    }
    if !valid_color_trc(color_trc) {
        color_trc = color::TRC_UNSPECIFIED;
    }
    if !valid_color_space(color_matrix) {
        color_matrix = color::SPC_UNSPECIFIED;
    }
    track.color_primaries = color_primaries;
    track.color_trc = color_trc;
    track.color_space = color_matrix;
    Ok(())
}

/// `mov_read_fiel()`: MOV field order (`fiel` box).
fn parse_fiel(track: &mut Track, payload: &[u8]) -> Result<(), i32> {
    if payload.len() < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mov_field_order = be16(payload, 0);
    let decoded = if (mov_field_order & 0xFF00) == 0x0100 {
        field_order::PROGRESSIVE
    } else if (mov_field_order & 0xFF00) == 0x0200 {
        match mov_field_order & 0xFF {
            0x01 => field_order::TT,
            0x06 => field_order::BB,
            0x09 => field_order::TB,
            0x0E => field_order::BT,
            _ => field_order::UNKNOWN,
        }
    } else {
        field_order::UNKNOWN
    };
    track.field_order = decoded;
    Ok(())
}

/// `mov_read_vpcc()`: VP codec configuration color info.
fn parse_vpcc(track: &mut Track, payload: &[u8]) {
    if payload.len() < 5 {
        return;
    }
    let version = rb8_at(payload, 0);
    if version != 1 {
        return;
    }
    let mut color_primaries = rb8_at(payload, 7) as i32;
    let mut color_trc = rb8_at(payload, 8) as i32;
    let mut color_space = rb8_at(payload, 9) as i32;
    if rb16_at(payload, 10) != 0 {
        // Invalid codecIntializationDataSize: upstream returns INVALIDDATA.
        return;
    }
    let color_range = rb8_at(payload, 6);
    if !valid_color_primaries(color_primaries) {
        color_primaries = color::PRIM_UNSPECIFIED;
    }
    if !valid_color_trc(color_trc) {
        color_trc = color::TRC_UNSPECIFIED;
    }
    if !valid_color_space(color_space) {
        color_space = color::SPC_UNSPECIFIED;
    }
    track.color_range = if color_range & 1 != 0 {
        color::RANGE_JPEG
    } else {
        color::RANGE_MPEG
    };
    track.color_primaries = color_primaries;
    track.color_trc = color_trc;
    track.color_space = color_space;
}

/// `ff_ac3_channel_layout_tab` (libavcodec/ac3_channel_layout_tab.h).
const AC3_CHANNEL_LAYOUT_TAB: [u64; 8] = [
    0x3,   // dual mono -> FL|FR
    0x4,   // mono -> FC
    0x3,   // stereo
    0x7,   // 3/0: FL|FR|FC
    0x103, // 2/1: FL|FR|BC
    0x107, // 3/1: FL|FR|FC|BC
    0x33,  // 2/2: FL|FR|BL|BR
    0x37,  // 3/2: FL|FR|FC|BL|BR
];
const AV_CH_LOW_FREQUENCY: u64 = 0x8;

/// `mov_read_dac3()`: channel layout from the AC-3 specific box. The
/// `AV_PKT_DATA_AUDIO_SERVICE_TYPE` side data is not modelled.
fn parse_dac3(track: &mut Track, payload: &[u8]) {
    let ac3info = ((rb8_at(payload, 0) as u32) << 16
        | (rb8_at(payload, 1) as u32) << 8
        | rb8_at(payload, 2) as u32) as i32;
    let acmod = ((ac3info >> 11) & 0x7) as usize;
    let lfeon = ((ac3info >> 10) & 0x1) as u64;
    let mut mask = AC3_CHANNEL_LAYOUT_TAB[acmod];
    if lfeon != 0 {
        mask |= AV_CH_LOW_FREQUENCY;
    }
    if mask != 0 {
        track.ch_layout = Some(ChannelLayout::from_mask(mask));
    }
}

/// `mov_read_dec3()`: E-AC-3 specific box extradata + channel layout. The
/// `AV_PKT_DATA_AUDIO_SERVICE_TYPE` side data is not modelled.
fn parse_dec3(track: &mut Track, payload: &[u8]) -> Result<(), i32> {
    if payload.len() < 5 || payload.len() > (1 << 30) {
        return Err(AVERROR_INVALIDDATA);
    }
    track.extradata = payload.to_vec();
    let eac3info = ((rb8_at(payload, 2) as u32) << 16
        | (rb8_at(payload, 3) as u32) << 8
        | rb8_at(payload, 4) as u32) as i32;
    let acmod = ((eac3info >> 9) & 0x7) as usize;
    let lfeon = ((eac3info >> 8) & 0x1) as u64;
    let mut mask = AC3_CHANNEL_LAYOUT_TAB[acmod];
    if lfeon != 0 {
        mask |= AV_CH_LOW_FREQUENCY;
    }
    if mask != 0 {
        track.ch_layout = Some(ChannelLayout::from_mask(mask));
    }
    Ok(())
}

/// `mov_read_chan()`: QuickTime channel layout (`chan` box) via `mov_chan`.
fn parse_chan(track: &mut Track, payload: &[u8]) {
    if payload.len() < 16 {
        return;
    }
    let mut layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: track.channels,
        ..Default::default()
    };
    let mut pb = AVIOContext::ffio_init_read_context(
        payload[4..].to_vec(),
        (payload.len() - 4) as i32,
    );
    let ret = ff_mov_read_chan(&mut pb, &mut layout, (payload.len() - 4) as i64, false);
    if ret >= 0 {
        let mask = if layout.order == AV_CHANNEL_ORDER_NATIVE {
            layout.mask
        } else {
            0
        };
        track.ch_layout = Some(ChannelLayout {
            mask,
            nb_channels: layout.nb_channels,
        });
    }
}

/// `mov_read_chnl()`: ISO/IEC 23001-8 channel layout (`chnl` box) via
/// `mov_chan`.
fn parse_chnl(track: &mut Track, payload: &[u8]) {
    if payload.len() < 4 {
        return;
    }
    let version = payload[0];
    let flags = (u32::from(payload[1]) << 16)
        | (u32::from(payload[2]) << 8)
        | u32::from(payload[3]);
    if version > 1 || flags != 0 {
        return;
    }
    let mut layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: track.channels,
        ..Default::default()
    };
    let mut pb = AVIOContext::ffio_init_read_context(
        payload[4..].to_vec(),
        (payload.len() - 4) as i32,
    );
    let ret = ff_mov_read_chnl(&mut pb, &mut layout, i32::from(version));
    if ret >= 0 {
        let mask = if layout.order == AV_CHANNEL_ORDER_NATIVE {
            layout.mask
        } else {
            0
        };
        track.ch_layout = Some(ChannelLayout {
            mask,
            nb_channels: layout.nb_channels,
        });
    }
}

/// Audio sample-entry fourccs (SoundSampleEntry family).
fn is_audio_tag(tag: &[u8; 4]) -> bool {
    matches!(
        tag,
        b"mp4a"
            | b"alac"
            | b"Opus"
            | b"fLaC"
            | b"ac-3"
            | b"ec-3"
            | b"ipcm"
            | b"fpcm"
            | b"sowt"
            | b"twos"
            | b"in24"
            | b"in32"
            | b"fl32"
            | b"fl64"
            | b"samr"
            | b"sawb"
            | b"lpcm"
            | b"raw "
            | b"NONE"
    )
}

/// `mov_read_dops`: dOps (big-endian) -> Ogg OpusHead extradata.
fn parse_dops(d: &[u8]) -> Vec<u8> {
    if d.len() < 11 || d[0] != 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(d.len() + 8);
    out.extend_from_slice(b"OpusHead");
    out.push(1); // OpusHead version
    out.extend_from_slice(&d[1..]);
    // OpusHead stores pre_skip, rate and gain little-endian.
    if out.len() >= 18 {
        let ps = u16::from_be_bytes([out[10], out[11]]).to_le_bytes();
        out[10] = ps[0];
        out[11] = ps[1];
        let r = u32::from_be_bytes([out[12], out[13], out[14], out[15]]).to_le_bytes();
        out[12..16].copy_from_slice(&r);
        let g = u16::from_be_bytes([out[16], out[17]]).to_le_bytes();
        out[16] = g[0];
        out[17] = g[1];
    }
    out
}

/// `mov_read_dfla`: extract the STREAMINFO block from dfLa.
fn parse_dfla(d: &[u8]) -> Vec<u8> {
    if d.len() < 8 + 34 || d[0] != 0 {
        return Vec::new();
    }
    let hdr = u32::from_be_bytes([d[4], d[5], d[6], d[7]]);
    let typ = (hdr >> 24) & 0x7f;
    let size = hdr & 0xff_ffff;
    if typ != 0 || size != 34 {
        return Vec::new();
    }
    d[8..8 + 34].to_vec()
}

/// `mov_read_pcmc`: bits/endianness of an ipcm/fpcm sample entry.
fn parse_pcmc(track: &mut Track, d: &[u8]) {
    if d.len() < 6 {
        return;
    }
    let format_flags = d[4];
    let sample_size = d[5];
    track.bits_per_raw_sample = sample_size as i32;
    let le = format_flags & 1 != 0;
    let is_float = track.codec_tag == u32::from_le_bytes(*b"fpcm");
    track.codec_id = match (is_float, sample_size, le) {
        (true, 32, _) => AV_CODEC_ID_PCM_F32LE,
        (true, 64, _) => AV_CODEC_ID_PCM_F64LE,
        (false, 16, true) => AV_CODEC_ID_PCM_S16LE,
        (false, 16, false) => AV_CODEC_ID_PCM_S16BE,
        (false, 24, true) => AV_CODEC_ID_PCM_S24LE,
        (false, 24, false) => AV_CODEC_ID_PCM_S24BE,
        (false, 32, true) => AV_CODEC_ID_PCM_S32LE,
        (false, 32, false) => AV_CODEC_ID_PCM_S32BE,
        _ => track.codec_id,
    };
}

/// Fill rate/channels/bits from a FLAC STREAMINFO block.
fn apply_flac_streaminfo(track: &mut Track, si: &[u8]) {
    if si.len() < 18 {
        return;
    }
    let sample_rate = ((si[10] as i32) << 12) | ((si[11] as i32) << 4) | ((si[12] as i32) >> 4);
    let channels = (((si[12] >> 1) & 7) + 1) as i32;
    let bits = ((((si[12] & 1) << 4) | (si[13] >> 4)) + 1) as i32;
    if sample_rate > 0 {
        track.sample_rate = sample_rate;
    }
    track.channels = channels;
    track.bits_per_raw_sample = bits;
}

fn is_video_tag(tag: &[u8; 4]) -> bool {
    matches!(
        tag,
        b"I420" | b"YV12" | b"NV12" | b"UYVY" | b"YUY2" | b"2vuy"
    )
}

/// Average bitrate from the DecoderConfigDescriptor of an esds payload.
fn parse_esds_avg_bitrate(data: &[u8]) -> Option<u32> {
    if data.len() < 4 {
        return None;
    }
    let mut p = 4usize;
    let read_len = |d: &[u8], p: &mut usize| -> usize {
        let mut len = 0usize;
        for _ in 0..4 {
            if *p >= d.len() {
                break;
            }
            let b = d[*p];
            *p += 1;
            len = (len << 7) | (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                break;
            }
        }
        len
    };
    while p < data.len() {
        let tag = data[p];
        p += 1;
        let len = read_len(data, &mut p);
        let e = (p + len).min(data.len());
        if tag == 0x04 {
            // object(1) streamtype(1) buffer(3) max(4) avg(4)
            if p + 13 <= e {
                return Some(be32(data, p + 9));
            }
            return None;
        }
        if tag == 0x03 {
            let flags = if p + 2 < e { data[p + 2] } else { 0 };
            p += 3;
            if flags & 0x80 != 0 {
                p += 2;
            }
            if flags & 0x40 != 0 && p < e {
                let n = data[p] as usize;
                p += 1 + n;
            }
            if flags & 0x20 != 0 {
                p += 2;
            }
            continue;
        }
        p = e;
    }
    None
}

fn parse_esds(data: &[u8]) -> Vec<u8> {
    fn read_len(d: &[u8], p: &mut usize) -> usize {
        let mut len = 0usize;
        for _ in 0..4 {
            if *p >= d.len() {
                break;
            }
            let b = d[*p];
            *p += 1;
            len = (len << 7) | (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                break;
            }
        }
        len
    }
    fn walk(d: &[u8], p: &mut usize, end: usize) -> Option<Vec<u8>> {
        while *p < end {
            let tag = d[*p];
            *p += 1;
            let len = read_len(d, p);
            let e = (*p + len).min(end);
            match tag {
                0x05 => return Some(d[*p..e].to_vec()),
                0x03 => {
                    // ES_ID(2) + flags(1); flags bit7 => dependsFlag(2)... simplified: skip 3 (+2 if depends)
                    let flags = if *p + 2 < e { d[*p + 2] } else { 0 };
                    *p += 3;
                    if flags & 0x80 != 0 {
                        *p += 2;
                    }
                    if flags & 0x40 != 0 {
                        if *p < e {
                            let n = d[*p] as usize;
                            *p += 1 + n;
                        }
                    }
                    if flags & 0x20 != 0 {
                        *p += 2;
                    }
                    if let Some(v) = walk(d, p, e) {
                        return Some(v);
                    }
                }
                0x04 => {
                    // DecoderConfig: object(1) stream(1) bufsize(3) maxbr(4) avgbr(4) = 13 bytes then nested
                    *p = (*p + 13).min(e);
                    if let Some(v) = walk(d, p, e) {
                        return Some(v);
                    }
                }
                _ => {}
            }
            *p = e;
        }
        None
    }
    if data.len() < 4 {
        return Vec::new();
    }
    let mut p = 4usize; // skip version/flags
    walk(data, &mut p, data.len()).unwrap_or_default()
}

impl InputFormat for MovDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }
    fn name(&self) -> &'static str {
        "mov,mp4,m4a,3gp,3g2,mj2"
    }
    fn long_name(&self) -> &'static str {
        "QuickTime / MOV"
    }

    /// Local-model `av_seek_frame()`: `ts` is in the first stream's time base
    /// (the CLI convention). `AVFMT_NO_BYTE_SEEK` is set upstream so byte
    /// seeking is rejected.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            return Err(-1);
        }
        if ctx.streams.is_empty() {
            return Err(-1);
        }
        let default = default_stream_index(ctx);
        if default < 0 {
            return Err(-1);
        }
        let ts = if default == 0 {
            ts
        } else {
            av_rescale_q(
                ts,
                ctx.streams[0].time_base,
                ctx.streams[default as usize].time_base,
            )
        };
        self.read_seek_stream(ctx, io, default, ts, AVSEEK_FLAG_BACKWARD)
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let data = Self::read_all(io)?;
        self.data = data.clone();
        if Self::probe_bytes(&data) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut p = 0usize;
        let mut moov: Option<BoxHdr> = None;
        while p < data.len() {
            let b = match read_box(&data, p, data.len()) {
                Some(b) => b,
                None => break,
            };
            if &b.typ == b"moov" {
                moov = Some(b);
                break;
            }
            if &b.typ == b"ftyp" {
                // mov_read_ftyp(): brands go to AVFormatContext.metadata.
                self.parse_ftyp(&data, &b, box_end(&b).min(data.len()));
            }
            p = box_end(&b);
        }
        let moov = moov.ok_or(AVERROR_INVALIDDATA)?;
        let mut q = moov.start + moov.header;
        let mend = box_end(&moov);
        let mut timescale = 1000i64;
        while q < mend {
            let b = match read_box(&data, q, mend) {
                Some(b) => b,
                None => break,
            };
            let bend = box_end(&b).min(mend);
            match &b.typ {
                b"mvhd" => {
                    let ver = data[b.start + b.header];
                    if ver <= 1 {
                        // mov_metadata_creation_time() into fc->metadata.
                        mov_metadata_creation_time(
                            &mut self.metadata,
                            &data,
                            b.start + b.header + 4,
                            ver,
                        );
                    }
                    let base = b.start + b.header + if ver == 1 { 20 } else { 12 };
                    if base + 8 <= bend {
                        timescale = be32(&data, base) as i64;
                        // MOVContext.time_scale, used by mov_fix_index().
                        self.movie_timescale = timescale;
                        let dur = be32(&data, base + 4) as i64;
                        ctx.duration = if timescale > 0 {
                            dur * 1_000_000 / timescale
                        } else {
                            dur
                        };
                    }
                }
                b"trak" => self.parse_trak(&data, b.start + b.header, bend)?,
                b"udta" => {
                    let mut covers: Vec<CoverArt> = Vec::new();
                    let mut smpb = self.tracks.last().map(|tr| track_smpb(tr, stream_tb(tr)));
                    parse_udta(
                        &data,
                        b.start + b.header,
                        bend,
                        &mut self.udta,
                        &mut self.metadata,
                        &mut None,
                        &mut covers,
                        smpb.as_mut(),
                        &mut self.chapters,
                        -1,
                        self.isom,
                    )?;
                    if let (Some(s), Some(tr)) = (smpb, self.tracks.last_mut()) {
                        tr.initial_padding = s.initial_padding;
                    }
                    for c in covers {
                        self.tracks.push(cover_track(c));
                    }
                }
                b"meta" => {
                    let mut covers: Vec<CoverArt> = Vec::new();
                    let mut smpb = self.tracks.last().map(|tr| track_smpb(tr, stream_tb(tr)));
                    parse_meta(
                        &data,
                        b.start + b.header,
                        bend,
                        &mut self.udta,
                        &mut self.metadata,
                        &mut None,
                        &mut covers,
                        smpb.as_mut(),
                        &mut self.chapters,
                        -1,
                        self.isom,
                    )?;
                    if let (Some(s), Some(tr)) = (smpb, self.tracks.last_mut()) {
                        tr.initial_padding = s.initial_padding;
                    }
                    for c in covers {
                        self.tracks.push(cover_track(c));
                    }
                }
                _ => {}
            }
            q = bend;
        }
        ctx.metadata = self.metadata.clone();
        // The walker fills the demuxer's chapter list; upstream writes
        // straight into AVFormatContext.chapters.
        ctx.chapters.append(&mut self.chapters);
        ctx.format_name = "mov,mp4,m4a,3gp,3g2,mj2".to_string();
        ctx.format_long_name = "QuickTime / MOV".to_string();
        // mov_read_header(): AAC streams carry initial_padding into
        // FFStream.skip_samples for the packet side-data layer.
        for tr in &mut self.tracks {
            if track_codec_type(tr) == AVMEDIA_TYPE_AUDIO && tr.codec_id == AV_CODEC_ID_AAC {
                tr.skip_samples = i64::from(tr.initial_padding);
            }
        }
        for tr in &self.tracks {
            let st = ctx.new_stream();
            if let Some(pic) = &tr.attached_pic {
                // ff_add_attached_pic() + mov_read_covr(): the stream is a
                // video attached picture with no sample entry or tkhd.
                st.disposition = rustmpeg_format_core::context::disposition::ATTACHED_PIC;
                st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                st.codecpar.codec_id = tr.codec_id;
                // avformat_new_stream(): input streams get the MPEG-like
                // 1/90000 time base; AVStream.id stays 0 without a tkhd.
                st.id = 0;
                st.time_base = AVRational::new(1, 90000);
                let mut pkt = pic.clone();
                pkt.stream_index = st.index;
                st.attached_pic = Some(pkt);
                continue;
            }
            st.codecpar.codec_type = track_codec_type(tr);
            st.codecpar.codec_id = tr.codec_id;
            st.codecpar.codec_tag = tr.codec_tag;
            st.codecpar.width = tr.width;
            st.codecpar.height = tr.height;
            st.codecpar.sample_rate = tr.sample_rate;
            st.codecpar.ch_layout = tr.ch_layout.unwrap_or_else(|| ChannelLayout {
                mask: if tr.channels == 1 {
                    0x4
                } else if tr.channels == 2 {
                    0x3
                } else {
                    0
                },
                nb_channels: tr.channels,
            });
            st.codecpar.bits_per_raw_sample = tr.bits_per_raw_sample;
            st.codecpar.bits_per_coded_sample = tr.bits_per_coded_sample;
            st.codecpar.video_delay = tr.video_delay;
            st.codecpar.bit_rate = tr.bit_rate;
            st.codecpar.format = tr.sample_fmt;
            st.codecpar.extradata = tr.extradata.clone();
            st.codecpar.initial_padding = tr.initial_padding;
            st.codecpar.field_order = tr.field_order;
            st.codecpar.color_range = tr.color_range;
            st.codecpar.color_primaries = tr.color_primaries;
            st.codecpar.color_trc = tr.color_trc;
            st.codecpar.color_space = tr.color_space;
            st.codecpar.sample_aspect_ratio = tr.sample_aspect_ratio;
            st.sample_aspect_ratio = tr.sample_aspect_ratio;
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                // mov defaults compressed video to YUV420P (avcC SPS may refine)
                st.codecpar.format = if tr.pix_fmt > 0 {
                    tr.pix_fmt
                } else {
                    rustmpeg_util::AV_PIX_FMT_YUV420P
                };
                if tr.profile != 0 {
                    st.codecpar.profile = tr.profile;
                }
                if tr.level != 0 {
                    st.codecpar.level = tr.level;
                }
            }
            if let Some(md) = &tr.metadata {
                for e in md.entries() {
                    st.metadata
                        .push((e.key.clone(), e.value.clone().unwrap_or_default()));
                }
            }
            st.id = tr.track_id as i32;
            st.time_base = stream_tb(tr);
            st.duration = tr.duration;
            st.start_time = tr.start_time;
            let _ = timescale;
        }
        // mov.c: square-pixel SAR when display aspect == coded aspect is
        // left as 1:1 for the common fixtures; first video/audio streams
        // carry AV_DISPOSITION_DEFAULT.
        {
            let mut seen_video = false;
            let mut seen_audio = false;
            for st in ctx.streams.iter_mut() {
                if st.disposition & rustmpeg_format_core::context::disposition::ATTACHED_PIC != 0 {
                    // ff_add_attached_pic() streams carry no tkhd/default flag.
                    continue;
                }
                let par = &mut st.codecpar;
                if par.codec_type == AVMEDIA_TYPE_VIDEO && par.width > 0 && par.height > 0 {
                    if par.sample_aspect_ratio.num == 0 || par.sample_aspect_ratio.den == 0 {
                        par.sample_aspect_ratio = rustmpeg_util::AVRational::new(1, 1);
                    }
                    st.sample_aspect_ratio = par.sample_aspect_ratio;
                    if !seen_video {
                        st.disposition = rustmpeg_format_core::context::disposition::DEFAULT;
                        seen_video = true;
                    }
                }
                if par.codec_type == AVMEDIA_TYPE_AUDIO && !seen_audio {
                    st.disposition = rustmpeg_format_core::context::disposition::DEFAULT;
                    seen_audio = true;
                }
            }
        }
        self.cursors = vec![Cursor::default(); self.tracks.len()];
        io.avio_seek(0, 0)?;
        ctx.start_time = 0;
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // Pick the stream whose next sample has the smallest DTS (the legacy
        // cursor path is peeked and rewound; the index path is read-only).
        let mut best: Option<(i64, usize)> = None;
        for ti in 0..self.tracks.len() {
            let dts = if self.tracks[ti].index_ready {
                self.tracks[ti]
                    .index
                    .get(self.tracks[ti].current_sample)
                    .map(|e| e.timestamp)
            } else {
                let saved = self.cursors[ti].clone();
                let dts = self.next_sample(ti, false).map(|p| p.dts);
                self.cursors[ti] = saved;
                dts
            };
            if let Some(dts) = dts {
                if best.map_or(true, |(bdts, _)| dts < bdts) {
                    best = Some((dts, ti));
                }
            }
        }
        match best {
            Some((_, ti)) => {
                let pkt = if self.tracks[ti].index_ready {
                    self.take_index_packet(ti)
                } else {
                    self.next_sample(ti, true)
                };
                pkt.ok_or(AVERROR_EOF)
            }
            None => Err(AVERROR_EOF),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_mapping() {
        assert_eq!(codec_id_for_tag(b"mp4a"), AV_CODEC_ID_AAC);
        assert_eq!(codec_id_for_tag(b"avc1"), AV_CODEC_ID_H264);
        assert_eq!(codec_id_for_tag(b"sowt"), AV_CODEC_ID_PCM_S16LE);
    }

    #[test]
    fn esds_extracts_asc() {
        let asc = [0x12u8, 0x10];
        let mut inner = vec![0x05u8, 0x02];
        inner.extend_from_slice(&asc);
        let mut dec_conf = vec![
            0x04u8,
            (13 + inner.len()) as u8,
            0x40,
            0x15,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        dec_conf.extend_from_slice(&inner);
        let mut es = vec![0x03u8, (3 + dec_conf.len()) as u8, 0, 1, 0];
        es.extend_from_slice(&dec_conf);
        let mut payload = vec![0u8; 4];
        payload.extend_from_slice(&es);
        assert_eq!(parse_esds(&payload), asc.to_vec());
    }

    /// Build a `stz2` box (header + payload) for the given sizes.
    fn make_stz2(field_size: u8, sizes: &[u32]) -> (Vec<u8>, BoxHdr) {
        let mut packed: Vec<u8> = Vec::new();
        let mut acc: u64 = 0;
        let mut nbits = 0u32;
        for &s in sizes {
            acc = (acc << field_size) | u64::from(s);
            nbits += u32::from(field_size);
            while nbits >= 8 {
                nbits -= 8;
                packed.push((acc >> nbits) as u8);
            }
        }
        if nbits > 0 {
            packed.push((acc << (8 - nbits)) as u8);
        }
        let size = 8 + 4 + 3 + 1 + 4 + packed.len();
        let mut data = Vec::new();
        data.extend_from_slice(&(size as u32).to_be_bytes());
        data.extend_from_slice(b"stz2");
        data.extend_from_slice(&[0, 0, 0, 0]); // version/flags
        data.extend_from_slice(&[0, 0, 0]); // reserved
        data.push(field_size);
        data.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
        data.extend_from_slice(&packed);
        (
            data,
            BoxHdr {
                typ: *b"stz2",
                start: 0,
                size,
                header: 8,
            },
        )
    }

    #[test]
    fn stz2_unpacking_all_field_sizes() {
        let demux = MovDemuxer::new();
        for (field_size, sizes) in [
            (4u8, vec![0u32, 1, 2, 15, 7]),
            (8, vec![0, 10, 20, 250, 255]),
            (16, vec![0, 1, 300, 65535]),
            (32, vec![0, 1, 100_000, i32::MAX as u32]),
        ] {
            let (data, hdr) = make_stz2(field_size, &sizes);
            let mut track = Track::default();
            demux
                .parse_stbl_box(&data, &hdr, data.len(), &mut track)
                .unwrap();
            assert_eq!(
                track.stsz,
                sizes.iter().map(|&s| s as i32).collect::<Vec<_>>(),
                "field size {field_size}"
            );
        }
    }

    #[test]
    fn stz2_truncated_or_invalid_yields_nothing() {
        let demux = MovDemuxer::new();
        let (data, hdr) = make_stz2(16, &[1, 2, 3]);
        // One byte short: ffio_read_size() would fail -> sample_count stays 0.
        let mut track = Track::default();
        demux
            .parse_stbl_box(&data, &hdr, data.len() - 1, &mut track)
            .unwrap();
        assert!(track.stsz.is_empty());

        // Invalid field size.
        let (data, hdr) = make_stz2(12, &[1, 2, 3]);
        let mut track = Track::default();
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert!(track.stsz.is_empty());
    }

    fn make_box(typ: &[u8; 4], payload: &[u8]) -> (Vec<u8>, BoxHdr) {
        let size = 8 + payload.len();
        let mut data = Vec::new();
        data.extend_from_slice(&(size as u32).to_be_bytes());
        data.extend_from_slice(typ);
        data.extend_from_slice(payload);
        (
            data,
            BoxHdr {
                typ: *typ,
                start: 0,
                size,
                header: 8,
            },
        )
    }

    #[test]
    fn sgpd_sync_tables_and_grouping_filters() {
        let demux = MovDemuxer::new();
        // version 1, flags 0, grouping_type sync, default_length 2,
        // entry_count 2, entries [21, 0xaa] and [19, 0xbb].
        let mut payload = Vec::new();
        payload.extend_from_slice(&[1, 0, 0, 0]);
        payload.extend_from_slice(b"sync");
        payload.extend_from_slice(&2u32.to_be_bytes());
        payload.extend_from_slice(&2u32.to_be_bytes());
        payload.extend_from_slice(&[21, 0xaa, 19, 0xbb]);
        let (data, hdr) = make_box(b"sgpd", &payload);
        let mut track = Track::default();
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.sgpd_sync, vec![21, 19]);

        // A non-sync sgpd is ignored and leaves the table untouched.
        let mut payload = Vec::new();
        payload.extend_from_slice(&[1, 0, 0, 0]);
        payload.extend_from_slice(b"roll");
        payload.extend_from_slice(&2u32.to_be_bytes());
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(&[0, 1]);
        let (data, hdr) = make_box(b"sgpd", &payload);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.sgpd_sync, vec![21, 19]);

        // version 1 with default_length == 0 reads a 4-byte description
        // length before each entry.
        let mut payload = Vec::new();
        payload.extend_from_slice(&[1, 0, 0, 0]);
        payload.extend_from_slice(b"sync");
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(&2u32.to_be_bytes());
        payload.extend_from_slice(&[0x15, 0xff]);
        let (data, hdr) = make_box(b"sgpd", &payload);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.sgpd_sync, vec![21]);

        // Truncated entry (the entry byte is missing) -> AVERROR_EOF.
        let mut payload = Vec::new();
        payload.extend_from_slice(&[1, 0, 0, 0]);
        payload.extend_from_slice(b"sync");
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(&1u32.to_be_bytes());
        let (data, hdr) = make_box(b"sgpd", &payload);
        assert_eq!(
            demux.parse_stbl_box(&data, &hdr, data.len(), &mut track),
            Err(AVERROR_EOF)
        );
    }

    #[test]
    fn sbgp_sync_and_rap_tables() {
        let demux = MovDemuxer::new();
        let build_sbgp = |version: u8, param: u32, typ: &[u8; 4], entries: &[(u32, u32)]| {
            let mut payload = Vec::new();
            payload.extend_from_slice(&[version, 0, 0, 0]);
            payload.extend_from_slice(typ);
            if version == 1 {
                payload.extend_from_slice(&param.to_be_bytes());
            }
            payload.extend_from_slice(&(entries.len() as u32).to_be_bytes());
            for &(count, index) in entries {
                payload.extend_from_slice(&count.to_be_bytes());
                payload.extend_from_slice(&index.to_be_bytes());
            }
            make_box(b"sbgp", &payload)
        };

        let mut track = Track::default();
        let (data, hdr) = build_sbgp(0, 0, b"sync", &[(2, 0), (3, 1)]);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.sync_group, vec![(2, 0), (3, 1)]);
        assert!(track.rap_group.is_empty());

        // version 1 skips grouping_type_parameter and replaces the table.
        let (data, hdr) = build_sbgp(1, 0x1234_5678, b"sync", &[(1, 2)]);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.sync_group, vec![(1, 2)]);

        // zero entries leaves the existing table alone.
        let (data, hdr) = build_sbgp(0, 0, b"sync", &[]);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.sync_group, vec![(1, 2)]);

        // `rap ` goes to rap_group; unknown grouping types are ignored.
        let (data, hdr) = build_sbgp(0, 0, b"rap ", &[(3, 1), (2, 0)]);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.rap_group, vec![(3, 1), (2, 0)]);
        let (data, hdr) = build_sbgp(0, 0, b"roll", &[(1, 1)]);
        demux
            .parse_stbl_box(&data, &hdr, data.len(), &mut track)
            .unwrap();
        assert_eq!(track.rap_group, vec![(3, 1), (2, 0)]);
        assert_eq!(track.sync_group, vec![(1, 2)]);

        // Truncated entry -> AVERROR_EOF.
        let mut payload = Vec::new();
        payload.extend_from_slice(&[0, 0, 0, 0]);
        payload.extend_from_slice(b"sync");
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(&[0, 0, 0, 1]);
        let (data, hdr) = make_box(b"sbgp", &payload);
        assert_eq!(
            demux.parse_stbl_box(&data, &hdr, data.len(), &mut track),
            Err(AVERROR_EOF)
        );
    }

    #[test]
    fn build_open_gop_key_points_literal() {
        let mut track = Track {
            codec_id: AV_CODEC_ID_HEVC,
            sgpd_sync: vec![21],
            sync_group: vec![(1, 0), (2, 1), (4, 0), (1, 1)],
            ctts: vec![(2, 100), (2, -50)],
            stts: vec![(6, 512)],
            ..Track::default()
        };
        build_open_gop_key_points(&mut track).unwrap();
        assert_eq!(track.sample_offsets, vec![100, 100, -50, -50]);
        // Upstream stores the group's start sample_id once per entry in the
        // run, so the two-sample CRA group contributes [1, 1].
        assert_eq!(track.open_key_samples, vec![1, 1, 7]);
        assert_eq!(track.min_sample_duration, 512);

        // Non-HEVC: no tables are built.
        let mut track = Track {
            codec_id: AV_CODEC_ID_H264,
            sync_group: vec![(2, 1)],
            ctts: vec![(2, 100)],
            stts: vec![(2, 512)],
            ..Track::default()
        };
        build_open_gop_key_points(&mut track).unwrap();
        assert!(track.sample_offsets.is_empty());
        assert!(track.open_key_samples.is_empty());

        // sgpd sync without a CRA entry: CTTS offsets are still unrolled but
        // no open-GOP samples are produced.
        let mut track = Track {
            codec_id: AV_CODEC_ID_HEVC,
            sgpd_sync: vec![19],
            sync_group: vec![(2, 1)],
            ctts: vec![(2, 100)],
            stts: vec![(2, 512)],
            ..Track::default()
        };
        build_open_gop_key_points(&mut track).unwrap();
        assert_eq!(track.sample_offsets, vec![100, 100]);
        assert!(track.open_key_samples.is_empty());
    }

    #[test]
    fn mov_get_skip_samples_formula() {
        let track = Track {
            codec_id: AV_CODEC_ID_AAC,
            sample_rate: 44100,
            timescale: 44100,
            initial_padding: 1024,
            index: vec![
                IndexEntry {
                    timestamp: -1024,
                    ..IndexEntry::default()
                },
                IndexEntry {
                    timestamp: 0,
                    ..IndexEntry::default()
                },
                IndexEntry {
                    timestamp: 1024,
                    ..IndexEntry::default()
                },
                IndexEntry {
                    timestamp: 2048,
                    ..IndexEntry::default()
                },
            ],
            ..Track::default()
        };
        // initial_padding 1024 minus the offset from the first index sample.
        assert_eq!(mov_get_skip_samples(&track, 0), 1024);
        assert_eq!(mov_get_skip_samples(&track, 1), 0);
        assert_eq!(mov_get_skip_samples(&track, 2), 0);
        // Non-audio streams never skip samples.
        let video = Track {
            codec_id: AV_CODEC_ID_HEVC,
            handler: *b"vide",
            ..Track::default()
        };
        assert_eq!(mov_get_skip_samples(&video, 0), 0);
    }

    #[test]
    fn mov_skip_multiple_stsd_branches() {
        let tag = |s: &[u8; 4]| u32::from_le_bytes(*s);
        // Default (video_codec_id == 0): differing fourccs are skipped.
        assert!(MovDemuxer::mov_skip_multiple_stsd(
            0,
            tag(b"avc1"),
            tag(b"hev1")
        ));
        // With a matching video_codec_id the entry is kept.
        assert!(!MovDemuxer::mov_skip_multiple_stsd(
            AV_CODEC_ID_HEVC,
            tag(b"avc1"),
            tag(b"hev1")
        ));
        assert!(MovDemuxer::mov_skip_multiple_stsd(
            AV_CODEC_ID_H264,
            tag(b"avc1"),
            tag(b"hev1")
        ));
        // AVID 1:1, ProRes and DV exceptions.
        assert!(!MovDemuxer::mov_skip_multiple_stsd(
            0,
            tag(b"AV1x"),
            tag(b"AVup")
        ));
        assert!(!MovDemuxer::mov_skip_multiple_stsd(
            0,
            tag(b"apcn"),
            tag(b"avc1")
        ));
        assert!(!MovDemuxer::mov_skip_multiple_stsd(
            0,
            tag(b"dvpp"),
            tag(b"avc1")
        ));
        // First tag jpeg: default allows the next entry, an explicit
        // video_codec_id uses the codec match instead.
        assert!(!MovDemuxer::mov_skip_multiple_stsd(
            0,
            tag(b"jpeg"),
            tag(b"avc1")
        ));
        assert!(MovDemuxer::mov_skip_multiple_stsd(
            AV_CODEC_ID_HEVC,
            tag(b"jpeg"),
            tag(b"avc1")
        ));
    }
}
