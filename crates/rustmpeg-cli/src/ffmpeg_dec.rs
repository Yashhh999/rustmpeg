//! Port of `fftools/ffmpeg_dec.c` from FFmpeg release/9.1.
//!
//! The C file is the decoder wrapper of the fftools scheduler: it owns a
//! `DecoderPriv` (decoder context, timestamp history, subtitle fix-up
//! state), a worker thread (`decoder_thread`) that pulls packets from the
//! scheduler, decodes them, and pushes frames downstream with
//! `sch_dec_send()`. This CLI is synchronous and frame-centric, so the
//! port keeps the *function structure and state machine* while mapping
//! the infrastructure:
//!
//! | ffmpeg_dec.c                         | here                                       |
//! |--------------------------------------|--------------------------------------------|
//! | `AVCodecContext *dec_ctx`             | `DecoderPriv::par: AVCodecParameters` + `codec` |
//! | `avcodec_alloc_context3`              | `AVCodecParameters::clone`                 |
//! | `avcodec_parameters_to_context`       | the parameter clone                        |
//! | `avcodec_open2`                      | `rustmpeg_codec_core::traits::Decoder::open` |
//! | `avcodec_send_packet`/`receive_frame` | the same-shaped trait methods              |
//! | `Scheduler *sch`, `sch_dec_send`      | `DecoderPriv::frames` sink (`VecDeque`)     |
//! | `decoder_thread()` worker            | [`DecoderPriv::decoder_thread`] (synchronous) |
//! | `AVDictionary *decoder_opts`          | [`AVDictionary`] applied to the fields the local model has |
//! | `AVFrame *frame` / `AVPacket *pkt`     | values passed through the trait            |
//! | `FrameData` in `frame->opaque_ref`     | [`DecFrameOpaque`] (FrameData + view mask)  |
//! | `frame->opaque` (view output mask)     | `DecFrameOpaque::outputs_mask`              |
//! | `AVSubtitle` wrapped in `frame->buf[0]`| [`AVSubtitle`] values in `subtitles` sink   |
//! | hwaccel / hw frames setup             | kept as data fields; no device setup        |
//! | `AVCodecContext.get_format/get_buffer2`| [`DecoderPriv::get_format`]/[`get_buffer`] (no hw fmts) |
//! | multiview `view_ids` AVOption         | `view_ids` field (the decoder's requested views) |
//!
//! Ported literally: `audio_samplerate_update()`, `audio_ts_process()`,
//! `video_duration_estimate()`, `video_frame_process()` (minus hwaccel),
//! `copy_av_subtitle()`, `process_subtitle()`'s `-fix_sub_duration`
//! buffering/rewrite, `fix_sub_duration_heartbeat()`,
//! `transcode_subtitles()`'s control flow, `packet_decode()`'s send/receive
//! loop and error handling, `dec_open()`'s parameter/timebase setup,
//! `dec_init()`/`dec_create()`/`dec_filter_add()`/`dec_request_view()` and
//! `decoder_thread()`'s flush/EOF state machine.
//!
//! ## Documented limits
//!
//! * Hardware acceleration is not supported by this CLI (see
//!   `ffmpeg_hw.c`, tracked separately): `hwaccel_*` fields are kept, but
//!   `hw_device_setup_for_decode()`, `hwaccel_retrieve_data()` and the
//!   hw-format branches of `get_format()` have no local device model.
//!   `get_format()` therefore returns the first offered format, like the
//!   upstream loop does once it reaches the first software format.
//! * `avcodec_receive_frame_flags()` and `AV_CODEC_RECEIVE_FRAME_FLAG_SYNCHRONOUS`
//!   do not exist on the local `Decoder` trait; the first receive is
//!   synchronous anyway in a single-threaded CLI.
// * The local `AVPacket` has no `opaque` field, so `PKT_OPAQUE_SUB_HEARTBEAT`
//!   / `PKT_OPAQUE_FIX_SUB_DURATION` travel as [`PacketOpaque`] arguments
//!   (same pattern as `FrameData` in `ffmpeg.rs`).
//! * Subtitle decoders here are frame-centric (ASS text in plane 0), not
//!   `AVSubtitle`-based: [`AVSubtitle`] is a local model built from a
//!   decoded frame (text rect, pts from the frame/packet, display times
//!   from the packet duration). The `AVBufferRef`-wrapped subtitle inside
//!   an `AVFrame` becomes a plain `AVSubtitle` in the sink queue.
//! * `LatencyProbe` wallclocks and `FrameData` in `opaque_ref` are not
//!   measured; `DecFrameOpaque` carries the decoder fields `FrameData`
//!   models (pts/tb/frame number/bits per raw sample).
//! * `dec_create()` needs output streams that were already opened; the
//!   local CLI records `-dec` groups (`ParsedCommand::decoder_inputs`) but
//!   has no loopback decoder runtime, so the function is ported and
//!   unit-tested against a synthetic muxer only.
//! * `check_avoptions()` is not applied: decoder AVOption tables are not
//!   modelled, so options that [`DecoderPriv::apply_decoder_opts`] does not
//!   consume stay in the dictionary instead of being reported.
//! * `dec_ctx->framerate` maps to the container parameter framerate; local
//!   decoders do not report a codec-level frame rate after opening.

// The ported fftools API surface is intentionally larger than the current
// binary call sites (upstream keeps the same split between always-present
// helpers and conditionally used ones).
#![allow(dead_code)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_desc::avcodec_descriptor_get;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder as AvDecoder};
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_DECODER_NOT_FOUND, AVERROR_INVALIDDATA};
use rustmpeg_util::frame::{
    AVOpaque, av_frame_apply_cropping, av_frame_get_side_data, frame_crop, frame_flag,
    frame_side_data,
};
use rustmpeg_util::mathematics::{
    AvRounding, av_gcd, av_rescale, av_rescale_delta, av_rescale_q, av_rescale_q_rnd,
};
use rustmpeg_util::opt::{AVDictionary, av_dict_get, av_dict_set};
use rustmpeg_util::rational::av_mul_q;
use rustmpeg_util::{AVFrame, AVPacket, AVRational, AVERROR_EOF, AV_NOPTS_VALUE, av_err2str};

use crate::ffmpeg_demux::{
    AV_TIME_BASE, AV_TIME_BASE_Q, AVERROR_EINVAL, AVERROR_ENOSYS, Decoder,
    DecoderOpts, SchedulerNode, decoder_flag, hwaccel_id, sch_node_type,
};
use crate::ffmpeg_enc::FrameData;
use crate::ffmpeg_filter::InputFilterOptions;
use crate::ffmpeg_mux_init::Muxer;
use crate::ffmpeg_opt::{ViewSpecifier, view_specifier_type};

// ---------------------------------------------------------------- constants

/// `PKT_OPAQUE_SUB_HEARTBEAT` (ffmpeg.h).
pub const PKT_OPAQUE_SUB_HEARTBEAT: i32 = 1;
/// `PKT_OPAQUE_FIX_SUB_DURATION` (ffmpeg.h).
pub const PKT_OPAQUE_FIX_SUB_DURATION: i32 = 2;

/// `FRAME_OPAQUE_SUB_HEARTBEAT` (ffmpeg.h `enum FrameOpaque`).
pub const FRAME_OPAQUE_SUB_HEARTBEAT: u32 = 1;
/// `FRAME_OPAQUE_EOF` (ffmpeg.h `enum FrameOpaque`).
pub const FRAME_OPAQUE_EOF: u32 = 2;
/// `FRAME_OPAQUE_SEND_COMMAND` (ffmpeg.h `enum FrameOpaque`).
pub const FRAME_OPAQUE_SEND_COMMAND: u32 = 3;

/// `AV_PIX_FMT_NONE`.
pub const AV_PIX_FMT_NONE: i32 = -1;

/// `AV_SUBTITLE_FMT_*` / `SUBTITLE_*` rectangle types (avcodec.h).
pub mod subtitle_type {
    pub const NONE: i32 = 0;
    pub const BITMAP: i32 = 1;
    pub const TEXT: i32 = 2;
    pub const ASS: i32 = 3;
}

/// `AVPALETTE_SIZE` (avutil/pixfmt.h): bytes of a PAL8 palette.
pub const AVPALETTE_SIZE: usize = 1024;

/// `AV_STEREO3D_VIEW_UNSPEC` (avutil/stereo3d.h).
pub const AV_STEREO3D_VIEW_UNSPEC: u32 = 0;

/// Default of the `max_error_rate` global (ffmpeg_opt.c: `2.0/3`).
pub const DEFAULT_MAX_ERROR_RATE: f32 = 2.0 / 3.0;

/// `AVERROR_EXIT` (libavutil/error.h), re-exported for the thread loop.
pub use rustmpeg_util::error::AVERROR_EXIT;

/// `av_inv_q()` - the local `AVRational` has no inverse helper.
#[must_use]
pub fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

// ------------------------------------------------------------- AVSubtitle

/// `AVSubtitleRect` (avcodec.h) with the data planes as owned byte buffers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVSubtitleRect {
    pub type_: i32,
    pub flags: i32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub nb_colors: i32,
    /// `data[4]` / `linesize[4]`: bitmap planes (0) and palette (1) for
    /// `SUBTITLE_BITMAP`; text (0) for text subtitles.
    pub data: [Option<Vec<u8>>; 4],
    pub linesize: [i32; 4],
    pub text: Option<String>,
    pub ass: Option<String>,
}

/// `AVSubtitle` (avcodec.h): one decoded subtitle.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVSubtitle {
    /// `format`: 0 = bitmap, 1 = text.
    pub format: u16,
    pub start_display_time: u32,
    pub end_display_time: u32,
    pub pts: i64,
    pub rects: Vec<AVSubtitleRect>,
}

impl AVSubtitle {
    /// `AVSubtitle.num_rects` (the C counter is `rects.len()` here).
    #[must_use]
    pub fn num_rects(&self) -> usize {
        self.rects.len()
    }
}

/// `avsubtitle_free()`.
pub fn avsubtitle_free(sub: &mut AVSubtitle) {
    *sub = AVSubtitle::default();
}

/// `copy_av_subtitle()`: deep-copy a subtitle.
pub fn copy_av_subtitle(dst: &mut AVSubtitle, src: &AVSubtitle) -> Result<(), i32> {
    let mut tmp = AVSubtitle {
        format: src.format,
        start_display_time: src.start_display_time,
        end_display_time: src.end_display_time,
        pts: src.pts,
        rects: Vec::new(),
    };

    if src.rects.is_empty() {
        *dst = tmp;
        return Ok(());
    }

    for src_rect in &src.rects {
        let mut dst_rect = AVSubtitleRect {
            type_: src_rect.type_,
            flags: src_rect.flags,
            x: src_rect.x,
            y: src_rect.y,
            w: src_rect.w,
            h: src_rect.h,
            nb_colors: src_rect.nb_colors,
            text: src_rect.text.clone(),
            ass: src_rect.ass.clone(),
            ..Default::default()
        };

        for j in 0..4 {
            // SUBTITLE_BITMAP images are special in the sense that they
            // are like PAL8 images. first pointer to data, second to
            // palette. This makes the size calculation match this.
            let buf_size = if src_rect.type_ == subtitle_type::BITMAP && j == 1 {
                AVPALETTE_SIZE
            } else {
                (src_rect.h.max(0) as usize) * (src_rect.linesize[j].max(0) as usize)
            };

            let Some(src_data) = &src_rect.data[j] else {
                continue;
            };

            // av_memdup(src_rect->data[j], buf_size)
            let mut data = vec![0u8; buf_size];
            let n = buf_size.min(src_data.len());
            data[..n].copy_from_slice(&src_data[..n]);
            dst_rect.data[j] = Some(data);
            dst_rect.linesize[j] = src_rect.linesize[j];
        }

        tmp.rects.push(dst_rect);
    }

    *dst = tmp;
    Ok(())
}

// ---------------------------------------------------------- opaque payloads

/// `enum PacketOpaque` (ffmpeg.h). In C this lives in `pkt->opaque`; the
/// local `AVPacket` has no such field, so it is passed alongside the packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PacketOpaque {
    #[default]
    None,
    SubHeartbeat,
    FixSubDuration,
}

impl PacketOpaque {
    /// The C `(intptr_t)pkt->opaque` value.
    #[must_use]
    pub fn as_i32(self) -> i32 {
        match self {
            Self::None => 0,
            Self::SubHeartbeat => PKT_OPAQUE_SUB_HEARTBEAT,
            Self::FixSubDuration => PKT_OPAQUE_FIX_SUB_DURATION,
        }
    }
}

/// Stand-in for `frame->opaque` + `frame->opaque_ref`: the C code stores the
/// multiview output mask in `opaque` and a `FrameData` in `opaque_ref`. The
/// local `AVOpaque` holds a single `Any` value, so both are merged here.
#[derive(Debug, Clone, Default)]
pub struct DecFrameOpaque {
    /// Multiview output mask (`(uintptr_t)frame->opaque`, 0 = base output).
    pub outputs_mask: u32,
    /// `FrameData` fields filled by the decoder.
    pub fd: FrameData,
    /// `enum FrameOpaque` for synthetic frames (heartbeat / EOF / command).
    pub frame_opaque: u32,
}

/// `frame_data(frame)`: the local `FrameData` carried in `frame.opaque`.
#[must_use]
pub fn frame_data(frame: &AVFrame) -> Option<&FrameData> {
    frame.opaque.get::<DecFrameOpaque>().map(|d| &d.fd)
}

// --------------------------------------------------------- view bookkeeping

/// One requested view and the decoder output it is routed to
/// (`DecoderPriv.views_requested[]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewRequest {
    pub vs: ViewSpecifier,
    pub out_idx: u32,
}

/// `view_map[]`: view ID -> output mask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ViewMapEntry {
    pub id: u32,
    pub out_mask: u64,
}

// ------------------------------------------------------------ DecoderPriv

/// `DecoderPriv` + `Decoder` (ffmpeg_dec.c / ffmpeg.h) folded into one
/// struct, as the Rust CLI has no AVClass/log-parent/thread machinery to
/// keep separate.
pub struct DecoderPriv {
    /// `Decoder dec`: counters and subtitle header shared with fftools.
    pub dec: Decoder,
    /// `Decoder.subtitle_header_size`: not modelled on the local
    /// `ffmpeg_demux::Decoder`, so the wrapper keeps it.
    pub subtitle_header_size: i32,

    /// `AVCodecContext` + `AVCodec` instance.
    pub codec: Option<Box<dyn AvDecoder>>,
    /// `dec_ctx` parameters (AVCodecParameters is the local stand-in).
    pub par: AVCodecParameters,
    /// Resolved codec id / descriptor name / media type.
    pub codec_id: i32,
    pub codec_name: &'static str,
    pub codec_type: i32,

    /// `dec_ctx->pkt_timebase`.
    pub pkt_timebase: AVRational,
    /// `dec_ctx->framerate`.
    pub framerate: AVRational,
    /// `dp->framerate_in` (forced or estimated input frame rate).
    pub framerate_in: AVRational,

    /// `dp->sar_override`.
    pub sar_override: AVRational,

    /// `dp->flags` (`DECODER_FLAG_*`).
    pub flags: i32,
    /// `dp->apply_cropping` (the decoder's own cropping is disabled).
    pub apply_cropping: bool,

    // hwaccel fields kept as plain data (no hardware model in this CLI).
    pub hwaccel_pix_fmt: i32,
    pub hwaccel_id: i32,
    pub hwaccel_device_type: i32,
    pub hwaccel_output_format: i32,

    // pts/estimated duration of the last decoded frame
    // * in decoder timebase for video,
    // * in last_frame_tb (may change during decoding) for audio
    pub last_frame_pts: i64,
    pub last_frame_duration_est: i64,
    pub last_frame_tb: AVRational,
    pub last_filter_in_rescale_delta: i64,
    pub last_frame_sample_rate: i32,

    /// Previous decoded subtitles (`sub_prev[2]`) and heartbeat frame.
    pub sub_prev: [Option<AVSubtitle>; 2],
    pub sub_heartbeat: Option<AVSubtitle>,

    /// `sch_dec_send()` sink: frames sent downstream, in order.
    pub frames: VecDeque<AVFrame>,
    /// Subtitle sink (`sch_dec_send` of subtitle frames).
    pub subtitles: VecDeque<AVSubtitle>,
    /// Timestamp of the final EOF frame sent by `decoder_thread()`
    /// (`sch_dec_send` of `FRAME_OPAQUE_EOF`). Recorded instead of queued so
    /// consumers do not mistake it for media data.
    pub eof_ts: Option<(i64, AVRational)>,

    /// This decoder's index in `decoders[]` (-1 before registration).
    pub index: i32,
    /// `dp->sch_idx`: scheduler index of this decoder.
    pub sch_idx: i32,

    pub parent_name: String,
    pub log_name: String,

    /// `multiview_user_config`.
    pub multiview_user_config: bool,
    pub views_requested: Vec<ViewRequest>,
    /// The `view_ids` decoder AVOption (set by `multiview_setup()`).
    pub view_ids: Vec<i32>,
    /// `view_ids_available` / `view_pos_available` decoder options.
    pub view_ids_available: Vec<u32>,
    pub view_pos_available: Vec<u32>,
    /// Whether the decoder exposes the multiview AVOptions at all
    /// (`av_opt_get_array_size()` succeeding in C).
    pub views_opt_present: Option<bool>,
    pub view_map: Vec<ViewMapEntry>,

    /// Standalone decoder init state (`standalone_init`).
    pub standalone_opts: Option<AVDictionary>,
    pub standalone_codec: Option<i32>,

    /// `exit_on_error` global used by the error paths.
    pub exit_on_error: bool,
    /// `max_error_rate` global.
    pub max_error_rate: f32,
    /// Log-level stand-in for `AV_LOG_VERBOSE` lines.
    pub verbose: bool,
    /// `debug_ts` global.
    pub debug_ts: bool,

    /// Internal `dec->frame_num` counter stand-in.
    pub frames_received: u64,
    /// `sch_connect(SCH_ENC(...), SCH_DEC_IN(...))` stand-in for
    /// `dec_create()`: the (output file, output stream) fed by loopback.
    pub loopback: Option<(usize, usize)>,
}

impl DecoderPriv {
    /// `dec_alloc()`: allocate the decoder object. The C version also
    /// registers a scheduler node (`sch_add_dec`); the synchronous CLI has
    /// no scheduler, so the caller assigns `sch_idx`.
    #[must_use]
    pub fn dec_alloc(index: i32) -> Self {
        Self {
            dec: Decoder::default(),
            subtitle_header_size: 0,
            codec: None,
            par: AVCodecParameters::default(),
            codec_id: AV_CODEC_ID_NONE,
            codec_name: "",
            codec_type: AVMEDIA_TYPE_UNKNOWN,
            pkt_timebase: AVRational::new(0, 1),
            framerate: AVRational::new(0, 1),
            framerate_in: AVRational::new(0, 1),
            sar_override: AVRational::new(0, 1),
            flags: 0,
            apply_cropping: false,
            hwaccel_pix_fmt: AV_PIX_FMT_NONE,
            hwaccel_id: hwaccel_id::NONE,
            hwaccel_device_type: 0,
            hwaccel_output_format: AV_PIX_FMT_NONE,
            last_filter_in_rescale_delta: AV_NOPTS_VALUE,
            last_frame_pts: AV_NOPTS_VALUE,
            last_frame_duration_est: 0,
            last_frame_tb: AVRational::new(1, 1),
            last_frame_sample_rate: 0,
            sub_prev: [None, None],
            sub_heartbeat: None,
            frames: VecDeque::new(),
            subtitles: VecDeque::new(),
            eof_ts: None,
            index,
            sch_idx: index,
            parent_name: String::new(),
            log_name: String::new(),
            multiview_user_config: false,
            views_requested: Vec::new(),
            view_ids: Vec::new(),
            view_ids_available: Vec::new(),
            view_pos_available: Vec::new(),
            views_opt_present: None,
            view_map: Vec::new(),
            standalone_opts: None,
            standalone_codec: None,
            exit_on_error: false,
            max_error_rate: DEFAULT_MAX_ERROR_RATE,
            verbose: false,
            debug_ts: false,
            frames_received: 0,
            loopback: None,
        }
    }

    /// `dec_free()`.
    pub fn dec_free(self) {}

    /// `dec_item_name()`: the AVClass item name.
    #[must_use]
    pub fn dec_item_name(&self) -> &str {
        &self.log_name
    }

    // ------------------------------------------------------------ audio TS

    /// `audio_samplerate_update()`: on sample-rate change, choose a new
    /// internal timebase that can represent timestamps from all rates seen
    /// so far and rescale the history into it.
    pub fn audio_samplerate_update(&mut self, frame: &AVFrame) -> AVRational {
        let prev = self.last_frame_tb.den;
        let sr = frame.sample_rate;

        // The C decoder always fills frame->sample_rate; a rate of 0 would
        // make the upstream INT_MAX/sr check divide by zero, so guard it.
        if sr <= 0 {
            return self.last_frame_tb;
        }

        if frame.sample_rate == self.last_frame_sample_rate {
            return self.last_frame_tb;
        }

        let gcd = av_gcd(i64::from(prev), i64::from(sr));

        let tb_new = if prev / gcd as i32 >= i32::MAX / sr {
            eprintln!(
                "Audio timestamps cannot be represented exactly after sample rate change: {} -> {}",
                prev, sr
            );
            // LCM of 192000, 44100, allows to represent all common samplerates
            AVRational::new(1, 28_224_000)
        } else {
            AVRational::new(1, (i64::from(prev) / gcd * i64::from(sr)) as i32)
        };

        // keep the frame timebase if it is strictly better than
        // the samplerate-defined one
        let mut tb_new = tb_new;
        if frame.time_base.num == 1
            && frame.time_base.den > tb_new.den
            && tb_new.den != 0
            && frame.time_base.den % tb_new.den == 0
        {
            tb_new = frame.time_base;
        }

        if self.last_frame_pts != AV_NOPTS_VALUE {
            self.last_frame_pts =
                av_rescale_q(self.last_frame_pts, self.last_frame_tb, tb_new);
        }
        self.last_frame_duration_est =
            av_rescale_q(self.last_frame_duration_est, self.last_frame_tb, tb_new);

        self.last_frame_tb = tb_new;
        self.last_frame_sample_rate = frame.sample_rate;

        tb_new
    }

    /// `audio_ts_process()`: generate/normalize audio frame timestamps.
    pub fn audio_ts_process(&mut self, frame: &mut AVFrame) {
        // AVCodecContext.sample_rate is always set in C; local decoders
        // normally copy it into the frame but fall back to the parameters.
        if frame.sample_rate <= 0 {
            frame.sample_rate = self.par.sample_rate;
        }
        let tb_filter = AVRational::new(1, frame.sample_rate);
        let tb;

        // on samplerate change, choose a new internal timebase for timestamp
        // generation that can represent timestamps from all the samplerates
        // seen so far
        tb = self.audio_samplerate_update(frame);
        let pts_pred = if self.last_frame_pts == AV_NOPTS_VALUE {
            0
        } else {
            self.last_frame_pts + self.last_frame_duration_est
        };

        if frame.pts == AV_NOPTS_VALUE {
            frame.pts = pts_pred;
            frame.time_base = tb;
        } else if self.last_frame_pts != AV_NOPTS_VALUE
            && frame.pts > av_rescale_q_rnd(pts_pred, tb, frame.time_base, AvRounding::Up)
        {
            // there was a gap in timestamps, reset conversion state
            self.last_filter_in_rescale_delta = AV_NOPTS_VALUE;
        }

        frame.pts = av_rescale_delta(
            frame.time_base,
            frame.pts,
            tb,
            frame.nb_samples,
            &mut self.last_filter_in_rescale_delta,
            tb,
        );

        self.last_frame_pts = frame.pts;
        self.last_frame_duration_est =
            av_rescale_q(i64::from(frame.nb_samples), tb_filter, tb);

        // finally convert to filtering timebase
        frame.pts = av_rescale_q(frame.pts, tb, tb_filter);
        frame.duration = i64::from(frame.nb_samples);
        frame.time_base = tb_filter;
    }

    // ------------------------------------------------------------ video TS

    /// `video_duration_estimate()`: estimate the duration of a decoded
    /// video frame for timestamp extrapolation.
    #[must_use]
    pub fn video_duration_estimate(&self, frame: &AVFrame) -> i64 {
        let ts_unreliable = self.flags & decoder_flag::TS_UNRELIABLE != 0;
        let fr_forced = self.flags & decoder_flag::FRAMERATE_FORCED != 0;
        let mut codec_duration = 0i64;
        // difference between this and last frame's timestamps
        let ts_diff = if frame.pts != AV_NOPTS_VALUE && self.last_frame_pts != AV_NOPTS_VALUE {
            frame.pts - self.last_frame_pts
        } else {
            -1
        };

        // frame duration is unreliable (typically guessed by lavf) when it is
        // equal to 1 and the actual duration of the last frame is more than 2x
        // larger
        let duration_unreliable =
            frame.duration == 1 && ts_diff > 2 * frame.duration;

        // prefer frame duration for containers with timestamps
        if fr_forced
            || (frame.duration > 0 && !ts_unreliable && !duration_unreliable)
        {
            return frame.duration;
        }

        if self.framerate.den != 0 && self.framerate.num != 0 {
            let fields = i64::from(frame.repeat_pict) + 2;
            let field_rate = av_mul_q(self.framerate, AVRational::new(2, 1));
            codec_duration = av_rescale_q(fields, av_inv_q(field_rate), frame.time_base);
        }

        // prefer codec-layer duration for containers without timestamps
        if codec_duration > 0 && ts_unreliable {
            return codec_duration;
        }

        // when timestamps are available, repeat last frame's actual duration
        // (i.e. pts difference between this and last frame)
        if ts_diff > 0 {
            return ts_diff;
        }

        // try frame/codec duration
        if frame.duration > 0 {
            return frame.duration;
        }
        if codec_duration > 0 {
            return codec_duration;
        }

        // try average framerate
        if self.framerate_in.num != 0 && self.framerate_in.den != 0 {
            let d = av_rescale_q(1, av_inv_q(self.framerate_in), frame.time_base);
            if d > 0 {
                return d;
            }
        }

        // last resort is last frame's estimated duration, and 1
        self.last_frame_duration_est.max(1)
    }

    /// `video_frame_process()`: timestamp fixup, SAR override, cropping and
    /// multiview output mask. The hwaccel download branch is absent (no
    /// hardware formats in this CLI).
    pub fn video_frame_process(
        &mut self,
        frame: &mut AVFrame,
        outputs_mask: &mut u32,
    ) -> Result<(), i32> {
        // frame->pts = frame->best_effort_timestamp;
        // Local decoders fill pts where avcodec_receive_frame fills
        // best_effort_timestamp; only override when the decoder set it.
        if frame.best_effort_timestamp != AV_NOPTS_VALUE {
            frame.pts = frame.best_effort_timestamp;
        }

        // forced fixed framerate
        if self.flags & decoder_flag::FRAMERATE_FORCED != 0 {
            frame.pts = AV_NOPTS_VALUE;
            frame.duration = 1;
            frame.time_base = av_inv_q(self.framerate_in);
        }

        // no timestamp available - extrapolate from previous frame duration
        if frame.pts == AV_NOPTS_VALUE {
            frame.pts = if self.last_frame_pts == AV_NOPTS_VALUE {
                0
            } else {
                self.last_frame_pts + self.last_frame_duration_est
            };
        }

        // update timestamp history
        self.last_frame_duration_est = self.video_duration_estimate(frame);
        self.last_frame_pts = frame.pts;
        self.last_frame_tb = frame.time_base;

        if self.debug_ts {
            eprintln!(
                "decoder -> pts:{} pts_time:{} pkt_dts:{} pkt_dts_time:{} duration:{} duration_time:{} keyframe:{} frame_type:{} time_base:{}/{}",
                crate::ffmpeg_mux::av_ts2str(frame.pts),
                crate::ffmpeg_mux::av_ts2timestr(frame.pts, frame.time_base),
                crate::ffmpeg_mux::av_ts2str(frame.pkt_dts),
                crate::ffmpeg_mux::av_ts2timestr(frame.pkt_dts, frame.time_base),
                crate::ffmpeg_mux::av_ts2str(frame.duration),
                crate::ffmpeg_mux::av_ts2timestr(frame.duration, frame.time_base),
                i32::from(frame.flags & frame_flag::KEY != 0),
                frame.pict_type,
                frame.time_base.num,
                frame.time_base.den
            );
        }

        if self.sar_override.num != 0 {
            frame.sample_aspect_ratio = self.sar_override;
        }

        if self.apply_cropping {
            // lavfi does not require aligned frame data
            let ret = av_frame_apply_cropping(frame, frame_crop::UNALIGNED);
            if ret < 0 {
                eprintln!("Error applying decoder cropping");
                return Err(ret);
            }
        }

        if let Some(d) = frame.opaque.get::<DecFrameOpaque>() {
            if d.outputs_mask != 0 {
                *outputs_mask = d.outputs_mask;
            }
        }

        Ok(())
    }

    // ---------------------------------------------------------- subtitles

    /// `process_subtitle()`: with `-fix_sub_duration`, hold one subtitle back
    /// so its end time can be capped by the next subtitle's start, then send
    /// the previous one downstream.
    pub fn process_subtitle(&mut self, subtitle: AVSubtitle) -> Result<(), i32> {
        if self.flags & decoder_flag::FIX_SUB_DURATION != 0 {
            let mut end: i32 = 1;
            if let Some(prev) = self.sub_prev[0].as_mut() {
                end = av_rescale(subtitle.pts - prev.pts, 1000, i64::from(AV_TIME_BASE)) as i32;
                if end < prev.end_display_time as i32 {
                    if self.verbose {
                        eprintln!(
                            "Subtitle duration reduced from {} to {}{}",
                            prev.end_display_time,
                            end,
                            if end <= 0 { ", dropping it" } else { "" }
                        );
                    }
                    prev.end_display_time = end.max(0) as u32;
                }
            }

            // av_frame_unref(dp->sub_prev[1]); av_frame_move_ref(dp->sub_prev[1], frame)
            self.sub_prev[1] = None;
            self.sub_prev[1] = Some(subtitle);

            // frame = dp->sub_prev[0]; FFSWAP(sub_prev[0], sub_prev[1])
            let frame = self.sub_prev[0].take();
            let other = self.sub_prev[1].take();
            self.sub_prev[0] = other;
            self.sub_prev[1] = frame.clone();
            // after the swap sub_prev[1] is the frame that was sent (and would
            // be unref'd by the next call), so keep the observable state:
            // sub_prev[0] = current, and the previous one goes downstream.

            if end <= 0 {
                return Ok(());
            }

            if let Some(f) = frame {
                self.subtitles.push_back(f);
            }
            return Ok(());
        }

        if subtitle.num_rects() > 0 {
            self.subtitles.push_back(subtitle);
        }
        Ok(())
    }

    /// `fix_sub_duration_heartbeat()`: shorten the held subtitle at a
    /// heartbeat timestamp and send it.
    pub fn fix_sub_duration_heartbeat(&mut self, signal_pts: i64) -> Result<(), i32> {
        let prev_subtitle = self.sub_prev[0].clone();

        let Some(prev) = prev_subtitle else {
            return Ok(());
        };
        if self.flags & decoder_flag::FIX_SUB_DURATION == 0
            || prev.num_rects() == 0
            || signal_pts <= prev.pts
        {
            return Ok(());
        }

        self.sub_heartbeat = None;
        let mut subtitle = AVSubtitle::default();
        copy_av_subtitle(&mut subtitle, &prev)?;
        self.sub_heartbeat = Some(subtitle);

        let mut heartbeat = self.sub_heartbeat.clone().unwrap_or_default();
        heartbeat.pts = signal_pts;

        self.process_subtitle(heartbeat)
    }

    /// `transcode_subtitles()`: decode one subtitle packet (or flush) and
    /// route the result through `process_subtitle()`.
    pub fn transcode_subtitles(
        &mut self,
        pkt: Option<&AVPacket>,
        opaque: PacketOpaque,
    ) -> Result<(), i32> {
        if let Some(p) = pkt {
            match opaque {
                PacketOpaque::SubHeartbeat => {
                    let sub = AVSubtitle {
                        pts: p.pts,
                        ..Default::default()
                    };
                    // frame->time_base = pkt->time_base; frame->opaque =
                    // FRAME_OPAQUE_SUB_HEARTBEAT: the frame fields travel with
                    // the subtitle in the local sink.
                    let _ = p.time_base;
                    self.subtitles.push_back(sub);
                    return Ok(());
                }
                PacketOpaque::FixSubDuration => {
                    return self.fix_sub_duration_heartbeat(av_rescale_q(
                        p.pts,
                        p.time_base,
                        AV_TIME_BASE_Q,
                    ));
                }
                PacketOpaque::None => {}
            }
        }

        let codec = self.codec.as_mut().ok_or(AVERROR_BUG)?;
        if let Err(ret) = codec.send_packet(pkt) {
            if ret != AVERROR_EOF {
                eprintln!("Error decoding subtitles: {}", av_err2str(ret));
                self.dec.decode_errors += 1;
                return if self.exit_on_error { Err(ret) } else { Ok(()) };
            }
        }

        loop {
            match self.codec.as_mut().unwrap().receive_frame() {
                Ok(frame) => {
                    self.dec.frames_decoded += 1;
                    let sub = self.subtitle_from_frame(&frame, pkt);
                    return self.process_subtitle(sub);
                }
                Err(e) if e == AVERROR_EAGAIN => {
                    // !got_output: return pkt ? 0 : AVERROR_EOF
                    return if pkt.is_some() { Ok(()) } else { Err(AVERROR_EOF) };
                }
                Err(e) if e == AVERROR_EOF => return Err(AVERROR_EOF),
                Err(e) => {
                    eprintln!("Error decoding subtitles: {}", av_err2str(e));
                    self.dec.decode_errors += 1;
                    return if self.exit_on_error { Err(e) } else { Ok(()) };
                }
            }
        }
    }

    /// Build the local `AVSubtitle` model from a frame-centric subtitle
    /// decoder output (ASS text in plane 0).
    fn subtitle_from_frame(&self, frame: &AVFrame, pkt: Option<&AVPacket>) -> AVSubtitle {
        let text = String::from_utf8_lossy(frame.plane(0)).into_owned();

        // ff_decode_subtitle2(): sub->pts = av_rescale_q(pkt->pts,
        // pkt->time_base, AV_TIME_BASE_Q).
        let (pts_raw, tb) = if frame.pts != AV_NOPTS_VALUE {
            let tb = if frame.time_base.den != 0 {
                frame.time_base
            } else {
                self.pkt_timebase
            };
            (frame.pts, tb)
        } else if let Some(p) = pkt {
            let tb = if p.time_base.den != 0 {
                p.time_base
            } else {
                self.pkt_timebase
            };
            (p.pts, tb)
        } else {
            (AV_NOPTS_VALUE, AVRational::new(0, 1))
        };
        let pts = if pts_raw == AV_NOPTS_VALUE {
            AV_NOPTS_VALUE
        } else if tb.den != 0 {
            av_rescale_q(pts_raw, tb, AV_TIME_BASE_Q)
        } else {
            pts_raw
        };

        // Display times: the local text decoders produce ASS markup without
        // start/end times, so the packet duration (when the demuxer knows
        // it) becomes end_display_time in milliseconds.
        let duration_ms = match (frame.duration, pkt) {
            (d, _) if d > 0 && frame.time_base.den != 0 => {
                av_rescale_q(d, frame.time_base, AV_TIME_BASE_Q) / 1000
            }
            (_, Some(p)) if p.duration > 0 && p.time_base.den != 0 => {
                av_rescale_q(p.duration, p.time_base, AV_TIME_BASE_Q) / 1000
            }
            _ => 0,
        };

        let rect = AVSubtitleRect {
            type_: subtitle_type::ASS,
            ass: Some(text),
            ..Default::default()
        };

        AVSubtitle {
            format: 0,
            start_display_time: 0,
            end_display_time: duration_ms.max(0) as u32,
            pts,
            rects: vec![rect],
        }
    }

    // ------------------------------------------------------- packet decode

    /// `packet_decode()` for a packet with no `opaque` marker.
    pub fn packet_decode(&mut self, pkt: Option<&AVPacket>) -> Result<(), i32> {
        self.packet_decode_with(pkt, PacketOpaque::None)
    }

    /// `packet_decode()`: send one packet (or NULL to flush) and drain every
    /// frame the decoder produces, applying the audio/video timestamp
    /// processing and pushing the results to the sink.
    pub fn packet_decode_with(
        &mut self,
        pkt: Option<&AVPacket>,
        opaque: PacketOpaque,
    ) -> Result<(), i32> {
        if self.codec_type == AVMEDIA_TYPE_SUBTITLE {
            return self.transcode_subtitles(pkt, opaque);
        }

        // With fate-indeo3-2, we're getting 0-sized packets before EOF for
        // some reason. This seems like a semi-critical bug. Don't trigger
        // EOF, and skip the packet.
        if pkt.is_some_and(|p| p.size() == 0) {
            return Ok(());
        }

        // input timestamps are unreliable (guessed by demuxer)
        let mut ts_unreliable_pkt: Option<AVPacket> = None;
        if let Some(p) = pkt {
            if self.flags & decoder_flag::TS_UNRELIABLE != 0 {
                let mut q = p.clone();
                q.pts = AV_NOPTS_VALUE;
                q.dts = AV_NOPTS_VALUE;
                ts_unreliable_pkt = Some(q);
            }
        }
        let pkt = ts_unreliable_pkt.as_ref().or(pkt);

        // fd->wallclock[LATENCY_PROBE_DEC_PRE] = av_gettime_relative():
        // packets carry no FrameData here, so latency probes are not measured.

        let codec = self.codec.as_mut().ok_or(AVERROR_BUG)?;
        if let Err(ret) = codec.send_packet(pkt) {
            if !(ret == AVERROR_EOF && pkt.is_none()) {
                // In particular, we don't expect AVERROR(EAGAIN), because we
                // read all decoded frames with receive_frame() until done.
                if ret == AVERROR_EAGAIN {
                    eprintln!(
                        "A decoder returned an unexpected error code. This is a bug, please report it."
                    );
                    return Err(AVERROR_BUG);
                }
                eprintln!(
                    "Error submitting {} to decoder: {}",
                    if pkt.is_some() { "packet" } else { "EOF" },
                    av_err2str(ret)
                );

                if ret == AVERROR_EOF {
                    return Err(ret);
                }

                self.dec.decode_errors += 1;
                if self.exit_on_error {
                    return Err(ret);
                }
            }
        }

        loop {
            let mut outputs_mask: u32 = 1;

            // avcodec_receive_frame_flags(dec, frame, flags) with
            // AV_CODEC_RECEIVE_FRAME_FLAG_SYNCHRONOUS on the first frame: the
            // local trait has no flags and the CLI is single-threaded.
            let mut frame = match self.codec.as_mut().unwrap().receive_frame() {
                Ok(f) => f,
                Err(ret) if ret == AVERROR_EAGAIN => {
                    // should never happen during flushing
                    debug_assert!(pkt.is_some());
                    return Ok(());
                }
                Err(ret) if ret == AVERROR_EOF => return Err(ret),
                Err(ret) => {
                    eprintln!("Decoding error: {}", av_err2str(ret));
                    self.dec.decode_errors += 1;
                    if self.exit_on_error {
                        return Err(ret);
                    }
                    continue;
                }
            };

            if frame.decode_error_flags != 0 || frame.flags & frame_flag::CORRUPT != 0 {
                eprintln!("corrupt decoded frame");
                if self.exit_on_error {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            self.frames_received += 1;

            // AVFrame.duration is the 9.1 field; local decoders still fill
            // the legacy pkt_duration name for the same value.
            if frame.duration == 0 && frame.pkt_duration != 0 {
                frame.duration = frame.pkt_duration;
            }

            let mut dfo = DecFrameOpaque {
                outputs_mask: 1,
                fd: FrameData {
                    dec_pts: frame.pts,
                    dec_tb: self.pkt_timebase,
                    dec_frame_num: self.frames_received as i64 - 1,
                    bits_per_raw_sample: self.par.bits_per_raw_sample,
                    ..Default::default()
                },
                frame_opaque: 0,
            };

            // fd->wallclock[LATENCY_PROBE_DEC_POST] = av_gettime_relative();
            self.get_buffer(&mut frame, &mut dfo);

            // get_buffer() stores the multiview mask in frame->opaque before
            // the frame is processed (C sets it during decoding).
            frame.opaque = AVOpaque::new(dfo.clone());
            frame.time_base = self.pkt_timebase;

            if self.codec_type == AVMEDIA_TYPE_AUDIO {
                self.dec.samples_decoded += frame.nb_samples.max(0) as u64;
                self.audio_ts_process(&mut frame);
            } else {
                self.video_frame_process(&mut frame, &mut outputs_mask)
                    .map_err(|ret| {
                        eprintln!("Error while processing the decoded data");
                        ret
                    })?;
            }

            dfo.outputs_mask = outputs_mask;
            frame.opaque = AVOpaque::new(dfo);

            self.dec.frames_decoded += 1;

            // for (i = 0; i < popcount(outputs_mask); i++) { pos = tz(...); ...
            let mut mask = outputs_mask;
            while mask != 0 {
                let pos = mask.trailing_zeros();
                mask &= !(1u32 << pos);
                // sch_dec_send() consumes the frame in C; the local sink
                // takes a refcounted clone, which av_frame_ref makes cheap.
                self.send_frame(pos, frame.clone_ref());
            }
        }
    }

    /// `sch_dec_send()` sink: queue a frame for output `pos`. The CLI has a
    /// single downstream consumer per decoder, so all outputs share one
    /// queue in order (documented).
    pub fn send_frame(&mut self, pos: u32, frame: AVFrame) {
        let _ = pos;
        self.frames.push_back(frame);
    }

    /// Pop the next decoded frame from the sink.
    pub fn receive_frame(&mut self) -> Option<AVFrame> {
        self.frames.pop_front()
    }

    /// Drain every decoded frame.
    pub fn take_frames(&mut self) -> Vec<AVFrame> {
        self.frames.drain(..).collect()
    }

    /// Drain every decoded subtitle.
    pub fn take_subtitles(&mut self) -> Vec<AVSubtitle> {
        self.subtitles.drain(..).collect()
    }

    // -------------------------------------------------------------- open

    /// `dec_standalone_open()`: lazily initialize a standalone decoder from
    /// the first packet. The C version reads the codec parameters from
    /// `pkt->opaque_ref` (`FrameData::par_enc`); the local caller passes them.
    pub fn dec_standalone_open(
        &mut self,
        pkt: &AVPacket,
        par_enc: Option<&AVCodecParameters>,
    ) -> Result<(), i32> {
        let par = par_enc.ok_or(AVERROR_BUG)?;

        let codec_id = self.standalone_codec.unwrap_or(par.codec_id);
        if crate::ffmpeg_dec::find_decoder(codec_id).is_none() {
            let desc = avcodec_descriptor_get(codec_id);
            eprintln!(
                "Cannot find a decoder for codec ID '{}'",
                desc.map_or("?", |d| d.name)
            );
            return Err(AVERROR_DECODER_NOT_FOUND);
        }

        let o = DecoderOpts {
            name: format!("dec{}", self.index),
            codec: Some(codec_id),
            par: Some(par.clone()),
            time_base: pkt.time_base,
            ..Default::default()
        };

        let mut opts = self.standalone_opts.take();
        let ret = self.dec_open(&o, &mut opts, None);
        self.standalone_opts = opts;
        ret
    }

    /// `dec_thread_set_name()`: build the thread name (truncated to 15 bytes
    /// like `char name[16]`). Threads are not modelled, so the name is
    /// returned and kept in `log_name`.
    #[must_use]
    pub fn dec_thread_set_name(&self) -> String {
        let mut name = String::from("dec");

        if self.index >= 0 {
            name.push_str(&self.index.to_string());
        } else if !self.parent_name.is_empty() {
            name.push_str(&self.parent_name);
        }

        // C: if (dp->dec_ctx) ... ":%s", dp->dec_ctx->codec->name
        if !self.codec_name.is_empty() {
            name.push(':');
            name.push_str(self.codec_name);
        }

        name.truncate(15);
        name
    }

    /// `decoder_thread()` mapped to a synchronous call: feed every packet,
    /// then the flush packet, then EOF, following the C loop's
    /// `input_status`/`flush_buffers` state machine.
    pub fn decoder_thread<I>(&mut self, packets: I) -> Result<(), i32>
    where
        I: IntoIterator<Item = AVPacket>,
    {
        // sch_dec_receive() sequence: packets, one flush packet, EOF.
        let mut queue: VecDeque<DecInput> = packets.into_iter().map(DecInput::Packet).collect();
        queue.push_back(DecInput::Flush);
        queue.push_back(DecInput::Eof);

        let mut ret: i32 = 0;
        let mut input_status: i32 = 0;

        while input_status >= 0 {
            let input = queue.pop_front().unwrap_or(DecInput::Eof);
            // input_status = sch_dec_receive(): AVERROR_EOF once the scheduler
            // has no more packets.
            input_status = match input {
                DecInput::Eof => AVERROR_EOF,
                _ => 0,
            };
            let (pkt, have_data) = match &input {
                DecInput::Packet(p) => (Some(p.clone()), true),
                DecInput::Flush | DecInput::Eof => (None, false),
            };
            let mut flush_buffers = input_status >= 0 && !have_data;

            if !have_data && self.verbose {
                eprintln!(
                    "Decoder thread received {} packet",
                    if flush_buffers { "flush" } else { "EOF" }
                );
            }

            // this is a standalone decoder that has not been initialized yet
            if self.codec.is_none() {
                if flush_buffers {
                    continue;
                }
                if input_status < 0 {
                    eprintln!("Cannot initialize a standalone decoder");
                    ret = input_status;
                    break;
                }
                if let Err(e) = self.dec_standalone_open(pkt.as_ref().unwrap(), None) {
                    ret = e;
                    break;
                }
            }

            ret = match self.packet_decode(pkt.as_ref()) {
                Ok(()) => 0,
                Err(e) => e,
            };

            // AVERROR_EOF  - EOF from the decoder
            // AVERROR_EXIT - EOF from the scheduler
            // we treat them differently when flushing
            if ret == AVERROR_EXIT {
                ret = AVERROR_EOF;
                flush_buffers = false;
            }

            if ret == AVERROR_EOF {
                if self.verbose {
                    eprintln!(
                        "Decoder returned EOF, {}",
                        if flush_buffers { "resetting" } else { "finishing" }
                    );
                }

                if !flush_buffers {
                    break;
                }

                // report last frame duration to the scheduler
                if self.codec_type == AVMEDIA_TYPE_AUDIO {
                    self.eof_ts = Some((
                        self.last_frame_pts + self.last_frame_duration_est,
                        self.last_frame_tb,
                    ));
                }

                if let Some(c) = self.codec.as_mut() {
                    c.flush();
                }
            } else if ret < 0 {
                eprintln!("Error processing packet in decoder: {}", av_err2str(ret));
                break;
            }
        }

        // EOF is normal thread termination
        if ret == AVERROR_EOF {
            ret = 0;
        }

        // on success send EOF timestamp to our downstreams
        if ret >= 0 {
            let mut eof_frame = AVFrame::new();

            eof_frame.opaque = AVOpaque::new(DecFrameOpaque {
                outputs_mask: 1,
                fd: FrameData::default(),
                frame_opaque: FRAME_OPAQUE_EOF,
            });
            eof_frame.pts = if self.last_frame_pts == AV_NOPTS_VALUE {
                AV_NOPTS_VALUE
            } else {
                self.last_frame_pts + self.last_frame_duration_est
            };
            eof_frame.time_base = self.last_frame_tb;

            // sch_dec_send(dp->sch, dp->sch_idx, 0, dt.frame)
            self.eof_ts = Some((eof_frame.pts, eof_frame.time_base));

            let total = self.dec.frames_decoded + self.dec.decode_errors;
            let err_rate = if total != 0 {
                self.dec.decode_errors as f32 / total as f32
            } else {
                0.0
            };
            if err_rate > self.max_error_rate {
                eprintln!(
                    "Decode error rate {} exceeds maximum {}",
                    err_rate, self.max_error_rate
                );
                ret = crate::ffmpeg::FFMPEG_ERROR_RATE_EXCEEDED;
            } else if err_rate != 0.0 {
                eprintln!("Decode error rate {}", err_rate);
            }
        }

        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    // --------------------------------------------------------- multiview

    /// `dec_request_view()`: register a requested view and return the
    /// scheduler source node it is decoded from.
    pub fn dec_request_view(
        &mut self,
        vs: Option<&ViewSpecifier>,
    ) -> Result<SchedulerNode, i32> {
        if self.multiview_user_config {
            if vs.is_none_or(|v| v.type_ == view_specifier_type::NONE) {
                return Ok(SchedulerNode {
                    type_: sch_node_type::DEC_OUT,
                    idx: self.sch_idx,
                });
            }

            eprintln!(
                "Manually selecting views with -view_ids cannot be combined with view selection via stream specifiers. It is strongly recommended you always use stream specifiers only."
            );
            return Err(AVERROR_EINVAL);
        }

        // when multiview_user_config is not set, NONE specifier is treated
        // as requesting the base view
        let vs = match vs {
            Some(v) if v.type_ != view_specifier_type::NONE => v.clone(),
            _ => ViewSpecifier {
                type_: view_specifier_type::IDX,
                val: 0,
            },
        };

        // check if the specifier matches an already-existing one
        for req in &self.views_requested {
            let vs1 = &req.vs;
            if vs.type_ == vs1.type_
                && (vs.type_ == view_specifier_type::ALL || vs.val == vs1.val)
            {
                return Ok(SchedulerNode {
                    type_: sch_node_type::DEC_OUT,
                    idx: self.sch_idx,
                });
            }
        }

        // we use a bitmask to map view IDs to decoder outputs, which
        // limits the number of outputs allowed
        if self.views_requested.len() >= 64 {
            eprintln!("Too many view specifiers");
            return Err(AVERROR_ENOSYS);
        }

        // GROW_ARRAY(dp->views_requested, dp->nb_views_requested)
        let mut out_idx = 0u32;
        if !self.views_requested.is_empty() {
            // sch_add_dec_output(dp->sch, dp->sch_idx)
            out_idx = self.views_requested.len() as u32;
        }

        self.views_requested.push(ViewRequest { vs, out_idx });

        Ok(SchedulerNode {
            type_: sch_node_type::DEC_OUT,
            idx: self.sch_idx,
        })
    }

    /// `multiview_setup()`: resolve requested views against the views the
    /// codec reports. The `view_ids_available`/`view_pos_available` decoder
    /// AVOptions become plain vectors; `av_opt_set_array()` becomes
    /// `self.view_ids`.
    pub fn multiview_setup(&mut self) -> Result<(), i32> {
        let mut views_wanted: u32 = 0;

        // no views/only base view were requested - do nothing
        if self.views_requested.is_empty()
            || (self.views_requested.len() == 1
                && self.views_requested[0].vs.type_ == view_specifier_type::IDX
                && self.views_requested[0].vs.val == 0)
        {
            return Ok(());
        }

        self.view_map.clear();

        // av_opt_get_array_size(dec_ctx, "view_ids_available"):
        // AVCodecParameters has no AVOptions; an absent option is modelled by
        // `views_opt_present == Some(false)` / None.
        if !self.views_opt_present.unwrap_or(false) {
            eprintln!(
                "Multiview decoding requested, but decoder '{}' does not support it",
                self.codec_name
            );
            return Err(AVERROR_ENOSYS);
        }

        let nb_view_ids_av = self.view_ids_available.len() as u32;
        let (view_ids_av, view_pos_av) = if nb_view_ids_av > 0 {
            if nb_view_ids_av >= 32 {
                eprintln!("Too many views in video: {}", nb_view_ids_av);
                return Err(AVERROR_ENOSYS);
            }
            let ids = self.view_ids_available.clone();
            let pos = if self.view_pos_available.len() == ids.len() {
                self.view_pos_available.clone()
            } else {
                Vec::new()
            };
            (ids, pos)
        } else {
            // assume there is a single view with ID=0
            (vec![0u32], vec![AV_STEREO3D_VIEW_UNSPEC])
        };

        let mut view_map: Vec<ViewMapEntry> = view_ids_av
            .iter()
            .map(|id| ViewMapEntry { id: *id, out_mask: 0 })
            .collect();

        // figure out which views should go to which output
        for (i, req) in self.views_requested.iter().enumerate() {
            let vs = &req.vs;
            match vs.type_ {
                view_specifier_type::IDX => {
                    if vs.val >= nb_view_ids_av {
                        eprintln!(
                            "View with index {} requested, but only {} views available in current video sequence (more views may or may not be available in later sequences).",
                            vs.val, nb_view_ids_av
                        );
                        if self.exit_on_error {
                            return Err(AVERROR_EINVAL);
                        }
                        continue;
                    }
                    views_wanted |= 1 << vs.val;
                    view_map[vs.val as usize].out_mask |= 1u64 << i;
                }
                view_specifier_type::ID => {
                    let mut view_idx = None;
                    for (j, id) in view_ids_av.iter().enumerate() {
                        if *id == vs.val {
                            view_idx = Some(j);
                            break;
                        }
                    }
                    let Some(view_idx) = view_idx else {
                        eprintln!(
                            "View with ID {} requested, but is not available in the video sequence",
                            vs.val
                        );
                        if self.exit_on_error {
                            return Err(AVERROR_EINVAL);
                        }
                        continue;
                    };
                    views_wanted |= 1 << view_idx;
                    view_map[view_idx].out_mask |= 1u64 << i;
                }
                view_specifier_type::POS => {
                    let mut view_idx = None;
                    for (j, pos) in view_pos_av.iter().enumerate() {
                        if *pos == vs.val {
                            view_idx = Some(j);
                            break;
                        }
                    }
                    let Some(view_idx) = view_idx else {
                        eprintln!(
                            "View position '{}' requested, but is not available in the video sequence",
                            vs.val
                        );
                        if self.exit_on_error {
                            return Err(AVERROR_EINVAL);
                        }
                        continue;
                    };
                    views_wanted |= 1 << view_idx;
                    view_map[view_idx].out_mask |= 1u64 << i;
                }
                view_specifier_type::ALL => {
                    views_wanted |= (1u32 << nb_view_ids_av) - 1;
                    for e in &mut view_map {
                        e.out_mask |= 1u64 << i;
                    }
                }
                _ => {}
            }
        }

        if views_wanted == 0 {
            eprintln!("No views were selected for decoding");
            return Err(AVERROR_EINVAL);
        }

        // signal to decoder which views we want
        let mut view_ids = Vec::new();
        let mut wanted = views_wanted;
        while wanted != 0 {
            let pos = wanted.trailing_zeros();
            wanted &= !(1u32 << pos);
            view_ids.push(view_ids_av[pos as usize] as i32);
        }

        // av_opt_set(dec_ctx, "view_ids", NULL, ...); av_opt_set_array(...)
        self.view_ids = view_ids;
        self.view_map = view_map;

        Ok(())
    }

    /// `multiview_check_manual()`: warn when `view_ids` was set by the user.
    pub fn multiview_check_manual(&mut self, dec_opts: Option<&AVDictionary>) {
        if av_dict_get(dec_opts, "view_ids", None, 0).is_some() {
            eprintln!(
                "Manually selecting views with -view_ids is not recommended, use view specifiers instead"
            );
            self.multiview_user_config = true;
        }
    }

    /// `get_format()`: pixel format negotiation callback. Hardware formats
    /// do not exist in this CLI, so the upstream loop breaks on the first
    /// entry; the multiview setup side effect is ported.
    pub fn get_format(&mut self, pix_fmts: &[i32]) -> i32 {
        if let Err(ret) = self.multiview_setup() {
            eprintln!("Error setting up multiview decoding: {}", av_err2str(ret));
            return AV_PIX_FMT_NONE;
        }

        self.hwaccel_pix_fmt = AV_PIX_FMT_NONE;
        // for (p = pix_fmts; *p != AV_PIX_FMT_NONE; p++):
        //   if (!(desc->flags & AV_PIX_FMT_FLAG_HWACCEL)) break;
        // No hw pixel formats are registered locally, so *p is returned.
        pix_fmts.first().copied().unwrap_or(AV_PIX_FMT_NONE)
    }

    /// `get_buffer()`: store the multiview output mask in the frame opaque.
    /// `avcodec_default_get_buffer2()` is the codec's own allocation, which
    /// the local decoders do internally.
    pub fn get_buffer(&mut self, frame: &mut AVFrame, dfo: &mut DecFrameOpaque) {
        if self.view_map.is_empty() {
            return;
        }

        let sd = av_frame_get_side_data(frame, frame_side_data::VIEW_ID);
        let view_id: i32 = match sd {
            Some(sd) => {
                let d = sd.data();
                if d.len() >= 4 {
                    i32::from_ne_bytes([d[0], d[1], d[2], d[3]])
                } else {
                    0
                }
            }
            None => 0,
        };

        for e in &self.view_map {
            if e.id == view_id as u32 {
                dfo.outputs_mask = e.out_mask as u32;
                break;
            }
        }
    }

    /// `hw_device_match_by_codec()` / `hw_device_setup_for_decode()`:
    /// hardware devices are not modelled by this CLI. Returns success with
    /// no device, like upstream when the codec has no hw configuration.
    pub fn hw_device_setup_for_decode(&mut self, _hwaccel_device: Option<&str>) -> Result<(), i32> {
        Ok(())
    }

    /// `dec_open()`: initialize the decoder context from `DecoderOpts` and
    /// open the codec.
    pub fn dec_open(
        &mut self,
        o: &DecoderOpts,
        dec_opts: &mut Option<AVDictionary>,
        mut param_out: Option<&mut AVFrame>,
    ) -> Result<(), i32> {
        self.flags = o.flags;

        let par = o.par.clone().ok_or(AVERROR_BUG)?;
        self.codec_type = par.codec_type;
        self.dec.type_ = par.codec_type;
        self.framerate_in = o.framerate;

        self.hwaccel_id = o.hwaccel_id;
        self.hwaccel_device_type = o.hwaccel_device_type;
        self.hwaccel_output_format = o.hwaccel_output_format;

        let codec_id = o.codec.unwrap_or(par.codec_id);
        self.codec_id = codec_id;
        self.codec_name = avcodec_descriptor_get(codec_id).map_or("unknown", |d| d.name);
        self.log_name = format!("dec:{}", self.codec_name);

        self.parent_name = o.name.clone();

        if par.codec_type == AVMEDIA_TYPE_SUBTITLE
            && (self.flags & decoder_flag::FIX_SUB_DURATION) != 0
        {
            // C allocates sub_prev[2] and sub_heartbeat here; Option fields
            // need no allocation.
            self.sub_prev = [None, None];
            self.sub_heartbeat = None;
        }

        self.sar_override = par.sample_aspect_ratio;

        // dec_ctx = avcodec_alloc_context3(codec) + parameters_to_context
        self.par = par;
        self.pkt_timebase = o.time_base;
        self.framerate = self.par.framerate;

        // dp->dec_ctx->opaque = dp; get_format/get_buffer2: handled in
        // packet_decode after receive_frame (no codec callbacks here).

        if av_dict_get(dec_opts.as_ref(), "threads", None, 0).is_none() {
            av_dict_set(dec_opts, Some("threads"), Some("auto"), 0);
        }

        self.hw_device_setup_for_decode(o.hwaccel_device.as_deref())?;

        // av_opt_set_dict2(dp->dec_ctx, dec_opts, AV_OPT_SEARCH_CHILDREN):
        // the local model has no AVOption tables for decoders. The options
        // that map onto AVCodecParameters fields are applied, the rest stay
        // in the dictionary (consumed ones are removed like av_opt does).
        self.apply_decoder_opts(dec_opts);

        // dp->dec_ctx->flags |= AV_CODEC_FLAG_COPY_OPAQUE: AVOpaque always
        // travels with the frame in the local model.
        // if (o->flags & DECODER_FLAG_BITEXACT) dp->dec_ctx->flags |= AV_CODEC_FLAG_BITEXACT
        // (kept in `flags`, the local codecs have no bit-exact mode).

        // we apply cropping ourselves
        self.apply_cropping = true;
        if let Some(e) = av_dict_get(dec_opts.as_ref(), "apply_cropping", None, 0) {
            self.apply_cropping = e.value.as_deref() != Some("0");
            remove_dict_entry(dec_opts, "apply_cropping");
        }
        // dp->dec_ctx->apply_cropping = 0

        let mut codec = find_decoder(codec_id).ok_or(AVERROR_DECODER_NOT_FOUND)?;
        codec.open(&self.par)?;
        self.codec = Some(codec);

        // hw_device_ctx/extra_hw_frames: no hardware model.

        // subtitle header: AVCodecContext.subtitle_header is filled by the
        // subtitle decoder from extradata (ASS header).
        if self.codec_type == AVMEDIA_TYPE_SUBTITLE && !self.par.extradata.is_empty() {
            self.dec.subtitle_header = self.par.extradata.clone();
            self.subtitle_header_size = self.par.extradata.len() as i32;
        }

        if let Some(out) = param_out.as_deref_mut() {
            if self.codec_type == AVMEDIA_TYPE_AUDIO {
                out.format = self.par.format;
                out.sample_rate = self.par.sample_rate;
                // av_channel_layout_copy(&param_out->ch_layout, &dec_ctx->ch_layout)
                out.ch_layout = if self.par.ch_layout.mask != 0 {
                    rustmpeg_util::AVChannelLayout::from_mask(self.par.ch_layout.mask)
                        .unwrap_or_default()
                } else {
                    rustmpeg_util::AVChannelLayout {
                        nb_channels: self.par.ch_layout.nb_channels,
                        ..Default::default()
                    }
                };
            } else if self.codec_type == AVMEDIA_TYPE_VIDEO {
                out.format = self.par.format;
                out.width = self.par.width;
                out.height = self.par.height;
                out.sample_aspect_ratio = self.par.sample_aspect_ratio;
                out.colorspace = self.par.color_space;
                out.color_range = self.par.color_range;
                out.alpha_mode = 0;
                out.chroma_location = self.par.chroma_location;
            }

            // av_frame_side_data_free + clone_side_data(decoded_side_data):
            // AVCodecParameters carries no side data in the local model.
            out.side_data.clear();
            out.time_base = self.pkt_timebase;
        }

        Ok(())
    }

    /// `av_opt_set_dict2()` stand-in for decoder options: applies the keys
    /// the local `AVCodecParameters` models and removes them from the
    /// dictionary, leaving unknown keys for `check_avoptions()`.
    fn apply_decoder_opts(&mut self, dec_opts: &mut Option<AVDictionary>) {
        let par = &mut self.par;
        let apply_i32 = |opts: &mut Option<AVDictionary>, key: &str, dst: &mut i32| {
            if let Some(e) = av_dict_get(opts.as_ref(), key, None, 0) {
                if let Some(v) = e.value.as_deref().and_then(|v| v.parse().ok()) {
                    *dst = v;
                }
                remove_dict_entry(opts, key);
            }
        };
        apply_i32(dec_opts, "sample_rate", &mut par.sample_rate);
        apply_i32(dec_opts, "ar", &mut par.sample_rate);
        apply_i32(dec_opts, "block_align", &mut par.block_align);
        apply_i32(dec_opts, "bits_per_raw_sample", &mut par.bits_per_raw_sample);
        if let Some(e) = av_dict_get(dec_opts.as_ref(), "channels", None, 0) {
            if let Some(v) = e.value.as_deref().and_then(|v| v.parse().ok()) {
                par.ch_layout.nb_channels = v;
            }
            remove_dict_entry(dec_opts, "channels");
        }
        if let Some(e) = av_dict_get(dec_opts.as_ref(), "ac", None, 0) {
            if let Some(v) = e.value.as_deref().and_then(|v| v.parse().ok()) {
                par.ch_layout.nb_channels = v;
            }
            remove_dict_entry(dec_opts, "ac");
        }
    }

    /// `dec_init()`: allocate and open a decoder from `DecoderOpts`.
    /// Upstream returns the scheduler index; here the initialized object is
    /// returned (scheduler registration is the caller's job).
    pub fn dec_init(
        index: i32,
        o: &DecoderOpts,
        dec_opts: &mut Option<AVDictionary>,
        param_out: Option<&mut AVFrame>,
    ) -> Result<Self, i32> {
        // dec_alloc(&dp, sch, !!(o->flags & DECODER_FLAG_SEND_END_TS))
        let mut dp = Self::dec_alloc(index);

        dp.multiview_check_manual(dec_opts.as_ref());

        dp.dec_open(o, dec_opts, param_out)?;

        Ok(dp)
    }

    /// `dec_create()`: create a standalone decoder that decodes the output of
    /// an existing encoder (`-dec <of>:<ost>` loopback). The scheduler
    /// connection is recorded in `loopback`.
    pub fn dec_create(
        o: &crate::ffmpeg_mux_init::MuxOptions,
        arg: &str,
        muxers: &mut [Muxer],
        dec_opts: Option<&AVDictionary>,
        codec_names: &[String],
    ) -> Result<Self, i32> {
        let mut dp = Self::dec_alloc(-1);

        // dp->index = nb_decoders++: the CLI has at most one standalone
        // decoder, so the counter always yields 0.
        dp.index = 0;
        dp.sch_idx = 0;

        // of_index = strtol(arg, &p, 0)
        let (of_index, used) = crate::ffmpeg_demux::c_strtol(arg, 0);
        if of_index < 0 || of_index as usize >= muxers.len() {
            eprintln!("Invalid output file index '{}' in {}", of_index, arg);
            return Err(AVERROR_EINVAL);
        }
        let of = &mut muxers[of_index as usize];

        // ost_index = strtol(p + 1, NULL, 0)
        let rest = arg.get(used..).unwrap_or("");
        let rest = rest.strip_prefix(':').unwrap_or(rest);
        let (ost_index, _) = crate::ffmpeg_demux::c_strtol(rest, 0);
        if ost_index < 0 || ost_index as usize >= of.of.nb_streams {
            eprintln!("Invalid output stream index '{}' in {}", ost_index, arg);
            return Err(AVERROR_EINVAL);
        }
        let ost = &mut of.of.streams[ost_index as usize].ost;

        if ost.enc.is_none() {
            eprintln!("Output stream {} has no encoder", arg);
            return Err(AVERROR_EINVAL);
        }

        dp.dec.type_ = ost.type_;

        // ret = enc_loopback(ost->enc); sch_connect(sch, SCH_ENC(enc_idx),
        // SCH_DEC_IN(dp->sch_idx))
        if let Some(enc) = ost.enc.as_mut() {
            enc.enc_loopback();
        }
        dp.loopback = Some((of_index as usize, ost_index as usize));

        // av_dict_copy(&dp->standalone_init.opts, o->g->codec_opts, 0)
        rustmpeg_util::opt::av_dict_copy(
            &mut dp.standalone_opts,
            dec_opts,
            0,
        );

        let standalone_opts = dp.standalone_opts.clone();
        dp.multiview_check_manual(standalone_opts.as_ref());

        if let Some(name) = codec_names.last() {
            let Some(desc) = rustmpeg_codec_core::codec_desc::avcodec_descriptor_get_by_name(name)
            else {
                eprintln!("No such decoder: {}", name);
                return Err(AVERROR_DECODER_NOT_FOUND);
            };
            dp.standalone_codec = Some(desc.id);
        }

        let _ = o;
        Ok(dp)
    }

    /// `dec_filter_add()`: bind this decoder to a filtergraph input.
    pub fn dec_filter_add(
        &mut self,
        _ifilter: &crate::ffmpeg_filter::InputFilter,
        opts: &mut InputFilterOptions,
        vs: Option<&ViewSpecifier>,
    ) -> Result<SchedulerNode, i32> {
        let name = format!("dec{}", self.index);
        opts.name = name;
        self.dec_request_view(vs)
    }
}

/// One `sch_dec_receive()` result: a packet, the flush packet, or EOF.
#[derive(Debug, Clone)]
enum DecInput {
    Packet(AVPacket),
    Flush,
    Eof,
}

/// `av_dict_set(&dict, key, NULL, 0)`: remove one key.
fn remove_dict_entry(dict: &mut Option<AVDictionary>, key: &str) {
    av_dict_set(dict, Some(key), None, 0);
}

// ------------------------------------------------------- decoder registry

/// Box a decoder inside its own non-inlined frame.
///
/// Many decoder structs are large (`Mp3Decoder` is ~170 KB) and a debug
/// build keeps a stack slot per match arm in [`find_decoder`]; taking a
/// constructor closure keeps those by-value temporaries out of the caller's
/// frame (the same reason `alloc_swr` exists in `mediatrans`).
#[inline(never)]
fn boxed_decoder<T: AvDecoder + 'static>(f: impl FnOnce() -> T) -> Box<dyn AvDecoder> {
    Box::new(f())
}

/// `Some(Box::new(...))` through [`boxed_decoder`].
macro_rules! dec {
    ($e:expr) => {
        Some(boxed_decoder(|| $e))
    };
}

/// Optional decoder constructor through [`boxed_decoder`].
macro_rules! dec_opt {
    ($e:expr) => {
        $e.map(|d| boxed_decoder(move || d))
    };
}
/// `avcodec_find_decoder()` over the local codec registry. Moved here from
/// `mediatrans` so the decoder wrapper owns decoder lookup; `mediatrans`
/// re-exports it as `make_decoder` for the existing call sites.
pub fn find_decoder(codec_id: i32) -> Option<Box<dyn AvDecoder>> {
    use rustmpeg_codecs_audio as a;
    use rustmpeg_codecs_video as v;

    match codec_id {
        AV_CODEC_ID_AAC => dec!(a::aac::AacDecoder::new()),
        AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_S32LE_PLANAR => dec_opt!(a::pcm::PcmDecoder::new(codec_id)),
        AV_CODEC_ID_ADPCM_IMA_WAV
        | AV_CODEC_ID_ADPCM_IMA_QT
        | AV_CODEC_ID_ADPCM_MS
        | AV_CODEC_ID_ADPCM_YAMAHA => dec!(a::adpcm::AdpcmDecoder::new(codec_id)),
        AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => {
            dec!(a::g711::G711Decoder::new(codec_id))
        }
        AV_CODEC_ID_FLAC => dec!(a::flac::FlacDecoder::new()),
        AV_CODEC_ID_AC3 => dec!(a::ac3::Ac3Decoder::new()),
        AV_CODEC_ID_EAC3 => dec!(a::ac3::Ac3Decoder::new_eac3()),
        AV_CODEC_ID_ILBC => dec!(a::ilbcdec::IlbcDecoder::new()),
        AV_CODEC_ID_MP3 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP1 => {
            dec!(a::mp3::Mp3Decoder::new())
        }
        AV_CODEC_ID_TTA => dec!(a::tta::TtaDecoder::new()),
        AV_CODEC_ID_ADPCM_G726 | AV_CODEC_ID_ADPCM_G726LE => {
            dec!(a::g726::G726Decoder::new(codec_id))
        }
        AV_CODEC_ID_WAVPACK => dec!(a::wavpack::WavpackDecoder::new()),
        AV_CODEC_ID_SBC => dec!(a::sbc::SbcDecoder::new()),
        AV_CODEC_ID_RA_144 => dec!(a::ra144::Ra144Decoder::new()),
        AV_CODEC_ID_G728 => dec!(a::g728::G728Decoder::new()),
        AV_CODEC_ID_NELLYMOSER => dec!(a::nellymoser::NellymoserDecoder::new()),
        AV_CODEC_ID_TWINVQ => dec!(a::twinvq::TwinVqDecoder::new()),
        AV_CODEC_ID_8SVX_FIB => dec!(a::eightsvx::EightSvxDecoder::new()),
        AV_CODEC_ID_INTERPLAY_ACM => {
            dec!(a::interplayacm::InterplayAcmDecoder::new())
        }
        AV_CODEC_ID_EVRC => dec!(a::evrc::EvrcDecoder::new()),
        AV_CODEC_ID_G729 => dec!(a::g729::G729Decoder::new()),
        AV_CODEC_ID_QCELP => dec!(a::qcelp::QcelpDecoder::new()),
        AV_CODEC_ID_SIPR => dec!(a::sipr::SiprDecoder::new()),
        AV_CODEC_ID_ATRAC1 => dec!(a::atrac1::Atrac1Decoder::new()),
        AV_CODEC_ID_AMR_NB => dec!(a::amrnb::AmrNbDecoder::new()),
        AV_CODEC_ID_G723_1 => dec!(a::g723_1::G723Decoder::new()),
        AV_CODEC_ID_APTX => dec!(a::aptx::AptxDecoder::new()),
        AV_CODEC_ID_APTX_HD => dec!(a::aptx::AptxDecoder::new()),
        AV_CODEC_ID_COMFORT_NOISE => dec!(a::cng::CngDecoder::new()),
        AV_CODEC_ID_DSD_MSBF => dec!(a::dsd::DsdDecoder::new()),
        AV_CODEC_ID_GSM | AV_CODEC_ID_GSM_MS => dec!(a::gsm::GsmDecoder::new()),
        AV_CODEC_ID_ADPCM_G722 => dec!(a::g722::G722Decoder::new()),
        AV_CODEC_ID_SHORTEN => dec!(a::shorten::ShortenDecoder::new()),
        AV_CODEC_ID_MJPEG => dec!(v::MjpegDecoder::new()),
        AV_CODEC_ID_SP5X => dec!(v::sp5x::Sp5xDecoder::new()),
        AV_CODEC_ID_ESCAPE130 => dec!(v::escape130::Escape130Decoder::new()),
        AV_CODEC_ID_MOTIONPIXELS => dec!(v::motionpixels::MotionPixelsDecoder::new()),
        AV_CODEC_ID_XAN_WC4 => dec!(v::xxan::XxanDecoder::new()),
        AV_CODEC_ID_AMV => dec!(v::sp5x::Sp5xDecoder::new()),
        AV_CODEC_ID_UTVIDEO => dec!(v::utvideo::UtvideoDecoder::new()),
        AV_CODEC_ID_HUFFYUV | AV_CODEC_ID_FFVHUFF | AV_CODEC_ID_HYMT => {
            dec!(v::huffyuv::HuffyuvDecoder::new(codec_id))
        }
        AV_CODEC_ID_QOI => dec!(v::qoi::QoiDecoder::new()),
        AV_CODEC_ID_ALIAS_PIX => dec!(v::aliaspix::AliasPixDecoder::new()),
        AV_CODEC_ID_MSRLE => dec!(v::msrle::MsrleDecoder::new()),
        AV_CODEC_ID_MSZH | AV_CODEC_ID_ZLIB => dec!(v::lcl::LclDecoder::new(codec_id)),
        AV_CODEC_ID_ADPCM_ADX => dec!(a::adx::AdxDecoder::new()),
        AV_CODEC_ID_DFPWM => dec!(a::dfpwm::DfpwmDecoder::new()),
        AV_CODEC_ID_R210 | AV_CODEC_ID_R10K | AV_CODEC_ID_AVRP => {
            dec!(v::r210::R210Decoder::new(codec_id))
        }
        AV_CODEC_ID_CLJR => dec!(v::cljr::CljrDecoder::new()),
        AV_CODEC_ID_AVUI => dec!(v::avui::AvuiDecoder::new()),
        AV_CODEC_ID_BITPACKED => dec!(v::bitpacked::BitpackedDecoder::new()),
        AV_CODEC_ID_FITS => dec!(v::fits::FitsDecoder::new()),
        AV_CODEC_ID_QOA => dec!(a::qoa::QoaDecoder::new()),
        AV_CODEC_ID_DVAUDIO => dec!(a::dvaudio::DvAudioDecoder::new()),
        AV_CODEC_ID_AMR_WB => dec!(a::amrwb::AmrWbDecoder::new()),
        AV_CODEC_ID_DST => dec!(a::dst::DstDecoder::new()),
        AV_CODEC_ID_TAK => dec!(a::tak::TakDecoder::new()),
        AV_CODEC_ID_KGV1 => dec!(v::kgv1::Kgv1Decoder::new()),
        AV_CODEC_ID_LSCR => dec!(v::lscr::LscrDecoder::new()),
        AV_CODEC_ID_ASV1 | AV_CODEC_ID_ASV2 => {
            dec!(v::asv::AsvDecoder::new(codec_id))
        }
        AV_CODEC_ID_JV => dec!(v::jv::JvDecoder::new()),
        AV_CODEC_ID_GEM => dec!(v::gem::GemDecoder::new()),
        AV_CODEC_ID_PICTOR => dec!(v::pictor::PictorDecoder::new()),
        AV_CODEC_ID_ROQ => dec!(v::roq::RoqDecoder::new()),
        AV_CODEC_ID_MDEC => dec!(v::mdec::MdecDecoder::new()),
        AV_CODEC_ID_LEAD => dec!(v::lead::LeadDecoder::new()),
        AV_CODEC_ID_8BPS => dec!(v::eightbps::EightBpsDecoder::new()),
        AV_CODEC_ID_CDXL => dec!(v::cdxl::CdxlDecoder::new()),
        AV_CODEC_ID_ANM => dec!(v::anm::AnmDecoder::new()),
        AV_CODEC_ID_FLIC => dec!(v::flic::FlicDecoder::new()),
        AV_CODEC_ID_CINEPAK => dec!(v::cinepak::CinepakDecoder::new()),
        AV_CODEC_ID_LOCO => dec!(v::loco::LocoDecoder::new()),
        AV_CODEC_ID_C93 => dec!(v::c93::C93Decoder::new()),
        AV_CODEC_ID_DXA => dec!(v::dxa::DxaDecoder::new()),
        AV_CODEC_ID_ESCAPE124 => dec!(v::escape124::Escape124Decoder::new()),
        AV_CODEC_ID_TMV => dec!(v::tmv::TmvDecoder::new()),
        AV_CODEC_ID_PTX => dec!(v::ptx::PtxDecoder::new()),
        AV_CODEC_ID_AURA2 => dec!(v::aura2::Aura2Decoder::new()),
        AV_CODEC_ID_BFI => dec!(v::bfi::BfiDecoder::new()),
        AV_CODEC_ID_V210 => dec!(v::v210::V210Decoder::new()),
        AV_CODEC_ID_RPZA => dec!(v::rpza::RpzaDecoder::new()),
        AV_CODEC_ID_CDGRAPHICS => dec!(v::cdg::CdgDecoder::new()),
        AV_CODEC_ID_RL2 => dec!(v::rl2::Rl2Decoder::new()),
        AV_CODEC_ID_ULTI => dec!(v::ulti::UltiDecoder::new()),
        AV_CODEC_ID_YOP => dec!(v::yop::YopDecoder::new()),
        AV_CODEC_ID_DFA => dec!(v::dfa::DfaDecoder::new()),
        AV_CODEC_ID_AVS => dec!(v::avs::AvsDecoder::new()),
        AV_CODEC_ID_NUV => dec!(v::nuv::NuvDecoder::new()),
        AV_CODEC_ID_ZMBV => dec!(v::zmbv::ZmbvDecoder::new()),
        AV_CODEC_ID_PRORES => dec!(v::prores::ProresDecoder::new()),
        AV_CODEC_ID_MAGICYUV => dec!(v::magicyuv::MagicyuvDecoder::new()),
        AV_CODEC_ID_DXV => dec!(v::dxv::DxvDecoder::new()),
        AV_CODEC_ID_FRAPS => dec!(v::fraps::FrapsDecoder::new()),
        AV_CODEC_ID_TSCC => dec!(v::tscc::TsccDecoder::new()),
        AV_CODEC_ID_LAGARITH => dec!(v::lagarith::LagarithDecoder::new()),
        AV_CODEC_ID_DNXHD => dec!(v::dnxhd::DnxhdDecoder::new()),
        AV_CODEC_ID_XAN_WC3 => dec!(v::xan::XanDecoder::new()),
        AV_CODEC_ID_HNM4_VIDEO => dec!(v::hnm4::Hnm4Decoder::new()),
        AV_CODEC_ID_VMDVIDEO => dec!(v::vmd::VmdDecoder::new()),
        AV_CODEC_ID_INDEO3 => dec!(v::indeo3::Indeo3Decoder::new()),
        AV_CODEC_ID_SMACKVIDEO => dec!(v::smacker::SmackerDecoder::new()),
        AV_CODEC_ID_FFV1 => dec!(v::ffv1dec::Ffv1Decoder::new()),
        AV_CODEC_ID_4XM => dec!(v::fourxm::FourXDecoder::new()),
        AV_CODEC_ID_HAP => dec!(v::hap::HapDecoder::new()),
        AV_CODEC_ID_012V => dec!(v::zero12v::Zero12vDecoder::new()),
        AV_CODEC_ID_TSCC2 => dec!(v::tscc2::Tscc2Decoder::new()),
        AV_CODEC_ID_BINKVIDEO => dec!(v::bink::BinkDecoder::new()),
        AV_CODEC_ID_AASC => dec!(v::aasc::AascDecoder::new()),
        AV_CODEC_ID_WNV1 => dec!(v::wnv1::Wnv1Decoder::new()),
        AV_CODEC_ID_ZEROCODEC => dec!(v::zerocodec::ZeroCodecDecoder::new()),
        AV_CODEC_ID_MMVIDEO => dec!(v::mmvideo::MmVideoDecoder::new()),
        AV_CODEC_ID_MSS1 => dec!(v::mss1::Mss1Decoder::new()),
        AV_CODEC_ID_BINTEXT | AV_CODEC_ID_XBIN | AV_CODEC_ID_IDF => {
            dec!(v::bintext::BinTextDecoder::new())
        }
        AV_CODEC_ID_SCREENPRESSO => dec!(v::screenpresso::ScreenpressoDecoder::new()),
        AV_CODEC_ID_PGX => dec!(v::pgx::PgxDecoder::new()),
        AV_CODEC_ID_RADIANCE_HDR => dec!(v::hdr::HdrDecoder::new()),
        AV_CODEC_ID_MXPEG => dec!(v::mxpeg::MxpegDecoder::new()),
        AV_CODEC_ID_MSP2 => dec!(v::msp2::Msp2Decoder::new()),
        AV_CODEC_ID_VMIX => dec!(v::vmix::VmixDecoder::new()),
        AV_CODEC_ID_EIA_608 => dec!(v::subtitles::CcDecoder::new()),
        AV_CODEC_ID_TEXT
        | AV_CODEC_ID_VPLAYER
        | AV_CODEC_ID_STL
        | AV_CODEC_ID_PJS
        | AV_CODEC_ID_SUBVIEWER1 => dec!(v::subtitles::TextFamilyDecoder::new()),
        AV_CODEC_ID_HDMV_PGS_SUBTITLE => dec!(v::pgssub::PgsSubDecoder::new()),
        AV_CODEC_ID_DVB_SUBTITLE => dec!(v::dvbsub::DvbSubDecoder::new()),
        AV_CODEC_ID_DVD_SUBTITLE => dec!(v::dvdsub::DvdSubDecoder::new()),
        AV_CODEC_ID_MOV_TEXT => dec!(v::movtext::MovTextDecoder::new()),
        AV_CODEC_ID_XSUB => dec!(v::xsub::XsubDecoder::new()),
        AV_CODEC_ID_YUV4 => dec!(v::yuv4dec::Yuv4Decoder::new()),
        AV_CODEC_ID_PDV => dec!(v::pdvdec::PdvDecoder::new()),
        AV_CODEC_ID_DDS => dec!(v::dds::DdsDecoder::new()),
        AV_CODEC_ID_VMNC => dec!(v::vmnc::VmncDecoder::new()),
        AV_CODEC_ID_TDSC => dec!(v::tdsc::TdscDecoder::new()),
        AV_CODEC_ID_TARGA => dec!(v::targa::TargaDecoder::new()),
        AV_CODEC_ID_XPM => dec!(v::xpm::XpmDecoder::new()),
        AV_CODEC_ID_ASS => dec!(v::subtitles::AssSubtitleDecoder::new()),
        AV_CODEC_ID_SUBVIEWER => dec!(v::subtitles::SubViewerDecoder::new()),
        AV_CODEC_ID_REALTEXT => dec!(v::subtitles::RealTextDecoder::new()),
        AV_CODEC_ID_MPL2 => dec!(v::subtitles::Mpl2Decoder::new()),
        AV_CODEC_ID_SUBRIP => dec!(v::subtitles::SrtSubtitleDecoder::new()),
        AV_CODEC_ID_MICRODVD => dec!(v::subtitles::MicroDvdDecoder::new()),
        AV_CODEC_ID_WEBVTT => dec!(v::subtitles::WebVttDecoder::new()),
        AV_CODEC_ID_JACOSUB => dec!(v::subtitles::JacoSubDecoder::new()),
        AV_CODEC_ID_SAMI => dec!(v::subtitles::SamiDecoder::new()),
        AV_CODEC_ID_CLEARVIDEO => dec!(v::clearvideo::ClearVideoDecoder::new()),
        AV_CODEC_ID_INTERPLAY_VIDEO => dec!(v::interplay::InterplayDecoder::new()),
        AV_CODEC_ID_TARGA_Y216 => dec!(v::y216::Y216Decoder::new()),
        AV_CODEC_ID_Y41P => dec!(v::y41p::Y41pDecoder::new()),
        AV_CODEC_ID_AVRN => dec!(v::avrn::AvrnDecoder::new()),
        AV_CODEC_ID_SGIRLE => dec!(v::sgirle::SgiRleDecoder::new()),
        AV_CODEC_ID_BETHSOFTVID => dec!(v::bethsoft::BethsoftDecoder::new()),
        AV_CODEC_ID_FLASHSV => dec!(v::flashsv::FlashSvDecoder::new()),
        AV_CODEC_ID_FLASHSV2 => dec!(v::flashsv::FlashSvDecoder::new_v2()),
        AV_CODEC_ID_INDEO2 => dec!(v::indeo2::Indeo2Decoder::new()),
        AV_CODEC_ID_INDEO4 => dec!(v::indeo4::Indeo4Decoder::new()),
        AV_CODEC_ID_INDEO5 => dec!(v::indeo5::Indeo5Decoder::new()),
        AV_CODEC_ID_RAWVIDEO => dec!(v::RawvideoDecoder::new()),
        AV_CODEC_ID_APE => dec!(a::ApeDecoder::new()),
        AV_CODEC_ID_VORBIS => dec!(a::vorbis::VorbisDecoder::new()),
        AV_CODEC_ID_WMAV1 | AV_CODEC_ID_WMAV2 => dec!(a::wma::WmaDecoder::new()),
        AV_CODEC_ID_DTS => dec!(a::dca::DcaDecoder::new()),
        AV_CODEC_ID_H263 | AV_CODEC_ID_H263P => dec!(v::h263::H263Decoder::new()),
        AV_CODEC_ID_H261 => dec!(v::h261::H261Decoder::new()),
        AV_CODEC_ID_JPEG2000 => dec!(rustmpeg_codecs_image::jpeg2000::Jpeg2000Decoder::new()),
        AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => {
            dec!(v::mpeg12::Mpeg12Decoder::new())
        }
        AV_CODEC_ID_MPEG4 => dec!(v::mpeg4::Mpeg4Decoder::new()),
        AV_CODEC_ID_WMAPRO => dec!(a::wmapro::WmaProDecoder::new()),
        AV_CODEC_ID_ALAC => dec!(a::alac::AlacDecoder::new()),
        AV_CODEC_ID_SPEEDHQ => dec!(v::speedhq::SpeedHqDecoder::new()),
        AV_CODEC_ID_JPEGLS => dec!(v::jpegls::JpegLsDecoder::new()),
        AV_CODEC_ID_EXR => dec!(rustmpeg_codecs_image::exr::ExrDecoder::new()),
        AV_CODEC_ID_TIFF => dec!(rustmpeg_codecs_image::tiff::TiffDecoder::new()),
        AV_CODEC_ID_THEORA | AV_CODEC_ID_VP3 | AV_CODEC_ID_VP4 => {
            dec!(v::vp3::Vp3Decoder::new())
        }
        AV_CODEC_ID_MLP | AV_CODEC_ID_TRUEHD => dec!(a::mlp::MlpDecoder::new()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    use rustmpeg_util::samplefmt::*;
    use rustmpeg_util::AVBuffer;

    fn audio_frame(pts: i64, nb_samples: i32, rate: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.pts = pts;
        f.nb_samples = nb_samples;
        f.sample_rate = rate;
        f.time_base = AVRational::new(1, rate);
        f.ch_layout = rustmpeg_util::AVChannelLayout::from_mask(1).unwrap();
        f.buf[0] = Some(AVBuffer::from_bytes(&vec![0u8; nb_samples as usize * 2]));
        f.linesize[0] = nb_samples * 2;
        f
    }

    #[test]
    fn dec_alloc_matches_upstream_defaults() {
        let dp = DecoderPriv::dec_alloc(-1);
        assert_eq!(dp.last_filter_in_rescale_delta, AV_NOPTS_VALUE);
        assert_eq!(dp.last_frame_pts, AV_NOPTS_VALUE);
        assert_eq!(dp.last_frame_tb, AVRational::new(1, 1));
        assert_eq!(dp.hwaccel_pix_fmt, AV_PIX_FMT_NONE);
        assert_eq!(dp.index, -1);
        assert_eq!(dp.max_error_rate, DEFAULT_MAX_ERROR_RATE);
    }

    #[test]
    fn audio_ts_process_generates_timestamps() {
        let mut dp = DecoderPriv::dec_alloc(0);
        // last_frame_tb starts at 1/1, sample rate 48000.
        let mut f = audio_frame(AV_NOPTS_VALUE, 1024, 48000);
        dp.audio_ts_process(&mut f);
        assert_eq!(f.pts, 0);
        assert_eq!(f.time_base, AVRational::new(1, 48000));
        assert_eq!(f.duration, 1024);
        assert_eq!(dp.last_frame_pts, 0);
        assert_eq!(dp.last_frame_duration_est, 1024);
        assert_eq!(dp.last_frame_tb, AVRational::new(1, 48000));

        // No pts: extrapolated from the previous frame.
        let mut f2 = audio_frame(AV_NOPTS_VALUE, 512, 48000);
        dp.audio_ts_process(&mut f2);
        assert_eq!(f2.pts, 1024);
        assert_eq!(dp.last_frame_pts, 1024);
    }

    #[test]
    fn audio_samplerate_update_switches_timebase() {
        let mut dp = DecoderPriv::dec_alloc(0);
        dp.last_frame_tb = AVRational::new(1, 48000);
        dp.last_frame_sample_rate = 48000;
        dp.last_frame_pts = 48000;
        dp.last_frame_duration_est = 1024;
        let f = audio_frame(0, 1024, 44100);
        let tb = dp.audio_samplerate_update(&f);
        // lcm(48000, 44100) = 7056000
        assert_eq!(tb, AVRational::new(1, 7_056_000));
        // history rescaled into the new timebase
        assert_eq!(dp.last_frame_pts, 7_056_000);
        assert_eq!(dp.last_frame_sample_rate, 44100);
    }

    #[test]
    fn video_duration_estimate_prefers_frame_duration() {
        let mut dp = DecoderPriv::dec_alloc(0);
        let mut f = AVFrame::new();
        f.duration = 100;
        f.time_base = AVRational::new(1, 25);
        assert_eq!(dp.video_duration_estimate(&f), 100);

        // No duration, no codec framerate: last frame estimate, min 1.
        let f2 = AVFrame::new();
        assert_eq!(dp.video_duration_estimate(&f2), 1);

        // pts difference is used when available.
        dp.last_frame_pts = 10;
        let mut f3 = AVFrame::new();
        f3.pts = 30;
        f3.time_base = AVRational::new(1, 25);
        assert_eq!(dp.video_duration_estimate(&f3), 20);
    }

    #[test]
    fn video_duration_estimate_codec_framerate() {
        let mut dp = DecoderPriv::dec_alloc(0);
        dp.framerate = AVRational::new(24, 1);
        let mut f = AVFrame::new();
        f.repeat_pict = 0;
        f.time_base = AVRational::new(1, 24);
        // fields = 2, field_rate = 48 -> duration = 2 * (1/48) / (1/24) = 1
        assert_eq!(dp.video_duration_estimate(&f), 1);
    }

    #[test]
    fn video_frame_process_extrapolates_and_keeps_history() {
        let mut dp = DecoderPriv::dec_alloc(0);
        let mut f = AVFrame::new();
        f.pts = 100;
        f.duration = 3;
        f.time_base = AVRational::new(1, 30);
        let mut mask = 1u32;
        dp.video_frame_process(&mut f, &mut mask).unwrap();
        assert_eq!(f.pts, 100);
        assert_eq!(dp.last_frame_pts, 100);
        assert_eq!(dp.last_frame_duration_est, 3);

        // NOPTS -> extrapolated from the previous frame.
        let mut f2 = AVFrame::new();
        f2.time_base = AVRational::new(1, 30);
        dp.video_frame_process(&mut f2, &mut mask).unwrap();
        assert_eq!(f2.pts, 103);

        // best_effort_timestamp wins when set (avcodec fills it in C).
        let mut f3 = AVFrame::new();
        f3.pts = 5;
        f3.best_effort_timestamp = 7;
        f3.duration = 1;
        f3.time_base = AVRational::new(1, 30);
        dp.video_frame_process(&mut f3, &mut mask).unwrap();
        assert_eq!(f3.pts, 7);
    }

    fn subtitle(pts: i64, end_ms: u32) -> AVSubtitle {
        AVSubtitle {
            format: 0,
            start_display_time: 0,
            end_display_time: end_ms,
            pts,
            rects: vec![AVSubtitleRect {
                type_: subtitle_type::ASS,
                ass: Some("Dialogue: ...".into()),
                ..Default::default()
            }],
        }
    }

    #[test]
    fn fix_sub_duration_rewrites_previous_end_time() {
        let mut dp = DecoderPriv::dec_alloc(0);
        dp.flags = decoder_flag::FIX_SUB_DURATION;
        // First subtitle: held back.
        dp.process_subtitle(subtitle(0, 10_000)).unwrap();
        assert!(dp.subtitles.is_empty());
        assert_eq!(dp.sub_prev[0].as_ref().unwrap().end_display_time, 10_000);

        // Second subtitle at +2s caps the first one's end to 2000 ms and
        // sends it downstream.
        dp.process_subtitle(subtitle(2_000_000, 5_000)).unwrap();
        let sent = dp.subtitles.pop_front().unwrap();
        assert_eq!(sent.pts, 0);
        assert_eq!(sent.end_display_time, 2000);
    }

    #[test]
    fn copy_av_subtitle_copies_rects_and_data() {
        let mut src = subtitle(1234, 500);
        src.rects[0].type_ = subtitle_type::BITMAP;
        src.rects[0].h = 2;
        src.rects[0].linesize[0] = 4;
        src.rects[0].data[0] = Some(vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let mut dst = AVSubtitle::default();
        copy_av_subtitle(&mut dst, &src).unwrap();
        assert_eq!(dst.pts, 1234);
        assert_eq!(dst.rects.len(), 1);
        assert_eq!(dst.rects[0].data[0].as_ref().unwrap().len(), 8);
        assert_eq!(dst.rects[0].linesize[0], 4);
    }

    #[test]
    fn dec_thread_name_matches_upstream_truncation() {
        let mut dp = DecoderPriv::dec_alloc(3);
        dp.parent_name = "0:1".into();
        dp.codec_name = "pcm_s16le";
        // "dec3:pcm_s16le" -> truncated to 15 bytes
        assert_eq!(dp.dec_thread_set_name(), "dec3:pcm_s16le");
        dp.index = -1;
        let name = dp.dec_thread_set_name();
        assert!(name.len() <= 15);
    }

    #[test]
    fn dec_request_view_base_view_and_duplicates() {
        let mut dp = DecoderPriv::dec_alloc(0);
        dp.sch_idx = 7;
        let node = dp.dec_request_view(None).unwrap();
        assert_eq!(node.type_, sch_node_type::DEC_OUT);
        assert_eq!(node.idx, 7);
        assert_eq!(dp.views_requested.len(), 1);
        // same specifier again: no new output
        dp.dec_request_view(None).unwrap();
        assert_eq!(dp.views_requested.len(), 1);
        // a different view gets a new output index
        let vs = ViewSpecifier {
            type_: view_specifier_type::IDX,
            val: 1,
        };
        dp.dec_request_view(Some(&vs)).unwrap();
        assert_eq!(dp.views_requested.len(), 2);
        assert_eq!(dp.views_requested[1].out_idx, 1);
    }

    #[test]
    fn multiview_setup_maps_views() {
        let mut dp = DecoderPriv::dec_alloc(0);
        dp.codec_name = "fake";
        dp.views_opt_present = Some(true);
        dp.view_ids_available = vec![10, 20];
        dp.view_pos_available = vec![1, 2];
        dp.views_requested = vec![
            ViewRequest {
                vs: ViewSpecifier { type_: view_specifier_type::ID, val: 20 },
                out_idx: 0,
            },
            ViewRequest {
                vs: ViewSpecifier { type_: view_specifier_type::IDX, val: 1 },
                out_idx: 1,
            },
        ];
        dp.multiview_setup().unwrap();
        // both requests select view index 1 (ID 20), so one view is wanted
        assert_eq!(dp.view_ids, vec![20]);
        assert_eq!(dp.view_map.len(), 2);
        assert_eq!(dp.view_map[1].out_mask, 1 | 2);

        // Unsupported decoder fails like upstream.
        let mut dp2 = DecoderPriv::dec_alloc(0);
        dp2.views_requested = dp.views_requested.clone();
        assert_eq!(dp2.multiview_setup().unwrap_err(), AVERROR_ENOSYS);
    }

    #[test]
    fn packet_decode_pcm_end_to_end() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 8000;
        par.ch_layout = ChannelLayout::from_mask(1);
        let o = DecoderOpts {
            name: "0:0".into(),
            codec: Some(AV_CODEC_ID_PCM_S16LE),
            par: Some(par),
            time_base: AVRational::new(1, 8000),
            ..Default::default()
        };
        let mut opts = None;
        let mut dp = DecoderPriv::dec_init(0, &o, &mut opts, None).unwrap();
        assert_eq!(dp.codec_name, "pcm_s16le");
        assert_eq!(dp.dec_thread_set_name(), "dec0:pcm_s16le");

        let mut pkt = AVPacket::new(&[0u8; 320]);
        pkt.pts = 160;
        pkt.duration = 160;
        pkt.time_base = AVRational::new(1, 8000);
        dp.packet_decode(Some(&pkt)).unwrap();
        let frames = dp.take_frames();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].nb_samples, 160);
        // audio_ts_process converts to the filter timebase 1/sample_rate
        assert_eq!(frames[0].time_base, AVRational::new(1, 8000));
        assert_eq!(frames[0].duration, 160);
        assert_eq!(dp.dec.frames_decoded, 1);
        assert_eq!(dp.dec.samples_decoded, 160);
    }

    #[test]
    fn decoder_thread_flushes_and_records_eof_timestamp() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 8000;
        par.ch_layout = ChannelLayout::from_mask(1);
        let o = DecoderOpts {
            name: "0:0".into(),
            codec: Some(AV_CODEC_ID_PCM_S16LE),
            par: Some(par),
            time_base: AVRational::new(1, 8000),
            ..Default::default()
        };
        let mut opts = None;
        let mut dp = DecoderPriv::dec_init(0, &o, &mut opts, None).unwrap();
        let mut pkt = AVPacket::new(&[0u8; 64]);
        pkt.pts = 0;
        pkt.duration = 32;
        pkt.time_base = AVRational::new(1, 8000);
        dp.decoder_thread(vec![pkt]).unwrap();
        assert_eq!(dp.take_frames().len(), 1);
        // EOF timestamp: last_frame_pts + estimate, in the audio timebase.
        let (pts, tb) = dp.eof_ts.unwrap();
        assert_eq!(tb, AVRational::new(1, 8000));
        assert_eq!(pts, 32);
    }

    #[test]
    fn dec_open_applies_decoder_options_to_parameters() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.sample_rate = 8000;
        let o = DecoderOpts {
            par: Some(par),
            codec: Some(AV_CODEC_ID_PCM_S16LE),
            time_base: AVRational::new(1, 8000),
            ..Default::default()
        };
        let mut opts = None;
        av_dict_set(&mut opts, Some("ar"), Some("16000"), 0);
        av_dict_set(&mut opts, Some("apply_cropping"), Some("0"), 0);
        let dp = DecoderPriv::dec_init(0, &o, &mut opts, None).unwrap();
        assert_eq!(dp.par.sample_rate, 16000);
        assert!(!dp.apply_cropping);
        // consumed keys are removed; threads=auto was added.
        assert!(av_dict_get(opts.as_ref(), "ar", None, 0).is_none());
        assert!(av_dict_get(opts.as_ref(), "apply_cropping", None, 0).is_none());
        assert!(av_dict_get(opts.as_ref(), "threads", None, 0).is_some());
    }

    #[test]
    fn param_out_reports_decoder_parameters() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.format = AV_SAMPLE_FMT_S16;
        par.sample_rate = 44100;
        par.ch_layout = ChannelLayout::from_mask(3);
        let o = DecoderOpts {
            par: Some(par),
            codec: Some(AV_CODEC_ID_PCM_S16LE),
            time_base: AVRational::new(1, 44100),
            ..Default::default()
        };
        let mut opts = None;
        let mut out = AVFrame::new();
        let _dp = DecoderPriv::dec_init(0, &o, &mut opts, Some(&mut out)).unwrap();
        assert_eq!(out.sample_rate, 44100);
        assert_eq!(out.format, AV_SAMPLE_FMT_S16);
        assert_eq!(out.ch_layout.nb_channels, 2);
        assert_eq!(out.time_base, AVRational::new(1, 44100));
    }

    #[test]
    fn dec_filter_add_names_input() {
        use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
        let mut dp = DecoderPriv::dec_alloc(2);
        let fg =
            crate::ffmpeg_filter::fg_create_simple("anull", AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO)
                .unwrap();
        let ifilter = fg.inputs[0].clone();
        let mut opts = InputFilterOptions::default();
        dp.dec_filter_add(&ifilter, &mut opts, None).unwrap();
        assert_eq!(opts.name, "dec2");
    }

    #[test]
    fn download_subtitles_through_the_decoder_with_fix_duration() {
        // SubRip packets: two subtitles 2 s apart; -fix_sub_duration caps the
        // first one's end time at the second one's start.
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SUBRIP);
        let o = DecoderOpts {
            name: "0:0".into(),
            codec: Some(AV_CODEC_ID_SUBRIP),
            par: Some(par),
            time_base: AVRational::new(1, 1000),
            flags: decoder_flag::FIX_SUB_DURATION,
            ..Default::default()
        };
        let mut opts = None;
        let mut dp = DecoderPriv::dec_init(0, &o, &mut opts, None).unwrap();

        let mut p1 = AVPacket::new(b"1\n00:00:00,000 --> 00:00:10,000\nHello\n");
        p1.pts = 0;
        p1.duration = 10_000;
        p1.time_base = AVRational::new(1, 1000);
        dp.packet_decode(Some(&p1)).unwrap();
        assert!(dp.take_subtitles().is_empty(), "first subtitle is held back");

        let mut p2 = AVPacket::new(b"2\n00:00:02,000 --> 00:00:05,000\nWorld\n");
        p2.pts = 2000;
        p2.duration = 3000;
        p2.time_base = AVRational::new(1, 1000);
        dp.packet_decode(Some(&p2)).unwrap();
        let subs = dp.take_subtitles();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].pts, 0);
        assert_eq!(subs[0].end_display_time, 2000);

        // Heartbeat: shorten the held subtitle at a later timestamp.
        dp.fix_sub_duration_heartbeat(2_500_000).unwrap();
        let subs = dp.take_subtitles();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].pts, 2_000_000);
        assert_eq!(subs[0].end_display_time, 500);
    }

    #[test]
    fn dec_create_validates_indices() {
        use crate::ffmpeg_mux_init::{MuxOptions, Muxer, OutputStream, MuxStream};

        let mut mux = Muxer::new(0);
        mux.fc.new_stream().codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let mut ost = OutputStream::new(0, 0, AVMEDIA_TYPE_AUDIO);
        ost.enc = Some(crate::ffmpeg_enc::Encoder::alloc(AV_CODEC_ID_PCM_S16LE, "enc").unwrap());
        mux.of.streams.push(MuxStream::new(ost, "out#0".into()));
        mux.of.nb_streams = 1;
        let mut muxers = vec![mux];
        let o = MuxOptions::default();

        let dp = DecoderPriv::dec_create(&o, "0:0", &mut muxers, None, &[]).unwrap();
        assert_eq!(dp.loopback, Some((0, 0)));
        assert_eq!(dp.dec.type_, AVMEDIA_TYPE_AUDIO);

        assert_eq!(
            DecoderPriv::dec_create(&o, "1:0", &mut muxers, None, &[]).err(),
            Some(AVERROR_EINVAL)
        );
        assert_eq!(
            DecoderPriv::dec_create(&o, "0:1", &mut muxers, None, &[]).err(),
            Some(AVERROR_EINVAL)
        );
        assert_eq!(
            DecoderPriv::dec_create(&o, "0:0", &mut muxers, None, &["no_such_decoder".into()])
                .err(),
            Some(AVERROR_DECODER_NOT_FOUND)
        );
    }
}
