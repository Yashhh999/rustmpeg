//! `libavformat/movenc_ttml.c` (`FFmpeg` release/9.1) literal port: squashing
//! queued TTML packets into one MP4 sample per fragment.
//!
//! Workspace mappings (the C types do not exist verbatim here):
//! * `AVFormatContext`/`MOVMuxContext` of the MOV muxer -> [`MovMuxState`];
//!   `MOVTrack` -> [`TtmlTrack`] (only the fields this file reads).
//! * `PacketList` (`libavformat/packet_list.c`) -> [`PacketList`], ported
//!   here with the same head/tail/prepend semantics (`ff_packet_list_get`,
//!   `ff_packet_list_put` with `av_packet_ref` or a move, `ff_packet_list_free`).
//! * `AVPacket` -> `rustmpeg_util::frame::AVPacket`; `av_packet_ref` is
//!   `AVPacket::clone()` (the buffer is refcounted), `av_packet_unref` ->
//!   [`av_packet_unref`] (reset to the C packet defaults).
//! * `AVIOContext` -> `rustmpeg_format_core::aviobuf::AVIOContext`; the
//!   dynamic buffer is `avio_open_dyn_buf()`/`avio_close_dyn_buf()`.
//! * The TTML muxer itself (`libavformat/ttmlenc.c`, a separate PENDING entry)
//!   is the [`TtmlMuxer`] boundary: `avformat_alloc_output_context2(NULL,
//!   "ttml", NULL)`, `avio_open_dyn_buf()`, `avformat_new_stream()`,
//!   `avcodec_parameters_copy()` and the write calls are provided by the
//!   caller through [`ff_mov_generate_squashed_ttml_packet`]'s `open`
//!   factory, exactly like the RTP muxer boundary in `movenchint.rs`.
//!
//! Documented limits: `av_log()` diagnostics are not modelled, and
//! `av_malloc()` failure paths are not representable (Rust allocation
//! aborts), so the `AVERROR(ENOMEM)` returns of the packet list reduce to the
//! successful path.

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::aviobuf::{AVIOContext, DynBuffer};
use rustmpeg_util::frame::{AVPacket, pkt_flag};
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational, AvRounding, av_rescale_rnd_raw};

/// `FF_MOV_FLAG_FRAGMENT` (`movenc.h`).
pub const FF_MOV_FLAG_FRAGMENT: u32 = 1 << 1;

/// `MOV_ISMV_TTML_TAG` (`isom.h`): `MKTAG('d','f','x','p')`.
pub const MOV_ISMV_TTML_TAG: u32 = u32::from_le_bytes(*b"dfxp");

/// The empty TTML document written when the packet queue is empty.
pub const EMPTY_TTML_DOCUMENT: &[u8] = b"<tt xml:lang=\"\" xmlns=\"http://www.w3.org/ns/ttml\" />";

// ---------------------------------------------------------------------------
// av_packet helpers
// ---------------------------------------------------------------------------

/// `av_packet_unref()`: release the packet and reset it to the C defaults.
pub fn av_packet_unref(pkt: &mut AVPacket) {
    *pkt = AVPacket {
        buf: None,
        offset: 0,
        pts: AV_NOPTS_VALUE,
        dts: AV_NOPTS_VALUE,
        duration: 0,
        stream_index: 0,
        flags: 0,
        pos: -1,
        time_base: AVRational::new(0, 1),
        side_data: Vec::new(),
    };
}

/// `av_packet_rescale_ts()` (`libavcodec/packet.c`).
pub fn av_packet_rescale_ts(pkt: &mut AVPacket, src_tb: AVRational, dst_tb: AVRational) {
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = rustmpeg_util::av_rescale_q(pkt.pts, src_tb, dst_tb);
    }
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = rustmpeg_util::av_rescale_q(pkt.dts, src_tb, dst_tb);
    }
    if pkt.duration > 0 {
        pkt.duration = rustmpeg_util::av_rescale_q(pkt.duration, src_tb, dst_tb);
    }
}

/// `av_rescale_q_rnd()` with the `AV_ROUND_PASS_MINMAX` flag.
fn av_rescale_q_rnd_pass_minmax(a: i64, bq: AVRational, cq: AVRational) -> i64 {
    let b = i64::from(bq.num) * i64::from(cq.den);
    let c = i64::from(cq.num) * i64::from(bq.den);
    av_rescale_rnd_raw(
        a,
        b,
        c,
        AvRounding::NearInf.as_i32() | AvRounding::PASS_MINMAX,
    )
}

// ---------------------------------------------------------------------------
// packet_list.c
// ---------------------------------------------------------------------------

/// `PacketList` (`libavformat/packet_list.h`): a FIFO with O(1) prepend.
#[derive(Debug, Default, Clone)]
pub struct PacketList {
    pub packets: VecDeque<AVPacket>,
}

impl PacketList {
    /// `head != NULL`.
    #[must_use]
    pub fn has_head(&self) -> bool {
        !self.packets.is_empty()
    }

    /// `ff_packet_list_get()`: pop the head packet. `None` is `AVERROR(EAGAIN)`.
    pub fn get(&mut self) -> Option<AVPacket> {
        self.packets.pop_front()
    }

    /// `ff_packet_list_put(..., copy = NULL, flags)`: move `pkt` into the list.
    pub fn put_move(&mut self, pkt: AVPacket, prepend: bool) -> i32 {
        if prepend {
            self.packets.push_front(pkt);
        } else {
            self.packets.push_back(pkt);
        }
        0
    }

    /// `ff_packet_list_put(..., av_packet_ref, flags)`: reference `pkt`.
    pub fn put_ref(&mut self, pkt: &AVPacket, prepend: bool) -> i32 {
        // av_packet_make_refcounted(): the workspace packet is always
        // refcounted.  av_packet_ref() = clone of the fields + buffer ref.
        self.put_move(pkt.clone(), prepend)
    }

    /// `ff_packet_list_free()`.
    pub fn free(&mut self) {
        self.packets.clear();
    }
}

// ---------------------------------------------------------------------------
// TTML muxer boundary
// ---------------------------------------------------------------------------

/// The TTML muxer (`libavformat/ttmlenc.c`) as used by `movenc_ttml.c`.
///
/// The C code allocates the muxer context, opens a dynamic buffer on it, adds
/// a stream (copying the MOV track's codec parameters and time base) and then
/// writes documents into it.  That whole setup is the `open` factory of
/// [`ff_mov_generate_squashed_ttml_packet`]; this trait is the resulting
/// context.
pub trait TtmlMuxer {
    /// `ttml_ctx->pb`.
    fn pb(&mut self) -> &mut AVIOContext<DynBuffer>;
    /// `ttml_ctx->streams[0]->time_base` (`avpriv_set_pts_info(st, 64, 1, 1000)`
    /// in the TTML muxer's header writer).
    fn stream_time_base(&mut self) -> AVRational;
    /// `avformat_write_header(ttml_ctx, NULL)`.
    fn write_header(&mut self) -> i32;
    /// `av_write_frame(ttml_ctx, pkt)`.
    fn write_frame(&mut self, pkt: &AVPacket) -> i32;
    /// `av_write_trailer(ttml_ctx)`.
    fn write_trailer(&mut self) -> i32;
    /// `avio_close_dyn_buf(ttml_ctx->pb, &buf)`: finish the dynamic buffer and
    /// return its contents.
    fn take_output(&mut self) -> Vec<u8>;
    /// `ffio_free_dyn_buf(&ttml_ctx->pb)` on the error path.
    fn discard_output(&mut self);
}

// ---------------------------------------------------------------------------
// MOV context model
// ---------------------------------------------------------------------------

/// The `MOVTrack` fields read by `movenc_ttml.c`.
#[derive(Debug, Clone)]
pub struct TtmlTrack {
    pub codecpar: AVCodecParameters,
    pub time_base: AVRational,
    pub codec_tag: u32,
    /// End of the previous fragment/document, `AV_NOPTS_VALUE` initially.
    pub end_pts: i64,
    /// `squash_fragment_samples_to_one`.
    pub squash_fragment_samples_to_one: bool,
    pub start_dts: i64,
    pub entry: u32,
    /// `cluster[0].dts` / `cluster[0].cts` (only read when `entry != 0`).
    pub cluster_dts: i64,
    pub cluster_cts: i64,
    pub track_duration: i64,
    /// `squashed_packet_queue`.
    pub squashed_packet_queue: PacketList,
}

impl Default for TtmlTrack {
    fn default() -> Self {
        Self {
            codecpar: AVCodecParameters::default(),
            time_base: AVRational::new(0, 1),
            codec_tag: 0,
            end_pts: AV_NOPTS_VALUE,
            squash_fragment_samples_to_one: false,
            start_dts: AV_NOPTS_VALUE,
            entry: 0,
            cluster_dts: 0,
            cluster_cts: 0,
            track_duration: 0,
            squashed_packet_queue: PacketList::default(),
        }
    }
}

/// The `MOVMuxContext` fields read by `movenc_ttml.c`.
#[derive(Debug, Default)]
pub struct MovMuxState {
    pub tracks: Vec<TtmlTrack>,
    pub flags: u32,
}

impl MovMuxState {
    #[must_use]
    pub fn fragmented(&self) -> bool {
        self.flags & FF_MOV_FLAG_FRAGMENT != 0
    }
}

// ---------------------------------------------------------------------------
// movenc_ttml.c
// ---------------------------------------------------------------------------

/// `mov_calculate_start_and_end_of_other_tracks()`.
///
/// `track_index` is the C `track` pointer (identity), `mov` the muxer state.
pub fn mov_calculate_start_and_end_of_other_tracks(
    mov: &MovMuxState,
    track_index: usize,
    start_pts: &mut i64,
    end_pts: &mut i64,
) {
    let track = &mov.tracks[track_index];

    // Initialize at the end of the previous document/fragment, which is NOPTS
    // until the first fragment is created.
    let mut max_track_end_dts = track.end_pts;
    *start_pts = track.end_pts;

    for (i, other_track) in mov.tracks.iter().enumerate() {
        // Skip our own track, any other track that needs squashing,
        // or any track which still has its start_dts at NOPTS or
        // any track that did not yet get any packets.
        if i == track_index
            || other_track.squash_fragment_samples_to_one
            || other_track.start_dts == AV_NOPTS_VALUE
            || other_track.entry == 0
        {
            continue;
        }

        let picked_start = av_rescale_q_rnd_pass_minmax(
            other_track
                .cluster_dts
                .wrapping_add(other_track.cluster_cts),
            other_track.time_base,
            track.time_base,
        );
        let picked_end = av_rescale_q_rnd_pass_minmax(
            other_track.end_pts,
            other_track.time_base,
            track.time_base,
        );

        if *start_pts == AV_NOPTS_VALUE {
            *start_pts = picked_start;
        } else if picked_start >= track.end_pts {
            *start_pts = i64::min(*start_pts, picked_start);
        }

        max_track_end_dts = i64::max(max_track_end_dts, picked_end);
    }

    *end_pts = max_track_end_dts;
}

/// `mov_write_ttml_document_from_queue()`: drain the squashed packet queue
/// into the TTML muxer, honouring an optional time range.
///
/// `s` is only used for logging in C and is not modelled.
#[allow(clippy::too_many_lines)]
pub fn mov_write_ttml_document_from_queue(
    track: &mut TtmlTrack,
    ttml_ctx: &mut dyn TtmlMuxer,
    pkt: &mut AVPacket,
    out_start_ts: &mut i64,
    out_duration: &mut i64,
) -> i32 {
    let mut start_ts = if track.start_dts == AV_NOPTS_VALUE {
        0
    } else {
        track.start_dts.wrapping_add(track.track_duration)
    };
    let mut end_ts = start_ts;
    let mut time_limited = false;
    let mut back_to_queue_list = PacketList::default();

    if *out_start_ts != AV_NOPTS_VALUE {
        // we have non-nopts values here, thus we have been given a time range
        time_limited = true;
        start_ts = *out_start_ts;
        end_ts = out_start_ts.wrapping_add(*out_duration);
    }

    let mut ret = ttml_ctx.write_header();
    if ret < 0 {
        return ret;
    }

    let mut ret_slot = 0i32;
    let mut cleanup = false;

    while let Some(p) = track.squashed_packet_queue.get() {
        *pkt = p;
        let pts_before = pkt.pts;
        let duration_before = pkt.duration;

        if time_limited {
            // special cases first:
            if pkt.pts.wrapping_add(pkt.duration) < start_ts {
                // too late for our fragment, unfortunately
                // unref and proceed to next packet in queue.
                av_packet_unref(pkt);
                continue;
            } else if pkt.pts >= end_ts {
                // starts after this fragment, put back to original queue
                let moved = core::mem::take(pkt);
                av_packet_unref(pkt);
                let ret = track.squashed_packet_queue.put_move(moved, true);
                if ret < 0 {
                    ret_slot = ret;
                    cleanup = true;
                    break;
                }
                break;
            }

            // limit packet pts to start_ts
            if pkt.pts < start_ts {
                pkt.duration = pkt.duration.wrapping_sub(start_ts.wrapping_sub(pkt.pts));
                pkt.pts = start_ts;
            }

            if pkt.pts.wrapping_add(pkt.duration) > end_ts {
                // goes over our current fragment, create duplicate and
                // put it back to list after iteration has finished in
                // order to handle multiple subtitles at the same time.
                let offset = end_ts - pkt.pts;

                let ret = back_to_queue_list.put_ref(pkt, true);
                if ret < 0 {
                    ret_slot = ret;
                    cleanup = true;
                    break;
                }

                if let Some(head) = back_to_queue_list.packets.front_mut() {
                    head.pts = head.pts.wrapping_add(offset);
                    head.dts = head.pts;
                    head.duration = head.duration.wrapping_sub(offset);
                }

                // and for our normal packet we just set duration to offset
                pkt.duration = offset;
            }
        } else {
            end_ts = i64::max(end_ts, pkt.pts.wrapping_add(pkt.duration));
        }

        // in case of the 'dfxp' muxing mode, each written document is offset
        // to its containing sample's beginning.
        if track.codec_tag == MOV_ISMV_TTML_TAG {
            pkt.pts = pkt.pts.wrapping_sub(start_ts);
            pkt.dts = pkt.pts;
        }

        pkt.stream_index = 0;

        av_packet_rescale_ts(pkt, track.time_base, ttml_ctx.stream_time_base());

        let ret = ttml_ctx.write_frame(pkt);
        if ret < 0 {
            ret_slot = ret;
            cleanup = true;
            break;
        }

        av_packet_unref(pkt);

        let _ = (pts_before, duration_before);
    }

    if !cleanup {
        ret = ttml_ctx.write_trailer();
        if ret < 0 {
            ret_slot = ret;
            cleanup = true;
        }
    }

    if !cleanup {
        *out_start_ts = start_ts;
        *out_duration = end_ts - start_ts;
        ret_slot = 0;
    }

    // cleanup:
    av_packet_unref(pkt);
    while let Some(mut p) = back_to_queue_list.get() {
        let ret = track.squashed_packet_queue.put_ref(&p, true);

        // unrelated to whether we succeed or not, we unref the packet
        // received from the temporary list.
        av_packet_unref(&mut p);

        if ret < 0 {
            back_to_queue_list.free();
            break;
        }
    }
    ret_slot
}

/// `open` factory: stands for `mov_init_ttml_writer()` - it allocates the TTML
/// muxer context, opens its dynamic buffer and adds a stream copying
/// `codecpar`/`time_base`.
pub type TtmlMuxerFactory<'a> =
    dyn FnMut(&AVCodecParameters, AVRational) -> Result<Box<dyn TtmlMuxer>, i32> + 'a;

/// `ff_mov_generate_squashed_ttml_packet()`: build one TTML sample from the
/// queued packets (or the empty document), and set its timestamps.
pub fn ff_mov_generate_squashed_ttml_packet(
    mov: &mut MovMuxState,
    track_index: usize,
    pkt: &mut AVPacket,
    open: &mut TtmlMuxerFactory<'_>,
) -> i32 {
    // values for the generated AVPacket
    let mut start_ts = AV_NOPTS_VALUE;
    let mut duration = 0i64;

    let mut ttml_ctx = match open(
        &mov.tracks[track_index].codecpar,
        mov.tracks[track_index].time_base,
    ) {
        Ok(ctx) => ctx,
        // C: goto cleanup with ttml_ctx == NULL.
        Err(ret) => return ret,
    };

    if mov.fragmented() {
        let mut calculated_start = AV_NOPTS_VALUE;
        let mut calculated_end = AV_NOPTS_VALUE;

        mov_calculate_start_and_end_of_other_tracks(
            mov,
            track_index,
            &mut calculated_start,
            &mut calculated_end,
        );

        if calculated_start != AV_NOPTS_VALUE {
            start_ts = calculated_start;
            duration = calculated_end - calculated_start;
        }
    }

    if !mov.tracks[track_index].squashed_packet_queue.has_head() {
        // empty queue, write minimal empty document with zero duration
        ttml_ctx.pb().avio_write(EMPTY_TTML_DOCUMENT);
        if start_ts == AV_NOPTS_VALUE {
            start_ts = 0;
            duration = 0;
        }
    } else {
        let ret = mov_write_ttml_document_from_queue(
            &mut mov.tracks[track_index],
            ttml_ctx.as_mut(),
            pkt,
            &mut start_ts,
            &mut duration,
        );
        if ret < 0 {
            ttml_ctx.discard_output();
            return ret;
        }
    }

    // generate_packet:
    // Generate an AVPacket from the data written into the dynamic buffer.
    let buf = ttml_ctx.take_output();

    // av_packet_from_data(pkt, buf, buf_len): reset to the packet defaults
    // and attach the buffer.
    *pkt = AVPacket::new(&buf);

    pkt.pts = start_ts;
    pkt.dts = start_ts;
    pkt.duration = duration;
    pkt.flags |= pkt_flag::KEY;

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_list_fifo_and_prepend() {
        let mut list = PacketList::default();
        assert!(!list.has_head());
        assert!(list.get().is_none());

        let mut a = AVPacket::new(b"a");
        a.pts = 1;
        let mut b = AVPacket::new(b"b");
        b.pts = 2;
        assert_eq!(list.put_move(a, false), 0);
        assert_eq!(list.put_move(b, false), 0);
        assert_eq!(list.get().unwrap().pts, 1);
        assert_eq!(list.get().unwrap().pts, 2);
        assert!(list.get().is_none());

        let mut c = AVPacket::new(b"c");
        c.pts = 3;
        let mut d = AVPacket::new(b"d");
        d.pts = 4;
        assert_eq!(list.put_move(c, false), 0);
        assert_eq!(list.put_move(d, true), 0);
        assert_eq!(list.get().unwrap().pts, 4);
        assert_eq!(list.get().unwrap().pts, 3);
    }

    #[test]
    fn packet_unref_defaults() {
        let mut p = AVPacket::new(b"x");
        p.pts = 5;
        p.dts = 5;
        p.duration = 2;
        av_packet_unref(&mut p);
        assert_eq!(p.pts, AV_NOPTS_VALUE);
        assert_eq!(p.dts, AV_NOPTS_VALUE);
        assert_eq!(p.duration, 0);
        assert_eq!(p.pos, -1);
        assert!(p.data().is_empty());
    }

    #[test]
    fn rescale_ts_skips_nopts() {
        let mut p = AVPacket::new(b"x");
        p.pts = 1000;
        p.dts = AV_NOPTS_VALUE;
        p.duration = 10;
        av_packet_rescale_ts(&mut p, AVRational::new(1, 1000), AVRational::new(1, 90000));
        assert_eq!(p.pts, 90000);
        assert_eq!(p.dts, AV_NOPTS_VALUE);
        assert_eq!(p.duration, 900);
    }
}
