//! Flash Compatible Streaming Format muxer — port of `libavformat/swfenc.c`
//! (`ff_swf_muxer` + `ff_avm2_muxer`, FFmpeg release/9.1), with the shared
//! `swf.h` surface in [`crate::swf`].
//!
//! Only MP3 audio and FLV1/FlashSV/VP6/PNG/MJPEG video are accepted. The
//! header writes `FWS`, the version byte (4/6/7/8/9), a dummy file length,
//! the RECT, the 8.8 frame rate and a dummy frame count, then optionally a
//! `FileAttributes` tag (version >= 8), a `DefineShape` (PNG/MJPEG) and a
//! `StreamHead2` (MP3). Each video packet emits `VideoStream`/`PlaceObject2`/
//! `VideoFrame` (or `JPEG2` + `PlaceObject` for PNG/MJPEG) tags, the pending
//! MP3 audio is flushed into a `StreamBlock` before every `ShowFrame`, and the
//! trailer writes `End` and back-patches the file length and frame count.
//!
//! # Documented limits
//!
//! * The C muxer streams to a seekable `AVIOContext` (`put_swf_end_tag` seeks
//!   back to patch every tag length). The local `AvioWrite` trait is
//!   write-only, so the [`OutputFormat`] trait methods buffer the whole file
//!   in an internal [`MemoryIo`] (the C `pb`) and emit it at `write_trailer`.
//!   The `write_header_seekable` / `write_packet_seekable` /
//!   `write_trailer_seekable` variants write directly to a seekable sink,
//!   exactly like C. Both paths produce byte-identical output; do not mix
//!   them on the same muxer instance.
//! * Non-seekable output: upstream skips the trailer patch when
//!   `!(pb->seekable & AVIO_SEEKABLE_NORMAL)`. The local sink is always
//!   seekable (`AvioWriteSeek`), so the patch always runs.
//! * `av_fifo_alloc2` failure is `AVERROR(ENOMEM)`; a zero `rate`/`rate_base`
//!   (unset video time base) returns `AVERROR(EINVAL)` where C would divide
//!   by zero.
//! * `swf_deinit` (freeing the audio FIFO) is RAII: [`AVFifo`] is dropped
//!   with the muxer.

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::utils::av_get_audio_frame_duration2;
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::{
    fifo::{
        av_fifo_alloc2, av_fifo_can_read, av_fifo_can_write, av_fifo_read, av_fifo_write, AVFifo,
    },
    pkt_flag, AVPacket,
};

use crate::muxio::AvioWriteSeek;
use crate::swf::*;

/// `FLV_FRAME_INTER` (flv.h): inter-frame flag for FlashSV.
const FLV_FRAME_INTER: u32 = 0x20;
/// `FLV_FRAME_KEY` (flv.h): key-frame flag for FlashSV.
const FLV_FRAME_KEY: u32 = 0x10;

/// Short-write guard (C's `avio_write` returning less than requested).
fn w(io: &mut dyn AvioWriteSeek, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO)
    }
}

/// `avio_w8`.
fn w8(io: &mut dyn AvioWriteSeek, v: u32) -> Result<(), i32> {
    w(io, &[v as u8])
}

/// `avio_wl16`.
fn wl16(io: &mut dyn AvioWriteSeek, v: u32) -> Result<(), i32> {
    w(io, &(v as u16).to_le_bytes())
}

/// `avio_wl32`.
fn wl32(io: &mut dyn AvioWriteSeek, v: u32) -> Result<(), i32> {
    w(io, &v.to_le_bytes())
}

/// `avio_wb32`.
fn wb32(io: &mut dyn AvioWriteSeek, v: u32) -> Result<(), i32> {
    w(io, &v.to_be_bytes())
}

/// `put_swf_tag`: reserve the tag header (2 or 6 bytes) and remember its
/// position for [`put_swf_end_tag`].
fn put_swf_tag(swf: &mut SwfMuxer, pb: &mut dyn AvioWriteSeek, tag: i32) -> Result<(), i32> {
    swf.tag_pos = pb.avio_tell();
    swf.tag = tag;
    if tag & TAG_LONG != 0 {
        wl16(pb, 0)?;
        wl32(pb, 0)?;
    } else {
        wl16(pb, 0)?;
    }
    Ok(())
}

/// `put_swf_end_tag`: seek back and patch the reserved tag header.
fn put_swf_end_tag(swf: &mut SwfMuxer, pb: &mut dyn AvioWriteSeek) -> Result<(), i32> {
    let pos = pb.avio_tell();
    let tag_len = (pos - swf.tag_pos - 2) as i32;
    let mut tag = swf.tag;
    pb.avio_seek(swf.tag_pos, 0)?;
    if tag & TAG_LONG != 0 {
        tag &= !TAG_LONG;
        wl16(pb, ((tag << 6) | 0x3f) as u32)?;
        wl32(pb, (tag_len - 4) as u32)?;
    } else {
        debug_assert!(tag_len < 0x3f, "tag length overflow");
        wl16(pb, ((tag << 6) | tag_len) as u32)?;
    }
    pb.avio_seek(pos, 0)?;
    Ok(())
}

/// `max_nbits`: signed bit width of `val` (SWF coordinates are signed).
fn max_nbits(nbits_ptr: &mut i32, val: i32) {
    if val == 0 {
        return;
    }
    let mut val = val.abs();
    let mut n = 1;
    while val != 0 {
        n += 1;
        val >>= 1;
    }
    if n > *nbits_ptr {
        *nbits_ptr = n;
    }
}

/// `put_swf_rect`: the RECT bit writer (5-bit nbits + 4 signed coordinates).
fn put_swf_rect(
    pb: &mut dyn AvioWriteSeek,
    xmin: i32,
    xmax: i32,
    ymin: i32,
    ymax: i32,
) -> Result<(), i32> {
    let mut p = PutBitContext::new();
    let mut nbits = 0;
    max_nbits(&mut nbits, xmin);
    max_nbits(&mut nbits, xmax);
    max_nbits(&mut nbits, ymin);
    max_nbits(&mut nbits, ymax);
    let mask = (1i32 << nbits) - 1;

    p.put_bits(5, nbits as u64);
    p.put_bits(nbits, (xmin & mask) as u64);
    p.put_bits(nbits, (xmax & mask) as u64);
    p.put_bits(nbits, (ymin & mask) as u64);
    p.put_bits(nbits, (ymax & mask) as u64);
    p.flush_put_bits();
    w(pb, p.output())
}

/// `put_swf_line_edge`: one shape edge (line select + delta).
fn put_swf_line_edge(pb: &mut PutBitContext, dx: i32, dy: i32) {
    pb.put_bits(1, 1); /* edge */
    pb.put_bits(1, 1); /* line select */
    let mut nbits = 2;
    max_nbits(&mut nbits, dx);
    max_nbits(&mut nbits, dy);

    let mask = (1i32 << nbits) - 1;
    pb.put_bits(4, (nbits - 2) as u64); /* 16 bits precision */
    if dx == 0 {
        pb.put_bits(1, 0);
        pb.put_bits(1, 1);
        pb.put_bits(nbits, (dy & mask) as u64);
    } else if dy == 0 {
        pb.put_bits(1, 0);
        pb.put_bits(1, 0);
        pb.put_bits(nbits, (dx & mask) as u64);
    } else {
        pb.put_bits(1, 1);
        pb.put_bits(nbits, (dx & mask) as u64);
        pb.put_bits(nbits, (dy & mask) as u64);
    }
}

/// `put_swf_matrix`: the SWF matrix bit writer.
fn put_swf_matrix(
    pb: &mut dyn AvioWriteSeek,
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    tx: i32,
    ty: i32,
) -> Result<(), i32> {
    let mut p = PutBitContext::new();

    p.put_bits(1, 1); /* a, d present */
    let mut nbits = 1;
    max_nbits(&mut nbits, a);
    max_nbits(&mut nbits, d);
    p.put_bits(5, nbits as u64); /* nb bits */
    p.put_bits(nbits, a as u64);
    p.put_bits(nbits, d as u64);

    p.put_bits(1, 1); /* b, c present */
    let mut nbits = 1;
    max_nbits(&mut nbits, c);
    max_nbits(&mut nbits, b);
    p.put_bits(5, nbits as u64); /* nb bits */
    p.put_bits(nbits, c as u64);
    p.put_bits(nbits, b as u64);

    let mut nbits = 1;
    max_nbits(&mut nbits, tx);
    max_nbits(&mut nbits, ty);
    p.put_bits(5, nbits as u64); /* nb bits */
    p.put_bits(nbits, tx as u64);
    p.put_bits(nbits, ty as u64);

    p.flush_put_bits();
    w(pb, p.output())
}

/// SWF muxer (`SWFEncContext`). `avm2` selects the `avm2` output format
/// (version 9) over `swf`.
#[derive(Debug)]
pub struct SwfMuxer {
    duration_pos: i64,
    tag_pos: i64,
    vframes_pos: i64,
    samples_per_frame: i32,
    sound_samples: i32,
    swf_frame_number: i32,
    video_frame_number: i32,
    tag: i32,
    audio_fifo: Option<AVFifo>,
    /// `audio_par` stream index (last MP3 audio stream).
    audio_st: Option<usize>,
    /// `video_st` / `video_par` stream index (last supported video stream).
    video_st: Option<usize>,
    avm2: bool,
    /// Internal `pb` for the buffered [`OutputFormat`] path. Must be
    /// writable (`MemoryIo::new_writable`), unlike `MemoryIo::default()`.
    pb: MemoryIo,
}

impl Default for SwfMuxer {
    fn default() -> Self {
        Self {
            duration_pos: 0,
            tag_pos: 0,
            vframes_pos: 0,
            samples_per_frame: 0,
            sound_samples: 0,
            swf_frame_number: 0,
            video_frame_number: 0,
            tag: 0,
            audio_fifo: None,
            audio_st: None,
            video_st: None,
            avm2: false,
            pb: MemoryIo::new_writable(),
        }
    }
}

impl SwfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The `avm2` output format (SWF version 9).
    #[must_use]
    pub fn new_avm2() -> Self {
        Self {
            avm2: true,
            ..Self::default()
        }
    }

    /// `swf_write_header` for a seekable sink.
    pub fn write_header_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        swf_write_header(self, io, ctx)
    }

    /// `swf_write_packet` for a seekable sink.
    pub fn write_packet_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        swf_write_packet(self, io, ctx, pkt)
    }

    /// `swf_write_trailer` for a seekable sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        swf_write_trailer(self, io, ctx)
    }
}

/// `swf_write_header`.
fn swf_write_header(
    swf: &mut SwfMuxer,
    pb: &mut dyn AvioWriteSeek,
    ctx: &mut AVFormatContext,
) -> Result<(), i32> {
    swf.sound_samples = 0;
    swf.swf_frame_number = 0;
    swf.video_frame_number = 0;

    for i in 0..ctx.streams.len() {
        let codec_type = ctx.streams[i].codecpar.codec_type;
        let codec_id = ctx.streams[i].codecpar.codec_id;
        if codec_type == AVMEDIA_TYPE_AUDIO {
            if codec_id == AV_CODEC_ID_MP3 {
                swf.audio_st = Some(i);
                swf.audio_fifo =
                    Some(av_fifo_alloc2(AUDIO_FIFO_SIZE, 1, 0).ok_or(-12)?); // AVERROR(ENOMEM)
            } else {
                // av_log ERROR "SWF muxer only supports MP3"
                return Err(-1);
            }
        } else if swf_codec_get_tag(codec_id) != 0
            || codec_id == AV_CODEC_ID_PNG
            || codec_id == AV_CODEC_ID_MJPEG
        {
            swf.video_st = Some(i);
        } else {
            // av_log ERROR "SWF muxer only supports VP6, FLV, Flash Screen Video, PNG and MJPEG"
            return Err(-1);
        }
    }

    let (width, height, rate, rate_base) = if let Some(vst) = swf.video_st {
        let par = &ctx.streams[vst].codecpar;
        let tb = ctx.streams[vst].time_base;
        (par.width, par.height, tb.den, tb.num)
    } else {
        // currently, cannot work correctly if audio only
        (320, 200, 10, 1)
    };
    if rate == 0 || rate_base == 0 {
        // C divides by rate/rate_base (UB when 0); the port reports EINVAL.
        return Err(-22);
    }

    swf.samples_per_frame = if swf.audio_st.is_none() {
        (44100i64 * i64::from(rate_base)) / i64::from(rate)
    } else {
        let sample_rate = ctx.streams[swf.audio_st.unwrap()].codecpar.sample_rate;
        (i64::from(sample_rate) * i64::from(rate_base)) / i64::from(rate)
    } as i32;

    w(pb, b"FWS")?;

    let video_codec = swf.video_st.map(|v| ctx.streams[v].codecpar.codec_id);
    let version = if swf.avm2 {
        9
    } else if matches!(video_codec, Some(AV_CODEC_ID_VP6A | AV_CODEC_ID_VP6F | AV_CODEC_ID_PNG)) {
        8 // version 8 and above support VP6 and PNG codec
    } else if video_codec == Some(AV_CODEC_ID_FLASHSV) {
        7 // version 7 and above support Flash Screen Video codec
    } else if video_codec == Some(AV_CODEC_ID_FLV1) {
        6 // version 6 and above support FLV1 codec
    } else {
        4 // version 4 for mpeg audio support
    };
    w8(pb, version as u32)?;

    wl32(pb, DUMMY_FILE_SIZE)?; /* dummy size (patched if not streamed) */

    put_swf_rect(pb, 0, width * 20, 0, height * 20)?;
    if (i64::from(rate) * 256) / i64::from(rate_base) >= (1 << 16) {
        // av_log ERROR "Invalid (too large) frame rate"
        return Err(-22);
    }
    wl16(pb, (i64::from(rate) * 256 / i64::from(rate_base)) as u32)?; /* frame rate */
    swf.duration_pos = pb.avio_tell();
    wl16(pb, (DUMMY_DURATION * i64::from(rate) / i64::from(rate_base)) as u32)?; /* frame count */

    // swf v8 and later files require a file attribute tag
    if version >= 8 {
        put_swf_tag(swf, pb, TAG_FILEATTRIBUTES)?;
        wl32(pb, (u32::from(version >= 9)) << 3)?; /* ActionScript v3/AVM2 flag */
        put_swf_end_tag(swf, pb)?;
    }

    // define a shape with the jpeg inside
    if matches!(video_codec, Some(AV_CODEC_ID_MJPEG | AV_CODEC_ID_PNG)) {
        put_swf_tag(swf, pb, TAG_DEFINESHAPE)?;

        wl16(pb, SHAPE_ID as u32)?; /* ID of shape */
        put_swf_rect(pb, 0, width, 0, height)?; /* bounding rectangle */
        w8(pb, 1)?; /* one fill style */
        w8(pb, 0x41)?; /* clipped bitmap fill */
        wl16(pb, BITMAP_ID as u32)?; /* bitmap ID */
        put_swf_matrix(pb, 1 << FRAC_BITS, 0, 0, 1 << FRAC_BITS, 0, 0)?;
        w8(pb, 0)?; /* no line style */

        // shape drawing
        let mut p = PutBitContext::new();
        p.put_bits(4, 1); /* one fill bit */
        p.put_bits(4, 0); /* zero line bit */

        p.put_bits(1, 0); /* not an edge */
        p.put_bits(5, (FLAG_MOVETO | FLAG_SETFILL0) as u64);
        p.put_bits(5, 1); /* nbits */
        p.put_bits(1, 0); /* X */
        p.put_bits(1, 0); /* Y */
        p.put_bits(1, 1); /* set fill style 1 */

        put_swf_line_edge(&mut p, width, 0);
        put_swf_line_edge(&mut p, 0, height);
        put_swf_line_edge(&mut p, -width, 0);
        put_swf_line_edge(&mut p, 0, -height);

        p.put_bits(1, 0); /* not an edge */
        p.put_bits(5, 0);

        p.flush_put_bits();
        w(pb, p.output())?;

        put_swf_end_tag(swf, pb)?;
    }

    if swf.audio_st.is_some() {
        let par = &ctx.streams[swf.audio_st.unwrap()].codecpar;
        let mut v: u32 = 0;

        // start sound
        put_swf_tag(swf, pb, TAG_STREAMHEAD2)?;
        match par.sample_rate {
            11025 => v |= 1 << 2,
            22050 => v |= 2 << 2,
            44100 => v |= 3 << 2,
            _ => {
                // av_log ERROR "swf does not support that sample rate"
                return Err(-1);
            }
        }
        v |= 0x02; /* 16 bit playback */
        if par.ch_layout.nb_channels == 2 {
            v |= 0x01; /* stereo playback */
        }
        w8(pb, v)?;
        v |= 0x20; /* mp3 compressed */
        w8(pb, v)?;
        wl16(pb, swf.samples_per_frame as u32)?; /* avg samples per frame */
        wl16(pb, 0)?;

        put_swf_end_tag(swf, pb)?;
    }

    Ok(())
}

/// `fifo_avio_wrapper` + `av_fifo_read_to_cb`: drain the audio FIFO into `pb`.
///
/// C writes the FIFO straight into the AVIO via a callback; the local port
/// reads the FIFO into a scratch buffer and writes it (byte-identical output).
fn fifo_drain(swf: &mut SwfMuxer, pb: &mut dyn AvioWriteSeek) -> Result<(), i32> {
    let frame_size = swf
        .audio_fifo
        .as_ref()
        .map_or(0, |f| av_fifo_can_read(f));
    if frame_size == 0 {
        return Ok(());
    }
    put_swf_tag(swf, pb, TAG_STREAMBLOCK | TAG_LONG)?;
    wl16(pb, swf.sound_samples as u32)?;
    wl16(pb, 0)?; // seek samples
    let mut buf = vec![0u8; frame_size];
    if let Some(fifo) = swf.audio_fifo.as_mut() {
        let _ = av_fifo_read(fifo, &mut buf, frame_size);
    }
    w(pb, &buf)?;
    put_swf_end_tag(swf, pb)?;

    // update FIFO
    swf.sound_samples = 0;
    Ok(())
}

/// `swf_write_video`.
fn swf_write_video(
    swf: &mut SwfMuxer,
    pb: &mut dyn AvioWriteSeek,
    par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    buf: &[u8],
    _size: i32,
    pkt_flags: i32,
) -> Result<(), i32> {
    let codec_tag = swf_codec_get_tag(par.codec_id);

    // Flash Player limit
    if swf.swf_frame_number == 16000 {
        // av_log INFO "warning: Flash Player limit of 16000 frames reached"
    }

    if codec_tag != 0 {
        if swf.video_frame_number == 0 {
            // create a new video object
            put_swf_tag(swf, pb, TAG_VIDEOSTREAM)?;
            wl16(pb, VIDEO_ID as u32)?;
            swf.vframes_pos = pb.avio_tell();
            wl16(pb, 15000)?; /* hard flash player limit */
            wl16(pb, par.width as u32)?;
            wl16(pb, par.height as u32)?;
            w8(pb, 0)?;
            w8(pb, codec_tag)?;
            put_swf_end_tag(swf, pb)?;

            // place the video object for the first time
            put_swf_tag(swf, pb, TAG_PLACEOBJECT2)?;
            w8(pb, 0x36)?;
            wl16(pb, 1)?;
            wl16(pb, VIDEO_ID as u32)?;
            put_swf_matrix(pb, 1 << FRAC_BITS, 0, 0, 1 << FRAC_BITS, 0, 0)?;
            wl16(pb, swf.video_frame_number as u32)?;
            w(pb, b"video")?;
            w8(pb, 0x00)?;
            put_swf_end_tag(swf, pb)?;
        } else {
            // mark the character for update
            put_swf_tag(swf, pb, TAG_PLACEOBJECT2)?;
            w8(pb, 0x11)?;
            wl16(pb, 1)?;
            wl16(pb, swf.video_frame_number as u32)?;
            put_swf_end_tag(swf, pb)?;
        }

        // set video frame data
        put_swf_tag(swf, pb, TAG_VIDEOFRAME | TAG_LONG)?;
        wl16(pb, VIDEO_ID as u32)?;
        wl16(pb, swf.video_frame_number as u32)?;
        swf.video_frame_number += 1;
        if par.codec_id == AV_CODEC_ID_FLASHSV {
            // FrameType and CodecId is needed here even if it is not
            // documented correctly in the SWF specs
            let flags = codec_tag
                | if pkt_flags & pkt_flag::KEY != 0 {
                    FLV_FRAME_KEY
                } else {
                    FLV_FRAME_INTER
                };
            w8(pb, flags)?;
        }
        w(pb, buf)?;
        put_swf_end_tag(swf, pb)?;
    } else if par.codec_id == AV_CODEC_ID_MJPEG || par.codec_id == AV_CODEC_ID_PNG {
        if swf.swf_frame_number > 0 {
            // remove the shape
            put_swf_tag(swf, pb, TAG_REMOVEOBJECT)?;
            wl16(pb, SHAPE_ID as u32)?; /* shape ID */
            wl16(pb, 1)?; /* depth */
            put_swf_end_tag(swf, pb)?;

            // free the bitmap
            put_swf_tag(swf, pb, TAG_FREECHARACTER)?;
            wl16(pb, BITMAP_ID as u32)?;
            put_swf_end_tag(swf, pb)?;
        }

        put_swf_tag(swf, pb, TAG_JPEG2 | TAG_LONG)?;

        wl16(pb, BITMAP_ID as u32)?; /* ID of the image */

        // a dummy jpeg header seems to be required
        if par.codec_id == AV_CODEC_ID_MJPEG {
            wb32(pb, 0xffd8_ffd9)?;
        }
        w(pb, buf)?; // the jpeg/png image

        put_swf_end_tag(swf, pb)?;

        // draw the shape
        put_swf_tag(swf, pb, TAG_PLACEOBJECT)?;
        wl16(pb, SHAPE_ID as u32)?; /* shape ID */
        wl16(pb, 1)?; /* depth */
        put_swf_matrix(pb, 20 << FRAC_BITS, 0, 0, 20 << FRAC_BITS, 0, 0)?;
        put_swf_end_tag(swf, pb)?;
    }

    swf.swf_frame_number += 1;

    // streaming sound always should be placed just before showframe tags
    if swf.audio_st.is_some() {
        fifo_drain(swf, pb)?;
    }

    // output the frame
    put_swf_tag(swf, pb, TAG_SHOWFRAME)?;
    put_swf_end_tag(swf, pb)?;

    Ok(())
}

/// `swf_write_audio`.
fn swf_write_audio(
    swf: &mut SwfMuxer,
    pb: &mut dyn AvioWriteSeek,
    par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    buf: &[u8],
    size: i32,
) -> Result<(), i32> {
    // Flash Player limit
    if swf.swf_frame_number == 16000 {
        // av_log INFO "warning: Flash Player limit of 16000 frames reached"
    }

    let can_write = swf
        .audio_fifo
        .as_ref()
        .map_or(0, |f| av_fifo_can_write(f));
    if can_write < size as usize {
        // av_log ERROR "audio fifo too small to mux audio essence"
        return Err(-1);
    }

    if let Some(fifo) = swf.audio_fifo.as_mut() {
        let _ = av_fifo_write(fifo, buf, size as usize);
    }
    swf.sound_samples += av_get_audio_frame_duration2(par, size);

    // if audio only stream make sure we add swf frames
    if swf.video_st.is_none() {
        // C passes the audio par (codec_tag 0 -> no video tags) and a NULL buf.
        swf_write_video(swf, pb, par, &[], 0, 0)?;
    }

    Ok(())
}

/// `swf_write_packet`.
fn swf_write_packet(
    swf: &mut SwfMuxer,
    pb: &mut dyn AvioWriteSeek,
    ctx: &mut AVFormatContext,
    pkt: &AVPacket,
) -> Result<(), i32> {
    let Some(par) = ctx
        .streams
        .get(pkt.stream_index.max(0) as usize)
        .map(|st| &st.codecpar)
    else {
        // Upstream would dereference a missing stream.
        return Err(-22);
    };
    if par.codec_type == AVMEDIA_TYPE_AUDIO {
        swf_write_audio(swf, pb, par, pkt.data(), pkt.size() as i32)
    } else {
        swf_write_video(swf, pb, par, pkt.data(), pkt.size() as i32, pkt.flags)
    }
}

/// `swf_write_trailer`.
fn swf_write_trailer(
    swf: &mut SwfMuxer,
    pb: &mut dyn AvioWriteSeek,
    _ctx: &mut AVFormatContext,
) -> Result<(), i32> {
    put_swf_tag(swf, pb, TAG_END)?;
    put_swf_end_tag(swf, pb)?;

    // patch file size and number of frames if not streamed. The local sink is
    // always seekable (AvioWriteSeek), so the AVIO_SEEKABLE_NORMAL check is
    // implied; upstream also requires video_par.
    if swf.video_st.is_some() {
        let file_size = pb.avio_tell();
        pb.avio_seek(4, 0)?;
        wl32(pb, file_size as u32)?;
        pb.avio_seek(swf.duration_pos, 0)?;
        wl16(pb, swf.video_frame_number as u32)?;
        if swf.vframes_pos != 0 {
            pb.avio_seek(swf.vframes_pos, 0)?;
            wl16(pb, swf.video_frame_number as u32)?;
        }
        pb.avio_seek(file_size, 0)?;
    }
    Ok(())
}

impl OutputFormat for SwfMuxer {
    fn name(&self) -> &'static str {
        if self.avm2 {
            "avm2"
        } else {
            "swf"
        }
    }

    fn long_name(&self) -> &'static str {
        if self.avm2 {
            "SWF (ShockWave Flash) (AVM2)"
        } else {
            "SWF (ShockWave Flash)"
        }
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Buffered path: the C pb is seekable, the local AvioWrite is not.
        let _ = io;
        let mut pb = std::mem::take(&mut self.pb);
        let r = swf_write_header(self, &mut pb, ctx);
        self.pb = pb;
        r
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let _ = io;
        let mut pb = std::mem::take(&mut self.pb);
        let r = swf_write_packet(self, &mut pb, ctx, pkt);
        self.pb = pb;
        r
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let mut pb = std::mem::take(&mut self.pb);
        let r = swf_write_trailer(self, &mut pb, ctx);
        self.pb = pb;
        // emit the buffered file
        let data = self.pb.as_bytes().to_vec();
        let n = io.avio_write(&data)?;
        if n != data.len() {
            return Err(-5);
        }
        io.avio_flush()?;
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVRational;

    fn video_ctx(width: i32, height: i32, tb: AVRational, codec: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("swf");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = codec;
        st.codecpar.width = width;
        st.codecpar.height = height;
        st.time_base = tb;
        ctx
    }

    /// Byte length of the RECT at offset 8 (5-bit nbits + 4 * nbits bits).
    fn rect_end(b: &[u8]) -> usize {
        let nbits = (b[8] >> 3) as usize;
        8 + (5 + 4 * nbits + 7) / 8
    }

    #[test]
    fn header_fws_flv1_layout() {
        let mut ctx = video_ctx(64, 48, AVRational::new(1, 10), AV_CODEC_ID_FLV1);
        let mut mux = SwfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header_seekable(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..3], b"FWS");
        assert_eq!(b[3], 6); // FLV1 -> version 6
        assert_eq!(&b[4..8], &DUMMY_FILE_SIZE.to_le_bytes());
        let re = rect_end(b);
        assert_eq!(&b[re..re + 2], &2560u16.to_le_bytes()); // 10 * 256
        assert_eq!(
            &b[re + 2..re + 4],
            &((DUMMY_DURATION * 10) as u16).to_le_bytes()
        );
    }

    #[test]
    fn version_selection() {
        let cases = [
            (AV_CODEC_ID_FLV1, 6),
            (AV_CODEC_ID_FLASHSV, 7),
            (AV_CODEC_ID_VP6F, 8),
            (AV_CODEC_ID_VP6A, 8),
            (AV_CODEC_ID_PNG, 8),
            (AV_CODEC_ID_MJPEG, 4),
        ];
        for (codec, ver) in cases {
            let mut ctx = video_ctx(64, 48, AVRational::new(1, 10), codec);
            let mut mux = SwfMuxer::new();
            let mut io = MemoryIo::new_writable();
            mux.write_header_seekable(&mut ctx, &mut io).unwrap();
            assert_eq!(io.as_bytes()[3], ver, "codec {codec}");
        }
        // avm2 forces version 9
        let mut ctx = video_ctx(64, 48, AVRational::new(1, 10), AV_CODEC_ID_FLV1);
        let mut mux = SwfMuxer::new_avm2();
        let mut io = MemoryIo::new_writable();
        mux.write_header_seekable(&mut ctx, &mut io).unwrap();
        assert_eq!(io.as_bytes()[3], 9);
    }

    #[test]
    fn rejects_unsupported_codecs() {
        // non-MP3 audio
        let mut ctx = AVFormatContext::new("swf");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
        let mut mux = SwfMuxer::new();
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header_seekable(&mut ctx, &mut io), Err(-1));

        // unsupported video
        let mut ctx = AVFormatContext::new("swf");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        let mut mux = SwfMuxer::new();
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header_seekable(&mut ctx, &mut io), Err(-1));
    }

    #[test]
    fn audio_only_header() {
        let mut ctx = AVFormatContext::new("swf");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 1;
        st.time_base = AVRational::new(1, 44100);
        let mut mux = SwfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header_seekable(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..3], b"FWS");
        assert_eq!(b[3], 4); // no video -> version 4
        // 320x200 default rect: 6400x4000 twips, nbits 14 -> 8 bytes
        let re = rect_end(b);
        assert_eq!(&b[re..re + 2], &((10 * 256) as u16).to_le_bytes());
    }
}
