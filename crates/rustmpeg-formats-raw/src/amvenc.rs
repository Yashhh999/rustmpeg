//! AMV muxer - port of `libavformat/amvenc.c` (`ff_amv_muxer`),
//! `FFmpeg` release/9.1.
//!
//! AMV is a hard-coded (and broken) subset of AVI: no separate demuxer (the
//! AVI demuxer reads these), no index, and several header sizes are
//! deliberately written as 0 because some players break on the correct
//! values. The muxer is the only writer of the format.
//!
//! File layout (little-endian):
//!
//! ```text
//! [0]    "RIFF" u32 0 "AMV "              (RIFF size left 0)
//! [12]   "LIST" u32 0 "hdrl"              (LIST size left 0)
//! [24]   "amvh" u32 56
//! [32]   amvh[56]:
//!          +0   u32 us_per_frame
//!          +32  u32 width
//!          +36  u32 height
//!          +40  u32 time_base.den
//!          +44  u32 time_base.num
//!          +48  u32 0
//!          +52  u32 duration (ss/mm/hh packed, patched in the trailer)
//! [88]   "LIST" u32 0 "strl"              (video)
//! [100]  "strh" u32 56 + 56 zero bytes
//! [164]  "strf" u32 36 + 36 zero bytes
//! [208]  "LIST" u32 0 "strl"              (audio)
//! [220]  "strh" u32 48 + 48 zero bytes
//! [276]  "strf" u32 20 + WAVEFORMATEX(+2 pad)
//! [304]  "LIST" u32 0 "movi"              (LIST size left 0)
//! [316]  packets: "00dc"|"01wb" u32 size payload (NOT even-padded)
//! ...    "AMV_" "END_"
//! ```
//!
//! The `strh`/`strf` chunk sizes ARE written (by `ff_end_tag`), unlike the
//! `LIST` sizes which stay 0 (`amv_start_tag`/`amv_end_tag`). Packet chunks
//! are never even-padded; only the `LIST` end tags pad a trailing byte.
//!
//! # Port notes / limits
//!
//! * `amv_init` runs at the top of `write_header` (the local `OutputFormat`
//!   trait has no separate `init` callback). The upstream seekability check
//!   (`s->pb->seekable & AVIO_SEEKABLE_NORMAL`) cannot be expressed on the
//!   write-only `AvioWrite` trait; callers must use a seekable sink (the
//!   trailer seeks back to patch the duration). `write_trailer_seekable` /
//!   `patch_duration` perform the patch; the plain `OutputFormat::write_trailer`
//!   leaves the duration field 0.
//! * The header is assembled in a `Vec<u8>` and written in one go, because
//!   `ff_end_tag` seeks back to patch the `strh`/`strf` sizes and `AvioWrite`
//!   cannot seek. Byte output is identical for a correct sink; only the
//!   partial-write-on-error behaviour differs from upstream's incremental
//!   writes.
//! * `av_assert0` maps to `debug_assert!` (crate convention); the
//!   `av_assert0(0)` dead-code guards `panic!`. `av_assert1` is a no-op in
//!   release upstream (`ASSERT_LEVEL == 0`), mapped to `debug_assert!`.
//! * `av_new_packet`'s `ENOMEM` path is not modelled (Rust allocation aborts).
//! * The `apad` packet is a private `AVPacket` (upstream aliases
//!   `ffformatcontext(s)->pkt`); observable behaviour is identical.
//! * The `ff_amv_muxer` registration metadata (`mime_type = "video/amv"`,
//!   `extensions = "amv"`, `audio_codec = ADPCM_IMA_AMV`,
//!   `video_codec = AMV`, `subtitle_codec = NONE`,
//!   `FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`) is
//!   not modelled: the local `OutputFormat` trait only exposes
//!   `name`/`long_name`/`write_header`/`write_packet`/`write_trailer`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::trivially_copy_pass_by_ref
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_IMA_AMV, AV_CODEC_ID_AMV};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{
    AVFormatContext, AV_TIME_BASE, AV_TIME_BASE_Q, OutputFormat,
};
use rustmpeg_util::{av_rescale, av_rescale_q, AVPacket};

use crate::muxio::{wfourcc, wl32, AvioWriteSeek};

/// `AMV_STREAM_COUNT`.
pub const AMV_STREAM_COUNT: i32 = 2;
/// `AMV_STREAM_VIDEO`.
pub const AMV_STREAM_VIDEO: i32 = 0;
/// `AMV_STREAM_AUDIO`.
pub const AMV_STREAM_AUDIO: i32 = 1;
/// `AMV_VIDEO_STRH_SIZE`.
pub const AMV_VIDEO_STRH_SIZE: i64 = 56;
/// `AMV_VIDEO_STRF_SIZE`.
pub const AMV_VIDEO_STRF_SIZE: i64 = 36;
/// `AMV_AUDIO_STRH_SIZE`.
pub const AMV_AUDIO_STRH_SIZE: i64 = 48;
/// `AMV_AUDIO_STRF_SIZE` (`sizeof(WAVEFORMATEX) + 2`).
pub const AMV_AUDIO_STRF_SIZE: usize = 20;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (avcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;
/// `SEEK_SET`.
const SEEK_SET: i32 = 0;

/// `FFALIGN(x, a)` for `i32` (C macro, wrapping add).
fn ffalign(x: i32, a: i32) -> i32 {
    x.wrapping_add(a - 1) & !(a - 1)
}

/// Buffered header writer: the `ff_*_tag` helpers seek back to patch chunk
/// sizes, which the write-only `AvioWrite` sink cannot do. Assembling the
/// (small, fixed-size) header in a `Vec<u8>` reproduces the exact bytes.
struct Hdr {
    buf: Vec<u8>,
}

impl Hdr {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(316),
        }
    }

    fn pos(&self) -> i64 {
        self.buf.len() as i64
    }

    fn put(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    fn wl32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn fourcc(&mut self, tag: &[u8; 4]) {
        self.buf.extend_from_slice(tag);
    }

    /// `amv_start_tag`: fourcc + size 0, returns the payload position.
    fn amv_start_tag(&mut self, tag: &[u8; 4]) -> i64 {
        self.fourcc(tag);
        self.wl32(0);
        self.pos()
    }

    /// `ff_start_tag`: fourcc + size -1, returns the payload position.
    fn ff_start_tag(&mut self, tag: &[u8; 4]) -> i64 {
        self.fourcc(tag);
        self.wl32(u32::MAX);
        self.pos()
    }

    /// `ffio_fill(pb, 0, n)`.
    fn fill_zero(&mut self, n: usize) {
        self.buf.resize(self.buf.len() + n, 0);
    }

    /// `amv_end_tag`: pads to even, never patches the size.
    fn amv_end_tag(&mut self, start: i64) {
        debug_assert_eq!(start & 1, 0, "av_assert0((start&1) == 0)");
        if self.pos() & 1 != 0 {
            self.buf.push(0);
        }
    }

    /// `ff_end_tag`: pads to even and patches the size field at `start - 4`.
    fn ff_end_tag(&mut self, start: i64) {
        debug_assert_eq!(start & 1, 0, "av_assert0((start&1) == 0)");
        let pos = self.pos();
        if pos & 1 != 0 {
            self.buf.push(0);
        }
        let size = (pos - start) as u32;
        let off = (start - 4) as usize;
        self.buf[off..off + 4].copy_from_slice(&size.to_le_bytes());
    }
}

/// `amv_write_vlist` (buffered header form).
fn amv_write_vlist(hdr: &mut Hdr, codec_id: i32) {
    debug_assert_eq!(codec_id, AV_CODEC_ID_AMV, "av_assert0(par->codec_id == AV_CODEC_ID_AMV)");

    let tag_list = hdr.amv_start_tag(b"LIST");
    hdr.fourcc(b"strl");
    let tag_str = hdr.ff_start_tag(b"strh");
    hdr.fill_zero(AMV_VIDEO_STRH_SIZE as usize);
    hdr.ff_end_tag(tag_str);

    let tag_str = hdr.ff_start_tag(b"strf");
    hdr.fill_zero(AMV_VIDEO_STRF_SIZE as usize);
    hdr.ff_end_tag(tag_str);

    hdr.amv_end_tag(tag_list);
}

/// `amv_write_alist` (buffered header form).
fn amv_write_alist(hdr: &mut Hdr, codec_id: i32, channels: i32, sample_rate: i32) {
    debug_assert_eq!(
        codec_id,
        AV_CODEC_ID_ADPCM_IMA_AMV,
        "av_assert0(par->codec_id == AV_CODEC_ID_ADPCM_IMA_AMV)"
    );

    let tag_list = hdr.amv_start_tag(b"LIST");
    hdr.fourcc(b"strl");
    let tag_str = hdr.ff_start_tag(b"strh");
    hdr.fill_zero(AMV_AUDIO_STRH_SIZE as usize);
    hdr.ff_end_tag(tag_str);

    // Bodge an (incorrect) WAVEFORMATEX (+2 pad bytes).
    let tag_str = hdr.ff_start_tag(b"strf");
    let mut buf = [0u8; AMV_AUDIO_STRF_SIZE];
    buf[0..2].copy_from_slice(&1u16.to_le_bytes());
    buf[2..4].copy_from_slice(&(channels as u16).to_le_bytes());
    buf[4..8].copy_from_slice(&(sample_rate as u32).to_le_bytes());
    buf[8..12].copy_from_slice(
        &sample_rate
            .wrapping_mul(channels)
            .wrapping_mul(2)
            .to_le_bytes(),
    );
    buf[12..14].copy_from_slice(&2u16.to_le_bytes());
    buf[14..16].copy_from_slice(&16u16.to_le_bytes());
    buf[16..18].copy_from_slice(&0u16.to_le_bytes());
    buf[18..20].copy_from_slice(&0u16.to_le_bytes());
    hdr.put(&buf);
    hdr.ff_end_tag(tag_str);

    hdr.amv_end_tag(tag_list);
}

/// `amv_end_tag` on a live (seekable) sink: pads to even, never patches.
fn amv_end_tag(io: &mut dyn AvioWrite, start: i64) -> Result<(), i32> {
    debug_assert_eq!(start & 1, 0, "av_assert0((start&1) == 0)");
    let pos = io.avio_tell();
    if pos & 1 != 0 {
        io.avio_write(&[0u8; 1])?;
    }
    Ok(())
}

/// AMV muxer (`ff_amv_muxer`).
#[derive(Debug, Default)]
pub struct AmvMuxer {
    riff_start: i64,
    movi_list: i64,
    offset_duration: i64,
    last_stream: i32,

    us_per_frame: i32,
    aframe_size: i32,
    ablock_align: i32,
    apad: AVPacket,
    vpad: AVPacket,

    /// Cumulative PTS values for each stream, used for the final
    /// duration calculation.
    lastpts: [i64; AMV_STREAM_COUNT as usize],
}

impl AmvMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `amv_init`.
    fn amv_init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        self.last_stream = -1;

        if ctx.streams.len() != AMV_STREAM_COUNT as usize {
            // av_log(s, AV_LOG_ERROR, "AMV files only support 2 streams\n");
            return Err(AVERROR_EINVAL);
        }

        let vst = &ctx.streams[AMV_STREAM_VIDEO as usize];
        let ast = &ctx.streams[AMV_STREAM_AUDIO as usize];

        if vst.codecpar.codec_id != AV_CODEC_ID_AMV {
            // av_log(s, AV_LOG_ERROR, "First AMV stream must be %s\n", ...);
            return Err(AVERROR_EINVAL);
        }

        // av_assert1(ast->codecpar->codec_id == AV_CODEC_ID_ADPCM_IMA_AMV);
        debug_assert_eq!(
            ast.codecpar.codec_id,
            AV_CODEC_ID_ADPCM_IMA_AMV,
            "av_assert1(ast->codecpar->codec_id == AV_CODEC_ID_ADPCM_IMA_AMV)"
        );

        // Seekability check (`s->pb->seekable & AVIO_SEEKABLE_NORMAL`) is not
        // expressible on AvioWrite; callers must use a seekable sink.

        self.us_per_frame = av_rescale(
            AV_TIME_BASE,
            i64::from(vst.time_base.num),
            i64::from(vst.time_base.den),
        ) as i32;
        self.aframe_size = av_rescale(
            i64::from(ast.codecpar.sample_rate),
            i64::from(self.us_per_frame),
            AV_TIME_BASE,
        ) as i32;
        self.ablock_align = 8i32.wrapping_add(ffalign(self.aframe_size, 2) / 2);

        // Bail if the framerate's too high. Prevents the audio frame size
        // from getting too small. 63fps is the closest value to 60fps that
        // divides cleanly, so cap it there.
        if self.us_per_frame < 15873 {
            // av_log(s, AV_LOG_ERROR, "Refusing to mux >63fps video\n");
            return Err(AVERROR_EINVAL);
        }

        // frame_size will be set if coming from the encoder. Make sure it
        // has been configured correctly.
        if ast.codecpar.frame_size != 0 {
            let par = &ast.codecpar;
            let mut bad = false;

            if par.frame_size != self.aframe_size {
                // av_log(s, AV_LOG_ERROR, "Invalid audio frame size. Got %d, wanted %d\n", ...);
                bad = true;
            }

            if par.block_align != self.ablock_align {
                // av_log(s, AV_LOG_ERROR, "Invalid audio block align. Got %d, wanted %d\n", ...);
                bad = true;
            }

            if bad {
                // av_log(s, AV_LOG_ERROR, "Try -block_size %d\n", amv->aframe_size);
                return Err(AVERROR_EINVAL);
            }

            // Reaching here implies aframe_size != 0 (frame_size != 0 and
            // frame_size == aframe_size), so the modulo cannot divide by 0.
            if ast.codecpar.sample_rate % self.aframe_size != 0 {
                // av_log(s, AV_LOG_ERROR, "Audio sample rate not a multiple of the frame size.\n"
                //     "Please change video frame rate. Suggested rates: 10,14,15,18,21,25,30\n");
                return Err(AVERROR_EINVAL);
            }
        } else {
            // If remuxing from the same source, then this will match the video.
            let aus = av_rescale(
                AV_TIME_BASE,
                i64::from(ast.time_base.num),
                i64::from(ast.time_base.den),
            ) as i32;
            if aus != self.us_per_frame {
                // av_log(s, AV_LOG_ERROR, "Cannot remux streams with a different time base\n");
                return Err(AVERROR_EINVAL);
            }
        }

        // Allocate and fill dummy packet so we can pad the audio.
        // av_new_packet(apad, ablock_align): rejects negative / too-large sizes.
        if self.ablock_align < 0
            || self.ablock_align > i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE
        {
            return Err(AVERROR_EINVAL);
        }
        let mut apad = AVPacket::with_capacity(self.ablock_align as usize);
        apad.stream_index = AMV_STREAM_AUDIO;
        {
            // memset(apad->data, 0, ablock_align) is the zeroed allocation;
            // AV_WL32(apad->data + 4, aframe_size). Guarded so a degenerate
            // ablock_align < 8 (negative aframe_size) cannot panic; the bytes
            // beyond the packet payload are never written out.
            let data = apad.make_writable();
            if data.len() >= 8 {
                data[4..8].copy_from_slice(&(self.aframe_size as u32).to_le_bytes());
            }
        }
        self.apad = apad;

        let mut vpad = AVPacket::new(&[]);
        vpad.stream_index = AMV_STREAM_VIDEO;
        vpad.duration = 1;
        self.vpad = vpad;
        Ok(())
    }

    /// `amv_write_packet_internal`.
    fn amv_write_packet_internal(
        &mut self,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let idx = pkt.stream_index;
        if idx == AMV_STREAM_VIDEO {
            wfourcc(io, b"00dc")?;
        } else if idx == AMV_STREAM_AUDIO {
            wfourcc(io, b"01wb")?;
        } else {
            // av_assert0(0)
            panic!("amv: invalid stream index {idx}");
        }

        if idx == AMV_STREAM_AUDIO && pkt.size() as i32 != self.ablock_align {
            // Can happen when remuxing files produced by another encoder.
            // av_log(s, AV_LOG_WARNING, "Invalid audio packet size (%d != %d)\n", ...);
            // Log-only; the packet is still written verbatim.
        }

        wl32(io, pkt.size() as u32)?;
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5); // AVERROR(EIO): short write
        }

        self.lastpts[idx as usize] = self.lastpts[idx as usize].wrapping_add(pkt.duration);
        self.last_stream = idx;
        Ok(())
    }

    /// `amv_pad`.
    fn amv_pad(
        &mut self,
        nb_streams: i32,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let stream_index = pkt.stream_index;

        if stream_index != self.last_stream {
            return Ok(());
        }

        let stream_index = (stream_index + 1) % nb_streams;
        if stream_index == AMV_STREAM_VIDEO {
            let vpad = self.vpad.clone();
            self.amv_write_packet_internal(io, &vpad)
        } else if stream_index == AMV_STREAM_AUDIO {
            let apad = self.apad.clone();
            self.amv_write_packet_internal(io, &apad)
        } else {
            // av_assert0(0)
            panic!("amv: invalid stream index {stream_index}");
        }
    }

    /// `amv_write_trailer` up to (and including) the `AMV_END_` fourccs.
    /// The duration patch needs a seekable sink; see
    /// [`AmvMuxer::write_trailer_seekable`] / [`AmvMuxer::patch_duration`].
    fn write_trailer_inner(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        // Pad-out one last audio frame if needed.
        if self.last_stream == AMV_STREAM_VIDEO {
            let apad = self.apad.clone();
            self.amv_write_packet_internal(io, &apad)?;
        }

        amv_end_tag(io, self.movi_list)?;
        amv_end_tag(io, self.riff_start)?;

        wfourcc(io, b"AMV_")?;
        wfourcc(io, b"END_")?;
        Ok(())
    }

    /// The 4 duration bytes (`avio_w8 ss; avio_w8 mm; avio_wl16 hh`)
    /// computed from the cumulative `lastpts`.
    fn duration_bytes(&self, ctx: &AVFormatContext) -> [u8; 4] {
        let vst = &ctx.streams[AMV_STREAM_VIDEO as usize];
        let ast = &ctx.streams[AMV_STREAM_AUDIO as usize];

        let maxpts = av_rescale_q(self.lastpts[AMV_STREAM_VIDEO as usize], vst.time_base, AV_TIME_BASE_Q)
            .max(av_rescale_q(
                self.lastpts[AMV_STREAM_AUDIO as usize],
                ast.time_base,
                AV_TIME_BASE_Q,
            ));

        // C uses `int` (i32) for ss/mm/hh: the int64 division result is
        // truncated on assignment, and avio_wl16 takes the low 16 bits of
        // (unsigned int)hh. Mirror the i32 arithmetic exactly.
        let mut ss = (maxpts / AV_TIME_BASE) as i32;
        let mut mm = ss / 60;
        let hh = mm / 60;
        ss %= 60;
        mm %= 60;

        let hh = hh as u32;
        [
            ss as u8,
            mm as u8,
            (hh & 0xff) as u8,
            ((hh >> 8) & 0xff) as u8,
        ]
    }

    /// `amv_write_trailer` with a seekable sink: writes the trailer, then
    /// seeks back to the `amvh` duration field and patches it (the cursor
    /// ends at `offset_duration + 4`, like upstream).
    ///
    /// # Errors
    /// Propagates seek/write errors from the sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        self.write_trailer_inner(io)?;
        let off = self.offset_duration;
        io.avio_seek(off, SEEK_SET)?;
        let dur = self.duration_bytes(ctx);
        let n = io.avio_write(&dur)?;
        if n != dur.len() {
            return Err(-5); // AVERROR(EIO): short write
        }
        Ok(())
    }

    /// Patch the `amvh` duration field of a finished buffer (the
    /// non-seekable-sink counterpart of [`AmvMuxer::write_trailer_seekable`]).
    pub fn patch_duration(&self, ctx: &AVFormatContext, buf: &mut [u8]) {
        let off = self.offset_duration;
        if off < 0 {
            return;
        }
        let off = off as usize;
        if off + 4 > buf.len() {
            return;
        }
        let dur = self.duration_bytes(ctx);
        buf[off..off + 4].copy_from_slice(&dur);
    }
}

impl OutputFormat for AmvMuxer {
    fn name(&self) -> &'static str {
        "amv"
    }

    fn long_name(&self) -> &'static str {
        "AMV"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.amv_init(ctx)?;

        let base = io.avio_tell();
        let vst = &ctx.streams[AMV_STREAM_VIDEO as usize];
        let ast = &ctx.streams[AMV_STREAM_AUDIO as usize];

        let mut hdr = Hdr::new();
        self.riff_start = base + hdr.amv_start_tag(b"RIFF");
        hdr.fourcc(b"AMV ");
        let list1 = base + hdr.amv_start_tag(b"LIST");
        hdr.fourcc(b"hdrl");

        hdr.fourcc(b"amvh");
        hdr.wl32(56);

        let mut amvh = [0u8; 56];
        amvh[0..4].copy_from_slice(&(self.us_per_frame as u32).to_le_bytes());
        amvh[32..36].copy_from_slice(&(vst.codecpar.width as u32).to_le_bytes());
        amvh[36..40].copy_from_slice(&(vst.codecpar.height as u32).to_le_bytes());
        amvh[40..44].copy_from_slice(&(vst.time_base.den as u32).to_le_bytes());
        amvh[44..48].copy_from_slice(&(vst.time_base.num as u32).to_le_bytes());
        amvh[48..52].copy_from_slice(&0u32.to_le_bytes());
        amvh[52..56].copy_from_slice(&0u32.to_le_bytes()); // duration, filled in later
        hdr.put(&amvh);
        self.offset_duration = base + hdr.pos() - 4;

        amv_write_vlist(&mut hdr, vst.codecpar.codec_id);
        amv_write_alist(
            &mut hdr,
            ast.codecpar.codec_id,
            ast.codecpar.ch_layout.nb_channels,
            ast.codecpar.sample_rate,
        );
        hdr.amv_end_tag(list1);

        self.movi_list = base + hdr.amv_start_tag(b"LIST");
        hdr.fourcc(b"movi");

        let n = io.avio_write(&hdr.buf)?;
        if n != hdr.buf.len() {
            return Err(-5); // AVERROR(EIO): short write
        }

        ctx.format_name = "amv".to_string();
        ctx.format_long_name = "AMV".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let nb_streams = ctx.streams.len() as i32;

        // Add a dummy frame if we've received two of the same index.
        self.amv_pad(nb_streams, io, pkt)?;
        self.amv_write_packet_internal(io, pkt)?;

        if pkt.stream_index == AMV_STREAM_VIDEO {
            // Save the last packet for padding.
            // av_packet_unref(amv->vpad); av_packet_ref(amv->vpad, pkt);
            self.vpad = pkt.clone();
        }

        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: the trailer is written but the duration
        // field stays 0. Use write_trailer_seekable / patch_duration.
        self.write_trailer_inner(io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
    use rustmpeg_util::AVRational;

    /// 160x128, 10 fps, 22050 Hz mono: us_per_frame=100000,
    /// aframe_size=2205, ablock_align=1111.
    fn make_ctx() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("test.amv");
        let vst = ctx.new_stream();
        vst.codecpar.codec_id = AV_CODEC_ID_AMV;
        vst.codecpar.width = 160;
        vst.codecpar.height = 128;
        vst.time_base = AVRational::new(1, 10);
        let ast = ctx.new_stream();
        ast.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_AMV;
        ast.codecpar.sample_rate = 22050;
        ast.codecpar.ch_layout.nb_channels = 1;
        ast.time_base = AVRational::new(1, 10);
        ctx
    }

    fn vid(data: &[u8], duration: i64) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.stream_index = AMV_STREAM_VIDEO;
        p.duration = duration;
        p
    }

    fn aud(data: &[u8], duration: i64) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.stream_index = AMV_STREAM_AUDIO;
        p.duration = duration;
        p
    }

    fn apad_data(aframe_size: i32) -> Vec<u8> {
        let mut v = vec![0u8; 1111];
        v[4..8].copy_from_slice(&(aframe_size as u32).to_le_bytes());
        v
    }

    /// Minimal AMV parser: returns (header_len, [(stream_index, payload)]).
    fn parse_amv(data: &[u8]) -> (usize, Vec<(i32, Vec<u8>)>) {
        let u32le = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        assert_eq!(&data[0..4], b"RIFF");
        assert_eq!(&data[8..12], b"AMV ");
        let mut off = 304usize; // movi LIST header
        assert_eq!(&data[off..off + 4], b"LIST");
        assert_eq!(&data[off + 8..off + 12], b"movi");
        off += 12;
        let mut pkts = Vec::new();
        while off + 8 <= data.len() {
            let tag = &data[off..off + 4];
            let si = if tag == b"00dc" {
                0
            } else if tag == b"01wb" {
                1
            } else {
                break;
            };
            let sz = u32le(off + 4) as usize;
            pkts.push((si, data[off + 8..off + 8 + sz].to_vec()));
            off += 8 + sz;
        }
        (316, pkts)
    }

    #[test]
    fn header_layout_matches_c() {
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let out = io.as_bytes().to_vec();
        assert_eq!(out.len(), 316, "header is 316 bytes");
        assert_eq!(mux.offset_duration, 84);
        assert_eq!(mux.riff_start, 8);
        // amv_start_tag returns the payload position (after "LIST" + u32 size).
        assert_eq!(mux.movi_list, 312);

        let u32le = |o: usize| u32::from_le_bytes(out[o..o + 4].try_into().unwrap());
        let u16le = |o: usize| u16::from_le_bytes(out[o..o + 2].try_into().unwrap());
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(u32le(4), 0);
        assert_eq!(&out[8..12], b"AMV ");
        assert_eq!(&out[12..16], b"LIST");
        assert_eq!(u32le(16), 0);
        assert_eq!(&out[20..24], b"hdrl");
        assert_eq!(&out[24..28], b"amvh");
        assert_eq!(u32le(28), 56);
        // amvh fields
        assert_eq!(u32le(32), 100000); // us_per_frame
        assert_eq!(u32le(64), 160); // width
        assert_eq!(u32le(68), 128); // height
        assert_eq!(u32le(72), 10); // time_base.den
        assert_eq!(u32le(76), 1); // time_base.num
        assert_eq!(u32le(80), 0);
        assert_eq!(u32le(84), 0); // duration, patched later
        // video strl
        assert_eq!(&out[88..92], b"LIST");
        assert_eq!(u32le(92), 0);
        assert_eq!(&out[96..100], b"strl");
        assert_eq!(&out[100..104], b"strh");
        assert_eq!(u32le(104), 56);
        assert_eq!(&out[164..168], b"strf");
        assert_eq!(u32le(168), 36);
        // audio strl
        assert_eq!(&out[208..212], b"LIST");
        assert_eq!(u32le(212), 0);
        assert_eq!(&out[216..220], b"strl");
        assert_eq!(&out[220..224], b"strh");
        assert_eq!(u32le(224), 48);
        assert_eq!(&out[276..280], b"strf");
        assert_eq!(u32le(280), 20);
        // WAVEFORMATEX (+2 pad): tag 1, ch 1, rate 22050, avg 44100, align 2, bits 16
        assert_eq!(u16le(284), 1);
        assert_eq!(u16le(286), 1);
        assert_eq!(u32le(288), 22050);
        assert_eq!(u32le(292), 44100);
        assert_eq!(u16le(296), 2);
        assert_eq!(u16le(298), 16);
        assert_eq!(u16le(300), 0);
        assert_eq!(u16le(302), 0);
        // movi
        assert_eq!(&out[304..308], b"LIST");
        assert_eq!(u32le(308), 0);
        assert_eq!(&out[312..316], b"movi");
    }

    #[test]
    fn duration_field_seconds() {
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();

        // 25 video frames at 1/10 -> 2.5 s.
        mux.lastpts[0] = 25;
        mux.lastpts[1] = 0;
        assert_eq!(mux.duration_bytes(&ctx), [2, 0, 0, 0]);

        // 3723 s = 1 h 2 m 3 s.
        mux.lastpts[0] = 3723 * 10;
        assert_eq!(mux.duration_bytes(&ctx), [3, 2, 1, 0]);

        // Audio stream dominates.
        mux.lastpts[0] = 0;
        mux.lastpts[1] = 25;
        assert_eq!(mux.duration_bytes(&ctx), [2, 0, 0, 0]);

        // max() of the two.
        mux.lastpts[0] = 10;
        mux.lastpts[1] = 40;
        assert_eq!(mux.duration_bytes(&ctx), [4, 0, 0, 0]);

        // 256 hours exercises the high byte of avio_wl16(hh).
        mux.lastpts[0] = 256 * 3600 * 10;
        mux.lastpts[1] = 0;
        assert_eq!(mux.duration_bytes(&ctx), [0, 0, 0, 1]);

        // Negative maxpts: C int division truncates toward zero and % keeps
        // the dividend sign; avio_w8 writes the low byte. FFMAX needs both
        // streams negative to win over 0.
        mux.lastpts[0] = -10;
        mux.lastpts[1] = -10;
        assert_eq!(mux.duration_bytes(&ctx), [0xff, 0, 0, 0]);
    }

    #[test]
    fn pad_inserts_missing_stream_frame() {
        // V V -> V A(pad) V A(pad): two video frames in a row insert an
        // audio pad, and the trailer appends one more (last frame is video).
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x11; 8], 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x22; 8], 1)).unwrap();
        mux.write_trailer_seekable(&ctx, &mut io).unwrap();
        let out = io.into_bytes();
        let (_, pkts) = parse_amv(&out);
        assert_eq!(pkts.len(), 4);
        assert_eq!(pkts[0].0, 0);
        assert_eq!(pkts[0].1, vec![0x11; 8]);
        assert_eq!(pkts[1].0, 1, "audio pad inserted");
        assert_eq!(pkts[1].1, apad_data(2205));
        assert_eq!(pkts[2].0, 0);
        assert_eq!(pkts[2].1, vec![0x22; 8]);
        assert_eq!(pkts[3].0, 1, "trailer audio pad");
        assert_eq!(pkts[3].1, apad_data(2205));

        // V A A -> V A V(pad) A: two audio frames in a row insert a video pad
        // (a copy of the most recent video frame).
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x33; 8], 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &aud(&[0x44; 1111], 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &aud(&[0x55; 1111], 1)).unwrap();
        mux.write_trailer_seekable(&ctx, &mut io).unwrap();
        let out = io.into_bytes();
        let (_, pkts) = parse_amv(&out);
        assert_eq!(pkts.len(), 4);
        assert_eq!(pkts[0].1, vec![0x33; 8]);
        assert_eq!(pkts[1].1, vec![0x44; 1111]);
        assert_eq!(pkts[2].0, 0, "video pad inserted");
        assert_eq!(pkts[2].1, vec![0x33; 8], "vpad is a copy of the last video frame");
        assert_eq!(pkts[3].1, vec![0x55; 1111]);
    }

    #[test]
    fn trailer_appends_audio_pad() {
        // V A V (ends on video) -> trailer appends one audio pad.
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x11; 8], 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &aud(&[0x44; 1111], 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x22; 8], 1)).unwrap();
        mux.write_trailer_seekable(&ctx, &mut io).unwrap();
        let out = io.into_bytes();
        let (_, pkts) = parse_amv(&out);
        assert_eq!(pkts.len(), 4);
        assert_eq!(pkts[3].0, 1, "trailer audio pad");
        assert_eq!(pkts[3].1, apad_data(2205));
        // Ends with AMV_END_ (after the even pad).
        assert!(out.ends_with(b"AMV_END_"));
    }

    #[test]
    fn init_rejects_bad_params() {
        // Wrong stream count.
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));
        assert!(io.as_bytes().is_empty());

        // Video codec is not AMV.
        let mut ctx = make_ctx();
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_AMV;
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));
        assert!(io.as_bytes().is_empty());

        // >63 fps (us_per_frame < 15873).
        let mut ctx = make_ctx();
        ctx.streams[0].time_base = AVRational::new(1, 100);
        ctx.streams[1].time_base = AVRational::new(1, 100);
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));

        // frame_size mismatch (encoder path).
        let mut ctx = make_ctx();
        ctx.streams[1].codecpar.frame_size = 1024;
        ctx.streams[1].codecpar.block_align = 520;
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));

        // block_align mismatch.
        let mut ctx = make_ctx();
        ctx.streams[1].codecpar.frame_size = 2205;
        ctx.streams[1].codecpar.block_align = 520;
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));

        // sample_rate not a multiple of aframe_size.
        let mut ctx = make_ctx();
        ctx.streams[1].codecpar.sample_rate = 22051;
        ctx.streams[1].codecpar.frame_size = 2205;
        ctx.streams[1].codecpar.block_align = 1111;
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));

        // Remux path: audio time base differs from video.
        let mut ctx = make_ctx();
        ctx.streams[1].time_base = AVRational::new(1, 20);
        let mut io = MemoryIo::new_writable();
        assert_eq!(AmvMuxer::new().write_header(&mut ctx, &mut io), Err(-22));

        // Encoder path that DOES match: frame_size=2205, block_align=1111.
        let mut ctx = make_ctx();
        ctx.streams[1].codecpar.frame_size = 2205;
        ctx.streams[1].codecpar.block_align = 1111;
        let mut io = MemoryIo::new_writable();
        AmvMuxer::new().write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(io.as_bytes().len(), 316);
    }

    #[test]
    fn patch_duration_and_non_seekable_trailer() {
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x11; 8], 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &aud(&[0x44; 1111], 1)).unwrap();
        // Trait write_trailer: no seek, duration field stays 0.
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut out = io.into_bytes();
        assert_eq!(&out[84..88], &[0, 0, 0, 0]);
        // patch_duration fixes it (1 video + 1 audio frame = 0.1 s -> ss 0).
        mux.patch_duration(&ctx, &mut out);
        assert_eq!(&out[84..88], &[0, 0, 0, 0]);

        // 25 frames -> 2.5 s -> ss 2.
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for i in 0..25 {
            mux.write_packet(&mut ctx, &mut io, &vid(&[i as u8; 8], 1)).unwrap();
            mux.write_packet(&mut ctx, &mut io, &aud(&[0x44; 1111], 1)).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut out = io.into_bytes();
        mux.patch_duration(&ctx, &mut out);
        assert_eq!(&out[84..88], &[2, 0, 0, 0]);
    }

    #[test]
    fn write_trailer_seekable_cursor() {
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&[0x11; 8], 1)).unwrap();
        mux.write_trailer_seekable(&ctx, &mut io).unwrap();
        // Upstream leaves the cursor at offset_duration + 4.
        assert_eq!(io.avio_tell(), 84 + 4);
    }

    #[test]
    fn packet_size_mismatch_still_writes() {
        // Audio packet whose size != ablock_align is written verbatim
        // (upstream only logs a warning).
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &aud(&[0x77; 100], 1)).unwrap();
        mux.write_trailer_seekable(&ctx, &mut io).unwrap();
        let out = io.into_bytes();
        let (_, pkts) = parse_amv(&out);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].1, vec![0x77; 100]);
    }

    #[test]
    fn full_roundtrip() {
        let mut ctx = make_ctx();
        let mut mux = AmvMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let v1 = vec![0xa1; 20];
        let v2 = vec![0xa2; 24];
        let a1 = vec![0xb1; 1111];
        mux.write_packet(&mut ctx, &mut io, &vid(&v1, 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &aud(&a1, 1)).unwrap();
        mux.write_packet(&mut ctx, &mut io, &vid(&v2, 1)).unwrap();
        mux.write_trailer_seekable(&ctx, &mut io).unwrap();
        let out = io.into_bytes();
        let (hdr, pkts) = parse_amv(&out);
        assert_eq!(hdr, 316);
        assert_eq!(pkts.len(), 4); // V A V + trailer audio pad
        assert_eq!(pkts[0].1, v1);
        assert_eq!(pkts[1].1, a1);
        assert_eq!(pkts[2].1, v2);
        assert_eq!(pkts[3].1, apad_data(2205));
        assert!(out.ends_with(b"AMV_END_"));
    }
}
