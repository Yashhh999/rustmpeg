//! Interplay MVE demuxer - port of `libavformat/ipmovie.c` (`ff_ipmovie_demuxer`,
//! FFmpeg release/9.1).
//!
//! The Interplay MVE container (Interplay PC game videos) is a chunk/opcode
//! stream wrapped around a signature:
//!
//! ```text
//! "Interplay MVE File\x1A\0\x1A\0"   22-byte signature (incl. trailing NUL)
//! 4 bytes skipped                    (next_chunk_offset = tell + 4)
//! chunks:  [u16le chunk_size][u16le chunk_type] + chunk_size opcode bytes
//! opcodes: [u16le opcode_size][u8 opcode_type][u8 opcode_version] + data
//! ```
//!
//! Chunk types: INIT_AUDIO (0), AUDIO_ONLY (1), INIT_VIDEO (2), VIDEO (3),
//! SHUTDOWN (4), END (5). The opcodes drive the decoder: CREATE_TIMER sets the
//! per-frame PTS increment, INIT_AUDIO_BUFFERS the audio parameters,
//! INIT_VIDEO_BUFFERS the resolution/bpp, SET_PALETTE a 6-bit VGA palette,
//! SET_SKIP_MAP / SET_DECODING_MAP / VIDEO_DATA_* record where the video
//! pieces live, AUDIO_FRAME records the audio payload offset and SEND_BUFFER
//! flags the next frame.
//!
//! The demuxer is deliberately roundabout: `process_ipmovie_chunk` walks the
//! opcodes and only *records* where the audio frame, video data, decode map
//! and skip map live; `load_ipmovie_packet` then seeks around to assemble the
//! next packet. Audio is prioritised over video; a video packet concatenates
//! an 8-byte header (frame format, send-buffer flag and the three piece
//! sizes), the video data, the decode map and the skip map, and carries the
//! palette (`AV_PKT_DATA_PALETTE`) and resolution-change
//! (`AV_PKT_DATA_PARAM_CHANGE`) side data.
//!
//! The video stream uses time base 1/1000000 (63 wrap bits); the audio stream
//! uses 1/sample_rate (32 wrap bits). A file without audio sets
//! `AVFMTCTX_NOHEADER` upstream (streams may appear lazily); the local
//! `AVFormatContext` has no `ctx_flags`, so that flag is not modelled, but the
//! lazy `init_audio` still runs from `process_ipmovie_chunk`.
//!
//! There is no MVE muxer in FFmpeg 9.1, so fixtures are crafted from the
//! chunk/opcode logic and checked against ffprobe 9.1.
//!
//! ## Harness limits
//!
//! * `av_packet_new_side_data` allocation failure (palette / param change) is
//!   infallible in Rust; upstream would leave `has_palette` set on ENOMEM.
//! * `av_new_packet` failure maps to `CHUNK_NOMEM` (`AVERROR(ENOMEM)`); the
//!   local `AVPacket::with_capacity` aborts on OOM instead.
//! * `ff_add_param_change` in 9.1 ignores its `channels` / `channel_layout`
//!   arguments (only `sample_rate`, `width`, `height` contribute); the port
//!   replicates that exactly, including the both-dimensions-zero case which
//!   emits a bare 4-byte zero flags word.
//! * The header peek passes `fffformatcontext(s)->parse_pkt` upstream, but its
//!   contents are discarded (the demuxer installs no parser), so a scratch
//!   packet is used here.
//! * `AVFMTCTX_NOHEADER` has no local field (see above).
//! * `ipmovie_probe` checks positions `0 ..= buf_size - 23` (the C `do .. while
//!   (b < b_end)` stops one short of the last fully-fitting position); the port
//!   reproduces that off-by-one and the zero-padded probe buffer.

// Literal C-port patterns: the casts reproduce C's implicit conversions
// (unsigned audio arithmetic, u16 chunk sizes, native-endian palette), the
// wildcard import matches the sibling demuxers, and the long opcode switch
// mirrors the upstream `switch (opcode_type)`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::wildcard_imports,
    clippy::struct_field_names,
    clippy::module_name_repetitions,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::manual_range_contains,
    clippy::match_same_arms,
    clippy::if_not_else
)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::demux_utils::AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AV_PKT_DATA_PARAM_CHANGE, AV_PKT_DATA_PALETTE,
};

use crate::avio_ext::{EofTracked, avio_r8, avio_skip};
use crate::pcm::av_get_packet;
use crate::xmd::channel_layout_default;

/// `CHUNK_PREAMBLE_SIZE` / `OPCODE_PREAMBLE_SIZE` (ipmovie.c).
const CHUNK_PREAMBLE_SIZE: usize = 4;
const OPCODE_PREAMBLE_SIZE: i32 = 4;

/// `CHUNK_INIT_AUDIO` etc. (ipmovie.c).
const CHUNK_INIT_AUDIO: i32 = 0x0000;
const CHUNK_AUDIO_ONLY: i32 = 0x0001;
const CHUNK_INIT_VIDEO: i32 = 0x0002;
const CHUNK_VIDEO: i32 = 0x0003;
const CHUNK_SHUTDOWN: i32 = 0x0004;
const CHUNK_END: i32 = 0x0005;
/// Internal chunk types (ipmovie.c).
const CHUNK_HAVE_PACKET: i32 = 0xFFFB;
const CHUNK_DONE: i32 = 0xFFFC;
const CHUNK_NOMEM: i32 = 0xFFFD;
const CHUNK_EOF: i32 = 0xFFFE;
const CHUNK_BAD: i32 = 0xFFFF;

/// Opcodes (ipmovie.c).
const OPCODE_END_OF_STREAM: u8 = 0x00;
const OPCODE_END_OF_CHUNK: u8 = 0x01;
const OPCODE_CREATE_TIMER: u8 = 0x02;
const OPCODE_INIT_AUDIO_BUFFERS: u8 = 0x03;
const OPCODE_START_STOP_AUDIO: u8 = 0x04;
const OPCODE_INIT_VIDEO_BUFFERS: u8 = 0x05;
const OPCODE_VIDEO_DATA_06: u8 = 0x06;
const OPCODE_SEND_BUFFER: u8 = 0x07;
const OPCODE_AUDIO_FRAME: u8 = 0x08;
const OPCODE_SILENCE_FRAME: u8 = 0x09;
const OPCODE_INIT_VIDEO_MODE: u8 = 0x0A;
const OPCODE_CREATE_GRADIENT: u8 = 0x0B;
const OPCODE_SET_PALETTE: u8 = 0x0C;
const OPCODE_SET_PALETTE_COMPRESSED: u8 = 0x0D;
const OPCODE_SET_SKIP_MAP: u8 = 0x0E;
const OPCODE_SET_DECODING_MAP: u8 = 0x0F;
const OPCODE_VIDEO_DATA_10: u8 = 0x10;
const OPCODE_VIDEO_DATA_11: u8 = 0x11;
const OPCODE_UNKNOWN_12: u8 = 0x12;
const OPCODE_UNKNOWN_13: u8 = 0x13;
const OPCODE_UNKNOWN_14: u8 = 0x14;
const OPCODE_UNKNOWN_15: u8 = 0x15;

/// `PALETTE_COUNT` (ipmovie.c).
const PALETTE_COUNT: usize = 256;
/// `AVPALETTE_SIZE` (libavcodec/packet.h): 256 entries of 4 bytes.
const AVPALETTE_SIZE: usize = 1024;
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `static const char signature[] = "Interplay MVE File\x1A\0\x1A";`
///
/// `sizeof(signature)` is 22: the 21 visible bytes plus the implicit trailing
/// NUL that `memcmp`/`sizeof` include.
const SIGNATURE: [u8; 22] = *b"Interplay MVE File\x1A\0\x1A\0";

/// `ffio_read_size` (aviobuf.c): read exactly `buf.len()` bytes, else the
/// error (`AVERROR_INVALIDDATA` on a short read/EOF).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `ff_add_param_change(pkt, 0, 0, 0, width, height)` (demux_utils.c, 9.1).
///
/// The 9.1 signature takes `channels` / `channel_layout` but the body ignores
/// them: only `sample_rate` (0 here) and the dimensions contribute. With both
/// dimensions zero the side data is a bare 4-byte zero flags word.
fn ff_add_param_change(pkt: &mut AVPacket, width: i32, height: i32) {
    let mut flags: u32 = 0;
    let mut data = Vec::with_capacity(4);
    if width != 0 || height != 0 {
        flags |= AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS;
    }
    data.extend_from_slice(&flags.to_le_bytes());
    if width != 0 || height != 0 {
        data.extend_from_slice(&width.to_le_bytes());
        data.extend_from_slice(&height.to_le_bytes());
    }
    pkt.side_data.push((AV_PKT_DATA_PARAM_CHANGE, data));
}

/// `ipmovie_probe`: scan the (zero-padded) probe buffer for the 22-byte
/// signature.
///
/// C computes `b_end = p->buf + p->buf_size - sizeof(signature)` (a signed
/// offset) and runs a `do .. while (b < b_end)` loop, so position 0 is always
/// checked and positions `1 ..= buf_size - 23` follow; the last fully-fitting
/// position (`buf_size - 22`) is never checked. Reads past `buf_size` see the
/// zero padding.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let byte = |i: usize| data.get(i).copied().unwrap_or(0);
    let matches = |start: usize| {
        if byte(start) != SIGNATURE[0] {
            return false;
        }
        SIGNATURE
            .iter()
            .enumerate()
            .all(|(k, &b)| byte(start + k) == b)
    };

    if matches(0) {
        return AVPROBE_SCORE_MAX;
    }
    let end = data.len() as i64 - SIGNATURE.len() as i64;
    let mut start = 1i64;
    while start < end {
        if matches(start as usize) {
            return AVPROBE_SCORE_MAX;
        }
        start += 1;
    }
    0
}

/// Interplay MVE demuxer (`ff_ipmovie_demuxer`).
///
/// Mirrors `IPMVEContext`; the upstream `avf` back-pointer is the
/// `AVFormatContext` argument and the unused `buf` / `buf_size` fields are
/// dropped. `eof` carries C's sticky `AVIOContext.eof_reached`.
#[derive(Debug)]
pub struct IpmovieDemuxer {
    frame_pts_inc: u64,
    video_bpp: u32,
    video_width: u32,
    video_height: u32,
    video_pts: i64,
    palette: [u32; PALETTE_COUNT],
    has_palette: i32,
    changed: i32,
    send_buffer: u8,
    frame_format: u8,
    audio_bits: u32,
    audio_channels: u32,
    audio_sample_rate: u32,
    audio_type: i32,
    audio_frame_count: u32,
    video_stream_index: i32,
    audio_stream_index: i32,
    audio_chunk_offset: i64,
    audio_chunk_size: i32,
    video_chunk_offset: i64,
    video_chunk_size: i32,
    skip_map_chunk_offset: i64,
    skip_map_chunk_size: i32,
    decode_map_chunk_offset: i64,
    decode_map_chunk_size: i32,
    next_chunk_offset: i64,
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
}

impl IpmovieDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame_pts_inc: 0,
            video_bpp: 0,
            video_width: 0,
            video_height: 0,
            video_pts: 0,
            palette: [0; PALETTE_COUNT],
            has_palette: 0,
            changed: 0,
            send_buffer: 0,
            frame_format: 0,
            audio_bits: 0,
            audio_channels: 0,
            audio_sample_rate: 0,
            audio_type: 0,
            audio_frame_count: 0,
            video_stream_index: 0,
            audio_stream_index: 0,
            audio_chunk_offset: 0,
            audio_chunk_size: 0,
            video_chunk_offset: 0,
            video_chunk_size: 0,
            skip_map_chunk_offset: 0,
            skip_map_chunk_size: 0,
            decode_map_chunk_offset: 0,
            decode_map_chunk_size: 0,
            next_chunk_offset: 0,
            eof: false,
        }
    }

    /// `load_ipmovie_packet` (ipmovie.c): assemble the next pending packet.
    ///
    /// Returns one of the internal `CHUNK_*` codes. Audio is prioritised over
    /// video; with nothing pending the stream is rewound to
    /// `next_chunk_offset` and `CHUNK_DONE` is returned.
    fn load_ipmovie_packet(
        &mut self,
        io: &mut dyn AvioRead,
        pkt: Option<&mut AVPacket>,
    ) -> i32 {
        if self.audio_chunk_offset != 0 && self.audio_channels != 0 && self.audio_bits != 0 {
            if self.audio_type == AV_CODEC_ID_NONE {
                // av_log(..., "Can not read audio packet before audio codec is known")
                return CHUNK_BAD;
            }

            // adjust for PCM audio by skipping chunk header
            if self.audio_type != AV_CODEC_ID_INTERPLAY_DPCM {
                self.audio_chunk_offset += 6;
                self.audio_chunk_size -= 6;
            }

            let _ = io.avio_seek(self.audio_chunk_offset, 0);
            self.audio_chunk_offset = 0;

            let size = self.audio_chunk_size;
            let Ok(mut audio_pkt) = av_get_packet(io, size) else {
                return CHUNK_EOF;
            };
            if audio_pkt.size() as i32 != size {
                return CHUNK_EOF;
            }

            let Some(pkt) = pkt else {
                // C passes NULL only for the first header chunk, where no
                // packet can be pending; this would be a NULL deref there.
                return CHUNK_BAD;
            };
            audio_pkt.stream_index = self.audio_stream_index;
            audio_pkt.pts = i64::from(self.audio_frame_count);

            // audio frame maintenance (unsigned C arithmetic)
            if self.audio_type != AV_CODEC_ID_INTERPLAY_DPCM {
                self.audio_frame_count = self.audio_frame_count.wrapping_add(
                    self.audio_chunk_size as u32 / self.audio_channels
                        / (self.audio_bits / 8),
                );
            } else {
                let numerator = (self.audio_chunk_size - 6) as u32;
                self.audio_frame_count = self.audio_frame_count.wrapping_add(
                    numerator.wrapping_sub(self.audio_channels) / self.audio_channels,
                );
            }

            *pkt = audio_pkt;
            CHUNK_HAVE_PACKET
        } else if self.frame_format != 0 {
            // send the frame format, decode map, the video data, skip map,
            // and the send_buffer flag together
            let Some(pkt) = pkt else {
                return CHUNK_BAD;
            };
            let size = 8 + self.decode_map_chunk_size + self.video_chunk_size
                + self.skip_map_chunk_size;
            // av_new_packet(pkt, size)
            if size < 0 {
                return CHUNK_NOMEM;
            }
            let mut video_pkt = AVPacket::with_capacity(size as usize);

            if self.has_palette != 0 {
                let mut pal = Vec::with_capacity(AVPALETTE_SIZE);
                for entry in self.palette {
                    // AV_PKT_DATA_PALETTE is a native-endian uint32 array.
                    pal.extend_from_slice(&entry.to_ne_bytes());
                }
                video_pkt.side_data.push((AV_PKT_DATA_PALETTE, pal));
                self.has_palette = 0;
            }

            if self.changed != 0 {
                ff_add_param_change(
                    &mut video_pkt,
                    self.video_width as i32,
                    self.video_height as i32,
                );
                self.changed = 0;
            }

            {
                let data = video_pkt.make_writable();
                data[0] = self.frame_format;
                data[1] = self.send_buffer;
                data[2..4].copy_from_slice(&(self.video_chunk_size as u16).to_le_bytes());
                data[4..6].copy_from_slice(&(self.decode_map_chunk_size as u16).to_le_bytes());
                data[6..8].copy_from_slice(&(self.skip_map_chunk_size as u16).to_le_bytes());
            }
            self.frame_format = 0;
            self.send_buffer = 0;

            video_pkt.pos = self.video_chunk_offset;
            let _ = io.avio_seek(self.video_chunk_offset, 0);
            self.video_chunk_offset = 0;

            {
                let data = video_pkt.make_writable();
                let start = 8;
                let len = self.video_chunk_size as usize;
                if io.avio_read(&mut data[start..start + len]) != Ok(len) {
                    return CHUNK_EOF;
                }
            }

            if self.decode_map_chunk_size != 0 {
                video_pkt.pos = self.decode_map_chunk_offset;
                let _ = io.avio_seek(self.decode_map_chunk_offset, 0);
                self.decode_map_chunk_offset = 0;
                let data = video_pkt.make_writable();
                let start = 8 + self.video_chunk_size as usize;
                let len = self.decode_map_chunk_size as usize;
                if io.avio_read(&mut data[start..start + len]) != Ok(len) {
                    return CHUNK_EOF;
                }
            }

            if self.skip_map_chunk_size != 0 {
                video_pkt.pos = self.skip_map_chunk_offset;
                let _ = io.avio_seek(self.skip_map_chunk_offset, 0);
                self.skip_map_chunk_offset = 0;
                let data = video_pkt.make_writable();
                let start = 8 + self.video_chunk_size as usize
                    + self.decode_map_chunk_size as usize;
                let len = self.skip_map_chunk_size as usize;
                if io.avio_read(&mut data[start..start + len]) != Ok(len) {
                    return CHUNK_EOF;
                }
            }

            self.video_chunk_size = 0;
            self.decode_map_chunk_size = 0;
            self.skip_map_chunk_size = 0;

            video_pkt.stream_index = self.video_stream_index;
            video_pkt.pts = self.video_pts;
            self.video_pts =
                (self.video_pts as u64).wrapping_add(self.frame_pts_inc) as i64;

            *pkt = video_pkt;
            CHUNK_HAVE_PACKET
        } else {
            let _ = io.avio_seek(self.next_chunk_offset, 0);
            CHUNK_DONE
        }
    }

    /// `init_audio` (ipmovie.c): append the audio stream.
    ///
    /// Upstream returns `AVERROR(ENOMEM)` when `avformat_new_stream` fails;
    /// the local `new_stream` cannot fail, so this is infallible.
    fn init_audio(&mut self, ctx: &mut AVFormatContext) {
        let st = ctx.new_stream();
        avpriv_set_pts_info(st, 32, 1, self.audio_sample_rate);
        self.audio_stream_index = st.index;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = self.audio_type;
        st.codecpar.codec_tag = 0; // no tag
        st.codecpar.ch_layout = channel_layout_default(self.audio_channels as i32);
        st.codecpar.sample_rate = self.audio_sample_rate as i32;
        st.codecpar.bits_per_coded_sample = self.audio_bits as i32;
        // C computes the product in unsigned 32-bit arithmetic.
        st.codecpar.bit_rate = i64::from(
            self.audio_channels
                .wrapping_mul(self.audio_sample_rate)
                .wrapping_mul(self.audio_bits),
        );
        if st.codecpar.codec_id == AV_CODEC_ID_INTERPLAY_DPCM {
            st.codecpar.bit_rate /= 2;
        }
        st.codecpar.block_align =
            (self.audio_channels.wrapping_mul(self.audio_bits)) as i32;
    }

    /// `process_ipmovie_chunk` (ipmovie.c): load any pending packet, else
    /// walk one chunk's opcodes. Returns the chunk type (or an internal
    /// `CHUNK_*` code).
    #[allow(clippy::too_many_lines)]
    fn process_ipmovie_chunk(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        pkt: Option<&mut AVPacket>,
    ) -> i32 {
        let mut scratch = [0u8; 1024];
        let mut i: i32;
        let mut j: usize;
        let mut first_color: i32;
        let mut last_color: i32;
        let mut audio_flags: u16;
        let mut r: u8;
        let mut g: u8;
        let mut b: u8;
        let mut width: u32;
        let mut height: u32;

        // see if there are any pending packets
        let mut chunk_type = self.load_ipmovie_packet(io, pkt);
        if chunk_type != CHUNK_DONE {
            return chunk_type;
        }

        // read the next chunk, wherever the file happens to be pointing
        if io.avio_eof() {
            return CHUNK_EOF;
        }
        let mut chunk_preamble = [0u8; CHUNK_PREAMBLE_SIZE];
        if io.avio_read(&mut chunk_preamble) != Ok(CHUNK_PREAMBLE_SIZE) {
            return CHUNK_BAD;
        }
        let mut chunk_size =
            i32::from(u16::from_le_bytes([chunk_preamble[0], chunk_preamble[1]]));
        chunk_type =
            i32::from(u16::from_le_bytes([chunk_preamble[2], chunk_preamble[3]]));

        chunk_type = match chunk_type {
            CHUNK_INIT_AUDIO
            | CHUNK_AUDIO_ONLY
            | CHUNK_INIT_VIDEO
            | CHUNK_VIDEO
            | CHUNK_SHUTDOWN
            | CHUNK_END => chunk_type,
            // invalid chunk
            _ => CHUNK_BAD,
        };

        while chunk_size > 0 && chunk_type != CHUNK_BAD {
            // read the next chunk, wherever the file happens to be pointing
            if io.avio_eof() {
                chunk_type = CHUNK_EOF;
                break;
            }
            let mut opcode_preamble = [0u8; CHUNK_PREAMBLE_SIZE];
            if io.avio_read(&mut opcode_preamble) != Ok(CHUNK_PREAMBLE_SIZE) {
                chunk_type = CHUNK_BAD;
                break;
            }

            let opcode_size =
                u16::from_le_bytes([opcode_preamble[0], opcode_preamble[1]]);
            let opcode_type = opcode_preamble[2];
            let opcode_version = opcode_preamble[3];

            chunk_size -= OPCODE_PREAMBLE_SIZE;
            chunk_size -= i32::from(opcode_size);
            if chunk_size < 0 {
                // chunk_size countdown just went negative
                chunk_type = CHUNK_BAD;
                break;
            }

            match opcode_type {
                OPCODE_END_OF_STREAM => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_END_OF_CHUNK => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_CREATE_TIMER => {
                    if opcode_version > 0 || opcode_size != 6 {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    if io.avio_read(&mut scratch[..opcode_size as usize])
                        != Ok(opcode_size as usize)
                    {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    self.frame_pts_inc = u64::from(u32::from_le_bytes([
                        scratch[0], scratch[1], scratch[2], scratch[3],
                    ])) * u64::from(u16::from_le_bytes([scratch[4], scratch[5]]));
                }
                OPCODE_INIT_AUDIO_BUFFERS => {
                    if opcode_version > 1 || opcode_size > 10 || opcode_size < 6 {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    if io.avio_read(&mut scratch[..opcode_size as usize])
                        != Ok(opcode_size as usize)
                    {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    self.audio_sample_rate =
                        u32::from(u16::from_le_bytes([scratch[4], scratch[5]]));
                    audio_flags = u16::from_le_bytes([scratch[2], scratch[3]]);
                    // bit 0 of the flags: 0 = mono, 1 = stereo
                    self.audio_channels = u32::from(audio_flags & 1) + 1;
                    // bit 1 of the flags: 0 = 8 bit, 1 = 16 bit
                    self.audio_bits = (u32::from((audio_flags >> 1) & 1) + 1) * 8;
                    // bit 2 indicates compressed audio in version 1 opcode
                    if opcode_version == 1 && (audio_flags & 0x4) != 0 {
                        self.audio_type = AV_CODEC_ID_INTERPLAY_DPCM;
                    } else if self.audio_bits == 16 {
                        self.audio_type = AV_CODEC_ID_PCM_S16LE;
                    } else {
                        self.audio_type = AV_CODEC_ID_PCM_U8;
                    }
                }
                OPCODE_START_STOP_AUDIO => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_INIT_VIDEO_BUFFERS => {
                    if opcode_version > 2
                        || opcode_size > 8
                        || opcode_size < 4
                        || (opcode_version == 2 && opcode_size < 8)
                    {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    if io.avio_read(&mut scratch[..opcode_size as usize])
                        != Ok(opcode_size as usize)
                    {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    width = u32::from(u16::from_le_bytes([scratch[0], scratch[1]])) * 8;
                    height = u32::from(u16::from_le_bytes([scratch[2], scratch[3]])) * 8;
                    if width != self.video_width {
                        self.video_width = width;
                        self.changed += 1;
                    }
                    if height != self.video_height {
                        self.video_height = height;
                        self.changed += 1;
                    }
                    if opcode_version < 2
                        || u16::from_le_bytes([scratch[6], scratch[7]]) == 0
                    {
                        self.video_bpp = 8;
                    } else {
                        self.video_bpp = 16;
                    }
                }
                OPCODE_UNKNOWN_12 | OPCODE_UNKNOWN_13 | OPCODE_UNKNOWN_14
                | OPCODE_UNKNOWN_15 => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_SEND_BUFFER => {
                    avio_skip(io, i64::from(opcode_size));
                    self.send_buffer = 1;
                }
                OPCODE_AUDIO_FRAME => {
                    // log position and move on for now
                    self.audio_chunk_offset = io.avio_tell();
                    self.audio_chunk_size = i32::from(opcode_size);
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_SILENCE_FRAME => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_INIT_VIDEO_MODE => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_CREATE_GRADIENT => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_SET_PALETTE => {
                    // check for the logical maximum palette size
                    // (3 * 256 + 4 bytes)
                    if opcode_size > 0x304 || opcode_size < 4 {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    if io.avio_read(&mut scratch[..opcode_size as usize])
                        != Ok(opcode_size as usize)
                    {
                        chunk_type = CHUNK_BAD;
                        break;
                    }

                    // load the palette into internal data structure
                    first_color = i32::from(u16::from_le_bytes([scratch[0], scratch[1]]));
                    last_color = first_color
                        + i32::from(u16::from_le_bytes([scratch[2], scratch[3]]))
                        - 1;
                    // sanity check (since they are 16 bit values)
                    if first_color > 0xFF
                        || last_color > 0xFF
                        || (last_color - first_color + 1) * 3 + 4
                            > i32::from(opcode_size)
                    {
                        chunk_type = CHUNK_BAD;
                        break;
                    }
                    j = 4; // offset of first palette data
                    i = first_color;
                    while i <= last_color {
                        // the palette is stored as a 6-bit VGA palette, thus
                        // each component is shifted up to an 8-bit range
                        r = (u32::from(scratch[j]) * 4) as u8;
                        j += 1;
                        g = (u32::from(scratch[j]) * 4) as u8;
                        j += 1;
                        b = (u32::from(scratch[j]) * 4) as u8;
                        j += 1;
                        let mut entry = (0xFFu32 << 24)
                            | (u32::from(r) << 16)
                            | (u32::from(g) << 8)
                            | u32::from(b);
                        entry |= (entry >> 6) & 0x30303;
                        self.palette[i as usize] = entry;
                        i += 1;
                    }
                    self.has_palette = 1;
                }
                OPCODE_SET_PALETTE_COMPRESSED => {
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_SET_SKIP_MAP => {
                    // log position and move on for now
                    self.skip_map_chunk_offset = io.avio_tell();
                    self.skip_map_chunk_size = i32::from(opcode_size);
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_SET_DECODING_MAP => {
                    // log position and move on for now
                    self.decode_map_chunk_offset = io.avio_tell();
                    self.decode_map_chunk_size = i32::from(opcode_size);
                    avio_skip(io, i64::from(opcode_size));
                }
                OPCODE_VIDEO_DATA_06 | OPCODE_VIDEO_DATA_10
                | OPCODE_VIDEO_DATA_11 => {
                    self.frame_format = opcode_type;
                    // log position and move on for now
                    self.video_chunk_offset = io.avio_tell();
                    self.video_chunk_size = i32::from(opcode_size);
                    avio_skip(io, i64::from(opcode_size));
                }
                _ => {
                    // unknown opcode type
                    chunk_type = CHUNK_BAD;
                    break;
                }
            }
        }

        if ctx.streams.len() == 1 && self.audio_type != 0 {
            self.init_audio(ctx);
        }

        // make a note of where the stream is sitting
        self.next_chunk_offset = io.avio_tell();

        chunk_type
    }
}

impl Default for IpmovieDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for IpmovieDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ipmovie"
    }

    fn long_name(&self) -> &'static str {
        "Interplay MVE"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        *self = Self::new();
        let mut eof = self.eof;
        let mut io = EofTracked::new(io, &mut eof);

        let result = (|| {
            let mut signature_buffer = [0u8; SIGNATURE.len()];
            ffio_read_size(&mut io, &mut signature_buffer)?;
            while signature_buffer != SIGNATURE {
                signature_buffer.copy_within(1.., 0);
                signature_buffer[SIGNATURE.len() - 1] = avio_r8(&mut io) as u8;
                if io.avio_eof() {
                    return Err(AVERROR_EOF);
                }
            }

            // on the first read, this will position the stream at the first chunk
            self.next_chunk_offset = io.avio_tell() + 4;

            self.palette.fill(0xFFu32 << 24);

            // process the first chunk which should be CHUNK_INIT_VIDEO
            if self.process_ipmovie_chunk(ctx, &mut io, None) != CHUNK_INIT_VIDEO {
                return Err(AVERROR_INVALIDDATA);
            }

            // peek ahead to the next chunk-- if it is an init audio chunk,
            // process it; if it is the first video chunk, this is a silent file
            let mut chunk_preamble = [0u8; CHUNK_PREAMBLE_SIZE];
            ffio_read_size(&mut io, &mut chunk_preamble)?;
            let chunk_type =
                u16::from_le_bytes([chunk_preamble[2], chunk_preamble[3]]);
            // avio_seek(pb, -CHUNK_PREAMBLE_SIZE, SEEK_CUR)
            let _ = io.avio_seek(-(CHUNK_PREAMBLE_SIZE as i64), 1);

            if chunk_type == CHUNK_VIDEO as u16 {
                self.audio_type = AV_CODEC_ID_NONE; // no audio
            } else {
                // C passes ffformatcontext(s)->parse_pkt; its contents are
                // discarded here (no parser is installed), so a scratch
                // packet is observably identical.
                let mut scratch_pkt = AVPacket::default();
                if self.process_ipmovie_chunk(ctx, &mut io, Some(&mut scratch_pkt))
                    != CHUNK_INIT_AUDIO
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            // initialize the stream decoders
            let st = ctx.new_stream();
            avpriv_set_pts_info(st, 63, 1, 1_000_000);
            self.video_stream_index = st.index;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_INTERPLAY_VIDEO;
            st.codecpar.codec_tag = 0; // no fourcc
            st.codecpar.width = self.video_width as i32;
            st.codecpar.height = self.video_height as i32;
            st.codecpar.bits_per_coded_sample = self.video_bpp as i32;

            if self.audio_type != 0 {
                self.init_audio(ctx);
            } else {
                // s->ctx_flags |= AVFMTCTX_NOHEADER; (no local field)
            }
            Ok(())
        })();

        self.eof = eof;
        if result.is_ok() {
            ctx.format_name = "ipmovie".to_string();
            ctx.format_long_name = "Interplay MVE".to_string();
        }
        result
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut eof = self.eof;
        let mut io = EofTracked::new(io, &mut eof);

        let result = loop {
            let mut pkt = AVPacket::default();
            let mut ret = self.process_ipmovie_chunk(ctx, &mut io, Some(&mut pkt));
            // dispatch the first of any pending packets
            if ret == CHUNK_VIDEO || ret == CHUNK_AUDIO_ONLY {
                ret = self.load_ipmovie_packet(&mut io, Some(&mut pkt));
            }

            let mapped = match ret {
                CHUNK_BAD => AVERROR_INVALIDDATA,
                CHUNK_EOF => AVERROR_INVALIDDATA,
                CHUNK_NOMEM => -12, // AVERROR(ENOMEM)
                CHUNK_END | CHUNK_SHUTDOWN => AVERROR_EOF,
                CHUNK_HAVE_PACKET => 0,
                // CHUNK_INIT_VIDEO / CHUNK_INIT_AUDIO / CHUNK_DONE: keep going
                _ => continue,
            };
            if mapped == 0 {
                break Ok(pkt);
            }
            break Err(mapped);
        };

        self.eof = eof;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signature_file() -> Vec<u8> {
        let mut d = SIGNATURE.to_vec();
        d.extend_from_slice(&[0u8; 4]);
        d
    }

    #[test]
    fn probe_finds_signature() {
        let good = signature_file();
        assert_eq!(probe_bytes(&good), AVPROBE_SCORE_MAX);
        assert_eq!(IpmovieDemuxer::new().probe(&good), AVPROBE_SCORE_MAX);

        // Signature not at offset 0: the C do-while scans forward.
        let mut shifted = vec![0u8; 7];
        shifted.extend_from_slice(&good);
        assert_eq!(probe_bytes(&shifted), AVPROBE_SCORE_MAX);

        // Too short to contain the signature: only position 0 is checked.
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&SIGNATURE[..10]), 0);
        assert_eq!(probe_bytes(&[b'X'; 64]), 0);

        // First byte differs.
        let mut bad = good.clone();
        bad[0] = b'X';
        assert_eq!(probe_bytes(&bad), 0);
    }

    #[test]
    fn probe_off_by_one_matches_c() {
        // C checks positions 0 ..= buf_size - 23; a signature starting at
        // buf_size - 22 (the last fully-fitting offset) is never probed.
        let mut d = vec![0u8; 30];
        d[8..30].copy_from_slice(&SIGNATURE);
        // buf_size - 22 = 8 is the missed position; buf_size - 23 = 7 is the
        // last checked one.
        assert_eq!(probe_bytes(&d), 0);
        let mut d = vec![0u8; 30];
        d[7..29].copy_from_slice(&SIGNATURE);
        assert_eq!(probe_bytes(&d), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn probe_zero_padding() {
        // A signature truncated by the buffer end can still match against the
        // zero padding when its remaining bytes are zero (only the trailing
        // NUL qualifies here).
        let mut d = SIGNATURE[..21].to_vec();
        d[20] = 0; // last visible byte already zero
        assert_eq!(probe_bytes(&d), 0); // first byte 'I' present but no full match
        let mut d = SIGNATURE.to_vec();
        d.truncate(21); // drop the trailing NUL: padding supplies it
        assert_eq!(probe_bytes(&d), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn param_change_payload_layout() {
        // ff_add_param_change(pkt, 0, 0, 0, w, h): 9.1 ignores channels and
        // channel layout; dimensions set the DIMENSIONS flag.
        let mut pkt = AVPacket::default();
        ff_add_param_change(&mut pkt, 320, 200);
        assert_eq!(pkt.side_data.len(), 1);
        let (ty, data) = &pkt.side_data[0];
        assert_eq!(*ty, AV_PKT_DATA_PARAM_CHANGE);
        assert_eq!(
            data.as_slice(),
            &[8u8, 0, 0, 0, 64, 1, 0, 0, 200, 0, 0, 0]
        );

        // Both dimensions zero: bare zero flags word, no DIMENSIONS flag.
        let mut pkt = AVPacket::default();
        ff_add_param_change(&mut pkt, 0, 0);
        assert_eq!(pkt.side_data[0].1.as_slice(), &[0u8, 0, 0, 0]);
    }

    #[test]
    fn palette_scaling_matches_c() {
        // 6-bit VGA values are multiplied by 4 (truncated to u8) and the low
        // bits replicated: entry |= entry >> 6 & 0x30303.
        let v: u8 = 16;
        let r = (u32::from(v) * 4) as u8;
        assert_eq!(r, 64);
        let mut entry = (0xFFu32 << 24) | (u32::from(r) << 16);
        entry |= (entry >> 6) & 0x30303;
        assert_eq!(entry, 0xFF41_0000);

        // 255 * 4 = 1020 truncates to 252.
        let v: u8 = 255;
        let r = (u32::from(v) * 4) as u8;
        assert_eq!(r, 252);
    }

    #[test]
    fn audio_frame_count_arithmetic() {
        // PCM: chunk_size / channels / (bits / 8), unsigned C arithmetic.
        let chunk_size: i32 = 8;
        let channels: u32 = 2;
        let bits: u32 = 16;
        let frames = chunk_size as u32 / channels / (bits / 8);
        assert_eq!(frames, 2);

        // DPCM: (chunk_size - 6 - channels) / channels in unsigned arithmetic.
        let chunk_size: i32 = 10;
        let channels: u32 = 2;
        let numerator = (chunk_size - 6) as u32;
        let frames = numerator.wrapping_sub(channels) / channels;
        assert_eq!(frames, 1);

        // A PCM opcode_size below 6 makes chunk_size negative; the unsigned
        // conversion wraps exactly like C: 0xFFFFFFFD / 2 / 2.
        let chunk_size: i32 = -3;
        let channels: u32 = 2;
        let bits: u32 = 16;
        let frames = chunk_size as u32 / channels / (bits / 8);
        assert_eq!(frames, 0x3FFF_FFFF);
    }
}
