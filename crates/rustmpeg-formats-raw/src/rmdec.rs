//! "Real" compatible demuxer - port of `libavformat/rmdec.c`
//! (`ff_rm_demuxer`, `ff_rdt_demuxer`, `ff_ivr_demuxer`), FFmpeg release/9.1.
//!
//! Three demuxers live here:
//!
//! * **rm** - the RealMedia container (`.rm`, `.rmvb`). Probe: `.RMF`/`.RMP`
//!   (or the very old `.ra\xfd`). Header: `.RMF` + `PROP` + `CONT` +
//!   `MDPR` (one per stream) + `DATA`. Packets are synchronised by scanning
//!   for the 4-byte big-endian `length+12` header (`rm_sync`), then parsed by
//!   [`ff_rm_parse_packet`]: video is re-assembled from slices
//!   ([`rm_assemble_video_frame`]), audio is de-interleaved according to the
//!   `deint_id` fourcc (`Int0`/`Int4`/`genr`/`sipr`/`vbrf`/`vbrs`), and AC-3
//!   payloads are byte-swapped. An optional `INDX` chunk builds the seek
//!   index; keyframe packets add entries while reading.
//! * **rdt** - the RTSP-internal RealMedia transport (`AVFMT_NOFILE`). It has
//!   no probe/header/packet callbacks upstream (the RTSP demuxer feeds it);
//!   only `read_close` is defined. Modelled as [`RdtDemuxer`] with the shared
//!   close logic; the file-reading entry points are not applicable.
//! * **ivr** - "Internet Video Recording" (`.ivr`). Probe: `.R1M\x00\x01\x01`
//!   or `.REC`. A tag/property tree describes the streams; packets are
//!   opcode-tagged (`2` = media, `7` = seek/end).
//!
//! # Rust model
//!
//! * `RMStream` (the per-stream `st->priv_data`) is kept in
//!   [`RMDemuxer::ast`] / [`IvrDemuxer::ast`] (one per stream) because the
//!   local `AVStream.priv_data` is an opaque byte buffer.
//! * The seek index (`AVStream.index_entries` upstream) is kept per stream in
//!   [`RMDemuxer::index`]; [`RMDemuxer::read_seek_stream`] drives the literal
//!   `rustmpeg-format-core` `ff_seek_frame_binary` port with
//!   [`rm_read_dts`] as the `read_timestamp` callback.
//! * `s->error_recognition & AV_EF_EXPLODE` (invalid-framerate rejection) is
//!   skipped: the local `AVFormatContext` has no `error_recognition` field.
//! * `ffio_ensure_seekback` is a no-op for the seekable local IO.
//! * `avpriv_request_sample` / `av_log` are logging only.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{
    discard, flags, AVFormatContext, AVStream, InputFormat, AV_TIME_BASE,
};
use rustmpeg_format_core::rmsipr::{ff_rm_reorder_sipr_data, FF_SIPR_SUBPK_SIZE};
use rustmpeg_format_core::seek::{
    ff_add_index_entry, ff_seek_frame_binary, AVINDEX_KEYFRAME, SeekCaps, SeekContext, SeekFormat,
    SeekIo, SeekStream,
};
use rustmpeg_util::{
    av_dict_set, av_reduce, av_rescale, mktag, AVRational, AVPacket, AV_NOPTS_VALUE,
    AVERROR_EOF, AVERROR_INVALIDDATA, pkt_flag,
};
use rustmpeg_util::opt::AVDictionary;

use crate::pcm::{av_get_packet, ffio_limit};
use crate::rm::{codec_get_id, FF_RM_METADATA};

/// `DEINT_ID_GENR` (rmdec.c): interleaving for Cooker/ATRAC.
pub const DEINT_ID_GENR: i32 = mktag(b'g', b'e', b'n', b'r');
/// `DEINT_ID_INT0` (rmdec.c): no interleaving needed.
pub const DEINT_ID_INT0: i32 = mktag(b'I', b'n', b't', b'0');
/// `DEINT_ID_INT4` (rmdec.c): interleaving for 28.8.
pub const DEINT_ID_INT4: i32 = mktag(b'I', b'n', b't', b'4');
/// `DEINT_ID_SIPR` (rmdec.c): interleaving for Sipro.
pub const DEINT_ID_SIPR: i32 = mktag(b's', b'i', b'p', b'r');
/// `DEINT_ID_VBRF` (rmdec.c): VBR case for AAC.
pub const DEINT_ID_VBRF: i32 = mktag(b'v', b'b', b'r', b'f');
/// `DEINT_ID_VBRS` (rmdec.c): VBR case for AAC.
pub const DEINT_ID_VBRS: i32 = mktag(b'v', b'b', b'r', b's');

/// `RAW_PACKET_SIZE` (rmdec.c): multiple of 20 bytes for ra144.
pub const RAW_PACKET_SIZE: i32 = 1000;
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;

/// `MKBETAG(a,b,c,d)`: fourcc packed big-endian (rmdec.c uses it for the
/// `INDX`/`DATA`/`MLTI`/`LSD:` sync words).
const fn mkbtag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) << 24 | (b as u32) << 16 | (c as u32) << 8 | d as u32
}

/// `struct RMStream` (rmdec.c): per-stream RealMedia state (the C
/// `st->priv_data`).
#[derive(Debug, Clone)]
pub struct RMStream {
    /// `pkt`: place to store merged video frame / reordered audio data.
    pub pkt: AVPacket,
    /// `videobufsize`: current assembled frame size.
    pub videobufsize: i32,
    /// `videobufpos`: position for the next slice in the video buffer.
    pub videobufpos: i32,
    /// `curpic_num`: picture number of current frame.
    pub curpic_num: i32,
    pub cur_slice: i32,
    pub slices: i32,
    /// `pktpos`: first slice position in file.
    pub pktpos: i64,
    /// Audio descrambling matrix parameters: audio packet timestamp.
    pub audiotimestamp: i64,
    /// Subpacket counter, used while reading.
    pub sub_packet_cnt: i32,
    /// `sub_packet_size`, `sub_packet_h`, `coded_framesize`: descrambling
    /// parameters from the container.
    pub sub_packet_size: i32,
    pub sub_packet_h: i32,
    pub coded_framesize: i32,
    /// `audio_framesize`: audio frame size from the container.
    pub audio_framesize: i32,
    /// `sub_packet_lengths[16]`: length of each subpacket.
    pub sub_packet_lengths: [i32; 16],
    /// `deint_id`: deinterleaver used in the audio stream.
    pub deint_id: i32,
}

impl Default for RMStream {
    fn default() -> Self {
        Self {
            pkt: AVPacket::default(),
            videobufsize: 0,
            videobufpos: 0,
            curpic_num: -1,
            cur_slice: 0,
            slices: 0,
            pktpos: 0,
            audiotimestamp: AV_NOPTS_VALUE,
            sub_packet_cnt: 0,
            sub_packet_size: 0,
            sub_packet_h: 0,
            coded_framesize: 0,
            audio_framesize: 0,
            sub_packet_lengths: [0; 16],
            deint_id: 0,
        }
    }
}

/// `ff_rm_alloc_rmstream` (rmdec.c): zeroed `RMStream` with `curpic_num = -1`.
#[must_use]
pub fn ff_rm_alloc_rmstream() -> RMStream {
    RMStream::default()
}

/// `ff_rm_free_rmstream` (rmdec.c): unreference the merged packet.
pub fn ff_rm_free_rmstream(rms: &mut RMStream) {
    rms.pkt = AVPacket::default();
}

/// `typedef struct RMDemuxContext` (rmdec.c): the demuxer private state.
#[derive(Debug, Clone, Default)]
pub struct RMDemuxContext {
    pub nb_packets: i32,
    pub old_format: i32,
    pub current_stream: i32,
    pub remaining_len: i32,
    /// Stream number for audio packets.
    pub audio_stream_num: i32,
    /// Output packet counter.
    pub audio_pkt_cnt: i32,
    pub data_end: i32,
}

/// Per-stream seek index (the C `AVStream.index_entries` triple).
#[derive(Debug, Default, Clone)]
struct IndexState {
    entries: Vec<rustmpeg_format_core::seek::AVIndexEntry>,
    nb: i32,
    allocated: u32,
}

// ---------------------------------------------------------------------------
// AVIO helpers (local AvioRead has no r8/rb16/... methods)
// ---------------------------------------------------------------------------

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_rb64`.
fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    let hi = avio_rb32(io);
    let lo = avio_rb32(io);
    (u64::from(hi) << 32) | u64::from(lo)
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avio_read` filling as much of `buf` as possible (C's buffered avio_read
/// returns the full size unless EOF); returns the byte count.
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ffio_read_size` (aviobuf.c): exactly `buf.len()` bytes or an error.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `avio_get_str` (aviobuf.c): read a NUL-terminated string of at most
/// `maxlen` bytes into `buf` (which must have room for the terminator);
/// returns the number of input bytes consumed.
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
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

/// `get_strl` (rmdec.c): read a `len`-byte string, skipping the remainder.
fn get_strl(io: &mut dyn AvioRead, buf: &mut [u8], len: i32) {
    let read = avio_get_str(io, len, buf);
    if read > 0 {
        avio_skip(io, i64::from(len - read));
    }
}

/// `get_str8` (rmdec.c): length-prefixed (u8) string.
fn get_str8(io: &mut dyn AvioRead, buf: &mut [u8]) {
    let len = avio_r8(io);
    get_strl(io, buf, len as i32);
}

/// C-string view of a NUL-terminated buffer (up to the first NUL).
fn cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// `rm_read_extradata` (rmdec.c) + `ff_get_extradata` (utils.c).
fn rm_read_extradata(
    io: &mut dyn AvioRead,
    par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
    size: u32,
) -> Result<(), i32> {
    if size >= 1 << 24 {
        return Err(-1);
    }
    let size = size as usize;
    let mut buf = vec![0u8; size];
    let n = avio_read_full(io, &mut buf)?;
    if n != size {
        return Err(AVERROR_INVALIDDATA);
    }
    par.extradata = buf;
    Ok(())
}

/// `rm_read_metadata` (rmdec.c): the four CONT metadata strings.
fn rm_read_metadata(
    metadata: &mut Option<AVDictionary>,
    io: &mut dyn AvioRead,
    wide: bool,
) {
    for key in FF_RM_METADATA.iter() {
        let len = if wide { avio_rb16(io) } else { avio_r8(io) };
        if len > 0 {
            let mut buf = [0u8; 1024];
            get_strl(io, &mut buf, len as i32);
            let value = cstr(&buf);
            av_dict_set(metadata, Some(key), Some(&value), 0);
        }
    }
}

/// `rm_read_audio_stream_info` (rmdec.c).
fn rm_read_audio_stream_info(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    stream_index: usize,
    ast: &mut RMStream,
    read_all: bool,
) -> Result<(), i32> {
    let AVFormatContext { streams, metadata, .. } = &mut *ctx;
    let st = &mut streams[stream_index];

    // ra type header
    let version = avio_rb16(io);
    if version == 3 {
        let header_size = avio_rb16(io) as i64;
        let startpos = io.avio_tell();
        avio_skip(io, 8);
        let bytes_per_minute = avio_rb16(io);
        avio_skip(io, 4);
        rm_read_metadata(metadata, io, false);
        if startpos + header_size >= io.avio_tell() + 2 {
            // fourcc (should always be "lpcJ")
            avio_r8(io);
            let mut buf = [0u8; 256];
            get_str8(io, &mut buf);
        }
        // Skip extra header crap (this should never happen)
        if startpos + header_size > io.avio_tell() {
            let tell = io.avio_tell();
            avio_skip(io, header_size + startpos - tell);
        }
        if bytes_per_minute != 0 {
            st.codecpar.bit_rate = 8i64 * i64::from(bytes_per_minute) / 60;
        }
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4); // AV_CHANNEL_LAYOUT_MONO
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_RA_144;
        ast.deint_id = DEINT_ID_INT0;
    } else {
        // old version (4) / 5
        let mut buf = [0u8; 256];
        avio_skip(io, 2); // unused
        avio_rb32(io); // .ra4
        avio_rb32(io); // data size
        avio_rb16(io); // version2
        avio_rb32(io); // header size
        let flavor = avio_rb16(io); // add codec info / flavor
        let coded_framesize = avio_rb32(io) as i32; // coded frame size
        if coded_framesize < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ast.coded_framesize = coded_framesize;

        avio_rb32(io); // ???
        let bytes_per_minute = avio_rb32(io);
        if version == 4 && bytes_per_minute != 0 {
            st.codecpar.bit_rate = 8i64 * i64::from(bytes_per_minute) / 60;
        }
        avio_rb32(io); // ???
        let sub_packet_h = avio_rb16(io) as i32; // 1
        ast.sub_packet_h = sub_packet_h;
        st.codecpar.block_align = avio_rb16(io) as i32; // frame size
        let sub_packet_size = avio_rb16(io); // sub packet size
        ast.sub_packet_size = sub_packet_size as i32;
        avio_rb16(io); // ???
        if version == 5 {
            avio_rb16(io);
            avio_rb16(io);
            avio_rb16(io);
        }
        st.codecpar.sample_rate = avio_rb16(io) as i32;
        avio_rb32(io);
        st.codecpar.ch_layout.nb_channels = avio_rb16(io) as i32;
        if version == 5 {
            ast.deint_id = avio_rl32(io) as i32;
            ffio_read_size(io, &mut buf[..4])?;
            buf[4] = 0;
        } else {
            buf[0] = 0;
            buf[1] = 0;
            buf[2] = 0;
            buf[3] = 0;
            get_str8(io, &mut buf); // desc
            ast.deint_id = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            get_str8(io, &mut buf); // desc
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u32;
        st.codecpar.codec_id = codec_get_id(st.codecpar.codec_tag);

        match st.codecpar.codec_id {
            AV_CODEC_ID_AC3 => {
                // sti->need_parsing = AVSTREAM_PARSE_FULL (demux-core concern)
            }
            AV_CODEC_ID_RA_288 => {
                st.codecpar.extradata.clear();
                ast.audio_framesize = st.codecpar.block_align;
                st.codecpar.block_align = coded_framesize;
            }
            AV_CODEC_ID_COOK => {
                // sti->need_parsing = AVSTREAM_PARSE_HEADERS (demux-core concern)
                // fallthrough
                let codecdata_length;
                if read_all {
                    codecdata_length = 0;
                } else {
                    avio_rb16(io);
                    avio_r8(io);
                    if version == 5 {
                        avio_r8(io);
                    }
                    codecdata_length = avio_rb32(io);
                    if codecdata_length > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                        return Err(-1);
                    }
                }
                ast.audio_framesize = st.codecpar.block_align;
                if st.codecpar.codec_id == AV_CODEC_ID_SIPR {
                    if flavor > 3 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = i32::from(FF_SIPR_SUBPK_SIZE[flavor as usize]);
                    // sti->need_parsing = AVSTREAM_PARSE_FULL_RAW
                } else {
                    if sub_packet_size == 0 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = ast.sub_packet_size;
                }
                rm_read_extradata(io, &mut st.codecpar, codecdata_length)?;
            }
            AV_CODEC_ID_ATRAC3 | AV_CODEC_ID_SIPR => {
                let codecdata_length;
                if read_all {
                    codecdata_length = 0;
                } else {
                    avio_rb16(io);
                    avio_r8(io);
                    if version == 5 {
                        avio_r8(io);
                    }
                    codecdata_length = avio_rb32(io);
                    if codecdata_length > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                        return Err(-1);
                    }
                }
                ast.audio_framesize = st.codecpar.block_align;
                if st.codecpar.codec_id == AV_CODEC_ID_SIPR {
                    if flavor > 3 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = i32::from(FF_SIPR_SUBPK_SIZE[flavor as usize]);
                    // sti->need_parsing = AVSTREAM_PARSE_FULL_RAW
                } else {
                    if sub_packet_size == 0 {
                        return Err(-1);
                    }
                    st.codecpar.block_align = ast.sub_packet_size;
                }
                rm_read_extradata(io, &mut st.codecpar, codecdata_length)?;
            }
            AV_CODEC_ID_AAC => {
                avio_rb16(io);
                avio_r8(io);
                if version == 5 {
                    avio_r8(io);
                }
                let codecdata_length = avio_rb32(io);
                if codecdata_length > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                    return Err(-1);
                }
                if codecdata_length >= 1 {
                    avio_r8(io);
                    rm_read_extradata(io, &mut st.codecpar, codecdata_length - 1)?;
                }
            }
            _ => {}
        }
        match ast.deint_id {
            DEINT_ID_INT4 => {
                if ast.coded_framesize > ast.audio_framesize
                    || sub_packet_h <= 1
                    || i64::from(ast.coded_framesize) * i64::from(sub_packet_h)
                        > (2 + i64::from(sub_packet_h & 1)) * i64::from(ast.audio_framesize)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if i64::from(ast.coded_framesize) * i64::from(sub_packet_h)
                    != 2 * i64::from(ast.audio_framesize)
                {
                    // avpriv_request_sample(s, "mismatching interleaver parameters")
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            DEINT_ID_GENR => {
                if ast.sub_packet_size <= 0 || ast.sub_packet_size > ast.audio_framesize {
                    return Err(AVERROR_INVALIDDATA);
                }
                if ast.audio_framesize % ast.sub_packet_size != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            DEINT_ID_SIPR | DEINT_ID_INT0 | DEINT_ID_VBRS | DEINT_ID_VBRF => {}
            _ => {
                // av_log(s, AV_LOG_ERROR, "Unknown interleaver %"PRIX32"\n", ...)
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if ast.deint_id == DEINT_ID_INT4
            || ast.deint_id == DEINT_ID_GENR
            || ast.deint_id == DEINT_ID_SIPR
        {
            if st.codecpar.block_align <= 0
                || i64::from(ast.audio_framesize) * i64::from(sub_packet_h) > i64::from(i32::MAX)
                || ast.audio_framesize * sub_packet_h < st.codecpar.block_align
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = ast.audio_framesize * sub_packet_h;
            if size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            ast.pkt = AVPacket::with_capacity(size as usize);
        }

        if read_all {
            avio_r8(io);
            avio_r8(io);
            avio_r8(io);
            rm_read_metadata(metadata, io, false);
        }
    }
    Ok(())
}

/// `ff_rm_read_mdpr_codecdata` (rmdec.c). Returns `Ok(true)` when the stream
/// must be removed (the `logical-fileinfo` pseudo-stream).
fn ff_rm_read_mdpr_codecdata(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    stream_index: usize,
    rst: &mut RMStream,
    codec_data_size: u32,
    mime: Option<&str>,
) -> Result<bool, i32> {
    if codec_data_size > i32::MAX as u32 {
        return Err(AVERROR_INVALIDDATA);
    }
    if codec_data_size == 0 {
        return Ok(false);
    }

    // Duplicate tags
    {
        let st = &ctx.streams[stream_index];
        if st.codecpar.codec_type != AVMEDIA_TYPE_UNKNOWN
            && st.codecpar.codec_type != AVMEDIA_TYPE_DATA
        {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    avpriv_set_pts_info(&mut ctx.streams[stream_index], 64, 1, 1000);
    let codec_pos = io.avio_tell();
    let v = avio_rb32(io);

    if v == mktag(0xfd, b'a', b'r', b'.') as u32 {
        // ra type header
        if rm_read_audio_stream_info(ctx, io, stream_index, rst, false).is_err() {
            return Err(-1);
        }
    } else if v == mkbtag(b'L', b'S', b'D', b':') {
        io.avio_seek(-4, 1)?;
        rm_read_extradata(io, &mut ctx.streams[stream_index].codecpar, codec_data_size)?;

        ctx.streams[stream_index].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ctx.streams[stream_index].codecpar.codec_tag = {
            let ed = &ctx.streams[stream_index].codecpar.extradata;
            u32::from_le_bytes([ed[0], ed[1], ed[2], ed[3]])
        };
        let tag = ctx.streams[stream_index].codecpar.codec_tag;
        ctx.streams[stream_index].codecpar.codec_id = codec_get_id(tag);
    } else if mime == Some("logical-fileinfo") {
        // ff_remove_stream(s, st): the caller removes the stream (and its
        // RMStream) after this function returns.
        let property_count;
        if avio_rb16(io) != 0 {
            // av_log(s, AV_LOG_WARNING, "Unsupported version\n")
            // goto skip
            property_count = 0;
        } else {
            let stream_count = avio_rb16(io);
            avio_skip(io, 6 * i64::from(stream_count));
            let rule_count = avio_rb16(io);
            avio_skip(io, 2 * i64::from(rule_count));
            property_count = avio_rb16(io);
        }
        for _ in 0..property_count {
            let mut name = [0u8; 128];
            let mut val = [0u8; 128];
            avio_rb32(io);
            if avio_rb16(io) != 0 {
                // av_log(s, AV_LOG_WARNING, "Unsupported Name value property version\n")
                // goto skip (skip just this one)
                continue;
            }
            get_str8(io, &mut name);
            match avio_rb32(io) {
                2 => {
                    let len = avio_rb16(io);
                    get_strl(io, &mut val, len as i32);
                    let key = cstr(&name);
                    let value = cstr(&val);
                    av_dict_set(&mut ctx.metadata, Some(&key), Some(&value), 0);
                }
                _ => {
                    let len = avio_rb16(io);
                    avio_skip(io, i64::from(len));
                }
            }
        }
        return Ok(true);
    } else {
        let fps;
        if avio_rl32(io) != mktag(b'V', b'I', b'D', b'O') as u32 {
            // fail1:
            // av_log(s, AV_LOG_WARNING, "Unsupported stream type %08x\n", v)
            // goto skip
            let size = io.avio_tell() - codec_pos;
            if codec_data_size >= size as u32 {
                avio_skip(io, i64::from(codec_data_size) - size);
            }
            return Ok(false);
        }
        ctx.streams[stream_index].codecpar.codec_tag = avio_rl32(io);
        let tag = ctx.streams[stream_index].codecpar.codec_tag;
        ctx.streams[stream_index].codecpar.codec_id = codec_get_id(tag);
        if ctx.streams[stream_index].codecpar.codec_id == AV_CODEC_ID_NONE {
            // fail1:
            let size = io.avio_tell() - codec_pos;
            if codec_data_size >= size as u32 {
                avio_skip(io, i64::from(codec_data_size) - size);
            }
            return Ok(false);
        }
        ctx.streams[stream_index].codecpar.width = avio_rb16(io) as i32;
        ctx.streams[stream_index].codecpar.height = avio_rb16(io) as i32;
        avio_skip(io, 2); // looks like bits per sample
        avio_skip(io, 4); // always zero?
        ctx.streams[stream_index].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_TIMESTAMPS
        fps = avio_rb32(io) as i32;

        let consumed = io.avio_tell() - codec_pos;
        rm_read_extradata(
            io,
            &mut ctx.streams[stream_index].codecpar,
            codec_data_size - consumed as u32,
        )?;

        if fps > 0 {
            let (num_out, den_out, _exact) =
                av_reduce(0x10000, i64::from(fps), (1 << 30) - 1);
            ctx.streams[stream_index].avg_frame_rate = AVRational::new(den_out, num_out);
            let avg = ctx.streams[stream_index].avg_frame_rate;
            ctx.streams[stream_index].r_frame_rate = avg;
        }
        // else if (s->error_recognition & AV_EF_EXPLODE) -> skipped: the local
        // AVFormatContext has no error_recognition field.
    }

    // skip: skip codec info
    let size = io.avio_tell() - codec_pos;
    if codec_data_size >= size as u32 {
        avio_skip(io, i64::from(codec_data_size) - size);
    }
    // else av_log(s, AV_LOG_WARNING, "codec_data_size %u < size %d\n", ...)
    Ok(false)
}

/// `rm_read_index` (rmdec.c): read the `INDX` chunk into the per-stream
/// `av_add_index_entry` over a per-stream [`IndexState`] (shared by the RM
/// and IVR demuxers, which keep the C `AVStream.index_entries` themselves).
fn add_index_entry(
    index: &mut Vec<IndexState>,
    stream_index: usize,
    pos: i64,
    timestamp: i64,
    size: i32,
    distance: i32,
    flags: i32,
) -> i32 {
    while index.len() <= stream_index {
        index.push(IndexState::default());
    }
    let s = &mut index[stream_index];
    ff_add_index_entry(
        &mut s.entries,
        &mut s.nb,
        &mut s.allocated,
        pos,
        timestamp,
        size,
        distance,
        flags,
    )
}

/// index. The caller has seeked to the start of the chunk.
fn rm_read_index(
    index: &mut Vec<IndexState>,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<(), i32> {
    loop {
        if avio_rl32(io) != mktag(b'I', b'N', b'D', b'X') as u32 {
            return Err(-1);
        }
        let size = avio_rb32(io);
        if size < 20 {
            return Err(-1);
        }
        let ver = avio_rb16(io);
        if ver != 0 && ver != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let n_pkts = avio_rb32(io);
        let str_id = avio_rb16(io);
        let next_off = avio_rb32(io);
        if ver == 2 {
            avio_skip(io, 4);
        }
        let mut found: Option<usize> = None;
        for (n, st) in ctx.streams.iter().enumerate() {
            if st.id == str_id as i32 {
                found = Some(n);
                break;
            }
        }
        let mut skip_packets = false;
        let st_idx = match found {
            Some(n) => n,
            None => {
                // av_log(s, AV_LOG_ERROR, "Invalid stream index %d ...")
                skip_packets = true;
                0
            }
        };
        if !skip_packets {
            let remaining = (io.avio_size() - io.avio_tell()) / 14;
            if remaining < i64::from(n_pkts) {
                // av_log(s, AV_LOG_ERROR, "Nr. of packets ... exceeds filesize")
                skip_packets = true;
            }
        }
        if !skip_packets {
            for _ in 0..n_pkts {
                if io.avio_eof() {
                    return Err(AVERROR_INVALIDDATA);
                }
                avio_skip(io, 2);
                let pts = i64::from(avio_rb32(io));
                let pos = if ver == 0 {
                    i64::from(avio_rb32(io))
                } else {
                    avio_rb64(io) as i64
                };
                avio_skip(io, 4); // packet no.
                add_index_entry(index, st_idx, pos, pts, 0, 0, AVINDEX_KEYFRAME);
            }
        }
        // skip:
        if next_off != 0 && io.avio_tell() < i64::from(next_off) {
            if io.avio_seek(i64::from(next_off), 0).is_err() {
                // av_log(s, AV_LOG_ERROR, "Non-linear index detected, not supported")
                return Err(-1);
            }
        }
        if next_off == 0 {
            break;
        }
    }
    Ok(())
}

/// `rm_read_header_old` (rmdec.c): the very old `.ra\xfd` format.
fn rm_read_header_old(
    demux: &mut RMDemuxer,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<(), i32> {
    demux.rm.old_format = 1;
    let idx = ctx.streams.len();
    ctx.streams.push(AVStream::new(idx as i32));
    // C avformat_new_stream() calls avpriv_set_pts_info(st, 33, 1, 90000) for
    // input formats; the local AVStream::new leaves time_base at 0/1 and this
    // path never calls avpriv_set_pts_info, so apply the MPEG-like default.
    ctx.streams[idx].time_base = AVRational::new(1, 90000);
    demux.ast.push(ff_rm_alloc_rmstream());
    ctx.format_name = "rm".to_string();
    ctx.format_long_name = "RealMedia".to_string();
    rm_read_audio_stream_info(ctx, io, idx, &mut demux.ast[idx], true)
}

/// `rm_read_multi` (rmdec.c): the `MLTI` chunk.
fn rm_read_multi(
    ast: &mut Vec<RMStream>,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    stream_index: usize,
    _mime: Option<&str>,
) -> Result<(), i32> {
    let number_of_streams = avio_rb16(io);
    for _ in 0..number_of_streams {
        avio_rb16(io);
    }
    let number_of_mdpr = avio_rb16(io);
    if number_of_mdpr != 1 {
        // avpriv_request_sample(s, "MLTI with multiple (%d) MDPR", ...)
    }
    let (id, bit_rate, start_time, duration) = {
        let st = &ctx.streams[stream_index];
        (st.id, st.codecpar.bit_rate, st.start_time, st.duration)
    };
    for i in 0..number_of_mdpr as i32 {
        let st2_idx;
        if i > 0 {
            let idx = ctx.streams.len();
            let mut st2 = AVStream::new(idx as i32);
            st2.id = id + (i << 16);
            st2.codecpar.bit_rate = bit_rate;
            st2.start_time = start_time;
            st2.duration = duration;
            st2.codecpar.codec_type = AVMEDIA_TYPE_DATA;
            ctx.streams.push(st2);
            ast.push(ff_rm_alloc_rmstream());
            st2_idx = idx;
        } else {
            st2_idx = stream_index;
        }
        let size2 = avio_rb32(io);
        let remove = ff_rm_read_mdpr_codecdata(ctx, io, st2_idx, &mut ast[st2_idx], size2, None)?;
        if remove {
            ctx.streams.remove(st2_idx);
            ast.remove(st2_idx);
        }
    }
    Ok(())
}

/// `rm_read_header` (rmdec.c).
fn rm_read_header(
    demux: &mut RMDemuxer,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<(), i32> {
    let mut tag;
    let mut tag_size;
    let mut ver;
    let mut start_time;
    let mut duration;
    let mut data_off: u32 = 0;
    let mut indx_off: u64 = 0;
    let mut buf = [0u8; 128];
    let mut mime = [0u8; 128];
    let mut flags: i32 = 0;

    tag = avio_rl32(io);
    if tag == mktag(b'.', b'r', b'a', 0xfd) as u32 {
        // very old .ra format
        return rm_read_header_old(demux, ctx, io);
    } else if tag != mktag(b'.', b'R', b'M', b'F') as u32
        && tag != mktag(b'.', b'R', b'M', b'P') as u32
    {
        return Err(AVERROR_INVALIDDATA);
    }

    tag_size = avio_rb32(io) as i32;
    if tag_size < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    avio_skip(io, i64::from(tag_size) - 8);

    loop {
        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }
        tag = avio_rl32(io);
        tag_size = avio_rb32(io) as i32;
        ver = avio_rb16(io);
        // av_log(s, AV_LOG_TRACE, "tag=%s size=%d\n", ...)
        if (tag_size < 10 && tag != mktag(b'D', b'A', b'T', b'A') as u32)
            || (ver != 0 && ver != 2)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        match tag {
            t if t == mktag(b'P', b'R', b'O', b'P') as u32 => {
                // file header
                avio_rb32(io); // max bit rate
                avio_rb32(io); // avg bit rate
                avio_rb32(io); // max packet size
                avio_rb32(io); // avg packet size
                avio_rb32(io); // nb packets
                duration = avio_rb32(io); // duration
                ctx.duration = av_rescale(i64::from(duration), AV_TIME_BASE, 1000);
                avio_rb32(io); // preroll
                indx_off = if ver == 0 {
                    u64::from(avio_rb32(io))
                } else {
                    avio_rb64(io)
                };
                data_off = avio_rb32(io); // data offset
                avio_rb16(io); // nb streams
                flags = avio_rb16(io) as i32; // flags
            }
            t if t == mktag(b'C', b'O', b'N', b'T') as u32 => {
                rm_read_metadata(&mut ctx.metadata, io, true);
            }
            t if t == mktag(b'M', b'D', b'P', b'R') as u32 => {
                let idx = ctx.streams.len();
                ctx.streams.push(AVStream::new(idx as i32));
                demux.ast.push(ff_rm_alloc_rmstream());
                let st = &mut ctx.streams[idx];
                st.id = avio_rb16(io) as i32;
                avio_rb32(io); // max bit rate
                st.codecpar.bit_rate = i64::from(avio_rb32(io)); // bit rate
                avio_rb32(io); // max packet size
                avio_rb32(io); // avg packet size
                start_time = avio_rb32(io); // start time
                avio_rb32(io); // preroll
                duration = avio_rb32(io); // duration
                st.start_time = i64::from(start_time);
                st.duration = i64::from(duration);
                if duration > 0 {
                    ctx.duration = AV_NOPTS_VALUE;
                }
                get_str8(io, &mut buf); // desc
                get_str8(io, &mut mime); // mimetype
                st.codecpar.codec_type = AVMEDIA_TYPE_DATA;

                let size = avio_rb32(io);
                let codec_pos = io.avio_tell();

                // ffio_ensure_seekback(pb, 4): no-op for the seekable local IO.
                let v = avio_rb32(io);
                if v == mkbtag(b'M', b'L', b'T', b'I') {
                    rm_read_multi(&mut demux.ast, ctx, io, idx, None)?;
                    io.avio_seek(codec_pos + i64::from(size), 0)?;
                } else {
                    avio_skip(io, -4);
                    let mime_str = cstr(&mime);
                    let remove = ff_rm_read_mdpr_codecdata(
                        ctx,
                        io,
                        idx,
                        &mut demux.ast[idx],
                        size,
                        Some(&mime_str),
                    )?;
                    if remove {
                        ctx.streams.remove(idx);
                        demux.ast.remove(idx);
                    }
                }
            }
            t if t == mktag(b'D', b'A', b'T', b'A') as u32 => {
                break;
            }
            _ => {
                // unknown tag: skip it
                avio_skip(io, i64::from(tag_size) - 10);
            }
        }
    }
    // header_end:
    demux.rm.nb_packets = avio_rb32(io) as i32; // number of packets
    if demux.rm.nb_packets == 0 && (flags & 4) != 0 {
        demux.rm.nb_packets = 3600 * 25;
    }
    if ver == 2 {
        avio_skip(io, 12);
    }
    avio_rb32(io); // next data header

    let mut data_off = i64::from(data_off);
    if data_off == 0 {
        data_off = io.avio_tell() - if ver == 0 { 18 } else { 30 };
    }
    if indx_off != 0 && (ctx.flags & flags::IGNIDX) == 0 {
        if io.avio_seek(indx_off as i64, 0).is_ok() {
            rm_read_index(&mut demux.index, ctx, io)?;
            io.avio_seek(data_off + if ver == 0 { 18 } else { 30 }, 0)?;
        }
    }

    ctx.format_name = "rm".to_string();
    ctx.format_long_name = "RealMedia".to_string();
    Ok(())
}

/// `get_num` (rmdec.c): variable-length big-endian number.
fn get_num(io: &mut dyn AvioRead, len: &mut i32) -> i32 {
    let mut n = avio_rb16(io);
    *len -= 2;
    n &= 0x7FFF;
    if n >= 0x4000 {
        (n - 0x4000) as i32
    } else {
        let n1 = avio_rb16(io);
        *len -= 2;
        ((n << 16) | n1) as i32
    }
}

/// `rm_sync` (rmdec.c): scan for the next packet header. Returns the packet
/// payload length, or a negative error.
fn rm_sync(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    rm: &mut RMDemuxContext,
    timestamp: &mut i64,
    flags: &mut i32,
    stream_index: &mut i32,
    pos: &mut i64,
) -> i32 {
    let mut state: u32 = 0xFFFF_FFFF;

    while !io.avio_eof() {
        *pos = io.avio_tell() - 3;
        let (len, num, mlti_id): (i32, i32, i32);
        if rm.remaining_len > 0 {
            num = rm.current_stream;
            mlti_id = 0;
            len = rm.remaining_len;
            *timestamp = AV_NOPTS_VALUE;
            *flags = 0;
        } else {
            state = (state << 8) + avio_r8(io);

            if state == mkbtag(b'I', b'N', b'D', b'X') {
                let len_hdr = avio_rb32(io) as i32;
                let ver = avio_rb16(io);
                if ver != 0 && ver != 2 {
                    return AVERROR_INVALIDDATA;
                }
                let n_pkts = avio_rb32(io);

                let expected_len: i64 = if ver == 0 {
                    20 + i64::from(n_pkts) * 14
                } else {
                    24 + i64::from(n_pkts) * 18
                };

                let mut len = len_hdr;
                if len == 20 && expected_len <= i64::from(i32::MAX) {
                    // some files don't add index entries to chunk size...
                    len = expected_len as i32;
                } else if i64::from(len) != expected_len {
                    // av_log(s, AV_LOG_WARNING, "Index size %d (%d pkts) is wrong, ...")
                }
                if len < 14 {
                    continue;
                }
                len -= 14; // we already read part of the index header
                // goto skip: skip packet if unknown number
                avio_skip(io, i64::from(len));
                rm.remaining_len = 0;
                continue;
            } else if state == mkbtag(b'D', b'A', b'T', b'A') {
                // av_log(s, AV_LOG_WARNING, "DATA tag in middle of chunk, ...")
            }

            if state > 0xFFFF || state <= 12 {
                continue;
            }
            len = (state - 12) as i32;
            state = 0xFFFF_FFFF;

            num = avio_rb16(io) as i32;
            *timestamp = i64::from(avio_rb32(io));
            let raw_mlti = (avio_r8(io) >> 1) as i32 - 1;
            mlti_id = raw_mlti.max(0) << 16;
            *flags = avio_r8(io) as i32; // flags
        }
        let mut i = 0usize;
        while i < ctx.streams.len() {
            if mlti_id + num == ctx.streams[i].id {
                break;
            }
            i += 1;
        }
        if i == ctx.streams.len() {
            // skip: skip packet if unknown number
            avio_skip(io, i64::from(len));
            rm.remaining_len = 0;
            continue;
        }
        *stream_index = i as i32;
        return len;
    }
    -1
}

/// `rm_assemble_video_frame` (rmdec.c). Returns 0 when a frame is complete,
/// 1 for a partial frame, <0 on error.
fn rm_assemble_video_frame(
    rm: &mut RMDemuxContext,
    io: &mut dyn AvioRead,
    vst: &mut RMStream,
    pkt: &mut AVPacket,
    len: i32,
    pseq: &mut i32,
    timestamp: &mut i64,
) -> i32 {
    let mut len = len;
    let hdr = avio_r8(io);
    len -= 1;
    let type_ = hdr >> 6;

    let mut seq = 0i32;
    let mut pic_num = 0i32;
    let mut len2 = 0i32;
    let mut pos = 0i32;
    if type_ != 3 {
        // not frame as a part of packet
        seq = avio_r8(io) as i32;
        len -= 1;
    }
    if type_ != 1 {
        // not whole frame
        len2 = get_num(io, &mut len);
        pos = get_num(io, &mut len);
        pic_num = avio_r8(io) as i32;
        len -= 1;
    }
    if len < 0 {
        // av_log(s, AV_LOG_ERROR, "Insufficient data\n")
        return -1;
    }
    rm.remaining_len = len;
    if type_ & 1 != 0 {
        // frame, not slice
        if type_ == 3 {
            // frame as a part of packet
            len = len2;
            *timestamp = i64::from(pos);
        }
        if rm.remaining_len < len {
            // av_log(s, AV_LOG_ERROR, "Insufficient remaining len\n")
            return -1;
        }
        rm.remaining_len -= len;
        if len + 9 < 0 {
            return AVERROR_ENOMEM;
        }
        *pkt = AVPacket::with_capacity((len + 9) as usize);
        {
            let data = pkt.make_writable();
            data[0] = 0;
            data[1..5].copy_from_slice(&1u32.to_le_bytes());
            data[5..9].copy_from_slice(&0u32.to_le_bytes());
            if ffio_read_size(io, &mut data[9..9 + len as usize]).is_err() {
                // av_packet_unref(pkt); av_log "Failed to read %d bytes"
                *pkt = AVPacket::default();
                return AVERROR_INVALIDDATA;
            }
        }
        return 0;
    }
    // now we have to deal with single slice
    *pseq = seq;
    if (seq & 0x7F) == 1 || vst.curpic_num != pic_num {
        if len2 > ffio_limit(io, len2) {
            // av_log(s, AV_LOG_ERROR, "Impossibly sized packet\n")
            return AVERROR_INVALIDDATA;
        }
        vst.slices = (((hdr & 0x3F) << 1) + 1) as i32;
        vst.videobufsize = len2 + 8 * vst.slices + 1;
        vst.pkt = AVPacket::default(); // av_packet_unref
        if vst.videobufsize < 0 {
            return AVERROR_ENOMEM;
        }
        vst.pkt = AVPacket::with_capacity(vst.videobufsize as usize);
        vst.videobufpos = 8 * vst.slices + 1;
        vst.cur_slice = 0;
        vst.curpic_num = pic_num;
        vst.pktpos = io.avio_tell();
    }

    if type_ == 2 {
        len = len.min(pos);
    }

    vst.cur_slice += 1;
    if vst.cur_slice > vst.slices {
        // av_log(s, AV_LOG_ERROR, "cur slice %d, too large\n")
        return 1;
    }
    if vst.pkt.buf.is_none() {
        return AVERROR_ENOMEM;
    }
    {
        let data = vst.pkt.make_writable();
        let off = (8 * vst.cur_slice - 7) as usize;
        data[off..off + 4].copy_from_slice(&1u32.to_le_bytes());
        let off2 = (8 * vst.cur_slice - 3) as usize;
        let val = vst.videobufpos - 8 * vst.slices - 1;
        data[off2..off2 + 4].copy_from_slice(&val.to_le_bytes());
        if vst.videobufpos + len > vst.videobufsize {
            // av_log(s, AV_LOG_ERROR, "outside videobufsize\n")
            return 1;
        }
        let dst = vst.videobufpos as usize;
        if ffio_read_size(io, &mut data[dst..dst + len as usize]).is_err() {
            return AVERROR_INVALIDDATA;
        }
    }
    vst.videobufpos += len;
    rm.remaining_len -= len;

    if type_ == 2 || vst.videobufpos == vst.videobufsize {
        {
            let data = vst.pkt.make_writable();
            data[0] = (vst.cur_slice - 1) as u8;
        }
        // av_packet_move_ref(pkt, &vst->pkt)
        *pkt = std::mem::take(&mut vst.pkt);
        if vst.slices != vst.cur_slice {
            // FIXME find out how to set slices correct from the begin
            let data = pkt.make_writable();
            let src_off = 1 + 8 * vst.slices as usize;
            let dst_off = 1 + 8 * vst.cur_slice as usize;
            let n = vst.videobufpos as usize - 1 - 8 * vst.slices as usize;
            data.copy_within(src_off..src_off + n, dst_off);
        }
        // av_shrink_packet(pkt, vst->videobufpos + 8*(vst->cur_slice - vst->slices))
        let new_size = (vst.videobufpos + 8 * (vst.cur_slice - vst.slices)) as usize;
        {
            let pts = pkt.pts;
            let dts = pkt.dts;
            let duration = pkt.duration;
            let stream_index = pkt.stream_index;
            let fl = pkt.flags;
            let pos = pkt.pos;
            let time_base = pkt.time_base;
            let side_data = std::mem::take(&mut pkt.side_data);
            let data = pkt.data()[..new_size].to_vec();
            *pkt = AVPacket::new(&data);
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = duration;
            pkt.stream_index = stream_index;
            pkt.flags = fl;
            pkt.pos = pos;
            pkt.time_base = time_base;
            pkt.side_data = side_data;
        }
        pkt.pts = AV_NOPTS_VALUE;
        pkt.pos = vst.pktpos;
        vst.slices = 0;
        return 0;
    }

    1
}

/// `rm_ac3_swap_bytes` (rmdec.c): AC-3 payloads are stored byte-swapped.
fn rm_ac3_swap_bytes(st: &AVStream, pkt: &mut AVPacket) {
    if st.codecpar.codec_id == AV_CODEC_ID_AC3 {
        let data = pkt.make_writable();
        let mut j = 0usize;
        while j + 1 < data.len() {
            data.swap(j, j + 1);
            j += 2;
        }
    }
}

/// `readfull` (rmdec.c): read `dst.len()` bytes, zero-filling a short read.
fn readfull(io: &mut dyn AvioRead, dst: &mut [u8]) {
    let mut filled = 0usize;
    while filled < dst.len() {
        match io.avio_read(&mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => break,
        }
    }
    if filled < dst.len() {
        dst[filled..].fill(0);
    }
}

/// `ff_rm_parse_packet` (rmdec.c). Returns <0 on error, 0 when a packet was
/// placed in `pkt`, >0 when cached audio packets are available.
fn ff_rm_parse_packet(
    rm: &mut RMDemuxContext,
    io: &mut dyn AvioRead,
    st: &mut AVStream,
    ast: &mut RMStream,
    len: i32,
    pkt: &mut AVPacket,
    seq: &mut i32,
    flags: i32,
    timestamp: i64,
) -> i32 {
    let mut timestamp = timestamp;
    if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
        rm.current_stream = st.id;
        let ret = rm_assemble_video_frame(rm, io, ast, pkt, len, seq, &mut timestamp);
        if ret != 0 {
            return if ret < 0 { ret } else { -1 }; // got partial frame or error
        }
    } else if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
        if ast.deint_id == DEINT_ID_GENR
            || ast.deint_id == DEINT_ID_INT4
            || ast.deint_id == DEINT_ID_SIPR
        {
            let sps = ast.sub_packet_size;
            let cfs = ast.coded_framesize;
            let h = ast.sub_packet_h;
            let mut y = ast.sub_packet_cnt;
            let w = ast.audio_framesize;

            if flags & 2 != 0 {
                y = 0;
                ast.sub_packet_cnt = 0;
            }
            if y == 0 {
                ast.audiotimestamp = timestamp;
            }

            let deint_id = ast.deint_id;
            {
                let buf = ast.pkt.make_writable();
                match deint_id {
                    DEINT_ID_INT4 => {
                        for x in 0..h / 2 {
                            let off = (x * 2 * w + y * cfs) as usize;
                            readfull(io, &mut buf[off..off + cfs as usize]);
                        }
                    }
                    DEINT_ID_GENR => {
                        for x in 0..w / sps {
                            let off =
                                (sps * (h * x + ((h + 1) / 2) * (y & 1) + (y >> 1))) as usize;
                            readfull(io, &mut buf[off..off + sps as usize]);
                        }
                    }
                    DEINT_ID_SIPR => {
                        let off = (y * w) as usize;
                        readfull(io, &mut buf[off..off + w as usize]);
                    }
                    _ => {}
                }
            }

            ast.sub_packet_cnt += 1;
            if ast.sub_packet_cnt < h {
                return -1;
            }
            if ast.deint_id == DEINT_ID_SIPR {
                let data = ast.pkt.make_writable();
                ff_rm_reorder_sipr_data(data, h, w);
            }

            ast.sub_packet_cnt = 0;
            rm.audio_stream_num = st.index;
            if st.codecpar.block_align <= 0 {
                // av_log(s, AV_LOG_ERROR, "Invalid block alignment %d\n")
                return AVERROR_INVALIDDATA;
            }
            rm.audio_pkt_cnt = h * w / st.codecpar.block_align;
        } else if ast.deint_id == DEINT_ID_VBRF || ast.deint_id == DEINT_ID_VBRS {
            rm.audio_stream_num = st.index;
            ast.sub_packet_cnt = ((avio_rb16(io) & 0xf0) >> 4) as i32;
            if ast.sub_packet_cnt != 0 {
                for x in 0..ast.sub_packet_cnt as usize {
                    ast.sub_packet_lengths[x] = avio_rb16(io) as i32;
                }
                rm.audio_pkt_cnt = ast.sub_packet_cnt;
                ast.audiotimestamp = timestamp;
            } else {
                return -1;
            }
        } else {
            match av_get_packet(io, len) {
                Ok(p) => *pkt = p,
                Err(e) => return e,
            }
            rm_ac3_swap_bytes(st, pkt);
        }
    } else {
        match av_get_packet(io, len) {
            Ok(p) => *pkt = p,
            Err(e) => return e,
        }
    }

    pkt.stream_index = st.index;

    pkt.pts = timestamp;
    if flags & 2 != 0 {
        pkt.flags |= pkt_flag::KEY;
    }

    if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
        rm.audio_pkt_cnt
    } else {
        0
    }
}

/// `ff_rm_retrieve_cache` (rmdec.c): retrieve one cached audio packet.
fn ff_rm_retrieve_cache(
    rm: &mut RMDemuxContext,
    io: &mut dyn AvioRead,
    st: &mut AVStream,
    ast: &mut RMStream,
    pkt: &mut AVPacket,
) -> i32 {
    // av_assert0(rm->audio_pkt_cnt > 0)
    if rm.audio_pkt_cnt <= 0 {
        return AVERROR_INVALIDDATA;
    }

    if ast.deint_id == DEINT_ID_VBRF || ast.deint_id == DEINT_ID_VBRS {
        let idx = (ast.sub_packet_cnt - rm.audio_pkt_cnt) as usize;
        let size = ast.sub_packet_lengths[idx];
        match av_get_packet(io, size) {
            Ok(p) => *pkt = p,
            Err(e) => return e,
        }
    } else {
        let ba = st.codecpar.block_align;
        if ba < 0 {
            return AVERROR_ENOMEM;
        }
        *pkt = AVPacket::with_capacity(ba as usize);
        let off = i64::from(ba)
            * (i64::from(ast.sub_packet_h) * i64::from(ast.audio_framesize) / i64::from(ba)
                - i64::from(rm.audio_pkt_cnt));
        if off >= 0 {
            let data = pkt.make_writable();
            let src = ast.pkt.data();
            let off = off as usize;
            if off + ba as usize <= src.len() && ba as usize <= data.len() {
                data[..ba as usize].copy_from_slice(&src[off..off + ba as usize]);
            }
        }
    }
    rm.audio_pkt_cnt -= 1;
    pkt.pts = ast.audiotimestamp;
    if pkt.pts != AV_NOPTS_VALUE {
        ast.audiotimestamp = AV_NOPTS_VALUE;
        pkt.flags = pkt_flag::KEY;
    } else {
        pkt.flags = 0;
    }
    pkt.stream_index = st.index;

    rm.audio_pkt_cnt
}

// ---------------------------------------------------------------------------
// RM demuxer
// ---------------------------------------------------------------------------

/// `ff_rm_demuxer` (rmdec.c): the RealMedia demuxer.
#[derive(Debug, Default)]
pub struct RMDemuxer {
    rm: RMDemuxContext,
    /// Per-stream `RMStream` (the C `st->priv_data`).
    ast: Vec<RMStream>,
    /// Per-stream seek index (the C `AVStream.index_entries`).
    index: Vec<IndexState>,
}

impl RMDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `av_add_index_entry(st, pos, timestamp, 0, 0, AVINDEX_KEYFRAME)`.
    fn add_index_entry(
        &mut self,
        stream_index: usize,
        pos: i64,
        timestamp: i64,
        size: i32,
        distance: i32,
        flags: i32,
    ) -> i32 {
        add_index_entry(
            &mut self.index,
            stream_index,
            pos,
            timestamp,
            size,
            distance,
            flags,
        )
    }

    /// `rm_read_packet` (rmdec.c).
    fn read_packet_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut seq: i32 = 1;
        loop {
            let mut pkt = AVPacket::default();
            let st_idx: usize;
            let flags: i32;
            if self.rm.audio_pkt_cnt != 0 {
                // If there are queued audio packet return them first
                st_idx = self.rm.audio_stream_num as usize;
                let st = &mut ctx.streams[st_idx];
                let ast = &mut self.ast[st_idx];
                let rm = &mut self.rm;
                let ret = ff_rm_retrieve_cache(rm, io, st, ast, &mut pkt);
                if ret < 0 {
                    return Err(ret);
                }
                flags = 0;
            } else {
                let mut timestamp = AV_NOPTS_VALUE;
                let mut pos: i64 = 0;
                let len: i64;
                if self.rm.old_format != 0 {
                    st_idx = 0;
                    let (audio_framesize, coded_framesize, sub_packet_h) = {
                        let ast = &self.ast[0];
                        (ast.audio_framesize, ast.coded_framesize, ast.sub_packet_h)
                    };
                    len = if audio_framesize == 0 {
                        i64::from(RAW_PACKET_SIZE)
                    } else {
                        i64::from(coded_framesize) * i64::from(sub_packet_h) / 2
                    };
                    if len > i64::from(i32::MAX) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    flags = if seq == 1 { 2 } else { 0 };
                    seq += 1;
                    pos = io.avio_tell();
                } else {
                    let mut si: i32 = 0;
                    let mut f: i32 = 0;
                    let l = rm_sync(
                        ctx,
                        io,
                        &mut self.rm,
                        &mut timestamp,
                        &mut f,
                        &mut si,
                        &mut pos,
                    );
                    if io.avio_eof() {
                        return Err(AVERROR_EOF);
                    }
                    if l <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    st_idx = si as usize;
                    flags = f;
                    len = i64::from(l);
                }

                let st = &mut ctx.streams[st_idx];
                let ast = &mut self.ast[st_idx];
                let rm = &mut self.rm;
                let ret = ff_rm_parse_packet(
                    rm,
                    io,
                    st,
                    ast,
                    len as i32,
                    &mut pkt,
                    &mut seq,
                    flags,
                    timestamp,
                );
                if ret < -1 {
                    return Err(ret);
                }
                if flags & 2 != 0 && (seq & 0x7F) == 1 {
                    self.add_index_entry(st_idx, pos, timestamp, 0, 0, AVINDEX_KEYFRAME);
                }
                if ret != 0 {
                    continue;
                }
            }

            let st_discard = ctx.streams[st_idx].discard;
            if (st_discard >= discard::NONKEY && flags & 2 == 0)
                || st_discard >= discard::ALL
            {
                // av_packet_unref(pkt): drop it and loop.
            } else {
                return Ok(pkt);
            }
        }
    }

    /// `rm_read_dts` (rmdec.c): the `read_timestamp` callback.
    fn rm_read_dts(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        ppos: &mut i64,
        _pos_limit: i64,
    ) -> i64 {
        let rm = &mut self.rm;
        let mut pos = *ppos;

        if rm.old_format != 0 {
            return AV_NOPTS_VALUE;
        }

        if io.avio_seek(pos, 0).is_err() {
            return AV_NOPTS_VALUE;
        }

        rm.remaining_len = 0;
        let mut dts = AV_NOPTS_VALUE;
        loop {
            let mut seq = 1i32;
            let mut flags = 0i32;
            let mut stream_index2 = 0i32;

            let len = rm_sync(
                ctx,
                io,
                rm,
                &mut dts,
                &mut flags,
                &mut stream_index2,
                &mut pos,
            );
            if len < 0 {
                return AV_NOPTS_VALUE;
            }

            let st_idx = stream_index2 as usize;
            let mut len = len;
            if ctx.streams[st_idx].codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                let h = avio_r8(io);
                len -= 1;
                if h & 0x40 == 0 {
                    seq = avio_r8(io) as i32;
                    len -= 1;
                }
            }

            if flags & 2 != 0 && (seq & 0x7F) == 1 {
                add_index_entry(&mut self.index, st_idx, pos, dts, 0, 0, AVINDEX_KEYFRAME);
                if stream_index2 == stream_index {
                    break;
                }
            }

            avio_skip(io, i64::from(len));
        }
        *ppos = pos;
        dts
    }

    /// `rm_read_seek` (rmdec.c) over the literal `ff_seek_frame_binary`.
    pub fn read_seek_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        pts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let mut sc = self.seek_context(ctx);
        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = RmSeekFormat { demux: self, ctx };
            ff_seek_frame_binary(
                &mut sc,
                stream_index,
                pts,
                flags,
                &mut io_adapter,
                &mut fmt,
            )
        };
        self.rm.audio_pkt_cnt = 0;
        if ret < 0 {
            Err(ret)
        } else {
            Ok(())
        }
    }

    /// The `AVStream`/`FFStream` fields `seek.c` reads, as a [`SeekContext`].
    fn seek_context(&self, ctx: &AVFormatContext) -> SeekContext {
        let mut sc = SeekContext::new();
        sc.url.clone_from(&ctx.url);
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut ss = SeekStream::new(i as i32);
            ss.time_base = st.time_base;
            ss.codec_type = st.codecpar.codec_type;
            ss.codec_id = st.codecpar.codec_id;
            ss.width = st.codecpar.width;
            ss.height = st.codecpar.height;
            ss.sample_rate = st.codecpar.sample_rate;
            ss.disposition = st.disposition;
            ss.discard = st.discard;
            ss.pts_wrap_bits = st.pts_wrap_bits;
            if let Some(ix) = self.index.get(i) {
                ss.index_entries = ix.entries.clone();
                ss.nb_index_entries = ix.nb;
                ss.index_entries_allocated_size = ix.allocated;
            }
            ss.probe_packets = sc.max_probe_packets;
            sc.streams.push(ss);
        }
        sc
    }
}

impl InputFormat for RMDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "rm"
    }

    fn long_name(&self) -> &'static str {
        "RealMedia"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        rm_read_header(self, ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.read_packet_inner(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // The C read_seek takes a stream index; the local trait has none, so
        // this always seeks stream 0 (the common single-stream case).
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.read_seek_stream(ctx, io, 0, ts, flags)
    }

    fn read_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // rm_read_close: free every RMStream.
        for ast in &mut self.ast {
            ff_rm_free_rmstream(ast);
        }
        Ok(())
    }
}

/// `rm_probe` (rmdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    // check file header
    if (b(0) == b'.'
        && b(1) == b'R'
        && b(2) == b'M'
        && (b(3) == b'F' || b(3) == b'P')
        && b(4) == 0
        && b(5) == 0)
        || (b(0) == b'.' && b(1) == b'r' && b(2) == b'a' && b(3) == 0xfd)
    {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// seek.c adapters (SeekIo over AvioRead and back)
// ---------------------------------------------------------------------------

/// `SeekIo` over an `AvioRead` (the C demuxer reaches `s->pb` directly).
struct AvioSeek<'a> {
    io: &'a mut dyn AvioRead,
}

impl SeekIo for AvioSeek<'_> {
    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        match self.io.avio_seek(offset, whence) {
            Ok(p) => p,
            Err(e) => i64::from(e),
        }
    }

    fn read(&mut self, buf: &mut [u8]) -> i32 {
        match self.io.avio_read(buf) {
            Ok(n) => n as i32,
            Err(e) => e,
        }
    }

    fn size(&mut self) -> i64 {
        self.io.avio_size()
    }
}

/// `AvioRead` over the `SeekIo` that `seek.c` passes to `read_timestamp`.
/// `SeekIo` has no `tell`, so the position is tracked from seek/read.
struct SeekIoAvio<'a> {
    io: &'a mut dyn SeekIo,
    pos: i64,
    size: i64,
}

impl<'a> SeekIoAvio<'a> {
    fn new(io: &'a mut dyn SeekIo) -> Self {
        let size = io.size();
        Self { io, pos: 0, size }
    }
}

impl AvioRead for SeekIoAvio<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let n = self.io.read(buf);
        if n < 0 {
            Err(n)
        } else {
            self.pos += i64::from(n);
            Ok(n as usize)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            let r = self.io.read(&mut b);
            if r < 0 {
                return Err(r);
            }
            if r == 0 {
                break;
            }
            self.pos += 1;
            buf[n] = b[0];
            n += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let p = self.io.seek(offset, whence);
        if p < 0 {
            Err(i32::try_from(p).unwrap_or(-1))
        } else {
            self.pos = p;
            Ok(p)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos
    }

    fn avio_size(&self) -> i64 {
        self.size
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.size
    }
}

/// The RM demuxer vtable for `seek.c` (only `read_timestamp` is present).
struct RmSeekFormat<'a> {
    demux: &'a mut RMDemuxer,
    ctx: &'a mut AVFormatContext,
}

impl SeekFormat for RmSeekFormat<'_> {
    fn caps(&self) -> SeekCaps {
        // ff_rm_demuxer has read_timestamp (rm_read_dts); no read_seek2.
        SeekCaps {
            read_seek: false,
            read_seek2: false,
            read_timestamp: true,
            read_packet: false,
        }
    }

    fn iformat_flags(&self) -> i32 {
        0
    }

    fn read_timestamp(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        pos: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        let mut avio = SeekIoAvio::new(io);
        self.demux
            .rm_read_dts(self.ctx, &mut avio, stream_index, pos, pos_limit)
    }
}

// ---------------------------------------------------------------------------
// RDT demuxer (RTSP-internal; AVFMT_NOFILE)
// ---------------------------------------------------------------------------

/// `ff_rdt_demuxer` (rmdec.c): the RealMedia-style RTSP stream demuxer.
///
/// Upstream this format has `AVFMT_NOFILE` and only a `read_close` callback
/// (the RTSP demuxer feeds it packets); it has no probe/header/packet. The
/// local [`InputFormat`] trait requires those entry points, so they return
/// the "not applicable" errors and only the shared close logic is meaningful.
#[derive(Debug, Default)]
pub struct RdtDemuxer {
    ast: Vec<RMStream>,
}

impl RdtDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for RdtDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "rdt"
    }

    fn long_name(&self) -> &'static str {
        "RDT demuxer"
    }

    fn read_header(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // AVFMT_NOFILE: the RTSP demuxer owns the IO.
        Err(AVERROR_INVALIDDATA)
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        Err(AVERROR_EOF)
    }

    fn read_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // rm_read_close
        for ast in &mut self.ast {
            ff_rm_free_rmstream(ast);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// IVR demuxer
// ---------------------------------------------------------------------------

/// `ivr_probe` (rmdec.c).
#[must_use]
pub fn ivr_probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let r1m = b(0) == b'.'
        && b(1) == b'R'
        && b(2) == b'1'
        && b(3) == b'M'
        && b(4) == 0
        && b(5) == 1
        && b(6) == 1;
    let rec = b(0) == b'.' && b(1) == b'R' && b(2) == b'E' && b(3) == b'C';
    if !r1m && !rec {
        0
    } else {
        AVPROBE_SCORE_MAX
    }
}

/// `ivr_read_header` (rmdec.c).
fn ivr_read_header(
    demux: &mut IvrDemuxer,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<(), i32> {
    let mut tag;
    let mut type_;
    let mut len: i32;
    let mut tlen;
    let mut value;
    let mut key = [0u8; 256];
    let mut val = [0u8; 256];
    let mut pos;
    let mut offset: i64 = 0;
    let mut temp;
    let mut nb_streams: i32 = 0;
    let mut count;

    pos = io.avio_tell();
    tag = avio_rl32(io);
    if tag == mktag(b'.', b'R', b'1', b'M') as u32 {
        if avio_rb16(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if avio_r8(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        len = avio_rb32(io) as i32;
        avio_skip(io, i64::from(len));
        avio_skip(io, 5);
        temp = avio_rb64(io) as i64;
        while !io.avio_eof() && temp != 0 {
            offset = temp;
            temp = avio_rb64(io) as i64;
        }
        if offset <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tell = io.avio_tell();
        avio_skip(io, offset - tell);
        if avio_r8(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        len = avio_rb32(io) as i32;
        avio_skip(io, i64::from(len));
        if avio_r8(io) != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 16);
        pos = io.avio_tell();
        tag = avio_rl32(io);
    }

    if tag != mktag(b'.', b'R', b'E', b'C') as u32 {
        return Err(AVERROR_INVALIDDATA);
    }

    if avio_r8(io) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    count = avio_rb32(io) as i32;
    for _ in 0..count {
        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }

        type_ = avio_r8(io);
        tlen = avio_rb32(io);
        avio_get_str(io, tlen as i32, &mut key);
        len = avio_rb32(io) as i32;
        if type_ == 5 {
            avio_get_str(io, len, &mut val);
            // av_log(s, AV_LOG_DEBUG, "%s = '%s'\n", key, val)
        } else if type_ == 4 {
            // av_log(s, AV_LOG_DEBUG, "%s = '0x", key)
            for _ in 0..len {
                if io.avio_eof() {
                    return Err(AVERROR_INVALIDDATA);
                }
                // av_log(s, AV_LOG_DEBUG, "%X", avio_r8(pb))
                avio_r8(io);
            }
            // av_log(s, AV_LOG_DEBUG, "'\n")
        } else if len == 4 && type_ == 3 && cstr(&key[..cstr_len(&key)]) == "StreamCount"
        {
            nb_streams = avio_rb32(io) as i32;
            value = nb_streams;
            let _ = value;
        } else if len == 4 && type_ == 3 {
            value = avio_rb32(io) as i32;
            let _ = value;
            // av_log(s, AV_LOG_DEBUG, "%s = %d\n", key, value)
        } else {
            // av_log(s, AV_LOG_DEBUG, "Skipping unsupported key: %s\n", key)
            avio_skip(io, i64::from(len));
        }
    }

    for _ in 0..nb_streams {
        let idx = ctx.streams.len();
        ctx.streams.push(AVStream::new(idx as i32));
        demux.ast.push(ff_rm_alloc_rmstream());

        if avio_r8(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        count = avio_rb32(io) as i32;
        for _ in 0..count {
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }

            type_ = avio_r8(io);
            tlen = avio_rb32(io);
            avio_get_str(io, tlen as i32, &mut key);
            len = avio_rb32(io) as i32;
            if type_ == 5 {
                avio_get_str(io, len, &mut val);
                // av_log(s, AV_LOG_DEBUG, "%s = '%s'\n", key, val)
            } else if type_ == 4 && cstr(&key[..cstr_len(&key)]) == "OpaqueData" {
                // ffio_ensure_seekback(pb, 4): no-op for the seekable local IO.
                if avio_rb32(io) == mkbtag(b'M', b'L', b'T', b'I') {
                    rm_read_multi(&mut demux.ast, ctx, io, idx, None)?;
                } else {
                    if io.avio_eof() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, -4);
                    let remove = ff_rm_read_mdpr_codecdata(
                        ctx,
                        io,
                        idx,
                        &mut demux.ast[idx],
                        len as u32,
                        None,
                    )?;
                    if remove {
                        ctx.streams.remove(idx);
                        demux.ast.remove(idx);
                    }
                }
            } else if type_ == 4 {
                // av_log(s, AV_LOG_DEBUG, "%s = '0x", key)
                for _ in 0..len {
                    if io.avio_eof() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_r8(io);
                }
                // av_log(s, AV_LOG_DEBUG, "'\n")
            } else if len == 4 && type_ == 3 && cstr(&key[..cstr_len(&key)]) == "Duration" {
                ctx.streams[idx].duration = i64::from(avio_rb32(io));
            } else if len == 4 && type_ == 3 {
                value = avio_rb32(io) as i32;
                let _ = value;
                // av_log(s, AV_LOG_DEBUG, "%s = %d\n", key, value)
            } else {
                // av_log(s, AV_LOG_DEBUG, "Skipping unsupported key: %s\n", key)
                avio_skip(io, i64::from(len));
            }
        }
    }

    if avio_r8(io) != 6 {
        return Err(AVERROR_INVALIDDATA);
    }
    avio_skip(io, 12);
    let seek_off = avio_rb64(io) as i64 + pos;
    avio_seek_abs(io, seek_off)?;
    if avio_r8(io) != 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    avio_skip(io, 8);

    ctx.format_name = "ivr".to_string();
    ctx.format_long_name = "IVR (Internet Video Recording)".to_string();
    Ok(())
}

/// Length of the NUL-terminated prefix of `buf` (for `strncmp`-style key
/// comparisons).
fn cstr_len(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b == 0).unwrap_or(buf.len())
}

/// `avio_seek(pb, offset, SEEK_SET)` returning an error on failure.
fn avio_seek_abs(io: &mut dyn AvioRead, offset: i64) -> Result<(), i32> {
    io.avio_seek(offset, 0)?;
    Ok(())
}

/// `ivr_read_packet` (rmdec.c).
fn ivr_read_packet(
    demux: &mut IvrDemuxer,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<AVPacket, i32> {
    let rm = &mut demux.rm;
    let mut opcode;

    if io.avio_eof() || rm.data_end != 0 {
        return Err(AVERROR_EOF);
    }

    let pos = io.avio_tell();

    loop {
        let mut pkt = AVPacket::default();
        if rm.audio_pkt_cnt != 0 {
            // If there are queued audio packet return them first
            let st_idx = rm.audio_stream_num as usize;
            let st = &mut ctx.streams[st_idx];
            let ast = &mut demux.ast[st_idx];
            let ret = ff_rm_retrieve_cache(rm, io, st, ast, &mut pkt);
            if ret < 0 {
                return Err(ret);
            }
        } else {
            if rm.remaining_len != 0 {
                avio_skip(io, i64::from(rm.remaining_len));
                rm.remaining_len = 0;
            }

            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }

            opcode = avio_r8(io);
            if opcode == 2 {
                let mut seq = 1i32;

                let pts = i64::from(avio_rb32(io));
                let index = avio_rb16(io) as i32;
                if index < 0 || index as usize >= ctx.streams.len() {
                    return Err(AVERROR_INVALIDDATA);
                }

                avio_skip(io, 4);
                let size = avio_rb32(io);
                avio_skip(io, 4);

                if size < 1 || size > (i32::MAX / 4) as u32 {
                    // av_log(s, AV_LOG_ERROR, "size %u is invalid\n")
                    return Err(AVERROR_INVALIDDATA);
                }

                let st_idx = index as usize;
                let st = &mut ctx.streams[st_idx];
                let ast = &mut demux.ast[st_idx];
                let ret = ff_rm_parse_packet(
                    rm,
                    io,
                    st,
                    ast,
                    size as i32,
                    &mut pkt,
                    &mut seq,
                    0,
                    pts,
                );
                if ret < -1 {
                    return Err(ret);
                } else if ret != 0 {
                    continue;
                }

                pkt.pos = pos;
                pkt.pts = pts;
                pkt.stream_index = index;
            } else if opcode == 7 {
                let p = avio_rb64(io);
                if p == 0 {
                    rm.data_end = 1;
                    return Err(AVERROR_EOF);
                }
            } else {
                // av_log(s, AV_LOG_ERROR, "Unsupported opcode=%d at %"PRIX64"\n")
                return Err(AVERROR_INVALIDDATA);
            }
        }
        return Ok(pkt);
    }
}

/// `ff_ivr_demuxer` (rmdec.c): the IVR (Internet Video Recording) demuxer.
#[derive(Debug, Default)]
pub struct IvrDemuxer {
    rm: RMDemuxContext,
    ast: Vec<RMStream>,
}

impl IvrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for IvrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        ivr_probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ivr"
    }

    fn long_name(&self) -> &'static str {
        "IVR (Internet Video Recording)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ivr_read_header(self, ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        ivr_read_packet(self, ctx, io)
    }

    fn read_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // rm_read_close
        for ast in &mut self.ast {
            ff_rm_free_rmstream(ast);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rm_probe_scores() {
        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(b".RMF");
        assert_eq!(probe_bytes(&hdr), AVPROBE_SCORE_MAX);
        hdr[3] = b'P';
        assert_eq!(probe_bytes(&hdr), AVPROBE_SCORE_MAX);
        hdr[..4].copy_from_slice(b".ra\xfd");
        assert_eq!(probe_bytes(&hdr), AVPROBE_SCORE_MAX);
        hdr[..4].copy_from_slice(b".RMX");
        assert_eq!(probe_bytes(&hdr), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn ivr_probe_scores() {
        let mut d = [0u8; 16];
        d[..7].copy_from_slice(b".R1M\x00\x01\x01");
        assert_eq!(ivr_probe_bytes(&d), AVPROBE_SCORE_MAX);
        d[..4].copy_from_slice(b".REC");
        assert_eq!(ivr_probe_bytes(&d), AVPROBE_SCORE_MAX);
        d[..4].copy_from_slice(b".REX");
        assert_eq!(ivr_probe_bytes(&d), 0);
    }

    #[test]
    fn deint_ids_match_c() {
        assert_eq!(DEINT_ID_GENR, mktag(b'g', b'e', b'n', b'r'));
        assert_eq!(DEINT_ID_INT0, mktag(b'I', b'n', b't', b'0'));
        assert_eq!(DEINT_ID_INT4, mktag(b'I', b'n', b't', b'4'));
        assert_eq!(DEINT_ID_SIPR, mktag(b's', b'i', b'p', b'r'));
        assert_eq!(DEINT_ID_VBRF, mktag(b'v', b'b', b'r', b'f'));
        assert_eq!(DEINT_ID_VBRS, mktag(b'v', b'b', b'r', b's'));
    }

    #[test]
    fn rmstream_default_curpic_num() {
        let ast = ff_rm_alloc_rmstream();
        assert_eq!(ast.curpic_num, -1);
        assert_eq!(ast.pkt.size(), 0);
    }

    #[test]
    fn avio_get_str_reads_nul_terminated() {
        let data = b"hello\x00world";
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut buf = [0u8; 16];
        let n = avio_get_str(&mut io, 10, &mut buf);
        assert_eq!(n, 6);
        assert_eq!(cstr(&buf), "hello");
        assert_eq!(io.avio_tell(), 6);
    }

    #[test]
    fn get_strl_skips_remainder() {
        let data = b"ab\x00cd";
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut buf = [0u8; 8];
        get_strl(&mut io, &mut buf, 5);
        assert_eq!(cstr(&buf), "ab");
        assert_eq!(io.avio_tell(), 5);
    }

    #[test]
    fn get_num_variable_length() {
        // n >= 0x4000: single u16, value n - 0x4000.
        let data = [0x7Fu8, 0xFF];
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        let mut len = 2i32;
        assert_eq!(get_num(&mut io, &mut len), 0x3FFF);
        assert_eq!(len, 0);
        // n < 0x4000: two u16, value (n << 16) | n1.
        let data = [0x00u8, 0x01, 0x00, 0x02];
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        let mut len = 4i32;
        assert_eq!(get_num(&mut io, &mut len), (1 << 16) | 2);
        assert_eq!(len, 0);
    }

    #[test]
    fn rm_sync_finds_packet() {
        // Build a minimal packet: u32be (len+12) = 14 -> len 2, stream 0,
        // timestamp 0, mlti 0, flags 2, then 2 payload bytes.
        let mut data = Vec::new();
        data.extend_from_slice(&14u32.to_be_bytes());
        data.extend_from_slice(&0u16.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.push(0);
        data.push(2);
        data.extend_from_slice(&[0xAA, 0xBB]);
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        let mut ctx = AVFormatContext::new("t");
        ctx.streams.push(AVStream::new(0));
        ctx.streams[0].id = 0;
        let mut rm = RMDemuxContext::default();
        let mut ts = AV_NOPTS_VALUE;
        let mut fl = 0;
        let mut si = -1;
        let mut pos = 0;
        let len = rm_sync(&mut ctx, &mut io, &mut rm, &mut ts, &mut fl, &mut si, &mut pos);
        assert_eq!(len, 2);
        assert_eq!(si, 0);
        assert_eq!(fl, 2);
        assert_eq!(ts, 0);
        assert_eq!(pos, 0); // tell - 3 at the first header byte
    }
}
