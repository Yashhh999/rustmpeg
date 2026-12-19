//! `libavformat/pcm.c` -- PCM common functions (FFmpeg release/9.1).
//!
//! Ported literally: [`ff_pcm_default_packet_size`], [`ff_pcm_read_packet`]
//! and [`ff_pcm_read_seek`] (the three functions of the file).
//!
//! `ff_pcm_read_seek` is the `read_seek` callback of the AIFF demuxer
//! (`aiffdec.c`: `.read_seek = ff_pcm_read_seek`).
//!
//! # Documented adaptations
//!
//! * `ff_pcm_read_seek()` upstream reads `ffformatcontext(s)->data_offset`
//!   and stores the result in `ffstream(st)->cur_dts`. The local
//!   `AVFormatContext` / `AVStream` have neither field, so `data_offset` is an
//!   explicit argument and the recomputed `cur_dts` is returned.
//! * `av_get_packet()` lives in `libavformat/utils.c`, outside this crate;
//!   [`ff_pcm_read_packet`] performs the same buffered read (a short read
//!   keeps the bytes read and marks the packet corrupt, an immediate EOF is
//!   `AVERROR_EOF`).
//! * `AVSEEK_FLAG_BACKWARD` is a plain `flags` argument, exactly like C.

use rustmpeg_codec_core::avcodec::av_get_bits_per_sample;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{
    AVERROR_EOF, AVPacket, AvRounding, av_clip, av_clip64, av_log2, av_rescale, av_rescale_rnd,
    pkt_flag,
};

/// `PCM_DEMUX_TARGET_FPS`.
pub const PCM_DEMUX_TARGET_FPS: i64 = 10;

/// `AVSEEK_FLAG_BACKWARD` (`libavformat/avio.h`).
pub const AVSEEK_FLAG_BACKWARD: i32 = 1;

/// `ff_pcm_default_packet_size()`: ideal packet size for a PCM codec.
#[must_use]
pub fn ff_pcm_default_packet_size(par: &AVCodecParameters) -> i32 {
    if par.block_align <= 0 {
        return -22; // AVERROR(EINVAL)
    }

    let max_samples = i32::MAX / par.block_align;
    let bits_per_sample = av_get_bits_per_sample(par.codec_id);
    let mut bitrate: i64 = par.bit_rate;

    // Don't trust the codecpar bitrate if we can calculate it ourselves.
    if bits_per_sample > 0 && par.sample_rate > 0 && par.ch_layout.nb_channels > 0 {
        if i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels)
            < i64::MAX / i64::from(bits_per_sample)
        {
            bitrate = i64::from(bits_per_sample)
                * i64::from(par.sample_rate)
                * i64::from(par.ch_layout.nb_channels);
        }
    }

    let nb_samples: i32 = if bitrate > 0 {
        let n = av_clip64(
            bitrate / 8 / PCM_DEMUX_TARGET_FPS / i64::from(par.block_align),
            1,
            i64::from(max_samples),
        ) as i32;
        1 << av_log2(n as u32)
    } else {
        // Fallback to a size based method for a non-pcm codec with unknown bitrate.
        av_clip(4096 / par.block_align, 1, max_samples)
    };

    par.block_align.wrapping_mul(nb_samples)
}

/// `ff_pcm_read_packet()`: read one default-sized PCM packet.
///
/// Returns the number of bytes read (or a negative error), like the C
/// function's `av_get_packet()` return value.
pub fn ff_pcm_read_packet(ctx: &AVFormatContext, io: &mut dyn AvioRead, pkt: &mut AVPacket) -> i32 {
    let Some(st) = ctx.streams.first() else {
        return -22;
    };
    let size = ff_pcm_default_packet_size(&st.codecpar);
    if size < 0 {
        return size;
    }

    // av_get_packet() / append_packet_chunked(): read up to `size` bytes;
    // a short read keeps the data and marks the packet corrupt, no data at
    // all unrefs the packet and returns the error.
    let pos = io.avio_tell();
    let mut data: Vec<u8> = Vec::with_capacity(size as usize);
    let mut remaining = size;
    let mut err: i32 = 0;
    while remaining > 0 {
        let prev = data.len();
        data.resize(prev + remaining as usize, 0);
        match io.avio_read(&mut data[prev..]) {
            Ok(0) => {
                data.truncate(prev);
                err = AVERROR_EOF;
                break;
            }
            Ok(n) => {
                data.truncate(prev + n);
                remaining -= n as i32;
            }
            Err(e) => {
                data.truncate(prev);
                err = e;
                break;
            }
        }
    }
    let ret = if data.is_empty() {
        *pkt = AVPacket::new(&[]);
        err
    } else {
        *pkt = AVPacket::new(&data);
        pkt.pos = pos;
        if remaining > 0 {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        data.len() as i32
    };
    pkt.flags &= !pkt_flag::CORRUPT;
    pkt.stream_index = 0;
    ret
}

/// `ff_pcm_read_seek()`: seek to `timestamp` (stream time base) in a PCM
/// stream, block-aligning the byte position.
///
/// `data_offset` is the C `ffformatcontext(s)->data_offset`; the returned
/// `i64` is the C `ffstream(st)->cur_dts` value. Returns `Err(-1)` where the C
/// function returns `-1`, and the `avio_seek()` error otherwise.
pub fn ff_pcm_read_seek(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    _stream_index: i32,
    mut timestamp: i64,
    flags: i32,
    data_offset: i64,
) -> Result<i64, i32> {
    let Some(st) = ctx.streams.first() else {
        return Err(-1);
    };

    let block_align: i32 = if st.codecpar.block_align != 0 {
        st.codecpar.block_align
    } else {
        av_get_bits_per_sample(st.codecpar.codec_id).wrapping_mul(st.codecpar.ch_layout.nb_channels)
            >> 3
    };
    let byte_rate: i64 = if st.codecpar.bit_rate != 0 {
        st.codecpar.bit_rate >> 3
    } else {
        i64::from(block_align) * i64::from(st.codecpar.sample_rate)
    };
    let tb_num = i64::from(st.time_base.num);
    let tb_den = i64::from(st.time_base.den);

    if block_align <= 0 || byte_rate <= 0 || timestamp.max(tb_num) > i64::MAX / byte_rate {
        return Err(-1);
    }
    if timestamp < 0 {
        timestamp = 0;
    }

    // Compute the position by aligning it to block_align.
    let rnd = if flags & AVSEEK_FLAG_BACKWARD != 0 {
        AvRounding::Down
    } else {
        AvRounding::Up
    };
    let mut pos = av_rescale_rnd(
        timestamp.wrapping_mul(byte_rate),
        tb_num,
        tb_den.wrapping_mul(i64::from(block_align)),
        rnd,
    );

    if pos > (i64::MAX - data_offset.max(0)) / i64::from(block_align) {
        return Err(-1);
    }
    pos = pos.wrapping_mul(i64::from(block_align));

    // Recompute exact position.
    let cur_dts = av_rescale(pos, tb_den, byte_rate.wrapping_mul(tb_num));
    io.avio_seek(pos.wrapping_add(data_offset), 0)?;
    Ok(cur_dts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVRational;

    fn pcm_stream() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.aiff");
        let st = ctx.new_stream();
        st.codecpar.codec_type = 1; // AVMEDIA_TYPE_AUDIO
        st.codecpar.codec_id = AV_CODEC_ID_PCM_S16BE;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout {
            mask: 0x1,
            nb_channels: 1,
        };
        st.codecpar.block_align = 2;
        st.codecpar.bits_per_coded_sample = 16;
        st.codecpar.bit_rate = 128000;
        st.time_base = AVRational::new(1, 8000);
        ctx
    }

    #[test]
    fn default_packet_size_pcm() {
        let ctx = pcm_stream();
        // bitrate = 16*8000*1 = 128000 -> 128000/8/10/2 = 800 -> 1<<av_log2(800)=512 -> 1024
        assert_eq!(ff_pcm_default_packet_size(&ctx.streams[0].codecpar), 1024);

        let mut par = ctx.streams[0].codecpar.clone();
        par.block_align = 0;
        assert_eq!(ff_pcm_default_packet_size(&par), -22);

        // Unknown bitrate falls back to the size based method: 4096/4 = 1024.
        par = ctx.streams[0].codecpar.clone();
        par.block_align = 4;
        par.codec_id = AV_CODEC_ID_ADPCM_IMA_QT; // bits_per_sample 4 -> bitrate recomputed
        // 4*8000*1 = 32000 bitrate -> 32000/8/10/4 = 100 -> 1<<6 = 64 -> 256
        assert_eq!(ff_pcm_default_packet_size(&par), 256);

        par.codec_id = AV_CODEC_ID_NONE; // bits_per_sample 0 -> keep bit_rate 128000
        par.bit_rate = 0; // then the fallback: av_clip(4096/4, 1, max) = 1024
        assert_eq!(ff_pcm_default_packet_size(&par), 4096);
    }

    #[test]
    fn read_packet_short_and_eof() {
        let ctx = pcm_stream();
        // 6 bytes available, default packet size 1024: short read, corrupt
        // flag is cleared again by ff_pcm_read_packet.
        let mut io = MemoryIo::from_slice(&[0u8; 6]);
        let mut pkt = AVPacket::default();
        assert_eq!(ff_pcm_read_packet(&ctx, &mut io, &mut pkt), 6);
        assert_eq!(pkt.data(), &[0u8; 6]);
        assert_eq!(pkt.flags & pkt_flag::CORRUPT, 0);
        assert_eq!(pkt.stream_index, 0);
        // EOF
        let mut pkt2 = AVPacket::default();
        assert_eq!(ff_pcm_read_packet(&ctx, &mut io, &mut pkt2), AVERROR_EOF);
    }

    #[test]
    fn read_seek_rounds_to_blocks() {
        let mut ctx = pcm_stream();
        let data_offset = 100i64;
        let payload = vec![0u8; 800];
        let mut io = MemoryIo::from_slice(&payload);
        // timestamp 0 -> byte 0
        assert_eq!(
            ff_pcm_read_seek(&mut ctx, &mut io, 0, 0, 0, data_offset),
            Ok(0)
        );
        assert_eq!(io.avio_tell(), data_offset);
        // timestamp 1364 -> 1364 samples * 2 bytes = 2728 bytes
        assert_eq!(
            ff_pcm_read_seek(&mut ctx, &mut io, 0, 1364, 0, data_offset),
            Ok(1364)
        );
        assert_eq!(io.avio_tell(), data_offset + 2728);
        // timestamp 1 is exactly one block (block_align 2 = one sample frame)
        assert_eq!(
            ff_pcm_read_seek(&mut ctx, &mut io, 0, 1, 0, data_offset),
            Ok(1)
        );
        assert_eq!(io.avio_tell(), data_offset + 2);
        // AVSEEK_FLAG_BACKWARD selects AV_ROUND_DOWN (here the position is exact)
        assert_eq!(
            ff_pcm_read_seek(&mut ctx, &mut io, 0, 1, AVSEEK_FLAG_BACKWARD, data_offset),
            Ok(1)
        );
        assert_eq!(io.avio_tell(), data_offset + 2);
        // negative timestamp is clamped to 0
        assert_eq!(
            ff_pcm_read_seek(&mut ctx, &mut io, 0, -5, 0, data_offset),
            Ok(0)
        );
        // invalid stream (no streams)
        let mut empty = AVFormatContext::new("e");
        assert_eq!(ff_pcm_read_seek(&mut empty, &mut io, 0, 1, 0, 0), Err(-1));
    }

    #[test]
    fn read_seek_block_duration() {
        // ADPCM-like: block_align 8, block_duration 64 -> bit_rate 64000 at 8 kHz.
        let mut ctx = AVFormatContext::new("t.aifc");
        let st = ctx.new_stream();
        st.codecpar.codec_type = 1;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_QT;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout {
            mask: 0x1,
            nb_channels: 1,
        };
        st.codecpar.block_align = 8;
        st.codecpar.bit_rate = 8000; // 8000 Hz * 8 bytes * 8 bits / 64 samples
        st.time_base = AVRational::new(1, 8000);
        let mut io = MemoryIo::from_slice(&vec![0u8; 800]);
        // one packet (64 samples) -> 8 bytes
        assert_eq!(ff_pcm_read_seek(&mut ctx, &mut io, 0, 64, 0, 0), Ok(64));
        assert_eq!(io.avio_tell(), 8);
        // 1 sample rounds UP to the next block; cur_dts is the block start.
        assert_eq!(ff_pcm_read_seek(&mut ctx, &mut io, 0, 1, 0, 0), Ok(64));
        assert_eq!(io.avio_tell(), 8);
        // ... and DOWN with AVSEEK_FLAG_BACKWARD (0 blocks).
        assert_eq!(
            ff_pcm_read_seek(&mut ctx, &mut io, 0, 1, AVSEEK_FLAG_BACKWARD, 0),
            Ok(0)
        );
        assert_eq!(io.avio_tell(), 0);
    }
}
