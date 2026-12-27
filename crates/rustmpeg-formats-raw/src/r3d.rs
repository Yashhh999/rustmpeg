//! REDCODE R3D demuxer - port of `libavformat/r3d.c` (`ff_r3d_demuxer`),
//! FFmpeg release/9.1.
//!
//! R3D is an atom container. The first atom must be `RED1` (video header:
//! timescale, width/height, frame rate, audio channel count, 257-byte filename
//! metadata). When the file is seekable the demuxer also reads the trailing
//! `REOB`/`REOF`/`REOS` atom to locate the `RDVO` video-offset table and derive
//! `st->duration` from it.
//!
//! Media atoms are `REDV` (video, JPEG 2000) and `REDA` (audio, PCM S32BE).
//! The audio stream is created lazily on the first `REDA` atom (upstream sets
//! `AVFMTCTX_NOHEADER` when `audio_channels != 0`); its sample rate lives in
//! each audio atom header. Unknown atoms are skipped. At EOF the demuxer
//! returns `-1` (not `AVERROR_EOF`), matching upstream.
//!
//! The `RDVO` index entries themselves are not stored (the local `AVStream` has
//! no index table); only the duration they imply is exposed.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_JPEG2000, AV_CODEC_ID_PCM_S32BE, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::error::mktag;
use rustmpeg_util::{
    av_reduce, av_rescale, av_rescale_q, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVDISCARD_ALL` (avformat.h).
const AVDISCARD_ALL: i32 = 48;

/// Atom tags (MKTAG little-endian packing).
const RED1: u32 = mktag(b'R', b'E', b'D', b'1') as u32;
const REDV: u32 = mktag(b'R', b'E', b'D', b'V') as u32;
const REDA: u32 = mktag(b'R', b'E', b'D', b'A') as u32;
const RDVO: u32 = mktag(b'R', b'D', b'V', b'O') as u32;
const REOB: u32 = mktag(b'R', b'E', b'O', b'B') as u32;
const REOF: u32 = mktag(b'R', b'E', b'O', b'F') as u32;
const REOS: u32 = mktag(b'R', b'E', b'O', b'S') as u32;

/// `Atom` (r3d.c).
#[derive(Debug, Clone, Copy)]
struct Atom {
    size: u32,
    tag: u32,
    offset: i64,
}

/// `avio_r8` (returns 0 on a short read).
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 24) | (avio_r8(io) << 16) | (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    avio_r8(io) | (avio_r8(io) << 8) | (avio_r8(io) << 16) | (avio_r8(io) << 24)
}

/// `avio_skip` (SEEK_CUR).
fn avio_skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    io.avio_seek(n, 1)?;
    Ok(())
}

/// `avpriv_set_pts_info` reduced form.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `read_atom` (r3d.c): returns the atom or -1 when size < 8.
fn read_atom(io: &mut dyn AvioRead) -> Result<Atom, i32> {
    let offset = io.avio_tell();
    let size = avio_rb32(io);
    if size < 8 {
        return Err(-1);
    }
    let tag = avio_rl32(io);
    Ok(Atom { size, tag, offset })
}

/// `r3d_probe` (libavformat/r3d.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= 8 && u32::from_le_bytes([data[4], data[5], data[6], data[7]]) == RED1 {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// REDCODE R3D demuxer (`ff_r3d_demuxer`).
#[derive(Debug, Default)]
pub struct R3dDemuxer {
    video_offsets_count: u32,
    rdvo_offset: u32,
    audio_channels: i32,
}

impl R3dDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `r3d_read_red1` (r3d.c).
    fn read_red1(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_JPEG2000;

        let _major = avio_r8(io);
        let _minor = avio_r8(io);
        let _unknown1 = avio_rb16(io);

        let timescale = avio_rb32(io);
        set_pts_info(st, 1, timescale);

        let _filenum = avio_rb32(io);
        avio_skip(io, 32)?;

        st.codecpar.width = avio_rb32(io) as i32;
        st.codecpar.height = avio_rb32(io) as i32;

        let _unknown2 = avio_rb16(io);

        let fr_num = avio_rb16(io);
        let fr_den = avio_rb16(io);
        if fr_num > 0 && fr_den > 0 {
            st.avg_frame_rate = AVRational::new(fr_num as i32, fr_den as i32);
        }

        self.audio_channels = avio_r8(io) as i32;

        let mut filename = [0u8; 257];
        let ret = io.avio_read(&mut filename)?;
        if ret < 257 {
            return Err(if ret < 0 { ret as i32 } else { AVERROR_EOF });
        }
        // filename[257] = 0; the value is the C string up to the first NUL.
        let end = filename.iter().position(|&b| b == 0).unwrap_or(257);
        let name = String::from_utf8_lossy(&filename[..end]).into_owned();
        st.metadata.push(("filename".to_string(), name));

        Ok(())
    }

    /// `r3d_read_rdvo` (r3d.c): derive the duration from the video-offset count.
    fn read_rdvo(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, atom: &Atom) -> Result<(), i32> {
        self.video_offsets_count = (atom.size - 8) / 4;
        let fr_num = ctx.streams[0].avg_frame_rate.num;
        let fr_den = ctx.streams[0].avg_frame_rate.den;
        let tb = ctx.streams[0].time_base;

        let mut count = self.video_offsets_count;
        for i in 0..self.video_offsets_count {
            let video_offset = avio_rb32(io);
            if video_offset == 0 {
                count = i;
                break;
            }
            // av_add_index_entry(st, video_offset, av_rescale_q(i, av_inv_q(fr), tb), 0, 0, KEYFRAME)
            // The index itself is not stored locally; only the count matters.
            let _ = video_offset;
        }
        self.video_offsets_count = count;

        if fr_num != 0 {
            let inv_fr = AVRational::new(fr_den, fr_num);
            let dur = av_rescale_q(i64::from(count), inv_fr, tb);
            ctx.streams[0].duration = dur;
        }
        Ok(())
    }

    /// `r3d_read_reos` (r3d.c).
    fn read_reos(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.rdvo_offset = avio_rb32(io);
        let _rdvs = avio_rb32(io);
        let _rdao = avio_rb32(io);
        let _rdas = avio_rb32(io);
        let _num_video = avio_rb32(io);
        let _num_audio = avio_rb32(io);
        avio_skip(io, 6 * 4)?;
        Ok(())
    }

    /// `r3d_read_redv` (r3d.c).
    fn read_redv(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, atom: &Atom) -> Result<AVPacket, i32> {
        let fr_num = ctx.streams[0].avg_frame_rate.num;
        let tb_den = ctx.streams[0].time_base.den;
        let fr_den = ctx.streams[0].avg_frame_rate.den;

        let pos = io.avio_tell();
        let dts = avio_rb32(io);
        let _frame_num = avio_rb32(io);
        let _major = avio_r8(io);
        let _minor = avio_r8(io);
        let unknown = avio_rb16(io);
        if unknown > 4 {
            let _ = avio_rb16(io);
            let _ = avio_rb16(io);
            let _width = avio_rb32(io);
            let _height = avio_rb32(io);
            let _meta_len = avio_rb32(io);
        }
        let consumed = io.avio_tell() - pos;
        let tmp = i64::from(atom.size) - 8 - consumed;
        if tmp < 0 {
            return Err(-1);
        }
        let mut pkt = av_get_packet(io, tmp as i32)?;
        pkt.stream_index = 0;
        pkt.dts = i64::from(dts);
        if fr_num != 0 {
            pkt.duration = (u64::from(tb_den as u32) * u64::from(fr_den as u32) / u64::from(fr_num as u32)) as i64;
        }
        Ok(pkt)
    }

    /// `r3d_read_reda` (r3d.c).
    fn read_reda(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, atom: &Atom) -> Result<AVPacket, i32> {
        if ctx.streams.len() < 2 {
            let video_tb_den = ctx.streams[0].time_base.den;
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S32BE;
            st.codecpar.ch_layout.nb_channels = self.audio_channels;
            set_pts_info(st, 1, video_tb_den as u32);
        }

        let pos = io.avio_tell();
        let dts = avio_rb32(io);
        let sample_rate = avio_rb32(io) as i32;
        if sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.streams[1].codecpar.sample_rate = sample_rate;
        let samples = avio_rb32(io) as i32;
        let _packet_num = avio_rb32(io);
        let _unknown = avio_rb16(io);
        let _major = avio_r8(io);
        let _minor = avio_r8(io);
        let _unknown2 = avio_rb32(io);

        let consumed = io.avio_tell() - pos;
        let size = i64::from(atom.size) - 8 - consumed;
        if size < 0 {
            return Err(-1);
        }
        let mut pkt = av_get_packet(io, size as i32)?;
        pkt.stream_index = 1;
        pkt.dts = i64::from(dts);

        let tb_den = ctx.streams[1].time_base.den;
        if sample_rate != 0 && samples > 0 {
            pkt.duration = av_rescale(i64::from(samples), i64::from(tb_den), i64::from(sample_rate));
        }
        Ok(pkt)
    }
}

impl InputFormat for R3dDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "r3d"
    }

    fn long_name(&self) -> &'static str {
        "REDCODE R3D"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let atom = match read_atom(io) {
            Ok(a) => a,
            Err(_) => {
                // av_log("error reading atom"); return -1
                return Err(-1);
            }
        };
        if atom.tag != RED1 {
            // av_log("could not find 'red1' atom"); return -1
            return Err(-1);
        }
        self.read_red1(ctx, io)?;

        let data_offset = io.avio_tell();
        // if (!(pb->seekable & AVIO_SEEKABLE_NORMAL)) return 0;
        if io.avio_seek(0, 1 /* SEEK_CUR */).is_err() {
            return Ok(());
        }

        // find REOB/REOF/REOS to load the index
        let file_size = io.avio_size();
        let _ = io.avio_seek(file_size - 48 - 8, 0 /* SEEK_SET */);
        let end_atom = read_atom(io).ok();
        let end_tag = end_atom.map_or(RED1, |a| a.tag);
        if end_tag == REOB || end_tag == REOF || end_tag == REOS {
            if end_atom.is_some() {
                self.read_reos(io)?;
                if self.rdvo_offset != 0 {
                    let _ = io.avio_seek(i64::from(self.rdvo_offset), 0);
                    if let Ok(a2) = read_atom(io) {
                        if a2.tag == RDVO {
                            self.read_rdvo(ctx, io, &a2)?;
                        }
                    }
                }
            }
        }

        let _ = io.avio_seek(data_offset, 0);
        ctx.format_name = "r3d".to_string();
        ctx.format_long_name = "REDCODE R3D".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        loop {
            let atom = match read_atom(io) {
                Ok(a) => a,
                Err(_) => return Err(-1),
            };
            match atom.tag {
                REDV => {
                    if ctx.streams[0].discard == AVDISCARD_ALL {
                        avio_skip(io, i64::from(atom.size) - 8)?;
                        continue;
                    }
                    return self.read_redv(ctx, io, &atom);
                }
                REDA => {
                    if self.audio_channels == 0 {
                        return Err(-1);
                    }
                    if ctx.streams.len() >= 2 && ctx.streams[1].discard == AVDISCARD_ALL {
                        avio_skip(io, i64::from(atom.size) - 8)?;
                        continue;
                    }
                    return self.read_reda(ctx, io, &atom);
                }
                _ => {
                    avio_skip(io, i64::from(atom.size) - 8)?;
                    continue;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_empty() {
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_accepts_red1() {
        let mut data = [0u8; 16];
        data[4..8].copy_from_slice(&RED1.to_le_bytes());
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn probe_rejects_other_tag() {
        let mut data = [0u8; 16];
        data[4..8].copy_from_slice(&REDV.to_le_bytes());
        assert_eq!(probe_bytes(&data), 0);
    }
}
