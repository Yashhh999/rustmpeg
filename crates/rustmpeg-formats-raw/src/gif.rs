use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_GIF, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, pkt_flag, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const GIF_PACKET_SIZE: usize = 1024;
const GIF_DEFAULT_DELAY: i32 = 10;
const GIF_MIN_DELAY: i32 = 2;

const GIF_TRAILER: u8 = 0x3B;
const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
const GIF_IMAGE_SEPARATOR: u8 = 0x2C;
const GIF_GCE_EXT_LABEL: u8 = 0xF9;
const GIF_APP_EXT_LABEL: u8 = 0xFF;
const GIF_COM_EXT_LABEL: u8 = 0xFE;

const GIF87A_SIG: &[u8; 6] = b"GIF87a";
const GIF89A_SIG: &[u8; 6] = b"GIF89a";
const NETSCAPE_EXT_STR: &str = "NETSCAPE2.0";

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 { AVRational::new(n, d) } else { AVRational::new(0, 1) }
}

fn avio_r8(io: &mut dyn AvioRead) -> Result<u8, i32> {
    let mut b = [0u8; 1];
    let n = io.avio_read(&mut b)?;
    if n == 0 { return Err(AVERROR_EOF); }
    Ok(b[0])
}

fn avio_rl16(io: &mut dyn AvioRead) -> Result<u16, i32> {
    let lo = avio_r8(io)? as u16;
    let hi = avio_r8(io)? as u16;
    Ok(lo | (hi << 8))
}

fn avio_skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    io.avio_seek(n, 1 /* SEEK_CUR */)?;
    Ok(())
}

fn gif_skip_subblocks(io: &mut dyn AvioRead) -> Result<(), i32> {
    loop {
        let sb_size = avio_r8(io)?;
        if sb_size == 0x00 {
            return Ok(());
        }
        avio_skip(io, i64::from(sb_size))?;
    }
}

fn resync(io: &mut dyn AvioRead) -> Result<(), i32> {
    // ffio_ensure_seekback(pb, 13) - we can't ensure, but try to read/seek back.
    let start = io.avio_tell();
    let mut buf = [0u8; 6];
    // We need to find GIF87a or GIF89a at current position.
    let n = io.avio_read(&mut buf)?;
    if n < 6 {
        return Err(AVERROR_EOF);
    }
    let mut matched = true;
    for i in 0..6 {
        if buf[i] != GIF87A_SIG[i] && buf[i] != GIF89A_SIG[i] {
            matched = false;
            break;
        }
    }
    if matched {
        // seek back to just after signature? C code: after resync() it reads width/height etc at pos after "GIF87a"
        // resync() in C ensures seekback of 13, then scans 6 bytes matching signature, leaves pb positioned after those 6 bytes.
        // We already read 6 bytes, so position is after signature. Good.
        let _ = start;
        return Ok(());
    }
    // fallback: try to scan forward for 'G','I','F'
    // restore and scan
    io.avio_seek(start, 0 /* SEEK_SET */)?;
    let mut window = [0u8; 6];
    let mut have: usize = 0;
    loop {
        let mut b = [0u8; 1];
        let n = io.avio_read(&mut b)?;
        if n <= 0 { return Err(AVERROR_EOF); }
        if have < 6 {
            window[have] = b[0];
            have += 1;
        } else {
            window.copy_within(1..6, 0);
            window[5] = b[0];
        }
        if have == 6 {
            let mut ok = true;
            for i in 0..6 {
                if window[i] != GIF87A_SIG[i] && window[i] != GIF89A_SIG[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Ok(());
            }
        }
    }
}

/// `gif_probe` (libavformat/gifdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 10 { return 0; }
    if &data[0..6] != GIF87A_SIG && &data[0..6] != GIF89A_SIG {
        return 0;
    }
    let width = u16::from_le_bytes([data[6], data[7]]);
    let height = u16::from_le_bytes([data[8], data[9]]);
    if width == 0 || height == 0 {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// CompuServe Graphics Interchange Format (GIF) demuxer (`ff_gif_demuxer`).
#[derive(Debug)]
pub struct GifDemuxer {
    pub min_delay: i32,
    pub max_delay: i32,
    pub default_delay: i32,
    pub ignore_loop: bool,
    total_iter: i32,
    iter_count: i32,
    width: u16,
    height: u16,
}

impl Default for GifDemuxer {
    fn default() -> Self {
        Self {
            min_delay: GIF_MIN_DELAY,
            max_delay: 65535,
            default_delay: GIF_DEFAULT_DELAY,
            ignore_loop: true,
            total_iter: 0,
            iter_count: 0,
            width: 0,
            height: 0,
        }
    }
}

impl GifDemuxer {
    #[must_use]
    pub fn new() -> Self { Self::default() }
}

impl InputFormat for GifDemuxer {
    fn probe(&self, data: &[u8]) -> i32 { probe_bytes(data) }
    fn name(&self) -> &'static str { "gif" }
    fn long_name(&self) -> &'static str { "CompuServe Graphics Interchange Format (GIF)" }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        resync(io)?;
        let pos = io.avio_tell();
        let width = avio_rl16(io)?;
        let height = avio_rl16(io)?;
        let flags = avio_r8(io)?;
        let _bgcolor = avio_r8(io)?;
        let n = avio_r8(io)?;

        if width == 0 || height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = width;
        self.height = height;

        let mut nb_frames: i64 = 0;
        let mut duration: i64 = 0;
        let mut total_iter: i32 = 0;

        // Try to scan for frames/metadata if seekable. We attempt and if seek fails, skip.
        let scan_ok = (|| -> Result<(), i32> {
            if (flags & 0x80) != 0 {
                let gct_size = 3i64 * (1i64 << ((flags & 0x07) + 1));
                avio_skip(io, gct_size)?;
            }

            loop {
                let ty = avio_r8(io)?;
                if ty == GIF_TRAILER { break; }
                // EOF heuristic: avio_r8 returns 0 on EOF but 0 is also possible; check position advance?
                // We'll also break if we can't make progress; but GIF_TRAILER is 0x3B.
                // The C code checks avio_feof(pb) after read.
                // We approximate: if ty == 0 and subsequent reads also fail/0 in bad way it's risky.
                // Instead, rely on structure.
                if ty == GIF_EXTENSION_INTRODUCER {
                    let subtype = avio_r8(io)?;
                    if subtype == GIF_COM_EXT_LABEL {
                        // comment extension: skip subblocks
                        gif_skip_subblocks(io)?;
                    } else if subtype == GIF_GCE_EXT_LABEL {
                        let block_size = avio_r8(io)?;
                        if block_size == 4 {
                            let _packed = avio_r8(io)?;
                            let delay = avio_rl16(io)? as i32;
                            let delay = if delay != 0 { delay } else { self.default_delay };
                            duration += i64::from(delay);
                            let _transp = avio_r8(io)?;
                        } else {
                            avio_skip(io, i64::from(block_size))?;
                        }
                        gif_skip_subblocks(io)?;
                    } else if subtype == GIF_APP_EXT_LABEL {
                        let sb_size = avio_r8(io)? as usize;
                        let mut data = vec![0u8; sb_size];
                        if sb_size > 0 {
                            let r = io.avio_read(&mut data)?;
                            if r != sb_size { break; }
                        } else {
                            break;
                        }
                        if sb_size == NETSCAPE_EXT_STR.len() && &data[..sb_size] == NETSCAPE_EXT_STR.as_bytes() {
                            let sb_size2 = avio_r8(io)? as usize;
                            let mut data2 = vec![0u8; sb_size2];
                            if sb_size2 > 0 {
                                let r = io.avio_read(&mut data2)?;
                                if r != sb_size2 { break; }
                            } else {
                                break;
                            }
                            if sb_size2 == 3 && data2[0] == 1 {
                                total_iter = i32::from(u16::from_le_bytes([data2[1], data2[2]]));
                                if total_iter == 0 { total_iter = -1; }
                            }
                        }
                        gif_skip_subblocks(io)?;
                    } else {
                        gif_skip_subblocks(io)?;
                    }
                } else if ty == GIF_IMAGE_SEPARATOR {
                    // left,top,width,height
                    let _l = avio_rl16(io)?;
                    let _t = avio_rl16(io)?;
                    let _w = avio_rl16(io)?;
                    let _h = avio_rl16(io)?;
                    let lflags = avio_r8(io)?;
                    if (lflags & 0x80) != 0 {
                        let lct_size = 3i64 * (1i64 << ((lflags & 0x07) + 1));
                        avio_skip(io, lct_size)?;
                    }
                    let _lzw_min = avio_r8(io)?;
                    gif_skip_subblocks(io)?;
                    nb_frames += 1;
                } else if ty == 0x00 {
                    // padding / possible EOF-ish read; try to continue but avoid infinite loop
                    // check if tell doesn't advance - can't easily; just continue
                    // A stray 0 can appear; but better break to be safe.
                    // Actually GIF blocks shouldn't produce 0 here except EOF mapped by avio_r8.
                    // We'll break.
                    break;
                } else {
                    break;
                }
            }
            Ok(())
        })();

        let _ = scan_ok;
        self.total_iter = total_iter;

        // jump to start because gif decoder needs header data too
        // C: avio_seek(pb, pos - 6, SEEK_SET)  (pos was after resync/signature, so pos-6 is start of "GIF...")
        let seek_back = pos - 6;
        io.avio_seek(seek_back, 0 /* SEEK_SET */)?;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_GIF;
        st.codecpar.width = i32::from(width);
        st.codecpar.height = i32::from(height);
        // timebase 1/100
        st.time_base = set_pts_info(1, 100);
        if nb_frames > 1 && duration > 0 {
            let (nr, dr, _ex) = av_reduce(100, duration / nb_frames, i64::from(i32::MAX));
            if nr > 0 && dr > 0 {
                st.avg_frame_rate = AVRational::new(nr as i32, dr as i32);
            }
        } else if duration > 0 {
            st.avg_frame_rate = AVRational::new(100, duration as i32);
        }
        st.start_time = 0;
        st.duration = duration;
        st.nb_frames = nb_frames;
        if n != 0 {
            st.codecpar.sample_aspect_ratio = AVRational::new(i32::from(n) + 15, 64);
        }

        ctx.format_name = "gif".to_string();
        ctx.format_long_name = "CompuServe Graphics Interchange Format (GIF)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        // Looping support (seekable only) - we try seek; if it fails, ignore.
        // C checks avio_feof(pb) - we emulate by trying a read.
        // Simplified: try to read; if EOF and looping enabled, seek to 0 and retry.
        let pos = io.avio_tell();
        let mut data = vec![0u8; GIF_PACKET_SIZE];
        let mut n = io.avio_read(&mut data)?;
        if n <= 0 {
            if !self.ignore_loop && (self.total_iter < 0 || (self.iter_count + 1 < self.total_iter)) {
                if self.total_iter >= 0 {
                    self.iter_count += 1;
                }
                io.avio_seek(0, 0 /* SEEK_SET */)?;
                n = io.avio_read(&mut data)?;
                if n == 0 { return Err(AVERROR_EOF); }
            } else {
                return Err(AVERROR_EOF);
            }
        }
        data.truncate(n as usize);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.flags = pkt_flag::KEY;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_rejects_empty() { assert_eq!(probe_bytes(&[]), 0); }
    #[test]
    fn probe_accepts_gif89a() {
        let mut buf = b"GIF89a".to_vec();
        buf.extend_from_slice(&10u16.to_le_bytes());
        buf.extend_from_slice(&10u16.to_le_bytes());
        assert_eq!(probe_bytes(&buf), 100);
    }
}
