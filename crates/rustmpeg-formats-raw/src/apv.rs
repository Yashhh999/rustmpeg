use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APV, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, pkt_flag, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const APV_SIGNATURE: u32 = 0x6150_7631; // MKBETAG('a','P','v','1')

const APV_PBU_PRIMARY_FRAME: u8 = 1;
const APV_PBU_NON_PRIMARY_FRAME: u8 = 2;
const APV_PBU_PREVIEW_FRAME: u8 = 25;
const APV_PBU_ALPHA_FRAME: u8 = 27;
const APV_PBU_ACCESS_UNIT_INFORMATION: u8 = 65;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 { AVRational::new(n, d) } else { AVRational::new(0, 1) }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self { Self { data, pos: 0 } }
    fn remaining(&self) -> usize { self.data.len().saturating_sub(self.pos) }
    fn skip(&mut self, n: usize) -> Result<(), ()> {
        if self.remaining() < n { return Err(()); }
        self.pos += n;
        Ok(())
    }
    fn get_u8(&mut self) -> Result<u8, ()> {
        if self.remaining() < 1 { return Err(()); }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn get_be16(&mut self) -> Result<u16, ()> {
        if self.remaining() < 2 { return Err(()); }
        let v = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }
    fn get_be24(&mut self) -> Result<u32, ()> {
        if self.remaining() < 3 { return Err(()); }
        let v = ((self.data[self.pos] as u32) << 16)
            | ((self.data[self.pos + 1] as u32) << 8)
            | (self.data[self.pos + 2] as u32);
        self.pos += 3;
        Ok(v)
    }
    fn get_be32(&mut self) -> Result<u32, ()> {
        if self.remaining() < 4 { return Err(()); }
        let v = u32::from_be_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }
}

fn apv_extract_header_info(gbc: &mut ByteCursor<'_>) -> Result<(), i32> {
    let mut pbu_type = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    let _group_id = gbc.get_be16().map_err(|_| AVERROR_INVALIDDATA)?;
    let zero = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    if zero != 0 { return Err(AVERROR_INVALIDDATA); }

    if pbu_type == APV_PBU_ACCESS_UNIT_INFORMATION {
        let num_frames = gbc.get_be16().map_err(|_| AVERROR_INVALIDDATA)?;
        if num_frames < 1 { return Err(AVERROR_INVALIDDATA); }
        pbu_type = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
        if pbu_type != APV_PBU_PRIMARY_FRAME
            && pbu_type != APV_PBU_NON_PRIMARY_FRAME
            && !(pbu_type >= APV_PBU_PREVIEW_FRAME && pbu_type <= APV_PBU_ALPHA_FRAME)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        gbc.skip(2).map_err(|_| AVERROR_INVALIDDATA)?; // group_id
        let zero = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
        if zero != 0 { return Err(AVERROR_INVALIDDATA); }
    } else if pbu_type != APV_PBU_PRIMARY_FRAME {
        return Err(AVERROR_INVALIDDATA);
    }

    let _profile_idc = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    let _level_idc = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    let byte = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    let _band_idc = byte >> 3;
    let zero = byte & 7;
    if zero != 0 { return Err(AVERROR_INVALIDDATA); }

    let frame_width = gbc.get_be24().map_err(|_| AVERROR_INVALIDDATA)?;
    let frame_height = gbc.get_be24().map_err(|_| AVERROR_INVALIDDATA)?;
    if frame_width < 1 || frame_width > 65536 || frame_height < 1 || frame_height > 65536 {
        return Err(AVERROR_INVALIDDATA);
    }

    let byte = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    let bit_depth_minus8 = byte & 0xf;
    if bit_depth_minus8 > 8 { return Err(AVERROR_INVALIDDATA); }
    if bit_depth_minus8 % 2 != 0 {
        // Odd bit depths are technically valid but not useful here.
        return Err(AVERROR_INVALIDDATA);
    }

    // Ignore capture_time_distance.
    gbc.skip(1).map_err(|_| AVERROR_INVALIDDATA)?;
    let zero = gbc.get_u8().map_err(|_| AVERROR_INVALIDDATA)?;
    if zero != 0 { return Err(AVERROR_INVALIDDATA); }
    Ok(())
}

/// `apv_probe` (libavformat/apvdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 28 { return 0; }
    let mut gbc = ByteCursor::new(data);
    let Ok(au_size) = gbc.get_be32() else { return 0; };
    if au_size < 24 { return 0; }
    let Ok(signature) = gbc.get_be32() else { return 0; };
    if signature != APV_SIGNATURE { return 0; }
    let Ok(pbu_size) = gbc.get_be32() else { return 0; };
    if pbu_size < 16 { return 0; }
    if apv_extract_header_info(&mut gbc).is_err() { return 0; }
    100 // AVPROBE_SCORE_MAX
}

/// APV raw bitstream demuxer (`ff_apv_demuxer`).
#[derive(Debug)]
pub struct ApvDemuxer {
    pub framerate: AVRational,
}

impl Default for ApvDemuxer {
    fn default() -> Self { Self { framerate: AVRational::new(30, 1) } }
}

impl ApvDemuxer {
    #[must_use]
    pub fn new() -> Self { Self::default() }
}

impl InputFormat for ApvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 { probe_bytes(data) }
    fn name(&self) -> &'static str { "apv" }
    fn long_name(&self) -> &'static str { "APV raw bitstream" }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buffer = [0u8; 12];
        let size = io.avio_read(&mut buffer)?;
        if size < 12 {
            // seek back what we read then fail
            let _ = io.avio_seek(-(size as i64), 1 /* SEEK_CUR */);
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gbc = ByteCursor::new(&buffer);
        let au_size = gbc.get_be32().map_err(|_| AVERROR_INVALIDDATA)?;
        if au_size < 24 {
            let _ = io.avio_seek(-(size as i64), 1);
            return Err(AVERROR_INVALIDDATA);
        }
        let signature = gbc.get_be32().map_err(|_| AVERROR_INVALIDDATA)?;
        if signature != APV_SIGNATURE {
            let _ = io.avio_seek(-(size as i64), 1);
            return Err(AVERROR_INVALIDDATA);
        }
        let pbu_size = gbc.get_be32().map_err(|_| AVERROR_INVALIDDATA)?;
        if pbu_size < 16 {
            let _ = io.avio_seek(-(size as i64), 1);
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_APV;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(self.framerate.den, self.framerate.num);
        ctx.format_name = "apv".to_string();
        ctx.format_long_name = "APV raw bitstream".to_string();

        io.avio_seek(-(size as i64), 1 /* SEEK_CUR */)?;
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        // Read 4-byte AU size.
        let mut szbuf = [0u8; 4];
        let n = io.avio_read(&mut szbuf)?;
        if n == 0 { return Err(AVERROR_EOF); }
        if n < 4 { return Err(AVERROR_INVALIDDATA); }
        let au_size = u32::from_be_bytes(szbuf);
        if au_size == 0 {
            // Check EOF like ffmpeg: if avio_feof return EOF
            // We can't directly check feof; try reading 0 returns 0 already handled above.
            return Err(AVERROR_EOF);
        }
        if au_size < 24 || au_size > (1u32 << 26) {
            return Err(AVERROR_INVALIDDATA);
        }

        let pos = io.avio_tell() - 4;
        let mut data = vec![0u8; au_size as usize];
        let mut read_total: usize = 0;
        while read_total < data.len() {
            let r = io.avio_read(&mut data[read_total..])?;
            if r == 0 { return Err(AVERROR_INVALIDDATA); }
            read_total += r;
        }

        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let signature = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        if signature != APV_SIGNATURE {
            return Err(AVERROR_INVALIDDATA);
        }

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
    fn probe_rejects_small() { assert_eq!(probe_bytes(&[0u8; 10]), 0); }
}
