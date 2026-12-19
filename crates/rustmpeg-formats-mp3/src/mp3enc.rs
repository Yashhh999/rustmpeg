//! MP3 muxer - literal port of `libavformat/mp3enc.c` (upstream release/9.1).
//!
//! The C muxer streams audio packets as they arrive and patches the Xing
//! header in place at trailer time, which needs a seekable output. The local
//! [`AvioWrite`] trait has no seek, so this port buffers the audio packets and
//! emits the final byte stream - `ID3v2` tag, Xing/Info frame, audio, `ID3v1`
//! tag - in order at trailer time. For a seekable output the produced bytes
//! are identical to the C muxer's; the [`Mp3Muxer::write_xing`] field stands
//! in for both the `write_xing` option and the `AVIO_SEEKABLE_NORMAL` check
//! (a non-seekable output, where upstream skips the Xing header, sets it to
//! `false`).

use rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_format_core::replaygain::AVReplayGain;
use rustmpeg_util::opt::{AV_DICT_DEDUP, AV_DICT_MULTIKEY, av_dict_set};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVPacket, AvCrcId, av_crc, av_crc_get_table, av_rescale,
};

use crate::id3v2::{
    ID3V1_TAG_SIZE, ID3V2_DEFAULT_MAGIC, ID3V2_MIME_TAGS, Metadata, id3v1_create_tag,
};
use crate::id3v2enc::{Id3v2ChapterInput, Id3v2Writer};
use crate::{BITRATE_TAB, FREQ_TAB, Hdr, parse_header, rb32};

/// `XING_NUM_BAGS`.
const XING_NUM_BAGS: usize = 400;
/// `XING_TOC_SIZE`.
const XING_TOC_SIZE: usize = 100;
/// Size of the XING/LAME data, starting from the Xing tag (`XING_SIZE`).
const XING_SIZE: usize = 156;

/// `MPA_MONO` / `MPA_STEREO` (mpegaudio.h).
const MPA_MONO: i32 = 3;
const MPA_STEREO: i32 = 0;

fn w8(pb: &mut Vec<u8>, v: u32) {
    pb.push(v as u8);
}

fn wb16(pb: &mut Vec<u8>, v: u32) {
    w8(pb, v >> 8);
    w8(pb, v);
}

fn wb32(pb: &mut Vec<u8>, v: u32) {
    w8(pb, v >> 24);
    w8(pb, v >> 16);
    w8(pb, v >> 8);
    w8(pb, v);
}

fn wb32_at(pb: &mut [u8], off: usize, v: u32) {
    let b = v.to_be_bytes();
    pb[off..off + 4].copy_from_slice(&b);
}

fn wb16_at(pb: &mut [u8], off: usize, v: u16) {
    let b = v.to_be_bytes();
    pb[off..off + 2].copy_from_slice(&b);
}

/// `xing_offtbl[lsf == 1][nb_channels == 1]`.
fn xing_off(lsf: i32, mono: bool) -> usize {
    match (lsf == 1, mono) {
        (false, false) => 32,
        (false, true) => 17,
        (true, false) => 17,
        (true, true) => 9,
    }
}

/// `AVFormatContext.metadata` as the crate's dictionary analogue.
fn metadata_from_ctx(ctx: &AVFormatContext) -> Metadata {
    ctx.metadata
        .as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

fn metadata_to_ctx(ctx: &mut AVFormatContext, md: &Metadata) {
    if md.is_empty() {
        ctx.metadata = None;
        return;
    }
    let mut dict = None;
    for (k, v) in md {
        // ff_metadata_conv rebuilds the dictionary with MULTIKEY|DEDUP.
        av_dict_set(
            &mut dict,
            Some(k),
            Some(v),
            AV_DICT_MULTIKEY | AV_DICT_DEDUP,
        );
    }
    ctx.metadata = dict;
}

fn chapters_from_ctx(ctx: &AVFormatContext) -> Vec<Id3v2ChapterInput> {
    ctx.chapters
        .iter()
        .map(|ch| Id3v2ChapterInput {
            start: ch.start,
            end: ch.end,
            time_base: ch.time_base,
            metadata: ch.metadata.clone(),
        })
        .collect()
}

/// `MP3Context` (mp3enc.c) plus the state the batched write model needs.
#[derive(Debug)]
pub struct Mp3Muxer {
    /// `id3v2_version` option: 0 disables the `ID3v2` tag, 3 and 4 select the
    /// version (default 4).
    pub id3v2_version: i32,
    /// `write_id3v1` option (default off).
    pub write_id3v1: bool,
    /// `write_xing` option (default on); also models the seekability check.
    pub write_xing: bool,
    /// `AVFormatContext.metadata_header_padding` (default 0).
    pub id3v2_padding: i32,
    /// `AV_PKT_DATA_REPLAYGAIN` coded side data stand-in (the local
    /// `AVCodecParameters` has no `coded_side_data` field). `None` leaves the
    /// eight ReplayGain bytes of the Xing frame zero.
    pub replaygain: Option<AVReplayGain>,

    started: bool,
    audio_stream_idx: i32,
    pics_to_write: i32,
    /// `AVStream.nb_frames` for the picture streams (successfully written).
    pic_packets: Vec<i64>,

    /// `ID3v2EncContext id3` + the buffer it writes to (`mp3->id3_pb`).
    id3: Id3v2Writer,
    id3_finished: bool,

    /// The whole XING/LAME frame.
    xing_frame: Vec<u8>,
    xing_frame_size: usize,
    /// Offset of the XING/INFO tag in the frame.
    xing_offset: usize,
    xing_header: Option<Hdr>,
    first_frame: Option<Hdr>,
    frames: i32,
    size: i32,
    want: u32,
    seen: u32,
    pos: u32,
    bag: [u64; XING_NUM_BAGS],
    initial_bitrate: i32,
    has_variable_bitrate: bool,
    delay: i32,
    padding: i64,
    audio_crc: u32,
    audio_size: u32,

    /// Audio packets whose bytes are written after the Xing frame.
    audio_out: Vec<AVPacket>,
    /// Audio packets held until the attached pictures are written.
    queue: Vec<AVPacket>,
}

impl Default for Mp3Muxer {
    fn default() -> Self {
        Self {
            id3v2_version: 4,
            write_id3v1: false,
            write_xing: true,
            id3v2_padding: 0,
            replaygain: None,
            started: false,
            audio_stream_idx: -1,
            pics_to_write: 0,
            pic_packets: Vec::new(),
            id3: Id3v2Writer::start(0, ID3V2_DEFAULT_MAGIC),
            id3_finished: false,
            xing_frame: Vec::new(),
            xing_frame_size: 0,
            xing_offset: 0,
            xing_header: None,
            first_frame: None,
            frames: 0,
            size: 0,
            want: 0,
            seen: 0,
            pos: 0,
            bag: [0; XING_NUM_BAGS],
            initial_bitrate: 0,
            has_variable_bitrate: false,
            delay: 0,
            padding: 0,
            audio_crc: 0,
            audio_size: 0,
            audio_out: Vec::new(),
            queue: Vec::new(),
        }
    }
}

impl Mp3Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mp3_finish_id3v2`: pad/finalize the tag and write it to the output.
    fn finish_id3v2(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if self.id3_finished {
            return Ok(());
        }
        self.id3.finish(self.id3v2_padding);
        io.avio_write(self.id3.as_bytes())?;
        self.id3_finished = true;
        Ok(())
    }

    /// `mp3_write_xing`: build the XING/LAME frame (written later, since the
    /// fields are patched after the audio is known).
    fn prepare_xing(&mut self, ctx: &AVFormatContext) -> Result<(), i32> {
        // C also requires `s->pb->seekable & AVIO_SEEKABLE_NORMAL`.
        if !self.write_xing {
            return Ok(());
        }
        let st = &ctx.streams[self.audio_stream_idx as usize];
        let par = &st.codecpar;
        let enc = st
            .metadata
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("encoder"))
            .map(|(_, v)| v.as_str());

        let mut ver = -1i32;
        let mut srate_idx = 0usize;
        for (i, &base_freq) in FREQ_TAB.iter().enumerate() {
            if par.sample_rate == base_freq {
                ver = 0x3; // MPEG 1
            } else if par.sample_rate == base_freq / 2 {
                ver = 0x2; // MPEG 2
            } else if par.sample_rate == base_freq / 4 {
                ver = 0x0; // MPEG 2.5
            } else {
                continue;
            }
            srate_idx = i;
            break;
        }
        if ver < 0 {
            // Unsupported sample rate, not writing Xing header.
            return Ok(());
        }

        let channels = match par.ch_layout.nb_channels {
            1 => MPA_MONO,
            2 => MPA_STEREO,
            _ => return Ok(()), // Unsupported number of channels.
        };

        // dummy MPEG audio header
        let mut header: u32 = 0xff << 24;
        header |= ((0x7 << 5 | ver << 3 | 0x1 << 1 | 0x1) as u32) << 16;
        header |= ((srate_idx as u32) << 2) << 8;
        header |= (channels as u32) << 6;

        let mut best_bitrate_idx = -1i32;
        let mut best_bitrate_error = i32::MAX;
        for bitrate_idx in 1..15 {
            let bit_rate = 1000 * i64::from(BITRATE_TAB[(ver != 3) as usize][2][bitrate_idx]);
            // C: `int error = FFABS(bit_rate - par->bit_rate);` (int64 diff
            // truncated into an int).
            let error = (bit_rate - par.bit_rate).abs() as i32;
            if error < best_bitrate_error {
                best_bitrate_error = error;
                best_bitrate_idx = bitrate_idx as i32;
            }
        }

        let mut bitrate_idx = best_bitrate_idx;
        let (xing_header, xing_offset) = loop {
            let mask = (bitrate_idx as u32) << (4 + 8);
            if bitrate_idx == 15 {
                return Ok(());
            }
            header |= mask;
            let Some(xh) = parse_header(header) else {
                return Err(AVERROR_INVALIDDATA);
            };
            let xing_offset = xing_off(xh.lsf, xh.channels == 1) + 4;
            let bytes_needed = xing_offset + XING_SIZE;
            if bytes_needed <= xh.frame_size {
                break (xh, xing_offset);
            }
            header &= !mask;
            bitrate_idx += 1;
        };

        let mut f: Vec<u8> = Vec::new();
        wb32(&mut f, header);
        f.resize(f.len() + xing_offset - 4, 0);
        f.extend_from_slice(b"Xing");
        wb32(&mut f, 0x01 | 0x02 | 0x04 | 0x08); // frames / size / TOC / vbr scale

        self.size = xing_header.frame_size as i32;
        self.want = 1;
        self.seen = 0;
        self.pos = 0;
        self.bag = [0; XING_NUM_BAGS];

        wb32(&mut f, 0); // frames
        wb32(&mut f, 0); // size

        // TOC
        for i in 0..XING_TOC_SIZE {
            w8(&mut f, (255 * i / XING_TOC_SIZE) as u32);
        }

        // vbr quality (written because some broken tools expect it)
        wb32(&mut f, 0);

        // encoder short version string
        let mut encoder_str = [0u8; 9];
        if let Some(enc) = enc {
            if enc.len() > encoder_str.len() && enc == "Lavc libmp3lame" {
                encoder_str.copy_from_slice(b"Lavf lame");
            } else {
                let n = enc.len().min(encoder_str.len());
                encoder_str[..n].copy_from_slice(&enc.as_bytes()[..n]);
            }
        } else {
            encoder_str.copy_from_slice(b"Lavf\0\0\0\0\0");
        }
        f.extend_from_slice(&encoder_str);

        w8(&mut f, 0); // tag revision 0 / unknown vbr method
        w8(&mut f, 0); // unknown lowpass filter value
        f.resize(f.len() + 8, 0); // empty replaygain fields
        w8(&mut f, 0); // unknown encoding flags
        w8(&mut f, 0); // unknown abr/minimal bitrate
        w8(&mut f, 0); // empty encoder delay/padding (24 bits)
        w8(&mut f, 0);
        w8(&mut f, 0);

        w8(&mut f, 0); // misc
        w8(&mut f, 0); // mp3gain
        wb16(&mut f, 0); // preset

        // audio length and CRCs (updated later)
        wb32(&mut f, 0); // music length
        wb16(&mut f, 0); // music crc
        wb16(&mut f, 0); // tag crc

        // ffio_fill(dyn_ctx, 0, frame_size - bytes_needed)
        f.resize(xing_header.frame_size, 0);

        self.xing_frame_size = f.len();
        self.xing_frame = f;
        self.xing_offset = xing_offset;
        self.xing_header = Some(xing_header);
        self.audio_size = self.xing_frame_size as u32;
        Ok(())
    }

    /// `mp3_xing_add_frame`: add a frame to the TOC bag table.
    fn xing_add_frame(&mut self, len: i32) {
        self.frames = self.frames.wrapping_add(1);
        self.seen = self.seen.wrapping_add(1);
        self.size = self.size.wrapping_add(len);

        if self.want == self.seen {
            // C: mp3->bag[mp3->pos] = mp3->size (int32 -> uint64_t).
            self.bag[self.pos as usize] = self.size as i64 as u64;

            self.pos = self.pos.wrapping_add(1);
            if self.pos as usize == XING_NUM_BAGS {
                // shrink table to half size by throwing away each second bag.
                let mut i = 1;
                while i < XING_NUM_BAGS {
                    self.bag[i >> 1] = self.bag[i];
                    i += 2;
                }
                // double wanted amount per bag.
                self.want = self.want.wrapping_mul(2);
                // adjust current position to half of table size.
                self.pos = (XING_NUM_BAGS / 2) as u32;
            }
            self.seen = 0;
        }
    }

    /// `mp3_write_audio_packet` minus the raw write (packets are emitted
    /// after the Xing frame).
    fn write_audio_packet(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        let data = pkt.data();
        if !data.is_empty() && data.len() >= 4 {
            let h = rb32(data, 0);
            match parse_header(h) {
                Some(hdr) => {
                    if self.initial_bitrate == 0 {
                        self.initial_bitrate = hdr.bit_rate;
                    }
                    if hdr.bit_rate == 0 || self.initial_bitrate != hdr.bit_rate {
                        self.has_variable_bitrate = true;
                    }
                    if self.xing_offset != 0 && self.first_frame.is_none() {
                        if let Some(xing) = self.xing_header {
                            if hdr.layer != xing.layer
                                || hdr.sample_rate != xing.sample_rate
                                || hdr.channels != xing.channels
                            {
                                // First audio frame does not match the stream.
                                return Err(AVERROR_INVALIDDATA);
                            }
                        }
                        self.first_frame = Some(hdr);
                    }
                }
                // Invalid audio header: upstream logs a warning and writes
                // the packet anyway.
                None => {}
            }

            if self.xing_offset != 0 {
                self.xing_add_frame(data.len() as i32);
                self.audio_size = self.audio_size.wrapping_add(data.len() as u32);
                let table: &[u32] =
                    av_crc_get_table(AvCrcId::Crc16AnsiLe).map_or(&[], |t| t.as_slice());
                self.audio_crc = av_crc(table, self.audio_crc, data);

                let sd = pkt
                    .side_data
                    .iter()
                    .find(|(t, _)| *t == AV_PKT_DATA_SKIP_SAMPLES as i32);
                if let Some((_, d)) = sd.filter(|(_, d)| d.len() >= 10) {
                    let discard_padding = u32::from_le_bytes([d[4], d[5], d[6], d[7]]);
                    // Padding longer than a frame is spread over several
                    // packets.
                    self.padding = if discard_padding != 0 {
                        self.padding + i64::from(discard_padding)
                    } else {
                        0
                    };
                    if self.delay == 0 {
                        self.delay = (i64::from(u32::from_le_bytes([d[0], d[1], d[2], d[3]]))
                            - 528
                            - 1)
                            .max(0) as i32;
                    }
                } else {
                    self.padding = 0;
                }
            }
        }
        self.audio_out.push(pkt.clone());
        Ok(())
    }

    /// `mp3_update_xing`: patch frames/size/TOC/delay/crc fields in place.
    fn update_xing(&mut self) {
        if !self.has_variable_bitrate {
            // AV_WL32(frame + xing_offset, MKTAG('I','n','f','o'))
            self.xing_frame[self.xing_offset..self.xing_offset + 4].copy_from_slice(b"Info");
        }

        if let Some(first) = self.first_frame {
            let mut header = first;
            if let Some(xing) = self.xing_header {
                header.error_protection = xing.error_protection;
                header.bitrate_index = xing.bitrate_index;
                header.padding = xing.padding;
            }
            let enc = header.encode_header().to_be_bytes();
            self.xing_frame[..4].copy_from_slice(&enc);
        }

        let o = self.xing_offset;
        wb32_at(&mut self.xing_frame, o + 8, self.frames as u32);
        wb32_at(&mut self.xing_frame, o + 12, self.size as u32);

        let toc = o + 16;
        self.xing_frame[toc] = 0; // first toc entry has to be zero.
        for i in 1..XING_TOC_SIZE {
            // C: int j = i * mp3->pos / XING_TOC_SIZE (unsigned math).
            let j = (i as u32).wrapping_mul(self.pos) as usize / XING_TOC_SIZE;
            let seek_point = 256u64.wrapping_mul(self.bag[j]) / self.size as i64 as u64;
            self.xing_frame[toc + i] = seek_point.min(255) as u8;
        }

        // ReplayGain (AV_PKT_DATA_REPLAYGAIN side data stand-in).
        if let Some(rg) = self.replaygain {
            wb32_at(
                &mut self.xing_frame,
                o + 131,
                av_rescale(i64::from(rg.track_peak), 1 << 23, 100_000) as u32,
            );
            if rg.track_gain != i32::MIN {
                let mut val =
                    ((rg.track_gain / 10000).unsigned_abs() & ((1 << 9) - 1)) as u16;
                val |= u16::from(rg.track_gain < 0) << 9;
                val |= 1 << 13;
                wb16_at(&mut self.xing_frame, o + 135, val);
            }
            if rg.album_gain != i32::MIN {
                let mut val =
                    ((rg.album_gain / 10000).unsigned_abs() & ((1 << 9) - 1)) as u16;
                val |= u16::from(rg.album_gain < 0) << 9;
                val |= 1 << 14;
                wb16_at(&mut self.xing_frame, o + 137, val);
            }
        }

        // write encoder delay/padding
        if self.padding != 0 {
            self.padding += 528 + 1;
        }
        if self.delay >= 1 << 12 {
            self.delay = (1 << 12) - 1;
        }
        if self.padding >= i64::from(1 << 12) {
            self.padding = i64::from((1 << 12) - 1);
        }
        let v = (i64::from(self.delay) << 12) + self.padding;
        self.xing_frame[o + 141] = (v >> 16) as u8;
        self.xing_frame[o + 142] = (v >> 8) as u8;
        self.xing_frame[o + 143] = v as u8;

        wb32_at(&mut self.xing_frame, o + XING_SIZE - 8, self.audio_size);
        wb16_at(&mut self.xing_frame, o + XING_SIZE - 4, self.audio_crc as u16);

        let table: &[u32] = av_crc_get_table(AvCrcId::Crc16AnsiLe).map_or(&[], |t| t.as_slice());
        let n = 190.min(self.xing_frame.len());
        let tag_crc = av_crc(table, 0, &self.xing_frame[..n]);
        wb16_at(&mut self.xing_frame, o + XING_SIZE - 2, tag_crc as u16);
    }

    /// `mp3_queue_flush`: finish `ID3v2`, write Xing placeholder data and
    /// drain the queued audio packets.
    fn queue_flush(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let mut ret = self.finish_id3v2(io);
        if ret.is_ok() {
            ret = self.prepare_xing(ctx);
        }
        let mut write = ret.is_ok();
        let queue = std::mem::take(&mut self.queue);
        for pkt in &queue {
            if write {
                if let Err(e) = self.write_audio_packet(pkt) {
                    ret = Err(e);
                    write = false;
                }
            }
        }
        ret
    }
}

impl OutputFormat for Mp3Muxer {
    fn name(&self) -> &'static str {
        "mp3"
    }

    fn long_name(&self) -> &'static str {
        "MP3 (MPEG audio layer 3)"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // mp3_init
        if self.id3v2_version != 0 && self.id3v2_version != 3 && self.id3v2_version != 4 {
            return Err(-22); // AVERROR(EINVAL): only 3, 4 or 0 are allowed
        }
        let mut audio_stream_idx = -1i32;
        for (i, st) in ctx.streams.iter().enumerate() {
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                if audio_stream_idx >= 0 || st.codecpar.codec_id != AV_CODEC_ID_MP3 {
                    return Err(-22);
                }
                audio_stream_idx = i as i32;
            } else if st.codecpar.codec_type != AVMEDIA_TYPE_VIDEO {
                return Err(-22);
            }
        }
        if audio_stream_idx < 0 {
            return Err(-22); // No audio stream present.
        }
        self.audio_stream_idx = audio_stream_idx;
        self.pics_to_write = ctx.streams.len() as i32 - 1;
        self.pic_packets = vec![0; ctx.streams.len()];
        if self.pics_to_write > 0 && self.id3v2_version == 0 {
            return Err(-22);
        }

        ctx.format_name = "mp3".to_string();
        ctx.format_long_name = "MP3 (MPEG audio layer 3)".to_string();

        if self.id3v2_version != 0 {
            self.id3 = Id3v2Writer::start(self.id3v2_version, ID3V2_DEFAULT_MAGIC);
            let mut md = metadata_from_ctx(ctx);
            let mut chapters = chapters_from_ctx(ctx);
            self.id3.write_metadata(&mut md, &mut chapters)?;
            metadata_to_ctx(ctx, &md);
            // ff_id3v2_write_metadata mutates the chapter dictionaries in
            // place (ff_metadata_conv inside write_metadata).
            for (ch, input) in ctx.chapters.iter_mut().zip(chapters) {
                ch.metadata = input.metadata;
            }
        }

        if self.pics_to_write == 0 {
            if self.id3v2_version != 0 {
                self.finish_id3v2(io)?;
            }
            self.prepare_xing(ctx)?;
        }
        self.started = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        if pkt.stream_index == self.audio_stream_idx {
            if self.pics_to_write > 0 {
                // buffer audio packets until we get all the pictures
                self.queue.push(pkt.clone());
            } else {
                return self.write_audio_packet(pkt);
            }
        } else {
            let idx = pkt.stream_index as usize;
            if idx >= self.pic_packets.len() {
                return Err(-22);
            }
            // warn only once for each stream (second picture)
            let already = self.pic_packets[idx] >= 1;
            if self.pics_to_write == 0 || already {
                return Ok(());
            }
            let st = &ctx.streams[idx];
            self.id3
                .write_apic(st.codecpar.codec_id, &st.metadata, pkt.data())?;
            self.pic_packets[idx] += 1;
            self.pics_to_write -= 1;

            // flush the buffered audio packets
            if self.pics_to_write == 0 {
                self.queue_flush(ctx, io)?;
            }
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.pics_to_write > 0 {
            // No packets were sent for some of the attached pictures.
            self.queue_flush(ctx, io)?;
        }

        if self.xing_offset != 0 {
            self.update_xing();
            io.avio_write(&self.xing_frame)?;
        }

        let audio = std::mem::take(&mut self.audio_out);
        for pkt in &audio {
            io.avio_write(pkt.data())?;
        }

        // write the id3v1 tag
        if self.write_id3v1 {
            let md = metadata_from_ctx(ctx);
            let mut buf = [0u8; ID3V1_TAG_SIZE];
            if id3v1_create_tag(&md, &mut buf) > 0 {
                io.avio_write(&buf)?;
            }
        }
        Ok(())
    }
}

/// `query_codec`: 1 for the MP3 audio codec, `MKTAG('A','P','I','C')` for
/// picture codecs known to the ID3v2 mime table, 0 otherwise.
///
/// The local `OutputFormat` trait has no `query_codec` hook, so this is a free
/// function for callers that check codec support themselves.
#[must_use]
pub fn query_codec(id: i32, _std_compliance: i32) -> i32 {
    if id == AV_CODEC_ID_MP3 {
        return 1;
    }
    for (_, codec) in ID3V2_MIME_TAGS {
        if id == *codec {
            // MKTAG is little-endian packing of the four characters.
            return i32::from_le_bytes(*b"APIC");
        }
    }
    0
}
