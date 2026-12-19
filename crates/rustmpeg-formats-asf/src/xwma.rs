//! xWMA demuxer - literal port of `libavformat/xwma.c` (`FFmpeg`
//! release/9.1): the RIFF "XWMA" container used by `XAudio` 2.
//!
//! The header path reuses [`crate::riff::get_wav_header`]
//! (`ff_get_wav_header`) exactly like the C demuxer, applies the `WMAv2`
//! "fake bitrate" normalization, synthesizes the extradata the WMA decoders
//! require, and turns the `dpds` chunk into the stream duration plus a seek
//! table. Packets are raw `av_get_packet` reads of `block_align` bytes (2230
//! when the block size is unset) bounded by the data chunk end.
//!
//! # Documented limits
//!
//! * `av_log` / `avpriv_request_sample` side effects are not reproduced (the
//!   crate convention: comments mark the log sites, the control flow is kept).
//! * `ffstream(st)->need_parsing = AVSTREAM_PARSE_NONE`: this workspace's
//!   demuxers never insert parsers, so there is no field to set.
//! * `AVStream` has no `index_entries` array here: the `dpds` seek table is
//!   kept in [`XwmaDemuxer`] and consumed by its `read_seek` (the generic
//!   `seek_frame_generic` index path in `rustmpeg-format-core::seek`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_WMAV2, AV_CODEC_ID_WMAPRO};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_format_core::seek::{
    av_add_index_entry, ff_index_search_timestamp, AVIndexEntry, SeekStream, AVINDEX_KEYFRAME,
};
use rustmpeg_util::{
    av_rescale, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::reader::AsfReader;
use crate::riff::{get_wav_header, mktag};

/// `AVPROBE_SCORE_MAX` (avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `AVSEEK_FLAG_BACKWARD` (avio.h): the workspace `InputFormat::read_seek`
/// convention (no flags parameter) assumes what the ffmpeg CLI uses.
const AVSEEK_FLAG_BACKWARD: i32 = 1;

/// `av_channel_layout_check` for the mask view of `AVChannelLayout`: an
/// unspecified layout (mask 0) is valid with a positive channel count, a
/// native one when the mask popcount matches the count.
fn channel_layout_check(l: &ChannelLayout) -> bool {
    if l.mask == 0 {
        l.nb_channels > 0
    } else {
        (l.mask.count_ones() as i32) == l.nb_channels
    }
}

/// `XWMAContext` plus the stream index entries the C demuxer hands to
/// `av_add_index_entry`.
#[derive(Debug, Default)]
pub struct XwmaDemuxer {
    /// `XWMAContext.data_end`: end of the `data` chunk (`INT64_MAX` when the
    /// chunk size is 0).
    data_end: i64,
    /// Stream 0's `FFStream` state, so `av_add_index_entry`'s merge logic
    /// (equal timestamps are overwritten, not appended) is the upstream one.
    index: SeekStream,
    /// Payload start, i.e. `AVFormatContext.data_offset` after the header:
    /// used by byte seeks (`seek_frame_byte` clamps to it).
    data_start: i64,
}

impl XwmaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The `dpds`-derived seek table (`st->internal->index_entries` in C).
    #[must_use]
    pub fn seek_points(&self) -> &[AVIndexEntry] {
        &self.index.index_entries[..self.index.nb_index_entries.max(0) as usize]
    }
}

/// `xwma_probe`.
fn xwma_probe(data: &[u8]) -> i32 {
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"XWMA" {
        return AVPROBE_SCORE_MAX;
    }
    0
}

impl XwmaDemuxer {
    /// `av_get_packet` (utils.c) without the refcount details: read up to
    /// `size` bytes, return a packet whose `pos` is the position before the
    /// payload. A short read shrinks the packet; an empty one is unref'd.
    fn get_packet(io: &mut dyn AvioRead, size: i32) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        let want = size.max(0) as usize;
        let mut data = vec![0u8; want];
        let mut off = 0usize;
        let mut err = 0i32;
        // avio_read(): fill as much as the protocol provides; the first
        // failed read is an error, later ones only make a short packet.
        while off < want {
            match io.avio_read(&mut data[off..]) {
                Ok(0) => break,
                Ok(n) => off += n,
                Err(e) => {
                    err = e;
                    break;
                }
            }
        }
        if off == 0 {
            // av_packet_unref(pkt) on a failed/empty read.
            return Err(if err != 0 { err } else { AVERROR_EOF });
        }
        data.truncate(off);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        Ok(pkt)
    }
}

impl InputFormat for XwmaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        xwma_probe(data)
    }

    fn name(&self) -> &'static str {
        "xwma"
    }

    fn long_name(&self) -> &'static str {
        // NULL_IF_CONFIG_SMALL("Microsoft xWMA") - config_small is off in the
        // system build (its long_name prints), and the demuxer registry uses
        // it for listing.
        "Microsoft xWMA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut r = AsfReader::new(io);
        let mut dpds: Option<Vec<u32>> = None;

        // check RIFF header
        if r.rl32() != mktag(b'R', b'I', b'F', b'F') {
            return Err(AVERROR_INVALIDDATA);
        }
        r.rl32(); // file size
        if r.rl32() != mktag(b'X', b'W', b'M', b'A') {
            return Err(AVERROR_INVALIDDATA);
        }

        // parse fmt header
        if r.rl32() != mktag(b'f', b'm', b't', b' ') {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = r.rl32() as i32;
        // st = avformat_new_stream(s, NULL) - the stream just appended.
        let st_idx = ctx.streams.len();
        ctx.new_stream();
        let par = &mut ctx.streams[st_idx].codecpar;
        get_wav_header(&mut r, par, size, false)?;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_NONE (see module docs).

        // XWMA encoder only allows a few channel/sample rate/bitrate
        // combinations, but some create identical files with fake bitrate
        // (1ch 22050hz at 20/48/192kbps are all 20kbps, with the exact same
        // codec data). Decoder needs correct bitrate to work, so it is
        // normalized here.
        if par.codec_id == AV_CODEC_ID_WMAV2 {
            let ch = par.ch_layout.nb_channels;
            let sr = par.sample_rate;
            // C: `int br = st->codecpar->bit_rate;` truncates the int64_t.
            let mut br = par.bit_rate as i32;

            if ch == 1 {
                if sr == 22050 && (br == 48000 || br == 192000) {
                    br = 20000;
                } else if sr == 32000 && (br == 48000 || br == 192000) {
                    br = 20000;
                } else if sr == 44100 && (br == 96000 || br == 192000) {
                    br = 48000;
                }
            } else if ch == 2 {
                if sr == 22050 && (br == 48000 || br == 192000) {
                    br = 32000;
                } else if sr == 32000 && (br == 192000) {
                    br = 48000;
                }
            }

            par.bit_rate = i64::from(br);
        }

        // Normally xWMA can only contain WMAv2 with 1/2 channels, and WMAPRO
        // with 6 channels.
        if par.codec_id != AV_CODEC_ID_WMAV2 && par.codec_id != AV_CODEC_ID_WMAPRO {
            // avpriv_request_sample(s, "Unexpected codec (tag %s; id %d)")
        } else {
            // xWMA shouldn't have extradata. But the WMA codecs require it,
            // so we provide our own fake extradata.
            if !par.extradata.is_empty() {
                // avpriv_request_sample(s, "Unexpected extradata (%d bytes)")
            } else if par.codec_id == AV_CODEC_ID_WMAPRO {
                par.extradata = vec![0u8; 18];
                par.extradata[0] = par.bits_per_coded_sample as u8;
                par.extradata[14] = 224;
            } else {
                par.extradata = vec![0u8; 6];
                // setup extradata with our experimentally obtained value
                par.extradata[4] = 31;
            }
        }

        if !channel_layout_check(&par.ch_layout) {
            // av_log(s, AV_LOG_WARNING, "Invalid channel count: %d\n")
            return Err(AVERROR_INVALIDDATA);
        }
        if par.bits_per_coded_sample == 0 || par.bits_per_coded_sample > 64 {
            // av_log(s, AV_LOG_WARNING, "Invalid bits_per_coded_sample: %d\n")
            return Err(AVERROR_INVALIDDATA);
        }

        // set the sample rate: avpriv_set_pts_info(st, 64, 1, sample_rate)
        // (av_reduce of 1/sample_rate is already exact).
        let sample_rate = par.sample_rate;
        ctx.streams[st_idx].time_base = AVRational::new(1, sample_rate);
        ctx.streams[st_idx].pts_wrap_bits = 64;
        // The stream's index state (avformat_new_stream() plus pts info).
        self.index = SeekStream::new(st_idx as i32);
        self.index.time_base = AVRational::new(1, sample_rate);
        self.index.pts_wrap_bits = 64;

        // parse the remaining RIFF chunks
        let mut size: i64;
        loop {
            if r.feof() {
                return Err(AVERROR_EOF);
            }
            // read next chunk tag
            let tag = r.rl32();
            size = i64::from(r.rl32());
            if tag == mktag(b'd', b'a', b't', b'a') {
                // We assume that the data chunk comes last.
                break;
            } else if tag == mktag(b'd', b'p', b'd', b's') {
                // Quoting the MSDN xWMA docs on the dpds chunk: "Contains the
                // decoded packet cumulative data size array, each element is
                // the number of bytes accumulated after the corresponding
                // xWMA packet is decoded in order."
                //
                // Each packet has size equal to st->codecpar->block_align,
                // which in all cases I saw so far was always 2230. Thus, we
                // can use the dpds data to compute a seeking index.

                // Error out if there is more than one dpds chunk.
                if dpds.is_some() {
                    // av_log(s, AV_LOG_ERROR, "two dpds chunks present\n")
                    return Err(AVERROR_INVALIDDATA);
                }

                // Compute the number of entries in the dpds chunk.
                if size & 3 != 0 {
                    // av_log(s, AV_LOG_WARNING, "dpds chunk size %d not
                    // divisible by 4\n")
                }
                let dpds_table_size = size / 4;
                if dpds_table_size == 0 || dpds_table_size >= i64::from(i32::MAX / 4) {
                    // av_log(s, AV_LOG_ERROR, "dpds chunk size %d invalid\n")
                    return Err(AVERROR_INVALIDDATA);
                }

                // Allocate some temporary storage to keep the dpds data
                // around for processing later on.
                let mut table = Vec::with_capacity(dpds_table_size as usize);
                for _ in 0..dpds_table_size {
                    if r.feof() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    table.push(r.rl32());
                    size -= 4;
                }
                dpds = Some(table);
            }
            r.skip(size);
        }

        // Determine overall data length
        if size > 0 {
            self.data_end = r.tell() + size;
        } else {
            self.data_end = i64::MAX;
        }
        self.data_start = r.tell();

        if let Some(table) = &dpds {
            let par = &ctx.streams[st_idx].codecpar;
            // uint32_t bytes_per_sample = (nb_channels * bits) >> 3
            let bytes_per_sample =
                ((par.ch_layout.nb_channels.wrapping_mul(par.bits_per_coded_sample)) >> 3) as u32;

            // Estimate the duration from the total number of output bytes.
            let total_decoded_bytes = u64::from(*table.last().unwrap());

            if bytes_per_sample == 0 {
                // av_log(s, AV_LOG_ERROR, "Invalid bits_per_coded_sample ...")
                return Err(AVERROR_INVALIDDATA);
            }

            ctx.streams[st_idx].duration = (total_decoded_bytes / u64::from(bytes_per_sample)) as i64;

            // Use the dpds data to build a seek table.  We can only do this
            // after we know the offset to the data chunk, as we need that to
            // determine the actual offset to each input block.
            let cur_pos = r.tell();
            let block_align = ctx.streams[st_idx].codecpar.block_align;
            for (i, &v) in table.iter().enumerate() {
                // From the number of output bytes that would accumulate in
                // the output buffer after decoding the first (i+1) packets,
                // we compute an offset / timestamp pair.
                // av_add_index_entry(st, cur_pos + (i+1LL)*block_align,
                //                    dpds_table[i]/bytes_per_sample,
                //                    block_align, 0, AVINDEX_KEYFRAME);
                let _ = av_add_index_entry(
                    &mut self.index,
                    cur_pos + (i as i64 + 1) * i64::from(block_align),
                    i64::from(v / bytes_per_sample),
                    block_align,
                    0,
                    AVINDEX_KEYFRAME,
                );
            }
        } else if ctx.streams[st_idx].codecpar.bit_rate != 0 {
            // No dpds chunk was present (or only an empty one), so estimate
            // the total duration using the average bits per sample and the
            // total data length.
            ctx.streams[st_idx].duration = av_rescale(
                size << 3,
                i64::from(ctx.streams[st_idx].codecpar.sample_rate),
                ctx.streams[st_idx].codecpar.bit_rate,
            );
        }

        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let left = self.data_end - io.avio_tell();
        if left <= 0 {
            return Err(AVERROR_EOF);
        }

        // read a single block; the default block size is 2230.
        let block_align = ctx.streams.first().map_or(0, |st| st.codecpar.block_align);
        let size = if block_align > 1 { block_align } else { 2230 };
        let size = if left < i64::from(size) {
            left as i32
        } else {
            size
        };

        let mut pkt = Self::get_packet(io, size)?;
        pkt.stream_index = 0;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            // seek_frame_byte: clamp the target to [data_offset, size - 1]
            // and seek there (the caller resets the demuxer afterwards).
            let pos_min = self.data_start;
            let pos_max = io.avio_size() - 1;
            let mut pos = ts;
            if pos < pos_min {
                pos = pos_min;
            } else if pos > pos_max {
                pos = pos_max;
            }
            io.avio_seek(pos, 0)?;
            return Ok(());
        }
        // seek_frame_generic's index path: backward search in the dpds table.
        let index = ff_index_search_timestamp(
            &self.index.index_entries,
            self.index.nb_index_entries,
            ts,
            AVSEEK_FLAG_BACKWARD,
        );
        if index < 0 {
            return Err(-1);
        }
        let e = self.index.index_entries[index as usize];
        io.avio_seek(e.pos, 0)?;
        Ok(())
    }
}
