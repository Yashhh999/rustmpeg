//! Sega FILM / CPK demuxer - port of `libavformat/segafilm.c`
//! (`ff_segafilm_demuxer`, FFmpeg release/9.1).
//!
//! Layout (big-endian):
//!
//! ```text
//! "FILM" u32 data_offset u32 version
//! FDSC chunk (32 bytes for Saturn .cpk, 20 for Lemmings .film)
//!     [0]  "FDSC"      [8]  fourcc ("cvid"/"raw ")
//!     [12] height      [16] width      [20] bpp
//!     [21] channels    [22] bits       [23] 2 = ADX
//!     [24] sample rate (u16)
//! STAB chunk: [8] base clock, [12] sample count
//! sample records (16 bytes): offset, size, timestamp (0xFFFFFFFF = audio)
//! ```
//!
//! Packets are read from the sample table; video samples carry the
//! timestamp (high bit masked off, high bit = non-key), audio samples get
//! the running sample counter as pts. No FFmpeg muxer writes this
//! container in 9.1, so fixtures are crafted from the C logic and checked
//! against ffprobe 9.1.
//!
//! Documented limits: `AVStream.index_entries` is not part of the local
//! context, so `av_add_index_entry` bookkeeping and `film_read_seek` are not
//! modelled (the sample table keeps the keyframe flag); `need_parsing =
//! AVSTREAM_PARSE_FULL` for ADX and `AVFMTCTX_NOHEADER` are demux.c
//! consumer concerns; `av_freep(&sample_table)` is a Rust drop.
//!
//! Traps: the FDSC width/height fields are swapped relative to their names
//! upstream (`width = scratch[16]`, `height = scratch[12]`); the audio
//! stream's `codec_tag` is 1, not 0; the Lemmings (version 0) header assumes
//! PCM_S8 22050 Hz mono; and for video samples `pts` masks off the top bit
//! while the keyframe test uses that same bit.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::seek::AVINDEX_KEYFRAME;
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
use rustmpeg_util::{av_reduce, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::pcm::av_get_packet;

const FILM_TAG: u32 = u32::from_be_bytes(*b"FILM");
const FDSC_TAG: u32 = u32::from_be_bytes(*b"FDSC");
const STAB_TAG: u32 = u32::from_be_bytes(*b"STAB");
const CVID_TAG: u32 = u32::from_be_bytes(*b"cvid");
const RAW_TAG: u32 = u32::from_be_bytes(*b"raw ");

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `film_sample`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FilmSample {
    pub stream: i32,
    pub sample_size: u32,
    pub sample_offset: i64,
    pub pts: i64,
    pub keyframe: i32,
}

/// `avpriv_set_pts_info(st, wrap, num, den)`: the reduced time base, or the
/// stream default 0/1 when the reduction is not a valid rational.
///
/// `num`/`den` are C `unsigned int` arguments, so they zero-extend to i64
/// (a time base field above `INT_MAX` must stay positive).
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `film_probe`: "FILM" at 0 and "FDSC" at 16.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let rb32 = |off: usize| {
        let b = |i: usize| data.get(i).copied().unwrap_or(0);
        u32::from_be_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)])
    };
    if rb32(0) != FILM_TAG {
        return 0;
    }
    if rb32(16) != FDSC_TAG {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// Sega FILM demuxer (`ff_segafilm_demuxer`).
#[derive(Debug, Default)]
pub struct SegafilmDemuxer {
    video_stream_index: i32,
    audio_stream_index: i32,
    audio_type: i32,
    audio_samplerate: u32,
    audio_bits: u32,
    audio_channels: u32,
    video_type: i32,
    sample_count: u32,
    sample_table: Vec<FilmSample>,
    current_sample: u32,
    base_clock: u32,
    version: u32,
}

impl SegafilmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for SegafilmDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "film_cpk"
    }

    fn long_name(&self) -> &'static str {
        "Sega FILM / CPK"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut scratch = [0u8; 256];

        // load the main FILM header
        read_exact(io, &mut scratch[..16])?;
        let data_offset = u32::from_be_bytes([scratch[4], scratch[5], scratch[6], scratch[7]]);
        self.version = u32::from_be_bytes([scratch[8], scratch[9], scratch[10], scratch[11]]);

        // load the FDSC chunk
        if self.version == 0 {
            // special case for Lemmings .film files; 20-byte header
            read_exact(io, &mut scratch[..20])?;
            // make some assumptions about the audio parameters
            self.audio_type = AV_CODEC_ID_PCM_S8;
            self.audio_samplerate = 22050;
            self.audio_channels = 1;
            self.audio_bits = 8;
        } else {
            // normal Saturn .cpk files; 32-byte header
            read_exact(io, &mut scratch[..32])?;
            self.audio_samplerate = u32::from(rb16(&scratch, 24));
            self.audio_channels = u32::from(scratch[21]);
            self.audio_bits = u32::from(scratch[22]);
            if scratch[23] == 2 && self.audio_channels > 0 {
                self.audio_type = AV_CODEC_ID_ADPCM_ADX;
            } else if self.audio_channels > 0 {
                if self.audio_bits == 8 {
                    self.audio_type = AV_CODEC_ID_PCM_S8_PLANAR;
                } else if self.audio_bits == 16 {
                    self.audio_type = AV_CODEC_ID_PCM_S16BE_PLANAR;
                } else {
                    self.audio_type = AV_CODEC_ID_NONE;
                }
            } else {
                self.audio_type = AV_CODEC_ID_NONE;
            }
        }

        if rb32(&scratch, 0) != FDSC_TAG {
            return Err(AVERROR_INVALIDDATA);
        }

        let fourcc = rb32(&scratch, 8);
        if fourcc == CVID_TAG {
            self.video_type = AV_CODEC_ID_CINEPAK;
        } else if fourcc == RAW_TAG {
            self.video_type = AV_CODEC_ID_RAWVIDEO;
        } else {
            self.video_type = AV_CODEC_ID_NONE;
        }

        if self.video_type == AV_CODEC_ID_NONE && self.audio_type == AV_CODEC_ID_NONE {
            return Err(AVERROR_INVALIDDATA);
        }

        // initialize the decoder streams
        if self.video_type != AV_CODEC_ID_NONE {
            let st = ctx.new_stream();
            self.video_stream_index = st.index;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = self.video_type;
            st.codecpar.codec_tag = 0; // no fourcc
            st.codecpar.width = rb32(&scratch, 16) as i32;
            st.codecpar.height = rb32(&scratch, 12) as i32;

            if self.video_type == AV_CODEC_ID_RAWVIDEO {
                if self.version == 0 || scratch[20] == 24 {
                    st.codecpar.format = AV_PIX_FMT_RGB24;
                } else {
                    // "raw video is using unhandled %dbpp"
                    return Err(-1);
                }
            }
        }

        if self.audio_type != AV_CODEC_ID_NONE {
            let st = ctx.new_stream();
            self.audio_stream_index = st.index;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = self.audio_type;
            st.codecpar.codec_tag = 1;
            st.codecpar.ch_layout.nb_channels = self.audio_channels as i32;
            st.codecpar.sample_rate = self.audio_samplerate as i32;

            if self.audio_type == AV_CODEC_ID_ADPCM_ADX {
                st.codecpar.bits_per_coded_sample = 18 * 8 / 32;
                st.codecpar.block_align = (self.audio_channels * 18) as i32;
                // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL - demux.c
                // consumer concern, not modelled.
            } else {
                st.codecpar.bits_per_coded_sample = self.audio_bits as i32;
                st.codecpar.block_align =
                    (self.audio_channels * self.audio_bits / 8) as i32;
            }

            st.codecpar.bit_rate = i64::from(self.audio_channels)
                * i64::from(st.codecpar.sample_rate)
                * i64::from(st.codecpar.bits_per_coded_sample);
        }

        // load the sample table
        read_exact(io, &mut scratch[..16])?;
        if rb32(&scratch, 0) != STAB_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        self.base_clock = rb32(&scratch, 8);
        self.sample_count = rb32(&scratch, 12);
        self.sample_table = Vec::new();
        if self
            .sample_table
            .try_reserve_exact(self.sample_count as usize)
            .is_err()
        {
            return Err(-12); // AVERROR(ENOMEM)
        }

        for i in 0..ctx.streams.len() {
            let st = &mut ctx.streams[i];
            st.time_base = if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                set_pts_info(1, self.base_clock)
            } else {
                set_pts_info(1, self.audio_samplerate)
            };
        }

        let mut audio_frame_counter: u32 = 0;
        let mut video_frame_counter: u32 = 0;
        for _ in 0..self.sample_count {
            // load the next sample record and transfer it to an internal struct
            read_exact(io, &mut scratch[..16])?;
            let mut sample = FilmSample {
                sample_offset: i64::from(data_offset)
                    + i64::from(u32::from_be_bytes([
                        scratch[0], scratch[1], scratch[2], scratch[3],
                    ])),
                sample_size: rb32(&scratch, 4),
                ..Default::default()
            };
            if sample.sample_size > i32::MAX as u32 / 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            if rb32(&scratch, 8) == 0xFFFF_FFFF {
                sample.stream = self.audio_stream_index;
                sample.pts = i64::from(audio_frame_counter);
                if self.audio_type == AV_CODEC_ID_ADPCM_ADX {
                    audio_frame_counter = audio_frame_counter.wrapping_add(
                        sample
                            .sample_size
                            .wrapping_mul(32)
                            .wrapping_div(18 * self.audio_channels),
                    );
                } else if self.audio_type != AV_CODEC_ID_NONE {
                    audio_frame_counter = audio_frame_counter.wrapping_add(
                        sample
                            .sample_size
                            .wrapping_div(self.audio_channels * self.audio_bits / 8),
                    );
                }
                sample.keyframe = 1;
            } else {
                sample.stream = self.video_stream_index;
                sample.pts = i64::from(rb32(&scratch, 8) & 0x7FFF_FFFF);
                sample.keyframe = if scratch[8] & 0x80 != 0 {
                    0
                } else {
                    AVINDEX_KEYFRAME
                };
                video_frame_counter = video_frame_counter.wrapping_add(1);
                // if video_type != NONE: av_add_index_entry(st, ...) - the
                // local AVStream has no index_entries; see the module docs.
            }
            self.sample_table.push(sample);
        }

        if self.audio_type != AV_CODEC_ID_NONE {
            ctx.streams[self.audio_stream_index as usize].duration = i64::from(audio_frame_counter);
        }

        if self.video_type != AV_CODEC_ID_NONE {
            ctx.streams[self.video_stream_index as usize].duration = i64::from(video_frame_counter);
        }

        self.current_sample = 0;
        ctx.format_name = "film_cpk".to_string();
        ctx.format_long_name = "Sega FILM / CPK".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.current_sample >= self.sample_count {
            return Err(AVERROR_EOF);
        }

        let sample = self.sample_table[self.current_sample as usize];

        // Find the next sample from the same stream, assuming there is one;
        // this is used to calculate the duration below.
        let mut next_sample: Option<FilmSample> = None;
        let mut next_sample_id = self.current_sample.wrapping_add(1);
        while next_sample.is_none() {
            if next_sample_id >= self.sample_count {
                break;
            }
            let candidate = self.sample_table[next_sample_id as usize];
            if candidate.stream != sample.stream {
                next_sample_id += 1;
            } else {
                next_sample = Some(candidate);
            }
        }

        // position the stream (will probably be there anyway)
        let _ = io.avio_seek(sample.sample_offset, 0);

        let mut pkt = match av_get_packet(io, sample.sample_size as i32) {
            Ok(pkt) if pkt.size() as u32 == sample.sample_size => pkt,
            _ => {
                self.current_sample += 1;
                return Err(AVERROR_INVALIDDATA);
            }
        };

        pkt.stream_index = sample.stream;
        pkt.dts = sample.pts;
        pkt.pts = sample.pts;
        if sample.keyframe != 0 {
            pkt.flags |= pkt_flag::KEY;
        }
        if let Some(next) = next_sample {
            pkt.duration = next.pts - sample.pts;
        }

        self.current_sample += 1;
        Ok(pkt)
    }
}

/// `ffio_read_size`: exactly `size` bytes or `AVERROR_INVALIDDATA`
/// (EOF included), propagating other errors.
fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    match io.avio_read(buf) {
        Ok(n) if n == size => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e == AVERROR_EOF => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

fn rb16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

fn rb32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
