//! Electronic Arts Multimedia demuxer - port of `libavformat/electronicarts.c`
//! (`ff_ea_demuxer`), FFmpeg release/9.1.
//!
//! Electronic Arts Multimedia files (WVE/UV2/TGV/UV/QGT/CMV/MAD/MDEC/VP6 ...)
//! are a sequence of chunks:
//!
//! ```text
//! u32le tag   chunk id ('SCHl', 'SNDC', 'kVGT', 'MV0K', ...)
//! u32le size  chunk size including the 8-byte preamble
//! [payload]
//! ```
//!
//! Big-endian files are detected from the first chunk size the same way
//! `process_ea_header` does: a size greater than its byte-swapped value marks
//! a big-endian file (the probe uses the related `size > 0x000FFFFF` test).
//!
//! The first chunks form the header: `SCHl`/`SHEN` carry the Sxxx audio
//! element list (compression type, revision, sample rate, channels), `SEAD`
//! the PS2 SEAD audio header, `1SNh` the EACS audio header, and `MVIh`,
//! `kVGT`, `mTCD`, `MPCh`, `pQGT`/`TGQs`, `pIQT`, `MADk`, `MVhd`/`AVhd` the
//! video headers. Up to five header chunks are parsed; the loop stops early
//! once both an audio and a video codec are known.
//!
//! `read_packet` returns one chunk per call: audio payload chunks (`1SNd`,
//! `SCDl`, `SNDC`, `SDEN`) become audio packets, video payload chunks
//! (`kVGT`, `MV0K`, `MV0F`, `MVIf`, `mTCD`, ...) become video packets (most
//! keep the 8-byte preamble in the payload), and ending tags (`SEND`,
//! `SEEN`, `SCEl`, `1SNe`, 0) scan forward to the next segment header,
//! returning `AVERROR(EAGAIN)` when another segment follows or
//! `AVERROR_EOF` at end of file.
//!
//! The `merge_alpha` AVOption (0/1) merges a VP6 alpha stream (`AVhd`) into
//! the main VP6 stream as VP6A.
//!
//! `need_parsing = AVSTREAM_PARSE_HEADERS` for MPEG-2 video is not modelled
//! (the local `AVStream` has no parser slot); the codec parameters are
//! identical either way. `avpriv_request_sample`/`av_log` diagnostics are
//! dropped like in the other raw ports, and `avformat_new_stream` is
//! infallible locally (the upstream `AVERROR(ENOMEM)` path is unreachable).

// The chunk-tag constants intentionally mirror the C `MKTAG` macro names
// (`SCHl_TAG`, `kVGT_TAG`, `MV0K_TAG`, ...), which are not UPPER_CASE.
#![allow(non_upper_case_globals)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag, pkt_flag,
};

use crate::pcm::{av_append_packet, av_get_packet};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVERROR(EAGAIN)` (POSIX `EAGAIN` = 11).
const AVERROR_EAGAIN: i32 = -11;

/// `MKTAG('S','C','H','l')`.
const SCHl_TAG: u32 = mktag(b'S', b'C', b'H', b'l') as u32;
/// `MKTAG('S','E','A','D')` (Sxxx header).
const SEAD_TAG: u32 = mktag(b'S', b'E', b'A', b'D') as u32;
/// `MKTAG('S','N','D','C')` (Sxxx data).
const SNDC_TAG: u32 = mktag(b'S', b'N', b'D', b'C') as u32;
/// `MKTAG('S','E','N','D')` (Sxxx end).
const SEND_TAG: u32 = mktag(b'S', b'E', b'N', b'D') as u32;
/// `MKTAG('S','H','E','N')` (SxEN header).
const SHEN_TAG: u32 = mktag(b'S', b'H', b'E', b'N') as u32;
/// `MKTAG('S','D','E','N')` (SxEN data).
const SDEN_TAG: u32 = mktag(b'S', b'D', b'E', b'N') as u32;
/// `MKTAG('S','E','E','N')` (SxEN end).
const SEEN_TAG: u32 = mktag(b'S', b'E', b'E', b'N') as u32;
/// `MKTAG('1','S','N','h')` (1SNx header).
const ISNh_TAG: u32 = mktag(b'1', b'S', b'N', b'h') as u32;
/// `MKTAG('E','A','C','S')`.
const EACS_TAG: u32 = mktag(b'E', b'A', b'C', b'S') as u32;
/// `MKTAG('1','S','N','d')` (1SNx data).
const ISNd_TAG: u32 = mktag(b'1', b'S', b'N', b'd') as u32;
/// `MKTAG('1','S','N','e')` (1SNx end).
const ISNe_TAG: u32 = mktag(b'1', b'S', b'N', b'e') as u32;
/// `MKTAG('P','T',0x0,0x0)`.
const PT00_TAG: u32 = mktag(b'P', b'T', 0x0, 0x0) as u32;
/// `MKTAG('G','S','T','R')`.
const GSTR_TAG: u32 = mktag(b'G', b'S', b'T', b'R') as u32;
/// `MKTAG('S','C','D','l')`.
const SCDl_TAG: u32 = mktag(b'S', b'C', b'D', b'l') as u32;
/// `MKTAG('S','C','E','l')`.
const SCEl_TAG: u32 = mktag(b'S', b'C', b'E', b'l') as u32;
/// `MKTAG('k','V','G','T')` (TGV I-frame).
const kVGT_TAG: u32 = mktag(b'k', b'V', b'G', b'T') as u32;
/// `MKTAG('f','V','G','T')` (TGV P-frame).
const fVGT_TAG: u32 = mktag(b'f', b'V', b'G', b'T') as u32;
/// `MKTAG('m','T','C','D')` (MDEC).
const mTCD_TAG: u32 = mktag(b'm', b'T', b'C', b'D') as u32;
/// `MKTAG('M','A','D','k')` (MAD I-frame).
const MADk_TAG: u32 = mktag(b'M', b'A', b'D', b'k') as u32;
/// `MKTAG('M','A','D','m')` (MAD P-frame).
const MADm_TAG: u32 = mktag(b'M', b'A', b'D', b'm') as u32;
/// `MKTAG('M','A','D','e')` (MAD lqp-frame).
const MADe_TAG: u32 = mktag(b'M', b'A', b'D', b'e') as u32;
/// `MKTAG('M','P','C','h')` (MPEG-2).
const MPCh_TAG: u32 = mktag(b'M', b'P', b'C', b'h') as u32;
/// `MKTAG('T','G','Q','s')` (TGQ I-frame, .TGQ files).
const TGQs_TAG: u32 = mktag(b'T', b'G', b'Q', b's') as u32;
/// `MKTAG('p','Q','G','T')` (TGQ I-frame, .UV files).
const pQGT_TAG: u32 = mktag(b'p', b'Q', b'G', b'T') as u32;
/// `MKTAG('p','I','Q','T')` (TQI/UV2 I-frame, .UV2/.WVE).
const pIQT_TAG: u32 = mktag(b'p', b'I', b'Q', b'T') as u32;
/// `MKTAG('M','V','h','d')`.
const MVhd_TAG: u32 = mktag(b'M', b'V', b'h', b'd') as u32;
/// `MKTAG('M','V','0','K')`.
const MV0K_TAG: u32 = mktag(b'M', b'V', b'0', b'K') as u32;
/// `MKTAG('M','V','0','F')`.
const MV0F_TAG: u32 = mktag(b'M', b'V', b'0', b'F') as u32;
/// `MKTAG('A','V','h','d')`.
const AVhd_TAG: u32 = mktag(b'A', b'V', b'h', b'd') as u32;
/// `MKTAG('A','V','0','K')`.
const AV0K_TAG: u32 = mktag(b'A', b'V', b'0', b'K') as u32;
/// `MKTAG('A','V','0','F')`.
const AV0F_TAG: u32 = mktag(b'A', b'V', b'0', b'F') as u32;
/// `MKTAG('M','V','I','h')` (CMV header).
const MVIh_TAG: u32 = mktag(b'M', b'V', b'I', b'h') as u32;
/// `MKTAG('M','V','I','f')` (CMV I-frame).
const MVIf_TAG: u32 = mktag(b'M', b'V', b'I', b'f') as u32;
/// `MKTAG('A','V','P','6')`.
const AVP6_TAG: u32 = mktag(b'A', b'V', b'P', b'6') as u32;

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

/// `read_arbitrary`: a big-endian word prefixed by its byte length.
fn read_arbitrary(io: &mut dyn AvioRead) -> u32 {
    let size = avio_r8(io);
    let mut word: u32 = 0;
    for _ in 0..size {
        let byte = avio_r8(io);
        word = word.wrapping_shl(8);
        word |= byte;
    }
    word
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, num, den)`: assigns the reduced
/// time base (and wrap bits) when the reduction is valid, otherwise leaves
/// the stream untouched.
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = pts_wrap_bits;
    }
}

/// `VideoProperties` (electronicarts.c).
#[derive(Debug, Clone, Copy, Default)]
struct VideoProperties {
    codec: i32,
    time_base: AVRational,
    width: i32,
    height: i32,
    nb_frames: i32,
    stream_index: i32,
}

/// `EaDemuxContext` plus the `merge_alpha` AVOption.
#[derive(Debug, Default)]
pub struct EaDemuxer {
    big_endian: bool,
    video: VideoProperties,
    alpha: VideoProperties,
    audio_codec: i32,
    audio_stream_index: i32,
    bytes: i32,
    sample_rate: i32,
    num_channels: i32,
    num_samples: i32,
    platform: i32,
    /// `merge_alpha` AVOption: return VP6 alpha in the main video stream.
    pub merge_alpha: bool,
}

impl EaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `process_audio_header_elements`. Returns 1 on success, 0 when the
    /// element list names an unsupported stream type (a non-fatal
    /// `avpriv_request_sample` upstream).
    fn process_audio_header_elements(&mut self, io: &mut dyn AvioRead) -> i32 {
        let mut in_header = true;
        let mut compression_type: i32 = -1;
        let mut revision: i32 = -1;
        let mut revision2: i32 = -1;

        self.bytes = 2;
        self.sample_rate = -1;
        self.num_channels = 1;

        while !io.avio_eof() && in_header {
            let byte = avio_r8(io);
            match byte {
                0xFD => {
                    // av_log(s, AV_LOG_DEBUG, "entered audio subheader\n");
                    let mut in_subheader = true;
                    while !io.avio_eof() && in_subheader {
                        let subbyte = avio_r8(io);
                        match subbyte {
                            0x80 => {
                                revision = read_arbitrary(io) as i32;
                            }
                            0x82 => {
                                self.num_channels = read_arbitrary(io) as i32;
                            }
                            0x83 => {
                                compression_type = read_arbitrary(io) as i32;
                            }
                            0x84 => {
                                self.sample_rate = read_arbitrary(io) as i32;
                            }
                            0x85 => {
                                self.num_samples = read_arbitrary(io) as i32;
                            }
                            0x8A => {
                                let _ = read_arbitrary(io);
                                in_subheader = false;
                            }
                            0xA0 => {
                                revision2 = read_arbitrary(io) as i32;
                            }
                            0xFF => {
                                // end of header block reached (within audio subheader)
                                in_subheader = false;
                                in_header = false;
                            }
                            _ => {
                                let _ = read_arbitrary(io);
                            }
                        }
                    }
                }
                0xFF => {
                    // end of header block reached
                    in_header = false;
                }
                0x1B => {
                    self.video.time_base = AVRational::new(1, read_arbitrary(io) as i32);
                }
                _ => {
                    let _ = read_arbitrary(io);
                }
            }
        }

        match compression_type {
            0 => self.audio_codec = AV_CODEC_ID_PCM_S16LE,
            7 => self.audio_codec = AV_CODEC_ID_ADPCM_EA,
            -1 => {
                match revision {
                    1 => self.audio_codec = AV_CODEC_ID_ADPCM_EA_R1,
                    2 => self.audio_codec = AV_CODEC_ID_ADPCM_EA_R2,
                    3 => self.audio_codec = AV_CODEC_ID_ADPCM_EA_R3,
                    -1 => {}
                    _ => {
                        // avpriv_request_sample(s, "stream type; revision=%i", revision);
                        return 0;
                    }
                }
                match revision2 {
                    8 => self.audio_codec = AV_CODEC_ID_PCM_S16LE_PLANAR,
                    10 => {
                        match revision {
                            -1 | 2 => self.audio_codec = AV_CODEC_ID_ADPCM_EA_R1,
                            3 => self.audio_codec = AV_CODEC_ID_ADPCM_EA_R2,
                            _ => {
                                // avpriv_request_sample(s, "stream type; revision=%i, revision2=%i", ...);
                                return 0;
                            }
                        }
                    }
                    15 | 16 => self.audio_codec = AV_CODEC_ID_MP3,
                    -1 => {}
                    _ => {
                        self.audio_codec = AV_CODEC_ID_NONE;
                        // avpriv_request_sample(s, "stream type; revision2=%i", revision2);
                        return 0;
                    }
                }
            }
            _ => {
                // avpriv_request_sample(s, "stream type; compression_type=%i", compression_type);
                return 0;
            }
        }

        if self.audio_codec == AV_CODEC_ID_NONE && self.platform == 0x01 {
            self.audio_codec = AV_CODEC_ID_ADPCM_PSX;
        }
        if self.sample_rate == -1 {
            self.sample_rate = if revision == 3 { 48000 } else { 22050 };
        }

        1
    }

    /// `process_audio_header_eacs`.
    fn process_audio_header_eacs(&mut self, io: &mut dyn AvioRead) {
        self.sample_rate = if self.big_endian {
            avio_rb32(io)
        } else {
            avio_rl32(io)
        } as i32;
        self.bytes = avio_r8(io) as i32; // 1=8-bit, 2=16-bit
        self.num_channels = avio_r8(io) as i32;
        let compression_type = avio_r8(io);
        avio_skip(io, 13);

        match compression_type {
            0 => match self.bytes {
                1 => self.audio_codec = AV_CODEC_ID_PCM_S8,
                2 => self.audio_codec = AV_CODEC_ID_PCM_S16LE,
                _ => {}
            },
            1 => {
                self.audio_codec = AV_CODEC_ID_PCM_MULAW;
                self.bytes = 1;
            }
            2 => self.audio_codec = AV_CODEC_ID_ADPCM_IMA_EA_EACS,
            _ => {
                // avpriv_request_sample(s, "stream type; audio compression_type=%i", ...);
            }
        }
    }

    /// `process_audio_header_sead`.
    fn process_audio_header_sead(&mut self, io: &mut dyn AvioRead) {
        self.sample_rate = avio_rl32(io) as i32;
        self.bytes = avio_rl32(io) as i32; // 1=8-bit, 2=16-bit
        self.num_channels = avio_rl32(io) as i32;
        self.audio_codec = AV_CODEC_ID_ADPCM_IMA_EA_SEAD;
    }

    /// `process_ea_header`. Returns 1 for a valid header, 0 for an unknown
    /// `1SNh` sub-header, or a negative AVERROR.
    fn process_ea_header(&mut self, io: &mut dyn AvioRead) -> i32 {
        let mut i = 0;
        while i < 5 && (self.audio_codec == AV_CODEC_ID_NONE || self.video.codec == AV_CODEC_ID_NONE)
        {
            let startpos = io.avio_tell();
            let mut err: i32 = 0;

            let blockid = avio_rl32(io);
            let mut size = avio_rl32(io);
            if i == 0 {
                self.big_endian = size > size.swap_bytes();
            }
            if self.big_endian {
                size = size.swap_bytes();
            }

            if size < 8 {
                // av_log(s, AV_LOG_ERROR, "chunk size too small\n");
                return AVERROR_INVALIDDATA;
            }

            match blockid {
                ISNh_TAG => {
                    if avio_rl32(io) != EACS_TAG {
                        // avpriv_request_sample(s, "unknown 1SNh headerid");
                        return 0;
                    }
                    self.process_audio_header_eacs(io);
                }
                SCHl_TAG | SHEN_TAG => {
                    let mut blockid = avio_rl32(io);
                    if blockid == GSTR_TAG {
                        avio_skip(io, 4);
                    } else if (blockid & 0xFF) != (PT00_TAG & 0xFF) {
                        blockid = avio_rl32(io);
                    }
                    self.platform = ((blockid >> 16) & 0xFF) as i32;
                    err = self.process_audio_header_elements(io);
                }
                SEAD_TAG => self.process_audio_header_sead(io),
                MVIh_TAG => process_video_header_cmv(io, &mut self.video),
                kVGT_TAG => self.video.codec = AV_CODEC_ID_TGV,
                mTCD_TAG => process_video_header_mdec(io, &mut self.video),
                MPCh_TAG => self.video.codec = AV_CODEC_ID_MPEG2VIDEO,
                pQGT_TAG | TGQs_TAG => {
                    self.video.codec = AV_CODEC_ID_TGQ;
                    if self.video.time_base.num == 0 {
                        self.video.time_base = AVRational::new(1, 15);
                    }
                }
                pIQT_TAG => {
                    self.video.codec = AV_CODEC_ID_TQI;
                    if self.video.time_base.num == 0 {
                        self.video.time_base = AVRational::new(1, 15);
                    }
                }
                MADk_TAG => {
                    self.video.codec = AV_CODEC_ID_MAD;
                    avio_skip(io, 6);
                    self.video.time_base = AVRational::new(avio_rl16(io) as i32, 1000);
                }
                MVhd_TAG => {
                    err = process_video_header_vp6(io, &mut self.video);
                }
                AVhd_TAG => {
                    err = process_video_header_vp6(io, &mut self.alpha);
                    if err >= 0 && self.video.codec == AV_CODEC_ID_VP6 && self.merge_alpha {
                        self.alpha.codec = 0;
                        self.video.codec = AV_CODEC_ID_VP6A;
                    }
                }
                _ => {}
            }

            if err < 0 {
                // av_log(s, AV_LOG_ERROR, "error parsing header: %i\n", err);
                return err;
            }

            let _ = io.avio_seek(startpos.wrapping_add(i64::from(size)), 0);
            i += 1;
        }

        let _ = io.avio_seek(0, 0);
        1
    }

    /// The `ISNd`/`SCDl`/`SNDC`/`SDEN` audio-data case of `ea_read_packet`.
    /// Returns `Ok(false)` for the `if (!chunk_size) continue;` path.
    ///
    /// `num_channels` is guaranteed to be 1 or 2 here: `ea_read_header`
    /// rejects other values before an audio stream (and codec) is created.
    fn audio_chunk(
        &mut self,
        io: &mut dyn AvioRead,
        pkt: &mut AVPacket,
        mut chunk_size: u32,
        partial_packet: &mut bool,
        num_samples: &mut i32,
    ) -> Result<bool, i32> {
        if self.audio_codec == AV_CODEC_ID_NONE {
            avio_skip(io, i64::from(chunk_size));
            return Ok(false);
        }
        if self.audio_codec == AV_CODEC_ID_PCM_S16LE_PLANAR || self.audio_codec == AV_CODEC_ID_MP3 {
            if chunk_size < 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            *num_samples = avio_rl32(io) as i32;
            avio_skip(io, 8);
            chunk_size -= 12;
        } else if self.audio_codec == AV_CODEC_ID_ADPCM_PSX {
            if chunk_size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 8);
            chunk_size -= 8;
        }

        if *partial_packet {
            // avpriv_request_sample(s, "video header followed by audio packet");
            // av_packet_unref(pkt);
            *pkt = AVPacket::new(&[]);
            *partial_packet = false;
        }

        if chunk_size == 0 {
            return Ok(false);
        }

        let mut p = av_get_packet(io, chunk_size as i32)?;
        p.stream_index = self.audio_stream_index;

        match self.audio_codec {
            AV_CODEC_ID_ADPCM_EA
            | AV_CODEC_ID_ADPCM_EA_R1
            | AV_CODEC_ID_ADPCM_EA_R2
            | AV_CODEC_ID_ADPCM_IMA_EA_EACS
            | AV_CODEC_ID_ADPCM_EA_R3 => {
                if p.size() < 4 {
                    // av_log(s, AV_LOG_ERROR, "Packet is too short\n");
                    return Err(AVERROR_INVALIDDATA);
                }
                let d = p.data();
                p.duration = if self.audio_codec == AV_CODEC_ID_ADPCM_EA_R3 {
                    i64::from(u32::from_be_bytes([d[0], d[1], d[2], d[3]]))
                } else {
                    i64::from(u32::from_le_bytes([d[0], d[1], d[2], d[3]]))
                };
            }
            AV_CODEC_ID_ADPCM_IMA_EA_SEAD => {
                p.duration = i64::from(p.size() as i32) * 2 / i64::from(self.num_channels);
            }
            AV_CODEC_ID_PCM_S16LE_PLANAR | AV_CODEC_ID_MP3 => {
                p.duration = i64::from(*num_samples);
            }
            AV_CODEC_ID_ADPCM_PSX => {
                p.duration = i64::from(chunk_size / (16 * self.num_channels as u32)) * 28;
            }
            _ => {
                p.duration = i64::from(chunk_size / ((self.bytes * self.num_channels) as u32));
            }
        }

        *pkt = p;
        Ok(true)
    }
}

/// `init_video_stream`. The local `avformat_new_stream` is infallible, so
/// the upstream `AVERROR(ENOMEM)` return is unreachable.
fn init_video_stream(ctx: &mut AVFormatContext, video: &mut VideoProperties) {
    if video.codec == AV_CODEC_ID_NONE {
        return;
    }

    // initialize the video decoder stream
    let st = ctx.new_stream();
    video.stream_index = st.index;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = video.codec;
    // parsing is necessary to make FFmpeg generate correct timestamps:
    // ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS for MPEG2VIDEO
    // (not modelled; the local AVStream has no parser slot).
    st.codecpar.codec_tag = 0; // no fourcc
    st.codecpar.width = video.width;
    st.codecpar.height = video.height;
    st.duration = i64::from(video.nb_frames);
    st.nb_frames = i64::from(video.nb_frames);
    if video.time_base.num != 0 {
        set_pts_info(
            st,
            64,
            video.time_base.num as u32,
            video.time_base.den as u32,
        );
    }
    st.r_frame_rate = video.time_base.inv_q();
    st.avg_frame_rate = video.time_base.inv_q();
}

/// `process_video_header_mdec`.
fn process_video_header_mdec(io: &mut dyn AvioRead, video: &mut VideoProperties) {
    avio_skip(io, 4);
    video.width = avio_rl16(io) as i32;
    video.height = avio_rl16(io) as i32;
    if video.time_base.num == 0 {
        video.time_base = AVRational::new(1, 15);
    }
    video.codec = AV_CODEC_ID_MDEC;
}

/// `process_video_header_vp6`. Returns 1 on success, `AVERROR_INVALIDDATA`
/// for an invalid time base.
fn process_video_header_vp6(io: &mut dyn AvioRead, video: &mut VideoProperties) -> i32 {
    avio_skip(io, 8);
    video.nb_frames = avio_rl32(io) as i32;
    avio_skip(io, 4);
    video.time_base.den = avio_rl32(io) as i32;
    video.time_base.num = avio_rl32(io) as i32;
    if video.time_base.den <= 0 || video.time_base.num <= 0 {
        // av_log(s, AV_LOG_ERROR, "Timebase is invalid\n");
        return AVERROR_INVALIDDATA;
    }
    video.codec = AV_CODEC_ID_VP6;
    1
}

/// `process_video_header_cmv`.
fn process_video_header_cmv(io: &mut dyn AvioRead, video: &mut VideoProperties) {
    avio_skip(io, 10);
    let fps = avio_rl16(io);
    if fps != 0 {
        video.time_base = AVRational::new(1, fps as i32);
    }
    video.codec = AV_CODEC_ID_CMV;
}

/// `ea_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |i: usize| {
        u32::from(b(i))
            | (u32::from(b(i + 1)) << 8)
            | (u32::from(b(i + 2)) << 16)
            | (u32::from(b(i + 3)) << 24)
    };
    match rl32(0) {
        ISNh_TAG | SCHl_TAG | SEAD_TAG | SHEN_TAG | kVGT_TAG | MADk_TAG | MPCh_TAG | MVhd_TAG
        | MVIh_TAG | AVP6_TAG => {}
        _ => return 0,
    }
    let mut size = rl32(4);
    let big_endian = size > 0x000F_FFFF;
    if big_endian {
        size = size.swap_bytes();
    }
    if size > 0xF_FFFF || size < 8 {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

impl InputFormat for EaDemuxer {
    /// `ea_probe`.
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ea"
    }

    fn long_name(&self) -> &'static str {
        "Electronic Arts Multimedia"
    }

    /// `ea_read_header`.
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if self.process_ea_header(io) <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.format_name = "ea".to_string();
        ctx.format_long_name = "Electronic Arts Multimedia".to_string();

        init_video_stream(ctx, &mut self.video);
        init_video_stream(ctx, &mut self.alpha);

        if self.audio_codec != AV_CODEC_ID_NONE {
            let mut valid = true;
            if self.num_channels <= 0 || self.num_channels > 2 {
                // av_log(s, AV_LOG_WARNING, "Unsupported number of channels: %d\n", ...);
                valid = false;
            } else if self.sample_rate <= 0 {
                // av_log(s, AV_LOG_ERROR, "Unsupported sample rate: %d\n", ...);
                valid = false;
            } else if self.bytes <= 0 || self.bytes > 2 {
                // av_log(s, AV_LOG_ERROR, "Invalid number of bytes per sample: %d\n", ...);
                valid = false;
            }
            if valid {
                // initialize the audio decoder stream
                let st = ctx.new_stream();
                set_pts_info(st, 33, 1, self.sample_rate as u32);
                st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                st.codecpar.codec_id = self.audio_codec;
                st.codecpar.codec_tag = 0; // no tag
                st.codecpar.ch_layout.nb_channels = self.num_channels;
                st.codecpar.sample_rate = self.sample_rate;
                st.codecpar.bits_per_coded_sample = self.bytes * 8;
                st.codecpar.bit_rate = i64::from(self.num_channels)
                    * i64::from(st.codecpar.sample_rate)
                    * i64::from(st.codecpar.bits_per_coded_sample)
                    / 4;
                st.codecpar.block_align = self.num_channels * st.codecpar.bits_per_coded_sample;
                self.audio_stream_index = st.index;
                st.start_time = 0;
                return Ok(());
            }
        }
        // no_audio:
        self.audio_codec = AV_CODEC_ID_NONE;

        if self.video.codec == AV_CODEC_ID_NONE {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `ea_read_packet`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = AVPacket::new(&[]);
        let mut partial_packet = false;
        let mut hit_end = false;
        let mut ret: i32 = 0;
        let mut packet_read = false;
        let mut key = 0i32;
        let mut num_samples: i32 = 0;

        while (!packet_read && !hit_end) || partial_packet {
            let chunk_type = avio_rl32(io);
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let mut chunk_size = if self.big_endian {
                avio_rb32(io)
            } else {
                avio_rl32(io)
            };
            if chunk_size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            chunk_size -= 8;

            match chunk_type {
                /* audio data */
                ISNh_TAG => {
                    // header chunk also contains data; skip over the header portion
                    if chunk_size < 32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    avio_skip(io, 32);
                    chunk_size -= 32;
                    // fallthrough
                    if !self.audio_chunk(
                        io,
                        &mut pkt,
                        chunk_size,
                        &mut partial_packet,
                        &mut num_samples,
                    )? {
                        continue;
                    }
                    packet_read = true;
                }
                ISNd_TAG | SCDl_TAG | SNDC_TAG | SDEN_TAG => {
                    if !self.audio_chunk(
                        io,
                        &mut pkt,
                        chunk_size,
                        &mut partial_packet,
                        &mut num_samples,
                    )? {
                        continue;
                    }
                    packet_read = true;
                }

                /* ending tag */
                0 | ISNe_TAG | SCEl_TAG | SEND_TAG | SEEN_TAG => {
                    while !io.avio_eof() {
                        let tag = avio_rl32(io);

                        if tag == ISNh_TAG || tag == SCHl_TAG || tag == SEAD_TAG || tag == SHEN_TAG
                        {
                            avio_skip(io, -4);
                            break;
                        }
                    }
                    if io.avio_eof() {
                        ret = AVERROR_EOF;
                    }
                    hit_end = true;
                }

                /* video data */
                MVIh_TAG
                | kVGT_TAG
                | pQGT_TAG
                | TGQs_TAG
                | MADk_TAG
                | MVIf_TAG
                | fVGT_TAG
                | MADm_TAG
                | MADe_TAG
                | mTCD_TAG
                | MV0K_TAG
                | AV0K_TAG
                | MPCh_TAG
                | pIQT_TAG
                | MV0F_TAG
                | AV0F_TAG => {
                    if matches!(
                        chunk_type,
                        MVIh_TAG
                            | kVGT_TAG
                            | pQGT_TAG
                            | TGQs_TAG
                            | MADk_TAG
                            | MV0K_TAG
                            | AV0K_TAG
                            | MPCh_TAG
                            | pIQT_TAG
                    ) {
                        key = pkt_flag::KEY;
                    }
                    if matches!(
                        chunk_type,
                        MVIh_TAG
                            | kVGT_TAG
                            | pQGT_TAG
                            | TGQs_TAG
                            | MADk_TAG
                            | MVIf_TAG
                            | fVGT_TAG
                            | MADm_TAG
                            | MADe_TAG
                    ) {
                        if chunk_size > i32::MAX as u32 - 8 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let _ = io.avio_seek(-8, 1); // include chunk preamble
                        chunk_size += 8;
                    } else if chunk_type == mTCD_TAG {
                        if chunk_size < 8 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        avio_skip(io, 8); // skip ea DCT header
                        chunk_size -= 8;
                    }
                    if chunk_size == 0 {
                        continue;
                    }
                    if chunk_size > i32::MAX as u32 - 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let vp6a = self.video.codec == AV_CODEC_ID_VP6A
                        && (chunk_type == MV0F_TAG || chunk_type == MV0K_TAG);

                    if partial_packet {
                        ret = av_append_packet(io, &mut pkt, chunk_size as i32)?;
                    } else {
                        if vp6a {
                            let _ = io.avio_seek(-3, 1);
                        }
                        let size = chunk_size as i32 + if vp6a { 3 } else { 0 };
                        let mut p = av_get_packet(io, size)?;
                        if vp6a {
                            // AV_WB24(pkt->data, chunk_size)
                            let d = p.make_writable();
                            d[0] = (chunk_size >> 16) as u8;
                            d[1] = (chunk_size >> 8) as u8;
                            d[2] = chunk_size as u8;
                        }
                        ret = p.size() as i32;
                        pkt = p;
                    }
                    packet_read = true;

                    partial_packet = vp6a || chunk_type == MVIh_TAG;
                    if self.alpha.codec != AV_CODEC_ID_NONE
                        && (chunk_type == AV0K_TAG || chunk_type == AV0F_TAG)
                    {
                        pkt.stream_index = self.alpha.stream_index;
                    } else {
                        pkt.stream_index = self.video.stream_index;
                    }
                    pkt.flags |= key;
                }

                _ => {
                    avio_skip(io, i64::from(chunk_size));
                }
            }
        }

        if ret >= 0 && hit_end && !packet_read {
            return Err(AVERROR_EAGAIN);
        }
        if ret < 0 {
            return Err(ret);
        }

        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = ctx
            .streams
            .get(pkt.stream_index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
