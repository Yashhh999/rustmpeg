//! MPEG-4 elementary stream descriptor (`esds`) parsing for the CAF `kuki`
//! chunk — literal port of `libavformat/mov_esds.c` plus the descriptor
//! helpers it calls from `libavformat/isom.c` (`ff_mp4_read_descr_len`,
//! `ff_mp4_read_descr`, `ff_mp4_parse_es_descr`,
//! `ff_mp4_read_dec_config_descr`) and the `ff_mp4_obj_type` /
//! `mp4_audio_types` codec tag tables.
//!
//! # Mapping
//!
//! * `AVFormatContext *fc` + `AVStream *st` collapse into
//!   `&mut AVCodecParameters`: the C code only touches
//!   `fc->streams[fc->nb_streams-1]->codecpar`, and the CAF caller already
//!   guarantees stream 0 exists.
//! * `AVIOContext *pb` is `&mut dyn AvioRead`; like C, short reads are not
//!   errors (`avio_r8` returns 0 at EOF), only a failing `avio_read` is
//!   propagated.
//! * `avpriv_mpeg4audio_get_config2()` is
//!   [`rustmpeg_codec_core::mpeg4audio::avpriv_mpeg4audio_get_config2`].
//! * `av_log()` calls are not emitted (no log context threaded through).
//!
//! # Traps
//!
//! * `ff_mov_read_esds` returns the `ff_mp4_read_dec_config_descr` status
//!   only when the second descriptor is a DecoderConfig descriptor; the CAF
//!   demuxer ignores that return value and instead rejects the cookie when
//!   no extradata was produced or the codec id is no longer AAC.
//! * Object type 0x69/0x6b deliberately leaves the DecSpecific payload
//!   unread (`return 0` before `ff_get_extradata`), so the cookie is
//!   rejected by the caller for those MPEG audio types.
//! * `ff_get_extradata` frees any previous extradata before reading and
//!   clears it again on a short read.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::mpeg4audio::{self, aot, MPEG4AudioConfig};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::intreadwrite::{av_rb16, av_rb24, av_rb32};
use rustmpeg_util::AVERROR_INVALIDDATA;

/// `MP4ESDescrTag` (isom.h).
pub const MP4_ES_DESCR_TAG: i32 = 0x03;
/// `MP4DecConfigDescrTag` (isom.h).
pub const MP4_DEC_CONFIG_DESCR_TAG: i32 = 0x04;
/// `MP4DecSpecificDescrTag` (isom.h).
pub const MP4_DEC_SPECIFIC_DESCR_TAG: i32 = 0x05;
/// `MP4SLDescrTag` (isom.h).
pub const MP4_SL_DESCR_TAG: i32 = 0x06;

/// `ff_mpa_freq_tab[3]` (`mpegaudiodata.c`).
const FF_MPA_FREQ_TAB: [i32; 3] = [44100, 48000, 32000];

/// `ff_mp4_obj_type[]` (`isom.c`, upstream order: first match wins).
pub const FF_MP4_OBJ_TYPE: &[(i32, u32)] = &[
    (AV_CODEC_ID_MOV_TEXT, 0x08),
    (AV_CODEC_ID_MPEG4, 0x20),
    (AV_CODEC_ID_H264, 0x21),
    (AV_CODEC_ID_HEVC, 0x23),
    (AV_CODEC_ID_VVC, 0x33),
    (AV_CODEC_ID_AAC, 0x40),
    (AV_CODEC_ID_MP4ALS, 0x40), /* 14496-3 ALS */
    (AV_CODEC_ID_MPEG2VIDEO, 0x61), /* MPEG-2 Main */
    (AV_CODEC_ID_MPEG2VIDEO, 0x60), /* MPEG-2 Simple */
    (AV_CODEC_ID_MPEG2VIDEO, 0x62), /* MPEG-2 SNR */
    (AV_CODEC_ID_MPEG2VIDEO, 0x63), /* MPEG-2 Spatial */
    (AV_CODEC_ID_MPEG2VIDEO, 0x64), /* MPEG-2 High */
    (AV_CODEC_ID_MPEG2VIDEO, 0x65), /* MPEG-2 422 */
    (AV_CODEC_ID_AAC, 0x66), /* MPEG-2 AAC Main */
    (AV_CODEC_ID_AAC, 0x67), /* MPEG-2 AAC Low */
    (AV_CODEC_ID_AAC, 0x68), /* MPEG-2 AAC SSR */
    (AV_CODEC_ID_MP3, 0x69), /* 13818-3 */
    (AV_CODEC_ID_MP2, 0x69), /* 11172-3 */
    (AV_CODEC_ID_MPEG1VIDEO, 0x6A), /* 11172-2 */
    (AV_CODEC_ID_MP3, 0x6B), /* 11172-3 */
    (AV_CODEC_ID_MJPEG, 0x6C), /* 10918-1 */
    (AV_CODEC_ID_PNG, 0x6D),
    (AV_CODEC_ID_JPEG2000, 0x6E), /* 15444-1 */
    (AV_CODEC_ID_VC1, 0xA3),
    (AV_CODEC_ID_DIRAC, 0xA4),
    (AV_CODEC_ID_AC3, 0xA5),
    (AV_CODEC_ID_EAC3, 0xA6),
    (AV_CODEC_ID_DTS, 0xA9), /* mp4ra.org */
    (AV_CODEC_ID_OPUS, 0xAD), /* mp4ra.org */
    (AV_CODEC_ID_VP9, 0xB1), /* mp4ra.org */
    (AV_CODEC_ID_TSCC2, 0xD0), /* nonstandard, camtasia uses it */
    (AV_CODEC_ID_EVRC, 0xD1), /* nonstandard, pvAuthor uses it */
    (AV_CODEC_ID_VORBIS, 0xDD), /* nonstandard, gpac uses it */
    (AV_CODEC_ID_DVD_SUBTITLE, 0xE0), /* nonstandard, see unsupported-embedded-subs-2.mp4 */
    (AV_CODEC_ID_QCELP, 0xE1),
    (AV_CODEC_ID_MPEG4SYSTEMS, 0x01),
    (AV_CODEC_ID_MPEG4SYSTEMS, 0x02),
];

/// `mp4_audio_types[]` (`isom.c`).
pub const MP4_AUDIO_TYPES: &[(i32, u32)] = &[
    (AV_CODEC_ID_MP3ON4, aot::AOT_PS as u32), /* old mp3on4 draft */
    (AV_CODEC_ID_MP3ON4, aot::AOT_L1 as u32), /* layer 1 */
    (AV_CODEC_ID_MP3ON4, aot::AOT_L2 as u32), /* layer 2 */
    (AV_CODEC_ID_MP3ON4, aot::AOT_L3 as u32), /* layer 3 */
    (AV_CODEC_ID_MP4ALS, aot::AOT_ALS as u32), /* MPEG-4 ALS */
];

/// `ff_codec_get_id(const AVCodecTag *tags, unsigned int tag)`.
#[must_use]
pub fn ff_codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `avio_r8` (returns 0 at EOF, like C).
fn r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_read` into `buf`, returning the byte count (C semantics: stops at
/// EOF or on error, leaving the rest of `buf` zeroed by the caller).
fn read_bytes(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let mut off = 0usize;
    while off < buf.len() {
        match io.avio_read(&mut buf[off..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => off += n,
        }
    }
    off
}

/// `avio_rb16`.
fn rb16(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 2];
    read_bytes(io, &mut b);
    u32::from(av_rb16(&b))
}

/// `avio_rb24`.
fn rb24(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 3];
    read_bytes(io, &mut b);
    av_rb24(&b)
}

/// `avio_rb32`.
fn rb32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_bytes(io, &mut b);
    av_rb32(&b)
}

/// `avio_skip` for a forward offset.
fn skip(io: &mut dyn AvioRead, n: i64) {
    if n <= 0 {
        return;
    }
    let pos = io.avio_tell();
    let _ = io.avio_seek(pos.saturating_add(n), 0);
}

/// `ff_mp4_read_descr_len(AVIOContext *pb)`.
#[must_use]
pub fn ff_mp4_read_descr_len(io: &mut dyn AvioRead) -> i32 {
    let mut len: i32 = 0;
    for _ in 0..4 {
        let c = r8(io);
        len = (len << 7) | i32::from(c & 0x7f);
        if c & 0x80 == 0 {
            break;
        }
    }
    len
}

/// `ff_mp4_read_descr(void *logctx, AVIOContext *pb, int *tag)`.
#[must_use]
pub fn ff_mp4_read_descr(io: &mut dyn AvioRead, tag: &mut i32) -> i32 {
    *tag = i32::from(r8(io));
    ff_mp4_read_descr_len(io)
}

/// `ff_mp4_parse_es_descr(AVIOContext *pb, int *es_id)`.
pub fn ff_mp4_parse_es_descr(io: &mut dyn AvioRead, es_id: Option<&mut i32>) {
    let id = rb16(io) as i32;
    if let Some(es_id) = es_id {
        *es_id = id;
    }
    let flags = r8(io);
    if flags & 0x80 != 0 {
        // streamDependenceFlag
        rb16(io);
    }
    if flags & 0x40 != 0 {
        // URL_Flag
        let len = r8(io);
        skip(io, i64::from(len));
    }
    if flags & 0x20 != 0 {
        // OCRstreamFlag
        rb16(io);
    }
}

/// `ff_mp4_read_dec_config_descr(void *logctx, AVStream *st, AVIOContext *pb)`.
pub fn ff_mp4_read_dec_config_descr(io: &mut dyn AvioRead, par: &mut AVCodecParameters) -> i32 {
    let object_type_id = r8(io);
    r8(io); // stream type
    rb24(io); // buffer size db
    rb32(io); // rc_max_rate

    par.bit_rate = i64::from(rb32(io)); // avg bitrate

    let codec_id = ff_codec_get_id(FF_MP4_OBJ_TYPE, u32::from(object_type_id));
    if codec_id != AV_CODEC_ID_NONE {
        par.codec_id = codec_id;
    }

    let mut tag = 0i32;
    let len = ff_mp4_read_descr(io, &mut tag);
    if tag == MP4_DEC_SPECIFIC_DESCR_TAG {
        // As per 14496-3:2009 9.D.2.2, No decSpecificInfo is defined
        // for MPEG-1 Audio or MPEG-2 Audio; MPEG-2 AAC excluded.
        if object_type_id == 0x69 || object_type_id == 0x6b {
            return 0;
        }
        if len == 0 || (len as u32 as u64) > (1 << 30) {
            return AVERROR_INVALIDDATA;
        }

        // ff_get_extradata(): allocate, read (avio_read fills unless
        // EOF/error), and clear on a short read.
        let size = len as usize;
        par.extradata = vec![0u8; size];
        let mut off = 0usize;
        while off < size {
            match io.avio_read(&mut par.extradata[off..]) {
                Ok(0) => break,
                Ok(n) => off += n,
                Err(e) => {
                    par.extradata.clear();
                    return e;
                }
            }
        }
        if off != size {
            par.extradata.clear();
            return AVERROR_INVALIDDATA;
        }

        if par.codec_id == AV_CODEC_ID_AAC {
            let mut cfg = MPEG4AudioConfig::default();
            let ret = mpeg4audio::avpriv_mpeg4audio_get_config2(
                &mut cfg,
                &par.extradata,
                par.extradata.len(),
                true,
            );
            if ret < 0 {
                return ret;
            }
            if cfg.channels != par.ch_layout.nb_channels {
                // av_channel_layout_uninit() + AV_CHANNEL_ORDER_UNSPEC.
                par.ch_layout = ChannelLayout {
                    mask: 0,
                    nb_channels: cfg.channels,
                };
            }
            if cfg.object_type == aot::AOT_PS && cfg.sampling_index < 3 {
                // old mp3on4
                par.sample_rate = FF_MPA_FREQ_TAB[cfg.sampling_index as usize];
            } else if cfg.ext_sample_rate != 0 {
                par.sample_rate = cfg.ext_sample_rate;
            } else {
                par.sample_rate = cfg.sample_rate;
            }
            match cfg.object_type {
                aot::AOT_AAC_MAIN
                | aot::AOT_AAC_LC
                | aot::AOT_AAC_SSR
                | aot::AOT_AAC_LTP
                | aot::AOT_ER_AAC_LC
                | aot::AOT_ER_AAC_LD
                | aot::AOT_ER_AAC_ELD
                | aot::AOT_USAC => {
                    par.frame_size = cfg.frame_length;
                }
                _ => {}
            }
            let id = ff_codec_get_id(MP4_AUDIO_TYPES, cfg.object_type as u32);
            par.codec_id = if id != AV_CODEC_ID_NONE {
                id
            } else {
                AV_CODEC_ID_AAC
            };
        }
    }
    0
}

/// `ff_mov_read_esds(AVFormatContext *fc, AVIOContext *pb)`.
pub fn ff_mov_read_esds(io: &mut dyn AvioRead, par: &mut AVCodecParameters) -> i32 {
    let mut tag = 0i32;
    let mut ret = 0i32;

    rb32(io); // version + flags
    let _ = ff_mp4_read_descr(io, &mut tag);
    if tag == MP4_ES_DESCR_TAG {
        ff_mp4_parse_es_descr(io, None);
    } else {
        rb16(io); // ID
    }

    let _ = ff_mp4_read_descr(io, &mut tag);
    if tag == MP4_DEC_CONFIG_DESCR_TAG {
        ret = ff_mp4_read_dec_config_descr(io, par);
    }

    ret
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// esds payload extracted from a real ffmpeg 9.1 m4a (stereo AAC-LC
    /// 44.1 kHz): version/flags, ES, DecConfig(0x40), DecSpecific(5 bytes
    /// `12 10 56 e5 00`), SL.
    const REAL_ESDS: &[u8] = &[
        0x00, 0x00, 0x00, 0x00, 0x03, 0x80, 0x80, 0x80, 0x25, 0x00, 0x01, 0x00, 0x04, 0x80, 0x80,
        0x80, 0x17, 0x40, 0x15, 0x00, 0x00, 0x00, 0x00, 0x01, 0x77, 0x00, 0x00, 0x00, 0xbb, 0xe0,
        0x05, 0x80, 0x80, 0x80, 0x05, 0x12, 0x10, 0x56, 0xe5, 0x00, 0x06, 0x80, 0x80, 0x80, 0x01,
        0x02,
    ];

    fn aac_par() -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        par.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: 1,
        };
        par.sample_rate = 8000;
        par
    }

    #[test]
    fn real_esds_updates_aac_parameters() {
        let mut io = MemoryIo::from_slice(REAL_ESDS);
        let mut par = aac_par();
        assert_eq!(ff_mov_read_esds(&mut io, &mut par), 0);
        assert_eq!(par.codec_id, AV_CODEC_ID_AAC);
        assert_eq!(par.extradata, vec![0x12, 0x10, 0x56, 0xe5, 0x00]);
        assert_eq!(par.sample_rate, 44100);
        assert_eq!(par.ch_layout.nb_channels, 2);
        assert_eq!(par.ch_layout.mask, 0);
        assert_eq!(par.frame_size, 1024);
        assert_eq!(par.bit_rate, 0xbbe0);
        // ff_mov_read_esds stops after DecConfig; the trailing SL descriptor
        // is skipped by the CAF caller (`skip = size - consumed`).
        assert_eq!(io.avio_tell(), REAL_ESDS.len() as i64 - 6);
    }

    #[test]
    fn es_descr_url_flag_is_skipped() {
        // ES descriptor with URL_Flag: flags 0x40, url len 2 ("ab").
        let mut data = vec![0u8; 4]; // version + flags
        data.extend_from_slice(&[MP4_ES_DESCR_TAG as u8, 0x16]);
        data.extend_from_slice(&[0x00, 0x01, 0x40, 0x02, b'a', b'b']);
        data.extend_from_slice(&[MP4_DEC_CONFIG_DESCR_TAG as u8, 0x11]);
        data.extend_from_slice(&[0x40, 0x15, 0, 0, 0, 0, 1, 0x77, 0, 0, 0, 0xbb, 0xe0]);
        data.extend_from_slice(&[MP4_DEC_SPECIFIC_DESCR_TAG as u8, 0x02, 0x12, 0x10]);
        let mut io = MemoryIo::from_slice(&data);
        let mut par = aac_par();
        assert_eq!(ff_mov_read_esds(&mut io, &mut par), 0);
        assert_eq!(par.extradata, vec![0x12, 0x10]);
        assert_eq!(par.sample_rate, 44100);
        assert_eq!(par.ch_layout.nb_channels, 2);
        assert_eq!(par.frame_size, 1024);
    }

    #[test]
    fn mpeg_audio_object_type_leaves_no_extradata() {
        let mut data = vec![0u8; 4];
        data.extend_from_slice(&[MP4_ES_DESCR_TAG as u8, 0x03, 0x00, 0x01, 0x00]);
        data.extend_from_slice(&[MP4_DEC_CONFIG_DESCR_TAG as u8, 0x0d]);
        data.extend_from_slice(&[0x69, 0x15, 0, 0, 0, 0, 1, 0x77, 0, 0, 0, 0xbb, 0xe0]);
        data.extend_from_slice(&[MP4_DEC_SPECIFIC_DESCR_TAG as u8, 0x04, 1, 2, 3, 4]);
        let mut io = MemoryIo::from_slice(&data);
        let mut par = aac_par();
        assert_eq!(ff_mov_read_esds(&mut io, &mut par), 0);
        assert_eq!(par.codec_id, AV_CODEC_ID_MP3);
        assert!(par.extradata.is_empty());
        // The specific config payload is deliberately left unread.
        assert_eq!(io.avio_tell(), (data.len() - 4) as i64);
    }

    #[test]
    fn zero_length_specific_config_is_invalid() {
        let mut data = vec![0u8; 4];
        data.extend_from_slice(&[MP4_ES_DESCR_TAG as u8, 0x03, 0x00, 0x01, 0x00]);
        data.extend_from_slice(&[MP4_DEC_CONFIG_DESCR_TAG as u8, 0x0d]);
        data.extend_from_slice(&[0x40, 0x15, 0, 0, 0, 0, 1, 0x77, 0, 0, 0, 0xbb, 0xe0]);
        data.extend_from_slice(&[MP4_DEC_SPECIFIC_DESCR_TAG as u8, 0x00]);
        let mut io = MemoryIo::from_slice(&data);
        let mut par = aac_par();
        assert_eq!(ff_mov_read_esds(&mut io, &mut par), AVERROR_INVALIDDATA);
        assert!(par.extradata.is_empty());
    }

    #[test]
    fn truncation_reads_zeros_like_c() {
        // Only version/flags + a partial ES descriptor: C reads zeroes past
        // EOF, so the second descriptor tag is 0 and nothing is allocated.
        let data = [0u8, 0, 0, 0, MP4_ES_DESCR_TAG as u8, 0x03];
        let mut io = MemoryIo::from_slice(&data);
        let mut par = aac_par();
        assert_eq!(ff_mov_read_esds(&mut io, &mut par), 0);
        assert!(par.extradata.is_empty());
        assert_eq!(par.codec_id, AV_CODEC_ID_AAC);
    }
}
