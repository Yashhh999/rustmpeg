//! RIFF codec-tag tables and `riffdec.c`/`riff.c` helpers used by the
//! Matroska demuxer for `V_MS/VFW/FOURCC` and `A_MS/ACM` tracks, ported
//! literally from FFmpeg release/9.1:
//!
//! - `ff_codec_bmp_tags`, `ff_codec_movvideo_tags` and
//!   `ff_codec_movaudio_tags` (riff.c / isom_tags.c), complete upstream
//!   tables in upstream order.
//! - `ff_codec_wav_tags` and `ff_codec_wav_guids` (riff.c).
//! - `ff_codec_get_id`, `ff_toupper4`, `ff_get_pcm_codec_id`
//!   (libavformat/utils.c).
//! - `ff_wav_codec_get_id`, `parse_waveformatex`, `compute_bitrate`,
//!   `ff_get_wav_header` (libavformat/riffdec.c).

use rustmpeg_codec_core::avcodec::av_get_bits_per_sample;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::utils::av_get_audio_frame_duration2;
use rustmpeg_util::{averror, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};

/// `AVCodecTag { id, tag }`.
pub type CodecTag = (i32, u32);

/// `mktag` over four bytes (upstream `MKTAG` for a tag table).
#[must_use]
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `ff_codec_bmp_tags` (upstream order).
pub const BMP_TAGS : &[CodecTag] = &[
    (AV_CODEC_ID_H264, mktag(b'H', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'h', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'X', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'x', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'c', b'1')),
    (AV_CODEC_ID_H264, mktag(b'D', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, mktag(b'S', b'M', b'V', b'2')),
    (AV_CODEC_ID_H264, mktag(b'V', b'S', b'S', b'H')),
    (AV_CODEC_ID_H264, mktag(b'Q', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'V', b'2', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'G', b'A', b'V', b'C')),
    (AV_CODEC_ID_H264, mktag(b'U', b'M', b'S', b'V')),
    (AV_CODEC_ID_H264, mktag(b't', b's', b'h', b'd')),
    (AV_CODEC_ID_H264, mktag(b'I', b'N', b'M', b'C')),
    (AV_CODEC_ID_H263, mktag(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'X', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'T', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'L', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'V', b'X', b'1', b'K')),
    (AV_CODEC_ID_H263, mktag(b'Z', b'y', b'G', b'o')),
    (AV_CODEC_ID_H263, mktag(b'M', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'l', b's', b'v', b'm')),
    (AV_CODEC_ID_H263P, mktag(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263I, mktag(b'I', b'2', b'6', b'3')),
    (AV_CODEC_ID_H261, mktag(b'H', b'2', b'6', b'1')),
    (AV_CODEC_ID_H263, mktag(b'U', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b'V', b'S', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'F', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'V', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'X', b'5', b'0')),
    (AV_CODEC_ID_MPEG4, mktag(b'X', b'V', b'I', b'D')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'P', b'4', b'S')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'4', b'S', b'2')),
    (AV_CODEC_ID_MPEG4, mktag(0x04, 0x00, 0x00, 0x00)),
    (AV_CODEC_ID_MPEG4, mktag(b'Z', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'V', b'1')),
    (AV_CODEC_ID_MPEG4, mktag(b'B', b'L', b'Z', b'0')),
    (AV_CODEC_ID_MPEG4, mktag(b'm', b'p', b'4', b'v')),
    (AV_CODEC_ID_MPEG4, mktag(b'U', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'W', b'V', b'1', b'F')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'E', b'D', b'G')),
    (AV_CODEC_ID_MPEG4, mktag(b'R', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'3', b'I', b'V', b'2')),
    (AV_CODEC_ID_MPEG4, mktag(b'W', b'A', b'W', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'F', b'F', b'D', b'S')),
    (AV_CODEC_ID_MPEG4, mktag(b'F', b'V', b'F', b'W')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'C', b'O', b'D')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'V', b'X', b'M')),
    (AV_CODEC_ID_MPEG4, mktag(b'P', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'X', b'G', b'M')),
    (AV_CODEC_ID_MPEG4, mktag(b'V', b'I', b'D', b'M')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'4', b'T', b'3')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'E', b'O', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'2', b'6', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'H', b'D', b'X', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'M', b'K', b'2')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'Y', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'G', b'I')),
    (AV_CODEC_ID_MPEG4, mktag(b'E', b'P', b'H', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'E', b'M', b'4', b'A')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'4', b'C', b'C')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'N', b'4', b'0')),
    (AV_CODEC_ID_MPEG4, mktag(b'V', b'S', b'P', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'U', b'L', b'D', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'E', b'O', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'I', b'P', b'P')),
    (AV_CODEC_ID_MPEG4, mktag(b'S', b'M', b'4', b'V')),
    (AV_CODEC_ID_MPEG4, mktag(b'X', b'V', b'I', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'r', b'e', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'Q', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'P', b'L', b'V', b'1')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'L', b'V', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'M', b'P', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'M', b'N', b'M', b'4')),
    (AV_CODEC_ID_MPEG4, mktag(b'G', b'T', b'M', b'4')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'M', b'P', b'4', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'M', b'P', b'G', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'5')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'6')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'I', b'V', b'4')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'D', b'V', b'X', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'A', b'P', b'4', b'1')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'C', b'O', b'L', b'1')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'C', b'O', b'L', b'0')),
    (AV_CODEC_ID_MSMPEG4V2, mktag(b'M', b'P', b'4', b'2')),
    (AV_CODEC_ID_MSMPEG4V2, mktag(b'D', b'I', b'V', b'2')),
    (AV_CODEC_ID_MSMPEG4V1, mktag(b'M', b'P', b'G', b'4')),
    (AV_CODEC_ID_MSMPEG4V1, mktag(b'M', b'P', b'4', b'1')),
    (AV_CODEC_ID_WMV1, mktag(b'W', b'M', b'V', b'1')),
    (AV_CODEC_ID_WMV2, mktag(b'W', b'M', b'V', b'2')),
    (AV_CODEC_ID_WMV2, mktag(b'G', b'X', b'V', b'E')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b's', b'd')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'd')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'1')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b's', b'l')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'5', b'0')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'c', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'C', b'D', b'V', b'H')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'C', b'D', b'V', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'c', b' ')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'c', b's')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'1')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'i', b's')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'p', b'd', b'v', b'c')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'S', b'L', b'2', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'S', b'L', b'D', b'V')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'A', b'V', b'd', b'1')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'm', b'p', b'g', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'p', b'g', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'P', b'E', b'G')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'P', b'I', b'M', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'P', b'I', b'M', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'V', b'C', b'R', b'2')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(0x01, 0x00, 0x00, 0x10)),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(0x02, 0x00, 0x00, 0x10)),
    (AV_CODEC_ID_MPEG4, mktag(0x04, 0x00, 0x00, 0x10)),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'D', b'V', b'R', b' ')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'M', b'E', b'S')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'L', b'M', b'P', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b's', b'l', b'i', b'f')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'E', b'M', b'2', b'V')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'3')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'4')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'M', b'7', b'0', b'5')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'p', b'g', b'v')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'B', b'W', b'1', b'0')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'X', b'M', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'S', b'C', b'2')),
    (AV_CODEC_ID_MJPEG, mktag(b'L', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'd', b'm', b'b', b'1')),
    (AV_CODEC_ID_MJPEG, mktag(b'm', b'j', b'p', b'a')),
    (AV_CODEC_ID_MJPEG, mktag(b'J', b'R', b'2', b'4')),
    (AV_CODEC_ID_LJPEG, mktag(b'L', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'J', b'P', b'G', b'L')),
    (AV_CODEC_ID_JPEGLS, mktag(b'M', b'J', b'L', b'S')),
    (AV_CODEC_ID_JPEGLS, mktag(b'M', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'J', b'L', b'S')),
    (AV_CODEC_ID_MJPEG, mktag(b'j', b'p', b'e', b'g')),
    (AV_CODEC_ID_MJPEG, mktag(b'I', b'J', b'P', b'G')),
    (AV_CODEC_ID_AVRN, mktag(b'A', b'V', b'R', b'n')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'C', b'D', b'V')),
    (AV_CODEC_ID_MJPEG, mktag(b'Q', b'I', b'V', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'S', b'L', b'M', b'J')),
    (AV_CODEC_ID_MJPEG, mktag(b'C', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'I', b'J', b'L', b'V')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'V', b'J', b'P')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'V', b'I', b'1')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'V', b'I', b'2')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'T', b'S', b'J')),
    (AV_CODEC_ID_MJPEG, mktag(b'Z', b'J', b'P', b'G')),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'M', b'J', b'P')),
    (AV_CODEC_ID_HUFFYUV, mktag(b'H', b'F', b'Y', b'U')),
    (AV_CODEC_ID_FFVHUFF, mktag(b'F', b'F', b'V', b'H')),
    (AV_CODEC_ID_CYUV, mktag(b'C', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(0x00, 0x00, 0x00, 0x00)),
    (AV_CODEC_ID_RAWVIDEO, mktag(0x03, 0x00, 0x00, 0x00)),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'Y', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'2', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'2', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'V', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'N', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'N', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'u', b'y', b'v', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'2', b'V', b'u', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'2', b'v', b'u', b'y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'u', b'v', b's')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'P', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'V', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'V', b'Y', b'U', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'Y', b'U', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'8', b'0', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'8', b' ', b' ')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'H', b'D', b'Y', b'C')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'U', b'9')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'V', b'D', b'T', b'Z')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'N', b'V', b'1', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'N', b'V', b'2', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'1', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'4', b'2', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'V', b'9')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'U', b'9')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'a', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'Y', b'U')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'Y', b'V')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'1', b'1')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'4', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'4', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'2', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'4', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'J', b'4', b'4', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'V', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'0', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'G', b'B', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'1', b'5')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'2', b'4')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'V', b'3', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'G', b'B', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'V', b'3', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'G', b'R', b'E', b'Y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'9', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'9', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'A', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'A', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'F', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'F', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'2', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'C', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'C', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'F', b'L')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'0', b'F', b'B')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'3', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'4', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'4', b'0', b'8')),
    (AV_CODEC_ID_FRWU, mktag(b'F', b'R', b'W', b'U')),
    (AV_CODEC_ID_R10K, mktag(b'R', b'1', b'0', b'k')),
    (AV_CODEC_ID_R210, mktag(b'r', b'2', b'1', b'0')),
    (AV_CODEC_ID_V210, mktag(b'v', b'2', b'1', b'0')),
    (AV_CODEC_ID_V210, mktag(b'C', b'2', b'1', b'0')),
    (AV_CODEC_ID_YUV4, mktag(b'y', b'u', b'v', b'4')),
    (AV_CODEC_ID_INDEO3, mktag(b'I', b'V', b'3', b'1')),
    (AV_CODEC_ID_INDEO3, mktag(b'I', b'V', b'3', b'2')),
    (AV_CODEC_ID_INDEO4, mktag(b'I', b'V', b'4', b'1')),
    (AV_CODEC_ID_INDEO5, mktag(b'I', b'V', b'5', b'0')),
    (AV_CODEC_ID_VP3, mktag(b'V', b'P', b'3', b'1')),
    (AV_CODEC_ID_VP3, mktag(b'V', b'P', b'3', b'0')),
    (AV_CODEC_ID_VP4, mktag(b'V', b'P', b'4', b'0')),
    (AV_CODEC_ID_VP5, mktag(b'V', b'P', b'5', b'0')),
    (AV_CODEC_ID_VP6, mktag(b'V', b'P', b'6', b'0')),
    (AV_CODEC_ID_VP6, mktag(b'V', b'P', b'6', b'1')),
    (AV_CODEC_ID_VP6, mktag(b'V', b'P', b'6', b'2')),
    (AV_CODEC_ID_VP6A, mktag(b'V', b'P', b'6', b'A')),
    (AV_CODEC_ID_VP6F, mktag(b'V', b'P', b'6', b'F')),
    (AV_CODEC_ID_VP6F, mktag(b'F', b'L', b'V', b'4')),
    (AV_CODEC_ID_VP7, mktag(b'V', b'P', b'7', b'0')),
    (AV_CODEC_ID_VP7, mktag(b'V', b'P', b'7', b'1')),
    (AV_CODEC_ID_VP8, mktag(b'V', b'P', b'8', b'0')),
    (AV_CODEC_ID_VP9, mktag(b'V', b'P', b'9', b'0')),
    (AV_CODEC_ID_ASV1, mktag(b'A', b'S', b'V', b'1')),
    (AV_CODEC_ID_ASV2, mktag(b'A', b'S', b'V', b'2')),
    (AV_CODEC_ID_VCR1, mktag(b'V', b'C', b'R', b'1')),
    (AV_CODEC_ID_FFV1, mktag(b'F', b'F', b'V', b'1')),
    (AV_CODEC_ID_XAN_WC4, mktag(b'X', b'x', b'a', b'n')),
    (AV_CODEC_ID_MIMIC, mktag(b'L', b'M', b'2', b'0')),
    (AV_CODEC_ID_MSRLE, mktag(b'm', b'r', b'l', b'e')),
    (AV_CODEC_ID_MSRLE, mktag(0x01, 0x00, 0x00, 0x00)),
    (AV_CODEC_ID_MSRLE, mktag(0x02, 0x00, 0x00, 0x00)),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'M', b'S', b'V', b'C')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'm', b's', b'v', b'c')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'C', b'R', b'A', b'M')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'c', b'r', b'a', b'm')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'W', b'H', b'A', b'M')),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'w', b'h', b'a', b'm')),
    (AV_CODEC_ID_CINEPAK, mktag(b'c', b'v', b'i', b'd')),
    (AV_CODEC_ID_TRUEMOTION1, mktag(b'D', b'U', b'C', b'K')),
    (AV_CODEC_ID_TRUEMOTION1, mktag(b'P', b'V', b'E', b'Z')),
    (AV_CODEC_ID_MSZH, mktag(b'M', b'S', b'Z', b'H')),
    (AV_CODEC_ID_ZLIB, mktag(b'Z', b'L', b'I', b'B')),
    (AV_CODEC_ID_SNOW, mktag(b'S', b'N', b'O', b'W')),
    (AV_CODEC_ID_4XM, mktag(b'4', b'X', b'M', b'V')),
    (AV_CODEC_ID_FLV1, mktag(b'F', b'L', b'V', b'1')),
    (AV_CODEC_ID_FLV1, mktag(b'S', b'2', b'6', b'3')),
    (AV_CODEC_ID_FLASHSV, mktag(b'F', b'S', b'V', b'1')),
    (AV_CODEC_ID_SVQ1, mktag(b's', b'v', b'q', b'1')),
    (AV_CODEC_ID_TSCC, mktag(b't', b's', b'c', b'c')),
    (AV_CODEC_ID_ULTI, mktag(b'U', b'L', b'T', b'I')),
    (AV_CODEC_ID_VIXL, mktag(b'V', b'I', b'X', b'L')),
    (AV_CODEC_ID_QPEG, mktag(b'Q', b'P', b'E', b'G')),
    (AV_CODEC_ID_QPEG, mktag(b'Q', b'1', b'.', b'0')),
    (AV_CODEC_ID_QPEG, mktag(b'Q', b'1', b'.', b'1')),
    (AV_CODEC_ID_WMV3, mktag(b'W', b'M', b'V', b'3')),
    (AV_CODEC_ID_WMV3IMAGE, mktag(b'W', b'M', b'V', b'P')),
    (AV_CODEC_ID_VC1, mktag(b'W', b'V', b'C', b'1')),
    (AV_CODEC_ID_VC1, mktag(b'W', b'M', b'V', b'A')),
    (AV_CODEC_ID_VC1IMAGE, mktag(b'W', b'V', b'P', b'2')),
    (AV_CODEC_ID_LOCO, mktag(b'L', b'O', b'C', b'O')),
    (AV_CODEC_ID_WNV1, mktag(b'W', b'N', b'V', b'1')),
    (AV_CODEC_ID_WNV1, mktag(b'Y', b'U', b'V', b'8')),
    (AV_CODEC_ID_AASC, mktag(b'A', b'A', b'S', b'4')),
    (AV_CODEC_ID_AASC, mktag(b'A', b'A', b'S', b'C')),
    (AV_CODEC_ID_INDEO2, mktag(b'R', b'T', b'2', b'1')),
    (AV_CODEC_ID_FRAPS, mktag(b'F', b'P', b'S', b'1')),
    (AV_CODEC_ID_THEORA, mktag(b't', b'h', b'e', b'o')),
    (AV_CODEC_ID_TRUEMOTION2, mktag(b'T', b'M', b'2', b'0')),
    (AV_CODEC_ID_TRUEMOTION2RT, mktag(b'T', b'R', b'2', b'0')),
    (AV_CODEC_ID_CSCD, mktag(b'C', b'S', b'C', b'D')),
    (AV_CODEC_ID_ZMBV, mktag(b'Z', b'M', b'B', b'V')),
    (AV_CODEC_ID_KMVC, mktag(b'K', b'M', b'V', b'C')),
    (AV_CODEC_ID_CAVS, mktag(b'C', b'A', b'V', b'S')),
    (AV_CODEC_ID_AVS2, mktag(b'A', b'V', b'S', b'2')),
    (AV_CODEC_ID_JPEG2000, mktag(b'm', b'j', b'p', b'2')),
    (AV_CODEC_ID_JPEG2000, mktag(b'M', b'J', b'2', b'C')),
    (AV_CODEC_ID_JPEG2000, mktag(b'L', b'J', b'2', b'C')),
    (AV_CODEC_ID_JPEG2000, mktag(b'L', b'J', b'2', b'K')),
    (AV_CODEC_ID_JPEG2000, mktag(b'I', b'P', b'J', b'2')),
    (AV_CODEC_ID_JPEG2000, mktag(b'A', b'V', b'j', b'2')),
    (AV_CODEC_ID_VMNC, mktag(b'V', b'M', b'n', b'c')),
    (AV_CODEC_ID_TARGA, mktag(b't', b'g', b'a', b' ')),
    (AV_CODEC_ID_PNG, mktag(b'M', b'P', b'N', b'G')),
    (AV_CODEC_ID_PNG, mktag(b'P', b'N', b'G', b'1')),
    (AV_CODEC_ID_PNG, mktag(b'p', b'n', b'g', b' ')),
    (AV_CODEC_ID_CLJR, mktag(b'C', b'L', b'J', b'R')),
    (AV_CODEC_ID_DIRAC, mktag(b'd', b'r', b'a', b'c')),
    (AV_CODEC_ID_RPZA, mktag(b'a', b'z', b'p', b'r')),
    (AV_CODEC_ID_RPZA, mktag(b'R', b'P', b'Z', b'A')),
    (AV_CODEC_ID_RPZA, mktag(b'r', b'p', b'z', b'a')),
    (AV_CODEC_ID_SP5X, mktag(b'S', b'P', b'5', b'4')),
    (AV_CODEC_ID_AURA, mktag(b'A', b'U', b'R', b'A')),
    (AV_CODEC_ID_AURA2, mktag(b'A', b'U', b'R', b'2')),
    (AV_CODEC_ID_DPX, mktag(b'd', b'p', b'x', b' ')),
    (AV_CODEC_ID_KGV1, mktag(b'K', b'G', b'V', b'1')),
    (AV_CODEC_ID_LAGARITH, mktag(b'L', b'A', b'G', b'S')),
    (AV_CODEC_ID_AMV, mktag(b'A', b'M', b'V', b'F')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'Y', b'0')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'Y', b'4')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'H', b'0')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'H', b'2')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'L', b'H', b'4')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'Q', b'Y', b'0')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'Q', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'Q', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'Q', b'R', b'G')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'M', b'Y', b'2')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'M', b'H', b'2')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'M', b'Y', b'4')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'M', b'H', b'4')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'M', b'R', b'A')),
    (AV_CODEC_ID_UTVIDEO, mktag(b'U', b'M', b'R', b'G')),
    (AV_CODEC_ID_VBLE, mktag(b'V', b'B', b'L', b'E')),
    (AV_CODEC_ID_ESCAPE130, mktag(b'E', b'1', b'3', b'0')),
    (AV_CODEC_ID_DXTORY, mktag(b'x', b't', b'o', b'r')),
    (AV_CODEC_ID_ZEROCODEC, mktag(b'Z', b'E', b'C', b'O')),
    (AV_CODEC_ID_Y41P, mktag(b'Y', b'4', b'1', b'P')),
    (AV_CODEC_ID_FLIC, mktag(b'A', b'F', b'L', b'C')),
    (AV_CODEC_ID_MSS1, mktag(b'M', b'S', b'S', b'1')),
    (AV_CODEC_ID_MSA1, mktag(b'M', b'S', b'A', b'1')),
    (AV_CODEC_ID_TSCC2, mktag(b'T', b'S', b'C', b'2')),
    (AV_CODEC_ID_MTS2, mktag(b'M', b'T', b'S', b'2')),
    (AV_CODEC_ID_CLLC, mktag(b'C', b'L', b'L', b'C')),
    (AV_CODEC_ID_MSS2, mktag(b'M', b'S', b'S', b'2')),
    (AV_CODEC_ID_SVQ3, mktag(b'S', b'V', b'Q', b'3')),
    (AV_CODEC_ID_012V, mktag(b'0', b'1', b'2', b'v')),
    (AV_CODEC_ID_012V, mktag(b'a', b'1', b'2', b'v')),
    (AV_CODEC_ID_G2M, mktag(b'G', b'2', b'M', b'2')),
    (AV_CODEC_ID_G2M, mktag(b'G', b'2', b'M', b'3')),
    (AV_CODEC_ID_G2M, mktag(b'G', b'2', b'M', b'4')),
    (AV_CODEC_ID_G2M, mktag(b'G', b'2', b'M', b'5')),
    (AV_CODEC_ID_FIC, mktag(b'F', b'I', b'C', b'V')),
    (AV_CODEC_ID_HQX, mktag(b'C', b'H', b'Q', b'X')),
    (AV_CODEC_ID_TDSC, mktag(b'T', b'D', b'S', b'C')),
    (AV_CODEC_ID_HQ_HQA, mktag(b'C', b'U', b'V', b'C')),
    (AV_CODEC_ID_RV40, mktag(b'R', b'V', b'4', b'0')),
    (AV_CODEC_ID_SCREENPRESSO, mktag(b'S', b'P', b'V', b'1')),
    (AV_CODEC_ID_RSCC, mktag(b'R', b'S', b'C', b'C')),
    (AV_CODEC_ID_RSCC, mktag(b'I', b'S', b'C', b'C')),
    (AV_CODEC_ID_CFHD, mktag(b'C', b'F', b'H', b'D')),
    (AV_CODEC_ID_M101, mktag(b'M', b'1', b'0', b'1')),
    (AV_CODEC_ID_M101, mktag(b'M', b'1', b'0', b'2')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'A', b'G', b'Y')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'G', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'2')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'4')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'G', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'Y', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'Y', b'2')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'Y', b'4')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'2', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'2', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'4', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'4', b'R', b'G')),
    (AV_CODEC_ID_YLC, mktag(b'Y', b'L', b'C', b'0')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'0')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'1')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'2')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'3')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'4')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'5')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'7')),
    (AV_CODEC_ID_SPEEDHQ, mktag(b'S', b'H', b'Q', b'9')),
    (AV_CODEC_ID_FMVC, mktag(b'F', b'M', b'V', b'C')),
    (AV_CODEC_ID_SCPR, mktag(b'S', b'C', b'P', b'R')),
    (AV_CODEC_ID_CLEARVIDEO, mktag(b'U', b'C', b'O', b'D')),
    (AV_CODEC_ID_AV1, mktag(b'A', b'V', b'0', b'1')),
    (AV_CODEC_ID_MSCC, mktag(b'M', b'S', b'C', b'C')),
    (AV_CODEC_ID_SRGC, mktag(b'S', b'R', b'G', b'C')),
    (AV_CODEC_ID_IMM4, mktag(b'I', b'M', b'M', b'4')),
    (AV_CODEC_ID_PROSUMER, mktag(b'B', b'T', b'2', b'0')),
    (AV_CODEC_ID_MWSC, mktag(b'M', b'W', b'S', b'C')),
    (AV_CODEC_ID_WCMV, mktag(b'W', b'C', b'M', b'V')),
    (AV_CODEC_ID_RASC, mktag(b'R', b'A', b'S', b'C')),
    (AV_CODEC_ID_HYMT, mktag(b'H', b'Y', b'M', b'T')),
    (AV_CODEC_ID_ARBC, mktag(b'A', b'R', b'B', b'C')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'0')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'1')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'2')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'3')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'4')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'5')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'6')),
    (AV_CODEC_ID_AGM, mktag(b'A', b'G', b'M', b'7')),
    (AV_CODEC_ID_LSCR, mktag(b'L', b'S', b'C', b'R')),
    (AV_CODEC_ID_IMM5, mktag(b'I', b'M', b'M', b'5')),
    (AV_CODEC_ID_IMM6, mktag(b'I', b'M', b'M', b'6')),
    (AV_CODEC_ID_MVDV, mktag(b'M', b'V', b'D', b'V')),
    (AV_CODEC_ID_MVHA, mktag(b'M', b'V', b'H', b'A')),
    (AV_CODEC_ID_MV30, mktag(b'M', b'V', b'3', b'0')),
    (AV_CODEC_ID_NOTCHLC, mktag(b'n', b'l', b'c', b'1')),
    (AV_CODEC_ID_VQC, mktag(b'V', b'Q', b'C', b'1')),
    (AV_CODEC_ID_VQC, mktag(b'V', b'Q', b'C', b'2')),
    (AV_CODEC_ID_RTV1, mktag(b'R', b'T', b'V', b'1')),
    (AV_CODEC_ID_VMIX, mktag(b'V', b'M', b'X', b'1')),
    (AV_CODEC_ID_LEAD, mktag(b'L', b'E', b'A', b'D')),
    (AV_CODEC_ID_EVC, mktag(b'e', b'v', b'c', b'1')),
    (AV_CODEC_ID_RV60, mktag(b'R', b'V', b'6', b'0')),
];

/// `ff_codec_movvideo_tags` (upstream order).
pub const MOV_VIDEO_TAGS : &[CodecTag] = &[
    (AV_CODEC_ID_RAWVIDEO, mktag(b'r', b'a', b'w', b' ')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'u', b'v', b'2')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'2', b'v', b'u', b'y')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'y', b'u', b'v', b's')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'3', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'4', b'0', b'8')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'v', b'4', b'1', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'L', b'5', b'5', b'5')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'L', b'5', b'6', b'5')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'B', b'5', b'6', b'5')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'2', b'4', b'B', b'G')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'B', b'G', b'R', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'G', b'B', b'A')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'B', b'G', b'R')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'b', b'1', b'6', b'g')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'b', b'4', b'8', b'r')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'b', b'6', b'4', b'a')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'b', b'x', b'b', b'g')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'b', b'x', b'r', b'g')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'b', b'x', b'y', b'v')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'N', b'O', b'1', b'6')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'D', b'V', b'O', b'O')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'4', b'2', b'0')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'R', b'4', b'1', b'1')),
    (AV_CODEC_ID_R10K, mktag(b'R', b'1', b'0', b'k')),
    (AV_CODEC_ID_R10K, mktag(b'R', b'1', b'0', b'g')),
    (AV_CODEC_ID_R210, mktag(b'r', b'2', b'1', b'0')),
    (AV_CODEC_ID_AVUI, mktag(b'A', b'V', b'U', b'I')),
    (AV_CODEC_ID_AVRP, mktag(b'A', b'V', b'r', b'p')),
    (AV_CODEC_ID_AVRP, mktag(b'S', b'U', b'D', b'S')),
    (AV_CODEC_ID_V210, mktag(b'v', b'2', b'1', b'0')),
    (AV_CODEC_ID_V210, mktag(b'b', b'x', b'y', b'2')),
    (AV_CODEC_ID_Y41P, mktag(b'Y', b'4', b'1', b'P')),
    (AV_CODEC_ID_YUV4, mktag(b'y', b'u', b'v', b'4')),
    (AV_CODEC_ID_TARGA_Y216, mktag(b'Y', b'2', b'1', b'6')),
    (AV_CODEC_ID_MJPEG, mktag(b'j', b'p', b'e', b'g')),
    (AV_CODEC_ID_MJPEG, mktag(b'm', b'j', b'p', b'a')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'V', b'D', b'J')),
    (AV_CODEC_ID_MJPEG, mktag(b'A', b'V', b'R', b'n')),
    (AV_CODEC_ID_MJPEG, mktag(b'd', b'm', b'b', b'1')),
    (AV_CODEC_ID_MJPEGB, mktag(b'm', b'j', b'p', b'b')),
    (AV_CODEC_ID_SVQ1, mktag(b'S', b'V', b'Q', b'1')),
    (AV_CODEC_ID_SVQ1, mktag(b's', b'v', b'q', b'1')),
    (AV_CODEC_ID_SVQ1, mktag(b's', b'v', b'q', b'i')),
    (AV_CODEC_ID_SVQ3, mktag(b'S', b'V', b'Q', b'3')),
    (AV_CODEC_ID_MPEG4, mktag(b'm', b'p', b'4', b'v')),
    (AV_CODEC_ID_MPEG4, mktag(b'D', b'I', b'V', b'X')),
    (AV_CODEC_ID_MPEG4, mktag(b'X', b'V', b'I', b'D')),
    (AV_CODEC_ID_MPEG4, mktag(b'3', b'I', b'V', b'2')),
    (AV_CODEC_ID_H263, mktag(b'h', b'2', b'6', b'3')),
    (AV_CODEC_ID_H263, mktag(b's', b'2', b'6', b'3')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'c', b'p')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'c', b' ')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'l', b'p')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'l', b' ')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'p', b'p')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'5', b'p')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'5', b'n')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'A', b'V', b'd', b'v')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'A', b'V', b'd', b'1')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'q')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'p')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'1')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'2')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'4')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'5')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'6')),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b'h', b'3')),
    (AV_CODEC_ID_VP3, mktag(b'V', b'P', b'3', b'1')),
    (AV_CODEC_ID_RPZA, mktag(b'r', b'p', b'z', b'a')),
    (AV_CODEC_ID_CINEPAK, mktag(b'c', b'v', b'i', b'd')),
    (AV_CODEC_ID_8BPS, mktag(b'8', b'B', b'P', b'S')),
    (AV_CODEC_ID_SMC, mktag(b's', b'm', b'c', b' ')),
    (AV_CODEC_ID_QTRLE, mktag(b'r', b'l', b'e', b' ')),
    (AV_CODEC_ID_SGIRLE, mktag(b'r', b'l', b'e', b'1')),
    (AV_CODEC_ID_MSRLE, mktag(b'W', b'R', b'L', b'E')),
    (AV_CODEC_ID_QDRAW, mktag(b'q', b'd', b'r', b'w')),
    (AV_CODEC_ID_CDTOONS, mktag(b'Q', b'k', b'B', b'k')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'W', b'R', b'A', b'W')),
    (AV_CODEC_ID_VVC, mktag(b'v', b'v', b'c', b'1')),
    (AV_CODEC_ID_VVC, mktag(b'v', b'v', b'i', b'1')),
    (AV_CODEC_ID_HEVC, mktag(b'h', b'e', b'v', b'1')),
    (AV_CODEC_ID_HEVC, mktag(b'h', b'v', b'c', b'1')),
    (AV_CODEC_ID_HEVC, mktag(b'd', b'v', b'h', b'e')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'c', b'1')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'c', b'2')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'c', b'3')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'c', b'4')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'5', b'p')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'5', b'q')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'5', b'2')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'5', b'3')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'5', b'5')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'5', b'6')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'1', b'p')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'1', b'q')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'1', b'2')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'1', b'3')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'1', b'5')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'1', b'6')),
    (AV_CODEC_ID_H264, mktag(b'A', b'V', b'i', b'n')),
    (AV_CODEC_ID_H264, mktag(b'a', b'i', b'v', b'x')),
    (AV_CODEC_ID_H264, mktag(b'r', b'v', b'6', b'4')),
    (AV_CODEC_ID_H264, mktag(b'x', b'a', b'l', b'g')),
    (AV_CODEC_ID_H264, mktag(b'a', b'v', b'l', b'g')),
    (AV_CODEC_ID_H264, mktag(b'd', b'v', b'a', b'1')),
    (AV_CODEC_ID_H264, mktag(b'd', b'v', b'a', b'v')),
    (AV_CODEC_ID_EVC, mktag(b'e', b'v', b'c', b'1')),
    (AV_CODEC_ID_VP8, mktag(b'v', b'p', b'0', b'8')),
    (AV_CODEC_ID_VP9, mktag(b'v', b'p', b'0', b'9')),
    (AV_CODEC_ID_AV1, mktag(b'a', b'v', b'0', b'1')),
    (AV_CODEC_ID_AV1, mktag(b'd', b'a', b'v', b'1')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'm', b'1', b'v', b' ')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'm', b'1', b'v', b'1')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'm', b'p', b'e', b'g')),
    (AV_CODEC_ID_MPEG1VIDEO, mktag(b'm', b'p', b'1', b'v')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'2', b'v', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'3')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'4')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'5')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'6')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'7')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'8')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'9')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'h', b'd', b'v', b'a')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'x', b'5', b'n')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'x', b'5', b'p')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'x', b'4', b'n')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'x', b'4', b'p')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'x', b'3', b'n')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'x', b'3', b'p')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'4')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'5')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'9')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'a')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'b')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'c')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'd')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'e')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'5', b'f')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'1')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'3')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'4')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'5')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'6')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'7')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'8')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'9')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'a')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'b')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'c')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'd')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'e')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'v', b'f')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'h', b'd')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'x', b'd', b'h', b'2')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'A', b'V', b'm', b'p')),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'p', b'2', b'v')),
    (AV_CODEC_ID_JPEG2000, mktag(b'm', b'j', b'p', b'2')),
    (AV_CODEC_ID_TARGA, mktag(b't', b'g', b'a', b' ')),
    (AV_CODEC_ID_TIFF, mktag(b't', b'i', b'f', b'f')),
    (AV_CODEC_ID_GIF, mktag(b'g', b'i', b'f', b' ')),
    (AV_CODEC_ID_PNG, mktag(b'p', b'n', b'g', b' ')),
    (AV_CODEC_ID_PNG, mktag(b'M', b'N', b'G', b' ')),
    (AV_CODEC_ID_VC1, mktag(b'v', b'c', b'-', b'1')),
    (AV_CODEC_ID_CAVS, mktag(b'a', b'v', b's', b'2')),
    (AV_CODEC_ID_DIRAC, mktag(b'd', b'r', b'a', b'c')),
    (AV_CODEC_ID_DNXHD, mktag(b'A', b'V', b'd', b'n')),
    (AV_CODEC_ID_DNXHD, mktag(b'A', b'V', b'd', b'h')),
    (AV_CODEC_ID_H263, mktag(b'H', b'2', b'6', b'3')),
    (AV_CODEC_ID_MSMPEG4V3, mktag(b'3', b'I', b'V', b'D')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'V', b'1', b'x')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'A', b'V', b'u', b'p')),
    (AV_CODEC_ID_SGI, mktag(b's', b'g', b'i', b' ')),
    (AV_CODEC_ID_DPX, mktag(b'd', b'p', b'x', b' ')),
    (AV_CODEC_ID_EXR, mktag(b'e', b'x', b'r', b' ')),
    (AV_CODEC_ID_PRORES, mktag(b'a', b'p', b'c', b'h')),
    (AV_CODEC_ID_PRORES, mktag(b'a', b'p', b'c', b'n')),
    (AV_CODEC_ID_PRORES, mktag(b'a', b'p', b'c', b's')),
    (AV_CODEC_ID_PRORES, mktag(b'a', b'p', b'c', b'o')),
    (AV_CODEC_ID_PRORES, mktag(b'a', b'p', b'4', b'h')),
    (AV_CODEC_ID_PRORES, mktag(b'a', b'p', b'4', b'x')),
    (AV_CODEC_ID_PRORES_RAW, mktag(b'a', b'p', b'r', b'n')),
    (AV_CODEC_ID_PRORES_RAW, mktag(b'a', b'p', b'r', b'h')),
    (AV_CODEC_ID_FLIC, mktag(b'f', b'l', b'i', b'c')),
    (AV_CODEC_ID_AIC, mktag(b'i', b'c', b'o', b'd')),
    (AV_CODEC_ID_HAP, mktag(b'H', b'a', b'p', b'1')),
    (AV_CODEC_ID_HAP, mktag(b'H', b'a', b'p', b'5')),
    (AV_CODEC_ID_HAP, mktag(b'H', b'a', b'p', b'Y')),
    (AV_CODEC_ID_HAP, mktag(b'H', b'a', b'p', b'A')),
    (AV_CODEC_ID_HAP, mktag(b'H', b'a', b'p', b'M')),
    (AV_CODEC_ID_DXV, mktag(b'D', b'X', b'D', b'3')),
    (AV_CODEC_ID_DXV, mktag(b'D', b'X', b'D', b'I')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'R', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'Y', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'Y', b'2')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'0', b'Y', b'4')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'G', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'0')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'2')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'4')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'8', b'Y', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'2', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'2', b'R', b'G')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'4', b'R', b'A')),
    (AV_CODEC_ID_MAGICYUV, mktag(b'M', b'4', b'R', b'G')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'0')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'1')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'2')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'3')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'4')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'5')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'6')),
    (AV_CODEC_ID_SHEERVIDEO, mktag(b'S', b'h', b'r', b'7')),
    (AV_CODEC_ID_PIXLET, mktag(b'p', b'x', b'l', b't')),
    (AV_CODEC_ID_NOTCHLC, mktag(b'n', b'c', b'l', b'c')),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'B', b'G', b'G', b'R')),
    (AV_CODEC_ID_MEDIA100, mktag(b'6', b'0', b'1', b'N')),
    (AV_CODEC_ID_MEDIA100, mktag(b'6', b'0', b'1', b'P')),
    (AV_CODEC_ID_MEDIA100, mktag(b'd', b't', b'n', b't')),
    (AV_CODEC_ID_MEDIA100, mktag(b'd', b't', b'N', b'T')),
    (AV_CODEC_ID_MEDIA100, mktag(b'd', b't', b'p', b'a')),
    (AV_CODEC_ID_MEDIA100, mktag(b'd', b't', b'P', b'A')),
    (AV_CODEC_ID_CFHD, mktag(b'C', b'F', b'H', b'D')),
    (AV_CODEC_ID_LCEVC, mktag(b'l', b'v', b'c', b'1')),
    (AV_CODEC_ID_AVS3, mktag(b'a', b'v', b's', b'3')),
    (AV_CODEC_ID_APV, mktag(b'a', b'p', b'v', b'1')),
];

/// `ff_codec_movaudio_tags` (upstream order).
pub const MOV_AUDIO_TAGS : &[CodecTag] = &[
    (AV_CODEC_ID_AAC, mktag(b'm', b'p', b'4', b'a')),
    (AV_CODEC_ID_APPLE_APAC, mktag(b'a', b'p', b'a', b'c')),
    (AV_CODEC_ID_AC3, mktag(b'a', b'c', b'-', b'3')),
    (AV_CODEC_ID_AC3, mktag(b's', b'a', b'c', b'3')),
    (AV_CODEC_ID_AC4, mktag(b'a', b'c', b'-', b'4')),
    (AV_CODEC_ID_ADPCM_IMA_QT, mktag(b'i', b'm', b'a', b'4')),
    (AV_CODEC_ID_ALAC, mktag(b'a', b'l', b'a', b'c')),
    (AV_CODEC_ID_AMR_NB, mktag(b's', b'a', b'm', b'r')),
    (AV_CODEC_ID_AMR_WB, mktag(b's', b'a', b'w', b'b')),
    (AV_CODEC_ID_DTS, mktag(b'd', b't', b's', b'c')),
    (AV_CODEC_ID_DTS, mktag(b'd', b't', b's', b'h')),
    (AV_CODEC_ID_DTS, mktag(b'd', b't', b's', b'l')),
    (AV_CODEC_ID_DTS, mktag(b'd', b't', b's', b'e')),
    (AV_CODEC_ID_DTS, mktag(b'D', b'T', b'S', b' ')),
    (AV_CODEC_ID_EAC3, mktag(b'e', b'c', b'-', b'3')),
    (AV_CODEC_ID_DVAUDIO, mktag(b'v', b'd', b'v', b'a')),
    (AV_CODEC_ID_DVAUDIO, mktag(b'd', b'v', b'c', b'a')),
    (AV_CODEC_ID_GSM, mktag(b'a', b'g', b's', b'm')),
    (AV_CODEC_ID_ILBC, mktag(b'i', b'l', b'b', b'c')),
    (AV_CODEC_ID_MACE3, mktag(b'M', b'A', b'C', b'3')),
    (AV_CODEC_ID_MACE6, mktag(b'M', b'A', b'C', b'6')),
    (AV_CODEC_ID_MP1, mktag(b'.', b'm', b'p', b'1')),
    (AV_CODEC_ID_MP2, mktag(b'.', b'm', b'p', b'2')),
    (AV_CODEC_ID_MP3, mktag(b'.', b'm', b'p', b'3')),
    (AV_CODEC_ID_MP3, mktag(b'm', b'p', b'3', b' ')),
    (AV_CODEC_ID_MP3, 0x6D730055),
    (AV_CODEC_ID_NELLYMOSER, mktag(b'n', b'm', b'o', b's')),
    (AV_CODEC_ID_NELLYMOSER, mktag(b'N', b'E', b'L', b'L')),
    (AV_CODEC_ID_PCM_ALAW, mktag(b'a', b'l', b'a', b'w')),
    (AV_CODEC_ID_PCM_F32BE, mktag(b'f', b'l', b'3', b'2')),
    (AV_CODEC_ID_PCM_F32LE, mktag(b'f', b'l', b'3', b'2')),
    (AV_CODEC_ID_PCM_F64BE, mktag(b'f', b'l', b'6', b'4')),
    (AV_CODEC_ID_PCM_F64LE, mktag(b'f', b'l', b'6', b'4')),
    (AV_CODEC_ID_PCM_MULAW, mktag(b'u', b'l', b'a', b'w')),
    (AV_CODEC_ID_PCM_S16BE, mktag(b't', b'w', b'o', b's')),
    (AV_CODEC_ID_PCM_S16LE, mktag(b's', b'o', b'w', b't')),
    (AV_CODEC_ID_PCM_S16BE, mktag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S16LE, mktag(b'l', b'p', b'c', b'm')),
    (AV_CODEC_ID_PCM_S24BE, mktag(b'i', b'n', b'2', b'4')),
    (AV_CODEC_ID_PCM_S24LE, mktag(b'i', b'n', b'2', b'4')),
    (AV_CODEC_ID_PCM_S24LE, mktag(b'4', b'2', b'n', b'i')),
    (AV_CODEC_ID_PCM_S32BE, mktag(b'i', b'n', b'3', b'2')),
    (AV_CODEC_ID_PCM_S32LE, mktag(b'i', b'n', b'3', b'2')),
    (AV_CODEC_ID_PCM_S32LE, mktag(b'2', b'3', b'n', b'i')),
    (AV_CODEC_ID_PCM_S8, mktag(b's', b'o', b'w', b't')),
    (AV_CODEC_ID_PCM_U8, mktag(b'r', b'a', b'w', b' ')),
    (AV_CODEC_ID_PCM_U8, mktag(b'N', b'O', b'N', b'E')),
    (AV_CODEC_ID_QCELP, mktag(b'Q', b'c', b'l', b'p')),
    (AV_CODEC_ID_QCELP, mktag(b'Q', b'c', b'l', b'q')),
    (AV_CODEC_ID_QCELP, mktag(b's', b'q', b'c', b'p')),
    (AV_CODEC_ID_QDM2, mktag(b'Q', b'D', b'M', b'2')),
    (AV_CODEC_ID_QDMC, mktag(b'Q', b'D', b'M', b'C')),
    (AV_CODEC_ID_SPEEX, mktag(b's', b'p', b'e', b'x')),
    (AV_CODEC_ID_SPEEX, mktag(b'S', b'P', b'X', b'N')),
    (AV_CODEC_ID_EVRC, mktag(b's', b'e', b'v', b'c')),
    (AV_CODEC_ID_SMV, mktag(b's', b's', b'm', b'v')),
    (AV_CODEC_ID_FLAC, mktag(b'f', b'L', b'a', b'C')),
    (AV_CODEC_ID_TRUEHD, mktag(b'm', b'l', b'p', b'a')),
    (AV_CODEC_ID_OPUS, mktag(b'O', b'p', b'u', b's')),
    (AV_CODEC_ID_MPEGH_3D_AUDIO, mktag(b'm', b'h', b'm', b'1')),
];

/// `ff_codec_wav_tags` (upstream order).
pub const WAV_TAGS : &[CodecTag] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    (AV_CODEC_ID_PCM_U8, 0x0001),
    (AV_CODEC_ID_PCM_S24LE, 0x0001),
    (AV_CODEC_ID_PCM_S32LE, 0x0001),
    (AV_CODEC_ID_PCM_S64LE, 0x0001),
    (AV_CODEC_ID_ADPCM_MS, 0x0002),
    (AV_CODEC_ID_PCM_F32LE, 0x0003),
    (AV_CODEC_ID_PCM_F64LE, 0x0003),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_WMAVOICE, 0x000A),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (AV_CODEC_ID_ADPCM_ZORK, 0x0011),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0017),
    (AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (AV_CODEC_ID_TRUESPEECH, 0x0022),
    (AV_CODEC_ID_GSM_MS, 0x0031),
    (AV_CODEC_ID_GSM_MS, 0x0032),
    (AV_CODEC_ID_AMR_NB, 0x0038),
    (AV_CODEC_ID_G723_1, 0x0042),
    (AV_CODEC_ID_ADPCM_G726, 0x0045),
    (AV_CODEC_ID_ADPCM_G726, 0x0014),
    (AV_CODEC_ID_ADPCM_G726, 0x0040),
    (AV_CODEC_ID_G728, 0x0041),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_AMR_NB, 0x0057),
    (AV_CODEC_ID_AMR_WB, 0x0058),
    (AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    (AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_ADPCM_G726, 0x0064),
    (AV_CODEC_ID_ADPCM_IMA_XBOX, 0x0069),
    (AV_CODEC_ID_METASOUND, 0x0075),
    (AV_CODEC_ID_G729, 0x0083),
    (AV_CODEC_ID_AAC, 0x00FF),
    (AV_CODEC_ID_ADPCM_RHETOREX, 0x0100),
    (AV_CODEC_ID_G723_1, 0x0111),
    (AV_CODEC_ID_ADPCM_SANYO, 0x0125),
    (AV_CODEC_ID_SIPR, 0x0130),
    (AV_CODEC_ID_ACELP_KELVIN, 0x0135),
    (AV_CODEC_ID_WMAV1, 0x0160),
    (AV_CODEC_ID_WMAV2, 0x0161),
    (AV_CODEC_ID_WMAPRO, 0x0162),
    (AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (AV_CODEC_ID_XMA1, 0x0165),
    (AV_CODEC_ID_XMA2, 0x0166),
    (AV_CODEC_ID_FTR, 0x0180),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_DVAUDIO, 0x0215),
    (AV_CODEC_ID_DVAUDIO, 0x0216),
    (AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_MSNSIREN, 0x028E),
    (AV_CODEC_ID_ADPCM_G722, 0x028F),
    (AV_CODEC_ID_MISC4, 0x0350),
    (AV_CODEC_ID_ADPCM_IMA_CITRIX, 0x0400),
    (AV_CODEC_ID_IMC, 0x0401),
    (AV_CODEC_ID_IAC, 0x0402),
    (AV_CODEC_ID_ON2AVC, 0x0500),
    (AV_CODEC_ID_ON2AVC, 0x0501),
    (AV_CODEC_ID_GSM_MS, 0x1500),
    (AV_CODEC_ID_TRUESPEECH, 0x1501),
    (AV_CODEC_ID_AAC, 0x1600),
    (AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (AV_CODEC_ID_AC3, 0x2000),
    (AV_CODEC_ID_EAC3, 0x2000),
    (AV_CODEC_ID_DTS, 0x2001),
    (AV_CODEC_ID_SONIC, 0x2048),
    (AV_CODEC_ID_SONIC_LS, 0x2048),
    (AV_CODEC_ID_G729, 0x2222),
    (AV_CODEC_ID_PCM_MULAW, 0x6C75),
    (AV_CODEC_ID_AAC, 0x706D),
    (AV_CODEC_ID_AAC, 0x4143),
    (AV_CODEC_ID_FTR, 0x4180),
    (AV_CODEC_ID_XAN_DPCM, 0x594A),
    (AV_CODEC_ID_G729, 0x729A),
    (AV_CODEC_ID_FTR, 0x8180),
    (AV_CODEC_ID_G723_1, 0xA100),
    (AV_CODEC_ID_AAC, 0xA106),
    (AV_CODEC_ID_SPEEX, 0xA109),
    (AV_CODEC_ID_G728, 0xCD02),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    (AV_CODEC_ID_DFPWM, 0xFFFE),
    (AV_CODEC_ID_ADPCM_SWF, mktag(0x46, 0x53, 0x00, 0x00)),
    (AV_CODEC_ID_VORBIS, mktag(0x6F, 0x56, 0x00, 0x00)),
];

/// `ff_codec_wav_guids` (riff.c).
pub const WAV_GUIDS: &[(i32, [u8; 16])] = &[
    (
        AV_CODEC_ID_AC3,
        [
            0x2C, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ],
    ),
    (
        AV_CODEC_ID_ATRAC3P,
        [
            0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44, 0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4,
            0xCE, 0x62,
        ],
    ),
    (
        AV_CODEC_ID_ATRAC9,
        [
            0xD2, 0x42, 0xE1, 0x47, 0xBA, 0x36, 0x8D, 0x4D, 0x88, 0xFC, 0x61, 0x65, 0x4F, 0x8C,
            0x83, 0x6C,
        ],
    ),
    (
        AV_CODEC_ID_EAC3,
        [
            0xAF, 0x87, 0xFB, 0xA7, 0x02, 0x2D, 0xFB, 0x42, 0xA4, 0xD4, 0x05, 0xCD, 0x93, 0x84,
            0x3B, 0xDD,
        ],
    ),
    (
        AV_CODEC_ID_MP2,
        [
            0x2B, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ],
    ),
    (
        AV_CODEC_ID_ADPCM_AGM,
        [
            0x82, 0xEC, 0x1F, 0x6A, 0xCA, 0xDB, 0x19, 0x45, 0xBD, 0xE7, 0x56, 0xD3, 0xB3, 0xEF,
            0x98, 0x1D,
        ],
    ),
    (
        AV_CODEC_ID_DFPWM,
        [
            0x3A, 0xC1, 0xFA, 0x38, 0x81, 0x1D, 0x43, 0x61, 0xA4, 0x0D, 0xCE, 0x53, 0xCA, 0x60,
            0x7C, 0xD1,
        ],
    ),
];

/// A minimal `AVIOContext` over a byte slice with the read semantics used by
/// `ff_get_wav_header()`: reads past the end return zero and advance the
/// position.
struct SliceIo<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceIo<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn rl8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        v
    }

    fn rl16(&mut self) -> u16 {
        let b = [self.rl8(), self.rl8()];
        u16::from_le_bytes(b)
    }

    fn rl32(&mut self) -> u32 {
        let b = [self.rl8(), self.rl8(), self.rl8(), self.rl8()];
        u32::from_le_bytes(b)
    }

    fn rb16(&mut self) -> u16 {
        let hi = self.rl8();
        let lo = self.rl8();
        u16::from_be_bytes([hi, lo])
    }

    fn rb32(&mut self) -> u32 {
        let b = [self.rl8(), self.rl8(), self.rl8(), self.rl8()];
        u32::from_be_bytes(b)
    }

    /// `avio_read(pb, dst, len)` into a zero-initialised buffer: short reads
    /// at EOF leave the remaining bytes zero.
    fn read_zero(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let avail = self.data.len().saturating_sub(self.pos);
        let n = len.min(avail);
        out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos = self.pos.saturating_add(len);
        out
    }

    /// `avio_skip(pb, len)` for non-negative offsets.
    fn skip(&mut self, len: usize) {
        let avail = self.data.len().saturating_sub(self.pos);
        self.pos = self.pos.saturating_add(len.min(avail));
    }
}

/// `ff_toupper4()` (libavformat/utils.c).
#[must_use]
pub fn ff_toupper4(x: u32) -> u32 {
    let b = x.to_le_bytes();
    u32::from_le_bytes([
        b[0].to_ascii_uppercase(),
        b[1].to_ascii_uppercase(),
        b[2].to_ascii_uppercase(),
        b[3].to_ascii_uppercase(),
    ])
}

/// `ff_codec_get_id()` (libavformat/utils.c): exact match first, then
/// case-insensitive fourcc.
#[must_use]
pub fn ff_codec_get_id(tags: &[CodecTag], tag: u32) -> i32 {
    for &(id, t) in tags {
        if tag == t {
            return id;
        }
    }
    for &(id, t) in tags {
        if ff_toupper4(tag) == ff_toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag()` (libavformat/utils.c): first tag for a codec id,
/// 0 when the codec has no tag in `tags`.
#[must_use]
pub fn ff_codec_get_tag(tags: &[CodecTag], id: i32) -> u32 {
    for &(tid, tag) in tags {
        if tid == id {
            return tag;
        }
    }
    0
}

/// `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX` (libavformat/riff.h).
pub const FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX: i32 = 1;
/// `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK` (libavformat/riff.h).
pub const FF_PUT_WAV_HEADER_SKIP_CHANNELMASK: i32 = 2;

/// `ff_put_wav_header()` (libavformat/riffenc.c).
///
/// Returns the header size in bytes (including the even-byte padding) or a
/// negative error code. `s->strict_std_compliance` is not part of the local
/// `AVFormatContext`, so the default `FF_COMPLIANCE_NORMAL` is assumed.
pub fn ff_put_wav_header(
    par: &AVCodecParameters,
    out: &mut Vec<u8>,
    flags: i32,
) -> Result<i32, i32> {
    const EINVAL: i32 = 22;
    let hdrstart = out.len();

    if par.codec_tag == 0 || par.codec_tag > 0xffff {
        return Err(-1);
    }
    if par.codec_id == AV_CODEC_ID_ADPCM_SWF && par.block_align == 0 {
        return Err(averror(EINVAL));
    }

    // /* We use the known constant frame size for the codec if known, ... */
    let frame_size = av_get_audio_frame_duration2(par, par.block_align);

    let mono_mask: u64 = 0x4; // AV_CH_LAYOUT_MONO
    let stereo_mask: u64 = 0x3; // AV_CH_LAYOUT_STEREO
    let layout_native = par.ch_layout.mask != 0;
    let waveformatextensible = (layout_native
        && par.ch_layout.mask != mono_mask
        && par.ch_layout.mask != stereo_mask)
        || par.sample_rate > 48000
        || par.codec_id == AV_CODEC_ID_EAC3
        || par.codec_id == AV_CODEC_ID_DFPWM
        || (av_get_bits_per_sample(par.codec_id) > 16 && par.codec_tag != 0x0003);

    if waveformatextensible {
        out.extend_from_slice(&0xfffeu16.to_le_bytes());
    } else {
        out.extend_from_slice(&(par.codec_tag as u16).to_le_bytes());
    }
    out.extend_from_slice(&(par.ch_layout.nb_channels as u16).to_le_bytes());
    out.extend_from_slice(&(par.sample_rate as u32).to_le_bytes());

    let mut bps: i32;
    if par.codec_id == AV_CODEC_ID_ATRAC3
        || par.codec_id == AV_CODEC_ID_G723_1
        || par.codec_id == AV_CODEC_ID_G728
        || par.codec_id == AV_CODEC_ID_MP2
        || par.codec_id == AV_CODEC_ID_MP3
        || par.codec_id == AV_CODEC_ID_GSM_MS
    {
        bps = 0;
    } else {
        bps = av_get_bits_per_sample(par.codec_id);
        if bps == 0 {
            if par.bits_per_coded_sample != 0 {
                bps = par.bits_per_coded_sample;
            } else {
                bps = 16; // default to 16
            }
        }
    }
    let blkalign: i32;
    if par.codec_id == AV_CODEC_ID_MP2 {
        blkalign = if par.sample_rate != 0 {
            ((144 * par.bit_rate - 1) / i64::from(par.sample_rate) + 1) as i32
        } else {
            0
        };
    } else if par.codec_id == AV_CODEC_ID_MP3 {
        blkalign = 576 * if par.sample_rate <= (24000 + 32000) / 2 { 1 } else { 2 };
    } else if par.codec_id == AV_CODEC_ID_AC3 {
        blkalign = 3840;
    } else if par.codec_id == AV_CODEC_ID_AAC {
        blkalign = 768 * par.ch_layout.nb_channels;
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        blkalign = 24;
    } else if par.block_align != 0 {
        blkalign = par.block_align;
    } else {
        blkalign = bps * par.ch_layout.nb_channels / rustmpeg_util::av_gcd(8, i64::from(bps)) as i32;
    }

    let bytespersec: i32;
    if par.codec_id == AV_CODEC_ID_PCM_U8
        || par.codec_id == AV_CODEC_ID_PCM_S24LE
        || par.codec_id == AV_CODEC_ID_PCM_S32LE
        || par.codec_id == AV_CODEC_ID_PCM_F32LE
        || par.codec_id == AV_CODEC_ID_PCM_F64LE
        || par.codec_id == AV_CODEC_ID_PCM_S16LE
    {
        bytespersec = par.sample_rate.wrapping_mul(blkalign);
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        bytespersec = 800;
    } else if par.codec_id == AV_CODEC_ID_ADPCM_MS
        || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV
    {
        if frame_size <= 0 {
            return Err(averror(EINVAL));
        }
        bytespersec = (i64::from(par.sample_rate) * i64::from(blkalign) / i64::from(frame_size)) as i32;
    } else {
        bytespersec = (par.bit_rate / 8) as i32;
    }
    out.extend_from_slice(&(bytespersec as u32).to_le_bytes());
    out.extend_from_slice(&(blkalign as u16).to_le_bytes());
    out.extend_from_slice(&(bps as u16).to_le_bytes());

    // Generated WAVEFORMATEX extension data.
    let mut riff_extradata: Vec<u8> = Vec::new();
    let mut use_par_extradata = false;
    if par.codec_id == AV_CODEC_ID_MP3 {
        riff_extradata.extend_from_slice(&1u16.to_le_bytes()); // wID
        riff_extradata.extend_from_slice(&2u32.to_le_bytes()); // fdwFlags
        riff_extradata.extend_from_slice(&1152u16.to_le_bytes()); // nBlockSize
        riff_extradata.extend_from_slice(&1u16.to_le_bytes()); // nFramesPerBlock
        riff_extradata.extend_from_slice(&1393u16.to_le_bytes()); // nCodecDelay
    } else if par.codec_id == AV_CODEC_ID_MP2 {
        riff_extradata.extend_from_slice(&2u16.to_le_bytes()); // fwHeadLayer
        riff_extradata.extend_from_slice(&(par.bit_rate as u32).to_le_bytes()); // dwHeadBitrate
        riff_extradata.extend_from_slice(
            &(if par.ch_layout.nb_channels == 2 { 1u16 } else { 8u16 }).to_le_bytes(),
        ); // fwHeadMode
        riff_extradata.extend_from_slice(&0u16.to_le_bytes()); // fwHeadModeExt
        riff_extradata.extend_from_slice(&1u16.to_le_bytes()); // wHeadEmphasis
        riff_extradata.extend_from_slice(&16u16.to_le_bytes()); // fwHeadFlags
        riff_extradata.extend_from_slice(&0u32.to_le_bytes()); // dwPTSLow
        riff_extradata.extend_from_slice(&0u32.to_le_bytes()); // dwPTSHigh
    } else if par.codec_id == AV_CODEC_ID_G723_1 {
        riff_extradata.extend_from_slice(&0x9ace0002u32.to_le_bytes());
        riff_extradata.extend_from_slice(&0xaea2f732u32.to_le_bytes());
        riff_extradata.extend_from_slice(&0xacdeu16.to_le_bytes());
    } else if par.codec_id == AV_CODEC_ID_GSM_MS
        || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV
    {
        riff_extradata.extend_from_slice(&(frame_size as u16).to_le_bytes());
    } else if !par.extradata.is_empty() {
        use_par_extradata = true;
    }

    let extradata: &[u8] = if use_par_extradata {
        &par.extradata
    } else {
        &riff_extradata
    };

    if waveformatextensible {
        // s->strict_std_compliance is FF_COMPLIANCE_NORMAL (0) by default in
        // the local model, so the first disjunct is false and the mask is
        // written only when it fits in 18 bits.
        let write_channel_mask = flags & FF_PUT_WAV_HEADER_SKIP_CHANNELMASK == 0
            && par.ch_layout.mask < 0x40000;
        // 22 is WAVEFORMATEXTENSIBLE size.
        out.extend_from_slice(&((extradata.len() + 22) as u16).to_le_bytes());
        out.extend_from_slice(&(bps as u16).to_le_bytes());
        let mask = if write_channel_mask {
            par.ch_layout.mask as u32
        } else {
            0
        };
        out.extend_from_slice(&mask.to_le_bytes());
        if par.codec_id == AV_CODEC_ID_EAC3 || par.codec_id == AV_CODEC_ID_DFPWM {
            if let Some((_, guid)) = WAV_GUIDS.iter().find(|(id, _)| *id == par.codec_id) {
                out.extend_from_slice(guid);
            } else {
                out.extend_from_slice(&[0u8; 16]);
            }
        } else {
            out.extend_from_slice(&par.codec_tag.to_le_bytes());
            out.extend_from_slice(&0x00100000u32.to_le_bytes());
            out.extend_from_slice(&0xAA000080u32.to_le_bytes());
            out.extend_from_slice(&0x719B3800u32.to_le_bytes());
        }
    } else if flags & FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX != 0
        || par.codec_tag != 0x0001
        || !extradata.is_empty()
    {
        // WAVEFORMATEX
        if par.codec_tag == 0x1610 {
            // HEAACWAVEFORMAT
            out.extend_from_slice(&((par.extradata.len() + 12) as u16).to_le_bytes());
            out.extend_from_slice(&(if par.extradata.is_empty() { 1u16 } else { 0u16 }).to_le_bytes());
            out.extend_from_slice(&0xFEu16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        } else if par.codec_tag == 0xFF && par.extradata.is_empty() {
            return Err(averror(EINVAL));
        } else {
            out.extend_from_slice(&(extradata.len() as u16).to_le_bytes()); // cbSize
        }
    }
    out.extend_from_slice(extradata);
    let mut hdrsize = (out.len() - hdrstart) as i32;
    if hdrsize & 1 != 0 {
        hdrsize += 1;
        out.push(0);
    }
    Ok(hdrsize)
}

/// `ff_put_bmp_header()` (libavformat/riffenc.c).
pub fn ff_put_bmp_header(
    out: &mut Vec<u8>,
    par: &AVCodecParameters,
    for_asf: bool,
    ignore_extradata: bool,
    rgb_frame_is_flipped: bool,
) {
    use rustmpeg_util::pixfmt::{
        AV_PIX_FMT_MONOBLACK, AV_PIX_FMT_MONOWHITE, AV_PIX_FMT_NONE, AV_PIX_FMT_PAL8,
    };
    // Upstream compares 9 bytes against the string literal "BottomUp"
    // (8 characters plus the NUL terminator).
    let flipped_extradata = par.extradata.len() >= 9
        && &par.extradata[par.extradata.len() - 9..] == b"BottomUp\0";
    let keep_height = flipped_extradata || rgb_frame_is_flipped;
    let extradata_size = par.extradata.len() - 9 * usize::from(flipped_extradata);
    let mut pix_fmt = par.format;
    if pix_fmt == AV_PIX_FMT_NONE && par.bits_per_coded_sample == 1 {
        pix_fmt = AV_PIX_FMT_MONOWHITE;
    }
    let pal_avi = !for_asf
        && (pix_fmt == AV_PIX_FMT_PAL8
            || pix_fmt == AV_PIX_FMT_MONOWHITE
            || pix_fmt == AV_PIX_FMT_MONOBLACK);

    // Size (not including the size of the color table or color masks)
    let hdr_size = 40i32 + if ignore_extradata || pal_avi {
        0
    } else {
        extradata_size as i32
    };
    out.extend_from_slice(&(hdr_size as u32).to_le_bytes());
    out.extend_from_slice(&(par.width as u32).to_le_bytes());
    // We always store RGB TopDown
    let height = if par.codec_tag != 0 || keep_height {
        par.height
    } else {
        -par.height
    };
    out.extend_from_slice(&(height as u32).to_le_bytes());
    // planes
    out.extend_from_slice(&1u16.to_le_bytes());
    let bpp = if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample
    } else {
        24
    };
    // depth
    out.extend_from_slice(&(bpp as u16).to_le_bytes());
    // compression type
    let compression = if par.codec_id == AV_CODEC_ID_MSRLE {
        1u32
    } else {
        par.codec_tag
    };
    out.extend_from_slice(&compression.to_le_bytes());
    let size_image = par
        .width
        .wrapping_mul(par.height)
        .wrapping_mul(bpp)
        .wrapping_add(7)
        / 8;
    out.extend_from_slice(&(size_image as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let clrused = if pal_avi && par.codec_id != AV_CODEC_ID_MSRLE {
        1i32.wrapping_shl(par.bits_per_coded_sample as u32)
    } else {
        0
    };
    out.extend_from_slice(&(clrused as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    if !ignore_extradata {
        if !par.extradata.is_empty() {
            out.extend_from_slice(&par.extradata[..extradata_size]);
            if !for_asf && extradata_size & 1 != 0 {
                out.push(0);
            }
        } else if pal_avi {
            for i in 0..1i32.wrapping_shl(par.bits_per_coded_sample as u32) {
                let pal = if (i == 0 && pix_fmt == AV_PIX_FMT_MONOWHITE)
                    || (i == 1 && pix_fmt == AV_PIX_FMT_MONOBLACK)
                {
                    0xffffffu32
                } else {
                    0
                };
                out.extend_from_slice(&pal.to_le_bytes());
            }
        }
    }
}

/// `ff_codec_guid_get_id()` (riffdec.c).
#[must_use]
pub fn ff_codec_guid_get_id(guids: &[(i32, [u8; 16])], guid: &[u8; 16]) -> i32 {
    for &(id, g) in guids {
        if &g == guid {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_get_pcm_codec_id()` (libavformat/utils.c).
#[must_use]
pub fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be {
                    AV_CODEC_ID_PCM_F32BE
                } else {
                    AV_CODEC_ID_PCM_F32LE
                }
            }
            64 => {
                if be {
                    AV_CODEC_ID_PCM_F64BE
                } else {
                    AV_CODEC_ID_PCM_F64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_S16BE
                } else {
                    AV_CODEC_ID_PCM_S16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_S24BE
                } else {
                    AV_CODEC_ID_PCM_S24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_S32BE
                } else {
                    AV_CODEC_ID_PCM_S32LE
                }
            }
            8 => {
                if be {
                    AV_CODEC_ID_PCM_S64BE
                } else {
                    AV_CODEC_ID_PCM_S64LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    } else {
        match bps {
            1 => AV_CODEC_ID_PCM_U8,
            2 => {
                if be {
                    AV_CODEC_ID_PCM_U16BE
                } else {
                    AV_CODEC_ID_PCM_U16LE
                }
            }
            3 => {
                if be {
                    AV_CODEC_ID_PCM_U24BE
                } else {
                    AV_CODEC_ID_PCM_U24LE
                }
            }
            4 => {
                if be {
                    AV_CODEC_ID_PCM_U32BE
                } else {
                    AV_CODEC_ID_PCM_U32LE
                }
            }
            _ => AV_CODEC_ID_NONE,
        }
    }
}

/// `ff_wav_codec_get_id()` (riffdec.c).
#[must_use]
pub fn ff_wav_codec_get_id(tag: u32, bps: i32) -> i32 {
    let mut id = ff_codec_get_id(WAV_TAGS, tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        id = ff_get_pcm_codec_id(bps, false, false, !1);
    } else if id == AV_CODEC_ID_PCM_F32LE {
        id = ff_get_pcm_codec_id(bps, true, false, 0);
    }
    if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        id = AV_CODEC_ID_ADPCM_ZORK;
    }
    id
}

/// `parse_waveformatex()` (riffdec.c).
fn parse_waveformatex(io: &mut SliceIo<'_>, par: &mut AVCodecParameters) {
    const FF_AMBISONIC_BASE_GUID: [u8; 12] = [
        0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
    ];
    const FF_BROKEN_BASE_GUID: [u8; 12] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA,
    ];
    const FF_MEDIASUBTYPE_BASE_GUID: [u8; 12] = [
        0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let bps = io.rl16();
    if bps != 0 {
        par.bits_per_coded_sample = i32::from(bps);
    }
    let mask = io.rl32(); // dwChannelMask
    if mask != 0 {
        // av_channel_layout_from_mask(): returns EINVAL for 0, else native.
        par.ch_layout = ChannelLayout::from_mask(u64::from(mask));
    }
    let subformat_v = io.read_zero(16);
    let mut subformat = [0u8; 16];
    subformat.copy_from_slice(&subformat_v);
    if &subformat[4..] == &FF_AMBISONIC_BASE_GUID
        || &subformat[4..] == &FF_BROKEN_BASE_GUID
        || &subformat[4..] == &FF_MEDIASUBTYPE_BASE_GUID
    {
        par.codec_tag = u32::from_le_bytes([subformat[0], subformat[1], subformat[2], subformat[3]]);
        par.codec_id = ff_wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
    } else {
        par.codec_id = ff_codec_guid_get_id(WAV_GUIDS, &subformat);
    }
}

/// `compute_bitrate()` (riffdec.c).
fn compute_bitrate(par: &AVCodecParameters) -> i64 {
    if par.sample_rate <= 0 || par.block_align <= 0 || par.ch_layout.nb_channels <= 0 {
        return 0;
    }
    match par.codec_id {
        AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_U16LE
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S64LE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW => {
            let block_align =
                ((par.bits_per_coded_sample + 7) / 8) * par.ch_layout.nb_channels;
            if par.block_align != block_align {
                return 0;
            }
            i64::from(par.sample_rate) * i64::from(block_align) * 8
        }
        AV_CODEC_ID_ADPCM_MS | AV_CODEC_ID_ADPCM_IMA_WAV => {
            let frame_size = av_get_audio_frame_duration2(par, par.block_align);
            if frame_size <= 0 {
                return 0;
            }
            8 * i64::from(par.sample_rate) * i64::from(par.block_align) / i64::from(frame_size)
        }
        _ => 0,
    }
}

/// `ff_get_wav_header()` (riffdec.c).
pub fn ff_get_wav_header(
    par: &mut AVCodecParameters,
    buf: &[u8],
    size_in: i32,
    big_endian: bool,
) -> Result<(), i32> {
    if size_in < 14 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut io = SliceIo::new(buf);
    let mut channels: i32 = 0;
    let mut bitrate: u64 = 0;

    // av_channel_layout_uninit(&par->ch_layout)
    par.ch_layout = ChannelLayout::default();
    par.codec_type = AVMEDIA_TYPE_AUDIO;
    let id: i32;
    if !big_endian {
        id = i32::from(io.rl16());
        if id != 0x0165 {
            channels = i32::from(io.rl16());
            par.sample_rate = io.rl32() as i32;
            bitrate = u64::from(io.rl32()) * 8;
            par.block_align = i32::from(io.rl16());
        }
    } else {
        id = i32::from(io.rb16());
        channels = i32::from(io.rb16());
        par.sample_rate = io.rb32() as i32;
        bitrate = u64::from(io.rb32()) * 8;
        par.block_align = i32::from(io.rb16());
    }
    let mut size = size_in;
    if size == 14 {
        par.bits_per_coded_sample = 8;
    } else if !big_endian {
        par.bits_per_coded_sample = i32::from(io.rl16());
    } else {
        par.bits_per_coded_sample = i32::from(io.rb16());
    }
    if id == 0xFFFE {
        par.codec_tag = 0;
    } else {
        par.codec_tag = id as u32;
        par.codec_id = ff_wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
    }
    if size >= 18 && id != 0x0165 {
        /* WAVEFORMATEX */
        let mut cb_size = i32::from(io.rl16());
        if big_endian {
            return Err(AVERROR_PATCHWELCOME);
        }
        size -= 18;
        cb_size = cb_size.min(size);
        if cb_size >= 22 && id == 0xfffe {
            /* WAVEFORMATEXTENSIBLE */
            parse_waveformatex(&mut io, par);
            cb_size -= 22;
            size -= 22;
        } else if cb_size >= 12 && id == 0x1610 {
            /* HEAACWAVEFORMAT */
            let payload_type = i32::from(io.rl16());
            if payload_type == 3 {
                par.codec_id = AV_CODEC_ID_AAC_LATM;
            }
            let _ = io.rl16(); // wAudioProfileLevelIndication
            let struct_type = i32::from(io.rl16());
            if struct_type != 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            let _ = io.rl16(); // wReserved1
            let _ = io.rl32(); // dwReserved2
            cb_size -= 12;
            size -= 12;
        }
        if cb_size > 0 {
            par.extradata = io.read_zero(cb_size as usize);
            size -= cb_size;
        }
        /* It is possible for the chunk to contain garbage at the end */
        if size > 0 {
            io.skip(size as usize);
        }
    } else if id == 0x0165 && size >= 32 {
        size -= 4;
        par.extradata = io.read_zero(size as usize);
        let nb_streams = i32::from(u16::from_le_bytes([
            par.extradata.get(4).copied().unwrap_or(0),
            par.extradata.get(5).copied().unwrap_or(0),
        ]));
        par.sample_rate = i32::from_le_bytes([
            par.extradata.get(12).copied().unwrap_or(0),
            par.extradata.get(13).copied().unwrap_or(0),
            par.extradata.get(14).copied().unwrap_or(0),
            par.extradata.get(15).copied().unwrap_or(0),
        ]);
        channels = 0;
        bitrate = 0;
        if size < 8 + nb_streams * 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..nb_streams as usize {
            let idx = 8 + i * 20 + 17;
            channels += i32::from(par.extradata.get(idx).copied().unwrap_or(0));
        }
    }

    par.bit_rate = bitrate as i64;

    if par.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if par.codec_id == AV_CODEC_ID_AAC_LATM {
        /* Channels and sample_rate values are those prior to applying SBR
         * and/or PS. */
        channels = 0;
        par.sample_rate = 0;
    }
    /* override bits_per_coded_sample for G.726 */
    if par.codec_id == AV_CODEC_ID_ADPCM_G726 && par.sample_rate != 0 {
        par.bits_per_coded_sample = (par.bit_rate / i64::from(par.sample_rate)) as i32;
    }

    if par.codec_id == AV_CODEC_ID_ADPCM_RHETOREX && par.bits_per_coded_sample == 3 {
        par.sample_rate = (i64::from(par.sample_rate) * 3 / 4) as i32;
    }

    /* ignore WAVEFORMATEXTENSIBLE layout if different from channel count */
    if channels != par.ch_layout.nb_channels {
        par.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
    }

    let expected_bitrate = compute_bitrate(par);
    if expected_bitrate != 0 && par.bit_rate / 8 != expected_bitrate / 8 {
        par.bit_rate = expected_bitrate;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn par_none() -> AVCodecParameters {
        AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE)
    }

    #[test]
    fn tag_tables_are_complete_and_ordered() {
        assert_eq!(BMP_TAGS.len(), 457);
        assert_eq!(MOV_VIDEO_TAGS.len(), 235);
        assert_eq!(MOV_AUDIO_TAGS.len(), 60);
        assert_eq!(WAV_TAGS.len(), 86);

        assert_eq!(
            ff_codec_get_id(MOV_AUDIO_TAGS, mktag(b'm', b'p', b'4', b'a')),
            AV_CODEC_ID_AAC
        );
        assert_eq!(
            ff_codec_get_id(MOV_AUDIO_TAGS, mktag(b's', b'o', b'w', b't')),
            AV_CODEC_ID_PCM_S16LE
        );
        assert_eq!(
            ff_codec_get_id(MOV_AUDIO_TAGS, mktag(b't', b'w', b'o', b's')),
            AV_CODEC_ID_PCM_S16BE
        );
        assert_eq!(
            ff_codec_get_id(MOV_AUDIO_TAGS, mktag(b'r', b'a', b'w', b' ')),
            AV_CODEC_ID_PCM_U8
        );
        assert_eq!(
            ff_codec_get_id(MOV_AUDIO_TAGS, 0x6D730055),
            AV_CODEC_ID_MP3
        );

        assert_eq!(
            ff_codec_get_id(BMP_TAGS, mktag(b'M', b'S', b'V', b'C')),
            AV_CODEC_ID_MSVIDEO1
        );
        // Exact match fails, the case-insensitive second pass matches.
        assert_eq!(
            ff_codec_get_id(BMP_TAGS, mktag(b'm', b's', b'v', b'c')),
            AV_CODEC_ID_MSVIDEO1
        );
        assert_eq!(
            ff_codec_get_id(BMP_TAGS, mktag(b'D', b'I', b'V', b'X')),
            AV_CODEC_ID_MPEG4
        );
        // 'apch' exists only in ff_codec_movvideo_tags.
        assert_eq!(
            ff_codec_get_id(BMP_TAGS, mktag(b'a', b'p', b'c', b'h')),
            AV_CODEC_ID_NONE
        );
        assert_eq!(
            ff_codec_get_id(MOV_VIDEO_TAGS, mktag(b'a', b'p', b'c', b'h')),
            AV_CODEC_ID_PRORES
        );
        assert_eq!(
            ff_codec_get_id(MOV_VIDEO_TAGS, mktag(b'r', b'a', b'w', b' ')),
            AV_CODEC_ID_RAWVIDEO
        );
        assert_eq!(
            ff_codec_get_id(BMP_TAGS, mktag(b'z', b'z', b'z', b'z')),
            AV_CODEC_ID_NONE
        );
    }

    #[test]
    fn pcm_codec_id_and_wav_codec_get_id() {
        assert_eq!(
            ff_get_pcm_codec_id(16, false, false, !1),
            AV_CODEC_ID_PCM_S16LE
        );
        assert_eq!(
            ff_get_pcm_codec_id(8, false, false, !1),
            AV_CODEC_ID_PCM_U8
        );
        assert_eq!(
            ff_get_pcm_codec_id(24, false, true, !1),
            AV_CODEC_ID_PCM_S24BE
        );
        assert_eq!(
            ff_get_pcm_codec_id(32, true, false, 0),
            AV_CODEC_ID_PCM_F32LE
        );
        assert_eq!(
            ff_get_pcm_codec_id(64, true, true, 0),
            AV_CODEC_ID_PCM_F64BE
        );
        assert_eq!(ff_get_pcm_codec_id(0, false, false, !1), AV_CODEC_ID_NONE);

        assert_eq!(ff_wav_codec_get_id(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ff_wav_codec_get_id(0x0001, 8), AV_CODEC_ID_PCM_U8);
        assert_eq!(ff_wav_codec_get_id(0x0002, 4), AV_CODEC_ID_ADPCM_MS);
        assert_eq!(ff_wav_codec_get_id(0x0055, 0), AV_CODEC_ID_MP3);
        assert_eq!(ff_wav_codec_get_id(0x0161, 0), AV_CODEC_ID_WMAV2);
        assert_eq!(ff_wav_codec_get_id(0x0011, 8), AV_CODEC_ID_ADPCM_ZORK);
        assert_eq!(ff_wav_codec_get_id(0x9999, 16), AV_CODEC_ID_NONE);
    }

    #[test]
    fn wav_header_size_less_than_14_is_invalid() {
        let mut par = par_none();
        assert_eq!(
            ff_get_wav_header(&mut par, &[0u8; 13], 13, false),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn wav_header_plain_waveformat_14_bytes() {
        // tag 1, 1 channel, 8000 Hz, 8000 bytes/s, block align 1.
        let buf = [0x01, 0x00, 0x01, 0x00, 0x40, 0x1F, 0x00, 0x00, 0x40, 0x1F, 0x00, 0x00, 0x01, 0x00];
        let mut par = par_none();
        ff_get_wav_header(&mut par, &buf, 14, false).unwrap();
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(par.codec_tag, 1);
        assert_eq!(par.sample_rate, 8000);
        assert_eq!(par.ch_layout.nb_channels, 1);
        assert_eq!(par.bits_per_coded_sample, 8);
        assert_eq!(par.block_align, 1);
        // 8000 * 1 * 8 = 64000.
        assert_eq!(par.bit_rate, 64_000);
        assert!(par.extradata.is_empty());
    }

    #[test]
    fn wav_header_plain_waveformatex_bitrate_override() {
        // tag 1, 2 channels, 48000 Hz, bogus 1000 bytes/s, block align 4,
        // 16 bits, cbSize 0.
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&48_000u32.to_le_bytes());
        buf.extend_from_slice(&1000u32.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        let mut par = par_none();
        ff_get_wav_header(&mut par, &buf, 18, false).unwrap();
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(par.sample_rate, 48_000);
        assert_eq!(par.ch_layout.nb_channels, 2);
        assert_eq!(par.ch_layout.mask, 0);
        // Overridden by compute_bitrate: 48000 * 4 * 8.
        assert_eq!(par.bit_rate, 1_536_000);
        assert!(par.extradata.is_empty());
    }

    #[test]
    fn wav_header_waveformatextensible_guid_and_mask() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0xFFFEu16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&48_000u32.to_le_bytes());
        buf.extend_from_slice(&192_000u32.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        buf.extend_from_slice(&16u16.to_le_bytes()); // valid bits
        buf.extend_from_slice(&3u32.to_le_bytes()); // FL|FR
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&[
            0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
        ]);
        let mut par = par_none();
        ff_get_wav_header(&mut par, &buf, buf.len() as i32, false).unwrap();
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(par.codec_tag, 1);
        assert_eq!(par.bits_per_coded_sample, 16);
        assert_eq!(par.ch_layout.mask, 3);
        assert_eq!(par.ch_layout.nb_channels, 2);
        assert_eq!(par.bit_rate, 1_536_000);
        assert!(par.extradata.is_empty());

        // Unknown subformat GUID: looked up in ff_codec_wav_guids (AC-3).
        let mut buf2 = buf[..18].to_vec();
        buf2.extend_from_slice(&16u16.to_le_bytes());
        buf2.extend_from_slice(&0u32.to_le_bytes());
        buf2.extend_from_slice(&[
            0x2C, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C,
            0xBB, 0xEA,
        ]);
        let mut par2 = par_none();
        ff_get_wav_header(&mut par2, &buf2, buf2.len() as i32, false).unwrap();
        assert_eq!(par2.codec_id, AV_CODEC_ID_AC3);
        assert_eq!(par2.codec_tag, 0);
    }

    #[test]
    fn wav_header_heaacwaveform() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x1610u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&24_000u32.to_le_bytes());
        buf.extend_from_slice(&3000u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(&12u16.to_le_bytes()); // cbSize
        buf.extend_from_slice(&3u16.to_le_bytes()); // wPayloadType -> AAC_LATM
        buf.extend_from_slice(&0u16.to_le_bytes()); // wAudioProfileLevelIndication
        buf.extend_from_slice(&0u16.to_le_bytes()); // wStructType
        buf.extend_from_slice(&0u16.to_le_bytes()); // wReserved1
        buf.extend_from_slice(&0u32.to_le_bytes()); // dwReserved2
        let mut par = par_none();
        ff_get_wav_header(&mut par, &buf, buf.len() as i32, false).unwrap();
        assert_eq!(par.codec_id, AV_CODEC_ID_AAC_LATM);
        // AAC_LATM resets channels and sample rate (they describe core only).
        assert_eq!(par.sample_rate, 0);
        assert_eq!(par.ch_layout.nb_channels, 0);
        assert!(par.extradata.is_empty());
    }

    #[test]
    fn wav_header_explicit_extradata_from_cbsize() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x0002u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&8000u32.to_le_bytes());
        buf.extend_from_slice(&4050u32.to_le_bytes());
        buf.extend_from_slice(&256u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes()); // cbSize
        buf.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut par = par_none();
        ff_get_wav_header(&mut par, &buf, buf.len() as i32, false).unwrap();
        assert_eq!(par.codec_id, AV_CODEC_ID_ADPCM_MS);
        assert_eq!(par.extradata, vec![0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(par.sample_rate, 8000);
    }

    #[test]
    fn wav_header_invalid_sample_rate() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        let mut par = par_none();
        assert_eq!(
            ff_get_wav_header(&mut par, &buf, buf.len() as i32, false),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn big_endian_waveformatex_is_patchwelcome() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u16.to_be_bytes());
        buf.extend_from_slice(&1u16.to_be_bytes());
        buf.extend_from_slice(&8000u32.to_be_bytes());
        buf.extend_from_slice(&8000u32.to_be_bytes());
        buf.extend_from_slice(&1u16.to_be_bytes());
        buf.extend_from_slice(&16u16.to_be_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes()); // cbSize read little-endian
        let mut par = par_none();
        assert_eq!(
            ff_get_wav_header(&mut par, &buf, buf.len() as i32, true),
            Err(AVERROR_PATCHWELCOME)
        );
    }

    #[test]
    fn ff_codec_get_tag_returns_first_match() {
        assert_eq!(ff_codec_get_tag(BMP_TAGS, AV_CODEC_ID_H264), mktag(b'H', b'2', b'6', b'4'));
        assert_eq!(ff_codec_get_tag(BMP_TAGS, AV_CODEC_ID_MSVIDEO1), mktag(b'M', b'S', b'V', b'C'));
        assert_eq!(ff_codec_get_tag(WAV_TAGS, AV_CODEC_ID_WMAV2), 0x0161);
        assert_eq!(ff_codec_get_tag(WAV_TAGS, AV_CODEC_ID_ADPCM_MS), 0x0002);
        // First match in table order (PCM_S16LE -> 0x0001).
        assert_eq!(ff_codec_get_tag(WAV_TAGS, AV_CODEC_ID_PCM_S16LE), 0x0001);
        assert_eq!(ff_codec_get_tag(BMP_TAGS, AV_CODEC_ID_NONE), 0);
        assert_eq!(ff_codec_get_tag(MOV_VIDEO_TAGS, AV_CODEC_ID_PRORES), mktag(b'a', b'p', b'c', b'h'));
        // AV_CODEC_ID_PRORES has a mov tag but no bmp tag; SVQ1 has both.
        assert_eq!(ff_codec_get_tag(BMP_TAGS, AV_CODEC_ID_PRORES), 0);
        assert_ne!(ff_codec_get_tag(BMP_TAGS, AV_CODEC_ID_SVQ1), 0);
        assert_ne!(ff_codec_get_tag(MOV_VIDEO_TAGS, AV_CODEC_ID_SVQ1), 0);
    }

    #[test]
    fn put_bmp_header_msvideo1_exact_bytes() {
        // Oracle fixture tests/riff/vfw_msvideo1.mkv CodecPrivate (BITMAPINFOHEADER).
        let expected = [
            0x28, 0x00, 0x00, 0x00, // biSize
            0x40, 0x00, 0x00, 0x00, // biWidth = 64
            0x30, 0x00, 0x00, 0x00, // biHeight = 48
            0x01, 0x00, // biPlanes
            0x10, 0x00, // biBitCount = 16
            0x4d, 0x53, 0x56, 0x43, // biCompression = 'MSVC'
            0x00, 0x18, 0x00, 0x00, // biSizeImage = 64*48*16/8
            0x00, 0x00, 0x00, 0x00, // biXPelsPerMeter
            0x00, 0x00, 0x00, 0x00, // biYPelsPerMeter
            0x00, 0x00, 0x00, 0x00, // biClrUsed
            0x00, 0x00, 0x00, 0x00, // biClrImportant
        ];
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_MSVIDEO1;
        par.codec_tag = mktag(b'M', b'S', b'V', b'C');
        par.width = 64;
        par.height = 48;
        par.bits_per_coded_sample = 16;
        let mut out = Vec::new();
        ff_put_bmp_header(&mut out, &par, false, false, false);
        assert_eq!(out, expected);
    }

    #[test]
    fn put_bmp_header_height_and_extra_data() {
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_MSVIDEO1;
        par.codec_tag = 0;
        par.width = 8;
        par.height = 4;
        par.bits_per_coded_sample = 24;
        // rgb_frame_is_flipped keeps the height positive.
        let mut out = Vec::new();
        ff_put_bmp_header(&mut out, &par, false, false, true);
        assert_eq!(&out[8..12], &4i32.to_le_bytes());
        // Without flipping or a codec tag the height is stored top-down (negative).
        let mut out = Vec::new();
        ff_put_bmp_header(&mut out, &par, false, false, false);
        assert_eq!(&out[8..12], &(-4i32).to_le_bytes());
        // Upstream compares 9 bytes against the C string literal "BottomUp"
        // (8 characters plus the NUL terminator); that 9-byte marker is
        // removed from the extradata and keeps the height positive.
        par.extradata = b"ABCDEBottomUp\0".to_vec();
        let mut out = Vec::new();
        ff_put_bmp_header(&mut out, &par, false, false, false);
        assert_eq!(&out[8..12], &4i32.to_le_bytes());
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 45);
        // biSize field is 40 + extradata_size, the header itself is always 40 bytes.
        assert_eq!(out.len(), 40 + 5 + 1); // header + extradata + odd-length pad
        assert_eq!(&out[40..45], b"ABCDE");
        assert_eq!(out[45], 0);
        // PAL8 with no extradata writes a 256-entry color table.
        let mut pal = par_none();
        pal.codec_id = AV_CODEC_ID_MSVIDEO1;
        pal.codec_tag = mktag(b'M', b'S', b'V', b'C');
        pal.format = rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
        pal.bits_per_coded_sample = 8;
        pal.width = 4;
        pal.height = 4;
        let mut out = Vec::new();
        ff_put_bmp_header(&mut out, &pal, false, false, false);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 40);
        assert_eq!(u32::from_le_bytes(out[32..36].try_into().unwrap()), 1 << 8);
        assert_eq!(out.len(), 40 + 256 * 4);
    }

    #[test]
    fn put_wav_header_adpcm_ms_exact_bytes() {
        // Oracle fixture tests/riff/acm_adpcm_ms.mkv CodecPrivate.
        let extra = [
            0xf4, 0x07, 0x07, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0xff, 0x00, 0x00,
            0x00, 0x00, 0xc0, 0x00, 0x40, 0x00, 0xf0, 0x00, 0x00, 0x00, 0xcc, 0x01, 0x30, 0xff,
            0x88, 0x01, 0x18, 0xff,
        ];
        let expected = [
            0x02, 0x00, // wFormatTag = 2
            0x01, 0x00, // nChannels = 1
            0x40, 0x1f, 0x00, 0x00, // nSamplesPerSec = 8000
            0xb7, 0x0f, 0x00, 0x00, // nAvgBytesPerSec = 4023
            0x00, 0x04, // nBlockAlign = 1024
            0x04, 0x00, // wBitsPerSample = 4
            0x20, 0x00, // cbSize = 32
        ];
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_ADPCM_MS;
        par.codec_tag = 0x0002;
        par.sample_rate = 8000;
        par.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        par.bits_per_coded_sample = 4;
        par.block_align = 1024;
        par.extradata = extra.to_vec();
        let mut out = Vec::new();
        let n = ff_put_wav_header(&par, &mut out, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX).unwrap();
        assert_eq!(n as usize, out.len());
        assert_eq!(&out[..18], &expected);
        assert_eq!(&out[18..], &extra);
    }

    #[test]
    fn put_wav_header_waveformatextensible_and_channelmask_flag() {
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_PCM_S16LE;
        par.codec_tag = 0x0001;
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout { mask: 0x3f, nb_channels: 6 };
        par.bits_per_coded_sample = 16;
        let mut out = Vec::new();
        let n = ff_put_wav_header(&par, &mut out, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX).unwrap();
        assert_eq!(n as usize, out.len());
        assert_eq!(out.len(), 40);
        assert_eq!(out[0..2], 0xfffeu16.to_le_bytes());
        assert_eq!(out[2..4], 6u16.to_le_bytes());
        assert_eq!(out[4..8], 48000u32.to_le_bytes());
        // sample_rate * block_align, block_align = 16 * 6 / gcd(8,16) = 12
        assert_eq!(out[8..12], (48000u32 * 12).to_le_bytes());
        assert_eq!(out[12..14], 12u16.to_le_bytes());
        assert_eq!(out[14..16], 16u16.to_le_bytes());
        assert_eq!(out[16..18], 22u16.to_le_bytes()); // cbSize
        assert_eq!(out[18..20], 16u16.to_le_bytes()); // valid bits
        assert_eq!(out[20..24], 0x3fu32.to_le_bytes()); // channel mask
        assert_eq!(out[24..28], 1u32.to_le_bytes()); // subformat tag
        assert_eq!(out[28..32], 0x00100000u32.to_le_bytes());
        assert_eq!(out[32..36], 0xAA000080u32.to_le_bytes());
        assert_eq!(out[36..40], 0x719B3800u32.to_le_bytes());

        // SKIP_CHANNELMASK zeroes dwChannelMask only.
        let mut out = Vec::new();
        ff_put_wav_header(
            &par,
            &mut out,
            FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX | FF_PUT_WAV_HEADER_SKIP_CHANNELMASK,
        )
        .unwrap();
        assert_eq!(out[20..24], 0u32.to_le_bytes());
        assert_eq!(out[24..28], 1u32.to_le_bytes());
    }

    #[test]
    fn put_wav_header_errors() {
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_PCM_S16LE;
        par.codec_tag = 0x10000; // > 0xffff
        let mut out = Vec::new();
        assert_eq!(ff_put_wav_header(&par, &mut out, 0), Err(-1));

        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_ADPCM_SWF;
        par.codec_tag = 0x1234;
        par.block_align = 0;
        let mut out = Vec::new();
        assert_eq!(ff_put_wav_header(&par, &mut out, 0), Err(averror(22)));

        // ADTS with tag 0xff and no extradata is rejected.
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_AAC;
        par.codec_tag = 0xFF;
        let mut out = Vec::new();
        assert_eq!(ff_put_wav_header(&par, &mut out, 0), Err(averror(22)));
    }

    #[test]
    fn put_wav_header_generated_extradata_mp3_gsm() {
        // MP3: 12 bytes of generated extradata, cbSize = 12.
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_MP3;
        par.codec_tag = 0x0055;
        par.sample_rate = 44100;
        par.ch_layout = ChannelLayout { mask: 0, nb_channels: 2 };
        let mut out = Vec::new();
        ff_put_wav_header(&par, &mut out, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX).unwrap();
        assert_eq!(u16::from_le_bytes(out[16..18].try_into().unwrap()), 12);
        assert_eq!(out.len(), 18 + 12); // even total, no padding
        assert_eq!(&out[18..22], &[
            1, 0, 2, 0,
        ]); // wID = 1, fdwFlags = 2 (low half)
        assert_eq!(&out[24..26], &1152u16.to_le_bytes()); // nBlockSize

        // GSM_MS: generated wSamplesPerBlock from av_get_audio_frame_duration2.
        let mut par = par_none();
        par.codec_id = AV_CODEC_ID_GSM_MS;
        par.codec_tag = 0x0031;
        par.sample_rate = 8000;
        par.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        par.block_align = 65;
        let mut out = Vec::new();
        ff_put_wav_header(&par, &mut out, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX).unwrap();
        assert_eq!(u16::from_le_bytes(out[16..18].try_into().unwrap()), 2);
        let samples = u16::from_le_bytes(out[18..20].try_into().unwrap());
        assert!(samples > 0);
    }
}
