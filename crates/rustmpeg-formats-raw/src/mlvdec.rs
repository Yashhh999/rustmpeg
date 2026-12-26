//! Magic Lantern Video (MLV) demuxer - port of `libavformat/mlvdec.c`
//! (`ff_mlv_demuxer`, FFmpeg release/9.1).
//!
//! MLV is the raw-video container written by Magic Lantern firmware. A file
//! starts with a 52-byte `MLVI` header block followed by a sequence of
//! 16-byte-headed blocks (`type` u32, `size` u32, `timestamp` u64, then
//! `size - 16` payload bytes). The blocks used by the demuxer:
//!
//! ```text
//! MLVI  file header: version "v2.0", guid u64, fileNum/fileCount/fileFlags,
//!                   videoClass u16, audioClass u16, nbVideoFrames u32,
//!                   nbAudioFrames u32, fps num/den u32 (only when video)
//! RAWI  raw format info (164-byte payload): width/height u16, api version,
//!                   pitch/frame_size, bits_per_coded_sample u32, black/white
//!                   level u32, xywh/active_area/exposure_bias, CFA pattern,
//!                   calibration illuminant, 9x2 color matrix, dynamic range
//! WAVI  WAVEFORMAT (16-byte payload) parsed by ff_get_wav_header
//! VIDF  video frame: frameNumber u32, crop/pan 4x u16, frameSpace u32,
//!                   frameSpace padding, then width*height*bits/8 bytes
//! AUDF  audio frame: frameNumber u32, frameSpace u32, frameSpace padding,
//!                   then the audio payload
//! INFO/IDNT/LENS/WBAL/RTCI/EXPO/STYL/VERS  metadata blocks
//! DARK/DISO/MARK/NULL/MLVI/RAWC           skipped block types
//! ```
//!
//! `read_header` scans the whole primary file once (`scan_file`), building a
//! per-stream index from the `VIDF`/`AUDF` blocks (the index entry `size`
//! field carries the file number, 100 for the primary file, exactly like
//! `ff_add_index_entry(..., file, 0, AVINDEX_KEYFRAME)`), collecting the
//! metadata dictionary and the RAWI format parameters. `read_packet` then
//! walks the streams round-robin (`stream_index` cycles, `pts` increments
//! after the last stream), seeks to the indexed block and reads the frame.
//!
//! Video frames are read as `width*height*bits_per_coded_sample/8` bytes
//! regardless of the block size. The LJ92 class (`RAW | 0x20`) wraps each
//! frame in a minimal 302-byte DNG/TIFF header (`get_packet_lj92`). Audio
//! frames are read as `size - 4` bytes where `size` is the block size minus
//! the 12-byte timestamp/frameNumber header, the 8-byte crop/pan (video
//! only) and the frameSpace field - i.e. the upstream arithmetic, which for
//! LJ92/audio reads a few bytes past the frame payload (observed upstream
//! behaviour, kept literal).
//!
//! ## Harness limits
//!
//! * Secondary files (`<name>00` .. `<name>99`, concatenated MLV parts) are
//!   opened through `avctx->io_open` upstream. The local `InputFormat` has no
//!   I/O-open callback, so only the primary file (index 100) is scanned; the
//!   `pb == NULL` / `FFERROR_REDO` path in `read_packet` is unreachable and
//!   modelled as `AVERROR(EAGAIN)`.
//! * `read_close` (closing the secondary files) has no trait analogue; the
//!   primary file is owned by the caller.
//! * `avpriv_request_sample` / `av_log` diagnostics only log.
//! * `avio_feof` is the stateless positional EOF of the local `AvioRead`
//!   (the scan loop is sequential, so the sticky-flag difference is not
//!   observable).
//! * `avio_seek` return values are ignored where upstream ignores them.
//! * `read_seek` has no flags argument in the local trait: `AVSEEK_FLAG_BYTE`
//!   is the `by_bytes` parameter, `AVSEEK_FLAG_FRAME` is not representable
//!   (the C checks both); the `pb->seekable` guard is a successful no-op
//!   seek.
//! * `strftime("%Y-%m-%d %H:%M:%S")` uses the shared `rustmpeg_util`
//!   formatter plus the MSVCRT field validation (year <= 9999, month
//!   0..=11, day 1..=31, hour 0..=23, minute 0..=59, second 0..=60);
//!   out-of-range fields make the C `strftime` return 0 (no metadata).
//! * `ff_get_wav_header` is ported in full; the WAVEFORMATEX/XMA branches
//!   are unreachable because `mlvdec.c` hardcodes `size = 16`.
//! * `av_get_packet` with `size == 0` at EOF returns `Ok` (empty packet) in
//!   the shared helper while C returns `AVERROR_EOF`; only reachable with a
//!   zero-size frame (bits_per_coded_sample == 0 or audio size == 4).

use rustmpeg_codec_core::avcodec::av_image_check_size2;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AvioRead};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{
    av_reduce, strftime, Tm, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket,
    AVRational, AV_PIX_FMT_YUV420P,
};

use crate::avio_ext::{avio_r8, avio_rl16, avio_rl32, avio_rl64, avio_skip};
use crate::idx::{IndexEntry, StreamIndex, AVINDEX_KEYFRAME};
use crate::pcm::av_get_packet;

/// `MLV_VERSION` ("v2.0" including the terminating NUL, 5 bytes).
const MLV_VERSION: &[u8; 5] = b"v2.0\0";

/// `MLV_VIDEO_CLASS_RAW`.
const MLV_VIDEO_CLASS_RAW: i32 = 1;
/// `MLV_VIDEO_CLASS_YUV`.
const MLV_VIDEO_CLASS_YUV: i32 = 2;
/// `MLV_VIDEO_CLASS_JPEG`.
const MLV_VIDEO_CLASS_JPEG: i32 = 3;
/// `MLV_VIDEO_CLASS_H264`.
const MLV_VIDEO_CLASS_H264: i32 = 4;
/// `MLV_CLASS_FLAG_LJ92 | MLV_VIDEO_CLASS_RAW` (the C `case` value 0x21).
const MLV_VIDEO_CLASS_LJ92: i32 = MLV_CLASS_FLAG_LJ92 | MLV_VIDEO_CLASS_RAW;

/// `MLV_AUDIO_CLASS_WAV`.
const MLV_AUDIO_CLASS_WAV: i32 = 1;

/// `MLV_CLASS_FLAG_LJ92`.
const MLV_CLASS_FLAG_LJ92: i32 = 0x20;
/// `MLV_CLASS_FLAG_DELTA`.
const MLV_CLASS_FLAG_DELTA: i32 = 0x40;
/// `MLV_CLASS_FLAG_LZMA`.
const MLV_CLASS_FLAG_LZMA: i32 = 0x80;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = -38;
/// `FFERROR_REDO` (`FFERRTAG('R','E','D','O')`); the local driver convention
/// for the retry path is `AVERROR(EAGAIN)`.
const AVERROR_EAGAIN: i32 = -11;

/// `MAX_HEADER_SIZE` (get_packet_lj92).
const MAX_HEADER_SIZE: i32 = 2048;

/// `AV_PIX_FMT_BAYER_RGGB16LE` (not re-exported by rustmpeg-util).
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;

/// `MKTAG(a,b,c,d)` as u32.
const fn mktag4(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

/// `MKTAG('M','L','V','I')`.
const TAG_MLVI: u32 = mktag4(b'M', b'L', b'V', b'I');
/// `MKTAG('R','A','W','I')`.
const TAG_RAWI: u32 = mktag4(b'R', b'A', b'W', b'I');
/// `MKTAG('W','A','V','I')`.
const TAG_WAVI: u32 = mktag4(b'W', b'A', b'V', b'I');
/// `MKTAG('I','N','F','O')`.
const TAG_INFO: u32 = mktag4(b'I', b'N', b'F', b'O');
/// `MKTAG('I','D','N','T')`.
const TAG_IDNT: u32 = mktag4(b'I', b'D', b'N', b'T');
/// `MKTAG('L','E','N','S')`.
const TAG_LENS: u32 = mktag4(b'L', b'E', b'N', b'S');
/// `MKTAG('V','I','D','F')`.
const TAG_VIDF: u32 = mktag4(b'V', b'I', b'D', b'F');
/// `MKTAG('A','U','D','F')`.
const TAG_AUDF: u32 = mktag4(b'A', b'U', b'D', b'F');
/// `MKTAG('W','B','A','L')`.
const TAG_WBAL: u32 = mktag4(b'W', b'B', b'A', b'L');
/// `MKTAG('R','T','C','I')`.
const TAG_RTCI: u32 = mktag4(b'R', b'T', b'C', b'I');
/// `MKTAG('E','X','P','O')`.
const TAG_EXPO: u32 = mktag4(b'E', b'X', b'P', b'O');
/// `MKTAG('S','T','Y','L')`.
const TAG_STYL: u32 = mktag4(b'S', b'T', b'Y', b'L');
/// `MKTAG('V','E','R','S')`.
const TAG_VERS: u32 = mktag4(b'V', b'E', b'R', b'S');
/// `MKTAG('D','A','R','K')`.
const TAG_DARK: u32 = mktag4(b'D', b'A', b'R', b'K');
/// `MKTAG('D','I','S','O')`.
const TAG_DISO: u32 = mktag4(b'D', b'I', b'S', b'O');
/// `MKTAG('M','A','R','K')`.
const TAG_MARK: u32 = mktag4(b'M', b'A', b'R', b'K');
/// `MKTAG('N','U','L','L')`.
const TAG_NULL: u32 = mktag4(b'N', b'U', b'L', b'L');
/// `MKTAG('R','A','W','C')`.
const TAG_RAWC: u32 = mktag4(b'R', b'A', b'W', b'C');

/// TIFF tags (libavcodec/tiff.h) used by `get_packet_lj92`.
const TIFF_SUBFILE: u16 = 0xfe;
const TIFF_WIDTH: u16 = 0x100;
const TIFF_HEIGHT: u16 = 0x101;
const TIFF_BPP: u16 = 0x102;
const TIFF_COMPR: u16 = 0x103;
const TIFF_PHOTOMETRIC: u16 = 0x106;
const TIFF_FILL_ORDER: u16 = 0x10a;
const TIFF_STRIP_OFFS: u16 = 0x111;
const TIFF_SAMPLES_PER_PIXEL: u16 = 0x115;
const TIFF_ROWSPERSTRIP: u16 = 0x116;
const TIFF_STRIP_SIZE: u16 = 0x117;
const TIFF_PLANAR: u16 = 0x11c;
const TIFF_CFA_PATTERN_DIM: u16 = 0x828d;
const TIFF_CFA_PATTERN: u16 = 0x828e;
const DNG_VERSION: u16 = 0xc612;
const DNG_BLACK_LEVEL: u16 = 0xc61a;
const DNG_WHITE_LEVEL: u16 = 0xc61d;
const DNG_COLOR_MATRIX1: u16 = 0xc621;

/// `AV_TIFF_BYTE` (libavcodec/exif.h).
const AV_TIFF_BYTE: u16 = 1;
/// `AV_TIFF_SHORT`.
const AV_TIFF_SHORT: u16 = 3;
/// `AV_TIFF_LONG`.
const AV_TIFF_LONG: u16 = 4;
/// `AV_TIFF_SRATIONAL`.
const AV_TIFF_SRATIONAL: u16 = 10;

/// `TIFF_NEWJPEG` (TiffCompr).
const TIFF_NEWJPEG: u16 = 7;
/// `TIFF_PHOTOMETRIC_CFA`.
const TIFF_PHOTOMETRIC_CFA: u16 = 32803;

/// `probe`: `AV_RL32(buf) == MKTAG('M','L','V','I') && AV_RL32(buf+4) >= 52
/// && !memcmp(buf+8, MLV_VERSION, 5)`.
///
/// The C probe buffer is zero-padded past `buf_size` (AVPROBE_PADDING_SIZE),
/// so a short input is compared against zeros.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut buf = [0u8; 13];
    let n = data.len().min(buf.len());
    buf[..n].copy_from_slice(&data[..n]);
    if u32::from_le_bytes(buf[0..4].try_into().unwrap()) == TAG_MLVI
        && u32::from_le_bytes(buf[4..8].try_into().unwrap()) >= 52
        && &buf[8..13] == &MLV_VERSION[..]
    {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// C `avio_read()`: reads up to `buf.len()` bytes, returns the count (a short
/// read is kept). Zero bytes read at EOF is `AVERROR_EOF`; a protocol error
/// with zero bytes read propagates.
fn avio_read_c(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut n = 0;
    while n < buf.len() {
        match io.avio_read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) => {
                if n == 0 {
                    return Err(e);
                }
                break;
            }
        }
    }
    if n == 0 && io.avio_eof() {
        return Err(AVERROR_EOF);
    }
    Ok(n)
}

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduce bounded by `INT_MAX`;
/// an invalid result (non-exact, or num/den <= 0) leaves the time base
/// untouched. Returns the new time base and whether it was applied.
fn set_pts_info(current: AVRational, num: u32, den: u32) -> (AVRational, bool) {
    let (n, d, exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if exact != 0 && n > 0 && d > 0 {
        (AVRational::new(n, d), true)
    } else {
        (current, false)
    }
}

/// `read_string`: reads `size` bytes and stores them as the metadata `tag`
/// when the full size was read, `size != 0` and the first byte is non-NUL.
/// The value is the C string at the buffer (truncated at the first NUL).
fn read_string(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, tag: &str, size: u32) {
    if size == 0 {
        return;
    }
    let mut value: Vec<u8> = Vec::new();
    let mut remaining = size;
    let mut chunk = [0u8; 4096];
    while remaining > 0 {
        let n = chunk.len().min(remaining as usize);
        match io.avio_read(&mut chunk[..n]) {
            Ok(0) => break,
            Ok(k) => {
                value.extend_from_slice(&chunk[..k]);
                remaining -= k as u32;
            }
            Err(_) => break,
        }
    }
    if value.len() as u32 != size || value[0] == 0 {
        return;
    }
    let s = match value.iter().position(|&b| b == 0) {
        Some(p) => &value[..p],
        None => &value[..],
    };
    let s = String::from_utf8_lossy(s).into_owned();
    av_dict_set(&mut ctx.metadata, Some(tag), Some(&s), 0);
}

/// `read_uint8`.
fn read_uint8(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, tag: &str) {
    rustmpeg_util::opt::av_dict_set_int(&mut ctx.metadata, Some(tag), i64::from(avio_r8(io)), 0);
}

/// `read_uint16`.
fn read_uint16(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, tag: &str) {
    rustmpeg_util::opt::av_dict_set_int(&mut ctx.metadata, Some(tag), i64::from(avio_rl16(io)), 0);
}

/// `read_uint32`.
fn read_uint32(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, tag: &str) {
    rustmpeg_util::opt::av_dict_set_int(&mut ctx.metadata, Some(tag), i64::from(avio_rl32(io)), 0);
}

/// `read_uint64`.
fn read_uint64(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, tag: &str) {
    rustmpeg_util::opt::av_dict_set_int(&mut ctx.metadata, Some(tag), avio_rl64(io) as i64, 0);
}

/// MSVCRT `strftime("%Y-%m-%d %H:%M:%S")` for the RTCI block.
///
/// The C library validates the `struct tm` fields used by the format
/// specifiers and returns 0 (no metadata) when any is out of range:
/// year <= 9999, month 0..=11, day 1..=31, hour 0..=23, minute 0..=59,
/// second 0..=60 (leap second). The shared `rustmpeg_util::strftime`
/// formatter produces the same text for in-range fields.
fn crt_strftime_datetime(tm: &Tm) -> Option<String> {
    if !(-1900..=8099).contains(&tm.tm_year)
        || !(0..=11).contains(&tm.tm_mon)
        || !(1..=31).contains(&tm.tm_mday)
        || !(0..=23).contains(&tm.tm_hour)
        || !(0..=59).contains(&tm.tm_min)
        || !(0..=60).contains(&tm.tm_sec)
    {
        return None;
    }
    Some(strftime("%Y-%m-%d %H:%M:%S", tm))
}

// ---------------------------------------------------------------------------
// ff_get_wav_header (libavformat/riffdec.c) and its dependencies, ported for
// the WAVI block. mlvdec.c always calls it with size = 16 (plain WAVEFORMAT),
// so the WAVEFORMATEX/XMA branches are unreachable but kept literal.
// ---------------------------------------------------------------------------

/// `av_get_exact_bits_per_sample` (libavcodec/utils.c), full upstream switch.
#[must_use]
fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_8SVX_EXP
        | AV_CODEC_ID_8SVX_FIB
        | AV_CODEC_ID_ADPCM_ARGO
        | AV_CODEC_ID_ADPCM_CT
        | AV_CODEC_ID_ADPCM_IMA_ALP
        | AV_CODEC_ID_ADPCM_IMA_AMV
        | AV_CODEC_ID_ADPCM_IMA_APC
        | AV_CODEC_ID_ADPCM_IMA_APM
        | AV_CODEC_ID_ADPCM_IMA_EA_SEAD
        | AV_CODEC_ID_ADPCM_IMA_MAGIX
        | AV_CODEC_ID_ADPCM_IMA_OKI
        | AV_CODEC_ID_ADPCM_IMA_WS
        | AV_CODEC_ID_ADPCM_IMA_SSI
        | AV_CODEC_ID_ADPCM_G722
        | AV_CODEC_ID_ADPCM_YAMAHA
        | AV_CODEC_ID_ADPCM_AICA
        | AV_CODEC_ID_ADPCM_RHETOREX => 4,
        AV_CODEC_ID_DSD_LSBF
        | AV_CODEC_ID_DSD_MSBF
        | AV_CODEC_ID_DSD_LSBF_PLANAR
        | AV_CODEC_ID_DSD_MSBF_PLANAR
        | AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_S8_PLANAR
        | AV_CODEC_ID_PCM_SGA
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_SDX2_DPCM
        | AV_CODEC_ID_CBD2_DPCM
        | AV_CODEC_ID_DERF_DPCM
        | AV_CODEC_ID_WADY_DPCM
        | AV_CODEC_ID_ADPCM_CIRCUS => 8,
        AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16BE_PLANAR
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24DAUD
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24LE_PLANAR
        | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE => 24,
        AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32LE_PLANAR
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F24LE
        | AV_CODEC_ID_PCM_F16LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `ff_get_pcm_codec_id` (libavformat/utils.c).
#[must_use]
fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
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
        return match bps {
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
        };
    }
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

/// `ff_toupper4` (libavformat/utils.c).
#[must_use]
fn ff_toupper4(x: u32) -> u32 {
    let b = x.to_le_bytes();
    u32::from_le_bytes([
        b[0].to_ascii_uppercase(),
        b[1].to_ascii_uppercase(),
        b[2].to_ascii_uppercase(),
        b[3].to_ascii_uppercase(),
    ])
}

/// A `CodecTag` table entry (`ff_codec_wav_tags`).
type CodecTag = (i32, u32);

/// `ff_codec_get_id` (libavformat/utils.c): exact match first, then
/// case-insensitive fourcc.
#[must_use]
fn ff_codec_get_id(tags: &[CodecTag], tag: u32) -> i32 {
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

/// `ff_codec_wav_tags` (riff.c), upstream order.
const WAV_TAGS: &[CodecTag] = &[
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
    (AV_CODEC_ID_ADPCM_SWF, mktag4(0x46, 0x53, 0x00, 0x00) as i32 as u32),
    (AV_CODEC_ID_VORBIS, mktag4(0x6F, 0x56, 0x00, 0x00) as i32 as u32),
];

/// `ff_codec_wav_guids` (riff.c).
const WAV_GUIDS: &[(i32, [u8; 16])] = &[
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

/// `ff_codec_guid_get_id` (riffdec.c).
#[must_use]
fn codec_guid_get_id(guids: &[(i32, [u8; 16])], guid: &[u8; 16]) -> i32 {
    for (id, g) in guids {
        if g == guid {
            return *id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `FF_AMBISONIC_BASE_GUID` / `FF_BROKEN_BASE_GUID` / `FF_MEDIASUBTYPE_BASE_GUID`.
const AMBISONIC_BASE_GUID: [u8; 12] = [
    0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
];
const BROKEN_BASE_GUID: [u8; 12] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA,
];
const MEDIASUBTYPE_BASE_GUID: [u8; 12] = [
    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// `parse_waveformatex` (riffdec.c).
fn parse_waveformatex(io: &mut dyn AvioRead, par: &mut AVCodecParameters) {
    let bps = avio_rl16(io);
    if bps != 0 {
        par.bits_per_coded_sample = bps as i32;
    }
    let mask = u64::from(avio_rl32(io));
    if mask != 0 {
        // av_channel_layout_from_mask(): EINVAL (ignored) for mask 0.
        par.ch_layout = ChannelLayout::from_mask(mask);
    }
    let mut subformat = [0u8; 16];
    let _ = avio_read_c(io, &mut subformat);
    let base = &subformat[4..16];
    if base == AMBISONIC_BASE_GUID || base == BROKEN_BASE_GUID || base == MEDIASUBTYPE_BASE_GUID {
        par.codec_tag = u32::from_le_bytes([subformat[0], subformat[1], subformat[2], subformat[3]]);
        par.codec_id = ff_wav_codec_get_id(par.codec_tag, par.bits_per_coded_sample);
    } else {
        par.codec_id = codec_guid_get_id(WAV_GUIDS, &subformat);
    }
}

/// `compute_bitrate` (riffdec.c).
#[must_use]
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
            let block_align = ((par.bits_per_coded_sample + 7) / 8) * par.ch_layout.nb_channels;
            if par.block_align != block_align {
                return 0;
            }
            i64::from(par.sample_rate) * i64::from(block_align) * 8
        }
        AV_CODEC_ID_ADPCM_MS | AV_CODEC_ID_ADPCM_IMA_WAV => {
            let frame_size = get_audio_frame_duration(par, par.block_align);
            if frame_size <= 0 {
                return 0;
            }
            8 * i64::from(par.sample_rate) * i64::from(par.block_align) / frame_size
        }
        _ => 0,
    }
}

/// `get_audio_frame_duration` (libavcodec/utils.c), full upstream switch.
#[must_use]
fn get_audio_frame_duration(par: &AVCodecParameters, frame_bytes: i32) -> i64 {
    let id = par.codec_id;
    let sr = par.sample_rate;
    let ch = par.ch_layout.nb_channels;
    let ba = par.block_align;
    let tag = par.codec_tag;
    let mut bps = exact_bits_per_sample(id);
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };

    /* codecs with an exact constant bits per sample */
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return i64::from(frame_bytes) * 8 / (i64::from(bps) * i64::from(ch));
    }
    bps = par.bits_per_coded_sample;

    /* codecs with a fixed packet duration */
    match id {
        AV_CODEC_ID_ADPCM_ADX => return 32,
        AV_CODEC_ID_ADPCM_IMA_QT => return 64,
        AV_CODEC_ID_ADPCM_EA_XAS => return 128,
        AV_CODEC_ID_AMR_NB
        | AV_CODEC_ID_EVRC
        | AV_CODEC_ID_GSM
        | AV_CODEC_ID_QCELP
        | AV_CODEC_ID_RA_288 => return 160,
        AV_CODEC_ID_AMR_WB | AV_CODEC_ID_GSM_MS => return 320,
        AV_CODEC_ID_MP1 => return 384,
        AV_CODEC_ID_ATRAC1 => return 512,
        AV_CODEC_ID_ATRAC9 | AV_CODEC_ID_ATRAC3 => {
            if framecount > i32::MAX / 1024 {
                return 0;
            }
            return 1024 * i64::from(framecount);
        }
        AV_CODEC_ID_ATRAC3P => return 2048,
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MUSEPACK7 => return 1152,
        AV_CODEC_ID_AC3 => return 1536,
        AV_CODEC_ID_FTR => return 1024,
        _ => {}
    }

    if sr > 0 {
        /* calc from sample rate */
        if id == AV_CODEC_ID_TTA {
            return 256i64 * i64::from(sr) / 245;
        } else if id == AV_CODEC_ID_DST {
            return 588i64 * i64::from(sr) / 44100;
        } else if id == AV_CODEC_ID_BINKAUDIO_DCT {
            if sr / 22050 > 22 {
                return 0;
            }
            return 480i64 << (sr / 22050);
        }

        if id == AV_CODEC_ID_MP3 {
            return if sr <= 24000 { 576 } else { 1152 };
        }
    }

    if ba > 0 {
        /* calc from block_align */
        if id == AV_CODEC_ID_SIPR {
            match ba {
                20 => return 160,
                19 => return 144,
                29 => return 288,
                37 => return 480,
                _ => {}
            }
        } else if id == AV_CODEC_ID_ILBC {
            match ba {
                38 => return 160,
                50 => return 240,
                _ => {}
            }
        }
    }

    if frame_bytes > 0 {
        /* calc from frame_bytes only */
        let mut d: i64 = i64::MIN;
        match id {
            AV_CODEC_ID_TRUESPEECH => d = 240i64 * i64::from(frame_bytes / 32),
            AV_CODEC_ID_NELLYMOSER => d = 256i64 * i64::from(frame_bytes / 64),
            AV_CODEC_ID_RA_144 => d = 160i64 * i64::from(frame_bytes / 20),
            AV_CODEC_ID_APTX => d = 4i64 * i64::from(frame_bytes / 4),
            AV_CODEC_ID_APTX_HD => d = 4i64 * i64::from(frame_bytes / 6),
            _ => {}
        }
        if d > i64::MIN {
            return if d == i64::from(d as i32) && d > 0 { d } else { 0 };
        }

        if bps > 0 {
            /* calc from frame_bytes and bits_per_coded_sample */
            if id == AV_CODEC_ID_ADPCM_G726 || id == AV_CODEC_ID_ADPCM_G726LE {
                return i64::from(frame_bytes) * 8 / i64::from(bps);
            }
        }

        if ch > 0 && ch < i32::MAX / 16 {
            /* calc from frame_bytes and channels */
            match id {
                AV_CODEC_ID_FASTAUDIO => return i64::from(frame_bytes / (40 * ch)) * 256,
                AV_CODEC_ID_ADPCM_IMA_MOFLEX => {
                    return i64::from((frame_bytes - 4 * ch) / (128 * ch)) * 256
                }
                AV_CODEC_ID_ADPCM_AFC => return i64::from(frame_bytes / (9 * ch)) * 16,
                AV_CODEC_ID_ADPCM_N64 => {
                    let fb = frame_bytes / (9 * ch);
                    if fb > i32::MAX / 16 {
                        return 0;
                    }
                    return i64::from(fb) * 16;
                }
                AV_CODEC_ID_ADPCM_PSX | AV_CODEC_ID_ADPCM_DTK => {
                    let fb = frame_bytes / (16 * ch);
                    if fb > i32::MAX / 28 {
                        return 0;
                    }
                    return i64::from(fb) * 28;
                }
                AV_CODEC_ID_ADPCM_PSXC => {
                    let fb = (frame_bytes - 1) / ch;
                    if fb > i32::MAX / 2 {
                        return 0;
                    }
                    return i64::from(fb) * 2;
                }
                AV_CODEC_ID_ADPCM_4XM
                | AV_CODEC_ID_ADPCM_IMA_ACORN
                | AV_CODEC_ID_ADPCM_IMA_DAT4
                | AV_CODEC_ID_ADPCM_IMA_ISS
                | AV_CODEC_ID_ADPCM_IMA_PDA => {
                    return i64::from((frame_bytes - 4 * ch) * 2 / ch)
                }
                AV_CODEC_ID_ADPCM_IMA_SMJPEG => {
                    return i64::from((frame_bytes - 4) * 2 / ch)
                }
                AV_CODEC_ID_ADPCM_IMA_AMV => return i64::from((frame_bytes - 8) * 2),
                AV_CODEC_ID_ADPCM_THP | AV_CODEC_ID_ADPCM_THP_LE => {
                    if !par.extradata.is_empty() {
                        return i64::from(frame_bytes) * 14 / (8 * i64::from(ch));
                    }
                }
                AV_CODEC_ID_ADPCM_XA => {
                    return i64::from(frame_bytes / 128) * 224 / i64::from(ch)
                }
                AV_CODEC_ID_INTERPLAY_DPCM => {
                    return i64::from((frame_bytes - 6 - ch) / ch)
                }
                AV_CODEC_ID_ROQ_DPCM => return i64::from((frame_bytes - 8) / ch),
                AV_CODEC_ID_XAN_DPCM => return i64::from((frame_bytes - 2 * ch) / ch),
                AV_CODEC_ID_MACE3 => return 3 * i64::from(frame_bytes) / i64::from(ch),
                AV_CODEC_ID_MACE6 => return 6 * i64::from(frame_bytes) / i64::from(ch),
                AV_CODEC_ID_PCM_LXF => {
                    return 2 * i64::from(frame_bytes / (5 * ch))
                }
                AV_CODEC_ID_IAC | AV_CODEC_ID_IMC => {
                    return 4 * i64::from(frame_bytes) / i64::from(ch)
                }
                _ => {}
            }

            if tag != 0 {
                /* calc from frame_bytes, channels, and codec_tag */
                if id == AV_CODEC_ID_SOL_DPCM {
                    return if tag == 3 {
                        i64::from(frame_bytes / ch)
                    } else {
                        i64::from(frame_bytes) * 2 / i64::from(ch)
                    };
                }
            }

            if ba > 0 {
                /* calc from frame_bytes, channels, and block_align */
                let blocks = frame_bytes / ba;
                let mut tmp: i64 = 0;
                match id {
                    AV_CODEC_ID_ADPCM_IMA_XBOX => {
                        if bps != 4 {
                            return 0;
                        }
                        tmp = i64::from(blocks)
                            * (i64::from(ba - 4 * ch) / (i64::from(bps) * i64::from(ch)) * 8);
                    }
                    AV_CODEC_ID_ADPCM_IMA_WAV => {
                        if bps < 2 || bps > 5 {
                            return 0;
                        }
                        tmp = i64::from(blocks)
                            * (1 + (i64::from(ba) - 4 * i64::from(ch)) / (i64::from(bps) * i64::from(ch)) * 8);
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK3 => {
                        tmp = i64::from(blocks)
                            * (((i64::from(ba) - 16) * 2 / 3 * 4) / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_IMA_DK4 => {
                        tmp = i64::from(blocks)
                            * (1 + (i64::from(ba) - 4 * i64::from(ch)) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_IMA_RAD => {
                        tmp = i64::from(blocks)
                            * ((i64::from(ba) - 4 * i64::from(ch)) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_MS => {
                        tmp = i64::from(blocks)
                            * (2 + (i64::from(ba) - 7 * i64::from(ch)) * 2 / i64::from(ch));
                    }
                    AV_CODEC_ID_ADPCM_MTAF => {
                        tmp = i64::from(blocks) * (i64::from(ba) - 16) * 2 / i64::from(ch);
                    }
                    AV_CODEC_ID_ADPCM_XMD => {
                        tmp = i64::from(blocks) * 32;
                    }
                    AV_CODEC_ID_ADPCM_IMA_CITRIX => {
                        if bps != 2 || ch > 2 || ba < 4 * ch || (ch == 2 && ba % 8 != 0) {
                            return 0;
                        }
                        tmp = i64::from(blocks) * (1 + (i64::from(ba) / i64::from(ch) - 4) * 4);
                    }
                    _ => {}
                }
                if tmp != 0 {
                    if tmp != i64::from(tmp as i32) {
                        return 0;
                    }
                    return tmp;
                }
            }

            if bps > 0 {
                /* calc from frame_bytes, channels, and bits_per_coded_sample */
                match id {
                    AV_CODEC_ID_PCM_DVD => {
                        if bps < 4 || frame_bytes < 3 {
                            return 0;
                        }
                        return 2 * (i64::from((frame_bytes - 3) / ((bps * 2 / 8) * ch)));
                    }
                    AV_CODEC_ID_PCM_BLURAY => {
                        if bps < 4 || frame_bytes < 4 {
                            return 0;
                        }
                        let denom = ((ch + 1) & !1) * bps / 8;
                        return i64::from((frame_bytes - 4) / denom);
                    }
                    AV_CODEC_ID_S302M => {
                        return 2 * i64::from(frame_bytes / ((bps + 4) / 4)) / i64::from(ch);
                    }
                    _ => {}
                }
            }
        }
    }

    /* Fall back on using frame_size */
    if par.frame_size > 1 && frame_bytes != 0 {
        return i64::from(par.frame_size);
    }

    // For WMA we currently have no other means to calculate duration thus we
    // do it here by assuming CBR, which is true for all known cases.
    if par.bit_rate > 0 && frame_bytes > 0 && sr > 0 && ba > 1 {
        if id == AV_CODEC_ID_WMAV1 || id == AV_CODEC_ID_WMAV2 {
            return i64::from(frame_bytes) * 8 * i64::from(sr) / par.bit_rate;
        }
    }

    0
}

/// `ff_wav_codec_get_id` (riffdec.c).
#[must_use]
fn ff_wav_codec_get_id(tag: u32, bps: i32) -> i32 {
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

/// `ff_get_extradata` (libavformat/avc.c): reads `size` bytes into
/// `par.extradata`; a short read frees the buffer and returns
/// `AVERROR_INVALIDDATA` (via `ffio_read_size`).
fn ff_get_extradata(par: &mut AVCodecParameters, io: &mut dyn AvioRead, size: i32) -> Result<(), i32> {
    if size < 0 {
        return Err(-22); // AVERROR(EINVAL)
    }
    let mut extra = vec![0u8; size as usize];
    let mut n = 0;
    while n < extra.len() {
        match io.avio_read(&mut extra[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) => {
                par.extradata.clear();
                return Err(e);
            }
        }
    }
    if n != extra.len() {
        par.extradata.clear();
        return Err(AVERROR_INVALIDDATA);
    }
    par.extradata = extra;
    Ok(())
}

/// `ff_get_wav_header` (riffdec.c), the non-RIFX path (`big_endian = 0`).
fn ff_get_wav_header(io: &mut dyn AvioRead, par: &mut AVCodecParameters, size_in: i32) -> Result<(), i32> {
    if size_in < 14 {
        // avpriv_request_sample(s, "wav header size < 14")
        return Err(AVERROR_INVALIDDATA);
    }

    // av_channel_layout_uninit(&par->ch_layout);
    par.ch_layout = ChannelLayout::default();

    par.codec_type = AVMEDIA_TYPE_AUDIO;
    let id = avio_rl16(io) as i32;
    let mut channels = 0i32;
    let mut bitrate: u64 = 0;
    if id != 0x0165 {
        channels = avio_rl16(io) as i32;
        par.sample_rate = avio_rl32(io) as i32;
        bitrate = u64::from(avio_rl32(io)) * 8;
        par.block_align = avio_rl16(io) as i32;
    }
    let mut size = size_in;
    if size == 14 {
        /* We're dealing with plain vanilla WAVEFORMAT */
        par.bits_per_coded_sample = 8;
    } else {
        par.bits_per_coded_sample = avio_rl16(io) as i32;
    }
    if id == 0xFFFE {
        par.codec_tag = 0;
    } else {
        par.codec_tag = id as u32;
        par.codec_id = ff_wav_codec_get_id(id as u32, par.bits_per_coded_sample);
    }
    if size >= 18 && id != 0x0165 {
        /* We're obviously dealing with WAVEFORMATEX */
        let mut cb_size = avio_rl16(io) as i32; /* cbSize */
        size -= 18;
        cb_size = cb_size.min(size);
        if cb_size >= 22 && id == 0xfffe {
            /* WAVEFORMATEXTENSIBLE */
            parse_waveformatex(io, par);
            cb_size -= 22;
            size -= 22;
        } else if cb_size >= 12 && id == 0x1610 {
            /* HEAACWAVEFORMAT */
            let w_payload_type = avio_rl16(io);
            if w_payload_type == 3 {
                par.codec_id = AV_CODEC_ID_AAC_LATM;
            }
            avio_skip(io, 2); // wAudioProfileLevelIndication
            let w_struct_type = avio_rl16(io);
            if w_struct_type != 0 {
                // avpriv_report_missing_feature(s, "HEAACWAVEINFO wStructType \"%d\"", ...)
                return Err(AVERROR_PATCHWELCOME);
            }
            avio_skip(io, 2); // wReserved1
            avio_skip(io, 4); // dwReserved2
            cb_size -= 12;
            size -= 12;
        }
        if cb_size > 0 {
            ff_get_extradata(par, io, cb_size)?;
            size -= cb_size;
        }

        /* It is possible for the chunk to contain garbage at the end */
        if size > 0 {
            avio_skip(io, i64::from(size));
        }
    } else if id == 0x0165 && size >= 32 {
        size -= 4;
        ff_get_extradata(par, io, size)?;
        let (nb_streams, sample_rate) = {
            let extradata = &par.extradata;
            let nb_streams = u16::from_le_bytes([
                *extradata.get(4).unwrap_or(&0),
                *extradata.get(5).unwrap_or(&0),
            ]) as i32;
            let sample_rate = i32::from_le_bytes([
                *extradata.get(12).unwrap_or(&0),
                *extradata.get(13).unwrap_or(&0),
                *extradata.get(14).unwrap_or(&0),
                *extradata.get(15).unwrap_or(&0),
            ]);
            (nb_streams, sample_rate)
        };
        par.sample_rate = sample_rate;
        channels = 0;
        bitrate = 0;
        if size < 8 + nb_streams * 20 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..nb_streams as usize {
            channels += i32::from(*par.extradata.get(8 + i * 20 + 17).unwrap_or(&0));
        }
    }

    par.bit_rate = bitrate as i64;

    if par.sample_rate <= 0 {
        // av_log(s, AV_LOG_ERROR, "Invalid sample rate: %d\n", ...)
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
        // av_channel_layout_uninit + order = UNSPEC
        par.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
    }

    let expected_bitrate = compute_bitrate(par);
    if expected_bitrate != 0 && par.bit_rate / 8 != expected_bitrate / 8 {
        // av_log(s, AV_LOG_WARNING, "nAvgBytesPerSec ... inconsistent ...")
        par.bit_rate = expected_bitrate;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// get_packet_lj92 (mlvdec.c): minimal DNG/TIFF header + the LJ92 payload.
// ---------------------------------------------------------------------------

fn put_le16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_le32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

/// `write_tiff_short`.
fn write_tiff_short(buf: &mut Vec<u8>, tag: u16, value: u16) {
    put_le16(buf, tag);
    put_le16(buf, AV_TIFF_SHORT);
    put_le32(buf, 1);
    put_le16(buf, value);
    put_le16(buf, 0);
}

/// `write_tiff_short2`.
fn write_tiff_short2(buf: &mut Vec<u8>, tag: u16, v1: u16, v2: u16) {
    put_le16(buf, tag);
    put_le16(buf, AV_TIFF_SHORT);
    put_le32(buf, 2);
    put_le16(buf, v1);
    put_le16(buf, v2);
}

/// `write_tiff_long`.
fn write_tiff_long(buf: &mut Vec<u8>, tag: u16, value: u32) {
    put_le16(buf, tag);
    put_le16(buf, AV_TIFF_LONG);
    put_le32(buf, 1);
    put_le32(buf, value);
}

/// `write_tiff_byte4`.
fn write_tiff_byte4(buf: &mut Vec<u8>, tag: u16, v1: u8, v2: u8, v3: u8, v4: u8) {
    put_le16(buf, tag);
    put_le16(buf, AV_TIFF_BYTE);
    put_le32(buf, 4);
    buf.push(v1);
    buf.push(v2);
    buf.push(v3);
    buf.push(v4);
}

/// `get_packet_lj92`: builds the 302-byte DNG/TIFF header and appends the
/// `size`-byte LJ92 payload. The packet position stays at the `av_new_packet`
/// default (-1); `av_shrink_packet` keeps the bytes actually read.
fn get_packet_lj92(
    black_level: i32,
    white_level: i32,
    color_matrix1: &[[i32; 2]; 9],
    st: &AVStream,
    io: &mut dyn AvioRead,
    size: i64,
) -> Result<AVPacket, i32> {
    if (size as u64) > u64::from(i32::MAX as u32) - u64::from(MAX_HEADER_SIZE as u32) {
        return Err(AVERROR_PATCHWELCOME);
    }

    let mut buf: Vec<u8> = Vec::new();
    put_le16(&mut buf, 0x4949);
    put_le16(&mut buf, 42);
    put_le32(&mut buf, 8);

    put_le16(&mut buf, 18); /* nb_entries */

    write_tiff_long(&mut buf, TIFF_SUBFILE, 0);
    write_tiff_long(&mut buf, TIFF_WIDTH, st.codecpar.width as u32);
    write_tiff_long(&mut buf, TIFF_HEIGHT, st.codecpar.height as u32);
    write_tiff_long(&mut buf, TIFF_BPP, st.codecpar.bits_per_coded_sample as u32);
    write_tiff_short(&mut buf, TIFF_COMPR, TIFF_NEWJPEG);
    write_tiff_short(&mut buf, TIFF_PHOTOMETRIC, TIFF_PHOTOMETRIC_CFA);
    write_tiff_short(&mut buf, TIFF_FILL_ORDER, 1);
    write_tiff_long(&mut buf, TIFF_STRIP_OFFS, 0); /* stripofs */
    let stripofs = buf.len() - 4;

    write_tiff_long(&mut buf, TIFF_SAMPLES_PER_PIXEL, 1);
    write_tiff_short(&mut buf, TIFF_ROWSPERSTRIP, st.codecpar.height as u16);
    write_tiff_long(&mut buf, TIFF_STRIP_SIZE, size as u32);
    write_tiff_short(&mut buf, TIFF_PLANAR, 1);
    write_tiff_short2(&mut buf, TIFF_CFA_PATTERN_DIM, 2, 2);
    write_tiff_byte4(&mut buf, TIFF_CFA_PATTERN, 0, 1, 1, 2);
    write_tiff_byte4(&mut buf, DNG_VERSION, 1, 4, 0, 0);
    write_tiff_long(&mut buf, DNG_BLACK_LEVEL, black_level as u32);
    write_tiff_long(&mut buf, DNG_WHITE_LEVEL, white_level as u32);

    put_le16(&mut buf, DNG_COLOR_MATRIX1);
    put_le16(&mut buf, AV_TIFF_SRATIONAL);
    put_le32(&mut buf, 9);
    let matrixofs = buf.len();
    put_le32(&mut buf, 0); /* matrixofs */
    put_le32(&mut buf, 0); /* next IFD offset */

    let matrix_pos = buf.len() as u32;
    buf[matrixofs..matrixofs + 4].copy_from_slice(&matrix_pos.to_le_bytes());
    for i in 0..9 {
        put_le32(&mut buf, color_matrix1[i][0] as u32);
        put_le32(&mut buf, color_matrix1[i][1] as u32);
    }

    let header_size = buf.len();

    buf[stripofs..stripofs + 4].copy_from_slice(&(header_size as u32).to_le_bytes());
    buf.resize(header_size + size as usize, 0);
    let ret = avio_read_c(io, &mut buf[header_size..])?;
    buf.truncate(header_size + ret);

    // av_new_packet defaults: pos = -1, pts/dts = NOPTS, duration 0, flags 0.
    let mut pkt = AVPacket::new(&buf);
    pkt.pos = -1;
    Ok(pkt)
}

// ---------------------------------------------------------------------------
// MlvDemuxer
// ---------------------------------------------------------------------------

/// Magic Lantern Video demuxer (`ff_mlv_demuxer`).
///
/// Upstream keeps the per-stream index in `AVStream.index_entries`; the local
/// context has no index storage, so it lives in the demuxer (same entries,
/// same order, used only to read packets back). The `size` field of each
/// entry carries the file number (100 = primary file).
#[derive(Debug, Default)]
pub struct MlvDemuxer {
    /// `MlvContext.class[2]`.
    class: [i32; 2],
    /// `MlvContext.stream_index`.
    stream_index: i32,
    /// `MlvContext.pts`.
    pts: u64,
    /// `MlvContext.black_level`.
    black_level: i32,
    /// `MlvContext.white_level`.
    white_level: i32,
    /// `MlvContext.color_matrix1[9][2]`.
    color_matrix1: [[i32; 2]; 9],
    /// Video stream index entries (`vsti->index_entries` upstream).
    video_index: StreamIndex,
    /// Audio stream index entries (`asti->index_entries` upstream).
    audio_index: StreamIndex,
}

impl MlvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `scan_file` (mlvdec.c): walks every block of one file, building the
    /// index and metadata. `file` is the file number stored in the index
    /// entries (100 for the primary file).
    fn scan_file(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        vst: Option<usize>,
        ast: Option<usize>,
        file: i32,
    ) -> Result<(), i32> {
        while !io.avio_eof() {
            let ty = avio_rl32(io);
            let size = avio_rl32(io);
            avio_skip(io, 8); // timestamp
            if size < 16 {
                break;
            }
            let mut size = size - 16;
            if vst.is_some() && ty == TAG_RAWI && size >= 164 {
                let width = avio_rl16(io);
                let height = avio_rl16(io);
                let ret = av_image_check_size2(width, height, i64::MAX, rustmpeg_util::AV_PIX_FMT_NONE);
                if ret < 0 {
                    return Err(ret);
                }
                if avio_rl32(io) != 1 {
                    // avpriv_request_sample(avctx, "raw api version")
                }
                avio_skip(io, 20); // pointer, width, height, pitch, frame_size
                let bits_per_coded_sample = avio_rl32(io);
                if bits_per_coded_sample > (i32::MAX as u32 - 7) / (width * height) {
                    // av_log(avctx, AV_LOG_ERROR, "invalid bits_per_coded_sample ...")
                    return Err(AVERROR_INVALIDDATA);
                }
                {
                    let st = &mut ctx.streams[vst.expect("video stream")];
                    st.codecpar.width = width as i32;
                    st.codecpar.height = height as i32;
                    st.codecpar.bits_per_coded_sample = bits_per_coded_sample as i32;
                }
                self.black_level = avio_rl32(io) as i32;
                self.white_level = avio_rl32(io) as i32;
                avio_skip(io, 16 + 24); // xywh, active_area, exposure_bias
                if avio_rl32(io) != 0x2010100 {
                    // avpriv_request_sample(avctx, "cfa_pattern")
                }
                avio_skip(io, 4); // calibration_illuminant1
                for i in 0..9 {
                    self.color_matrix1[i][0] = avio_rl32(io) as i32;
                    self.color_matrix1[i][1] = avio_rl32(io) as i32;
                }
                avio_skip(io, 4); // dynamic_range
                {
                    let st = &mut ctx.streams[vst.expect("video stream")];
                    st.codecpar.format = AV_PIX_FMT_BAYER_RGGB16LE;
                    // MKTAG('B', 'I', 'T', 16): the fourth argument is the
                    // integer 16 (0x10), not the character '1'.
                    st.codecpar.codec_tag = mktag4(b'B', b'I', b'T', 16);
                }
                size -= 164;
            } else if ast.is_some() && ty == TAG_WAVI && size >= 16 {
                let st = &mut ctx.streams[ast.expect("audio stream")];
                ff_get_wav_header(io, &mut st.codecpar, 16)?;
                size -= 16;
            } else if ty == TAG_INFO {
                if size > 0 {
                    read_string(ctx, io, "info", size);
                }
                continue;
            } else if ty == TAG_IDNT && size >= 36 {
                read_string(ctx, io, "cameraName", 32);
                read_uint32(ctx, io, "cameraModel");
                size -= 36;
                if size >= 32 {
                    read_string(ctx, io, "cameraSerial", 32);
                    size -= 32;
                }
            } else if ty == TAG_LENS && size >= 48 {
                read_uint16(ctx, io, "focalLength");
                read_uint16(ctx, io, "focalDist");
                read_uint16(ctx, io, "aperture");
                read_uint8(ctx, io, "stabilizerMode");
                read_uint8(ctx, io, "autofocusMode");
                read_uint32(ctx, io, "flags");
                read_uint32(ctx, io, "lensID");
                read_string(ctx, io, "lensName", 32);
                size -= 48;
                if size >= 32 {
                    read_string(ctx, io, "lensSerial", 32);
                    size -= 32;
                }
            } else if vst.is_some() && ty == TAG_VIDF && size >= 4 {
                let pts = avio_rl32(io);
                let pos = io.avio_tell() - 20;
                let _ = self.video_index.add(pos, i64::from(pts), file, 0, AVINDEX_KEYFRAME);
                size -= 4;
            } else if ast.is_some() && ty == TAG_AUDF && size >= 4 {
                let pts = avio_rl32(io);
                let pos = io.avio_tell() - 20;
                let _ = self.audio_index.add(pos, i64::from(pts), file, 0, AVINDEX_KEYFRAME);
                size -= 4;
            } else if vst.is_some() && ty == TAG_WBAL && size >= 28 {
                read_uint32(ctx, io, "wb_mode");
                read_uint32(ctx, io, "kelvin");
                read_uint32(ctx, io, "wbgain_r");
                read_uint32(ctx, io, "wbgain_g");
                read_uint32(ctx, io, "wbgain_b");
                read_uint32(ctx, io, "wbs_gm");
                read_uint32(ctx, io, "wbs_ba");
                size -= 28;
            } else if ty == TAG_RTCI && size >= 20 {
                let mut time = Tm::default();
                time.tm_sec = avio_rl16(io) as i32;
                time.tm_min = avio_rl16(io) as i32;
                time.tm_hour = avio_rl16(io) as i32;
                time.tm_mday = avio_rl16(io) as i32;
                time.tm_mon = avio_rl16(io) as i32;
                time.tm_year = avio_rl16(io) as i32;
                time.tm_wday = avio_rl16(io) as i32;
                time.tm_yday = avio_rl16(io) as i32;
                time.tm_isdst = avio_rl16(io) as i32;
                avio_skip(io, 2);
                if let Some(s) = crt_strftime_datetime(&time) {
                    av_dict_set(&mut ctx.metadata, Some("time"), Some(&s), 0);
                }
                size -= 20;
            } else if ty == TAG_EXPO && size >= 16 {
                let iso_mode = avio_rl32(io);
                av_dict_set(
                    &mut ctx.metadata,
                    Some("isoMode"),
                    Some(if iso_mode != 0 { "auto" } else { "manual" }),
                    0,
                );
                read_uint32(ctx, io, "isoValue");
                read_uint32(ctx, io, "isoAnalog");
                read_uint32(ctx, io, "digitalGain");
                size -= 16;
                if size >= 8 {
                    read_uint64(ctx, io, "shutterValue");
                    size -= 8;
                }
            } else if ty == TAG_STYL && size >= 36 {
                read_uint32(ctx, io, "picStyleId");
                read_uint32(ctx, io, "contrast");
                read_uint32(ctx, io, "sharpness");
                read_uint32(ctx, io, "saturation");
                read_uint32(ctx, io, "colortone");
                read_string(ctx, io, "picStyleName", 16);
                size -= 36;
            } else if ty == TAG_VERS && size >= 4 {
                let length = avio_rl32(io);
                read_string(ctx, io, "version", length);
                size = size.wrapping_sub(length.wrapping_add(4));
            } else if ty == TAG_DARK {
            } else if ty == TAG_DISO {
            } else if ty == TAG_MARK {
            } else if ty == TAG_NULL {
            } else if ty == TAG_MLVI {
                /* occurs when MLV and Mnn files are concatenated */
            } else if ty == TAG_RAWC {
            } else {
                // av_log(avctx, AV_LOG_INFO, "unsupported tag %s, size %u\n", ...)
            }
            avio_skip(io, i64::from(size));
        }
        Ok(())
    }

    /// `read_packet`'s `next_packet` label: advance the round-robin cursor.
    fn advance(&mut self, nb_streams: usize) {
        self.stream_index += 1;
        if self.stream_index == nb_streams as i32 {
            self.stream_index = 0;
            self.pts += 1;
        }
    }
}

impl InputFormat for MlvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mlv"
    }

    fn long_name(&self) -> &'static str {
        "Magic Lantern Video (MLV)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.class = [0; 2];
        self.stream_index = 0;
        self.pts = 0;
        self.black_level = 0;
        self.white_level = 0;
        self.color_matrix1 = [[0; 2]; 9];
        self.video_index = StreamIndex::default();
        self.audio_index = StreamIndex::default();

        let mut vst: Option<usize> = None;
        let mut ast: Option<usize> = None;

        avio_skip(io, 4);
        let size = avio_rl32(io);
        if size < 52 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 8);

        let guid = avio_rl64(io);
        let guidstr = format!("0x{guid:x}");
        av_dict_set(&mut ctx.metadata, Some("guid"), Some(&guidstr), 0);

        avio_skip(io, 8); // fileNum, fileCount, fileFlags

        self.class[0] = avio_rl16(io) as i32;
        self.class[1] = avio_rl16(io) as i32;

        let nb_video_frames = avio_rl32(io);
        let nb_audio_frames = avio_rl32(io);

        if nb_video_frames != 0 && self.class[0] != 0 {
            let st = ctx.new_stream();
            st.id = 0;
            st.nb_frames = i64::from(nb_video_frames);
            if self.class[0] & (MLV_CLASS_FLAG_DELTA | MLV_CLASS_FLAG_LZMA) != 0 {
                // avpriv_request_sample(avctx, "compression")
            }
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            match self.class[0] & !(MLV_CLASS_FLAG_DELTA | MLV_CLASS_FLAG_LZMA) {
                MLV_VIDEO_CLASS_RAW => st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO,
                MLV_VIDEO_CLASS_YUV => {
                    st.codecpar.format = AV_PIX_FMT_YUV420P;
                    st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
                    st.codecpar.codec_tag = 0;
                }
                MLV_VIDEO_CLASS_LJ92 => {
                    st.codecpar.codec_id = AV_CODEC_ID_TIFF;
                }
                MLV_VIDEO_CLASS_JPEG => {
                    st.codecpar.codec_id = AV_CODEC_ID_MJPEG;
                    st.codecpar.codec_tag = 0;
                }
                MLV_VIDEO_CLASS_H264 => {
                    st.codecpar.codec_id = AV_CODEC_ID_H264;
                    st.codecpar.codec_tag = 0;
                }
                _ => {
                    // avpriv_request_sample(avctx, "unknown video class")
                }
            }
            vst = Some(st.index as usize);
        }

        if nb_audio_frames != 0 && self.class[1] != 0 {
            let st = ctx.new_stream();
            st.id = 1;
            st.nb_frames = i64::from(nb_audio_frames);
            if self.class[1] & MLV_CLASS_FLAG_LZMA != 0 {
                // avpriv_request_sample(avctx, "compression")
            }
            if self.class[1] & !MLV_CLASS_FLAG_LZMA != MLV_AUDIO_CLASS_WAV {
                // avpriv_request_sample(avctx, "unknown audio class")
            }

            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            // avpriv_set_pts_info(ast, 33, 1, sample_rate): sample_rate is 0
            // here (the WAVI block is parsed later), so av_reduce(1, 0)
            // yields {1, 0} and the invalid time base is ignored.
            let _ = set_pts_info(st.time_base, 1, 0);
            ast = Some(st.index as usize);
        }

        if let Some(v) = vst {
            // avpriv_set_pts_info(vst, 64, framerate.den, framerate.num)
            let fps_num = avio_rl32(io);
            let fps_den = avio_rl32(io);
            let (tb, applied) = set_pts_info(ctx.streams[v].time_base, fps_den, fps_num);
            if applied {
                ctx.streams[v].time_base = tb;
                ctx.streams[v].pts_wrap_bits = 64;
            }
        } else {
            avio_skip(io, 8);
        }

        avio_skip(io, i64::from(size) - 52);

        /* scan primary file */
        self.scan_file(ctx, io, vst, ast, 100)?;

        /* scan secondary files: upstream opens <url>00 .. <url>99 through
         * avctx->io_open; the local InputFormat has no I/O-open callback, so
         * only the primary file is scanned. */

        if let Some(v) = vst {
            ctx.streams[v].duration = self.video_index.entries().len() as i64;
        }
        if let Some(a) = ast {
            ctx.streams[a].duration = self.audio_index.entries().len() as i64;
        }

        if (vst.is_some() && self.video_index.entries().is_empty())
            || (ast.is_some() && self.audio_index.entries().is_empty())
        {
            // av_log(avctx, AV_LOG_ERROR, "no index entries found\n")
            return Err(AVERROR_INVALIDDATA);
        }

        let first_pos = match (vst, ast) {
            (Some(_), Some(_)) => Some(
                self.video_index.entries()[0]
                    .pos
                    .min(self.audio_index.entries()[0].pos),
            ),
            (Some(_), None) => Some(self.video_index.entries()[0].pos),
            (None, Some(_)) => Some(self.audio_index.entries()[0].pos),
            (None, None) => None,
        };
        if let Some(pos) = first_pos {
            // avio_seek return value ignored upstream.
            let _ = io.avio_seek(pos, 0);
        }

        ctx.format_name = "mlv".to_string();
        ctx.format_long_name = "Magic Lantern Video (MLV)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if ctx.streams.is_empty() {
            return Err(AVERROR_EOF);
        }

        let si = self.stream_index as usize;
        let (is_video, codec_id, width, height, bits, class) = {
            let st = &ctx.streams[si];
            (
                st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO,
                st.codecpar.codec_id,
                st.codecpar.width,
                st.codecpar.height,
                st.codecpar.bits_per_coded_sample,
                self.class[st.id as usize],
            )
        };
        let duration = ctx.streams[si].duration;
        if self.pts >= duration as u64 {
            return Err(AVERROR_EOF);
        }

        let index = if is_video {
            self.video_index.search(self.pts as i64, AVSEEK_FLAG_ANY)
        } else {
            self.audio_index.search(self.pts as i64, AVSEEK_FLAG_ANY)
        };
        if index < 0 {
            // av_log(avctx, AV_LOG_ERROR, "could not find index entry for frame ...")
            return Err(AVERROR_INVALIDDATA);
        }
        let entry: IndexEntry = if is_video {
            *self.video_index.get(index).expect("index entry")
        } else {
            *self.audio_index.get(index).expect("index entry")
        };

        // pb = mlv->pb[sti->index_entries[index].size]; the entry size is the
        // file number (100 = primary). Secondary files are never opened here.
        if entry.size != 100 {
            self.advance(ctx.streams.len());
            return Err(AVERROR_EAGAIN); // FFERROR_REDO
        }

        // avio_seek return value ignored upstream.
        let _ = io.avio_seek(entry.pos, 0);

        avio_skip(io, 4); // blockType
        let size = avio_rl32(io);
        if size < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 12); // timestamp, frameNumber
        let mut size = size - 12;
        if is_video {
            if size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 8); // cropPosX, cropPosY, panPosX, panPosY
            size -= 8;
        }
        let space = avio_rl32(io);
        if i64::from(size) < i64::from(space) + 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, i64::from(space));
        size -= space;

        let result = if class & (MLV_CLASS_FLAG_DELTA | MLV_CLASS_FLAG_LZMA) != 0 {
            Err(AVERROR_PATCHWELCOME)
        } else if is_video {
            if codec_id == AV_CODEC_ID_TIFF {
                let st = &ctx.streams[si];
                get_packet_lj92(
                    self.black_level,
                    self.white_level,
                    &self.color_matrix1,
                    st,
                    io,
                    i64::from(size),
                )
            } else {
                let frame_size =
                    ((i64::from(width) * i64::from(height) * i64::from(bits) + 7) >> 3) as i32;
                av_get_packet(io, frame_size)
            }
        } else {
            // AVMEDIA_TYPE_AUDIO
            av_get_packet(io, (size - 4) as i32)
        };

        let mut pkt = result?;
        pkt.stream_index = self.stream_index;
        pkt.pts = self.pts as i64;

        self.advance(ctx.streams.len());
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        timestamp: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // mlv_read_seek: AVSEEK_FLAG_FRAME / AVSEEK_FLAG_BYTE -> ENOSYS.
        if by_bytes {
            return Err(AVERROR_ENOSYS);
        }
        // !(avctx->pb->seekable & AVIO_SEEKABLE_NORMAL): the local IO is
        // seekable; a successful no-op seek stands in for the flag.
        if io.avio_seek(0, 1).is_err() {
            return Err(AVERROR_ENOSYS);
        }
        self.pts = timestamp as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_magic() {
        let mut data = Vec::new();
        data.extend_from_slice(b"MLVI");
        data.extend_from_slice(&52u32.to_le_bytes());
        data.extend_from_slice(b"v2.0\0");
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
        // size < 52
        let mut bad = data.clone();
        bad[4..8].copy_from_slice(&51u32.to_le_bytes());
        assert_eq!(probe_bytes(&bad), 0);
        // wrong version
        let mut bad = data.clone();
        bad[8..13].copy_from_slice(b"v1.0\0");
        assert_eq!(probe_bytes(&bad), 0);
        // wrong magic
        let mut bad = data.clone();
        bad[0..4].copy_from_slice(b"XXXX");
        assert_eq!(probe_bytes(&bad), 0);
    }

    #[test]
    fn probe_zero_padded_short_buffer() {
        // The C probe buffer is zero-padded: a 12-byte "MLVI" + size + "v2.0"
        // (no trailing NUL) still matches because the padding supplies it.
        let mut data = Vec::new();
        data.extend_from_slice(b"MLVI");
        data.extend_from_slice(&52u32.to_le_bytes());
        data.extend_from_slice(b"v2.0");
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
        assert_eq!(probe_bytes(&data[..8]), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn mktag4_values() {
        assert_eq!(TAG_MLVI, 0x4956_4C4D);
        assert_eq!(TAG_RAWI, 0x4957_4152);
        assert_eq!(TAG_WAVI, 0x4956_4157);
        assert_eq!(TAG_VIDF, 0x4644_4956);
        assert_eq!(TAG_AUDF, 0x4644_5541);
    }

    #[test]
    fn read_seek_flags() {
        use rustmpeg_format_core::avio::MemoryIo;
        use rustmpeg_format_core::context::AVFormatContext;
        let mut demux = MlvDemuxer::new();
        let mut ctx = AVFormatContext::new("mlv");
        let mut io = MemoryIo::from_slice(&[]);
        // AVSEEK_FLAG_BYTE -> AVERROR(ENOSYS)
        assert_eq!(
            demux.read_seek(&mut ctx, &mut io, 5, true),
            Err(AVERROR_ENOSYS)
        );
        // a normal seek stores the timestamp
        assert_eq!(demux.read_seek(&mut ctx, &mut io, 5, false), Ok(()));
        assert_eq!(demux.pts, 5);
    }

    #[test]
    fn wav_pcm_mapping() {
        assert_eq!(ff_wav_codec_get_id(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ff_wav_codec_get_id(0x0001, 8), AV_CODEC_ID_PCM_U8);
        assert_eq!(ff_wav_codec_get_id(0x0001, 24), AV_CODEC_ID_PCM_S24LE);
        assert_eq!(ff_wav_codec_get_id(0x0003, 32), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(ff_wav_codec_get_id(0x0055, 0), AV_CODEC_ID_MP3);
        assert_eq!(ff_wav_codec_get_id(0x0011, 8), AV_CODEC_ID_ADPCM_ZORK);
        assert_eq!(ff_wav_codec_get_id(0x1234, 16), AV_CODEC_ID_NONE);
    }

    #[test]
    fn lj92_header_layout() {
        // Build the header the same way get_packet_lj92 does and check the
        // fixed offsets: 8-byte IFD header + 2-byte count + 18*12 entries +
        // 4-byte next-IFD + 72-byte color matrix = 302.
        let mut buf: Vec<u8> = Vec::new();
        put_le16(&mut buf, 0x4949);
        put_le16(&mut buf, 42);
        put_le32(&mut buf, 8);
        put_le16(&mut buf, 18);
        write_tiff_long(&mut buf, TIFF_SUBFILE, 0);
        write_tiff_long(&mut buf, TIFF_WIDTH, 64);
        write_tiff_long(&mut buf, TIFF_HEIGHT, 32);
        write_tiff_long(&mut buf, TIFF_BPP, 16);
        write_tiff_short(&mut buf, TIFF_COMPR, TIFF_NEWJPEG);
        write_tiff_short(&mut buf, TIFF_PHOTOMETRIC, TIFF_PHOTOMETRIC_CFA);
        write_tiff_short(&mut buf, TIFF_FILL_ORDER, 1);
        write_tiff_long(&mut buf, TIFF_STRIP_OFFS, 0);
        let stripofs = buf.len() - 4;
        write_tiff_long(&mut buf, TIFF_SAMPLES_PER_PIXEL, 1);
        write_tiff_short(&mut buf, TIFF_ROWSPERSTRIP, 32);
        write_tiff_long(&mut buf, TIFF_STRIP_SIZE, 100);
        write_tiff_short(&mut buf, TIFF_PLANAR, 1);
        write_tiff_short2(&mut buf, TIFF_CFA_PATTERN_DIM, 2, 2);
        write_tiff_byte4(&mut buf, TIFF_CFA_PATTERN, 0, 1, 1, 2);
        write_tiff_byte4(&mut buf, DNG_VERSION, 1, 4, 0, 0);
        write_tiff_long(&mut buf, DNG_BLACK_LEVEL, 0);
        write_tiff_long(&mut buf, DNG_WHITE_LEVEL, 65535);
        put_le16(&mut buf, DNG_COLOR_MATRIX1);
        put_le16(&mut buf, AV_TIFF_SRATIONAL);
        put_le32(&mut buf, 9);
        let matrixofs = buf.len();
        put_le32(&mut buf, 0);
        put_le32(&mut buf, 0);
        let matrix_pos = buf.len() as u32;
        buf[matrixofs..matrixofs + 4].copy_from_slice(&matrix_pos.to_le_bytes());
        for i in 0..9 {
            put_le32(&mut buf, i as u32);
            put_le32(&mut buf, (i + 1) as u32);
        }
        let header_size = buf.len();
        buf[stripofs..stripofs + 4].copy_from_slice(&(header_size as u32).to_le_bytes());
        assert_eq!(header_size, 302);
        assert_eq!(matrix_pos, 230);
        assert_eq!(u16::from_le_bytes(buf[0..2].try_into().unwrap()), 0x4949);
        assert_eq!(u16::from_le_bytes(buf[2..4].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 8);
        assert_eq!(u16::from_le_bytes(buf[8..10].try_into().unwrap()), 18);
        // strip offset patched to header_size
        assert_eq!(
            u32::from_le_bytes(buf[stripofs..stripofs + 4].try_into().unwrap()),
            302
        );
    }
}
