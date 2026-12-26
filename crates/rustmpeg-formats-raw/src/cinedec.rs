//! Phantom Cine demuxer - port of `libavformat/cinedec.c` (`ff_cine_demuxer`,
//! FFmpeg release/9.1).
//!
//! Phantom Cine is the raw camera format of Vision Research Phantom high-speed
//! cameras. All integers are little-endian. The file is a fixed
//! `CINEFILEHEADER` (44 bytes, `0x2C`) followed by three independently
//! positioned structures:
//!
//! ```text
//! CINEFILEHEADER (44 bytes)
//!   0   u8[2]  Type ("CI")
//!   2   u16    HeaderSize (>= 0x2C)
//!   4   u16    Compression (CC_RGB=0 / CC_LEAD=1 / CC_UNINT=2)
//!   6   u16    Version (must be 1)
//!   8   u32    FirstMovieImage
//!   12  u32    TotalImageCount
//!   16  u32    FirstImageNumber
//!   20  u32    ImageCount (-> st.duration, number of frames)
//!   24  u32    OffImageHeader
//!   28  u32    OffSetup
//!   32  u32    OffImageOffsets
//!   36  u64    TriggerTime
//!
//! BITMAPINFOHEADER at OffImageHeader (only the first 24 bytes are read)
//!   0   u32    biSize
//!   4   u32    biWidth
//!   8   u32    biHeight
//!   12  u16    biPlanes (must be 1)
//!   14  u16    biBitCount (8 / 16 / 24 / 48)
//!   16  u32    biCompression (BMP_RGB=0 or BI_PACKED=0x100)
//!   20  u32    biSizeImage
//!
//! SETUP at OffSetup (CINE SETUP structure; the demuxer reads a fixed subset)
//!   0   [140]  FrameRate16 .. descriptionOld (skipped)
//!   140 u16    0x5453 ("ST")
//!   142 u16    length (>= 0x163C)
//!   144 [616]  Binning .. bFlipH (skipped)
//!   760 u32    bFlipV (XOR logic with vflip selects "BottomUp" extradata)
//!   764 [4]    Grid (skipped)
//!   768 u32    FrameRate (-> time base 1/FrameRate, pts_wrap_bits 64)
//!   772 [20]   Shutter .. bEnableColor (skipped)
//!   792 u32    camera_version
//!   796 u32    firmware_version
//!   800 u32    software_version
//!   804 u32    recording_timezone
//!   808 u32    CFA (Color Filter Array, low 24 bits)
//!   812 u32    brightness
//!   816 u32    contrast
//!   820 u32    gamma
//!   824 [28]   Reserved1 .. AutoExpRect (skipped)
//!   852 u32    wbgain[0].r (IEEE-754 float bits)
//!   856 u32    wbgain[0].b (IEEE-754 float bits)
//!   860 [36]   WBGain[1] .. WBView (skipped)
//!   896 u32    bits_per_coded_sample
//!   900 [668]  Conv8Min .. Sensor (skipped)
//!   1568 u32   shutter_ns
//!   1572 [24]  EDRShutterNs .. ImHeightAcq (skipped)
//!   1596 [4096] description (fixed-size, NUL-terminated C string)
//!   5692 [1176] RisingEdge .. cmUser (skipped)
//!   6868 u32   enable_crop
//!   6872 u32   crop_left
//!   6876 u32   crop_top
//!   6880 u32   crop_right
//!   6884 u32   crop_bottom
//!
//! Image offsets at OffImageOffsets: `ImageCount` u64 file positions, one per
//! frame. Each frame is an image header of `n` bytes (`n >= 8`): a u32 `n`,
//! `n - 8` header bytes, then a u32 payload `size`, then `size` payload bytes.
//! The demuxer indexes every frame as a keyframe and emits one packet per
//! frame with `pts = frame index` and `pos = image header start + n`.
//! ```
//!
//! The pixel format is selected from `Compression`/`biBitCount`/`CFA`:
//! CC_RGB maps 8/16/24/48 bits to GRAY8/GRAY16LE/BGR24/BGR48LE; CC_UNINT
//! maps the CFA BAYER patterns to the matching BAYER_* formats; CC_LEAD is
//! rejected. `BI_PACKED` sets codec tag `BIT\0` and `vflip = 1`.
//!
//! # Documented limits
//!
//! * `cine_read_seek` is ported through the local `InputFormat::read_seek`
//!   signature `(ts, by_bytes)`: `AVSEEK_FLAG_BYTE` maps to `by_bytes`, but
//!   `AVSEEK_FLAG_FRAME` cannot be expressed and the `AVIO_SEEKABLE_NORMAL`
//!   check has no accessor on `AvioRead` (the in-memory/file IO used by the
//!   harness is always seekable). Both are upstream `ENOSYS` cases.
//! * `avpriv_request_sample` is a log, not an error; the corresponding
//!   `AVERROR_INVALIDDATA` returns are kept.
//! * `av_dict_set_int`/`av_dict_set` semantics are the crate's
//!   `Vec<(String, String)>` stream metadata (insertion order, decimal /
//!   `%f` formatting reproduced by [`set_metadata_int`]/[`set_metadata_float`]).
//! * Packet `time_base` is filled from the stream (a crate-level convention;
//!   upstream `demux.c` installs it later). `dts`/`duration` are left to
//!   `compute_pkt_fields()` like upstream.
//!
//! There is no CINE muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1 (`tests/cine/gen_fixtures.py`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, probe_score};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag, pkt_flag,
};

use crate::avio_ext::{EofTracked, avio_r8, avio_rl16, avio_rl32, avio_rl64, avio_skip};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;

/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = -38;
/// `BMP_RGB` (wingdi.h `biCompression`): 0.
const BMP_RGB: u32 = 0;
/// `BI_PACKED` (wingdi.h `biCompression`): 0x100.
const BI_PACKED: u32 = 0x100;
/// `MKTAG('B','I','T',0)` codec tag for `BI_PACKED`.
const BIT_TAG: u32 = mktag(b'B', b'I', b'T', 0) as u32;

/// Compression (`cinedec.c`): gray / uncompressed.
const CC_RGB: u32 = 0;
/// Compression (`cinedec.c`): LEAD (M)JPEG. Rejected by the final `else`
/// branch of `read_header` (any compression other than CC_RGB/CC_UNINT).
#[allow(dead_code)]
const CC_LEAD: u32 = 1;
/// Compression (`cinedec.c`): uninterpolated color image.
const CC_UNINT: u32 = 2;

/// Color Filter Array (`cinedec.c`), low 24 bits of the CFA field.
const CFA_BAYER: u32 = 3;
const CFA_BAYERFLIP: u32 = 4;
const CFA_BAYERFLIPB: u32 = 5;
const CFA_BAYERFLIPH: u32 = 6;

/// `DESCRIPTION_SIZE` (`cinedec.c`).
const DESCRIPTION_SIZE: i32 = 4096;

// AVPixelFormat values (libavutil/pixfmt.h) not re-exported by rustmpeg-util.
const AV_PIX_FMT_BGR48LE: i32 = 58;
const AV_PIX_FMT_BAYER_BGGR8: i32 = 139;
const AV_PIX_FMT_BAYER_RGGB8: i32 = 140;
const AV_PIX_FMT_BAYER_GBRG8: i32 = 141;
const AV_PIX_FMT_BAYER_GRBG8: i32 = 142;
const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;

/// `avpriv_set_pts_info(st, pts_wrap_bits, num, den)`: assign the reduced
/// time base (and wrap bits) only when the reduction is valid.
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = pts_wrap_bits;
    }
}

/// `set_metadata_int` (`cinedec.c`): `av_dict_set_int` decimal string, skipped
/// for zero unless `allow_zero`. The C `int value` is the sign-extended
/// `avio_rl32` result, so values above `i32::MAX` print negative.
fn set_metadata_int(metadata: &mut Vec<(String, String)>, key: &str, value: i32, allow_zero: bool) {
    if value != 0 || allow_zero {
        metadata.push((key.to_string(), value.to_string()));
    }
}

/// C `snprintf(tmp, 64, "%f", value)` for a `float` argument: six decimal
/// places, `nan`/`inf` lower-case (glibc), negative zero keeps its sign.
fn c_format_f6(value: f32) -> String {
    let v = f64::from(value);
    if v.is_nan() {
        return if v.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        };
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf".to_string() } else { "inf".to_string() };
    }
    format!("{v:.6}")
}

/// `set_metadata_float` (`cinedec.c`): `%f` string, skipped for zero unless
/// `allow_zero`.
fn set_metadata_float(metadata: &mut Vec<(String, String)>, key: &str, value: f32, allow_zero: bool) {
    if value != 0.0 || allow_zero {
        metadata.push((key.to_string(), c_format_f6(value)));
    }
}

/// `avio_get_str` (aviobuf.c): read a NUL-terminated string of at most
/// `maxlen` bytes into `buf`, returning bytes consumed. `buf` keeps the C
/// `buflen - 1` reservation for the terminator.
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    let buflen = (buf.len() as i32 - 1).min(maxlen);
    let mut i = 0i32;
    while i < buflen {
        let c = avio_r8(io) as u8;
        buf[i as usize] = c;
        if c == 0 {
            return i + 1;
        }
        i += 1;
    }
    buf[i as usize] = 0;
    while i < maxlen {
        if avio_r8(io) == 0 {
            return i + 1;
        }
        i += 1;
    }
    maxlen
}

/// `cine_read_probe`.
///
/// The C probe buffer is zero-padded (`AVPROBE_PADDING_SIZE`), so reads past
/// `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    let rl16 = |off: usize| b(off) | (b(off + 1) << 8);
    let rl32 = |off: usize| {
        b(off) | (b(off + 1) << 8) | (b(off + 2) << 16) | (b(off + 3) << 24)
    };
    if b(0) == u32::from(b'C') && b(1) == u32::from(b'I') {
        let header_size = rl16(2);
        if header_size >= 0x2C
            && rl16(4) <= CC_UNINT
            && rl16(6) <= 1
            && rl32(20) != 0
            && rl32(24) >= header_size
            && rl32(28) >= header_size
            && rl32(32) >= header_size
        {
            return probe_score::MAX;
        }
    }
    0
}

/// Phantom Cine demuxer (`ff_cine_demuxer`).
#[derive(Debug, Default)]
pub struct CineDemuxer {
    /// `CineDemuxContext.pts`: next frame index (also the packet pts).
    pts: u64,
    /// `CineDemuxContext.maxsize`: after a short read, clamp later packets to
    /// the first truncated frame (0 = unset).
    maxsize: u64,
    /// `AVStream.index_entries` (single video stream), one keyframe per image.
    index: StreamIndex,
    /// Sticky `AVIOContext.eof_reached` (cleared by a successful seek).
    eof: bool,
}

impl CineDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for CineDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "cine"
    }

    fn long_name(&self) -> &'static str {
        "Phantom Cine"
    }

    #[allow(clippy::too_many_lines)] // mirrors the upstream header parse
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.pts = 0;
        self.maxsize = 0;
        self.eof = false;
        self.index = StreamIndex::default();
        let mut tr = EofTracked::new(io, &mut self.eof);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.codec_tag = 0;

        /* CINEFILEHEADER structure */
        avio_skip(&mut tr, 4); // Type, Headersize

        let compression = avio_rl16(&mut tr);
        let version = avio_rl16(&mut tr);
        if version != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(&mut tr, 12); // FirstMovieImage, TotalImageCount, FirstImageNumber

        st.duration = i64::from(avio_rl32(&mut tr));
        let off_image_header = avio_rl32(&mut tr);
        let off_setup = avio_rl32(&mut tr);
        let off_image_offsets = avio_rl32(&mut tr);

        avio_skip(&mut tr, 8); // TriggerTime

        /* BITMAPINFOHEADER structure */
        let _ = tr.avio_seek(i64::from(off_image_header), 0);
        avio_skip(&mut tr, 4); // biSize
        st.codecpar.width = avio_rl32(&mut tr) as i32;
        st.codecpar.height = avio_rl32(&mut tr) as i32;

        if avio_rl16(&mut tr) != 1 {
            // biPlanes
            return Err(AVERROR_INVALIDDATA);
        }

        let bi_bit_count = avio_rl16(&mut tr);
        if !matches!(bi_bit_count, 8 | 16 | 24 | 48) {
            return Err(AVERROR_INVALIDDATA);
        }

        let vflip = match avio_rl32(&mut tr) {
            BMP_RGB => 0,
            BI_PACKED => {
                st.codecpar.codec_tag = BIT_TAG;
                1
            }
            _ => return Err(AVERROR_INVALIDDATA),
        };

        avio_skip(&mut tr, 4); // biSizeImage

        /* parse SETUP structure */
        let _ = tr.avio_seek(i64::from(off_setup), 0);
        avio_skip(&mut tr, 140); // FrameRate16 .. descriptionOld
        if avio_rl16(&mut tr) != 0x5453 {
            return Err(AVERROR_INVALIDDATA);
        }
        let length = avio_rl16(&mut tr);
        if length < 0x163C {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(&mut tr, 616); // Binning .. bFlipH
        // if (!avio_rl32(pb) ^ vflip): (!bFlipV) ^ vflip.
        let bflipv = avio_rl32(&mut tr);
        if ((bflipv == 0) as i32) ^ vflip != 0 {
            // av_strdup("BottomUp") + extradata_size 9 (NUL included).
            st.codecpar.extradata = b"BottomUp\0".to_vec();
        }

        avio_skip(&mut tr, 4); // Grid

        set_pts_info(st, 64, 1, avio_rl32(&mut tr));

        avio_skip(&mut tr, 20); // Shutter .. bEnableColor

        set_metadata_int(&mut st.metadata, "camera_version", avio_rl32(&mut tr) as i32, false);
        set_metadata_int(&mut st.metadata, "firmware_version", avio_rl32(&mut tr) as i32, false);
        set_metadata_int(&mut st.metadata, "software_version", avio_rl32(&mut tr) as i32, false);
        set_metadata_int(&mut st.metadata, "recording_timezone", avio_rl32(&mut tr) as i32, false);

        let cfa = avio_rl32(&mut tr);

        set_metadata_int(&mut st.metadata, "brightness", avio_rl32(&mut tr) as i32, true);
        set_metadata_int(&mut st.metadata, "contrast", avio_rl32(&mut tr) as i32, true);
        set_metadata_int(&mut st.metadata, "gamma", avio_rl32(&mut tr) as i32, true);

        avio_skip(&mut tr, 12 + 16); // Reserved1 .. AutoExpRect
        set_metadata_float(
            &mut st.metadata,
            "wbgain[0].r",
            f32::from_bits(avio_rl32(&mut tr)),
            true,
        );
        set_metadata_float(
            &mut st.metadata,
            "wbgain[0].b",
            f32::from_bits(avio_rl32(&mut tr)),
            true,
        );
        avio_skip(&mut tr, 36); // WBGain[1].. WBView

        st.codecpar.bits_per_coded_sample = avio_rl32(&mut tr) as i32;

        if compression == CC_RGB {
            st.codecpar.format = match bi_bit_count {
                8 => rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8,
                16 => rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY16LE,
                24 => rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24,
                48 => AV_PIX_FMT_BGR48LE,
                _ => return Err(AVERROR_INVALIDDATA),
            };
        } else if compression == CC_UNINT {
            st.codecpar.format = match cfa & 0xFFFFFF {
                CFA_BAYER => match bi_bit_count {
                    8 => AV_PIX_FMT_BAYER_GBRG8,
                    16 => AV_PIX_FMT_BAYER_GBRG16LE,
                    _ => return Err(AVERROR_INVALIDDATA),
                },
                CFA_BAYERFLIP => match bi_bit_count {
                    8 => AV_PIX_FMT_BAYER_RGGB8,
                    16 => AV_PIX_FMT_BAYER_RGGB16LE,
                    _ => return Err(AVERROR_INVALIDDATA),
                },
                CFA_BAYERFLIPB => match bi_bit_count {
                    8 => AV_PIX_FMT_BAYER_GRBG8,
                    16 => AV_PIX_FMT_BAYER_GRBG16LE,
                    _ => return Err(AVERROR_INVALIDDATA),
                },
                CFA_BAYERFLIPH => match bi_bit_count {
                    8 => AV_PIX_FMT_BAYER_BGGR8,
                    16 => AV_PIX_FMT_BAYER_BGGR16LE,
                    _ => return Err(AVERROR_INVALIDDATA),
                },
                _ => return Err(AVERROR_INVALIDDATA),
            };
        } else {
            // CC_LEAD
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(&mut tr, 668); // Conv8Min ... Sensor

        set_metadata_int(&mut st.metadata, "shutter_ns", avio_rl32(&mut tr) as i32, false);

        avio_skip(&mut tr, 24); // EDRShutterNs ... ImHeightAcq

        let mut description = vec![0u8; DESCRIPTION_SIZE as usize + 1];
        let i = avio_get_str(&mut tr, DESCRIPTION_SIZE, &mut description);
        if i < DESCRIPTION_SIZE {
            avio_skip(&mut tr, i64::from(DESCRIPTION_SIZE - i));
        }
        if description[0] != 0 {
            let end = description
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(description.len());
            let value = String::from_utf8_lossy(&description[..end]).into_owned();
            st.metadata.push(("description".to_string(), value));
        }

        avio_skip(&mut tr, 1176); // RisingEdge ... cmUser

        set_metadata_int(&mut st.metadata, "enable_crop", avio_rl32(&mut tr) as i32, true);
        set_metadata_int(&mut st.metadata, "crop_left", avio_rl32(&mut tr) as i32, true);
        set_metadata_int(&mut st.metadata, "crop_top", avio_rl32(&mut tr) as i32, true);
        set_metadata_int(&mut st.metadata, "crop_right", avio_rl32(&mut tr) as i32, true);
        set_metadata_int(&mut st.metadata, "crop_bottom", avio_rl32(&mut tr) as i32, true);

        /* parse image offsets */
        let _ = tr.avio_seek(i64::from(off_image_offsets), 0);
        let mut i: i64 = 0;
        while i < st.duration {
            let pos = avio_rl64(&mut tr) as i64;
            if tr.avio_eof() || pos < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.index.add(pos, i, 0, 0, AVINDEX_KEYFRAME);
            i += 1;
        }

        ctx.format_name = "cine".to_string();
        ctx.format_long_name = "Phantom Cine".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tr = EofTracked::new(io, &mut self.eof);

        if self.pts >= self.index.entries().len() as u64 {
            return Err(AVERROR_EOF);
        }

        let pos = self
            .index
            .get(self.pts as i32)
            .map_or(0, |e| e.pos);
        // avio_seek: C checks `ret64 < 0` and returns it; the local trait
        // models that as Err (the negative AVERROR code).
        let ret64 = tr.avio_seek(pos, 0);
        if let Err(e) = ret64 {
            return Err(e);
        }
        let n = avio_rl32(&mut tr) as i32;
        if n < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(&mut tr, i64::from(n - 8));
        let mut size = avio_rl32(&mut tr) as i32;
        if tr.avio_eof() || size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.maxsize != 0
            && (pos as u64)
                .wrapping_add(size as u64)
                .wrapping_add(n as u64)
                > self.maxsize
        {
            size = self
                .maxsize
                .wrapping_sub(pos as u64)
                .wrapping_sub(n as u64) as i32;
        }

        let mut pkt = av_get_packet(&mut tr, size)?;
        let ret = pkt.size() as i32;
        if ret != size {
            self.maxsize = (pos as u64)
                .wrapping_add(n as u64)
                .wrapping_add(ret as u64);
        }

        pkt.pts = self.pts as i64;
        self.pts += 1;
        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // cine_read_seek rejects AVSEEK_FLAG_FRAME | AVSEEK_FLAG_BYTE.
        if by_bytes {
            return Err(AVERROR_ENOSYS);
        }
        // AVSEEK_FLAG_FRAME cannot be expressed through the local trait and the
        // AVIO_SEEKABLE_NORMAL check has no accessor (see module docs).
        self.pts = ts as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// Minimal CINEFILEHEADER prefix: "CI", HeaderSize 0x2C, Compression 0,
    /// Version 1, ImageCount 1, the three offsets all 0x2C.
    fn probe_header() -> Vec<u8> {
        let mut h = vec![0u8; 36];
        h[0] = b'C';
        h[1] = b'I';
        h[2..4].copy_from_slice(&0x2Cu16.to_le_bytes());
        h[4..6].copy_from_slice(&0u16.to_le_bytes());
        h[6..8].copy_from_slice(&1u16.to_le_bytes());
        h[20..24].copy_from_slice(&1u32.to_le_bytes());
        h[24..28].copy_from_slice(&0x2Cu32.to_le_bytes());
        h[28..32].copy_from_slice(&0x2Cu32.to_le_bytes());
        h[32..36].copy_from_slice(&0x2Cu32.to_le_bytes());
        h
    }

    #[test]
    fn probe_accepts_valid_header() {
        assert_eq!(probe_bytes(&probe_header()), probe_score::MAX);
    }

    #[test]
    fn probe_rejects_bad_fields() {
        let mut h = probe_header();
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(b"CI"), 0);
        // Bad magic.
        let mut m = probe_header();
        m[0] = b'X';
        assert_eq!(probe_bytes(&m), 0);
        // HeaderSize too small.
        let mut s = probe_header();
        s[2..4].copy_from_slice(&0x2Bu16.to_le_bytes());
        assert_eq!(probe_bytes(&s), 0);
        // Compression > CC_UNINT.
        let mut c = probe_header();
        c[4..6].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(probe_bytes(&c), 0);
        // Version > 1.
        let mut v = probe_header();
        v[6..8].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(probe_bytes(&v), 0);
        // ImageCount == 0.
        let mut n = probe_header();
        n[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(probe_bytes(&n), 0);
        // Offset < HeaderSize.
        let mut o = probe_header();
        o[24..28].copy_from_slice(&0x2Bu32.to_le_bytes());
        assert_eq!(probe_bytes(&o), 0);
    }

    #[test]
    fn probe_zero_padded_past_end() {
        // A 2-byte "CI" buffer must not panic and must not match.
        assert_eq!(probe_bytes(b"CI"), 0);
        // Short header missing the trailing checks.
        let mut h = probe_header();
        h.truncate(24);
        assert_eq!(probe_bytes(&h), 0);
    }

    #[test]
    fn format_f6_matches_c_percent_f() {
        assert_eq!(c_format_f6(1.0), "1.000000");
        assert_eq!(c_format_f6(0.5), "0.500000");
        assert_eq!(c_format_f6(-0.0), "-0.000000");
        assert_eq!(c_format_f6(f32::from_bits(0x3f800000)), "1.000000");
        assert_eq!(c_format_f6(f32::NAN), "nan");
        assert_eq!(c_format_f6(f32::INFINITY), "inf");
        assert_eq!(c_format_f6(f32::NEG_INFINITY), "-inf");
    }

    #[test]
    fn avio_get_str_terminates_and_counts() {
        let data = b"hello\0rest";
        let mut io = MemoryIo::from_slice(data);
        let mut buf = vec![0u8; 8];
        let n = avio_get_str(&mut io, 7, &mut buf);
        assert_eq!(n, 6); // "hello" + NUL
        assert_eq!(&buf[..6], b"hello\0");
        // No NUL within maxlen: consumes maxlen bytes.
        let data = b"abcdefghij";
        let mut io = MemoryIo::from_slice(data);
        let mut buf = vec![0u8; 8];
        let n = avio_get_str(&mut io, 5, &mut buf);
        assert_eq!(n, 5);
        assert_eq!(&buf[..5], b"abcde");
    }

    #[test]
    fn set_pts_info_reduces_and_wraps() {
        let mut st = AVStream::new(0);
        set_pts_info(&mut st, 64, 1, 30);
        assert_eq!(st.time_base, AVRational::new(1, 30));
        assert_eq!(st.pts_wrap_bits, 64);
        // FrameRate 0 is rejected, leaving the stream untouched.
        let mut st = AVStream::new(0);
        st.time_base = AVRational::new(1, 90000);
        set_pts_info(&mut st, 64, 1, 0);
        assert_eq!(st.time_base, AVRational::new(1, 90000));
        assert_eq!(st.pts_wrap_bits, 33);
    }

    #[test]
    fn read_packet_maxsize_clamp() {
        // Two index entries; frame 0 declares 1000 payload bytes but only 100
        // are present, so the short read arms maxsize = pos0 + n0 + 100 = 108.
        // Frame 1's offset points 50 bytes into frame 0's payload; its declared
        // size is clamped to maxsize - pos1 - n1 = 108 - 58 - 8 = 42.
        let mut io_data = vec![0u8; 108];
        io_data[0..4].copy_from_slice(&8u32.to_le_bytes()); // frame 0 n
        io_data[4..8].copy_from_slice(&1000u32.to_le_bytes()); // frame 0 size
        io_data[58..62].copy_from_slice(&8u32.to_le_bytes()); // frame 1 n
        io_data[62..66].copy_from_slice(&1000u32.to_le_bytes()); // frame 1 size

        let mut demux = CineDemuxer::new();
        demux.index.add(0, 0, 0, 0, AVINDEX_KEYFRAME);
        demux.index.add(58, 1, 0, 0, AVINDEX_KEYFRAME);

        let mut ctx = AVFormatContext::new("clamp");
        ctx.new_stream();
        let mut io = MemoryIo::from_slice(&io_data);
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.pts, 0);
        assert_eq!(p0.size(), 100, "frame 0 short read");
        assert!(p0.flags & pkt_flag::CORRUPT != 0, "frame 0 corrupt");
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pts, 1);
        assert_eq!(p1.size(), 42, "frame 1 clamped");
        assert!(p1.flags & pkt_flag::CORRUPT == 0, "frame 1 not corrupt");
        match demux.read_packet(&mut ctx, &mut io) {
            Err(e) => assert_eq!(e, AVERROR_EOF, "clamp eof"),
            Ok(_) => panic!("clamp eof: expected EOF"),
        }
    }

    #[test]
    fn read_packet_n_lt8_and_eof() {
        // n < 8 is invalid; an empty index is EOF.
        let mut io_data = vec![0u8; 16];
        io_data[0..4].copy_from_slice(&4u32.to_le_bytes()); // n = 4
        let mut demux = CineDemuxer::new();
        demux.index.add(0, 0, 0, 0, AVINDEX_KEYFRAME);
        let mut ctx = AVFormatContext::new("nlt8");
        ctx.new_stream();
        let mut io = MemoryIo::from_slice(&io_data);
        match demux.read_packet(&mut ctx, &mut io) {
            Err(e) => assert_eq!(e, AVERROR_INVALIDDATA, "n < 8"),
            Ok(_) => panic!("n < 8: expected INVALIDDATA"),
        }
        let mut demux = CineDemuxer::new();
        let mut io = MemoryIo::from_slice(&io_data);
        match demux.read_packet(&mut ctx, &mut io) {
            Err(e) => assert_eq!(e, AVERROR_EOF, "empty index"),
            Ok(_) => panic!("empty index: expected EOF"),
        }
    }
}
