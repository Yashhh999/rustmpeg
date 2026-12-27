//! Argonaut Games CVG demuxer and muxer - port of
//! `libavformat/argo_cvg.c` (`ff_argo_cvg_demuxer` / `ff_argo_cvg_muxer`,
//! FFmpeg release/9.1).
//!
//! A CVG file is PSX ADPCM wrapped in a 12-byte header and a trailing
//! checksum:
//!
//! ```text
//! u32le size    file size - 8 (header tail + payload + checksum)
//! u32le loop    loop flag (0/1)
//! u32le reverb  reverb flag (0/1)
//! [payload]     blocks of 16 bytes, 28 samples each
//! u32le checksum
//! ```
//!
//! The demuxer chunks the payload 32 blocks (512 bytes) at a time,
//! exposing one mono `adpcm_psx` stream at 22050 Hz. A handful of retail
//! files played at a different rate are recognised by filename and header
//! values (`overrides`), exactly like upstream.
//!
//! The probe is extension based (`av_match_ext(filename, "cvg")`), and the
//! local [`InputFormat::probe`] has no filename: it returns 0 like upstream
//! does for a non-`.cvg` name. [`probe_with_filename`] implements the whole
//! C probe for callers that do have the name.
//!
//! The muxer writes the header, the payload and patches `size`/`checksum` in
//! the trailer. `AvioWrite` is write-only, so the seek-back lives in
//! [`ArgoCvgMuxer::write_trailer_seekable`] (same pattern as the SoX muxer);
//! [`OutputFormat::write_trailer`] only emits the checksum and
//! [`ArgoCvgMuxer::patch_header`] patches an already finished buffer.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::avstring::av_basename;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::muxio::{AvioWriteSeek, wl32};

pub const ARGO_CVG_HEADER_SIZE: usize = 12;
pub const ARGO_CVG_BLOCK_ALIGN: usize = 0x10;
pub const ARGO_CVG_NB_BLOCKS: u32 = 32;
pub const ARGO_CVG_SAMPLES_PER_BLOCK: u32 = 28;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `ArgoCVGHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArgoCvgHeader {
    /// File size - 8 (this + trailing checksum).
    pub size: u32,
    /// Loop flag.
    pub loop_flag: u32,
    /// Reverb flag.
    pub reverb: u32,
}

/// `ArgoCVGOverride` entry of the `override_files` table.
struct ArgoCvgOverride {
    name: &'static str,
    header: ArgoCvgHeader,
    checksum: u32,
    sample_rate: i32,
}

/// `OVERRIDE_FILES(FILE)`: "special" files played at a different rate.
const OVERRIDES: &[ArgoCvgOverride] = &[
    ArgoCvgOverride {
        name: "CRYS.CVG",
        header: ArgoCvgHeader {
            size: 23592,
            loop_flag: 0,
            reverb: 1,
        },
        checksum: 2_495_499,
        sample_rate: 88200,
    },
    ArgoCvgOverride {
        name: "REDCRY88.CVG",
        header: ArgoCvgHeader {
            size: 38280,
            loop_flag: 0,
            reverb: 1,
        },
        checksum: 4_134_848,
        sample_rate: 88200,
    },
    ArgoCvgOverride {
        name: "DANLOOP1.CVG",
        header: ArgoCvgHeader {
            size: 54744,
            loop_flag: 1,
            reverb: 0,
        },
        checksum: 5_684_641,
        sample_rate: 37800,
    },
    ArgoCvgOverride {
        name: "PICKUP88.CVG",
        header: ArgoCvgHeader {
            size: 12904,
            loop_flag: 0,
            reverb: 1,
        },
        checksum: 1_348_091,
        sample_rate: 48000,
    },
    ArgoCvgOverride {
        name: "SELECT1.CVG",
        header: ArgoCvgHeader {
            size: 5080,
            loop_flag: 0,
            reverb: 1,
        },
        checksum: 549_987,
        sample_rate: 44100,
    },
];

/// `av_strcasecmp`: ASCII case-insensitive compare (`tolower` on bytes).
#[must_use]
pub fn av_strcasecmp(a: &str, b: &str) -> i32 {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let n = a.len().min(b.len());
    for i in 0..n {
        let (ca, cb) = (a[i].to_ascii_lowercase(), b[i].to_ascii_lowercase());
        if ca != cb {
            return i32::from(ca) - i32::from(cb);
        }
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Less => -i32::from(b[n].to_ascii_lowercase()),
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => i32::from(a[n].to_ascii_lowercase()),
    }
}

/// `av_match_ext(filename, "cvg")` for the single extension.
#[must_use]
pub fn match_cvg_ext(filename: &str) -> bool {
    match filename.rsplit_once('.') {
        Some((_, ext)) => ext.eq_ignore_ascii_case("cvg"),
        None => false,
    }
}

/// The whole `argo_cvg_probe`, including the filename check the local
/// [`InputFormat::probe`] cannot perform.
#[must_use]
pub fn probe_with_filename(data: &[u8], filename: &str) -> i32 {
    if !match_cvg_ext(filename) {
        return 0;
    }
    if data.len() < ARGO_CVG_HEADER_SIZE {
        return 0;
    }
    let size = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let loop_flag = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let reverb = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
    if size < 8 {
        return 0;
    }
    if loop_flag != 0 && loop_flag != 1 {
        return 0;
    }
    if reverb != 0 && reverb != 1 {
        return 0;
    }
    100 / 4 + 1 // AVPROBE_SCORE_MAX / 4 + 1
}

/// `ffio_read_size` (aviobuf.c): fill the buffer completely or fail with
/// `AVERROR_INVALIDDATA` (the 9.1 implementation).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info` (avformat.c): reduce the time base and apply it
/// together with `pts_wrap_bits` only when the result is valid. 9.1 logs
/// (but ignores) av_reduce's exactness flag and returns early without
/// touching the stream when the reduced rational is non-positive.
fn set_pts_info(num: i64, den: i64) -> Option<AVRational> {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        Some(AVRational::new(n, d))
    } else {
        None
    }
}

/// `ArgoCVGDemuxContext`.
#[derive(Debug, Default)]
pub struct ArgoCvgDemuxer {
    header: ArgoCvgHeader,
    checksum: u32,
    num_blocks: u32,
    blocks_read: u32,
}

impl ArgoCvgDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Header fields as read by `read_header`.
    #[must_use]
    pub fn header(&self) -> ArgoCvgHeader {
        self.header
    }

    /// Trailing checksum (0 when the source is not seekable).
    #[must_use]
    pub fn checksum(&self) -> u32 {
        self.checksum
    }

    /// `argo_cvg_read_checksum`: read the trailing checksum and rewind to the
    /// payload start.
    ///
    /// C checks `AVIO_SEEKABLE_NORMAL` first; the local `AvioRead` has no
    /// seekable flag, so a failing seek is treated as the non-seekable case
    /// (checksum 0). `avio_size()` is used to reproduce `avio_seek()`'s
    /// forward-seek emulation, which the direct-seek `MemoryIo` does not
    /// perform: a seek past EOF reads ahead and fails with `AVERROR_EOF`
    /// while the target is within the short-seek window (buffered data +
    /// `SHORT_SEEK_THRESHOLD`); beyond the window the protocol seek succeeds
    /// (seeking past EOF is legal) and `ffio_read_size` reports
    /// `AVERROR_INVALIDDATA`. The local IO starts empty, so the first fill
    /// buffers `min(size, 32768)` bytes. With a real AVIOContext the probe
    /// pass may have cached more of the file, widening the window; that
    /// state is not modelled here.
    fn read_checksum(io: &mut dyn AvioRead, header: &ArgoCvgHeader) -> Result<u32, i32> {
        let target = i64::from(header.size) + 4;
        let size = io.avio_size();
        if size >= 0 && target > size {
            let window = size.min(32768) + 32768;
            if target <= window {
                return Err(AVERROR_EOF);
            }
            return Err(AVERROR_INVALIDDATA);
        }
        if io.avio_seek(target, 0).is_err() {
            // Non-seekable source: checksum stays 0 (upstream checks
            // AVIO_SEEKABLE_NORMAL first).
            return Ok(0);
        }
        let mut buf = [0u8; 4];
        ffio_read_size(io, &mut buf)?;
        io.avio_seek(ARGO_CVG_HEADER_SIZE as i64, 0)?;
        Ok(u32::from_le_bytes(buf))
    }
}

impl InputFormat for ArgoCvgDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // argo_cvg_probe needs the filename for its extension check; the
        // trait has none (see probe_with_filename).
        0
    }

    fn name(&self) -> &'static str {
        "argo_cvg"
    }

    fn long_name(&self) -> &'static str {
        "Argonaut Games CVG"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // av_basename(s->url) is needed for the override table; take it
        // before creating the stream (the C code reads it later, but the
        // value is the same).
        let filename = av_basename(Some(&ctx.url)).to_string();
        // The stream is created before anything is parsed.
        let st = ctx.new_stream();

        let mut buf = [0u8; ARGO_CVG_HEADER_SIZE];
        ffio_read_size(io, &mut buf)?;

        self.header = ArgoCvgHeader {
            size: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            loop_flag: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            reverb: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        };
        if self.header.size < 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.checksum = Self::read_checksum(io, &self.header)?;

        // av_dict_set_int(&st->metadata, "loop"/"reverb"/"checksum", ...).
        st.metadata
            .push(("loop".to_string(), self.header.loop_flag.to_string()));
        st.metadata
            .push(("reverb".to_string(), self.header.reverb.to_string()));
        st.metadata
            .push(("checksum".to_string(), self.checksum.to_string()));

        let mut sample_rate = 22050;
        for ovr in OVERRIDES {
            if ovr.header != self.header
                || ovr.checksum != self.checksum
                || av_strcasecmp(&filename, ovr.name) != 0
            {
                continue;
            }
            sample_rate = ovr.sample_rate;
            break;
        }

        let par = &mut st.codecpar;
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.codec_id = AV_CODEC_ID_ADPCM_PSX;
        par.sample_rate = sample_rate;
        par.ch_layout = ChannelLayout::from_mask(0x4); // AV_CHANNEL_LAYOUT_MONO
        par.bits_per_coded_sample = 4;
        par.block_align = ARGO_CVG_BLOCK_ALIGN as i32;
        par.bit_rate = i64::from(sample_rate) * i64::from(par.bits_per_coded_sample);

        self.num_blocks = (self.header.size - 8) / ARGO_CVG_BLOCK_ALIGN as u32;

        // avpriv_set_pts_info(st, 64, 1, par->sample_rate): the time base
        // and pts_wrap_bits are applied only when the reduction is valid.
        if let Some(tb) = set_pts_info(1, i64::from(sample_rate)) {
            st.time_base = tb;
            st.pts_wrap_bits = 64;
        }

        st.start_time = 0;
        // uint32_t multiplication in C: (num_blocks * 28) wraps before the
        // assignment to int64_t duration.
        st.duration = i64::from(self.num_blocks.wrapping_mul(ARGO_CVG_SAMPLES_PER_BLOCK));
        st.nb_frames = i64::from(self.num_blocks);

        self.blocks_read = 0;
        ctx.format_name = "argo_cvg".to_string();
        ctx.format_long_name = "Argonaut Games CVG".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.blocks_read >= self.num_blocks {
            return Err(AVERROR_EOF);
        }
        let block_align = ctx
            .streams
            .first()
            .map_or(ARGO_CVG_BLOCK_ALIGN as i32, |st| st.codecpar.block_align);
        if block_align <= 0 {
            return Err(AVERROR_EINVAL);
        }
        let want = (block_align as u64)
            * u64::from(ARGO_CVG_NB_BLOCKS.min(self.num_blocks - self.blocks_read));
        let mut pkt = crate::pcm::av_get_packet(io, want as i32)?;
        let ret = pkt.size() as i32;
        if ret % block_align != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt.stream_index = 0;
        pkt.duration = i64::from(ARGO_CVG_SAMPLES_PER_BLOCK) * i64::from(ret / block_align);
        pkt.pts = i64::from(self.blocks_read.wrapping_mul(ARGO_CVG_SAMPLES_PER_BLOCK));
        pkt.flags &= !pkt_flag::CORRUPT;
        self.blocks_read = self.blocks_read.wrapping_add((ret / block_align) as u32);
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // stream_index is always 0 here; flags are ignored upstream.
        if ts != 0 {
            return Err(AVERROR_EINVAL);
        }
        io.avio_seek(ARGO_CVG_HEADER_SIZE as i64, 0)?;
        self.blocks_read = 0;
        Ok(())
    }
}

/// `ArgoCVGMuxContext`.
#[derive(Debug)]
pub struct ArgoCvgMuxer {
    /// `skip_rate_check` option.
    pub skip_rate_check: bool,
    /// `loop` option.
    pub loop_flag: bool,
    /// `reverb` option (default 1).
    pub reverb: bool,
    checksum: u32,
    size: u64,
}

impl Default for ArgoCvgMuxer {
    fn default() -> Self {
        Self {
            skip_rate_check: false,
            loop_flag: false,
            reverb: true, // AVOption default
            checksum: 0,
            size: 0,
        }
    }
}

impl ArgoCvgMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Payload byte count + 8 (what `write_header`/`write_packet` track).
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Running checksum before the trailer size bytes are folded in.
    #[must_use]
    pub fn checksum(&self) -> u32 {
        self.checksum
    }

    /// `argo_cvg_write_init` checks, folded into `write_header`.
    fn init_checks(ctx: &AVFormatContext, skip_rate_check: bool) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_EINVAL);
        };
        let par = &st.codecpar;
        if par.ch_layout.nb_channels != 1 {
            return Err(AVERROR_EINVAL);
        }
        if par.block_align != ARGO_CVG_BLOCK_ALIGN as i32 {
            return Err(AVERROR_EINVAL);
        }
        if !skip_rate_check && par.sample_rate != 22050 {
            return Err(AVERROR_EINVAL);
        }
        Ok(())
    }

    /// `argo_cvg_write_trailer`'s final checksum value (size bytes folded in).
    fn trailer_checksum(&self) -> u32 {
        self.checksum
            .wrapping_add((self.size & 255) as u32)
            .wrapping_add(((self.size >> 8) & 255) as u32)
            .wrapping_add(((self.size >> 16) & 255) as u32)
            .wrapping_add((self.size >> 24) as u32)
    }

    /// Patch the 32-bit size field at offset 0 of a finished file.
    pub fn patch_header(&self, buf: &mut [u8]) {
        if buf.len() < 4 {
            return;
        }
        buf[0..4].copy_from_slice(&(self.size as u32).to_le_bytes());
    }

    /// `argo_cvg_write_trailer` with a seekable sink: checksum, then the
    /// patched size at offset 0 (the cursor ends at 4, like upstream).
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        let checksum = self.trailer_checksum();
        wl32(io, checksum)?;
        io.avio_seek(0, 0)?;
        wl32(io, self.size as u32)?;
        Ok(())
    }
}

impl OutputFormat for ArgoCvgMuxer {
    fn name(&self) -> &'static str {
        "argo_cvg"
    }

    fn long_name(&self) -> &'static str {
        "Argonaut Games CVG"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Self::init_checks(ctx, self.skip_rate_check)?;

        wl32(io, 0)?; // Size, fixed later.
        wl32(io, u32::from(self.loop_flag))?;
        wl32(io, u32::from(self.reverb))?;

        self.checksum = u32::from(self.loop_flag).wrapping_add(u32::from(self.reverb));
        self.size = 8;
        ctx.format_name = "argo_cvg".to_string();
        ctx.format_long_name = "Argonaut Games CVG".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let block_align = ctx.streams.first().map_or(0, |st| st.codecpar.block_align);
        if block_align <= 0 {
            // Upstream would divide by zero; init_muxer rejects this earlier.
            return Err(AVERROR_EINVAL);
        }
        if pkt.size() % block_align as usize != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let n = io.avio_write(pkt.data())?;
        if n != pkt.size() {
            return Err(-5); // AVERROR(EIO)
        }
        self.size += pkt.size() as u64;
        if self.size > u64::from(u32::MAX) {
            return Err(AVERROR_INVALIDDATA);
        }
        for &b in pkt.data() {
            self.checksum = self.checksum.wrapping_add(u32::from(b));
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: the checksum still goes out, the size
        // patch needs write_trailer_seekable (upstream requires a seekable
        // sink in write_init).
        let checksum = self.trailer_checksum();
        wl32(io, checksum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_matches_c() {
        let mut data = vec![0u8; 12];
        data[0..4].copy_from_slice(&16u32.to_le_bytes());
        assert_eq!(probe_with_filename(&data, "x.cvg"), 26);
        assert_eq!(probe_with_filename(&data, "x.CVG"), 26);
        assert_eq!(probe_with_filename(&data, "x.bin"), 0);
        assert_eq!(ArgoCvgDemuxer::new().probe(&data), 0);
        // size < 8, loop/reverb not 0/1, short buffer.
        data[0..4].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(probe_with_filename(&data, "x.cvg"), 0);
        data[0..4].copy_from_slice(&16u32.to_le_bytes());
        data[4] = 2;
        assert_eq!(probe_with_filename(&data, "x.cvg"), 0);
        data[4] = 0;
        data[8] = 2;
        assert_eq!(probe_with_filename(&data, "x.cvg"), 0);
        assert_eq!(probe_with_filename(&data[..11], "x.cvg"), 0);
    }

    #[test]
    fn strcasecmp_matches_c() {
        assert_eq!(av_strcasecmp("abc", "ABC"), 0);
        assert!(av_strcasecmp("abc", "abd") < 0);
        assert!(av_strcasecmp("ab", "abc") < 0);
        assert!(av_strcasecmp("abd", "abc") > 0);
        assert_eq!(av_strcasecmp("CRYS.CVG", "crys.cvg"), 0);
    }

    fn craft(payload: &[u8], loop_flag: u32, reverb: u32) -> Vec<u8> {
        let size = 8 + payload.len() as u32;
        let mut checksum = loop_flag
            .wrapping_add(reverb)
            .wrapping_add(payload.iter().map(|&b| u32::from(b)).sum::<u32>());
        checksum = checksum
            .wrapping_add(size & 255)
            .wrapping_add((size >> 8) & 255)
            .wrapping_add((size >> 16) & 255)
            .wrapping_add(size >> 24);
        let mut out = Vec::new();
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&loop_flag.to_le_bytes());
        out.extend_from_slice(&reverb.to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    #[test]
    fn seek_rewinds_payload() {
        use rustmpeg_format_core::avio::MemoryIo;
        use rustmpeg_format_core::context::AVFormatContext;

        let payload: Vec<u8> = (0..64u16).map(|i| (i.wrapping_mul(7)) as u8).collect();
        let file = craft(&payload, 0, 1);
        let mut demux = ArgoCvgDemuxer::new();
        let mut ctx = AVFormatContext::new("seek.cvg");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.size(), p0.pts), (64, 0));
        demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.size(), p1.pts), (64, 0));
        assert_eq!(demux.read_seek(&mut ctx, &mut io, 1, false), Err(-22));
    }

    #[test]
    fn mux_trailer_without_seek_writes_checksum_only() {
        use rustmpeg_format_core::avio::MemoryIo;

        let mut ctx = AVFormatContext::new("out.cvg");
        let st = ctx.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 22050;
        let mut out = MemoryIo::new_writable();
        let mut muxer = ArgoCvgMuxer::new();
        muxer.write_header(&mut ctx, &mut out).unwrap();
        muxer
            .write_packet(&mut ctx, &mut out, &AVPacket::new(&[1u8; 16]))
            .unwrap();
        muxer.write_trailer(&mut ctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        assert_eq!(bytes.len(), 12 + 16 + 4, "header + payload + checksum");
        // The size field is only patched by write_trailer_seekable.
        assert_eq!(&bytes[0..4], &0u32.to_le_bytes());
        assert_eq!(muxer.size(), 24);
        assert_eq!(
            u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
            muxer.checksum() + 24
        );
    }

    /// Craft a file with an explicit (possibly bogus) size field; the
    /// trailing checksum is a placeholder (never reached when read_checksum
    /// fails).
    fn craft_with_size(payload: &[u8], size: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // loop
        out.extend_from_slice(&1u32.to_le_bytes()); // reverb
        out.extend_from_slice(payload);
        out.extend_from_slice(&0u32.to_le_bytes());
        out
    }

    /// `argo_cvg_read_checksum` through `read_header`: the normal read, the
    /// `avio_seek` short-seek window (AVERROR_EOF) and the beyond-window
    /// protocol seek (AVERROR_INVALIDDATA from ffio_read_size).
    #[test]
    fn read_checksum_short_seek_window() {
        use rustmpeg_format_core::avio::MemoryIo;
        use rustmpeg_format_core::context::AVFormatContext;

        // 32 payload bytes = exactly 2 blocks, so the normal case reads the
        // whole payload in one packet.
        let payload: Vec<u8> = (0..32u16).map(|i| (i.wrapping_mul(3)) as u8).collect();
        // craft_with_size builds header(12) + payload + checksum(4). The
        // local IO starts empty, so the first fill buffers min(len, 32768)
        // bytes and the short-seek window is that + SHORT_SEEK_THRESHOLD.
        let file_len = 12 + payload.len() + 4;
        let window = file_len.min(32768) + 32768;

        // Past-EOF target inside the window -> AVERROR_EOF (read-ahead).
        // size field 72 -> target 76 > file_len, well within the window.
        let file = craft_with_size(&payload, 72);
        let mut demux = ArgoCvgDemuxer::new();
        let mut ctx = AVFormatContext::new("trunc.cvg");
        let mut io = MemoryIo::from_slice(&file);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_EOF),
            "past-EOF target inside the short-seek window"
        );

        // Boundary: target == window still reads ahead -> EOF.
        // target = size + 4 == window -> size = window - 4.
        let file = craft_with_size(&payload, (window - 4) as u32);
        let mut demux = ArgoCvgDemuxer::new();
        let mut ctx = AVFormatContext::new("bound.cvg");
        let mut io = MemoryIo::from_slice(&file);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_EOF),
            "window boundary"
        );

        // One past the window: the protocol seek succeeds (past EOF is
        // legal) and the short ffio_read_size reports AVERROR_INVALIDDATA.
        // target = window + 1 -> size = window - 3.
        let file = craft_with_size(&payload, (window - 3) as u32);
        let mut demux = ArgoCvgDemuxer::new();
        let mut ctx = AVFormatContext::new("far.cvg");
        let mut io = MemoryIo::from_slice(&file);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA),
            "past-EOF target beyond the short-seek window"
        );

        // Normal file: checksum read, cursor rewound to the payload start.
        let file = craft(&payload, 0, 1);
        let mut demux = ArgoCvgDemuxer::new();
        let mut ctx = AVFormatContext::new("ok.cvg");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            AvioRead::avio_tell(&mut io),
            ARGO_CVG_HEADER_SIZE as i64
        );
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.data(), &payload[..]);
    }

    /// `avpriv_set_pts_info` applies the time base and pts_wrap_bits only
    /// for a valid reduced rational.
    #[test]
    fn set_pts_info_validity() {
        assert_eq!(set_pts_info(1, 22050), Some(AVRational::new(1, 22050)));
        assert_eq!(set_pts_info(1, 88200), Some(AVRational::new(1, 88200)));
        // 2/4 reduces to 1/2 (exact flag set, but avpriv ignores it).
        assert_eq!(set_pts_info(2, 4), Some(AVRational::new(1, 2)));
        assert_eq!(set_pts_info(0, 1), None);
        assert_eq!(set_pts_info(1, 0), None);
    }

    /// `av_match_ext` edge cases (last dot wins, case-insensitive, empty
    /// extension never matches).
    #[test]
    fn match_cvg_ext_edges() {
        assert!(match_cvg_ext("a.cvg"));
        assert!(match_cvg_ext("dir.d/a.cvg"));
        assert!(match_cvg_ext("a.CvG"));
        assert!(match_cvg_ext(".cvg"));
        assert!(!match_cvg_ext("a.cvg.bak"));
        assert!(!match_cvg_ext("a."));
        assert!(!match_cvg_ext("a"));
        assert!(!match_cvg_ext("cvg"));
    }
}
