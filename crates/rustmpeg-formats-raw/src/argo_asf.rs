//! Argonaut Games ASF (de)muxer - port of `libavformat/argo_asf.c`
//! (`ff_argo_asf_demuxer` / `ff_argo_asf_muxer`) plus the shared header
//! helpers from `argo_asf.h`, FFmpeg release/9.1.
//!
//! Layout (all little endian):
//!
//! ```text
//! file header (24 bytes)
//!   u32  'ASF\0'
//!   u16  version_major   u16 version_minor
//!   u32  num_chunks      u32 chunk_offset
//!   char name[8]
//! chunk header (20 bytes, at chunk_offset)
//!   u32  num_blocks      u32 num_samples (always 32)
//!   u32  unk1            u16 sample_rate    u16 unk2
//!   u32  flags
//! [blocks] each block is block_align bytes: one control byte per channel
//!          followed by 16 nibble samples per channel (ADPCM Argo)
//! ```
//!
//! `flags`: bit 0 = 16-bit samples, bit 1 = stereo, bits 2..3 always set.
//! The muxer writes the header with `num_blocks = 0` and patches it in the
//! trailer, so a seekable sink is needed for a byte-exact file.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16P;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, mktag};

use crate::muxio::AvioWriteSeek;
use crate::pcm::av_get_packet;

/// `ASF_TAG`: `MKTAG('A','S','F','\0')`.
pub const ASF_TAG: u32 = mktag(b'A', b'S', b'F', 0) as u32;
/// `ASF_FILE_HEADER_SIZE`.
pub const ASF_FILE_HEADER_SIZE: i64 = 24;
/// `ASF_CHUNK_HEADER_SIZE`.
pub const ASF_CHUNK_HEADER_SIZE: i64 = 20;
/// `ASF_SAMPLE_COUNT` (samples per channel in a block).
pub const ASF_SAMPLE_COUNT: u32 = 32;
/// `ASF_NAME_SIZE`.
pub const ASF_NAME_SIZE: usize = 8;
/// Maximum number of blocks read at once (`ASF_NB_BLOCKS`).
const ASF_NB_BLOCKS: u32 = 32;

/// `ASF_CF_BITS_PER_SAMPLE`.
pub const ASF_CF_BITS_PER_SAMPLE: u32 = 1 << 0;
/// `ASF_CF_STEREO`.
pub const ASF_CF_STEREO: u32 = 1 << 1;
/// `ASF_CF_ALWAYS1` (bits 2 and 3).
pub const ASF_CF_ALWAYS1: u32 = (1 << 2) | (1 << 3);
/// `ASF_CF_ALWAYS0`: every bit outside the defined ones.
pub const ASF_CF_ALWAYS0: u32 = !(ASF_CF_BITS_PER_SAMPLE | ASF_CF_STEREO | ASF_CF_ALWAYS1);

/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// Parsed `ArgoASFFileHeader`.
#[derive(Debug, Default, Clone)]
pub struct ArgoAsfFileHeader {
    pub magic: u32,
    pub version_major: u16,
    pub version_minor: u16,
    pub num_chunks: u32,
    pub chunk_offset: u32,
    /// Up to 8 bytes, without the trailing NUL.
    pub name: Vec<u8>,
}

/// Parsed `ArgoASFChunkHeader`.
#[derive(Debug, Default, Clone)]
pub struct ArgoAsfChunkHeader {
    pub num_blocks: u32,
    pub num_samples: u32,
    pub unk1: u32,
    pub sample_rate: u16,
    pub unk2: u16,
    pub flags: u32,
}

/// `ff_argo_asf_parse_file_header` (argo_asf.c).
#[must_use]
pub fn parse_file_header(buf: &[u8]) -> ArgoAsfFileHeader {
    let b = |i: usize| buf.get(i).copied().unwrap_or(0);
    let rl16 = |i: usize| u16::from_le_bytes([b(i), b(i + 1)]);
    let rl32 = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    ArgoAsfFileHeader {
        magic: rl32(0),
        version_major: rl16(4),
        version_minor: rl16(6),
        num_chunks: rl32(8),
        chunk_offset: rl32(12),
        // memcpy(name, buf + 16, 8); name[8] = '\0'
        name: (16..16 + ASF_NAME_SIZE)
            .map(b)
            .take_while(|&c| c != 0)
            .collect(),
    }
}

/// `ff_argo_asf_validate_file_header`.
pub fn validate_file_header(hdr: &ArgoAsfFileHeader) -> Result<(), i32> {
    if hdr.magic != ASF_TAG || hdr.num_chunks == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if i64::from(hdr.chunk_offset) < ASF_FILE_HEADER_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `ff_argo_asf_parse_chunk_header`.
#[must_use]
pub fn parse_chunk_header(buf: &[u8]) -> ArgoAsfChunkHeader {
    let b = |i: usize| buf.get(i).copied().unwrap_or(0);
    let rl16 = |i: usize| u16::from_le_bytes([b(i), b(i + 1)]);
    let rl32 = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    ArgoAsfChunkHeader {
        num_blocks: rl32(0),
        num_samples: rl32(4),
        unk1: rl32(8),
        sample_rate: rl16(12),
        unk2: rl16(14),
        flags: rl32(16),
    }
}

/// `ff_argo_asf_fill_stream`.
pub fn fill_stream(
    st: &mut rustmpeg_format_core::context::AVStream,
    fhdr: &ArgoAsfFileHeader,
    ckhdr: &ArgoAsfChunkHeader,
) -> Result<(), i32> {
    if ckhdr.num_samples != ASF_SAMPLE_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    if (ckhdr.flags & ASF_CF_ALWAYS1) != ASF_CF_ALWAYS1
        || (ckhdr.flags & ASF_CF_ALWAYS0) != 0
    {
        return Err(AVERROR_PATCHWELCOME);
    }

    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_ARGO;
    st.codecpar.format = AV_SAMPLE_FMT_S16P;

    st.codecpar.ch_layout = if ckhdr.flags & ASF_CF_STEREO != 0 {
        ChannelLayout::from_mask(3) // AV_CHANNEL_LAYOUT_STEREO
    } else {
        ChannelLayout::from_mask(4) // AV_CHANNEL_LAYOUT_MONO
    };

    // v1.1 files (FX Fighter) are all marked as 44100, but are actually 22050.
    st.codecpar.sample_rate = if fhdr.version_major == 1 && fhdr.version_minor == 1 {
        22050
    } else {
        i32::from(ckhdr.sample_rate)
    };

    st.codecpar.bits_per_coded_sample = 4;

    if ckhdr.flags & ASF_CF_BITS_PER_SAMPLE == 0 {
        return Err(AVERROR_PATCHWELCOME);
    }

    // (nchannel control bytes) + ((bytes_per_channel) * nchannel)
    let ch = st.codecpar.ch_layout.nb_channels;
    st.codecpar.block_align = ch + (ckhdr.num_samples as i32 / 2) * ch;
    st.codecpar.bit_rate =
        i64::from(ch) * i64::from(st.codecpar.sample_rate) * i64::from(st.codecpar.bits_per_coded_sample);

    // avpriv_set_pts_info(st, 64, 1, sample_rate)
    st.time_base = AVRational::new(1, st.codecpar.sample_rate);
    st.pts_wrap_bits = 64;
    st.start_time = 0;

    if fhdr.num_chunks == 1 {
        st.duration = i64::from(ckhdr.num_blocks) * i64::from(ckhdr.num_samples);
        st.nb_frames = i64::from(ckhdr.num_blocks);
    }
    Ok(())
}

/// Known versions: 1.1 (FX Fighter), 1.2 (Croc), 2.1 (Croc 2, ...).
fn is_known_version(hdr: &ArgoAsfFileHeader) -> bool {
    (hdr.version_major == 1 && hdr.version_minor == 1)
        || (hdr.version_major == 1 && hdr.version_minor == 2)
        || (hdr.version_major == 2 && hdr.version_minor == 1)
}

/// `argo_asf_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let hdr = parse_file_header(data);
    if hdr.magic != ASF_TAG {
        return 0;
    }
    if !is_known_version(&hdr) {
        return AVPROBE_SCORE_EXTENSION / 2;
    }
    AVPROBE_SCORE_EXTENSION + 1
}

/// `ffio_read_size` (aviobuf.c, 9.1).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    let mut filled = 0usize;
    while filled < size {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    if filled == size {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// Argonaut Games ASF demuxer (`ff_argo_asf_demuxer`).
#[derive(Debug, Default)]
pub struct ArgoAsfDemuxer {
    fhdr: ArgoAsfFileHeader,
    ckhdr: ArgoAsfChunkHeader,
    blocks_read: u32,
}

impl ArgoAsfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ArgoAsfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "argo_asf"
    }

    fn long_name(&self) -> &'static str {
        "Argonaut Games ASF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // st = avformat_new_stream(s, NULL)
        ctx.new_stream();

        let mut buf = [0u8; ASF_FILE_HEADER_SIZE as usize];
        ffio_read_size(io, &mut buf)?;
        self.fhdr = parse_file_header(&buf);
        validate_file_header(&self.fhdr)?;

        // This should only be 1 in ASF files. >1 is fine if in BRP.
        if self.fhdr.num_chunks != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        let skip = i64::from(self.fhdr.chunk_offset) - ASF_FILE_HEADER_SIZE;
        if skip < 0 || io.avio_seek(skip, 1).is_err() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut cbuf = [0u8; ASF_CHUNK_HEADER_SIZE as usize];
        ffio_read_size(io, &mut cbuf)?;
        self.ckhdr = parse_chunk_header(&cbuf);

        let name = String::from_utf8_lossy(&self.fhdr.name).into_owned();
        av_dict_set(&mut ctx.metadata, Some("title"), Some(&name), 0);

        let st = &mut ctx.streams[0];
        fill_stream(st, &self.fhdr, &self.ckhdr)?;

        ctx.format_name = "argo_asf".to_string();
        ctx.format_long_name = "Argonaut Games ASF".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let st = &ctx.streams[0];
        if self.blocks_read >= self.ckhdr.num_blocks {
            return Err(AVERROR_EOF);
        }

        let blocks = ASF_NB_BLOCKS.min(self.ckhdr.num_blocks - self.blocks_read);
        let mut pkt = av_get_packet(io, st.codecpar.block_align * blocks as i32)?;
        let ret = pkt.size() as i32;

        // Something real screwy is going on.
        if st.codecpar.block_align == 0 || ret % st.codecpar.block_align != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let nblocks = (ret / st.codecpar.block_align) as u32;
        pkt.stream_index = 0;
        pkt.duration = i64::from(self.ckhdr.num_samples) * i64::from(nblocks);
        // uint32_t * uint32_t wraps before the int64_t assignment.
        pkt.pts = i64::from(self.blocks_read.wrapping_mul(self.ckhdr.num_samples));
        self.blocks_read = self.blocks_read.wrapping_add(nblocks);

        pkt.flags &= !rustmpeg_util::pkt_flag::CORRUPT;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = st.time_base;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let st = &ctx.streams[0];
        let block = ts / i64::from(self.ckhdr.num_samples);
        if block >= i64::from(self.ckhdr.num_blocks) {
            return Err(-1);
        }
        let offset = i64::from(self.fhdr.chunk_offset)
            + ASF_CHUNK_HEADER_SIZE
            + block * i64::from(st.codecpar.block_align);
        io.avio_seek(offset, 0)?;
        self.blocks_read = block as u32;
        Ok(())
    }
}

/// Argonaut Games ASF muxer (`ff_argo_asf_muxer`).
#[derive(Debug)]
pub struct ArgoAsfMuxer {
    /// `version_major` option (default 2).
    pub version_major: i32,
    /// `version_minor` option (default 1).
    pub version_minor: i32,
    /// `name` option: embedded file name.
    pub name: Option<String>,
    nb_blocks: i64,
}

impl Default for ArgoAsfMuxer {
    fn default() -> Self {
        Self {
            version_major: 2,
            version_minor: 1,
            name: None,
            nb_blocks: 0,
        }
    }
}

impl ArgoAsfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `av_basename` (avstring.c): splits on '/' only, even on Windows.
    fn basename(path: &str) -> &str {
        match path.rfind('/') {
            Some(i) => &path[i + 1..],
            None => path,
        }
    }

    /// `argo_asf_write_init`.
    fn write_init(&self, ctx: &AVFormatContext) -> Result<(), i32> {
        let par = &ctx.streams[0].codecpar;
        if self.version_major == 1 && self.version_minor == 1 && par.sample_rate != 22050 {
            // "ASF v1.1 files only support a sample rate of 22050"
            return Err(AVERROR_EINVAL);
        }
        if par.ch_layout.nb_channels > 2 {
            return Err(AVERROR_EINVAL);
        }
        if par.block_align != 17 * par.ch_layout.nb_channels {
            return Err(AVERROR_EINVAL);
        }
        if par.sample_rate > i32::from(u16::MAX) {
            return Err(AVERROR_EINVAL);
        }
        Ok(())
    }

    fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
        let n = io.avio_write(data)?;
        if n == data.len() {
            Ok(())
        } else {
            Err(-5) // AVERROR(EIO)
        }
    }

    fn wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
        Self::write_all(io, &v.to_le_bytes())
    }

    fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        Self::write_all(io, &v.to_le_bytes())
    }

    /// `argo_asf_write_trailer` on a seekable sink: patch `num_blocks`.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        io.avio_seek(ASF_FILE_HEADER_SIZE, 0)?;
        Self::wl32(io, self.nb_blocks as u32)
    }
}

impl OutputFormat for ArgoAsfMuxer {
    fn name(&self) -> &'static str {
        "argo_asf"
    }

    fn long_name(&self) -> &'static str {
        "Argonaut Games ASF"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        self.write_init(ctx)?;

        let par = &ctx.streams[0].codecpar;

        // Name: option, then metadata title, then basename minus extension.
        let name: Vec<u8> = if let Some(n) = &self.name {
            n.as_bytes().to_vec()
        } else if let Some(title) = ctx
            .metadata
            .as_ref()
            .and_then(|d| d.get("title", None, 0))
            .and_then(|e| e.value.clone())
        {
            title.into_bytes()
        } else {
            let base = Self::basename(&ctx.url);
            match base.rfind('.') {
                Some(i) => base[..i].as_bytes().to_vec(),
                None => base.as_bytes().to_vec(),
            }
        };
        let mut fhdr_name = [0u8; ASF_NAME_SIZE];
        let n = name.len().min(ASF_NAME_SIZE);
        fhdr_name[..n].copy_from_slice(&name[..n]);

        // argo_asf_write_file_header
        Self::wl32(io, ASF_TAG)?;
        Self::wl16(io, self.version_major as u16)?;
        Self::wl16(io, self.version_minor as u16)?;
        Self::wl32(io, 1)?; // num_chunks
        Self::wl32(io, ASF_FILE_HEADER_SIZE as u32)?; // chunk_offset
        Self::write_all(io, &fhdr_name)?;

        // argo_asf_write_chunk_header
        Self::wl32(io, 0)?; // num_blocks, patched in the trailer
        Self::wl32(io, ASF_SAMPLE_COUNT)?;
        Self::wl32(io, 0)?; // unk1
        let sample_rate = if self.version_major == 1 && self.version_minor == 1 {
            44100
        } else {
            par.sample_rate
        };
        Self::wl16(io, sample_rate as u16)?;
        Self::wl16(io, !0)?; // unk2
        let mut flags = ASF_CF_BITS_PER_SAMPLE | ASF_CF_ALWAYS1;
        if par.ch_layout.nb_channels == 2 {
            flags |= ASF_CF_STEREO;
        }
        Self::wl32(io, flags)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let block_align = ctx.streams[0].codecpar.block_align;
        if block_align == 0 || pkt.size() as i32 % block_align != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_blocks = (pkt.size() as i32 / block_align) as i64;

        if self.nb_blocks + nb_blocks > i64::from(u32::MAX) {
            return Err(AVERROR_INVALIDDATA);
        }

        Self::write_all(io, pkt.data())?;
        self.nb_blocks += nb_blocks;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Patching num_blocks needs a seekable sink: use
        // write_trailer_seekable, like the AST/SoX muxers.
        Ok(())
    }
}
