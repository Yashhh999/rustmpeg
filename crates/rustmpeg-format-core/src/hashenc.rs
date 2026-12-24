//! `libavformat/hashenc.c` -- hash/MD5/framemd5/framehash/streamhash muxers
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `struct HashContext` -> [`HashContext`] (the private data of the muxers)
//! - `hash_init`, [`HashContext::hash_init`]
//! - `hash_write_packet`, [`HashContext::hash_write_packet`]
//! - `hash_print_extradata`, [`HashContext::hash_print_extradata`]
//! - `hash_print_sidedata`, [`HashContext::hash_print_sidedata`]
//! - `get_media_type_char`, [`get_media_type_char`]
//! - `hash_write_trailer`, [`HashContext::hash_write_trailer`]
//! - `hash_free`: Rust `Drop` of the hash contexts; [`HashMuxer::deinit`] clears
//!   them explicitly like the C deinit callback
//! - `streamhash_init` / `streamhash_write_header` / `streamhash_write_packet`
//! - `framehash_init` / `framehash_write_header` / `framehash_write_packet`
//! - the five `FFOutputFormat` definitions (`ff_hash_muxer`, `ff_md5_muxer`,
//!   `ff_streamhash_muxer`, `ff_framehash_muxer`, `ff_framemd5_muxer`) as
//!   [`HashMuxerKind`] + `impl OutputFormat for HashMuxer`
//!
//! The helper `ff_framehash_write_header` comes from `framehash.c` and is
//! imported from [`crate::framehash`].
//!
//! # Rust model
//!
//! * `AVFormatContext *s` is `&AVFormatContext` / `&mut AVFormatContext` and
//!   `AVIOContext *pb` is `&mut dyn AvioWrite`, the crate's muxer IO trait.
//! * In C `FFOutputFormat.init` runs before `write_header`; the local
//!   [`OutputFormat`](crate::context::OutputFormat) trait has no init callback,
//!   so [`HashMuxer::write_header`] runs the selected `*_init` first (once).
//!   The init functions stay public on [`HashContext`] for direct testing.
//! * `AVDictionary` options (`hash`, `format_version`) are plain fields
//!   ([`HashContext::hash_name`], [`HashContext::format_version`]) with the
//!   upstream defaults; constructors set the per-muxer defaults from
//!   `hash_options` / `md5_options` / `framemd5_options`.
//! * `AVPacket.side_data` (the crate's `Vec<(i32, Vec<u8>)>`) models
//!   `pkt->side_data` / `pkt->side_data_elems`.
//!
//! # Documented skips
//!
//! * `AVClass` / `AVOption` tables and `priv_data_size` are not represented
//!   (options are struct fields; see the defaults below).
//! * `hash_free` (`deinit`): represented by `Drop` plus
//!   [`HashMuxer::deinit`]; there is no allocation failure path.
//! * `AVCodecParameters.coded_side_data` does not exist in the local
//!   codec-par parameters, so `streamhash`'s `format_version >= 2` coded side
//!   data suffix is never emitted (same documented limit as `codec_par.rs`).
//! * `av_log` does not exist in this file.
//! * `av_mallocz` / `av_calloc` failures (`AVERROR(ENOMEM)`) are not
//!   modellable in Rust.
//!
//! # Limits
//!
//! * The C format buffers for the line prefixes are `sizeof(buf) - 200` (56)
//!   for the trailer and `sizeof(buf) - (AV_HASH_MAX_SIZE * 2 + 1)` (127) for
//!   packets. The port mirrors the `snprintf` truncation lengths; all
//!   registered hash names and normal stream indices fit comfortably.
//! * `pkt.size()` is `usize`; the C code has an `int`, so sizes are narrowed to
//!   `i32` for the `%8d` field exactly as the C format expects (packets larger
//!   than `INT_MAX` are outside the AVFormat contract).
//! * `hash_write_packet` / `streamhash_write_packet` / `hash_write_trailer`
//!   return `AVERROR(EINVAL)` instead of dereferencing a NULL hash context
//!   when called before `*_init` (C would crash).
//!
//! # Traps
//!
//! * `md5_options` has no `format_version` option, so the C private struct is
//!   zero-initialised and `format_version == 0` for the `md5` muxer (the other
//!   four default to 2).
//! * `framehash_init` does NOT call `av_hash_init()` (unlike `hash_init` and
//!   `streamhash_init`); the hash is (re)initialised per packet and before each
//!   extradata/side-data digest.
//! * `hash_print_extradata` always reuses `hashes[0].hash` for every stream.
//! * `streamhash_write_header` returns immediately (no header at all) when
//!   `format_version < 2`; `streamhash_write_trailer` then prints
//!   `%d,%c,%s=` lines; `framehash_write_packet` only prints side data when
//!   `format_version > 1`.
//! * IAMF mix-gain / demixing-info / recon-gain side data are hashed as the
//!   empty string (the hash context is initialised but not updated) while the
//!   `, %8zu, <hex>` entry is still printed.
//! * `hash_write_trailer` for `streamhash` allocates one hash per stream, but
//!   `hash_free` frees `c->hashes[0..num_hashes]`; `hashes` is a `Vec` here
//!   so all slots drop automatically.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::new_without_default
)]

use rustmpeg_util::AVPacket;
use rustmpeg_util::codec_par::{
    AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM, AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
    AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM, AV_PKT_DATA_PALETTE,
};
use rustmpeg_util::hash::{
    AV_HASH_MAX_SIZE, AvHashContext, av_hash_alloc, av_hash_final_hex, av_hash_get_name,
    av_hash_init, av_hash_update,
};

use crate::avio::AvioWrite;
use crate::context::{AVFormatContext, OutputFormat};
use crate::framehash::ff_framehash_write_header;

/// `AV_HASH_MAX_SIZE * 2 + 1`: extradata line buffer size in
/// `hash_print_extradata`.
const HASH_HEX_BUF_SIZE: usize = AV_HASH_MAX_SIZE * 2 + 1;
/// `char buf[AV_HASH_MAX_SIZE*2+128]` in `hash_print_sidedata` and `hash_write_trailer`.
const HASH_LINE_BUF_SIZE: usize = AV_HASH_MAX_SIZE * 2 + 128;
/// `sizeof(buf) - (AV_HASH_MAX_SIZE * 2 + 1)` in `framehash_write_packet`.
const HASH_PREFIX_BUF_SIZE: usize = HASH_LINE_BUF_SIZE - HASH_HEX_BUF_SIZE;
/// `sizeof(buf) - 200` in `hash_write_trailer`.
const TRAILER_PREFIX_BUF_SIZE: usize = HASH_LINE_BUF_SIZE - 200;

/// `AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT | AVFMT_TS_NEGATIVE`, shared by
/// all five muxers in `hashenc.c`.
pub const HASH_MUXER_FLAGS: i32 =
    crate::format::AVFMT_VARIABLE_FPS
        | crate::format::AVFMT_TS_NONSTRICT
        | crate::format::AVFMT_TS_NEGATIVE;

/// The five output formats defined in `hashenc.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashMuxerKind {
    /// `ff_hash_muxer` ("hash").
    Hash,
    /// `ff_md5_muxer` ("md5").
    Md5,
    /// `ff_streamhash_muxer` ("streamhash").
    StreamHash,
    /// `ff_framehash_muxer` ("framehash").
    FrameHash,
    /// `ff_framemd5_muxer` ("framemd5").
    FrameMd5,
}

impl HashMuxerKind {
    /// `.p.name` of the muxer.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hash => "hash",
            Self::Md5 => "md5",
            Self::StreamHash => "streamhash",
            Self::FrameHash => "framehash",
            Self::FrameMd5 => "framemd5",
        }
    }

    /// `.p.long_name` of the muxer.
    #[must_use]
    pub const fn long_name(self) -> &'static str {
        match self {
            Self::Hash => "Hash testing",
            Self::Md5 => "MD5 testing",
            Self::StreamHash => "Per-stream hash testing",
            Self::FrameHash => "Per-frame hash testing",
            Self::FrameMd5 => "Per-frame MD5 testing",
        }
    }

    /// Default value of the `hash` AVOption for this muxer.
    #[must_use]
    pub const fn default_hash_name(self) -> &'static str {
        match self {
            Self::Md5 | Self::FrameMd5 => "md5",
            Self::Hash | Self::StreamHash | Self::FrameHash => "sha256",
        }
    }

    /// Default value of the `format_version` AVOption. `md5_options` has no
    /// such option, so the zeroed private struct leaves it at 0.
    #[must_use]
    pub const fn default_format_version(self) -> i32 {
        match self {
            Self::Md5 => 0,
            Self::Hash | Self::StreamHash | Self::FrameHash | Self::FrameMd5 => 2,
        }
    }

    /// Whether the muxer operates per stream (only `streamhash`).
    #[must_use]
    pub const fn per_stream(self) -> bool {
        matches!(self, Self::StreamHash)
    }
}

/// One element of `struct HashContext.hashes` (`struct { AVHashContext *hash;
/// int64_t stream_size; }`).
#[derive(Debug, Default)]
pub struct HashSlot {
    /// `AVHashContext *hash`; `None` is the C NULL pointer.
    pub hash: Option<Box<AvHashContext>>,
    /// `int64_t stream_size`.
    pub stream_size: i64,
}

/// `struct HashContext` from `hashenc.c` (the muxers' private data).
#[derive(Debug)]
pub struct HashContext {
    /// `hashes` array; one slot for all muxers except `streamhash`
    /// (`nb_streams` slots).
    pub hashes: Vec<HashSlot>,
    /// `char *hash_name` (AVOption `hash`).
    pub hash_name: String,
    /// `int per_stream`.
    pub per_stream: i32,
    /// `int format_version` (AVOption `format_version`, 1..=2).
    pub format_version: i32,
}

impl HashContext {
    /// A private context with the defaults of `kind`; call one of the
    /// `*_init` functions (or [`HashMuxer::write_header`]) before use.
    #[must_use]
    pub fn new(kind: HashMuxerKind) -> Self {
        Self {
            hashes: Vec::new(),
            hash_name: kind.default_hash_name().to_string(),
            per_stream: i32::from(kind.per_stream()),
            format_version: kind.default_format_version(),
        }
    }

    fn slot_mut(&mut self, i: usize) -> Result<&mut HashSlot, i32> {
        if i >= self.hashes.len() {
            return Err(-22); // AVERROR(EINVAL)
        }
        Ok(&mut self.hashes[i])
    }

    fn hash_mut(&mut self, i: usize) -> Result<&mut AvHashContext, i32> {
        self.slot_mut(i)?
            .hash
            .as_deref_mut()
            .ok_or(-22) // AVERROR(EINVAL): C would dereference NULL
    }

    /// `hash_init(struct AVFormatContext *s)` (`hashenc.c`).
    pub fn hash_init(&mut self) -> Result<(), i32> {
        self.per_stream = 0;
        self.hashes = vec![HashSlot::default()];
        let hash = av_hash_alloc(&self.hash_name).map_err(|e| e.code())?;
        self.hashes[0].hash = Some(hash);
        av_hash_init(self.hash_mut(0)?);
        Ok(())
    }

    /// `streamhash_init(struct AVFormatContext *s)` (`hashenc.c`).
    pub fn streamhash_init(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        self.per_stream = 1;
        self.hashes = (0..s.streams.len())
            .map(|_| HashSlot::default())
            .collect();
        for i in 0..s.streams.len() {
            let hash = av_hash_alloc(&self.hash_name).map_err(|e| e.code())?;
            self.hashes[i].hash = Some(hash);
            av_hash_init(self.hash_mut(i)?);
        }
        Ok(())
    }

    /// `framehash_init(struct AVFormatContext *s)` (`hashenc.c`).
    ///
    /// Note: like upstream, this does NOT call `av_hash_init()`.
    pub fn framehash_init(&mut self) -> Result<(), i32> {
        self.per_stream = 0;
        self.hashes = vec![HashSlot::default()];
        let hash = av_hash_alloc(&self.hash_name).map_err(|e| e.code())?;
        self.hashes[0].hash = Some(hash);
        Ok(())
    }

    /// `hash_write_packet(struct AVFormatContext *s, AVPacket *pkt)`
    /// (`hashenc.c`, used by `hash` and `md5`).
    pub fn hash_write_packet(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        av_hash_update(self.hash_mut(0)?, pkt.data());
        Ok(())
    }

    /// `hash_print_extradata(struct AVFormatContext *s)` (`hashenc.c`).
    ///
    /// Always hashes into `hashes[0].hash` for every stream, exactly like the
    /// C code.
    pub fn hash_print_extradata(
        &mut self,
        s: &AVFormatContext,
        pb: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        for (i, st) in s.streams.iter().enumerate() {
            let par = &st.codecpar;
            if !par.extradata.is_empty() {
                let hash = self.hash_mut(0)?;
                av_hash_init(hash);
                av_hash_update(hash, &par.extradata);
                let hex = final_hex(hash, HASH_HEX_BUF_SIZE);
                write_str(
                    pb,
                    &format!("#extradata {i}, {:>31}, {hex}\n", par.extradata.len()),
                )?;
            }
        }
        Ok(())
    }

    /// `hash_print_sidedata(struct AVFormatContext *s, const
    /// AVPacketSideData *sd, int side_data_elems)` (`hashenc.c`).
    pub fn hash_print_sidedata(
        &mut self,
        pb: &mut dyn AvioWrite,
        sd: &[(i32, Vec<u8>)],
    ) -> Result<(), i32> {
        write_str(pb, &format!(", S={}", sd.len()))?;
        for (type_, data) in sd {
            {
                let hash = self.hash_mut(0)?;
                av_hash_init(hash);
                if cfg!(target_endian = "big") && *type_ == AV_PKT_DATA_PALETTE {
                    for j in (0..data.len()).step_by(4) {
                        let mut b = [0u8; 4];
                        let avail = (data.len() - j).min(4);
                        b[..avail].copy_from_slice(&data[j..j + avail]);
                        let value = u32::from_le_bytes(b);
                        av_hash_update(hash, &value.to_ne_bytes());
                    }
                } else if *type_ != AV_PKT_DATA_IAMF_MIX_GAIN_PARAM
                    && *type_ != AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM
                    && *type_ != AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM
                {
                    av_hash_update(hash, data);
                }
            }

            // snprintf(buf, sizeof(buf) - (AV_HASH_MAX_SIZE * 2 + 1),
            //          ", %8zu, ", sd[i].size);
            let mut buf = vec![0u8; HASH_LINE_BUF_SIZE];
            let prefix = format!(", {:>8}, ", data.len());
            let prefix_len = prefix.len().min(HASH_PREFIX_BUF_SIZE - 1);
            buf[..prefix_len].copy_from_slice(&prefix.as_bytes()[..prefix_len]);
            let len = CStr::byte_len(&buf);
            let hash = self.hash_mut(0)?;
            av_hash_final_hex(hash, &mut buf[len..], HASH_LINE_BUF_SIZE - len);
            let out_len = CStr::byte_len(&buf);
            write_str(pb, &String::from_utf8_lossy(&buf[..out_len]))?;
        }
        Ok(())
    }

    /// `hash_write_trailer(struct AVFormatContext *s)` (`hashenc.c`).
    pub fn hash_write_trailer(
        &mut self,
        s: &AVFormatContext,
        pb: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let num_hashes = if self.per_stream != 0 {
            s.streams.len()
        } else {
            1
        };
        for i in 0..num_hashes {
            let mut buf = vec![0u8; HASH_LINE_BUF_SIZE];
            let prefix = if self.per_stream != 0 {
                if self.format_version < 2 {
                    let st = &s.streams[i];
                    let name = av_hash_get_name(self.hash_slot_ref(i)?);
                    format!(
                        "{i},{},{}=",
                        get_media_type_char(st.codecpar.codec_type),
                        name
                    )
                } else {
                    format!("{i}, {:>11}, ", self.slot_mut(i)?.stream_size)
                }
            } else {
                format!("{}=", av_hash_get_name(self.hash_slot_ref(i)?))
            };
            // snprintf(buf, sizeof(buf) - 200, ...)
            let prefix_len = prefix.len().min(TRAILER_PREFIX_BUF_SIZE - 1);
            buf[..prefix_len].copy_from_slice(&prefix.as_bytes()[..prefix_len]);
            let len = CStr::byte_len(&buf);
            let hash = self.hash_mut(i)?;
            av_hash_final_hex(hash, &mut buf[len..], HASH_LINE_BUF_SIZE - len);
            let out_len = CStr::byte_len(&buf);
            write_str(pb, &String::from_utf8_lossy(&buf[..out_len]))?;

            if self.per_stream != 0 && self.format_version >= 2 {
                // st->codecpar->coded_side_data: not present in the local
                // AVCodecParameters (see module docs).
            }

            write_str(pb, "\n")?;
        }
        Ok(())
    }

    fn hash_slot_ref(&self, i: usize) -> Result<&AvHashContext, i32> {
        self.hashes
            .get(i)
            .and_then(|slot| slot.hash.as_deref())
            .ok_or(-22)
    }

    /// `streamhash_write_header(struct AVFormatContext *s)` (`hashenc.c`).
    pub fn streamhash_write_header(
        &mut self,
        s: &AVFormatContext,
        pb: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.format_version < 2 {
            return Ok(());
        }
        let name = av_hash_get_name(self.hash_slot_ref(0)?);
        write_str(
            pb,
            &format!(
                "#format: stream checksums\n#version: {}\n#hash: {name}\n",
                self.format_version
            ),
        )?;
        self.hash_print_extradata(s, pb)?;
        ff_framehash_write_header(s, pb)?;
        write_str(pb, "#stream#, size, hash\n")?;
        av_hash_init(self.hash_mut(0)?);
        Ok(())
    }

    /// `streamhash_write_packet(struct AVFormatContext *s, AVPacket *pkt)`
    /// (`hashenc.c`).
    pub fn streamhash_write_packet(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        let idx = pkt.stream_index;
        if idx < 0 || idx as usize >= self.hashes.len() {
            return Err(-22); // AVERROR(EINVAL): C would access out of bounds
        }
        let size = pkt.size();
        {
            let hash = self.hash_mut(idx as usize)?;
            av_hash_update(hash, pkt.data());
        }
        self.hashes[idx as usize].stream_size += size as i64;
        Ok(())
    }

    /// `framehash_write_header(struct AVFormatContext *s)` (`hashenc.c`).
    pub fn framehash_write_header(
        &mut self,
        s: &AVFormatContext,
        pb: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let name = av_hash_get_name(self.hash_slot_ref(0)?);
        write_str(
            pb,
            &format!(
                "#format: frame checksums\n#version: {}\n#hash: {name}\n",
                self.format_version
            ),
        )?;
        self.hash_print_extradata(s, pb)?;
        ff_framehash_write_header(s, pb)?;
        write_str(pb, "#stream#, dts,        pts, duration,     size, hash\n")?;
        Ok(())
    }

    /// `framehash_write_packet(struct AVFormatContext *s, AVPacket *pkt)`
    /// (`hashenc.c`).
    pub fn framehash_write_packet(
        &mut self,
        s: &AVFormatContext,
        pb: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let _ = s; // only used for priv_data in C
        {
            let hash = self.hash_mut(0)?;
            av_hash_init(hash);
            av_hash_update(hash, pkt.data());
        }

        let mut buf = vec![0u8; HASH_LINE_BUF_SIZE];
        // snprintf(buf, sizeof(buf) - (AV_HASH_MAX_SIZE * 2 + 1),
        //          "%d, %10"PRId64", %10"PRId64", %8"PRId64", %8d, ",
        //          pkt->stream_index, pkt->dts, pkt->pts, pkt->duration,
        //          pkt->size);
        let prefix = format!(
            "{}, {:>10}, {:>10}, {:>8}, {:>8}, ",
            pkt.stream_index,
            pkt.dts,
            pkt.pts,
            pkt.duration,
            pkt.size() as i32
        );
        let prefix_len = prefix.len().min(HASH_PREFIX_BUF_SIZE - 1);
        buf[..prefix_len].copy_from_slice(&prefix.as_bytes()[..prefix_len]);
        let len = CStr::byte_len(&buf);
        {
            let hash = self.hash_mut(0)?;
            av_hash_final_hex(hash, &mut buf[len..], HASH_LINE_BUF_SIZE - len);
        }
        let out_len = CStr::byte_len(&buf);
        write_str(pb, &String::from_utf8_lossy(&buf[..out_len]))?;

        if self.format_version > 1 && !pkt.side_data.is_empty() {
            self.hash_print_sidedata(pb, &pkt.side_data)?;
        }
        write_str(pb, "\n")?;
        Ok(())
    }
}

/// Minimal NUL-terminator search matching C `strlen` on the byte buffers used
/// by `hashenc.c`.
struct CStr;
impl CStr {
    fn byte_len(buf: &[u8]) -> usize {
        buf.iter().position(|&b| b == 0).unwrap_or(buf.len())
    }
}

fn write_str(pb: &mut dyn AvioWrite, s: &str) -> Result<(), i32> {
    pb.avio_write(s.as_bytes()).map(|_| ())
}

/// Finalize a hash into a hex string, mirroring `av_hash_final_hex` with a
/// caller-provided buffer size (includes the trailing NUL).
fn final_hex(hash: &mut AvHashContext, size: usize) -> String {
    let mut buf = vec![0u8; size];
    av_hash_final_hex(hash, &mut buf, size);
    let len = CStr::byte_len(&buf);
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

/// `get_media_type_char(enum AVMediaType type)` (`hashenc.c`).
#[must_use]
pub fn get_media_type_char(type_: i32) -> char {
    match type_ {
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO => 'v',
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO => 'a',
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_DATA => 'd',
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_SUBTITLE => 's',
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_ATTACHMENT => 't',
        _ => '?',
    }
}

/// The `hash`, `md5`, `streamhash`, `framehash` and `framemd5` muxers.
///
/// The variant is fixed at construction ([`HashMuxerKind`]); the muxer state
/// lives in [`HashMuxer::ctx`].
#[derive(Debug)]
pub struct HashMuxer {
    /// Which of the five muxers this is (selects init/header/packet paths).
    pub kind: HashMuxerKind,
    /// The C `HashContext` private data.
    pub ctx: HashContext,
    initialized: bool,
}

impl HashMuxer {
    /// Create a muxer of `kind` with the default options.
    #[must_use]
    pub fn new(kind: HashMuxerKind) -> Self {
        Self {
            kind,
            ctx: HashContext::new(kind),
            initialized: false,
        }
    }

    /// Run the C `FFOutputFormat.init` callback for this muxer kind.
    pub fn init(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        let ret = match self.kind {
            HashMuxerKind::Hash | HashMuxerKind::Md5 => self.ctx.hash_init(),
            HashMuxerKind::StreamHash => self.ctx.streamhash_init(s),
            HashMuxerKind::FrameHash | HashMuxerKind::FrameMd5 => self.ctx.framehash_init(),
        };
        if ret.is_ok() {
            self.initialized = true;
        }
        ret
    }

    /// `hash_free(struct AVFormatContext *s)`: drop every hash context and
    /// leave the muxer ready for a fresh `init`.
    pub fn deinit(&mut self) {
        for slot in &mut self.ctx.hashes {
            slot.hash = None;
            slot.stream_size = 0;
        }
        self.ctx.hashes.clear();
        self.initialized = false;
    }
}

impl OutputFormat for HashMuxer {
    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn long_name(&self) -> &'static str {
        self.kind.long_name()
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if !self.initialized {
            self.init(ctx)?;
        }
        match self.kind {
            HashMuxerKind::Hash | HashMuxerKind::Md5 => Ok(()),
            HashMuxerKind::StreamHash => self.ctx.streamhash_write_header(ctx, io),
            HashMuxerKind::FrameHash | HashMuxerKind::FrameMd5 => {
                self.ctx.framehash_write_header(ctx, io)
            }
        }
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        match self.kind {
            HashMuxerKind::Hash | HashMuxerKind::Md5 => self.ctx.hash_write_packet(pkt),
            HashMuxerKind::StreamHash => self.ctx.streamhash_write_packet(pkt),
            HashMuxerKind::FrameHash | HashMuxerKind::FrameMd5 => {
                self.ctx.framehash_write_packet(ctx, io, pkt)
            }
        }
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        match self.kind {
            HashMuxerKind::Hash | HashMuxerKind::Md5 | HashMuxerKind::StreamHash => {
                self.ctx.hash_write_trailer(ctx, io)
            }
            // ff_framehash_muxer / ff_framemd5_muxer have no write_trailer.
            HashMuxerKind::FrameHash | HashMuxerKind::FrameMd5 => Ok(()),
        }
    }
}
