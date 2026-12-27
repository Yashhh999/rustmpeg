//! Vividas VIV demuxer - port of `libavformat/vividas.c` (`ff_vividas_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! The container is obfuscated with a 32-bit XOR stream cipher.  The key is
//! recovered from a 187-byte `keybuffer` by `decode_key()` (one bit per
//! `keybits[i]` position).  Every multi-byte integer in the *plaintext* is
//! little endian; the length fields are big-endian 7-bit varints.
//!
//! File layout:
//!
//! ```text
//! "vividas03"                      probe magic (9 bytes)
//! varlen(header_len)               header_end = 9 + header_len
//! u8  num_tracks                   must be 1
//! u8  v ; v bytes skipped
//! 187 bytes keybuffer              key = decode_key(keybuffer)
//! u32 skipped
//! header blocks (until header_end):
//!   varlen(block_len) u8 block_type [block_len-... payload]
//!   block_type 22 carries a second keybuffer + u32 b22_size
//! vblock track_header              (XOR stream, align 0)
//! vblock track_index               (same stream, align = track_header size)
//! SB blocks (each XOR stream restarts at sb_key):
//!   'S' 'B' varlen(n) u8 junk varlen(first_packet)
//!   n_packets x (varlen(entry_size) u8 flag)
//!   varlen trailer u8 trailer
//!   entry data: flag 0 = varlen(v_size) varlen(?) video [audio subpacket
//!               descriptors varlen(start) varlen(pcm_bytes) ...] audio data
//!               flag != 0 = varlen(v_size) video
//! ```
//!
//! `decode_block()` is the cipher: a keystream of 32-bit words
//! `w_i = key_ptr + i*key` (wrapping) XORed with the data, with an `align`
//! parameter that unwinds one word so the stream stays byte-continuous across
//! vblocks.  `track_header()` creates one VP6 video stream (time base from
//! `frame_time`/`time_base`) and `num_audio` Vorbis audio streams; the audio
//! extradata is rebuilt in the xiph-laced Vorbis format.  `track_index()`
//! records the SB block table.  `read_packet()` emits video packets with
//! `pts = packet_offset + entry`, keyframe flag from `data[0] & 0x80`, and
//! interleaves the audio subpackets of each flag-0 entry (pts rescaled from
//! the running PCM sample counter).
//!
//! There is no VIV muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! cipher logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::utils::av_xiphlacing;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{probe_score, AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    av_rescale_q, pkt_flag,
};

use crate::avio_ext::{avio_r8, avio_rl32, avio_skip};
use crate::pcm::av_get_packet;

/// `MAX_AUDIO_SUBPACKETS`.
const MAX_AUDIO_SUBPACKETS: usize = 100;

/// `VIV_SB_block`.
#[derive(Debug, Clone, Copy, Default)]
struct SbBlock {
    size: i32,
    n_packets: i32,
    byte_offset: i64,
    packet_offset: i64,
}

/// `VIV_SB_entry`.
#[derive(Debug, Clone, Copy, Default)]
struct SbEntry {
    size: i32,
    flag: i32,
}

/// `VIV_AudioSubpacket`.
#[derive(Debug, Clone, Copy, Default)]
struct AudioSubpacket {
    start: i32,
    pcm_bytes: i32,
}

/// `keybits[32]` — bit positions sampled from the 187-byte keybuffer.
const KEYBITS: [usize; 32] = [
    20, 52, 111, 10, 27, 71, 142, 53, 82, 138, 1, 78, 86, 121, 183, 85, 105, 152, 39, 140, 172, 11,
    64, 144, 155, 6, 71, 163, 186, 49, 126, 43,
];

/// `decode_key()`: recover the 32-bit XOR key from the 187-byte keybuffer.
fn decode_key(buf: &[u8]) -> u32 {
    let mut key: u32 = 0;
    for (i, &p) in KEYBITS.iter().enumerate() {
        key |= ((u32::from(buf[p]) >> ((i * 5 + 3) & 7)) & 1) << i;
    }
    key
}

/// `put_v()`: write the varlen prefix of `v` (every 7-bit group except the
/// lowest, each with the continuation bit set).  The lowest group is written
/// by the caller.
fn put_v(p: &mut [u8], v: u32) {
    let mut i = 0usize;
    if v >> 28 != 0 {
        p[i] = ((v >> 28) & 0x7f) as u8 | 0x80;
        i += 1;
    }
    if v >> 21 != 0 {
        p[i] = ((v >> 21) & 0x7f) as u8 | 0x80;
        i += 1;
    }
    if v >> 14 != 0 {
        p[i] = ((v >> 14) & 0x7f) as u8 | 0x80;
        i += 1;
    }
    if v >> 7 != 0 {
        p[i] = ((v >> 7) & 0x7f) as u8 | 0x80;
        i += 1;
    }
    let _ = i;
}

/// `recover_key()`: guess the key from a known-plaintext `'S' 'B'` + varlen
/// sample (only exact when `expected_size % 128 == 0`, as upstream).
fn recover_key(sample: &[u8], expected_size: u32) -> u32 {
    let mut plaintext = [0u8; 8];
    plaintext[0] = b'S';
    plaintext[1] = b'B';
    put_v(&mut plaintext[2..], expected_size);
    u32::from_le_bytes(sample[..4].try_into().unwrap())
        ^ u32::from_le_bytes(plaintext[..4].try_into().unwrap())
}

/// `xor_block()`: XOR `size` bytes (a multiple of 4) with the keystream
/// `key_ptr, key_ptr+key, ...`, advancing `*key_ptr`.  In-place.
fn xor_block(buf: &mut [u8], size: usize, key: u32, key_ptr: &mut u32) {
    let mut k = *key_ptr;
    let n = size >> 2;
    for i in 0..n {
        let w = u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap()) ^ k;
        buf[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        k = k.wrapping_add(key);
    }
    *key_ptr = k;
}

/// `decode_block()`: decrypt `size` bytes of `buf` in place.  XOR is
/// symmetric, so this also *encodes* (used by the fixture generator).
/// `align` unwinds one keystream word so the stream stays byte-continuous.
fn decode_block(buf: &mut [u8], size: usize, key: u32, key_ptr: &mut u32, align: i32) {
    if size == 0 {
        return;
    }
    let align = (align & 3) as usize;
    let mut a2 = (4 - align) & 3;
    let mut s = size;
    if align != 0 {
        let mut tmpkey = key_ptr.wrapping_sub(key);
        if a2 > s {
            a2 = s;
            // avpriv_request_sample(NULL, "tiny aligned block")
        }
        let mut tmp = [0u8; 4];
        tmp[align..align + a2].copy_from_slice(&buf[..a2]);
        xor_block(&mut tmp, 4, key, &mut tmpkey);
        buf[..a2].copy_from_slice(&tmp[align..align + a2]);
        s -= a2;
    }
    if s >= 4 {
        let n = s & !3;
        xor_block(&mut buf[a2..a2 + n], n, key, key_ptr);
        s &= 3;
    }
    if s != 0 {
        let size2 = size - s;
        let mut tmp = [0u8; 4];
        tmp[..s].copy_from_slice(&buf[size2..size2 + s]);
        xor_block(&mut tmp, 4, key, key_ptr);
        buf[size2..size2 + s].copy_from_slice(&tmp[..s]);
    }
}

/// `get_v()`: read a big-endian 7-bit varint from `p[..len]` with the
/// `UINT_MAX / 128 - *p` overflow guard (returns the partial value).
fn get_v(p: &[u8], len: usize) -> u32 {
    let mut v: u32 = 0;
    let mut i = 0usize;
    loop {
        if i >= len || v >= u32::MAX / 128 - u32::from(p[i]) {
            return v;
        }
        v <<= 7;
        v = v.wrapping_add(u32::from(p[i]) & 0x7f);
        let cont = p[i] & 0x80;
        i += 1;
        if cont == 0 {
            break;
        }
    }
    v
}

/// `avio_read` into a fully-filled buffer: returns the number of bytes read
/// (short at EOF, errors propagate).
fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ffio_read_size()` (aviobuf.c): fill or `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    if read_exact(io, buf)? == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ffio_read_varlen()` (aviobuf.c) on a generic `AvioRead`.
fn ffio_read_varlen(io: &mut dyn AvioRead) -> u64 {
    let mut val: u64 = 0;
    loop {
        let tmp = avio_r8(io);
        val = val.wrapping_shl(7).wrapping_add(u64::from(tmp & 127));
        if tmp & 128 == 0 {
            break;
        }
    }
    val
}

/// Buffer-backed `AVIOContext` analogue with C's sticky `eof_reached` flag:
/// `avio_feof` is false until a read actually returns short/EOF (the local
/// `MemoryIo::avio_eof` instead reports `pos >= size`, which would return EOF
/// one iteration early at an exact end of file).  A successful seek clears
/// the flag, like `avio_seek`.
struct MemIo {
    io: MemoryIo,
    eof: bool,
}

impl std::fmt::Debug for MemIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemIo")
            .field("len", &self.io.as_bytes().len())
            .field("eof", &self.eof)
            .finish()
    }
}

impl MemIo {
    fn new(data: Vec<u8>) -> Self {
        Self {
            io: MemoryIo::from_slice(&data),
            eof: false,
        }
    }

    fn from_slice(data: &[u8]) -> Self {
        Self {
            io: MemoryIo::from_slice(data),
            eof: false,
        }
    }

    /// `avio_read` with the `eof_reached` latch.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let n = self.io.avio_read(buf)?;
        if n < buf.len() {
            self.eof = true;
        }
        Ok(n)
    }

    /// `avio_r8`: 0 at EOF/error.
    fn r8(&mut self) -> u32 {
        let mut b = [0u8; 1];
        match self.read(&mut b) {
            Ok(1) => u32::from(b[0]),
            _ => 0,
        }
    }

    /// `avio_rl16`.
    fn rl16(&mut self) -> u32 {
        let lo = self.r8();
        let hi = self.r8();
        lo | (hi << 8)
    }

    /// `avio_rl32`.
    fn rl32(&mut self) -> u32 {
        let lo = self.rl16();
        let hi = self.rl16();
        lo | (hi << 16)
    }

    /// `ffio_read_varlen`.
    fn varlen(&mut self) -> u64 {
        let mut val: u64 = 0;
        loop {
            let tmp = self.r8();
            val = val.wrapping_shl(7).wrapping_add(u64::from(tmp & 127));
            if tmp & 128 == 0 {
                break;
            }
        }
        val
    }

    /// `avio_tell`.
    fn tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    /// `avio_seek` (clears the EOF latch on success).
    fn seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let r = self.io.avio_seek(offset, whence);
        if r.is_ok() {
            self.eof = false;
        }
        r
    }

    /// `avio_feof`.
    fn feof(&self) -> bool {
        self.eof
    }
}

impl AvioRead for MemIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.read(buf)
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        self.seek(offset, whence)
    }

    fn avio_tell(&mut self) -> i64 {
        self.tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        self.eof
    }
}

/// `read_vblock()`: read + decrypt one vblock.  Returns the full plaintext
/// (varlen size prefix included) or `AVERROR_INVALIDDATA`.
fn read_vblock(
    io: &mut dyn AvioRead,
    key: u32,
    k2: &mut u32,
    align: i32,
) -> Result<Vec<u8>, i32> {
    let mut tmp = [0u8; 4];
    if read_exact(io, &mut tmp)? != 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    decode_block(&mut tmp, 4, key, k2, align);
    let n = get_v(&tmp, 4);
    if n < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let n = n as usize;
    let mut buf = vec![0u8; n];
    buf[..4].copy_from_slice(&tmp);
    let rest = n - 4;
    if read_exact(io, &mut buf[4..])? != rest {
        return Err(AVERROR_INVALIDDATA);
    }
    decode_block(&mut buf[4..], rest, key, k2, align);
    Ok(buf)
}

/// `read_sb_block()`: read + decrypt one SB block (with the `recover_key`
/// fallback).  Returns the full plaintext (`'S' 'B'` header included).
fn read_sb_block(
    io: &mut dyn AvioRead,
    key: &mut u32,
    expected_size: u32,
) -> Result<Vec<u8>, i32> {
    let mut ibuf = [0u8; 8];
    if read_exact(io, &mut ibuf)? < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut sbuf = [0u8; 8];
    sbuf.copy_from_slice(&ibuf);
    let mut k2 = *key;
    decode_block(&mut sbuf, 8, *key, &mut k2, 0);
    let mut n = get_v(&sbuf[2..], 6);
    if sbuf[0] != b'S' || sbuf[1] != b'B' || (expected_size > 0 && n != expected_size) {
        let tmpkey = recover_key(&ibuf, expected_size);
        k2 = tmpkey;
        sbuf.copy_from_slice(&ibuf);
        decode_block(&mut sbuf, 8, tmpkey, &mut k2, 0);
        n = get_v(&sbuf[2..], 6);
        if sbuf[0] != b'S' || sbuf[1] != b'B' || expected_size != n {
            return Err(AVERROR_INVALIDDATA);
        }
        *key = tmpkey;
    }
    if n < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let n = n as usize;
    let mut buf = vec![0u8; n];
    buf[..8].copy_from_slice(&sbuf);
    let rest = n - 8;
    if read_exact(io, &mut buf[8..])? != rest {
        return Err(AVERROR_INVALIDDATA);
    }
    decode_block(&mut buf[8..], rest, *key, &mut k2, 0);
    Ok(buf)
}

/// `track_header()`: parse the track header vblock, creating the video and
/// audio streams.
fn track_header(
    viv: &mut VividasDemuxer,
    ctx: &mut AVFormatContext,
    buf: &[u8],
    _size: usize,
) -> Result<(), i32> {
    let mut pb = MemIo::from_slice(buf);
    let _ = pb.varlen(); // track_header_len
    let _ = pb.r8(); // '1'

    let val_1 = pb.varlen();
    for _i in 0..val_1 {
        let c = pb.r8();
        if pb.feof() {
            return Err(AVERROR_EOF);
        }
        for _j in 0..c {
            if pb.feof() {
                return Err(AVERROR_EOF);
            }
            let _ = pb.r8(); // val_3
            let _ = pb.r8(); // val_4
        }
    }

    let _ = pb.r8(); // num_streams

    let mut off = pb.tell();
    off += pb.varlen() as i64; // val_5

    let _ = pb.r8(); // '2'
    let num_video = pb.r8();

    pb.seek(off, 0)?;
    if num_video != 1 {
        // av_log(s, AV_LOG_ERROR, "number of video tracks %d is not 1\n", ...)
        return Err(AVERROR_PATCHWELCOME);
    }

    for i in 0..num_video {
        let st = ctx.new_stream();
        st.id = i as i32;

        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_VP6;

        let mut off = pb.tell();
        off += pb.varlen() as i64;
        let _ = pb.r8(); // '3'
        let _ = pb.r8(); // val_7
        let num = pb.rl32(); // frame_time
        let den = pb.rl32(); // time_base
        avpriv_set_pts_info(st, 64, num, den);
        st.nb_frames = i64::from(pb.rl32()); // n frames
        st.codecpar.width = pb.rl16() as i32; // width
        st.codecpar.height = pb.rl16() as i32; // height
        let _ = pb.r8(); // val_8
        let _ = pb.rl32(); // val_9

        pb.seek(off, 0)?;
    }

    let mut off = pb.tell();
    off += pb.varlen() as i64; // val_10
    let _ = pb.r8(); // '4'
    viv.num_audio = pb.r8() as i32;
    pb.seek(off, 0)?;

    if viv.num_audio != 1 {
        // av_log(s, AV_LOG_WARNING, "number of audio tracks %d is not 1\n", ...)
    }

    for i in 0..viv.num_audio {
        let st = ctx.new_stream();
        st.id = num_video as i32 + i;

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_VORBIS;

        let mut off = pb.tell();
        off += pb.varlen() as i64; // length
        let _ = pb.r8(); // '5'
        let _ = pb.r8(); // codec_id
        let _ = pb.rl16(); // codec_subid
        st.codecpar.ch_layout.nb_channels = pb.rl16() as i32; // channels
        st.codecpar.sample_rate = pb.rl32() as i32; // sample_rate
        if st.codecpar.sample_rate <= 0 || st.codecpar.ch_layout.nb_channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        pb.seek(10, 1)?; // data_1
        let q = pb.r8();
        pb.seek(q as i64, 1)?; // data_2
        let _ = pb.r8(); // zeropad

        if pb.tell() < off {
            let mut xd_size: i32 = 1;
            let mut data_len = [0i32; 256];
            let mut offset: usize = 1;
            let _ = pb.varlen(); // val_13
            let _ = pb.r8(); // '19'
            let _ = pb.varlen(); // len_3
            let num_data = pb.r8();
            for j in 0..num_data as usize {
                let len = pb.varlen() as i64;
                if len < 0 || len > i32::MAX as i64 / 2 - i64::from(xd_size) {
                    return Err(AVERROR_INVALIDDATA);
                }
                data_len[j] = len as i32;
                xd_size += data_len[j] + 1 + data_len[j] / 255;
            }

            // ff_alloc_extradata(st->codecpar, xd_size)
            let mut extradata = vec![0u8; xd_size as usize];
            extradata[0] = 2;

            if num_data > 0 {
                for j in 0..(num_data as usize - 1) {
                    let delta =
                        av_xiphlacing(&mut extradata[offset..], data_len[j] as u32) as usize;
                    debug_assert!(delta <= extradata.len() - offset);
                    offset += delta;
                }
            }

            for j in 0..num_data as usize {
                let want = data_len[j] as usize;
                let got = match pb.read(&mut extradata[offset..offset + want]) {
                    Ok(n) => n,
                    Err(_) => 0,
                };
                if got < want {
                    // extradata_size = 0; av_freep(&extradata)
                    extradata.clear();
                    break;
                }
                debug_assert!(want <= extradata.len() - offset);
                offset += want;
            }

            if offset < extradata.len() {
                extradata.truncate(offset);
            }
            st.codecpar.extradata = extradata;
        }
    }

    Ok(())
}

/// `track_index()`: parse the track index vblock into the SB block table.
fn track_index(
    viv: &mut VividasDemuxer,
    io: &dyn AvioRead,
    buf: &[u8],
    size: usize,
) -> Result<(), i32> {
    let mut pb = MemIo::from_slice(buf);
    let _ = pb.varlen(); // track_index_len
    let _ = pb.r8(); // 'c'
    let n_sb_blocks_tmp = pb.varlen();
    if n_sb_blocks_tmp > size as u64 / 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let n_sb_blocks = n_sb_blocks_tmp as usize;
    let mut sb_blocks: Vec<SbBlock> = Vec::with_capacity(n_sb_blocks);

    let mut off: i64 = 0;
    let mut poff: i64 = 0;

    for _i in 0..n_sb_blocks {
        let size_tmp = pb.varlen();
        let n_packets_tmp = pb.varlen();

        if size_tmp > i32::MAX as u64 || n_packets_tmp > i32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }

        sb_blocks.push(SbBlock {
            byte_offset: off,
            packet_offset: poff,
            size: size_tmp as i32,
            n_packets: n_packets_tmp as i32,
        });

        off += i64::from(size_tmp as i32);
        poff += i64::from(n_packets_tmp as i32);
    }

    let filesize = io.avio_size();
    if filesize > 0 && poff > filesize {
        return Err(AVERROR_INVALIDDATA);
    }

    viv.sb_blocks = sb_blocks;
    viv.n_sb_blocks = n_sb_blocks as i32;
    Ok(())
}

/// `load_sb_block()`: read + decrypt the current SB block and parse its entry
/// table.
fn load_sb_block(
    viv: &mut VividasDemuxer,
    io: &mut dyn AvioRead,
    expected_size: u32,
) -> Result<(), i32> {
    let buf = read_sb_block(io, &mut viv.sb_key, expected_size)?;
    let size = buf.len() as i32;
    let mut pb = MemIo::new(buf);

    let _ = pb.r8(); // 'S'
    let _ = pb.r8(); // 'B'
    let _ = pb.varlen(); // size
    let _ = pb.r8(); // junk
    let _ = pb.varlen(); // first packet

    let n_sb_entries = viv.sb_blocks[viv.current_sb as usize].n_packets;

    // Each entry takes at least two bytes of the block.
    if n_sb_entries > size / 2 {
        viv.n_sb_entries = 0;
        viv.sb_pb = Some(pb);
        return Ok(());
    }
    viv.n_sb_entries = n_sb_entries;
    viv.sb_entries.clear();
    for _i in 0..n_sb_entries {
        let size = pb.varlen() as i32;
        let flag = pb.r8() as i32;
        viv.sb_entries.push(SbEntry { size, flag });
    }

    let _ = pb.varlen();
    let _ = pb.r8();

    viv.current_sb_entry = 0;
    viv.sb_pb = Some(pb);
    Ok(())
}

/// Vividas VIV demuxer (`VividasDemuxContext`).
#[derive(Debug)]
pub struct VividasDemuxer {
    n_sb_blocks: i32,
    sb_blocks: Vec<SbBlock>,
    num_audio: i32,
    sb_key: u32,
    sb_offset: i64,
    current_sb: i32,
    current_sb_entry: i32,
    sb_pb: Option<MemIo>,
    n_sb_entries: i32,
    sb_entries: Vec<SbEntry>,
    n_audio_subpackets: i32,
    current_audio_subpacket: i32,
    audio_sample: i64,
    audio_subpackets: [AudioSubpacket; MAX_AUDIO_SUBPACKETS],
}

impl Default for VividasDemuxer {
    fn default() -> Self {
        Self {
            n_sb_blocks: 0,
            sb_blocks: Vec::new(),
            num_audio: 0,
            sb_key: 0,
            sb_offset: 0,
            current_sb: 0,
            current_sb_entry: 0,
            sb_pb: None,
            n_sb_entries: 0,
            sb_entries: Vec::new(),
            n_audio_subpackets: 0,
            current_audio_subpacket: 0,
            audio_sample: 0,
            audio_subpackets: std::array::from_fn(|_| AudioSubpacket::default()),
        }
    }
}

impl VividasDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `viv_probe`: "vividas03" magic, full score.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.starts_with(b"vividas03") {
        probe_score::MAX
    } else {
        0
    }
}

impl InputFormat for VividasDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vividas"
    }

    fn long_name(&self) -> &'static str {
        "Vividas VIV"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 9);

        let mut header_end = io.avio_tell();

        header_end += ffio_read_varlen(io) as i64;

        let num_tracks = avio_r8(io);

        if num_tracks != 1 {
            // av_log(s, AV_LOG_ERROR, "number of tracks %d is not 1\n", ...)
            return Err(-22); // AVERROR(EINVAL)
        }

        let v = avio_r8(io);
        let _ = io.avio_seek(i64::from(v), 1);

        let mut keybuffer = [0u8; 187];
        ffio_read_size(io, &mut keybuffer)?;
        let key = decode_key(&keybuffer);
        self.sb_key = key;

        let _ = avio_rl32(io);

        let mut b22_size: u32 = 0;
        let mut b22_key: u32 = 0;

        loop {
            let here = io.avio_tell();
            if here >= header_end {
                break;
            }

            let block_len = ffio_read_varlen(io) as i32;
            if io.avio_eof() || block_len <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            let block_type = avio_r8(io);

            if block_type == 22 {
                ffio_read_size(io, &mut keybuffer)?;
                b22_key = decode_key(&keybuffer);
                b22_size = avio_rl32(io);
            }

            let _ = io.avio_seek(here + i64::from(block_len), 0);
        }

        let mut k2;
        if b22_size != 0 {
            k2 = b22_key;
            let _ = read_vblock(io, b22_key, &mut k2, 0)?;
        }

        k2 = key;
        let buf = read_vblock(io, key, &mut k2, 0)?;
        let v = buf.len();
        track_header(self, ctx, &buf, v)?;

        let buf = read_vblock(io, key, &mut k2, v as i32)?;
        let v = buf.len();
        track_index(self, io, &buf, v)?;

        self.sb_offset = io.avio_tell();
        if self.n_sb_blocks > 0 {
            self.current_sb = 0;
            let expected = self.sb_blocks[0].size as u32;
            load_sb_block(self, io, expected)?;
        } else {
            self.current_sb = -1;
        }

        ctx.format_name = "vividas".to_string();
        ctx.format_long_name = "Vividas VIV".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        {
            let sb_pb = match self.sb_pb.as_mut() {
                Some(p) => p,
                None => return Err(AVERROR_INVALIDDATA),
            };
            if sb_pb.feof() {
                return Err(AVERROR_EOF);
            }
        }

        if self.current_audio_subpacket < self.n_audio_subpackets {
            let sb_pb = match self.sb_pb.as_mut() {
                Some(p) => p,
                None => return Err(AVERROR_INVALIDDATA),
            };
            let idx = self.current_audio_subpacket as usize;
            let size = self.audio_subpackets[idx + 1].start - self.audio_subpackets[idx].start;

            let mut pkt = av_get_packet(sb_pb, size)?;
            pkt.pos += self.sb_offset + self.sb_blocks[self.current_sb as usize].byte_offset;

            pkt.stream_index = 1;
            let (sample_rate, nb_channels, time_base) = {
                let astream = &ctx.streams[1];
                (
                    astream.codecpar.sample_rate,
                    astream.codecpar.ch_layout.nb_channels,
                    astream.time_base,
                )
            };

            pkt.pts = av_rescale_q(self.audio_sample, AVRational::new(1, sample_rate), time_base);
            self.audio_sample +=
                i64::from(self.audio_subpackets[idx].pcm_bytes) / 2 / i64::from(nb_channels);
            pkt.flags |= pkt_flag::KEY;
            self.current_audio_subpacket += 1;
            return Ok(pkt);
        }

        if self.current_sb_entry >= self.n_sb_entries {
            if self.current_sb + 1 >= self.n_sb_blocks {
                return Err(AVERROR_INVALIDDATA);
            }
            self.current_sb += 1;

            load_sb_block(self, io, 0)?;
            self.current_sb_entry = 0;
        }

        let sb_pb = match self.sb_pb.as_mut() {
            Some(p) => p,
            None => return Err(AVERROR_INVALIDDATA),
        };
        let mut off = sb_pb.tell();

        if self.current_sb_entry >= self.n_sb_entries {
            return Err(AVERROR_INVALIDDATA);
        }

        off += i64::from(self.sb_entries[self.current_sb_entry as usize].size);

        let flag = self.sb_entries[self.current_sb_entry as usize].flag;
        if flag == 0 {
            let v_size = sb_pb.varlen();
            let mut last: i32 = 0;

            if self.num_audio == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            let _ = sb_pb.varlen();
            if v_size > i32::MAX as u64 || v_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pkt = av_get_packet(sb_pb, v_size as i32)?;
            pkt.pos += self.sb_offset + self.sb_blocks[self.current_sb as usize].byte_offset;

            pkt.pts = self.sb_blocks[self.current_sb as usize].packet_offset
                + i64::from(self.current_sb_entry);
            pkt.flags |= if pkt.data().first().copied().unwrap_or(0) & 0x80 != 0 {
                0
            } else {
                pkt_flag::KEY
            };
            pkt.stream_index = 0;

            for i in 0..MAX_AUDIO_SUBPACKETS - 1 {
                let start = sb_pb.varlen() as i32;
                let pcm_bytes = sb_pb.varlen() as i32;

                if i > 0 && start == 0 {
                    break;
                }
                if start < last {
                    return Err(AVERROR_INVALIDDATA);
                }

                self.n_audio_subpackets = i as i32 + 1;
                last = start;
                self.audio_subpackets[i] = AudioSubpacket { start, pcm_bytes };
            }
            let last_start = off - sb_pb.tell();
            self.audio_subpackets[self.n_audio_subpackets as usize].start = last_start as i32;
            if last_start < i64::from(last) {
                self.n_audio_subpackets = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            self.current_audio_subpacket = 0;

            self.current_sb_entry += 1;
            return Ok(pkt);
        }

        let v_size = sb_pb.varlen();

        if v_size > i32::MAX as u64 || v_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pkt = av_get_packet(sb_pb, v_size as i32)?;
        pkt.pos += self.sb_offset + self.sb_blocks[self.current_sb as usize].byte_offset;
        pkt.pts = self.sb_blocks[self.current_sb as usize].packet_offset
            + i64::from(self.current_sb_entry);
        pkt.flags |= if pkt.data().first().copied().unwrap_or(0) & 0x80 != 0 {
            0
        } else {
            pkt_flag::KEY
        };
        pkt.stream_index = 0;

        self.current_sb_entry += 1;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // viv_read_seek takes a stream_index; the local trait has none, so
        // this always behaves like a video (stream 0) seek and ignores flags.
        let frame = ts;

        for i in 0..self.n_sb_blocks {
            let b = self.sb_blocks[i as usize];
            if frame >= b.packet_offset && frame < b.packet_offset + i64::from(b.n_packets) {
                self.current_sb = i;
                let _ = io.avio_seek(self.sb_offset + b.byte_offset, 0);
                load_sb_block(self, io, 0)?;
                if self.num_audio != 0 {
                    let par = &ctx.streams[1].codecpar;
                    // flush audio packet queue
                    self.current_audio_subpacket = 0;
                    self.n_audio_subpackets = 0;
                    // most problematic part: guess audio offset
                    self.audio_sample = av_rescale_q(
                        b.packet_offset,
                        AVRational::new(par.sample_rate, 1),
                        ctx.streams[0].time_base.inv_q(),
                    );
                    // hand-tuned 1.s a/v offset
                    self.audio_sample += i64::from(par.sample_rate);
                }
                self.current_sb_entry = 0;
                return Ok(());
            }
        }
        // C returns 0 ("not found"); the Result trait has no such state.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_checks_magic() {
        assert_eq!(probe_bytes(b"vividas03rest"), probe_score::MAX);
        assert_eq!(probe_bytes(b"vividas02"), 0);
        assert_eq!(probe_bytes(b"viv"), 0);
        assert_eq!(probe_bytes(b""), 0);
    }

    #[test]
    fn decode_key_known_buffer() {
        // keybuffer[i] = i gives a fixed key; hard-coded from the generator.
        let buf: Vec<u8> = (0..187).map(|i| i as u8).collect();
        assert_eq!(decode_key(&buf), 0x711d_e844);
    }

    #[test]
    fn get_v_roundtrip() {
        let cases: [(u32, &[u8]); 5] = [
            (0, &[0x00]),
            (127, &[0x7f]),
            (128, &[0x81, 0x00]),
            (300, &[0x82, 0x2c]),
            (0x1234, &[0xa4, 0x34]),
        ];
        for (v, enc) in cases {
            assert_eq!(get_v(enc, enc.len()), v, "get_v({enc:?})");
        }
        // overflow guard: `v >= UINT_MAX/128 - *p` returns the partial value
        // (0x0FFFFFFF after four 0xff bytes; the fifth byte is not consumed).
        assert_eq!(get_v(&[0xff, 0xff, 0xff, 0xff, 0x7f], 5), 0x0fff_ffff);
    }

    #[test]
    fn put_v_writes_all_but_lowest_group() {
        // 0x1234 = groups [0x24, 0x34]; put_v writes only the high group.
        let mut p = [0u8; 5];
        put_v(&mut p, 0x1234);
        assert_eq!(&p[..1], &[0xa4]);
        let mut p = [0u8; 5];
        put_v(&mut p, 100);
        assert_eq!(&p[..1], &[0x00]);
        // 0x123456: groups [0x48, 0x68, 0x56] -> [0xc8, 0xe8]
        let mut p = [0u8; 5];
        put_v(&mut p, 0x12_3456);
        assert_eq!(&p[..2], &[0xc8, 0xe8]);
    }

    #[test]
    fn xor_block_keystream() {
        let mut buf = [0u8; 8];
        let mut kp: u32 = 0x1122_3344;
        xor_block(&mut buf, 8, 0x0102_0304, &mut kp);
        assert_eq!(u32::from_le_bytes(buf[..4].try_into().unwrap()), 0x1122_3344);
        assert_eq!(u32::from_le_bytes(buf[4..].try_into().unwrap()), 0x1224_3648);
        assert_eq!(kp, 0x1326_394c);
    }

    #[test]
    fn decode_block_roundtrip_align() {
        // decode_block is symmetric: encoding then decoding restores the input.
        let key: u32 = 0x711d_e844;
        for align in 0..4i32 {
            for size in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17] {
                let plain: Vec<u8> = (0..size).map(|i| (i * 37 + 11) as u8).collect();
                let mut enc = plain.clone();
                let mut kp = key;
                decode_block(&mut enc, size, key, &mut kp, align);
                let mut dec = enc.clone();
                let mut kp2 = key;
                decode_block(&mut dec, size, key, &mut kp2, align);
                assert_eq!(dec, plain, "align={align} size={size}");
                assert_eq!(kp, kp2);
            }
        }
    }

    #[test]
    fn memio_eof_is_sticky() {
        let mut m = MemIo::from_slice(b"abc");
        assert!(!m.feof());
        let mut b = [0u8; 3];
        assert_eq!(m.read(&mut b).unwrap(), 3);
        // exact end: no EOF yet (C eof_reached only after a read attempt)
        assert!(!m.feof());
        let mut b = [0u8; 1];
        assert_eq!(m.read(&mut b).unwrap(), 0);
        assert!(m.feof());
        // seek clears it
        m.seek(0, 0).unwrap();
        assert!(!m.feof());
    }
}
