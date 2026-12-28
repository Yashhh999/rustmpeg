//! Raw H.263 video demuxer — literal port of `libavformat/h263dec.c`
//! (`ff_h263_demuxer`), FFmpeg release/9.1 (commit `08fe207`).
//!
//! Upstream wires a raw-video demuxer (`FF_DEF_RAWVIDEO_DEMUXER`):
//! - probe: `h263_probe` scans for H.263 picture start codes (PSC) and
//!   GOB start codes (GSC), validating the temporal-reference / source-format
//!   / GOB-number sequences
//! - read_header: `ff_raw_video_read_header` (video stream,
//!   `AV_CODEC_ID_H263`, `need_parsing = AVSTREAM_PARSE_FULL_RAW`, default
//!   framerate 25/1, `avpriv_set_pts_info(st, 64, 1, 1200000)`)
//! - read_packet: `ff_raw_read_partial_packet` (1024-byte chunks)
//! - flags: `AVFMT_GENERIC_INDEX | AVFMT_NOTIMESTAMPS`, no extensions,
//!   `raw_codec_id = AV_CODEC_ID_H263`,
//!   `priv_data_size = sizeof(FFRawVideoDemuxerContext)` (40).
//!
//! # Traps
//!
//! * `h263_probe` keeps a 64-bit shift register `code` initialised to
//!   `(uint64_t)-1` and updated with `code = (code << 8) + p->buf[i]`
//!   (unsigned wrap).  Because of the `-1` seed the top bits stay 1 for the
//!   first iterations, so a PSC at the very start of the buffer is only
//!   detected once `i >= 5`; the register never reads past `buf_size`
//!   (the `AVPROBE_PADDING_SIZE` guarantee is not needed here).
//! * The PSC test `(code & 0xfffffc000000) == 0x80000000` is the 22-bit
//!   window `code[47..26]` equal to the H.263 PSC value `0x20`
//!   (16 zero bits, a 1, then 5 zero bits).  `tr` is the next 8 bits
//!   (`code[25..18]`), `src_fmt` the next 3 (`code[12..10]`, PTYPE bits
//!   5..7).  The GSC test `(code & 0xffff80000000) == 0x80000000` is the
//!   17-bit window `code[47..31]` equal to 1 (16 zero bits + 1); it is an
//!   `else if`, so a PSC never also counts as a GSC.  `gn` is the next
//!   5 bits (`code[30..26]`).
//! * `res_change++` happens *before* the `tr == last_tr` and the
//!   I-frame-with-PB-frame early `continue`s, but `last_src_fmt` /
//!   `last_tr` are only latched at the *end* of the PSC branch (so an
//!   early-continued PSC does not update them, and an invalid PSC still
//!   does).  `res_change` needs `last_src_fmt` in `1..=5` and `src_fmt < 6`
//!   (formats 6 = custom and 7 = extended PTYPE never count).
//! * `tr == last_tr` (repeated temporal reference) and
//!   `src_fmt != 7 && !(code & (1<<9)) && (code & (1<<5))` (H.263v1
//!   I-picture with the PB-frame bit set) are invalid and `continue`
//!   without touching `last_gn`.
//! * A PSC is valid when `(code & 0x30000) == 0x20000` (PTYPE marker = 1,
//!   H.263 id = 0) *and* `src_fmt != 0`; a valid PSC resets `last_gn = 0`.
//! * A GSC with `gn < last_gn` is invalid; otherwise `last_gn = gn`
//!   (equal GN is accepted).  A GSC whose 22-bit window happens to be
//!   `0x20` (i.e. GN = 0) is classified as a PSC by the `else if`.
//! * The final comparison is signed `int` arithmetic in C; the port uses
//!   `i64` so adversarial >1 GiB inputs cannot overflow a debug build
//!   (C would be UB there).  Results are identical for all realistic
//!   inputs.
//! * `ff_raw_read_partial_packet` returns the number of bytes read (0 at
//!   EOF) rather than `AVERROR_EOF`; the crate's `AvioRead` model returns
//!   `Ok(0)` at EOF, so 0 is mapped to `AVERROR_EOF`.
//! * The private context also carries the `raw_packet_size` option (default
//!   1024, min 1) and the `framerate` option (default 25).  The rawvideo
//!   demuxer class additionally offers `video_size` / `pixel_format`, but
//!   `ff_raw_video_read_header` never consults them.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H263, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `h263_probe` (libavformat/h263dec.c).
///
/// The C `uint64_t code` shift register is reproduced with wrapping
/// arithmetic; the `-1` seed is `u64::MAX`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut code: u64 = u64::MAX; // C: uint64_t code = -1;
    let mut valid_psc = 0i64;
    let mut invalid_psc = 0i64;
    let mut res_change = 0i64;
    let mut last_src_fmt = -1i32;
    let mut last_gn = 0i32;
    let mut last_tr = -1i32;

    for &byte in data {
        // C: code = (code<<8) + p->buf[i];  (uint64_t wrap)
        code = code.wrapping_shl(8).wrapping_add(u64::from(byte));
        if code & 0xffff_fc00_0000 == 0x8000_0000 {
            // 22-bit PSC window (code[47..26]) == 0x20.
            let tr = ((code >> 18) & 0xFF) as i32;
            let src_fmt = ((code >> 10) & 7) as i32;
            if src_fmt != last_src_fmt
                && last_src_fmt > 0
                && last_src_fmt < 6
                && src_fmt < 6
            {
                res_change += 1;
            }

            if tr == last_tr {
                invalid_psc += 1;
                continue;
            }

            if src_fmt != 7 && (code & (1 << 9)) == 0 && (code & (1 << 5)) != 0 {
                invalid_psc += 1;
                continue;
            }

            if (code & 0x3_0000) == 0x2_0000 && src_fmt != 0 {
                valid_psc += 1;
                last_gn = 0;
            } else {
                invalid_psc += 1;
            }
            last_src_fmt = src_fmt;
            last_tr = tr;
        } else if code & 0xffff_8000_0000 == 0x8000_0000 {
            // 17-bit GSC window (code[47..31]) == 1; gn = code[30..26].
            let gn = ((code >> (31 - 5)) & 0x1F) as i32;
            if gn < last_gn {
                invalid_psc += 1;
            } else {
                last_gn = gn;
            }
        }
    }
    // C compares signed ints; i64 avoids a debug-build overflow panic on
    // adversarial >1 GiB inputs (C would be UB there).
    if valid_psc > 2 * invalid_psc + 2 * res_change + 3 {
        AVPROBE_SCORE_EXTENSION
    } else if valid_psc > 2 * invalid_psc {
        AVPROBE_SCORE_EXTENSION / 2
    } else {
        0
    }
}

/// Raw H.263 video demuxer (`ff_h263_demuxer`).
///
/// Models `FFRawVideoDemuxerContext`: the `framerate` and `raw_packet_size`
/// private options.
#[derive(Debug)]
pub struct H263Demuxer {
    /// `framerate` private option (default `25/1`).
    pub framerate: AVRational,
    /// `raw_packet_size` private option (default 1024, min 1).
    pub raw_packet_size: i32,
}

impl Default for H263Demuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl H263Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for H263Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "h263"
    }

    fn long_name(&self) -> &'static str {
        "raw H.263"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // ff_raw_video_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H263;
        // need_parsing = AVSTREAM_PARSE_FULL_RAW is a demux.c consumer
        // concern (the H.263 parser lives in libavcodec).
        st.avg_frame_rate = self.framerate;
        avpriv_set_pts_info(st, 64, 1, 1_200_000);
        ctx.format_name = "h263".to_string();
        ctx.format_long_name = "raw H.263".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let size = self.raw_packet_size;
        if size < 0 {
            // av_new_packet() / avio_read_partial() reject negative sizes.
            return Err(-22);
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            // avio_read_partial() returns AVERROR_EOF when nothing is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// H.263v1 picture header: PSC(22) TR(8) PTYPE(20), MSB-first.
    fn picture(tr: u32, fmt: u32, pict: u32, pb: u32) -> Vec<u8> {
        let mut bits = Vec::new();
        let mut put = |v: u32, n: u32| {
            for i in (0..n).rev() {
                bits.push(((v >> i) & 1) as u8);
            }
        };
        put(0x20, 22); // PSC
        put(tr, 8); // TR
        put(1, 1); // PTYPE marker
        put(0, 1); // H.263 id
        put(0, 1); // split screen
        put(0, 1); // camera
        put(0, 1); // freeze
        put(fmt, 3); // src_fmt
        put(pict, 1); // pict_type
        put(0, 1); // long vectors
        put(0, 1); // SAC
        put(0, 1); // OBMC
        put(pb, 1); // PB frame
        put(1, 5); // quant
        put(0, 1); // CP
        while bits.len() % 8 != 0 {
            bits.push(0);
        }
        bits.chunks(8)
            .map(|b| b.iter().fold(0u8, |a, &x| (a << 1) | x))
            .collect()
    }

    #[test]
    fn probe_rejects_empty_and_zero() {
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&[0u8; 64]), 0);
        assert_eq!(probe_bytes(&[0xFFu8; 64]), 0);
    }

    #[test]
    fn probe_single_psc_is_25() {
        assert_eq!(probe_bytes(&picture(0, 2, 0, 0)), 25);
    }

    #[test]
    fn probe_four_pscs_is_50() {
        let mut data = Vec::new();
        for tr in 0..4 {
            data.extend_from_slice(&picture(tr, 2, 0, 0));
        }
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_EXTENSION);
    }

    #[test]
    fn probe_bad_psc_variants() {
        // src_fmt 0 is invalid.
        assert_eq!(probe_bytes(&picture(0, 0, 0, 0)), 0);
        // I-picture with PB-frame bit set is invalid.
        assert_eq!(probe_bytes(&picture(0, 2, 0, 1)), 0);
        // P-picture with PB-frame bit set is valid.
        assert_eq!(probe_bytes(&picture(0, 2, 1, 1)), 25);
    }

    #[test]
    fn header_and_packets() {
        let file = picture(0, 2, 0, 0);
        let mut demux = H263Demuxer::new();
        assert_eq!(demux.probe(&file), 25);
        let mut ctx = AVFormatContext::new("x.h263");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H263);
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(ctx.format_name, "h263");
        assert_eq!(ctx.format_long_name, "raw H.263");

        let mut off = 0usize;
        let mut chunks = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    assert_eq!(pkt.pos, off as i64);
                    assert_eq!(pkt.stream_index, 0);
                    assert_eq!(pkt.size(), 1024.min(file.len() - off));
                    assert_eq!(pkt.data(), &file[off..off + pkt.size()]);
                    off += pkt.size();
                    chunks += 1;
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(off, file.len());
        assert_eq!(chunks, (file.len() + 1023) / 1024);
    }

    #[test]
    fn custom_raw_packet_size() {
        let file = picture(0, 2, 0, 0);
        let mut demux = H263Demuxer {
            framerate: AVRational::new(30_000, 1001),
            raw_packet_size: 7,
        };
        let mut ctx = AVFormatContext::new("x.h263");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(30_000, 1001));
        let mut off = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    assert_eq!(pkt.pos, off as i64);
                    assert_eq!(pkt.size(), 7.min(file.len() - off));
                    off += pkt.size();
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(off, file.len());
    }

    #[test]
    fn empty_input_eof() {
        let mut demux = H263Demuxer::new();
        let mut ctx = AVFormatContext::new("x.h263");
        let mut io = MemoryIo::from_slice(&[]);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
