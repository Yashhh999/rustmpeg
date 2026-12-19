//! Batch 23 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; the expected values were produced by
//! the upstream C files (release/9.1) compiled on the dev host (gcc 15.2,
//! `-O2`) and no ffmpeg binary is needed at test time.
//!
//! Delivered:
//! * `dvdsub_parser.c` - the DVD subtitle packet reassembler. Every chunk of
//!   `tests/dvdsub_parser/cases.bin` records the C parser's return value, the
//!   `*poutbuf` NULL-ness and the exact output bytes (the input itself on the
//!   pass-through paths, the reassembled packet otherwise). 515 streams.
//! * `dvbsub_parser.c` - the DVB subtitle parser, including its timestamp
//!   state (`pts`/`last_pts` fallback), the accumulation buffer indices and
//!   `in_packet` after every call. 312 streams in
//!   `tests/dvbsub_parser/cases.bin`.
//! * `dvd_nav_parser.c` - the DVD navigation-block parser (PCI + matching
//!   DSI). Every call records the emitted packet, `lba`, `copied`, `pts`,
//!   `duration`, `pict_type` and the context time base. 214 streams in
//!   `tests/dvd_nav_parser/cases.bin`.
//! * `jpegxl_parser.c` - the JPEG XL codestream parser (distribution
//!   bundles, ANS/prefix entropy decoder, ICC skip, frame headers, TOC and
//!   ISOBMFF boxes). `tests/jpegxl_parser/cases.bin` covers the real JXL
//!   codestreams of `tests/jpegxl/`, their chunkings, truncations,
//!   container-wrapped forms, mutations and random streams; every call
//!   compares the output packet, the return value and all parser context
//!   fields with the upstream C parser linked against the real FFmpeg 9.1
//!   libraries.
//!
//! Evaluated and skipped:
//! * `dvdsub.c` and `smpte_436m.c` - already delivered by earlier waves in
//!   `rustmpeg-codecs-video` (and `rustmpeg-bsf`), so excluded as delivered.
//! * `sanm.c`, `svq3.c` - no FATE sample is available locally and FFmpeg has
//!   no encoder for them, so no oracle can be produced.
//! * `fflcms2.c` - requires the external lcms2 library.
//!
//! Limits of the JPEG XL oracle: no codestream with an embedded ICC profile
//! was available, so `skip_icc_profile()` is exercised only through mutated
//! inputs; the rare permuted-TOC paths likewise only through mutations.

use rustmpeg_codecs_image::dvbsub_parser::{DvbSubParseContext, DvbSubParserOutput};
use rustmpeg_codecs_image::dvd_nav_parser::{DvdNavParseContext, DvdNavParserOutput};
use rustmpeg_codecs_image::dvdsub_parser::{DvdSubParseContext, DvdSubParserOutput};
use rustmpeg_codecs_image::jpegxl_parser::JXLParseContext;

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }

    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes([
            self.b[self.p],
            self.b[self.p + 1],
            self.b[self.p + 2],
            self.b[self.p + 3],
        ]);
        self.p += 4;
        v
    }

    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }

    fn i64(&mut self) -> i64 {
        let lo = u64::from(self.u32());
        let hi = u64::from(self.u32());
        (lo | (hi << 32)) as i64
    }

    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let v = &self.b[self.p..self.p + n];
        self.p += n;
        v
    }
}

#[test]
fn dvdsub_parser_matches_upstream_c() {
    let raw = include_bytes!("dvdsub_parser/cases.bin");
    let mut r = Rd::new(raw);
    let n = r.u32() as usize;
    for case in 0..n {
        let mut pc = DvdSubParseContext::new();
        let nchunks = r.u32() as usize;
        for chunk in 0..nchunks {
            let len = r.u32() as usize;
            let data = r.bytes(len);
            let exp_ret = r.u32() as usize;
            let exp_nonnull = r.u32() != 0;
            let exp_size = r.u32() as usize;
            let exp_payload = r.bytes(exp_size);

            let (out, ret) = pc.parse(data);
            assert_eq!(ret, exp_ret, "case {case} chunk {chunk}: return");
            match out {
                DvdSubParserOutput::Input => {
                    assert!(exp_nonnull, "case {case} chunk {chunk}: C output was NULL");
                    assert_eq!(
                        exp_size, len,
                        "case {case} chunk {chunk}: pass-through size"
                    );
                    assert_eq!(
                        exp_payload, data,
                        "case {case} chunk {chunk}: pass-through data"
                    );
                }
                DvdSubParserOutput::Packet(v) => {
                    assert!(exp_nonnull, "case {case} chunk {chunk}: C output was NULL");
                    assert_eq!(v, exp_payload, "case {case} chunk {chunk}: packet");
                }
                DvdSubParserOutput::None => {
                    assert!(
                        !exp_nonnull,
                        "case {case} chunk {chunk}: C output was not NULL"
                    );
                    assert_eq!(exp_size, 0, "case {case} chunk {chunk}: NULL output size");
                }
            }
        }
    }
    assert_eq!(r.p, raw.len());
}

#[test]
fn dvbsub_parser_matches_upstream_c() {
    let raw = include_bytes!("dvbsub_parser/cases.bin");
    let mut r = Rd::new(raw);
    let n = r.u32() as usize;
    for case in 0..n {
        let mut pc = DvbSubParseContext::new();
        let nchunks = r.u32() as usize;
        for chunk in 0..nchunks {
            let len = r.u32() as usize;
            let data = r.bytes(len);
            let pts = r.i64();
            let exp_ret = r.u32() as usize;
            let exp_nonnull = r.u32() != 0;
            let exp_size = r.u32() as usize;
            let exp_payload = r.bytes(exp_size);
            let exp_pts = r.i64();
            let exp_last_pts = r.i64();
            let exp_packet_start = r.i32();
            let exp_packet_index = r.i32();
            let exp_in_packet = r.i32();
            let exp_fetch = r.i32();

            // av_parser_parse2() assigns the timestamps before the parse.
            pc.last_pts = pc.pts;
            pc.pts = pts;
            let (out, ret) = pc.parse(data);
            let ctx = format!("case {case} chunk {chunk}");
            assert_eq!(ret, exp_ret, "{ctx}: return");
            assert!(exp_nonnull, "{ctx}: C output was NULL");
            match out {
                DvbSubParserOutput::Input => {
                    assert_eq!(exp_size, len, "{ctx}: pass-through size");
                    assert_eq!(exp_payload, data, "{ctx}: pass-through data");
                }
                DvbSubParserOutput::Packet(v) => {
                    assert_eq!(v, exp_payload, "{ctx}: packet");
                }
            }
            assert_eq!(pc.pts, exp_pts, "{ctx}: pts");
            assert_eq!(pc.last_pts, exp_last_pts, "{ctx}: last_pts");
            assert_eq!(pc.packet_start, exp_packet_start, "{ctx}: packet_start");
            assert_eq!(pc.packet_index, exp_packet_index, "{ctx}: packet_index");
            assert_eq!(pc.in_packet, exp_in_packet, "{ctx}: in_packet");
            assert_eq!(pc.fetch_timestamp, exp_fetch, "{ctx}: fetch_timestamp");
        }
    }
    assert_eq!(r.p, raw.len());
}

#[test]
fn dvd_nav_parser_matches_upstream_c() {
    let raw = include_bytes!("dvd_nav_parser/cases.bin");
    let mut r = Rd::new(raw);
    let n = r.u32() as usize;
    for case in 0..n {
        let mut pc = DvdNavParseContext::new();
        pc.init();
        let nchunks = r.u32() as usize;
        for chunk in 0..nchunks {
            let len = r.u32() as usize;
            let data = r.bytes(len);
            let exp_ret = r.u32() as usize;
            let exp_nonnull = r.u32() != 0;
            let exp_size = r.u32() as usize;
            let exp_payload = r.bytes(exp_size);
            let exp_lba = r.u32();
            let exp_copied = r.i32();
            let exp_pts = r.i64();
            let exp_duration = r.i64();
            let exp_pict_type = r.i32();
            let exp_tb_num = r.i32();
            let exp_tb_den = r.i32();

            let out = pc.parse(data);
            let ctx = format!("case {case} chunk {chunk}");
            assert_eq!(exp_ret, len, "{ctx}: consumed");
            assert_eq!(pc.lba, exp_lba, "{ctx}: lba");
            assert_eq!(pc.copied, exp_copied, "{ctx}: copied");
            assert_eq!(pc.pts, exp_pts, "{ctx}: pts");
            assert_eq!(pc.duration, exp_duration, "{ctx}: duration");
            assert_eq!(pc.pict_type, exp_pict_type, "{ctx}: pict_type");
            assert_eq!(pc.time_base.num, exp_tb_num, "{ctx}: time_base.num");
            assert_eq!(pc.time_base.den, exp_tb_den, "{ctx}: time_base.den");
            match out {
                DvdNavParserOutput::None => {
                    assert!(!exp_nonnull, "{ctx}: C output was not NULL");
                    assert_eq!(exp_size, 0, "{ctx}: NULL output size");
                }
                DvdNavParserOutput::Packet(v) => {
                    assert!(exp_nonnull, "{ctx}: C output was NULL");
                    assert_eq!(v, exp_payload, "{ctx}: packet");
                }
            }
        }
    }
    assert_eq!(r.p, raw.len());
}

#[test]
fn jpegxl_parser_matches_upstream_c() {
    let raw = include_bytes!("jpegxl_parser/cases.bin");
    let mut r = Rd::new(raw);
    let n = r.u32() as usize;
    for case in 0..n {
        let mut ctx = JXLParseContext::new();
        let nchunks = r.u32() as usize;
        for chunk in 0..nchunks {
            let len = r.u32() as usize;
            let data = r.bytes(len);
            let exp_ret = r.u32() as i32;
            let exp_nonnull = r.u32() != 0;
            let exp_size = r.u32() as usize;
            let exp_payload = r.bytes(exp_size);
            let exp_container = r.u32() as i32;
            let exp_skip = r.i64();
            let exp_copied = r.u32() as i32;
            let exp_collected = r.i64();
            let exp_codestream_length = r.i64();
            let exp_skipped_icc = r.u32() as i32;
            let exp_next = r.i64();
            let exp_width = r.u32() as i32;
            let exp_height = r.u32() as i32;
            let exp_format = r.u32() as i32;
            let exp_colorspace = r.u32() as i32;
            let exp_primaries = r.u32() as i32;
            let exp_trc = r.u32() as i32;
            let exp_alpha_mode = r.u32() as i32;
            let exp_index = r.u32() as i32;
            let exp_overread = r.u32() as i32;

            let out = ctx.parse(data);
            let c = format!("case {case} chunk {chunk}");
            assert_eq!(out.ret, exp_ret, "{c}: return");
            assert_eq!(out.data.is_some(), exp_nonnull, "{c}: output NULL-ness");
            if let Some(v) = &out.data {
                assert_eq!(v.len(), exp_size, "{c}: output size");
                assert_eq!(v.as_slice(), exp_payload, "{c}: output bytes");
            } else {
                assert_eq!(exp_size, 0, "{c}: NULL output size");
            }
            assert_eq!(ctx.container, exp_container, "{c}: container");
            assert_eq!(ctx.skip, exp_skip, "{c}: skip");
            assert_eq!(ctx.copied, exp_copied, "{c}: copied");
            assert_eq!(ctx.collected_size, exp_collected, "{c}: collected_size");
            assert_eq!(
                ctx.codestream_length, exp_codestream_length,
                "{c}: codestream_length"
            );
            assert_eq!(ctx.skipped_icc, exp_skipped_icc, "{c}: skipped_icc");
            assert_eq!(ctx.next, exp_next, "{c}: next");
            assert_eq!(ctx.width, exp_width, "{c}: width");
            assert_eq!(ctx.height, exp_height, "{c}: height");
            assert_eq!(ctx.format, exp_format, "{c}: format");
            assert_eq!(ctx.colorspace, exp_colorspace, "{c}: colorspace");
            assert_eq!(ctx.color_primaries, exp_primaries, "{c}: color_primaries");
            assert_eq!(ctx.color_trc, exp_trc, "{c}: color_trc");
            assert_eq!(ctx.alpha_mode, exp_alpha_mode, "{c}: alpha_mode");
            assert_eq!(ctx.pc.index() as i32, exp_index, "{c}: pc.index");
            assert_eq!(ctx.pc.overread() as i32, exp_overread, "{c}: pc.overread");
        }
    }
    assert_eq!(r.p, raw.len());
}

/// Deterministic pseudo-random bytes for the never-panic tests.
fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

#[test]
fn parsers_never_panic_on_truncated_or_random_input() {
    // Every prefix of a few structured buffers, then random chunkings.
    let mut samples: Vec<Vec<u8>> = Vec::new();
    for seed in 0..8u64 {
        let buf = lcg_bytes(seed + 1, 137);
        for cut in 0..=buf.len() {
            samples.push(buf[..cut].to_vec());
        }
    }
    // HD-DVD style headers and declared lengths.
    samples.push(vec![0, 0, 0xff, 0xff, 0xff, 0xff]);
    samples.push(vec![0, 0, 0, 0, 0, 0]);
    samples.push(vec![0x7f, 0xff, 0xff, 0xf0]);
    for s in &samples {
        let mut pc = DvdSubParseContext::new();
        let _ = pc.parse(s);
        let mut pc = DvbSubParseContext::new();
        let _ = pc.parse(s);
        let mut pc = DvdNavParseContext::new();
        pc.init();
        let _ = pc.parse(s);
        let mut pc = JXLParseContext::new();
        let _ = pc.parse(s);
    }
    // Long random chunk sequences keep both contexts alive.
    let mut pc = DvdSubParseContext::new();
    let mut vc = DvbSubParseContext::new();
    let mut nc = DvdNavParseContext::new();
    let mut jc = JXLParseContext::new();
    nc.init();
    for i in 0..400u64 {
        let buf = lcg_bytes(i, (i as usize % 31) + 1);
        let _ = pc.parse(&buf);
        vc.last_pts = vc.pts;
        vc.pts = if i % 3 == 0 { i64::MIN } else { i as i64 };
        let _ = vc.parse(&buf);
        let _ = nc.parse(&buf);
        let _ = jc.parse(&buf);
    }
}
