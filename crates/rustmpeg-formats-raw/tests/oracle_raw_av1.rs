//! Differential oracle test for the AV1 muxer helpers ported from
//! `libavformat/av1.c` (FFmpeg release/9.1, commit 08fe207) to
//! [`rustmpeg_formats_raw::av1`].
//!
//! # Oracle
//!
//! Expected values come from a gcc-compiled C harness
//! (`oracle_raw_av1/av1_oracle.c`, `gcc -O2 -fwrapv`) linked against the
//! *unmodified* release/9.1 static libraries
//! (`/home/vscode/ffmpeg9-inst/lib/libavformat.a`, `libavcodec.a`,
//! `libavutil.a`, built `--disable-asm`).  The harness embeds 99
//! deterministic inputs and dumps a line-oriented transcript
//! (`oracle_raw_av1/transcript.txt`):
//!
//! ```text
//! CASE <name>
//! INPUT <hex>
//! FILTER <ret> <hex|->          ff_av1_filter_obus
//! FILTER_BUF <ret> <size> <offset> <hex|->   ff_av1_filter_obus_buf
//! SEQ <ret> <13 fields>          ff_av1_parse_seq_header
//! AV1C0 <ret> <hex|->            ff_isom_write_av1c(write_seq_header=0)
//! AV1C1 <ret> <hex|->            ff_isom_write_av1c(write_seq_header=1)
//! END
//! ```
//!
//! This test replays every `INPUT` through the Rust port and compares
//! every line.  Tests never invoke C or ffmpeg.
//!
//! # Coverage
//!
//! * Hand-built OBU streams: every OBU type, extension headers, missing
//!   size flags, temporal delimiters / padding / redundant headers /
//!   tile lists (the ISOBMFF filter state machine), metadata OBUs,
//!   zero-size OBUs, multiple sequence headers, forbidden bits,
//!   truncated LEB128, payloads past the buffer, the 8-byte-LEB128
//!   zero-size edge case, empty input.
//! * Hand-built sequence headers: profiles 0/1/2, 8/10/12-bit,
//!   monochrome, the BT.709 + IEC 61966-2-1 + RGB (sRGB) special case,
//!   color description present/absent, reduced still-picture headers,
//!   timing info + decoder model + operating points + initial display
//!   delay, frame IDs, order hints, screen-content-tools / integer-MV
//!   flags, dimension bits, trailing-bit errors, extension / no-size
//!   OBU wrappers.
//! * av1C configuration records: version checks, short records,
//!   passthrough, records followed by OBUs.
//! * Real libaom-av1 streams (FFmpeg 9.1 fixtures): keyframe, 10-bit,
//!   `-g 5` inter, odd-dimension and the `one_obu`/`two_obu` streams
//!   from `oracle_raw_av1dec.rs`, whole and per-packet.
//!
//! The `SEQ` line pre-fills the C struct with `0xAA` so the transcript
//! records exactly which fields each error path writes; the Rust port
//! assigns `AV1SequenceParameters::default()` at the same points and the
//! test compares all 13 fields after pre-filling with `0xAA` too.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::map_unwrap_or,
    clippy::trivially_copy_pass_by_ref,
    clippy::unnecessary_cast
)]

use std::borrow::Cow;

use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_formats_raw::av1::{
    AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER, AV1_OBU_METADATA, AV1_OBU_PADDING,
    AV1_OBU_REDUNDANT_FRAME_HEADER, AV1_OBU_SEQUENCE_HEADER, AV1_OBU_TEMPORAL_DELIMITER,
    AV1_OBU_TILE_GROUP, AV1_OBU_TILE_LIST, AV1SequenceParameters, Av1FilteredBuffer, ObuHeader,
    ff_av1_filter_obus, ff_av1_filter_obus_buf, ff_av1_parse_seq_header, ff_isom_write_av1c,
    get_obu_bit_length, parse_obu_header,
};
use rustmpeg_util::csp::{AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED};
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// The captured C-harness transcript (inputs + expected outputs).
const TRANSCRIPT: &str = include_str!(concat!("oracle_raw_av1/transcript.txt"));

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> Vec<u8> {
    let s = s.trim();
    if s.is_empty() {
        return Vec::new();
    }
    assert_eq!(s.len() % 2, 0, "odd hex length: {s}");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap_or_else(|e| panic!("{s}: {e}")))
        .collect()
}

fn hex_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for b in data {
        use std::fmt::Write as _;
        write!(s, "{b:02x}").unwrap();
    }
    s
}

/// Byte sink mirroring the C `AVIOContext` write path (the C functions
/// never flush; the caller does).
#[derive(Default)]
struct Sink {
    data: Vec<u8>,
}

impl AvioWrite for Sink {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        self.data.extend_from_slice(data);
        Ok(data.len())
    }
    fn avio_flush(&mut self) -> Result<(), i32> {
        Ok(())
    }
    fn avio_tell(&mut self) -> i64 {
        self.data.len() as i64
    }
}

/// One transcript case.
struct Case {
    name: String,
    input: Vec<u8>,
    /// (ret, output bytes)
    filter: (i32, Vec<u8>),
    /// (ret, size, offset, filtered bytes at `data[offset..offset+size]`)
    filter_buf: (i32, i32, i32, Vec<u8>),
    /// (ret, [profile, level, tier, bitdepth, monochrome, csx, csy, csp,
    ///       cdpf, primaries, trc, matrix, color_range])
    seq: (i32, [i32; 13]),
    /// (ret, output bytes) for write_seq_header = 0 / 1
    av1c0: (i32, Vec<u8>),
    av1c1: (i32, Vec<u8>),
}

/// `FILTER`-style hex field: absent -> empty output, `"-"` -> no output.
fn parse_hex_field(tok: Option<&str>) -> Option<Vec<u8>> {
    match tok {
        None => Some(Vec::new()),
        Some("-") => None,
        Some(s) => Some(hex_decode(s)),
    }
}

fn parse_transcript(text: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut cur: Option<Case> = None;
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        let mut it = line.splitn(2, ' ');
        let tag = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("").trim_start();
        match tag {
            "CASE" => {
                assert!(cur.is_none(), "CASE inside CASE");
                let name = rest.to_string();
                cur = Some(Case {
                    name,
                    input: Vec::new(),
                    filter: (0, Vec::new()),
                    filter_buf: (0, 0, 0, Vec::new()),
                    seq: (0, [0; 13]),
                    av1c0: (0, Vec::new()),
                    av1c1: (0, Vec::new()),
                });
            }
            "INPUT" => {
                let c = cur.as_mut().expect("INPUT outside CASE");
                c.input = hex_decode(rest);
            }
            "FILTER" => {
                let c = cur.as_mut().expect("FILTER outside CASE");
                let mut f = rest.splitn(2, ' ');
                let ret: i32 = f.next().unwrap_or("").parse().expect("FILTER ret");
                let hex = f.next().map(str::trim);
                // "-" (error) -> no output recorded; the C harness discards
                // partial dyn-buf content on the error path.
                let out = parse_hex_field(hex).unwrap_or_default();
                c.filter = (ret, out);
            }
            "FILTER_BUF" => {
                let c = cur.as_mut().expect("FILTER_BUF outside CASE");
                let mut f = rest.splitn(4, ' ');
                let ret: i32 = f.next().unwrap_or("").parse().expect("FILTER_BUF ret");
                let size: i32 = f.next().unwrap_or("").parse().expect("FILTER_BUF size");
                let offset: i32 = f.next().unwrap_or("").parse().expect("FILTER_BUF offset");
                let hex = f.next().map(str::trim);
                let out = parse_hex_field(hex).unwrap_or_default();
                c.filter_buf = (ret, size, offset, out);
            }
            "SEQ" => {
                let c = cur.as_mut().expect("SEQ outside CASE");
                let nums: Vec<i32> = rest
                    .split_whitespace()
                    .map(|t| t.parse().expect("SEQ field"))
                    .collect();
                assert_eq!(nums.len(), 14, "SEQ wants 14 numbers, got {nums:?}");
                let mut fields = [0i32; 13];
                fields.copy_from_slice(&nums[1..]);
                c.seq = (nums[0], fields);
            }
            "AV1C0" | "AV1C1" => {
                let c = cur.as_mut().expect("AV1Cx outside CASE");
                let mut f = rest.splitn(2, ' ');
                let ret: i32 = f.next().unwrap_or("").parse().expect("AV1C ret");
                let hex = f.next().map(str::trim);
                let out = parse_hex_field(hex).unwrap_or_default();
                if tag == "AV1C0" {
                    c.av1c0 = (ret, out);
                } else {
                    c.av1c1 = (ret, out);
                }
            }
            "END" => {
                cases.push(cur.take().expect("END outside CASE"));
            }
            other => panic!("unknown transcript tag {other:?}"),
        }
    }
    assert!(cur.is_none(), "unterminated CASE");
    cases
}

/// Pre-filled `0xAA` struct, exactly like the C harness' `memset`.
fn seq_aa() -> AV1SequenceParameters {
    AV1SequenceParameters {
        profile: 0xAA,
        level: 0xAA,
        tier: 0xAA,
        bitdepth: 0xAA,
        monochrome: 0xAA,
        chroma_subsampling_x: 0xAA,
        chroma_subsampling_y: 0xAA,
        chroma_sample_position: 0xAA,
        color_description_present_flag: 0xAA,
        color_primaries: 0xAA,
        transfer_characteristics: 0xAA,
        matrix_coefficients: 0xAA,
        color_range: 0xAA,
    }
}

fn seq_fields(seq: &AV1SequenceParameters) -> [i32; 13] {
    [
        i32::from(seq.profile),
        i32::from(seq.level),
        i32::from(seq.tier),
        i32::from(seq.bitdepth),
        i32::from(seq.monochrome),
        i32::from(seq.chroma_subsampling_x),
        i32::from(seq.chroma_subsampling_y),
        i32::from(seq.chroma_sample_position),
        i32::from(seq.color_description_present_flag),
        i32::from(seq.color_primaries),
        i32::from(seq.transfer_characteristics),
        i32::from(seq.matrix_coefficients),
        i32::from(seq.color_range),
    ]
}

// ---------------------------------------------------------------------------
// main oracle: replay every transcript case
// ---------------------------------------------------------------------------

#[test]
fn oracle_matches_c() {
    let cases = parse_transcript(TRANSCRIPT);
    assert_eq!(cases.len(), 99, "transcript case count");

    for c in &cases {
        let name = c.name.as_str();

        // ---- ff_av1_filter_obus ----
        let mut sink = Sink::default();
        let ret = ff_av1_filter_obus(&mut sink, &c.input);
        assert_eq!(ret, c.filter.0, "{name}: FILTER ret");
        if ret >= 0 {
            assert_eq!(
                sink.data, c.filter.1,
                "{name}: FILTER bytes\n got {}\n want {}",
                hex_encode(&sink.data),
                hex_encode(&c.filter.1)
            );
        }

        // ---- ff_av1_filter_obus_buf ----
        let res = ff_av1_filter_obus_buf(&c.input);
        match (c.filter_buf.0, res) {
            (want_ret, Err(got)) => assert_eq!(got, want_ret, "{name}: FILTER_BUF ret"),
            (want_ret, Ok(res)) => {
                assert_eq!(want_ret, 0, "{name}: FILTER_BUF ret");
                assert_eq!(res.size, c.filter_buf.1, "{name}: FILTER_BUF size");
                assert_eq!(res.offset, c.filter_buf.2, "{name}: FILTER_BUF offset");
                let start = res.offset as usize;
                let end = start + res.size as usize;
                let got = &res.data[start..end];
                assert_eq!(
                    got, &c.filter_buf.3,
                    "{name}: FILTER_BUF bytes\n got {}\n want {}",
                    hex_encode(got),
                    hex_encode(&c.filter_buf.3)
                );
                // The C zero-copy path (offset > 0) must borrow the input.
                if res.offset > 0 {
                    assert!(
                        matches!(res.data, Cow::Borrowed(_)),
                        "{name}: FILTER_BUF offset {} must borrow",
                        res.offset
                    );
                }
            }
        }

        // ---- ff_av1_parse_seq_header ----
        let mut seq = seq_aa();
        let ret = ff_av1_parse_seq_header(&mut seq, &c.input);
        assert_eq!(ret, c.seq.0, "{name}: SEQ ret");
        assert_eq!(
            seq_fields(&seq), c.seq.1,
            "{name}: SEQ fields\n got {:?}\n want {:?}",
            seq_fields(&seq),
            c.seq.1
        );

        // ---- ff_isom_write_av1c ----
        for (wsh, want) in [(false, &c.av1c0), (true, &c.av1c1)] {
            let mut sink = Sink::default();
            let ret = ff_isom_write_av1c(&mut sink, &c.input, wsh);
            assert_eq!(ret, want.0, "{name}: AV1C{wsh} ret");
            if ret >= 0 {
                assert_eq!(
                    sink.data, want.1,
                    "{name}: AV1C{wsh} bytes\n got {}\n want {}",
                    hex_encode(&sink.data),
                    hex_encode(&want.1)
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// targeted known-answer tests (public API, full paths)
// ---------------------------------------------------------------------------

#[test]
fn obu_header_known_answers() {
    // Real sequence header prefix from the FFmpeg CLI: 0A 0D ...
    let mut buf = vec![0x0Au8, 0x0D];
    buf.extend_from_slice(&[0u8; 13]);
    let hdr = parse_obu_header(&buf, buf.len() as i32).unwrap();
    assert_eq!(hdr.type_, AV1_OBU_SEQUENCE_HEADER);
    assert_eq!(hdr.obu_size, 13);
    assert_eq!(hdr.start_pos, 2);
    assert_eq!((hdr.temporal_id, hdr.spatial_id), (0, 0));
    assert_eq!(hdr.size, 15);

    // extension header: 0x1E = type 3, ext flag set; 0xE1 = temporal 7,
    // spatial 0, reserved 001
    let hdr = parse_obu_header(&[0x1Eu8, 0xE1, 0x01, 0xAA], 4).unwrap();
    assert_eq!(hdr.type_, AV1_OBU_FRAME_HEADER);
    assert_eq!(hdr.temporal_id, 7);
    assert_eq!(hdr.spatial_id, 0);
    assert_eq!(hdr.obu_size, 1);
    assert_eq!(hdr.start_pos, 3);

    // no size flag: obu_size = buf_size - 1 - extension_flag
    let hdr = parse_obu_header(&[0x30, 0xAA, 0xBB], 3).unwrap();
    assert_eq!(hdr.obu_size, 2);

    // forbidden bit
    assert_eq!(
        parse_obu_header(&[0x80, 0x00], 2),
        Err(AVERROR_INVALIDDATA)
    );
    // declared size past the buffer
    assert_eq!(
        parse_obu_header(&[0x0A, 0x05, 0x00], 3),
        Err(AVERROR_INVALIDDATA)
    );
    // truncated LEB128 header
    let mut long = vec![0x0A];
    long.extend_from_slice(&[0xFF; 9]);
    assert_eq!(
        parse_obu_header(&long, long.len() as i32),
        Err(AVERROR_INVALIDDATA)
    );
    // negative size
    assert_eq!(parse_obu_header(&[0x0A], -1), Err(AVERROR_INVALIDDATA));
}

#[test]
fn obu_bit_length_known_answers() {
    assert_eq!(get_obu_bit_length(&[0x80], 1, AV1_OBU_SEQUENCE_HEADER), 0);
    assert_eq!(get_obu_bit_length(&[0xA0], 1, AV1_OBU_SEQUENCE_HEADER), 2);
    assert_eq!(
        get_obu_bit_length(&[0xA0, 0x00, 0x00], 3, AV1_OBU_SEQUENCE_HEADER),
        2
    );
    for t in [AV1_OBU_TILE_GROUP, AV1_OBU_TILE_LIST, AV1_OBU_FRAME] {
        assert_eq!(get_obu_bit_length(&[0x00, 0x00], 2, t), 16);
        assert_eq!(get_obu_bit_length(&[0xFF], 1, t), 8);
        // AVERROR(ERANGE) = -34 when size > INT_MAX / 8 (checked before
        // any indexing, so a huge size is safe here).
        assert_eq!(get_obu_bit_length(&[0x00], i32::MAX, t), -34);
    }
    assert_eq!(get_obu_bit_length(&[0, 0], 2, AV1_OBU_SEQUENCE_HEADER), 0);
}

#[test]
fn obu_type_constants() {
    // libavcodec/av1.h AV1_OBU_Type enum.
    assert_eq!(AV1_OBU_SEQUENCE_HEADER, 1);
    assert_eq!(AV1_OBU_TEMPORAL_DELIMITER, 2);
    assert_eq!(AV1_OBU_FRAME_HEADER, 3);
    assert_eq!(AV1_OBU_TILE_GROUP, 4);
    assert_eq!(AV1_OBU_METADATA, 5);
    assert_eq!(AV1_OBU_FRAME, 6);
    assert_eq!(AV1_OBU_REDUNDANT_FRAME_HEADER, 7);
    assert_eq!(AV1_OBU_TILE_LIST, 8);
    assert_eq!(AV1_OBU_PADDING, 15);
}

/// Length-coded OBU: header with `has_size_flag`, LEB128 payload size,
/// payload.
fn obu(type_: i32, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![((type_ << 3) | 0x02) as u8];
    let mut n = payload.len();
    loop {
        let mut b = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            b |= 0x80;
        }
        v.push(b);
        if n == 0 {
            break;
        }
    }
    v.extend_from_slice(payload);
    v
}

#[test]
fn filter_obus_state_machine() {
    // TD SEQ FRAME PADDING FRAME: the second FRAME after PADDING makes
    // the offset impossible; everything but TD/padding is written.
    let td = obu(AV1_OBU_TEMPORAL_DELIMITER, &[]);
    let seq = obu(AV1_OBU_SEQUENCE_HEADER, &[0xAA]);
    let frame1 = obu(AV1_OBU_FRAME, &[0xBB]);
    let pad = obu(AV1_OBU_PADDING, &[0xCC]);
    let frame2 = obu(AV1_OBU_FRAME, &[0xDD]);
    let mut input = Vec::new();
    for p in [&td, &seq, &frame1, &pad, &frame2] {
        input.extend_from_slice(p);
    }
    let want = [seq.as_slice(), frame1.as_slice(), frame2.as_slice()].concat();

    let mut sink = Sink::default();
    assert_eq!(ff_av1_filter_obus(&mut sink, &input), want.len() as i32);
    assert_eq!(sink.data, want);

    let res = ff_av1_filter_obus_buf(&input).unwrap();
    assert_eq!(res.offset, 0);
    assert_eq!(res.size, want.len() as i32);
    assert_eq!(&res.data[..want.len()], &want[..]);

    // TD SEQ FRAME PADDING: filtered output starts at SEQ, offset = 2.
    let input2 = [td.as_slice(), seq.as_slice(), frame1.as_slice(), pad.as_slice()].concat();
    let res = ff_av1_filter_obus_buf(&input2).unwrap();
    assert_eq!(res.offset, 2);
    assert_eq!(res.size, 6);
    assert_eq!(&res.data[2..8], &[0x0Au8, 0x01, 0xAA, 0x32, 0x01, 0xBB]);
    assert!(matches!(res.data, Cow::Borrowed(_)));

    // Only filtered OBUs: size 0, offset 0 (state stays START_NOT_FOUND).
    let input3 = [td.as_slice(), pad.as_slice()].concat();
    let res = ff_av1_filter_obus_buf(&input3).unwrap();
    assert_eq!((res.offset, res.size), (0, 0));

    // Invalid OBU propagates AVERROR_INVALIDDATA.
    assert!(matches!(
        ff_av1_filter_obus_buf(&[0x80, 0x00]),
        Err(e) if e == AVERROR_INVALIDDATA
    ));
}

#[test]
fn parse_seq_header_av1c_known_answers() {
    // Hand-built av1C record: marker+version 1, profile 0, level 8, tier 1,
    // 10-bit 4:2:0, chroma position 2.
    let av1c = [0x81u8, 0x08, 0xCE, 0x00];
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &av1c), 0);
    assert_eq!(seq.profile, 0);
    assert_eq!(seq.level, 8);
    assert_eq!(seq.tier, 1);
    assert_eq!(seq.bitdepth, 10);
    assert_eq!(seq.monochrome, 0);
    assert_eq!(seq.chroma_subsampling_x, 1);
    assert_eq!(seq.chroma_subsampling_y, 1);
    assert_eq!(seq.chroma_sample_position, 2);
    assert_eq!(i32::from(seq.color_primaries), AVCOL_PRI_UNSPECIFIED);
    assert_eq!(i32::from(seq.transfer_characteristics), AVCOL_TRC_UNSPECIFIED);
    assert_eq!(i32::from(seq.matrix_coefficients), AVCOL_SPC_UNSPECIFIED);

    // Not an av1C and no sequence header OBU -> invalid.
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(
        ff_av1_parse_seq_header(&mut seq, &[0x12, 0x00]),
        AVERROR_INVALIDDATA
    );

    // Empty input.
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &[]), AVERROR_INVALIDDATA);

    // av1C version != 1 / short record.
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(
        ff_av1_parse_seq_header(&mut seq, &[0x82, 0x08, 0xCE, 0x00]),
        AVERROR_INVALIDDATA
    );
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &[0x81, 0x00]), AVERROR_INVALIDDATA);
}

#[test]
fn isom_write_av1c_known_answers() {
    // Real keyframe OBU stream: the av1C record is 81 00 0C 00 and the
    // write_seq_header=1 form appends the whole sequence header OBU.
    let seq_obu = [
        0x0Au8, 0x0A, 0x00, 0x00, 0x00, 0x41, 0x57, 0xFF, 0xC0, 0x00, 0x00, 0x80,
    ];
    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &seq_obu, false), 0);
    assert_eq!(sink.data, [0x81u8, 0x08, 0x0C, 0x00]);

    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &seq_obu, true), 0);
    let mut want = vec![0x81u8, 0x08, 0x0C, 0x00];
    want.extend_from_slice(&seq_obu);
    assert_eq!(sink.data, want);

    // Already an av1C record: passthrough.
    let av1c = [0x81u8, 0x08, 0xCE, 0x00];
    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &av1c, true), 0);
    assert_eq!(sink.data, av1c);

    // Error paths.
    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &[], false), AVERROR_INVALIDDATA);
    let mut sink = Sink::default();
    assert_eq!(
        ff_isom_write_av1c(&mut sink, &[0x82, 0x08, 0xCE, 0x00], false),
        AVERROR_INVALIDDATA
    );
    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &[0x81], false), AVERROR_INVALIDDATA);
    // No sequence header OBU.
    let mut sink = Sink::default();
    assert_eq!(
        ff_isom_write_av1c(&mut sink, &[0x12, 0x00], false),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn works_with_memory_io() {
    // The public API composes with the crate's own AvioWrite impl.
    let seq_obu = [
        0x0Au8, 0x0A, 0x00, 0x00, 0x00, 0x41, 0x57, 0xFF, 0xC0, 0x00, 0x00, 0x80,
    ];
    let mut io = MemoryIo::new_writable();
    assert_eq!(ff_isom_write_av1c(&mut io, &seq_obu, true), 0);
    assert_eq!(
        io.as_bytes(),
        &[
            0x81u8, 0x08, 0x0C, 0x00, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x41, 0x57, 0xFF, 0xC0,
            0x00, 0x00, 0x80
        ]
    );

    let mut io = MemoryIo::new_writable();
    assert_eq!(ff_av1_filter_obus(&mut io, &seq_obu), seq_obu.len() as i32);
    assert_eq!(io.as_bytes(), &seq_obu);
}

#[test]
fn filtered_buffer_lifetimes() {
    // Borrowed result keeps the input alive; owned result is independent.
    let input = [0x12u8, 0x00, 0x0Au8, 0x01, 0xAA, 0x32, 0x01, 0xBB];
    let res: Av1FilteredBuffer<'_> = ff_av1_filter_obus_buf(&input).unwrap();
    assert_eq!(res.offset, 2);
    assert_eq!(res.size, 6);
    assert_eq!(&res.data[2..8], &[0x0Au8, 0x01, 0xAA, 0x32, 0x01, 0xBB]);
    let padded = vec![0x12u8, 0x00, 0x0Au8, 0x01, 0xAA, 0x7Au8, 0x01, 0xCC, 0x32, 0x01, 0xBB];
    let owned = ff_av1_filter_obus_buf(&padded).unwrap();
    assert_eq!(owned.offset, 0);
    assert_eq!(owned.size, 6);
    assert_eq!(&owned.data[..6], &[0x0Au8, 0x01, 0xAA, 0x32, 0x01, 0xBB]);
}

// ---------------------------------------------------------------------------
// End-to-end known answer: the av1C box the *live* FFmpeg 9.1 mp4 muxer
// writes for a real AV1 stream.
//
// `crates/rustmpeg-formats-mp4/tests/movenccenc/av1.ivf` (libaom-av1,
// FFmpeg 9.1) remuxed with the system ffmpeg 9.1
// (`ffmpeg -i av1.ivf -c copy av1.mp4`); the `av1C` box payload is
// `81000c000a0a0000000337ffe6d7c802` = 4-byte AV1CodecConfigurationRecord
// + the stream's sequence header OBU.  The test replays the IVF frame's
// OBUs through the port and compares byte-for-byte.  Deterministic: no
// ffmpeg invocation at test time.
// ---------------------------------------------------------------------------

/// First frame of `movenccenc/av1.ivf` (TD + SEQ + FRAME OBUs).
const IVF_FRAME_OBUS: &str = "12000a0a0000000337ffe6d7c80232ea05140038d7830c313645175d00001001dd6cd69c7300cf6446041fb694f53d2ea6aa5eba095ebdbc4ae60e02cb68b00220cd840b4de77e2f25fee8f4ac8a07fbe22eff9a1380bb1894aca92c5017df0c0e3a78717de69d6e285ac9123330c70579894a5b3ccb580f7bea2093926f9f87607f9daf0b5e87bf3dc83191200711a5b9b2014252082640fb60f61639e413f07529d8f634e25f605dbd0e1ed4569cf3b85ec10d15a5cb811b1fdf0e04635e7b11ae4849902384806d28508cc33d414042858f89c9c40814ec97f3aa24101074ca496b95803470445b57127ce6735769f3c72507361e94fbde9b0019039d575143c5b24e896043f276c4cd8ace82dc6c428732bb07a9026d77a3131c7235895ade83b35b19f5ebf5ee6f0af67834d1fb800501ccb83e1ff3e73ff81364b9a33313843040a0f109004dae5c1034aaf1797091f54c2626faa2c421c0ec0bfd05dd1cc9b27a6df9b6186fdf5328ccb4664058c796e41139f48edd624f25ee3f82dd8c3bf423b516e89e4ad43acaca6ee51a2552c2bdc5f5f10faac0e5d211a5c7d5dd4d4a172d044b892fac0169c1965a2006ae155f02bb6fc7d045893bfe5eaae47b78ae6d2fd6fa9b6dad117d2effe7b6393e51fe44366757403cf29a47de4e013280c2489d08d6ffacecde69649e15895094e9d257900acb9ed7e17953301f1b8676649b2cb11b76c0cffb5b69e6d0a39318af4e5d275ca8ea77dc8ea5b8c2c52a40a9d3bef2ef0ef5ed00808a191f6135e68d47e00e16d84c3300cde1426850ed37c9b57116a0e090b41b8dfbd1ca3bcefff1f8d85e5f964bbee0b93ffac24269dc5f0616fd830623c8f549f13241db1b83b496e2037c9318b37e3959234b966f9637ae4ad86e9daa731954161e1a59849acbd098bab796b33645712a028c1e7c2ee808386b669b74405a1b12550c401491e6500ee21272e716ef801a4c1cf77ba7b729c81feb1e84e7f270273fab319824f995a32050d3322a2c181b4930f4d6ac0ff3f2e935735b08d9107d89c895cde746be359617fe8901be";

/// The live ffmpeg 9.1 mp4 muxer's `av1C` box payload for that stream.
const IVF_AV1C_PAYLOAD: &str = "81000c000a0a0000000337ffe6d7c802";

#[test]
fn av1c_matches_live_ffmpeg_mp4() {
    let obus = hex_decode(IVF_FRAME_OBUS);
    let want = hex_decode(IVF_AV1C_PAYLOAD);

    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &obus, true), 0);
    assert_eq!(sink.data, want);

    // write_seq_header = 0: record only.
    let mut sink = Sink::default();
    assert_eq!(ff_isom_write_av1c(&mut sink, &obus, false), 0);
    assert_eq!(sink.data, &want[..4]);

    // The sequence header parses (profile 0, 8-bit 4:2:0, level 0).
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &obus), 0);
    assert_eq!(seq.profile, 0);
    assert_eq!(seq.bitdepth, 8);
    assert_eq!(seq.chroma_subsampling_x, 1);
    assert_eq!(seq.chroma_subsampling_y, 1);

    // The ISOBMFF filter drops the TD and keeps SEQ + FRAME.
    let mut sink = Sink::default();
    let ret = ff_av1_filter_obus(&mut sink, &obus);
    assert_eq!(ret, obus.len() as i32 - 2);
    assert_eq!(&sink.data[..2], &obus[2..4]);
}

#[test]
fn obu_header_struct_defaults() {
    // ObuHeader is Copy + Default (out-parameter model).
    let h = ObuHeader::default();
    assert_eq!(
        h,
        ObuHeader {
            obu_size: 0,
            start_pos: 0,
            type_: 0,
            temporal_id: 0,
            spatial_id: 0,
            size: 0
        }
    );
    let _ = AV1SequenceParameters::default();
}
