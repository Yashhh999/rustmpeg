//! Oracle tests for the `libavformat/tests/auenc.c` port (`src/auenc.rs`).
//!
//! Two fixture families, both embedded as hex under `tests/fixtures`:
//!
//! - `auenc_c*.au.hex`: the exact files the upstream test produces for its
//!   accepted cases: a 32-byte AU header (24-byte fixed header + 8 annotation
//!   NULs, header size 32) followed by the 80-byte zero payload, with the data
//!   size patched to 80 by `au_write_trailer` (the dynamic AVIO buffer is
//!   seekable). They were constructed independently from `au.c`'s header
//!   layout and verified with ffprobe 9.1, which reports the tag, `bit_rate`
//!   and `duration_ts` recorded below for every one of them.
//! - `g726_cs*.au.hex`: real files muxed by system ffmpeg 9.1
//!   (`ffmpeg -f lavfi -i anullsrc=r=8000:cl=mono -c:a adpcm_g726le
//!   -code_size N -f au`). They pin the mono G.726LE tag selection to the
//!   actual upstream muxer output (the upstream encoder is mono-only, so the
//!   stereo rows of the matrix can only be exercised through the muxer API).

use rustmpeg_formats_au::AuDemuxer;
use rustmpeg_formats_au::auenc::{CASES, demux_case, mux_case, mux_case_with_payload, run_all};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

/// `auenc`'s printed lines, in `main` order. The `tag=`/`read_*`/`duration`
/// values are fixed by `au.c` + `pcm.c`; tag, `bit_rate` and duration were
/// cross-checked with ffprobe 9.1 on the embedded buffers (ffprobe does not
/// expose `bits_per_coded_sample`, and reports `bits_per_sample` from
/// `av_get_bits_per_sample()`, which is 0 for G.726).
const EXPECTED_LINES: [&str; 12] = [
    "channels=1 bps=2 bit_rate=0 tag=37 32 36 32 read_bps=2 read_bit_rate=16000 duration=320",
    "channels=1 bps=3 bit_rate=0 tag=00 00 00 19 read_bps=3 read_bit_rate=24000 duration=213",
    "channels=1 bps=4 bit_rate=0 tag=00 00 00 17 read_bps=4 read_bit_rate=32000 duration=160",
    "channels=1 bps=5 bit_rate=0 tag=00 00 00 1a read_bps=5 read_bit_rate=40000 duration=128",
    "channels=1 bps=0 bit_rate=16000 tag=37 32 36 32 read_bps=2 read_bit_rate=16000 duration=320",
    "channels=1 bps=0 bit_rate=40000 tag=00 00 00 1a read_bps=5 read_bit_rate=40000 duration=128",
    "channels=1 bps=1 bit_rate=0 rejected",
    "channels=1 bps=0 bit_rate=0 rejected",
    "channels=2 bps=2 bit_rate=32000 tag=37 32 36 32 read_bps=2 read_bit_rate=32000 duration=160",
    "channels=2 bps=0 bit_rate=32000 tag=37 32 36 32 read_bps=2 read_bit_rate=32000 duration=160",
    "channels=2 bps=4 bit_rate=64000 tag=00 00 00 17 read_bps=4 read_bit_rate=64000 duration=80",
    "channels=2 bps=0 bit_rate=64000 tag=00 00 00 17 read_bps=4 read_bit_rate=64000 duration=80",
];

#[test]
fn auenc_matrix_matches_upstream_output() {
    let expected: Vec<String> = EXPECTED_LINES.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(run_all(), expected);
    // The matrix really is the upstream one (12 rows, 2 rejected).
    assert_eq!(CASES.len(), 12);
    assert_eq!(
        run_all().iter().filter(|l| l.ends_with("rejected")).count(),
        2
    );
}

struct CaseFixture {
    hex: &'static str,
    channels: i32,
    bps: i32,
    bit_rate: i64,
    tag: [u8; 4],
    read_bps: i32,
    read_bit_rate: i64,
    duration: i64,
}

const CASE_FIXTURES: &[CaseFixture] = &[
    CaseFixture {
        hex: "tests/fixtures/auenc_c01.au.hex",
        channels: 1,
        bps: 2,
        bit_rate: 0,
        tag: [0x37, 0x32, 0x36, 0x32],
        read_bps: 2,
        read_bit_rate: 16_000,
        duration: 320,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c02.au.hex",
        channels: 1,
        bps: 3,
        bit_rate: 0,
        tag: [0x00, 0x00, 0x00, 0x19],
        read_bps: 3,
        read_bit_rate: 24_000,
        duration: 213,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c03.au.hex",
        channels: 1,
        bps: 4,
        bit_rate: 0,
        tag: [0x00, 0x00, 0x00, 0x17],
        read_bps: 4,
        read_bit_rate: 32_000,
        duration: 160,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c04.au.hex",
        channels: 1,
        bps: 5,
        bit_rate: 0,
        tag: [0x00, 0x00, 0x00, 0x1a],
        read_bps: 5,
        read_bit_rate: 40_000,
        duration: 128,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c05.au.hex",
        channels: 1,
        bps: 0,
        bit_rate: 16_000,
        tag: [0x37, 0x32, 0x36, 0x32],
        read_bps: 2,
        read_bit_rate: 16_000,
        duration: 320,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c06.au.hex",
        channels: 1,
        bps: 0,
        bit_rate: 40_000,
        tag: [0x00, 0x00, 0x00, 0x1a],
        read_bps: 5,
        read_bit_rate: 40_000,
        duration: 128,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c09.au.hex",
        channels: 2,
        bps: 2,
        bit_rate: 32_000,
        tag: [0x37, 0x32, 0x36, 0x32],
        read_bps: 2,
        read_bit_rate: 32_000,
        duration: 160,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c10.au.hex",
        channels: 2,
        bps: 0,
        bit_rate: 32_000,
        tag: [0x37, 0x32, 0x36, 0x32],
        read_bps: 2,
        read_bit_rate: 32_000,
        duration: 160,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c11.au.hex",
        channels: 2,
        bps: 4,
        bit_rate: 64_000,
        tag: [0x00, 0x00, 0x00, 0x17],
        read_bps: 4,
        read_bit_rate: 64_000,
        duration: 80,
    },
    CaseFixture {
        hex: "tests/fixtures/auenc_c12.au.hex",
        channels: 2,
        bps: 0,
        bit_rate: 64_000,
        tag: [0x00, 0x00, 0x00, 0x17],
        read_bps: 4,
        read_bit_rate: 64_000,
        duration: 80,
    },
];

#[test]
fn auenc_mux_and_demux_fixtures() {
    for f in CASE_FIXTURES {
        let oracle = load_hex(f.hex);
        assert_eq!(oracle.len(), 32 + 80, "{}: header + AU_PAYLOAD", f.hex);

        // Muxer: byte-identical to the upstream test's buffer.
        let ours = mux_case(f.channels, f.bps, f.bit_rate)
            .unwrap_or_else(|e| panic!("{}: mux rejected: {e}", f.hex));
        assert_eq!(ours, oracle, "{}: mux bytes", f.hex);

        // Demuxer: same fields the upstream test prints.
        let d = demux_case(&oracle).unwrap_or_else(|e| panic!("{}: demux: {e}", f.hex));
        assert_eq!(d.tag, f.tag, "{}: tag", f.hex);
        assert_eq!(d.read_bps, f.read_bps, "{}: read_bps", f.hex);
        assert_eq!(d.read_bit_rate, f.read_bit_rate, "{}: read_bit_rate", f.hex);
        assert_eq!(d.duration, f.duration, "{}: duration", f.hex);

        // Probe agrees the file is AU.
        assert_eq!(AuDemuxer::probe_bytes(&oracle), 100, "{}: probe", f.hex);
    }
}

struct G726Fixture {
    hex: &'static str,
    code_size: i32,
    tag: [u8; 4],
    bit_rate: i64,
    duration: i64,
}

/// Real ffmpeg 9.1 output; payload length is `file_len - 32`.
const G726_FIXTURES: &[G726Fixture] = &[
    G726Fixture {
        hex: "tests/fixtures/g726_cs2.au.hex",
        code_size: 2,
        tag: [0x37, 0x32, 0x36, 0x32],
        bit_rate: 16_000,
        duration: 80,
    },
    G726Fixture {
        hex: "tests/fixtures/g726_cs3.au.hex",
        code_size: 3,
        tag: [0x00, 0x00, 0x00, 0x19],
        bit_rate: 24_000,
        duration: 80,
    },
    G726Fixture {
        hex: "tests/fixtures/g726_cs4.au.hex",
        code_size: 4,
        tag: [0x00, 0x00, 0x00, 0x17],
        bit_rate: 32_000,
        duration: 80,
    },
    G726Fixture {
        hex: "tests/fixtures/g726_cs5.au.hex",
        code_size: 5,
        tag: [0x00, 0x00, 0x00, 0x1a],
        bit_rate: 40_000,
        duration: 80,
    },
];

#[test]
fn g726_mono_mux_header_matches_ffmpeg() {
    for f in G726_FIXTURES {
        let real = load_hex(f.hex);
        let payload = real.len() - 32;
        assert!(payload > 0, "{}", f.hex);

        // Demux the real file like ffprobe: tag, bit_rate and duration_ts.
        let d = demux_case(&real).unwrap_or_else(|e| panic!("{}: demux: {e}", f.hex));
        assert_eq!(d.tag, f.tag, "{}: tag", f.hex);
        assert_eq!(d.read_bps, f.code_size, "{}: read_bps", f.hex);
        assert_eq!(d.read_bit_rate, f.bit_rate, "{}: read_bit_rate", f.hex);
        assert_eq!(d.duration, f.duration, "{}: duration", f.hex);

        // Mux the same codecpar with an equally sized payload: the whole
        // 32-byte header must be byte-identical to the real muxer's (only the
        // encoded payload differs, since this crate does not encode G.726).
        let zeros = vec![0u8; payload];
        let ours = mux_case_with_payload(1, f.code_size, 0, &zeros).unwrap();
        assert_eq!(ours.len(), real.len(), "{}: length", f.hex);
        assert_eq!(&ours[..32], &real[..32], "{}: header bytes", f.hex);
        assert!(
            ours[32..].iter().all(|&b| b == 0),
            "{}: zero payload",
            f.hex
        );
    }
}

#[test]
fn auenc_mux_rejects_invalid_g726_widths() {
    // bps=1 and bps=0 with no bit_rate: EINVAL from au_g726le_tag.
    assert_eq!(mux_case(1, 1, 0).unwrap_err(), -22);
    assert_eq!(mux_case(1, 0, 0).unwrap_err(), -22);
    // bit_rate without sample_rate/channels cannot derive a width either.
    assert_eq!(mux_case(0, 0, 16000).unwrap_err(), -22);
}

#[test]
fn auenc_demux_unknown_size_duration() {
    // data_size == AU_UNKNOWN_SIZE leaves duration untouched (the fixture's
    // size word is patched, so force the unknown value like au_write_trailer
    // would not).
    let mut buf = load_hex(CASE_FIXTURES[0].hex);
    buf[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
    let d = demux_case(&buf).unwrap();
    assert_eq!(d.duration, rustmpeg_util::AV_NOPTS_VALUE);
    assert_eq!(d.read_bps, 2);
    assert_eq!(d.read_bit_rate, 16_000);
}
