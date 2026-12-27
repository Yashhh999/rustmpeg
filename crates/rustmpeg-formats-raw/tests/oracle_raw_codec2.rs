//! Differential oracle tests for the codec2 muxer and the codec2 / codec2raw
//! demuxers - port of `libavformat/codec2.c` (FFmpeg release/9.1).
//!
//! Fixtures are embedded as hex below. Every demuxable fixture is checked
//! twice:
//! * **offline** against expectations derived from the C source and the
//!   upstream mode table (frame_size / block_align / bit_rate), and
//! * **online** against a real `ffprobe` 9.1 found on `PATH` (Gyan full
//!   build). Binaries whose `-version` mentions "rustmpeg" are skipped, as
//!   are versions that are not 9.x. When no ffprobe is present the online
//!   half is skipped and the offline assertions still run.
//!
//! What the demuxer owns vs. what demux.c adds (same split as the other
//! oracle tests):
//! * `pts` / `dts` are interpolated by `compute_pkt_fields()`; codec2 does not
//!   set them, so the tests assert they stay `AV_NOPTS_VALUE`.
//! * `duration` IS set by the demuxer (`(ret / block_align) * frame_size`).
//!   For a trailing packet shorter than one `block_align` this is **0**; ffprobe
//!   later estimates `frame_size` for it, so the online duration check is
//!   skipped for that one packet (the offline check asserts the raw 0).
//! * The `AV_PKT_FLAG_KEY` flag is set by the demux core, not the demuxer;
//!   only the `CORRUPT` bit is compared (as in the iLBC/DAUD oracle tests).
//!
//! Byte-exact mux replay: feeding the demuxed packets back through
//! [`Codec2Muxer`] must reproduce every fixture byte for byte (the muxer just
//! writes magic + extradata + raw packets).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_CODEC2, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::codec2::{
    codec2_make_extradata, codec2_mode_block_align, codec2_mode_bit_rate,
    codec2_mode_frame_size, codec2_mode_from_extradata, codec2_probe, Codec2Demuxer, Codec2Muxer,
    Codec2RawDemuxer, CODEC2_EXTRADATA_SIZE, CODEC2_HEADER_SIZE, CODEC2_MAGIC,
};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AV_SAMPLE_FMT_S16, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AVPacket, AVRational, pkt_flag,
};

// ---------------------------------------------------------------------------
// Fixture loading
// ---------------------------------------------------------------------------

fn from_hex(hex: &str) -> Vec<u8> {
    // Fixtures are continuous hex strings (no whitespace); tolerate whitespace
    // anyway and parse two characters per byte.
    let cleaned: String = hex.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(cleaned.len() % 2, 0, "odd hex length");
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for i in (0..cleaned.len()).step_by(2) {
        out.push(
            u8::from_str_radix(&cleaned[i..i + 2], 16)
                .unwrap_or_else(|e| panic!("bad hex pair {:?}: {e}", &cleaned[i..i + 2])),
        );
    }
    out
}

fn assert_bytes_eq(label: &str, got: &[u8], want: &[u8]) {
    if got != want {
        let off = got.iter().zip(want).position(|(a, b)| a != b);
        panic!(
            "{label}: bytes differ at {off:?} (len {} vs {})",
            got.len(),
            want.len()
        );
    }
}

// ---------------------------------------------------------------------------
// ffprobe discovery + invocation (mirrors tests/oracle_raw_batch.rs)
// ---------------------------------------------------------------------------

/// Walk `PATH` for `ffprobe`, skipping rustmpeg shadow builds and non-9.x.
fn find_ffprobe() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&candidate).arg("-version").output() else {
                continue;
            };
            let mut txt = String::new();
            txt.push_str(&String::from_utf8_lossy(&out.stdout));
            txt.push_str(&String::from_utf8_lossy(&out.stderr));
            let lower = txt.to_ascii_lowercase();
            if lower.contains("rustmpeg") {
                continue;
            }
            if lower.contains("ffprobe version") && lower.contains("9.") {
                return Some(candidate);
            }
        }
    }
    None
}

fn tmpdir() -> PathBuf {
    // Unique per call: parallel tests must not share (and then delete) a dir.
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let base = std::env::var_os("TEMP")
        .or_else(|| std::env::var_os("TMP"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = base.join(format!(
        "rustmpeg_codec2_{}_{}_{}",
        std::process::id(),
        nanos,
        n
    ));
    fs::create_dir_all(&d).unwrap_or_else(|e| panic!("create {d:?}: {e}"));
    d
}

fn write_tmp(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, data).unwrap();
    p
}

fn parse_kv(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some((k, v)) = line.split_once('=') {
            out.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    out
}

fn get<'a>(kvs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// `ffprobe -show_streams` as key/value pairs (empty on failure).
fn ffprobe_streams(ffprobe: &Path, file: &Path, extra: &[&str]) -> Option<Vec<(String, String)>> {
    let mut cmd = Command::new(ffprobe);
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,codec_type,sample_rate,channels,channel_layout,sample_fmt,bit_rate,time_base,extradata_size",
        "-of",
        "default=noprint_wrappers=1:nokey=0",
    ]);
    cmd.args(extra);
    cmd.arg(file);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(parse_kv(&String::from_utf8_lossy(&out.stdout)))
}

/// `ffprobe -show_packets` as csv rows:
/// `stream_index,pts,dts,duration,size,pos,flags` (empty on failure).
fn ffprobe_packets(ffprobe: &Path, file: &Path, extra: &[&str]) -> Option<Vec<Vec<String>>> {
    let mut cmd = Command::new(ffprobe);
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "packet=stream_index,pts,dts,duration,size,pos,flags",
        "-of",
        "csv=p=0",
    ]);
    cmd.args(extra);
    cmd.arg(file);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let rows = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|s| s.trim().to_string()).collect())
        .collect();
    Some(rows)
}

// ---------------------------------------------------------------------------
// Upstream mode table (ground truth, verified against ffprobe 9.1):
// (frame_size, block_align, bit_rate) indexed by mode 0..=8.
// ---------------------------------------------------------------------------

const MODE_TABLE: [(i32, i32, i32); 9] = [
    (160, 8, 3200), // 3200
    (160, 6, 2400), // 2400
    (320, 8, 1600), // 1600
    (320, 7, 1400), // 1400
    (320, 7, 1400), // 1300 nominal: 52 bits/frame -> 7 bytes -> 1400 bit/s
    (320, 6, 1200), // 1200
    (320, 4, 800),  // 700
    (320, 4, 800),  // 700B
    (320, 4, 800),  // 700C
];

/// A `.c2` fixture: 7-byte header + `full_frames` whole frames + `partial`
/// trailing bytes. `probe` / `header_err` are the expected demuxer results.
struct C2Fixture {
    name: &'static str,
    hex: &'static str,
    len: usize,
    probe: i32,
    header_err: Option<i32>,
    /// `Some(mode)` when the header is accepted (drives the stream checks).
    mode: Option<i32>,
    full_frames: usize,
    partial: usize,
}

const C2_FIXTURES: &[C2Fixture] = &[
    C2Fixture {
        name: "c2_m0_5frames",
        hex: "C0DEC2000800005A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A",
        len: 47,
        probe: 51,
        header_err: None,
        mode: Some(0),
        full_frames: 5,
        partial: 0,
    },
    C2Fixture {
        name: "c2_m8_7frames",
        hex: "C0DEC20008080033333333333333333333333333333333333333333333333333333333",
        len: 35,
        probe: 51,
        header_err: None,
        mode: Some(8),
        full_frames: 7,
        partial: 0,
    },
    C2Fixture {
        name: "c2_m3_partial",
        hex: "C0DEC200080300111111111111111111111111111111111111111111111111111111111111111111111111111111111111777777",
        len: 52,
        probe: 51,
        header_err: None,
        mode: Some(3),
        full_frames: 6,
        partial: 3,
    },
    C2Fixture {
        name: "c2_hdr_only",
        hex: "C0DEC200080000",
        len: 7,
        probe: 51,
        header_err: None,
        mode: Some(0),
        full_frames: 0,
        partial: 0,
    },
    // minor 7: probe rejects (minor < 8) but read_header only checks major.
    C2Fixture {
        name: "c2_minor7",
        hex: "C0DEC2000700005A5A5A5A5A5A5A5A",
        len: 15,
        probe: 0,
        header_err: None,
        mode: Some(0),
        full_frames: 1,
        partial: 0,
    },
    C2Fixture {
        name: "c2_bad_magic",
        hex: "00DEC2000800005A5A5A5A5A5A5A5A",
        len: 15,
        probe: 0,
        header_err: Some(AVERROR_INVALIDDATA),
        mode: None,
        full_frames: 0,
        partial: 0,
    },
    C2Fixture {
        name: "c2_bad_major",
        hex: "C0DEC2010800005A5A5A5A5A5A5A5A",
        len: 15,
        probe: 0,
        header_err: Some(AVERROR_PATCHWELCOME),
        mode: None,
        full_frames: 0,
        partial: 0,
    },
    // mode 9: probe accepts (mode byte unchecked) but read_header_common fails.
    C2Fixture {
        name: "c2_mode9",
        hex: "C0DEC2000809005A5A5A5A5A5A5A5A",
        len: 15,
        probe: 51,
        header_err: Some(AVERROR_INVALIDDATA),
        mode: None,
        full_frames: 0,
        partial: 0,
    },
    C2Fixture {
        name: "c2_short5",
        hex: "C0DEC20008",
        len: 5,
        probe: 51,
        header_err: Some(AVERROR_INVALIDDATA),
        mode: None,
        full_frames: 0,
        partial: 0,
    },
    C2Fixture {
        name: "c2_empty",
        hex: "",
        len: 0,
        probe: 0,
        header_err: Some(AVERROR_INVALIDDATA),
        mode: None,
        full_frames: 0,
        partial: 0,
    },
    // Genuine libcodec2-encoded files (ffmpeg -c:a libcodec2 -mode N).
    C2Fixture {
        name: "real_mode0",
        hex: "C0DEC200080000C02D631B5CE4633AC001C6005AAF7FFDCF9162029B86D5FFDB01C600D8AFFFFDCF03000016B06A10C584EF0194BDEB5AC381C6005AAF7FFDCE9162029B86D5FFDB01C600D8AFFFFDCF03000016B06A10",
        len: 87,
        probe: 51,
        header_err: None,
        mode: Some(0),
        full_frames: 10,
        partial: 0,
    },
    C2Fixture {
        name: "real_mode3",
        hex: "C0DEC200080300FAFBF26000321AFDB8126000121AD17C306001677EEE77877032C5F6EC749C6001601E",
        len: 42,
        probe: 51,
        header_err: None,
        mode: Some(3),
        full_frames: 5,
        partial: 0,
    },
    C2Fixture {
        name: "real_mode8",
        hex: "C0DEC200080800241B9010245A9610245A9110245A9180245A9160",
        len: 27,
        probe: 51,
        header_err: None,
        mode: Some(8),
        full_frames: 5,
        partial: 0,
    },
];

/// Expected demuxer packets for a fixture: whole frames then an optional
/// trailing partial. The partial carries the demuxer's raw duration 0.
fn expected_packets(f: &C2Fixture) -> Vec<(usize, i64, i64, bool)> {
    let Some(mode) = f.mode else {
        return Vec::new();
    };
    let (frame_size, block_align, _) = MODE_TABLE[mode as usize];
    let mut out = Vec::new();
    for i in 0..f.full_frames {
        out.push((
            block_align as usize,
            CODEC2_HEADER_SIZE + i as i64 * i64::from(block_align),
            i64::from(frame_size),
            false,
        ));
    }
    if f.partial > 0 {
        out.push((
            f.partial,
            CODEC2_HEADER_SIZE + f.full_frames as i64 * i64::from(block_align),
            0,
            true,
        ));
    }
    out
}

/// Demux a whole fixture with a fresh context; returns (ctx, packets, end).
fn demux_all(
    demux: &mut dyn InputFormat,
    data: &[u8],
) -> (AVFormatContext, Vec<AVPacket>, i32) {
    let mut ctx = AVFormatContext::new("x.c2");
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("header error {e}"));
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    (ctx, packets, end)
}

/// Offline stream-field checks against the upstream mode table. `extradata`
/// is the file's own header bytes [3..7] (a minor-7 file keeps minor=7, so it
/// is not always `codec2_make_extradata(mode)`).
fn check_stream(f: &C2Fixture, st: &rustmpeg_format_core::context::AVStream, extradata: &[u8]) {
    let mode = f.mode.unwrap();
    let (frame_size, block_align, bit_rate) = MODE_TABLE[mode as usize];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_CODEC2, "{}: id", f.name);
    assert_eq!(st.codecpar.sample_rate, 8000, "{}: rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: ch", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{}: mask", f.name);
    assert_eq!(st.codecpar.format, AV_SAMPLE_FMT_S16, "{}: fmt", f.name);
    assert_eq!(st.codecpar.bit_rate, i64::from(bit_rate), "{}: bit_rate", f.name);
    assert_eq!(st.codecpar.frame_size, frame_size, "{}: frame_size", f.name);
    assert_eq!(st.codecpar.block_align, block_align, "{}: block_align", f.name);
    assert_eq!(st.codecpar.extradata, extradata, "{}: extradata", f.name);
    assert_eq!(st.time_base, AVRational::new(1, 8000), "{}: tb", f.name);
    assert_eq!(st.pts_wrap_bits, 64, "{}: wrap", f.name);
}

/// Online stream-field differential against real ffprobe 9.1.
fn check_stream_online(
    f: &C2Fixture,
    st: &rustmpeg_format_core::context::AVStream,
    kv: &[(String, String)],
) {
    let mode = f.mode.unwrap();
    let (_, _, bit_rate) = MODE_TABLE[mode as usize];
    assert_eq!(get(kv, "codec_name"), Some("codec2"), "{}: ref codec", f.name);
    assert_eq!(get(kv, "codec_type"), Some("audio"), "{}: ref type", f.name);
    assert_eq!(get(kv, "sample_rate"), Some("8000"), "{}: ref rate", f.name);
    assert_eq!(get(kv, "channels"), Some("1"), "{}: ref ch", f.name);
    assert_eq!(get(kv, "channel_layout"), Some("mono"), "{}: ref layout", f.name);
    assert_eq!(get(kv, "sample_fmt"), Some("s16"), "{}: ref fmt", f.name);
    assert_eq!(get(kv, "extradata_size"), Some("4"), "{}: ref extra", f.name);
    assert_eq!(get(kv, "time_base"), Some("1/8000"), "{}: ref tb", f.name);
    assert_eq!(
        get(kv, "bit_rate").and_then(|v| v.parse::<i64>().ok()),
        Some(i64::from(bit_rate)),
        "{}: ref bit_rate",
        f.name
    );
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_CODEC2, "{}: id", f.name);
}

#[test]
fn oracle_codec2_demux_mux() {
    let ffprobe = find_ffprobe();
    if ffprobe.is_none() {
        eprintln!("skip online: ffprobe 9.1 not found on PATH");
    }
    let dir = tmpdir();

    for f in C2_FIXTURES {
        let data = from_hex(f.hex);
        assert_eq!(data.len(), f.len, "{}: fixture length", f.name);
        let mut demux = Codec2Demuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new("x.c2");
        let mut io = MemoryIo::from_slice(&data);
        let herr = demux.read_header(&mut ctx, &mut io);
        assert_eq!(herr.err(), f.header_err, "{}: header error", f.name);

        if let Some(err) = f.header_err {
            // ffprobe must also reject the file.
            if let Some(fp) = &ffprobe {
                let path = write_tmp(&dir, &format!("{}.c2", f.name), &data);
                let out = Command::new(fp)
                    .args(["-v", "error", "-f", "codec2", path.to_str().unwrap()])
                    .output()
                    .unwrap();
                assert_ne!(out.status.code().unwrap_or(0), 0, "{}: ffprobe rc", f.name);
            }
            continue;
        }

        assert_eq!(ctx.format_name, "codec2", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "codec2 .c2 demuxer", "{}: long name", f.name);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        check_stream(f, &ctx.streams[0], &data[3..7]);
        assert_eq!(demux.data_offset(), CODEC2_HEADER_SIZE, "{}: data_offset", f.name);

        // packets (offline)
        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF, "{}: end", f.name);
        let want = expected_packets(f);
        assert_eq!(packets.len(), want.len(), "{}: packet count", f.name);
        for (i, (p, (size, pos, dur, corrupt))) in packets.iter().zip(&want).enumerate() {
            assert_eq!(p.stream_index, 0, "{}: pkt {i} stream", f.name);
            assert_eq!(p.size(), *size, "{}: pkt {i} size", f.name);
            assert_eq!(p.pos, *pos, "{}: pkt {i} pos", f.name);
            assert_eq!(p.duration, *dur, "{}: pkt {i} duration", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                *corrupt,
                "{}: pkt {i} corrupt",
                f.name
            );
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {i} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {i} dts", f.name);
        }

        // online differential + byte-exact mux roundtrip
        if let Some(fp) = &ffprobe {
            let path = write_tmp(&dir, &format!("{}.c2", f.name), &data);
            let extra = ["-f", "codec2"];
            if let Some(kv) = ffprobe_streams(fp, &path, &extra) {
                check_stream_online(f, &ctx.streams[0], &kv);
            }
            if let Some(rows) = ffprobe_packets(fp, &path, &extra) {
                assert_eq!(rows.len(), packets.len(), "{}: ref pkt count", f.name);
                for (i, (row, p)) in rows.iter().zip(&packets).enumerate() {
                    // csv: stream_index,pts,dts,duration,size,pos,flags
                    let size: usize = row[4].parse().unwrap();
                    let pos: i64 = row[5].parse().unwrap();
                    let ref_corrupt = row[6].contains('C');
                    assert_eq!(size, p.size(), "{}: ref pkt {i} size", f.name);
                    assert_eq!(pos, p.pos, "{}: ref pkt {i} pos", f.name);
                    assert_eq!(
                        ref_corrupt,
                        p.flags & pkt_flag::CORRUPT != 0,
                        "{}: ref pkt {i} corrupt",
                        f.name
                    );
                    // duration: skip the trailing partial (demuxer 0, ffprobe
                    // estimates frame_size via compute_pkt_fields).
                    if p.duration > 0 {
                        let dur: i64 = row[3].parse().unwrap();
                        assert_eq!(dur, p.duration, "{}: ref pkt {i} duration", f.name);
                    }
                }
            }
        }

        // byte-exact remux
        let mut out_ctx = AVFormatContext::new("out.c2");
        out_ctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
        let mut out = MemoryIo::new_writable();
        let mut mux = Codec2Muxer::new();
        mux.write_header(&mut out_ctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: mux header {e}", f.name));
        for (i, p) in packets.iter().enumerate() {
            mux.write_packet(&mut out_ctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: mux pkt {i} {e}", f.name));
        }
        mux.write_trailer(&mut out_ctx, &mut out).unwrap();
        assert_bytes_eq(f.name, &out.into_bytes(), &data);
    }

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// codec2raw (no header; mandatory mode option)
// ---------------------------------------------------------------------------

struct RawFixture {
    name: &'static str,
    hex: &'static str,
    len: usize,
    mode: i32,
    full_frames: usize,
}

const RAW_FIXTURES: &[RawFixture] = &[
    RawFixture {
        name: "raw_m0",
        hex: "5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5A",
        len: 40,
        mode: 0,
        full_frames: 5,
    },
    RawFixture {
        name: "raw_m8",
        hex: "33333333333333333333333333333333333333333333333333333333",
        len: 28,
        mode: 8,
        full_frames: 7,
    },
];

#[test]
fn oracle_codec2raw_demux() {
    let ffprobe = find_ffprobe();
    let dir = tmpdir();
    for f in RAW_FIXTURES {
        let data = from_hex(f.hex);
        assert_eq!(data.len(), f.len, "{}: length", f.name);
        let mut demux = Codec2RawDemuxer::new();
        assert_eq!(demux.probe(&data), 0, "{}: no probe", f.name);
        assert_eq!(demux.mode(), -1, "{}: default mode", f.name);
        demux.set_mode(f.mode);
        let (ctx, packets, end) = demux_all(&mut demux, &data);
        assert_eq!(end, AVERROR_EOF, "{}: end", f.name);
        assert_eq!(ctx.format_name, "codec2raw", "{}: format", f.name);
        assert_eq!(ctx.format_long_name, "raw codec2 demuxer", "{}: long", f.name);
        let (frame_size, block_align, bit_rate) = MODE_TABLE[f.mode as usize];
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_CODEC2, "{}: id", f.name);
        assert_eq!(st.codecpar.bit_rate, i64::from(bit_rate), "{}: bit_rate", f.name);
        assert_eq!(st.codecpar.frame_size, frame_size, "{}: frame_size", f.name);
        assert_eq!(st.codecpar.block_align, block_align, "{}: block_align", f.name);
        assert_eq!(st.codecpar.extradata, codec2_make_extradata(f.mode).to_vec(), "{}: extra", f.name);
        assert_eq!(packets.len(), f.full_frames, "{}: pkt count", f.name);
        for (i, p) in packets.iter().enumerate() {
            assert_eq!(p.size(), block_align as usize, "{}: pkt {i} size", f.name);
            assert_eq!(p.pos, i as i64 * i64::from(block_align), "{}: pkt {i} pos", f.name);
            assert_eq!(p.duration, i64::from(frame_size), "{}: pkt {i} dur", f.name);
        }

        if let Some(fp) = &ffprobe {
            let path = write_tmp(&dir, &format!("{}.raw", f.name), &data);
            let mode_str = f.mode.to_string();
            let extra = ["-f", "codec2raw", "-mode", mode_str.as_str()];
            if let Some(kv) = ffprobe_streams(fp, &path, &extra) {
                assert_eq!(get(&kv, "codec_name"), Some("codec2"), "{}: ref codec", f.name);
                assert_eq!(get(&kv, "sample_rate"), Some("8000"), "{}: ref rate", f.name);
                assert_eq!(
                    get(&kv, "bit_rate").and_then(|v| v.parse::<i64>().ok()),
                    Some(i64::from(bit_rate)),
                    "{}: ref br",
                    f.name
                );
            }
            if let Some(rows) = ffprobe_packets(fp, &path, &extra) {
                assert_eq!(rows.len(), packets.len(), "{}: ref pkt count", f.name);
                for (i, (row, p)) in rows.iter().zip(&packets).enumerate() {
                    assert_eq!(row[4].parse::<usize>().unwrap(), p.size(), "{}: ref pkt {i} size", f.name);
                    assert_eq!(row[5].parse::<i64>().unwrap(), p.pos, "{}: ref pkt {i} pos", f.name);
                }
            }
        }
    }

    // mode is mandatory: -1 -> EINVAL.
    let mut demux = Codec2RawDemuxer::new();
    let mut ctx = AVFormatContext::new("x");
    let mut io = MemoryIo::from_slice(&[0x5Au8; 40]);
    assert_eq!(demux.read_header(&mut ctx, &mut io), Err(-22), "mode unset");
    // mode 9 -> INVALIDDATA (read_header_common collapses the mode table).
    let mut demux = Codec2RawDemuxer::new();
    demux.set_mode(9);
    let mut ctx = AVFormatContext::new("x");
    let mut io = MemoryIo::from_slice(&[0x5Au8; 40]);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io),
        Err(AVERROR_INVALIDDATA),
        "mode 9"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// frames_per_packet option
// ---------------------------------------------------------------------------

#[test]
fn oracle_codec2_frames_per_packet() {
    let data = from_hex(C2_FIXTURES[0].hex); // c2_m0_5frames: 40 payload bytes
    let ffprobe = find_ffprobe();
    let dir = tmpdir();

    let mut demux = Codec2Demuxer::new();
    demux.set_frames_per_packet(3);
    let (_, packets, end) = demux_all(&mut demux, &data);
    assert_eq!(end, AVERROR_EOF);
    // 24 bytes (3 frames, dur 480) then 16 bytes (2 frames, dur 320, short -> corrupt)
    assert_eq!(packets.len(), 2);
    assert_eq!((packets[0].size(), packets[0].duration), (24, 480));
    assert_eq!(packets[0].flags & pkt_flag::CORRUPT, 0);
    assert_eq!((packets[1].size(), packets[1].duration), (16, 320));
    assert_ne!(packets[1].flags & pkt_flag::CORRUPT, 0);

    if let Some(fp) = &ffprobe {
        let path = write_tmp(&dir, "fpp.c2", &data);
        let extra = ["-f", "codec2", "-frames_per_packet", "3"];
        if let Some(rows) = ffprobe_packets(fp, &path, &extra) {
            assert_eq!(rows.len(), 2, "ref fpp pkt count");
            assert_eq!(rows[0][4].parse::<usize>().unwrap(), 24);
            assert_eq!(rows[0][3].parse::<i64>().unwrap(), 480);
            assert_eq!(rows[1][4].parse::<usize>().unwrap(), 16);
            assert_eq!(rows[1][3].parse::<i64>().unwrap(), 320);
            assert!(rows[1][6].contains('C'));
        }
    }

    // frames_per_packet <= 0 -> EINVAL.
    let mut demux = Codec2Demuxer::new();
    demux.set_frames_per_packet(0);
    let mut ctx = AVFormatContext::new("x");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).err(), Some(-22));

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// mux header validation + pure helper oracles (full paths)
// ---------------------------------------------------------------------------

#[test]
fn oracle_codec2_mux_validation() {
    // extradata must be exactly CODEC2_EXTRADATA_SIZE bytes.
    for bad_len in [0usize, 3, 5] {
        let mut ctx = AVFormatContext::new("bad");
        ctx.new_stream().codecpar.extradata = vec![0u8; bad_len];
        assert_eq!(
            Codec2Muxer::new().write_header(&mut ctx, &mut MemoryIo::new_writable()),
            Err(-22),
            "extradata len {bad_len}"
        );
    }
    // no stream -> EINVAL (upstream dereferences streams[0]).
    let mut ctx = AVFormatContext::new("none");
    assert_eq!(
        Codec2Muxer::new().write_header(&mut ctx, &mut MemoryIo::new_writable()),
        Err(-22)
    );
    // write_packet is a raw passthrough (ff_raw_write_packet).
    let mut ctx = AVFormatContext::new("x");
    ctx.new_stream();
    let mut out = MemoryIo::new_writable();
    let pkt = AVPacket::new(&[1, 2, 3, 4]);
    Codec2Muxer::new()
        .write_packet(&mut ctx, &mut out, &pkt)
        .unwrap();
    assert_eq!(out.into_bytes(), vec![1, 2, 3, 4]);
    // write_header emits magic + extradata.
    let mut ctx = AVFormatContext::new("x");
    ctx.new_stream().codecpar.extradata = codec2_make_extradata(4).to_vec();
    let mut out = MemoryIo::new_writable();
    Codec2Muxer::new().write_header(&mut ctx, &mut out).unwrap();
    let mut want = vec![0xC0, 0xDE, 0xC2];
    want.extend_from_slice(&[0, 8, 4, 0]);
    assert_eq!(out.into_bytes(), want);
}

#[test]
fn oracle_codec2_helpers() {
    // constants
    assert_eq!(CODEC2_MAGIC, 0xC0DEC2);
    assert_eq!(CODEC2_HEADER_SIZE, 7);
    assert_eq!(CODEC2_EXTRADATA_SIZE, 4);

    // mode tables for every mode, plus out-of-range -> 0.
    for mode in 0..=8 {
        let (fs, ba, br) = MODE_TABLE[mode as usize];
        assert_eq!(codec2_mode_frame_size(mode), fs, "mode {mode}");
        assert_eq!(codec2_mode_block_align(mode), ba, "mode {mode}");
        assert_eq!(codec2_mode_bit_rate(mode), br, "mode {mode}");
    }
    for mode in [-1, 9, 255] {
        assert_eq!(codec2_mode_frame_size(mode), 0);
        assert_eq!(codec2_mode_block_align(mode), 0);
        assert_eq!(codec2_mode_bit_rate(mode), 0);
    }

    // extradata make/parse roundtrip + int->u8 truncation.
    for mode in 0..=8 {
        let ed = codec2_make_extradata(mode);
        assert_eq!(ed, [0, 8, mode as u8, 0]);
        assert_eq!(codec2_mode_from_extradata(&ed), mode as u8);
    }
    assert_eq!(codec2_make_extradata(0x109)[2], 0x09);

    // probe: magic + major + minor>=8 -> 51; mode byte is irrelevant.
    let mut hdr = [0u8; 7];
    hdr[..3].copy_from_slice(&[0xC0, 0xDE, 0xC2]);
    hdr[3] = 0;
    hdr[4] = 8;
    assert_eq!(codec2_probe(&hdr), 51);
    hdr[5] = 9;
    assert_eq!(codec2_probe(&hdr), 51);
    hdr[5] = 0;
    hdr[4] = 7;
    assert_eq!(codec2_probe(&hdr), 0);
    hdr[4] = 8;
    hdr[3] = 1;
    assert_eq!(codec2_probe(&hdr), 0);
    hdr[3] = 0;
    hdr[0] = 0;
    assert_eq!(codec2_probe(&hdr), 0);
    assert_eq!(codec2_probe(&[]), 0);
    assert_eq!(codec2_probe(&[0xC0, 0xDE, 0xC2, 0, 8]), 51);
}
