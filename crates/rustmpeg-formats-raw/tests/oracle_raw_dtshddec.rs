//! Oracle tests for the raw DTS-HD demuxer (`libavformat/dtshddec.c`,
//! FFmpeg release/9.1), ported into `rustmpeg-formats-raw` as the
//! `dtshddec` module.
//!
//! # Oracle
//!
//! The primary oracle is a **gcc-compiled C harness** (`dtshd/harness.c`)
//! linked against the verbatim `dtshd/dtshddec.c` and the real FFmpeg 9.1
//! static libraries. It wraps the input in a memory `AVIOContext` whose read
//! callback mimics the file protocol (`AVERROR_EOF` at end of file), calls
//! `ff_dtshd_demuxer.read_probe` / `read_header` / `read_packet` directly
//! (bypassing `demux.c`'s parser and timestamp machinery) and prints a
//! deterministic line protocol:
//!
//! ```text
//! PROBE <score>
//! OPEN <ret>
//! NSTREAMS <n>
//! STREAM <index> codec_type=.. codec_id=.. sample_rate=.. nb_channels=..
//!        ch_mask=.. initial_padding=.. trailing_padding=..
//!        bits_per_coded_sample=.. frame_size=.. block_align=..
//!        extradata_size=.. start_time=.. duration=.. time_base=../..
//!        pts_wrap_bits=.. need_parsing=.. start_skip_samples=..
//!        first_discard_sample=.. last_discard_sample=..
//! META <key>=<value>
//! PKT <ret> size=.. pos=.. pts=.. dts=.. duration=.. flags=..
//!     stream_index=.. md5=<32 hex>
//! END <ret>
//! TELL <pos>
//! EOF <0|1>
//! ```
//!
//! Every fixture is run twice: `seek` (seekable memory source) and `noseek`
//! (no seek callback, exercising the `goto break_loop` STRMDATA path). The
//! expected outputs are embedded as `dtshd/<name>_<mode>.out`; the offline
//! test replays them against the Rust port, and the live test recompiles the
//! C harness and checks the references have not rotted.
//!
//! # Fixtures
//!
//! * `xll_51_24_48_768.dtshd` — real FATE DTS-HD Master Audio file (5.1,
//!   24-bit, 48 kHz) with every chunk type: DTSHDHDR, CORESSMD, EXTSS_MD,
//!   AUPR-HDR, STRMDATA, NAVI-TBL, TIMECODE, FILEINFO, BLACKOUT.
//! * Synthetic edge cases: empty/short inputs, chunk-size bounds (0, 3, 4,
//!   2^61-1, 2^61, 2^61+1), AUPR-HDR variants (short, zero sample rate,
//!   exact 21 bytes, extra bytes, twice, huge fields), FILEINFO variants
//!   (embedded NULs, empty C string, UTF-8, truncated, > INT_MAX), unknown
//!   chunk skips, multiple STRMDATA, trailing garbage, and STRMDATA
//!   overclaiming past EOF (short packet + AV_PKT_FLAG_CORRUPT).
//!
//! # Traps covered
//!
//! * `avio_feof` is the sticky `eof_reached` latch, not `pos >= len`: a
//!   chunk header ending exactly at EOF is still processed
//!   (`chunk_size_zero`, `hdr_plus16` return AVERROR_INVALIDDATA).
//! * `avio_skip`'s int64 return truncated to C `int` (`fileinfo_huge`
//!   returns -2147483600, `fileinfo_intmax` -2147483485).
//! * `trailing_padding` i64 -> i32 truncation (`aupr_bigfields` = -131069).
//! * FILEINFO C-string semantics (`fileinfo_100` stores an empty string,
//!   `fileinfo_nul` truncates at the embedded NUL, `fileinfo_4` keeps
//!   "\t\n").
//! * Non-seekable STRMDATA jumps straight to the packet loop; a failed
//!   non-seekable skip returns AVERROR_EOF with the position unchanged.
//! * `avformat_new_stream` seeds time_base 1/90000 / pts_wrap_bits 33
//!   before the demuxer body.
//!
//! The live C-harness test skips when gcc or the FFmpeg 9.1 source/static
//! trees are unavailable (set `FFMPEG_SRC` / `FFMPEG_INST` to override the
//! default `/home/vscode/ffmpeg9{,-inst}`). The live ffprobe test skips
//! when no ffprobe 9.1 is on PATH.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::dtshddec::{dtshd_probe, DTSHDDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    hex: &'static str,
    seek: &'static str,
    noseek: &'static str,
}

macro_rules! fixtures {
    ($($name:literal),* $(,)?) => {
        &[
            $(Fixture {
                name: $name,
                hex: include_str!(concat!("dtshd/", $name, ".hex")),
                seek: include_str!(concat!("dtshd/", $name, "_seek.out")),
                noseek: include_str!(concat!("dtshd/", $name, "_noseek.out")),
            },)*
        ]
    };
}

static FIXTURES: &[Fixture] = fixtures![
    "all_types_noaupr",
    "aupr_bigfields",
    "aupr_extra",
    "aupr_ok",
    "aupr_short",
    "aupr_sr0",
    "aupr_sr1",
    "aupr_twice",
    "chunk_size_3",
    "chunk_size_4",
    "chunk_size_max",
    "chunk_size_max_minus1",
    "chunk_size_toobig",
    "chunk_size_zero",
    "empty",
    "fileinfo_100",
    "fileinfo_4",
    "fileinfo_5",
    "fileinfo_big",
    "fileinfo_huge",
    "fileinfo_intmax",
    "fileinfo_nul",
    "fileinfo_trunc",
    "fileinfo_utf8",
    "hdr_only",
    "hdr_plus16",
    "hdr_plus8",
    "magic_only",
    "strmdata_3000",
    "strmdata_first",
    "strmdata_only",
    "strmdata_overclaim",
    "strmdata_trunc",
    "strmdata_twice",
    "trailing_garbage",
    "unknown_chunks",
    "unknown_trunc",
    "xll_51_24_48_768.dtshd",
];

/// FFmpeg 9.1 ABI value of `AV_CODEC_ID_DTS` (`0x15004`). The local
/// `rustmpeg-codec-core` codec_id enum is a simplified sequential table
/// (`AV_CODEC_ID_DTS = 398`), so the C harness's numeric `codec_id` is
/// normalized to the local value before comparison. The port itself is
/// asserted to use the local constant in [`oracle_dtshd_packet_fields`].
const C_AV_CODEC_ID_DTS: i32 = 0x15004;

/// Normalize the C harness's ABI codec_id to the local enum value.
fn normalize(s: &str) -> String {
    s.replace(
        &format!("codec_id={C_AV_CODEC_ID_DTS}"),
        &format!("codec_id={}", AV_CODEC_ID_DTS),
    )
}

/// Decode a hex string (continuous or whitespace-separated).
fn hex(s: &str) -> Vec<u8> {
    let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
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

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// Rust replay: drive the port and emit the C harness line protocol.
// ---------------------------------------------------------------------------

/// AVIOContext EOF-latch wrapper (the `takdec.c` oracle pattern): C's
/// `avio_feof` returns the sticky `eof_reached` flag, set when a read comes
/// back short. The wrapper never clears the flag on seek; the demuxer's own
/// latch is only observed inside the header loop, and the packet loop starts
/// from a fresh latch (C's flag is 0 there: cleared by the final `data_start`
/// seek, or never set on the non-seekable `break_loop` path).
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

fn run_rust(data: &[u8], seekable: bool) -> String {
    let mut out = String::new();
    out.push_str(&format!("PROBE {}\n", dtshd_probe(data)));

    let mut demux = DTSHDDemuxer::new();
    let mut ctx = AVFormatContext::new("oracle.dtshd");
    let mut io = MemoryIo::from_slice(data);

    let ret = demux.read_header_seekable(&mut ctx, &mut io, seekable);
    let open_ret = match &ret {
        Ok(()) => 0,
        Err(e) => *e,
    };
    out.push_str(&format!("OPEN {}\n", open_ret));
    out.push_str(&format!("NSTREAMS {}\n", ctx.streams.len()));
    for st in &ctx.streams {
        out.push_str(&format!(
            "STREAM {} codec_type={} codec_id={} sample_rate={} nb_channels={} ch_mask={} initial_padding={} trailing_padding={} bits_per_coded_sample={} frame_size={} block_align={} extradata_size={} start_time={} duration={} time_base={}/{} pts_wrap_bits={} need_parsing={} start_skip_samples={} first_discard_sample={} last_discard_sample={}\n",
            st.index,
            st.codecpar.codec_type,
            st.codecpar.codec_id,
            st.codecpar.sample_rate,
            st.codecpar.ch_layout.nb_channels,
            st.codecpar.ch_layout.mask,
            st.codecpar.initial_padding,
            st.codecpar.trailing_padding,
            st.codecpar.bits_per_coded_sample,
            st.codecpar.frame_size,
            st.codecpar.block_align,
            st.codecpar.extradata.len(),
            st.start_time,
            st.duration,
            st.time_base.num,
            st.time_base.den,
            st.pts_wrap_bits,
            demux.need_parsing,
            demux.start_skip_samples,
            demux.first_discard_sample,
            demux.last_discard_sample,
        ));
    }
    if let Some(dict) = &ctx.metadata {
        for e in dict.entries() {
            out.push_str(&format!(
                "META {}={}\n",
                e.key,
                e.value.as_deref().unwrap_or_default()
            ));
        }
    }

    let eof_final;
    if ret.is_ok() {
        // C's eof_reached is 0 at the start of read_packet (cleared by the
        // final data_start seek, or never set on the break_loop path), so a
        // fresh latch models the packet loop.
        let mut eof_pkt = false;
        let mut tracked = EofTracked {
            io: &mut io,
            eof: &mut eof_pkt,
        };
        loop {
            match demux.read_packet(&mut ctx, &mut tracked) {
                Ok(pkt) => {
                    out.push_str(&format!(
                        "PKT {} size={} pos={} pts={} dts={} duration={} flags={} stream_index={} md5={}\n",
                        pkt.size(),
                        pkt.size(),
                        pkt.pos,
                        pkt.pts,
                        pkt.dts,
                        pkt.duration,
                        pkt.flags,
                        pkt.stream_index,
                        md5_hex(pkt.data()),
                    ));
                }
                Err(e) => {
                    out.push_str(&format!("END {}\n", e));
                    break;
                }
            }
        }
        eof_final = eof_pkt;
    } else {
        eof_final = demux.eof_reached;
    }
    out.push_str(&format!("TELL {}\n", io.avio_tell()));
    out.push_str(&format!("EOF {}\n", i32::from(eof_final)));
    out
}

// ---------------------------------------------------------------------------
// Offline oracle
// ---------------------------------------------------------------------------

#[test]
fn oracle_dtshd_demux() {
    for f in FIXTURES {
        let data = hex(f.hex);
        for (mode, seekable, expected) in [("seek", true, f.seek), ("noseek", false, f.noseek)] {
            let got = run_rust(&data, seekable);
            assert_eq!(
                got,
                normalize(expected),
                "{} [{}]: Rust port vs C harness reference",
                f.name,
                mode
            );
        }
    }
}

#[test]
fn oracle_dtshd_trait_and_probe() {
    let data = hex(FIXTURES
        .iter()
        .find(|f| f.name == "xll_51_24_48_768.dtshd")
        .unwrap()
        .hex);
    let demux = DTSHDDemuxer::new();
    assert_eq!(demux.name(), "dtshd");
    assert_eq!(demux.long_name(), "raw DTS-HD");
    assert_eq!(demux.probe(&data), 100);
    assert_eq!(DTSHDDemuxer::probe_bytes(&data), 100);
    assert_eq!(dtshd_probe(&data), 100);

    // Probe reads past the end see zero fill.
    assert_eq!(dtshd_probe(&[]), 0);
    assert_eq!(dtshd_probe(&[0u8; 8]), 0);
    assert_eq!(dtshd_probe(b"DTSHDHDR"), 100);
    assert_eq!(dtshd_probe(b"DTSHDHD"), 0);
    assert_eq!(dtshd_probe(b"DTSHDHDRx"), 100);
    let mut bad = data.clone();
    bad[0] ^= 0xFF;
    assert_eq!(dtshd_probe(&bad), 0);

    // Default == new.
    assert_eq!(DTSHDDemuxer::default().data_end, 0);
}

// ---------------------------------------------------------------------------
// Live C harness (compile the verbatim dtshddec.c with gcc -O2 -fwrapv)
// ---------------------------------------------------------------------------

fn find_gcc() -> Option<PathBuf> {
    for name in ["gcc", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(name));
            }
        }
    }
    None
}

fn tmp_dir() -> PathBuf {
    let p = std::env::temp_dir()
        .join("opencode")
        .join(format!("rustmpeg_dtshddec_{}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Compile the verbatim C harness + dtshddec.c against the real FFmpeg 9.1
/// static libraries. Returns None (skip) when the toolchain or trees are
/// unavailable.
fn build_c_harness(dir: &Path) -> Option<PathBuf> {
    let gcc = find_gcc()?;
    let src = std::env::var("FFMPEG_SRC").unwrap_or_else(|_| "/home/vscode/ffmpeg9".into());
    let inst = std::env::var("FFMPEG_INST").unwrap_or_else(|_| "/home/vscode/ffmpeg9-inst".into());
    let src = PathBuf::from(src);
    let inst = PathBuf::from(inst);
    for p in [
        src.join("libavformat").join("avformat.h"),
        inst.join("include").join("libavformat").join("avformat.h"),
        inst.join("lib").join("libavformat.a"),
        inst.join("lib").join("libavcodec.a"),
        inst.join("lib").join("libavutil.a"),
    ] {
        if !p.exists() {
            eprintln!("SKIP: missing {}", p.display());
            return None;
        }
    }
    let harness_c = dir.join("harness.c");
    let dtshd_c = dir.join("dtshddec.c");
    std::fs::write(&harness_c, include_str!("dtshd/harness.c")).unwrap();
    std::fs::write(&dtshd_c, include_str!("dtshd/dtshddec.c")).unwrap();
    let exe = dir.join("harness");
    let status = Command::new(gcc)
        .args([
            "-O2",
            "-fwrapv",
            "-std=c11",
            "-DHAVE_AV_CONFIG_H",
            &format!("-I{}", src.display()),
            &format!("-I{}", src.join("libavformat").display()),
            &format!("-I{}", inst.join("include").display()),
        ])
        .arg(&harness_c)
        .arg(&dtshd_c)
        .arg(inst.join("lib").join("libavformat.a"))
        .arg(inst.join("lib").join("libavcodec.a"))
        .arg(inst.join("lib").join("libswresample.a"))
        .arg(inst.join("lib").join("libavutil.a"))
        .args([
            "-lm", "-latomic", "-lbz2", "-lz", "-lcurl", "-llzma", "-pthread",
        ])
        .arg("-o")
        .arg(&exe)
        .output()
        .ok()?;
    if !status.status.success() {
        eprintln!("SKIP: gcc failed");
        eprintln!("{}", String::from_utf8_lossy(&status.stderr));
        return None;
    }
    Some(exe)
}

#[test]
fn oracle_dtshd_c_harness_live() {
    let dir = tmp_dir();
    let Some(exe) = build_c_harness(&dir) else {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("oracle_dtshd_c_harness_live: SKIP (no gcc/FFmpeg 9.1 trees)");
        return;
    };
    for f in FIXTURES {
        let data = hex(f.hex);
        let bin = dir.join(format!("{}.bin", f.name));
        std::fs::write(&bin, &data).unwrap();
        for (mode, seekable, expected) in [("seek", "seek", f.seek), ("noseek", "noseek", f.noseek)]
        {
            let out = Command::new(&exe)
                .arg(&bin)
                .arg(seekable)
                .output()
                .unwrap_or_else(|e| panic!("{} [{}]: run harness: {e}", f.name, mode));
            assert!(
                out.status.success(),
                "{} [{}]: harness exit {:?}",
                f.name,
                mode,
                out.status.code()
            );
            let c_out = String::from_utf8_lossy(&out.stdout).into_owned();
            assert_eq!(
                c_out, *expected,
                "{} [{}]: live C harness vs embedded reference",
                f.name, mode
            );
            let rust_out = run_rust(&data, mode == "seek");
            assert_eq!(
                rust_out,
                normalize(&c_out),
                "{} [{}]: live C harness vs Rust port",
                f.name,
                mode
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Live ffprobe (end-to-end reference integrity, real fixture only)
// ---------------------------------------------------------------------------

/// Keys kept per section by [`curate_ffprobe`].
fn keep_keys(sec: &str) -> &'static [&'static str] {
    match sec {
        "FORMAT" => &[
            "format_name",
            "format_long_name",
            "start_time",
            "duration",
            "size",
            "probe_score",
        ],
        "STREAM" => &[
            "codec_name",
            "codec_type",
            "sample_rate",
            "channels",
            "initial_padding",
            "time_base",
            "start_pts",
            "start_time",
            "duration_ts",
            "duration",
            "nb_read_packets",
        ],
        "PACKET" => &[
            "codec_type",
            "stream_index",
            "pts",
            "dts",
            "duration",
            "size",
            "pos",
            "flags",
            "data_hash",
        ],
        _ => &[],
    }
}

/// Full ffprobe stdout -> curated text (TAG lines are skipped: the
/// fileinfo value contains a literal newline, and the metadata is already
/// asserted byte-exactly by the C-harness oracle).
fn curate_ffprobe(stdout: &str, stderr: &str, rc: i32) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut stack: Vec<&str> = Vec::new();
    for line in stdout.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with("[/") && s.ends_with(']') {
            stack.pop();
            out.push(s.to_string());
            continue;
        }
        if s.starts_with('[') && s.ends_with(']') {
            stack.push(&s[1..s.len() - 1]);
            out.push(s.to_string());
            continue;
        }
        if s.starts_with("DISPOSITION:") || s.starts_with("filename=") {
            continue;
        }
        if let Some((k, _)) = s.split_once('=') {
            if k.starts_with("TAG:") {
                continue;
            }
            if let Some(sec) = stack.last() {
                if keep_keys(sec).contains(&k) {
                    out.push(s.to_string());
                }
            }
        }
    }
    let mut text = out.join("\n");
    if !text.is_empty() {
        text.push('\n');
    }
    let err = stderr.trim();
    if !err.is_empty() {
        let msg = err.splitn(2, ": ").last().unwrap_or(err);
        text.push_str("[stderr]\n");
        text.push_str(msg);
        text.push('\n');
    }
    text.push_str(&format!("[rc={rc}]\n"));
    text
}

/// Walk PATH for `ffprobe` 9.1, skipping rustmpeg shadow builds.
fn find_ffprobe() -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join("ffprobe.exe");
        let cand = if cand.exists() {
            cand
        } else {
            dir.join("ffprobe")
        };
        if !cand.exists() {
            continue;
        }
        let out = Command::new(&cand).arg("-version").output().ok()?;
        let mut txt = String::new();
        txt.push_str(&String::from_utf8_lossy(&out.stdout));
        txt.push_str(&String::from_utf8_lossy(&out.stderr));
        let lower = txt.to_ascii_lowercase();
        if lower.contains("rustmpeg") {
            continue;
        }
        if lower.contains("ffprobe version") && lower.contains("9.1") {
            return Some(cand);
        }
    }
    None
}

const XLL_FFPROBE_REF: &str = r#"[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=140
flags=K__
data_hash=MD5:7e0a9de3d051026c48b6355ce8d727a2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=1164
flags=K__
data_hash=MD5:2bc73e6de6273e701e17fbd690c11ab2
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=2188
flags=K__
data_hash=MD5:dbcd1d2d8dc71684cef016dea5eb9f05
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=3212
flags=K__
data_hash=MD5:efe1729d939dc7a766b3854f33177c5b
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=4236
flags=K__
data_hash=MD5:48cf6ecb97fd606059b9d676eae5e23a
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=5260
flags=K__
data_hash=MD5:f25f080acdeee43e3cdeb6f6293dc9c9
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=6284
flags=K__
data_hash=MD5:5e79e765cd205c426b0308ebbe46dde8
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=7308
flags=K__
data_hash=MD5:90958cb683f723473451fc00cfb66ad7
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=8332
flags=K__
data_hash=MD5:28b7f979c08fae182fad6bf0b6a6878c
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=9356
flags=K__
data_hash=MD5:944fc66f795aa863175083bb4cff2286
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=10380
flags=K__
data_hash=MD5:a4d871326e840b99d3b5b086703f4053
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=11404
flags=K__
data_hash=MD5:b0a84cb58f58d5afe65c4af1d7a3ec5e
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=12428
flags=K__
data_hash=MD5:d82b6a945fd2466d3a63658df8d00ecc
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=13452
flags=K__
data_hash=MD5:ed0d244d9eb14691740560af4ffcd0cd
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=14476
flags=K__
data_hash=MD5:43fef63359c9a9566ee3405eac1c6624
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=15500
flags=K__
data_hash=MD5:364e62df7c54e172d5d3f79dce0ae2fc
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=16524
flags=K__
data_hash=MD5:ccae8ce475421e65a02e4a170e463009
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=17548
flags=K__
data_hash=MD5:01ea4a19a429e5a7a19ac8dd22e62635
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=18572
flags=K__
data_hash=MD5:b21d9973f41870d7f5a8eb4c7591be33
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=19596
flags=K__
data_hash=MD5:78dda6f91c8e14a6dd490622661d0c81
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=20620
flags=K__
data_hash=MD5:382826572a6e23471ed16f4f17468149
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=21644
flags=K__
data_hash=MD5:3c5a5c05610a8ac5164257ca5f9ef2f3
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=1024
pos=22668
flags=K__
data_hash=MD5:37d2190d3014aea67d1e776a1a5169a0
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=N/A
dts=N/A
duration=N/A
size=768
pos=23692
flags=K__
data_hash=MD5:fed0d0cd71352da1fb2357cc4fe6eb77
[/PACKET]
[STREAM]
codec_name=dts
codec_type=audio
sample_rate=48000
channels=6
initial_padding=1024
time_base=1/48000
start_pts=1024
start_time=0.021333
duration_ts=3072
duration=0.064000
nb_read_packets=24
[/STREAM]
[FORMAT]
format_name=dtshd
format_long_name=raw DTS-HD
start_time=0.021333
duration=0.064000
size=25692
probe_score=100
[/FORMAT]
[rc=0]
"#;

#[test]
fn oracle_dtshd_ffprobe_live() {
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("oracle_dtshd_ffprobe_live: no ffprobe 9.1 on PATH, skipping");
        return;
    };
    let f = FIXTURES
        .iter()
        .find(|f| f.name == "xll_51_24_48_768.dtshd")
        .unwrap();
    let data = hex(f.hex);
    let dir = tmp_dir();
    let path = dir.join("xll.dtshd");
    std::fs::write(&path, &data).unwrap();
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-show_packets",
            "-show_data_hash",
            "md5",
            "-fflags",
            "noparse",
        ])
        .arg(&path)
        .output()
        .unwrap_or_else(|e| panic!("ffprobe failed: {e}"));
    let _ = std::fs::remove_dir_all(&dir);
    let curated = curate_ffprobe(
        &String::from_utf8_lossy(&out.stdout),
        &String::from_utf8_lossy(&out.stderr),
        out.status.code().unwrap_or(-1),
    );
    assert_eq!(curated, XLL_FFPROBE_REF, "live ffprobe vs reference");
}

// ---------------------------------------------------------------------------
// Extra edge assertions (Rust-only, no C oracle needed)
// ---------------------------------------------------------------------------

#[test]
fn oracle_dtshd_packet_fields() {
    // The xll fixture: 24 packets, NOPTS timestamps, no flags, stream 0.
    let f = FIXTURES
        .iter()
        .find(|f| f.name == "xll_51_24_48_768.dtshd")
        .unwrap();
    let data = hex(f.hex);
    let mut demux = DTSHDDemuxer::new();
    let mut ctx = AVFormatContext::new("xll.dtshd");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DTS);
    assert_eq!(st.codecpar.sample_rate, 48000);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 6);
    assert_eq!(st.codecpar.ch_layout.mask, 0);
    assert_eq!(st.codecpar.initial_padding, 1024);
    assert_eq!(st.codecpar.trailing_padding, 0);
    assert_eq!(st.start_time, 1024);
    assert_eq!(st.duration, 3072);
    assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 48000));
    assert_eq!(st.pts_wrap_bits, 64);
    assert_eq!(demux.data_end, 24460);
    assert_eq!(demux.need_parsing, 5); // AVSTREAM_PARSE_FULL_RAW
    assert_eq!(demux.start_skip_samples, 1024);
    assert_eq!(demux.first_discard_sample, 3072);
    assert_eq!(demux.last_discard_sample, 3072);

    let mut n = 0;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                assert_eq!(p.stream_index, 0);
                assert_eq!(p.pts, AV_NOPTS_VALUE);
                assert_eq!(p.dts, AV_NOPTS_VALUE);
                assert_eq!(p.duration, 0);
                assert_eq!(p.flags, 0);
                n += 1;
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(n, 24);
}
