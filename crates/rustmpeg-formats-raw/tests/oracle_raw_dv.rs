//! Oracle for the raw DV demuxer port (`libavformat/dv.c`, `FFmpeg`
//! release/9.1) into `rustmpeg-formats-raw/src/dv.rs`.
//!
//! The C half of the differential is *the real thing*: the harness
//! `#include`s the verbatim `libavformat/dv.c` from the `FFmpeg` 9.1 build
//! tree and links against the real static libavformat/libavcodec/libavutil
//! (no stubs), so `dv_read_header` / `dv_read_packet` / `dv_read_seek` /
//! `dv_read_timecode` / `dv_frame_offset` / `dv_probe` and the
//! `avpriv_dv_*` packet interface run with the genuine AVIO/AVFormat
//! machinery over an in-memory buffer.  Two scenarios are replayed in
//! Rust through [`rustmpeg_formats_raw::dv`] and the stdout dumps compared
//! byte-for-byte:
//!
//! * `demuxer`: header scan (+ timecode metadata) -> packet loop ->
//!   `dv_read_seek` matrix (video/audio streams, negative/oversized
//!   timestamps) -> re-read packets.
//! * `api`: `avpriv_dv_init_demux` + `avpriv_dv_produce_packet` (with and
//!   without the video `AVPacket`) + `avpriv_dv_get_packet` drain +
//!   `ff_dv_ts_reset` + `dv_frame_offset` probes.
//!
//! Fixtures (`tests/dv/*.dv`) are real DV streams produced by the live
//! `FFmpeg` 9.1 `dv` muxer (NTSC/PAL, 16/12-bit, 32/44.1/48 kHz, DVCPRO50
//! 4ch, HDV 1080i/720p) plus byte-surgery edge cases (header-scan marker,
//! truncated frame, invalid audio packs, empty/tiny files); see
//! `tests/dv/gen_fixtures.py`.
//!
//! Skips when gcc or the `FFmpeg` 9.1 build tree is unavailable
//! (`RUSTMPEG_FFMPEG9_SRC` / `RUSTMPEG_FFMPEG9_LIB` override the default
//! `/home/vscode/ffmpeg9{,-inst}` locations).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::format_push_string,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::dv;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::AVPacket;

/// Fixtures: real DV streams + crafted edge cases (see `gen_fixtures.py`).
const FIXTURES: &[&str] = &[
    "ntsc_48k",
    "pal_48k",
    "pal_44k",
    "pal_32k",
    "dvcpro50_4ch",
    "hdv_1080i60",
    "hdv_720p60",
    "pal_1080i50",
    "marker",
    "marker2",
    "truncated",
    "shortheader",
    "badprofile",
    "noheader",
    "empty",
    "short",
    "quant12",
    "badquant",
    "badstype",
    "stype1",
    "badfreq",
    "badstype_mid",
    "badfreq_mid",
    "srchange",
    "notc",
];

static CTR: AtomicUsize = AtomicUsize::new(0);

fn tmp_dir() -> PathBuf {
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join("opencode").join(format!(
        "rustmpeg_raw_dv_{}_{}_{n}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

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

/// Locate the `FFmpeg` 9.1 build tree (source with internal headers +
/// generated config.h, and the static-library install prefix).
fn ffmpeg9_paths() -> Option<(PathBuf, PathBuf)> {
    let src = std::env::var_os("RUSTMPEG_FFMPEG9_SRC")
        .map(PathBuf::from)
        .or_else(|| {
            let p = PathBuf::from("/home/vscode/ffmpeg9");
            (p.join("libavformat/dv.c").is_file() && p.join("config.h").is_file())
                .then_some(p)
        })?;
    let lib = std::env::var_os("RUSTMPEG_FFMPEG9_LIB")
        .map(PathBuf::from)
        .or_else(|| {
            let p = PathBuf::from("/home/vscode/ffmpeg9-inst/lib");
            (p.join("libavformat.a").is_file() && p.join("libavutil.a").is_file())
                .then_some(p)
        })?;
    Some((src, lib))
}

/// Compile the verbatim-C harness against the real `FFmpeg` 9.1 static libs.
fn compile_harness() -> Option<PathBuf> {
    let (src, lib) = ffmpeg9_paths()?;
    let gcc = find_gcc()?;
    let dir = tmp_dir();
    let src_path = dir.join("harness.c");
    let exe_path = dir.join("harness");
    fs::write(&src_path, HARNESS_C).unwrap();
    let status = Command::new(&gcc)
        .arg("-O2")
        .arg("-fwrapv")
        .arg("-std=c11")
        .arg("-I")
        .arg(&src)
        .arg(&src_path)
        .arg("-o")
        .arg(&exe_path)
        .arg("-L")
        .arg(&lib)
        .args([
            "-lavformat",
            "-lavcodec",
            "-lavutil",
            "-lswresample",
            "-lm",
            "-latomic",
            "-lbz2",
            "-lz",
            "-lcurl",
            "-llzma",
            "-lpthread",
            "-ldl",
            "-lrt",
        ])
        .output()
        .ok()?;
    if !status.status.success() {
        eprintln!(
            "gcc failed: {}\n{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
        fs::remove_dir_all(&dir).ok();
        return None;
    }
    Some(exe_path)
}

fn run_harness(exe: &Path, fixture: &Path, scenario: &str) -> Option<String> {
    let out = Command::new(exe).arg(fixture).arg(scenario).output().ok()?;
    if !out.status.success() {
        eprintln!(
            "harness {scenario} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn md5_hex(data: &[u8]) -> String {
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/dv")
        .join(format!("{name}.dv"))
}

// ---------------------------------------------------------------------------
// Rust replay of the C harness (byte-identical stdout)
// ---------------------------------------------------------------------------

fn dump_pkt(out: &mut String, tag: &str, pkt: &AVPacket) {
    out.push_str(&format!(
        "{} stream={} pts={} dts={} dur={} pos={} size={} flags={} md5={}\n",
        tag,
        pkt.stream_index,
        pkt.pts,
        pkt.dts,
        pkt.duration,
        pkt.pos,
        pkt.size(),
        pkt.flags,
        md5_hex(pkt.data()),
    ));
    for (ty, data) in &pkt.side_data {
        out.push_str(&format!(
            "  side type={} size={} md5={}\n",
            ty,
            data.len(),
            md5_hex(data)
        ));
    }
}

fn dump_streams(out: &mut String, ctx: &AVFormatContext, tag: &str) {
    out.push_str(&format!(
        "{} streams={} bit_rate={} ctx_flags={}\n",
        tag,
        ctx.streams.len(),
        ctx.bit_rate,
        ctx.flags
    ));
    for (i, st) in ctx.streams.iter().enumerate() {
        // C `avformat_new_stream` zero-inits avg_frame_rate to 0/0 while the
        // local `AVStream::new` constructor defaults it to 0/1; the DV
        // demuxer only ever sets it to av_inv_q(time_base) (num != 0), so
        // normalize the unset case to the C value.
        let avg = if st.avg_frame_rate.num == 0 {
            (0, 0)
        } else {
            (st.avg_frame_rate.num, st.avg_frame_rate.den)
        };
        // rustmpeg-codec-core predates the FFmpeg 9.1 audio-codec
        // renumbering (AV_CODEC_ID_PCM_S16LE is 278 there, 0x10000
        // upstream); the DV demuxer only ever creates PCM_S16LE audio
        // streams, so normalize for the dump.
        let codec = if st.codecpar.codec_id == 278 {
            0x10000
        } else {
            st.codecpar.codec_id
        };
        out.push_str(&format!(
            "  st{} index={} type={} codec={} tb={}/{} start={} sar={}/{} avg={}/{} wrap={} par_br={} sr={} ch={} mask={}\n",
            i,
            st.index,
            st.codecpar.codec_type,
            codec,
            st.time_base.num,
            st.time_base.den,
            st.start_time,
            st.sample_aspect_ratio.num,
            st.sample_aspect_ratio.den,
            avg.0,
            avg.1,
            st.pts_wrap_bits,
            st.codecpar.bit_rate,
            st.codecpar.sample_rate,
            st.codecpar.ch_layout.nb_channels,
            st.codecpar.ch_layout.mask,
        ));
    }
}

fn dump_metadata(out: &mut String, ctx: &AVFormatContext) {
    if let Some(dict) = &ctx.metadata {
        for e in dict.entries() {
            let value = e.value.clone().unwrap_or_else(|| "(null)".to_string());
            out.push_str(&format!("meta {}={}\n", e.key, value));
        }
    }
}

/// The C `run_seeks` case matrix (`stream_index`, timestamp).
const SEEK_CASES: &[(i32, i64)] = &[
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 1000),
    (0, 100_000),
    (0, -5),
    (0, -100_000),
    (1, 0),
    (1, 1),
    (1, 14_112_000),
    (1, 28_224_000),
    (1, 1_000_000),
    (2, 0),
    (2, 14_112_000),
    (3, 0),
    (4, 0),
];

fn run_seeks(
    out: &mut String,
    demuxer: &mut dv::RawDvDemuxer,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) {
    out.push_str("### seeks ###\n");
    for &(si, ts) in SEEK_CASES {
        if si >= ctx.streams.len() as i32 {
            continue;
        }
        let ret = match demuxer.read_seek_stream(ctx, io, si, ts, 0) {
            Ok(()) => 0,
            Err(e) => e,
        };
        out.push_str(&format!(
            "seek si={si} ts={ts} ret={ret} pos={}\n",
            io.avio_tell()
        ));
        if ret < 0 {
            continue;
        }
        for k in 0..2 {
            match demuxer.read_packet(ctx, io) {
                Ok(pkt) => {
                    out.push_str(&format!("  seek_pkt{k} ret={}\n", pkt.size()));
                    dump_pkt(out, "  sp", &pkt);
                }
                Err(e) => {
                    out.push_str(&format!("  seek_pkt ret={e}\n"));
                    break;
                }
            }
        }
    }
}

fn rust_demuxer(fixture: &[u8]) -> String {
    let mut out = String::new();
    let mut io = MemoryIo::from_slice(fixture);
    let mut ctx = AVFormatContext::new("");
    let mut demuxer = dv::RawDvDemuxer::new();

    out.push_str("### demuxer ###\n");
    let ret = match demuxer.read_header(&mut ctx, &mut io) {
        Ok(()) => 0,
        Err(e) => e,
    };
    out.push_str(&format!("header ret={ret}\n"));
    if ret >= 0 {
        dump_streams(&mut out, &ctx, "after_header");
        dump_metadata(&mut out, &ctx);

        let mut npkt = 0usize;
        loop {
            match demuxer.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    out.push_str(&format!("pkt{npkt} ret={}\n", pkt.size()));
                    dump_pkt(&mut out, "pkt", &pkt);
                    npkt += 1;
                }
                Err(e) => {
                    out.push_str(&format!("eof ret={e}\n"));
                    break;
                }
            }
        }
        dump_streams(&mut out, &ctx, "after_packets");
        run_seeks(&mut out, &mut demuxer, &mut ctx, &mut io);
    }
    out
}

fn api_loop(out: &mut String, fixture: &[u8], with_pkt: bool, tag: &str) {
    let mut io = MemoryIo::from_slice(fixture);
    let mut ctx = AVFormatContext::new("");
    let mut c = dv::avpriv_dv_init_demux(&mut ctx);
    out.push_str(&format!("{tag} init streams={}\n", ctx.streams.len()));

    let mut pkt = AVPacket::new(&[]);
    let mut npkt = 0usize;
    let mut pos: i64 = 0;
    let size = fixture.len() as i64;
    while pos < size {
        let avail = (size - pos) as i32;
        let buf = &fixture[pos as usize..];
        let ret = dv::avpriv_dv_produce_packet(
            &mut c,
            &mut ctx,
            if with_pkt { Some(&mut pkt) } else { None },
            buf,
            avail,
            pos,
        );
        out.push_str(&format!("{tag} produce pos={pos} ret={ret}\n"));
        if ret < 0 {
            break;
        }
        if with_pkt {
            out.push_str(&format!("{tag} pkt{npkt} ret={ret}\n"));
            dump_pkt(out, "ap", &pkt);
            pkt = AVPacket::new(&[]);
            npkt += 1;
        }
        loop {
            let ret = dv::avpriv_dv_get_packet(&mut c, &mut pkt);
            if ret < 0 {
                break;
            }
            out.push_str(&format!("{tag} get ret={ret}\n"));
            dump_pkt(out, "ag", &pkt);
            pkt = AVPacket::new(&[]);
        }
        pos += i64::from(c.sys.as_ref().unwrap().frame_size);
    }

    dv::ff_dv_ts_reset(&mut c, &ctx, 12345);
    out.push_str(&format!(
        "{tag} ts_reset frames={} npv={} npa={}\n",
        c.frames, c.next_pts_video, c.next_pts_audio
    ));
    if c.sys.is_some() {
        for ts_in in [6006i64, -100, 1_000_000] {
            let mut ts = ts_in;
            let off = dv::dv_frame_offset(&ctx, &c, &mut ts, &mut io);
            out.push_str(&format!(
                "{tag} frame_offset in={ts_in} off={off} out={ts}\n"
            ));
        }
    }
}

fn rust_api(fixture: &[u8]) -> String {
    let mut out = String::new();
    out.push_str("### api ###\n");
    api_loop(&mut out, fixture, true, "with_pkt");
    api_loop(&mut out, fixture, false, "null_pkt");
    out
}

// ---------------------------------------------------------------------------

fn first_diff(c_out: &str, r_out: &str) -> String {
    let cl: Vec<&str> = c_out.lines().collect();
    let rl: Vec<&str> = r_out.lines().collect();
    for i in 0..cl.len().max(rl.len()) {
        let c = cl.get(i).copied().unwrap_or("<missing>");
        let r = rl.get(i).copied().unwrap_or("<missing>");
        if c != r {
            let lo = i.saturating_sub(2);
            let mut s = format!("first diff at line {i}:\n");
            for j in lo..(i + 3).min(cl.len().max(rl.len())) {
                s.push_str(&format!(
                    "  C   {:?}\n  Rust {:?}\n",
                    cl.get(j).copied().unwrap_or("<missing>"),
                    rl.get(j).copied().unwrap_or("<missing>")
                ));
            }
            return s;
        }
    }
    "outputs differ only in trailing newline".to_string()
}

#[test]
fn oracle_raw_dv() {
    let Some(exe) = compile_harness() else {
        eprintln!(
            "skipping oracle_raw_dv: no gcc or no FFmpeg 9.1 build tree \
             (set RUSTMPEG_FFMPEG9_SRC / RUSTMPEG_FFMPEG9_LIB)"
        );
        return;
    };

    for &name in FIXTURES {
        let fixture = fixture_path(name);
        let data = fs::read(&fixture).unwrap_or_else(|e| panic!("{fixture:?}: {e}"));
        for scenario in ["demuxer", "api"] {
            let c_out = run_harness(&exe, &fixture, scenario)
                .unwrap_or_else(|| panic!("{name} {scenario}: harness failed"));
            let r_out = match scenario {
                "demuxer" => rust_demuxer(&data),
                "api" => rust_api(&data),
                _ => unreachable!(),
            };
            assert_eq!(
                c_out, r_out,
                "{name} {scenario}: {}",
                first_diff(&c_out, &r_out)
            );
        }
    }

    // The C harness is rebuilt per test run; drop the scratch tree.
    let _ = fs::remove_dir_all(exe.parent().unwrap());
}

/// The `ff_dv_demuxer` registration surface: name/long_name/probe and the
/// `InputFormat::read_seek` delegation to the video stream (the C
/// `dv_read_seek` takes a `stream_index`; the local trait does not).
#[test]
fn dv_input_format_surface() {
    let demuxer = dv::RawDvDemuxer::new();
    assert_eq!(demuxer.name(), "dv");
    assert_eq!(demuxer.long_name(), "DV (Digital Video)");
    let data = fs::read(fixture_path("ntsc_48k")).unwrap();
    assert_eq!(demuxer.probe(&data), 75); // AVPROBE_SCORE_MAX * 3 / 4
    assert_eq!(demuxer.probe(&[0u8; 100]), 0);
    assert_eq!(demuxer.probe(&[0x1f, 0x07, 0x00, 0x3f]), 0); // < 5 bytes

    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("");
    let mut demuxer = dv::RawDvDemuxer::new();
    demuxer.read_header(&mut ctx, &mut io).unwrap();
    // Drain the first frame's video + audio packets, then seek via the
    // trait (video stream) and re-read.
    let _ = demuxer.read_packet(&mut ctx, &mut io).unwrap();
    let _ = demuxer.read_packet(&mut ctx, &mut io).unwrap();
    demuxer.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    assert_eq!(io.avio_tell(), 0);
    let pkt = demuxer.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.stream_index, 0);
    assert_eq!(pkt.pts, 0);
}

// ---------------------------------------------------------------------------
// Verbatim C harness: #includes the real libavformat/dv.c from the FFmpeg
// 9.1 build tree and links against the real static libraries.
// ---------------------------------------------------------------------------

const HARNESS_C: &str = r####"
/*
 * Verbatim C harness for libavformat/dv.c (FFmpeg release/9.1).
 *
 * Compiled against the REAL FFmpeg 9.1 static libraries:
 *   gcc -O2 -fwrapv -std=c11 -I$SRC harness.c -o harness \
 *       -L$LIB -lavformat -lavcodec -lavutil -lswresample \
 *       -lm -latomic -lbz2 -lz -lcurl -llzma -lpthread -ldl -lrt
 *
 * #include "libavformat/dv.c" brings in the verbatim demuxer source (its
 * static functions dv_read_header/dv_read_packet/dv_read_seek/
 * dv_read_timecode/dv_frame_offset/dv_probe are callable); every external
 * helper (av_rescale_q, av_timecode_make_smpte_tc_string2,
 * av_dv_frame_profile, avio_*, ff_add_param_change, ...) comes from the
 * real libraries.  No stubs are involved.
 *
 * Usage: harness <fixture.dv> <scenario>
 *   scenario "demuxer": dv_read_header -> dv_read_packet loop -> seeks
 *   scenario "api":     avpriv_dv_init_demux/produce/get/ts_reset/frame_offset
 *
 * Dumps deterministic lines to stdout; the Rust oracle replays the same
 * fixture through rustmpeg_formats_raw::dv and compares byte-for-byte.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <libavutil/hash.h>

#include "libavutil/internal.h"
#include "libavformat/dv.c"

/* ------------------------------------------------------------------ */
/* memory AVIO (real AVIOContext over a byte buffer)                   */
/* ------------------------------------------------------------------ */

typedef struct {
    const uint8_t *data;
    size_t         size;
    size_t         pos;
} MemIO;

static int mem_read(void *opaque, uint8_t *buf, int buf_size)
{
    MemIO *m = opaque;
    size_t n = m->size - m->pos;
    if (n > (size_t)buf_size)
        n = (size_t)buf_size;
    if (n)
        memcpy(buf, m->data + m->pos, n);
    m->pos += n;
    /* file_read() returns AVERROR_EOF at EOF (not 0): avio_read's direct
     * path would otherwise spin on a 0-byte read. */
    if (n == 0)
        return AVERROR_EOF;
    return (int)n;
}

static int64_t mem_seek(void *opaque, int64_t offset, int whence)
{
    MemIO *m = opaque;
    int64_t base;
    switch (whence & ~AVSEEK_FORCE) {
    case SEEK_SET:      base = 0;            break;
    case SEEK_CUR:      base = (int64_t)m->pos; break;
    case SEEK_END:      base = (int64_t)m->size; break;
    case AVSEEK_SIZE:   return (int64_t)m->size;
    default:            return AVERROR(EINVAL);
    }
    int64_t np = base + offset;
    if (np < 0)
        return AVERROR(EINVAL);
    m->pos = (size_t)np; /* seeking past EOF is legal */
    return np;
}

/* ------------------------------------------------------------------ */
/* dump helpers                                                        */
/* ------------------------------------------------------------------ */

static void md5_hex(const uint8_t *data, int size, char out[33])
{
    struct AVHashContext *ctx = NULL;
    uint8_t digest[16];
    int i;
    av_hash_alloc(&ctx, "md5");
    av_hash_init(ctx);
    av_hash_update(ctx, data, (size_t)size);
    av_hash_final(ctx, digest);
    for (i = 0; i < 16; i++)
        sprintf(out + 2 * i, "%02x", digest[i]);
    out[32] = 0;
    av_hash_freep(&ctx);
}

static void dump_pkt(const char *tag, const AVPacket *pkt)
{
    char h[33];
    int i;
    md5_hex(pkt->data, pkt->size, h);
    printf("%s stream=%d pts=%" PRId64 " dts=%" PRId64 " dur=%" PRId64
           " pos=%" PRId64 " size=%d flags=%d md5=%s\n",
           tag, pkt->stream_index, pkt->pts, pkt->dts, pkt->duration,
           pkt->pos, pkt->size, pkt->flags, h);
    for (i = 0; i < pkt->side_data_elems; i++) {
        const AVPacketSideData *sd = &pkt->side_data[i];
        md5_hex(sd->data, (int)sd->size, h);
        printf("  side type=%d size=%d md5=%s\n", sd->type, (int)sd->size, h);
    }
}

static void dump_streams(const AVFormatContext *s, const char *tag)
{
    unsigned i;
    printf("%s streams=%u bit_rate=%" PRId64 " ctx_flags=%d\n",
           tag, s->nb_streams, s->bit_rate, s->ctx_flags);
    for (i = 0; i < s->nb_streams; i++) {
        const AVStream *st = s->streams[i];
        printf("  st%u index=%d type=%d codec=%d tb=%d/%d start=%" PRId64
               " sar=%d/%d avg=%d/%d wrap=%d par_br=%" PRId64 " sr=%d ch=%d mask=%" PRIu64 "\n",
               i, st->index, st->codecpar->codec_type, st->codecpar->codec_id,
               st->time_base.num, st->time_base.den, st->start_time,
               st->sample_aspect_ratio.num, st->sample_aspect_ratio.den,
               st->avg_frame_rate.num, st->avg_frame_rate.den, st->pts_wrap_bits,
               st->codecpar->bit_rate, st->codecpar->sample_rate,
               st->codecpar->ch_layout.nb_channels, st->codecpar->ch_layout.u.mask);
    }
}

static void dump_metadata(const AVFormatContext *s)
{
    const AVDictionaryEntry *e = NULL;
    while ((e = av_dict_get(s->metadata, "", e, AV_DICT_IGNORE_SUFFIX)))
        printf("meta %s=%s\n", e->key, e->value ? e->value : "(null)");
}

/* ------------------------------------------------------------------ */
/* scenario: demuxer state machine                                     */
/* ------------------------------------------------------------------ */

static void run_seeks(AVFormatContext *s, AVPacket *pkt)
{
    static const struct { int si; int64_t ts; } cases[] = {
        { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 }, { 0, 1000 }, { 0, 100000 },
        { 0, -5 }, { 0, -100000 },
        { 1, 0 }, { 1, 1 }, { 1, 14112000 }, { 1, 28224000 }, { 1, 1000000 },
        { 2, 0 }, { 2, 14112000 },
        { 3, 0 }, { 4, 0 },
    };
    unsigned ci;
    printf("### seeks ###\n");
    for (ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        int si = cases[ci].si;
        int64_t ts = cases[ci].ts;
        int ret, k;
        if (si >= (int)s->nb_streams)
            continue;
        ret = dv_read_seek(s, si, ts, 0);
        printf("seek si=%d ts=%" PRId64 " ret=%d pos=%" PRId64 "\n",
               si, ts, ret, avio_tell(s->pb));
        if (ret < 0)
            continue;
        for (k = 0; k < 2; k++) {
            ret = dv_read_packet(s, pkt);
            if (ret < 0) {
                printf("  seek_pkt ret=%d\n", ret);
                break;
            }
            printf("  seek_pkt%d ret=%d\n", k, ret);
            dump_pkt("  sp", pkt);
            av_packet_unref(pkt);
        }
    }
}

static void scenario_demuxer(const uint8_t *data, size_t size)
{
    MemIO mem = { data, size, 0 };
    AVFormatContext *s = avformat_alloc_context();
    AVPacket *pkt;
    unsigned char *iobuf;
    int ret, npkt = 0;

    iobuf = av_malloc(4096);
    s->pb = avio_alloc_context(iobuf, 4096, 0, &mem, mem_read, NULL, mem_seek);
    s->flags |= AVFMT_FLAG_CUSTOM_IO;
    s->priv_data = av_mallocz(sizeof(RawDVContext));

    printf("### demuxer ###\n");
    ret = dv_read_header(s);
    printf("header ret=%d\n", ret);
    if (ret >= 0) {
        dump_streams(s, "after_header");
        dump_metadata(s);

        pkt = av_packet_alloc();
        av_packet_unref(pkt);
        while ((ret = dv_read_packet(s, pkt)) >= 0) {
            printf("pkt%d ret=%d\n", npkt, ret);
            dump_pkt("pkt", pkt);
            av_packet_unref(pkt);
            npkt++;
        }
        printf("eof ret=%d\n", ret);
        dump_streams(s, "after_packets");
        run_seeks(s, pkt);
        av_packet_free(&pkt);
    }

    avio_context_free(&s->pb);
    avformat_free_context(s);
}

/* ------------------------------------------------------------------ */
/* scenario: avpriv_dv_* packet interface                              */
/* ------------------------------------------------------------------ */

static void api_loop(const uint8_t *data, size_t size, int with_pkt, const char *tag)
{
    MemIO mem = { data, size, 0 };
    AVFormatContext *s = avformat_alloc_context();
    AVPacket *pkt;
    unsigned char *iobuf;
    DVDemuxContext *c;
    int64_t pos = 0;
    int ret, npkt = 0;

    iobuf = av_malloc(4096);
    s->pb = avio_alloc_context(iobuf, 4096, 0, &mem, mem_read, NULL, mem_seek);
    s->flags |= AVFMT_FLAG_CUSTOM_IO;
    c = avpriv_dv_init_demux(s);
    printf("%s init streams=%u\n", tag, s->nb_streams);

    pkt = av_packet_alloc();
    av_packet_unref(pkt);
    while (pos < (int64_t)size) {
        int avail = (int)(size - pos);
        ret = avpriv_dv_produce_packet(c, with_pkt ? pkt : NULL,
                                       (uint8_t *)data + pos, avail, pos);
        printf("%s produce pos=%" PRId64 " ret=%d\n", tag, pos, ret);
        if (ret < 0)
            break;
        if (with_pkt) {
            printf("%s pkt%d ret=%d\n", tag, npkt, ret);
            dump_pkt("ap", pkt);
            av_packet_unref(pkt);
            npkt++;
        }
        while ((ret = avpriv_dv_get_packet(c, pkt)) >= 0) {
            printf("%s get ret=%d\n", tag, ret);
            dump_pkt("ag", pkt);
            av_packet_unref(pkt);
        }
        pos += c->sys->frame_size;
    }
    /* ts reset + frame offset probes */
    ff_dv_ts_reset(c, 12345);
    printf("%s ts_reset frames=%d npv=%" PRId64 " npa=%" PRId64 "\n",
           tag, c->frames, c->next_pts_video, c->next_pts_audio);
    if (c->sys) {
        int64_t ts = 6006;
        int64_t off = dv_frame_offset(s, c, &ts);
        printf("%s frame_offset in=6006 off=%" PRId64 " out=%" PRId64 "\n",
               tag, off, ts);
        ts = -100;
        off = dv_frame_offset(s, c, &ts);
        printf("%s frame_offset in=-100 off=%" PRId64 " out=%" PRId64 "\n",
               tag, off, ts);
        ts = 1000000;
        off = dv_frame_offset(s, c, &ts);
        printf("%s frame_offset in=1000000 off=%" PRId64 " out=%" PRId64 "\n",
               tag, off, ts);
    }
    av_packet_free(&pkt);
    avio_context_free(&s->pb);
    avformat_free_context(s);
}

static void scenario_api(const uint8_t *data, size_t size)
{
    printf("### api ###\n");
    api_loop(data, size, 1, "with_pkt");
    api_loop(data, size, 0, "null_pkt");
}

/* ------------------------------------------------------------------ */

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf;
    long n;
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

int main(int argc, char **argv)
{
    size_t size = 0;
    uint8_t *data;
    if (argc < 3)
        return 2;
    data = read_file(argv[1], &size);
    if (!data)
        return 2;
    if (!strcmp(argv[2], "demuxer"))
        scenario_demuxer(data, size);
    else if (!strcmp(argv[2], "api"))
        scenario_api(data, size);
    else
        return 2;
    free(data);
    return 0;
}
"####;
