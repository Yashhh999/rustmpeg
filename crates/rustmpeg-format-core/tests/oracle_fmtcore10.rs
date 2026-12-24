//! Oracle tests for the tenth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `hashenc.c`, `framehash.c` and `tee_common.c`
//! (FFmpeg release/9.1).
//!
//! Expected values come from:
//! * system ffmpeg 9.1 (`Lavf63.16.100`) for the `hash`, `md5`, `framehash`,
//!   `framemd5` and `streamhash` muxers on a deterministic raw PCM input;
//! * the exact `av_log` messages emitted by the installed ffmpeg 9.1 `tee`
//!   muxer for valid and malformed slave-option strings;
//! * the literal C formatting expressions in `hashenc.c` / `framehash.c`
//!   (side data, extradata, BITEXACT header, format_version 1).
//!
//! System ffmpeg is located by skipping the workspace's own CLI shims; if it
//! is not installed the CLI oracle tests skip (the C-semantics tests still run).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::inconsistent_digit_grouping,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_RAWVIDEO, AV_CODEC_ID_SUBRIP,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat, flags};
use rustmpeg_format_core::framehash::{
    LIBAVFORMAT_IDENT, LIBAVFORMAT_VERSION_INT, LIBAVFORMAT_VERSION_MAJOR,
    LIBAVFORMAT_VERSION_MICRO, LIBAVFORMAT_VERSION_MINOR, describe_channel_layout,
    ff_framehash_write_header,
};
use rustmpeg_format_core::hashenc::{
    HASH_MUXER_FLAGS, HashContext, HashMuxer, HashMuxerKind, get_media_type_char,
};
use rustmpeg_format_core::tee_common::{
    SLAVE_OPT_CLOSE, SLAVE_OPT_DELIM, SLAVE_OPT_OPEN, ff_tee_parse_slave_options,
};
use rustmpeg_util::opt::{AVDictionary, av_dict_get};
use rustmpeg_util::{AVPacket, AVRational};

// ===========================================================================
// helpers
// ===========================================================================

/// Locate a system tool, skipping this workspace's own CLI shims.
fn system_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_fmtcore10_{}_{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic 4000-byte PCM payload used for the CLI oracle runs
/// (`(i*7 + 3) & 255`).
fn pcm_bytes() -> Vec<u8> {
    (0..4000).map(|i| ((i * 7 + 3) & 255) as u8).collect()
}

fn audio_ctx() -> AVFormatContext {
    let mut ctx = AVFormatContext::new("pcm.raw");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    st.codecpar.sample_rate = 8000;
    st.codecpar.ch_layout = ChannelLayout::from_mask(4); // AV_CH_FRONT_CENTER = mono
    st.time_base = AVRational::new(1, 8000);
    ctx
}

fn pcm_packets(raw: &[u8]) -> Vec<AVPacket> {
    let sizes = [1024usize, 1024, 1024, 928];
    let dts = [0i64, 512, 1024, 1536];
    let duration = [512i64, 512, 512, 464];
    let mut off = 0usize;
    let mut pkts = Vec::new();
    for i in 0..sizes.len() {
        let mut p = AVPacket::new(&raw[off..off + sizes[i]]);
        off += sizes[i];
        p.stream_index = 0;
        p.dts = dts[i];
        p.pts = dts[i];
        p.duration = duration[i];
        pkts.push(p);
    }
    assert_eq!(off, raw.len());
    pkts
}

fn run_mux(
    muxer: &mut HashMuxer,
    ctx: &mut AVFormatContext,
    packets: &[AVPacket],
) -> Vec<u8> {
    let mut io = MemoryIo::new_writable();
    muxer.write_header(ctx, &mut io).unwrap();
    for pkt in packets {
        muxer.write_packet(ctx, &mut io, pkt).unwrap();
    }
    muxer.write_trailer(ctx, &mut io).unwrap();
    io.into_bytes()
}

fn run_mux_str(
    muxer: &mut HashMuxer,
    ctx: &mut AVFormatContext,
    packets: &[AVPacket],
) -> String {
    String::from_utf8(run_mux(muxer, ctx, packets)).unwrap()
}

fn ffmpeg_output(ffmpeg: &Path, dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(ffmpeg)
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

/// Run the hash-style muxer through the installed ffmpeg 9.1 CLI on
/// `pcm.raw` and return the exact bytes written to the output file.
fn cli_hash_format(
    ffmpeg: &Path,
    dir: &Path,
    format: &str,
    extra_args: &[&str],
) -> Vec<u8> {
    let out_name = format!("out_{format}.txt");
    let mut args: Vec<&str> = vec![
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "s16le",
        "-ar",
        "8000",
        "-ac",
        "1",
        "-i",
        "pcm.raw",
        "-c:a",
        "copy",
    ];
    args.extend_from_slice(extra_args);
    args.extend_from_slice(&["-f", format, &out_name]);
    let out = ffmpeg_output(ffmpeg, dir, &args);
    assert!(
        out.status.success(),
        "ffmpeg -f {format} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read(dir.join(out_name)).unwrap()
}

/// Extract packet fields from a CLI `framemd5` / `framehash` output and split
/// the raw payload accordingly (so the Rust muxer receives the exact same
/// packets the upstream raw PCM demuxer produced).
fn packets_from_cli_dump(raw: &[u8], dump: &[u8]) -> Vec<AVPacket> {
    let text = std::str::from_utf8(dump).unwrap();
    let mut packets = Vec::new();
    let mut off = 0usize;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        assert_eq!(parts.len(), 6, "unexpected framemd5 line: {line}");
        let size: usize = parts[4].parse().unwrap();
        let mut pkt = AVPacket::new(&raw[off..off + size]);
        off += size;
        pkt.stream_index = parts[0].parse().unwrap();
        pkt.dts = parts[1].parse().unwrap();
        pkt.pts = parts[2].parse().unwrap();
        pkt.duration = parts[3].parse().unwrap();
        packets.push(pkt);
    }
    assert_eq!(off, raw.len());
    packets
}

// The exact bytes printed by system ffmpeg 9.1 (`Lavf63.16.100`) for pcm.raw.
const PCM_MD5_OUT: &str = "MD5=c57ef237fd76a26b7a47338894496cac\n";
const PCM_HASH_OUT: &str =
    "SHA256=d19ad54c980809aa678ca3e01340e7cbe535233287d5ad441833dfdedd3002fb\n";
const PCM_FRAMEMD5_OUT: &str = concat!(
    "#format: frame checksums\n",
    "#version: 2\n",
    "#hash: MD5\n",
    "#software: Lavf63.16.100\n",
    "#tb 0: 1/8000\n",
    "#media_type 0: audio\n",
    "#codec_id 0: pcm_s16le\n",
    "#sample_rate 0: 8000\n",
    "#channel_layout_name 0: mono\n",
    "#stream#, dts,        pts, duration,     size, hash\n",
    "0,          0,          0,      512,     1024, a66351d9c8f941b70a02eaf9c41e69c3\n",
    "0,        512,        512,      512,     1024, a66351d9c8f941b70a02eaf9c41e69c3\n",
    "0,       1024,       1024,      512,     1024, a66351d9c8f941b70a02eaf9c41e69c3\n",
    "0,       1536,       1536,      464,      928, fb3b5ef92de819e4e4f55e0da69f95f7\n",
);
const PCM_FRAMEHASH_OUT: &str = concat!(
    "#format: frame checksums\n",
    "#version: 2\n",
    "#hash: SHA256\n",
    "#software: Lavf63.16.100\n",
    "#tb 0: 1/8000\n",
    "#media_type 0: audio\n",
    "#codec_id 0: pcm_s16le\n",
    "#sample_rate 0: 8000\n",
    "#channel_layout_name 0: mono\n",
    "#stream#, dts,        pts, duration,     size, hash\n",
    "0,          0,          0,      512,     1024, e9183d9a79aad8a047b8e67981210d50b01fc75b1edba5bc32ba3d3ec4d5056d\n",
    "0,        512,        512,      512,     1024, e9183d9a79aad8a047b8e67981210d50b01fc75b1edba5bc32ba3d3ec4d5056d\n",
    "0,       1024,       1024,      512,     1024, e9183d9a79aad8a047b8e67981210d50b01fc75b1edba5bc32ba3d3ec4d5056d\n",
    "0,       1536,       1536,      464,      928, bd05c8a92e436dfa763fa1a6803004af0e8564ecc952a931b14f333e0fad89fd\n",
);
const PCM_STREAMHASH_OUT: &str = concat!(
    "#format: stream checksums\n",
    "#version: 2\n",
    "#hash: SHA256\n",
    "#software: Lavf63.16.100\n",
    "#tb 0: 1/8000\n",
    "#media_type 0: audio\n",
    "#codec_id 0: pcm_s16le\n",
    "#sample_rate 0: 8000\n",
    "#channel_layout_name 0: mono\n",
    "#stream#, size, hash\n",
    "0,        4000, d19ad54c980809aa678ca3e01340e7cbe535233287d5ad441833dfdedd3002fb\n",
);
const PCM_STREAMHASH_V1_OUT: &str =
    "0,a,SHA256=d19ad54c980809aa678ca3e01340e7cbe535233287d5ad441833dfdedd3002fb\n";

// ===========================================================================
// framehash.c
// ===========================================================================

#[test]
fn framehash_version_constants() {
    assert_eq!(LIBAVFORMAT_VERSION_MAJOR, 63);
    assert_eq!(LIBAVFORMAT_VERSION_MINOR, 16);
    assert_eq!(LIBAVFORMAT_VERSION_MICRO, 100);
    assert_eq!(LIBAVFORMAT_VERSION_INT, (63 << 16) | (16 << 8) | 100);
    assert_eq!(LIBAVFORMAT_IDENT, "Lavf63.16.100");
}

#[test]
fn framehash_describe_channel_layout() {
    assert_eq!(
        describe_channel_layout(&ChannelLayout {
            mask: 0,
            nb_channels: 0
        }),
        Ok("0 channels".to_string())
    );
    assert_eq!(
        describe_channel_layout(&ChannelLayout {
            mask: 0,
            nb_channels: 2
        }),
        Ok("2 channels".to_string())
    );
    assert_eq!(
        describe_channel_layout(&ChannelLayout {
            mask: 4, // AV_CH_FRONT_CENTER
            nb_channels: 1
        }),
        Ok("mono".to_string())
    );
    assert_eq!(
        describe_channel_layout(&ChannelLayout {
            mask: 1, // AV_CH_FRONT_LEFT alone is not a named layout
            nb_channels: 1
        }),
        Ok("1 channels (FL)".to_string())
    );
    assert_eq!(
        describe_channel_layout(&ChannelLayout {
            mask: 3,
            nb_channels: 2
        }),
        Ok("stereo".to_string())
    );
    assert_eq!(
        describe_channel_layout(&ChannelLayout {
            mask: 0x3F,
            nb_channels: 6
        }),
        Ok("5.1".to_string())
    );
}

#[test]
fn framehash_write_header_all_stream_kinds() {
    let mut ctx = AVFormatContext::new("multi.mkv");

    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout::from_mask(4);
        st.time_base = AVRational::new(1, 8000);
    }
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        st.codecpar.width = 16;
        st.codecpar.height = 16;
        // Deliberately different from st.sample_aspect_ratio: #sar must use
        // the stream field.
        st.codecpar.sample_aspect_ratio = AVRational::new(1, 1);
        st.sample_aspect_ratio = AVRational::new(4, 3);
        st.time_base = AVRational::new(1, 25);
    }
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
        st.time_base = AVRational::new(1, 1000);
    }
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SUBRIP);
        st.time_base = AVRational::new(1, 1000);
    }

    let mut io = MemoryIo::new_writable();
    assert_eq!(ff_framehash_write_header(&ctx, &mut io), Ok(()));
    let out = String::from_utf8(io.into_bytes()).unwrap();
    let expected = concat!(
        "#software: Lavf63.16.100\n",
        "#tb 0: 1/8000\n",
        "#media_type 0: audio\n",
        "#codec_id 0: pcm_s16le\n",
        "#sample_rate 0: 8000\n",
        "#channel_layout_name 0: mono\n",
        "#tb 1: 1/25\n",
        "#media_type 1: video\n",
        "#codec_id 1: rawvideo\n",
        "#dimensions 1: 16x16\n",
        "#sar 1: 4/3\n",
        "#tb 2: 1/1000\n",
        "#media_type 2: data\n",
        "#codec_id 2: none\n",
        "#tb 3: 1/1000\n",
        "#media_type 3: subtitle\n",
        "#codec_id 3: subrip\n",
    );
    assert_eq!(out, expected);
}

#[test]
fn framehash_write_header_bitexact_and_empty() {
    let mut ctx = audio_ctx();
    ctx.flags |= flags::BITEXACT;
    let mut io = MemoryIo::new_writable();
    assert_eq!(ff_framehash_write_header(&ctx, &mut io), Ok(()));
    let out = String::from_utf8(io.into_bytes()).unwrap();
    assert!(!out.contains("#software:"));
    assert!(out.starts_with("#tb 0: 1/8000\n"));

    let empty = AVFormatContext::new("empty");
    let mut io = MemoryIo::new_writable();
    assert_eq!(ff_framehash_write_header(&empty, &mut io), Ok(()));
    assert!(io.into_bytes().is_empty());
}

#[test]
fn media_type_chars() {
    assert_eq!(get_media_type_char(AVMEDIA_TYPE_VIDEO), 'v');
    assert_eq!(get_media_type_char(AVMEDIA_TYPE_AUDIO), 'a');
    assert_eq!(get_media_type_char(AVMEDIA_TYPE_DATA), 'd');
    assert_eq!(get_media_type_char(AVMEDIA_TYPE_SUBTITLE), 's');
    assert_eq!(get_media_type_char(4), 't'); // AVMEDIA_TYPE_ATTACHMENT
    assert_eq!(get_media_type_char(-1), '?');
    assert_eq!(get_media_type_char(5), '?');
}

// ===========================================================================
// hashenc.c: C semantics
// ===========================================================================

#[test]
fn hash_muxer_kind_defaults() {
    let cases = [
        (HashMuxerKind::Hash, "hash", "Hash testing", "sha256", 2, 0),
        (HashMuxerKind::Md5, "md5", "MD5 testing", "md5", 0, 0),
        (
            HashMuxerKind::StreamHash,
            "streamhash",
            "Per-stream hash testing",
            "sha256",
            2,
            1,
        ),
        (
            HashMuxerKind::FrameHash,
            "framehash",
            "Per-frame hash testing",
            "sha256",
            2,
            0,
        ),
        (
            HashMuxerKind::FrameMd5,
            "framemd5",
            "Per-frame MD5 testing",
            "md5",
            2,
            0,
        ),
    ];
    for (kind, name, long, hash, ver, per_stream) in cases {
        let m = HashMuxer::new(kind);
        assert_eq!(m.name(), name);
        assert_eq!(m.long_name(), long);
        assert_eq!(m.ctx.hash_name, hash);
        assert_eq!(m.ctx.format_version, ver);
        assert_eq!(m.ctx.per_stream, per_stream);
        assert_eq!(kind.name(), name);
        assert_eq!(kind.long_name(), long);
        assert_eq!(kind.default_hash_name(), hash);
        assert_eq!(kind.default_format_version(), ver);
        assert_eq!(kind.per_stream(), per_stream != 0);
    }
    assert_eq!(HASH_MUXER_FLAGS, 0x0000_0400 | 0x0002_0000 | 0x0004_0000);
}

#[test]
fn md5_and_hash_muxers_known_digests() {
    // md5 of "hello world"
    let mut ctx = AVFormatContext::new("x");
    let mut m = HashMuxer::new(HashMuxerKind::Md5);
    let p1 = AVPacket::new(b"hello ");
    let p2 = AVPacket::new(b"world");
    let out = run_mux_str(&mut m, &mut ctx, &[p1, p2]);
    assert_eq!(out, "MD5=5eb63bbbe01eeed093cb22bb8f5acdc3\n");

    // hash defaults to sha256
    let mut ctx = AVFormatContext::new("x");
    let mut m = HashMuxer::new(HashMuxerKind::Hash);
    let p1 = AVPacket::new(b"hello ");
    let p2 = AVPacket::new(b"world");
    let out = run_mux_str(&mut m, &mut ctx, &[p1, p2]);
    assert_eq!(
        out,
        "SHA256=b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9\n"
    );

    // case-insensitive hash option
    let mut ctx = AVFormatContext::new("x");
    let mut m = HashMuxer::new(HashMuxerKind::Hash);
    m.ctx.hash_name = "SHA512".to_string();
    let p1 = AVPacket::new(b"hello world");
    let out = run_mux_str(&mut m, &mut ctx, &[p1]);
    assert_eq!(
        out,
        concat!(
            "SHA512=309ecc489c12d6eb4cc40f50c902f2b4d0ed77ee511a7c7a9bcd3ca86d4cd86f",
            "989dd35bc5ff499670da34255b45b0cfd830e81f605dcf7dc5542e93ae9cd76f\n"
        )
    );
}

#[test]
fn hash_muxer_rejects_unknown_hash() {
    let mut ctx = AVFormatContext::new("x");
    let mut m = HashMuxer::new(HashMuxerKind::Hash);
    m.ctx.hash_name = "no_such_hash".to_string();
    let mut io = MemoryIo::new_writable();
    assert_eq!(m.write_header(&mut ctx, &mut io), Err(-22));
    // hash_init allocates hashes[0] before av_hash_alloc fails; the slot has
    // no hash context and deinit is safe.
    assert_eq!(m.ctx.hashes.len(), 1);
    assert!(m.ctx.hashes[0].hash.is_none());
    m.deinit();
    assert!(m.ctx.hashes.is_empty());
}

#[test]
fn framehash_and_framemd5_match_upstream_bytes() {
    let raw = pcm_bytes();
    let packets = pcm_packets(&raw);

    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::FrameMd5);
    let out = run_mux_str(&mut m, &mut ctx, &packets);
    assert_eq!(out, PCM_FRAMEMD5_OUT);

    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::FrameHash);
    let out = run_mux_str(&mut m, &mut ctx, &packets);
    assert_eq!(out, PCM_FRAMEHASH_OUT);
}

#[test]
fn md5_hash_streamhash_match_upstream_bytes() {
    let raw = pcm_bytes();
    let packets = pcm_packets(&raw);

    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::Md5);
    let out = run_mux_str(&mut m, &mut ctx, &packets);
    assert_eq!(out, PCM_MD5_OUT);

    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::Hash);
    let out = run_mux_str(&mut m, &mut ctx, &packets);
    assert_eq!(out, PCM_HASH_OUT);

    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::StreamHash);
    let out = run_mux_str(&mut m, &mut ctx, &packets);
    assert_eq!(out, PCM_STREAMHASH_OUT);
}

#[test]
fn streamhash_format_version_1() {
    let raw = pcm_bytes();
    let packets = pcm_packets(&raw);
    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::StreamHash);
    m.ctx.format_version = 1;
    let out = run_mux_str(&mut m, &mut ctx, &packets);
    assert_eq!(out, PCM_STREAMHASH_V1_OUT);
}

#[test]
fn streamhash_multi_stream_and_extradata() {
    let mut ctx = AVFormatContext::new("two");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout::from_mask(4);
        st.codecpar.extradata = vec![0x11, 0x22, 0x33];
        st.time_base = AVRational::new(1, 8000);
    }
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO);
        st.codecpar.width = 4;
        st.codecpar.height = 4;
        st.sample_aspect_ratio = AVRational::new(1, 1);
        st.time_base = AVRational::new(1, 25);
    }

    let mut m = HashMuxer::new(HashMuxerKind::StreamHash);
    m.ctx.hash_name = "md5".to_string();
    let mut p0 = AVPacket::new(b"abc");
    p0.stream_index = 0;
    let mut p1 = AVPacket::new(b"hello");
    p1.stream_index = 1;

    let mut io = MemoryIo::new_writable();
    m.write_header(&mut ctx, &mut io).unwrap();
    m.write_packet(&mut ctx, &mut io, &p0).unwrap();
    m.write_packet(&mut ctx, &mut io, &p1).unwrap();
    m.write_trailer(&mut ctx, &mut io).unwrap();
    let out = String::from_utf8(io.into_bytes()).unwrap();

    // hash_print_extradata uses hashes[0] for the one extradata stream;
    // streamhash_write_header re-inits hashes[0] after the header.
    let expected = concat!(
        "#format: stream checksums\n",
        "#version: 2\n",
        "#hash: MD5\n",
        "#extradata 0,                               3, bafae3a174ab91fc70db7a6aa50f4f52\n",
        "#software: Lavf63.16.100\n",
        "#tb 0: 1/8000\n",
        "#media_type 0: audio\n",
        "#codec_id 0: pcm_s16le\n",
        "#sample_rate 0: 8000\n",
        "#channel_layout_name 0: mono\n",
        "#tb 1: 1/25\n",
        "#media_type 1: video\n",
        "#codec_id 1: rawvideo\n",
        "#dimensions 1: 4x4\n",
        "#sar 1: 1/1\n",
        "#stream#, size, hash\n",
        "0,           3, 900150983cd24fb0d6963f7d28e17f72\n",
        "1,           5, 5d41402abc4b2a76b9719d911017c592\n",
    );
    assert_eq!(out, expected);

    // format_version 1 prints no header at all and uses media-type chars.
    let mut m = HashMuxer::new(HashMuxerKind::StreamHash);
    m.ctx.hash_name = "md5".to_string();
    m.ctx.format_version = 1;
    let mut io = MemoryIo::new_writable();
    m.write_header(&mut ctx, &mut io).unwrap();
    assert!(io.as_bytes().is_empty());
    m.write_packet(&mut ctx, &mut io, &p0).unwrap();
    m.write_packet(&mut ctx, &mut io, &p1).unwrap();
    m.write_trailer(&mut ctx, &mut io).unwrap();
    let out = String::from_utf8(io.into_bytes()).unwrap();
    assert_eq!(
        out,
        concat!(
            "0,a,MD5=900150983cd24fb0d6963f7d28e17f72\n",
            "1,v,MD5=5d41402abc4b2a76b9719d911017c592\n",
        )
    );
}

#[test]
fn framehash_side_data_printing() {
    use rustmpeg_util::codec_par::{
        AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, AV_PKT_DATA_PALETTE,
    };

    let mut pkt = AVPacket::new(b"abc");
    pkt.dts = 0;
    pkt.pts = 0;
    pkt.duration = 0;
    pkt.side_data = vec![
        (AV_PKT_DATA_PALETTE, vec![1, 2, 3, 4]),
        (AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, vec![9, 9, 9]),
        (7, b"xyz".to_vec()), // any non-IAMF side data
    ];

    // format_version 2 includes side data.
    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::FrameMd5);
    let out = run_mux_str(&mut m, &mut ctx, std::slice::from_ref(&pkt));
    let expected = concat!(
        "#format: frame checksums\n",
        "#version: 2\n",
        "#hash: MD5\n",
        "#software: Lavf63.16.100\n",
        "#tb 0: 1/8000\n",
        "#media_type 0: audio\n",
        "#codec_id 0: pcm_s16le\n",
        "#sample_rate 0: 8000\n",
        "#channel_layout_name 0: mono\n",
        "#stream#, dts,        pts, duration,     size, hash\n",
        "0,          0,          0,        0,        3, 900150983cd24fb0d6963f7d28e17f72, S=3,        4, 08d6c05a21512a79a1dfeb9d2a8f262f,        3, d41d8cd98f00b204e9800998ecf8427e,        3, d16fb36f0911f878998c136191af705e\n",
    );
    assert_eq!(out, expected);

    // format_version 1 suppresses side data.
    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::FrameMd5);
    m.ctx.format_version = 1;
    let out = run_mux_str(&mut m, &mut ctx, std::slice::from_ref(&pkt));
    let expected = concat!(
        "#format: frame checksums\n",
        "#version: 1\n",
        "#hash: MD5\n",
        "#software: Lavf63.16.100\n",
        "#tb 0: 1/8000\n",
        "#media_type 0: audio\n",
        "#codec_id 0: pcm_s16le\n",
        "#sample_rate 0: 8000\n",
        "#channel_layout_name 0: mono\n",
        "#stream#, dts,        pts, duration,     size, hash\n",
        "0,          0,          0,        0,        3, 900150983cd24fb0d6963f7d28e17f72\n",
    );
    assert_eq!(out, expected);

    // Coding-independent direct call: hash_print_sidedata prints just the
    // suffix.
    let mut m = HashMuxer::new(HashMuxerKind::FrameMd5);
    m.ctx.framehash_init().unwrap();
    let mut io = MemoryIo::new_writable();
    m.ctx
        .hash_print_sidedata(&mut io, &[(AV_PKT_DATA_PALETTE, vec![1, 2, 3, 4])])
        .unwrap();
    assert_eq!(
        String::from_utf8(io.into_bytes()).unwrap(),
        ", S=1,        4, 08d6c05a21512a79a1dfeb9d2a8f262f"
    );
}

#[test]
fn framehash_extradata_header() {
    let mut ctx = audio_ctx();
    ctx.streams[0].codecpar.extradata = vec![0x11, 0x22, 0x33];
    let mut m = HashMuxer::new(HashMuxerKind::FrameMd5);
    let mut io = MemoryIo::new_writable();
    m.write_header(&mut ctx, &mut io).unwrap();
    let out = String::from_utf8(io.into_bytes()).unwrap();
    let expected = concat!(
        "#format: frame checksums\n",
        "#version: 2\n",
        "#hash: MD5\n",
        "#extradata 0,                               3, bafae3a174ab91fc70db7a6aa50f4f52\n",
        "#software: Lavf63.16.100\n",
        "#tb 0: 1/8000\n",
        "#media_type 0: audio\n",
        "#codec_id 0: pcm_s16le\n",
        "#sample_rate 0: 8000\n",
        "#channel_layout_name 0: mono\n",
        "#stream#, dts,        pts, duration,     size, hash\n",
    );
    assert_eq!(out, expected);
}

#[test]
fn hash_context_init_functions() {
    // hash_init and streamhash_init initialise their hash states;
    // framehash_init does not call av_hash_init (upstream quirk).
    let mut ctx = audio_ctx();
    let mut c = HashContext::new(HashMuxerKind::Hash);
    c.hash_init().unwrap();
    assert_eq!(c.hashes.len(), 1);
    assert!(c.hashes[0].hash.is_some());

    let mut c = HashContext::new(HashMuxerKind::StreamHash);
    c.streamhash_init(&ctx).unwrap();
    assert_eq!(c.hashes.len(), 1);

    // framehash_init of a framehash/framemd5 muxer produces no trailing
    // newline artifacts and hashes the first packet after per-packet init.
    let mut c = HashContext::new(HashMuxerKind::FrameMd5);
    c.framehash_init().unwrap();
    assert_eq!(c.hashes.len(), 1);
    let mut pkt = AVPacket::new(b"abc");
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 0;
    let mut io = MemoryIo::new_writable();
    c.framehash_write_packet(&ctx, &mut io, &pkt).unwrap();
    assert_eq!(
        String::from_utf8(io.into_bytes()).unwrap(),
        "0,          0,          0,        0,        3, 900150983cd24fb0d6963f7d28e17f72\n"
    );
    let _ = &mut ctx;
}

#[test]
fn hash_context_errors_before_init() {
    let mut ctx = audio_ctx();
    let mut packet = AVPacket::new(b"abc");
    packet.stream_index = 0;

    // C would dereference NULL; the port returns AVERROR(EINVAL).
    let mut c = HashContext::new(HashMuxerKind::Hash);
    assert_eq!(c.hash_write_packet(&packet), Err(-22));

    // Out-of-range stream index is also rejected with EINVAL.
    let mut c = HashContext::new(HashMuxerKind::StreamHash);
    c.streamhash_init(&ctx).unwrap();
    packet.stream_index = 1;
    assert_eq!(c.streamhash_write_packet(&packet), Err(-22));
    packet.stream_index = -1;
    assert_eq!(c.streamhash_write_packet(&packet), Err(-22));

    // streamhash format_version 1 emits no header, so write_header succeeds
    // without printing any version/hash line.
    let mut ctx2 = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::StreamHash);
    m.ctx.format_version = 1;
    let mut io = MemoryIo::new_writable();
    assert_eq!(m.write_header(&mut ctx2, &mut io), Ok(()));
    assert!(io.into_bytes().is_empty());
    let _ = &mut ctx;
}

// ===========================================================================
// tee_common.c
// ===========================================================================

fn dict_val<'a>(opts: &'a Option<AVDictionary>, key: &str) -> Option<&'a str> {
    av_dict_get(opts.as_ref(), key, None, 0).and_then(|e| e.value.as_deref())
}

#[test]
fn tee_common_constants() {
    assert_eq!(SLAVE_OPT_OPEN, "[");
    assert_eq!(SLAVE_OPT_CLOSE, "]");
    assert_eq!(SLAVE_OPT_DELIM, ":]");
}

#[test]
fn tee_parse_slave_options_basic() {
    // No leading '[' -> filename is the whole string, no options.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::from("untouched");
    assert_eq!(
        ff_tee_parse_slave_options("plain.mkv", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "plain.mkv");
    assert!(opts.is_none());

    // Empty brackets -> filename after "[]", no options.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[]out.mkv", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "out.mkv");
    assert!(opts.is_none());

    // One option.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5]out.mkv", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "out.mkv");
    assert_eq!(dict_val(&opts, "f"), Some("md5"));

    // Two options separated by ':'.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5:hash=sha256]out file.mkv", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "out file.mkv");
    assert_eq!(dict_val(&opts, "f"), Some("md5"));
    assert_eq!(dict_val(&opts, "hash"), Some("sha256"));

    // Empty value is stored as "".
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[a=]out", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "out");
    assert_eq!(dict_val(&opts, "a"), Some(""));

    // Only one ']' is consumed: extra brackets stay in the filename.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5]]out", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "]out");
    assert_eq!(dict_val(&opts, "f"), Some("md5"));

    // Bracketed string with no filename after ']'.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5]", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "");
    assert_eq!(dict_val(&opts, "f"), Some("md5"));

    // Escaped delimiter inside a value.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[k=a\\:b]out", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "out");
    assert_eq!(dict_val(&opts, "k"), Some("a:b"));
}

#[test]
fn tee_parse_slave_options_errors() {
    // Unterminated options: returns EINVAL and frees any parsed options.
    let mut opts: Option<AVDictionary> = Some(AVDictionary::default());
    let mut filename = String::from("keep");
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5", &mut opts, &mut filename),
        -22
    );
    assert!(opts.is_none());
    assert_eq!(filename, "keep");

    // Missing '=' -> "No option found near ..." path.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::from("keep2");
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5:bad]out", &mut opts, &mut filename),
        -22
    );
    assert!(opts.is_none());
    assert_eq!(filename, "keep2");

    // Leading "[[" starts parsing at the second '[' and fails.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[[f=md5]]out", &mut opts, &mut filename),
        -22
    );
    assert!(opts.is_none());

    // Trailing ':' before ']' leaves "]" as the next option -> error.
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5:]out", &mut opts, &mut filename),
        -22
    );
    assert!(opts.is_none());
}

// ===========================================================================
// CLI oracles against system ffmpeg 9.1
// ===========================================================================

#[test]
fn cli_hash_formats_match_system_ffmpeg() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };
    let dir = temp_dir("cli_hash");
    let raw = pcm_bytes();
    std::fs::write(dir.join("pcm.raw"), &raw).unwrap();

    for (format, kind, expected) in [
        ("md5", HashMuxerKind::Md5, PCM_MD5_OUT),
        ("hash", HashMuxerKind::Hash, PCM_HASH_OUT),
        (
            "framemd5",
            HashMuxerKind::FrameMd5,
            PCM_FRAMEMD5_OUT,
        ),
        (
            "framehash",
            HashMuxerKind::FrameHash,
            PCM_FRAMEHASH_OUT,
        ),
        (
            "streamhash",
            HashMuxerKind::StreamHash,
            PCM_STREAMHASH_OUT,
        ),
    ] {
        let cli = cli_hash_format(&ffmpeg, &dir, format, &[]);
        assert_eq!(cli, expected.as_bytes(), "CLI bytes for -f {format}");

        let packets = if matches!(kind, HashMuxerKind::FrameHash | HashMuxerKind::FrameMd5) {
            packets_from_cli_dump(&raw, &cli)
        } else {
            pcm_packets(&raw)
        };
        let mut ctx = audio_ctx();
        let mut m = HashMuxer::new(kind);
        let ours = run_mux(&mut m, &mut ctx, &packets);
        assert_eq!(ours, cli, "Rust vs CLI bytes for -f {format}");
    }

    // md5 / hash / streamhash: packet split is irrelevant to the digest.
    for (kind, expected) in [
        (HashMuxerKind::Md5, PCM_MD5_OUT),
        (HashMuxerKind::Hash, PCM_HASH_OUT),
        (HashMuxerKind::StreamHash, PCM_STREAMHASH_OUT),
    ] {
        let mut ctx = audio_ctx();
        let mut m = HashMuxer::new(kind);
        let mut pkts = Vec::new();
        for chunk in raw.chunks(137) {
            let mut p = AVPacket::new(chunk);
            p.stream_index = 0;
            pkts.push(p);
        }
        let out = run_mux_str(&mut m, &mut ctx, &pkts);
        assert_eq!(out, expected);
    }

    // framehash / framemd5: derive packet fields from the upstream CLI dump
    // and compare our output byte-for-byte.
    for (format, kind) in [
        ("framemd5", HashMuxerKind::FrameMd5),
        ("framehash", HashMuxerKind::FrameHash),
    ] {
        let cli = cli_hash_format(&ffmpeg, &dir, format, &[]);
        let packets = packets_from_cli_dump(&raw, &cli);
        let mut ctx = audio_ctx();
        let mut m = HashMuxer::new(kind);
        let ours = run_mux(&mut m, &mut ctx, &packets);
        assert_eq!(ours, cli, "Rust vs CLI bytes for -f {format}");
    }

    // format_version 1 for streamhash and framehash.
    let cli_v1 = cli_hash_format(&ffmpeg, &dir, "streamhash", &["-format_version", "1"]);
    assert_eq!(cli_v1, PCM_STREAMHASH_V1_OUT.as_bytes());
    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::StreamHash);
    m.ctx.format_version = 1;
    let packets = pcm_packets(&raw);
    let ours_v1 = run_mux(&mut m, &mut ctx, &packets);
    assert_eq!(ours_v1, cli_v1);

    let cli_framehash_v1 = cli_hash_format(&ffmpeg, &dir, "framehash", &["-format_version", "1"]);
    let packets = packets_from_cli_dump(&raw, &cli_framehash_v1);
    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::FrameHash);
    m.ctx.format_version = 1;
    let ours = run_mux(&mut m, &mut ctx, &packets);
    assert_eq!(ours, cli_framehash_v1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_tee_slave_options_match_system_ffmpeg() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };
    let dir = temp_dir("cli_tee");
    let raw = pcm_bytes();
    std::fs::write(dir.join("pcm.raw"), &raw).unwrap();

    // Valid slave options: ffmpeg's tee muxer parses [f=md5] and writes the
    // md5 muxer output. Our parser + hashenc md5 muxer must produce the same
    // bytes.
    let out = ffmpeg_output(
        &ffmpeg,
        &dir,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-i",
            "pcm.raw",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-f",
            "tee",
            "[f=md5]tee_out.md5",
        ],
    );
    assert!(
        out.status.success(),
        "ffmpeg tee failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cli_md5 = std::fs::read(dir.join("tee_out.md5")).unwrap();
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5]tee_out.md5", &mut opts, &mut filename),
        0
    );
    assert_eq!(filename, "tee_out.md5");
    assert_eq!(dict_val(&opts, "f"), Some("md5"));
    let mut ctx = audio_ctx();
    let mut m = HashMuxer::new(HashMuxerKind::Md5);
    let packets = pcm_packets(&raw);
    let ours = run_mux(&mut m, &mut ctx, &packets);
    assert_eq!(ours, cli_md5);
    assert_eq!(ours, PCM_MD5_OUT.as_bytes());

    // Malformed slave options: upstream logs "Unterminated slave options in
    // \"...\"" and fails with EINVAL.
    let out = ffmpeg_output(
        &ffmpeg,
        &dir,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-i",
            "pcm.raw",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-f",
            "tee",
            "[f=md5tee.md5",
        ],
    );
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr)
            .contains("Unterminated slave options in \"[f=md5tee.md5\""),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5tee.md5", &mut opts, &mut filename),
        -22
    );
    assert!(opts.is_none());

    // Malformed option key: upstream logs "No option found near \"...\"".
    let out = ffmpeg_output(
        &ffmpeg,
        &dir,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-i",
            "pcm.raw",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-f",
            "tee",
            "[f=md5:bad]tee_bad.md5",
        ],
    );
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("No option found near \"bad]tee_bad.md5\""),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut opts: Option<AVDictionary> = None;
    let mut filename = String::new();
    assert_eq!(
        ff_tee_parse_slave_options("[f=md5:bad]tee_bad.md5", &mut opts, &mut filename),
        -22
    );
    assert!(opts.is_none());

    let _ = std::fs::remove_dir_all(&dir);
}
