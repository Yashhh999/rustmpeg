//! Oracle tests for `libavcodec/wrapped_avframe.c` (FFmpeg release/9.1) â†’
//! [`rustmpeg_codecs_video::wrapped_avframe`].
//!
//! # Oracles
//!
//! 1. **gcc C harness** ([`C_ORACLE_TRANSCRIPT`]): a gcc-compiled program
//!    containing the *verbatim* release/9.1 `wrapped_avframe_release_buffer`,
//!    `wrapped_avframe_encode` and `wrapped_avframe_decode` bodies over
//!    layout-verified stubs (`sizeof(AVFrame) = 424`, gcc `offsetof`
//!    harness).  The captured transcript is embedded below; the tests parse
//!    it and assert that the Rust port reproduces every comparable value
//!    (return codes, packet flags, frame fields, capabilities, long names).
//! 2. **Live system ffmpeg 9.1**: `-h encoder=wrapped_avframe`,
//!    `-h decoder=wrapped_avframe`, `-codecs`, `-encoders`, `-decoders`
//!    and an end-to-end `-c:v wrapped_avframe -f null` encode.  `PATH` is
//!    walked for `ffmpeg`/`ffprobe`, skipping any binary whose `-version`
//!    mentions `rustmpeg` (Cargo prepends `target/debug`).  The tests skip
//!    gracefully when no system ffmpeg is present.
//! 3. **Hex fixture** ([`PLANES_HEX`]): the deterministic 64x48 yuv420p
//!    plane bytes used by the C harness, embedded as hex and used as the
//!    known-answer frame content.
//!
//! # Documented deviations (C â†’ Rust)
//!
//! * The C packet shares the input frame's plane buffers by refcount; the
//!   Rust payload is a self-contained deep copy (the crate forbids
//!   `unsafe`), so the pointer-identity lines (`buf0_shared`,
//!   `data0_shared`, `buf_size`, `release_calls`) are not comparable.  All
//!   field values, plane bytes and return codes are.
//! * C sets `pkt->size = sizeof(AVFrame)` (424) and allocates 488 bytes;
//!   the local `AVPacket` derives its size from the buffer, so the Rust
//!   packet size is the full serialized image length (always `>= 424`).
//! * C's `av_mallocz`/`av_buffer_create` OOM paths abort in Rust (allocation
//!   failure); only the `av_frame_clone` OOM path is representable.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codecs_video::wrapped_avframe::{
    FF_WRAPPED_AVFRAME_DECODER, FF_WRAPPED_AVFRAME_ENCODER, SIZEOF_AVFRAME, WrappedAvframeDecoder,
    WrappedAvframeEncoder, wrapped_avframe_decode, wrapped_avframe_encode,
    WRAPPED_AVFRAME_ENCODER_CAPS,
};
use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, avcodec_open2, AVCodecHandle, AVCodecInstance};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WRAPPED_AVFRAME};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::decode::{
    av_packet_alloc, avcodec_receive_frame, avcodec_send_packet,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::frame::{AVBuffer, AVFrame, AV_NUM_DATA_POINTERS, pkt_flag};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{av_frame_clone, av_frame_ref, AVRational, AV_INPUT_BUFFER_PADDING_SIZE, AV_NOPTS_VALUE};

/// Captured transcript of the gcc C harness (verbatim release/9.1 bodies).
const C_ORACLE_TRANSCRIPT: &str = "\
sizeof(AVFrame)=424
sizeof(AVFrame)+AV_INPUT_BUFFER_PADDING_SIZE=488
input: w=64 h=48 fmt=0 pts=12345 dts=12340 tb=1/25 sar=1/1 nb_samples=0 ch=0/0 flags=0x2 dur=1
encode: ret=0 got_packet=1 size=424 flags=0x1 buf_size=488
encode: buf_flags=0x1 buf_readonly=1 data_is_buf_data=1
wrapped: w=64 h=48 fmt=0 pts=12345 dts=12340 tb=1/25 sar=1/1 nb_samples=0 ch=0/0 flags=0x2 dur=1
encode: buf0_shared=1 data0_shared=1 data0_plane0_bytes_equal=1
encode: pkt_pts=-9223372036854775808 pkt_dts=-9223372036854775808 pkt_pos=-1
decode_untrusted: ret=-1 got_frame=0
decode_short: ret=-22 got_frame=0
decode_ok: ret=0 got_frame=1
decoded: w=64 h=48 fmt=0 pts=12345 dts=12340 tb=1/25 sar=1/1 nb_samples=0 ch=0/0 flags=0x2 dur=1
decode_ok: buf0_shared=1 data0_shared=1
decode_big: ret=0 got_frame=1
release_calls_before_unref=0 frame_frees_before_unref=1
release_calls_after_unref=1 frame_frees_after_unref=2 pkt_buf=0000000000000000
encode_clone_oom: ret=-12 got_packet=0
encode_mallocz_oom: ret=-12 got_packet=0
encode_buffer_oom: ret=-12 got_packet=0
encoder_caps=0x104000
encoder_long_name=AVFrame to AVPacket passthrough
decoder_long_name=AVPacket to AVFrame passthrough
";

/// `ffmpeg -h encoder=wrapped_avframe` (system 9.1, LF-normalized).
const FFMPEG_ENCODER_HELP: &str = "\
Encoder wrapped_avframe [AVFrame to AVPacket passthrough]:
    General capabilities: paramchange reorderedopaque 
    Threading capabilities: none
";

/// `ffmpeg -h decoder=wrapped_avframe` (system 9.1, LF-normalized).
const FFMPEG_DECODER_HELP: &str = "\
Decoder wrapped_avframe [AVPacket to AVFrame passthrough]:
    General capabilities: none
    Threading capabilities: none
";

/// `ffmpeg -codecs` line (system 9.1).
const FFMPEG_CODECS_LINE: &str = " DEV..S wrapped_avframe      AVFrame to AVPacket passthrough";
/// `ffmpeg -encoders` line (system 9.1).
const FFMPEG_ENCODERS_LINE: &str = " V..... wrapped_avframe      AVFrame to AVPacket passthrough";
/// `ffmpeg -decoders` line (system 9.1).
const FFMPEG_DECODERS_LINE: &str = " V..... wrapped_avframe      AVPacket to AVFrame passthrough";

/// Deterministic 64x48 yuv420p plane bytes: Y[i] = (i*7) as u8 (3072 bytes),
/// U[i] = (i*13) as u8 (768 bytes), V[i] = (i*29) as u8 (768 bytes).
const PLANES_HEX: &str =
    "00070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f9000d1a2734414e5b6875828f9ca9b6c3d0ddeaf704111e2b3845525f6c798693a0adbac7d4e1eefb0815222f3c495663707d8a97a4b1becbd8e5f2ff0c192633404d5a6774818e9ba8b5c2cfdce9f603101d2a3744515e6b7885929facb9c6d3e0edfa0714212e3b4855626f7c8996a3b0bdcad7e4f1fe0b1825323f4c596673808d9aa7b4c1cedbe8f5020f1c293643505d6a7784919eabb8c5d2dfecf90613202d3a4754616e7b8895a2afbcc9d6e3f0fd0a1724313e4b5865727f8c99a6b3c0cddae7f4010e1b2835424f5c697683909daab7c4d1deebf805121f2c394653606d7a8794a1aebbc8d5e2effc091623303d4a5764717e8b98a5b2bfccd9e6f3000d1a2734414e5b6875828f9ca9b6c3d0ddeaf704111e2b3845525f6c798693a0adbac7d4e1eefb0815222f3c495663707d8a97a4b1becbd8e5f2ff0c192633404d5a6774818e9ba8b5c2cfdce9f603101d2a3744515e6b7885929facb9c6d3e0edfa0714212e3b4855626f7c8996a3b0bdcad7e4f1fe0b1825323f4c596673808d9aa7b4c1cedbe8f5020f1c293643505d6a7784919eabb8c5d2dfecf90613202d3a4754616e7b8895a2afbcc9d6e3f0fd0a1724313e4b5865727f8c99a6b3c0cddae7f4010e1b2835424f5c697683909daab7c4d1deebf805121f2c394653606d7a8794a1aebbc8d5e2effc091623303d4a5764717e8b98a5b2bfccd9e6f3000d1a2734414e5b6875828f9ca9b6c3d0ddeaf704111e2b3845525f6c798693a0adbac7d4e1eefb0815222f3c495663707d8a97a4b1becbd8e5f2ff0c192633404d5a6774818e9ba8b5c2cfdce9f603101d2a3744515e6b7885929facb9c6d3e0edfa0714212e3b4855626f7c8996a3b0bdcad7e4f1fe0b1825323f4c596673808d9aa7b4c1cedbe8f5020f1c293643505d6a7784919eabb8c5d2dfecf90613202d3a4754616e7b8895a2afbcc9d6e3f0fd0a1724313e4b5865727f8c99a6b3c0cddae7f4010e1b2835424f5c697683909daab7c4d1deebf805121f2c394653606d7a8794a1aebbc8d5e2effc091623303d4a5764717e8b98a5b2bfccd9e6f3001d3a577491aecbe805223f5c7996b3d0ed0a2744617e9bb8d5f20f2c496683a0bddaf714314e6b88a5c2dffc193653708daac7e4011e3b587592afcce90623405d7a97b4d1ee0b2845627f9cb9d6f3102d4a6784a1bedbf815324f6c89a6c3e0fd1a3754718eabc8e5021f3c597693b0cdea0724415e7b98b5d2ef0c294663809dbad7f4112e4b6885a2bfdcf91633506d8aa7c4e1fe1b3855728facc9e603203d5a7794b1ceeb0825425f7c99b6d3f00d2a4764819ebbd8f5122f4c6986a3c0ddfa1734516e8ba8c5e2ff1c39567390adcae704213e5b7895b2cfec092643607d9ab7d4f10e2b4865829fbcd9f613304d6a87a4c1defb1835526f8ca9c6e3001d3a577491aecbe805223f5c7996b3d0ed0a2744617e9bb8d5f20f2c496683a0bddaf714314e6b88a5c2dffc193653708daac7e4011e3b587592afcce90623405d7a97b4d1ee0b2845627f9cb9d6f3102d4a6784a1bedbf815324f6c89a6c3e0fd1a3754718eabc8e5021f3c597693b0cdea0724415e7b98b5d2ef0c294663809dbad7f4112e4b6885a2bfdcf91633506d8aa7c4e1fe1b3855728facc9e603203d5a7794b1ceeb0825425f7c99b6d3f00d2a4764819ebbd8f5122f4c6986a3c0ddfa1734516e8ba8c5e2ff1c39567390adcae704213e5b7895b2cfec092643607d9ab7d4f10e2b4865829fbcd9f613304d6a87a4c1defb1835526f8ca9c6e3001d3a577491aecbe805223f5c7996b3d0ed0a2744617e9bb8d5f20f2c496683a0bddaf714314e6b88a5c2dffc193653708daac7e4011e3b587592afcce90623405d7a97b4d1ee0b2845627f9cb9d6f3102d4a6784a1bedbf815324f6c89a6c3e0fd1a3754718eabc8e5021f3c597693b0cdea0724415e7b98b5d2ef0c294663809dbad7f4112e4b6885a2bfdcf91633506d8aa7c4e1fe1b3855728facc9e603203d5a7794b1ceeb0825425f7c99b6d3f00d2a4764819ebbd8f5122f4c6986a3c0ddfa1734516e8ba8c5e2ff1c39567390adcae704213e5b7895b2cfec092643607d9ab7d4f10e2b4865829fbcd9f613304d6a87a4c1defb1835526f8ca9c6e3";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "hex fixture must have even length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).expect("hex digit"))
        .collect()
}

/// One line of the C oracle transcript by prefix.
fn c_line(prefix: &str) -> &'static str {
    C_ORACLE_TRANSCRIPT
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("C oracle transcript missing line {prefix:?}"))
}

/// A `key=value` token from a C oracle transcript line.
fn c_kv<'a>(line: &'a str, key: &str) -> &'a str {
    let pat = format!("{key}=");
    line.split_whitespace()
        .find_map(|t| t.strip_prefix(&pat))
        .unwrap_or_else(|| panic!("C oracle line {line:?} missing {key}"))
}

/// The rest of a C oracle transcript line after `prefix` (for values that
/// contain spaces, e.g. the long names).
fn c_rest(prefix: &str) -> &'static str {
    c_line(prefix)
        .strip_prefix(prefix)
        .unwrap()
        .trim()
}

/// Walk `PATH` for `ffmpeg`/`ffprobe`, skipping binaries whose `-version`
/// mentions `rustmpeg` (Cargo prepends `target/debug`).
fn system_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let exe = dir.join(if cfg!(windows) {
            format!("{name}.exe")
        } else {
            name.to_string()
        });
        let Ok(out) = Command::new(&exe).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("rustmpeg") {
            continue;
        }
        if out.status.success() {
            return Some(exe);
        }
    }
    None
}

/// Run a system tool and return its stdout (LF-normalized).
fn run_tool(exe: &std::path::Path, args: &[&str]) -> String {
    let out = Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()));
    String::from_utf8_lossy(&out.stdout)
        .replace("\r\n", "\n")
        .replace('\r', "\n")
}

/// The 64x48 yuv420p frame used by the C harness, built from the hex fixture.
fn oracle_frame() -> AVFrame {
    let bytes = hex_decode(PLANES_HEX);
    assert_eq!(bytes.len(), 64 * 48 + 32 * 24 + 32 * 24);
    let (y, rest) = bytes.split_at(64 * 48);
    let (u, v) = rest.split_at(32 * 24);
    // Independent known-answer cross-check of the deterministic formula.
    for (i, &b) in y.iter().enumerate() {
        assert_eq!(b, (i * 7) as u8, "Y[{i}]");
    }
    for (i, &b) in u.iter().enumerate() {
        assert_eq!(b, (i * 13) as u8, "U[{i}]");
    }
    for (i, &b) in v.iter().enumerate() {
        assert_eq!(b, (i * 29) as u8, "V[{i}]");
    }

    let mut f = AVFrame::new();
    f.width = 64;
    f.height = 48;
    f.format = AV_PIX_FMT_YUV420P;
    f.pts = 12345;
    f.pkt_dts = 12340;
    f.time_base = AVRational::new(1, 25);
    f.sample_aspect_ratio = AVRational::new(1, 1);
    f.pict_type = 1;
    f.quality = -6_553_600; // 0xFF9C_0000 as i32
    f.flags = 2; // AV_FRAME_FLAG_KEY
    f.color_range = 1;
    f.color_primaries = 1;
    f.color_trc = 1;
    f.colorspace = 1;
    f.best_effort_timestamp = 12345;
    f.duration = 1;
    f.linesize[0] = 64;
    f.linesize[1] = 32;
    f.linesize[2] = 32;
    f.buf[0] = Some(AVBuffer::from_bytes(y));
    f.buf[1] = Some(AVBuffer::from_bytes(u));
    f.buf[2] = Some(AVBuffer::from_bytes(v));
    f
}

/// Format a frame exactly like the C harness `dump_frame()` line.
fn format_frame_line(tag: &str, f: &AVFrame) -> String {
    format!(
        "{tag}: w={} h={} fmt={} pts={} dts={} tb={}/{} sar={}/{} nb_samples={} ch={}/{} flags=0x{:x} dur={}",
        f.width,
        f.height,
        f.format,
        f.pts,
        f.pkt_dts,
        f.time_base.num,
        f.time_base.den,
        f.sample_aspect_ratio.num,
        f.sample_aspect_ratio.den,
        f.nb_samples,
        f.ch_layout.order,
        f.ch_layout.nb_channels,
        f.flags,
        f.duration,
    )
}

/// Open a decoder `AVCodecContext` carrying the real descriptor.
fn open_decoder_ctx() -> rustmpeg_codec_core::avcodec::AVCodecContext {
    let mut ctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_DECODER));
    let handle = AVCodecHandle {
        codec: FF_WRAPPED_AVFRAME_DECODER,
        instance: AVCodecInstance::Decoder(Box::new(WrappedAvframeDecoder::new())),
    };
    avcodec_open2(&mut ctx, Some(handle), None).unwrap();
    ctx
}

/// Encode `f` and return the packet.
fn encode_packet(f: &AVFrame) -> rustmpeg_util::AVPacket {
    let mut avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
    let mut pkt = av_packet_alloc();
    let mut got = 0;
    let ret = wrapped_avframe_encode(&mut avctx, &mut pkt, f, &mut got);
    assert_eq!(ret, 0, "encode failed: {ret}");
    assert_eq!(got, 1);
    pkt
}

/// Decode `pkt` (ORing in `AV_PKT_FLAG_TRUSTED`) into a fresh frame.
fn decode_packet(pkt: &rustmpeg_util::AVPacket) -> (AVFrame, i32, i32) {
    let mut avctx = open_decoder_ctx();
    let mut trusted = pkt.clone();
    trusted.flags |= pkt_flag::TRUSTED;
    let mut out = AVFrame::new();
    let mut got = 0;
    let ret = wrapped_avframe_decode(&mut avctx, &mut out, &mut got, &trusted);
    (out, ret, got)
}

/// Decode `pkt` through the public send/receive framework, so
/// `avctx->internal->last_pkt_props` is populated exactly like C's
/// `avcodec_send_packet()` before the decoder callback runs.
fn decode_via_framework(pkt: &rustmpeg_util::AVPacket) -> (AVFrame, Result<(), i32>) {
    let mut ctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_DECODER));
    let handle = AVCodecHandle {
        codec: FF_WRAPPED_AVFRAME_DECODER,
        instance: AVCodecInstance::Decoder(Box::new(WrappedAvframeDecoder::new())),
    };
    avcodec_open2(&mut ctx, Some(handle), None).unwrap();
    let mut trusted = pkt.clone();
    trusted.flags |= pkt_flag::TRUSTED;
    avcodec_send_packet(&mut ctx, Some(&trusted)).unwrap();
    let mut out = AVFrame::new();
    let ret = avcodec_receive_frame(&mut ctx, &mut out);
    (out, ret)
}

// ---------------------------------------------------------------------------
// C oracle (gcc harness transcript)
// ---------------------------------------------------------------------------

#[test]
fn c_oracle_sizes_caps_and_names() {
    let sizeof_line = c_line("sizeof(AVFrame)=");
    let sizeof: usize = sizeof_line
        .strip_prefix("sizeof(AVFrame)=")
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(SIZEOF_AVFRAME, sizeof);

    let padded_line = c_line("sizeof(AVFrame)+AV_INPUT_BUFFER_PADDING_SIZE=");
    let padded: usize = padded_line
        .strip_prefix("sizeof(AVFrame)+AV_INPUT_BUFFER_PADDING_SIZE=")
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(SIZEOF_AVFRAME + AV_INPUT_BUFFER_PADDING_SIZE, padded);

    let caps = c_kv(c_line("encoder_caps="), "encoder_caps");
    assert_eq!(
        WRAPPED_AVFRAME_ENCODER_CAPS,
        i32::from_str_radix(caps.strip_prefix("0x").unwrap(), 16).unwrap()
    );
    assert_eq!(WRAPPED_AVFRAME_ENCODER_CAPS, 0x10_4000);
    assert_eq!(
        FF_WRAPPED_AVFRAME_ENCODER.capabilities,
        WRAPPED_AVFRAME_ENCODER_CAPS
    );
    assert_eq!(FF_WRAPPED_AVFRAME_DECODER.capabilities, 0);

    assert_eq!(
        c_rest("encoder_long_name="),
        FF_WRAPPED_AVFRAME_ENCODER.long_name
    );
    assert_eq!(
        c_rest("decoder_long_name="),
        FF_WRAPPED_AVFRAME_DECODER.long_name
    );
    assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.name, "wrapped_avframe");
    assert_eq!(FF_WRAPPED_AVFRAME_DECODER.name, "wrapped_avframe");
    assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.id, AV_CODEC_ID_WRAPPED_AVFRAME);
    assert_eq!(FF_WRAPPED_AVFRAME_DECODER.id, AV_CODEC_ID_WRAPPED_AVFRAME);
    assert_eq!(FF_WRAPPED_AVFRAME_ENCODER.media_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(FF_WRAPPED_AVFRAME_DECODER.media_type, AVMEDIA_TYPE_VIDEO);
}

#[test]
fn c_oracle_encode_decode_transcript() {
    let f = oracle_frame();

    // input: line
    assert_eq!(format_frame_line("input", &f), c_line("input:"));

    // encode: ret=0 got_packet=1 size=424 flags=0x1 buf_size=488
    let enc = c_line("encode: ret=");
    let mut avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_ENCODER));
    let mut pkt = av_packet_alloc();
    let mut got = 0;
    let ret = wrapped_avframe_encode(&mut avctx, &mut pkt, &f, &mut got);
    assert_eq!(ret, c_kv(enc, "ret").parse::<i32>().unwrap());
    assert_eq!(got, c_kv(enc, "got_packet").parse::<i32>().unwrap());
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
    assert_eq!(c_kv(enc, "flags"), "0x1");
    // C pkt->size == sizeof(AVFrame); the local packet carries the whole
    // serialized image (documented deviation), always >= sizeof(AVFrame).
    let c_size: usize = c_kv(enc, "size").parse().unwrap();
    assert_eq!(c_size, SIZEOF_AVFRAME);
    assert!(pkt.size() >= SIZEOF_AVFRAME);
    // C allocates sizeof(AVFrame)+64 bytes; the serialized image is larger.
    let c_buf_size: usize = c_kv(enc, "buf_size").parse().unwrap();
    assert_eq!(c_buf_size, SIZEOF_AVFRAME + AV_INPUT_BUFFER_PADDING_SIZE);
    assert!(pkt.buf.is_some());
    assert!(pkt.buf.as_ref().unwrap().len() >= c_buf_size);

    // encode: pkt_pts/pkt_dts/pkt_pos are untouched by the encoder.
    let pts_line = c_line("encode: pkt_pts=");
    assert_eq!(
        c_kv(pts_line, "pkt_pts").parse::<i64>().unwrap(),
        AV_NOPTS_VALUE
    );
    assert_eq!(pkt.pts, AV_NOPTS_VALUE);
    assert_eq!(pkt.dts, AV_NOPTS_VALUE);
    assert_eq!(pkt.pos, -1);

    // decode_untrusted: ret=-1 got_frame=0
    let untrusted = c_line("decode_untrusted:");
    let mut dec_avctx = open_decoder_ctx();
    let mut got = 0;
    let mut out = AVFrame::new();
    let ret = wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &pkt);
    assert_eq!(ret, c_kv(untrusted, "ret").parse::<i32>().unwrap());
    assert_eq!(got, c_kv(untrusted, "got_frame").parse::<i32>().unwrap());

    // decode_short: ret=-22 got_frame=0
    let short = c_line("decode_short:");
    let mut short_pkt = pkt.clone();
    short_pkt.flags |= pkt_flag::TRUSTED;
    short_pkt.buf = Some(AVBuffer::from_bytes(&pkt.data()[..SIZEOF_AVFRAME - 1]));
    short_pkt.offset = 0;
    let mut got = 0;
    let mut out = AVFrame::new();
    let ret = wrapped_avframe_decode(&mut dec_avctx, &mut out, &mut got, &short_pkt);
    assert_eq!(ret, c_kv(short, "ret").parse::<i32>().unwrap());
    assert_eq!(got, c_kv(short, "got_frame").parse::<i32>().unwrap());

    // decode_ok: ret=0 got_frame=1 (trusted, exact size).  Driven through the
    // public framework so last_pkt_props is populated like C.  The encoder
    // leaves pts/dts/duration untouched (C's encode_set_packet_props fills
    // them from the frame); set them like the framework would.
    let ok = c_line("decode_ok: ret=");
    let mut trusted = pkt.clone();
    trusted.flags |= pkt_flag::TRUSTED;
    trusted.pts = f.pts;
    trusted.dts = f.pkt_dts;
    trusted.duration = f.duration;
    let (out, ret) = decode_via_framework(&trusted);
    assert_eq!(ret, Ok(()));
    assert_eq!(c_kv(ok, "ret").parse::<i32>().unwrap(), 0);
    assert_eq!(c_kv(ok, "got_frame").parse::<i32>().unwrap(), 1);
    // ff_decode_frame_props() overwrites pts/duration with the packet's.
    assert_eq!(out.pts, trusted.pts);
    assert_eq!(out.duration, trusted.duration);
    assert_eq!(format_frame_line("decoded", &out), c_line("decoded:"));

    // decode_big: ret=0 got_frame=1 (trusted, oversized)
    let big = c_line("decode_big:");
    let mut big_pkt = pkt.clone();
    big_pkt.flags |= pkt_flag::TRUSTED;
    big_pkt.buf = Some(AVBuffer::from_bytes(
        &[pkt.data(), &[0u8; 100]].concat(),
    ));
    big_pkt.offset = 0;
    let (out, ret) = decode_via_framework(&big_pkt);
    assert_eq!(ret, Ok(()));
    assert_eq!(c_kv(big, "ret").parse::<i32>().unwrap(), 0);
    assert_eq!(c_kv(big, "got_frame").parse::<i32>().unwrap(), 1);
    assert_eq!(out.width, 64);

    // encode_clone_oom: ret=-12 got_packet=0
    let oom = c_line("encode_clone_oom:");
    let empty = AVFrame::new();
    let mut oom_pkt = av_packet_alloc();
    let mut got = 0;
    let ret = wrapped_avframe_encode(&mut avctx, &mut oom_pkt, &empty, &mut got);
    assert_eq!(ret, c_kv(oom, "ret").parse::<i32>().unwrap());
    assert_eq!(got, c_kv(oom, "got_packet").parse::<i32>().unwrap());
}

#[test]
fn c_oracle_wrapped_frame_fields() {
    // The C harness's "wrapped:" line equals the "input:" line: the stored
    // AVFrame keeps every field.  Decode through the public framework with a
    // packet whose pts/duration match the frame so ff_decode_frame_props()
    // is a no-op.
    let f = oracle_frame();
    let pkt = encode_packet(&f);
    let mut trusted = pkt.clone();
    trusted.flags |= pkt_flag::TRUSTED;
    trusted.pts = f.pts;
    trusted.dts = f.pkt_dts;
    trusted.duration = f.duration;
    let (out, ret) = decode_via_framework(&trusted);
    assert_eq!(ret, Ok(()));
    assert_eq!(format_frame_line("wrapped", &out), c_line("wrapped:"));
    for i in 0..AV_NUM_DATA_POINTERS {
        assert_eq!(out.plane(i), f.plane(i), "plane {i}");
    }
}

// ---------------------------------------------------------------------------
// Hex fixture round trip
// ---------------------------------------------------------------------------

#[test]
fn hex_fixture_roundtrip() {
    let f = oracle_frame();
    let pkt = encode_packet(&f);
    let (out, ret, got) = decode_packet(&pkt);
    assert_eq!(ret, 0);
    assert_eq!(got, 1);
    // Plane bytes are bit-exact through the deep-copy serialization.
    for i in 0..3 {
        assert_eq!(out.plane(i), f.plane(i), "plane {i}");
    }
    assert_eq!(out.width, 64);
    assert_eq!(out.height, 48);
    assert_eq!(out.format, AV_PIX_FMT_YUV420P);
    assert_eq!(out.linesize, f.linesize);
}

#[test]
fn hex_fixture_is_4608_bytes() {
    assert_eq!(hex_decode(PLANES_HEX).len(), 4608);
}

// ---------------------------------------------------------------------------
// Trait adapters
// ---------------------------------------------------------------------------

#[test]
fn trait_encoder_decoder_roundtrip() {
    let f = oracle_frame();
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WRAPPED_AVFRAME);

    let mut enc = WrappedAvframeEncoder::new();
    enc.open(&par).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(Some(&f)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert!(pkt.is_key());
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_util::AVERROR_EOF);

    let mut dec = WrappedAvframeDecoder::new();
    dec.open(&par).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    let mut trusted = pkt;
    trusted.flags |= pkt_flag::TRUSTED;
    dec.send_packet(Some(&trusted)).unwrap();
    let out = dec.receive_frame().unwrap();
    assert_eq!(out.pts, trusted.pts);
    for i in 0..3 {
        assert_eq!(out.plane(i), f.plane(i), "plane {i}");
    }
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), rustmpeg_util::AVERROR_EOF);
}

#[test]
fn trait_decoder_rejects_untrusted() {
    let f = oracle_frame();
    let pkt = encode_packet(&f);
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WRAPPED_AVFRAME);
    let mut dec = WrappedAvframeDecoder::new();
    dec.open(&par).unwrap();
    // The encoder only sets AV_PKT_FLAG_KEY; the decoder requires TRUSTED.
    assert_eq!(dec.send_packet(Some(&pkt)).unwrap_err(), -1);
}

// ---------------------------------------------------------------------------
// Live system ffmpeg 9.1 oracle
// ---------------------------------------------------------------------------

#[test]
fn ffmpeg_version_is_9_1() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let text = run_tool(&ffmpeg, &["-version"]);
    let first = text.lines().next().unwrap_or_default();
    assert!(
        first.contains("9.1"),
        "system ffmpeg is not 9.1: {first}"
    );
}

#[test]
fn ffmpeg_encoder_help_matches() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let text = run_tool(&ffmpeg, &["-hide_banner", "-h", "encoder=wrapped_avframe"]);
    assert!(
        text.starts_with(FFMPEG_ENCODER_HELP),
        "ffmpeg -h encoder=wrapped_avframe mismatch:\n{text}"
    );
}

#[test]
fn ffmpeg_decoder_help_matches() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let text = run_tool(&ffmpeg, &["-hide_banner", "-h", "decoder=wrapped_avframe"]);
    assert!(
        text.starts_with(FFMPEG_DECODER_HELP),
        "ffmpeg -h decoder=wrapped_avframe mismatch:\n{text}"
    );
}

#[test]
fn ffmpeg_codec_list_lines_match() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    for (flag, expected) in [
        ("-codecs", FFMPEG_CODECS_LINE),
        ("-encoders", FFMPEG_ENCODERS_LINE),
        ("-decoders", FFMPEG_DECODERS_LINE),
    ] {
        let text = run_tool(&ffmpeg, &["-hide_banner", flag]);
        let line = text
            .lines()
            .find(|l| l.contains("wrapped_avframe"))
            .unwrap_or_else(|| panic!("no wrapped_avframe line in ffmpeg {flag}"));
        assert_eq!(line, expected, "ffmpeg {flag} wrapped_avframe line");
    }
}

#[test]
fn ffmpeg_end_to_end_encode() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=1",
            "-frames:v",
            "1",
            "-c:v",
            "wrapped_avframe",
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("run system ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg wrapped_avframe encode failed: {:?}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn ffprobe_version_is_9_1() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    let text = run_tool(&ffprobe, &["-version"]);
    let first = text.lines().next().unwrap_or_default();
    assert!(
        first.contains("9.1"),
        "system ffprobe is not 9.1: {first}"
    );
}

// ---------------------------------------------------------------------------
// Serialization invariants
// ---------------------------------------------------------------------------

#[test]
fn serialized_image_magic_and_version() {
    let f = oracle_frame();
    let pkt = encode_packet(&f);
    let image = pkt.data();
    assert!(image.len() >= SIZEOF_AVFRAME + 8);
    assert_eq!(&image[SIZEOF_AVFRAME..SIZEOF_AVFRAME + 4], b"WAVF");
    assert_eq!(
        u32::from_le_bytes(image[SIZEOF_AVFRAME + 4..SIZEOF_AVFRAME + 8].try_into().unwrap()),
        1
    );
}

#[test]
fn serialized_header_scalar_fields() {
    let f = oracle_frame();
    let pkt = encode_packet(&f);
    let image = pkt.data();
    let rd_u64 = |off: usize| u64::from_le_bytes(image[off..off + 8].try_into().unwrap());
    let rd_i32 = |off: usize| rd_u64(off) as i32;
    let rd_i64 = |off: usize| rd_u64(off) as i64;

    // Field offsets verified by the gcc offsetof harness (see module docs).
    assert_eq!(rd_i32(104), f.width);
    assert_eq!(rd_i32(108), f.height);
    assert_eq!(rd_i32(112), f.nb_samples);
    assert_eq!(rd_i32(116), f.format);
    assert_eq!(rd_i32(120), f.pict_type);
    assert_eq!(rd_i32(124), f.sample_aspect_ratio.num);
    assert_eq!(rd_i32(128), f.sample_aspect_ratio.den);
    assert_eq!(rd_i64(136), f.pts);
    assert_eq!(rd_i64(144), f.pkt_dts);
    assert_eq!(rd_i32(152), f.time_base.num);
    assert_eq!(rd_i32(156), f.time_base.den);
    assert_eq!(rd_i32(160), f.quality);
    assert_eq!(rd_i64(168), 0); // opaque: not serializable
    assert_eq!(rd_i32(176), f.repeat_pict);
    assert_eq!(rd_i32(180), f.sample_rate);
    assert_eq!(rd_i32(256), 0); // nb_extended_buf
    assert_eq!(rd_i32(272), 0); // nb_side_data
    assert_eq!(rd_i32(276), f.flags);
    assert_eq!(rd_i32(280), f.color_range);
    assert_eq!(rd_i32(284), f.color_primaries);
    assert_eq!(rd_i32(288), f.color_trc);
    assert_eq!(rd_i32(292), f.colorspace);
    assert_eq!(rd_i32(296), f.chroma_location);
    assert_eq!(rd_i64(304), f.best_effort_timestamp);
    assert_eq!(rd_i32(320), f.decode_error_flags);
    assert_eq!(rd_u64(344), f.crop_top as u64);
    assert_eq!(rd_u64(352), f.crop_bottom as u64);
    assert_eq!(rd_u64(360), f.crop_left as u64);
    assert_eq!(rd_u64(368), f.crop_right as u64);
    assert_eq!(rd_i64(408), f.duration);
    assert_eq!(rd_i32(416), f.alpha_mode);
    // ch_layout
    assert_eq!(rd_i32(384), f.ch_layout.order);
    assert_eq!(rd_i32(388), f.ch_layout.nb_channels);
    assert_eq!(rd_u64(392), f.ch_layout.mask);
    // linesize[0..3]
    for i in 0..3 {
        assert_eq!(rd_i32(64 + i * 4), f.linesize[i]);
    }
}

#[test]
fn malformed_payload_is_rejected() {
    let mut pkt = av_packet_alloc();
    pkt.buf = Some(AVBuffer::from_bytes(&vec![0u8; SIZEOF_AVFRAME + 8]));
    pkt.offset = 0;
    pkt.flags = pkt_flag::TRUSTED;
    let mut avctx = open_decoder_ctx();
    let mut out = AVFrame::new();
    let mut got = 0;
    let ret = wrapped_avframe_decode(&mut avctx, &mut out, &mut got, &pkt);
    assert_eq!(ret, rustmpeg_util::AVERROR_INVALIDDATA);
    assert_eq!(got, 0);
}

#[test]
fn non_open_context_is_rejected() {
    // C dereferences avctx->internal; the port models the NULL dereference
    // as AVERROR(EINVAL).
    let f = oracle_frame();
    let pkt = encode_packet(&f);
    let mut trusted = pkt;
    trusted.flags |= pkt_flag::TRUSTED;
    let mut avctx = avcodec_alloc_context3(Some(&FF_WRAPPED_AVFRAME_DECODER));
    let mut out = AVFrame::new();
    let mut got = 0;
    let ret = wrapped_avframe_decode(&mut avctx, &mut out, &mut got, &trusted);
    assert_eq!(ret, -22);
    assert_eq!(got, 0);
}

#[test]
fn clone_shares_plane_buffers() {
    // av_frame_clone() (used by the encoder) shares the plane buffers.
    let f = oracle_frame();
    let c = av_frame_clone(&f).unwrap();
    for i in 0..3 {
        assert_eq!(c.plane(i), f.plane(i));
        assert_eq!(
            c.buf[i].as_ref().unwrap().data_ptr(),
            f.buf[i].as_ref().unwrap().data_ptr()
        );
    }
    let mut dst = AVFrame::new();
    assert_eq!(av_frame_ref(&mut dst, &f), 0);
    for i in 0..3 {
        assert_eq!(
            dst.buf[i].as_ref().unwrap().data_ptr(),
            f.buf[i].as_ref().unwrap().data_ptr()
        );
    }
}
