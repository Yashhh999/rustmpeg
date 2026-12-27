//! Differential oracle tests for the APNG demuxer
//! (`libavformat/apngdec.c`, FFmpeg release/9.1) against real ffprobe 9.1
//! (Gyan full build, walked from PATH; binaries whose `-version` mentions
//! "rustmpeg" are skipped).
//!
//! Fixtures are embedded as hex. The well-formed ones are compared against
//! a live `ffprobe -f apng -show_format -show_streams -show_packets -of
//! flat` run: stream fields, packet `pos`/`size`/`flags`/`duration` and
//! the packet payload bytes (the demuxer emits verbatim file slices).
//! `real_basic` is genuine ffmpeg 9.1 apng encoder output; the others are
//! crafted chunks with real CRC-32 (image payloads are valid zlib so the
//! decoder probe stays quiet).
//!
//! The demuxer-owned `pts`/`dts` are `AV_NOPTS_VALUE` (upstream leaves
//! them to `compute_pkt_fields()` in demux.c, which is what ffprobe
//! prints); the ffprobe `pts` sequence is cross-checked against the
//! cumulative durations instead.
//!
//! # Oracle limitation (looping)
//!
//! The release/9.1 source stops after `num_play` plays when
//! `ignore_loop == 0` (`ignore_loop || (num_play >= 1 && cur_loop ==
//! num_play)`). The Gyan 9.1 binary instead loops forever for any
//! `num_play` with `-ignore_loop 0` (verified with ffprobe and ffmpeg,
//! even for `num_play == 1`). The port follows the C source, so looping is
//! tested against the Rust state machine only, never against the live
//! binary.
//!
//! Malformed fixtures assert the demuxer's exact error codes; ffprobe is
//! run on them too (with `-f apng`) to confirm the same accept/reject
//! outcome.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APNG, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::apngdec::{probe_bytes, ApngDemuxer};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE, AVPacket};

// ---------------------------------------------------------------------------
// embedded fixtures (hex)
// ---------------------------------------------------------------------------

/// Genuine ffmpeg 9.1 apng encoder output: 3 frames (2 partial), pHYs,
/// num_play=1, delay 1/5.
const REAL_BASIC_HEX: &str = "89504e470d0a1a0a0000000d4948445200000020000000200802000000fc18eda300000009704859730000000100000001004f25c4d6000000086163544c0000000300000001b9ea8a560000001a6663544c0000000000000020000000200000000000000000000100050000917b64d70000022349444154789c63ac67f8c7800d34fe63820bfffd8f50c1cc8caefe1f0392341830fd47e86561a031608198359fc101dd502401071427a2abb4c7f001833d23dd7d305c2c106338cfc0c0b0a541998181e133b734030383c7b2a70c0c0c12ac20d98901e2a014e5fa8d8181c1bcee060303c3330623ac86aa7cbbcac0c0b02d541c8b0fda5bda19fecca96cb8c021c95054245d5414d6d7b78a81812121c18de1c3c5050b5e9eb9f5726293c9c4ae89f965f9781c9e9d9dcdf06acdd4a9d758ea184069763f58f4403d03c3ef1ca6fd0c0c7620eef4cd4fff39aecaf403cbbddc65bf8f81419ce1f02dbb75750cffea9383eb19981a41324a0c87eb6ae31818189a9a17dd63b0656060b8e5fd96e14113d37e3b0605bb818864b7e70c4545160c0c0c7d7d2790c50d3f322424e8fdf0d2caaf9c812c7e8fc136a1f93e9809723e1c78bc3e949d1d32103ed825c9b06b39d8ed922812e7f919ceafbf74f8b000388a0ec1c585182ec2d9ef18f4e1ec1da2763b56bda28e0fea6aea4091dcd244c007fe8d0cad8d29b77db7f7f581927f5191f47409ebbebe5546aca064bad213944c45190e4d6c3259cb31174f3255db2a9c9d9d7dcb1b9c4cd1e4aaebe7f4754b1715817219389e5741180b16ec320c104f48108ffd23cbc0c080663aa6dba74e9dea1d2a9e9dad8562c14730a9ba19e47c28e005d152e0e2327cfb4b060686c387d5c1524658c31d02ee706983fd811144b4002ca3168c5a306ac1a805a31650010000e2a9a7a5e3f74e1f0000001a6663544c00000001000000080000000a0000000000000000000100050000cae7a61a0000004f6664415400000002789c63fccb800e98ff81445830c4a180a58901a4603e83035c488e09bf0eca24c418ce3330306c6950c662547b4b3bc39f39950d1750244ed57f66f89da3d068c7c06087d372003ca610927eb7862b0000001a6663544c000000030000000a0000000a0000000000000002000100050000c45a622b000000646664415400000004789c63fccb00028e0c0870c80ec16661c00b5820620f18105ae40e91aa1b02c418ce3330306c6950c6a9bbbda59de1cf9cca860b207683018af4a9facf0cbf73141aed18c04e316b20c96e08d06538d4de94c4c0c05059378f806e000e47162d4cc6c2a20000000049454e44ae426082";
/// 6 frames: dispose PREVIOUS->BG (K), OVER (not K), delay_den 0 (K),
/// delay_num 0 (not K, dur 6667), partial OVER (not K), dispose BG (K).
const DISPOSE_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000600000001710a05260000001a6663544c0000000000000008000000080000000000000000000a00640200f5e10fdb0000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400012ba3b71b00000010666441540000000278da6360181e000000c80001f38b8a960000001a6663544c0000000300000008000000080000000000000000000a00000000feec379800000010666441540000000478da6360181e000000c80001536e554b0000001a6663544c0000000500000008000000080000000000000000000000640001614f0e2900000010666441540000000678da6360181e000000c800013332e0000000001a6663544c0000000700000002000000020000000100000001000a00640001bb8a77770000000f666441540000000878da6360400600000e000156a321a80000001a6663544c0000000900000008000000080000000000000000000a006401013201c57c00000010666441540000000a78da6360181e000000c80001a98859fb0000000049454e44ae426082";
/// 2 frames, num_play=3.
const NUMPLAY3_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c00000002000000036a84c2ca0000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d00000010666441540000000278da6360181e000000c80001f38b8a960000000049454e44ae426082";
/// 2 frames at 5 fps (delay 1/5), num_play=1.
const MAXFPS_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000200000001848aa3e60000001a6663544c0000000000000008000000080000000000000000000100050000f912fd5f0000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c00000001000000080000000800000000000000000001000500006261178b00000010666441540000000278da6360181e000000c80001f38b8a960000000049454e44ae426082";
/// fdAT sequence number jumps 2 -> 5 (warning + resync, no error).
const SEQ_GAP_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000200000001848aa3e60000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d0000000c666441540000000501010101010101015ab87c230000000049454e44ae426082";
/// tEXt chunk between fcTL and fdAT (appended to the frame packet).
const CHUNKS_BETWEEN_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000200000001848aa3e60000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d0000000b74455874436f6d6d656e74006d69643a65ee1200000010666441540000000278da6360181e000000c80001f38b8a960000000049454e44ae426082";
/// Two acTL chunks: probe rejects (state), read_header takes the second.
const MULTI_ACTL_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000100000001c32ad936000000086163544c0000000200000001848aa3e60000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d00000010666441540000000278da6360181e000000c80001f38b8a960000000049454e44ae426082";
/// acTL num_frames=0: probe rejects, read_header accepts (no check).
const ACTL_NUMFRAMES0_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000000000001fe4af0860000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000000049454e44ae426082";
/// 2 frames, num_play=0 (infinite loop).
const LOOP0_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000200000000f38d93700000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d00000010666441540000000278da6360181e000000c80001f38b8a960000000049454e44ae426082";
/// Bad PNG signature (last byte 0x0b).
const BAD_SIG_HEX: &str = "89504e470d0a1a0b0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000100000001c32ad9360000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000000049454e44ae426082";
/// IHDR length 12 instead of 13.
const BAD_IHDR_LEN_HEX: &str = "89504e470d0a1a0a0000000c494844520000000000000000000000002b0ffe5b000000086163544c0000000100000001c32ad936000000004944415435af061e0000000049454e44ae426082";
/// IHDR width 0.
const ZERO_W_HEX: &str = "89504e470d0a1a0a0000000d494844520000000000000008080200000058ba6928000000086163544c0000000100000001c32ad9360000001a6663544c0000000000000000000000080000000000000000000a00640000ce7670dc000000004944415435af061e0000000049454e44ae426082";
/// IHDR width 0x80000000.
const HUGE_DIMS_HEX: &str = "89504e470d0a1a0a0000000d4948445280000000000000080802000000f8d04c3f000000086163544c0000000100000001c32ad9360000001a6663544c0000000080000000000000080000000000000000000a00640000819b3113000000004944415435af061e0000000049454e44ae426082";
/// Plain PNG (no acTL, no fcTL).
const NO_ACTL_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc0000000c4944415478da6360181e000000c8000193bda58e0000000049454e44ae426082";
/// fcTL before acTL.
const FCTL_FIRST_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc0000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d59000000004944415435af061e0000000049454e44ae426082";
/// fcTL length 25 instead of 26 (probe still 100: fcTL is skipped there).
const BAD_FCTL_LEN_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000100000001c32ad936000000196663544c0000000000000008000000080000000000000000000a0064000faf9d5d000000004944415435af061e0000000049454e44ae426082";
/// Truncated in the middle of the acTL payload.
const TRUNC_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000";
/// fcTL immediately followed by another fcTL (empty frame).
const EMPTY_FRAME_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000100000001c32ad9360000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d000000004944415435af061e0000000049454e44ae426082";
/// fcTL seq 0 with a non-zero x_offset.
const PARTIAL_SEQ0_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000100000001c32ad9360000001a6663544c0000000000000002000000020000000100000000000a006400001c43d4fb000000004944415435af061e0000000049454e44ae426082";
/// fdAT with length 3 (< 4).
const FDAT_SHORT_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000200000001848aa3e60000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e0000001a6663544c0000000100000008000000080000000000000000000a006400005ca4878d0000000366644154000000c79302e10000000049454e44ae426082";
/// Zero tag (len 0, tag 0) after the first frame: PATCHWELCOME.
const UNKNOWN_TOP_HEX: &str = "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000086163544c0000000100000001c32ad9360000001a6663544c0000000000000008000000080000000000000000000a00640000c7d76d590000000c4944415478da6360181e000000c8000193bda58e00000000000000000000000049454e44ae426082";

fn hex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        out.push(u8::from_str_radix(&s[i..i + 2], 16).unwrap());
    }
    out
}

// ---------------------------------------------------------------------------
// ffprobe live oracle
// ---------------------------------------------------------------------------

/// Walk PATH for `name`, skipping binaries whose `-version` mentions
/// "rustmpeg" (mirrors crates/rustmpeg-formats-raw/tests/oracle_raw_rdt.rs).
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
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_oracle_raw_apngdec_{name}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Debug, Default, Clone)]
struct RefPacket {
    pos: Option<i64>,
    size: usize,
    flags: String,
    duration: Option<i64>,
    pts: Option<i64>,
    dts: Option<i64>,
}

impl RefPacket {
    fn key(&self) -> bool {
        self.flags.contains('K')
    }
}

#[derive(Debug, Default)]
struct Ref {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
}

/// Parse `ffprobe -of flat` output.
fn parse_flat(text: &str) -> Ref {
    let mut r = Ref::default();
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim_matches('"');
        if let Some(rest) = k.strip_prefix("packets.packet.") {
            let Some((idx, field)) = rest.split_once('.') else {
                continue;
            };
            let Ok(idx) = idx.parse::<usize>() else {
                continue;
            };
            while r.packets.len() <= idx {
                r.packets.push(RefPacket::default());
            }
            let p = &mut r.packets[idx];
            match field {
                "pos" => p.pos = v.parse().ok(),
                "size" => p.size = v.parse().unwrap_or(0),
                "flags" => p.flags = v.to_string(),
                "duration" => p.duration = v.parse().ok(),
                "pts" => p.pts = v.parse().ok(),
                "dts" => p.dts = v.parse().ok(),
                _ => {}
            }
        } else if let Some(rest) = k.strip_prefix("streams.stream.") {
            let Some((idx, field)) = rest.split_once('.') else {
                continue;
            };
            let Ok(idx) = idx.parse::<usize>() else {
                continue;
            };
            while r.streams.len() <= idx {
                r.streams.push(Vec::new());
            }
            r.streams[idx].push((field.to_string(), v.to_string()));
        } else if let Some(rest) = k.strip_prefix("format.") {
            r.format.push((rest.to_string(), v.to_string()));
        }
    }
    r
}

impl Ref {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Run the live ffprobe oracle on one fixture.
fn ffprobe_flat(ffprobe: &Path, path: &Path) -> (Ref, i32) {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-f",
            "apng",
            "-show_format",
            "-show_streams",
            "-show_packets",
            "-of",
            "flat",
        ])
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("ffprobe {}: {e}", path.display()));
    let r = parse_flat(&String::from_utf8_lossy(&out.stdout));
    (r, out.status.code().unwrap_or(-1))
}

// ---------------------------------------------------------------------------
// demuxer harness
// ---------------------------------------------------------------------------

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
    end: i32,
}

/// read_header + read_packet loop (empty packets = C `return 0` retry).
fn demux_all(
    data: &[u8],
    max_fps: i32,
    default_fps: i32,
    ignore_loop: bool,
) -> (ApngDemuxer, Result<(), i32>, Demuxed) {
    let mut d = ApngDemuxer::new();
    d.max_fps = max_fps;
    d.default_fps = default_fps;
    d.ignore_loop = ignore_loop;
    let mut ctx = AVFormatContext::new("test.apng");
    let mut io = MemoryIo::from_slice(data);
    let header = d.read_header(&mut ctx, &mut io);
    let mut packets = Vec::new();
    let mut end = 0;
    if header.is_ok() {
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    if pkt.size() == 0 {
                        continue;
                    }
                    packets.push(pkt);
                }
                Err(e) => {
                    end = e;
                    break;
                }
            }
        }
    }
    (d, header, Demuxed { ctx, packets, end })
}

/// Compare one well-formed fixture against the live ffprobe oracle.
fn check_well_formed(name: &str, data: &[u8], ffprobe: &Path, dir: &Path) {
    let path = dir.join(format!("{name}.apng"));
    std::fs::write(&path, data).unwrap();
    let (r, rc) = ffprobe_flat(ffprobe, &path);
    assert_eq!(rc, 0, "{name}: ffprobe rc");

    let (d, header, out) = demux_all(data, 0, 15, true);
    assert!(header.is_ok(), "{name}: header");
    assert_eq!(out.end, AVERROR_EOF, "{name}: end");
    assert_eq!(d.name(), "apng", "{name}: name");
    assert_eq!(
        d.long_name(),
        "Animated Portable Network Graphics",
        "{name}: long name"
    );

    // format
    assert_eq!(r.format_field("format_name"), Some("apng"), "{name}: fmt name");
    assert_eq!(
        r.format_field("format_long_name"),
        Some("Animated Portable Network Graphics"),
        "{name}: fmt long name"
    );
    assert_eq!(r.format_field("nb_streams"), Some("1"), "{name}: nb_streams");
    assert_eq!(out.ctx.format_name, "apng", "{name}: ctx fmt name");
    assert_eq!(
        out.ctx.format_long_name,
        "Animated Portable Network Graphics",
        "{name}: ctx fmt long name"
    );

    // stream
    assert_eq!(out.ctx.streams.len(), 1, "{name}: stream count");
    let st = &out.ctx.streams[0];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{name}: type");
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_APNG, "{name}: codec");
    assert_eq!(
        st.codecpar.width.to_string(),
        r.stream_field(0, "width").unwrap_or("?"),
        "{name}: width"
    );
    assert_eq!(
        st.codecpar.height.to_string(),
        r.stream_field(0, "height").unwrap_or("?"),
        "{name}: height"
    );
    assert_eq!(
        st.time_base.to_string(),
        r.stream_field(0, "time_base").unwrap_or("?"),
        "{name}: time base"
    );
    assert_eq!(
        st.codecpar.extradata.len().to_string(),
        r.stream_field(0, "extradata_size").unwrap_or("?"),
        "{name}: extradata size"
    );
    assert_eq!(
        r.stream_field(0, "codec_type"),
        Some("video"),
        "{name}: oracle codec type"
    );

    // packets
    assert_eq!(
        out.packets.len(),
        r.packets.len(),
        "{name}: packet count"
    );
    let mut cum: i64 = 0;
    for (i, (p, rp)) in out.packets.iter().zip(r.packets.iter()).enumerate() {
        assert_eq!(Some(p.pos), rp.pos, "{name}: pkt {i} pos");
        assert_eq!(p.size(), rp.size, "{name}: pkt {i} size");
        assert_eq!(
            p.duration,
            rp.duration.unwrap_or(0),
            "{name}: pkt {i} duration"
        );
        assert_eq!(p.is_key(), rp.key(), "{name}: pkt {i} key");
        assert_eq!(p.stream_index, 0, "{name}: pkt {i} stream");
        assert_eq!(p.pts, AV_NOPTS_VALUE, "{name}: pkt {i} pts");
        assert_eq!(p.dts, AV_NOPTS_VALUE, "{name}: pkt {i} dts");
        assert_eq!(
            p.time_base,
            st.time_base,
            "{name}: pkt {i} time base"
        );
        // payload is a verbatim slice of the file
        let pos = p.pos as usize;
        assert_eq!(
            &data[pos..pos + p.size()],
            p.data(),
            "{name}: pkt {i} payload"
        );
        // ffprobe's interpolated pts equals the cumulative duration
        assert_eq!(rp.pts, Some(cum), "{name}: pkt {i} oracle pts");
        cum += p.duration;
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

const WELL_FORMED: &[(&str, &str)] = &[
    ("real_basic", REAL_BASIC_HEX),
    ("dispose", DISPOSE_HEX),
    ("numplay3", NUMPLAY3_HEX),
    ("maxfps", MAXFPS_HEX),
    ("seq_gap", SEQ_GAP_HEX),
    ("chunks_between", CHUNKS_BETWEEN_HEX),
    ("multi_actl", MULTI_ACTL_HEX),
    ("actl_numframes0", ACTL_NUMFRAMES0_HEX),
    ("loop0", LOOP0_HEX),
];

#[test]
fn oracle_well_formed_against_ffprobe() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping live oracle");
        return;
    };
    let dir = temp_dir("wellformed");
    for &(name, hx) in WELL_FORMED {
        check_well_formed(name, &hex(hx), &ffprobe, &dir);
    }
}

/// The probe score is internal to the demuxer; assert it directly, and
/// additionally let ffprobe auto-detect the format (no `-f`) for the real
/// encoder output.
#[test]
fn probe_scores_and_autodetect() {
    for &(name, hx) in WELL_FORMED {
        let data = hex(hx);
        // Two fixtures probe-reject but still demux (ffprobe -f apng):
        // * multi_actl carries two acTL chunks: the probe's state machine
        //   rejects the second one (state != 1).
        // * actl_numframes0 has acTL num_frames == 0, which the probe
        //   rejects (0 is not a valid frame count); read_header has no
        //   such check.
        let want = match name {
            "multi_actl" | "actl_numframes0" => 0,
            _ => 100,
        };
        assert_eq!(probe_bytes(&data), want, "{name}: probe");
        assert_eq!(ApngDemuxer::new().probe(&data), want, "{name}: probe trait");
    }
    for f in MALFORMED {
        let data = hex(f.hex);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe", f.name);
    }

    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping autodetect");
        return;
    };
    let dir = temp_dir("autodetect");
    let path = dir.join("real_basic.apng");
    std::fs::write(&path, hex(REAL_BASIC_HEX)).unwrap();
    let out = Command::new(ffprobe)
        .args(["-v", "error", "-show_format", "-of", "flat"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out.status.success());
    let r = parse_flat(&String::from_utf8_lossy(&out.stdout));
    assert_eq!(
        r.format_field("format_name"),
        Some("apng"),
        "autodetect format name"
    );
}

struct BadFixture {
    name: &'static str,
    hex: &'static str,
    /// `apng_probe` score. The probe only validates the
    /// PNGSIG/IHDR/acTL/IDAT sequence (plus chunk lengths), so fixtures
    /// malformed in the fcTL/fdAT/read_packet path still score 100.
    probe: i32,
    /// None = read_header succeeds.
    header: Option<i32>,
    n_packets: usize,
    end: i32,
}

const MALFORMED: &[BadFixture] = &[
    BadFixture { name: "bad_sig", hex: BAD_SIG_HEX, probe: 0, header: Some(AVERROR_INVALIDDATA), n_packets: 0, end: 0 },
    BadFixture { name: "bad_ihdr_len", hex: BAD_IHDR_LEN_HEX, probe: 0, header: Some(AVERROR_INVALIDDATA), n_packets: 0, end: 0 },
    BadFixture { name: "zero_w", hex: ZERO_W_HEX, probe: 0, header: Some(-22), n_packets: 0, end: 0 },
    BadFixture { name: "huge_dims", hex: HUGE_DIMS_HEX, probe: 0, header: Some(-22), n_packets: 0, end: 0 },
    BadFixture { name: "no_actl", hex: NO_ACTL_HEX, probe: 0, header: Some(AVERROR_INVALIDDATA), n_packets: 0, end: 0 },
    BadFixture { name: "fctl_first", hex: FCTL_FIRST_HEX, probe: 0, header: Some(AVERROR_INVALIDDATA), n_packets: 0, end: 0 },
    BadFixture { name: "bad_fctl_len", hex: BAD_FCTL_LEN_HEX, probe: 100, header: Some(AVERROR_INVALIDDATA), n_packets: 0, end: 0 },
    BadFixture { name: "trunc", hex: TRUNC_HEX, probe: 0, header: Some(AVERROR_INVALIDDATA), n_packets: 0, end: 0 },
    BadFixture { name: "empty_frame", hex: EMPTY_FRAME_HEX, probe: 100, header: None, n_packets: 0, end: AVERROR_INVALIDDATA },
    BadFixture { name: "partial_seq0", hex: PARTIAL_SEQ0_HEX, probe: 100, header: None, n_packets: 0, end: AVERROR_INVALIDDATA },
    BadFixture { name: "fdat_short", hex: FDAT_SHORT_HEX, probe: 100, header: None, n_packets: 1, end: AVERROR_INVALIDDATA },
    BadFixture { name: "unknown_top", hex: UNKNOWN_TOP_HEX, probe: 100, header: None, n_packets: 1, end: AVERROR_PATCHWELCOME },
];

#[test]
fn oracle_malformed() {
    for f in MALFORMED {
        let data = hex(f.hex);
        let (d, header, out) = demux_all(&data, 0, 15, true);
        match f.header {
            Some(e) => assert_eq!(header.err(), Some(e), "{}: header", f.name),
            None => assert!(header.is_ok(), "{}: header", f.name),
        }
        assert_eq!(out.packets.len(), f.n_packets, "{}: packet count", f.name);
        if f.header.is_none() {
            assert_eq!(out.end, f.end, "{}: end", f.name);
            // payloads are verbatim slices
            for p in &out.packets {
                let pos = p.pos as usize;
                assert_eq!(&data[pos..pos + p.size()], p.data(), "{}: payload", f.name);
            }
        }
        let _ = d;
    }
}

/// ffprobe agrees on the accept/reject outcome for every malformed fixture
/// (rc 1 = rejected, rc 0 = demuxed). Run only with a live ffprobe.
#[test]
fn oracle_malformed_ffprobe_outcome() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping malformed outcome");
        return;
    };
    let dir = temp_dir("malformed");
    for f in MALFORMED {
        let path = dir.join(format!("{}.apng", f.name));
        std::fs::write(&path, hex(f.hex)).unwrap();
        let (_r, rc) = ffprobe_flat(&ffprobe, &path);
        let want_rc = if f.header.is_some() { 1 } else { 0 };
        assert_eq!(rc, want_rc, "{}: ffprobe rc", f.name);
    }
}

/// Looping is tested against the Rust state machine only (the Gyan binary
/// disagrees with the C source; see the module docs).
#[test]
fn loop_state_machine() {
    // numplay3, ignore_loop=0: three plays, one empty packet per restart,
    // then EOF.
    let data = hex(NUMPLAY3_HEX);
    let (d, header, out) = demux_all(&data, 0, 15, false);
    assert!(header.is_ok());
    assert_eq!(out.packets.len(), 6, "numplay3 frames");
    assert_eq!(out.end, AVERROR_EOF, "numplay3 end");
    assert_eq!(d.cur_loop(), 3, "numplay3 cur_loop");

    // loop0, ignore_loop=0: num_play=0 loops forever; bound the reads.
    let data = hex(LOOP0_HEX);
    let mut d = ApngDemuxer::new();
    d.ignore_loop = false;
    let mut ctx = AVFormatContext::new("test.apng");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    let mut frames = 0;
    let mut calls = 0;
    while frames < 50 {
        calls += 1;
        assert!(calls < 1000, "loop0 must not EOF or stall");
        match d.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                if pkt.size() > 0 {
                    frames += 1;
                }
            }
            Err(AVERROR_EOF) => panic!("loop0 num_play=0 must not EOF"),
            Err(e) => panic!("loop0 unexpected error {e}"),
        }
    }
    assert_eq!(frames, 50);

    // Default ignore_loop=1: both fixtures stop at the first IEND.
    for hx in [NUMPLAY3_HEX, LOOP0_HEX] {
        let (_, header, out) = demux_all(&hex(hx), 0, 15, true);
        assert!(header.is_ok());
        assert_eq!(out.packets.len(), 2);
        assert_eq!(out.end, AVERROR_EOF);
    }
}

/// max_fps / default_fps options (delay 1/5 = 5 fps).
#[test]
fn max_fps_default_fps_options() {
    let data = hex(MAXFPS_HEX);
    // No limit: delay used verbatim, 1/5 -> 20000 ticks.
    let (_, _, out) = demux_all(&data, 0, 15, true);
    assert_eq!(out.packets.len(), 2);
    assert_eq!(out.packets[0].duration, 20000);
    assert_eq!(out.packets[1].duration, 20000);
    // max_fps=3: 5 > 3 -> delay 1/default_fps. default_fps=24 ->
    // av_rescale_q(1, 1/24, 1/100000) = (100000 + 12) / 24 = 4167.
    let (_, _, out) = demux_all(&data, 3, 24, true);
    assert_eq!(out.packets[0].duration, 4167);
    assert_eq!(out.packets[1].duration, 4167);
    // max_fps=5: 5 > 5 is false -> delay kept.
    let (_, _, out) = demux_all(&data, 5, 24, true);
    assert_eq!(out.packets[0].duration, 20000);
}

/// dispose/blend/delay matrix (dispose fixture): key flags and the
/// delay_den=0 / delay_num=0 defaults.
#[test]
fn dispose_blend_delay_matrix() {
    let data = hex(DISPOSE_HEX);
    let (_, _, out) = demux_all(&data, 0, 15, true);
    let keys: Vec<bool> = out.packets.iter().map(|p| p.is_key()).collect();
    assert_eq!(keys, vec![true, false, true, false, false, true]);
    let durations: Vec<i64> = out.packets.iter().map(|p| p.duration).collect();
    assert_eq!(durations, vec![10000, 10000, 10000, 6667, 10000, 10000]);
    let sizes: Vec<usize> = out.packets.iter().map(|p| p.size()).collect();
    // fcTL(38) + IDAT; fcTL + fdAT; ... the partial 2x2 frame is smaller.
    assert_eq!(sizes, vec![62, 66, 66, 66, 65, 66]);
}

/// Sequence-number resynchronization (seq_gap fixture): the fdAT gap is
/// reported (log-only) and expected_seq resyncs on the value read.
#[test]
fn sequence_gap_resync() {
    let data = hex(SEQ_GAP_HEX);
    let (d, header, out) = demux_all(&data, 0, 15, true);
    assert!(header.is_ok());
    assert_eq!(out.packets.len(), 2);
    assert_eq!(out.end, AVERROR_EOF);
    // fcTL 0 -> 1, fcTL 1 -> 2, fdAT 5 resyncs to 6.
    assert_eq!(d.expected_seq(), 6);
}

/// io_repositioned resynchronizes the sequence check (seek framework
/// stand-in).
#[test]
fn io_repositioned_resync() {
    let data = hex(NUMPLAY3_HEX);
    let mut d = ApngDemuxer::new();
    let mut ctx = AVFormatContext::new("test.apng");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    d.read_packet(&mut ctx, &mut io).unwrap();
    d.set_io_repositioned(true);
    assert!(d.io_repositioned());
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert!(p.size() > 0);
    assert!(!d.io_repositioned());
}

/// chunks_between fixture: the tEXt chunk is appended to the frame packet.
#[test]
fn chunks_between_appended() {
    let data = hex(CHUNKS_BETWEEN_HEX);
    let (_, _, out) = demux_all(&data, 0, 15, true);
    assert_eq!(out.packets.len(), 2);
    // zdata(8,8) compresses to 12 bytes: IDAT = 12 + 12, fdAT = 12 + 4 + 12.
    assert_eq!(out.packets[0].size(), 38 + 24); // fcTL + IDAT
    assert_eq!(out.packets[1].size(), 38 + 23 + 28); // fcTL + tEXt + fdAT
}

/// multi_actl fixture: extradata holds both acTL chunks (65 bytes) and the
/// second one wins.
#[test]
fn multi_actl_second_wins() {
    let data = hex(MULTI_ACTL_HEX);
    let (d, _, out) = demux_all(&data, 0, 15, true);
    assert_eq!(out.ctx.streams[0].codecpar.extradata.len(), 65);
    assert_eq!(d.num_frames(), 2);
    assert_eq!(d.num_play(), 1);
    assert_eq!(out.packets.len(), 2);
    assert_eq!(out.packets[0].pos, 73);
}
