//! Oracle tests for the SAP demuxer (`libavformat/sapdec.c`, FFmpeg
//! release/9.1).
//!
//! The SAP demuxer is network-facing: it binds a UDP announcement socket,
//! parses RFC 2974 announcements and reads RTP from per-stream UDP sockets.
//! These tests run loopback UDP servers that replay embedded fixtures
//! (announcement + RTP packets) and compare the demuxed stream/packet
//! fields against system ffprobe 9.1 (`sap://127.0.0.1:<port>`).
//!
//! Fixtures: a single PCMU (and PCMA) audio stream with 160-byte constant
//! payloads, so the packet data hashes are deterministic regardless of
//! which packet the UDP socket first receives. The RTP timestamps advance
//! by 160 per packet; the demuxer's timestamp unwrapping makes the first
//! received packet pts 0.
//!
//! The embedded reference text below is real ffprobe 9.1 output captured
//! with the same fixtures (DISPOSITION noise removed).

use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Serializes the network tests (loopback UDP ports + ffprobe subprocesses).
static NET_LOCK: Mutex<()> = Mutex::new(());

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::InputFormat;
use rustmpeg_formats_raw::sapdec::SapDemuxer;
use rustmpeg_util::AVERROR_EOF;

// ---------------------------------------------------------------------------
// Embedded fixtures
// ---------------------------------------------------------------------------

/// Constant RTP payload (160 bytes) — deterministic data hashes.
const PAYLOAD: [u8; 160] = [0xAB; 160];
/// `MD5(PAYLOAD)`.
const PAYLOAD_MD5: &str = "4d77323fb8ecf0e2826573500ff31116";
/// RTP SSRC.
const SSRC: u32 = 0x1122_3344;
/// SAP announcement hash (big-endian at offset 2).
const SAP_HASH: u16 = 0x1234;
/// Number of RTP packets read per run.
const NPACKETS: usize = 10;

/// The SDP announced over SAP (RFC 2974 `application/sdp` body).
fn sdp_for(rtp_port: u16, pt: u8, enc: &str) -> String {
    format!(
        "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=Test\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\nm=audio {rtp_port} RTP/AVP {pt}\r\na=rtpmap:{pt} {enc}/8000\r\n"
    )
}

/// One RFC 2974 announcement: version 2, IPv4, hash, originator, MIME, SDP.
fn announcement(sdp: &str) -> Vec<u8> {
    let mut ann = vec![0x20u8, 0x00, (SAP_HASH >> 8) as u8, (SAP_HASH & 0xff) as u8];
    ann.extend_from_slice(&[127, 0, 0, 1]);
    ann.extend_from_slice(b"application/sdp\x00");
    ann.extend_from_slice(sdp.as_bytes());
    ann
}

/// A stream-deletion announcement (version 2 + deletion bit, matching hash).
fn deletion_announcement() -> Vec<u8> {
    vec![0x24u8, 0x00, (SAP_HASH >> 8) as u8, (SAP_HASH & 0xff) as u8, 0, 0, 0, 0]
}

/// One RTP packet: 12-byte header (V=2, PT, seq, ts, SSRC) + payload.
fn rtp_packet(seq: u16, ts: u32, pt: u8) -> Vec<u8> {
    let mut p = Vec::with_capacity(12 + PAYLOAD.len());
    p.push(0x80);
    p.push(pt);
    p.extend_from_slice(&seq.to_be_bytes());
    p.extend_from_slice(&ts.to_be_bytes());
    p.extend_from_slice(&SSRC.to_be_bytes());
    p.extend_from_slice(&PAYLOAD);
    p
}

/// Embedded ffprobe 9.1 reference: `-show_streams` (selected fields).
const EXPECTED_STREAMS: &str = "[STREAM]
codec_name=pcm_mulaw
codec_type=audio
sample_rate=8000
channels=1
channel_layout=mono
bits_per_sample=8
time_base=1/8000
bit_rate=64000
[/STREAM]
";

/// Embedded ffprobe 9.1 reference: `-show_packets` (selected fields).
const EXPECTED_PACKETS: &str = "[PACKET]
stream_index=0
pts=0
dts=0
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=160
dts=160
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=320
dts=320
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=480
dts=480
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=640
dts=640
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=800
dts=800
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=960
dts=960
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=1120
dts=1120
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=1280
dts=1280
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
[PACKET]
stream_index=0
pts=1440
dts=1440
duration=160
size=160
pos=N/A
flags=K__
data_hash=MD5:4d77323fb8ecf0e2826573500ff31116
[/PACKET]
";

// ---------------------------------------------------------------------------
// ffprobe helpers
// ---------------------------------------------------------------------------

fn find_tool(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(format!("{name}.exe"));
        let cand = if cand.exists() { cand } else { dir.join(name) };
        if !cand.exists() {
            continue;
        }
        let out = Command::new(&cand).arg("-version").output().ok();
        let Some(out) = out else { continue };
        let mut txt = String::new();
        txt.push_str(&String::from_utf8_lossy(&out.stdout));
        txt.push_str(&String::from_utf8_lossy(&out.stderr));
        let lower = txt.to_ascii_lowercase();
        if lower.contains("rustmpeg") {
            continue;
        }
        if lower.contains("ffprobe version") || lower.contains("ffmpeg version") {
            if lower.contains(" 9.") || lower.contains(" n9.") || lower.contains("9.1") {
                return Some(cand);
            }
            if lower.contains("version") {
                return Some(cand);
            }
        }
    }
    None
}

fn ffprobe_run(ffprobe: &Path, url: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error"]);
    cmd.args(args);
    cmd.arg(url);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ---------------------------------------------------------------------------
// Loopback UDP servers
// ---------------------------------------------------------------------------

struct SapServers {
    stop: Arc<AtomicBool>,
}

impl SapServers {
    fn start(sap_port: u16, rtp_port: u16, sdp: &str, pt: u8) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        {
            let stop = stop.clone();
            let ann = announcement(sdp);
            thread::spawn(move || {
                let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
                while !stop.load(Ordering::Relaxed) {
                    let _ = sock.send_to(&ann, ("127.0.0.1", sap_port));
                    thread::sleep(Duration::from_millis(50));
                }
            });
        }
        {
            let stop = stop.clone();
            // Incrementing sequence/timestamp forever: cycling a fixed packet
            // set would wrap the 16-bit sequence and the demuxer would emit
            // duplicate timestamps for the re-sent packets.
            thread::spawn(move || {
                let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
                let mut i = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    let pkt = rtp_packet((i & 0xFFFF) as u16, (i * 160) & 0xFFFF_FFFF, pt);
                    let _ = sock.send_to(&pkt, ("127.0.0.1", rtp_port));
                    i += 1;
                    thread::sleep(Duration::from_millis(20));
                }
            });
        }
        Self { stop }
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for SapServers {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Pick an ephemeral port (bind to 0, read, drop).
fn pick_port() -> u16 {
    let s = UdpSocket::bind("127.0.0.1:0").unwrap();
    s.local_addr().unwrap().port()
}

// ---------------------------------------------------------------------------
// Reference parsing
// ---------------------------------------------------------------------------

/// Parse ffprobe's `[STREAM]`/`[PACKET]` marker output into sections of
/// key/value pairs (DISPOSITION noise dropped).
fn parse_sections(text: &str) -> Vec<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut cur: Option<Vec<(String, String)>> = None;
    for line in text.lines() {
        let line = line.trim();
        if line == "[STREAM]" || line == "[PACKET]" {
            cur = Some(Vec::new());
        } else if line == "[/STREAM]" || line == "[/PACKET]" {
            if let Some(c) = cur.take() {
                out.push(c);
            }
        } else if let Some(c) = cur.as_mut() {
            if line.starts_with("DISPOSITION:") || line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                c.push((k.to_string(), v.to_string()));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Our demuxer driver
// ---------------------------------------------------------------------------

struct OurOutput {
    streams: Vec<Vec<(String, String)>>,
    packets: Vec<Vec<(String, String)>>,
    /// `read_packet` returned `AVERROR_EOF` after the deletion announcement.
    eof_after_deletion: bool,
}

fn codec_name(id: i32) -> &'static str {
    match id {
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_MULAW => "pcm_mulaw",
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_ALAW => "pcm_alaw",
        _ => "unknown",
    }
}

fn run_our_demux(sap_port: u16, check_deletion: bool) -> OurOutput {
    let mut demux = SapDemuxer::new();
    let mut ctx = AVFormatContext::new(&format!("sap://127.0.0.1:{sap_port}"));
    let mut io = MemoryIo::from_slice(&[]);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("read_header: {e}"));

    let mut streams = Vec::new();
    for st in &ctx.streams {
        let mut sec = Vec::new();
        sec.push(("codec_name".to_string(), codec_name(st.codecpar.codec_id).to_string()));
        sec.push((
            "codec_type".to_string(),
            match st.codecpar.codec_type {
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO => "audio",
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO => "video",
                _ => "unknown",
            }
            .to_string(),
        ));
        sec.push(("sample_rate".to_string(), st.codecpar.sample_rate.to_string()));
        sec.push(("channels".to_string(), st.codecpar.ch_layout.nb_channels.to_string()));
        sec.push((
            "channel_layout".to_string(),
            if st.codecpar.ch_layout.nb_channels == 1 {
                "mono"
            } else if st.codecpar.ch_layout.nb_channels == 2 {
                "stereo"
            } else {
                "unknown"
            }
            .to_string(),
        ));
        sec.push((
            "bits_per_sample".to_string(),
            st.codecpar.bits_per_coded_sample.to_string(),
        ));
        sec.push((
            "time_base".to_string(),
            format!("{}/{}", st.time_base.num, st.time_base.den),
        ));
        sec.push(("bit_rate".to_string(), st.codecpar.bit_rate.to_string()));
        streams.push(sec);
    }

    let mut packets = Vec::new();
    let mut eof_after_deletion = false;
    let mut n = 0usize;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                let mut sec = Vec::new();
                sec.push(("stream_index".to_string(), pkt.stream_index.to_string()));
                sec.push(("pts".to_string(), pkt.pts.to_string()));
                sec.push(("dts".to_string(), pkt.dts.to_string()));
                sec.push(("duration".to_string(), pkt.duration.to_string()));
                sec.push(("size".to_string(), pkt.size().to_string()));
                sec.push(("pos".to_string(), if pkt.pos == -1 { "N/A".to_string() } else { pkt.pos.to_string() }));
                sec.push((
                    "flags".to_string(),
                    if pkt.is_key() { "K__".to_string() } else { "___".to_string() },
                ));
                if pkt.size() == PAYLOAD.len() && pkt.data() == &PAYLOAD[..] {
                    sec.push(("data_hash".to_string(), format!("MD5:{PAYLOAD_MD5}")));
                }
                packets.push(sec);
                n += 1;
                if check_deletion && n == NPACKETS {
                    // Send a stream-deletion announcement with the matching
                    // hash. The next read_packet drains the announcement
                    // socket, observes it and must return AVERROR_EOF.
                    let del_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
                    del_sock
                        .send_to(&deletion_announcement(), ("127.0.0.1", sap_port))
                        .unwrap();
                    thread::sleep(Duration::from_millis(150));
                    eof_after_deletion = matches!(
                        demux.read_packet(&mut ctx, &mut io),
                        Err(e) if e == AVERROR_EOF
                    );
                    break;
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("read_packet: {e}"),
        }
        if n > NPACKETS + 2 {
            panic!("demuxer produced more than {NPACKETS} packets");
        }
    }
    OurOutput {
        streams,
        packets,
        eof_after_deletion,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_sap_pcmulaw_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found");
        return;
    };
    let _guard = NET_LOCK.lock().unwrap();
    let sap_port = pick_port();
    let rtp_port = pick_port();
    let sdp = sdp_for(rtp_port, 0, "PCMU");
    let servers = SapServers::start(sap_port, rtp_port, &sdp, 0);
    let url = format!("sap://127.0.0.1:{sap_port}");

    // Live ffprobe reference.
    let streams_txt = ffprobe_run(
        &ffprobe,
        &url,
        &[
            "-show_streams",
            "-show_entries",
            "stream=codec_name,codec_type,sample_rate,channels,channel_layout,time_base,bit_rate,bits_per_sample",
        ],
    )
    .expect("ffprobe streams");
    let packets_txt = ffprobe_run(
        &ffprobe,
        &url,
        &[
            "-show_packets",
            "-show_entries",
            "packet=stream_index,pts,dts,duration,size,pos,flags,data_hash",
            "-show_data_hash",
            "md5",
            "-read_intervals",
            "%+#10",
        ],
    )
    .expect("ffprobe packets");

    let ffprobe_streams = parse_sections(&streams_txt);
    let ffprobe_packets = parse_sections(&packets_txt);

    // Embedded reference sanity (the fixtures are deterministic).
    assert_eq!(parse_sections(EXPECTED_STREAMS), ffprobe_streams);
    assert_eq!(parse_sections(EXPECTED_PACKETS), ffprobe_packets);

    // Our demuxer vs the live ffprobe reference (servers still running).
    let our = run_our_demux(sap_port, true);
    servers.stop();
    assert_eq!(our.streams, ffprobe_streams);
    assert_eq!(our.packets, ffprobe_packets);
    assert!(our.eof_after_deletion, "deletion announcement must yield EOF");
}

#[test]
fn oracle_sap_pcmalaw_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found");
        return;
    };
    let _guard = NET_LOCK.lock().unwrap();
    let sap_port = pick_port();
    let rtp_port = pick_port();
    let sdp = sdp_for(rtp_port, 8, "PCMA");
    let servers = SapServers::start(sap_port, rtp_port, &sdp, 8);
    let url = format!("sap://127.0.0.1:{sap_port}");

    let streams_txt = ffprobe_run(
        &ffprobe,
        &url,
        &[
            "-show_streams",
            "-show_entries",
            "stream=codec_name,codec_type,sample_rate,channels,channel_layout,time_base,bit_rate,bits_per_sample",
        ],
    )
    .expect("ffprobe streams");
    let packets_txt = ffprobe_run(
        &ffprobe,
        &url,
        &[
            "-show_packets",
            "-show_entries",
            "packet=stream_index,pts,dts,duration,size,pos,flags,data_hash",
            "-show_data_hash",
            "md5",
            "-read_intervals",
            "%+#10",
        ],
    )
    .expect("ffprobe packets");

    let ffprobe_streams = parse_sections(&streams_txt);
    let ffprobe_packets = parse_sections(&packets_txt);
    assert_eq!(ffprobe_streams.len(), 1);
    assert_eq!(ffprobe_streams[0][0], ("codec_name".to_string(), "pcm_alaw".to_string()));

    let our = run_our_demux(sap_port, true);
    servers.stop();
    assert_eq!(our.streams, ffprobe_streams);
    assert_eq!(our.packets, ffprobe_packets);
    assert!(our.eof_after_deletion, "deletion announcement must yield EOF");
}

#[test]
fn sap_demux_embedded_reference_without_ffprobe() {
    // Self-contained check: our demuxer against the embedded ffprobe
    // reference (no live ffprobe needed).
    let _guard = NET_LOCK.lock().unwrap();
    let sap_port = pick_port();
    let rtp_port = pick_port();
    let sdp = sdp_for(rtp_port, 0, "PCMU");
    let servers = SapServers::start(sap_port, rtp_port, &sdp, 0);
    let our = run_our_demux(sap_port, true);
    servers.stop();
    assert_eq!(our.streams, parse_sections(EXPECTED_STREAMS));
    assert_eq!(our.packets, parse_sections(EXPECTED_PACKETS));
    assert!(our.eof_after_deletion);
}

#[test]
fn sap_probe_filename() {
    assert_eq!(SapDemuxer::probe_filename("sap://224.2.127.254:9875"), 100);
    assert_eq!(SapDemuxer::probe_filename("sap:"), 100);
    assert_eq!(SapDemuxer::probe_filename("file.sap"), 0);
}

#[test]
fn sap_announcement_bytes_roundtrip() {
    // The announcement fixture parses to the SDP it carries.
    let sdp = sdp_for(19004, 0, "PCMU");
    let ann = announcement(&sdp);
    // version/flags, auth_len, hash
    assert_eq!(ann[0] & 0xe0, 0x20);
    assert_eq!(ann[1], 0);
    assert_eq!(u16::from_be_bytes([ann[2], ann[3]]), SAP_HASH);
    let pos = 4 + 4; // IPv4 originator
    assert_eq!(&ann[pos..pos + 15], b"application/sdp");
    assert_eq!(ann[pos + 15], 0);
    let pos = pos + 16;
    assert_eq!(&ann[pos..], sdp.as_bytes());
}

#[test]
fn sap_rtp_fixture_layout() {
    // 12-byte header + 160-byte payload; PT byte is the payload type.
    let p = rtp_packet(3, 480, 0);
    assert_eq!(p.len(), 172);
    assert_eq!(p[0], 0x80);
    assert_eq!(p[1], 0);
    assert_eq!(&p[2..4], &3u16.to_be_bytes());
    assert_eq!(&p[4..8], &480u32.to_be_bytes());
    assert_eq!(&p[8..12], &SSRC.to_be_bytes());
    assert_eq!(&p[12..], &PAYLOAD[..]);
}
