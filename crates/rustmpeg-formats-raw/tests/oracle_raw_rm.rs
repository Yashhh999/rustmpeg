//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! RealMedia demuxer (`libavformat/rmdec.c`, `ff_rm_demuxer`) and muxer
//! (`libavformat/rmenc.c`, `ff_rm_muxer`), FFmpeg release/9.1.
//!
//! Fixtures under `tests/rm/` are genuine ffmpeg-9.1-muxed containers
//! (`rm_ac3`, `rm_rv10`, `rm_rv20`, `rm_av`) plus crafted edge cases
//! (`rm_empty`, `rm_bad_magic`, `rm_short`, `rm_trunc_pkt`, `rm_ra_old`).
//! The matching `*.ffprobe.txt` files are real ffprobe 9.1 output
//! (`-show_format -show_streams -show_packets -show_data_hash md5`) and the
//! `*.remux.rm.hex` files are the byte-exact `ffmpeg -c copy -fflags
//! +bitexact -flags +bitexact -map_metadata -1 -f rm` remux references.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * The RM demuxer sets `pkt.pts` (the container timestamp) and the KEY
//!   flag; `dts`/`duration` are interpolated downstream by
//!   `compute_pkt_fields()`, so the tests assert the raw `dts ==
//!   AV_NOPTS_VALUE` and `duration == 0` and compare `pts`/`size`/`pos`/
//!   flags/data hash against ffprobe.
//! * `probe_score`, stream codec parameters, time base, start/duration and
//!   the format name are the demuxer's.
//!
//! The RM video round-trip is not a fixed point: `rm_assemble_video_frame`
//! re-assembles slices into frames with a 9-byte RealVideo prefix, so the
//! remux reference (not the original) is the byte-exact oracle. The AC-3
//! audio remux is a fixed point (remux == original).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::rmdec::RMDemuxer;
use rustmpeg_formats_raw::rmenc::RmMuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, AVPacket, pkt_flag,
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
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
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

impl Reference {
    fn parse(path: &str) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut r = Reference::default();
        #[derive(PartialEq)]
        enum Mode {
            None,
            Packet,
            Stream,
            Format,
        }
        let mut mode = Mode::None;
        let mut pkt = RefPacket::default();
        let mut stream: Vec<(String, String)> = Vec::new();
        let mut format: Vec<(String, String)> = Vec::new();
        for line in text.lines() {
            match line {
                "[PACKET]" => {
                    pkt = RefPacket::default();
                    mode = Mode::Packet;
                }
                "[/PACKET]" => {
                    r.packets.push(std::mem::take(&mut pkt));
                    mode = Mode::None;
                }
                "[STREAM]" => {
                    stream.clear();
                    mode = Mode::Stream;
                }
                "[/STREAM]" => {
                    r.streams.push(std::mem::take(&mut stream));
                    mode = Mode::None;
                }
                "[FORMAT]" => {
                    format.clear();
                    mode = Mode::Format;
                }
                "[/FORMAT]" => {
                    r.format = std::mem::take(&mut format);
                    mode = Mode::None;
                }
                _ => {
                    if let Some(v) = line.strip_prefix("[rc=") {
                        r.rc = v.trim_end_matches(']').parse().unwrap();
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('=') {
                        match mode {
                            Mode::Packet => match k {
                                "stream_index" => pkt.stream_index = v.parse().unwrap(),
                                "pts" => pkt.pts = parse_num(v),
                                "dts" => pkt.dts = parse_num(v),
                                "duration" => pkt.duration = parse_num(v),
                                "size" => pkt.size = v.parse().unwrap(),
                                "pos" => pkt.pos = parse_num(v),
                                "flags" => pkt.flags = v.to_string(),
                                "data_hash" => {
                                    pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string)
                                }
                                _ => {}
                            },
                            Mode::Stream => stream.push((k.to_string(), v.to_string())),
                            Mode::Format => format.push((k.to_string(), v.to_string())),
                            Mode::None => {}
                        }
                    }
                }
            }
        }
        r
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)
            .and_then(|s| s.iter().find(|(k, _)| k == key))
            .map(|(_, v)| v.as_str())
    }
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "ac3" => AV_CODEC_ID_AC3,
        "rv10" => AV_CODEC_ID_RV10,
        "rv20" => AV_CODEC_ID_RV20,
        "ra_144" => AV_CODEC_ID_RA_144,
        other => panic!("unknown codec_name {other}"),
    }
}

/// Parse the packet sequence `(stream_index, payload_size)` of a finished RM
/// file (the DATA chunk), used to replay the ffmpeg remux packet order.
fn remux_packet_order(remux: &[u8]) -> Vec<(i32, usize)> {
    let mut i = 0usize;
    while i + 4 <= remux.len() {
        if &remux[i..i + 4] == b"DATA" {
            break;
        }
        i += 1;
    }
    let mut pos = i + 18; // DATA chunk header
    let mut out = Vec::new();
    while pos + 12 <= remux.len() {
        let size = u32::from_be_bytes([
            remux[pos],
            remux[pos + 1],
            remux[pos + 2],
            remux[pos + 3],
        ]) as usize;
        let stream = i32::from(u16::from_be_bytes([remux[pos + 4], remux[pos + 5]]));
        if size < 12 || size > 0x10000 {
            break;
        }
        out.push((stream, size - 12));
        pos += size;
    }
    out
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Byte-exact remux reference (ffmpeg `-c copy -fflags +bitexact`).
    remux: Option<&'static str>,
    probe: i32,
    header_error: Option<i32>,
    /// Error returned when the packet loop ends (AVERROR_EOF normally).
    end: i32,
    /// Skip packet reading (nb_streams == 0).
    no_packets: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "rm_ac3",
        input: "tests/rm/rm_ac3.rm.hex",
        reference: "tests/rm/rm_ac3.rm.ffprobe.txt",
        remux: Some("tests/rm/rm_ac3.remux.rm.hex"),
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        no_packets: false,
    },
    Fixture {
        name: "rm_rv10",
        input: "tests/rm/rm_rv10.rm.hex",
        reference: "tests/rm/rm_rv10.rm.ffprobe.txt",
        remux: Some("tests/rm/rm_rv10.remux.rm.hex"),
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        no_packets: false,
    },
    Fixture {
        name: "rm_rv20",
        input: "tests/rm/rm_rv20.rm.hex",
        reference: "tests/rm/rm_rv20.rm.ffprobe.txt",
        remux: Some("tests/rm/rm_rv20.remux.rm.hex"),
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        no_packets: false,
    },
    Fixture {
        name: "rm_av",
        input: "tests/rm/rm_av.rm.hex",
        reference: "tests/rm/rm_av.rm.ffprobe.txt",
        remux: Some("tests/rm/rm_av.remux.rm.hex"),
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        no_packets: false,
    },
    Fixture {
        name: "rm_empty",
        input: "tests/rm/rm_empty.rm.hex",
        reference: "tests/rm/rm_empty.rm.ffprobe.txt",
        remux: None,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        no_packets: true,
    },
    Fixture {
        name: "rm_bad_magic",
        input: "tests/rm/rm_bad_magic.rm.hex",
        reference: "tests/rm/rm_bad_magic.rm.ffprobe.txt",
        remux: None,
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        no_packets: true,
    },
    Fixture {
        name: "rm_short",
        input: "tests/rm/rm_short.rm.hex",
        reference: "tests/rm/rm_short.rm.ffprobe.txt",
        remux: None,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        no_packets: true,
    },
    Fixture {
        name: "rm_trunc_pkt",
        input: "tests/rm/rm_trunc_pkt.rm.hex",
        reference: "tests/rm/rm_trunc_pkt.rm.ffprobe.txt",
        remux: None,
        probe: 100,
        header_error: None,
        end: 0,
        no_packets: true,
    },
    Fixture {
        name: "rm_ra_old",
        input: "tests/rm/rm_ra_old.rm.hex",
        reference: "tests/rm/rm_ra_old.rm.ffprobe.txt",
        remux: None,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        no_packets: false,
    },
];

// ---------------------------------------------------------------------------
// Demux parity
// ---------------------------------------------------------------------------

#[test]
fn oracle_rm_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let demux = RMDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut demux = RMDemuxer::new();
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
                continue;
            }
            Ok(()) => {
                assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
            }
        }

        assert_eq!(ctx.format_name, "rm", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "RealMedia", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("rm"), "{}: ref name", f.name);
        assert_eq!(
            r.format_field("format_long_name"),
            Some("RealMedia"),
            "{}: ref long name",
            f.name
        );
        if let Some(ps) = r.format_field("probe_score") {
            assert_eq!(ps, f.probe.to_string(), "{}: ref probe score", f.name);
        }

        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            let ctype = r.stream_field(i, "codec_type").unwrap_or("?");
            let want_type = match ctype {
                "audio" => AVMEDIA_TYPE_AUDIO,
                "video" => AVMEDIA_TYPE_VIDEO,
                other => panic!("{}: stream {i} codec_type {other}", f.name),
            };
            assert_eq!(st.codecpar.codec_type, want_type, "{}: stream {i} type", f.name);

            let cname = r.stream_field(i, "codec_name").unwrap_or("?");
            let want_id = codec_id_from_name(cname);
            assert_eq!(st.codecpar.codec_id, want_id, "{}: stream {i} codec id", f.name);

            let tag = r
                .stream_field(i, "codec_tag")
                .and_then(|t| u32::from_str_radix(t.trim_start_matches("0x"), 16).ok());
            if let Some(tag) = tag {
                assert_eq!(st.codecpar.codec_tag, tag, "{}: stream {i} codec tag", f.name);
            }

            if let Some(sr) = r.stream_field(i, "sample_rate") {
                assert_eq!(
                    st.codecpar.sample_rate,
                    sr.parse::<i32>().unwrap(),
                    "{}: stream {i} sample rate",
                    f.name
                );
            }
            if let Some(ch) = r.stream_field(i, "channels") {
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels,
                    ch.parse::<i32>().unwrap(),
                    "{}: stream {i} channels",
                    f.name
                );
            }
            if let Some(w) = r.stream_field(i, "width") {
                assert_eq!(
                    st.codecpar.width,
                    w.parse::<i32>().unwrap(),
                    "{}: stream {i} width",
                    f.name
                );
            }
            if let Some(h) = r.stream_field(i, "height") {
                assert_eq!(
                    st.codecpar.height,
                    h.parse::<i32>().unwrap(),
                    "{}: stream {i} height",
                    f.name
                );
            }
            if let Some(tb) = r.stream_field(i, "time_base") {
                let (n, d) = tb.split_once('/').unwrap();
                assert_eq!(
                    st.time_base,
                    AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
                    "{}: stream {i} time base",
                    f.name
                );
            }
            match r.stream_field(i, "start_pts") {
                Some("N/A") | None => assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: stream {i} start", f.name),
                Some(v) => assert_eq!(st.start_time, v.parse::<i64>().unwrap(), "{}: stream {i} start", f.name),
            }
            match r.stream_field(i, "duration_ts") {
                Some("N/A") | None => assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: stream {i} duration", f.name),
                Some(v) => assert_eq!(st.duration, v.parse::<i64>().unwrap(), "{}: stream {i} duration", f.name),
            }
            match r.stream_field(i, "bit_rate") {
                Some("N/A") | None => assert_eq!(st.codecpar.bit_rate, 0, "{}: stream {i} bit rate", f.name),
                Some(v) => assert_eq!(st.codecpar.bit_rate, v.parse::<i64>().unwrap(), "{}: stream {i} bit rate", f.name),
            }
            if let Some(es) = r.stream_field(i, "extradata_size") {
                assert_eq!(
                    st.codecpar.extradata.len(),
                    es.parse::<usize>().unwrap(),
                    "{}: stream {i} extradata size",
                    f.name
                );
            }
            if let Some(eh) = r.stream_field(i, "extradata_hash") {
                assert_eq!(
                    md5_hex(&st.codecpar.extradata),
                    eh.strip_prefix("MD5:").unwrap(),
                    "{}: stream {i} extradata hash",
                    f.name
                );
            }
            // 0/0 is the C avformat_new_stream "unset" default; the local
            // AVStream::new uses 0/1, so only compare when the demuxer set it.
            if let Some(afr) = r.stream_field(i, "avg_frame_rate") {
                if afr != "0/0" {
                    let (n, d) = afr.split_once('/').unwrap();
                    assert_eq!(
                        st.avg_frame_rate,
                        AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
                        "{}: stream {i} avg_frame_rate",
                        f.name
                    );
                }
            }
            if let Some(rfr) = r.stream_field(i, "r_frame_rate") {
                if rfr != "0/0" {
                    let (n, d) = rfr.split_once('/').unwrap();
                    assert_eq!(
                        st.r_frame_rate,
                        AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
                        "{}: stream {i} r_frame_rate",
                        f.name
                    );
                }
            }
        }

        if f.no_packets {
            continue;
        }

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);

        // Single stream: the demuxer returns file order, which is also the
        // av_read_frame order. Multi-stream: av_read_frame interleaves (and
        // the AC-3 parser buffers), so compare the packets as a multiset
        // sorted by (stream, pts, size, hash). The raw demuxer's job is the
        // packet set, not the av_read_frame interleaving.
        let multi = r.streams.len() > 1;
        let mut ours: Vec<(usize, &AVPacket)> = packets.iter().enumerate().collect();
        let mut refs: Vec<(usize, &RefPacket)> = r.packets.iter().enumerate().collect();
        if multi {
            ours.sort_by_key(|(_, p)| (p.stream_index, p.pts, p.size(), md5_hex(p.data())));
            refs.sort_by_key(|(_, p)| {
                (
                    p.stream_index,
                    p.pts.unwrap_or(AV_NOPTS_VALUE),
                    p.size,
                    p.data_hash.clone().unwrap_or_default(),
                )
            });
        }
        for (idx, ((_, p), (_, rp))) in ours.iter().zip(&refs).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (N/A)", f.name),
            }
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt (ffprobe {:?})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key (ffprobe {:?})",
                f.name,
                rp.flags
            );
            // The demuxer sets pts; dts/duration are computed downstream.
            match rp.pts {
                Some(pts) => assert_eq!(p.pts, pts, "{}: pkt {idx} pts", f.name),
                None => assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts (N/A)", f.name),
            }
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Byte-identical remux
// ---------------------------------------------------------------------------

#[test]
fn oracle_rm_remux() {
    for f in FIXTURES {
        let Some(remux_path) = f.remux else {
            continue;
        };
        let data = load_hex(f.input);
        let reference = load_hex(remux_path);
        let r = Reference::parse(f.reference);

        // Demux the fixture.
        let mut demux = RMDemuxer::new();
        let mut dctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut dctx, &mut io)
            .unwrap_or_else(|e| panic!("{}: header error {e}", f.name));
        let mut packets = Vec::new();
        loop {
            match demux.read_packet(&mut dctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(AVERROR_EOF) => break,
                Err(e) => panic!("{}: packet error {e}", f.name),
            }
        }
        assert_eq!(packets.len(), r.packets.len(), "{}: remux packet count", f.name);

        // Multi-stream: the ffmpeg remux reads through av_read_frame (which
        // buffers via the AC-3 parser) and writes through
        // av_interleaved_write_frame, so the remux file's packet sequence is
        // neither the raw file order nor the ffprobe -show_packets order.
        // Parse the remux reference's own packet sequence and feed the muxer
        // in that order. The RM muxer recomputes timestamps from its own
        // frame counters, so only the packet sequence matters. A remux video
        // payload is the 7-byte RM video header + the demuxed packet; audio
        // payloads pass through unchanged.
        if r.streams.len() > 1 {
            let order = remux_packet_order(&reference);
            let mut used = vec![false; packets.len()];
            let mut reordered = Vec::with_capacity(packets.len());
            for (stream, payload) in order {
                let is_video = dctx.streams[stream as usize].codecpar.codec_type
                    == AVMEDIA_TYPE_VIDEO;
                let want = if is_video {
                    payload.saturating_sub(7)
                } else {
                    payload
                };
                let mut found = None;
                for (i, p) in packets.iter().enumerate() {
                    if !used[i] && p.stream_index == stream && p.size() == want {
                        found = Some(i);
                        break;
                    }
                }
                let i = found.unwrap_or_else(|| {
                    panic!(
                        "{}: no demuxed packet for remux stream {stream} payload {payload}",
                        f.name
                    )
                });
                used[i] = true;
                reordered.push(packets[i].clone());
            }
            packets = reordered;
        }

        // Mux with the seekable path.
        let mut mctx = AVFormatContext::new(f.name);
        for st in &dctx.streams {
            let mst = mctx.new_stream();
            mst.codecpar = st.codecpar.clone();
            mst.time_base = st.time_base;
        }
        let mut mux = RmMuxer::new();
        let mut out = MemoryIo::new_writable();
        mux.write_header_seekable(&mut mctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: mux header error {e}", f.name));
        for (i, p) in packets.iter().enumerate() {
            mux.write_packet_seekable(&mut mctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: mux packet {i} error {e}", f.name));
        }
        mux.write_trailer_seekable(&mut mctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: mux trailer error {e}", f.name));

        let bytes = out.into_bytes();
        if bytes != reference {
            let first = bytes
                .iter()
                .zip(&reference)
                .position(|(a, b)| a != b)
                .unwrap_or(bytes.len().min(reference.len()));
            eprintln!(
                "{}: remux differs at {first} (ours {} bytes, ref {} bytes)\n  ours: {:02x?}\n  ref : {:02x?}",
                f.name,
                bytes.len(),
                reference.len(),
                &bytes[first.saturating_sub(8)..(first + 24).min(bytes.len())],
                &reference[first.saturating_sub(8)..(first + 24).min(reference.len())]
            );
        }
        assert_eq!(bytes.len(), reference.len(), "{}: remux size", f.name);
        assert_eq!(bytes, reference, "{}: remux bytes", f.name);
    }
}

// ---------------------------------------------------------------------------
// OutputFormat trait path (buffered) produces the same bytes as the seekable
// path.
// ---------------------------------------------------------------------------

#[test]
fn oracle_rm_trait_path_matches_seekable() {
    let f = &FIXTURES[0]; // rm_ac3
    let data = load_hex(f.input);
    let reference = load_hex(f.remux.unwrap());

    let mut demux = RMDemuxer::new();
    let mut dctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut dctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("packet error {e}"),
        }
    }

    let mut mctx = AVFormatContext::new(f.name);
    for st in &dctx.streams {
        let mst = mctx.new_stream();
        mst.codecpar = st.codecpar.clone();
        mst.time_base = st.time_base;
    }
    let mut mux = RmMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), reference, "trait path bytes");
}
