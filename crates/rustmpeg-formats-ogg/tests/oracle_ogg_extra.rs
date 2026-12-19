//! Oracle tests for Ogg seeking (`ogg_read_seek` / `ogg_read_timestamp`) and
//! the remux byte-identity of the seek fixtures.
//!
//! The fixtures were produced with FFmpeg 9.1 and are embedded under
//! `tests/fixtures/` (hex for the two new ones, raw for the reused ones):
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=3 \
//!        -c:v libvpx -b:v 150k -g 5 -f ogg seek_vp8.ogg
//! ffmpeg -f lavfi -i testsrc2=size=64x64:rate=10:duration=3 \
//!        -f lavfi -i sine=frequency=440:sample_rate=44100:duration=3 \
//!        -c:v libtheora -q:v 5 -g 10 -c:a libvorbis -q:a 3 -f ogg \
//!        seek_theora_vorbis.ogg
//! ffmpeg -i <fixture> -map 0 -c copy -fflags +bitexact -f ogg out.ogg
//! ```
//!
//! `ogg_extra_oracle.txt` was captured with ffprobe 9.1:
//!
//! ```text
//! ffprobe -read_intervals <T>% -show_entries \
//!     packet=stream_index,pts,dts,size,duration,flags,pos -of csv=p=0 <fixture>
//! ```
//!
//! `T` is stored in `AV_TIME_BASE` units. The test rescales it into the first
//! stream's time base exactly like the local CLI does, calls
//! `InputFormat::read_seek` (the `ogg_read_seek` port) and compares the next
//! packets with the ffprobe record. `ffmpeg -read_intervals` seeks with
//! `avformat_seek_file(s, -1, -INT64_MAX, T, INT64_MAX, 0)`, i.e. the
//! backward seek on the default stream this test models.

use std::path::PathBuf;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{
    AV_TIME_BASE_Q, AVFormatContext, AVStream, InputFormat, OutputFormat, flags,
};
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, av_rescale_q, pkt_flag};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    assert!(digits.len() % 2 == 0, "odd hex digit count");
    digits
        .chunks(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

/// Fixture bytes: `.hex` fixtures are text, everything else is raw.
fn fixture_bytes(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    if name.ends_with(".hex") {
        let text =
            std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        hex_bytes(&text)
    } else {
        std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
    }
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `ffprobe`'s packet record (the fields the oracle stores).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct PktRec {
    stream: i32,
    pts: i64,
    dts: i64,
    duration: i64,
    size: usize,
    pos: i64,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct SeekRec {
    ts: i64,
    packets: Vec<PktRec>,
}

#[derive(Debug, Clone, Default)]
struct FileRec {
    name: String,
    seeks: Vec<SeekRec>,
    remux: Option<(String, usize)>,
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
}

fn fields(line: &str) -> Vec<(&str, &str)> {
    line.split('|')
        .skip(1)
        .map(|f| f.split_once('=').expect("key=value"))
        .collect()
}

fn load_oracle() -> Vec<FileRec> {
    let text =
        std::fs::read_to_string(fixture_dir().join("ogg_extra_oracle.txt")).expect("oracle text");
    let mut out: Vec<FileRec> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "END" {
            continue;
        }
        let kind = line.split('|').next().unwrap();
        if kind == "FILE" {
            out.push(FileRec {
                name: field(&fields(line), "name").to_string(),
                ..Default::default()
            });
            continue;
        }
        let f = fields(line);
        let cur = out.last_mut().expect("FILE first");
        match kind {
            "SEEK" => cur.seeks.push(SeekRec {
                ts: field(&f, "ts").parse().unwrap(),
                packets: Vec::new(),
            }),
            "PKT" => cur
                .seeks
                .last_mut()
                .expect("SEEK first")
                .packets
                .push(PktRec {
                    stream: field(&f, "stream").parse().unwrap(),
                    pts: field(&f, "pts").parse().unwrap(),
                    dts: field(&f, "dts").parse().unwrap(),
                    duration: field(&f, "duration").parse().unwrap(),
                    size: field(&f, "size").parse().unwrap(),
                    pos: field(&f, "pos").parse().unwrap(),
                    key: field(&f, "flags").starts_with('K'),
                }),
            "REMUX" => {
                cur.remux = Some((
                    field(&f, "md5").to_string(),
                    field(&f, "size").parse().unwrap(),
                ));
            }
            other => panic!("unknown oracle record {other}"),
        }
    }
    out
}

fn open(name: &str, data: &[u8]) -> (OggDemuxer, AVFormatContext, MemoryIo) {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header failed with {e}"));
    (demux, ctx, io)
}

fn stream_time_base(ctx: &AVFormatContext) -> AVRational {
    ctx.streams
        .first()
        .map(|s| s.time_base)
        .filter(|tb| tb.num > 0 && tb.den > 0)
        .unwrap_or(AV_TIME_BASE_Q)
}

/// `compute_pkt_fields` marks intra-only codecs (all the audio mappings
/// here) as key frames; the Ogg demuxer itself only sets the flag for
/// Theora/VP8/Dirac/OGM granules (see `ogg_oracle.rs` for the same model).
fn pkt_rec(ctx: &AVFormatContext, p: &AVPacket) -> PktRec {
    let audio = ctx.streams.get(p.stream_index as usize).is_some_and(|st| {
        st.codecpar.codec_type == rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO
    });
    PktRec {
        stream: p.stream_index,
        pts: p.pts,
        dts: p.dts,
        duration: p.duration,
        size: p.size(),
        pos: p.pos,
        key: p.flags & pkt_flag::KEY != 0 || audio,
    }
}

fn demux_all(name: &str, data: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let (mut demux, mut ctx, mut io) = open(name, data);
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{name}: expected clean EOF, got {e}");
                break;
            }
        }
    }
    (ctx, packets)
}

#[test]
fn seek_matches_ffprobe_oracle() {
    let oracle = load_oracle();
    assert!(!oracle.is_empty(), "oracle is empty");
    for f in &oracle {
        let data = fixture_bytes(&f.name);
        let (mut demux, mut ctx, mut io) = open(&f.name, &data);
        let tb = stream_time_base(&ctx);
        for s in &f.seeks {
            let ts = av_rescale_q(s.ts, AV_TIME_BASE_Q, tb);
            demux
                .read_seek(&mut ctx, &mut io, ts, false)
                .unwrap_or_else(|e| panic!("{}: seek to {} us failed with {e}", f.name, s.ts));
            let mut ours = Vec::new();
            while ours.len() < s.packets.len() {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(p) => ours.push(pkt_rec(&ctx, &p)),
                    Err(e) => panic!(
                        "{}: seek {} us: packet {} failed with {e}",
                        f.name,
                        s.ts,
                        ours.len()
                    ),
                }
            }
            for (i, (a, b)) in ours.iter().zip(s.packets.iter()).enumerate() {
                assert_eq!(a, b, "{}: seek {} us: packet {i}", f.name, s.ts);
            }
        }
    }
}

#[test]
fn seek_file_matches_ffprobe_oracle() {
    // ffprobe -read_intervals <T>% calls
    //   avformat_seek_file(s, -1, -INT64_MAX, T, INT64_MAX, 0)
    // (ffprobe.c read_interval_packets), so the very same oracle record
    // validates OggDemuxer::read_seek_file.
    let oracle = load_oracle();
    for f in &oracle {
        let data = fixture_bytes(&f.name);
        let (mut demux, mut ctx, mut io) = open(&f.name, &data);
        for s in &f.seeks {
            demux
                .read_seek_file(&mut ctx, &mut io, -1, -i64::MAX, s.ts, i64::MAX, 0)
                .unwrap_or_else(|e| panic!("{}: seek file to {} us failed with {e}", f.name, s.ts));
            let mut ours = Vec::new();
            while ours.len() < s.packets.len() {
                match demux.read_packet(&mut ctx, &mut io) {
                    Ok(p) => ours.push(pkt_rec(&ctx, &p)),
                    Err(e) => panic!(
                        "{}: seek file {} us: packet {} failed with {e}",
                        f.name,
                        s.ts,
                        ours.len()
                    ),
                }
            }
            for (i, (a, b)) in ours.iter().zip(s.packets.iter()).enumerate() {
                assert_eq!(a, b, "{}: seek file {} us: packet {i}", f.name, s.ts);
            }
        }
    }
}

#[test]
fn seek_file_interval_semantics() {
    let data = fixture_bytes("seek_vp8.ogg.hex");
    let (mut demux, mut ctx, mut io) = open("interval.ogg", &data);

    // min_ts > ts or max_ts < ts: the C avformat_seek_file returns -1.
    assert_eq!(
        demux
            .read_seek_file(&mut ctx, &mut io, -1, 10, 5, 20, 0)
            .unwrap_err(),
        -1
    );
    assert_eq!(
        demux
            .read_seek_file(&mut ctx, &mut io, -1, 0, 25, 20, 0)
            .unwrap_err(),
        -1
    );
    // Invalid stream index: AVERROR(EINVAL).
    assert_eq!(
        demux
            .read_seek_file(&mut ctx, &mut io, 99, i64::MIN, 0, i64::MAX, 0)
            .unwrap_err(),
        -22
    );

    // A bounded interval around a target still seeks and yields packets.
    demux
        .read_seek_file(&mut ctx, &mut io, -1, 250_000, 500_000, 750_000, 0)
        .unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert!(p.size() > 0);

    // A degenerate exact interval [T, T, T] takes the forward direction
    // (the unsigned distances are equal) and lands on a valid position.
    demux
        .read_seek_file(&mut ctx, &mut io, -1, 1_050_000, 1_050_000, 1_050_000, 0)
        .unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert!(p.size() > 0);

    // A target past the end still succeeds: the generic search clamps to the
    // last timestamp found (ffprobe -read_intervals 10% behaves the same).
    demux
        .read_seek_file(&mut ctx, &mut io, -1, -i64::MAX, 10_000_000, i64::MAX, 0)
        .unwrap();
    let _ = demux.read_packet(&mut ctx, &mut io).unwrap();
}

#[test]
fn seek_back_and_forth_keeps_state_consistent() {
    // Seek forward, read one packet, seek backward, read one packet: the
    // second seek must fully reset the demuxer (no leftover lastpts or
    // granule state from the forward position).
    let oracle = load_oracle();
    let f = oracle
        .iter()
        .find(|f| f.name == "seek_vp8.ogg.hex")
        .expect("vp8 oracle");
    let data = fixture_bytes(&f.name);
    let (mut demux, mut ctx, mut io) = open(&f.name, &data);
    let tb = stream_time_base(&ctx);
    let last = f.seeks.last().expect("seeks");
    let first = f.seeks.first().expect("seeks");
    demux
        .read_seek(
            &mut ctx,
            &mut io,
            av_rescale_q(last.ts, AV_TIME_BASE_Q, tb),
            false,
        )
        .unwrap();
    let _ = demux.read_packet(&mut ctx, &mut io).unwrap();
    demux
        .read_seek(
            &mut ctx,
            &mut io,
            av_rescale_q(first.ts, AV_TIME_BASE_Q, tb),
            false,
        )
        .unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt_rec(&ctx, &p), first.packets[0]);
}

#[test]
fn byte_seek_clamps_and_resumes() {
    // AVSEEK_FLAG_BYTE path: clamp to [data_offset, size-1], seek, reset.
    // There is no ffprobe oracle for byte seeks; check the observable
    // contract instead: a seek to the data offset restarts the packet
    // sequence, and out-of-range positions clamp instead of failing.
    let data = fixture_bytes("seek_vp8.ogg.hex");
    let (mut demux, mut ctx, mut io) = open("byte.ogg", &data);
    let baseline = demux.read_packet(&mut ctx, &mut io).unwrap();
    let data_offset = demux.data_offset();
    assert!(data_offset > 0);

    demux.read_seek(&mut ctx, &mut io, 0, true).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(
        pkt_rec(&ctx, &p),
        pkt_rec(&ctx, &baseline),
        "byte seek to 0 clamps to data offset"
    );

    // Past EOF clamps to size-1: the demuxer sees a truncated page and ends
    // cleanly at EOF (never panics).
    demux
        .read_seek(&mut ctx, &mut io, data.len() as i64 + 1000, true)
        .unwrap();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
}

/// Build the mux-side context from a demuxed one, mirroring `-c copy`.
fn mux_ctx_from(demuxed: &AVFormatContext) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.ogg");
    for st in &demuxed.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.sample_aspect_ratio = st.sample_aspect_ratio;
        n.r_frame_rate = st.r_frame_rate;
        n.metadata.clone_from(&st.metadata);
        ctx.streams.push(n);
    }
    ctx
}

fn remux(ctx: &AVFormatContext, packets: &[AVPacket]) -> Vec<u8> {
    let mut ctx = mux_ctx_from(ctx);
    ctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut out).unwrap();
    for p in packets {
        muxer.write_packet(&mut ctx, &mut out, p).unwrap();
    }
    muxer.write_trailer(&mut ctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn seek_fixtures_remux_byte_identical() {
    let oracle = load_oracle();
    for f in &oracle {
        let Some((md5, size)) = &f.remux else {
            continue;
        };
        let data = fixture_bytes(&f.name);
        let (ctx, packets) = demux_all(&f.name, &data);
        let bytes = remux(&ctx, &packets);
        assert_eq!(bytes.len(), *size, "{}: remux size", f.name);
        assert_eq!(md5_hex(&bytes), *md5, "{}: remux bytes", f.name);
    }
}

#[test]
fn seek_never_leaves_nopts_stream_packets() {
    // After a seek into the middle of the file every returned packet has a
    // timestamp (the Ogg mappings fill them from page granules).
    let data = fixture_bytes("seek_theora_vorbis.ogg.hex");
    let (mut demux, mut ctx, mut io) = open("mid.ogg", &data);
    let tb = stream_time_base(&ctx);
    demux
        .read_seek(
            &mut ctx,
            &mut io,
            av_rescale_q(1_300_000, AV_TIME_BASE_Q, tb),
            false,
        )
        .unwrap();
    for _ in 0..10 {
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_ne!(p.pts, AV_NOPTS_VALUE, "pts");
        assert_ne!(p.dts, AV_NOPTS_VALUE, "dts");
    }
}
