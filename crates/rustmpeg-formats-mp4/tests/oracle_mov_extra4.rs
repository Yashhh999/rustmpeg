//! Oracle tests for the `mov.c` metadata-reading port (`udta`/`meta`/
//! `ilst`/`keys`/`hdlr`/`ftyp`) and the compact sample size (`stz2`) branch of
//! `mov_read_stsz()` (FFmpeg release/9.1), against real files produced by the
//! system FFmpeg 9.1.
//!
//! Fixtures (`tests/mov_udta/`), all written by the system `ffmpeg` 9.1:
//! * `meta_ilst.m4a` – AAC with iTunes-style `moov/udta/meta/ilst` tags
//!   (`©nam`, `©ART`, `©wrt`, `©alb`, `©day`, `©too`, `©cmt`, `©gen`, `trkn`,
//!   `disk`).
//! * `meta_keys.m4a` – the same source muxed with `-movflags
//!   +use_metadata_tags`: a `meta/hdlr` with subtype `mdta`, a `keys` table
//!   and integer-indexed `ilst` entries.
//! * `meta_moov.m4a` – `meta_keys.m4a` with the `meta` box moved from
//!   `moov/udta` to `moov/meta` (exercises the root-level `meta` path).
//! * `meta_qt.mov` – QuickTime mode: plain `moov/udta` strings (2-byte length
//!   + 2-byte language) and a QuickTime audio sample entry with a vendor id.
//! * `meta_trak.mov` – `meta_qt.mov` with its `udta` moved into the `trak`
//!   (per-stream metadata target).
//! * `stz2_src.m4a` – plain AAC; `stz2_16.m4a`/`stz2_32.m4a` are the same
//!   file with the `stsz` box rewritten as `stz2` (field size 16/32). `ffprobe`
//!   9.1 reports identical packets for all three.
//!
//! The `<fixture>.expected` files hold verbatim `ffprobe` 9.1 output:
//! `format.<tag>=<value>` / `stream.<idx>.<tag>=<value>` for metadata and
//! `packet.<n>=<pts>,<dts>,<duration>,<size>,<pos>` for packets.

use std::path::PathBuf;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mp4::MovDemuxer;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_udta")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_udta")
        .join(format!("{stem}.expected"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing expectation {}: {e}", path.display()));
    text.lines().map(str::to_string).collect()
}

fn run(bytes: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MovDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mp4");
    let mut io = MemoryIo::from_slice(bytes);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (ctx, pkts)
}

fn dict_entries(d: &Option<rustmpeg_util::opt::AVDictionary>) -> Vec<(String, String)> {
    d.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

/// Compare demuxed metadata against the ffprobe expectation file.
#[test]
fn mov_udta_metadata_matches_ffprobe() {
    for name in [
        "meta_ilst.m4a",
        "meta_keys.m4a",
        "meta_moov.m4a",
        "meta_qt.mov",
        "meta_trak.mov",
    ] {
        let bytes = fixture(name);
        let (ctx, _) = run(&bytes);
        let mut want_format: Vec<(String, String)> = Vec::new();
        let mut want_streams: Vec<Vec<(String, String)>> = vec![Vec::new(); ctx.streams.len()];
        for line in expected(name) {
            if let Some(rest) = line.strip_prefix("format.") {
                let (k, v) = rest.split_once('=').expect("key=value");
                want_format.push((k.to_string(), v.to_string()));
            } else if let Some(rest) = line.strip_prefix("stream.") {
                let (idx, kv) = rest.split_once('.').expect("stream.N.key=value");
                let (k, v) = kv.split_once('=').expect("key=value");
                let idx: usize = idx.parse().expect("stream index");
                assert!(
                    idx < want_streams.len(),
                    "expectation for stream {idx} of {name}"
                );
                want_streams[idx].push((k.to_string(), v.to_string()));
            }
        }
        assert_eq!(
            dict_entries(&ctx.metadata),
            want_format,
            "format metadata of {name}"
        );
        for (i, st) in ctx.streams.iter().enumerate() {
            assert_eq!(
                st.metadata, want_streams[i],
                "stream {i} metadata of {name}"
            );
        }
    }
}

/// `stz2` (compact sample size) must demux exactly like the `stsz` source and
/// match ffprobe's per-packet sizes/positions/durations and relative
/// timestamps.
#[test]
fn mov_stz2_matches_stsz_and_ffprobe() {
    let src_bytes = fixture("stz2_src.m4a");
    let (_, src_pkts) = run(&src_bytes);

    for name in ["stz2_16.m4a", "stz2_32.m4a"] {
        let bytes = fixture(name);
        let (_, pkts) = run(&bytes);
        // The rewrite only changes how the sample sizes are stored.
        assert_eq!(pkts.len(), src_pkts.len(), "packet count of {name}");
        assert_eq!(pkts.len(), 23, "packet count of {name}");
        for (i, (a, b)) in pkts.iter().zip(&src_pkts).enumerate() {
            assert_eq!(a.data(), b.data(), "payload of packet {i} of {name}");
            assert_eq!(a.pts, b.pts, "pts of packet {i} of {name}");
            assert_eq!(a.dts, b.dts, "dts of packet {i} of {name}");
            assert_eq!(a.duration, b.duration, "duration of packet {i} of {name}");
            assert_eq!(a.pos, b.pos, "pos of packet {i} of {name}");
        }

        // ffprobe 9.1: exact sizes/positions/durations, relative timestamps
        // (ffprobe's absolute pts/dts are shifted by the AAC edit list, which
        // the demuxer does not apply).
        let exp = expected(name);
        assert_eq!(exp.len(), pkts.len(), "expectation count of {name}");
        let first = exp[0]
            .split_once('=')
            .unwrap()
            .1
            .split(',')
            .nth(0)
            .unwrap()
            .parse::<i64>()
            .unwrap();
        let first_dts = exp[0]
            .split_once('=')
            .unwrap()
            .1
            .split(',')
            .nth(1)
            .unwrap()
            .parse::<i64>()
            .unwrap();
        let our_first_pts = pkts[0].pts;
        let our_first_dts = pkts[0].dts;
        for (i, line) in exp.iter().enumerate() {
            let (key, val) = line.split_once('=').unwrap();
            assert_eq!(key, &format!("packet.{i}"));
            let f: Vec<i64> = val.split(',').map(|x| x.parse().unwrap()).collect();
            let (pts, dts, dur, size, pos) = (f[0], f[1], f[2], f[3], f[4]);
            let p = &pkts[i];
            assert_eq!(p.data().len() as i64, size, "size of packet {i} of {name}");
            assert_eq!(p.pos, pos, "pos of packet {i} of {name}");
            assert_eq!(p.duration, dur, "duration of packet {i} of {name}");
            assert_eq!(
                p.pts - our_first_pts,
                pts - first,
                "relative pts of packet {i} of {name}"
            );
            assert_eq!(
                p.dts - our_first_dts,
                dts - first_dts,
                "relative dts of packet {i} of {name}"
            );
        }
    }
}
