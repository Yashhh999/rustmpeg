//! Oracle test for timed-ID3 stream metadata: `timed_id3_update_metadata`
//! (mpegts.c) parses the ID3v2 tag carried by a timed-ID3 PES packet and merges
//! the resulting dictionary into the stream metadata.
//!
//! The fixture `tests/demux/id3_meta.ts` is a transport stream with a single
//! timed-ID3 stream (stream type 0x15 + "ID3 " metadata descriptor) produced
//! by the system FFmpeg 9.1 from a raw TS with one ID3v2.4 PES packet carrying
//! a text frame, a TXXX frame, a PRIV frame and a COMM frame:
//!
//!   ffmpeg -i id3_raw.ts -map 0 -c copy -f mpegts id3_meta.ts
//!
//! `id3_meta.tags.txt` is the sorted `key=value` list of the stream tags
//! reported by `ffprobe -show_streams` (the tag is applied while probing the
//! stream), and `id3_meta.packets.txt` is the ffprobe packet line
//! (`stream|pts|dts|size|pos|flags|md5`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_DATA, AV_CODEC_ID_TIMED_ID3};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mpegts::MpegTsDemuxer;
use rustmpeg_util::{av_md5_digest, AVERROR_EOF};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/demux")
}

/// Demux a transport stream completely.
fn demux_all(data: &[u8]) -> (AVFormatContext, MpegTsDemuxer, Vec<rustmpeg_util::AVPacket>) {
    let mut demux = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("fixture.ts");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    (ctx, demux, pkts)
}

fn md5_hex(data: &[u8]) -> String {
    av_md5_digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn timed_id3_stream_metadata_matches_oracle() {
    let data = std::fs::read(fixture_dir().join("id3_meta.ts")).expect("id3_meta.ts fixture");
    let (ctx, _demux, pkts) = demux_all(&data);

    let st = ctx
        .streams
        .iter()
        .find(|s| s.codecpar.codec_id == AV_CODEC_ID_TIMED_ID3)
        .expect("timed_id3 stream");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_DATA);

    let mut ours: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in &st.metadata {
        ours.insert(k.clone(), v.clone());
    }
    let expected: BTreeMap<String, String> =
        std::fs::read_to_string(fixture_dir().join("id3_meta.tags.txt"))
            .expect("id3_meta.tags.txt")
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| {
                let (k, v) = l.split_once('=').expect("key=value");
                (k.to_string(), v.to_string())
            })
            .collect();
    assert_eq!(ours, expected);

    // Packet line: stream|pts|dts|size|pos|flags|md5.
    let expected_packets: Vec<String> = std::fs::read_to_string(fixture_dir().join("id3_meta.packets.txt"))
        .expect("id3_meta.packets.txt")
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    let ours_packets: Vec<String> = pkts
        .iter()
        .map(|p| {
            let flags: String = [
                if p.flags & rustmpeg_util::pkt_flag::KEY != 0 { 'K' } else { '_' },
                if p.flags & rustmpeg_util::pkt_flag::CORRUPT != 0 { 'C' } else { '_' },
                if p.flags & rustmpeg_util::pkt_flag::DISCARD != 0 { 'D' } else { '_' },
            ]
            .iter()
            .collect();
            format!(
                "{}|{}|{}|{}|{}|{}|{}",
                p.stream_index,
                p.pts,
                p.dts,
                p.size(),
                p.pos,
                flags,
                md5_hex(p.data())
            )
        })
        .collect();
    assert_eq!(ours_packets, expected_packets);
}
