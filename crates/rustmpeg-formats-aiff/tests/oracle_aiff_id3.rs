//! Differential oracle tests for the AIFF `ID3 ` chunk against FFmpeg 9.1.
//!
//! Fixtures under `tests/fixtures/` were produced by the system ffmpeg 9.1:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.05 \
//!   -c:a pcm_s16be -write_id3v2 1 -id3v2_version 4 \
//!   -metadata title=TestTitle -metadata artist=TestArtist \
//!   -metadata album=TestAlbum -metadata comment=TestComment \
//!   -metadata date=2024 -f aiff id3_meta.aiff
//! ffmpeg -f lavfi -i sine=... -c:a pcm_s16be -write_id3v2 1 -id3v2_version 3 \
//!   -fflags +bitexact -metadata title=Tëst -metadata artist=TestArtist \
//!   -metadata album=TestAlbum -metadata comment=TestComment \
//!   -metadata date=2004-05-06 -f aiff id3_meta_v3.aiff
//! ffmpeg -f lavfi -i sine=... -i id3_pic.png -map 0:a -map 1:v \
//!   -c:a pcm_s16be -c:v png -write_id3v2 1 -metadata title=PicTitle \
//!   -metadata artist=PicArtist -f aiff id3_pic.aiff
//! ffmpeg -f lavfi -i sine=... -i chapters.txt -map_metadata 1 -map 0:a \
//!   -c:a pcm_s16be -write_id3v2 1 -f aiff id3_chap.aiff
//! ```
//!
//! (chapters.txt is an FFMETADATA1 file with two chapters, 0-25 ms and
//! 25-50 ms, titled "Chapter One" / "Chapter Two".)
//!
//! Additional fixtures:
//!
//! * `id3_meta_remux.aiff` / `id3_meta_v3_remux.aiff`: FFmpeg 9.1's own
//!   re-mux of the two metadata fixtures (needed because `NAME`/`ANNO` chunks
//!   now merge into `s->metadata` before the ID3 frames, and `read_ttag`
//!   uses `AV_DICT_DONT_OVERWRITE`, so the dictionary order differs from the
//!   original ID3 frame order):
//!   ```text
//!   ffmpeg -y -i tests/fixtures/id3_meta.aiff -map 0:a -c:a copy -map_metadata 0 \
//!     -write_id3v2 1 -id3v2_version 4 -f aiff tests/fixtures/id3_meta_remux.aiff
//!   ffmpeg -y -i tests/fixtures/id3_meta_v3.aiff -map 0:a -c:a copy -map_metadata 0 \
//!     -fflags +bitexact -write_id3v2 1 -id3v2_version 3 -f aiff \
//!     tests/fixtures/id3_meta_v3_remux.aiff
//!   ```
//! * `id3_meta_zlib.aiff`: `id3_meta.aiff` with its TIT2 (also frame-level
//!   unsynchronised), TPE1, COMM and TDRC frames zlib-compressed (ID3v2.4
//!   COMPRESSION|DATALEN flags, big-endian data-length indicator, syncsafe
//!   frame sizes), written with:
//!   ```python
//!   # parse id3_meta.aiff's ID3v2.4 frames; for TIT2/TPE1/COMM/TDRC:
//!   z = zlib.compress(payload, 9)
//!   # TIT2: insert 0x00 after every 0xff and set frame flag 0x0002
//!   payload2 = struct.pack('>I', len(payload)) + z
//!   flags |= 0x0001 | 0x0008
//!   ```
//!   `ffprobe -show_entries format_tags -of default=nw=1` 9.1 reports:
//!   `title=TestTitle`, `comment=TestComment`, `artist=TestArtist`,
//!   `album=TestAlbum`, `date=2024`, `encoder=Lavf63.16.100` (same as
//!   `id3_meta.aiff`), and re-muxing it must equal `id3_meta_remux.aiff`.
//!
//! The expected values below are what `ffprobe -show_format -show_streams
//! -show_chapters` 9.1 reports (metadata converted to the generic keys the
//! demuxer exposes). Each fixture is demuxed, checked, then re-muxed with
//! `write_id3v2` enabled and required to be byte-identical to the oracle file
//! (or the explicitly named FFmpeg re-mux oracle).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_format_core::replaygain::AVReplayGain;
use rustmpeg_formats_aiff::{AiffDemuxer, AiffMuxer};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

struct Picture {
    data_len: usize,
    codec_id: i32,
    comment: &'static str,
}

struct Chapter {
    title: &'static str,
    start: i64,
    end: i64,
}

struct Fixture {
    name: &'static str,
    path: &'static str,
    /// File the re-muxed output must match byte for byte (defaults to `path`).
    remux_oracle: Option<&'static str>,
    /// ID3v2 minor version in the `ID3 ` chunk (muxer option to reproduce).
    id3v2_version: i32,
    /// Format-level metadata in `AVDictionary` order.
    metadata: &'static [(&'static str, &'static str)],
    packet_sizes: &'static [usize],
    picture: Option<Picture>,
    chapters: &'static [Chapter],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "id3_meta.aiff",
        path: "tests/fixtures/id3_meta.aiff",
        remux_oracle: Some("tests/fixtures/id3_meta_remux.aiff"),
        id3v2_version: 4,
        // ffprobe format tags: NAME/ANNO are inserted first, then the ID3
        // frames are merged with AV_DICT_DONT_OVERWRITE.
        metadata: &[
            ("title", "TestTitle"),
            ("comment", "TestComment"),
            ("artist", "TestArtist"),
            ("album", "TestAlbum"),
            ("date", "2024"),
            ("encoder", "Lavf63.16.100"),
        ],
        packet_sizes: &[800],
        picture: None,
        chapters: &[],
    },
    Fixture {
        name: "id3_meta_v3.aiff",
        path: "tests/fixtures/id3_meta_v3.aiff",
        remux_oracle: Some("tests/fixtures/id3_meta_v3_remux.aiff"),
        id3v2_version: 3,
        // TYER/TDAT are merged into `date` (appended last); TIT2 is UTF-16.
        // NAME/ANNO precede the ID3 frames in the merged dictionary.
        metadata: &[
            ("title", "Tëst"),
            ("comment", "TestComment"),
            ("artist", "TestArtist"),
            ("album", "TestAlbum"),
            ("date", "2004-05-06"),
        ],
        packet_sizes: &[800],
        picture: None,
        chapters: &[],
    },
    Fixture {
        name: "id3_pic.aiff",
        path: "tests/fixtures/id3_pic.aiff",
        remux_oracle: None,
        id3v2_version: 4,
        metadata: &[
            ("title", "PicTitle"),
            ("artist", "PicArtist"),
            ("encoder", "Lavf63.16.100"),
        ],
        packet_sizes: &[800],
        picture: Some(Picture {
            // APIC frame payload (115) minus enc+mime+type+description (13).
            data_len: 102,
            codec_id: AV_CODEC_ID_PNG,
            comment: "Other",
        }),
        chapters: &[],
    },
    Fixture {
        name: "id3_chap.aiff",
        path: "tests/fixtures/id3_chap.aiff",
        remux_oracle: None,
        id3v2_version: 4,
        metadata: &[("encoder", "Lavf63.16.100")],
        packet_sizes: &[800],
        picture: None,
        chapters: &[
            Chapter {
                title: "Chapter One",
                start: 0,
                end: 25,
            },
            Chapter {
                title: "Chapter Two",
                start: 25,
                end: 50,
            },
        ],
    },
    Fixture {
        // TIT2 (frame-unsynchronised), TPE1, COMM and TDRC are zlib
        // compressed; ffprobe 9.1 reports the same tags as id3_meta.aiff.
        name: "id3_meta_zlib.aiff",
        path: "tests/fixtures/id3_meta_zlib.aiff",
        remux_oracle: Some("tests/fixtures/id3_meta_remux.aiff"),
        id3v2_version: 4,
        metadata: &[
            ("title", "TestTitle"),
            ("comment", "TestComment"),
            ("artist", "TestArtist"),
            ("album", "TestAlbum"),
            ("date", "2024"),
            ("encoder", "Lavf63.16.100"),
        ],
        packet_sizes: &[800],
        picture: None,
        chapters: &[],
    },
    Fixture {
        // FFmpeg 9.1 with -write_id3v2 1 -id3v2_version 3 and a 96-byte PNG
        // attached picture:
        // ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.05 \
        //   -i pic.png -map 0:a -map 1:v -c:a pcm_s16be -c:v png \
        //   -write_id3v2 1 -id3v2_version 3 -metadata title=PicTitle \
        //   -metadata artist=PicArtist -f aiff id3_pic_v3.aiff
        name: "id3_pic_v3.aiff",
        path: "tests/fixtures/id3_pic_v3.aiff",
        remux_oracle: None,
        id3v2_version: 3,
        metadata: &[
            ("title", "PicTitle"),
            ("artist", "PicArtist"),
            ("encoder", "Lavf63.16.100"),
        ],
        packet_sizes: &[800],
        picture: Some(Picture {
            data_len: 96,
            codec_id: AV_CODEC_ID_PNG,
            comment: "Other",
        }),
        chapters: &[],
    },
];

struct Demuxed {
    demux: AiffDemuxer,
    ctx: AVFormatContext,
    io: MemoryIo,
    packets: Vec<AVPacket>,
}

fn demux(f: &Fixture) -> Demuxed {
    let data = std::fs::read(f.path).unwrap_or_else(|e| panic!("{}: {e}", f.path));
    assert_eq!(AiffDemuxer::probe_bytes(&data), 100, "{} probe", f.name);
    let mut demux = AiffDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("{} packet error {e}", f.name),
        }
    }
    Demuxed {
        demux,
        ctx,
        io,
        packets,
    }
}

fn check_fixture(f: &Fixture) {
    let d = demux(f);

    // Format-level metadata (upstream s->metadata, AVDictionary order).
    let expected: Vec<(String, String)> = f
        .metadata
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let got: Vec<(String, String)> = d
        .ctx
        .metadata
        .as_ref()
        .map(|m| {
            m.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(got, expected, "{} metadata", f.name);

    // Audio stream: ffprobe pcm_s16be / 8000 Hz / mono / 400 frames.
    let st = &d.ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S16BE, "{} codec", f.name);
    assert_eq!(st.codecpar.sample_rate, 8000, "{} rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{} channels", f.name);
    assert_eq!(st.codecpar.block_align, 2, "{} block_align", f.name);
    assert_eq!(st.nb_frames, 400, "{} nb_frames", f.name);
    assert_eq!(st.duration, 400, "{} duration", f.name);
    assert_eq!(st.time_base, AVRational::new(1, 8000), "{} tb", f.name);

    assert_eq!(d.packets.len(), f.packet_sizes.len(), "{} packets", f.name);
    for (i, p) in d.packets.iter().enumerate() {
        assert_eq!(p.data().len(), f.packet_sizes[i], "{} packet {i}", f.name);
        assert_eq!(p.stream_index, 0, "{} packet {i} stream", f.name);
    }

    // Attached picture stream created by ff_id3v2_parse_apic.
    match &f.picture {
        Some(pic) => {
            assert_eq!(d.ctx.streams.len(), 2, "{} picture stream", f.name);
            let pst = &d.ctx.streams[1];
            assert_eq!(pst.codecpar.codec_id, pic.codec_id, "{} pic codec", f.name);
            assert_eq!(pst.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{} pic type", f.name);
            assert_eq!(
                pst.disposition & disposition::ATTACHED_PIC,
                disposition::ATTACHED_PIC,
                "{} pic disposition",
                f.name
            );
            let pkt = pst.attached_pic.as_ref().expect("attached pic");
            assert_eq!(pkt.data().len(), pic.data_len, "{} pic size", f.name);
            assert_eq!(pkt.stream_index, 1, "{} pic pkt stream", f.name);
            assert_eq!(pkt.flags & rustmpeg_util::pkt_flag::KEY, rustmpeg_util::pkt_flag::KEY);
            assert!(
                pkt.data().starts_with(b"\x89PNG\r\n\x1a\n"),
                "{} pic is PNG",
                f.name
            );
            assert_eq!(
                pst.metadata,
                vec![("comment".to_string(), pic.comment.to_string())],
                "{} pic metadata",
                f.name
            );
        }
        None => assert_eq!(d.ctx.streams.len(), 1, "{} no picture stream", f.name),
    }

    // Chapters created by ff_id3v2_parse_chapters.
    assert_eq!(d.ctx.chapters.len(), f.chapters.len(), "{} chapters", f.name);
    for (ch, want) in d.ctx.chapters.iter().zip(f.chapters) {
        assert_eq!(ch.time_base, AVRational::new(1, 1000), "{} chap tb", f.name);
        assert_eq!(ch.start, want.start, "{} chap start", f.name);
        assert_eq!(ch.end, want.end, "{} chap end", f.name);
        assert!(
            ch.metadata
                .iter()
                .any(|(k, v)| k == "title" && v == want.title),
            "{} chap title {:?}",
            f.name,
            ch.metadata
        );
    }

    // Re-mux and require the oracle file byte for byte.
    let mut mux = AiffMuxer::new();
    mux.write_id3v2 = true;
    mux.id3v2_version = f.id3v2_version;
    let mut mctx = AVFormatContext::new("out.aiff");
    for st in &d.ctx.streams {
        let nst = mctx.new_stream();
        nst.codecpar = st.codecpar.clone();
        nst.metadata = st.metadata.clone();
    }
    mctx.metadata = d.ctx.metadata.clone();
    mctx.chapters = d.ctx.chapters.clone();

    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux header: {e}", f.name));
    for p in &d.packets {
        mux.write_packet(&mut mctx, &mut out, p)
            .unwrap_or_else(|e| panic!("{} mux packet: {e}", f.name));
    }
    for (i, st) in d.ctx.streams.iter().enumerate().skip(1) {
        if let Some(pic) = &st.attached_pic {
            let mut pkt = pic.clone();
            pkt.stream_index = i as i32;
            mux.write_packet(&mut mctx, &mut out, &pkt)
                .unwrap_or_else(|e| panic!("{} mux picture: {e}", f.name));
        }
    }
    mux.write_trailer(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux trailer: {e}", f.name));
    let mut bytes = out.into_bytes();
    mux.patch_sizes(&mut bytes);

    let oracle = std::fs::read(f.remux_oracle.unwrap_or(f.path)).unwrap();
    if bytes != oracle {
        let diff_at = bytes
            .iter()
            .zip(oracle.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(bytes.len().min(oracle.len()));
        panic!(
            "{} mux mismatch: len {} vs oracle {}, first diff at {}: ours {:02x?} oracle {:02x?}",
            f.name,
            bytes.len(),
            oracle.len(),
            diff_at,
            &bytes[diff_at.saturating_sub(8)..(diff_at + 8).min(bytes.len())],
            &oracle[diff_at.saturating_sub(8)..(diff_at + 8).min(oracle.len())]
        );
    }

    // Seek still works on a file carrying an ID3 chunk.
    let mut d = d;
    d.demux
        .read_seek(&mut d.ctx, &mut d.io, 0, false)
        .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
    let p = d.demux.read_packet(&mut d.ctx, &mut d.io).unwrap();
    assert_eq!(p.pts, 0, "{} seek pts", f.name);
    assert_eq!(p.data(), d.packets[0].data(), "{} seek data", f.name);
}

#[test]
fn oracle_id3_metadata_v4() {
    check_fixture(&FIXTURES[0]);
}

#[test]
fn oracle_id3_metadata_v3_utf16() {
    check_fixture(&FIXTURES[1]);
}

#[test]
fn oracle_id3_apic_picture() {
    check_fixture(&FIXTURES[2]);
}

#[test]
fn oracle_id3_chapters() {
    check_fixture(&FIXTURES[3]);
}

#[test]
fn oracle_id3_zlib_compressed_frames() {
    check_fixture(&FIXTURES[4]);
}

#[test]
fn oracle_id3_apic_picture_v3() {
    check_fixture(&FIXTURES[5]);
}

/// `replaygain.aiff` was produced by FFmpeg 9.1:
///
/// ```text
/// ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.05 \
///   -c:a pcm_s16be -write_id3v2 1 -metadata title=T \
///   -metadata "REPLAYGAIN_TRACK_GAIN=-7.23 dB" \
///   -metadata "REPLAYGAIN_TRACK_PEAK=0.98765" \
///   -metadata "REPLAYGAIN_ALBUM_GAIN=-3.2 dB" \
///   -metadata "REPLAYGAIN_ALBUM_PEAK=1.0" -f aiff replaygain.aiff
/// ```
///
/// `ffprobe -show_streams` reports `side_data_type=Replay Gain` for it, and
/// `ff_replaygain_export(st, s->metadata)` in `aiff_read_header` produces the
/// four values below. Re-muxing the demuxed metadata/stream must reproduce
/// the file byte for byte.
#[test]
fn oracle_id3_replaygain_side_data_and_remux() {
    let path = "tests/fixtures/replaygain.aiff";
    let data = std::fs::read(path).unwrap();
    assert_eq!(AiffDemuxer::probe_bytes(&data), 100);
    let mut demux = AiffDemuxer::new();
    let mut ctx = AVFormatContext::new("replaygain.aiff");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();

    assert_eq!(
        demux.replaygain,
        Some(AVReplayGain {
            track_gain: -723_000,
            track_peak: 98_765,
            album_gain: -320_000,
            album_peak: 100_000,
        })
    );
    let md: Vec<(String, String)> = ctx
        .metadata
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
        .collect();
    assert_eq!(
        md,
        vec![
            ("title".to_string(), "T".to_string()),
            ("REPLAYGAIN_TRACK_GAIN".to_string(), "-7.23 dB".to_string()),
            ("REPLAYGAIN_TRACK_PEAK".to_string(), "0.98765".to_string()),
            ("REPLAYGAIN_ALBUM_GAIN".to_string(), "-3.2 dB".to_string()),
            ("REPLAYGAIN_ALBUM_PEAK".to_string(), "1.0".to_string()),
            ("encoder".to_string(), "Lavf63.16.100".to_string()),
        ]
    );

    // Attached picture absent, audio packets as in ffprobe.
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].nb_frames, 400);
    assert_eq!(ctx.streams[0].duration, 400);
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("packet error {e}"),
        }
    }
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].data().len(), 800);

    // Re-mux byte-identically.
    let mut mux = AiffMuxer::new();
    mux.write_id3v2 = true;
    mux.id3v2_version = 4;
    let mut mctx = AVFormatContext::new("out.aiff");
    let st = mctx.new_stream();
    st.codecpar = ctx.streams[0].codecpar.clone();
    mctx.metadata = ctx.metadata.clone();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_sizes(&mut bytes);
    assert_eq!(bytes, data, "replaygain.aiff remux mismatch");
}
