//! Generic-index seek (`AVFMT_GENERIC_INDEX`) oracle tests against `FFmpeg` 9.1.
//!
//! `libavformat/mmf.c` registers `AVFMT_GENERIC_INDEX` and no `read_seek`:
//! `av_seek_frame` seeks MMF through `seek_frame_generic`, searching the
//! index entries that `av_read_frame` adds for every keyframe packet.
//! [`MmfSeekable`] is the in-crate adapter that runs the literal `seek.c`
//! port (`rustmpeg_format_core::seek`) against this demuxer.
//!
//! Fixtures were produced with the system ffmpeg 9.1 and embedded as hex
//! under `tests/generic_index_seek/`:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=<rate>:duration=<d>" \
//!        -ac 1 -c:a pcm_s16le in.wav
//! ffmpeg -i in.wav -c:a adpcm_yamaha -f mmf <name>.mmf
//! ```
//!
//! The packet tables and the seek landing positions are ffprobe 9.1 output
//! for those files:
//!
//! ```text
//! ffprobe -show_entries packet=pts,size,pos -of compact <file>
//! ffprobe -read_intervals "<seconds>" -show_entries packet=pts,size,pos ...
//! ```
//!
//! ffprobe seeks with `avformat_seek_file(ic, -1, -INT64_MAX, start,
//! INT64_MAX, 0)`, which resolves to `AVSEEK_FLAG_BACKWARD` for these
//! targets (for target 0 both directions land on the first entry); the test
//! calls both `av_seek_frame(&mut ctx, -1, us, AVSEEK_FLAG_BACKWARD, ...)` and
//! that literal `avformat_seek_file` interval with the same `AV_TIME_BASE`
//! target, so the `AV_TIME_BASE` -> stream-time-base rescale and the
//! interval direction resolution are the literal ones. The first packet
//! printed by ffprobe after the seek is the packet at the landing position.
//! `AVSEEK_FLAG_ANY` (no ffprobe equivalent) is checked as a documented
//! C-logic expectation of `av_index_search_timestamp`.

// The oracle tables store C-sized fields; the casts are intentional.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_YAMAHA;
use rustmpeg_format_core::avio::{
    AvioRead, MemoryIo, AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE,
};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::format::{media_type, AVFMT_GENERIC_INDEX};
use rustmpeg_format_core::seek::{av_seek_frame, avformat_seek_file, SeekContext, SeekFormat};
use rustmpeg_formats_mmf::{MmfDemuxer, MmfSeekable};
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AVERROR_EOF};

struct SeekFixture {
    name: &'static str,
    hex: &'static str,
    sample_rate: i32,
    /// ffprobe 9.1 packet table: `(pos, pts = dts, size)`.
    packets: &'static [(i64, i64, usize)],
    /// ffprobe 9.1 `-read_intervals` landing positions, keyed by the target
    /// in `AV_TIME_BASE` microseconds: `(target_us, first packet pos)`.
    seeks: &'static [(i64, i64)],
}

const FIXTURES: &[SeekFixture] = &[
    SeekFixture {
        name: "a8000_3s.mmf",
        hex: "tests/generic_index_seek/a8000_3s.mmf.hex",
        sample_rate: 8000,
        packets: &[(92, 0, 4096), (4188, 8192, 4096), (8284, 16384, 4096)],
        // 0, 0.1, 0.5, 0.8, 1.0 -> 92; 1.024, 1.5, 2.0 -> 4188;
        // 2.048, 2.5, 2.9, 5.0 -> 8284.
        seeks: &[
            (0, 92),
            (100_000, 92),
            (500_000, 92),
            (800_000, 92),
            (1_000_000, 92),
            (1_024_000, 4188),
            (1_500_000, 4188),
            (2_000_000, 4188),
            (2_048_000, 8284),
            (2_500_000, 8284),
            (2_900_000, 8284),
            (5_000_000, 8284),
        ],
    },
    SeekFixture {
        name: "b44100_1s.mmf",
        hex: "tests/generic_index_seek/b44100_1s.mmf.hex",
        sample_rate: 44100,
        packets: &[
            (92, 0, 4096),
            (4188, 8192, 4096),
            (8284, 16384, 4096),
            (12380, 24576, 4096),
            (16476, 32768, 4096),
            (20572, 40960, 2048),
        ],
        // 0, 0.1 -> 92; 0.5 -> 8284; 0.8 -> 16476;
        // 1.0, 1.024, 1.5, 2.0, 2.048, 2.5, 2.9, 5.0 -> 20572.
        seeks: &[
            (0, 92),
            (100_000, 92),
            (500_000, 8284),
            (800_000, 16476),
            (1_000_000, 20572),
            (1_024_000, 20572),
            (1_500_000, 20572),
            (2_000_000, 20572),
            (2_048_000, 20572),
            (2_500_000, 20572),
            (2_900_000, 20572),
            (5_000_000, 20572),
        ],
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn check(f: &SeekFixture) {
    let data = load_hex(f.hex);
    let mut demux = MmfDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    let data_start = AvioRead::avio_tell(&mut io);

    // The AVFormatContext/AVStream fields seek.c reads for a single audio
    // stream. `avformat_open_input` records data_offset after read_header.
    let mut s = SeekContext::new();
    {
        let st = s.new_stream();
        st.time_base = AVRational::new(1, f.sample_rate);
        st.codec_type = media_type::AUDIO;
        st.codec_id = AV_CODEC_ID_ADPCM_YAMAHA;
        st.sample_rate = f.sample_rate;
    }
    s.data_offset = data_start;

    let mut seeker = MmfSeekable::new(demux, ctx);
    assert_eq!(seeker.iformat_flags(), AVFMT_GENERIC_INDEX);

    // av_read_frame while find_stream_info probes: every keyframe packet is
    // indexed. The packets themselves are the ffprobe 9.1 packet table.
    for (i, &(pos, pts, size)) in f.packets.iter().enumerate() {
        let mut pkt = AVPacket::default();
        let ret = seeker.read_packet(&mut s, &mut io, &mut pkt);
        assert_eq!(ret, size as i32, "{} pkt {i} ret", f.name);
        assert_eq!(pkt.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(pkt.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(pkt.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(pkt.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(pkt.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(
            pkt.data(),
            &data[pos as usize..pos as usize + size],
            "{} pkt {i} data",
            f.name
        );
    }
    let mut pkt = AVPacket::default();
    assert_eq!(
        seeker.read_packet(&mut s, &mut io, &mut pkt),
        AVERROR_EOF,
        "{} eof",
        f.name
    );
    assert_eq!(
        s.streams[0].nb_index_entries,
        f.packets.len() as i32,
        "{} index entries",
        f.name
    );

    // av_seek_frame with the same target and resolved direction as ffprobe.
    for &(target_us, expected_pos) in f.seeks {
        assert_eq!(
            av_seek_frame(
                &mut s,
                -1,
                target_us,
                AVSEEK_FLAG_BACKWARD,
                &mut io,
                &mut seeker
            ),
            0,
            "{} seek {target_us}us",
            f.name
        );
        assert_eq!(
            AvioRead::avio_tell(&mut io),
            expected_pos,
            "{} seek {target_us}us landing",
            f.name
        );
        // The packet at the landing position is the one ffprobe prints first.
        let mut p = AVPacket::default();
        assert!(
            seeker.read_packet(&mut s, &mut io, &mut p) >= 0,
            "{} seek {target_us}us read",
            f.name
        );
        assert_eq!(p.pos, expected_pos, "{} seek {target_us}us pkt pos", f.name);
        assert_eq!(
            p.data(),
            &data[expected_pos as usize..expected_pos as usize + p.size()],
            "{} seek {target_us}us pkt data",
            f.name
        );

        // The literal ffprobe call: avformat_seek_file(ic, -1, INT64_MIN,
        // ts, INT64_MAX, 0). The interval resolves to BACKWARD for these
        // targets and lands on the same entry.
        assert_eq!(
            avformat_seek_file(
                &mut s,
                -1,
                i64::MIN,
                target_us,
                i64::MAX,
                0,
                &mut io,
                &mut seeker
            ),
            0,
            "{} seek_file {target_us}us",
            f.name
        );
        assert_eq!(
            AvioRead::avio_tell(&mut io),
            expected_pos,
            "{} seek_file {target_us}us landing",
            f.name
        );
        let mut p = AVPacket::default();
        assert!(
            seeker.read_packet(&mut s, &mut io, &mut p) >= 0,
            "{} seek_file {target_us}us read",
            f.name
        );
        assert_eq!(
            p.pos, expected_pos,
            "{} seek_file {target_us}us pkt pos",
            f.name
        );
    }

    // AVSEEK_FLAG_ANY with a forward interval (min == ts, so the direction
    // resolution in avformat_seek_file keeps the forward search): no
    // ffprobe equivalent, documented C-logic expectation -
    // av_index_search_timestamp without BACKWARD returns the first entry
    // with timestamp >= target, so 0.1 s lands on the second packet.
    assert_eq!(
        avformat_seek_file(
            &mut s,
            -1,
            100_000,
            100_000,
            i64::MAX,
            AVSEEK_FLAG_ANY,
            &mut io,
            &mut seeker
        ),
        0,
        "{} seek_file any",
        f.name
    );
    assert_eq!(
        AvioRead::avio_tell(&mut io),
        4188,
        "{} seek_file any landing",
        f.name
    );

    // Invalid interval (min > ts) and stream index are rejected before any
    // IO: avformat_seek_file returns -1 / AVERROR(EINVAL).
    assert_eq!(
        avformat_seek_file(&mut s, -1, 200, 100, 300, 0, &mut io, &mut seeker),
        -1,
        "{} seek_file bad interval",
        f.name
    );
    assert_eq!(
        avformat_seek_file(&mut s, 7, i64::MIN, 0, i64::MAX, 0, &mut io, &mut seeker),
        -22,
        "{} seek_file bad stream",
        f.name
    );

    // AVSEEK_FLAG_BYTE: seek_frame_byte clamps to [data_offset, size - 1] and
    // seek_frame_internal flushes first, so cur_dts restarts at
    // RELATIVE_TS_BASE and the next packet's timestamp is 0 again (C-logic
    // expectation; ffprobe has no byte-seek option). The index entry for
    // timestamp 0 is then overwritten with the new position by
    // av_add_index_entry's "same timestamp" update path - upstream quirk.
    assert_eq!(
        av_seek_frame(&mut s, 0, 4188, AVSEEK_FLAG_BYTE, &mut io, &mut seeker),
        0,
        "{} byte seek",
        f.name
    );
    assert_eq!(AvioRead::avio_tell(&mut io), 4188, "{} byte seek pos", f.name);
    let mut p = AVPacket::default();
    assert!(seeker.read_packet(&mut s, &mut io, &mut p) >= 0);
    assert_eq!(p.pos, 4188, "{} byte seek pkt pos", f.name);
    assert_eq!(p.pts, 0, "{} byte seek pts restart", f.name);
    assert_eq!(
        p.data(),
        &data[4188..4188 + p.size()],
        "{} byte seek pkt data",
        f.name
    );
    assert_eq!(s.streams[0].index_entries[0].pos, 4188);
}

#[test]
fn oracle_mmf_generic_seek_8000() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_mmf_generic_seek_44100() {
    check(&FIXTURES[1]);
}
