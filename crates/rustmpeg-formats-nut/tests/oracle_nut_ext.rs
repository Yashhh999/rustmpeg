//! Oracle tests for the NUT v4 syncpoint modes (`NUT_BROADCAST` /
//! `NUT_PIPE`) and for index-less muxing (`write_index 0`) against fixtures
//! produced by FFmpeg 9.1.
//!
//! Fixture generation (all with the system FFmpeg 9.1 on PATH, from the
//! existing `av.nut` fixture):
//!
//! ```text
//! ffmpeg -i av.nut -c copy -fflags +bitexact -syncpoints none \
//!        -strict experimental -f nut v4_pipe.nut
//! ffmpeg -i av.nut -c copy -fflags +bitexact -syncpoints timestamped \
//!        -strict experimental -f nut v4_bcast.nut
//! ffmpeg -i av.nut -c copy -fflags +bitexact -write_index 0 -f nut noidx.nut
//! ```
//!
//! `v4_pipe.nut` and `v4_bcast.nut` are NUT version 4 (any `-syncpoints`
//! mode forces it) and carry the same 13 packets as `av.nut` (cross-checked
//! with ffprobe). `v4_pipe.nut` has no syncpoints after the first;
//! `v4_bcast.nut` stores a wallclock timestamp in every syncpoint, which the
//! demuxer exposes as [`Syncpoint::wallclock`](rustmpeg_formats_nut::nut::Syncpoint)
//! and the muxer replays from
//! [`NutMuxerOptions::broadcast_wallclock`](rustmpeg_formats_nut::nutenc::NutMuxerOptions::broadcast_wallclock),
//! so a broadcast stream re-muxes byte-identically. `noidx.nut` has no
//! trailer index, so its duration comes from the approximate syncpoint scan
//! (`find_duration`): ffprobe 9.1 reports 0.010917 s for it.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::context::{InputFormat, OutputFormat};
use rustmpeg_formats_nut::nut;
use rustmpeg_formats_nut::nutdec::NutDemuxer;
use rustmpeg_formats_nut::nutenc::NutMuxer;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, averror, error::AVERROR_EXPERIMENTAL};

const AV_NUT: &[u8] = include_bytes!("fixtures/av.nut");
const LONG_NUT: &[u8] = include_bytes!("fixtures/long.nut");
const V4_PIPE: &[u8] = include_bytes!("fixtures/v4_pipe.nut");
const V4_BCAST: &[u8] = include_bytes!("fixtures/v4_bcast.nut");
const NOIDX: &[u8] = include_bytes!("fixtures/noidx.nut");
/// `ffmpeg -i o.opus -c copy -fflags +bitexact -syncpoints none -strict
/// experimental -f nut opus_pipe.nut` where `o.opus` is a sine encoded with
/// libopus. The Opus demuxer attaches `SKIP_SAMPLES` (pre-skip 312) to the
/// first packet, so the v4 file carries `SM_DATA` frame-header entries.
const OPUS_PIPE: &[u8] = include_bytes!("fixtures/opus_pipe.nut");

/// `AVERROR(ENOSYS)` in this repo's Linux-errno convention.
const AVERROR_ENOSYS: i32 = averror(38);

/// `-strict experimental`: the v4 modes refuse to start otherwise.
const COMPLIANCE_EXPERIMENTAL: i32 = -2;

fn demux_all(bytes: &[u8]) -> (AVFormatContext, NutDemuxer, Vec<AVPacket>) {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("in.nut");
    let mut io = MemoryIo::from_slice(bytes);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("read_packet error {e}"),
        }
    }
    (ctx, d, pkts)
}

/// The v4 fixtures carry exactly the packets of `av.nut`: same streams,
/// timestamps, key flags and payloads (positions differ because the file
/// layout differs).
fn assert_same_packets_as_av(bytes: &[u8]) -> (AVFormatContext, NutDemuxer) {
    let (av_ctx, _, av_pkts) = demux_all(AV_NUT);
    let (ctx, d, pkts) = demux_all(bytes);
    assert_eq!(ctx.streams.len(), av_ctx.streams.len());
    for (st, av_st) in ctx.streams.iter().zip(&av_ctx.streams) {
        assert_eq!(st.codecpar.codec_id, av_st.codecpar.codec_id);
        assert_eq!(st.codecpar.codec_type, av_st.codecpar.codec_type);
        assert_eq!(st.codecpar.codec_tag, av_st.codecpar.codec_tag);
        assert_eq!(st.time_base, av_st.time_base);
        assert_eq!(st.codecpar.sample_rate, av_st.codecpar.sample_rate);
        assert_eq!(st.codecpar.width, av_st.codecpar.width);
        assert_eq!(st.codecpar.height, av_st.codecpar.height);
    }
    assert_eq!(ctx.duration, av_ctx.duration);
    assert_eq!(pkts.len(), av_pkts.len());
    for (i, (p, av_p)) in pkts.iter().zip(&av_pkts).enumerate() {
        assert_eq!(p.stream_index, av_p.stream_index, "pkt {i} stream");
        assert_eq!(p.pts, av_p.pts, "pkt {i} pts");
        assert_eq!(p.flags, av_p.flags, "pkt {i} flags");
        assert_eq!(p.data(), av_p.data(), "pkt {i} data");
    }
    (ctx, d)
}

/// Demux `input`, then mux it back like the reference runs, with v4 options.
/// Returns the file and the muxer (for index-entry inspection).
fn remux_keep(
    input: &[u8],
    bit_rates: &[i64],
    flags: i32,
    wallclock: Vec<i64>,
    write_index: bool,
) -> (Vec<u8>, NutMuxer) {
    let (in_ctx, demux, pkts) = demux_all(input);
    let mut out_ctx = AVFormatContext::new("out.nut");
    for (i, st) in in_ctx.streams.iter().enumerate() {
        let mut st = st.clone();
        st.codecpar.bit_rate = bit_rates[i];
        if st.codecpar.block_align == 0 {
            st.codecpar.block_align = st.codecpar.ch_layout.nb_channels
                * rustmpeg_formats_nut::codec_utils::av_get_bits_per_sample(st.codecpar.codec_id)
                >> 3;
        }
        out_ctx.streams.push(st);
    }
    let mut mux = NutMuxer::new();
    mux.set_flags(flags);
    mux.set_write_index(write_index);
    mux.set_strict_std_compliance(COMPLIANCE_EXPERIMENTAL);
    mux.set_broadcast_wallclock(wallclock);
    let mut meta = demux.metadata.clone();
    meta.retain(|(k, _)| k != "encoder" && !k.starts_with("encoder-"));
    mux.set_metadata(meta);

    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut out).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut out).unwrap();
    (out.into_bytes(), mux)
}

fn remux(input: &[u8], bit_rates: &[i64], flags: i32, wallclock: Vec<i64>) -> Vec<u8> {
    remux_keep(input, bit_rates, flags, wallclock, true).0
}

fn assert_same_bytes(got: &[u8], want: &[u8]) {
    if got != want {
        let off = got
            .iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()));
        let lo = off.saturating_sub(16);
        let hi = (off + 16).min(want.len());
        panic!(
            "output differs at byte {off} (len {} vs {})\n got: {:02x?}\nwant: {:02x?}",
            got.len(),
            want.len(),
            &got[lo..hi.min(got.len())],
            &want[lo..hi]
        );
    }
}

// ---------------------------------------------------------------------------
// NUT_PIPE (`-syncpoints none`)
// ---------------------------------------------------------------------------

#[test]
fn v4_pipe_header_and_packets() {
    let (ctx, d) = assert_same_packets_as_av(V4_PIPE);
    assert_eq!(d.nut.version, 4);
    assert_eq!(d.nut.minor_version, 1);
    assert_eq!(d.nut.flags, nut::NUT_PIPE);
    assert_eq!(ctx.duration, 182_857);
}

#[test]
fn v4_pipe_seek_is_unsupported() {
    // nutdec read_seek: `if (nut->flags & NUT_PIPE) return AVERROR(ENOSYS);`
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("pipe.nut");
    let mut io = MemoryIo::from_slice(V4_PIPE);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        d.read_seek(&mut ctx, &mut io, 0, false).unwrap_err(),
        AVERROR_ENOSYS
    );
}

#[test]
fn v4_pipe_remux_byte_identical() {
    assert_same_bytes(
        &remux(AV_NUT, &[0, 384_000], nut::NUT_PIPE, vec![]),
        V4_PIPE,
    );
}

#[test]
fn v4_pipe_self_remux_byte_identical() {
    assert_same_bytes(
        &remux(V4_PIPE, &[0, 384_000], nut::NUT_PIPE, vec![]),
        V4_PIPE,
    );
}

// ---------------------------------------------------------------------------
// SM_DATA (side data in v4 frame headers)
// ---------------------------------------------------------------------------

#[test]
fn v4_pipe_sm_data_side_data() {
    let (_, _, pkts) = demux_all(OPUS_PIPE);
    assert_eq!(pkts.len(), 11);
    // ffprobe 9.1: first packet side_data "Skip Samples", skip_samples 312;
    // last packet "Skip Samples", discard_padding 648.
    let (ty, sd) = &pkts[0].side_data[0];
    assert_eq!(*ty, nut::side_data::SKIP_SAMPLES);
    assert_eq!(sd.len(), 10);
    assert_eq!(&sd[..4], &312u32.to_le_bytes());
    assert_eq!(&sd[4..], &[0u8; 6]);

    assert!(pkts[1..10].iter().all(|p| p.side_data.is_empty()));

    let (ty, sd) = &pkts[10].side_data[0];
    assert_eq!(*ty, nut::side_data::SKIP_SAMPLES);
    assert_eq!(sd.len(), 10);
    assert_eq!(&sd[..4], &[0u8; 4]);
    assert_eq!(&sd[4..8], &648u32.to_le_bytes());
    assert_eq!(&sd[8..], &[0u8; 2]);
}

#[test]
fn v4_pipe_sm_data_remux_byte_identical() {
    // The Opus pre-skip is stored as SM_DATA ("SkipStart" 312) in the frame
    // header; the count precedes its entries. Remuxing must reproduce the
    // FFmpeg file byte for byte.
    assert_same_bytes(&remux(OPUS_PIPE, &[0], nut::NUT_PIPE, vec![]), OPUS_PIPE);
}

#[test]
fn v4_sm_data_param_change_roundtrip() {
    // Mux PARAM_CHANGE + SKIP_SAMPLES + an unknown (user data) side data in a
    // v4 file and demux it back: the demuxer must rebuild the upstream
    // side-data layout and skip the user-data entry.
    let param_flags =
        nut::side_data::PARAM_CHANGE_SAMPLE_RATE | nut::side_data::PARAM_CHANGE_DIMENSIONS;
    let mux_one = |bitexact: bool| -> Vec<u8> {
        let mut ctx = AVFormatContext::new("o.nut");
        if bitexact {
            ctx.flags |= rustmpeg_format_core::context::flags::BITEXACT;
        }
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = 1;
            st.codecpar.codec_id = 278; // pcm_s16le
            st.codecpar.codec_tag = u32::from_le_bytes([b'P', b'S', b'D', 16]);
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.block_align = 2;
            st.time_base = AVRational::new(1, 44100);
        }
        let mut mux = NutMuxer::new();
        mux.set_flags(nut::NUT_PIPE);
        mux.set_strict_std_compliance(COMPLIANCE_EXPERIMENTAL);
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out).unwrap();

        let mut pkt = AVPacket::new(&[0u8; 8]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        let mut pc = Vec::new();
        pc.extend_from_slice(&param_flags.to_le_bytes());
        pc.extend_from_slice(&22050u32.to_le_bytes());
        pc.extend_from_slice(&320u32.to_le_bytes());
        pc.extend_from_slice(&240u32.to_le_bytes());
        pkt.side_data.push((nut::side_data::PARAM_CHANGE, pc));
        pkt.side_data.push((
            nut::side_data::SKIP_SAMPLES,
            vec![7, 0, 0, 0, 3, 0, 0, 0, 0, 0],
        ));
        // AV_PKT_DATA_DISPLAYMATRIX (6): no special NUT mapping.
        pkt.side_data.push((6, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]));
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        out.into_bytes()
    };

    // The user-data entry is stored with LIBAVFORMAT_IDENT in the name.
    let bytes = mux_one(false);
    let mut want_ud = Vec::new();
    nut::put_str(&mut want_ud, "UserDataLavf63.16.100-SD-6");
    nut::put_s(&mut want_ud, -2);
    nut::put_str(&mut want_ud, "bin");
    nut::put_v(&mut want_ud, 9);
    want_ud.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert!(
        bytes.windows(want_ud.len()).any(|w| w == want_ud),
        "user-data entry not found"
    );

    // AVFMT_FLAG_BITEXACT uses "Lavf" instead of the full ident.
    let bytes = mux_one(true);
    let mut want_bx = Vec::new();
    nut::put_str(&mut want_bx, "UserDataLavf-SD-6");
    nut::put_s(&mut want_bx, -2);
    nut::put_str(&mut want_bx, "bin");
    nut::put_v(&mut want_bx, 9);
    want_bx.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert!(bytes.windows(want_bx.len()).any(|w| w == want_bx));

    let (_, _, pkts) = demux_all(&bytes);
    assert_eq!(pkts.len(), 1);
    let sd = &pkts[0].side_data;
    // The user-data entry is dropped by the demuxer, like upstream.
    assert_eq!(sd.len(), 2);
    assert_eq!(sd[0].0, nut::side_data::PARAM_CHANGE);
    // av_packet_new_side_data(..., 16): always 16 bytes.
    assert_eq!(sd[0].1.len(), 16);
    let mut want = Vec::new();
    want.extend_from_slice(&param_flags.to_le_bytes());
    want.extend_from_slice(&22050u32.to_le_bytes());
    want.extend_from_slice(&320u32.to_le_bytes());
    want.extend_from_slice(&240u32.to_le_bytes());
    assert_eq!(sd[0].1, want);
    assert_eq!(sd[1].0, nut::side_data::SKIP_SAMPLES);
    assert_eq!(sd[1].1, vec![7, 0, 0, 0, 3, 0, 0, 0, 0, 0]);
}

// ---------------------------------------------------------------------------
// NUT_BROADCAST (`-syncpoints timestamped`)
// ---------------------------------------------------------------------------

#[test]
fn v4_bcast_header_and_packets() {
    let (_ctx, d) = assert_same_packets_as_av(V4_BCAST);
    assert_eq!(d.nut.version, 4);
    assert_eq!(d.nut.minor_version, 1);
    assert_eq!(d.nut.flags, nut::NUT_BROADCAST);
}

#[test]
fn v4_bcast_wallclock_is_parsed() {
    let (_ctx, d, _) = demux_all(V4_BCAST);
    assert!(!d.nut.syncpoints.is_empty());
    // Stream time bases of av.nut (video, audio).
    let tbs = [AVRational::new(1, 51200), AVRational::new(1, 44100)];
    for sp in &d.nut.syncpoints {
        let wc = sp.wallclock.expect("broadcast syncpoint has a wallclock");
        // `ts` is the C formula `tmp / time_base_count * av_q2d(tb) *
        // AV_TIME_BASE` over the wallclock: the wallclock in microseconds
        // (of the syncpoint's time base), not the syncpoint dts.
        let candidates: Vec<i64> = tbs
            .iter()
            .map(|tb| (wc as f64 * tb.q2d() * 1_000_000.0) as i64)
            .collect();
        assert!(
            candidates.contains(&sp.ts),
            "ts {} not wallclock-derived from {wc} (candidates {candidates:?})",
            sp.ts
        );
        // ~1.8e15 us: the 2026 epoch, far above the file's stream dts.
        assert!(
            sp.ts > 1_000_000_000_000_000,
            "ts {} is not wallclock",
            sp.ts
        );
    }
}

fn bcast_wallclock(bytes: &[u8]) -> Vec<i64> {
    let (_, d, _) = demux_all(bytes);
    d.nut
        .syncpoints
        .iter()
        .map(|sp| sp.wallclock.expect("broadcast syncpoint"))
        .collect()
}

#[test]
fn v4_bcast_remux_byte_identical() {
    // Replay the wallclock values captured by FFmpeg; everything else is
    // deterministic.
    let wallclock = bcast_wallclock(V4_BCAST);
    assert!(!wallclock.is_empty());
    assert_same_bytes(
        &remux(AV_NUT, &[0, 384_000], nut::NUT_BROADCAST, wallclock),
        V4_BCAST,
    );
}

#[test]
fn v4_bcast_self_remux_byte_identical() {
    let wallclock = bcast_wallclock(V4_BCAST);
    assert_same_bytes(
        &remux(V4_BCAST, &[0, 384_000], nut::NUT_BROADCAST, wallclock),
        V4_BCAST,
    );
}

// ---------------------------------------------------------------------------
// v4 requires experimental compliance
// ---------------------------------------------------------------------------

#[test]
fn v4_modes_require_experimental_compliance() {
    // nutenc nut_write_header: version 4 needs `-strict experimental`.
    for flags in [nut::NUT_PIPE, nut::NUT_BROADCAST] {
        let mut mux = NutMuxer::new();
        mux.set_flags(flags);
        let mut ctx = AVFormatContext::new("o.nut");
        let mut out = MemoryIo::new_writable();
        assert_eq!(
            mux.write_header(&mut ctx, &mut out).unwrap_err(),
            AVERROR_EXPERIMENTAL,
            "flags {flags}"
        );
    }
}

// ---------------------------------------------------------------------------
// write_index 0 (no trailer index)
// ---------------------------------------------------------------------------

#[test]
fn no_index_duration_matches_oracle() {
    // ffprobe 9.1: format duration 0.010917 for noidx.nut (the approximate
    // last-syncpoint timestamp), NOT the index-derived 0.182857 of av.nut.
    let (ctx, d, pkts) = demux_all(NOIDX);
    assert_eq!(ctx.duration, 10_917);
    assert_eq!(pkts.len(), 13);
    assert_eq!(d.nut.syncpoints.len(), 2);
    // No broadcast wallclock in a plain v3 file.
    assert!(d.nut.syncpoints.iter().all(|sp| sp.wallclock.is_none()));
}

#[test]
fn no_index_remux_byte_identical() {
    let (bytes, _) = remux_keep(AV_NUT, &[0, 384_000], 0, vec![], false);
    assert_same_bytes(&bytes, NOIDX);
}

#[test]
fn write_index_0_trims_index_entries() {
    // Without a trailer index upstream drops the entries before the current
    // syncpoint at every syncpoint (`memmove` in nut_write_packet). The file
    // is unaffected (the noidx remux is byte-identical), so only the
    // per-stream entry counts show it. long.nut has 6 syncpoints.
    let (_, mux_full) = remux_keep(LONG_NUT, &[0, 384_000], 0, vec![], true);
    let (_, mux_trim) = remux_keep(LONG_NUT, &[0, 384_000], 0, vec![], false);
    let counts = |m: &NutMuxer| -> Vec<usize> {
        m.nut.stream.iter().map(|s| s.index_entries.len()).collect()
    };
    assert_eq!(counts(&mux_full), vec![5, 77]);
    assert_eq!(counts(&mux_trim), vec![3, 4]);
}
