//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for the
//! LOAS/LATM demuxer (`libavformat/loasdec.c`) and muxer
//! (`libavformat/latmenc.c`).
//!
//! Fixture bytes are embedded as hex under `tests/latm` and were produced at
//! dev time with:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.5" \
//!        -c:a aac -b:a 64k -f latm mono44.latm
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.5" -ac 2 \
//!        -c:a aac -b:a 96k -f latm stereo48.latm
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.25" \
//!        -c:a aac -f latm mono8k.latm
//! ffmpeg -i mono44.aac -c copy -f latm mono44.latm         # == lavfi encode
//! ffmpeg -i mono44.aac -c copy -smc-interval 5 -f latm smc5.latm
//! ffmpeg -i mono44.aac -c copy -smc-interval 1 -f latm smc1.latm
//! ```
//!
//! Expected packet lists are ffprobe 9.1 output (`-show_packets`): LOAS
//! packets are complete AudioSyncStream frames (3-byte header + LATM
//! payload) with sequential 1024-sample timestamps in the 1/28224000 stream
//! time base. `trunc` = `mono44.latm[..4000]` (the parser flush emits the
//! trailing partial frame), `junk` = 8 junk bytes before `mono44.latm` (the
//! LATM parser keeps the junk in front of the first frame).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_aac::{
    AV_PKT_DATA_NEW_EXTRADATA, AacDemuxer, BitWriter, LatmMuxer, LoasDemuxer,
};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AV_SAMPLE_FMT_FLTP, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
    pkt_flag,
};

/// (size, pts, duration, pos) - dts == pts for every LOAS packet.
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    asc: &'static [u8],
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    /// `AVCodecContext.frame_size` after decoding (`samples << multiplier`).
    frame_size: i32,
    /// `AVCodecContext.seek_preroll` (`seek_preroll(m4ac)`, printed by
    /// ffprobe).
    seek_preroll: i32,
    packets: &'static [Pkt],
}

const MONO44: Fixture = Fixture {
    name: "mono44.latm",
    hex: "tests/latm/mono44.latm.hex",
    asc: &[0x12, 0x08],
    sample_rate: 44100,
    channels: 1,
    layout_mask: 0x4,
    frame_size: 1024,
    seek_preroll: 1024,
    packets: &[
        (206, 0, 655360, 0),
        (89, 655360, 655360, 206),
        (137, 1310720, 655360, 295),
        (94, 1966080, 655360, 432),
        (106, 2621440, 655360, 526),
        (124, 3276800, 655360, 632),
        (153, 3932160, 655360, 756),
        (176, 4587520, 655360, 909),
        (191, 5242880, 655360, 1085),
        (192, 5898240, 655360, 1276),
        (194, 6553600, 655360, 1468),
        (186, 7208960, 655360, 1662),
        (193, 7864320, 655360, 1848),
        (192, 8519680, 655360, 2041),
        (185, 9175040, 655360, 2233),
        (195, 9830400, 655360, 2418),
        (187, 10485760, 655360, 2613),
        (192, 11141120, 655360, 2800),
        (190, 11796480, 655360, 2992),
        (189, 12451840, 655360, 3182),
        (206, 13107200, 655360, 3371),
        (300, 13762560, 655360, 3577),
        (267, 14417920, 655360, 3877),
    ],
};

const FIXTURES: &[Fixture] = &[
    MONO44,
    Fixture {
        // Real encoder output with channelConfiguration == 0: the PCE (with
        // a "Lavc63.24.100" comment) rides in the StreamMuxConfig ASC, the
        // layout is 2.1 (FL+FR+LFE) and the 22-byte extradata is exactly what
        // the LATM decoder stores. Generated with:
        // ffmpeg -f lavfi -i sine -ac 3 -c:a aac -f latm pce21.latm
        name: "pce21.latm",
        hex: "tests/latm/pce21.latm.hex",
        asc: &[
            0x12, 0x00, 0x05, 0x04, 0x01, 0x00, 0x20, 0x00, 0x0d, 0x4c, 0x61, 0x76, 0x63, 0x36,
            0x33, 0x2e, 0x32, 0x34, 0x2e, 0x31, 0x30, 0x30,
        ],
        sample_rate: 44100,
        channels: 3,
        layout_mask: 0xb,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (129, 0, 655360, 0),
            (88, 655360, 655360, 129),
            (99, 1310720, 655360, 217),
            (81, 1966080, 655360, 316),
            (83, 2621440, 655360, 397),
            (85, 3276800, 655360, 480),
            (84, 3932160, 655360, 565),
            (85, 4587520, 655360, 649),
            (90, 5242880, 655360, 734),
            (94, 5898240, 655360, 824),
            (148, 6553600, 655360, 918),
            (175, 7208960, 655360, 1066),
        ],
    },
    Fixture {
        // audioMuxVersion == 1 (audioMuxVersionA == 0, taraFullness 0,
        // ascLen == 16): same ASC as mono44.latm, one extra prefix byte.
        name: "v1_mono44.latm",
        hex: "tests/latm/v1_mono44.latm.hex",
        asc: &[0x12, 0x08],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (209, 0, 655360, 0),
            (89, 655360, 655360, 209),
            (137, 1310720, 655360, 298),
            (94, 1966080, 655360, 435),
            (106, 2621440, 655360, 529),
            (124, 3276800, 655360, 635),
            (153, 3932160, 655360, 759),
            (176, 4587520, 655360, 912),
            (191, 5242880, 655360, 1088),
            (192, 5898240, 655360, 1279),
            (194, 6553600, 655360, 1471),
            (186, 7208960, 655360, 1665),
            (193, 7864320, 655360, 1851),
            (192, 8519680, 655360, 2044),
            (185, 9175040, 655360, 2236),
            (195, 9830400, 655360, 2421),
            (187, 10485760, 655360, 2616),
            (192, 11141120, 655360, 2803),
            (190, 11796480, 655360, 2995),
            (189, 12451840, 655360, 3185),
            (206, 13107200, 655360, 3374),
            (300, 13762560, 655360, 3580),
            (267, 14417920, 655360, 3880),
        ],
    },
    Fixture {
        // audioMuxVersion == 1 with ascLen == 24 (8 padding bits after the
        // 16-bit ASC): the decoder keeps a 3-byte extradata, 12 08 00. The
        // later v0 StreamMuxConfig (smc interval 20) does NOT replace it:
        // latm_decode_audio_specific_config only reinitializes when the
        // sample rate or channel configuration changed.
        name: "v1_asc24.latm",
        hex: "tests/latm/v1_asc24.latm.hex",
        asc: &[0x12, 0x08, 0x00],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (210, 0, 655360, 0),
            (89, 655360, 655360, 210),
            (137, 1310720, 655360, 299),
            (94, 1966080, 655360, 436),
            (106, 2621440, 655360, 530),
            (124, 3276800, 655360, 636),
            (153, 3932160, 655360, 760),
            (176, 4587520, 655360, 913),
            (191, 5242880, 655360, 1089),
            (192, 5898240, 655360, 1280),
            (194, 6553600, 655360, 1472),
            (186, 7208960, 655360, 1666),
            (193, 7864320, 655360, 1852),
            (192, 8519680, 655360, 2045),
            (185, 9175040, 655360, 2237),
            (195, 9830400, 655360, 2422),
            (187, 10485760, 655360, 2617),
            (192, 11141120, 655360, 2804),
            (190, 11796480, 655360, 2996),
            (189, 12451840, 655360, 3186),
            (206, 13107200, 655360, 3375),
            (300, 13762560, 655360, 3581),
            (267, 14417920, 655360, 3881),
        ],
    },
    Fixture {
        // pce21.latm rewritten with audioMuxVersion == 1 and ascLen == 176.
        // The ASC starts at bit 47 of the AudioMuxElement (not byte aligned),
        // so the PCE byte-alignment reference differs from the v0 file; the
        // extradata and layout must still match pce21.latm exactly.
        name: "v1_pce21.latm",
        hex: "tests/latm/v1_pce21.latm.hex",
        asc: &[
            0x12, 0x00, 0x05, 0x04, 0x01, 0x00, 0x20, 0x00, 0x0d, 0x4c, 0x61, 0x76, 0x63, 0x36,
            0x33, 0x2e, 0x32, 0x34, 0x2e, 0x31, 0x30, 0x30,
        ],
        sample_rate: 44100,
        channels: 3,
        layout_mask: 0xb,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (132, 0, 655360, 0),
            (88, 655360, 655360, 132),
            (99, 1310720, 655360, 220),
            (81, 1966080, 655360, 319),
            (83, 2621440, 655360, 400),
            (85, 3276800, 655360, 483),
            (84, 3932160, 655360, 568),
            (85, 4587520, 655360, 652),
            (90, 5242880, 655360, 737),
            (94, 5898240, 655360, 827),
            (148, 6553600, 655360, 921),
            (175, 7208960, 655360, 1069),
        ],
    },
    Fixture {
        name: "stereo48.latm",
        hex: "tests/latm/stereo48.latm.hex",
        asc: &[0x11, 0x90],
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (153, 0, 602112, 0),
            (91, 602112, 602112, 153),
            (113, 1204224, 602112, 244),
            (94, 1806336, 602112, 357),
            (97, 2408448, 602112, 451),
            (99, 3010560, 602112, 548),
            (108, 3612672, 602112, 647),
            (114, 4214784, 602112, 755),
            (130, 4816896, 602112, 869),
            (158, 5419008, 602112, 999),
            (160, 6021120, 602112, 1157),
            (181, 6623232, 602112, 1317),
            (231, 7225344, 602112, 1498),
            (245, 7827456, 602112, 1729),
            (257, 8429568, 602112, 1974),
            (257, 9031680, 602112, 2231),
            (259, 9633792, 602112, 2488),
            (258, 10235904, 602112, 2747),
            (259, 10838016, 602112, 3005),
            (259, 11440128, 602112, 3264),
            (266, 12042240, 602112, 3523),
            (256, 12644352, 602112, 3789),
            (264, 13246464, 602112, 4045),
            (383, 13848576, 602112, 4309),
            (329, 14450688, 602112, 4692),
        ],
    },
    Fixture {
        name: "mono8k.latm",
        hex: "tests/latm/mono8k.latm.hex",
        asc: &[0x15, 0x88],
        sample_rate: 8000,
        channels: 1,
        layout_mask: 0x4,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (737, 0, 3612672, 0),
            (166, 3612672, 3612672, 737),
            (306, 7225344, 3612672, 903),
        ],
    },
    Fixture {
        // SMC re-sent every 5 frames: re-parsed mid-stream.
        name: "smc5.latm",
        hex: "tests/latm/smc5.latm.hex",
        asc: &[0x12, 0x08],
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0x4,
        frame_size: 1024,
        seek_preroll: 1024,
        packets: &[
            (206, 0, 655360, 0),
            (89, 655360, 655360, 206),
            (137, 1310720, 655360, 295),
            (94, 1966080, 655360, 432),
            (106, 2621440, 655360, 526),
            (129, 3276800, 655360, 632),
            (153, 3932160, 655360, 761),
            (176, 4587520, 655360, 914),
            (191, 5242880, 655360, 1090),
            (192, 5898240, 655360, 1281),
            (199, 6553600, 655360, 1473),
            (186, 7208960, 655360, 1672),
            (193, 7864320, 655360, 1858),
            (192, 8519680, 655360, 2051),
            (185, 9175040, 655360, 2243),
            (200, 9830400, 655360, 2428),
            (187, 10485760, 655360, 2628),
            (192, 11141120, 655360, 2815),
            (190, 11796480, 655360, 3007),
            (189, 12451840, 655360, 3197),
            (206, 13107200, 655360, 3386),
            (300, 13762560, 655360, 3592),
            (267, 14417920, 655360, 3892),
        ],
    },
    Fixture {
        // HE-AAC (explicit SBR + implicit PS): the native encoder cannot
        // encode HE-AAC, so the bytes are the mono44 payloads remuxed by this
        // crate's LATM muxer with ASC 2B 8A 08 00 (AOT 5, core 22050, mono,
        // extension 44100, AOT LC). ffprobe 9.1 reads it as:
        //   sample_rate=44100 channels=2 channel_layout=stereo
        //   seek_preroll=4096 profile=LC extradata_size=4
        // and packet duration 1310720 (= 2048 samples at 44100 Hz in the
        // 1/28224000 time base), which is frame_size = 1024 << 1.
        // The ASC is 25 bits, so esize rounds to 4 bytes and the last
        // extradata byte contains 7 ASC padding bits plus the first
        // frameLengthType bit of the following StreamMuxConfig fields:
        // ffprobe -show_data prints 2b8a080f.
        name: "he_mono44.latm",
        hex: "tests/latm/he_mono44.latm.hex",
        asc: &[0x2B, 0x8A, 0x08, 0x0F],
        sample_rate: 44100,
        channels: 2,
        layout_mask: 0x3,
        frame_size: 2048,
        seek_preroll: 4096,
        packets: &[
            (207, 0, 1310720, 0),
            (89, 1310720, 1310720, 207),
            (137, 2621440, 1310720, 296),
            (94, 3932160, 1310720, 433),
            (106, 5242880, 1310720, 527),
            (124, 6553600, 1310720, 633),
            (153, 7864320, 1310720, 757),
            (176, 9175040, 1310720, 910),
            (191, 10485760, 1310720, 1086),
            (192, 11796480, 1310720, 1277),
            (194, 13107200, 1310720, 1469),
            (186, 14417920, 1310720, 1663),
            (193, 15728640, 1310720, 1849),
            (192, 17039360, 1310720, 2042),
            (185, 18350080, 1310720, 2234),
            (195, 19660800, 1310720, 2419),
            (187, 20971520, 1310720, 2614),
            (192, 22282240, 1310720, 2801),
            (190, 23592960, 1310720, 2993),
            (189, 24903680, 1310720, 3183),
            (207, 26214400, 1310720, 3372),
            (300, 27525120, 1310720, 3579),
            (267, 28835840, 1310720, 3879),
        ],
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn check_stream(f: &Fixture, ctx: &AVFormatContext) {
    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_id, AV_CODEC_ID_AAC_LATM,
        "{} codec",
        f.name
    );
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{} type",
        f.name
    );
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(st.codecpar.ch_layout.mask, f.layout_mask, "{} mask", f.name);
    assert_eq!(st.codecpar.profile, 1, "{} profile (LC)", f.name);
    assert_eq!(st.codecpar.format, AV_SAMPLE_FMT_FLTP, "{} fmt", f.name);
    assert_eq!(
        st.codecpar.frame_size, f.frame_size,
        "{} frame size",
        f.name
    );
    assert_eq!(
        st.codecpar.seek_preroll, f.seek_preroll,
        "{} seek preroll",
        f.name
    );
    assert_eq!(st.codecpar.extradata, f.asc, "{} extradata", f.name);
    assert_eq!(st.time_base, AVRational::new(1, 28224000), "{} tb", f.name);
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{} duration", f.name);
    assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{} ctx duration", f.name);
    assert_eq!(ctx.bit_rate, 0, "{} ctx br", f.name);
    assert_eq!(ctx.format_name, "loas", "{} name", f.name);
    assert_eq!(
        ctx.format_long_name, "LOAS AudioSyncStream",
        "{} long",
        f.name
    );
}

fn read_all_packets(f: &Fixture, data: &[u8], expected: &[Pkt]) -> Vec<AVPacket> {
    let mut d = LoasDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    let mut packets = Vec::new();
    for (i, &(size, pts, dur, pos)) in expected.iter().enumerate() {
        let p = d
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.size(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        if pts != AV_NOPTS_VALUE {
            assert_eq!(p.duration, dur, "{} pkt {i} duration", f.name);
        }
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(
            p.data(),
            &data[pos as usize..pos as usize + size],
            "{} pkt {i} data",
            f.name
        );
        packets.push(p);
    }
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );
    // The decoder-derived stream fields appear once the first packet (with
    // its StreamMuxConfig) has been seen, like avformat_find_stream_info.
    check_stream(f, &ctx);
    packets
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    assert_eq!(LoasDemuxer::probe_bytes(&data), 51, "{} probe", f.name);
    let mut d = LoasDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(d.probe(&data), 51);
    let _ = read_all_packets(f, &data, f.packets);
}

#[test]
fn oracle_loas_mono44() {
    check(&MONO44);
}

#[test]
fn oracle_loas_pce21() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_loas_audio_mux_version_1() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_loas_audio_mux_version_1_asc_padding() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_loas_audio_mux_version_1_pce() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_loas_stereo48() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_loas_mono8k() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_loas_smc5() {
    check(&FIXTURES[7]);
}

/// HE-AAC: SBR doubles the output sample rate and frame size, and the seek
/// pre-roll is upsampled (`decode_frame_ga` / `seek_preroll` in aacdec.c).
#[test]
fn oracle_loas_he_aac_sbr() {
    check(&FIXTURES[8]);
}

/// `mono44.latm[..4000]`: ffprobe emits the 22 complete frames then flushes the
/// trailing partial frame (123 bytes) with the normal timestamp.
#[test]
fn oracle_loas_truncated_mid_frame() {
    let data = load_hex(MONO44.hex);
    let cut = 4000usize;
    let mut expected: Vec<Pkt> = MONO44
        .packets
        .iter()
        .copied()
        .filter(|&(_, _, _, pos)| pos + 8 <= cut as i64 && (pos as usize) < cut)
        .collect();
    // Keep only frames that end before the cut, then the flush packet.
    expected.retain(|&(size, _, _, pos)| (pos as usize) + size <= cut);
    let last_pos = expected
        .last()
        .map_or(0, |&(size, _, _, pos)| pos + size as i64);
    let next_pts = expected.len() as i64 * 655360;
    expected.push((cut - last_pos as usize, next_pts, 655360, last_pos));
    read_all_packets(&MONO44, &data[..cut], &expected);
}

/// 8 junk bytes before `mono44.latm`: the LATM parser keeps them in front of
/// the first frame (214 = 8 + 206) and every later `pos` shifts by 8.
#[test]
fn oracle_loas_junk_prefix() {
    let data = load_hex(MONO44.hex);
    let junk = [0x4Au8, 0x55, 0x4E, 0x4B, 0x4A, 0x55, 0x4E, 0x4B];
    let mut buf = junk.to_vec();
    buf.extend_from_slice(&data);
    let mut expected: Vec<Pkt> = vec![(206 + junk.len(), 0, 655360, 0)];
    for &(size, pts, dur, pos) in &MONO44.packets[1..] {
        expected.push((size, pts, dur, pos + junk.len() as i64));
    }
    read_all_packets(&MONO44, &buf, &expected);
}

/// Pure junk with `-f loas`: the parser flush emits one packet with no
/// timing (`pts=N/A`, `duration=N/A`).
#[test]
fn oracle_loas_junk_only() {
    let data: Vec<u8> = (1..=10).collect();
    let mut d = LoasDemuxer::new();
    let mut ctx = AVFormatContext::new("junk.bin");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.size(), 10);
    assert_eq!(p.pts, AV_NOPTS_VALUE);
    assert_eq!(p.dts, AV_NOPTS_VALUE);
    assert_eq!(p.duration, 0);
    assert_eq!(p.pos, 0);
    assert_eq!(p.data(), &data[..]);
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// `raw_packet_size = 1`: the LOAS parser assembles the same frames no matter
/// how the AVIO reads are chopped (ff_raw_read_partial_packet reads the size).
#[test]
fn oracle_loas_tiny_raw_packet_size() {
    let data = load_hex(MONO44.hex);
    let mut d = LoasDemuxer::new();
    d.raw_packet_size = 1;
    let mut ctx = AVFormatContext::new("mono44.latm");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    for (i, &(size, pts, dur, pos)) in MONO44.packets.iter().enumerate() {
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(
            (p.size(), p.pts, p.duration, p.pos),
            (size, pts, dur, pos),
            "pkt {i}"
        );
        assert_eq!(
            p.data(),
            &data[pos as usize..pos as usize + size],
            "pkt {i} data"
        );
    }
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

#[test]
fn oracle_loas_probe_tiers() {
    // One LOAS frame: sync 0x56e + 13-bit length.
    fn frame(payload: usize) -> Vec<u8> {
        let mut f = vec![0x56, 0xe0 | ((payload >> 8) as u8 & 0x1f), payload as u8];
        f.resize(3 + payload, 0);
        f
    }
    assert_eq!(LoasDemuxer::probe_bytes(b""), 0);
    assert_eq!(LoasDemuxer::probe_bytes(b"hello world"), 0);
    let one = frame(50);
    assert_eq!(LoasDemuxer::probe_bytes(&one), 0);
    let mut two = frame(50);
    two.extend_from_slice(&frame(30));
    assert_eq!(LoasDemuxer::probe_bytes(&two), 0);
    let mut three = frame(50);
    three.extend_from_slice(&frame(30));
    three.extend_from_slice(&frame(20));
    assert_eq!(LoasDemuxer::probe_bytes(&three), 51);
    // Chain away from the start: first_frames stays 0 -> EXTENSION/2.
    let mut prefixed = vec![0x4a, 0x55, 0x4e, 0x4b];
    prefixed.extend_from_slice(&three);
    assert_eq!(LoasDemuxer::probe_bytes(&prefixed), 25);
}

fn adts_payloads() -> Vec<Vec<u8>> {
    let data = load_hex("tests/fixtures/mono44.aac.hex");
    let mut d = AacDemuxer::new();
    let mut ctx = AVFormatContext::new("mono44.aac");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    let mut out = Vec::new();
    while let Ok(p) = d.read_packet(&mut ctx, &mut io) {
        out.push(p.data()[7..].to_vec()); // protection_absent == 1
    }
    out
}

fn new_latm_ctx(codec_id: i32, extradata: &[u8]) -> AVFormatContext {
    let mut mctx = AVFormatContext::new("out.latm");
    let st = mctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    st.codecpar.sample_rate = 44100;
    st.codecpar.ch_layout.nb_channels = 1;
    st.codecpar.extradata = extradata.to_vec();
    mctx
}

fn mux(interval: i32, expected: &str) {
    let mut mux = LatmMuxer::new();
    mux.set_smc_interval(interval);
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[0x12, 0x08]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    for payload in adts_payloads() {
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(&payload))
            .unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(
        out.into_bytes(),
        load_hex(expected),
        "smc interval {interval}"
    );
}

/// Raw AAC payloads + ASC: default `smc-interval` (20) reproduces the encoder's
/// LOAS stream byte for byte (only frames 0 and 20 carry a StreamMuxConfig).
#[test]
fn oracle_latm_mux_default_interval() {
    mux(20, "tests/latm/mono44.latm.hex");
}

#[test]
fn oracle_latm_mux_smc5() {
    mux(5, "tests/latm/smc5.latm.hex");
}

#[test]
fn oracle_latm_mux_smc1() {
    mux(1, "tests/latm/smc1.latm.hex");
}

/// Byte-aligned DSE payload (`data[0] == 0x81`): latmenc clears the alignment
/// flag and writes the rest unaligned. Reference: the mono44 payloads with the
/// first payload byte patched to 0x81, remuxed by ffmpeg 9.1 (`-c copy -f latm`).
#[test]
fn oracle_latm_mux_dse_conversion() {
    let mut payloads = adts_payloads();
    assert_ne!(payloads[0][0] & 0xe1, 0x81); // 0xde: not a DSE
    payloads[0][0] = 0x81;
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[0x12, 0x08]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    for payload in &payloads {
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(payload))
            .unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), load_hex("tests/latm/dse.latm.hex"));
}

/// codec AAC_LATM: `ff_raw_write_packet` passthrough of complete LOAS frames.
#[test]
fn oracle_latm_mux_passthrough() {
    let data = load_hex(MONO44.hex);
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC_LATM, &[]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    let mut d = LoasDemuxer::new();
    let mut dctx = AVFormatContext::new("in.latm");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut dctx, &mut io).unwrap();
    while let Ok(p) = d.read_packet(&mut dctx, &mut io) {
        mux.write_packet(&mut mctx, &mut out, &p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), data);
}

/// `AV_PKT_DATA_NEW_EXTRADATA` on the first packet sets up the header
/// mid-stream (latmenc.c latm_write_packet).
#[test]
fn oracle_latm_mux_new_extradata_side_data() {
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    for (i, payload) in adts_payloads().iter().enumerate() {
        let mut pkt = AVPacket::new(payload);
        if i == 0 {
            pkt.side_data
                .push((AV_PKT_DATA_NEW_EXTRADATA, vec![0x12, 0x08]));
        }
        mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), load_hex(MONO44.hex));
    assert_eq!(mctx.streams[0].codecpar.extradata, [0x12, 0x08]);
}

/// No extradata: a packet that already is a LOAS frame passes through.
#[test]
fn oracle_latm_mux_raw_loas_packet() {
    let data = load_hex(MONO44.hex);
    let first_len = MONO44.packets[0].0;
    let frame = &data[..first_len];
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    mux.write_packet(&mut mctx, &mut out, &AVPacket::new(frame))
        .unwrap();
    assert_eq!(out.into_bytes(), frame);
}

#[test]
fn latm_mux_errors() {
    // No extradata and no side data.
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    assert_eq!(
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(&[1, 2, 3]))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // Extradata larger than MAX_EXTRADATA_SIZE.
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[0u8; 1025]);
    assert_eq!(
        mux.write_header(&mut mctx, &mut out).unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // Packet larger than the 13-bit LATM length.
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &[0x12, 0x08]);
    mux.write_header(&mut mctx, &mut out).unwrap();
    assert_eq!(
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(&vec![0u8; 0x2000]))
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );

    // Unsupported codec: EINVAL.
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_MP3, &[]);
    assert_eq!(mux.write_header(&mut mctx, &mut out).unwrap_err(), -22);

    // MPEG-4 AOT > SBR (ER AAC ELD) is rejected by latm_decode_extradata.
    let mut bw = BitWriter::new();
    bw.put(5, 31); // escape
    bw.put(6, 39 - 32); // AOT_ER_AAC_ELD
    bw.put(4, 4); // 44.1 kHz
    bw.put(4, 1); // mono
    bw.flush();
    let asc = bw.into_bytes();
    let mut mux = LatmMuxer::new();
    let mut out = MemoryIo::new_writable();
    let mut mctx = new_latm_ctx(AV_CODEC_ID_AAC, &asc);
    assert_eq!(
        mux.write_header(&mut mctx, &mut out).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn latm_check_bitstream_inserts_adtstoasc() {
    let mux = LatmMuxer::new();
    let adts = load_hex("tests/fixtures/mono44.aac.hex");
    assert_eq!(
        mux.check_bitstream(AV_CODEC_ID_AAC, &AVPacket::new(&adts[..32])),
        Some("aac_adtstoasc")
    );
    assert_eq!(
        mux.check_bitstream(AV_CODEC_ID_AAC_LATM, &AVPacket::new(&adts[..32])),
        None
    );
    assert_eq!(
        mux.check_bitstream(AV_CODEC_ID_AAC, &AVPacket::new(&[0x21, 0x00, 0x00])),
        None
    );
}

/// Unit-level: the StreamMuxConfig parser extracts the ASC and the exact
/// GASpecificConfig-derived extradata length, and ignores `useSameStreamMux`
/// continuation frames.
#[test]
fn latm_stream_config_parse() {
    let data = load_hex(MONO44.hex);
    let first = &data[..MONO44.packets[0].0];
    let cfg = rustmpeg_formats_aac::latm_stream_config(&first[3..]).unwrap();
    assert_eq!(cfg.asc, [0x12, 0x08]);
    assert_eq!(cfg.object_type, 2);
    assert_eq!(cfg.chan_config, 1);
    assert_eq!(cfg.channels, 1);
    assert_eq!(cfg.sample_rate, 44100);
    assert_eq!(cfg.frame_length, 1024);
    // Second frame reuses the config: useSameStreamMux == 1.
    let second = &data[MONO44.packets[0].0..MONO44.packets[0].0 + MONO44.packets[1].0];
    assert_eq!(rustmpeg_formats_aac::latm_stream_config(&second[3..]), None);
}
