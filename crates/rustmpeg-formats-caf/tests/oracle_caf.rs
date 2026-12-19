//! Differential oracle tests against FFmpeg 9.1 (Gyan full build).
//! Fixtures were produced with:
//!   ffmpeg -f lavfi -i sine=... -c:a <codec> -f caf ...
//! and ffprobe stream/packet values are asserted below; each fixture is
//! then re-muxed with our muxer and compared byte-for-byte with the
//! oracle file.
//!
//! `alac.caf` additionally exercises the ALAC `kuki` cookie (old style,
//! `frmaalac` preamble + 36-byte ALAC header), the `pakt` chunk in both
//! directions (variable packet sizes) and the skip-samples side data on the
//! last packet (remainder 192). `adpcm_ms.caf` exercises the non-PCM mux
//! path (`codec_flags` 0, `samples_per_packet` formula,
//! `av_get_bits_per_sample` = 4) with four fixed-size packets.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_caf::caf::layout_masks;
use rustmpeg_formats_caf::{CafDemuxer, CafMuxer};
use rustmpeg_util::{
    AV_CHANNEL_ORDER_CUSTOM, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AV_NOPTS_VALUE,
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

struct Fixture {
    name: &'static str,
    path: &'static str,
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    bits: i32,
    block_align: i32,
    frame_size: i32,
    bit_rate: i64,
    nb_frames: i64,
    duration: i64,
    extradata: &'static [u8],
    /// (size, duration) for every packet in file order.
    packets: &'static [(usize, i64)],
    /// `AV_PKT_DATA_SKIP_SAMPLES` (priming, remainder) on the last packet.
    last_skip: Option<(u32, u32)>,
    metadata: &'static [(&'static str, &'static str)],
}

const ENCODER_TAG: (&str, &str) = ("encoder", "Lavf63.16.100");

/// ALAC magic cookie as reconstructed by the demuxer from the old-style
/// `frmaalac` kuki (36-byte `alac` atom payload).
const ALAC_EXTRADATA: &[u8] = &[
    0x00, 0x00, 0x00, 0x24, b'a', b'l', b'a', b'c', 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x10, 0x28, 0x0a, 0x0e, 0x01, 0x00, 0x00, 0x00, 0x00, 0x20, 0x04, 0x00, 0x01, 0xf4, 0x00,
    0x00, 0x00, 0x1f, 0x40,
];

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono16.caf",
        path: "tests/fixtures/mono16.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C, // lpcm LE
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 16,
        block_align: 2,
        frame_size: 0,
        bit_rate: 128000,
        nb_frames: 400,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(800, 400)],
        last_skip: None,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "stereo24le.caf",
        path: "tests/fixtures/stereo24le.caf",
        codec_id: AV_CODEC_ID_PCM_S24LE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 2,
        mask: layout_masks::STEREO,
        bits: 24,
        block_align: 6,
        frame_size: 0,
        bit_rate: 384000,
        nb_frames: 400,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(2400, 400)],
        last_skip: None,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "mono_f32be.caf",
        path: "tests/fixtures/mono_f32be.caf",
        codec_id: AV_CODEC_ID_PCM_F32BE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 32,
        block_align: 4,
        frame_size: 0,
        bit_rate: 256000,
        nb_frames: 400,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(1600, 400)],
        last_skip: None,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "multi51.caf",
        path: "tests/fixtures/multi51.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 6,
        mask: layout_masks::FIVE_POINT_ONE,
        bits: 16,
        block_align: 12,
        frame_size: 0,
        bit_rate: 768000,
        nb_frames: 160,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(1920, 160)],
        last_skip: None,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "mono_s8.caf",
        path: "tests/fixtures/mono_s8.caf",
        codec_id: AV_CODEC_ID_PCM_S8,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 8,
        block_align: 1,
        frame_size: 0,
        bit_rate: 64000,
        nb_frames: 400,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(400, 400)],
        last_skip: None,
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "meta.caf",
        path: "tests/fixtures/meta.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C,
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 16,
        block_align: 2,
        frame_size: 0,
        bit_rate: 128000,
        nb_frames: 160,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(320, 160)],
        last_skip: None,
        metadata: &[("title", "Hello"), ENCODER_TAG],
    },
    Fixture {
        name: "alac.caf",
        path: "tests/fixtures/alac.caf",
        codec_id: AV_CODEC_ID_ALAC,
        codec_tag: 0x63616C61, // 'alac'
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 0,
        block_align: 0,
        frame_size: 4096,
        bit_rate: 0,
        nb_frames: 8192, // 8000 valid + 192 remainder
        duration: 8000,
        extradata: ALAC_EXTRADATA,
        packets: &[(3280, 4096), (2794, 3904)],
        last_skip: Some((0, 192)),
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        name: "adpcm_ms.caf",
        path: "tests/fixtures/adpcm_ms.caf",
        codec_id: AV_CODEC_ID_ADPCM_MS,
        codec_tag: 0x0200736D, // 'ms' 0 2
        sample_rate: 8000,
        channels: 1,
        mask: layout_masks::MONO,
        bits: 4,
        block_align: 1024,
        frame_size: 2036,
        bit_rate: 32188,
        nb_frames: 8144,
        duration: 8000,
        extradata: &[],
        packets: &[(1024, 2036), (1024, 2036), (1024, 2036), (1024, 1892)],
        last_skip: Some((0, 144)),
        metadata: &[ENCODER_TAG],
    },
    Fixture {
        // 4.0 = FL+FR+FC+BC: layout tag 115/4 on both sides.
        name: "four_zero.caf",
        path: "tests/fixtures/four_zero.caf",
        codec_id: AV_CODEC_ID_PCM_S16BE,
        codec_tag: 0x6D63706C, // lpcm
        sample_rate: 8000,
        channels: 4,
        mask: layout_masks::FOUR_POINT_ZERO,
        bits: 16,
        block_align: 8,
        frame_size: 0,
        bit_rate: 512000,
        nb_frames: 400,
        duration: rustmpeg_util::AV_NOPTS_VALUE,
        extradata: &[],
        packets: &[(3200, 400)],
        last_skip: None,
        metadata: &[ENCODER_TAG],
    },
];

fn check_fixture(f: &Fixture) {
    let data = std::fs::read(f.path).unwrap_or_else(|e| panic!("{}: {e}", f.path));
    assert_eq!(CafDemuxer::probe_bytes(&data), 100, "{} probe", f.name);

    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    assert_eq!(ctx.streams.len(), 1);
    {
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
        assert_eq!(st.codecpar.codec_tag, f.codec_tag, "{} tag", f.name);
        assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, f.channels,
            "{} ch",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, f.mask, "{} mask", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
        assert_eq!(st.codecpar.block_align, f.block_align, "{} ba", f.name);
        assert_eq!(
            st.codecpar.frame_size, f.frame_size,
            "{} frame size",
            f.name
        );
        assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
        assert_eq!(st.nb_frames, f.nb_frames, "{} nb_frames", f.name);
        assert_eq!(st.duration, f.duration, "{} duration", f.name);
        assert_eq!(
            st.time_base,
            AVRational::new(1, f.sample_rate),
            "{} tb",
            f.name
        );
        assert_eq!(st.codecpar.extradata, f.extradata, "{} extradata", f.name);
        assert!(st.metadata.is_empty(), "{} stream metadata", f.name);
    }
    let expected_md: Vec<rustmpeg_util::AVDictionaryEntry> = f
        .metadata
        .iter()
        .map(|(k, v)| rustmpeg_util::AVDictionaryEntry {
            key: (*k).to_string(),
            value: Some((*v).to_string()),
        })
        .collect();
    let md = ctx
        .metadata
        .as_ref()
        .unwrap_or_else(|| panic!("{} metadata", f.name));
    assert_eq!(md.entries(), expected_md.as_slice(), "{} metadata", f.name);

    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{} eof", f.name);
                break;
            }
        }
    }
    assert_eq!(pkts.len(), f.packets.len(), "{} packet count", f.name);
    let mut pts = 0i64;
    for (i, (p, &(size, duration))) in pkts.iter().zip(f.packets.iter()).enumerate() {
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.duration, duration, "{} pkt {i} dur", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.stream_index, 0);
        if i + 1 == pkts.len() {
            match f.last_skip {
                Some((priming, remainder)) => {
                    let mut sd = vec![0u8; 10];
                    sd[0..4].copy_from_slice(&priming.to_le_bytes());
                    sd[4..8].copy_from_slice(&remainder.to_le_bytes());
                    assert_eq!(p.side_data, vec![(12, sd)], "{} last skip", f.name);
                }
                None => assert!(p.side_data.is_empty(), "{} pkt {i} side data", f.name),
            }
        } else {
            assert!(p.side_data.is_empty(), "{} pkt {i} side data", f.name);
        }
        pts += duration;
    }

    // Re-mux and require byte-identical output. `write_packet` maintains
    // st->nb_frames like mux.c, so the pakt trailer is self-contained.
    let audio = &ctx.streams[0];
    let mut mux = CafMuxer::new();
    let mut mctx = AVFormatContext::new("out.caf");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, audio.codecpar.codec_id);
        st.codecpar.sample_rate = audio.codecpar.sample_rate;
        st.codecpar.ch_layout = audio.codecpar.ch_layout;
        st.codecpar.block_align = audio.codecpar.block_align;
        st.codecpar.bits_per_coded_sample = audio.codecpar.bits_per_coded_sample;
        st.codecpar.frame_size = audio.codecpar.frame_size;
        st.codecpar.initial_padding = audio.codecpar.initial_padding;
        st.codecpar.extradata = audio.codecpar.extradata.clone();
    }
    mctx.metadata = ctx.metadata.clone();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &pkts {
        let mut pkt = AVPacket::new(p.data());
        pkt.duration = p.duration;
        mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    mux.patch_data_size(&mut bytes);
    if bytes != data {
        let diff_at = bytes
            .iter()
            .zip(data.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(bytes.len().min(data.len()));
        panic!(
            "{} mux mismatch: len {} vs {}, diff at {}: ours {:02x?} oracle {:02x?}",
            f.name,
            bytes.len(),
            data.len(),
            diff_at,
            &bytes[diff_at.saturating_sub(8)..(diff_at + 8).min(bytes.len())],
            &data[diff_at.saturating_sub(8)..(diff_at + 8).min(data.len())]
        );
    }
}

#[test]
fn oracle_mono16() {
    check_fixture(&FIXTURES[0]);
}

#[test]
fn oracle_stereo24le() {
    check_fixture(&FIXTURES[1]);
}

#[test]
fn oracle_mono_f32be() {
    check_fixture(&FIXTURES[2]);
}

#[test]
fn oracle_multi51_chan() {
    check_fixture(&FIXTURES[3]);
}

#[test]
fn oracle_mono_s8() {
    check_fixture(&FIXTURES[4]);
}

#[test]
fn oracle_metadata_info() {
    check_fixture(&FIXTURES[5]);
}

#[test]
fn oracle_alac_kuki_pakt() {
    check_fixture(&FIXTURES[6]);
}

#[test]
fn oracle_adpcm_ms() {
    check_fixture(&FIXTURES[7]);
}

#[test]
fn oracle_four_zero() {
    check_fixture(&FIXTURES[8]);
}

/// Layout tag 126/8 (`MPEG_7_1_A`) has a non-canonical channel order
/// (FL,FR,FC,LFE,SL,SR,FLC,FRC), so the layout stays CUSTOM and the mask is
/// empty. ffprobe 9.1 prints
/// "8 channels (FL+FR+FC+LFE+SL+SR+FLC+FRC)" for this fixture.
#[test]
fn oracle_chan_tag_seven_one_wide() {
    let data = std::fs::read("tests/fixtures/seven_one_wide.caf").unwrap();
    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("seven_one_wide.caf");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].codecpar.ch_layout,
        ChannelLayout {
            mask: 0,
            nb_channels: 8
        }
    );
    let l = d.state().chan_layout.as_ref().unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_CUSTOM);
    let ids: Vec<i32> = l.map.iter().map(|c| c.id).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 9, 10, 6, 7]);
}

/// AAC-in-CAF `kuki` esds cookie. ffmpeg's CAF muxer refuses AAC
/// (`AVERROR_PATCHWELCOME` in cafenc.c), so the container is assembled around
/// the genuine esds atom content that ffmpeg 9.1 writes when muxing AAC into
/// an m4a. The `desc` chunk deliberately disagrees with the cookie
/// (8000 Hz, mono, variable frames) so the esds-derived overrides are
/// observable.
///
/// Oracle (ffprobe 9.1 on this exact file):
///   codec_name=aac profile=LC sample_rate=44100 channels=2
///   channel_layout=stereo codec_tag=0x20636161 initial_padding=0
///   time_base=1/44100 duration_ts=10240 nb_frames=10240
///   nb_read_packets=10 extradata_size=5
///   packets: 10, sizes 148 89 126 92 100 105 113 121 256 246,
///   pts 0 1024 ... 9216, duration 1024, pos 195 343 432 558 650 750 855
///   968 1089 1345.
///
/// `channel_layout=stereo`, `profile=LC` and `seek_preroll=1024` are set by
/// `avformat_find_stream_info`/the AAC decoder, not by the demuxer: the raw
/// demuxer state (asserted below) is `mask=0, nb_channels=2`.
#[test]
fn oracle_aac_esds_kuki() {
    let data = std::fs::read("tests/fixtures/aac_esds.caf").unwrap();
    assert_eq!(CafDemuxer::probe_bytes(&data), 100);

    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("aac_esds.caf");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(st.codecpar.codec_tag, 0x2063_6161); // 'aac '
    assert_eq!(st.codecpar.sample_rate, 44100); // desc says 8000
    assert_eq!(st.codecpar.ch_layout.nb_channels, 2); // desc says 1
    assert_eq!(st.codecpar.ch_layout.mask, 0); // AV_CHANNEL_ORDER_UNSPEC
    assert_eq!(st.codecpar.bits_per_coded_sample, 0);
    assert_eq!(st.codecpar.block_align, 0);
    assert_eq!(st.codecpar.frame_size, 1024); // from the AudioSpecificConfig
    assert_eq!(st.codecpar.bit_rate, 0); // data_size/duration ratio is 0
    assert_eq!(st.codecpar.initial_padding, 0);
    assert_eq!(st.codecpar.extradata, vec![0x12, 0x10, 0x56, 0xe5, 0x00]);
    assert_eq!(st.time_base, AVRational::new(1, 44100));
    assert_eq!(st.start_time, 0);
    assert_eq!(st.duration, 10240);
    assert_eq!(st.nb_frames, 10240);

    const SIZES: [usize; 10] = [148, 89, 126, 92, 100, 105, 113, 121, 256, 246];
    const POS: [i64; 10] = [195, 343, 432, 558, 650, 750, 855, 968, 1089, 1345];
    for (i, (&size, &pos)) in SIZES.iter().zip(POS.iter()).enumerate() {
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), size, "packet {i} size");
        assert_eq!(p.pts, 1024 * i as i64, "packet {i} pts");
        assert_eq!(p.dts, 1024 * i as i64, "packet {i} dts");
        assert_eq!(p.duration, 1024, "packet {i} duration");
        assert_eq!(p.pos, pos, "packet {i} pos");
        assert_eq!(p.stream_index, 0);
    }
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// `AVIOContext` without a seek callback (pipe protocol), mirroring
/// `libavformat/aviobuf.c`: `avio_size()` is unknown, seeks are forward-only
/// (reading and discarding), and a backward seek fails with
/// `AVERROR(EPIPE)`.
struct PipeIo {
    inner: MemoryIo,
}

impl PipeIo {
    fn new(data: &[u8]) -> Self {
        Self {
            inner: MemoryIo::from_slice(data),
        }
    }
}

impl AvioRead for PipeIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.inner.avio_read(buf)
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.inner.avio_read_line(buf)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let pos = self.inner.avio_tell();
        let target = match whence & !0x20000 {
            0 => offset,
            1 => pos.checked_add(offset).ok_or(-22)?,
            0x10000 => return Err(-38), // AVSEEK_SIZE: no seek callback
            _ => return Err(-22),
        };
        if target < pos {
            return Err(-32); // AVERROR(EPIPE)
        }
        // Forward seek on a non-seekable AVIO: read and discard.
        let mut left = (target - pos) as usize;
        let mut tmp = [0u8; 1024];
        while left > 0 {
            let chunk = left.min(tmp.len());
            let n = self.inner.avio_read(&mut tmp[..chunk])?;
            if n == 0 {
                return Err(AVERROR_EOF);
            }
            left -= n;
        }
        Ok(target)
    }

    fn avio_tell(&mut self) -> i64 {
        self.inner.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        -38 // AVERROR(ENOSYS), like the pipe protocol
    }

    fn avio_eof(&self) -> bool {
        self.inner.avio_eof()
    }
}

/// `adpcm_ms.caf` over a pipe (non-seekable). ffprobe 9.1 on
/// `type adpcm_ms.caf | ffprobe -`:
///   duration=N/A, bit_rate=32188, nb_frames=8144,
///   every packet size 1024 / duration 2036.
/// The `pakt` chunk follows `data`, so on a pipe it is never read: the
/// last packet keeps its full 2036 frames and no skip-samples side data is
/// emitted (the seekable file has 1892 frames + remainder 144).
#[test]
fn oracle_nonseekable_adpcm_ms_pipe() {
    let data = std::fs::read("tests/fixtures/adpcm_ms.caf").unwrap();
    let mut d = CafDemuxer::new();
    assert!(d.seekable());
    d.set_seekable(false);
    assert!(!d.seekable());
    let mut ctx = AVFormatContext::new("adpcm_ms.caf");
    let mut io = PipeIo::new(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].duration, AV_NOPTS_VALUE);
    assert_eq!(ctx.streams[0].nb_frames, 8144);
    assert_eq!(ctx.streams[0].codecpar.bit_rate, 32188);

    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(pkts.len(), 4);
    for p in &pkts {
        assert_eq!(p.data().len(), 1024);
        assert_eq!(p.duration, 2036);
        assert!(p.side_data.is_empty());
    }

    // Non-seekable output: no pakt and the data size stays -1. The embedded
    // oracle is `ffmpeg -i adpcm_ms.caf -c:a copy -f caf pipe:1`.
    let audio = &ctx.streams[0];
    let mut mux = CafMuxer::new();
    assert!(mux.seekable());
    mux.set_seekable(false);
    assert!(!mux.seekable());
    let mut mctx = AVFormatContext::new("out.caf");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, audio.codecpar.codec_id);
        st.codecpar.sample_rate = audio.codecpar.sample_rate;
        st.codecpar.ch_layout = audio.codecpar.ch_layout;
        st.codecpar.block_align = audio.codecpar.block_align;
        st.codecpar.bits_per_coded_sample = audio.codecpar.bits_per_coded_sample;
        st.codecpar.frame_size = audio.codecpar.frame_size;
        st.codecpar.initial_padding = audio.codecpar.initial_padding;
        st.codecpar.extradata = audio.codecpar.extradata.clone();
    }
    mctx.metadata = ctx.metadata.clone();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &pkts {
        let mut pkt = AVPacket::new(p.data());
        pkt.duration = p.duration;
        mux.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let mut bytes = out.into_bytes();
    // caf_write_trailer only patches on seekable output.
    mux.patch_data_size(&mut bytes);
    let oracle = std::fs::read("tests/fixtures/adpcm_ms_pipe.caf").unwrap();
    assert_eq!(bytes, oracle, "non-seekable mux mismatch");
}

/// `alac.caf` over a pipe: the packet table follows `data`, so a
/// non-seekable demuxer never reads it and fails in the "Missing packet
/// table" branch, exactly like `ffprobe -` on the same pipe.
#[test]
fn oracle_nonseekable_alac_missing_pakt() {
    let data = std::fs::read("tests/fixtures/alac.caf").unwrap();
    let mut d = CafDemuxer::new();
    d.set_seekable(false);
    let mut ctx = AVFormatContext::new("alac.caf");
    let mut io = PipeIo::new(&data);
    assert_eq!(
        d.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

/// `chan` channel descriptions (`kCAFChannelLayoutTag_UseChannelDescriptions`).
///
/// ffmpeg's CAF muxer never writes descriptions (`ff_mov_write_chan` only
/// emits layout tags or bitmaps), so the fixtures are handcrafted and
/// ffprobe 9.1 is the oracle.
#[test]
fn oracle_chan_descriptions() {
    // 2 descriptions [FL, FR] -> ffprobe channel_layout=stereo.
    let data = std::fs::read("tests/fixtures/chan_desc.caf").unwrap();
    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("chan_desc.caf");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].codecpar.ch_layout,
        ChannelLayout {
            mask: layout_masks::STEREO,
            nb_channels: 2
        }
    );
    let l = d.state().chan_layout.as_ref().unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_NATIVE);
    assert_eq!(l.mask, layout_masks::STEREO);

    // desc says 1 channel but 2 descriptions: ffprobe warns and caps ->
    // channel_layout="1 channels (FL)"; the second description is skipped
    // through the chunk size accounting.
    let data = std::fs::read("tests/fixtures/chan_desc_over.caf").unwrap();
    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("chan_desc_over.caf");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].codecpar.ch_layout,
        ChannelLayout {
            mask: 0x1,
            nb_channels: 1
        }
    );
    let l = d.state().chan_layout.as_ref().unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_NATIVE);
    assert_eq!(l.mask, 0x1);

    // Unknown channel label -> ffprobe channel_layout=unknown (UNSPEC).
    let data = std::fs::read("tests/fixtures/chan_desc_unknown.caf").unwrap();
    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("chan_desc_unknown.caf");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].codecpar.ch_layout,
        ChannelLayout {
            mask: 0,
            nb_channels: 1
        }
    );
    let l = d.state().chan_layout.as_ref().unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_UNSPEC);
    assert_eq!(l.nb_channels, 1);

    // 0 descriptions for 1 channel -> AVERROR_INVALIDDATA (ffprobe:
    // "got 0 channel descriptions when at least 1 were needed").
    let data = std::fs::read("tests/fixtures/chan_desc_zero.caf").unwrap();
    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("chan_desc_zero.caf");
    let mut io = MemoryIo::from_slice(&data);
    assert_eq!(
        d.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

/// `chan` layout tags against the complete `mov_ch_layout_map` (the earlier
/// port only knew the tags `ff_mov_write_chan` can emit). The fixtures are
/// handcrafted `desc` + `chan` + `data` files; ffprobe 9.1 prints:
///   chan_tag_aac6.caf      -> 6 channels (FC+FL+FR+SL+SR+BC)
///   chan_tag_ambisonic.caf -> 4 channels (AMBI0+AMBI3+AMBI1+AMBI2)
///   chan_tag_bitmap.caf    -> stereo
///   chan_tag_tmh.caf       -> 16 channels (FL+FR+FC+TFC+SDL+SDR+SL+SR+TFL+TFR+WL+WR+UNK+BC+LFE+LFE2)
///   chan_tag_smpte.caf     -> 8 channels (FL+FR+FC+LFE+SL+SR+DL+DR)
#[test]
fn oracle_chan_layout_tags() {
    fn read(name: &str) -> (ChannelLayout, Option<rustmpeg_util::AVChannelLayout>) {
        let data = std::fs::read(format!("tests/fixtures/{name}")).unwrap();
        let mut d = CafDemuxer::new();
        let mut ctx = AVFormatContext::new(name);
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let par = ctx.streams[0].codecpar.ch_layout;
        let full = d.state().chan_layout.clone();
        (par, full)
    }

    let (par, full) = read("chan_tag_aac6.caf");
    assert_eq!(
        par,
        ChannelLayout {
            mask: 0,
            nb_channels: 6
        }
    );
    let l = full.unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_CUSTOM);
    let ids: Vec<i32> = l.map.iter().map(|c| c.id).collect();
    assert_eq!(ids, vec![2, 0, 1, 9, 10, 8]);

    let (par, full) = read("chan_tag_ambisonic.caf");
    assert_eq!(
        par,
        ChannelLayout {
            mask: 0,
            nb_channels: 4
        }
    );
    let l = full.unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_CUSTOM);
    let ids: Vec<i32> = l.map.iter().map(|c| c.id).collect();
    assert_eq!(ids, vec![1024, 1027, 1025, 1026]);

    // A bitmap sets the codecpar layout directly; no full layout is kept.
    let (par, full) = read("chan_tag_bitmap.caf");
    assert_eq!(
        par,
        ChannelLayout {
            mask: layout_masks::STEREO,
            nb_channels: 2
        }
    );
    assert!(full.is_none());

    // AV_CHAN_NONE map entries become AV_CHAN_UNKNOWN.
    let (par, full) = read("chan_tag_tmh.caf");
    assert_eq!(
        par,
        ChannelLayout {
            mask: 0,
            nb_channels: 16
        }
    );
    let l = full.unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_CUSTOM);
    let ids: Vec<i32> = l.map.iter().map(|c| c.id).collect();
    assert_eq!(
        ids,
        vec![0, 1, 2, 13, 33, 34, 9, 10, 12, 14, 31, 32, 0x300, 8, 3, 35]
    );

    // Ascending channel ids retype to a native layout.
    let (par, full) = read("chan_tag_smpte.caf");
    assert_eq!(
        par,
        ChannelLayout {
            mask: 0x6000_060F,
            nb_channels: 8
        }
    );
    let l = full.unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_NATIVE);
    assert_eq!(l.mask, 0x6000_060F);
}

/// A non-canonical description order stays `AV_CHANNEL_ORDER_CUSTOM`, which
/// `AVCodecParameters.ch_layout` cannot hold (mask + count only). The full
/// layout is kept in the demuxer state; ffprobe prints
/// "2 channels (FR+FL)" for this fixture.
#[test]
fn oracle_chan_descriptions_custom_order() {
    let data = std::fs::read("tests/fixtures/chan_desc_custom.caf").unwrap();
    let mut d = CafDemuxer::new();
    let mut ctx = AVFormatContext::new("chan_desc_custom.caf");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    // The codecpar view keeps only the channel count.
    assert_eq!(
        ctx.streams[0].codecpar.ch_layout,
        ChannelLayout {
            mask: 0,
            nb_channels: 2
        }
    );
    let l = d.state().chan_layout.as_ref().unwrap();
    assert_eq!(l.order, AV_CHANNEL_ORDER_CUSTOM);
    assert_eq!(l.nb_channels, 2);
    let ids: Vec<i32> = l.map.iter().map(|c| c.id).collect();
    assert_eq!(ids, vec![1, 0]); // FR, FL
}
