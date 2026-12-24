//! Audit oracles for `libavformat/wavdec.c`, `wavenc.c`, `riffdec.c` and
//! `riffenc.c` (FFmpeg release/9.1) against this crate.
//!
//! Fixtures under `tests/audit/` are either real files written by the system
//! ffmpeg 9.1 (Gyan build) from a 0.05 s 440 Hz sine, or handcrafted headers
//! whose expected values are what ffprobe 9.1 reports for them:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.05 \
//!        -c:a <codec> [-ac N] -fflags +bitexact pcm_*.wav adpcm_*.wav gsm_ms.wav g723_1.wav
//! ffmpeg ... -rf64 auto   rf64_auto.wav
//! ffmpeg ... -c:a adpcm_ms -ac 2 -rf64 always rf64_adpcm_ms.wav
//! ffmpeg ... -write_peak on   peak_on.wav
//! ffmpeg ... -write_peak only peak_only.wav
//! ffmpeg ... -write_peak on -peak_format 1 -peak_ppv 1 -peak_block_size 100 peak_on8.wav
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.01 \
//!        -c:a pcm_s16le -fflags +bitexact -write_peak on   peak_on_80.wav
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.01 \
//!        -c:a pcm_s16le -fflags +bitexact -write_peak only peak_only_80.wav
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.032 \
//!        -c:a pcm_s16le -fflags +bitexact -write_peak on   peak_on_256.wav
//! ```
//!
//! `peak_on_80.wav` (80 samples, less than the 256-sample peak block size) has
//! no `levl` chunk at all, and `peak_only_80.wav` is just the 12-byte
//! `RIFF`/`WAVE` header: upstream only calls `peak_write_chunk()` when
//! `wav->peak_output` is non-NULL, and that buffer is allocated by the first
//! complete `peak_write_frame()` during packet writing. `peak_on_256.wav`
//! (exactly one peak block) checks that the chunk is written with no
//! trailing partial frame.
//!
//! The `h_*` files are handcrafted RIFF headers: `h_f16le` (S32LE extradata
//! 1), `h_f24le` (S24LE in 4-byte blocks), `h_xma1`, `h_heaac`
//! (HEAACWAVEFORMAT), `h_rhetorex` (bits 3), `h_mask_mismatch`
//! (WAVEFORMATEXTENSIBLE mask popcount != channels), `h_bad_byterate`
//! (nAvgBytesPerSec inconsistent), `h_adpcm_ms_4ch` (multichannel block
//! align), `h_g726`, `h_guid_ac3` (full GUID subformat), `h_rifx14` (RIFX
//! WAVEFORMAT), `h_rifx_ext` (RIFX WAVEFORMATEX -> PATCHWELCOME) and
//! `h_bw64` (`rf64_always.wav` with a BW64 magic).
//!
//! Expected stream values are ffprobe 9.1's (`-show_streams`), except where a
//! comment says the value is what wavdec.c computes before the generic layer
//! or a decoder changes what ffprobe displays.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_wav::mux::RF64_ALWAYS;
use rustmpeg_formats_wav::mux::RF64_AUTO;
use rustmpeg_formats_wav::{WavDemuxer, WavMuxer};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE, AVPacket, AVRational,
};

fn demux(bytes: &[u8]) -> (AVFormatContext, WavDemuxer, MemoryIo) {
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("fixture.wav");
    let mut io = MemoryIo::from_slice(bytes);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    (ctx, demux, io)
}

struct Expect {
    name: &'static str,
    bytes: &'static [u8],
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    mask: u64,
    block_align: i32,
    bits_per_coded_sample: i32,
    bit_rate: i64,
    duration: i64,
}

const EXPECT: &[Expect] = &[
    // --- real ffmpeg 9.1 output -------------------------------------------
    Expect {
        name: "pcm_s16_stereo.wav",
        bytes: include_bytes!("audit/pcm_s16_stereo.wav"),
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 2,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 16,
        bit_rate: 256000,
        duration: 400,
    },
    Expect {
        name: "pcm_s24_mono.wav",
        bytes: include_bytes!("audit/pcm_s24_mono.wav"),
        codec_id: AV_CODEC_ID_PCM_S24LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0x4,
        block_align: 3,
        bits_per_coded_sample: 24,
        bit_rate: 192000,
        duration: 400,
    },
    Expect {
        name: "pcm_s32_mono.wav",
        bytes: include_bytes!("audit/pcm_s32_mono.wav"),
        codec_id: AV_CODEC_ID_PCM_S32LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0x4,
        block_align: 4,
        bits_per_coded_sample: 32,
        bit_rate: 256000,
        duration: 400,
    },
    Expect {
        name: "pcm_f32_mono.wav",
        bytes: include_bytes!("audit/pcm_f32_mono.wav"),
        codec_id: AV_CODEC_ID_PCM_F32LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 32,
        bit_rate: 256000,
        duration: 400,
    },
    Expect {
        name: "pcm_f64_mono.wav",
        bytes: include_bytes!("audit/pcm_f64_mono.wav"),
        codec_id: AV_CODEC_ID_PCM_F64LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 8,
        bits_per_coded_sample: 64,
        bit_rate: 512000,
        duration: 400,
    },
    Expect {
        name: "pcm_u8_mono.wav",
        bytes: include_bytes!("audit/pcm_u8_mono.wav"),
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 1,
        bits_per_coded_sample: 8,
        bit_rate: 64000,
        duration: 400,
    },
    Expect {
        name: "pcm_s16_96k.wav",
        bytes: include_bytes!("audit/pcm_s16_96k.wav"),
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 96000,
        channels: 1,
        mask: 0x4,
        block_align: 2,
        bits_per_coded_sample: 16,
        bit_rate: 1536000,
        duration: 4800,
    },
    Expect {
        name: "pcm_s16_6ch.wav",
        bytes: include_bytes!("audit/pcm_s16_6ch.wav"),
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 48000,
        channels: 6,
        mask: 0x3F,
        block_align: 12,
        bits_per_coded_sample: 16,
        bit_rate: 4608000,
        duration: 2400,
    },
    Expect {
        name: "adpcm_ms.wav",
        bytes: include_bytes!("audit/adpcm_ms.wav"),
        codec_id: AV_CODEC_ID_ADPCM_MS,
        sample_rate: 8000,
        channels: 2,
        mask: 0,
        block_align: 1024,
        bits_per_coded_sample: 4,
        bit_rate: 64752,
        duration: 1024,
    },
    Expect {
        name: "adpcm_ima.wav",
        bytes: include_bytes!("audit/adpcm_ima.wav"),
        codec_id: AV_CODEC_ID_ADPCM_IMA_WAV,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 1024,
        bits_per_coded_sample: 4,
        bit_rate: 32104,
        duration: 2048,
    },
    Expect {
        name: "gsm_ms.wav",
        bytes: include_bytes!("audit/gsm_ms.wav"),
        codec_id: AV_CODEC_ID_GSM_MS,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 65,
        bits_per_coded_sample: 0,
        bit_rate: 13000,
        // wavdec.c rejects the fact count 400 ("wrong sample_count": 130*8/400
        // > 0+1) and GSM_MS has no bits_per_sample to recompute it; ffprobe
        // displays 640 from the decoder/parser, not from st->duration.
        duration: AV_NOPTS_VALUE,
    },
    Expect {
        name: "g723_1.wav",
        bytes: include_bytes!("audit/g723_1.wav"),
        codec_id: AV_CODEC_ID_G723_1,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 24,
        bits_per_coded_sample: 0,
        bit_rate: 6400,
        duration: 400,
    },
    // --- handcrafted headers ---------------------------------------------
    Expect {
        name: "h_f16le.wav",
        bytes: include_bytes!("audit/h_f16le.wav"),
        codec_id: AV_CODEC_ID_PCM_F16LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 16, // wavdec.c overwrites 32 with 16
        bit_rate: 256000,
        duration: 16,
    },
    Expect {
        name: "h_f24le.wav",
        bytes: include_bytes!("audit/h_f24le.wav"),
        codec_id: AV_CODEC_ID_PCM_F24LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 24,
        bit_rate: 256000,
        // sample_count is computed while the codec id is still PCM_S24LE:
        // 64*8/(1*24) = 21; only afterwards does wavdec.c switch to F24LE.
        duration: 21,
    },
    Expect {
        name: "h_xma1.wav",
        bytes: include_bytes!("audit/h_xma1.wav"),
        codec_id: AV_CODEC_ID_XMA1,
        sample_rate: 48000, // parsed from extradata[12..16]
        channels: 2,        // summed from extradata[8 + i*20 + 17]
        mask: 0,
        block_align: 2048, // wavdec.c post-processing
        bits_per_coded_sample: 16,
        bit_rate: 0,
        duration: AV_NOPTS_VALUE,
    },
    Expect {
        name: "h_heaac.wav",
        bytes: include_bytes!("audit/h_heaac.wav"),
        codec_id: AV_CODEC_ID_AAC_LATM,
        sample_rate: 0, // reset after parsing HEAACWAVEINFO
        channels: 0,
        mask: 0,
        block_align: 0,
        bits_per_coded_sample: 16,
        bit_rate: 0,
        duration: AV_NOPTS_VALUE,
    },
    Expect {
        name: "h_rhetorex.wav",
        bytes: include_bytes!("audit/h_rhetorex.wav"),
        codec_id: AV_CODEC_ID_ADPCM_RHETOREX,
        sample_rate: 6000, // 8000 * 3 / 4 for bits == 3
        channels: 1,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 3,
        bit_rate: 32000,
        duration: 128,
    },
    Expect {
        name: "h_mask_mismatch.wav",
        bytes: include_bytes!("audit/h_mask_mismatch.wav"),
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 2, // fmt channels wins; the mono mask is discarded
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 16,
        bit_rate: 256000,
        duration: 16,
    },
    Expect {
        name: "h_bad_byterate.wav",
        bytes: include_bytes!("audit/h_bad_byterate.wav"),
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 2,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 16,
        bit_rate: 256000, // compute_bitrate() override
        duration: 16,
    },
    Expect {
        name: "h_adpcm_ms_4ch.wav",
        bytes: include_bytes!("audit/h_adpcm_ms_4ch.wav"),
        codec_id: AV_CODEC_ID_ADPCM_MS,
        sample_rate: 8000,
        channels: 4,
        mask: 0,
        block_align: 2048, // 512 * channels for > 2 channels
        bits_per_coded_sample: 4,
        bit_rate: 134295,
        duration: 2048,
    },
    Expect {
        name: "h_g726.wav",
        bytes: include_bytes!("audit/h_g726.wav"),
        codec_id: AV_CODEC_ID_ADPCM_G726,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 4,
        bits_per_coded_sample: 4, // bit_rate / sample_rate
        bit_rate: 32000,
        duration: AV_NOPTS_VALUE,
    },
    Expect {
        name: "h_guid_ac3.wav",
        bytes: include_bytes!("audit/h_guid_ac3.wav"),
        codec_id: AV_CODEC_ID_AC3, // full-GUID table
        sample_rate: 48000,
        channels: 2,
        mask: 0,
        block_align: 1,
        bits_per_coded_sample: 16,
        bit_rate: 0,
        duration: AV_NOPTS_VALUE,
    },
    Expect {
        name: "h_rifx14.wav",
        bytes: include_bytes!("audit/h_rifx14.wav"),
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 2,
        bits_per_coded_sample: 8, // plain 14-byte WAVEFORMAT
        bit_rate: 128000,
        duration: 8,
    },
    Expect {
        name: "h_bw64.wav",
        bytes: include_bytes!("audit/h_bw64.wav"),
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 1,
        mask: 0,
        block_align: 2,
        bits_per_coded_sample: 16,
        bit_rate: 128000,
        duration: 64, // ds64 sample count
    },
];

#[test]
fn demux_matches_ffprobe() {
    for e in EXPECT {
        let (ctx, _, _) = demux(e.bytes);
        let st = &ctx.streams[0];
        let par = &st.codecpar;
        assert_eq!(par.codec_id, e.codec_id, "{} codec", e.name);
        assert_eq!(par.sample_rate, e.sample_rate, "{} sample_rate", e.name);
        assert_eq!(
            par.ch_layout.nb_channels, e.channels,
            "{} channels",
            e.name
        );
        assert_eq!(par.ch_layout.mask, e.mask, "{} channel mask", e.name);
        assert_eq!(par.block_align, e.block_align, "{} block_align", e.name);
        assert_eq!(
            par.bits_per_coded_sample, e.bits_per_coded_sample,
            "{} bits_per_coded_sample",
            e.name
        );
        assert_eq!(par.bit_rate, e.bit_rate, "{} bit_rate", e.name);
        assert_eq!(st.duration, e.duration, "{} duration", e.name);
        if e.sample_rate > 0 {
            assert_eq!(
                st.time_base,
                AVRational::new(1, e.sample_rate),
                "{} time_base",
                e.name
            );
        } else {
            // avpriv_set_pts_info() ignores the invalid 1/0 time base.
            assert_eq!(st.time_base, AVRational::new(0, 1), "{} time_base", e.name);
        }
    }
}

#[test]
fn rifx_waveformatex_is_patchwelcome() {
    // riffdec.c: WAVEFORMATEX for RIFX files -> AVERROR_PATCHWELCOME
    // ("Not yet implemented in FFmpeg, patches welcome" from ffprobe).
    let bytes = include_bytes!("audit/h_rifx_ext.wav");
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("rifx.wav");
    let mut io = MemoryIo::from_slice(bytes);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_PATCHWELCOME
    );
}

#[test]
fn adpcm_ms_4ch_packets_match_ffprobe() {
    // ffprobe: two 2048-byte packets with duration 1012 (MS ADPCM frame
    // duration for a 2048-byte block of 4 channels), pts 0 then 1012.
    let bytes = include_bytes!("audit/h_adpcm_ms_4ch.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    let mut got = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => got.push((p.size(), p.pts, p.duration, p.pos)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(
        got,
        vec![(2048, 0, 1012, 78), (2048, 1012, 1012, 2126)]
    );
}

/// Find `(payload_offset, size)` of the first top-level chunk with `tag`.
fn find_chunk(b: &[u8], tag: &[u8; 4]) -> Option<(usize, usize)> {
    let mut p = 12usize;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let size = u32::from_le_bytes([b[p + 4], b[p + 5], b[p + 6], b[p + 7]]) as usize;
        if id == tag {
            return Some((p + 8, size));
        }
        p += 8 + size + (size & 1);
    }
    None
}

/// Demux a real ffmpeg file, remux it with our header writer + trailer, and
/// return the bytes. The packet duration feeds the muxer's fact/ds64 sample
/// count: the oracle `fact` value, or the demuxed stream duration when the
/// fact is the RF64 `-1` placeholder.
fn remux(bytes: &[u8], rf64: i32) -> Vec<u8> {
    let (dctx, _, _) = demux(bytes);
    let par = dctx.streams[0].codecpar.clone();
    let tb = dctx.streams[0].time_base;
    let (data_off, data_size) = find_chunk(bytes, b"data").expect("data chunk");
    let data_end = if data_size == u32::MAX as usize {
        bytes.len()
    } else {
        data_off + data_size
    };
    let payload = &bytes[data_off..data_end];
    let fact = find_chunk(bytes, b"fact").map(|(o, _)| {
        i64::from(u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]))
    });
    // RF64 stores -1 (0xFFFFFFFF) in `fact`; the sample count lives in ds64.
    let fact = match fact {
        Some(v) if v == i64::from(u32::MAX) => find_chunk(bytes, b"ds64")
            .map(|(o, _)| {
                u64::from_le_bytes([
                    bytes[o + 16],
                    bytes[o + 17],
                    bytes[o + 18],
                    bytes[o + 19],
                    bytes[o + 20],
                    bytes[o + 21],
                    bytes[o + 22],
                    bytes[o + 23],
                ]) as i64
            })
            .or(Some(dctx.streams[0].duration))
            .filter(|d| *d != AV_NOPTS_VALUE),
        other => other,
    };

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = par.clone();
        st.time_base = tb;
    }
    let mut mux = WavMuxer::new();
    mux.set_rf64(rf64);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let mut pkt = AVPacket::new(payload);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = fact.unwrap_or(0);
    pkt.time_base = tb;
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");
    let mut out = io.into_bytes();
    mux.patch_trailer(&mut out, &par, tb).expect("patch_trailer");
    out
}

/// Byte-identical mux oracle: header (`ff_put_wav_header` + `ff_riff_write_info`
/// + fact) and trailer (`wav_write_trailer`) must reproduce the ffmpeg file.
#[test]
fn mux_is_byte_identical_to_ffmpeg() {
    let cases: &[(&str, &[u8], i32)] = &[
        ("pcm_s16_stereo.wav", include_bytes!("audit/pcm_s16_stereo.wav"), 0),
        ("pcm_s24_mono.wav", include_bytes!("audit/pcm_s24_mono.wav"), 0),
        ("pcm_s32_mono.wav", include_bytes!("audit/pcm_s32_mono.wav"), 0),
        ("pcm_f32_mono.wav", include_bytes!("audit/pcm_f32_mono.wav"), 0),
        ("pcm_f64_mono.wav", include_bytes!("audit/pcm_f64_mono.wav"), 0),
        ("pcm_u8_mono.wav", include_bytes!("audit/pcm_u8_mono.wav"), 0),
        ("pcm_s16_96k.wav", include_bytes!("audit/pcm_s16_96k.wav"), 0),
        ("pcm_s16_6ch.wav", include_bytes!("audit/pcm_s16_6ch.wav"), 0),
        ("adpcm_ms.wav", include_bytes!("audit/adpcm_ms.wav"), 0),
        ("adpcm_ima.wav", include_bytes!("audit/adpcm_ima.wav"), 0),
        ("gsm_ms.wav", include_bytes!("audit/gsm_ms.wav"), 0),
        ("g723_1.wav", include_bytes!("audit/g723_1.wav"), 0),
        ("rf64_auto.wav", include_bytes!("audit/rf64_auto.wav"), RF64_AUTO),
        (
            "rf64_adpcm_ms.wav",
            include_bytes!("audit/rf64_adpcm_ms.wav"),
            RF64_ALWAYS,
        ),
    ];
    for (name, oracle, rf64) in cases {
        let out = remux(oracle, *rf64);
        assert_eq!(
            out,
            *oracle,
            "{name}: muxed WAV is not byte-identical to ffmpeg 9.1"
        );
    }
}

/// Peak envelope chunk oracle: ffmpeg 9.1 `-write_peak` output, deterministic
/// because `-fflags +bitexact` zeroes the ASCII timestamp.
#[test]
fn mux_peak_byte_identical_to_ffmpeg() {
    use rustmpeg_formats_wav::mux::{
        PEAK_FORMAT_UINT8, PEAK_FORMAT_UINT16, PEAK_ON, PEAK_ONLY,
    };

    // (oracle, peak mode, format, ppv, block size)
    let cases: &[(&[u8], i32, i32, i32, i32)] = &[
        (
            include_bytes!("audit/peak_on.wav"),
            PEAK_ON,
            PEAK_FORMAT_UINT16,
            2,
            256,
        ),
        (
            include_bytes!("audit/peak_on8.wav"),
            PEAK_ON,
            PEAK_FORMAT_UINT8,
            1,
            100,
        ),
        (
            include_bytes!("audit/peak_only.wav"),
            PEAK_ONLY,
            PEAK_FORMAT_UINT16,
            2,
            256,
        ),
    ];
    // The peak-only file has no fmt/data; take the audio payload from
    // peak_on.wav (same 0.05 s sine).
    let peak_on = include_bytes!("audit/peak_on.wav");
    let (data_off, data_len) = find_chunk(peak_on, b"data").unwrap();
    let payload = &peak_on[data_off..data_off + data_len];

    for (oracle, mode, format, ppv, block) in cases {
        let mut ctx = AVFormatContext::new("out.wav");
        let par = if *mode == PEAK_ONLY {
            let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
                rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO,
                AV_CODEC_ID_PCM_S16LE,
            );
            par.codec_tag = 0x0001;
            par.sample_rate = 8000;
            par.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout {
                mask: 0,
                nb_channels: 1,
            };
            par.block_align = 2;
            par
        } else {
            let (dctx, _, _) = demux(oracle);
            dctx.streams[0].codecpar.clone()
        };
        let tb = AVRational::new(1, 8000);
        {
            let st = ctx.new_stream();
            st.codecpar = par.clone();
            st.time_base = tb;
        }
        ctx.flags |= rustmpeg_format_core::context::flags::BITEXACT;
        let mut mux = WavMuxer::new();
        mux.set_write_peak(*mode);
        mux.set_peak_format(*format);
        mux.set_peak_ppv(*ppv);
        mux.set_peak_block_size(*block);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).expect("write_header");
        let mut pkt = AVPacket::new(payload);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 400;
        pkt.time_base = tb;
        mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
        mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");
        let mut out = io.into_bytes();
        mux.patch_trailer(&mut out, &par, tb).expect("patch_trailer");
        assert_eq!(
            out, *oracle,
            "peak mode {mode}: muxed WAV is not byte-identical to ffmpeg 9.1"
        );
    }
}

/// Peak envelope layout edge cases: upstream `wav_write_trailer()` writes the
/// `levl` chunk only if `peak_output` was allocated (a complete peak frame
/// was collected during `wav_write_packet`). With fewer samples than
/// `peak_block_size`, `-write_peak on` emits no `levl` chunk and `-write_peak
/// only` emits only the 12-byte RIFF/WAVE header; both must match ffmpeg 9.1
/// byte for byte.
#[test]
fn mux_peak_incomplete_block_matches_ffmpeg() {
    use rustmpeg_formats_wav::mux::{PEAK_FORMAT_UINT16, PEAK_ON, PEAK_ONLY};

    let on_80 = include_bytes!("audit/peak_on_80.wav");
    let only_80 = include_bytes!("audit/peak_only_80.wav");
    let (data_off, data_len) = find_chunk(on_80, b"data").unwrap();
    let payload_80 = &on_80[data_off..data_off + data_len];
    let (dctx, _, _) = demux(on_80);
    let par = dctx.streams[0].codecpar.clone();
    let tb = AVRational::new(1, 8000);

    // PEAK_ON with 80 samples (< 256): no levl chunk; output is the regular
    // 44-byte header + 160-byte data payload.
    for (mode, oracle) in [
        (PEAK_ON, on_80.as_slice()),
        (PEAK_ONLY, only_80.as_slice()),
    ] {
        let mut ctx = AVFormatContext::new("out.wav");
        {
            let st = ctx.new_stream();
            st.codecpar = par.clone();
            st.time_base = tb;
        }
        ctx.flags |= rustmpeg_format_core::context::flags::BITEXACT;
        let mut mux = WavMuxer::new();
        mux.set_write_peak(mode);
        mux.set_peak_format(PEAK_FORMAT_UINT16);
        mux.set_peak_ppv(2);
        mux.set_peak_block_size(256);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).expect("write_header");
        let mut pkt = AVPacket::new(payload_80);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 80;
        pkt.time_base = tb;
        mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
        mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");
        let mut out = io.into_bytes();
        mux.patch_trailer(&mut out, &par, tb).expect("patch_trailer");
        assert!(
            !out.windows(4).any(|w| w == b"levl"),
            "peak mode {mode} with no complete peak block must not write levl"
        );
        assert_eq!(
            out, oracle,
            "peak mode {mode} with 80 samples is not byte-identical to ffmpeg 9.1"
        );
    }

    // Exactly one peak block (256 samples): levl is written with one frame.
    let oracle_256 = include_bytes!("audit/peak_on_256.wav");
    let (data_off, data_len) = find_chunk(oracle_256, b"data").unwrap();
    let payload_256 = &oracle_256[data_off..data_off + data_len];
    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = par.clone();
        st.time_base = tb;
    }
    ctx.flags |= rustmpeg_format_core::context::flags::BITEXACT;
    let mut mux = WavMuxer::new();
    mux.set_write_peak(PEAK_ON);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let mut pkt = AVPacket::new(payload_256);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 256;
    pkt.time_base = tb;
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");
    let mut out = io.into_bytes();
    mux.patch_trailer(&mut out, &par, tb).expect("patch_trailer");
    assert!(
        out.windows(4).any(|w| w == b"levl"),
        "one complete peak block must write levl"
    );
    assert_eq!(
        out, oracle_256,
        "peak_on_256.wav is not byte-identical to ffmpeg 9.1"
    );
}

/// `ff_pcm_read_seek()` oracle values: for `h_adpcm_ms_4ch` (block_align
/// 2048, byte rate 16786, time base 1/8000) a seek to sample 506 rounds up to
/// block 1 -> byte 2048 from the data start (pos 2126) and cur_dts 976.
#[test]
fn seek_matches_ff_pcm_read_seek_math() {
    let bytes = include_bytes!("audit/h_adpcm_ms_4ch.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    demux.read_seek(&mut ctx, &mut io, 506, false).unwrap();
    assert_eq!(io.avio_tell(), 78 + 2048);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p.pts, p.duration), (976, 1012));

    // Backwards by bytes: block-aligned from the data start.
    demux.read_seek(&mut ctx, &mut io, 2049, true).unwrap();
    assert_eq!(io.avio_tell(), 78 + 2048);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p.pts, p.duration), (1, 1012));
}
