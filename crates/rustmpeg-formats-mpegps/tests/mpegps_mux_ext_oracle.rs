//! Extension oracle tests for the MPEG-PS crate: DTS elementary parsing +
//! DTS muxing, VCD zero-padding sectors, MLP/TrueHD rejection and PES
//! extension headers.
//!
//! Fixtures under `tests/fixtures/` were produced with the system FFmpeg 9.1:
//!
//! ```text
//! # DTS source (experimental DCA encoder), then a fixed point remux:
//! ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=0.2 \
//!        -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.2 \
//!        -c:v mpeg2video -b:v 200k -c:a dca -strict -2 -b:a 192k \
//!        -f vob src_dts.vob
//! ffmpeg -copyts -avoid_negative_ts disabled -i src_dts.vob -c copy -map 0 \
//!        -muxrate 1000000 -preload 0 -max_delay 0 -f vob \
//!        oracle_mux_dts.vob
//! # re-muxing oracle_mux_dts.vob with the same command reproduces it
//! # byte for byte (verified: SHA-256 620AE4117E31DF1D63B626F9040777CA58AEA694EA021971EA70F730148B887D).
//!
//! # VCD with real zero padding sectors (low bitrate stream, constant
//! # 2324 * 75 bytes/s padding):
//! ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=0.2 \
//!        -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 \
//!        -c:v mpeg1video -b:v 300k -maxrate 300k -bufsize 327680 \
//!        -c:a mp2 -b:a 64k \
//!        -muxpreload 0 -muxdelay 0 -muxrate 1000000 -preload 0 \
//!        -max_delay 0 -avoid_negative_ts disabled -f vcd \
//!        oracle_mux_vcd_padding.mpg
//!
//! # MLP / TrueHD inputs used to check the muxer's PATCHWELCOME paths:
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.1 \
//!        -c:a mlp -strict -2 -f mlp oracle_mlp.mlp
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.1 \
//!        -c:a truehd -strict -2 -f truehd oracle_truehd.thd
//! ```
//!
//! `oracle_mux_vcd_padding.mpg` is a direct encoder -> VCD mux output: its
//! MPEG-1 video sequence header advertises a 300 kbit/s maximum rate and its
//! MPEG-2 audio frames are 64 kbit/s, and the encoder attached CPB
//! properties (max bitrate 300000, buffer size 327680) to the video stream.
//! The test reconstructs that exact muxer input (setting the codec bit rates
//! and CPB properties by hand, since this core's `AVCodecParameters` has no
//! `coded_side_data`) and requires byte-identical output, including the five
//! all-zero padding sectors.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_format_core::format::media_type as mt;
use rustmpeg_formats_mpegps::{CpbProperties, MpegPsDemuxer, MpegPsMuxKind, MpegPsMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_PATCHWELCOME, AVPacket};

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn is_oracle_binary(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    match Command::new(candidate).arg("-version").output() {
        Ok(o) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            o.status.success()
                && text.contains("version")
                && text.contains("FFmpeg developers")
                && !text.contains("rustmpeg")
        }
        Err(_) => false,
    }
}

/// The system ffmpeg 9.1 oracle binary.
fn oracle_ffmpeg() -> PathBuf {
    let exe = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(exe));
        }
        if p.is_file() {
            candidates.push(p);
        }
    }
    if let Ok(paths) = std::env::var("PATH") {
        for dir in paths.split(';') {
            if !dir.is_empty() {
                candidates.push(Path::new(dir).join(exe));
            }
        }
    }
    for c in &candidates {
        if is_oracle_binary(c) {
            return c.clone();
        }
    }
    panic!("no ffmpeg 9.1 oracle binary found");
}

/// The system ffprobe 9.1 oracle binary (same directory as ffmpeg).
fn oracle_ffprobe() -> PathBuf {
    let ffmpeg = oracle_ffmpeg();
    let exe = if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };
    let p = ffmpeg.with_file_name(exe);
    assert!(
        p.exists(),
        "missing oracle ffprobe next to {}",
        ffmpeg.display()
    );
    p
}

/// Demux a fixture with the default parser pipeline, returning context and
/// packets.
fn demux_all_parsed(data: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MpegPsDemuxer::new();
    let mut ctx = AVFormatContext::new("test.mpg");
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
    (ctx, pkts)
}

/// Mirror ffmpeg CLI stream selection without `-copy_unknown`.
fn drop_unknown_streams(ctx: &mut AVFormatContext, pkts: &mut Vec<AVPacket>) {
    let keep: Vec<usize> = (0..ctx.streams.len())
        .filter(|&i| {
            let t = ctx.streams[i].codecpar.codec_type;
            t == mt::VIDEO || t == mt::AUDIO || t == mt::SUBTITLE
        })
        .collect();
    if keep.len() == ctx.streams.len() {
        return;
    }
    let mut remap = vec![usize::MAX; ctx.streams.len()];
    for (new, &old) in keep.iter().enumerate() {
        remap[old] = new;
    }
    ctx.streams = keep.iter().map(|&i| ctx.streams[i].clone()).collect();
    pkts.retain(|p| remap[p.stream_index as usize] != usize::MAX);
    for p in pkts.iter_mut() {
        p.stream_index = remap[p.stream_index as usize] as i32;
    }
}

/// DTS-ordered interleaver emulation (`libavformat/mux.c`,
/// `ff_interleave_packet_per_dts`).
fn interleave(streams: usize, pkts: Vec<AVPacket>) -> Vec<AVPacket> {
    fn before(existing: &AVPacket, new: &AVPacket) -> bool {
        let tb = rustmpeg_util::AVRational::new(1, 90000);
        let comp = rustmpeg_util::av_compare_ts(existing.dts, tb, new.dts, tb);
        if comp == 0 {
            return new.stream_index < existing.stream_index;
        }
        comp > 0
    }
    let mut buffer: Vec<AVPacket> = Vec::new();
    let mut out = Vec::new();
    for pkt in pkts {
        let pos = buffer
            .iter()
            .position(|e| before(e, &pkt))
            .unwrap_or(buffer.len());
        buffer.insert(pos, pkt);
        loop {
            let mut present = vec![false; streams];
            for p in &buffer {
                present[p.stream_index as usize] = true;
            }
            if buffer.is_empty() || !present.iter().all(|&b| b) {
                break;
            }
            out.push(buffer.remove(0));
        }
    }
    out.append(&mut buffer);
    out
}

fn mux_packets(
    ctx: &AVFormatContext,
    pkts: &[AVPacket],
    kind: MpegPsMuxKind,
    configure: impl Fn(&mut MpegPsMuxer),
) -> Vec<u8> {
    let mut mux = MpegPsMuxer::with_kind(kind);
    configure(&mut mux);
    let mut octx = AVFormatContext::new("out.mpg");
    octx.streams = ctx.streams.clone();
    let mut io = MemoryIo::new_writable();
    OutputFormat::write_header(&mut mux, &mut octx, &mut io).expect("write_header");
    for p in pkts {
        OutputFormat::write_packet(&mut mux, &mut octx, &mut io, p).expect("write_packet");
    }
    OutputFormat::write_trailer(&mut mux, &mut octx, &mut io).expect("write_trailer");
    let _ = io.avio_flush();
    io.into_bytes()
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn diff_report(ours: &[u8], reference: &[u8], pack_size: usize) -> String {
    let n = ours.len().min(reference.len());
    let first = (0..n).find(|&i| ours[i] != reference[i]);
    let mut s = format!(
        "ours {} bytes, reference {} bytes, first diff {:?}\n",
        ours.len(),
        reference.len(),
        first
    );
    if let Some(first) = first {
        let pack = first / pack_size;
        let lo = pack * pack_size;
        let hi = (lo + pack_size).min(n);
        s.push_str(&format!(
            "pack {pack}: ours     {}\n",
            hex(&ours[lo..hi.min(ours.len())])
        ));
        s.push_str(&format!(
            "pack {pack}: reference {}\n",
            hex(&reference[lo..hi])
        ));
    }
    s
}

fn assert_bytes_identical(name: &str, ours: &[u8], reference: &[u8]) {
    assert_eq!(
        ours.len(),
        reference.len(),
        "{name}: length differs\n{}",
        diff_report(ours, reference, 2048)
    );
    assert!(
        ours == reference,
        "{name}: not byte-identical\n{}",
        diff_report(ours, reference, 2048)
    );
}

fn configure_common(m: &mut MpegPsMuxer) {
    m.set_mux_rate(1_000_000);
    m.set_preload(0);
    m.set_max_delay(0);
    m.set_avoid_negative_ts(false);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    pos: Option<i64>,
    key: bool,
}

fn oracle_packets(path: &Path) -> Vec<PktRec> {
    let out = Command::new(oracle_ffprobe())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parse_i64 = |s: &str| -> Option<i64> {
        if s == "N/A" || s.is_empty() {
            None
        } else {
            s.parse().ok()
        }
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            assert!(f.len() >= 6, "unexpected ffprobe csv line: {l}");
            PktRec {
                stream: f[0].parse().unwrap(),
                pts: parse_i64(f[1]),
                dts: parse_i64(f[2]),
                size: f[3].parse().unwrap(),
                pos: parse_i64(f[4]),
                key: f[5].starts_with('K'),
            }
        })
        .collect()
}

fn rec_of(p: &AVPacket) -> PktRec {
    PktRec {
        stream: p.stream_index,
        pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
        dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
        size: p.size(),
        pos: (p.pos >= 0).then_some(p.pos),
        key: p.flags & rustmpeg_util::pkt_flag::KEY != 0,
    }
}

/// All-zero `packet_size` (2048) sectors written by `put_vcd_padding_sector`.
fn zero_sectors(data: &[u8], sector_size: usize) -> Vec<usize> {
    let zeros = vec![0u8; sector_size];
    (0..data.len() / sector_size)
        .filter(|&i| data[i * sector_size..(i + 1) * sector_size] == zeros[..])
        .collect()
}

/// Every PES packet of a stream, returning the raw bytes starting at the
/// `00 00 01 <startcode>` prefix.
fn first_pes_payload_prefix(data: &[u8], startcode: u8) -> Vec<u8> {
    let prefix = [0x00, 0x00, 0x01, startcode];
    let pos = data
        .windows(4)
        .position(|w| w == prefix)
        .unwrap_or_else(|| panic!("no PES for startcode 0x{startcode:02x}"));
    data[pos..(pos + 32).min(data.len())].to_vec()
}

// ---------------------------------------------------------------------------
// DTS parser
// ---------------------------------------------------------------------------

#[test]
fn dts_parsed_packets_match_oracle() {
    let name = "oracle_mux_dts.vob";
    let data = fixture(name);
    let (ctx, pkts) = demux_all_parsed(&data);

    assert_eq!(ctx.streams.len(), 2);
    let dts_stream = &ctx.streams[1];
    assert_eq!(dts_stream.id, 0x88);
    assert_eq!(dts_stream.codecpar.codec_id, AV_CODEC_ID_DTS);
    assert_eq!(dts_stream.codecpar.codec_type, mt::AUDIO);
    assert_eq!(dts_stream.codecpar.sample_rate, 48000);
    assert_eq!(
        dts_stream.codecpar.ch_layout,
        ChannelLayout::from_mask(0x4),
        "mono DTS layout"
    );

    let ours: Vec<PktRec> = pkts.iter().map(rec_of).collect();
    let oracle = oracle_packets(&Path::new("tests/fixtures").join(name));
    assert_eq!(
        ours.len(),
        oracle.len(),
        "DTS parsed packet count: ours {} vs oracle {}",
        ours.len(),
        oracle.len()
    );
    for (i, (a, b)) in ours.iter().zip(oracle.iter()).enumerate() {
        assert_eq!(a, b, "DTS parsed packet {i}");
    }

    // Every audio packet is exactly one DCA core frame and the DCA parser's
    // duration is exposed in the packet time base (1/90000): 512 samples at
    // 48 kHz = 960 ticks.
    let audio: Vec<&AVPacket> = pkts.iter().filter(|p| p.stream_index == 1).collect();
    assert_eq!(audio.len(), 19);
    for (i, p) in audio.iter().enumerate() {
        assert_eq!(p.size(), 256, "audio frame {i} size");
        assert_eq!(&p.data()[..4], &[0x7f, 0xfe, 0x80, 0x01]);
        assert_eq!(p.duration, 960, "audio frame {i} duration");
        assert_eq!(
            p.flags & rustmpeg_util::pkt_flag::KEY,
            rustmpeg_util::pkt_flag::KEY
        );
    }
}

// ---------------------------------------------------------------------------
// DTS muxing
// ---------------------------------------------------------------------------

#[test]
fn mux_remux_dts_vob_byte_identical() {
    let name = "oracle_mux_dts.vob";
    let reference = fixture(name);
    let (mut ctx, mut pkts) = demux_all_parsed(&reference);
    assert!(!pkts.is_empty());
    drop_unknown_streams(&mut ctx, &mut pkts);
    let pkts = interleave(ctx.streams.len(), pkts);

    let ours = mux_packets(&ctx, &pkts, MpegPsMuxKind::Vob, |m| {
        configure_common(m);
        // The MPEG-2 sequence header's VBV size (12 * 1024 total
        // buffer -> 49152 bytes of CPB buffer size).
        m.set_cpb_properties(
            0,
            Some(CpbProperties {
                max_bitrate: 0,
                buffer_size: 49_152,
            }),
        );
    });

    assert_bytes_identical(name, &ours, &reference);

    // PES extension path: the first PES of the video stream carries
    // PES_extension_flag (0x01), extension flags 0x10 and the video P-STD
    // buffer size 0x6000 | 12288/1024 = 0x600c.
    let video = first_pes_payload_prefix(&ours, 0xe0);
    assert_eq!(&video[6..8], &[0x80, 0xc1], "video PES flags");
    assert_eq!(&video[19..22], &[0x10, 0x60, 0x0c], "video PES extension");

    // DTS private stream (0x88): first PES extension uses 0x6004 because
    // the private stream id is not in the MPEG-audio range (id & 0xe0 !=
    // 0xc0), followed by substream id 0x88, nb_frames=8 and size 0x0001.
    let dts = first_pes_payload_prefix(&ours, 0xbd);
    assert_eq!(&dts[14..17], &[0x10, 0x60, 0x04], "DTS PES extension");
    assert!(
        dts.windows(4).any(|w| w == [0x88, 0x08, 0x00, 0x01]),
        "DTS substream header missing in {}",
        hex(&dts)
    );
}

// ---------------------------------------------------------------------------
// VCD padding sectors
// ---------------------------------------------------------------------------

#[test]
fn mux_remux_vcd_padding_byte_identical() {
    let name = "oracle_mux_vcd_padding.mpg";
    let reference = fixture(name);
    let (mut ctx, mut pkts) = demux_all_parsed(&reference);
    assert!(!pkts.is_empty());
    drop_unknown_streams(&mut ctx, &mut pkts);

    // The encoder's muxer input: video max bitrate / CPB buffer size and
    // the MP2 frame bitrate, which drive the VCD padding bitrate formula
    // (mpeg_mux_init: vcd_padding_bitrate_num).
    ctx.streams[0].codecpar.bit_rate = 300_000;
    ctx.streams[1].codecpar.bit_rate = 64_000;

    let pkts = interleave(ctx.streams.len(), pkts);
    let ours = mux_packets(&ctx, &pkts, MpegPsMuxKind::Vcd, |m| {
        configure_common(m);
        m.set_cpb_properties(
            0,
            Some(CpbProperties {
                max_bitrate: 300_000,
                buffer_size: 327_680,
            }),
        );
    });

    assert_bytes_identical(name, &ours, &reference);

    // The fixture must really contain the zero padding sectors written by
    // put_vcd_padding_sector().
    let ref_zero = zero_sectors(&reference, 2048);
    let our_zero = zero_sectors(&ours, 2048);
    assert_eq!(ref_zero, vec![5, 6, 7, 8, 9], "reference padding sectors");
    assert_eq!(our_zero, ref_zero, "our padding sectors");
}

// ---------------------------------------------------------------------------
// MLP / TrueHD rejection
// ---------------------------------------------------------------------------

#[test]
fn mlp_and_truehd_mux_rejected_like_oracle() {
    let cases = [
        ("oracle_mlp.mlp", "mlp", AV_CODEC_ID_MLP, "mlp"),
        ("oracle_truehd.thd", "truehd", AV_CODEC_ID_TRUEHD, "truehd"),
    ];

    for (file, demuxer, codec_id, codec_name) in cases {
        let path = Path::new("tests/fixtures").join(file);
        let out_path = std::env::temp_dir().join(format!(
            "rustmpeg_mpegps_mlp_reject_{}_{}.vob",
            std::process::id(),
            codec_name
        ));
        let out = Command::new(oracle_ffmpeg())
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                demuxer,
                "-i",
            ])
            .arg(&path)
            .args(["-c", "copy", "-f", "vob"])
            .arg(&out_path)
            .output()
            .expect("run oracle ffmpeg");
        let _ = std::fs::remove_file(&out_path);

        let stderr = String::from_utf8_lossy(&out.stderr);
        let want_msg = format!("Support for muxing audio codec {codec_name} not implemented.");
        assert!(
            stderr.contains(&want_msg),
            "{codec_name}: oracle stderr missing {want_msg:?}: {stderr}"
        );
        assert!(
            !out.status.success(),
            "{codec_name}: oracle unexpectedly succeeded"
        );
        assert_eq!(
            out.status.code().map(|c| c as u32),
            Some(AVERROR_PATCHWELCOME as u32),
            "{codec_name}: oracle exit code"
        );

        // Our muxer rejects the same stream in mpeg_mux_init for every MPEG-PS
        // flavor with the same AVERROR_PATCHWELCOME error.
        for kind in [
            MpegPsMuxKind::Mpeg1System,
            MpegPsMuxKind::Vcd,
            MpegPsMuxKind::Vob,
            MpegPsMuxKind::Svcd,
            MpegPsMuxKind::Dvd,
        ] {
            let mut mux = MpegPsMuxer::with_kind(kind);
            let mut ctx = AVFormatContext::new("out.vob");
            let st = ctx.new_stream();
            st.codecpar.codec_type = mt::AUDIO;
            st.codecpar.codec_id = codec_id;
            st.codecpar.sample_rate = 48000;
            st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
            st.codecpar.bits_per_coded_sample = 24;
            let mut io = MemoryIo::new_writable();
            assert_eq!(
                OutputFormat::write_header(&mut mux, &mut ctx, &mut io),
                Err(AVERROR_PATCHWELCOME),
                "{codec_name} on {}",
                mux.name()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// PES extension paths across stream kinds
// ---------------------------------------------------------------------------

#[test]
fn pes_extension_headers_for_audio_private_and_video() {
    // AC-3 (private stream id 0x80): video gets 0x6010 from CPB size
    // 81920, AC-3 gets the "video-style" P-STD scale 0x6004.
    let ac3_ref = fixture("oracle_mux_ac3_vob.vob");
    let (mut ctx, mut pkts) = demux_all_parsed(&ac3_ref);
    drop_unknown_streams(&mut ctx, &mut pkts);
    let pkts = interleave(ctx.streams.len(), pkts);
    let ac3 = mux_packets(&ctx, &pkts, MpegPsMuxKind::Vob, |m| {
        configure_common(m);
        m.set_cpb_properties(
            0,
            Some(CpbProperties {
                max_bitrate: 0,
                buffer_size: 81_920,
            }),
        );
    });
    assert_bytes_identical("oracle_mux_ac3_vob.vob", &ac3, &ac3_ref);
    let video = first_pes_payload_prefix(&ac3, 0xe0);
    assert_eq!(&video[19..22], &[0x10, 0x60, 0x10]);
    let ac3_pes = first_pes_payload_prefix(&ac3, 0xbd);
    assert_eq!(&ac3_pes[14..17], &[0x10, 0x60, 0x04]);
    assert!(
        ac3_pes.windows(4).any(|w| w == [0x80, 0x04, 0x00, 0x01]),
        "AC-3 substream header missing in {}",
        hex(&ac3_pes)
    );

    // PCM-DVD (id 0xa0): private stream PES extension is 0x6004 as well,
    // followed by the LPCM sub-header (id, 7, 4, 0x0c, ch/freq, 0x80).
    let lpcm_ref = fixture("oracle_mux_vob_pcm_dvd.vob");
    let (mut ctx, mut pkts) = demux_all_parsed(&lpcm_ref);
    drop_unknown_streams(&mut ctx, &mut pkts);
    let pkts = interleave(ctx.streams.len(), pkts);
    let lpcm = mux_packets(&ctx, &pkts, MpegPsMuxKind::Vob, |m| {
        configure_common(m);
        m.set_cpb_properties(
            0,
            Some(CpbProperties {
                max_bitrate: 0,
                buffer_size: 81_920,
            }),
        );
    });
    assert_bytes_identical("oracle_mux_vob_pcm_dvd.vob", &lpcm, &lpcm_ref);
    let lpcm_pes = first_pes_payload_prefix(&lpcm, 0xbd);
    assert_eq!(&lpcm_pes[14..17], &[0x10, 0x60, 0x04]);
    assert!(
        lpcm_pes
            .windows(7)
            .any(|w| w == [0xa0, 0x07, 0x00, 0x04, 0x0c, 0x00, 0x80]),
        "LPCM sub-header missing in {}",
        hex(&lpcm_pes)
    );

    // MP2 (id 0xc0): audio P-STD scale 0x4000 | 4096/128 = 0x4020.
    let svcd_ref = fixture("oracle_mux_svcd.mpg");
    let (mut ctx, mut pkts) = demux_all_parsed(&svcd_ref);
    drop_unknown_streams(&mut ctx, &mut pkts);
    let pkts = interleave(ctx.streams.len(), pkts);
    let svcd = mux_packets(&ctx, &pkts, MpegPsMuxKind::Svcd, |m| {
        configure_common(m);
        m.set_cpb_properties(
            0,
            Some(CpbProperties {
                max_bitrate: 0,
                buffer_size: 81_920,
            }),
        );
    });
    assert_bytes_identical("oracle_mux_svcd.mpg", &svcd, &svcd_ref);
    let mp2_pes = first_pes_payload_prefix(&svcd, 0xc0);
    assert_eq!(&mp2_pes[14..17], &[0x10, 0x40, 0x20]);
}
