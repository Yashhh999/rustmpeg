//! Oracle tests for the MPEG-PS muxer (port of `libavformat/mpegenc.c`).
//!
//! The reference fixtures under `tests/fixtures/` were produced with the
//! system ffmpeg 9.1 from `oracle_mpeg2_mp2.mpg`:
//!
//! ```text
//! ffmpeg -copyts -avoid_negative_ts disabled -i oracle_mpeg2_mp2.mpg -c copy \
//!        -muxrate 1000000 -preload 0 -max_delay 0 -f {mpeg,vob,svcd,dvd} \
//!        oracle_mux_{mpeg1.mpg,vob.vob,svcd.mpg,dvd.vob}
//! ```
//!
//! Additional references (same options, same fixed-point property):
//!
//! ```text
//! ffmpeg ... -i oracle_mpeg1_mp2.mpg -c copy ... -f vcd oracle_mux_vcd.mpg
//! ffmpeg -f lavfi -i testsrc=... -f lavfi -i sine=... -c:v mpeg2video \
//!        -c:a pcm_s16be -f vob src.vob
//! ffmpeg ... -i src.vob -c copy ... -f vob oracle_mux_vob_lpcm.vob
//! # same with -c:a pcm_dvd -> oracle_mux_vob_pcm_dvd.vob
//! ```
//!
//! Each reference is a fixed point of demux -> mux with the same options
//! (re-muxing it reproduces it byte for byte), so the test demuxes the
//! embedded reference with `MpegPsDemuxer`, feeds the packets to
//! `MpegPsMuxer` through the `libavformat/mux.c` interleaver emulation
//! (see [`interleave`]), and requires byte-identical output.
//!
//! Limits: the DTS private-stream path has no mux oracle here. The ffmpeg
//! CLI feeds the muxer DCA-parser frames while this crate's parser stage has
//! no DCA parser, so the demuxed PES chunk boundaries differ and the
//! `nb_frames` PES field cannot match. `oracle_mpeg2_dts.vob` covers the DTS
//! demuxer path in `mpegps_oracle.rs` instead.
//!
//! The oracle demuxer exposes `AV_PKT_DATA_CPB_PROPERTIES` (max bitrate 0,
//! buffer size 81920, from the MPEG-2 sequence header's VBV size) on the video
//! stream; this core's `AVCodecParameters` has no coded side data, so the
//! value is handed to the muxer through `set_cpb_properties` exactly as
//! upstream's `mpeg_mux_init` would read it.

use std::path::Path;

use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mpegps::{
    AV_CHANNEL_LAYOUT_MONO, CpbProperties, MpegPsDemuxer, MpegPsMuxKind, MpegPsMuxer,
    PcmAudioDemuxerContext, PcmDemuxer, find_demux_format,
};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket};

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn is_oracle_binary(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    match std::process::Command::new(candidate)
        .arg("-version")
        .output()
    {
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

/// The system ffmpeg 9.1 used as the encoder oracle.
fn oracle_ffmpeg() -> std::path::PathBuf {
    let exe = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = std::path::PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(exe));
        }
        candidates.push(p);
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

/// Demux a whole fixture, returning the context and every packet.
fn demux_all(data: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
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

/// Mux packets into a byte buffer.
fn mux_packets(
    ctx: &AVFormatContext,
    pkts: &[AVPacket],
    configure: impl Fn(&mut MpegPsMuxer),
) -> Vec<u8> {
    let mut mux = MpegPsMuxer::new();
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

/// Mirror ffmpeg CLI stream selection without `-copy_unknown`: drop
/// streams whose media type the output muxer cannot accept (data/unknown
/// streams) and renumber the packet stream indices.
fn drop_unknown_streams(ctx: &mut AVFormatContext, pkts: &mut Vec<AVPacket>) {
    use rustmpeg_format_core::format::media_type as mt;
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

/// Emulation of the interleaving queue in `libavformat/mux.c`
/// (`ff_interleave_add_packet` + `ff_interleave_packet_per_dts`): every
/// packet is inserted into a DTS-ordered buffer, and the head is written out
/// only once every stream has a packet buffered (or at flush). This is the
/// order the ffmpeg CLI feeds the muxer, including the special position of
/// packets with an unknown DTS (`AV_NOPTS_VALUE` orders first through
/// `av_compare_ts`).
///
/// Not modelled: the `max_interleave_delta` forced flush (the 10 s default is
/// never reached by these sub-second fixtures), `audio_preload` (0 in the CLI
/// invocation) and chunked interleaving (`max_chunk_size`/`max_chunk_duration`
/// unset).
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

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The oracle's stream/codec configuration for the embedded reference:
/// CPB properties of the video stream (see module docs).
fn configure_common(m: &mut MpegPsMuxer) {
    m.set_mux_rate(1_000_000);
    m.set_preload(0);
    m.set_max_delay(0);
    m.set_avoid_negative_ts(false);
    m.set_cpb_properties(
        0,
        Some(CpbProperties {
            max_bitrate: 0,
            buffer_size: 81920,
        }),
    );
}

fn assert_byte_identical(name: &str, kind: MpegPsMuxKind, configure: impl Fn(&mut MpegPsMuxer)) {
    let reference = fixture(name);
    let (mut ctx, mut pkts) = demux_all(&reference);
    assert!(!pkts.is_empty(), "{name}: no packets demuxed");

    // ffmpeg CLI drops streams the muxer cannot handle unless
    // `-copy_unknown` is given; the DVD reference exposes a NAV data
    // stream (PRIVATE_STREAM_2 / AV_CODEC_ID_DVD_NAV) that
    // mpegenc rejects with EINVAL, so the CLI never passes it on.
    drop_unknown_streams(&mut ctx, &mut pkts);

    // The ffmpeg CLI interleaves packets by DTS before calling the muxer.
    let pkts = interleave(ctx.streams.len(), pkts);

    let ours = mux_packets(&ctx, &pkts, |m| {
        *m = MpegPsMuxer::with_kind(kind);
        configure_common(m);
        configure(m);
    });

    let pack_size = 2048;
    assert_eq!(
        ours.len(),
        reference.len(),
        "{name}: length differs\n{}",
        diff_report(&ours, &reference, pack_size)
    );
    if ours != reference {
        let n = ours.len().min(reference.len());
        let first = (0..n).find(|&i| ours[i] != reference[i]).unwrap_or(0);
        panic!(
            "{name}: not byte-identical at byte {first} ({} differing bytes)\n{}",
            (0..n).filter(|&i| ours[i] != reference[i]).count(),
            diff_report(&ours, &reference, pack_size)
        );
    }
}

#[test]
fn mux_remux_mpeg1_system() {
    assert_byte_identical("oracle_mux_mpeg1.mpg", MpegPsMuxKind::Mpeg1System, |_| {});
}

#[test]
fn mux_remux_vob() {
    assert_byte_identical("oracle_mux_vob.vob", MpegPsMuxKind::Vob, |_| {});
}

#[test]
fn mux_remux_svcd() {
    assert_byte_identical("oracle_mux_svcd.mpg", MpegPsMuxKind::Svcd, |_| {});
}

#[test]
fn mux_remux_vob_ac3() {
    // AC-3 goes through the PRIVATE_STREAM_1 path (nb_frames + trailer size).
    assert_byte_identical("oracle_mux_ac3_vob.vob", MpegPsMuxKind::Vob, |_| {});
}

#[test]
fn mux_remux_dvd() {
    assert_byte_identical("oracle_mux_dvd.vob", MpegPsMuxKind::Dvd, |_| {});
}

#[test]
fn mux_remux_vcd() {
    // VCD: a system header in the first pack of each stream and padding
    // sectors that keep the constant 2324 * 75 bytes/s rate.
    assert_byte_identical("oracle_mux_vcd.mpg", MpegPsMuxKind::Vcd, |_| {});
}

#[test]
fn mux_remux_vob_lpcm() {
    // LPCM private stream (0xa0+): 3-byte LPCM header, lpcm_align stuffing.
    assert_byte_identical("oracle_mux_vob_lpcm.vob", MpegPsMuxKind::Vob, |_| {});
}

#[test]
fn mux_remux_vob_pcm_dvd() {
    // PCM_DVD: the first 3 bytes of every input packet are replaced by the
    // header written by the muxer.
    assert_byte_identical("oracle_mux_vob_pcm_dvd.vob", MpegPsMuxKind::Vob, |_| {});
}

/// The `PCM_S16BE` LPCM branch of `mpeg_mux_init`/`flush_packet`, which the
/// PS demuxer itself never produces (it classifies an LPCM substream as
/// `PCM_DVD`/`MLP`/`PCM_DVDA`): raw s16be PCM in, VOB out, byte-identical to
/// `ffmpeg -f s16be -ar 48000 -ac 1 -i ... -c copy -f vob`.
#[test]
fn mux_pcm_s16be_as_vob_lpcm() {
    // Four copies of the 800-sample fixture: two 3840-byte demux packets at
    // 48 kHz, so timestamp synthesis and LPCM alignment span packets.
    let data = fixture("pcm_sine_s16be.raw").repeat(4);
    let mut d = PcmDemuxer::new(find_demux_format("s16be").unwrap());
    d.opts = PcmAudioDemuxerContext {
        sample_rate: 48000,
        ch_layout: AV_CHANNEL_LAYOUT_MONO,
    };
    let mut ictx = AVFormatContext::new("in.raw");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ictx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ictx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }

    // libavformat/mux.c compute_muxer_pkt_fields(): audio packets without
    // timestamps get a synthetic PTS/DTS from the sample counter
    // (priv_pts initialized with den = time_base.num * sample_rate after
    // mpeg_mux_init set time_base to 1/90000, then advanced by
    // 90000 * frame_size per packet). The muxer itself receives them filled.
    {
        let den = 48_000i64; // 1 * sample_rate
        let mut num = 0i64;
        let mut val = 0i64;
        for p in &mut pkts {
            if p.pts == AV_NOPTS_VALUE {
                p.pts = val;
                if p.dts == AV_NOPTS_VALUE {
                    p.dts = val;
                }
            }
            let frame_size = p.size() as i64 / 2; // block_align of mono s16
            num += 90_000 * frame_size;
            val += num / den;
            num %= den;
        }
    }

    let mut mux = MpegPsMuxer::new_vob();
    mux.set_mux_rate(1_000_000);
    mux.set_preload(0);
    mux.set_max_delay(0);
    mux.set_avoid_negative_ts(false);
    let mut octx = AVFormatContext::new("out.vob");
    octx.streams = ictx.streams.clone();
    let mut wio = MemoryIo::new_writable();
    OutputFormat::write_header(&mut mux, &mut octx, &mut wio).expect("write_header");
    for p in &pkts {
        OutputFormat::write_packet(&mut mux, &mut octx, &mut wio, p).expect("write_packet");
    }
    OutputFormat::write_trailer(&mut mux, &mut octx, &mut wio).expect("write_trailer");
    let ours = wio.into_bytes();

    let raw_path = std::env::temp_dir().join(format!(
        "rustmpeg_mpegps_lpcm_in_{}.raw",
        std::process::id()
    ));
    std::fs::write(&raw_path, &data).expect("write raw input");
    let out_path =
        std::env::temp_dir().join(format!("rustmpeg_mpegps_lpcm_{}.vob", std::process::id()));
    let out = std::process::Command::new(oracle_ffmpeg())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16be",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-i",
        ])
        .arg(&raw_path)
        .args([
            "-c",
            "copy",
            "-muxrate",
            "1000000",
            "-preload",
            "0",
            "-max_delay",
            "0",
            "-avoid_negative_ts",
            "disabled",
            "-f",
            "vob",
        ])
        .arg(&out_path)
        .output()
        .expect("run oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle mux failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reference = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_file(&raw_path);
    assert_eq!(
        ours.len(),
        reference.len(),
        "lpcm vob: length differs\n{}",
        diff_report(&ours, &reference, 2048)
    );
    assert_eq!(ours, reference, "lpcm vob: not byte-identical");
}

/// Our muxed output demuxes back to the same packet list as the reference.
#[test]
fn muxed_output_demuxes_like_reference() {
    let reference = fixture("oracle_mux_vob.vob");
    let (ctx, pkts) = demux_all(&reference);
    let pkts = interleave(ctx.streams.len(), pkts);
    let ours = mux_packets(&ctx, &pkts, |m| {
        *m = MpegPsMuxer::new_vob();
        configure_common(m);
    });

    let (rctx, rpkts) = demux_all(&reference);
    let (octx, opkts) = demux_all(&ours);
    assert_eq!(octx.streams.len(), rctx.streams.len());
    for (a, b) in octx.streams.iter().zip(rctx.streams.iter()) {
        assert_eq!(a.codecpar.codec_id, b.codecpar.codec_id);
        assert_eq!(a.codecpar.codec_type, b.codecpar.codec_type);
        assert_eq!(a.id, b.id);
    }
    assert_eq!(opkts.len(), rpkts.len(), "packet count");
    for (i, (a, b)) in opkts.iter().zip(rpkts.iter()).enumerate() {
        assert_eq!(a.stream_index, b.stream_index, "pkt {i} stream");
        assert_eq!(a.pts, b.pts, "pkt {i} pts");
        assert_eq!(a.dts, b.dts, "pkt {i} dts");
        assert_eq!(a.data(), b.data(), "pkt {i} payload");
    }
}
