//! Oracle tests for the raw EVC demuxer — `rustmpeg_formats_raw::evcdec`,
//! the port of `libavformat/evcdec.c` (`ff_evc_demuxer`, FFmpeg
//! release/9.1) together with the `evc_frame_merge` bitstream filter
//! (`libavcodec/bsf/evc_frame_merge.c`) and the EVC parameter-set / slice
//! parsers it drives (`libavcodec/evc_ps.c`, `libavcodec/evc_parse.c`).
//!
//! # Oracles
//!
//! FFmpeg ships no EVC encoder, so the fixtures are **crafted EVC Annex-B
//! streams** written by an independent Python bit-writer following
//! ISO/IEC 23094-1 exactly as transcribed in the upstream parsers. They
//! exercise: Baseline/Main profiles, POC-lsb AU boundary detection
//! (including equal-POC merging and the 8/16-bit wrap branches), sub-GOP
//! POC derivation (`log2_sub_gop_length` 0/2/3), RPL structures with sign
//! flags, VUI + HRD (nal/vcl), chroma QP tables, tiles (uniform/non-uniform,
//! explicit ids, arbitrary slices), ALF (4:2:0 and 4:4:4), MMVD, B/P/I
//! slices, multiple SPS/PPS ids, cropping, monochrome, 10-bit, SEI/APS/FD
//! NALs, long NALs, the error paths (truncation, zero-length NAL,
//! forbidden bit, invalid NAL type, trailing junk, garbage, empty) and
//! every SPS/PPS/slice parser rejection branch (bad ids, chroma format,
//! POC lsb, sub-GOP length, max-dec-pic-buffering, RPL count/reference,
//! QP-table count, tile counts/lengths, missing PPS/SPS, tile-slice count,
//! sub-GOP tid overflow), plus the C `uint8_t`-truncation quirks where a
//! ue(v) value >= 256 assigned to a `uint8_t` field wraps (e.g.
//! `num_ref_pic_list_in_sps[0] = 256` is accepted as 0).
//!
//! The golden transcripts were produced by a C harness that links the
//! **unmodified FFmpeg 9.1 static libraries** (libavformat/libavcodec/
//! libavutil, `gcc -O2 -fwrapv`) and drives the internal `ff_evc_demuxer`
//! directly through `read_probe` / `read_header` / `read_packet` /
//! `read_close`, bypassing demux.c's parser/timestamp machinery (the EVC
//! parser passes packet data through unchanged). Each case replays the
//! fixture through [`EvcDemuxer`] (`InputFormat` trait) over a `MemoryIo`
//! and compares the META/PROBE/HEADER/STREAM/READ/PKT transcript
//! byte-for-byte.
//!
//! # What the demuxer owns vs. what demux.c adds
//!
//! * Packets are the BSF-merged access units: `pos` is the file offset of
//!   the AU's first NAL, `pts`/`dts` stay `AV_NOPTS_VALUE`, `duration` 0,
//!   `flags` 0, `stream_index` 0 (the demuxer never sets timestamps).
//! * `avg_frame_rate` is the `framerate` AVOption (default 25/1);
//!   `time_base` is 1/1200000 with `pts_wrap_bits` 64.
//! * `probe_score=51` is `AVPROBE_SCORE_EXTENSION + 1` from `annexb_probe`.
//! * A file ending exactly at a NAL boundary with a partial AU still
//!   buffered returns `AVERROR_EOF` (via `avio_read`); the AU is only
//!   flushed on a *subsequent* `avio_feof`-driven call — see
//!   `main_subgop` / `main_subgop1` / `main_subgop8` / `probe_no_slice`.
//!
//! The tests are hermetic: fixtures and golden transcripts are embedded
//! with `include_bytes!`/`include_str!`; no ffmpeg is invoked.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::too_many_arguments
)]

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::evcdec::{EvcDemuxer, probe_bytes};
use rustmpeg_util::{AVERROR_EOF, AVRational};

/// `sizeof(EVCDemuxContext)` (libavformat/evcdec.c) on the oracle
/// platform: `const AVClass *class` (8) + `AVRational framerate` (8) +
/// `AVBSFContext *bsf` (8) = 24. The Rust struct layout differs; this is
/// the C ABI constant the oracle reports.
const C_PRIV_DATA_SIZE: i32 = 24;

/// `AVFMT_GENERIC_INDEX | AVFMT_NOTIMESTAMPS` (avformat.h) — the demuxer's
/// `AVInputFormat.flags`.
const C_FORMAT_FLAGS: i32 = 0x0100 | 0x0080;

/// `(fixture stem, embedded .evc bytes, embedded golden transcript)`.
const CASES: &[(&str, &[u8], &str)] = &[
    ("alf_420", include_bytes!("evcdec/alf_420.evc"), include_str!("evcdec/alf_420.txt")),
    ("alf_444", include_bytes!("evcdec/alf_444.evc"), include_str!("evcdec/alf_444.txt")),
    ("bad_forbidden", include_bytes!("evcdec/bad_forbidden.evc"), include_str!("evcdec/bad_forbidden.txt")),
    ("bad_nal_type", include_bytes!("evcdec/bad_nal_type.evc"), include_str!("evcdec/bad_nal_type.txt")),
    ("baseline_simple", include_bytes!("evcdec/baseline_simple.evc"), include_str!("evcdec/baseline_simple.txt")),
    ("bitdepth10", include_bytes!("evcdec/bitdepth10.evc"), include_str!("evcdec/bitdepth10.txt")),
    ("chroma_qp", include_bytes!("evcdec/chroma_qp.evc"), include_str!("evcdec/chroma_qp.txt")),
    ("chroma_qp_same", include_bytes!("evcdec/chroma_qp_same.evc"), include_str!("evcdec/chroma_qp_same.txt")),
    ("cropping", include_bytes!("evcdec/cropping.evc"), include_str!("evcdec/cropping.txt")),
    ("empty", include_bytes!("evcdec/empty.evc"), include_str!("evcdec/empty.txt")),
    ("err_poc_tid3", include_bytes!("evcdec/err_poc_tid3.evc"), include_str!("evcdec/err_poc_tid3.txt")),
    ("err_pps_id", include_bytes!("evcdec/err_pps_id.evc"), include_str!("evcdec/err_pps_id.txt")),
    ("err_pps_spsid", include_bytes!("evcdec/err_pps_spsid.evc"), include_str!("evcdec/err_pps_spsid.txt")),
    ("err_pps_tileidlen", include_bytes!("evcdec/err_pps_tileidlen.evc"), include_str!("evcdec/err_pps_tileidlen.txt")),
    ("err_pps_tilerows", include_bytes!("evcdec/err_pps_tilerows.evc"), include_str!("evcdec/err_pps_tilerows.txt")),
    ("err_pps_tiles", include_bytes!("evcdec/err_pps_tiles.evc"), include_str!("evcdec/err_pps_tiles.txt")),
    ("err_slice_no_pps", include_bytes!("evcdec/err_slice_no_pps.evc"), include_str!("evcdec/err_slice_no_pps.txt")),
    ("err_slice_no_sps", include_bytes!("evcdec/err_slice_no_sps.evc"), include_str!("evcdec/err_slice_no_sps.txt")),
    ("err_slice_ppsid", include_bytes!("evcdec/err_slice_ppsid.evc"), include_str!("evcdec/err_slice_ppsid.txt")),
    ("err_slice_tiles", include_bytes!("evcdec/err_slice_tiles.evc"), include_str!("evcdec/err_slice_tiles.txt")),
    ("err_sps_chroma", include_bytes!("evcdec/err_sps_chroma.evc"), include_str!("evcdec/err_sps_chroma.txt")),
    ("err_sps_id", include_bytes!("evcdec/err_sps_id.evc"), include_str!("evcdec/err_sps_id.txt")),
    ("err_sps_maxdec", include_bytes!("evcdec/err_sps_maxdec.evc"), include_str!("evcdec/err_sps_maxdec.txt")),
    ("err_sps_poclsb", include_bytes!("evcdec/err_sps_poclsb.evc"), include_str!("evcdec/err_sps_poclsb.txt")),
    ("err_sps_qpnum", include_bytes!("evcdec/err_sps_qpnum.evc"), include_str!("evcdec/err_sps_qpnum.txt")),
    ("err_sps_rplnum64", include_bytes!("evcdec/err_sps_rplnum64.evc"), include_str!("evcdec/err_sps_rplnum64.txt")),
    ("err_sps_rplref", include_bytes!("evcdec/err_sps_rplref.evc"), include_str!("evcdec/err_sps_rplref.txt")),
    ("err_sps_subgop", include_bytes!("evcdec/err_sps_subgop.evc"), include_str!("evcdec/err_sps_subgop.txt")),
    ("garbage", include_bytes!("evcdec/garbage.evc"), include_str!("evcdec/garbage.txt")),
    ("hrd_cpb32", include_bytes!("evcdec/hrd_cpb32.evc"), include_str!("evcdec/hrd_cpb32.txt")),
    ("long_sei", include_bytes!("evcdec/long_sei.evc"), include_str!("evcdec/long_sei.txt")),
    ("main_poc16", include_bytes!("evcdec/main_poc16.evc"), include_str!("evcdec/main_poc16.txt")),
    ("main_poc_wrap", include_bytes!("evcdec/main_poc_wrap.evc"), include_str!("evcdec/main_poc_wrap.txt")),
    ("main_pocs", include_bytes!("evcdec/main_pocs.evc"), include_str!("evcdec/main_pocs.txt")),
    ("main_pocs_rpl", include_bytes!("evcdec/main_pocs_rpl.evc"), include_str!("evcdec/main_pocs_rpl.txt")),
    ("main_rpl", include_bytes!("evcdec/main_rpl.evc"), include_str!("evcdec/main_rpl.txt")),
    ("main_subgop", include_bytes!("evcdec/main_subgop.evc"), include_str!("evcdec/main_subgop.txt")),
    ("main_subgop1", include_bytes!("evcdec/main_subgop1.evc"), include_str!("evcdec/main_subgop1.txt")),
    ("main_subgop8", include_bytes!("evcdec/main_subgop8.evc"), include_str!("evcdec/main_subgop8.txt")),
    ("many_slices", include_bytes!("evcdec/many_slices.evc"), include_str!("evcdec/many_slices.txt")),
    ("mmvd_b", include_bytes!("evcdec/mmvd_b.evc"), include_str!("evcdec/mmvd_b.txt")),
    ("monochrome", include_bytes!("evcdec/monochrome.evc"), include_str!("evcdec/monochrome.txt")),
    ("multi_sps_pps", include_bytes!("evcdec/multi_sps_pps.evc"), include_str!("evcdec/multi_sps_pps.txt")),
    ("pps_full", include_bytes!("evcdec/pps_full.evc"), include_str!("evcdec/pps_full.txt")),
    ("probe_3_nonidr", include_bytes!("evcdec/probe_3_nonidr.evc"), include_str!("evcdec/probe_3_nonidr.txt")),
    ("probe_4_nonidr", include_bytes!("evcdec/probe_4_nonidr.evc"), include_str!("evcdec/probe_4_nonidr.txt")),
    ("probe_idr", include_bytes!("evcdec/probe_idr.evc"), include_str!("evcdec/probe_idr.txt")),
    ("probe_no_slice", include_bytes!("evcdec/probe_no_slice.evc"), include_str!("evcdec/probe_no_slice.txt")),
    ("quirk_pps_tileidlen256", include_bytes!("evcdec/quirk_pps_tileidlen256.evc"), include_str!("evcdec/quirk_pps_tileidlen256.txt")),
    ("quirk_sps_qpnum256", include_bytes!("evcdec/quirk_sps_qpnum256.evc"), include_str!("evcdec/quirk_sps_qpnum256.txt")),
    ("quirk_sps_rplnum256", include_bytes!("evcdec/quirk_sps_rplnum256.evc"), include_str!("evcdec/quirk_sps_rplnum256.txt")),
    ("sei_aps_fd", include_bytes!("evcdec/sei_aps_fd.evc"), include_str!("evcdec/sei_aps_fd.txt")),
    ("sps_full", include_bytes!("evcdec/sps_full.evc"), include_str!("evcdec/sps_full.txt")),
    ("tid_variants", include_bytes!("evcdec/tid_variants.evc"), include_str!("evcdec/tid_variants.txt")),
    ("tiles", include_bytes!("evcdec/tiles.evc"), include_str!("evcdec/tiles.txt")),
    ("tiles_arbitrary", include_bytes!("evcdec/tiles_arbitrary.evc"), include_str!("evcdec/tiles_arbitrary.txt")),
    ("trailing_junk", include_bytes!("evcdec/trailing_junk.evc"), include_str!("evcdec/trailing_junk.txt")),
    ("truncated_len_prefix", include_bytes!("evcdec/truncated_len_prefix.evc"), include_str!("evcdec/truncated_len_prefix.txt")),
    ("truncated_mid_nal", include_bytes!("evcdec/truncated_mid_nal.evc"), include_str!("evcdec/truncated_mid_nal.txt")),
    ("vui_hrd", include_bytes!("evcdec/vui_hrd.evc"), include_str!("evcdec/vui_hrd.txt")),
    ("zero_nal", include_bytes!("evcdec/zero_nal.evc"), include_str!("evcdec/zero_nal.txt")),
];

/// Replay one fixture through [`EvcDemuxer`] and compare the transcript
/// with the C-oracle golden output.
fn run_case(name: &str, data: &[u8], golden: &str, framerate: AVRational) {
    let mut demuxer = EvcDemuxer::new();
    demuxer.framerate = framerate;
    let mut ctx = AVFormatContext::new("test.evc");
    let mut io = MemoryIo::from_slice(data);

    let mut out = String::new();
    out.push_str(&format!(
        "META priv_data_size={} name=evc long_name=EVC Annex B extensions=evc flags=0x{:x}\n",
        C_PRIV_DATA_SIZE, C_FORMAT_FLAGS
    ));
    out.push_str(&format!("PROBE score={}\n", demuxer.probe(data)));

    // C returns 0 / a negative AVERROR; the trait returns Result<(), i32>.
    let ret = demuxer.read_header(&mut ctx, &mut io).err().unwrap_or(0);
    out.push_str(&format!("HEADER ret={ret}\n"));
    if ret < 0 {
        assert_eq!(out, golden, "case {name} (header failed)");
        return;
    }

    for (i, st) in ctx.streams.iter().enumerate() {
        out.push_str(&format!(
            "STREAM index={} codec_type={} codec_id={} avg_frame_rate={}/{} time_base={}/{} pts_wrap_bits={}\n",
            i,
            st.codecpar.codec_type,
            st.codecpar.codec_id,
            st.avg_frame_rate.num,
            st.avg_frame_rate.den,
            st.time_base.num,
            st.time_base.den,
            st.pts_wrap_bits
        ));
    }

    fn push_pkt(out: &mut String, pkt: &rustmpeg_util::AVPacket) {
        out.push_str(&format!(
            "PKT stream_index={} pts={} dts={} duration={} pos={} size={} flags={} data=",
            pkt.stream_index,
            pkt.pts,
            pkt.dts,
            pkt.duration,
            pkt.pos,
            pkt.size(),
            pkt.flags
        ));
        for b in pkt.data() {
            out.push_str(&format!("{b:02x}"));
        }
        out.push('\n');
    }

    let mut idx = 0;
    loop {
        match demuxer.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                out.push_str(&format!("READ idx={idx} ret=0\n"));
                push_pkt(&mut out, &pkt);
            }
            Err(e) => {
                out.push_str(&format!("READ idx={idx} ret={e}\n"));
                idx += 1;
                break;
            }
        }
        idx += 1;
    }
    // Two extra calls after EOF: the BSF may still flush a buffered
    // partial AU through avio_feof's goto-end path.
    for _ in 0..2 {
        match demuxer.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                out.push_str(&format!("XREAD idx={idx} ret=0\n"));
                push_pkt(&mut out, &pkt);
            }
            Err(e) => {
                out.push_str(&format!("XREAD idx={idx} ret={e}\n"));
            }
        }
        idx += 1;
    }

    // evc_read_close (av_bsf_free)
    assert!(
        demuxer.read_trailer(&mut ctx, &mut io).is_ok(),
        "case {name}: read_trailer"
    );

    assert_eq!(
        out, golden,
        "case {name} framerate {}/{}",
        framerate.num, framerate.den
    );
}

#[test]
fn oracle_all_fixtures() {
    for (name, data, golden) in CASES {
        run_case(name, data, golden, AVRational::new(25, 1));
    }
}

/// The `framerate` AVOption (AV_OPT_TYPE_VIDEO_RATE) is copied to
/// `avg_frame_rate` verbatim.
#[test]
fn oracle_framerate_option() {
    let (_, data, _) = CASES
        .iter()
        .find(|(n, _, _)| *n == "baseline_simple")
        .unwrap();
    for (fr, golden_name) in [
        (AVRational::new(30000, 1001), "baseline_simple_30000_1001"),
        (AVRational::new(1, 1), "baseline_simple_1"),
        (AVRational::new(24, 1), "baseline_simple_24"),
    ] {
        let golden = match golden_name {
            "baseline_simple_30000_1001" => include_str!("evcdec/baseline_simple_30000_1001.txt"),
            "baseline_simple_1" => include_str!("evcdec/baseline_simple_1.txt"),
            _ => include_str!("evcdec/baseline_simple_24.txt"),
        };
        run_case(golden_name, data, golden, fr);
    }
}

/// `annexb_probe` standalone: the score depends only on the NAL types
/// present (SPS && PPS && (IDR || >3 NOIDR)).
#[test]
fn probe_scores() {
    let get = |name: &str| -> &'static [u8] {
        CASES
            .iter()
            .find(|(n, _, _)| *n == name)
            .map(|(_, d, _)| *d)
            .unwrap()
    };
    assert_eq!(probe_bytes(get("probe_idr")), 51);
    assert_eq!(probe_bytes(get("probe_4_nonidr")), 51);
    assert_eq!(probe_bytes(get("probe_3_nonidr")), 0);
    assert_eq!(probe_bytes(get("probe_no_slice")), 0);
    assert_eq!(probe_bytes(get("empty")), 0);
    assert_eq!(probe_bytes(get("garbage")), 0);
    assert_eq!(probe_bytes(&[]), 0);
    assert_eq!(probe_bytes(&[0u8; 64]), 0);
    // AVERROR_EOF is the demuxer's clean end-of-stream return.
    assert_eq!(AVERROR_EOF, -541478725);
}
