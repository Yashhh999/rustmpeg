//! Batch 26 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; the expected values were produced by
//! the upstream C files (release/9.1) compiled on the dev host (gcc 15.2) and
//! by system ffmpeg 9.1 (`-cpuflags 0` for the decoded frames); no ffmpeg
//! binary is needed at test time.
//!
//! Delivered:
//! * `vp8_parser.c` - the VP8 parser. `tests/vp8_parser/*.ivf` are real VP8
//!   IVF streams generated with ffmpeg 9.1 / libvpx (48x32 6 frames, 16x16,
//!   odd 50x34, and a low-bitrate 48x32 stream). `oracle_*.txt` is the exact
//!   dump of the upstream parser linked against FFmpeg 9.1 after every frame:
//!   return value, output size/hash, profile, key_frame, pict_type, format,
//!   field_order, picture_structure, width/height and coded dimensions.
//!   `*.yuv` are ffmpeg 9.1 `-cpuflags 0` rawvideo decodes; feeding the parsed
//!   packets to the VP8 decoder must reproduce every frame PIXEL-EXACTly.
//! * `vp9_parser.c` - the VP9 parser. `tests/vp9_parser/*.ivf` are real VP9
//!   IVF streams (64x48, 32x16, profile 1 4:4:4, profile 2 10-bit, profile 3
//!   4:4:4 10-bit). `oracle_*.txt` is the upstream C parser dump; `*.yuv` are
//!   ffmpeg 9.1 decodes for the two 4:2:0 streams, again PIXEL-EXACT.
//! * `cbs_vp8.c` - VP8 coded-bitstream syntax (uncompressed header + boolean
//!   decoder for the compressed header). `tests/cbs_vp8/` mirrors the VP8
//!   IVF fixtures; `oracle_*.txt` dumps every `VP8RawFrameHeader` field, the
//!   remaining data size/hash and the `AVERROR_PATCHWELCOME` write result.
//!   `vp8_cases.bin` / `oracle_cbs_vp8_cases.txt` additionally pin 71
//!   truncated, mutated and random packets, including all error returns.
//! * `cbs_vp9.c` - VP9 coded-bitstream syntax including the persistent
//!   reference-frame context, superframe split/assembly and the read/write
//!   round trip. `tests/cbs_vp9/` holds single frames of profiles 0..3, a
//!   12-frame stream and two hand-built VP9 superframes; `oracle_*.txt` dumps
//!   every `VP9RawFrameHeader` field, the `CodedBitstreamVP9Context` state
//!   after every fragment and the assembled write output. `vp9_cases.bin` /
//!   `oracle_cbs_vp9_cases.txt` pin 88 truncated, mutated, show-existing and
//!   random packets. The parser fixture directories likewise carry
//!   `vp8_cases.bin` / `vp9_cases.bin` and their C dumps (71 and 88 packets).
//!
//! All four modules are also fed truncated, mutated and random input to prove
//! they never panic.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VP8, AV_CODEC_ID_VP9, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, Parser as _};
use rustmpeg_codecs_image::cbs_vp8::{
    Vp8RawFrame, assemble_fragment as cbs_vp8_assemble_fragment, read_unit as cbs_vp8_read_unit,
    split_fragment as cbs_vp8_split_fragment, write_unit as cbs_vp8_write_unit,
};
use rustmpeg_codecs_image::cbs_vp9::{
    Vp9CbsContext, Vp9RawFrame, assemble_fragment as cbs_vp9_assemble_fragment,
    read_unit as cbs_vp9_read_unit, split_fragment as cbs_vp9_split_fragment,
    write_unit as cbs_vp9_write_unit,
};
use rustmpeg_codecs_image::{Vp8Parser, Vp9Parser};
use rustmpeg_codecs_video::vp8::Vp8Decoder;
use rustmpeg_codecs_video::vp9::Vp9Decoder;
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::{AVERROR_PATCHWELCOME, AVPacket};

const DIR: &str = env!("CARGO_MANIFEST_DIR");

fn fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{DIR}/tests/{dir}/{name}");
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn fixture_text(dir: &str, name: &str) -> String {
    String::from_utf8(fixture(dir, name)).expect("utf8 fixture")
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hex_bytes(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for &b in data {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn signed_csv(data: &[i8]) -> String {
    data.iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Read the frame payloads of an IVF file (32-byte header, then per frame a
/// 4-byte size + 8-byte timestamp + payload).
fn ivf_frames(data: &[u8]) -> Vec<Vec<u8>> {
    assert!(data.len() >= 32, "short IVF header");
    assert_eq!(&data[..4], b"DKIF", "IVF magic");
    let mut frames = Vec::new();
    let mut pos = 32usize;
    while pos + 12 <= data.len() {
        let size =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let start = pos + 12;
        if start + size > data.len() {
            break;
        }
        frames.push(data[start..start + size].to_vec());
        pos = start + size;
    }
    frames
}

fn decoder_planes(frame: &rustmpeg_util::AVFrame) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut out = Vec::new();
    for (plane, (pw, ph)) in [
        (w, h),
        ((w + 1) / 2, (h + 1) / 2),
        ((w + 1) / 2, (h + 1) / 2),
    ]
    .iter()
    .enumerate()
    {
        let ls = frame.linesize[plane] as usize;
        assert!(ls >= *pw, "linesize {ls} < {pw}");
        let data = frame.plane(plane);
        for y in 0..*ph {
            out.extend_from_slice(&data[y * ls..y * ls + *pw]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// vp8_parser.c
// ---------------------------------------------------------------------------

const VP8_STREAMS: &[(&str, bool)] = &[
    ("vp8", true),
    ("vp8_small", true),
    ("vp8_odd", true),
    ("vp8_b40", true),
];

fn vp8_parser_dump(name: &str) -> String {
    let data = fixture("vp8_parser", &format!("{name}.ivf"));
    let frames = ivf_frames(&data);
    let mut out = String::new();
    out.push_str(&format!("IVF nb={}\n", frames.len()));

    let mut parser = Vp8Parser::new();
    for (i, frame) in frames.iter().enumerate() {
        let (consumed, pkt) = parser.parse(frame).expect("vp8 parse");
        let payload = pkt.as_ref().map(|p| p.data()).unwrap_or(&[]);
        out.push_str(&format!(
            "FRAME {i} size={} ret={} out_size={} out_md5={:016x} profile={} key={} pict={} format={} field={} struct={} width={} height={} cw={} ch={}\n",
            frame.len(),
            consumed,
            payload.len(),
            fnv1a(payload),
            parser.profile,
            parser.key_frame,
            parser.pict_type,
            parser.format,
            parser.field_order,
            parser.picture_structure,
            parser.width,
            parser.height,
            parser.coded_width,
            parser.coded_height,
        ));
    }
    out
}

#[test]
fn vp8_parser_matches_upstream_c() {
    for (name, _) in VP8_STREAMS {
        let got = vp8_parser_dump(name);
        let expected = fixture_text("vp8_parser", &format!("oracle_{name}.txt"));
        assert_eq!(got, expected, "{name}: VP8 parser dump");
    }
}

#[test]
fn vp8_parser_packets_decode_pixel_exact_vs_ffmpeg() {
    for (name, has_yuv) in VP8_STREAMS {
        if !has_yuv {
            continue;
        }
        let data = fixture("vp8_parser", &format!("{name}.ivf"));
        let frames = ivf_frames(&data);
        let reference = fixture("vp8_parser", &format!("{name}.yuv"));

        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP8);
        let mut dec = Vp8Decoder::new();
        dec.open(&par).expect("open vp8");
        let mut parser = Vp8Parser::new();
        let mut got = Vec::new();
        let mut nframes = 0usize;

        for frame in &frames {
            let (_, pkt) = parser.parse(frame).expect("parse vp8");
            let pkt = pkt.expect("vp8 packet");
            dec.send_packet(Some(&AVPacket::new(pkt.data())))
                .expect("send_packet");
            loop {
                match dec.receive_frame() {
                    Ok(f) => {
                        got.extend_from_slice(&decoder_planes(&f));
                        nframes += 1;
                    }
                    Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN) => break,
                    Err(e) => panic!("{name}: decode error {e}"),
                }
            }
        }
        assert_eq!(
            got.len(),
            reference.len(),
            "{name}: decoded bytes {} vs reference {}",
            got.len(),
            reference.len()
        );
        assert_eq!(nframes, frames.len(), "{name}: frame count");
        for (i, (a, b)) in got.iter().zip(reference.iter()).enumerate() {
            assert_eq!(a, b, "{name}: first diff at byte {i}");
        }
    }
}

// ---------------------------------------------------------------------------
// vp9_parser.c
// ---------------------------------------------------------------------------

const VP9_STREAMS: &[(&str, bool)] = &[
    ("vp9", true),
    ("vp9_small", true),
    ("vp9_444", false),
    ("vp9_10", false),
    ("vp9_444_10", false),
];

fn vp9_parser_dump(name: &str) -> String {
    let data = fixture("vp9_parser", &format!("{name}.ivf"));
    let frames = ivf_frames(&data);
    let mut out = String::new();
    out.push_str(&format!("IVF nb={}\n", frames.len()));

    let mut parser = Vp9Parser::new();
    for (i, frame) in frames.iter().enumerate() {
        let (consumed, pkt) = parser.parse(frame).expect("vp9 parse");
        let payload = pkt.as_ref().map(|p| p.data()).unwrap_or(&[]);
        out.push_str(&format!(
            "FRAME {i} size={} ret={} out_size={} out_md5={:016x} profile={} key={} pict={} format={} field={} struct={} width={} height={} cw={} ch={}\n",
            frame.len(),
            consumed,
            payload.len(),
            fnv1a(payload),
            parser.profile,
            parser.key_frame,
            parser.pict_type,
            -1,
            0,
            0,
            0,
            0,
            0,
            0,
        ));
    }
    out
}

#[test]
fn vp9_parser_matches_upstream_c() {
    for (name, _) in VP9_STREAMS {
        let got = vp9_parser_dump(name);
        let expected = fixture_text("vp9_parser", &format!("oracle_{name}.txt"));
        assert_eq!(got, expected, "{name}: VP9 parser dump");
    }
}

#[test]
fn vp9_parser_packets_decode_pixel_exact_vs_ffmpeg() {
    for (name, has_yuv) in VP9_STREAMS {
        if !has_yuv {
            continue;
        }
        let data = fixture("vp9_parser", &format!("{name}.ivf"));
        let frames = ivf_frames(&data);
        let reference = fixture("vp9_parser", &format!("{name}.yuv"));

        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
        let mut dec = Vp9Decoder::new();
        dec.open(&par).expect("open vp9");
        let mut parser = Vp9Parser::new();
        let mut got = Vec::new();
        let mut nframes = 0usize;

        for frame in &frames {
            let (_, pkt) = parser.parse(frame).expect("parse vp9");
            let pkt = pkt.expect("vp9 packet");
            dec.send_packet(Some(&AVPacket::new(pkt.data())))
                .expect("send_packet");
            loop {
                match dec.receive_frame() {
                    Ok(f) => {
                        got.extend_from_slice(&decoder_planes(&f));
                        nframes += 1;
                    }
                    Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN) => break,
                    Err(e) => panic!("{name}: decode error {e}"),
                }
            }
        }
        assert_eq!(
            got.len(),
            reference.len(),
            "{name}: decoded bytes {} vs reference {}",
            got.len(),
            reference.len()
        );
        assert_eq!(nframes, frames.len(), "{name}: frame count");
        for (i, (a, b)) in got.iter().zip(reference.iter()).enumerate() {
            assert_eq!(a, b, "{name}: first diff at byte {i}");
        }
    }
}

// ---------------------------------------------------------------------------
// cbs_vp8.c
// ---------------------------------------------------------------------------

const CBS_VP8_STREAMS: &[&str] = &["vp8", "vp8_small", "vp8_odd", "vp8_b40"];

fn dump_vp8_frame(idx: usize, raw_size: usize, frame: &Vp8RawFrame) -> String {
    let h = &frame.header;
    let mut out = String::new();
    out.push_str(&format!(
        "FRAME {idx} raw_size={} data_size={} data_md5={:016x}\n",
        raw_size,
        frame.data.len(),
        fnv1a(&frame.data)
    ));
    macro_rules! u {
        ($f:ident) => {
            out.push_str(&format!("{}={}\n", stringify!($f), h.$f));
        };
    }
    macro_rules! i {
        ($f:ident) => {
            out.push_str(&format!("{}={}\n", stringify!($f), h.$f));
        };
    }
    macro_rules! hex {
        ($name:literal, $slice:expr) => {
            out.push_str(&format!("{} {}\n", $name, hex_bytes($slice)));
        };
    }
    u!(frame_type);
    u!(profile);
    u!(show_frame);
    out.push_str(&format!(
        "first_partition_length_in_bytes={}\n",
        h.first_partition_length_in_bytes
    ));
    u!(width);
    u!(horizontal_scale);
    u!(height);
    u!(vertical_scale);
    u!(color_space);
    u!(clamping_type);
    u!(segmentation_enable);
    u!(update_segment_map);
    u!(update_segment_feature_data);
    u!(segment_feature_mode);
    hex!("segment_qp_update", &h.segment_qp_update);
    out.push_str(&format!("segment_qp {}\n", signed_csv(&h.segment_qp)));
    hex!(
        "segment_loop_filter_level_update",
        &h.segment_loop_filter_level_update
    );
    out.push_str(&format!(
        "segment_loop_filter_level {}\n",
        signed_csv(&h.segment_loop_filter_level)
    ));
    hex!("segment_probs_update", &h.segment_probs_update);
    hex!("segment_probs", &h.segment_probs);
    u!(loop_filter_type);
    u!(loop_filter_level);
    u!(loop_filter_sharpness);
    u!(mode_ref_lf_delta_enable);
    u!(mode_ref_lf_delta_update);
    hex!("ref_lf_deltas_update", &h.ref_lf_deltas_update);
    out.push_str(&format!("ref_lf_deltas {}\n", signed_csv(&h.ref_lf_deltas)));
    hex!("mode_lf_deltas_update", &h.mode_lf_deltas_update);
    out.push_str(&format!(
        "mode_lf_deltas {}\n",
        signed_csv(&h.mode_lf_deltas)
    ));
    u!(log2_token_partitions);
    u!(base_qindex);
    u!(y1dc_delta_q_present);
    i!(y1dc_delta_q);
    u!(y2dc_delta_q_present);
    i!(y2dc_delta_q);
    u!(y2ac_delta_q_present);
    i!(y2ac_delta_q);
    u!(uvdc_delta_q_present);
    i!(uvdc_delta_q);
    u!(uvac_delta_q_present);
    i!(uvac_delta_q);
    u!(refresh_golden_frame);
    u!(refresh_alternate_frame);
    u!(copy_buffer_to_golden);
    u!(copy_buffer_to_alternate);
    u!(ref_frame_sign_bias_golden);
    u!(ref_frame_sign_bias_alternate);
    u!(refresh_last_frame);
    u!(refresh_entropy_probs);
    let coeff_upd: Vec<u8> = h
        .coeff_prob_update
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .copied()
        .collect();
    let coeff: Vec<u8> = h
        .coeff_prob
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .copied()
        .collect();
    hex!("coeff_prob_update", &coeff_upd);
    hex!("coeff_prob", &coeff);
    u!(mb_no_skip_coeff);
    u!(prob_skip_false);
    u!(prob_intra);
    u!(prob_last);
    u!(prob_golden);
    u!(intra_16x16_prob_update);
    hex!("intra_16x16_prob", &h.intra_16x16_prob);
    u!(intra_chrome_prob_update);
    hex!("intra_chrome_prob", &h.intra_chrome_prob);
    let mv_upd: Vec<u8> = h.mv_prob_update.iter().flatten().copied().collect();
    let mv: Vec<u8> = h.mv_prob.iter().flatten().copied().collect();
    hex!("mv_prob_update", &mv_upd);
    hex!("mv_prob", &mv);
    out
}

fn cbs_vp8_dump(name: &str) -> String {
    let data = fixture("cbs_vp8", &format!("{name}.ivf"));
    let frames = ivf_frames(&data);
    let mut out = String::new();
    out.push_str(&format!("IVF nb={}\n", frames.len()));

    for (i, frame) in frames.iter().enumerate() {
        let units = cbs_vp8_split_fragment(frame);
        let mut parsed: Vec<Vp8RawFrame> = Vec::new();
        let mut read_ret = 0i32;
        match units {
            Ok(ref units) => {
                for unit in units {
                    match cbs_vp8_read_unit(unit) {
                        Ok(fr) => parsed.push(fr),
                        Err(e) => {
                            read_ret = e;
                            break;
                        }
                    }
                }
            }
            Err(e) => read_ret = e,
        }
        let n_units = match &units {
            Ok(u) => u.len(),
            Err(_) => 0,
        };
        out.push_str(&format!(
            "FRAME {i} size={} read={} units={}\n",
            frame.len(),
            read_ret,
            n_units
        ));
        if read_ret >= 0 {
            for (u, fr) in parsed.iter().enumerate() {
                let raw_size = units.as_ref().unwrap()[u].len();
                out.push_str(&format!("UNIT {u} type=0 data_size={raw_size}\n"));
                out.push_str(&dump_vp8_frame(i, raw_size, fr));
            }
            let write_ret = match cbs_vp8_write_unit(&parsed[0]) {
                Ok(_) => 0,
                Err(e) => e,
            };
            assert_eq!(write_ret, AVERROR_PATCHWELCOME);
            assert_eq!(
                cbs_vp8_assemble_fragment(&parsed),
                Err(AVERROR_PATCHWELCOME)
            );
            out.push_str(&format!("WRITE ret={write_ret}\n"));
        }
    }
    out
}

#[test]
fn cbs_vp8_matches_upstream_c() {
    for name in CBS_VP8_STREAMS {
        let got = cbs_vp8_dump(name);
        let expected = fixture_text("cbs_vp8", &format!("oracle_{name}.txt"));
        assert_eq!(got, expected, "{name}: cbs_vp8 dump");
    }
}

#[test]
fn cbs_vp8_split_and_errors() {
    assert_eq!(cbs_vp8_split_fragment(&[]), Err(AVERROR_INVALIDDATA));
    let data = fixture("cbs_vp8", "vp8.ivf");
    let frames = ivf_frames(&data);
    assert_eq!(cbs_vp8_split_fragment(&frames[0]).unwrap().len(), 1);
    assert_eq!(cbs_vp8_split_fragment(&frames[0]).unwrap()[0], frames[0]);
}

// ---------------------------------------------------------------------------
// cbs_vp9.c
// ---------------------------------------------------------------------------

const CBS_VP9_STREAMS: &[&str] = &[
    "vp9",
    "vp9_small",
    "vp9_444",
    "vp9_10",
    "vp9_444_10",
    "vp9_lag",
    "vp9_super2",
    "vp9_super3",
];

fn dump_vp9_header(idx: usize, raw_size: usize, frame: &Vp9RawFrame) -> String {
    let h = &frame.header;
    let mut out = String::new();
    out.push_str(&format!(
        "FRAME {idx} raw_size={} data_size={} data_md5={:016x}\n",
        raw_size,
        frame.data.len(),
        fnv1a(&frame.data)
    ));
    macro_rules! u {
        ($f:ident) => {
            out.push_str(&format!("{}={}\n", stringify!($f), h.$f));
        };
    }
    macro_rules! i {
        ($f:ident) => {
            out.push_str(&format!("{}={}\n", stringify!($f), h.$f));
        };
    }
    macro_rules! hex {
        ($name:literal, $slice:expr) => {
            out.push_str(&format!("{} {}\n", $name, hex_bytes($slice)));
        };
    }
    u!(frame_marker);
    u!(profile_low_bit);
    u!(profile_high_bit);
    u!(show_existing_frame);
    u!(frame_to_show_map_idx);
    u!(frame_type);
    u!(show_frame);
    u!(error_resilient_mode);
    u!(ten_or_twelve_bit);
    u!(color_space);
    u!(color_range);
    u!(subsampling_x);
    u!(subsampling_y);
    u!(refresh_frame_flags);
    u!(intra_only);
    u!(reset_frame_context);
    hex!("ref_frame_idx", &h.ref_frame_idx);
    hex!("ref_frame_sign_bias", &h.ref_frame_sign_bias);
    u!(allow_high_precision_mv);
    u!(refresh_frame_context);
    u!(frame_parallel_decoding_mode);
    u!(frame_context_idx);
    hex!("found_ref", &h.found_ref);
    u!(frame_width_minus_1);
    u!(frame_height_minus_1);
    u!(render_and_frame_size_different);
    u!(render_width_minus_1);
    u!(render_height_minus_1);
    u!(is_filter_switchable);
    u!(raw_interpolation_filter_type);
    u!(loop_filter_level);
    u!(loop_filter_sharpness);
    u!(loop_filter_delta_enabled);
    u!(loop_filter_delta_update);
    hex!("update_ref_delta", &h.update_ref_delta);
    out.push_str(&format!(
        "loop_filter_ref_deltas {}\n",
        signed_csv(&h.loop_filter_ref_deltas)
    ));
    hex!("update_mode_delta", &h.update_mode_delta);
    out.push_str(&format!(
        "loop_filter_mode_deltas {}\n",
        signed_csv(&h.loop_filter_mode_deltas)
    ));
    u!(base_q_idx);
    i!(delta_q_y_dc);
    i!(delta_q_uv_dc);
    i!(delta_q_uv_ac);
    u!(segmentation_enabled);
    u!(segmentation_update_map);
    hex!("segmentation_tree_probs", &h.segmentation_tree_probs);
    u!(segmentation_temporal_update);
    hex!("segmentation_pred_prob", &h.segmentation_pred_prob);
    u!(segmentation_update_data);
    u!(segmentation_abs_or_delta_update);
    let feat_enabled: Vec<u8> = h.feature_enabled.iter().flatten().copied().collect();
    let feat_value: Vec<u8> = h.feature_value.iter().flatten().copied().collect();
    let feat_sign: Vec<u8> = h.feature_sign.iter().flatten().copied().collect();
    hex!("feature_enabled", &feat_enabled);
    hex!("feature_value", &feat_value);
    hex!("feature_sign", &feat_sign);
    u!(tile_cols_log2);
    u!(tile_rows_log2);
    u!(header_size_in_bytes);
    out
}

fn dump_vp9_ctx(ctx: &Vp9CbsContext) -> String {
    let mut out = String::new();
    out.push_str(&format!("CTX profile={}\n", ctx.profile));
    out.push_str(&format!(
        "CTX mi_cols={} mi_rows={} sb64_cols={} sb64_rows={}\n",
        ctx.mi_cols, ctx.mi_rows, ctx.sb64_cols, ctx.sb64_rows
    ));
    out.push_str(&format!(
        "CTX frame_width={} frame_height={} subsampling_x={} subsampling_y={} bit_depth={}\n",
        ctx.frame_width, ctx.frame_height, ctx.subsampling_x, ctx.subsampling_y, ctx.bit_depth
    ));
    out.push_str(&format!(
        "CTX loop_filter_ref_deltas {}\n",
        signed_csv(&ctx.loop_filter_ref_deltas)
    ));
    out.push_str(&format!(
        "CTX loop_filter_mode_deltas {}\n",
        signed_csv(&ctx.loop_filter_mode_deltas)
    ));
    out.push_str(&format!(
        "CTX segmentation_tree_probs {}\n",
        hex_bytes(&ctx.segmentation_tree_probs)
    ));
    out.push_str(&format!(
        "CTX segmentation_pred_prob {}\n",
        hex_bytes(&ctx.segmentation_pred_prob)
    ));
    let feat_enabled: Vec<u8> = ctx.feature_enabled.iter().flatten().copied().collect();
    let feat_value: Vec<u8> = ctx.feature_value.iter().flatten().copied().collect();
    let feat_sign: Vec<u8> = ctx.feature_sign.iter().flatten().copied().collect();
    out.push_str(&format!(
        "CTX feature_enabled {}\n",
        hex_bytes(&feat_enabled)
    ));
    out.push_str(&format!("CTX feature_value {}\n", hex_bytes(&feat_value)));
    out.push_str(&format!("CTX feature_sign {}\n", hex_bytes(&feat_sign)));
    for (i, r) in ctx.ref_frames.iter().enumerate() {
        out.push_str(&format!(
            "CTX ref[{i}] w={} h={} sx={} sy={} bd={}\n",
            r.frame_width, r.frame_height, r.subsampling_x, r.subsampling_y, r.bit_depth
        ));
    }
    out
}

fn cbs_vp9_dump(name: &str) -> String {
    let data = fixture("cbs_vp9", &format!("{name}.ivf"));
    let frames = ivf_frames(&data);
    let mut out = String::new();
    out.push_str(&format!("IVF nb={}\n", frames.len()));

    let mut ctx = Vp9CbsContext::default();
    for (i, frame) in frames.iter().enumerate() {
        let units = cbs_vp9_split_fragment(frame);
        let mut parsed: Vec<Vp9RawFrame> = Vec::new();
        let mut read_ret = 0i32;
        let mut raw_units: Vec<Vec<u8>> = Vec::new();
        match units {
            Ok(units) => {
                for unit in units {
                    raw_units.push(unit.clone());
                    match cbs_vp9_read_unit(&mut ctx, &unit) {
                        Ok(fr) => parsed.push(fr),
                        Err(e) => {
                            read_ret = e;
                            break;
                        }
                    }
                }
            }
            Err(e) => read_ret = e,
        }
        out.push_str(&format!(
            "FRAME {i} size={} read={} units={}\n",
            frame.len(),
            read_ret,
            raw_units.len()
        ));
        if read_ret >= 0 {
            for (u, fr) in parsed.iter().enumerate() {
                let raw = &raw_units[u];
                out.push_str(&format!(
                    "UNIT {u} type=0 data_size={} data_md5={:016x}\n",
                    raw.len(),
                    fnv1a(raw)
                ));
                out.push_str(&dump_vp9_header(i, raw.len(), fr));
            }
            out.push_str(&dump_vp9_ctx(&ctx));

            let written = cbs_vp9_assemble_fragment(&mut ctx, &parsed)
                .unwrap_or_else(|e| panic!("{name} frame {i}: write failed {e}"));
            assert_eq!(
                written, *frame,
                "{name} frame {i}: assembled bytes must equal the input"
            );
            out.push_str(&format!(
                "WRITE ret=0 size={} md5={:016x}\n",
                written.len(),
                fnv1a(&written)
            ));
        }
    }
    out
}

#[test]
fn cbs_vp9_matches_upstream_c() {
    for name in CBS_VP9_STREAMS {
        let got = cbs_vp9_dump(name);
        let expected = fixture_text("cbs_vp9", &format!("oracle_{name}.txt"));
        assert_eq!(got, expected, "{name}: cbs_vp9 dump");
    }
}

#[test]
fn cbs_vp9_superframe_and_roundtrip() {
    // Superframe split sizes match the original frames.
    let base = fixture("cbs_vp9", "vp9.ivf");
    let base_frames = ivf_frames(&base);
    let super2 = fixture("cbs_vp9", "vp9_super2.ivf");
    let sf2 = ivf_frames(&super2);
    assert_eq!(sf2.len(), 1);
    let units = cbs_vp9_split_fragment(&sf2[0]).unwrap();
    assert_eq!(units.len(), 2);
    assert_eq!(units[0], base_frames[0]);
    assert_eq!(units[1], base_frames[1]);

    let super3 = fixture("cbs_vp9", "vp9_super3.ivf");
    let sf3 = ivf_frames(&super3);
    let units3 = cbs_vp9_split_fragment(&sf3[0]).unwrap();
    assert_eq!(units3.len(), 3);
    assert_eq!(units3[0], base_frames[0]);
    assert_eq!(units3[1], base_frames[1]);
    assert_eq!(units3[2], base_frames[2]);

    // Golden byte vector: read + write of the first VP9 key frame is
    // byte-identical and starts with the fixed VP9 frame marker/sync.
    let mut ctx = Vp9CbsContext::default();
    let first = &base_frames[0];
    assert_eq!(&first[..4], &[0x82, 0x49, 0x83, 0x42]);
    let fr = cbs_vp9_read_unit(&mut ctx, first).unwrap();
    let mut ctx2 = Vp9CbsContext::default();
    let written = cbs_vp9_write_unit(&mut ctx2, &fr).unwrap();
    assert_eq!(written, *first);

    // The assembled superframe of all 3 frames equals the fixture superframe.
    let mut ctx3 = Vp9CbsContext::default();
    let mut frames = Vec::new();
    for f in &base_frames[..3] {
        frames.push(cbs_vp9_read_unit(&mut ctx3, f).unwrap());
    }
    let assembled = cbs_vp9_assemble_fragment(&mut ctx3, &frames).unwrap();
    assert_eq!(assembled, sf3[0]);

    // flush() clears the reference frame state.
    let mut ctx4 = Vp9CbsContext::default();
    let _ = cbs_vp9_read_unit(&mut ctx4, first).unwrap();
    assert!(ctx4.ref_frames.iter().any(|r| r.frame_width != 0));
    rustmpeg_codecs_image::cbs_vp9::flush(&mut ctx4);
    assert!(ctx4.ref_frames.iter().all(|r| r.frame_width == 0));

    // Superframe assembly of tiny units exercises the one-byte frame size
    // length path and is pinned as a golden byte vector.
    let tiny = vec![vec![0x88u8], vec![0x88, 0x00]];
    let sf = rustmpeg_codecs_image::cbs_vp9::assemble_units(&tiny).unwrap();
    assert_eq!(sf, vec![0x88, 0x88, 0x00, 0xc1, 0x01, 0x02, 0xc1]);
    assert_eq!(cbs_vp9_split_fragment(&sf).unwrap(), tiny);

    let tiny2 = vec![vec![0x88u8], vec![0x8c]];
    let sf2 = rustmpeg_codecs_image::cbs_vp9::assemble_units(&tiny2).unwrap();
    assert_eq!(sf2, vec![0x88, 0x8c, 0xc1, 0x01, 0x01, 0xc1]);
    assert_eq!(cbs_vp9_split_fragment(&sf2).unwrap(), tiny2);

    // More than 8 frames cannot be assembled.
    let nine = vec![vec![0x88u8]; 9];
    assert_eq!(
        rustmpeg_codecs_image::cbs_vp9::assemble_units(&nine),
        Err(-22)
    );

    // Out-of-range header field on write returns AVERROR_INVALIDDATA.
    let mut bad = fr.clone();
    bad.header.frame_marker = 4;
    assert_eq!(
        cbs_vp9_write_unit(&mut Vp9CbsContext::default(), &bad),
        Err(AVERROR_INVALIDDATA)
    );

    // Show-existing frames parse and round-trip byte-identically.
    let mut ctx5 = Vp9CbsContext::default();
    for bytes in [
        &[0x88u8][..],
        &[0x88u8, 0x00][..],
        &[0x8cu8][..],
        &[0xb4, 0x00][..],
    ] {
        let f = cbs_vp9_read_unit(&mut ctx5, bytes).unwrap();
        assert_eq!(f.header.show_existing_frame, 1);
        let mut wctx = Vp9CbsContext::default();
        assert_eq!(cbs_vp9_write_unit(&mut wctx, &f).unwrap(), bytes);
    }
}

// ---------------------------------------------------------------------------
// Truncated / mutated / random packet cases, oracle-checked against C
// ---------------------------------------------------------------------------

/// Read a `u32 count` + repeated (`u32 len` + bytes) case file.
fn read_cases(dir: &str, name: &str) -> Vec<Vec<u8>> {
    let data = fixture(dir, name);
    let rd32 =
        |p: usize| -> u32 { u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) };
    let n = rd32(0) as usize;
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = rd32(pos) as usize;
        pos += 4;
        out.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    assert_eq!(pos, data.len(), "{dir}/{name}: trailing bytes");
    out
}

#[test]
fn vp8_parser_edge_cases_match_upstream_c() {
    let cases = read_cases("vp8_parser", "vp8_cases.bin");
    let mut out = String::new();
    for (i, c) in cases.iter().enumerate() {
        let mut p = Vp8Parser::new();
        let (consumed, pkt) = p.parse(c).expect("vp8 parse");
        let payload = pkt.as_ref().map(|x| x.data()).unwrap_or(&[]);
        out.push_str(&format!(
            "CASE {i} size={} ret={} out_size={} out_md5={:016x} profile={} key={} pict={} format={} field={} struct={} width={} height={} cw={} ch={}\n",
            c.len(),
            consumed,
            payload.len(),
            fnv1a(payload),
            p.profile,
            p.key_frame,
            p.pict_type,
            p.format,
            p.field_order,
            p.picture_structure,
            p.width,
            p.height,
            p.coded_width,
            p.coded_height,
        ));
    }
    let expected = fixture_text("vp8_parser", "oracle_vp8_parser_cases.txt");
    assert_eq!(out, expected, "vp8_parser edge cases");
}

#[test]
fn vp9_parser_edge_cases_match_upstream_c() {
    let cases = read_cases("vp9_parser", "vp9_cases.bin");
    let mut out = String::new();
    for (i, c) in cases.iter().enumerate() {
        let mut p = Vp9Parser::new();
        let (consumed, pkt) = p.parse(c).expect("vp9 parse");
        let payload = pkt.as_ref().map(|x| x.data()).unwrap_or(&[]);
        // vp9_parser.c never writes format/field_order/picture_structure or
        // the dimensions, so they keep the av_parser_init values
        // (format = -1, the rest zero).
        out.push_str(&format!(
            "CASE {i} size={} ret={} out_size={} out_md5={:016x} profile={} key={} pict={} format=-1 field=0 struct=0 width=0 height=0 cw=0 ch=0\n",
            c.len(),
            consumed,
            payload.len(),
            fnv1a(payload),
            p.profile,
            p.key_frame,
            p.pict_type,
        ));
    }
    let expected = fixture_text("vp9_parser", "oracle_vp9_parser_cases.txt");
    assert_eq!(out, expected, "vp9_parser edge cases");
}

#[test]
fn cbs_vp8_edge_cases_match_upstream_c() {
    let cases = read_cases("cbs_vp8", "vp8_cases.bin");
    let mut out = String::new();
    for (i, c) in cases.iter().enumerate() {
        let split = cbs_vp8_split_fragment(c);
        let (raw_units, mut read_ret) = match split {
            Ok(u) => (u, 0i32),
            Err(e) => (Vec::new(), e),
        };
        let mut parsed: Vec<Vp8RawFrame> = Vec::new();
        if read_ret == 0 {
            for u in &raw_units {
                match cbs_vp8_read_unit(u) {
                    Ok(fr) => parsed.push(fr),
                    Err(e) => {
                        read_ret = e;
                        break;
                    }
                }
            }
        }
        out.push_str(&format!(
            "CASE {i} size={} read={} units={}\n",
            c.len(),
            read_ret,
            raw_units.len()
        ));
        if read_ret >= 0 {
            for (u, fr) in parsed.iter().enumerate() {
                let raw_size = raw_units[u].len();
                out.push_str(&format!("UNIT {u} type=0 data_size={raw_size}\n"));
                out.push_str(&dump_vp8_frame(i, raw_size, fr));
            }
            let write_ret = cbs_vp8_write_unit(&parsed[0]).err().unwrap_or(0);
            out.push_str(&format!("WRITE ret={write_ret}\n"));
        }
    }
    let expected = fixture_text("cbs_vp8", "oracle_cbs_vp8_cases.txt");
    assert_eq!(out, expected, "cbs_vp8 edge cases");
}

#[test]
fn cbs_vp9_edge_cases_match_upstream_c() {
    let cases = read_cases("cbs_vp9", "vp9_cases.bin");
    let mut out = String::new();
    for (i, c) in cases.iter().enumerate() {
        let mut ctx = Vp9CbsContext::default();
        let split = cbs_vp9_split_fragment(c);
        let (raw_units, mut read_ret) = match split {
            Ok(u) => (u, 0i32),
            Err(e) => (Vec::new(), e),
        };
        let mut parsed: Vec<Vp9RawFrame> = Vec::new();
        if read_ret == 0 {
            for u in &raw_units {
                match cbs_vp9_read_unit(&mut ctx, u) {
                    Ok(fr) => parsed.push(fr),
                    Err(e) => {
                        read_ret = e;
                        break;
                    }
                }
            }
        }
        out.push_str(&format!(
            "CASE {i} size={} read={} units={}\n",
            c.len(),
            read_ret,
            raw_units.len()
        ));
        if read_ret >= 0 {
            for (u, fr) in parsed.iter().enumerate() {
                let raw = &raw_units[u];
                out.push_str(&format!(
                    "UNIT {u} type=0 data_size={} data_md5={:016x}\n",
                    raw.len(),
                    fnv1a(raw)
                ));
                out.push_str(&dump_vp9_header(i, raw.len(), fr));
            }
            out.push_str(&dump_vp9_ctx(&ctx));
            match cbs_vp9_assemble_fragment(&mut ctx, &parsed) {
                Ok(w) => out.push_str(&format!(
                    "WRITE ret=0 size={} md5={:016x}\n",
                    w.len(),
                    fnv1a(&w)
                )),
                Err(e) => out.push_str(&format!("WRITE ret={e} size=0 md5={:016x}\n", fnv1a(&[]))),
            }
        }
    }
    let expected = fixture_text("cbs_vp9", "oracle_cbs_vp9_cases.txt");
    assert_eq!(out, expected, "cbs_vp9 edge cases");
}

// ---------------------------------------------------------------------------
// Truncation / random input never panics
// ---------------------------------------------------------------------------

fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

#[test]
fn all_modules_never_panic_on_truncated_or_random_input() {
    let mut samples: Vec<Vec<u8>> = Vec::new();

    for (dir, name) in [
        ("vp8_parser", "vp8_small.ivf"),
        ("vp8_parser", "vp8_odd.ivf"),
        ("cbs_vp8", "vp8_small.ivf"),
        ("cbs_vp8", "vp8_odd.ivf"),
        ("vp9_parser", "vp9_small.ivf"),
        ("cbs_vp9", "vp9_small.ivf"),
        ("cbs_vp9", "vp9_super2.ivf"),
    ] {
        let frames = ivf_frames(&fixture(dir, name));
        for frame in &frames {
            for cut in [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                frame.len() / 2,
                frame.len() - 1,
            ] {
                let cut = cut.min(frame.len());
                samples.push(frame[..cut].to_vec());
            }
            // Byte mutations in the header area and near the tail.
            for &off in &[0usize, 1, 2, 3, 4, 5, 8, 16, frame.len().saturating_sub(1)] {
                if off < frame.len() {
                    let mut m = frame.clone();
                    m[off] ^= 0xa5;
                    samples.push(m);
                }
            }
        }
    }
    for seed in 0..32u64 {
        samples.push(lcg_bytes(seed + 17, (seed as usize * 13) % 400));
    }

    for s in &samples {
        let mut p8 = Vp8Parser::new();
        let _ = p8.parse(s);
        let mut p9 = Vp9Parser::new();
        let _ = p9.parse(s);
        let _ = cbs_vp8_split_fragment(s);
        let _ = cbs_vp8_read_unit(s);
        let _ = cbs_vp9_split_fragment(s);
        let mut ctx = Vp9CbsContext::default();
        match cbs_vp9_read_unit(&mut ctx, s) {
            Ok(fr) => {
                let _ = cbs_vp9_write_unit(&mut ctx, &fr);
                let _ = cbs_vp9_assemble_fragment(&mut ctx, std::slice::from_ref(&fr));
            }
            Err(_) => {}
        }
        // Arbitrary superframe-ish tails and marker values.
        if !s.is_empty() {
            let mut t = s.clone();
            let last = t.len() - 1;
            t[last] = 0xc0;
            let _ = cbs_vp9_split_fragment(&t);
        }
    }

    // Parser trait edge cases: empty input consumes nothing and emits no
    // packet; cbs_vp8 rejects empty input like C.
    assert!(Vp8Parser::new().parse(&[]).unwrap().1.is_none());
    assert!(Vp9Parser::new().parse(&[]).unwrap().1.is_none());
    assert_eq!(cbs_vp8_split_fragment(&[]), Err(AVERROR_INVALIDDATA));
    assert_eq!(cbs_vp9_split_fragment(&[]), Err(AVERROR_INVALIDDATA));
    assert_eq!(cbs_vp8_read_unit(&[]), Err(AVERROR_INVALIDDATA));

    // GetBitContext is still imported and used to pin golden behaviour of the
    // checked zero-fill reader that vp9_parser relies on.
    let mut gb = GetBitContext::init_get_bits(&[]);
    assert_eq!(gb.get_bits1(), 0);
}
