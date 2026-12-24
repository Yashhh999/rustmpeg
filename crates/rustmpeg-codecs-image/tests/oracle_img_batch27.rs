//! Batch 27 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; no ffmpeg binary is needed at test
//! time.
//!
//! * `mss34dsp.c` - `ff_mss34_gen_quant_mat` / `ff_mss34_dct_put`. The
//!   upstream C file was compiled with gcc 15.2 and driven over 18
//!   quantisation-matrix cases (quality 1..100, luma/chroma) and 160 DCT cases
//!   (random blocks over several magnitudes, extreme i32 values, four strides
//!   and non-zero destination offsets). `tests/mss34dsp/cases.bin` records the
//!   C outputs for blocks, mutated blocks and full destination buffers.
//! * `proresenc_kostya_common.c` - the shared ProRes KS encoder init, frame
//!   header and picture header. The upstream C file was compiled with gcc 15.2
//!   and driven over 35 configurations (all six profiles + auto, the three
//!   supported pixel formats, slice sizes, quantiser matrices, forced
//!   quantiser, alpha bits, 4:2:2/4:4:4, interlaced, colour primaries/TRC/
//!   matrix, top-field-first, and the upstream error paths).
//!   `tests/proresenc_kostya_common/cases.txt` records every output field,
//!   quantiser tables, frame-header and picture-header bytes.
//! * `dirac_parser.c` - the Dirac/VC-2 parser. `tests/dirac_parser/dirac2.vc2`
//!   is a real 2-frame 64x48 yuv420p VC-2 stream encoded by ffmpeg 9.1.
//!   `tests/dirac_parser/cases.bin` records the upstream C parser's return
//!   value, output buffer, parser state and timing fields for every call over
//!   67 chunking/truncation/timestamp/complete-frames/garbage scenarios.
//! * `vc2enc.c` - the SMPTE VC-2 encoder. `tests/vc2enc/*.in` are raw frames
//!   and `*.ref` the exact rawvideo bytes produced by ffmpeg 9.1
//!   (`-c:v vc2 -b:v ... -flags +bitexact ...`; see
//!   `tests/vc2enc/README.md`). The encoder must produce BYTE-IDENTICAL
//!   packets for 2 frames (yuv420p, including picture-number state), 10-bit
//!   4:2:2 with 5/3 wavelet/color QM, 8-bit 4:4:4 Haar/flat QM, 12-bit with
//!   Haar-noshift/depth 1, the QCIF base-video-format strict path and the
//!   non-bitexact auxiliary ident path.
//!
//! Every codec is also fed truncated / random input to prove it never panics.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DIRAC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::dirac_parser::{
    DiracParser, DiracParserOutput, AV_PICTURE_TYPE_I, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_image::mss34dsp::{ff_mss34_dct_put, ff_mss34_gen_quant_mat};
use rustmpeg_codecs_image::proresenc_kostya_common::{
    ff_prores_kostya_encode_init, ff_prores_kostya_write_frame_header,
    ff_prores_kostya_write_picture_header, ProresCommonContext, ProresCommonInput,
    ProresFrameHeaderParams,
};
use rustmpeg_codecs_image::vc2enc::{Vc2EncOptions, Vc2Encoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, AVERROR_EOF};

const DIR: &str = env!("CARGO_MANIFEST_DIR");

fn fixture(path: &str) -> Vec<u8> {
    let full = format!("{DIR}/tests/{path}");
    std::fs::read(&full).unwrap_or_else(|e| panic!("read {full}: {e}"))
}

fn fixture_text(path: &str) -> String {
    String::from_utf8(fixture(path)).expect("utf8 fixture")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert!(s.len() % 2 == 0, "hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).expect("hex"))
        .collect()
}

fn hex_bytes_vec(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len() * 2);
    for b in data {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------------------
// mss34dsp.c
// ---------------------------------------------------------------------------

fn u32_at(data: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    v
}

fn i32_at(data: &[u8], pos: &mut usize) -> i32 {
    u32_at(data, pos) as i32
}

fn i64_at(data: &[u8], pos: &mut usize) -> i64 {
    let v = i64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos += 8;
    v
}

#[test]
fn mss34_gen_quant_mat_matches_c() {
    let data = fixture("mss34dsp/cases.bin");
    let mut pos = 0usize;
    let nq = u32_at(&data, &mut pos) as usize;
    assert_eq!(nq, 9);
    for _ in 0..nq * 2 {
        let quality = i32_at(&data, &mut pos);
        let luma = i32_at(&data, &mut pos);
        let mut expected = [0u16; 64];
        for e in &mut expected {
            *e = u16::from_le_bytes([data[pos], data[pos + 1]]);
            pos += 2;
        }
        let mut got = [0u16; 64];
        ff_mss34_gen_quant_mat(&mut got, quality, luma != 0);
        assert_eq!(
            got, expected,
            "ff_mss34_gen_quant_mat(quality={quality}, luma={luma})"
        );
    }
}

#[test]
fn mss34_dct_put_matches_c() {
    let data = fixture("mss34dsp/cases.bin");
    let nd = u32::from_le_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]) as usize;
    assert_eq!(nd, 160);

    let mut pos = 0usize;
    let nq = u32_at(&data, &mut pos) as usize;
    for _ in 0..nq * 2 {
        pos += 4 + 4 + 64 * 2;
    }

    for case in 0..nd {
        let mut input = [0i32; 64];
        for v in &mut input {
            *v = i32_at(&data, &mut pos);
        }
        let stride = i32_at(&data, &mut pos);
        let off = i32_at(&data, &mut pos);
        let total = i32_at(&data, &mut pos);
        let meta_case = i32_at(&data, &mut pos);
        assert_eq!(meta_case as usize, case);
        let mut expected_block = [0i32; 64];
        for v in &mut expected_block {
            *v = i32_at(&data, &mut pos);
        }
        let expected_dst = data[pos..pos + total as usize].to_vec();
        pos += total as usize;

        let mut block = input;
        let mut dst = vec![0xA5u8; total as usize];
        ff_mss34_dct_put(&mut dst[off as usize..], stride as usize, &mut block);
        assert_eq!(block, expected_block, "case {case}: block output");
        assert_eq!(dst, expected_dst, "case {case}: destination bytes");
    }
    assert_eq!(pos + 4, data.len(), "fixture fully consumed");
}

#[test]
fn mss34_dct_put_short_destination_never_panics() {
    for len in 0..16usize {
        let mut block = [123_456i32; 64];
        let mut dst = vec![0u8; len];
        ff_mss34_dct_put(&mut dst, 17, &mut block);
    }
    let mut q = [0u16; 64];
    // quality 0 is undefined in C (division by zero); the safe port treats it
    // as 1 and never panics.
    ff_mss34_gen_quant_mat(&mut q, 0, true);
    let _ = q[0];
}

// ---------------------------------------------------------------------------
// proresenc_kostya_common.c
// ---------------------------------------------------------------------------

fn hash_i16_array(data: &[[i16; 64]; 16]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for row in data {
        for &v in row {
            let u = v as u16;
            h ^= u64::from(u & 0xff);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^= u64::from(u >> 8);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[test]
fn prores_kostya_common_matches_c() {
    let text = fixture_text("proresenc_kostya_common/cases.txt");
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut i = 0usize;
    let mut ncases = 0usize;

    while i < lines.len() {
        let case_parts: Vec<&str> = lines[i].split(' ').collect();
        assert_eq!(case_parts[0], "CASE");
        assert_eq!(case_parts.len(), 17, "CASE line fields");
        let idx: usize = case_parts[1].parse().unwrap();
        assert_eq!(idx, ncases);
        let w: i32 = case_parts[2].parse().unwrap();
        let h: i32 = case_parts[3].parse().unwrap();
        let pix: i32 = case_parts[4].parse().unwrap();
        let mps: i32 = case_parts[5].parse().unwrap();
        let profile: i32 = case_parts[6].parse().unwrap();
        let qsel: i32 = case_parts[7].parse().unwrap();
        let bpm: i32 = case_parts[8].parse().unwrap();
        let alpha: i32 = case_parts[9].parse().unwrap();
        let gq: i32 = case_parts[10].parse().unwrap();
        let inter: i32 = case_parts[11].parse().unwrap();
        let primaries: i32 = case_parts[12].parse().unwrap();
        let trc: i32 = case_parts[13].parse().unwrap();
        let space: i32 = case_parts[14].parse().unwrap();
        let top: i32 = case_parts[15].parse().unwrap();
        let vendor_str = case_parts[16];

        let ret_line: Vec<&str> = lines[i + 1].split_whitespace().collect();
        assert_eq!(ret_line[0], "RET");
        let expected_ret: i32 = ret_line[1].parse().unwrap();

        let mut vendor = [0u8; 4];
        let vb = vendor_str.as_bytes();
        if vb.len() == 4 {
            vendor.copy_from_slice(vb);
        }
        let input = ProresCommonInput {
            width: w,
            height: h,
            pix_fmt: pix,
            mbs_per_slice: mps,
            profile,
            quant_sel: qsel,
            bits_per_mb: bpm,
            alpha_bits: alpha,
            global_quality: gq,
            interlaced: inter != 0,
            vendor,
        };
        let mut ctx = ProresCommonContext::default();
        let got = ff_prores_kostya_encode_init(&mut ctx, &input);
        if expected_ret != 0 {
            assert_eq!(got, Err(expected_ret), "case {idx}: init error");
            i += 2;
            ncases += 1;
            continue;
        }
        assert_eq!(got, Ok(()), "case {idx}: init");

        i += 2;
        let ctx_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(ctx_line[0], "CTX");
        let cv: Vec<i64> = ctx_line[1..]
            .iter()
            .map(|s| {
                if s.len() == 8 && s.chars().any(|c| c.is_ascii_hexdigit()) && s.contains(['a', 'b', 'c', 'd', 'e', 'f']) {
                    i64::from_str_radix(s, 16).unwrap()
                } else {
                    s.parse::<i64>().unwrap()
                }
            })
            .collect();
        // Fields 15, 16, 18 are hex-formatted with %08x in the C dump; parse
        // the whole CTX line manually by field index instead.
        let parse_field = |k: usize| -> i64 {
            let s = ctx_line[1 + k];
            if matches!(k, 14 | 17) {
                i64::from_str_radix(s, 16).unwrap()
            } else {
                s.parse::<i64>().unwrap()
            }
        };
        let _ = cv;
        assert_eq!(i64::from(ctx.profile), parse_field(0));
        assert_eq!(i64::from(ctx.mb_width), parse_field(1));
        assert_eq!(i64::from(ctx.mb_height), parse_field(2));
        assert_eq!(i64::from(ctx.mbs_per_slice), parse_field(3));
        assert_eq!(i64::from(ctx.chroma_factor), parse_field(4));
        assert_eq!(i64::from(ctx.slices_width), parse_field(5));
        assert_eq!(i64::from(ctx.slices_per_picture), parse_field(6));
        assert_eq!(i64::from(ctx.pictures_per_frame), parse_field(7));
        assert_eq!(i64::from(ctx.num_planes), parse_field(8));
        assert_eq!(i64::from(ctx.bits_per_mb), parse_field(9));
        assert_eq!(i64::from(ctx.force_quant), parse_field(10));
        assert_eq!(i64::from(ctx.alpha_bits), parse_field(11));
        assert_eq!(i64::from(ctx.frame_size_upper_bound), parse_field(12));
        assert_eq!(i64::from(ctx.slice_size_upper_bound), parse_field(13));
        assert_eq!(i64::from(ctx.codec_tag), parse_field(14));
        assert_eq!(i64::from(ctx.bits_per_raw_sample), parse_field(15));
        assert_eq!(i64::from(ctx.bits_per_coded_sample), parse_field(16));
        assert_eq!(i64::from(ctx.profile), parse_field(17));
        assert_eq!(i64::from(ctx.profile_info.tag), parse_field(18));
        assert_eq!(i64::from(ctx.profile_info.min_quant), parse_field(19));
        assert_eq!(i64::from(ctx.profile_info.max_quant), parse_field(20));
        for k in 0..4 {
            assert_eq!(i64::from(ctx.profile_info.br_tab[k]), parse_field(21 + k));
        }
        i += 1;

        let qmat_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(qmat_line[0], "QMAT");
        assert_eq!(hex_bytes_vec(&ctx.quant_mat), qmat_line[1]);
        i += 1;
        let cqmat_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(cqmat_line[0], "CQMAT");
        assert_eq!(hex_bytes_vec(&ctx.quant_chroma_mat), cqmat_line[1]);
        i += 1;
        let scan_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(scan_line[0], "SCAN");
        assert_eq!(hex_bytes_vec(&ctx.scantable), scan_line[1]);
        i += 1;
        let hash_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(hash_line[0], "QHASH");
        assert_eq!(
            format!("{:016x}", hash_i16_array(&ctx.quants)),
            hash_line[1]
        );
        assert_eq!(
            format!("{:016x}", hash_i16_array(&ctx.quants_chroma)),
            hash_line[2]
        );
        i += 1;

        let vpar_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(vpar_line[0], "VPAR");
        let vpar_len: usize = vpar_line[1].parse().unwrap();
        let expected_vpar = hex_bytes(vpar_line[2]);
        assert_eq!(expected_vpar.len(), vpar_len);
        let mut out = vec![0xAAu8; 4];
        let params = ProresFrameHeaderParams {
            width: w,
            height: h,
            chroma_factor: ctx.chroma_factor,
            alpha_bits: ctx.alpha_bits,
            vendor,
            interlaced_dct: inter != 0,
            top_field_first: top != 0,
            color_primaries: primaries,
            color_trc: trc,
            colorspace: space,
            quant_sel: ctx.quant_sel,
            quant_mat: &ctx.quant_mat,
            quant_chroma_mat: &ctx.quant_chroma_mat,
        };
        let end = ff_prores_kostya_write_frame_header(&mut out, &params);
        assert_eq!(end, vpar_len, "case {idx}: vpar length");
        assert_eq!(out, expected_vpar, "case {idx}: frame header bytes");
        i += 1;

        let ppar_line: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(ppar_line[0], "PHPAR");
        let ppar_len: usize = ppar_line[1].parse().unwrap();
        let expected_ppar = hex_bytes(ppar_line[2]);
        let mut pbuf = Vec::new();
        let pend = ff_prores_kostya_write_picture_header(
            &mut pbuf,
            ctx.slices_per_picture,
            ctx.mbs_per_slice,
        );
        assert_eq!(pend, ppar_len, "case {idx}: picture header length");
        assert_eq!(pbuf, expected_ppar, "case {idx}: picture header bytes");
        i += 1;
        ncases += 1;
    }
    assert_eq!(ncases, 35);
}

// ---------------------------------------------------------------------------
// dirac_parser.c
// ---------------------------------------------------------------------------

fn read_dirac_state(
    data: &[u8],
    pos: &mut usize,
) -> (
    u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    u64,
    i64,
    i64,
    i64,
    i64,
    i32,
    i32,
) {
    let state = u32_at(data, pos);
    let is_synced = i32_at(data, pos);
    let sync_offset = i32_at(data, pos);
    let header_bytes_needed = i32_at(data, pos);
    let overread_index = i32_at(data, pos);
    let index = i32_at(data, pos);
    let dirac_unit_size = i32_at(data, pos);
    let buflen = i32_at(data, pos);
    let bhash = i64_at(data, pos) as u64;
    let pts = i64_at(data, pos);
    let dts = i64_at(data, pos);
    let last_pts = i64_at(data, pos);
    let last_dts = i64_at(data, pos);
    let pict_type = i32_at(data, pos);
    let has_b_frames = i32_at(data, pos);
    (
        state,
        is_synced,
        sync_offset,
        header_bytes_needed,
        overread_index,
        index,
        dirac_unit_size,
        buflen,
        bhash,
        pts,
        dts,
        last_pts,
        last_dts,
        pict_type,
        has_b_frames,
    )
}

#[test]
fn dirac_parser_matches_c() {
    let data = fixture("dirac_parser/cases.bin");
    let mut pos = 0usize;
    let ncases = u32_at(&data, &mut pos) as usize;
    assert_eq!(ncases, 67);

    for case_idx in 0..ncases {
        let input_len = u32_at(&data, &mut pos) as usize;
        let input = data[pos..pos + input_len].to_vec();
        pos += input_len;
        let chunk = i32_at(&data, &mut pos);
        let extra_empty = i32_at(&data, &mut pos) as usize;
        let flags = i32_at(&data, &mut pos);
        let pts = i64_at(&data, &mut pos);
        let dts = i64_at(&data, &mut pos);
        let last_pts = i64_at(&data, &mut pos);
        let last_dts = i64_at(&data, &mut pos);
        let pict_type = i32_at(&data, &mut pos);
        let has_b_frames = i32_at(&data, &mut pos);

        let mut p = DiracParser::new();
        p.flags = flags;
        p.pts = pts;
        p.dts = dts;
        p.last_pts = last_pts;
        p.last_dts = last_dts;
        p.pict_type = pict_type;
        p.has_b_frames = has_b_frames;

        // Rebuild the call sequence of the C driver.
        let mut calls: Vec<Vec<u8>> = Vec::new();
        if input_len == 0 {
            calls.push(Vec::new());
        } else {
            let step = if chunk > 0 { chunk as usize } else { input_len };
            let mut off = 0usize;
            while off < input_len {
                let end = (off + step).min(input_len);
                calls.push(input[off..end].to_vec());
                off = end;
            }
        }
        for _ in 0..extra_empty {
            calls.push(Vec::new());
        }

        for (call_idx, call) in calls.iter().enumerate() {
            let ret = i32_at(&data, &mut pos);
            let kind = i32_at(&data, &mut pos);
            let out_len = i32_at(&data, &mut pos) as usize;
            let out_bytes = if kind == 2 && out_len > 0 {
                let b = data[pos..pos + out_len].to_vec();
                pos += out_len;
                Some(b)
            } else {
                None
            };

            let expected_state = read_dirac_state(&data, &mut pos);

            let (got_ret, got_out) = p.parse_buf(call);
            assert_eq!(got_ret, ret, "case {case_idx} call {call_idx}: ret");
            match &got_out {
                DiracParserOutput::None => assert_eq!(kind, 0, "case {case_idx} call {call_idx}: kind"),
                DiracParserOutput::Input => assert_eq!(kind, 1, "case {case_idx} call {call_idx}: kind"),
                DiracParserOutput::Buffer(b) => {
                    assert_eq!(kind, 2, "case {case_idx} call {call_idx}: kind");
                    assert_eq!(b.len(), out_len, "case {case_idx} call {call_idx}: out len");
                    assert_eq!(
                        Some(b),
                        out_bytes.as_ref(),
                        "case {case_idx} call {call_idx}: out bytes"
                    );
                }
            }
            if kind == 1 {
                assert_eq!(out_len, call.len(), "input passthrough size");
            }

            let (
                state,
                is_synced,
                sync_offset,
                header_bytes_needed,
                overread_index,
                index,
                dirac_unit_size,
                buflen,
                bhash,
                e_pts,
                e_dts,
                e_last_pts,
                e_last_dts,
                e_pict_type,
                e_has_b_frames,
            ) = expected_state;

            assert_eq!(p.state, state, "case {case_idx} call {call_idx}: state");
            assert_eq!(p.is_synced, is_synced, "case {case_idx} call {call_idx}: is_synced");
            assert_eq!(p.sync_offset, sync_offset, "case {case_idx} call {call_idx}: sync_offset");
            assert_eq!(
                p.header_bytes_needed, header_bytes_needed,
                "case {case_idx} call {call_idx}: header_bytes_needed"
            );
            assert_eq!(
                p.overread_index, overread_index,
                "case {case_idx} call {call_idx}: overread_index"
            );
            assert_eq!(p.index, index, "case {case_idx} call {call_idx}: index");
            assert_eq!(
                p.dirac_unit_size, dirac_unit_size,
                "case {case_idx} call {call_idx}: dirac_unit_size"
            );
            let buflen_u = buflen as usize;
            let got_buflen = p.index.max(0) as usize;
            assert_eq!(
                got_buflen, buflen_u,
                "case {case_idx} call {call_idx}: buflen"
            );
            let got_hash = if buflen_u > 0 {
                let mut buf = p.buffer.get(..buflen_u).unwrap_or(&[]).to_vec();
                if buf.len() < buflen_u {
                    buf.resize(buflen_u, 0);
                }
                fnv1a(&buf)
            } else {
                0
            };
            assert_eq!(
                got_hash, bhash,
                "case {case_idx} call {call_idx}: buffer contents hash"
            );
            assert_eq!(p.pts, e_pts, "case {case_idx} call {call_idx}: pts");
            assert_eq!(p.dts, e_dts, "case {case_idx} call {call_idx}: dts");
            assert_eq!(p.last_pts, e_last_pts, "case {case_idx} call {call_idx}: last_pts");
            assert_eq!(p.last_dts, e_last_dts, "case {case_idx} call {call_idx}: last_dts");
            assert_eq!(p.pict_type, e_pict_type, "case {case_idx} call {call_idx}: pict_type");
            assert_eq!(
                p.has_b_frames, e_has_b_frames,
                "case {case_idx} call {call_idx}: has_b_frames"
            );
        }
    }
    assert_eq!(pos, data.len(), "dirac fixture fully consumed");
}

#[test]
fn dirac_parser_truncation_never_panics() {
    let stream = fixture("dirac_parser/dirac2.vc2");
    for cut in 0..64usize.min(stream.len()) {
        let mut p = DiracParser::new();
        p.flags = if cut % 3 == 0 { PARSER_FLAG_COMPLETE_FRAMES } else { 0 };
        let _ = p.parse_buf(&stream[..cut]);
        let _ = p.parse_buf(&stream[cut..]);
    }
    // Garbage with and without the BBCD prefix.
    let mut s: u32 = 0x12345678;
    for len in [0usize, 1, 3, 4, 5, 13, 14, 100, 1000] {
        let mut garbage = vec![0u8; len];
        for b in &mut garbage {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
        if garbage.len() >= 25 {
            garbage[20..24].copy_from_slice(b"BBCD");
        }
        let mut p = DiracParser::new();
        for chunk in garbage.chunks(1) {
            let _ = p.parse_buf(chunk);
        }
    }
    // pict_type default is I.
    assert_eq!(DiracParser::new().pict_type, AV_PICTURE_TYPE_I);
}

// ---------------------------------------------------------------------------
// vc2enc.c
// ---------------------------------------------------------------------------

fn frame_from_raw(pix_fmt: i32, w: usize, h: usize, raw: &[u8]) -> AVFrame {
    let desc = av_pix_fmt_desc_get(pix_fmt).expect("pix fmt");
    let bytes = if desc.comp[0].depth > 8 { 2usize } else { 1usize };
    let mut f = AVFrame::new();
    f.format = pix_fmt;
    f.width = w as i32;
    f.height = h as i32;
    let mut off = 0usize;
    for p in 0..3usize {
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        let stride = (w >> shift_w) * bytes;
        let n = stride * (h >> shift_h);
        f.linesize[p] = stride as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + n]));
        off += n;
    }
    assert_eq!(off, raw.len(), "raw frame size");
    f
}

fn raw_frame_size(pix_fmt: i32, w: usize, h: usize) -> usize {
    let desc = av_pix_fmt_desc_get(pix_fmt).expect("pix fmt");
    let bytes = if desc.comp[0].depth > 8 { 2usize } else { 1usize };
    let mut total = 0usize;
    for p in 0..3usize {
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        total += (w >> shift_w) * (h >> shift_h) * bytes;
    }
    total
}

struct Vc2Case {
    name: &'static str,
    pix: i32,
    w: usize,
    h: usize,
    nframes: usize,
    bit_rate: i64,
    opts: Vc2EncOptions,
    color_range: i32,
    field_order: i32,
    color_primaries: i32,
    color_trc: i32,
    color_space: i32,
}

fn vc2_case(
    name: &'static str,
    pix: i32,
    w: usize,
    h: usize,
    nframes: usize,
    bit_rate: i64,
    opts: Vc2EncOptions,
) -> Vc2Case {
    Vc2Case {
        name,
        pix,
        w,
        h,
        nframes,
        bit_rate,
        opts,
        color_range: 0,
        field_order: 0,
        color_primaries: 2,
        color_trc: 2,
        color_space: 2,
    }
}

fn check_vc2(c: &Vc2Case) {
    let input = fixture(&format!("vc2enc/{}.in", c.name));
    let reference = fixture(&format!("vc2enc/{}.ref", c.name));
    let frame_size = raw_frame_size(c.pix, c.w, c.h);
    assert_eq!(input.len(), frame_size * c.nframes);

    let mut enc = Vc2Encoder::with_options(c.opts.clone());
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
    par.width = c.w as i32;
    par.height = c.h as i32;
    par.format = c.pix;
    par.bit_rate = c.bit_rate;
    par.color_range = c.color_range;
    par.field_order = c.field_order;
    par.color_primaries = c.color_primaries;
    par.color_trc = c.color_trc;
    par.color_space = c.color_space;
    enc.open(&par)
        .unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));

    let mut all = Vec::new();
    for k in 0..c.nframes {
        let raw = &input[k * frame_size..(k + 1) * frame_size];
        let mut frame = frame_from_raw(c.pix, c.w, c.h, raw);
        frame.pts = k as i64;
        frame.pkt_duration = 1;
        frame.time_base = c.opts.time_base;
        enc.send_frame(Some(&frame))
            .unwrap_or_else(|e| panic!("{}: send_frame {e}", c.name));
        let pkt = enc
            .receive_packet()
            .unwrap_or_else(|e| panic!("{}: receive_packet {e}", c.name));
        assert_eq!(pkt.flags, rustmpeg_util::pkt_flag::KEY, "{}: key flag", c.name);
        assert_eq!(pkt.pts, k as i64, "{}: pts", c.name);
        assert_eq!(pkt.dts, k as i64, "{}: dts", c.name);
        assert_eq!(pkt.duration, 1, "{}: duration", c.name);
        all.extend_from_slice(pkt.data());
        assert_eq!(
            enc.receive_packet().unwrap_err(),
            AVERROR_EAGAIN,
            "{}: queue drained",
            c.name
        );
    }
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);

    assert_eq!(
        all.len(),
        reference.len(),
        "{}: total packet bytes (ours {}, ref {})",
        c.name,
        all.len(),
        reference.len()
    );
    if let Some(i) = all.iter().zip(reference.iter()).position(|(a, b)| a != b) {
        panic!(
            "{}: first byte diff at {i}: ours {:02x}, ref {:02x}",
            c.name, all[i], reference[i]
        );
    }
    assert_eq!(all, reference, "{}: byte-identical packets", c.name);
}

#[test]
fn vc2_default_yuv420p_two_frames() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        ..Vc2EncOptions::default()
    };
    check_vc2(&vc2_case(
        "yuv420p_2f",
        AV_PIX_FMT_YUV420P,
        64,
        48,
        2,
        200_000,
        opts,
    ));
}

#[test]
fn vc2_yuv422p10_53_color_qm() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        wavelet_type: 1,
        wavelet_depth: 3,
        qm: 1,
        tolerance: 10.0,
        ..Vc2EncOptions::default()
    };
    check_vc2(&vc2_case(
        "yuv422p10_1f",
        AV_PIX_FMT_YUV422P10LE,
        64,
        48,
        1,
        300_000,
        opts,
    ));
}

#[test]
fn vc2_yuv444p_haar_flat_qm() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        wavelet_type: 4,
        wavelet_depth: 2,
        qm: 2,
        ..Vc2EncOptions::default()
    };
    check_vc2(&vc2_case(
        "yuv444p_1f",
        AV_PIX_FMT_YUV444P,
        64,
        48,
        1,
        250_000,
        opts,
    ));
}

#[test]
fn vc2_yuv420p12_haar_noshift_depth1() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        wavelet_type: 3,
        wavelet_depth: 1,
        ..Vc2EncOptions::default()
    };
    check_vc2(&vc2_case(
        "yuv420p12_1f",
        123, // AV_PIX_FMT_YUV420P12LE
        64,
        48,
        1,
        300_000,
        opts,
    ));
}

#[test]
fn vc2_qcif_base_video_format_strict() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(2, 25),
        bitexact: true,
        ..Vc2EncOptions::default()
    };
    check_vc2(&vc2_case(
        "qcif_2f",
        AV_PIX_FMT_YUV420P,
        176,
        144,
        2,
        500_000,
        opts,
    ));
}

#[test]
fn vc2_non_bitexact_aux_ident() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: false,
        ..Vc2EncOptions::default()
    };
    check_vc2(&vc2_case(
        "yuv420p_2f_nobitexact",
        AV_PIX_FMT_YUV420P,
        64,
        48,
        2,
        200_000,
        opts,
    ));
}

#[test]
fn vc2_yuv420p_jpeg_range() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        ..Vc2EncOptions::default()
    };
    let mut c = vc2_case(
        "yuv420p_1f_pc",
        AV_PIX_FMT_YUV420P,
        64,
        48,
        1,
        200_000,
        opts,
    );
    c.color_range = 2; // AVCOL_RANGE_JPEG
    check_vc2(&c);
}

#[test]
fn vc2_interlaced_tt() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        ..Vc2EncOptions::default()
    };
    let mut c = vc2_case(
        "yuv420p_1f_interlaced",
        AV_PIX_FMT_YUV420P,
        64,
        48,
        1,
        200_000,
        opts,
    );
    c.field_order = 2; // AV_FIELD_TT
    check_vc2(&c);
}

#[test]
fn vc2_color_metadata() {
    let opts = Vc2EncOptions {
        time_base: rustmpeg_util::AVRational::new(1, 25),
        bitexact: true,
        ..Vc2EncOptions::default()
    };
    let mut c = vc2_case(
        "yuv420p_1f_color",
        AV_PIX_FMT_YUV420P,
        64,
        48,
        1,
        200_000,
        opts,
    );
    c.color_primaries = 5; // AVCOL_PRI_BT470BG
    c.color_trc = 8; // AVCOL_TRC_LINEAR
    c.color_space = 5; // AVCOL_SPC_BT470BG
    check_vc2(&c);
}

#[test]
fn vc2_invalid_configuration_errors() {
    let base_par = |pix: i32, w: i32, h: i32| {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
        par.width = w;
        par.height = h;
        par.format = pix;
        par.bit_rate = 200_000;
        par
    };

    // slice size not a power of two
    let mut opts = Vc2EncOptions::default();
    opts.slice_width = 33;
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_YUV420P, 64, 48)), Err(-22));

    // slice bigger than image
    let mut opts = Vc2EncOptions::default();
    opts.slice_height = 64;
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_YUV420P, 64, 48)), Err(-22));

    // unsupported pixel format
    let mut opts = Vc2EncOptions::default();
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_GRAY8, 64, 48)), Err(-22));

    // unsupported wavelet type
    let mut opts = Vc2EncOptions::default();
    opts.wavelet_type = 2;
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_YUV420P, 64, 48)), Err(-22));

    // strict compliance on a non-standard format
    let mut opts = Vc2EncOptions::default();
    opts.strict_std_compliance = 1;
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_YUV420P, 64, 48)), Err(-22));

    // slice bigger than image in height (strict path as well)
    let mut opts = Vc2EncOptions::default();
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_YUV420P, 16, 16)), Err(-22));

    // wavelet depth out of range
    let mut opts = Vc2EncOptions::default();
    opts.wavelet_depth = 6;
    opts.time_base = rustmpeg_util::AVRational::new(1, 25);
    let mut enc = Vc2Encoder::with_options(opts);
    assert_eq!(enc.open(&base_par(AV_PIX_FMT_YUV420P, 64, 48)), Err(-22));

    // send_frame before open
    let mut enc = Vc2Encoder::new();
    assert!(enc.send_frame(None).is_err());
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.flush();
    assert_eq!(enc.codec_id(), AV_CODEC_ID_DIRAC);
    assert_eq!(enc.name(), "vc2");
}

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
fn vc2_truncated_and_random_frames_never_panic() {
    for seed in 0..6u64 {
        let mut opts = Vc2EncOptions::default();
        opts.time_base = rustmpeg_util::AVRational::new(1, 25);
        let mut enc = Vc2Encoder::with_options(opts);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
        par.width = 32;
        par.height = 16;
        par.format = AV_PIX_FMT_YUV420P;
        par.bit_rate = 100_000;
        enc.open(&par).unwrap();

        // Short/random planes: C would read the padded buffer, the safe port
        // reads zeros past the plane end.
        let raw = lcg_bytes(seed + 1, (seed as usize * 13) % 200);
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.width = 32;
        f.height = 16;
        f.linesize[0] = 32;
        f.linesize[1] = 16;
        f.linesize[2] = 16;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw));
        f.buf[1] = Some(AVBuffer::from_bytes(&raw[..raw.len().min(8)]));
        f.buf[2] = Some(AVBuffer::from_bytes(&raw[..raw.len().min(8)]));
        f.pts = seed as i64;
        f.pkt_duration = 1;
        let _ = enc.send_frame(Some(&f));
        let _ = enc.receive_packet();
    }

    // Random full-size frames over several pixel formats and option sets.
    let pixs = [
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_YUV422P,
        AV_PIX_FMT_YUV444P,
        AV_PIX_FMT_YUV422P10LE,
        AV_PIX_FMT_YUV444P10LE,
        123,
        127,
        131,
    ];
    for (k, &pix) in pixs.iter().enumerate() {
        let mut opts = Vc2EncOptions::default();
        opts.time_base = rustmpeg_util::AVRational::new(1, 25);
        opts.wavelet_type = [0, 1, 3, 4][k % 4];
        opts.wavelet_depth = (k % 5 + 1) as i32;
        opts.qm = (k % 3) as i32;
        let mut enc = Vc2Encoder::with_options(opts);
        let w = 48usize;
        let h = 32usize;
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC);
        par.width = w as i32;
        par.height = h as i32;
        par.format = pix;
        par.bit_rate = 200_000;
        enc.open(&par).unwrap_or_else(|e| panic!("open pix {pix}: {e}"));
        let sz = raw_frame_size(pix, w, h);
        let raw = lcg_bytes(100 + k as u64, sz);
        let mut frame = frame_from_raw(pix, w, h, &raw);
        frame.pts = 0;
        frame.pkt_duration = 1;
        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert!(pkt.data().starts_with(b"BBCD"), "pix {pix}: packet magic");
    }
}
