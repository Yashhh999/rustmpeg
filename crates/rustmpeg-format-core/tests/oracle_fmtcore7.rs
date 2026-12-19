//! Oracle tests for the seventh wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `av1.c`, `avc.c` and `nal.c` (FFmpeg release/9.1).
//!
//! Expected values come from the unmodified release/9.1 C sources (the
//! helpers are exercised against the same inputs the CLI feeds them) and,
//! where the behaviour is observable, from the installed FFmpeg 9.1 CLI:
//! `avcC`/`av1C` boxes written by the mp4 muxer are compared byte-for-byte
//! with the output of [`ff_isom_write_avcc`] / [`ff_isom_write_av1c`] on the
//! same elementary-stream extradata, and the SPS SAR is cross-checked with
//! `ffprobe`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::map_unwrap_or,
    clippy::trivially_copy_pass_by_ref
)]

use std::process::Command;

use rustmpeg_format_core::av1::{
    AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER, AV1_OBU_PADDING, AV1_OBU_SEQUENCE_HEADER, AV1_OBU_TEMPORAL_DELIMITER,
    AV1SequenceParameters, ff_av1_filter_obus, ff_av1_filter_obus_buf, ff_av1_parse_seq_header,
    ff_isom_write_av1c, get_obu_bit_length, parse_obu_header,
};
use rustmpeg_format_core::avc::{
    AVC_SAMPLE_ASPECT_RATIO, H264SPS, ff_avc_decode_sps, ff_avc_write_annexb_extradata,
    ff_isom_write_avcc,
};
use rustmpeg_format_core::aviobuf::{
    AV_INPUT_BUFFER_PADDING_SIZE, avio_close_dyn_buf, avio_get_dyn_buf, avio_open_dyn_buf,
};
use rustmpeg_format_core::nal::{
    NaluList, ff_nal_find_startcode, ff_nal_mp4_find_startcode, ff_nal_parse_units,
    ff_nal_parse_units_buf, ff_nal_unit_extract_rbsp, ff_nal_units_create_list,
    ff_nal_units_write_list,
};
use rustmpeg_util::AVRational;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

// ===========================================================================
// helpers
// ===========================================================================

/// Locate a system tool, skipping this workspace's own CLI shims.
fn system_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_fmtcore7_{}_{}", name, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(cmd: &mut Command) -> bool {
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

/// Find a box by its fourcc anywhere in the file and return its payload.
/// `validate` rejects accidental fourcc matches inside mdat payloads.
fn find_box_payload(
    data: &[u8],
    tag: &[u8; 4],
    validate: impl Fn(&[u8]) -> bool,
) -> Option<Vec<u8>> {
    let mut i = 4usize;
    while i + 4 <= data.len() {
        if &data[i..i + 4] == tag {
            let start = i - 4;
            let size =
                u32::from_be_bytes(data[start..start + 4].try_into().unwrap()) as usize;
            if size >= 8 && start + size <= data.len() {
                let payload = &data[i + 4..start + size];
                if validate(payload) {
                    return Some(payload.to_vec());
                }
            }
        }
        i += 1;
    }
    None
}

/// Build a length-coded AV1 OBU: header with `has_size_flag`, LEB128 payload
/// size, payload.
fn obu(type_: u8, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![(type_ << 3) | 0x02];
    let mut n = payload.len() as u64;
    loop {
        let mut b = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            b |= 0x80;
        }
        v.push(b);
        if n == 0 {
            break;
        }
    }
    v.extend_from_slice(payload);
    v
}

fn concat(parts: &[&[u8]]) -> Vec<u8> {
    let mut v = Vec::new();
    for p in parts {
        v.extend_from_slice(p);
    }
    v
}

// ===========================================================================
// nal.c
// ===========================================================================

#[test]
fn nal_find_startcode_matches_c() {
    // 3-byte start code at 0
    let buf = [0u8, 0, 1, 0x65, 0xAA];
    assert_eq!(ff_nal_find_startcode(&buf, 0, buf.len() as i64), 0);

    // 4-byte start code: the returned pointer includes the leading zero
    let buf = [0xAAu8, 0, 0, 1, 0xBB, 0, 0, 0, 1, 0xCC];
    assert_eq!(ff_nal_find_startcode(&buf, 0, buf.len() as i64), 1);
    assert_eq!(ff_nal_find_startcode(&buf, 4, buf.len() as i64), 5);

    // no start code: the C function returns end
    let buf = [0xAAu8, 0xBB, 0xCC];
    assert_eq!(ff_nal_find_startcode(&buf, 0, buf.len() as i64), 3);

    // buffers shorter than the three-byte pattern
    for n in 0..3 {
        let buf = vec![0u8; n];
        assert_eq!(ff_nal_find_startcode(&buf, 0, n as i64), n as i64);
    }

    // pattern at every alignment
    for pad in 0..8usize {
        let mut buf = vec![0x55u8; pad];
        buf.extend_from_slice(&[0, 0, 1, 0x42]);
        let pos = ff_nal_find_startcode(&buf, 0, buf.len() as i64);
        assert_eq!(pos, pad as i64, "pad {pad}");
    }
}

#[test]
fn nal_parse_units_matches_c() {
    // 00 00 01 65 AA BB | 00 00 00 01 41 CC | trailing zeroes
    let annexb = [
        0u8, 0, 1, 0x65, 0xAA, 0xBB, 0, 0, 0, 1, 0x41, 0xCC, 0, 0,
    ];
    let mut pb = avio_open_dyn_buf();
    let ret = ff_nal_parse_units(&mut pb, &annexb);
    let (size, out) = avio_get_dyn_buf(&mut pb);
    let expected: &[u8] = &[
        0, 0, 0, 3, 0x65, 0xAA, 0xBB, // first NAL, length-prefixed
        0, 0, 0, 2, 0x41, 0xCC, // trailing zeroes trimmed
    ];
    assert_eq!(ret, expected.len() as i32);
    assert_eq!(size, expected.len() as i32);
    assert_eq!(&out[..size as usize], expected);

    // list variant: offsets point into the input, sizes exclude trailing zeroes
    let mut list = NaluList::default();
    assert_eq!(ff_nal_units_create_list(&mut list, &annexb), ret);
    assert_eq!(list.nb_nalus(), 2);
    assert_eq!((list.nalus[0].offset, list.nalus[0].size), (3, 3));
    assert_eq!((list.nalus[1].offset, list.nalus[1].size), (10, 2));

    // write_list round-trips the length-prefixed buffer
    let mut pb = avio_open_dyn_buf();
    ff_nal_units_write_list(&list, &mut pb, &annexb);
    let (size, out) = avio_get_dyn_buf(&mut pb);
    assert_eq!(&out[..size as usize], expected);

    // ff_nal_parse_units_buf = same bytes plus padding
    let (size, out) = ff_nal_parse_units_buf(&annexb);
    assert_eq!(&out[..size as usize], expected);
    assert_eq!(out.len(), size as usize + AV_INPUT_BUFFER_PADDING_SIZE as usize);
    assert!(out[size as usize..].iter().all(|&b| b == 0));
}

#[test]
fn nal_extract_rbsp_matches_c() {
    // Header byte is copied verbatim; 00 00 03 -> 00 00 everywhere else.
    let src = [
        0x67u8, 0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x03, 0xAA,
    ];
    let (dst, len) = ff_nal_unit_extract_rbsp(&src, 1);
    assert_eq!(
        &dst[..len as usize],
        &[0x67, 0x00, 0x00, 0x01, 0x00, 0x00, 0x03, 0xAA]
    );
    assert_eq!(dst.len(), src.len() + AV_INPUT_BUFFER_PADDING_SIZE as usize);
    assert!(dst[len as usize..].iter().all(|&b| b == 0));

    // header_len 0 removes the same bytes but copies no header
    let (dst, len) = ff_nal_unit_extract_rbsp(&[0x00, 0x00, 0x03, 0x00], 0);
    assert_eq!(&dst[..len as usize], &[0x00, 0x00, 0x00]);

    // no emulation prevention, everything copied
    let (dst, len) = ff_nal_unit_extract_rbsp(&[1, 2, 3], 0);
    assert_eq!(&dst[..len as usize], &[1, 2, 3]);
}

#[test]
fn nal_mp4_find_startcode_matches_c() {
    let buf = [
        0u8, 0, 0, 2, 0xAA, 0xBB, 0, 0, 0, 5, 0xCC,
    ];
    // length 2 from start 0 -> position 4 + 2
    assert_eq!(ff_nal_mp4_find_startcode(&buf, 0, 4), Some(6));
    // length 5 from start 6 does not fit in the remaining 1 byte
    assert_eq!(ff_nal_mp4_find_startcode(&buf, 6, 4), None);
    // fewer bytes than the length field
    assert_eq!(ff_nal_mp4_find_startcode(&buf, 9, 4), None);
    // 2-byte length prefix
    let buf2 = [0u8, 3, 1, 2, 3];
    assert_eq!(ff_nal_mp4_find_startcode(&buf2, 0, 2), Some(5));
}

// ===========================================================================
// avc.c
// ===========================================================================

/// Minimal avcC record with one SPS and one PPS.
fn avcc(sps: &[u8], pps: &[u8]) -> Vec<u8> {
    let mut v = vec![
        1,
        sps[1],
        sps[2],
        sps[3],
        0xff,
        0xe1,
        (sps.len() >> 8) as u8,
        (sps.len() & 0xff) as u8,
    ];
    v.extend_from_slice(sps);
    v.push(1);
    v.push((pps.len() >> 8) as u8);
    v.push((pps.len() & 0xff) as u8);
    v.extend_from_slice(pps);
    v
}

#[test]
fn avc_write_annexb_extradata_matches_c() {
    let sps = [0x67u8, 0x64, 0x00, 0x1F];
    let pps = [0x68u8, 0xEE];
    let record = avcc(&sps, &pps);

    let mut buf = None;
    let mut size = record.len() as i32;
    assert_eq!(
        ff_avc_write_annexb_extradata(&record, &mut buf, &mut size),
        0
    );
    let out = buf.unwrap();
    assert_eq!(size, 14);
    assert_eq!(
        &out[..size as usize],
        &[0, 0, 0, 1, 0x67, 0x64, 0x00, 0x1F, 0, 0, 0, 1, 0x68, 0xEE]
    );
    // av_mallocz: the padding is zeroed
    assert_eq!(out.len(), size as usize + AV_INPUT_BUFFER_PADDING_SIZE as usize);
    assert!(out[size as usize..].iter().all(|&b| b == 0));

    // Already Annex B: untouched, buf NULL, size unchanged.
    let mut buf = Some(vec![9u8]);
    let mut size = 4;
    assert_eq!(
        ff_avc_write_annexb_extradata(&[0, 0, 0, 1], &mut buf, &mut size),
        0
    );
    assert!(buf.is_none());
    assert_eq!(size, 4);

    // Error paths.
    let mut buf = None;
    let mut size = 10;
    assert_eq!(
        ff_avc_write_annexb_extradata(&[1; 10], &mut buf, &mut size),
        AVERROR_INVALIDDATA
    );
    // version != 1
    let mut bad = record.clone();
    bad[0] = 2;
    let mut buf = None;
    let mut size = bad.len() as i32;
    assert_eq!(
        ff_avc_write_annexb_extradata(&bad, &mut buf, &mut size),
        AVERROR_INVALIDDATA
    );
    // sps length past the end
    let mut bad = record.clone();
    bad[6] = 0xFF;
    let mut buf = None;
    let mut size = bad.len() as i32;
    assert_eq!(
        ff_avc_write_annexb_extradata(&bad, &mut buf, &mut size),
        AVERROR_INVALIDDATA
    );
    // pps length past the end
    let mut bad = record.clone();
    bad[9 + sps.len()] = 0xFF;
    let mut buf = None;
    let mut size = bad.len() as i32;
    assert_eq!(
        ff_avc_write_annexb_extradata(&bad, &mut buf, &mut size),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn avc_decode_sps_matches_c() {
    // SPS from the FFmpeg 9.1 CLI below is parsed again in the CLI test; here
    // a hand-built SPS exercises the high-profile branch and the VUI table.
    // RBSP: profile 100, level 30, id 0, chroma 1, depths 8, ...
    // Build it with the local bit writer to keep the test independent.
    fn put_bits(out: &mut Vec<u8>, state: &mut (u32, u32), n: u32, value: u32) {
        // state = (bit index, partial byte)
        for i in (0..n).rev() {
            let bit = (value >> i) & 1;
            let (idx, acc) = *state;
            let acc = (acc << 1) | bit;
            if (idx + 1) % 8 == 0 {
                out.push(acc as u8);
                *state = (idx + 1, 0);
            } else {
                *state = (idx + 1, acc);
            }
        }
    }
    fn ue(out: &mut Vec<u8>, state: &mut (u32, u32), value: u32) {
        let v = value + 1;
        let bits = 32 - v.leading_zeros();
        put_bits(out, state, bits - 1, 0);
        put_bits(out, state, bits, v);
    }

    let mut rbsp = Vec::new();
    let mut st = (0u32, 0u32);
    put_bits(&mut rbsp, &mut st, 8, 100); // profile_idc
    put_bits(&mut rbsp, &mut st, 6, 0); // constraint flags
    put_bits(&mut rbsp, &mut st, 2, 0); // reserved
    put_bits(&mut rbsp, &mut st, 8, 30); // level_idc
    ue(&mut rbsp, &mut st, 0); // sps id
    ue(&mut rbsp, &mut st, 1); // chroma_format_idc
    ue(&mut rbsp, &mut st, 0); // bit_depth_luma_minus8
    ue(&mut rbsp, &mut st, 0); // bit_depth_chroma_minus8
    put_bits(&mut rbsp, &mut st, 1, 0); // qpprime
    put_bits(&mut rbsp, &mut st, 1, 0); // seq_scaling_matrix
    ue(&mut rbsp, &mut st, 0); // log2_max_frame_num_minus4
    ue(&mut rbsp, &mut st, 0); // pic_order_cnt_type
    ue(&mut rbsp, &mut st, 0); // log2_max_pic_order_cnt_lsb_minus4
    ue(&mut rbsp, &mut st, 1); // max_num_ref_frames
    put_bits(&mut rbsp, &mut st, 1, 0); // gaps
    ue(&mut rbsp, &mut st, 3); // width mbs - 1
    ue(&mut rbsp, &mut st, 2); // height map units - 1
    put_bits(&mut rbsp, &mut st, 1, 1); // frame_mbs_only
    put_bits(&mut rbsp, &mut st, 1, 1); // direct_8x8
    put_bits(&mut rbsp, &mut st, 1, 0); // cropping
    put_bits(&mut rbsp, &mut st, 1, 1); // vui present
    put_bits(&mut rbsp, &mut st, 1, 1); // aspect ratio info
    put_bits(&mut rbsp, &mut st, 8, 14); // aspect_ratio_idc -> 4/3
    put_bits(&mut rbsp, &mut st, 1, 1); // rbsp trailing
    while st.0 % 8 != 0 {
        put_bits(&mut rbsp, &mut st, 1, 0);
    }

    let mut sps = H264SPS::default();
    assert_eq!(ff_avc_decode_sps(&mut sps, &rbsp), 0);
    assert_eq!(sps.profile_idc, 100);
    assert_eq!(sps.level_idc, 30);
    assert_eq!(sps.id, 0);
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.bit_depth_luma, 8);
    assert_eq!(sps.bit_depth_chroma, 8);
    assert_eq!(sps.frame_mbs_only_flag, 1);
    assert_eq!(sps.sar, AVRational::new(4, 3));
    assert_eq!(AVC_SAMPLE_ASPECT_RATIO[14], AVRational::new(4, 3));
}

// ===========================================================================
// av1.c
// ===========================================================================

#[test]
fn av1_obu_header_matches_c() {
    // Real sequence header prefix from the FFmpeg CLI: 0A 0D ...
    let mut buf = vec![0x0Au8, 0x0D];
    buf.extend_from_slice(&[0u8; 13]);
    let hdr = parse_obu_header(&buf, buf.len() as i32).unwrap();
    assert_eq!(hdr.type_, AV1_OBU_SEQUENCE_HEADER);
    assert_eq!(hdr.obu_size, 13);
    assert_eq!(hdr.start_pos, 2);
    assert_eq!((hdr.temporal_id, hdr.spatial_id), (0, 0));
    assert_eq!(hdr.size, 15);

    // extension header: 0x1E = type 3, ext flag set; 0xE1 = temporal 7,
    // spatial 0, reserved 001
    let buf = [0x1Eu8, 0xE1, 0x01, 0xAA];
    let hdr = parse_obu_header(&buf, buf.len() as i32).unwrap();
    assert_eq!(hdr.type_, AV1_OBU_FRAME_HEADER);
    assert_eq!(hdr.temporal_id, 7);
    assert_eq!(hdr.spatial_id, 0);
    assert_eq!(hdr.obu_size, 1);
    assert_eq!(hdr.start_pos, 3);

    // no size flag: obu_size = buf_size - 1 - extension_flag
    let hdr = parse_obu_header(&[0x30, 0xAA, 0xBB], 3).unwrap();
    assert_eq!(hdr.obu_size, 2);

    // forbidden bit
    assert_eq!(
        parse_obu_header(&[0x80, 0x00], 2),
        Err(AVERROR_INVALIDDATA)
    );
    // declared size past the buffer
    assert_eq!(
        parse_obu_header(&[0x0A, 0x05, 0x00], 3),
        Err(AVERROR_INVALIDDATA)
    );
    // truncated LEB128 header: size bits overrun the 10-byte header window
    let mut long = vec![0x0A];
    long.extend_from_slice(&[0xFF; 9]);
    assert_eq!(
        parse_obu_header(&long, long.len() as i32),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn av1_obu_bit_length_matches_c() {
    // trailing one bit + zero padding removed
    assert_eq!(get_obu_bit_length(&[0x80], 1, AV1_OBU_SEQUENCE_HEADER), 0);
    assert_eq!(get_obu_bit_length(&[0xA0], 1, AV1_OBU_SEQUENCE_HEADER), 2);
    // trailing zero bytes are not part of the payload
    assert_eq!(
        get_obu_bit_length(&[0xA0, 0x00, 0x00], 3, AV1_OBU_SEQUENCE_HEADER),
        2
    );
    // tile group / tile list / frame: raw size * 8, no trailing-bit removal
    for t in [4, 8, 6] {
        assert_eq!(get_obu_bit_length(&[0x00, 0x00], 2, t), 16);
        assert_eq!(get_obu_bit_length(&[0xFF], 1, t), 8);
    }
    // all-zero payload
    assert_eq!(get_obu_bit_length(&[0, 0], 2, AV1_OBU_SEQUENCE_HEADER), 0);
}

#[test]
fn av1_filter_obus_matches_c() {
    let td = obu(AV1_OBU_TEMPORAL_DELIMITER as u8, &[]);
    let seq = obu(AV1_OBU_SEQUENCE_HEADER as u8, &[0xAA]);
    let frame1 = obu(AV1_OBU_FRAME as u8, &[0xBB]);
    let padding = obu(AV1_OBU_PADDING as u8, &[0xCC]);
    let frame2 = obu(AV1_OBU_FRAME as u8, &[0xDD]);

    // TD SEQ FRAME PADDING FRAME -> everything but TD/padding is written;
    // the second FRAME after PADDING makes the offset impossible.
    let input = concat(&[&td, &seq, &frame1, &padding, &frame2]);
    let expected = concat(&[&seq, &frame1, &frame2]);
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_av1_filter_obus(&mut pb, &input), expected.len() as i32);
    let (size, out) = avio_get_dyn_buf(&mut pb);
    assert_eq!(&out[..size as usize], &expected);

    let res = ff_av1_filter_obus_buf(&input).unwrap();
    // The C code cannot use the borrowed-input shortcut here: it re-runs the
    // filter into a fresh buffer and reports offset 0.
    assert_eq!(res.offset, 0);
    assert_eq!(res.size, expected.len() as i32);
    assert_eq!(&res.data[..res.size as usize], &expected);

    // TD SEQ FRAME PADDING -> filtered output starts at SEQ, offset = 2
    let input = concat(&[&td, &seq, &frame1, &padding]);
    let expected = concat(&[&seq, &frame1]);
    let res = ff_av1_filter_obus_buf(&input).unwrap();
    assert_eq!(res.offset, td.len() as i32);
    assert_eq!(res.size, expected.len() as i32);
    assert_eq!(
        &res.data[res.offset as usize..res.offset as usize + res.size as usize],
        &expected
    );

    // Only filtered OBUs: size 0, offset 0 (state stays START_NOT_FOUND).
    let input = concat(&[&td, &padding]);
    let res = ff_av1_filter_obus_buf(&input).unwrap();
    assert_eq!(res.offset, 0);
    assert_eq!(res.size, 0);

    // Invalid OBU propagates AVERROR_INVALIDDATA.
    assert!(matches!(
        ff_av1_filter_obus_buf(&[0x80, 0x00]),
        Err(e) if e == AVERROR_INVALIDDATA
    ));
}

#[test]
fn av1_parse_seq_header_av1c_roundtrip() {
    // Hand-built av1C record: marker+version 1, profile 0, level 8, tier 1,
    // 10-bit 4:2:0, chroma position 2.
    let av1c = [0x81u8, 0x08, 0xCE, 0x00];
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &av1c), 0);
    assert_eq!(seq.profile, 0);
    assert_eq!(seq.level, 8);
    assert_eq!(seq.tier, 1);
    assert_eq!(seq.bitdepth, 10);
    assert_eq!(seq.monochrome, 0);
    assert_eq!(seq.chroma_subsampling_x, 1);
    assert_eq!(seq.chroma_subsampling_y, 1);
    assert_eq!(seq.chroma_sample_position, 2);

    // 4-byte av1C with no OBU left: returns 0 (is_av1c) without parsing.
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &av1c), 0);

    // Not an av1C and no sequence header OBU -> invalid.
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(
        ff_av1_parse_seq_header(&mut seq, &obu(2, &[])),
        AVERROR_INVALIDDATA
    );

    // Empty input.
    let mut seq = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut seq, &[]), AVERROR_INVALIDDATA);
}

// ===========================================================================
// CLI oracle (skipped when ffmpeg is not installed)
// ===========================================================================

fn ffmpeg_or_skip() -> Option<std::path::PathBuf> {
    match system_tool("ffmpeg") {
        Some(p) => Some(p),
        None => {
            eprintln!("ffmpeg not on PATH; skipping CLI oracle");
            None
        }
    }
}

/// Generate an H.264 Annex B stream and the matching mp4, returning
/// `(annexb, avcC payload)`.
fn h264_fixtures(name: &str) -> Option<(Vec<u8>, Vec<u8>, std::path::PathBuf)> {
    let ffmpeg = ffmpeg_or_skip()?;
    let dir = temp_dir(name);
    let h264 = dir.join("v.h264");
    let mp4 = dir.join("v.mp4");

    let ok = run(Command::new(&ffmpeg).args([
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=64x64:rate=5:duration=0.2",
        "-vf",
        "setsar=4/3",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-preset",
        "medium",
        "-f",
        "h264",
    ]).arg(&h264));
    if !ok {
        eprintln!("ffmpeg could not encode h264; skipping");
        return None;
    }
    if !run(Command::new(&ffmpeg).args(["-y", "-v", "error"]).arg("-i").arg(&h264).args(["-c", "copy"]).arg(&mp4)) {
        eprintln!("ffmpeg could not mux mp4; skipping");
        return None;
    }

    let annexb = std::fs::read(&h264).unwrap();
    let mp4_data = std::fs::read(&mp4).unwrap();
    let avcc = find_box_payload(&mp4_data, b"avcC", |p| {
        !p.is_empty() && p[0] == 1
    })?;
    Some((annexb, avcc, dir))
}

#[test]
fn cli_avcc_matches_ffmpeg_mp4() {
    let Some((annexb, avcc, _dir)) = h264_fixtures("avcc") else {
        return;
    };

    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_avcc(&mut pb, &annexb), 0);
    let (size, out) = avio_get_dyn_buf(&mut pb);
    assert_eq!(&out[..size as usize], avcc.as_slice());
}

#[test]
fn cli_annexb_roundtrip_and_sps_fields() {
    let Some((annexb, avcc, _dir)) = h264_fixtures("annexb") else {
        return;
    };

    // avcC -> Annex B extradata, then compare with the SPS/PPS found in the
    // elementary stream.
    let mut buf = None;
    let mut size = avcc.len() as i32;
    assert_eq!(ff_avc_write_annexb_extradata(&avcc, &mut buf, &mut size), 0);
    let extradata = buf.unwrap();
    let extradata = &extradata[..size as usize];

    let mut list = NaluList::default();
    ff_nal_units_create_list(&mut list, &annexb);
    let mut expected = Vec::new();
    for nalu in &list.nalus {
        let start = nalu.offset as usize;
        let data = &annexb[start..start + nalu.size as usize];
        if data[0] & 0x1f == 7 || data[0] & 0x1f == 8 {
            expected.extend_from_slice(&[0, 0, 0, 1]);
            expected.extend_from_slice(data);
        }
    }
    assert_eq!(extradata, expected.as_slice());

    // Parse the first SPS (skip the one-byte NAL header: ff_avc_decode_sps
    // takes the RBSP from profile_idc on, as ff_isom_write_avcc calls it
    // with sps + 3). 64x64 testsrc, yuv420p, setsar=4/3.
    let sps_nalu = list
        .nalus
        .iter()
        .find(|n| annexb[n.offset as usize] & 0x1f == 7)
        .unwrap();
    let mut sps = H264SPS::default();
    assert_eq!(
        ff_avc_decode_sps(
            &mut sps,
            &annexb[sps_nalu.offset as usize + 1..sps_nalu.offset as usize + sps_nalu.size as usize]
        ),
        0
    );
    assert_eq!(sps.profile_idc, 100); // x264 default High profile
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.bit_depth_luma, 8);
    assert_eq!(sps.bit_depth_chroma, 8);
    assert_eq!(sps.frame_mbs_only_flag, 1);
    assert_eq!(sps.sar, AVRational::new(4, 3));

    // ffprobe agrees on the SAR of the muxed file.
    if let Some(ffprobe) = system_tool("ffprobe") {
        let dir = temp_dir("annexb");
        let mp4 = dir.join("v.mp4");
        let out = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=sample_aspect_ratio",
                "-of",
                "default=nw=1:nk=1",
            ])
            .arg(&mp4)
            .output()
            .unwrap();
        let sar = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(sar, "4:3");
    }
}

/// Generate an AV1 OBU stream and the matching mp4, returning
/// `(obu stream, av1C payload)`.
fn av1_fixtures(name: &str) -> Option<(Vec<u8>, Vec<u8>, std::path::PathBuf)> {
    let ffmpeg = ffmpeg_or_skip()?;
    let dir = temp_dir(name);
    let obu_path = dir.join("v.obu");
    let mp4 = dir.join("v.mp4");

    let ok = run(Command::new(&ffmpeg).args([
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=64x64:rate=5:duration=0.2",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libaom-av1",
        "-cpu-used",
        "8",
        "-f",
        "obu",
    ]).arg(&obu_path));
    if !ok {
        eprintln!("ffmpeg could not encode av1; skipping");
        return None;
    }
    if !run(Command::new(&ffmpeg).args(["-y", "-v", "error"]).arg("-i").arg(&obu_path).args(["-c", "copy"]).arg(&mp4)) {
        eprintln!("ffmpeg could not mux av1 mp4; skipping");
        return None;
    }

    let obus = std::fs::read(&obu_path).unwrap();
    let mp4_data = std::fs::read(&mp4).unwrap();
    let av1c = find_box_payload(&mp4_data, b"av1C", |p| {
        !p.is_empty() && p[0] & 0x80 != 0 && p[0] & 0x7f == 1
    })?;
    Some((obus, av1c, dir))
}

#[test]
fn cli_av1c_matches_ffmpeg_mp4() {
    let Some((obus, av1c, _dir)) = av1_fixtures("av1c") else {
        return;
    };

    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_av1c(&mut pb, &obus, true), 0);
    let (size, out) = avio_get_dyn_buf(&mut pb);
    assert_eq!(&out[..size as usize], av1c.as_slice());
}

#[test]
fn cli_av1_seq_header_roundtrip() {
    let Some((obus, av1c, _dir)) = av1_fixtures("av1seq") else {
        return;
    };

    // Parsing the raw OBU stream and the av1C record agree on every field
    // except color_range (av1C carries no color range).
    let mut from_obus = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut from_obus, &obus), 0);
    let mut from_av1c = AV1SequenceParameters::default();
    assert_eq!(ff_av1_parse_seq_header(&mut from_av1c, &av1c), 0);

    assert_eq!(from_obus.profile, from_av1c.profile);
    assert_eq!(from_obus.level, from_av1c.level);
    assert_eq!(from_obus.tier, from_av1c.tier);
    assert_eq!(from_obus.bitdepth, from_av1c.bitdepth);
    assert_eq!(from_obus.monochrome, from_av1c.monochrome);
    assert_eq!(from_obus.chroma_subsampling_x, from_av1c.chroma_subsampling_x);
    assert_eq!(from_obus.chroma_subsampling_y, from_av1c.chroma_subsampling_y);
    assert_eq!(
        from_obus.chroma_sample_position,
        from_av1c.chroma_sample_position
    );
    assert_eq!(
        from_obus.color_description_present_flag,
        from_av1c.color_description_present_flag
    );
    assert_eq!(from_obus.color_primaries, from_av1c.color_primaries);
    assert_eq!(
        from_obus.transfer_characteristics,
        from_av1c.transfer_characteristics
    );
    assert_eq!(from_obus.matrix_coefficients, from_av1c.matrix_coefficients);

    // yuv420p 8-bit default: profile 0, 8-bit, 4:2:0.
    assert_eq!(from_obus.profile, 0);
    assert_eq!(from_obus.bitdepth, 8);
    assert_eq!(from_obus.chroma_subsampling_x, 1);
    assert_eq!(from_obus.chroma_subsampling_y, 1);

    // Filtering the real stream drops the temporal delimiter: the first kept
    // OBU is the sequence header at offset 2.
    let res = ff_av1_filter_obus_buf(&obus).unwrap();
    assert_eq!(res.offset, 2);
}

#[test]
fn cli_av1c_passthrough() {
    // Already an av1C record: written verbatim (the mov muxer's AVIF path).
    let record = [0x81u8, 0x00, 0x0A, 0x0B];
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_av1c(&mut pb, &record, true), 0);
    let (size, out) = avio_get_dyn_buf(&mut pb);
    assert_eq!(&out[..size as usize], &record);

    // Invalid version / short record.
    let mut pb = avio_open_dyn_buf();
    assert_eq!(
        ff_isom_write_av1c(&mut pb, &[0x82, 0, 0, 0], true),
        AVERROR_INVALIDDATA
    );
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_av1c(&mut pb, &[0x81, 0, 0], true), AVERROR_INVALIDDATA);
    let pb = avio_open_dyn_buf();
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);
}
