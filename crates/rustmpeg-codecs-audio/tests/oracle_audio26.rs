use std::fs;
use std::path::PathBuf;

use rustmpeg_codecs_audio::ac3_parser::{
    ac3_sync, av_ac3_parse_header, avpriv_ac3_parse_header, ff_ac3_find_syncword,
};
use rustmpeg_codecs_audio::ac3dec_fixed::{
    ac3_downmix_c_fixed16, fixed_coeff_bits, scale_coefs, scale_coefs_q2,
};
use rustmpeg_codecs_audio::ac3enc_fixed::{
    calc_cpl_coord, clip_coefficients, ff_sqrt, sum_square_butterfly_int32, COEF_MAX, COEF_MIN,
};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("ac3_parser")
        .join(name)
}

fn read_fixture(name: &str) -> Vec<u8> {
    fs::read(fixture(name)).unwrap_or_else(|e| panic!("read {}: {e}", name))
}

#[test]
fn ac3_find_syncword_finds_start() {
    let buf = read_fixture("stereo_48k.ac3");
    let off = ff_ac3_find_syncword(&buf).expect("syncword");
    assert_eq!(off, 0);
}

#[test]
fn ac3_parse_header_stereo_48k_matches_oracle() {
    let buf = read_fixture("stereo_48k.ac3");
    let (bitstream_id, frame_size) = av_ac3_parse_header(&buf).expect("parse");
    // ffprobe reports pkt_size 768 for all frames, bitstream is AC-3 (not E-AC-3)
    assert_eq!(frame_size, 768);
    assert!(bitstream_id <= 10, "expected AC-3 bitstream_id, got {bitstream_id}");

    let (hdr, bits) = avpriv_ac3_parse_header(&buf).expect("priv parse");
    assert!(bits > 0);
    assert_eq!(hdr.frame_size, 768);
    assert_eq!(hdr.sample_rate, 48000);
    assert_eq!(hdr.channels, 2);
    assert_eq!(hdr.num_blocks, 6);
    assert_eq!(hdr.lfe_on, 0);
    assert_eq!(hdr.channel_mode, 2); // stereo
}

#[test]
fn ac3_parse_header_mono_44k_matches_oracle() {
    let buf = read_fixture("mono_44k.ac3");
    let (_bitstream_id, frame_size) = av_ac3_parse_header(&buf).expect("parse");
    // ffprobe first frame pkt_size is 416
    assert_eq!(frame_size, 416);

    let (hdr, _bits) = avpriv_ac3_parse_header(&buf).expect("priv parse");
    eprintln!("mono hdr: sr={} ch={} lfe={} cm={} bsid={} fsc={} br={} bsmod={} sync={:#x}", hdr.sample_rate, hdr.channels, hdr.lfe_on, hdr.channel_mode, hdr.bitstream_id, hdr.frame_size_code, hdr.bit_rate, hdr.bitstream_mode, hdr.sync_word);
    assert_eq!(hdr.sample_rate, 44100);
    assert_eq!(hdr.channels, 1);
    assert_eq!(hdr.lfe_on, 0);
    assert_eq!(hdr.channel_mode, 1); // AC-3 mono (C)
}

#[test]
fn eac3_parse_header_stereo_48k_matches_oracle() {
    let buf = read_fixture("stereo_48k.eac3");
    let (bitstream_id, frame_size) = av_ac3_parse_header(&buf).expect("parse");
    assert!(bitstream_id > 10, "expected E-AC-3 bitstream_id, got {bitstream_id}");
    assert_eq!(frame_size, 512);

    let (hdr, _bits) = avpriv_ac3_parse_header(&buf).expect("priv parse");
    assert_eq!(hdr.sample_rate, 48000);
    assert_eq!(hdr.channels, 2);
    assert_eq!(hdr.frame_size, 512);
}

#[test]
fn ac3_sync_reports_frame_size_and_flags() {
    let buf = read_fixture("stereo_48k.ac3");
    // ac3_sync() expects the 7-byte AC-3 header at bytes [1..8] of the BE state
    // (it reads from tmp.u8 + 8-AC3_HEADER_SIZE).
    let mut tmp = [0u8; 8];
    tmp[1..8].copy_from_slice(&buf[..7]);
    let state = u64::from_be_bytes(tmp);
    let (frame_size, new_frame_start, need_next_header) = ac3_sync(state).expect("sync");
    assert_eq!(frame_size, 768);
    assert!(new_frame_start);
    assert!(need_next_header);
}

#[test]
fn ac3dec_fixed_scale_coefs_basic() {
    let src = [1000i32, -1000, 2000, -2000, 0, 1, -1, 32767];
    let mut dst = [0i32; 8];
    // dynrng 0 => mul = 0x20, shift = 4 => round 8, result = (src*32+8)>>4 = src*2
    scale_coefs(&mut dst, &src, 0, 8);
    assert_eq!(dst, [2000, -2000, 4000, -4000, 0, 2, -2, 65534]);
}

#[test]
fn ac3dec_fixed_scale_coefs_q2_dynrng32() {
    let src = [1, -2, 3, -4];
    let mut dst = [0i32; 4];
    scale_coefs_q2(&mut dst, &src, 32, 4);
    assert_eq!(dst, [4, -8, 12, -16]);
}

#[test]
fn ac3dec_fixed_downmix_mono() {
    let mut samples = vec![vec![100i16, -100, 50], vec![200i16, -200, 25]];
    let mut matrix = [[0i16; 8]; 2];
    matrix[0][0] = 2048; // unity in 12-bit fixed
    matrix[0][1] = 2048;
    ac3_downmix_c_fixed16(&mut samples, &matrix, 1, 2, 3);
    assert_eq!(samples[0][0], ((100i32 * 2048 + 200 * 2048 + 2048) >> 12) as i16);
    assert_eq!(samples[0][1], ((-100i32 * 2048 + -200 * 2048 + 2048) >> 12) as i16);
}

#[test]
fn ac3enc_fixed_helpers_basic() {
    assert_eq!(fixed_coeff_bits(false), 2);
    assert_eq!(fixed_coeff_bits(true), 0);

    let mut coef = vec![COEF_MAX + 10, COEF_MIN - 10, 123];
    clip_coefficients(&mut coef, 3);
    assert_eq!(coef, vec![COEF_MAX, COEF_MIN, 123]);

    let coord = calc_cpl_coord(0, 0);
    assert_eq!(coord, 1_048_576);

    assert_eq!(ff_sqrt(0), 0);
    assert_eq!(ff_sqrt(1), 1);
    assert_eq!(ff_sqrt(4), 2);
    assert_eq!(ff_sqrt(2), 1);

    let mut sum = [0i64; 4];
    sum_square_butterfly_int32(&mut sum, &[2, 3], &[4, 5], 2);
    assert_eq!(sum[0], 4 + 9);
    assert_eq!(sum[1], 16 + 25);
    assert_eq!(sum[2], 8 + 15);
    assert_eq!(sum[3], 8 + 15);
}
