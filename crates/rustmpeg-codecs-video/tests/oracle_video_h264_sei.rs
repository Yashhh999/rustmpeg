//! Oracle tests for `h264_sei` — the Rust port of `libavcodec/h264_sei.c`
//! (FFmpeg release/9.1).
//!
//! # Strategy
//!
//! * Hand-crafted SEI RBSP fixtures (built with a small bit writer) exercise
//!   every function and error path of `h264_sei.c`: picture timing (HRD
//!   delays, `pic_struct`, full/partial timecodes, dropframe, time_offset),
//!   recovery point (range checks), buffering period (NAL/VCL HRD, missing
//!   SPS, bad SPS id), green metadata (all three types), the SEI message
//!   loop (type/size `0xFF` continuation, truncation, overread, unknown
//!   types, early `0x0000` terminator) and stereo-mode mapping.
//! * A real FFmpeg 9.1 / libx264 SEI NAL (the x264 unregistered user-data
//!   message) is embedded as hex and parsed, checking the `x264_build`
//!   sscanf path.
//! * A live differential oracle: the system `ffmpeg` 9.1 encodes a tiny
//!   stream, hand-crafted SEI NALs are injected, and `ffprobe`'s decoded
//!   frame side data (which is produced by FFmpeg's own `h264_sei.c` +
//!   `h2645_sei.c`) is compared against our parser's fields. The tool
//!   finder walks `PATH` and skips binaries whose `-version` mentions
//!   "rustmpeg".
//!
//! All references use the full crate path `rustmpeg_codecs_video::h264_sei`.

use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codecs_video::h264_sei;
use rustmpeg_codecs_video::h264_sei::{
    H2645SEIFramePacking, H264ParamSets, H264SEIContext, H264SEIPictureTiming, Sps,
    AVERROR_PS_NOT_FOUND, H264_SEI_PIC_STRUCT_FRAME_TRIPLING, SEI_NUM_CLOCK_TS_TABLE,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// MSB-first bit writer for hand-crafted SEI payloads.
struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }

    fn put(&mut self, val: u32, n: u32) -> &mut Self {
        for i in (0..n).rev() {
            self.bits.push((val >> i) & 1 != 0);
        }
        self
    }

    fn put_ue(&mut self, v: u32) -> &mut Self {
        let code = v + 1;
        let n = 32 - code.leading_zeros();
        for _ in 0..(n - 1) {
            self.bits.push(false);
        }
        self.put(code, n);
        self
    }

    fn put_se(&mut self, v: i32) -> &mut Self {
        let code = if v <= 0 {
            (-2 * v) as u32
        } else {
            (2 * v - 1) as u32
        };
        self.put_ue(code)
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in self.bits.chunks(8) {
            let mut b = 0u8;
            for (i, &bit) in chunk.iter().enumerate() {
                if bit {
                    b |= 1 << (7 - i);
                }
            }
            out.push(b);
        }
        out
    }
}

/// Build an SEI NAL RBSP (no start code, no NAL header, no EPB) from
/// `(payload_type, payload_bytes)` messages, terminated by `rbsp_trailing_bits`.
fn sei_rbsp(messages: &[(i32, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (ty, payload) in messages {
        let mut t = *ty;
        while t >= 255 {
            out.push(0xFF);
            t -= 255;
        }
        out.push(t as u8);
        let mut s = payload.len();
        while s >= 255 {
            out.push(0xFF);
            s -= 255;
        }
        out.push(s as u8);
        out.extend_from_slice(payload);
    }
    out.push(0x80);
    out
}

/// Decode an SEI NAL RBSP with a fresh context.
fn decode_sei(rbsp: &[u8], ps: &H264ParamSets) -> (H264SEIContext, i32) {
    let mut ctx = H264SEIContext::default();
    let mut gb = GetBitContext::init_get_bits(rbsp);
    let ret = h264_sei::ff_h264_sei_decode(&mut ctx, &mut gb, ps, None);
    (ctx, ret)
}

fn empty_ps() -> H264ParamSets {
    H264ParamSets::default()
}

/// Decode an SEI RBSP, then run `ff_h264_sei_process_picture_timing` against
/// `sps` (the slice decoder does this in a second step, after the SEI NAL has
/// been stored by `ff_h264_sei_decode`). Returns the process step's result.
fn decode_pic_timing(rbsp: &[u8], sps: &Sps) -> (H264SEIContext, i32) {
    let (mut ctx, dret) = decode_sei(rbsp, &empty_ps());
    assert_eq!(dret, 0, "SEI decode failed");
    let pret = h264_sei::ff_h264_sei_process_picture_timing(&mut ctx.picture_timing, sps, None);
    (ctx, pret)
}

// ---------------------------------------------------------------------------
// Recovery point
// ---------------------------------------------------------------------------

#[test]
fn recovery_point_basic() {
    // ue(5) = 00110, exact=1, broken=0, changing=0b10
    let payload = BitWriter::new().put_ue(5).put(0b1010, 4).bytes();
    let rbsp = sei_rbsp(&[(6, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, 5);
}

#[test]
fn recovery_point_max_in_range() {
    let payload = BitWriter::new().put_ue(65535).put(0, 4).bytes();
    let rbsp = sei_rbsp(&[(6, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, 65535);
}

#[test]
fn recovery_point_out_of_range() {
    // 1 << MAX_LOG2_MAX_FRAME_NUM == 65536 is rejected.
    let payload = BitWriter::new().put_ue(65536).put(0, 4).bytes();
    let rbsp = sei_rbsp(&[(6, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, 0);
}

// ---------------------------------------------------------------------------
// Picture timing
// ---------------------------------------------------------------------------

fn pic_timing_sps() -> Sps {
    // time_offset_length = 0 so no time_offset bits are skipped between
    // clock timestamps (the real SPS default is 24).
    Sps {
        pic_struct_present_flag: 1,
        time_offset_length: 0,
        ..Default::default()
    }
}

#[test]
fn pic_timing_no_hrd_no_picstruct() {
    // SPS with neither HRD nor pic_struct: only `present` is set (by the
    // decode step); process_picture_timing leaves the rest untouched.
    let sps = Sps::default();
    let mut pt = H264SEIPictureTiming::default();
    pt.payload = [0xAA; 40];
    pt.payload_size_bytes = 4;
    pt.present = 1;
    let ret = h264_sei::ff_h264_sei_process_picture_timing(&mut pt, &sps, None);
    assert_eq!(ret, 0);
    assert_eq!(pt.present, 1);
    assert_eq!(pt.pic_struct, 0);
}

#[test]
fn pic_timing_hrd_delays() {
    let sps = Sps {
        nal_hrd_parameters_present_flag: 1,
        cpb_removal_delay_length: 24,
        dpb_output_delay_length: 24,
        ..Default::default()
    };
    let payload = BitWriter::new().put(0x12_3456, 24).put(0x65_4321, 24).bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.present, 1);
    assert_eq!(ctx.picture_timing.cpb_removal_delay, 0x12_3456);
    assert_eq!(ctx.picture_timing.dpb_output_delay, 0x65_4321);
}

#[test]
fn pic_timing_vcl_hrd_delays() {
    let sps = Sps {
        vcl_hrd_parameters_present_flag: 1,
        cpb_removal_delay_length: 8,
        dpb_output_delay_length: 8,
        ..Default::default()
    };
    let payload = BitWriter::new().put(0xAB, 8).put(0xCD, 8).bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.cpb_removal_delay, 0xAB);
    assert_eq!(ctx.picture_timing.dpb_output_delay, 0xCD);
}

#[test]
fn pic_timing_full_timecode() {
    let sps = pic_timing_sps();
    // pic_struct=0, 1 clock ts, full timestamp 01:02:03, frame=1.
    let payload = BitWriter::new()
        .put(0, 4) // pic_struct
        .put(1, 1) // clock_timestamp_flag
        .put(0, 2) // ct_type
        .put(0, 1) // nuit_field_based_flag
        .put(0, 5) // counting_type
        .put(1, 1) // full_timestamp_flag
        .put(0, 1) // discontinuity_flag
        .put(0, 1) // cnt_dropped_flag
        .put(1, 8) // n_frames
        .put(1, 6) // seconds
        .put(2, 6) // minutes
        .put(3, 5) // hours
        .bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    let pt = &ctx.picture_timing;
    assert_eq!(pt.pic_struct, 0);
    assert_eq!(pt.timecode_cnt, 1);
    assert_eq!(pt.timecode[0].full, 1);
    assert_eq!(pt.timecode[0].frame, 1);
    assert_eq!(pt.timecode[0].seconds, 1);
    assert_eq!(pt.timecode[0].minutes, 2);
    assert_eq!(pt.timecode[0].hours, 3);
    assert_eq!(pt.timecode[0].dropframe, 0);
}

#[test]
fn pic_timing_partial_timecode() {
    let sps = pic_timing_sps();
    // full_timestamp=0, seconds_flag=1, minutes_flag=0.
    let payload = BitWriter::new()
        .put(0, 4)
        .put(1, 1)
        .put(0, 2)
        .put(0, 1)
        .put(0, 5)
        .put(0, 1) // full_timestamp_flag = 0
        .put(0, 1)
        .put(0, 1)
        .put(7, 8) // n_frames
        .put(1, 1) // seconds_flag
        .put(9, 6) // seconds
        .put(0, 1) // minutes_flag = 0
        .bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    let tc = &ctx.picture_timing.timecode[0];
    assert_eq!(tc.full, 0);
    assert_eq!(tc.frame, 7);
    assert_eq!(tc.seconds, 9);
    assert_eq!(tc.minutes, 0);
    assert_eq!(tc.hours, 0);
}

#[test]
fn pic_timing_picstruct_two_timecodes() {
    let sps = pic_timing_sps();
    // pic_struct=3 (top_bottom) -> 2 clock timestamps.
    let mut bw = BitWriter::new();
    bw.put(3, 4);
    for frame in [1u32, 2] {
        bw.put(1, 1) // clock_timestamp_flag
            .put(0, 2)
            .put(0, 1)
            .put(0, 5)
            .put(1, 1) // full
            .put(0, 1)
            .put(0, 1)
            .put(frame, 8)
            .put(1, 6)
            .put(2, 6)
            .put(3, 5);
    }
    let payload = bw.bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.pic_struct, 3);
    assert_eq!(ctx.picture_timing.timecode_cnt, 2);
    assert_eq!(ctx.picture_timing.timecode[0].frame, 1);
    assert_eq!(ctx.picture_timing.timecode[1].frame, 2);
}

#[test]
fn pic_timing_invalid_picstruct() {
    let sps = pic_timing_sps();
    let payload = BitWriter::new().put(9, 4).bytes(); // > FRAME_TRIPLING
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(ctx.picture_timing.pic_struct, 9);
}

#[test]
fn pic_timing_dropframe() {
    let sps = pic_timing_sps();
    // counting_type=2, cnt_dropped=1 -> dropframe=1.
    let payload = BitWriter::new()
        .put(0, 4)
        .put(1, 1)
        .put(0, 2)
        .put(0, 1)
        .put(2, 5) // counting_type
        .put(1, 1) // full
        .put(0, 1)
        .put(1, 1) // cnt_dropped_flag
        .put(0, 8)
        .put(0, 6)
        .put(0, 6)
        .put(0, 5)
        .bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.timecode[0].dropframe, 1);
}

#[test]
fn pic_timing_dropframe_requires_counting_type() {
    let sps = pic_timing_sps();
    // counting_type=0, cnt_dropped=1 -> dropframe stays 0.
    let payload = BitWriter::new()
        .put(0, 4)
        .put(1, 1)
        .put(0, 2)
        .put(0, 1)
        .put(0, 5) // counting_type = 0
        .put(1, 1)
        .put(0, 1)
        .put(1, 1) // cnt_dropped_flag
        .put(0, 8)
        .put(0, 6)
        .put(0, 6)
        .put(0, 5)
        .bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.timecode[0].dropframe, 0);
}

#[test]
fn pic_timing_time_offset_skip() {
    let sps = Sps {
        pic_struct_present_flag: 1,
        time_offset_length: 16,
        ..Default::default()
    };
    // After the timecode, 16 bits of time_offset are skipped.
    let payload = BitWriter::new()
        .put(0, 4)
        .put(1, 1)
        .put(0, 2)
        .put(0, 1)
        .put(0, 5)
        .put(1, 1)
        .put(0, 1)
        .put(0, 1)
        .put(0, 8)
        .put(0, 6)
        .put(0, 6)
        .put(0, 5)
        .put(0xABCD, 16) // time_offset
        .bytes();
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_pic_timing(&rbsp, &sps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.timecode_cnt, 1);
}

#[test]
fn pic_timing_payload_too_large() {
    // decode_picture_timing rejects payloads > 40 bytes.
    let payload = vec![0u8; 41];
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(ctx.picture_timing.present, 0);
}

#[test]
fn pic_timing_payload_exactly_40() {
    let payload = vec![0u8; 40];
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.present, 1);
    assert_eq!(ctx.picture_timing.payload_size_bytes, 40);
}

// ---------------------------------------------------------------------------
// Buffering period
// ---------------------------------------------------------------------------

fn bp_sps() -> Sps {
    Sps {
        nal_hrd_parameters_present_flag: 1,
        cpb_cnt: 2,
        initial_cpb_removal_delay_length: 16,
        ..Default::default()
    }
}

#[test]
fn buffering_period_nal_hrd() {
    let mut ps = empty_ps();
    ps.sps_list[0] = Some(Rc::new(bp_sps()));
    // ue(0), then 2 x (initial_cpb_removal_delay, offset) of 16 bits.
    let payload = BitWriter::new()
        .put_ue(0)
        .put(0x1111, 16)
        .put(0x2222, 16)
        .put(0x3333, 16)
        .put(0x4444, 16)
        .bytes();
    let rbsp = sei_rbsp(&[(0, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &ps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.buffering_period.present, 1);
    assert_eq!(ctx.buffering_period.initial_cpb_removal_delay[0], 0x1111);
    assert_eq!(ctx.buffering_period.initial_cpb_removal_delay[1], 0x3333);
}

#[test]
fn buffering_period_vcl_hrd() {
    let mut ps = empty_ps();
    ps.sps_list[0] = Some(Rc::new(Sps {
        vcl_hrd_parameters_present_flag: 1,
        cpb_cnt: 1,
        initial_cpb_removal_delay_length: 8,
        ..Default::default()
    }));
    let payload = BitWriter::new().put_ue(0).put(0x5A, 8).put(0, 8).bytes();
    let rbsp = sei_rbsp(&[(0, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &ps);
    assert_eq!(ret, 0);
    assert_eq!(ctx.buffering_period.initial_cpb_removal_delay[0], 0x5A);
}

#[test]
fn buffering_period_missing_sps() {
    let ps = empty_ps(); // sps_list[0] == None
    let payload = BitWriter::new().put_ue(0).bytes();
    let rbsp = sei_rbsp(&[(0, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &ps);
    // AVERROR_PS_NOT_FOUND is remembered in master_ret, not returned early.
    assert_eq!(ret, AVERROR_PS_NOT_FOUND);
    assert_eq!(ctx.buffering_period.present, 0);
}

#[test]
fn buffering_period_bad_sps_id() {
    // get_ue_golomb_31 is table-driven: only the "invalid" 9-bit prefixes
    // (all-zero leading window) yield a code > 31 (the table stores 32).
    // ue(255) = 00000000 100000000 has a 9-bit all-zero window -> sps_id 32.
    let ps = empty_ps();
    let payload = BitWriter::new().put_ue(255).bytes();
    let rbsp = sei_rbsp(&[(0, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &ps);
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(ctx.buffering_period.present, 0);
}

// ---------------------------------------------------------------------------
// Green metadata
// ---------------------------------------------------------------------------

#[test]
fn green_metadata_type0_period2() {
    let payload = BitWriter::new()
        .put(0, 8) // green_metadata_type
        .put(2, 8) // period_type == 2 -> num_seconds
        .put(123, 16)
        .put(10, 8)
        .put(20, 8)
        .put(30, 8)
        .put(40, 8)
        .bytes();
    let rbsp = sei_rbsp(&[(56, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let g = &ctx.green_metadata;
    assert_eq!(g.green_metadata_type, 0);
    assert_eq!(g.period_type, 2);
    assert_eq!(g.num_seconds, 123);
    assert_eq!(g.num_pictures, 0);
    assert_eq!(g.percent_non_zero_macroblocks, 10);
    assert_eq!(g.percent_intra_coded_macroblocks, 20);
    assert_eq!(g.percent_six_tap_filtering, 30);
    assert_eq!(g.percent_alpha_point_deblocking_instance, 40);
}

#[test]
fn green_metadata_type0_period3() {
    let payload = BitWriter::new()
        .put(0, 8)
        .put(3, 8) // period_type == 3 -> num_pictures
        .put(456, 16)
        .put(0, 8)
        .put(0, 8)
        .put(0, 8)
        .put(0, 8)
        .bytes();
    let rbsp = sei_rbsp(&[(56, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.green_metadata.num_pictures, 456);
    assert_eq!(ctx.green_metadata.num_seconds, 0);
}

#[test]
fn green_metadata_type1() {
    let payload = BitWriter::new()
        .put(1, 8)
        .put(5, 8) // xsd_metric_type
        .put(4000, 16) // xsd_metric_value
        .bytes();
    let rbsp = sei_rbsp(&[(56, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.green_metadata.green_metadata_type, 1);
    assert_eq!(ctx.green_metadata.xsd_metric_type, 5);
    assert_eq!(ctx.green_metadata.xsd_metric_value, 4000);
}

#[test]
fn green_metadata_type2_no_payload() {
    let payload = BitWriter::new().put(2, 8).bytes();
    let rbsp = sei_rbsp(&[(56, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.green_metadata.green_metadata_type, 2);
}

// ---------------------------------------------------------------------------
// SEI message loop
// ---------------------------------------------------------------------------

#[test]
fn multiple_messages() {
    let rec = BitWriter::new().put_ue(5).put(0, 4).bytes();
    let green = BitWriter::new().put(1, 8).put(5, 8).put(4000, 16).bytes();
    let cl = BitWriter::new().put(1000, 16).put(400, 16).bytes();
    let rbsp = sei_rbsp(&[(6, rec), (56, green), (144, cl)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, 5);
    assert_eq!(ctx.green_metadata.xsd_metric_value, 4000);
    assert_eq!(ctx.common.content_light.max_content_light_level, 1000);
}

#[test]
fn truncated_payload_rejected() {
    // Declared size 10 but only 2 bytes follow.
    let mut rbsp = vec![1u8, 10, 0xAA, 0xBB];
    rbsp.push(0x80);
    let (_, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
}

#[test]
fn unknown_sei_type_is_not_an_error() {
    let payload = vec![0x11, 0x22];
    let rbsp = sei_rbsp(&[(999, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let _ = ctx;
}

#[test]
fn type_ff_continuation() {
    // type 256 == 0xFF 0x01.
    let mut rbsp = vec![0xFF, 0x01, 0x01, 0x00, 0x80];
    let _ = &mut rbsp;
    let (_, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
}

#[test]
fn size_ff_continuation() {
    // size 256 == 0xFF 0x01, payload of 256 bytes.
    let mut rbsp = vec![3u8, 0xFF, 0x01];
    rbsp.extend(std::iter::repeat(0x5Au8).take(256));
    rbsp.push(0x80);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.content_light.present, 0);
}

#[test]
fn early_terminator_stops_loop() {
    // A recovery point followed by 0x00 0x00 must stop the loop cleanly.
    let rec = BitWriter::new().put_ue(5).put(0, 4).bytes();
    let mut rbsp = sei_rbsp(&[(6, rec)]);
    rbsp.truncate(rbsp.len() - 1); // drop 0x80
    rbsp.extend_from_slice(&[0x00, 0x00]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, 5);
}

#[test]
fn empty_rbsp_ok() {
    let (ctx, ret) = decode_sei(&[], &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, 0);
}

#[test]
fn overread_is_not_an_error() {
    // pic_timing with a 1-byte payload but HRD delays of 24+24 bits.
    let sps = Sps {
        nal_hrd_parameters_present_flag: 1,
        cpb_removal_delay_length: 24,
        dpb_output_delay_length: 24,
        ..Default::default()
    };
    let _ = sps;
    let payload = vec![0xAAu8];
    let rbsp = sei_rbsp(&[(1, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.picture_timing.present, 1);
}

// ---------------------------------------------------------------------------
// Stereo mode
// ---------------------------------------------------------------------------

#[test]
fn stereo_mode_all() {
    let cases: &[(i32, i32, Option<&str>)] = &[
        (0, 0, Some("checkerboard_lr")),
        (0, 2, Some("checkerboard_rl")),
        (1, 0, Some("col_interleaved_lr")),
        (1, 2, Some("col_interleaved_rl")),
        (2, 0, Some("row_interleaved_lr")),
        (2, 2, Some("row_interleaved_rl")),
        (3, 0, Some("left_right")),
        (3, 2, Some("right_left")),
        (4, 0, Some("top_bottom")),
        (4, 2, Some("bottom_top")),
        (5, 0, Some("block_lr")),
        (5, 2, Some("block_rl")),
        (6, 0, Some("mono")),
        (6, 2, Some("mono")),
        (7, 0, Some("mono")),
    ];
    for &(arrangement_type, cit, want) in cases {
        let fp = H2645SEIFramePacking {
            arrangement_cancel_flag: 0,
            arrangement_type,
            content_interpretation_type: cit,
            ..Default::default()
        };
        assert_eq!(
            h264_sei::ff_h264_sei_stereo_mode(&fp),
            want,
            "arrangement {arrangement_type} cit {cit}"
        );
    }
    // cancel_flag == 1 -> mono; anything else -> NULL.
    assert_eq!(
        h264_sei::ff_h264_sei_stereo_mode(&H2645SEIFramePacking {
            arrangement_cancel_flag: 1,
            ..Default::default()
        }),
        Some("mono")
    );
    assert_eq!(
        h264_sei::ff_h264_sei_stereo_mode(&H2645SEIFramePacking {
            arrangement_cancel_flag: 2,
            ..Default::default()
        }),
        None
    );
}

// ---------------------------------------------------------------------------
// h2645_sei.c payload decoders (reached through the default SEI dispatch)
// ---------------------------------------------------------------------------

#[test]
fn frame_packing_arrangement() {
    let payload = BitWriter::new()
        .put_ue(0) // arrangement_id
        .put(0, 1) // cancel
        .put(3, 7) // type = SIDE_BY_SIDE
        .put(0, 1) // quincunx
        .put(1, 6) // content_interpretation_type
        .put(0, 3) // spatial_flipping, frame0_flipped, field_views
        .put(1, 1) // current_frame_is_frame0_flag
        .put(0, 2) // self-contained flags
        .put(0, 16) // grid position
        .put(0, 8) // reserved
        .put_ue(0) // repetition_period
        .put(0, 1) // extension_flag
        .bytes();
    let rbsp = sei_rbsp(&[(45, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let fp = &ctx.common.frame_packing;
    assert_eq!(fp.present, 1);
    assert_eq!(fp.arrangement_id, 0);
    assert_eq!(fp.arrangement_cancel_flag, 0);
    assert_eq!(fp.arrangement_type, 3);
    assert_eq!(fp.quincunx_sampling_flag, 0);
    assert_eq!(fp.content_interpretation_type, 1);
    assert_eq!(fp.current_frame_is_frame0_flag, 1);
    assert_eq!(fp.arrangement_repetition_period, 0);
}

#[test]
fn frame_packing_cancel() {
    let payload = BitWriter::new().put_ue(0).put(1, 1).put(0, 1).bytes();
    let rbsp = sei_rbsp(&[(45, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.frame_packing.present, 0);
    assert_eq!(ctx.common.frame_packing.arrangement_cancel_flag, 1);
}

#[test]
fn display_orientation() {
    let payload = BitWriter::new()
        .put(0, 1) // cancel
        .put(1, 1) // hflip
        .put(0, 1) // vflip
        .put(0x1234, 16)
        .put_ue(0) // repetition_period
        .put(0, 1) // extension_flag
        .bytes();
    let rbsp = sei_rbsp(&[(47, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let o = &ctx.common.display_orientation;
    assert_eq!(o.present, 1);
    assert_eq!(o.hflip, 1);
    assert_eq!(o.vflip, 0);
    assert_eq!(o.anticlockwise_rotation, 0x1234);
}

#[test]
fn display_orientation_cancel() {
    let payload = BitWriter::new().put(1, 1).bytes();
    let rbsp = sei_rbsp(&[(47, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.display_orientation.present, 0);
}

#[test]
fn mastering_display() {
    let mut payload = Vec::new();
    for v in [1000u16, 1001, 1002, 1003, 1004, 1005, 2000, 2001] {
        payload.extend_from_slice(&v.to_be_bytes());
    }
    payload.extend_from_slice(&10_000_000u32.to_be_bytes());
    payload.extend_from_slice(&1u32.to_be_bytes());
    let rbsp = sei_rbsp(&[(137, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let m = &ctx.common.mastering_display;
    assert_eq!(m.present, 2);
    assert_eq!(m.display_primaries, [[1000, 1001], [1002, 1003], [1004, 1005]]);
    assert_eq!(m.white_point, [2000, 2001]);
    assert_eq!(m.max_luminance, 10_000_000);
    assert_eq!(m.min_luminance, 1);
}

#[test]
fn mastering_display_truncated() {
    let payload = vec![0u8; 23];
    let rbsp = sei_rbsp(&[(137, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(ctx.common.mastering_display.present, 0);
}

#[test]
fn content_light() {
    let payload = BitWriter::new().put(1000, 16).put(400, 16).bytes();
    let rbsp = sei_rbsp(&[(144, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.content_light.present, 2);
    assert_eq!(ctx.common.content_light.max_content_light_level, 1000);
    assert_eq!(ctx.common.content_light.max_pic_average_light_level, 400);
}

#[test]
fn ambient_viewing_environment() {
    let payload = BitWriter::new().put(1000, 32).put(0, 16).put(0, 16).bytes();
    let rbsp = sei_rbsp(&[(148, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let a = &ctx.common.ambient_viewing_environment;
    assert_eq!(a.present, 1);
    assert_eq!(a.ambient_illuminance, 1000);
    assert_eq!(a.ambient_light_x, 0);
    assert_eq!(a.ambient_light_y, 0);
}

#[test]
fn ambient_viewing_zero_illuminance_rejected() {
    let payload = BitWriter::new().put(0, 32).put(0, 16).put(0, 16).bytes();
    let rbsp = sei_rbsp(&[(148, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(ctx.common.ambient_viewing_environment.present, 0);
}

#[test]
fn ambient_viewing_light_out_of_range_rejected() {
    let payload = BitWriter::new().put(1000, 32).put(50001, 16).put(0, 16).bytes();
    let rbsp = sei_rbsp(&[(148, payload)]);
    let (_, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
}

#[test]
fn alternative_transfer() {
    let payload = BitWriter::new().put(14, 8).bytes();
    let rbsp = sei_rbsp(&[(147, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.alternative_transfer.present, 1);
    assert_eq!(ctx.common.alternative_transfer.preferred_transfer_characteristics, 14);
}

#[test]
fn alternative_transfer_empty_rejected() {
    let rbsp = sei_rbsp(&[(147, vec![])]);
    let (_, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
}

#[test]
fn film_grain_characteristics() {
    let payload = BitWriter::new()
        .put(0, 1) // cancel
        .put(0, 2) // model_id
        .put(0, 1) // separate_colour_description_present_flag
        .put(0, 2) // blending_mode_id
        .put(0, 4) // log2_scale_factor
        .put(0, 3) // comp_model_present_flag[3]
        .put_ue(0) // repetition_period
        .bytes();
    let rbsp = sei_rbsp(&[(19, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let fgc = ctx.common.film_grain_characteristics.as_ref().unwrap();
    assert_eq!(fgc.present, 1);
    assert_eq!(fgc.model_id, 0);
    assert_eq!(fgc.repetition_period, 0);
}

#[test]
fn film_grain_cancel() {
    let payload = BitWriter::new().put(1, 1).bytes();
    let rbsp = sei_rbsp(&[(19, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.film_grain_characteristics.as_ref().unwrap().present, 0);
}

#[test]
fn film_grain_comp_model() {
    // comp_model_present_flag = [1,0,0], 2 intervals x 2 signed model values.
    let payload = BitWriter::new()
        .put(0, 1) // cancel
        .put(0, 2) // model_id
        .put(0, 1) // separate_colour_description_present_flag
        .put(0, 2) // blending_mode_id
        .put(0, 4) // log2_scale_factor
        .put(1, 1)
        .put(0, 1)
        .put(0, 1) // comp_model_present_flag = [1,0,0]
        .put(1, 8) // num_intensity_intervals = 2
        .put(1, 3) // num_model_values = 2
        .put(10, 8)
        .put(20, 8) // interval 0 bounds
        .put_se(0)
        .put_se(-1) // interval 0 model values
        .put(30, 8)
        .put(40, 8) // interval 1 bounds
        .put_se(1)
        .put_se(2) // interval 1 model values
        .put_ue(0) // repetition_period
        .bytes();
    let rbsp = sei_rbsp(&[(19, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let fgc = ctx.common.film_grain_characteristics.as_ref().unwrap();
    assert_eq!(fgc.present, 1);
    assert_eq!(fgc.comp_model_present_flag, [1, 0, 0]);
    assert_eq!(fgc.num_intensity_intervals[0], 2);
    assert_eq!(fgc.num_model_values[0], 2);
    assert_eq!(fgc.intensity_interval_lower_bound[0][0], 10);
    assert_eq!(fgc.intensity_interval_upper_bound[0][0], 20);
    assert_eq!(fgc.comp_model_value[0][0][0], 0);
    assert_eq!(fgc.comp_model_value[0][0][1], -1);
    assert_eq!(fgc.comp_model_value[0][1][0], 1);
    assert_eq!(fgc.comp_model_value[0][1][1], 2);
}

#[test]
fn film_grain_too_many_model_values() {
    // num_model_values = 7 > 6 -> AVERROR_INVALIDDATA.
    let payload = BitWriter::new()
        .put(0, 1)
        .put(0, 2)
        .put(0, 1)
        .put(0, 2)
        .put(0, 4)
        .put(1, 1)
        .put(0, 1)
        .put(0, 1)
        .put(0, 8) // num_intensity_intervals = 1
        .put(6, 3) // num_model_values = 7
        .bytes();
    let rbsp = sei_rbsp(&[(19, payload)]);
    let (_, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
}

#[test]
fn unregistered_user_data() {
    let mut payload = vec![0u8; 16];
    payload.extend_from_slice(b"hello");
    let rbsp = sei_rbsp(&[(5, payload.clone())]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let u = &ctx.common.unregistered;
    assert_eq!(u.nb_buf_ref, 1);
    assert_eq!(u.buf_ref.len(), 1);
    assert_eq!(u.buf_ref[0], payload);
    assert_eq!(u.x264_build, 0);
}

#[test]
fn unregistered_user_data_too_short() {
    let rbsp = sei_rbsp(&[(5, vec![0u8; 15])]);
    let (_, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, AVERROR_INVALIDDATA);
}

#[test]
fn registered_user_data_us_aom() {
    // country=US(0xB5), provider=AOM(0x5890), provider_oriented=0x01.
    let mut payload = vec![0xB5, 0x58, 0x90, 0x01];
    payload.extend_from_slice(b"payload");
    let rbsp = sei_rbsp(&[(4, payload)]);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    assert_eq!(ctx.common.itut_t35.country_code, 0xB5);
    assert_eq!(ctx.common.itut_t35.provider_code, 0x5890);
}

// ---------------------------------------------------------------------------
// uninit / reset
// ---------------------------------------------------------------------------

#[test]
fn uninit_resets_state() {
    let mut ctx = H264SEIContext::default();
    ctx.recovery_point.recovery_frame_cnt = 7;
    ctx.picture_timing.present = 1;
    ctx.picture_timing.cpb_removal_delay = 9;
    ctx.picture_timing.dpb_output_delay = 9;
    ctx.buffering_period.present = 1;
    ctx.common.frame_packing.present = 1;
    ctx.common.display_orientation.present = 1;
    ctx.common.mastering_display.present = 2;
    ctx.common.content_light.present = 2;
    ctx.common.ambient_viewing_environment.present = 1;
    h264_sei::ff_h264_sei_uninit(&mut ctx);
    assert_eq!(ctx.recovery_point.recovery_frame_cnt, -1);
    assert_eq!(ctx.picture_timing.present, 0);
    assert_eq!(ctx.picture_timing.cpb_removal_delay, -1);
    assert_eq!(ctx.picture_timing.dpb_output_delay, 0);
    assert_eq!(ctx.buffering_period.present, 0);
    assert_eq!(ctx.common.frame_packing.present, 0);
    assert_eq!(ctx.common.display_orientation.present, 0);
    assert_eq!(ctx.common.mastering_display.present, 0);
    assert_eq!(ctx.common.content_light.present, 0);
    assert_eq!(ctx.common.ambient_viewing_environment.present, 0);
}

#[test]
fn sei_num_clock_ts_table() {
    assert_eq!(SEI_NUM_CLOCK_TS_TABLE, [1, 1, 1, 2, 2, 3, 3, 2, 3]);
    assert_eq!(H264_SEI_PIC_STRUCT_FRAME_TRIPLING, 8);
}

// ---------------------------------------------------------------------------
// Real FFmpeg 9.1 / libx264 fixture: the x264 unregistered user-data SEI NAL
// ---------------------------------------------------------------------------

/// A complete SEI NAL (start code removed) produced by FFmpeg 9.1's libx264
/// encoder for a 16x16 testsrc2 frame. Payload type 5 (user data
/// unregistered), 679-byte payload: 16-byte UUID then the x264 option string.
const X264_SEI_NAL: &str = "0605ffffa9dc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3320625f707972616d69643d3220625f61646170743d3120625f626961733d30206469726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874703d32206b6579696e743d323530206b6579696e745f6d696e3d31207363656e656375743d343020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d34302072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e30300080";

/// Strip the NAL header and remove emulation-prevention bytes.
fn nal_to_rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in &nal[1..] {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

#[test]
fn real_x264_sei_nal() {
    let nal = hex_bytes(X264_SEI_NAL);
    assert_eq!(nal[0] & 0x1F, 6, "NAL type");
    let rbsp = nal_to_rbsp(&nal);
    let (ctx, ret) = decode_sei(&rbsp, &empty_ps());
    assert_eq!(ret, 0);
    let u = &ctx.common.unregistered;
    assert_eq!(u.nb_buf_ref, 1);
    assert_eq!(u.buf_ref.len(), 1);
    // 679-byte payload: 16-byte UUID + "x264 - core 165 ..." + NUL.
    assert_eq!(u.buf_ref[0].len(), 679);
    assert_eq!(&u.buf_ref[0][16..20], b"x264");
    assert_eq!(u.x264_build, 165);
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 / ffprobe differential oracle
// ---------------------------------------------------------------------------

/// Walk PATH for `ffmpeg`/`ffprobe`, skipping binaries whose `-version`
/// mentions "rustmpeg" (our own build).
fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&path) {
        let exe = dir.join(&exe_name);
        if !exe.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&exe).arg("-version").output() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
                return Some(exe);
            }
        }
    }
    None
}

fn epb_escape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len() + nal.len() / 2);
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// Wrap an SEI RBSP in a NAL header + EPB escaping.
fn sei_nal(rbsp: &[u8]) -> Vec<u8> {
    let mut nal = Vec::with_capacity(rbsp.len() + 1);
    nal.push(0x06); // forbidden_zero=0, nal_ref_idc=0, type=6
    nal.extend_from_slice(rbsp);
    epb_escape(&nal)
}

fn split_nals(data: &[u8]) -> Vec<Vec<u8>> {
    let mut nals = Vec::new();
    let mut i = 0;
    let n = data.len();
    let mut starts: Vec<(usize, usize)> = Vec::new();
    while i + 3 <= n {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, 3));
            i += 3;
        } else if i + 4 <= n && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
            starts.push((i, 4));
            i += 4;
        } else {
            i += 1;
        }
    }
    for (k, &(pos, sc)) in starts.iter().enumerate() {
        let end = if k + 1 < starts.len() { starts[k + 1].0 } else { n };
        nals.push(data[pos + sc..end].to_vec());
    }
    nals
}

/// Insert SEI NALs before the first VCL NAL (type 1/5) of an Annex B stream.
fn inject_sei(base: &[u8], injected: &[Vec<u8>]) -> Vec<u8> {
    let nals = split_nals(base);
    let mut out = Vec::new();
    let mut inserted = false;
    for nal in &nals {
        let typ = nal[0] & 0x1F;
        if !inserted && (typ == 1 || typ == 5) {
            for sei in injected {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(sei);
            }
            inserted = true;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    out
}

/// One `side_data_type=...` section with its `key=value` (or `key=num/den`)
/// fields, parsed from `ffprobe -show_entries frame_side_data -of default=nw=1`.
type SideSection = (String, Vec<(String, (i64, i64))>);

fn parse_side_data(text: &str) -> Vec<SideSection> {
    let mut sections: Vec<SideSection> = Vec::new();
    let mut cur: Option<SideSection> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("side_data_type=") {
            if let Some(s) = cur.take() {
                sections.push(s);
            }
            cur = Some((rest.to_string(), Vec::new()));
        } else if let Some((k, v)) = line.split_once('=') {
            if let Some(s) = cur.as_mut() {
                let val = if let Some((num, den)) = v.split_once('/') {
                    (num.trim().parse().unwrap_or(0), den.trim().parse().unwrap_or(1))
                } else {
                    (v.trim().parse().unwrap_or(0), 1)
                };
                s.1.push((k.trim().to_string(), val));
            }
        }
    }
    if let Some(s) = cur {
        sections.push(s);
    }
    sections
}

fn section<'a>(sections: &'a [SideSection], ty: &str) -> Option<&'a SideSection> {
    sections.iter().find(|s| s.0 == ty)
}

fn field<'a>(sec: &'a SideSection, key: &str) -> Option<(i64, i64)> {
    sec.1.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
}

#[test]
fn oracle_ffmpeg_sei_side_data() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };

    let dir = std::env::temp_dir().join("rustmpeg_h264_sei_oracle");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let base_path = dir.join("base.h264");
    let inj_path = dir.join("injected.h264");

    // 1. Encode a tiny base stream with the oracle ffmpeg (libx264).
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=16x16:rate=1",
            "-frames:v", "1", "-c:v", "libx264", "-f", "h264",
        ])
        .arg(&base_path)
        .status();
    let Ok(status) = status else {
        eprintln!("skip: cannot run ffmpeg");
        return;
    };
    if !status.success() {
        eprintln!("skip: ffmpeg libx264 encode failed");
        return;
    }
    let base = std::fs::read(&base_path).unwrap();

    // 2. Hand-crafted SEI NALs (SPS-independent payload types).
    let content_light = sei_nal(&sei_rbsp(&[(144, BitWriter::new().put(1000, 16).put(400, 16).bytes())]));
    let ambient = sei_nal(&sei_rbsp(&[(148, BitWriter::new().put(1000, 32).put(0, 16).put(0, 16).bytes())]));
    let mut mp = Vec::new();
    for v in [1000u16, 1001, 1002, 1003, 1004, 1005, 2000, 2001] {
        mp.extend_from_slice(&v.to_be_bytes());
    }
    mp.extend_from_slice(&10_000_000u32.to_be_bytes());
    mp.extend_from_slice(&1u32.to_be_bytes());
    let mastering = sei_nal(&sei_rbsp(&[(137, mp)]));
    let display_orient = sei_nal(&sei_rbsp(&[(47, BitWriter::new()
        .put(0, 1).put(1, 1).put(0, 1).put(0x1234, 16).put_ue(0).put(0, 1)
        .bytes())]));
    let frame_packing = sei_nal(&sei_rbsp(&[(45, BitWriter::new()
        .put_ue(0).put(0, 1).put(3, 7).put(0, 1).put(1, 6)
        .put(0, 3).put(1, 1).put(0, 2).put(0, 16).put(0, 8).put_ue(0).put(0, 1)
        .bytes())]));
    let injected = vec![content_light, ambient, mastering, display_orient, frame_packing];

    // 3. Our parser on the injected RBSPs (no SPS needed for these types).
    let mut ours = H264SEIContext::default();
    for nal in &injected {
        let rbsp = nal_to_rbsp(nal);
        let mut gb = GetBitContext::init_get_bits(&rbsp);
        let ret = h264_sei::ff_h264_sei_decode(&mut ours, &mut gb, &empty_ps(), None);
        assert_eq!(ret, 0, "our SEI decode failed");
    }

    // 4. ffprobe on the injected stream (FFmpeg's own h264_sei.c path).
    std::fs::write(&inj_path, inject_sei(&base, &injected)).unwrap();
    let out = Command::new(&ffprobe)
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "frame_side_data", "-of", "default=nw=1",
        ])
        .arg(&inj_path)
        .output()
        .expect("run ffprobe");
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let sections = parse_side_data(&text);

    // 5. Compare our parsed fields with FFmpeg's decoded side data.
    let cl = section(&sections, "Content light level metadata").expect("content light side data");
    assert_eq!(field(cl, "max_content"), Some((1000, 1)));
    assert_eq!(field(cl, "max_average"), Some((400, 1)));
    assert_eq!(ours.common.content_light.max_content_light_level, 1000);
    assert_eq!(ours.common.content_light.max_pic_average_light_level, 400);

    let av = section(&sections, "Ambient viewing environment").expect("ambient side data");
    assert_eq!(field(av, "ambient_illuminance"), Some((1000, 10000)));
    assert_eq!(field(av, "ambient_light_x"), Some((0, 50000)));
    assert_eq!(field(av, "ambient_light_y"), Some((0, 50000)));
    assert_eq!(ours.common.ambient_viewing_environment.ambient_illuminance, 1000);

    let md = section(&sections, "Mastering display metadata").expect("mastering side data");
    // h2645_sei.c maps display_primaries through [2,0,1] (HEVC g,b,r -> r,g,b).
    assert_eq!(field(md, "red_x"), Some((1004, 50000)));
    assert_eq!(field(md, "red_y"), Some((1005, 50000)));
    assert_eq!(field(md, "green_x"), Some((1000, 50000)));
    assert_eq!(field(md, "green_y"), Some((1001, 50000)));
    assert_eq!(field(md, "blue_x"), Some((1002, 50000)));
    assert_eq!(field(md, "blue_y"), Some((1003, 50000)));
    assert_eq!(field(md, "white_point_x"), Some((2000, 50000)));
    assert_eq!(field(md, "white_point_y"), Some((2001, 50000)));
    assert_eq!(field(md, "min_luminance"), Some((1, 10000)));
    assert_eq!(field(md, "max_luminance"), Some((10_000_000, 10000)));
    let m = &ours.common.mastering_display;
    assert_eq!(m.display_primaries[2], [1004, 1005]); // red
    assert_eq!(m.display_primaries[0], [1000, 1001]); // green
    assert_eq!(m.display_primaries[1], [1002, 1003]); // blue
    assert_eq!(m.white_point, [2000, 2001]);
    assert_eq!(m.min_luminance, 1);
    assert_eq!(m.max_luminance, 10_000_000);

    // Display orientation: FFmpeg builds a displaymatrix; our parser keeps the
    // raw fields. Recompute the matrix with the crate's display helpers and
    // compare the rotation FFmpeg reports (libm may differ by <1 degree).
    let dm = section(&sections, "3x3 displaymatrix").expect("displaymatrix side data");
    let rotation = field(dm, "rotation").map(|(n, _)| n as f64).unwrap_or(f64::NAN);
    let o = &ours.common.display_orientation;
    assert_eq!(o.anticlockwise_rotation, 0x1234);
    assert_eq!(o.hflip, 1);
    assert_eq!(o.vflip, 0);
    let angle = o.anticlockwise_rotation as f64 * 360.0 / 65536.0;
    let angle = -angle * (1 - 2 * (o.hflip != 0) as i32) as f64 * (1 - 2 * (o.vflip != 0) as i32) as f64;
    let mut matrix = [0i32; 9];
    rustmpeg_util::display::av_display_rotation_set(&mut matrix, angle);
    rustmpeg_util::display::av_display_matrix_flip(&mut matrix, o.hflip, o.vflip);
    let ours_rotation = rustmpeg_util::display::av_display_rotation_get(&matrix);
    assert!(
        (ours_rotation - rotation).abs() <= 1.0,
        "display rotation mismatch: ours {ours_rotation} ffprobe {rotation}"
    );

    // Frame packing: FFmpeg emits a Stereo 3D side data entry.
    assert!(
        section(&sections, "Stereo 3D").is_some(),
        "stereo3d side data missing"
    );
    let fp = &ours.common.frame_packing;
    assert_eq!(fp.arrangement_type, 3);
    assert_eq!(fp.content_interpretation_type, 1);

    let _ = std::fs::remove_dir_all(&dir);
}
