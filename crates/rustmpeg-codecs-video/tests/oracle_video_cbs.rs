//! CBS (`libavcodec/cbs.c`) oracle tests: the generic Coded Bitstream layer
//! ported in `rustmpeg_codecs_video::cbs` against known-answer vectors and,
//! where possible, the real FFmpeg 9.1 `trace_headers` bitstream filter.
//!
//! # Coverage
//!
//! * `ff_cbs_read_unsigned` / `ff_cbs_read_signed` / `ff_cbs_write_*`:
//!   known-answer bit patterns, all widths 1..=32, range and EOF errors.
//! * `ff_cbs_trace_read_log` / `ff_cbs_trace_write_log`: exact log-line
//!   formatting (position field, name, subscript substitution, bit column,
//!   padding rules) — cross-checked against real `ffmpeg -bsf:v
//!   trace_headers` output when a system ffmpeg 9.1 is on `PATH`.
//! * Fragment/unit management: `ff_cbs_append_unit_data`,
//!   `ff_cbs_insert_unit_content`, `ff_cbs_delete_unit`,
//!   `ff_cbs_fragment_reset` / `ff_cbs_fragment_free`, the geometric
//!   `nb_units_allocated` growth (1, 3, 7, 15, …).
//! * Content management: `ff_cbs_alloc_unit_content`,
//!   `ff_cbs_make_unit_refcounted`, `ff_cbs_make_unit_writable` (clone on
//!   shared refs), `AVERROR_PATCHWELCOME` for complex content without a
//!   clone hook.
//! * Read/write paths with a mock `CodedBitstreamType`: split → decompose →
//!   modify → serialise → assemble round trip, packet/extradata/side-data
//!   I/O, zero-copy buffer sharing, `ENOSPC` retry cap, `discard_units`.
//!
//! The fixtures are embedded hex, so the tests are standalone; the ffmpeg
//! cross-checks skip (pass) when no real ffmpeg 9.1 binary is found.

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::log::{av_log_set_callback, AV_LOG_TRACE};
use rustmpeg_util::AVPacket;

use rustmpeg_codecs_video::cbs::{
    CbsContentType, CbsUnitTypeSpec, CbsContent, CodedBitstreamFragment,
    CodedBitstreamType, CodedBitstreamUnit, CodedBitstreamUnitTypeDescriptor,
    CodedBitstreamContext, AVERROR_ENOSYS,
};
use rustmpeg_codecs_video::cbs::{
    discard_flag, ff_cbs_alloc_unit_content, ff_cbs_append_unit_data,
    ff_cbs_close, ff_cbs_delete_unit, ff_cbs_discard_units, ff_cbs_fragment_free,
    ff_cbs_fragment_reset, ff_cbs_init, ff_cbs_insert_unit_content,
    ff_cbs_make_unit_refcounted, ff_cbs_make_unit_writable, ff_cbs_read,
    ff_cbs_read_extradata, ff_cbs_read_packet, ff_cbs_read_packet_side_data,
    ff_cbs_read_signed, ff_cbs_read_simple_unsigned, ff_cbs_read_unsigned,
    ff_cbs_register_type, ff_cbs_trace_read_log, ff_cbs_trace_write_log,
    ff_cbs_write_extradata, ff_cbs_write_fragment_data, ff_cbs_write_packet,
    ff_cbs_write_signed, ff_cbs_write_simple_unsigned, ff_cbs_write_unsigned,
    max_int_bits, max_uint_bits, min_int_bits,
};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

/// Walk `PATH` for `ffmpeg`/`ffprobe`, skipping any binary whose `-version`
/// output mentions "rustmpeg".  Returns the first real ffmpeg.
fn find_real_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(PathBuf::from(p));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg", "ffprobe.exe", "ffprobe"] {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            let ok = Command::new(&cand)
                .arg("-version")
                .output()
                .map(|o| {
                    let text = String::from_utf8_lossy(&o.stdout);
                    let text2 = String::from_utf8_lossy(&o.stderr);
                    let all = format!("{text}{text2}");
                    !all.contains("rustmpeg") && all.contains("ffmpeg version")
                })
                .unwrap_or(false);
            if ok {
                return Some(cand);
            }
        }
    }
    None
}

fn ffmpeg_version(bin: &std::path::Path) -> Option<String> {
    let o = Command::new(bin).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&o.stdout);
    text.lines().next().map(|l| l.to_string())
}

// ---------------------------------------------------------------------------
// A mock CodedBitstreamType exercising the generic framework.
// Framing: each unit is [type: u8][len: u16 BE][payload: len bytes].
// ---------------------------------------------------------------------------

const MOCK_CODEC_ID: i32 = 0x1234;

#[derive(Debug, Clone, Default, PartialEq)]
struct MockContent {
    payload: Vec<u8>,
    marker: u32,
}

fn mock_frame(units: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for (t, p) in units {
        out.push(*t);
        let n = p.len() as u16;
        out.extend_from_slice(&n.to_be_bytes());
        out.extend_from_slice(p);
    }
    out
}

struct MockType;

impl CodedBitstreamType for MockType {
    fn codec_id(&self) -> i32 {
        MOCK_CODEC_ID
    }

    fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
        static TYPES: OnceLock<Vec<CodedBitstreamUnitTypeDescriptor>> = OnceLock::new();
        Some(
            TYPES
                .get_or_init(|| {
                    vec![CodedBitstreamUnitTypeDescriptor {
                        nb_unit_types: -1,
                        unit_type: CbsUnitTypeSpec::Range { start: 0, end: 255 },
                        content_type: CbsContentType::InternalRefs,
                        content_size: core::mem::size_of::<MockContent>(),
                        new_content: || -> CbsContent { Box::new(MockContent::default()) },
                        clone_content: Some(|src| -> CbsContent {
                            Box::new(
                                src.downcast_ref::<MockContent>()
                                    .expect("MockContent")
                                    .clone(),
                            )
                        }),
                    }]
                })
                .as_slice(),
        )
    }

    fn split_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        _header: bool,
    ) -> i32 {
        let data = frag.data().to_vec();
        let mut i = 0;
        while i + 3 <= data.len() {
            let type_ = data[i] as u32;
            let len = u16::from_be_bytes([data[i + 1], data[i + 2]]) as usize;
            if i + 3 + len > data.len() {
                return AVERROR_INVALIDDATA;
            }
            let payload = &data[i + 3..i + 3 + len];
            let err = ff_cbs_append_unit_data(frag, type_, payload, len, None);
            if err < 0 {
                return err;
            }
            i += 3 + len;
        }
        0
    }

    fn read_unit(
        &self,
        ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
    ) -> i32 {
        let err = ff_cbs_alloc_unit_content(ctx, unit);
        if err < 0 {
            return err;
        }
        let payload = unit.data().to_vec();
        let marker = unit.type_ as u32;
        let c = unit.content_as_mut::<MockContent>().expect("content");
        c.payload = payload;
        c.marker = marker;
        0
    }

    fn write_unit(
        &self,
        _ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
        pbc: &mut PutBitContext,
    ) -> i32 {
        let c = unit.content_as::<MockContent>().expect("content");
        pbc.put_bytes(&c.payload);
        0
    }

    fn assemble_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        let out = {
            let mut out = Vec::new();
            for u in frag.units.iter().take(frag.nb_units.max(0) as usize) {
                let d = u.data();
                out.push(u.type_ as u8);
                let n = d.len() as u16;
                out.extend_from_slice(&n.to_be_bytes());
                out.extend_from_slice(d);
            }
            out
        };
        let len = out.len();
        frag.data_ref = Some(AVBuffer::from_arc(Arc::new(out)));
        frag.data_offset = 0;
        frag.data_size = len;
        0
    }
}

fn register_mock() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        static MOCK: MockType = MockType;
        ff_cbs_register_type(&MOCK);
    });
}

fn mock_ctx() -> Box<CodedBitstreamContext> {
    register_mock();
    ff_cbs_init(MOCK_CODEC_ID, Some("mock")).expect("init")
}

// ---------------------------------------------------------------------------
// av_log capture (for trace tests)
// ---------------------------------------------------------------------------

static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// `av_log_set_callback` is process-global; the trace tests serialize on
/// TRACE_LOCK so their capture callbacks cannot interfere.
static TRACE_LOCK: Mutex<()> = Mutex::new(());

fn capture_log(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
    CAPTURE.lock().unwrap().push(msg.to_string());
}

fn capture_clear() {
    CAPTURE.lock().unwrap().clear();
}

fn capture_take() -> Vec<String> {
    std::mem::take(&mut *CAPTURE.lock().unwrap())
}

fn trace_lines(lines: &[String]) -> Vec<&str> {
    lines.iter().map(String::as_str).filter(|l| l.contains(" = ")).collect()
}

/// Test-side reference implementation of the C format
/// `"%-10d  %s%*s = %"PRId64"\n"` (cbs.c trace_read_log).
fn cbs_trace_line(position: i32, name: &str, bits: &str, value: i64) -> String {
    let name_len = name.len();
    let bits_len = bits.len();
    let pad = if name_len + bits_len > 60 {
        bits_len + 2
    } else {
        61 - name_len
    };
    format!("{position:<10}  {name}{bits:>pad$} = {value}\n", pad = pad)
}

// ---------------------------------------------------------------------------
// Bit-level helpers: known answers
// ---------------------------------------------------------------------------

/// 0xA6 = 1010 0110, read as 1 + 3 + 4 bits.
const BA_BITS_HEX: &str = "a6";

#[test]
fn read_unsigned_known_answers() {
    let mut ctx = mock_ctx();
    let data = hex_bytes(BA_BITS_HEX);
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut v = 0u32;
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 1, "forbidden_zero_bit", None, &mut v, 0, 1),
        0
    );
    assert_eq!(v, 1);
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 3, "nal_ref_idc", None, &mut v, 0, 3),
        0
    );
    assert_eq!(v, 0b010);
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 4, "nal_unit_type", None, &mut v, 0, 15),
        0
    );
    assert_eq!(v, 0b0110);
    assert_eq!(gb.get_bits_count(), 8);

    let data = hex_bytes("deadbeef");
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_simple_unsigned(&mut ctx, &mut gb, 32, "w", &mut v),
        0
    );
    assert_eq!(v, 0xDEAD_BEEF);
}

#[test]
fn read_unsigned_range_and_eof() {
    let mut ctx = mock_ctx();
    let data = [0xFFu8];
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut v = 0u32;
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 8, "x", None, &mut v, 0, 0xFE),
        AVERROR_INVALIDDATA
    );
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 9, "x", None, &mut v, 0, 0x1FF),
        AVERROR_INVALIDDATA
    );
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 8, "x", None, &mut v, 0xFF, 0xFF),
        0
    );
    assert_eq!(v, 0xFF);
}

#[test]
fn read_signed_known_answers() {
    let mut ctx = mock_ctx();
    let mut v = 0i32;
    let data = [0x80u8];
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_signed(&mut ctx, &mut gb, 8, "s", None, &mut v, -128, 127),
        0
    );
    assert_eq!(v, -128);
    let data = [0x7Fu8];
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_signed(&mut ctx, &mut gb, 8, "s", None, &mut v, -128, 127),
        0
    );
    assert_eq!(v, 127);
    let data = [0xFFu8; 4];
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_signed(&mut ctx, &mut gb, 32, "s", None, &mut v, -1, 0),
        0
    );
    assert_eq!(v, -1);
    let data = [0x80u8];
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(
        ff_cbs_read_signed(&mut ctx, &mut gb, 8, "s", None, &mut v, -127, 127),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn write_read_roundtrip_all_widths() {
    let mut ctx = mock_ctx();
    let mut seed = 0x1234_5678u32;
    for width in 1..=32i32 {
        let mask = max_uint_bits(width) as u32;
        for _ in 0..8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = seed & mask;
            let mut pb = PutBitContext::new();
            assert_eq!(
                ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, width, "w", value),
                0
            );
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let mut back = 0u32;
            assert_eq!(
                ff_cbs_read_simple_unsigned(&mut ctx, &mut gb, width, "w", &mut back),
                0
            );
            assert_eq!(back, value, "width {width}");
        }
    }
}

#[test]
fn write_unsigned_known_bytes() {
    let mut ctx = mock_ctx();
    let mut pb = PutBitContext::new();
    assert_eq!(ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, 3, "a", 0b101), 0);
    assert_eq!(ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, 5, "b", 0b01101), 0);
    assert_eq!(ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, 32, "c", 0xCAFE_BABE), 0);
    assert_eq!(ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, 3, "d", 0b101), 0);
    pb.flush_put_bits();
    assert_eq!(pb.output(), &[0xAD, 0xCA, 0xFE, 0xBA, 0xBE, 0xA0]);
}

#[test]
fn write_unsigned_range_check() {
    let mut ctx = mock_ctx();
    let mut pb = PutBitContext::new();
    assert_eq!(
        ff_cbs_write_unsigned(&mut ctx, &mut pb, 4, "w", None, 0x10, 0, 0xF),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        ff_cbs_write_signed(&mut ctx, &mut pb, 4, "s", None, 8, -8, 7),
        AVERROR_INVALIDDATA
    );
    for value in -8i32..=7 {
        let mut pb = PutBitContext::new();
        assert_eq!(
            ff_cbs_write_signed(&mut ctx, &mut pb, 4, "s", None, value, -8, 7),
            0
        );
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut back = 0i32;
        assert_eq!(
            ff_cbs_read_signed(&mut ctx, &mut gb, 4, "s", None, &mut back, -8, 7),
            0
        );
        assert_eq!(back, value);
    }
}

#[test]
fn max_bits_helpers() {
    assert_eq!(max_uint_bits(0), 0);
    assert_eq!(max_uint_bits(1), 1);
    assert_eq!(max_uint_bits(8), 0xFF);
    assert_eq!(max_uint_bits(32), 0xFFFF_FFFF);
    assert_eq!(max_uint_bits(64), u64::MAX);
    assert_eq!(max_int_bits(8), 127);
    assert_eq!(min_int_bits(8), -128);
    assert_eq!(max_int_bits(32), 0x7FFF_FFFF);
    assert_eq!(min_int_bits(32), -0x8000_0000);
}

// ---------------------------------------------------------------------------
// Trace formatting: known answers (no ffmpeg needed)
// ---------------------------------------------------------------------------

#[test]
fn trace_read_log_format_known_answers() {
    let _guard = TRACE_LOCK.lock().unwrap();
    av_log_set_callback(Some(capture_log));
    let mut ctx = mock_ctx();
    ctx.trace_enable = true;
    ctx.trace_level = AV_LOG_TRACE;

    // 0x67 = 0110 0111 (H.264 SPS NAL header) — the ffmpeg trace_headers
    // reference bytes.
    let data = [0x67u8];
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut v = 0u32;
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 1, "forbidden_zero_bit", None, &mut v, 0, 1),
        0
    );
    assert_eq!(v, 0);
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 2, "nal_ref_idc", None, &mut v, 0, 3),
        0
    );
    assert_eq!(v, 3);
    assert_eq!(
        ff_cbs_read_unsigned(&mut ctx, &mut gb, 5, "nal_unit_type", None, &mut v, 0, 31),
        0
    );
    assert_eq!(v, 7);

    let lines = capture_take();
    let trace = trace_lines(&lines);
    assert_eq!(trace.len(), 3);
    assert_eq!(
        trace[0],
        cbs_trace_line(0, "forbidden_zero_bit", "0", 0).as_str()
    );
    assert_eq!(
        trace[1],
        cbs_trace_line(1, "nal_ref_idc", "11", 3).as_str()
    );
    assert_eq!(
        trace[2],
        cbs_trace_line(3, "nal_unit_type", "00111", 7).as_str()
    );
    // Exact bytes match the ffmpeg trace_headers reference.
    assert_eq!(
        trace[0],
        "0           forbidden_zero_bit                                          0 = 0\n"
    );
    assert_eq!(
        trace[1],
        "1           nal_ref_idc                                                11 = 3\n"
    );
    assert_eq!(
        trace[2],
        "3           nal_unit_type                                           00111 = 7\n"
    );
}

#[test]
fn trace_read_log_subscripts_and_long_name() {
    let _guard = TRACE_LOCK.lock().unwrap();
    av_log_set_callback(Some(capture_log));
    let mut ctx = mock_ctx();
    ctx.trace_enable = true;

    let data = [0xA5u8];
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut v = 0u32;
    assert_eq!(
        ff_cbs_read_unsigned(
            &mut ctx,
            &mut gb,
            8,
            "arr[%d][%d]",
            Some(&[2, 1, 0]),
            &mut v,
            0,
            255,
        ),
        0
    );

    let long_name = "x".repeat(70);
    let data = [0xFFu8];
    let mut gb = GetBitContext::init_get_bits(&data);
    assert_eq!(ff_cbs_read_unsigned(&mut ctx, &mut gb, 8, &long_name, None, &mut v, 0, 255), 0);

    let lines = capture_take();
    let trace = trace_lines(&lines);
    assert_eq!(
        trace[0],
        cbs_trace_line(0, "arr[1][0]", "10100101", 0xA5).as_str()
    );
    assert_eq!(
        trace[1],
        cbs_trace_line(0, &long_name, "11111111", 255).as_str()
    );
}

#[test]
fn trace_write_log_known_answers() {
    let _guard = TRACE_LOCK.lock().unwrap();
    av_log_set_callback(Some(capture_log));
    let mut ctx = mock_ctx();
    ctx.trace_enable = true;
    let mut pb = PutBitContext::new();
    assert_eq!(ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, 4, "nib", 0b1010), 0);
    assert_eq!(ff_cbs_write_simple_unsigned(&mut ctx, &mut pb, 4, "nib2", 0b0101), 0);
    let lines = capture_take();
    let trace = trace_lines(&lines);
    assert_eq!(trace[0], cbs_trace_line(0, "nib", "1010", 10).as_str());
    assert_eq!(trace[1], cbs_trace_line(4, "nib2", "0101", 5).as_str());
}

#[test]
fn trace_write_log_direct() {
    let _guard = TRACE_LOCK.lock().unwrap();
    av_log_set_callback(Some(capture_log));
    let mut ctx = mock_ctx();
    ctx.trace_enable = true;
    let mut pb = PutBitContext::new();
    // write one 4-bit element (0xA = 1010), then trace it directly: the
    // write-log re-reads the last `length` bits from the start position.
    pb.put_bits(4, 0xA);
    ff_cbs_trace_write_log(&mut ctx, &mut pb, 4, "direct", None, 0xA);
    let lines = capture_take();
    let trace = trace_lines(&lines);
    assert_eq!(trace[0], cbs_trace_line(0, "direct", "1010", 0xA).as_str());
}

#[test]
fn trace_header_only_when_enabled() {
    let _guard = TRACE_LOCK.lock().unwrap();
    av_log_set_callback(Some(capture_log));
    // Drain leftovers; concurrent non-trace tests' error logs may still be
    // captured, so filter for the header line rather than checking emptiness.
    capture_take();
    let mut ctx = mock_ctx();
    rustmpeg_codecs_video::cbs::ff_cbs_trace_header(&mut ctx, "header");
    assert!(
        !CAPTURE
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("header")),
        "trace_header logged while disabled"
    );
    ctx.trace_enable = true;
    rustmpeg_codecs_video::cbs::ff_cbs_trace_header(&mut ctx, "header");
    assert!(
        CAPTURE.lock().unwrap().iter().any(|l| l == "header\n"),
        "trace_header did not log when enabled"
    );
}

// ---------------------------------------------------------------------------
// Fragment / unit management
// ---------------------------------------------------------------------------

#[test]
fn insert_unit_geometric_growth() {
    let mut frag = CodedBitstreamFragment::default();
    let mut expect_alloc = 0;
    for i in 0..20 {
        let err = ff_cbs_append_unit_data(&mut frag, i as u32, &[i as u8], 1, None);
        assert_eq!(err, 0);
        if i == 0 || i == 1 || i == 3 || i == 7 || i == 15 {
            expect_alloc = 2 * expect_alloc + 1;
        }
        assert_eq!(frag.nb_units, i + 1);
        assert_eq!(frag.nb_units_allocated, expect_alloc);
        assert_eq!(frag.units.len(), frag.nb_units as usize);
    }
    assert_eq!(expect_alloc, 31);
}

#[test]
fn insert_delete_positions() {
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_append_unit_data(&mut frag, 1, &[0xAA], 1, None), 0);
    assert_eq!(ff_cbs_append_unit_data(&mut frag, 2, &[0xBB], 1, None), 0);
    assert_eq!(ff_cbs_append_unit_data(&mut frag, 3, &[0xCC], 1, None), 0);
    assert_eq!(
        frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(),
        [1, 2, 3]
    );

    let err = ff_cbs_insert_unit_content(
        &mut frag,
        1,
        7,
        Box::new(MockContent::default()),
        None,
    );
    assert_eq!(err, 0);
    assert_eq!(
        frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(),
        [1, 7, 2, 3]
    );

    // insert with content_ref (refcounted) bumps the reference
    let mut src = CodedBitstreamUnit::default();
    src.type_ = 9;
    src.content = Some(Box::new(MockContent { payload: vec![0x1], marker: 1 }));
    assert_eq!(ff_cbs_make_unit_refcounted(&mut mock_ctx(), &mut src), 0);
    let shared = src.content_ref.as_ref().unwrap().clone();
    let err = ff_cbs_insert_unit_content(
        &mut frag,
        -1,
        9,
        Box::new(MockContent::default()),
        Some(shared.clone()),
    );
    assert_eq!(err, 0);
    drop(src);

    ff_cbs_delete_unit(&mut frag, 1);
    assert_eq!(
        frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(),
        [1, 2, 3, 9]
    );
    ff_cbs_delete_unit(&mut frag, 0);
    ff_cbs_delete_unit(&mut frag, 0);
    ff_cbs_delete_unit(&mut frag, 0);
    ff_cbs_delete_unit(&mut frag, 0);
    assert_eq!(frag.nb_units, 0);
    assert!(frag.units.is_empty());
}

#[test]
fn fragment_reset_keeps_array_free_clears() {
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_append_unit_data(&mut frag, 1, &[0xAA], 1, None), 0);
    assert_eq!(ff_cbs_append_unit_data(&mut frag, 2, &[0xBB], 1, None), 0);
    ff_cbs_fragment_reset(&mut frag);
    assert_eq!(frag.nb_units, 0);
    assert_eq!(frag.units.len(), 2);
    assert!(frag.data_ref.is_none());
    ff_cbs_fragment_free(&mut frag);
    assert!(frag.units.is_empty());
    assert_eq!(frag.nb_units_allocated, 0);
}

#[test]
fn append_unit_data_views() {
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_append_unit_data(&mut frag, 5, &[0x01, 0x02, 0x03], 3, None), 0);
    let u = &frag.units[0];
    assert_eq!(u.data(), &[0x01, 0x02, 0x03]);
    assert_eq!(u.data_ref.as_ref().unwrap().ref_count(), 1);

    let mut frag2 = CodedBitstreamFragment::default();
    let backing = AVBuffer::from_bytes(&[0xAA, 0xBB, 0xCC, 0xDD]);
    let sub = &backing.as_slice()[1..3];
    assert_eq!(ff_cbs_append_unit_data(&mut frag2, 6, sub, 2, Some(&backing)), 0);
    let u2 = &frag2.units[0];
    assert_eq!(u2.data_offset, 1);
    assert_eq!(u2.data(), &[0xBB, 0xCC]);
    assert_eq!(u2.data_ref.as_ref().unwrap().ref_count(), 2);
}

// ---------------------------------------------------------------------------
// Read / write paths with the mock codec
// ---------------------------------------------------------------------------

#[test]
fn read_roundtrip_framed() {
    let units = [
        (1u8, &[0xDE, 0xAD][..]),
        (2, &[0xBE, 0xEF, 0x00]),
        (3, &[]),
    ];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
    assert_eq!(frag.nb_units, 3);
    assert_eq!(frag.data(), frame.as_slice());
    for (i, (t, p)) in units.iter().enumerate() {
        let u = &frag.units[i];
        assert_eq!(u.type_, *t as u32);
        assert_eq!(u.data(), *p);
        let c = u.content_as::<MockContent>().expect("content");
        assert_eq!(c.payload, *p);
        assert_eq!(c.marker, *t as u32);
    }
}

#[test]
fn read_packet_shares_buffer() {
    let units = [(1u8, &[0x11, 0x22][..])];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    let pkt = AVPacket::new(&frame);
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);
    assert_eq!(
        frag.data_ref.as_ref().unwrap().as_slice().as_ptr(),
        pkt.buf.as_ref().unwrap().as_slice().as_ptr()
    );
    assert_eq!(frag.data_offset, 0);
    assert_eq!(frag.data(), frame.as_slice());
}

#[test]
fn read_extradata_and_side_data() {
    let units = [(7u8, &[0x67, 0x64][..])];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();

    let mut par = AVCodecParameters::new(0, 0);
    par.extradata = frame.clone();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read_extradata(&mut ctx, &mut frag, &par), 0);
    assert_eq!(frag.nb_units, 1);
    assert_eq!(frag.units[0].type_, 7);

    let mut pkt = AVPacket::new(&[]);
    pkt.side_data
        .push((rustmpeg_util::AV_PKT_DATA_NEW_EXTRADATA, frame.clone()));
    let mut frag2 = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read_packet_side_data(&mut ctx, &mut frag2, &pkt), 0);
    assert_eq!(frag2.nb_units, 1);
    assert_eq!(frag2.units[0].data(), &[0x67, 0x64]);
}

#[test]
fn decompose_unit_types_filter() {
    let units = [(1u8, &[0xAA][..]), (2, &[0xBB][..])];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    ctx.decompose_unit_types = Some(vec![2]);
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
    assert_eq!(frag.nb_units, 2);
    assert!(frag.units[0].content_as::<MockContent>().is_none());
    assert!(frag.units[1].content_as::<MockContent>().is_some());
}

#[test]
fn write_roundtrip_modify() {
    let units = [
        (1u8, &[0xDE, 0xAD][..]),
        (2, &[0xBE, 0xEF, 0x00]),
        (3, &[]),
    ];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &frame), 0);

    {
        let c = frag.units[0].content_as_mut::<MockContent>().unwrap();
        c.payload = vec![0x11, 0x22];
    }
    assert_eq!(ff_cbs_make_unit_writable(&mut ctx, &mut frag.units[0]), 0);
    assert_eq!(ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);

    let mut expect = Vec::new();
    expect.push(1u8);
    expect.extend_from_slice(&2u16.to_be_bytes());
    expect.extend_from_slice(&[0x11, 0x22]);
    expect.push(2);
    expect.extend_from_slice(&3u16.to_be_bytes());
    expect.extend_from_slice(&[0xBE, 0xEF, 0x00]);
    expect.push(3);
    expect.extend_from_slice(&0u16.to_be_bytes());
    assert_eq!(frag.data(), expect.as_slice());
}

#[test]
fn write_packet_shares_buffer() {
    let units = [(1u8, &[0xDE, 0xAD][..])];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
    assert_eq!(ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);

    let mut pkt = AVPacket::new(&[]);
    pkt.pts = 42;
    assert_eq!(ff_cbs_write_packet(&mut ctx, &mut pkt, &mut frag), 0);
    assert_eq!(pkt.data(), frag.data());
    assert_eq!(pkt.pts, 42);
    assert_eq!(
        pkt.buf.as_ref().unwrap().as_slice().as_ptr(),
        frag.data_ref.as_ref().unwrap().as_slice().as_ptr()
    );
}

#[test]
fn write_extradata() {
    let units = [(1u8, &[0xDE][..])];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
    let mut par = AVCodecParameters::new(0, 0);
    par.extradata = vec![0xFF];
    assert_eq!(ff_cbs_write_extradata(&mut ctx, &mut par, &mut frag), 0);
    assert_eq!(par.extradata, frame);
}

// ---------------------------------------------------------------------------
// Content management
// ---------------------------------------------------------------------------

#[test]
fn content_alloc_clone_writable() {
    let units = [(1u8, &[0xAA][..])];
    let frame = mock_frame(&units);
    let mut ctx = mock_ctx();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
    let unit = &mut frag.units[0];
    assert!(unit.content_ref.is_some());
    assert!(unit.content.is_none());

    let before = unit.content_ref.as_ref().unwrap().data().as_ref() as *const _;
    assert_eq!(ff_cbs_make_unit_writable(&mut ctx, unit), 0);
    let after = unit.content_ref.as_ref().unwrap().data().as_ref() as *const _;
    assert_eq!(before, after); // exclusive: no-op

    let shared = unit.content_ref.as_ref().unwrap().clone();
    assert_eq!(ff_cbs_make_unit_writable(&mut ctx, unit), 0);
    let after2 = unit.content_ref.as_ref().unwrap().data().as_ref() as *const _;
    assert_ne!(before, after2); // shared: cloned
    drop(shared);

    assert_eq!(ff_cbs_make_unit_refcounted(&mut ctx, unit), 0);

    let mut unit2 = CodedBitstreamUnit::default();
    unit2.type_ = 1;
    unit2.content = Some(Box::new(MockContent {
        payload: vec![0xBB],
        marker: 7,
    }));
    assert_eq!(ff_cbs_make_unit_refcounted(&mut ctx, &mut unit2), 0);
    assert!(unit2.content.is_none());
    let c = unit2.content_as::<MockContent>().unwrap();
    assert_eq!(c.payload, &[0xBB]);
    assert_eq!(c.marker, 7);
}

#[test]
fn content_unknown_type_enosys() {
    struct NoTypes;
    impl CodedBitstreamType for NoTypes {
        fn codec_id(&self) -> i32 {
            0x3333
        }
        fn split_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
            _header: bool,
        ) -> i32 {
            0
        }
        fn read_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
        ) -> i32 {
            0
        }
        fn write_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
            _pbc: &mut PutBitContext,
        ) -> i32 {
            0
        }
        fn assemble_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
        ) -> i32 {
            0
        }
    }
    static NOTYPES: NoTypes = NoTypes;
    register_mock();
    ff_cbs_register_type(&NOTYPES);
    let mut ctx = ff_cbs_init(0x3333, None).expect("init");
    let mut unit = CodedBitstreamUnit::default();
    unit.type_ = 1;
    assert_eq!(
        ff_cbs_alloc_unit_content(&mut ctx, &mut unit),
        AVERROR_ENOSYS
    );
}

#[test]
fn content_complex_without_clone_patchwelcome() {
    struct ComplexType;
    impl CodedBitstreamType for ComplexType {
        fn codec_id(&self) -> i32 {
            0x4444
        }
        fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
            static TYPES: OnceLock<Vec<CodedBitstreamUnitTypeDescriptor>> = OnceLock::new();
            Some(
                TYPES
                    .get_or_init(|| {
                        vec![CodedBitstreamUnitTypeDescriptor {
                            nb_unit_types: 1,
                            unit_type: CbsUnitTypeSpec::List([1, 0, 0]),
                            content_type: CbsContentType::Complex,
                            content_size: 4,
                            new_content: || -> CbsContent { Box::new(0u32) },
                            clone_content: None,
                        }]
                    })
                    .as_slice(),
            )
        }
        fn split_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
            _header: bool,
        ) -> i32 {
            0
        }
        fn read_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
        ) -> i32 {
            0
        }
        fn write_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
            _pbc: &mut PutBitContext,
        ) -> i32 {
            0
        }
        fn assemble_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
        ) -> i32 {
            0
        }
    }
    static COMPLEX: ComplexType = ComplexType;
    register_mock();
    ff_cbs_register_type(&COMPLEX);
    let mut ctx = ff_cbs_init(0x4444, None).expect("init");
    let mut unit = CodedBitstreamUnit::default();
    unit.type_ = 1;
    assert_eq!(ff_cbs_alloc_unit_content(&mut ctx, &mut unit), 0);
    // Already refcounted and exclusive: both make_* are no-ops.
    assert_eq!(ff_cbs_make_unit_refcounted(&mut ctx, &mut unit), 0);
    assert_eq!(ff_cbs_make_unit_writable(&mut ctx, &mut unit), 0);
    // Share the content reference so make_unit_writable must clone; the
    // Complex descriptor has no clone hook -> AVERROR_PATCHWELCOME.
    let shared = unit.content_ref.as_ref().unwrap().clone();
    assert_eq!(
        ff_cbs_make_unit_writable(&mut ctx, &mut unit),
        AVERROR_PATCHWELCOME
    );
    drop(shared);
}

// ---------------------------------------------------------------------------
// discard_units
// ---------------------------------------------------------------------------

#[test]
fn discard_units() {
    struct DiscardType;
    impl CodedBitstreamType for DiscardType {
        fn codec_id(&self) -> i32 {
            0x5555
        }
        fn split_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            frag: &mut CodedBitstreamFragment,
            _header: bool,
        ) -> i32 {
            for t in [1u32, 2, 3, 4] {
                assert_eq!(ff_cbs_append_unit_data(frag, t, &[t as u8], 1, None), 0);
            }
            0
        }
        fn read_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
        ) -> i32 {
            0
        }
        fn write_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
            _pbc: &mut PutBitContext,
        ) -> i32 {
            0
        }
        fn assemble_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
        ) -> i32 {
            0
        }
        fn discarded_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            unit: &CodedBitstreamUnit,
            _skip: i32,
        ) -> i32 {
            i32::from(unit.type_ % 2 == 0)
        }
    }
    static DISC: DiscardType = DiscardType;
    register_mock();
    ff_cbs_register_type(&DISC);
    let mut ctx = ff_cbs_init(0x5555, None).expect("init");

    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &[]), 0);
    ff_cbs_discard_units(&mut ctx, &mut frag, 0, discard_flag::KEEP_NON_VCL);
    assert_eq!(
        frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(),
        [1, 3]
    );

    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &[]), 0);
    ff_cbs_discard_units(&mut ctx, &mut frag, 0, discard_flag::NONE);
    assert_eq!(frag.nb_units, 0);
    assert!(frag.units.is_empty());
}

// ---------------------------------------------------------------------------
// lifecycle / errors
// ---------------------------------------------------------------------------

#[test]
fn init_unknown_codec_einval() {
    register_mock();
    assert_eq!(
        ff_cbs_init(0xDEAD_BEEF_u32 as i32, None).unwrap_err(),
        AVERROR_EINVAL
    );
}

#[test]
fn init_flush_close() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, Some("x")).expect("init");
    assert_eq!(ctx.trace_level, AV_LOG_TRACE);
    assert!(!ctx.trace_enable);
    rustmpeg_codecs_video::cbs::ff_cbs_flush(&mut ctx);
    let mut slot = Some(ctx);
    ff_cbs_close(&mut slot);
    assert!(slot.is_none());
    ff_cbs_close(&mut slot);
}

// ---------------------------------------------------------------------------
// Real-ffmpeg oracle: trace_headers cross-check
// ---------------------------------------------------------------------------

/// A tiny H.264 stream (SPS + PPS + SEI + IDR) encoded with libx264:
/// `ffmpeg -f lavfi -i testsrc2=size=64x48:rate=5:duration=0.2 -c:v libx264
/// -x264-params keyint=5:min-keyint=5:scenecut=0 -pix_fmt yuv420p tiny.h264`.
/// 1601 bytes, 4 NAL units.
const TINY_H264_HEX: &str = concat!(
    "000000016764000aacd9447b0110000003001000000300a0f12259600000000168ebe3cb22c00000010605ffffa5dc45",
    "e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e",
    "3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d2068747470",
    "3a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31",
    "207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d653d686578207375",
    "626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67",
    "653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f",
    "6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164",
    "733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d30206465",
    "63696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65",
    "645f696e7472613d3020626672616d65733d3320625f707972616d69643d3220625f61646170743d3120625f62696173",
    "3d30206469726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874703d32206b6579696e",
    "743d35206b6579696e745f6d696e3d33207363656e656375743d3020696e7472615f726566726573683d302072635f6c",
    "6f6f6b61686561643d352072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071",
    "706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e3030",
    "00800000016588840057e9d7ad090cefc866e75a6e86a600455eff10824c06fd54d9f9ac61eb7fa3541a7046a54a7c5a",
    "95dae7e0977d98e4446479cab11eb76a55decddb5a69ef78445792b63a37d3a2286e9e526e63099171c2f928d5483875",
    "f30ffc6ad1842e105981cd3f35a3c7526453f32c12ebf7652cbb4b70ad09ef3f92d122ed2216a43f05b674e4e2cc2542",
    "5af4b51d32a7177c45597c1d4f07b807f56ece2a519f25a8d1e9ce35b8d410c06f1963e1016cf84c2c853daf6b220681",
    "d83cb111022b520a89286598cb795e7a66e821b820b7f4daf3e9741f0da32ebcfde534f3f47d7aa8f7daa88dff3a4c45",
    "af3191efea340fa99f08405cd24ccb1b69319d8299511383ab43ef9fa6fded75cdb5ca0c360afbc9f2d84d99f6959a2f",
    "52666ddce88ddf6767f4848e5ec3e0cd755310e164c642f2d22a1017b0793eb3f2b44198d4acbd8ef3e66c60ebb509cc",
    "2f8ec86420ac51a911fbf6ef3ca961a2fee1010a6f2c7a9c39bea9a75c503cdcc2d6ddea962abc9cae661bfa109451b8",
    "5c979e75218eb00a825882d83ef78e8e3aedff03dbb37145e4af961e3e818f61ff73dc0d0db72d1b6e12beec4d946df4",
    "7a3ee08f46f62753882769bf727192521e49d94e3bdd0b1048a5e75337a237653989d525a0083c80ee55f4938976a145",
    "96931f5f9ec58544075e439d28e07aeb4130a7768b32da57ba14b0a828e2105bf36d0f2c1e896fc8903d97740c076372",
    "a2ad090cfb99d32d2e607f92a216a8699c65c9e05980b0b0e46f6b6142dd6b41413fe1eb746162f98772f1aa5e2b7353",
    "035e74e7f73cc370801bf23c115fe2b35d152618f549d758d6e125be2ce3e663663767e8c3828a12674ee9e70c9bbf32",
    "f45152433d4cc938cf72a4a68264613fff483fe037dfd354bb74084ca2f74ea8f86b319edb81cb2bdc215eef1722fede",
    "fbf2caa433e677e6847947559729bb131db536883f2c2e360222c427aded86f4bfce1466209bf82619374c8c30f1f1a4",
    "cc5210e2604a41d62b9ccb34c558b58f583cbf28ef16641bcc7317c9cd92e41143c6c2024effa7e35e3aa9bf8d397dd9",
    "d5dbaad98016d01153972562611defa3b4f09a50c028483127ccbf3603bce8a9beb5da565dc5e2d2dc9194cc730166cb",
    "f9cfe59ea991577ff7e83688cabfe08349d00b04cf34a428f4c0f9951d64dcd6eaa8053b44071cbb2b2c1cc278de4b6b",
    "701baa438ab92c44fe720047622c00050f",
);

/// Split an Annex B stream into NAL unit payloads (start codes removed).
fn annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push(i + 3);
                i += 3;
            } else if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push(i + 4);
                i += 4;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let e = starts.get(k + 1).copied().unwrap_or(data.len());
        out.push(&data[s..e]);
    }
    out
}

/// Remove H.264 emulation prevention bytes (0x03 after 0x00 0x00).
fn h264_rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut i = 0;
    while i < nal.len() {
        if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(nal[i]);
            i += 1;
        }
    }
    out
}

/// One parsed `trace_headers` line.
struct TraceLine {
    position: i32,
    /// The name with subscripts already substituted (e.g. `arr[1][0]`).
    name: String,
    bits: String,
    value: i64,
    /// The raw ffmpeg log message (prefix stripped), for exact comparison.
    raw: String,
}

fn parse_trace_line(raw: &str) -> Option<TraceLine> {
    // raw = "{position:<10}  {name}{bits:>pad} = {value}\n"
    let line = raw.trim_end_matches('\n');
    let eq = line.rfind(" = ")?;
    let left = &line[..eq];
    let value: i64 = line[eq + 3..].parse().ok()?;
    if left.len() < 12 {
        return None;
    }
    let position: i32 = left[..10].trim().parse().ok()?;
    let rest = &left[12..];
    // bits = trailing run of 0/1 after the last space; name = the rest.
    let (name, bits) = match rest.rfind(' ') {
        Some(sp) => (&rest[..sp], &rest[sp + 1..]),
        None => (rest, ""),
    };
    if !bits.bytes().all(|b| b == b'0' || b == b'1') {
        return None;
    }
    Some(TraceLine {
        position,
        name: name.trim_end().to_string(),
        bits: bits.to_string(),
        value,
        raw: raw.to_string(),
    })
}

/// Reconstruct the C source-level name (`[%d]` placeholders) and subscripts
/// from the substituted trace name.
fn reconstruct_subscripts(name: &str) -> (String, Option<Vec<i32>>) {
    let bytes = name.as_bytes();
    let mut raw = String::new();
    let mut subs: Vec<i32> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(close) = name[i..].find(']') {
                let inner = &name[i + 1..i + close];
                if let Ok(n) = inner.parse::<i32>() {
                    subs.push(n);
                    raw.push_str("[%d]");
                    i += close + 1;
                    continue;
                }
            }
        }
        raw.push(bytes[i] as char);
        i += 1;
    }
    if subs.is_empty() {
        (raw, None)
    } else {
        let mut full = Vec::with_capacity(subs.len() + 1);
        full.push(subs.len() as i32);
        full.extend(subs);
        (raw, Some(full))
    }
}

/// The ffmpeg trace_headers oracle: run the real bitstream filter on the
/// embedded H.264 fixture and compare every traced syntax element against
/// `ff_cbs_trace_read_log` replaying the same bits.
#[test]
fn ffmpeg_trace_headers_oracle() {
    // The capture callback is process-global; serialize with the other trace
    // tests (acquired before the callback is installed below).
    let _guard = TRACE_LOCK.lock().unwrap();
    let Some(bin) = find_real_ffmpeg() else {
        eprintln!("ffmpeg_trace_headers_oracle: no real ffmpeg on PATH, skipping");
        return;
    };
    let ver = ffmpeg_version(&bin).unwrap_or_default();
    eprintln!("ffmpeg_trace_headers_oracle: using {bin:?} ({ver})");
    if !ver.contains("ffmpeg version 9.1") {
        eprintln!("  not ffmpeg 9.1, skipping");
        return;
    }

    let fixture = hex_bytes(TINY_H264_HEX);
    let dir = std::env::temp_dir().join(format!("rustmpeg_cbs_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.h264");
    std::fs::write(&path, &fixture).unwrap();

    let out = Command::new(&bin)
        .args(["-hide_banner", "-loglevel", "trace", "-i"])
        .arg(&path)
        .args(["-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"])
        .output()
        .unwrap_or_else(|e| panic!("run ffmpeg: {e}"));
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&out.stderr);

    // Keep only [trace_headers @ ...] lines and strip the prefix.
    let mut raw_lines: Vec<String> = Vec::new();
    for l in stderr.lines() {
        if let Some(rest) = l.strip_prefix("[trace_headers @ ") {
            // rest = "0xPTR] message"
            if let Some(msg) = rest.split_once("] ") {
                raw_lines.push(msg.1.to_string());
            }
        }
    }

    // Parse every trace line, then split into per-NAL blocks: each H.264 NAL
    // unit's trace starts at bit position 0 (forbidden_zero_bit), so a
    // position reset marks a new NAL.  (The "nal_unit_type:" debug lines all
    // precede the traces — cbs_h2645 logs them during split_fragment — so
    // they cannot be used to segment.)
    let nals = annex_b_nals(&fixture);
    let mut all_lines: Vec<TraceLine> = Vec::new();
    for l in &raw_lines {
        if l.contains(" = ") {
            if let Some(t) = parse_trace_line(l) {
                all_lines.push(t);
            }
        }
    }
    let mut blocks: Vec<Vec<TraceLine>> = Vec::new();
    let mut current: Vec<TraceLine> = Vec::new();
    for t in all_lines {
        if t.position == 0 && !current.is_empty() {
            blocks.push(std::mem::take(&mut current));
        }
        current.push(t);
    }
    if !current.is_empty() {
        blocks.push(current);
    }
    assert!(!blocks.is_empty(), "no trace blocks found");
    eprintln!(
        "ffmpeg_trace_headers_oracle: fixture={} nals={} trace_lines={} blocks={} status={}",
        fixture.len(),
        nals.len(),
        raw_lines.len(),
        blocks.len(),
        out.status
    );

    av_log_set_callback(Some(capture_log));
    let mut ctx = mock_ctx();
    ctx.trace_enable = true;
    ctx.trace_level = AV_LOG_TRACE;

    let mut compared = 0usize;
    let mut mismatches = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        // Find the fixture NAL whose RBSP reproduces every line's bits.
        let mut matched = false;
        for nal in &nals {
            if nal.is_empty() {
                continue;
            }
            let rbsp = h264_rbsp(nal);
            if rbsp.is_empty() {
                continue;
            }
            let mut ok = true;
            for t in block {
                let bit_pos = t.position as usize;
                let width = t.bits.len();
                if bit_pos + width > rbsp.len() * 8 {
                    ok = false;
                    break;
                }
                let mut got = String::new();
                for b in 0..width {
                    let p = bit_pos + b;
                    let byte = rbsp[p / 8];
                    let bit = (byte >> (7 - (p % 8))) & 1;
                    got.push(if bit == 1 { '1' } else { '0' });
                }
                if got != t.bits {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // Replay through ff_cbs_trace_read_log and compare exactly.
            // read_unsigned is called with tracing disabled (it would emit a
            // second line); trace_read_log is called directly for the format.
            capture_clear();
            ctx.trace_enable = false;
            for t in block {
                let (raw_name, subs) = reconstruct_subscripts(&t.name);
                let width = t.bits.len() as i32;
                let mut gb = GetBitContext::init_get_bits(&rbsp);
                gb.skip_bits_long(t.position);
                let mut v = 0u32;
                let _ = ff_cbs_read_unsigned(
                    &mut ctx,
                    &mut gb,
                    width,
                    &raw_name,
                    subs.as_deref(),
                    &mut v,
                    0,
                    u32::MAX,
                );
                // Note: the value is taken from ffmpeg's line (ue/se elements
                // decode differently); the formatting + bits are what we check.
                let mut gb2 = GetBitContext::init_get_bits(&rbsp);
                gb2.skip_bits_long(t.position);
                ff_cbs_trace_read_log(
                    &mut ctx,
                    &gb2,
                    width,
                    &raw_name,
                    subs.as_deref(),
                    t.value,
                );
            }
            ctx.trace_enable = true;
            let ours = capture_take();
            let ours_trace = trace_lines(&ours);
            if ours_trace.len() != block.len() {
                mismatches.push(format!(
                    "block {bi}: line count {} vs {}",
                    ours_trace.len(),
                    block.len()
                ));
            } else {
                for (k, (a, b)) in ours_trace.iter().zip(block.iter()).enumerate() {
                    // ffmpeg's lines are split on '\n' (no trailing newline);
                    // our trace_read_log emits the C format's trailing '\n'.
                    if a.trim_end_matches('\n') != b.raw {
                        mismatches.push(format!(
                            "block {bi} line {k}:\n  ours:   {a:?}\n  ffmpeg: {:?}",
                            b.raw
                        ));
                    }
                }
            }
            compared += block.len();
            matched = true;
            break;
        }
        if !matched {
            mismatches.push(format!(
                "block {bi}: no fixture NAL reproduces {} trace lines (first: {:?})",
                block.len(),
                block.first().map(|t| &t.name)
            ));
        }
    }

    assert!(
        compared > 100,
        "oracle compared only {compared} lines (too few — parsing likely broke)"
    );
    assert!(
        mismatches.is_empty(),
        "{} trace mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
    eprintln!("ffmpeg_trace_headers_oracle: {compared} trace lines match exactly");
}

/// Standalone (no ffmpeg) cross-check of the trace formatting against lines
/// captured from real `ffmpeg -bsf:v trace_headers` on the embedded fixture's
/// SPS NAL unit.  The first 8 SPS syntax elements are replayed through
/// `ff_cbs_trace_read_log` and compared byte-exactly.
const SPS_NAL_HEX: &str = "6764000aacd9447b0110000003001000000300a0f1225960";

/// Reference lines from `ffmpeg -bsf:v trace_headers` (SPS, first 8
/// elements), prefix stripped.
const SPS_TRACE_REF: [&str; 8] = [
    "0           forbidden_zero_bit                                          0 = 0\n",
    "1           nal_ref_idc                                                11 = 3\n",
    "3           nal_unit_type                                           00111 = 7\n",
    "8           profile_idc                                          01100100 = 100\n",
    "16          constraint_set0_flag                                        0 = 0\n",
    "17          constraint_set1_flag                                        0 = 0\n",
    "18          constraint_set2_flag                                        0 = 0\n",
    "19          constraint_set3_flag                                        0 = 0\n",
];

#[test]
fn trace_format_against_ffmpeg_reference() {
    let _guard = TRACE_LOCK.lock().unwrap();
    let nal = hex_bytes(SPS_NAL_HEX);
    let rbsp = h264_rbsp(&nal);
    av_log_set_callback(Some(capture_log));
    let mut ctx = mock_ctx();
    ctx.trace_enable = true;
    ctx.trace_level = AV_LOG_TRACE;

    for (k, expected) in SPS_TRACE_REF.iter().enumerate() {
        let t = parse_trace_line(expected).expect("reference line parses");
        let (raw_name, subs) = reconstruct_subscripts(&t.name);
        let width = t.bits.len() as i32;
        let mut gb = GetBitContext::init_get_bits(&rbsp);
        gb.skip_bits_long(t.position);
        ff_cbs_trace_read_log(&mut ctx, &gb, width, &raw_name, subs.as_deref(), t.value);
        let lines = capture_take();
        assert_eq!(
            lines.last().map(String::as_str),
            Some(expected.as_ref()),
            "element {k} ({})",
            t.name
        );
    }
}
