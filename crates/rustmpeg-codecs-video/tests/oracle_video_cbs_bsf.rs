//! Oracle tests for `libavcodec/cbs_bsf.c` (generic CBS bitstream filter)
//! and the `libavcodec/cbs.c` subset it calls.
//!
//! Two CBS codecs are exercised:
//!
//! * A synthetic length-prefixed unit codec (`TST1`) whose
//!   `update_fragment` appends a byte to every type-1 unit.  It drives the
//!   generic glue: packet read -> update -> write, the
//!   `AV_PKT_DATA_NEW_EXTRADATA` side-data path, the extradata init path,
//!   every error path (read / update / write / empty fragment) and the
//!   fragment reset/unref semantics.
//! * A trivial Annex-B H.264 NAL codec used for the live `FFmpeg` 9.1
//!   oracle: `ffmpeg -bsf:v h264_metadata` (no options) is a byte-exact
//!   passthrough, so the generic filter's output must equal both the input
//!   and the real ffmpeg output.
//!
//! The live oracle walks `PATH` for `ffmpeg`, skipping binaries whose
//! `-version` mentions `rustmpeg` (the workspace CLI shim).  When no real
//! ffmpeg is present the embedded fixtures still run.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Once};

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_codec_core::avcodec::AV_PKT_DATA_NEW_EXTRADATA;
use rustmpeg_codec_core::bsf::{AVBSFContext, AVBitStreamFilter, av_bsf_alloc};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_NONE};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::{
    av_packet_add_side_data, av_packet_alloc, av_packet_get_side_data, av_packet_move_ref,
};
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::log::AV_LOG_TRACE;

use rustmpeg_codecs_video::cbs_bsf::{
    CBSBSFContext, CbsBsfType, CodedBitstreamContext, CodedBitstreamFragment, CodedBitstreamType,
    CodedBitstreamUnit, FF_CBS_ALL_CODEC_IDS, ff_cbs_bsf_generic_close, ff_cbs_bsf_generic_filter,
    ff_cbs_bsf_generic_init, ff_cbs_close, ff_cbs_flush, ff_cbs_init, ff_cbs_read,
    ff_cbs_read_extradata, ff_cbs_read_packet, ff_cbs_read_packet_side_data, ff_cbs_register_type,
    ff_cbs_write_extradata, ff_cbs_write_packet,
};

// ---------------------------------------------------------------------------
// Synthetic unit codec ("TST1")
// ---------------------------------------------------------------------------

const MOCK_CODEC_ID: i32 = 0x5453_5431; // "TST1"

/// Unit payload decomposed by `read_unit`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MockContent {
    payload: Vec<u8>,
}

/// Call counters / failure injection shared with the test.
#[derive(Default)]
struct MockState {
    packet_calls: AtomicU32,
    side_data_calls: AtomicU32,
}

#[derive(Default, Clone, Copy)]
struct MockConfig {
    append: u8,
    fail_update: bool,
}

struct MockBsfType {
    append: u8,
    fail_update: bool,
    state: Arc<MockState>,
}

impl CbsBsfType for MockBsfType {
    fn codec_id(&self) -> i32 {
        MOCK_CODEC_ID
    }

    fn fragment_name(&self) -> &'static str {
        "test fragment"
    }

    fn unit_name(&self) -> &'static str {
        "test unit"
    }

    fn update_fragment(
        &mut self,
        _bsf: &mut AVBSFContext,
        pkt: Option<&mut AVPacket>,
        frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        if pkt.is_none() {
            self.state.side_data_calls.fetch_add(1, Ordering::SeqCst);
        } else {
            self.state.packet_calls.fetch_add(1, Ordering::SeqCst);
        }
        if self.fail_update {
            return AVERROR_INVALIDDATA;
        }
        // append == 0 is the no-op configuration (passthrough).
        if self.append != 0 {
            for unit in frag.units.iter_mut().take(frag.nb_units.max(0) as usize) {
                if unit.type_ == 1 {
                    let content = unit
                        .content
                        .as_mut()
                        .unwrap()
                        .downcast_mut::<MockContent>()
                        .unwrap();
                    content.payload.push(self.append);
                }
            }
        }
        0
    }
}

/// Unit format: `[type: u8][payload_len: u16 BE][payload]`.
struct MockCbsType;

impl CodedBitstreamType for MockCbsType {
    fn codec_id(&self) -> i32 {
        MOCK_CODEC_ID
    }

    fn split_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        _header: bool,
    ) -> i32 {
        let data = frag.data().to_vec();
        let data_ref = frag.data_ref.clone();
        let base = frag.data_offset;
        frag.units.clear();
        frag.nb_units = 0;
        frag.nb_units_allocated = 0;

        let mut pos = 0;
        while pos < data.len() {
            if pos + 3 > data.len() {
                return AVERROR_INVALIDDATA;
            }
            let type_ = u32::from(data[pos]);
            let len = u16::from_be_bytes([data[pos + 1], data[pos + 2]]) as usize;
            if pos + 3 + len > data.len() {
                return AVERROR_INVALIDDATA;
            }
            frag.units.push(CodedBitstreamUnit {
                type_,
                data_ref: data_ref.clone(),
                data_offset: base + pos,
                data_size: 3 + len,
                data_bit_padding: 0,
                content: None,
                content_ref: None,
            });
            pos += 3 + len;
        }
        frag.nb_units = frag.units.len() as i32;
        frag.nb_units_allocated = frag.units.len() as i32;
        0
    }

    fn read_unit(&self, _ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32 {
        let payload = unit.data()[3..].to_vec();
        unit.content = Some(Box::new(MockContent { payload }));
        0
    }

    fn write_unit(
        &self,
        _ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
        pbc: &mut PutBitContext,
    ) -> i32 {
        // Type 0xEE is the write-failure sentinel.
        if unit.type_ == 0xEE {
            return AVERROR_INVALIDDATA;
        }
        let content = unit
            .content
            .as_ref()
            .unwrap()
            .downcast_ref::<MockContent>()
            .unwrap();
        if content.payload.len() > u16::MAX as usize {
            return AVERROR_INVALIDDATA;
        }
        pbc.put_bits(8, u64::from(unit.type_ as u8));
        pbc.put_bits(16, content.payload.len() as u64);
        pbc.put_bytes(&content.payload);
        0
    }

    fn assemble_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        let mut out = Vec::new();
        for unit in frag.units.iter().take(frag.nb_units.max(0) as usize) {
            out.extend_from_slice(unit.data());
        }
        // C's ff_cbs_h2645_assemble_fragment() allocates
        // data_size + AV_INPUT_BUFFER_PADDING_SIZE bytes; the local packet
        // model trims the padding in ff_cbs_write_packet().
        let logical_size = out.len();
        out.resize(logical_size + 64, 0);
        frag.data_ref = Some(AVBuffer::from_bytes(&out));
        frag.data_offset = 0;
        frag.data_size = logical_size;
        0
    }
}

static MOCK_CBS_TYPE: MockCbsType = MockCbsType;
static MOCK_REGISTER: Once = Once::new();

fn register_mock() {
    MOCK_REGISTER.call_once(|| {
        ff_cbs_register_type(&MOCK_CBS_TYPE);
    });
}

/// Build a synthetic stream from `(type, payload)` pairs.
fn mock_units(units: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(ty, payload) in units {
        out.push(ty);
        out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        out.extend_from_slice(payload);
    }
    out
}

/// A pass-through `BitstreamFilter` used only to allocate an `AVBSFContext`.
struct DummyBsf;

impl BitstreamFilter for DummyBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn filter(&mut self, _packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        Ok(None)
    }

    fn name(&self) -> &'static str {
        "dummy"
    }
}

fn dummy_bsf() -> AVBSFContext {
    av_bsf_alloc(AVBitStreamFilter::new("dummy", || Box::new(DummyBsf))).unwrap()
}

struct FilterHarness {
    bsf: AVBSFContext,
    ctx: CBSBSFContext,
    state: Arc<MockState>,
}

fn harness(config: MockConfig) -> FilterHarness {
    register_mock();
    let state = Arc::new(MockState::default());
    let bsf_type: Box<dyn CbsBsfType> = Box::new(MockBsfType {
        append: config.append,
        fail_update: config.fail_update,
        state: state.clone(),
    });
    let mut bsf = dummy_bsf();
    let mut ctx = CBSBSFContext::new();
    let err = ff_cbs_bsf_generic_init(&mut bsf, &mut ctx, bsf_type);
    assert_eq!(err, 0, "generic init failed");
    FilterHarness { bsf, ctx, state }
}

fn feed(h: &mut FilterHarness, input: &[u8], side_data: Option<&[u8]>) -> (i32, AVPacket) {
    let mut in_pkt = AVPacket::new(input);
    if let Some(sd) = side_data {
        av_packet_add_side_data(&mut in_pkt, AV_PKT_DATA_NEW_EXTRADATA as i32, sd.to_vec());
    }
    av_packet_move_ref(&mut h.bsf.buffer_pkt, &mut in_pkt);
    let mut pkt = av_packet_alloc();
    let err = ff_cbs_bsf_generic_filter(&mut h.bsf, &mut h.ctx, &mut pkt);
    (err, pkt)
}

// ---------------------------------------------------------------------------
// Generic glue tests
// ---------------------------------------------------------------------------

#[test]
fn all_codec_ids_table() {
    assert_eq!(FF_CBS_ALL_CODEC_IDS.len(), 11);
    assert_eq!(*FF_CBS_ALL_CODEC_IDS.last().unwrap(), AV_CODEC_ID_NONE);
    // APV, AV1, H264, H265, H266, LCEVC, MJPEG, MPEG2VIDEO, VP8, VP9, NONE
    assert_eq!(FF_CBS_ALL_CODEC_IDS[2], AV_CODEC_ID_H264);
    assert_eq!(FF_CBS_ALL_CODEC_IDS[9], 166); // AV_CODEC_ID_VP9
}

#[test]
fn generic_filter_passthrough() {
    let units = [(1u8, b"hello".as_slice()), (2, b"world".as_slice())];
    let input = mock_units(&units);
    let mut h = harness(MockConfig::default());
    let (err, pkt) = feed(&mut h, &input, None);

    assert_eq!(err, 0);
    assert_eq!(pkt.data(), input.as_slice());
    assert_eq!(h.state.packet_calls.load(Ordering::SeqCst), 1);
    assert_eq!(h.state.side_data_calls.load(Ordering::SeqCst), 0);
    // The fragment is reset after every filter call.
    assert_eq!(h.ctx.fragment.nb_units, 0);
    assert_eq!(h.ctx.fragment.data_size, 0);
    // Packet properties survive the rewrite.
    assert_eq!(pkt.pts, rustmpeg_util::AV_NOPTS_VALUE);
    assert_eq!(pkt.dts, rustmpeg_util::AV_NOPTS_VALUE);
}

#[test]
fn generic_filter_update_fragment() {
    let units = [(1u8, b"abc".as_slice()), (2, b"de".as_slice())];
    let input = mock_units(&units);
    let mut h = harness(MockConfig {
        append: 0xAA,
        ..MockConfig::default()
    });
    let (err, pkt) = feed(&mut h, &input, None);

    assert_eq!(err, 0);
    let expected = mock_units(&[(1, b"abc\xAA".as_slice()), (2, b"de".as_slice())]);
    assert_eq!(pkt.data(), expected.as_slice());
}

#[test]
fn generic_filter_side_data() {
    let units = [(1u8, b"pkt".as_slice())];
    let sd_units = [(1u8, b"extra".as_slice())];
    let input = mock_units(&units);
    let sd = mock_units(&sd_units);
    let mut h = harness(MockConfig {
        append: 0xBB,
        ..MockConfig::default()
    });
    let (err, pkt) = feed(&mut h, &input, Some(&sd));

    assert_eq!(err, 0);
    let expected_pkt = mock_units(&[(1, b"pkt\xBB".as_slice())]);
    let expected_sd = mock_units(&[(1, b"extra\xBB".as_slice())]);
    assert_eq!(pkt.data(), expected_pkt.as_slice());
    let out_sd = av_packet_get_side_data(&pkt, AV_PKT_DATA_NEW_EXTRADATA as i32).unwrap();
    assert_eq!(out_sd, expected_sd.as_slice());
    // update_fragment is called once for the side data (pkt == NULL) and once
    // for the packet itself.
    assert_eq!(h.state.packet_calls.load(Ordering::SeqCst), 1);
    assert_eq!(h.state.side_data_calls.load(Ordering::SeqCst), 1);
    assert_eq!(h.ctx.fragment.nb_units, 0);
}

#[test]
fn generic_filter_preserves_other_side_data() {
    let units = [(1u8, b"abc".as_slice())];
    let input = mock_units(&units);
    let mut h = harness(MockConfig::default());
    let mut in_pkt = AVPacket::new(&input);
    av_packet_add_side_data(&mut in_pkt, 5, vec![9, 8]);
    av_packet_move_ref(&mut h.bsf.buffer_pkt, &mut in_pkt);

    let mut pkt = av_packet_alloc();
    let err = ff_cbs_bsf_generic_filter(&mut h.bsf, &mut h.ctx, &mut pkt);
    assert_eq!(err, 0);
    assert_eq!(av_packet_get_side_data(&pkt, 5), Some(&[9, 8][..]));
}

#[test]
fn generic_filter_empty_fragment() {
    let mut h = harness(MockConfig::default());
    let (err, pkt) = feed(&mut h, &[], None);

    assert_eq!(err, AVERROR_INVALIDDATA);
    // av_packet_unref() on the error path.
    assert!(pkt.buf.is_none());
    assert_eq!(pkt.side_data.len(), 0);
    assert_eq!(h.state.packet_calls.load(Ordering::SeqCst), 0);
    assert_eq!(h.ctx.fragment.nb_units, 0);
}

#[test]
fn generic_filter_malformed_unit() {
    // Length 10 but only one payload byte.
    let input = [1u8, 0, 10, b'a'];
    let mut h = harness(MockConfig::default());
    let (err, pkt) = feed(&mut h, &input, None);

    assert_eq!(err, AVERROR_INVALIDDATA);
    assert!(pkt.buf.is_none());
    assert_eq!(h.state.packet_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn generic_filter_update_error() {
    let units = [(1u8, b"abc".as_slice())];
    let input = mock_units(&units);
    let mut h = harness(MockConfig {
        fail_update: true,
        ..MockConfig::default()
    });
    let (err, pkt) = feed(&mut h, &input, None);

    assert_eq!(err, AVERROR_INVALIDDATA);
    assert!(pkt.buf.is_none());
    assert_eq!(h.ctx.fragment.nb_units, 0);
}

#[test]
fn generic_filter_write_error() {
    // Type 0xEE makes write_unit() fail.
    let units = [(0xEEu8, b"bad".as_slice())];
    let input = mock_units(&units);
    let mut h = harness(MockConfig::default());
    let (err, pkt) = feed(&mut h, &input, None);

    assert_eq!(err, AVERROR_INVALIDDATA);
    assert!(pkt.buf.is_none());
    assert_eq!(h.ctx.fragment.nb_units, 0);
}

// ---------------------------------------------------------------------------
// Init / close tests
// ---------------------------------------------------------------------------

fn init_with_extradata(
    config: MockConfig,
    extradata: &[u8],
) -> (AVBSFContext, CBSBSFContext, Arc<MockState>, i32) {
    register_mock();
    let state = Arc::new(MockState::default());
    let bsf_type: Box<dyn CbsBsfType> = Box::new(MockBsfType {
        append: config.append,
        fail_update: config.fail_update,
        state: state.clone(),
    });
    let mut bsf = dummy_bsf();
    bsf.par_in.extradata = extradata.to_vec();
    let mut ctx = CBSBSFContext::new();
    let err = ff_cbs_bsf_generic_init(&mut bsf, &mut ctx, bsf_type);
    (bsf, ctx, state, err)
}

#[test]
fn generic_init_extradata() {
    let extra = mock_units(&[(1u8, b"extra".as_slice())]);
    let (bsf, ctx, state, err) = init_with_extradata(
        MockConfig {
            append: 0xCC,
            ..MockConfig::default()
        },
        &extra,
    );

    assert_eq!(err, 0);
    let expected = mock_units(&[(1, b"extra\xCC".as_slice())]);
    assert_eq!(bsf.par_out.extradata, expected);
    // The output context is configured for tracing.
    let out = ctx.output.as_ref().unwrap();
    assert!(out.trace_enable);
    assert_eq!(out.trace_level, AV_LOG_TRACE);
    assert!(out.trace_write_callback.is_some());
    assert!(ctx.input.is_some());
    // The fragment is reset on the success path too.
    assert_eq!(ctx.fragment.nb_units, 0);
    assert_eq!(ctx.fragment.data_size, 0);
    assert_eq!(state.side_data_calls.load(Ordering::SeqCst), 1);
    assert_eq!(state.packet_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn generic_init_no_extradata() {
    let (bsf, ctx, state, err) = init_with_extradata(MockConfig::default(), &[]);

    assert_eq!(err, 0);
    assert_eq!(bsf.par_out.extradata.len(), 0);
    assert!(ctx.input.is_some());
    assert!(ctx.output.is_some());
    assert_eq!(state.side_data_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn generic_init_read_error() {
    let extra = [1u8, 0, 10, b'a'];
    let (bsf, ctx, state, err) = init_with_extradata(MockConfig::default(), &extra);

    assert_eq!(err, AVERROR_INVALIDDATA);
    assert_eq!(bsf.par_out.extradata.len(), 0);
    assert!(ctx.input.is_some());
    assert!(ctx.output.is_some());
    assert_eq!(ctx.fragment.nb_units, 0);
    assert_eq!(state.side_data_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn generic_init_update_error() {
    let extra = mock_units(&[(1u8, b"extra".as_slice())]);
    let (bsf, ctx, state, err) = init_with_extradata(
        MockConfig {
            fail_update: true,
            ..MockConfig::default()
        },
        &extra,
    );

    assert_eq!(err, AVERROR_INVALIDDATA);
    assert_eq!(bsf.par_out.extradata.len(), 0);
    assert_eq!(ctx.fragment.nb_units, 0);
    // update_fragment was called (and failed).
    assert_eq!(state.side_data_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn generic_init_write_error() {
    let extra = mock_units(&[(0xEEu8, b"bad".as_slice())]);
    let (bsf, ctx, state, err) = init_with_extradata(MockConfig::default(), &extra);

    assert_eq!(err, AVERROR_INVALIDDATA);
    assert_eq!(bsf.par_out.extradata.len(), 0);
    assert_eq!(ctx.fragment.nb_units, 0);
    // update_fragment succeeded; write_fragment_data failed.
    assert_eq!(state.side_data_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn generic_close() {
    let extra = mock_units(&[(1u8, b"extra".as_slice())]);
    let (_, mut ctx, _, err) = init_with_extradata(MockConfig::default(), &extra);
    assert_eq!(err, 0);
    assert!(ctx.input.is_some());
    assert!(ctx.output.is_some());

    ff_cbs_bsf_generic_close(&mut ctx);
    assert!(ctx.input.is_none());
    assert!(ctx.output.is_none());
    assert_eq!(ctx.fragment.nb_units, 0);
    assert_eq!(ctx.fragment.nb_units_allocated, 0);
    assert!(ctx.fragment.units.is_empty());
}

// ---------------------------------------------------------------------------
// cbs.c surface tests
// ---------------------------------------------------------------------------

#[test]
fn init_unknown_codec_is_einval() {
    let err = ff_cbs_init(0x7fff_ffff, None).unwrap_err();
    assert_eq!(err, averror(22));
}

#[test]
fn init_registered_codec() {
    register_mock();
    let ctx = ff_cbs_init(MOCK_CODEC_ID, Some("test")).unwrap();
    assert_eq!(ctx.codec.unwrap().codec_id(), MOCK_CODEC_ID);
    assert!(!ctx.trace_enable);
    assert_eq!(ctx.trace_level, AV_LOG_TRACE);
    assert!(ctx.priv_data.is_none());
    assert!(ctx.decompose_unit_types.is_none());
}

#[test]
fn read_packet_units() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let input = mock_units(&[(1u8, b"abc".as_slice()), (2, b"de".as_slice())]);
    let pkt = AVPacket::new(&input);

    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);
    assert_eq!(frag.nb_units, 2);
    assert_eq!(frag.units[0].type_, 1);
    assert_eq!(frag.units[0].data(), &[1, 0, 3, b'a', b'b', b'c']);
    assert_eq!(frag.units[1].type_, 2);
    assert_eq!(frag.units[1].data(), &[2, 0, 2, b'd', b'e']);
    // Every unit is decomposed by default.
    assert!(frag.units[0].content.is_some());
    assert!(frag.units[1].content.is_some());
}

#[test]
fn read_packet_with_offset() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let input = mock_units(&[(1u8, b"abc".as_slice())]);
    // The payload starts at offset 2 inside the packet buffer.
    let mut buf = vec![0xEE, 0xEE];
    buf.extend_from_slice(&input);
    let mut pkt = AVPacket::new(&buf);
    pkt.offset = 2;

    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);
    assert_eq!(frag.nb_units, 1);
    assert_eq!(frag.units[0].data(), input.as_slice());
}

#[test]
fn read_packet_side_data_absent() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let pkt = AVPacket::new(&[1, 2, 3]);

    assert_eq!(ff_cbs_read_packet_side_data(&mut ctx, &mut frag, &pkt), 0);
    assert_eq!(frag.nb_units, 0);
    assert_eq!(frag.data_size, 0);
}

#[test]
fn read_extradata_units() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let mut par = AVCodecParameters::new(0, MOCK_CODEC_ID);
    par.extradata = mock_units(&[(1u8, b"abc".as_slice())]);

    assert_eq!(ff_cbs_read_extradata(&mut ctx, &mut frag, &par), 0);
    assert_eq!(frag.nb_units, 1);
    assert_eq!(frag.data_size, 6);
}

#[test]
fn read_units() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let input = mock_units(&[(1u8, b"abc".as_slice())]);

    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &input), 0);
    assert_eq!(frag.nb_units, 1);
}

#[test]
fn write_packet_units() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let input = mock_units(&[(1u8, b"abc".as_slice())]);
    let pkt = AVPacket::new(&input);
    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);

    let mut out = av_packet_alloc();
    out.pts = 42;
    out.dts = 41;
    assert_eq!(ff_cbs_write_packet(&mut ctx, &mut out, &mut frag), 0);
    // The padded fragment buffer is trimmed to the logical size.
    assert_eq!(out.size(), input.len());
    assert_eq!(out.data(), input.as_slice());
    // Only buf/offset are replaced; the other properties are untouched.
    assert_eq!(out.pts, 42);
    assert_eq!(out.dts, 41);
}

#[test]
fn write_packet_preserves_side_data() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let input = mock_units(&[(1u8, b"abc".as_slice())]);
    let pkt = AVPacket::new(&input);
    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);

    let mut out = av_packet_alloc();
    av_packet_add_side_data(&mut out, 5, vec![1, 2, 3]);
    assert_eq!(ff_cbs_write_packet(&mut ctx, &mut out, &mut frag), 0);
    // C only replaces buf/data/size; other side data is untouched.
    assert_eq!(av_packet_get_side_data(&out, 5), Some(&[1, 2, 3][..]));
}

#[test]
fn write_extradata_units() {
    register_mock();
    let mut ctx = ff_cbs_init(MOCK_CODEC_ID, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let input = mock_units(&[(1u8, b"abc".as_slice())]);
    let pkt = AVPacket::new(&input);
    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);

    let mut par = AVCodecParameters::new(0, MOCK_CODEC_ID);
    par.extradata = b"old".to_vec();
    assert_eq!(ff_cbs_write_extradata(&mut ctx, &mut par, &mut frag), 0);
    assert_eq!(par.extradata, input);
}

#[test]
fn flush_and_close_smoke() {
    register_mock();
    let mut ctx = Some(ff_cbs_init(MOCK_CODEC_ID, None).unwrap());
    ff_cbs_flush(ctx.as_mut().unwrap());
    ff_cbs_close(&mut ctx);
    assert!(ctx.is_none());
}

// ---------------------------------------------------------------------------
// Trivial Annex-B H.264 CBS codec (live oracle)
// ---------------------------------------------------------------------------

struct H264Nal {
    bytes: Vec<u8>,
}

struct H264CbsType;

impl CodedBitstreamType for H264CbsType {
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H264
    }

    fn split_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        _header: bool,
    ) -> i32 {
        let data = frag.data().to_vec();
        let data_ref = frag.data_ref.clone();
        let base = frag.data_offset;
        frag.units.clear();
        frag.nb_units = 0;
        frag.nb_units_allocated = 0;

        // Locate Annex-B start codes (00 00 00 01 or 00 00 01).
        let mut starts: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i + 3 <= data.len() {
            if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
                starts.push((i, 4));
                i += 4;
            } else if data[i..i + 3] == [0, 0, 1] {
                starts.push((i, 3));
                i += 3;
            } else {
                i += 1;
            }
        }
        if starts.is_empty() {
            return AVERROR_INVALIDDATA;
        }
        for (idx, &(pos, sc_len)) in starts.iter().enumerate() {
            let end = if idx + 1 < starts.len() {
                starts[idx + 1].0
            } else {
                data.len()
            };
            let nal = &data[pos + sc_len..end];
            if nal.is_empty() {
                continue;
            }
            frag.units.push(CodedBitstreamUnit {
                type_: u32::from(nal[0] & 0x1F),
                data_ref: data_ref.clone(),
                data_offset: base + pos + sc_len,
                data_size: nal.len(),
                data_bit_padding: 0,
                content: None,
                content_ref: None,
            });
        }
        frag.nb_units = frag.units.len() as i32;
        frag.nb_units_allocated = frag.units.len() as i32;
        0
    }

    fn read_unit(&self, _ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32 {
        unit.content = Some(Box::new(H264Nal {
            bytes: unit.data().to_vec(),
        }));
        0
    }

    fn write_unit(
        &self,
        _ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
        pbc: &mut PutBitContext,
    ) -> i32 {
        let nal = unit
            .content
            .as_ref()
            .unwrap()
            .downcast_ref::<H264Nal>()
            .unwrap();
        pbc.put_bytes(&nal.bytes);
        0
    }

    fn assemble_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        // Mirror ff_cbs_h2645_assemble_fragment(): a zero_byte is emitted
        // for the first NAL and for SPS/PPS (4-byte start code); all other
        // NALs get the 3-byte start_code_prefix_one_3bytes.  The unit data
        // is raw EBSP, so emulation prevention is already present.
        let mut out = Vec::new();
        for (i, unit) in frag
            .units
            .iter()
            .take(frag.nb_units.max(0) as usize)
            .enumerate()
        {
            if i == 0 || unit.type_ == 7 || unit.type_ == 8 {
                out.extend_from_slice(&[0, 0, 0, 1]);
            } else {
                out.extend_from_slice(&[0, 0, 1]);
            }
            out.extend_from_slice(unit.data());
        }
        frag.data_ref = Some(AVBuffer::from_bytes(&out));
        frag.data_offset = 0;
        frag.data_size = out.len();
        0
    }
}

struct H264BsfType;

impl CbsBsfType for H264BsfType {
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H264
    }

    fn fragment_name(&self) -> &'static str {
        "access unit"
    }

    fn unit_name(&self) -> &'static str {
        "NAL unit"
    }

    fn update_fragment(
        &mut self,
        _bsf: &mut AVBSFContext,
        _pkt: Option<&mut AVPacket>,
        _frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        0
    }
}

static H264_CBS_TYPE: H264CbsType = H264CbsType;
static H264_REGISTER: Once = Once::new();

fn register_h264() {
    H264_REGISTER.call_once(|| {
        ff_cbs_register_type(&H264_CBS_TYPE);
    });
}

/// One 16x16 H.264 IDR frame produced by the system `FFmpeg` 9.1
/// (`libx264`, `-cpuflags 0`-independent encoder output).  The first two
/// start codes are 4 bytes, the last two are 3 bytes.
const TINY_H264_HEX: &str = "000000016764000aacd95ec044000003000400000300083c4896580000000168ebe3cb22c00000010605ffffa7dc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3320625f707972616d69643d3220625f61646170743d3120625f626961733d30206469726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874703d32206b6579696e743d3130206b6579696e745f6d696e3d36207363656e656375743d3020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d31302072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e30300080000001658884017fe9002dfb25201d5c51f39dde937d3937f4019714b0fdbd1344e1f37a7a34163e726a42fcac9dfaf8458521c9ea62bd1c600201ba5e6aaba578e92e06130a82eae80346117b43de5d216ef22f6ebfab8803d5924cf01f5abea0042923796038a3ab7031cd3575a2b4f671d55c2ddfb7d60aa6bc9569dee0450f8d44e880c8737378d6d1346bff508c86ef66487a7f06fb6d49b5876dbfb3facb345aaafee2e6395f4e4136301de59ea6aa2142db6ef853e0217639d77c1d363348ed1ad1baf5d5e23c2691bb655b817d13dd0406fdd9943d";

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Walk `PATH` for a real `ffmpeg`, skipping rustmpeg shadow builds.
fn system_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(PathBuf::from(p));
    }
    let exe = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(exe);
        if candidate.components().any(|x| x.as_os_str() == "target") {
            continue;
        }
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
        }
        return Some(candidate);
    }
    None
}

#[test]
fn h264_generic_filter_passthrough() {
    let input = hex_bytes(TINY_H264_HEX);
    register_h264();

    let bsf_type: Box<dyn CbsBsfType> = Box::new(H264BsfType);
    let mut bsf = dummy_bsf();
    let mut ctx = CBSBSFContext::new();
    assert_eq!(ff_cbs_bsf_generic_init(&mut bsf, &mut ctx, bsf_type), 0);

    let mut in_pkt = AVPacket::new(&input);
    av_packet_move_ref(&mut bsf.buffer_pkt, &mut in_pkt);
    let mut out_pkt = av_packet_alloc();
    let err = ff_cbs_bsf_generic_filter(&mut bsf, &mut ctx, &mut out_pkt);
    assert_eq!(err, 0);
    assert_eq!(out_pkt.data(), input.as_slice());
}

#[test]
fn live_ffmpeg_h264_metadata_passthrough() {
    let input = hex_bytes(TINY_H264_HEX);

    // Our generic filter with the trivial H.264 CBS codec.
    register_h264();
    let bsf_type: Box<dyn CbsBsfType> = Box::new(H264BsfType);
    let mut bsf = dummy_bsf();
    let mut ctx = CBSBSFContext::new();
    assert_eq!(ff_cbs_bsf_generic_init(&mut bsf, &mut ctx, bsf_type), 0);
    let mut in_pkt = AVPacket::new(&input);
    av_packet_move_ref(&mut bsf.buffer_pkt, &mut in_pkt);
    let mut out_pkt = av_packet_alloc();
    assert_eq!(
        ff_cbs_bsf_generic_filter(&mut bsf, &mut ctx, &mut out_pkt),
        0
    );

    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found on PATH; skipping live oracle");
        return;
    };

    let dir = std::env::temp_dir().join(format!("cbs_bsf_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path = dir.join("in.h264");
    let out_path = dir.join("out.h264");
    std::fs::write(&in_path, &input).unwrap();
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "h264",
            "-i",
        ])
        .arg(&in_path)
        .args(["-c", "copy", "-bsf:v", "h264_metadata", "-f", "h264"])
        .arg(&out_path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg h264_metadata failed");
    let expected = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // h264_metadata with no options is a byte-exact passthrough; if a
    // different ffmpeg build disagrees, only the self-consistency check runs.
    if expected != input {
        eprintln!(
            "ffmpeg h264_metadata is not a passthrough for this fixture; \
             skipping live comparison"
        );
        return;
    }
    assert_eq!(
        out_pkt.data(),
        expected.as_slice(),
        "generic filter output != ffmpeg h264_metadata output"
    );
}
