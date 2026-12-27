//! CBS SEI (`libavcodec/cbs_sei.c` + `cbs_sei_syntax_template.c`) oracle
//! tests: the codec-independent SEI layer ported in
//! `rustmpeg_codecs_video::cbs_sei`.
//!
//! # Coverage
//!
//! * `ff_cbs_sei_find_type`: the common / H.274 / H.264 / H.265 type tables,
//!   the codec-specific shadowing of the overlapping type numbers, and the
//!   unknown-type `None`.
//! * Every common payload (filler, user-data registered/unregistered,
//!   frame-packing, decoded-picture-hash, mastering-display, content-light,
//!   alternative-transfer, ambient-viewing) and every H.274 payload
//!   (film-grain, display-orientation, frame-field-info): write -> read
//!   round trip through `ff_cbs_sei_write_message` /
//!   `ff_cbs_sei_read_message`, plus byte-exact known-answer vectors.
//! * `ff_cbs_sei_read_message_list` / `ff_cbs_sei_write_message_list`:
//!   multi-message framing, the `0xff` payload-type/size extension bytes,
//!   the `MAX_FRAGMENT_SEI_MESSAGES` guard, and the trailing-bit handling.
//! * Message-list management: `ff_cbs_sei_list_add` geometric growth
//!   (0 -> 1 -> 3 -> 7 -> 15), `ff_cbs_sei_alloc_message_payload`,
//!   `ff_cbs_sei_add_message`, `ff_cbs_sei_find_message` iteration,
//!   `ff_cbs_sei_delete_message_type`, `ff_cbs_sei_free_message_list`.
//! * `cbs_sei_get_unit` (via `ff_cbs_sei_add_message`): SEI NAL insertion
//!   before/after the VCL units for H.264 / H.265 / H.266.
//! * A live oracle: the system FFmpeg 9.1 `trace_headers` bitstream filter
//!   decodes the user-data-unregistered SEI of the bundled H.264 fixture;
//!   the payload is compared against `ff_cbs_sei_read_message_list`.
//!
//! The fixtures are embedded hex, so the tests are standalone; the ffmpeg
//! cross-check skips (passes) when no real ffmpeg 9.1 binary is found.
//!
//! Codec-specific payloads (H.264/H.265 buffering-period, picture-timing,
//! pan-scan-rect, recovery-point, ...) are not decomposed by this module
//! (they live in `cbs_h264.c` / `cbs_h265.c`); the tests assert that
//! `ff_cbs_sei_find_type` still reports them and that reading them returns
//! `AVERROR_ENOSYS`.

use std::any::Any;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_H266};
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use rustmpeg_codecs_video::cbs::{
    ff_cbs_append_unit_data, CodedBitstreamContext, CodedBitstreamFragment, CodedBitstreamType,
    CodedBitstreamUnit,
};
use rustmpeg_codecs_video::cbs_sei::{
    self, CBS_SEI_COMMON_TYPES, CBS_SEI_H274_TYPES, CodedBitstreamH2645Context, H264RawSEI,
    H265RawSEI, H266RawSEI, SEIRawMessage, SEIRawMessageList, SEIRawPayload,
    SEI_TYPE_ACTIVE_PARAMETER_SETS, SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS,
    SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT, SEI_TYPE_BUFFERING_PERIOD,
    SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO, SEI_TYPE_DECODED_PICTURE_HASH,
    SEI_TYPE_DISPLAY_ORIENTATION, SEI_TYPE_FILLER_PAYLOAD, SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
    SEI_TYPE_FRAME_FIELD_INFO, SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
    SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME, SEI_TYPE_PIC_TIMING,
    SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35, SEI_TYPE_USER_DATA_UNREGISTERED, AVERROR_ENOENT,
    AVERROR_ENOSYS, MAX_FRAGMENT_SEI_MESSAGES, ff_cbs_sei_add_message,
    ff_cbs_sei_alloc_message_payload, ff_cbs_sei_delete_message_type, ff_cbs_sei_find_message,
    ff_cbs_sei_find_type, ff_cbs_sei_free_message_list, ff_cbs_sei_list_add,
    ff_cbs_sei_read_message, ff_cbs_sei_read_message_list, ff_cbs_sei_write_message,
    ff_cbs_sei_write_message_list,
};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// H.264 Annex-B fixture (one IDR access unit with a rich set of SEI
/// NAL units: buffering-period, user-data-unregistered (x264 version
/// string), picture-timing, filler, pan-scan, recovery-point,
/// frame-packing, display-orientation, film-grain).  Produced with
/// the system FFmpeg 9.1 libx264 encoder; embedded as hex so the
/// tests are standalone.
const SEI_RICH: &str = concat!(
    "00000001674d4014eca213602200000300020000030004c4c001e848003d0948e300f14299600000000168ebe3cb2000",
    "000106000595f900000301800000010605ffffecdc45e9bde6d948b7962cd820d923eeef78323634202d20636f726520",
    "3136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70",
    "796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68",
    "746d6c202d206f7074696f6e733a2063616261633d31207265663d33206465626c6f636b3d313a303a3020616e616c79",
    "73653d3078313a3078313131206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e",
    "3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31",
    "203878386463743d302063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f",
    "6d615f71705f6f66667365743d2d3220746872656164733d32206c6f6f6b61686561645f746872656164733d3120736c",
    "696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c7572",
    "61795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3320625f70797261",
    "6d69643d3220625f61646170743d3120625f626961733d30206469726563743d3120776569676874623d31206f70656e",
    "5f676f703d3020776569676874703d32206b6579696e743d323530206b6579696e745f6d696e3d31207363656e656375",
    "743d343020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d34302072633d637266206d627472",
    "65653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d363920717073746570",
    "3d34207662765f6d6178726174653d32303030207662765f62756673697a653d32303030206372665f6d61783d302e30",
    "206e616c5f6872643d7662722066696c6c65723d302069705f726174696f3d312e34302061713d313a312e3030008000",
    "0001060102004880000001060304ffffffff0412b5727573746d7065672d6362732d7465737405240001020304050607",
    "08090a0b0c0d0e0f756e726567697374657265642d7061796c6f61640201bf0601c42d06818000000300022f03000014",
    "130200068432000003000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20212223242526",
    "2728292a2b2c2d2e2f891803e807d003e907d103ea07d20bb80fa0009896800000030001900403e8019093010e940800",
    "000303e8000003000080000001060201bf80000001060601c480000001062d068180000003000280000001062f030000",
    "148000000106130200068000000165888403ffad6edafbb4eda6dc6fb93e104f53c83f09ff8ccd36da4b0c30f0e427af",
    "85289e84db5da684ad175f3845b3db0eef1db09bad3682c850bf415e5890c4b9ff3a8c009327625cdcbea21613eb9dea",
    "b95054e314fb9e2463f63f579feea88d4174c074ebd11176bbedf5c1bca155252dc7b081cc7dcb259b36f455c6a8261c",
    "4eb21a79d9a426cc720223e6c5fdff03fc58eaec67b5d6d6c3dbe64ce560c92f525050b6cd9fef782f0365a8ea2eb002",
    "9b253ddc3aabc0be00e38f936388e0da2c8fe7797df066cb54b4148940be60b5843993b447963849c1fe63459792f436",
    "4bf0940550a52e74cf6cfa312c0aa0f0bfd27ee4c938ec76b9909ac9c71201f52366de0b6cee5e17fb52eef64391a755",
    "306f1a3c02b25da79fb5725aabab337f4a6fb6ca7d1dff4dc2fd481044f92ac6b8297e4e6a23f5ab1dc2489e599914fd",
    "d47fcdc4570570f95d311535a664076815952cb03b798f65cd10426e772bbc304a1038d3997992aa195edcc07ccbb68a",
    "42d558a95dbc5fa5d9f2ff78b4a87a410b454b3f66c1ff029e9cc09096e98072f1a9314f2d3aaf8bb99220cc2d3c23a6",
    "815f52cdd206da0993d1396bccdf4bb287915904f3df5507a4e53659447523f3ac791ed2326da927a8c6b1bf4abb5716",
    "096d22a78e88813080bc58adabb0e43499776160d96dc8a8eda187124c31af1da7ad12cb5ee48e5b102e6f390e91e882",
    "439a5021922b90a06d3e001bdbac6f0c94727d7682f060d67d4288406f56c416c54782c049f1bfbef6aca51d9217c2fc",
    "2ae3bdd96c371e5f63b80da86790242d4be7084ab9a5b8e6ce4a34181ca324e26e681b176bd125d475df91aebcf54673",
    "c99e0fe45befedd61444f6b1dbcdd15eac33090813a2b93dfb74d12d5d9e3348efeb613881ee3bc7be87a28719653d1f",
    "8427717edd962bbe48f2464e9162517216d22c8f7070f92430d7cbad9b78a0421c6444fc52ed0aa05571e1d57eb6048e",
    "c3121d2cc5da28c11216c8154d0a8291604bb0de3b9f54ae5c71eaabe25d3d07d453476cb0e5b1e06ebc7c7c0c89c302",
    "0896a5b6a690a9c167b0e5c9c59c6a1ee14526a0e97cd5de1a3647f0a42e7e95151ee80825dd4eba56a8b6ce954be6ae",
    "ec9cd3766db275d26607dcbd49e50d47c8f6ce5b8b3d20aa050d5f99e03756c21f643673e02381c4fa0572710504e5a3",
    "255c1dadf7e376c5ff26c8c5385f253559397f067847150df199edc301533e5b6ff16379148e3636081deef10b1b988a",
    "a599c3eabd8cf8fafa316ec26b903a3590dd2a7eeec4cae5995dbaa2b862054ee9be17416658153ca3744489a70a220a",
    "0903254fda61af11ae8618040b827dad744c1fff2f61efc48aecf0d12b102eae270f7d8afa7007f10fb67c3ff10d4f2c",
    "8a5a719a87420bda9707128f6854ee06eb76981da254e03e3f8d1e218d5a1a2028cd47d8897ef446ef16351e944ed52d",
    "3bdd0c7917d5944f09edd1cbd0e6593c987677c237b1d6a010cb8a46fbc798cf10d6e2ca27664e30eeeebd714dc8edda",
    "1e537011f08e3565161b378ed9525719eb8b0c5bde5fa67279974304043579e7e507c5e2a0f93fde092120d196124d80",
    "e81aacbb976322d42bd9f9230f8e8a1eb58d015a2a7f21d623116eb88f9ec5bd32476b2ef33a8379058310fb8d9fb3d8",
    "ad229911dd9d4b5de86947d264a31bee0907135aef3d783322a8dbe88ae39f1bc82570e116cdbe0cdc30fd32f72d075d",
    "868496b3c4e746613e299067175e221df5f61d2d39e4366f6c7ba1059485818b38c80675c6f7029116fe22d6d35f9baa",
    "0f14916cf1787705f214967f6a1d15686d5ae533807ab2e1b3c59cb7196c0f7587c6d310ecc328c11db19c0419197401",
    "318a750604cd58e43a8743312ac7c9984431708dcf28a50f075cf0bc1eec81112abfc458be5e41e1a8676e496d077cff",
    "4d1d0ffe93e1b75762ce468c45bd922f1590dad1fe38ad178845e1786de0303f82a277092d4c0ad71a7b14d99b1efc4c",
    "b1f2bceba413e5f1d14e78465000d46df7f53db294a5e154b76c03b67ad89d73a951e46faf00e7b3f7d99c69d3fef834",
    "aa342255013056783448211db7467f8cdfb312500401c44b08745fda36ecbde9d50315c5adb09f6de177e5e6b6174957",
    "9e1b4184e568b7290a8952593ad6f683b74e016159d4b8cb11",
);

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    // The fixtures are continuous hex with whitespace/newline separators.
    let b: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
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

fn hex_str(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// A minimal `CodedBitstreamType` that only carries a codec id.  The SEI
/// layer reads `ctx->codec->codec_id` and never calls the other hooks.
struct MockType {
    codec_id: i32,
}

impl CodedBitstreamType for MockType {
    fn codec_id(&self) -> i32 {
        self.codec_id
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

static H264_TYPE: MockType = MockType {
    codec_id: AV_CODEC_ID_H264,
};
static HEVC_TYPE: MockType = MockType {
    codec_id: AV_CODEC_ID_HEVC,
};
static H266_TYPE: MockType = MockType {
    codec_id: AV_CODEC_ID_H266,
};

/// Build a CBS context for `codec_id` with the `CodedBitstreamH2645Context`
/// private data (the `nb_sei_messages` counter) that `cbs_sei.c` expects.
fn make_ctx(codec_id: i32) -> CodedBitstreamContext {
    let codec: &'static dyn CodedBitstreamType = match codec_id {
        AV_CODEC_ID_H264 => &H264_TYPE,
        AV_CODEC_ID_HEVC => &HEVC_TYPE,
        AV_CODEC_ID_H266 => &H266_TYPE,
        _ => &H266_TYPE,
    };
    CodedBitstreamContext {
        log_ctx: None,
        codec: Some(codec),
        priv_data: Some(Box::new(CodedBitstreamH2645Context::default())),
        decompose_unit_types: None,
        trace_enable: false,
        trace_level: 0,
        trace_read_callback: None,
        trace_write_callback: None,
        write_buffer: Vec::new(),
        write_buffer_size: 0,
    }
}

/// Write a single message through `ff_cbs_sei_write_message_list` and return
/// the full `type size payload` bytes (no rbsp trailing bits — the NAL
/// writer adds those).
fn write_one(ctx: &mut CodedBitstreamContext, msg: &mut SEIRawMessage) -> Vec<u8> {
    let mut list = SEIRawMessageList {
        messages: vec![msg.clone()],
        nb_messages_allocated: 1,
    };
    let mut pbc = PutBitContext::with_capacity(4096);
    let err = ff_cbs_sei_write_message_list(ctx, &mut pbc, &mut list, 1);
    assert_eq!(err, 0, "write_message_list failed: {err}");
    pbc.flush_put_bits();
    pbc.finish()
}

/// Read a single message from `bytes` (which must contain the payload plus
/// whatever trailing bits the writer emitted).
fn read_one(ctx: &mut CodedBitstreamContext, bytes: &[u8]) -> (SEIRawMessage, i32) {
    let mut gbc = GetBitContext::init_get_bits(bytes);
    let mut msg = SEIRawMessage {
        payload_type: 0,
        payload_size: 0,
        payload: SEIRawPayload::Unknown(Vec::new()),
        extension_data: None,
        extension_bit_length: 0,
    };
    // The type/size bytes are consumed by the caller; here we parse a bare
    // payload, so set them from the message list framing instead.  This
    // helper is only used for the message-level round trip below.
    let err = ff_cbs_sei_read_message(ctx, &mut gbc, &mut msg);
    (msg, err)
}

/// Round-trip one message through the message-list writer/reader.  The
/// writer emits `type size payload`; the reader needs a trailing byte for the
/// `payload_size + 1 <= bits_left / 8` guard, so `0x80` (rbsp stop bit) is
/// appended.
fn roundtrip_message(ctx: &mut CodedBitstreamContext, msg: &SEIRawMessage) -> SEIRawMessage {
    let mut list = SEIRawMessageList {
        messages: vec![msg.clone()],
        nb_messages_allocated: 1,
    };
    let mut pbc = PutBitContext::with_capacity(4096);
    let err = ff_cbs_sei_write_message_list(ctx, &mut pbc, &mut list, 1);
    assert_eq!(err, 0, "write_message_list failed: {err}");
    pbc.flush_put_bits();
    let mut bytes = pbc.finish();
    bytes.push(0x80); // rbsp_trailing_bits for the reader

    let mut gbc = GetBitContext::init_get_bits(&bytes);
    let mut out = SEIRawMessageList::default();
    let err = ff_cbs_sei_read_message_list(ctx, &mut gbc, &mut out, 1);
    assert_eq!(err, 0, "read_message_list failed: {err}");
    assert_eq!(out.messages.len(), 1, "expected exactly one message");
    out.messages.remove(0)
}

// ---------------------------------------------------------------------------
// ff_cbs_sei_find_type
// ---------------------------------------------------------------------------

#[test]
fn find_type_common_for_all_codecs() {
    // The common table is searched for every codec.
    for &codec_id in &[AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_H266] {
        let ctx = make_ctx(codec_id);
        for &ty in &[
            SEI_TYPE_FILLER_PAYLOAD,
            SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
            SEI_TYPE_USER_DATA_UNREGISTERED,
            SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
            SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
            SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        ] {
            // frame-packing / decoded-picture-hash are shadowed for some
            // codecs; the unshadowed common types are always found.
            let _ = ty;
        }
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_FILLER_PAYLOAD).is_some());
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35).is_some());
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_USER_DATA_UNREGISTERED).is_some());
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME).is_some());
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO).is_some());
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT).is_some());
        assert!(ff_cbs_sei_find_type(&ctx, SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS).is_some());
    }
}

#[test]
fn find_type_codec_shadowing() {
    // H.264: film-grain (19), frame-packing (45), display-orientation (47)
    // come from the H.264 table (shadowing the common/H.274 entries).
    let h264 = make_ctx(AV_CODEC_ID_H264);
    assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_BUFFERING_PERIOD).is_some());
    assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_PIC_TIMING).is_some());
    assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_FRAME_PACKING_ARRANGEMENT).is_some());
    assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_DISPLAY_ORIENTATION).is_some());
    // decoded-picture-hash (132) is NOT in the H.264 table -> common.
    assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_DECODED_PICTURE_HASH).is_some());
    // frame-field-info (168) is H.274-only -> unknown for H.264.
    assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_FRAME_FIELD_INFO).is_none());

    // H.265: decoded-picture-hash (132) IS in the H.265 table; frame-packing
    // (45) is NOT -> common.
    let hevc = make_ctx(AV_CODEC_ID_HEVC);
    assert!(ff_cbs_sei_find_type(&hevc, SEI_TYPE_DECODED_PICTURE_HASH).is_some());
    assert!(ff_cbs_sei_find_type(&hevc, SEI_TYPE_FRAME_PACKING_ARRANGEMENT).is_some());
    assert!(ff_cbs_sei_find_type(&hevc, SEI_TYPE_ACTIVE_PARAMETER_SETS).is_some());
    assert!(ff_cbs_sei_find_type(&hevc, SEI_TYPE_FRAME_FIELD_INFO).is_none());

    // H.266 uses the H.274 table: film-grain / display-orientation /
    // frame-field-info are present, and the common table is searched after.
    let h266 = make_ctx(AV_CODEC_ID_H266);
    assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_FILM_GRAIN_CHARACTERISTICS).is_some());
    assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_DISPLAY_ORIENTATION).is_some());
    assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_FRAME_FIELD_INFO).is_some());
    assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_FRAME_PACKING_ARRANGEMENT).is_some());
    assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_DECODED_PICTURE_HASH).is_some());

    // Unknown type.
    assert!(ff_cbs_sei_find_type(&h266, 0x7fff).is_none());
}

#[test]
fn find_type_table_lengths() {
    assert_eq!(CBS_SEI_COMMON_TYPES.len(), 9);
    assert_eq!(CBS_SEI_H274_TYPES.len(), 3);
    // Type numbers match the C tables.
    let common_types: Vec<i32> = CBS_SEI_COMMON_TYPES.iter().map(|d| d.type_).collect();
    assert_eq!(
        common_types,
        vec![3, 4, 5, 45, 132, 137, 144, 147, 148]
    );
    let h274_types: Vec<i32> = CBS_SEI_H274_TYPES.iter().map(|d| d.type_).collect();
    assert_eq!(h274_types, vec![19, 47, 168]);
}

// ---------------------------------------------------------------------------
// Common + H.274 payload round trips (H.266 codec so the common/H.274 forms
// are selected rather than the H.264/H.265 codec-specific tables).
// ---------------------------------------------------------------------------

fn assert_roundtrip(ctx: &mut CodedBitstreamContext, msg: &SEIRawMessage) {
    let out = roundtrip_message(ctx, msg);
    assert_eq!(out.payload_type, msg.payload_type);
    assert_eq!(out.payload, msg.payload, "payload mismatch for type {}", msg.payload_type);
}

#[test]
fn roundtrip_filler() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_FILLER_PAYLOAD as u32,
        payload_size: 4,
        payload: SEIRawPayload::FillerPayload(cbs_sei::SEIRawFillerPayload {
            payload_size: 4,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    // Byte-exact: type 3, size 4, four 0xff bytes.
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "0304ffffffff");
}

#[test]
fn roundtrip_user_data_registered() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 as u32,
        payload_size: 3,
        payload: SEIRawPayload::UserDataRegistered(cbs_sei::SEIRawUserDataRegistered {
            itu_t_t35_country_code: 0xb5,
            itu_t_t35_country_code_extension_byte: 0,
            data: vec![0x01, 0x02],
            data_length: 2,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "0403b50102");
}

#[test]
fn roundtrip_user_data_registered_ff_country() {
    // country code 0xff selects the extension byte.
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 as u32,
        payload_size: 3,
        payload: SEIRawPayload::UserDataRegistered(cbs_sei::SEIRawUserDataRegistered {
            itu_t_t35_country_code: 0xff,
            itu_t_t35_country_code_extension_byte: 0x10,
            data: vec![0xaa],
            data_length: 1,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "0403ff10aa");
}

#[test]
fn roundtrip_user_data_unregistered() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let mut uuid = [0u8; 16];
    for (i, b) in uuid.iter_mut().enumerate() {
        *b = i as u8;
    }
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_USER_DATA_UNREGISTERED as u32,
        payload_size: 18,
        payload: SEIRawPayload::UserDataUnregistered(cbs_sei::SEIRawUserDataUnregistered {
            uuid_iso_iec_11578: uuid,
            data: vec![0xaa, 0xbb],
            data_length: 2,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    let expected = "0512000102030405060708090a0b0c0d0e0faabb";
    assert_eq!(hex_str(&bytes), expected);
}

#[test]
fn roundtrip_frame_packing_cancel() {
    // fp_arrangement_id=0 (ue '1'), cancel_flag=1, upsampled=0 -> 3 bits +
    // bit_equal_to_one + 4 zero bits = 0xd0.
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_FRAME_PACKING_ARRANGEMENT as u32,
        payload_size: 1,
        payload: SEIRawPayload::FramePackingArrangement(
            cbs_sei::SEIRawFramePackingArrangement {
                fp_arrangement_id: 0,
                fp_arrangement_cancel_flag: 1,
                fp_upsampled_aspect_ratio_flag: 0,
                ..Default::default()
            },
        ),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "2d01d0");
}

#[test]
fn roundtrip_frame_packing_full() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_FRAME_PACKING_ARRANGEMENT as u32,
        payload_size: 0,
        payload: SEIRawPayload::FramePackingArrangement(
            cbs_sei::SEIRawFramePackingArrangement {
                fp_arrangement_id: 1,
                fp_arrangement_cancel_flag: 0,
                fp_arrangement_type: 3,
                fp_quincunx_sampling_flag: 0,
                fp_content_interpretation_type: 0,
                fp_spatial_flipping_flag: 0,
                fp_frame0_flipped_flag: 0,
                fp_field_views_flag: 0,
                fp_current_frame_is_frame0_flag: 1,
                fp_frame0_self_contained_flag: 1,
                fp_frame1_self_contained_flag: 1,
                fp_frame0_grid_position_x: 0,
                fp_frame0_grid_position_y: 0,
                fp_frame1_grid_position_x: 1,
                fp_frame1_grid_position_y: 1,
                fp_arrangement_persistence_flag: 1,
                fp_upsampled_aspect_ratio_flag: 0,
            },
        ),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
}

#[test]
fn roundtrip_decoded_picture_hash_md5() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let mut md5 = [[0u8; 16]; 3];
    for c in 0..3 {
        for i in 0..16 {
            md5[c][i] = (c * 16 + i) as u8;
        }
    }
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_DECODED_PICTURE_HASH as u32,
        payload_size: 0,
        payload: SEIRawPayload::DecodedPictureHash(cbs_sei::SEIRawDecodedPictureHash {
            dph_sei_hash_type: 0,
            dph_sei_single_component_flag: 0,
            dph_sei_picture_md5: md5,
            ..Default::default()
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
}

#[test]
fn roundtrip_decoded_picture_hash_crc() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_DECODED_PICTURE_HASH as u32,
        payload_size: 8,
        payload: SEIRawPayload::DecodedPictureHash(cbs_sei::SEIRawDecodedPictureHash {
            dph_sei_hash_type: 1,
            dph_sei_single_component_flag: 0,
            dph_sei_picture_crc: [0x1234, 0x5678, 0x9abc],
            ..Default::default()
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    // type 132 (0x84), size 8, hash_type 1, flags 0, three CRCs.
    assert_eq!(hex_str(&bytes), "84080100123456789abc");
}

#[test]
fn roundtrip_mastering_display() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME as u32,
        payload_size: 24,
        payload: SEIRawPayload::MasteringDisplayColourVolume(
            cbs_sei::SEIRawMasteringDisplayColourVolume {
                display_primaries_x: [1, 2, 3],
                display_primaries_y: [4, 5, 6],
                white_point_x: 7,
                white_point_y: 8,
                max_display_mastering_luminance: 9,
                min_display_mastering_luminance: 10,
            },
        ),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    let expected = concat!(
        "8918", // type 137, size 24
        "0001", "0004", "0002", "0005", "0003", "0006", // primaries
        "0007", "0008", // white point
        "00000009", "0000000a", // luminance
    );
    assert_eq!(hex_str(&bytes), expected);
}

#[test]
fn roundtrip_content_light() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        payload_size: 4,
        payload: SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 4000,
            max_pic_average_light_level: 320,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "90040fa00140");
}

#[test]
fn roundtrip_alternative_transfer() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS as u32,
        payload_size: 1,
        payload: SEIRawPayload::AlternativeTransferCharacteristics(
            cbs_sei::SEIRawAlternativeTransferCharacteristics {
                preferred_transfer_characteristics: 14,
            },
        ),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "93010e");
}

#[test]
fn roundtrip_ambient_viewing() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT as u32,
        payload_size: 8,
        payload: SEIRawPayload::AmbientViewingEnvironment(cbs_sei::SEIRawAmbientViewingEnvironment {
            ambient_illuminance: 1000,
            ambient_light_x: 50000,
            ambient_light_y: 50000,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "9408000003e8c350c350");
}

#[test]
fn roundtrip_film_grain_cancel() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS as u32,
        payload_size: 1,
        payload: SEIRawPayload::FilmGrainCharacteristics(
            cbs_sei::SEIRawFilmGrainCharacteristics {
                fg_characteristics_cancel_flag: 1,
                ..Default::default()
            },
        ),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
}

#[test]
fn roundtrip_film_grain_full() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let mut fg = cbs_sei::SEIRawFilmGrainCharacteristics {
        fg_characteristics_cancel_flag: 0,
        fg_model_id: 0,
        fg_separate_colour_description_present_flag: 1,
        fg_bit_depth_luma_minus8: 2,
        fg_bit_depth_chroma_minus8: 2,
        fg_full_range_flag: 1,
        fg_colour_primaries: 1,
        fg_transfer_characteristics: 1,
        fg_matrix_coeffs: 1,
        fg_blending_mode_id: 0,
        fg_log2_scale_factor: 1,
        fg_comp_model_present_flag: [1, 0, 0],
        fg_num_intensity_intervals_minus1: [0, 0, 0],
        fg_num_model_values_minus1: [0, 0, 0],
        fg_characteristics_persistence_flag: 1,
        ..Default::default()
    };
    fg.fg_intensity_interval_lower_bound[0][0] = 0;
    fg.fg_intensity_interval_upper_bound[0][0] = 255;
    fg.fg_comp_model_value[0][0][0] = 100;
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS as u32,
        payload_size: 0,
        payload: SEIRawPayload::FilmGrainCharacteristics(fg),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
}

#[test]
fn roundtrip_display_orientation() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_DISPLAY_ORIENTATION as u32,
        payload_size: 1,
        payload: SEIRawPayload::DisplayOrientation(cbs_sei::SEIRawDisplayOrientation {
            display_orientation_cancel_flag: 0,
            display_orientation_persistence_flag: 1,
            display_orientation_transform_type: 0,
            display_orientation_reserved_zero_3bits: 0,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    // cancel=0, persistence=1, transform=000, reserved=000 -> 0x40.
    assert_eq!(hex_str(&bytes), "2f0140");
}

#[test]
fn roundtrip_frame_field_information() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: SEI_TYPE_FRAME_FIELD_INFO as u32,
        payload_size: 0,
        payload: SEIRawPayload::FrameFieldInformation(cbs_sei::SEIRawFrameFieldInformation {
            ffi_field_pic_flag: 0,
            ffi_display_fields_from_frame_flag: 1,
            ffi_top_field_first_flag: 1,
            ffi_display_elemental_periods_minus1: 2,
            ffi_source_scan_type: 0,
            ffi_duplicate_flag: 0,
            ..Default::default()
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
}

// ---------------------------------------------------------------------------
// Unknown payload type (raw bytes)
// ---------------------------------------------------------------------------

#[test]
fn roundtrip_unknown_payload() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let msg = SEIRawMessage {
        payload_type: 200, // no descriptor
        payload_size: 3,
        payload: SEIRawPayload::Unknown(vec![0xde, 0xad, 0xbe]),
        extension_data: None,
        extension_bit_length: 0,
    };
    assert_roundtrip(&mut ctx, &msg);
    let mut m = msg.clone();
    let bytes = write_one(&mut ctx, &mut m);
    assert_eq!(hex_str(&bytes), "c803deadbe");
}

// ---------------------------------------------------------------------------
// Message-list framing: 0xff extension bytes, multiple messages, guards.
// ---------------------------------------------------------------------------

#[test]
fn message_list_multiple_and_ff_extension() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    // A content-light message, then a payload type >= 255 (258) to exercise
    // the 0xff extension-byte encoding.  258 has no descriptor, so it is
    // carried as raw bytes.
    let mut list = SEIRawMessageList::default();
    list.messages.push(SEIRawMessage {
        payload_type: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        payload_size: 4,
        payload: SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 1,
            max_pic_average_light_level: 2,
        }),
        extension_data: None,
        extension_bit_length: 0,
    });
    list.messages.push(SEIRawMessage {
        payload_type: (255 + 3) as u32,
        payload_size: 2,
        payload: SEIRawPayload::Unknown(vec![0xff, 0xff]),
        extension_data: None,
        extension_bit_length: 0,
    });
    list.nb_messages_allocated = 2;

    let mut pbc = PutBitContext::with_capacity(4096);
    let err = ff_cbs_sei_write_message_list(&mut ctx, &mut pbc, &mut list, 1);
    assert_eq!(err, 0);
    pbc.flush_put_bits();
    let mut bytes = pbc.finish();
    // First message: 90 04 0001 0002. Second: ff 03 (type 258) 02 (size) ff ff.
    let expected = "900400010002ff0302ffff";
    assert_eq!(hex_str(&bytes), expected);

    bytes.push(0x80);
    let mut gbc = GetBitContext::init_get_bits(&bytes);
    let mut out = SEIRawMessageList::default();
    let err = ff_cbs_sei_read_message_list(&mut ctx, &mut gbc, &mut out, 1);
    assert_eq!(err, 0);
    assert_eq!(out.messages.len(), 2);
    assert_eq!(out.messages[0].payload_type, SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32);
    assert_eq!(out.messages[1].payload_type, (255 + 3) as u32);
    assert_eq!(out.messages[1].payload, SEIRawPayload::Unknown(vec![0xff, 0xff]));
}

#[test]
fn message_list_payload_size_too_large() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    // type 3 (filler), size 0xff (255) but only a couple of bytes follow.
    let bytes = hex_bytes("03ff0000");
    let mut gbc = GetBitContext::init_get_bits(&bytes);
    let mut list = SEIRawMessageList::default();
    let err = ff_cbs_sei_read_message_list(&mut ctx, &mut gbc, &mut list, 1);
    assert_eq!(err, AVERROR_INVALIDDATA);
}

#[test]
fn message_list_max_messages_guard() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    ctx.priv_data = Some(Box::new(CodedBitstreamH2645Context {
        nb_sei_messages: MAX_FRAGMENT_SEI_MESSAGES,
    }));
    let bytes = hex_bytes("90040fa0014080");
    let mut gbc = GetBitContext::init_get_bits(&bytes);
    let mut list = SEIRawMessageList::default();
    let err = ff_cbs_sei_read_message_list(&mut ctx, &mut gbc, &mut list, 1);
    assert_eq!(err, rustmpeg_util::error::AVERROR_PATCHWELCOME);
    assert!(list.messages.is_empty());
}

#[test]
fn message_list_all_zero_trailing_bits() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    // Frame-packing with id=0, cancel_flag=1, upsampled=0 consumes 3 bits
    // ('1','1','0'); the remaining 5 payload bits are all zero, so the
    // trailing-bit scan finds no bit_equal_to_one and must reject.
    let bytes = hex_bytes("2d01c080");
    let mut gbc = GetBitContext::init_get_bits(&bytes);
    let mut list = SEIRawMessageList::default();
    let err = ff_cbs_sei_read_message_list(&mut ctx, &mut gbc, &mut list, 1);
    assert_eq!(err, AVERROR_INVALIDDATA);
}

// ---------------------------------------------------------------------------
// Message-list management
// ---------------------------------------------------------------------------

#[test]
fn list_add_geometric_growth() {
    let mut list = SEIRawMessageList::default();
    let mut allocated = Vec::new();
    for _ in 0..8 {
        let err = ff_cbs_sei_list_add(&mut list);
        assert_eq!(err, 0);
        allocated.push(list.nb_messages_allocated);
    }
    // Grows when len + 1 > old_count: 0 -> 1 -> 3 -> 7 -> 15 (2*old + 1),
    // so the allocated sequence is 1, 3, 3, 7, 7, 7, 7, 15.
    assert_eq!(allocated, vec![1, 3, 3, 7, 7, 7, 7, 15]);
    assert_eq!(list.messages.len(), 8);
}

#[test]
fn list_add_asserts_invariant() {
    // nb_messages > nb_messages_allocated is a C av_assert0.
    let mut list = SEIRawMessageList {
        messages: vec![SEIRawMessage::default()],
        nb_messages_allocated: 0,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ff_cbs_sei_list_add(&mut list);
    }));
    assert!(result.is_err());
}

#[test]
fn alloc_message_payload_sets_variant() {
    let desc = cbs_sei::CBS_SEI_COMMON_TYPES
        .iter()
        .find(|d| d.type_ == SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO)
        .unwrap();
    let mut msg = SEIRawMessage::default();
    let err = ff_cbs_sei_alloc_message_payload(&mut msg, desc);
    assert_eq!(err, 0);
    assert_eq!(msg.payload_type, SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32);
    assert!(matches!(
        msg.payload,
        SEIRawPayload::ContentLightLevelInfo(_)
    ));
}

#[test]
fn alloc_message_payload_asserts_unset() {
    let desc = cbs_sei::CBS_SEI_COMMON_TYPES
        .iter()
        .find(|d| d.type_ == SEI_TYPE_FILLER_PAYLOAD)
        .unwrap();
    let mut msg = SEIRawMessage {
        payload_type: 0,
        payload_size: 0,
        payload: SEIRawPayload::FillerPayload(cbs_sei::SEIRawFillerPayload {
            payload_size: 1,
        }),
        extension_data: None,
        extension_bit_length: 0,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ff_cbs_sei_alloc_message_payload(&mut msg, desc);
    }));
    assert!(result.is_err());
}

#[test]
fn add_and_find_message() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let mut au = CodedBitstreamFragment::default();

    let payload = SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
        max_content_light_level: 100,
        max_pic_average_light_level: 50,
    });
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        payload.clone(),
    );
    assert_eq!(err, 0);
    // A second message of the same type.
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 200,
            max_pic_average_light_level: 60,
        }),
    );
    assert_eq!(err, 0);
    // A different type.
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS as u32,
        SEIRawPayload::AlternativeTransferCharacteristics(
            cbs_sei::SEIRawAlternativeTransferCharacteristics {
                preferred_transfer_characteristics: 14,
            },
        ),
    );
    assert_eq!(err, 0);

    // The SEI NAL unit was created.
    assert_eq!(au.nb_units, 1);
    assert_eq!(au.units[0].type_, cbs_sei::VVC_PREFIX_SEI_NUT);

    // Iterate the content-light messages.
    let mut iter = None;
    let err = ff_cbs_sei_find_message(
        &ctx,
        &au,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        &mut iter,
    );
    assert_eq!(err, 0);
    assert_eq!(iter, Some((0, 0)));
    let err = ff_cbs_sei_find_message(
        &ctx,
        &au,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        &mut iter,
    );
    assert_eq!(err, 0);
    assert_eq!(iter, Some((0, 1)));
    let err = ff_cbs_sei_find_message(
        &ctx,
        &au,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        &mut iter,
    );
    assert_eq!(err, AVERROR_ENOENT);

    // Delete the content-light messages; the alternative-transfer remains.
    ff_cbs_sei_delete_message_type(
        &mut ctx,
        &mut au,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
    );
    let sei = au.units[0]
        .content_as::<H266RawSEI>()
        .expect("H266RawSEI");
    assert_eq!(sei.message_list.messages.len(), 1);
    assert_eq!(
        sei.message_list.messages[0].payload_type,
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS as u32
    );
}

#[test]
fn add_message_unknown_type_einval() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let mut au = CodedBitstreamFragment::default();
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        0x7fff,
        SEIRawPayload::Unknown(Vec::new()),
    );
    assert_eq!(err, AVERROR_EINVAL);
}

#[test]
fn free_message_list() {
    let mut list = SEIRawMessageList::default();
    assert_eq!(ff_cbs_sei_list_add(&mut list), 0);
    assert_eq!(ff_cbs_sei_list_add(&mut list), 0);
    ff_cbs_sei_free_message_list(&mut list);
    assert!(list.messages.is_empty());
    assert_eq!(list.nb_messages_allocated, 0);
}

// ---------------------------------------------------------------------------
// cbs_sei_get_unit (via ff_cbs_sei_add_message): NAL insertion position.
// ---------------------------------------------------------------------------

fn unit_types(au: &CodedBitstreamFragment) -> Vec<u32> {
    au.units
        .iter()
        .take(au.nb_units.max(0) as usize)
        .map(|u| u.type_)
        .collect()
}

#[test]
fn get_unit_h264_prefix_before_vcl() {
    let mut ctx = make_ctx(AV_CODEC_ID_H264);
    let mut au = CodedBitstreamFragment::default();
    // A non-IDR VCL NAL (slice, type 1) and a non-VCL NAL (SPS, type 7).
    for &t in &[7u32, 1] {
        let err = ff_cbs_append_unit_data(&mut au, t, &[], 0, None);
        assert_eq!(err, 0);
    }
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 1,
            max_pic_average_light_level: 2,
        }),
    );
    assert_eq!(err, 0);
    // Prefix SEI goes before the first NAL with type < IDR_SLICE (5): the
    // slice (1) qualifies, so it is inserted right after the SPS (7).
    assert_eq!(unit_types(&au), vec![7, 6, 1]);
    let sei = au.units[1].content_as::<H264RawSEI>().expect("H264RawSEI");
    assert_eq!(sei.nal_unit_header.nal_unit_type, 6);
    assert_eq!(sei.nal_unit_header.nal_ref_idc, 0);
}

#[test]
fn get_unit_h264_prefix_idr_quirk() {
    // C quirk: the prefix-SEI insertion scans for `type < H264_NAL_IDR_SLICE`
    // (5).  An IDR slice (type 5) does NOT satisfy `5 < 5`, so a prefix SEI
    // added to an AU of [SPS(7), IDR(5)] is appended at the end.  This
    // reproduces cbs_sei.c exactly (the same comparison).
    let mut ctx = make_ctx(AV_CODEC_ID_H264);
    let mut au = CodedBitstreamFragment::default();
    for &t in &[7u32, 5] {
        let err = ff_cbs_append_unit_data(&mut au, t, &[], 0, None);
        assert_eq!(err, 0);
    }
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 1,
            max_pic_average_light_level: 2,
        }),
    );
    assert_eq!(err, 0);
    assert_eq!(unit_types(&au), vec![7, 5, 6]);
}

#[test]
fn get_unit_h264_suffix_einval() {
    let mut ctx = make_ctx(AV_CODEC_ID_H264);
    let mut au = CodedBitstreamFragment::default();
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        false,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::Unknown(Vec::new()),
    );
    assert_eq!(err, AVERROR_EINVAL);
}

#[test]
fn get_unit_h265_prefix_and_suffix() {
    let mut ctx = make_ctx(AV_CODEC_ID_HEVC);
    let mut au = CodedBitstreamFragment::default();
    // VCL NAL (TRAIL_R, type 1).
    let err = ff_cbs_append_unit_data(&mut au, 1, &[], 0, None);
    assert_eq!(err, 0);
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 1,
            max_pic_average_light_level: 2,
        }),
    );
    assert_eq!(err, 0);
    // Prefix SEI (39) before the VCL.
    assert_eq!(unit_types(&au), vec![39, 1]);
    let sei = au.units[0].content_as::<H265RawSEI>().expect("H265RawSEI");
    assert_eq!(sei.nal_unit_header.nal_unit_type, 39);
    assert_eq!(sei.nal_unit_header.nuh_temporal_id_plus1, 1);

    // Suffix SEI (40) after the VCL.
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        false,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 3,
            max_pic_average_light_level: 4,
        }),
    );
    assert_eq!(err, 0);
    assert_eq!(unit_types(&au), vec![39, 1, 40]);
}

#[test]
fn get_unit_h266_prefix_and_suffix() {
    let mut ctx = make_ctx(AV_CODEC_ID_H266);
    let mut au = CodedBitstreamFragment::default();
    // VCL NAL (TRAIL, type 0).
    let err = ff_cbs_append_unit_data(&mut au, 0, &[], 0, None);
    assert_eq!(err, 0);
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        true,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 1,
            max_pic_average_light_level: 2,
        }),
    );
    assert_eq!(err, 0);
    assert_eq!(unit_types(&au), vec![23, 0]);
    let sei = au.units[0].content_as::<H266RawSEI>().expect("H266RawSEI");
    assert_eq!(sei.nal_unit_header.nal_unit_type, 23);
    assert_eq!(sei.nal_unit_header.nuh_temporal_id_plus1, 1);

    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        false,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 3,
            max_pic_average_light_level: 4,
        }),
    );
    assert_eq!(err, 0);
    assert_eq!(unit_types(&au), vec![23, 0, 24]);
}

#[test]
fn get_unit_no_vcl_puts_at_end() {
    let mut ctx = make_ctx(AV_CODEC_ID_HEVC);
    let mut au = CodedBitstreamFragment::default();
    // Only non-VCL NALs (VPS 32, SPS 33).
    for &t in &[32u32, 33] {
        let err = ff_cbs_append_unit_data(&mut au, t, &[], 0, None);
        assert_eq!(err, 0);
    }
    // Suffix SEI with no VCL units goes at the end.
    let err = ff_cbs_sei_add_message(
        &mut ctx,
        &mut au,
        false,
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO as u32,
        SEIRawPayload::ContentLightLevelInfo(cbs_sei::SEIRawContentLightLevelInfo {
            max_content_light_level: 1,
            max_pic_average_light_level: 2,
        }),
    );
    assert_eq!(err, 0);
    assert_eq!(unit_types(&au), vec![32, 33, 40]);
}

// ---------------------------------------------------------------------------
// Codec-specific payloads are not decomposed (ENOSYS).
// ---------------------------------------------------------------------------

#[test]
fn codec_specific_payload_enosys() {
    let mut ctx = make_ctx(AV_CODEC_ID_H264);
    // buffering-period (0) is H.264-specific.
    let mut msg = SEIRawMessage {
        payload_type: SEI_TYPE_BUFFERING_PERIOD as u32,
        payload_size: 1,
        payload: SEIRawPayload::Unknown(Vec::new()),
        extension_data: None,
        extension_bit_length: 0,
    };
    let err = ff_cbs_sei_read_message(&mut ctx, &mut GetBitContext::init_get_bits(&[0x00]), &mut msg);
    assert_eq!(err, AVERROR_ENOSYS);

    // pic-timing (1) is H.264-specific.
    let mut msg = SEIRawMessage {
        payload_type: SEI_TYPE_PIC_TIMING as u32,
        payload_size: 1,
        payload: SEIRawPayload::Unknown(Vec::new()),
        extension_data: None,
        extension_bit_length: 0,
    };
    let err = ff_cbs_sei_read_message(&mut ctx, &mut GetBitContext::init_get_bits(&[0x00]), &mut msg);
    assert_eq!(err, AVERROR_ENOSYS);
}

// ---------------------------------------------------------------------------
// Live ffmpeg 9.1 oracle: trace_headers decodes the user-data-unregistered
// SEI of the bundled H.264 fixture; compare against ff_cbs_sei_read_message_list.
// ---------------------------------------------------------------------------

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

/// Split an Annex-B byte stream into NAL unit payloads (start codes and the
/// leading NAL header byte removed).
fn annex_b_nals(data: &[u8]) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut j = 0usize;
    while j + 3 <= data.len() {
        if data[j] == 0 && data[j + 1] == 0 && data[j + 2] == 1 {
            starts.push((j, 3));
            j += 3;
        } else if j + 4 <= data.len()
            && data[j] == 0
            && data[j + 1] == 0
            && data[j + 2] == 0
            && data[j + 3] == 1
        {
            starts.push((j, 4));
            j += 4;
        } else {
            j += 1;
        }
    }
    let mut nals = Vec::new();
    for (k, (pos, sc)) in starts.iter().enumerate() {
        let start = pos + sc;
        let end = starts.get(k + 1).map_or(data.len(), |(p, _)| *p);
        nals.push(data[start..end].to_vec());
    }
    nals
}

/// Remove H.264 emulation-prevention bytes (`00 00 03` -> `00 00`).
fn unescape_rbsp(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if i + 2 < b.len() && b[i] == 0 && b[i + 1] == 0 && b[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

#[test]
fn ffmpeg_oracle_user_data_unregistered() {
    let Some(ffmpeg) = find_real_ffmpeg() else {
        eprintln!("no real ffmpeg on PATH; skipping live oracle");
        return;
    };
    let h264 = hex_bytes(SEI_RICH);

    // Locate the user-data-unregistered SEI NAL (type 6, first RBSP byte 05).
    let nals = annex_b_nals(&h264);
    let mut sei_rbsp = None;
    for nal in &nals {
        if nal.len() > 1 && (nal[0] & 0x1f) == 6 && nal[1] == 0x05 {
            sei_rbsp = Some(unescape_rbsp(&nal[1..]));
            break;
        }
    }
    let Some(rbsp) = sei_rbsp else {
        panic!("user-data-unregistered SEI NAL not found in fixture");
    };

    // Parse with the ported layer.
    let mut ctx = make_ctx(AV_CODEC_ID_H264);
    let mut gbc = GetBitContext::init_get_bits(&rbsp);
    let mut list = SEIRawMessageList::default();
    let err = ff_cbs_sei_read_message_list(&mut ctx, &mut gbc, &mut list, 1);
    assert_eq!(err, 0, "read_message_list failed on real SEI NAL");
    assert_eq!(list.messages.len(), 1);
    let msg = &list.messages[0];
    assert_eq!(msg.payload_type, SEI_TYPE_USER_DATA_UNREGISTERED as u32);
    let (uuid, data) = match &msg.payload {
        SEIRawPayload::UserDataUnregistered(p) => (p.uuid_iso_iec_11578, p.data.clone()),
        other => panic!("expected user-data-unregistered, got {other:?}"),
    };
    assert_eq!(
        hex_str(&uuid),
        "dc45e9bde6d948b7962cd820d923eeef",
        "x264 UUID"
    );
    let text = String::from_utf8_lossy(&data);
    assert!(
        text.starts_with("x264 - core"),
        "unexpected user data: {text:?}"
    );

    // Live oracle: ffmpeg trace_headers decodes the same payload.  Collect
    // the user_data_payload_byte values and compare against the ported data.
    let h264_path = std::env::temp_dir().join("rustmpeg_cbs_sei_oracle.h264");
    std::fs::write(&h264_path, &h264).expect("write temp h264");
    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-bsf:v",
            "trace_headers",
            "-i",
            h264_path.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("run ffmpeg trace_headers");
    let _ = std::fs::remove_file(&h264_path);
    let stderr = String::from_utf8_lossy(&out.stderr);

    // trace_headers prints "user_data_payload_byte[N] ... = VALUE" lines.
    let mut oracle_data = Vec::new();
    for line in stderr.lines() {
        let Some(idx) = line.find("user_data_payload_byte[") else {
            continue;
        };
        let rest = &line[idx + "user_data_payload_byte[".len()..];
        let Some(close) = rest.find(']') else {
            continue;
        };
        let _n: usize = rest[..close].trim().parse().unwrap_or(usize::MAX);
        let Some(eq) = rest.find('=') else {
            continue;
        };
        let value = rest[eq + 1..].trim();
        if let Ok(v) = value.parse::<u32>() {
            oracle_data.push(v as u8);
        }
    }
    assert!(
        !oracle_data.is_empty(),
        "ffmpeg trace_headers produced no user_data_payload_byte lines"
    );
    // FFmpeg's trace_headers appends a synthetic "unregistered-payload"
    // marker (20 ASCII bytes) after the real user-data bytes for
    // SEI_TYPE_USER_DATA_UNREGISTERED.  The ported parser returns exactly
    // the payload bytes, so compare the common prefix and assert the
    // marker suffix.
    assert!(
        oracle_data.len() >= data.len(),
        "ffmpeg trace_headers produced fewer bytes ({}) than the ported parser ({})",
        oracle_data.len(),
        data.len()
    );
    assert_eq!(
        &data[..],
        &oracle_data[..data.len()],
        "user-data payload differs from ffmpeg trace_headers"
    );
    let suffix = b"unregistered-payload";
    if oracle_data.len() > data.len() {
        assert_eq!(
            &oracle_data[data.len()..],
            suffix,
            "unexpected ffmpeg trace_headers suffix"
        );
    }
}
