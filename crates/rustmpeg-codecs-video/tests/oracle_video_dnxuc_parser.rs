//! Oracle tests for the DNxUncompressed / SMPTE RDD 50 parser
//! (`libavcodec/dnxuc_parser.c`, FFmpeg release/9.1).
//!
//! # Oracles
//!
//! 1. **Embedded C-reference oracle.** The fixtures are raw DNxUC elementary
//!    streams: every frame is a 4-byte **little-endian** total frame size
//!    (header included) followed by the ASCII magic `pack` and the payload.
//!    The expected frame boundaries were produced by compiling the *actual*
//!    FFmpeg n9.1 `libavcodec/dnxuc_parser.c` + `libavcodec/parser.c` with
//!    gcc 15.2 against a minimal stub include tree and running the result over
//!    every fixture at chunk sizes 0/1/7/64 (all chunk-invariant). The frame
//!    size sequence is embedded below; the test additionally verifies that the
//!    emitted bytes are exactly the corresponding input slices and that the
//!    frames tile the input.
//! 2. **Live ffprobe 9.1.** [`system_oracle`] walks `PATH` for `ffprobe`,
//!    skipping any binary whose `-version` mentions `rustmpeg` (the workspace
//!    CLI can shadow the system one) and any non-9.1 build. When found, every
//!    fixture is wrapped in a minimal OP-1a MXF whose GenericPictureEssence
//!    descriptor carries the DNxUC essence codec UL
//!    (`06 0E 2B 34 04 01 01 0D 04 01 02 02 03 07 01 00`) and essence
//!    container UL (`06 0E 2B 34 04 01 01 0D 0D 01 03 01 02 1E 01 00`), and
//!    the demuxed packet `(size, key)` sequence is compared. FFmpeg 9.1 has
//!    no DNxUC decoder/encoder and no raw DNxUC demuxer, so MXF is the only
//!    container that reaches the parser; the MXF demuxer sets
//!    `PARSER_FLAG_COMPLETE_FRAMES`, so this exercises the complete-frames
//!    branch (the splitting branch is covered by oracle 1).
//! 3. **Known-answer unit tests.** The `pack` scanner, the `remaining`
//!    counter, the `state64` carry and the `size < 8` / `size == 0`
//!    rejection are checked against values traced from the C source.
//!
//! # Harness
//!
//! The parser is driven through the shared `av_parser_parse2` framework
//! (`rustmpeg-codec-core`), exactly like libavformat's `parse_packet()`: data
//! is fed in chunks, a call that consumes nothing is retried with the same
//! data (the C parser returns 0 with an empty frame when a frame boundary
//! sits at the buffer start), and the parser is flushed with an empty buffer
//! at EOF. Every fixture is checked with many chunk sizes (whole buffer, 1,
//! 2, 3, 7, 8, 9, 64, 100, 512, 4096 and pseudo-random sizes); the frame
//! sequence must be chunk-invariant and match the oracle for all of them.

// The fixture builder, the MXF writer and the byte-position arithmetic mirror
// the C parser and the MXF demuxer, so the cast lints are inherent here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::needless_raw_string_hashes,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::unreadable_literal
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXUC;
use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};
use rustmpeg_codecs_video::dnxuc_parser::{
    dnxuc_parse, DNxUcParseContext, DnxucParser, MIN_FRAME_SIZE, PACK_TAG,
};
use rustmpeg_util::frame::picture_type;

// ===========================================================================
// Fixtures (hex) + embedded C-reference oracle frame sizes
// ===========================================================================

const EMPTY_HEX: &str = "";
const EMPTY_SIZES: &[usize] = &[];

const ONE_HEX: &str = "0d0000007061636b68656c6c6f";
const ONE_SIZES: &[usize] = &[13];

const TWO_HEX: &str = "0c0000007061636b616161610e0000007061636b626262626262";
const TWO_SIZES: &[usize] = &[12, 14];

const THREE_HEX: &str = "400000007061636b4040404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040400000007061636b4141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141400000007061636b4242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242";
const THREE_SIZES: &[usize] = &[64, 64, 64];

const MIN8_HEX: &str = "080000007061636b";
const MIN8_SIZES: &[usize] = &[8];

const MIN9_HEX: &str = "090000007061636b78";
const MIN9_SIZES: &[usize] = &[9];

const MANY_HEX: &str = "090000007061636b000a0000007061636b01010b0000007061636b0202020c0000007061636b030303030d0000007061636b04040404040e0000007061636b0505050505050f0000007061636b06060606060606090000007061636b070a0000007061636b08080b0000007061636b0909090c0000007061636b0a0a0a0a0d0000007061636b0b0b0b0b0b0e0000007061636b0c0c0c0c0c0c0f0000007061636b0d0d0d0d0d0d0d090000007061636b0e0a0000007061636b0f0f0b0000007061636b1010100c0000007061636b111111110d0000007061636b12121212120e0000007061636b1313131313130f0000007061636b14141414141414090000007061636b150a0000007061636b16160b0000007061636b1717170c0000007061636b181818180d0000007061636b19191919190e0000007061636b1a1a1a1a1a1a0f0000007061636b1b1b1b1b1b1b1b090000007061636b1c0a0000007061636b1d1d0b0000007061636b1e1e1e0c0000007061636b1f1f1f1f0d0000007061636b20202020200e0000007061636b2121212121210f0000007061636b22222222222222090000007061636b230a0000007061636b24240b0000007061636b2525250c0000007061636b262626260d0000007061636b27272727270e0000007061636b2828282828280f0000007061636b29292929292929090000007061636b2a0a0000007061636b2b2b0b0000007061636b2c2c2c0c0000007061636b2d2d2d2d0d0000007061636b2e2e2e2e2e0e0000007061636b2f2f2f2f2f2f0f0000007061636b30303030303030090000007061636b31";
const MANY_SIZES: &[usize] = &[9, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9];

const FALSE_LT8_HEX: &str = "070000007061636b6a756e6b0c0000007061636b7265616c";
const FALSE_LT8_SIZES: &[usize] = &[12, 12];

const FALSE_ZERO_HEX: &str = "000000007061636b0c0000007061636b7265616c";
const FALSE_ZERO_SIZES: &[usize] = &[8, 12];

const FALSE_GE8_HEX: &str = "080000007061636b100000007061636b303132333435363738396162636465660c0000007061636b7461696c";
const FALSE_GE8_SIZES: &[usize] = &[8, 16, 8, 12];

const TRUNCATED_HEX: &str = "0d0000007061636b6865";
const TRUNCATED_SIZES: &[usize] = &[10];

const PACK_ONLY_HEX: &str = "7061636b";
const PACK_ONLY_SIZES: &[usize] = &[4];

const SIZE_HUGE_HEX: &str = "ffffffff7061636b0c0000007061636b7265616c";
const SIZE_HUGE_SIZES: &[usize] = &[20];


/// A fixture + its embedded C-reference oracle (frame sizes, in order).
struct Fixture {
    name: &'static str,
    hex: &'static str,
    sizes: &'static [usize],
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "empty", hex: EMPTY_HEX, sizes: EMPTY_SIZES },
    Fixture { name: "one", hex: ONE_HEX, sizes: ONE_SIZES },
    Fixture { name: "two", hex: TWO_HEX, sizes: TWO_SIZES },
    Fixture { name: "three", hex: THREE_HEX, sizes: THREE_SIZES },
    Fixture { name: "min8", hex: MIN8_HEX, sizes: MIN8_SIZES },
    Fixture { name: "min9", hex: MIN9_HEX, sizes: MIN9_SIZES },
    Fixture { name: "many", hex: MANY_HEX, sizes: MANY_SIZES },
    Fixture { name: "false_lt8", hex: FALSE_LT8_HEX, sizes: FALSE_LT8_SIZES },
    Fixture { name: "false_zero", hex: FALSE_ZERO_HEX, sizes: FALSE_ZERO_SIZES },
    Fixture { name: "false_ge8", hex: FALSE_GE8_HEX, sizes: FALSE_GE8_SIZES },
    Fixture { name: "truncated", hex: TRUNCATED_HEX, sizes: TRUNCATED_SIZES },
    Fixture { name: "pack_only", hex: PACK_ONLY_HEX, sizes: PACK_ONLY_SIZES },
    Fixture { name: "size_huge", hex: SIZE_HUGE_HEX, sizes: SIZE_HUGE_SIZES },
];

// ===========================================================================
// Harness
// ===========================================================================

fn unhex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

/// Deterministic LCG chunking (same constants as the image/audio oracles).
struct Lcg(u64);
impl Lcg {
    fn next_chunk(&mut self, max: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize % max.max(1)) + 1
    }
}

struct Harness {
    s: rustmpeg_codec_core::parser::AVCodecParserContext,
    avctx: AVCodecContext,
}

impl Harness {
    fn new() -> Self {
        let mut reg = ParserRegistry::new();
        reg.register(DnxucParser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_DNXUC).expect("dnxuc parser init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXUC;
        Self { s, avctx }
    }

    /// One `av_parser_parse2` call.
    fn call(&mut self, data: &[u8]) -> (i32, Option<Vec<u8>>) {
        let (index, pkt) =
            av_parser_parse2(&mut self.s, &mut self.avctx, data, 0, 0, 0).expect("dnxuc parse");
        (index, pkt.map(|p| p.data().to_vec()))
    }

    /// EOF flush: empty-buffer calls until no more packets.
    fn flush(&mut self, out: &mut Vec<Vec<u8>>) {
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000, "dnxuc flush stalled");
            let (consumed, pkt) = self.call(&[]);
            let done = pkt.is_none() && consumed == 0;
            if let Some(p) = pkt {
                out.push(p);
            }
            if done {
                break;
            }
        }
    }

    /// Drive the parser over `data` in `chunk`-byte pieces (0 = whole buffer)
    /// plus the EOF flush. Returns the frame sequence.
    fn run(data: &[u8], chunk: usize, random: bool) -> Vec<Vec<u8>> {
        let mut h = Self::new();
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut lcg = Lcg(0x5eed_1234_abcd_0001);
        while pos < data.len() {
            let remaining = data.len() - pos;
            let n = if random { lcg.next_chunk(9000) } else { chunk };
            let n = n.max(1).min(remaining);
            let slice = &data[pos..pos + n];
            let mut retries = 0;
            loop {
                let (consumed, pkt) = h.call(slice);
                if let Some(p) = pkt {
                    // C's av_parser_parse2 drops zero-sized packets, including
                    // the empty boundary frame emitted when a frame starts at
                    // offset 0.
                    if !p.is_empty() {
                        out.push(p);
                    }
                }
                if consumed > 0 {
                    assert!(
                        consumed as usize <= slice.len(),
                        "consumed {consumed} > {}",
                        slice.len()
                    );
                    pos += consumed as usize;
                    break;
                }
                // consumed == 0: the parser returned an empty frame (boundary
                // at offset 0) or buffered; retry the same slice.
                retries += 1;
                assert!(retries < 8, "dnxuc parser keeps consuming nothing");
            }
        }
        h.flush(&mut out);
        out
    }
}

// ===========================================================================
// Minimal OP-1a MXF writer (live ffprobe oracle)
// ===========================================================================

const KAG: usize = 512;
const BODY_KEY: [u8; 16] = [0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x03, 0x04, 0x00];
const FOOTER_KEY: [u8; 16] = [0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x04, 0x04, 0x00];
const OP1A: [u8; 16] = [0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x01, 0x09, 0x00];
const ESSENCE_UL: [u8; 16] = [0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x1e, 0x01, 0x00];
const ESSENCE_KEY: [u8; 16] = [0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01, 0x0c, 0x00];

/// MXF header partition (5632 bytes) captured from a real FFmpeg 9.1 OP-1a
/// mux, with the DNxHD codec/container ULs replaced by the DNxUC ones and
/// the index table segment replaced by a KLV fill. The footerPartition field
/// (offset 44) is patched at write time.
const MXF_HEADER_HEX: &str =
    "060e2b34020501010d010201010204008300006800010003000002000000000000000000000000000000000000000000002a22000000000000001200"\
    "000000000000000000000000000000000000000000000001060e2b34040101010d010201010109000000000100000010060e2b340401010d0d010301"\
    "021e0100060e2b3401010102030102100100000083000170000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "0000000000000000000000000000000000000000000000000000000000000000060e2b34020501010d0102010105010082071000000064000000123c"\
    "0a060e2b340101010101011502000000003b02060e2b340101010207020110020400003b05060e2b340101010203010201050000003b07060e2b3401"\
    "01010203010201040000003b06060e2b340101010206010104060400003b03060e2b340101010206010104020100003b09060e2b3401010105010202"\
    "03000000003b0a060e2b340101010501020210020100003b0b060e2b340101010501020210020200003c09060e2b340101010205200701010000003c"\
    "01060e2b340101010205200701020100003c02060e2b340101010205200701030100003c03060e2b340101010205200701040000003c04060e2b3401"\
    "01010205200701050100003c05060e2b340101010205200701070000003c06060e2b340101010207020110020300003c07060e2b3401010102052007"\
    "010a0000003c08060e2b340101010205200701060100001901060e2b340101010206010104050100001902060e2b3401010102060101040502000027"\
    "01060e2b340101010206010106010000003f07060e2b340101010401030404000000004401060e2b340101010101011510000000004405060e2b3401"\
    "01010207020110010300004404060e2b340101010207020110020500004402060e2b340101010101030302010000004403060e2b3401010102060101"\
    "04060500004701060e2b340101010206010104020300004801060e2b340101010201070101000000004804060e2b340101010201040103000000004b"\
    "01060e2b340101010205300405000000004b02060e2b340101010207020103010300004803060e2b340101010206010104020400000201060e2b3401"\
    "01010204070100000000000202060e2b340101010207020201010300001001060e2b340101010206010104060900001201060e2b3401010102070201"\
    "03010400001101060e2b340101010206010103010000001102060e2b340101010206010103020000001501060e2b3401010102070201030105000015"\
    "02060e2b340101010204040101020600001503060e2b340101010104040101050000003f01060e2b340101010406010104060b00003006060e2b3401"\
    "01010506010103050000003001060e2b340101010104060101000000003002060e2b340101010104060102000000003004060e2b3401010102060101"\
    "0401020000320c060e2b34010101010401030104000000320d060e2b340101010204010302050000003203060e2b3401010101040105020200000032"\
    "02060e2b340101010104010502010000003216060e2b340101010504010302080000003205060e2b340101010104010501080000003204060e2b3401"\
    "01010104010501070000003206060e2b340101010104010501090000003207060e2b3401010101040105010a0000003209060e2b3401010101040105"\
    "010c0000003208060e2b3401010101040105010b000000320a060e2b3401010101040105010d000000320b060e2b3401010101040105010e00000032"\
    "17060e2b34010101050401030207000000320e060e2b340101010104010101010000003210060e2b34010101020401020101010200321a060e2b3401"\
    "01010204010201010301003219060e2b340101010904010201010601003213060e2b340101010204180102000000003214060e2b3401010102041801"\
    "03000000003201060e2b340101010204010601000000003212060e2b340101010204010301060000003215060e2b3401010105040501130000000033"\
    "01060e2b3401010102040105030a0000003302060e2b340101010104010501050000003308060e2b340101010204010501100000003303060e2b3401"\
    "01010104010501060000003307060e2b340101010204180104000000003304060e2b340101010104010503030000003305060e2b3401010101040105"\
    "03040000003306060e2b340101010204010503050000003d02060e2b340101010404020301040000003d03060e2b340101010504020301010100003d"\
    "04060e2b340101010104020101030000003d07060e2b340101010504020101040000003d01060e2b340101010404020303040000003d06060e2b3401"\
    "01010204020402000000003f0b060e2b340101010505300406000000003f0c060e2b340101010507020103010a00003f0d060e2b3401010105070202"\
    "01010200003f05060e2b340101010404060201000000003f06060e2b340101010401030405000000003f08060e2b340101010404040401010000003f"\
    "09060e2b340101010504040401060000003f0a060e2b340101010504040402050000008000060e2b340101010504010602010b00008003060e2b3401"\
    "01010504010602010500008004060e2b340101010504010602010600008006060e2b340101010504010602010800008007060e2b3401010105040106"\
    "02010a00008008060e2b340101010504010602010900003d09060e2b340101010504020303050000003d0a060e2b3401010105040203020100000006"\
    "0e2b34010101020301021001000000830000c90000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "00000000000000000000000000000000000000000000000000000000000000000000000000000000060e2b34025301010d01010101012f00819a3c0a"\
    "0010adab44242f254dc792ff000b000000003b02000800000000000000003b05000201033b070004000000013b0600180000000100000010adab4424"\
    "2f254dc792ff000c000000003b030010adab44242f254dc792ff000d000000003b090010060e2b34040101010d010201010109003b0a001800000001"\
    "00000010060e2b340401010d0d010301021e01003b0b00080000000000000000060e2b34025301010d0101010101300081ca3c0a0010adab44242f25"\
    "4dc792ff000c000000003c090010adab44242f254dc792ff000c000000013c01000e00460046006d00700065006700003c020016004f005000310061"\
    "0020004d007500780065007200003c03000a003f00100064000000003c04001400360033002e00310036002e00310030003000003c08001e004c0061"\
    "0076006600200028006d0069006e0067007700330032002900003c050010adab44242f254dc792ff29bd000c00023c06000800000000000000003c07"\
    "000a003f0010006400000000060e2b34025301010d010101010118005c3c0a0010adab44242f254dc792ff000d000000001901002800000002000000"\
    "10adab44242f254dc792ff000100000000adab44242f254dc792ff000200000001190200180000000100000010adab44242f254dc792ff0010000000"\
    "00060e2b34025301010d010101010136007c3c0a0010adab44242f254dc792ff00010000000044010020060a2b340101010501010d00138ae2265294"\
    "7134878ae2260052947134878a00440500080000000000000000440400080000000000000000440300280000000200000010adab44242f254dc792ff"\
    "000900000000adab44242f254dc792ff000900000001060e2b34025301010d01010101013b00503c0a0010adab44242f254dc792ff00090000000048"\
    "0100040000000148040004000000004b01000800000019000000014b020008000000000000000048030010adab44242f254dc792ff00060000000006"\
    "0e2b34025301010d01010101010f00503c0a0010adab44242f254dc792ff00060000000002010010060e2b3404010101010302010100000002020008"\
    "0000000000000003100100180000000100000010adab44242f254dc792ff000400000000060e2b34025301010d010101010114004b3c0a0010adab44"\
    "242f254dc792ff00040000000002010010060e2b34040101010103020101000000020200080000000000000003150100080000000000000000150200"\
    "0200191503000100060e2b34025301010d01010101013b00503c0a0010adab44242f254dc792ff000900000001480100040000000248040004000000"\
    "004b01000800000019000000014b020008000000000000000048030010adab44242f254dc792ff000600000001060e2b34025301010d01010101010f"\
    "00503c0a0010adab44242f254dc792ff00060000000102010010060e2b34040101010103020201000000020200080000000000000003100100180000"\
    "000100000010adab44242f254dc792ff000300000001060e2b34025301010d010101010111006c3c0a0010adab44242f254dc792ff00030000000102"\
    "010010060e2b3404010101010302020100000002020008000000000000000312010008000000000000000011010020060a2b340101010501010d0013"\
    "8ae22652947134878ae2260052947134878a011102000400000002060e2b34025301010d0101010101370081903c0a0010adab44242f254dc792ff00"\
    "020000000144010020060a2b340101010501010d00138ae22652947134878ae2260052947134878a0144050008000000000000000044040008000000"\
    "0000000000440300280000000200000010adab44242f254dc792ff000900000002adab44242f254dc792ff00090000000347010010adab44242f254d"\
    "c792ff000e00000000060e2b34025301010d01010101013b00503c0a0010adab44242f254dc792ff0009000000024801000400000001480400040000"\
    "00004b01000800000019000000014b020008000000000000000048030010adab44242f254dc792ff000600000002060e2b34025301010d0101010101"\
    "0f00503c0a0010adab44242f254dc792ff00060000000202010010060e2b340401010101030201010000000202000800000000000000031001001800"\
    "00000100000010adab44242f254dc792ff000400000002060e2b34025301010d010101010114004b3c0a0010adab44242f254dc792ff000400000002"\
    "02010010060e2b340401010101030201010000000202000800000000000000031501000800000000000000001502000200191503000100060e2b3402"\
    "5301010d01010101013b00503c0a0010adab44242f254dc792ff00090000000348010004000000024804000415010c004b0100080000001900000001"\
    "4b020008000000000000000048030010adab44242f254dc792ff000600000003060e2b34025301010d01010101010f00503c0a0010adab44242f254d"\
    "c792ff00060000000302010010060e2b34040101010103020201000000020200080000000000000003100100180000000100000010adab44242f254d"\
    "c792ff000300000003060e2b34025301010d010101010111006c3c0a0010adab44242f254dc792ff00030000000302010010060e2b34040101010103"\
    "020201000000020200080000000000000003120100080000000000000000110100200000000000000000000000000000000000000000000000000000"\
    "0000000000001102000400000000060e2b34025301010d01010101012800830001003c0a0010adab44242f254dc792ff000e00000000300600040000"\
    "000230010008000000190000000130040010060e2b340401010d0d010301021e01003203000400000780320200040000043832050004000007803204"\
    "0004000004383206000400000000320700040000000032090004000007803208000400000438320a000400000000320b000400000000330100040000"\
    "000a330200040000000233080004000000013303000100330700020000330400040000004033050004000003ac3306000400000381320c000100320d"\
    "001000000002000000040000002a00000000320e0008000000100000000932010010060e2b340401010d0401020203070100060e2b34025301010d01"\
    "010101012300483c0a0010adab44242f254dc792ff00100000000027010020060a2b340101010501010d00138ae22652947134878ae2260052947134"\
    "878a013f070004000000013f06000400000002060e2b34010101020301021001000000830000a1000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "0000000000000000000000000000000000000000060e2b340101010203010210010000008300006d0000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "0000000000000000000000000000000000000000000000000000000000060e2b340101010203010210010000008300016b0000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"\
    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";

fn ber_length(n: usize) -> Vec<u8> {
    if n < 0x80 {
        vec![n as u8]
    } else if n < 0x100_0000 {
        let mut v = vec![0x83];
        v.extend_from_slice(&(n as u32).to_be_bytes()[1..]);
        v
    } else {
        let mut v = vec![0x88];
        v.extend_from_slice(&(n as u64).to_be_bytes());
        v
    }
}

fn mxf_partition(key: &[u8; 16], this: u64, prev: u64, footer: u64, body_sid: u32) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&1u16.to_be_bytes()); // majorVersion
    v.extend_from_slice(&3u16.to_be_bytes()); // minorVersion
    v.extend_from_slice(&(KAG as u32).to_be_bytes()); // KAGSize
    v.extend_from_slice(&this.to_be_bytes());
    v.extend_from_slice(&prev.to_be_bytes());
    v.extend_from_slice(&footer.to_be_bytes());
    v.extend_from_slice(&0u64.to_be_bytes()); // headerByteCount
    v.extend_from_slice(&0u64.to_be_bytes()); // indexByteCount
    v.extend_from_slice(&0u32.to_be_bytes()); // indexSID
    v.extend_from_slice(&0u64.to_be_bytes()); // bodyOffset
    v.extend_from_slice(&body_sid.to_be_bytes());
    v.extend_from_slice(&OP1A);
    v.extend_from_slice(&1u32.to_be_bytes()); // essence container count
    v.extend_from_slice(&0u32.to_be_bytes()); // essence container index
    v.extend_from_slice(&ESSENCE_UL);
    assert_eq!(v.len(), 104);
    let mut out = key.to_vec();
    out.extend_from_slice(&ber_length(v.len()));
    out.extend_from_slice(&v);
    out
}

/// Wrap a raw DNxUC elementary stream in a minimal OP-1a MXF.
fn make_mxf(raw: &[u8]) -> Vec<u8> {
    let mut hdr = unhex(MXF_HEADER_HEX);
    let body_off = hdr.len();
    // Split the raw stream into frames (the same scan the parser does).
    let mut frames: Vec<&[u8]> = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= raw.len() {
        let size = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        if &raw[pos + 4..pos + 8] != b"pack" || size < 8 || pos + size > raw.len() {
            break;
        }
        frames.push(&raw[pos..pos + size]);
        pos += size;
    }
    if pos < raw.len() {
        frames.push(&raw[pos..]);
    }
    let mut body = Vec::new();
    for f in &frames {
        body.extend_from_slice(&ESSENCE_KEY);
        body.extend_from_slice(&ber_length(f.len()));
        body.extend_from_slice(f);
    }
    let mut bp = mxf_partition(&BODY_KEY, body_off as u64, 0, 0, 1);
    let body_start = body_off + bp.len();
    let pad = (KAG - (body_start + body.len()) % KAG) % KAG;
    body.extend_from_slice(&vec![0u8; pad]);
    let footer_off = (body_start + body.len()) as u64;
    bp[44..52].copy_from_slice(&footer_off.to_be_bytes());
    hdr[44..52].copy_from_slice(&footer_off.to_be_bytes());
    let foot = mxf_partition(&FOOTER_KEY, footer_off, body_off as u64, footer_off, 0);
    let mut out = hdr;
    out.extend_from_slice(&bp);
    out.extend_from_slice(&body);
    out.extend_from_slice(&foot);
    out
}

// ===========================================================================
// Real ffprobe / ffmpeg 9.1
// ===========================================================================

fn version_output(bin: &Path) -> Option<String> {
    Command::new(bin)
        .arg("-version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// True when a `-version` transcript belongs to the workspace's own CLI
/// rather than a real FFmpeg build.
fn is_rustmpeg(version: &str) -> bool {
    version.to_ascii_lowercase().contains("rustmpeg")
}

/// Walk `PATH` for `name` (e.g. `ffprobe`), skipping `target/` directories
/// and any binary whose `-version` mentions `rustmpeg`.
fn system_oracle(name: &str) -> Option<(PathBuf, String)> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe.as_str());
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            continue;
        }
        if let Some(v) = version_output(&cand) {
            if !is_rustmpeg(&v) {
                return Some((cand, v));
            }
        }
    }
    None
}

/// Run the live ffprobe 9.1 oracle on `data` wrapped in MXF. Returns the
/// `(size, key)` packet sequence, or `None` when no 9.1 ffprobe is on PATH.
fn live_ffprobe(data: &[u8], name: &str) -> Option<Vec<(usize, bool)>> {
    let (ffprobe, version) = system_oracle("ffprobe")?;
    if !version.contains("9.1") {
        eprintln!("dnxuc oracle: ffprobe is not 9.1 ({version}), skipping live check");
        return None;
    }
    let mxf = make_mxf(data);
    let path = std::env::temp_dir().join(format!(
        "rustmpeg_dnxuc_oracle_{name}_{}.mxf",
        std::process::id()
    ));
    if std::fs::write(&path, &mxf).is_err() {
        eprintln!("dnxuc oracle: cannot write {}", path.display());
        return None;
    }
    let out = Command::new(&ffprobe)
        .args([
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "mxf",
            "-show_packets",
            "-show_entries",
            "packet=size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            eprintln!("dnxuc oracle: ffprobe failed: {e}");
            return None;
        }
    };
    let mut pk = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let line = line.trim();
        let Some((size, rest)) = line.split_once(',') else { continue };
        let Some((_pos, flags)) = rest.split_once(',') else { continue };
        let Ok(size) = size.parse::<usize>() else { continue };
        pk.push((size, flags.starts_with('K')));
    }
    Some(pk)
}

// ===========================================================================
// Tests
// ===========================================================================

/// Every fixture, every chunk size: the frame sequence is chunk-invariant,
/// matches the embedded C-reference oracle, and the frames tile the input
/// byte-for-byte.
#[test]
fn fixtures_match_embedded_oracle() {
    for fx in FIXTURES {
        let data = unhex(fx.hex);
        let total: usize = fx.sizes.iter().sum();
        assert_eq!(
            total,
            data.len(),
            "{}: oracle sizes do not cover the stream",
            fx.name
        );
        for &chunk in &[0usize, 1, 2, 3, 7, 8, 9, 64, 100, 512, 4096, 65536] {
            for &random in &[false, true] {
                let got = Harness::run(&data, chunk, random);
                let got_sizes: Vec<usize> = got.iter().map(|f| f.len()).collect();
                assert_eq!(
                    got_sizes, fx.sizes,
                    "{}: frame sizes mismatch (chunk={chunk}, random={random})",
                    fx.name
                );
                let mut off = 0usize;
                for (i, f) in got.iter().enumerate() {
                    let n = fx.sizes[i];
                    assert_eq!(f.len(), n, "{}: frame {i} size", fx.name);
                    assert_eq!(
                        f.as_slice(),
                        &data[off..off + n],
                        "{}: frame {i} bytes",
                        fx.name
                    );
                    off += n;
                }
                assert_eq!(off, data.len(), "{}: all bytes accounted for", fx.name);
            }
        }
        println!(
            "{}: {} frames chunk-invariant, {} bytes",
            fx.name,
            fx.sizes.len(),
            data.len()
        );
    }
}

/// Programmatically generated fixtures: a large frame, random bytes and
/// random bytes containing a `pack` magic.
fn gen_fixtures() -> Vec<(String, Vec<u8>, Vec<usize>)> {
    let mut out = Vec::new();
    // large frame: 4 * 256 payload bytes
    let mut big = Vec::new();
    big.extend_from_slice(&(8u32 + 1024).to_le_bytes());
    big.extend_from_slice(b"pack");
    for i in 0..4 {
        big.extend_from_slice(&(0..256u32).map(|x| x as u8).collect::<Vec<_>>());
        let _ = i;
    }
    out.push(("big".to_string(), big.clone(), vec![big.len()]));
    // deterministic LCG random bytes
    let mut lcg = Lcg(0x1234_5678_9abc_def0);
    let mut rand = Vec::new();
    for _ in 0..500 {
        lcg.0 = lcg.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rand.push((lcg.0 >> 33) as u8);
    }
    out.push(("random".to_string(), rand.clone(), vec![rand.len()]));
    // random bytes + pack magic + random bytes
    let mut rp = Vec::new();
    let mut lcg = Lcg(0xdead_beef_cafe_1234);
    for _ in 0..200 {
        lcg.0 = lcg.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rp.push((lcg.0 >> 33) as u8);
    }
    rp.extend_from_slice(b"pack");
    for _ in 0..100 {
        lcg.0 = lcg.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rp.push((lcg.0 >> 33) as u8);
    }
    out.push(("random_pack".to_string(), rp.clone(), vec![196, 108]));
    out
}

#[test]
fn generated_fixtures_match_embedded_oracle() {
    for (name, data, sizes) in gen_fixtures() {
        let total: usize = sizes.iter().sum();
        assert_eq!(total, data.len(), "{name}: oracle sizes do not cover the stream");
        for &chunk in &[0usize, 1, 3, 7, 64, 512, 4096] {
            for &random in &[false, true] {
                let got = Harness::run(&data, chunk, random);
                let got_sizes: Vec<usize> = got.iter().map(|f| f.len()).collect();
                assert_eq!(got_sizes, sizes, "{name}: frame sizes (chunk={chunk}, random={random})");
                let mut off = 0usize;
                for (i, f) in got.iter().enumerate() {
                    let n = sizes[i];
                    assert_eq!(f.as_slice(), &data[off..off + n], "{name}: frame {i} bytes");
                    off += n;
                }
            }
        }
        println!("{name}: {} frames chunk-invariant, {} bytes", sizes.len(), data.len());
    }
}

/// Live differential against the real FFmpeg 9.1 ffprobe (walk PATH, skip
/// rustmpeg binaries). Skipped when no 9.1 ffprobe is available.
#[test]
fn fixtures_match_live_ffprobe() {
    let (_ffprobe, version) = match system_oracle("ffprobe") {
        Some(v) => v,
        None => {
            eprintln!("dnxuc oracle: no ffprobe on PATH, skipping live differential");
            return;
        }
    };
    if !version.contains("9.1") {
        eprintln!("dnxuc oracle: ffprobe is not 9.1 ({version}), skipping live differential");
        return;
    }
    eprintln!("dnxuc oracle: ffprobe {}", version.lines().next().unwrap_or(""));
    for fx in FIXTURES {
        let data = unhex(fx.hex);
        let Some(want) = live_ffprobe(&data, fx.name) else { continue };
        let want_sizes: Vec<usize> = want.iter().map(|p| p.0).collect();
        let want_keys: Vec<bool> = want.iter().map(|p| p.1).collect();
        let got = Harness::run(&data, 0, false);
        let got_sizes: Vec<usize> = got.iter().map(|f| f.len()).collect();
        assert_eq!(want_sizes, fx.sizes, "{}: live ffprobe sizes vs embedded", fx.name);
        assert_eq!(got_sizes, want_sizes, "{}: live ffprobe packet sizes", fx.name);
        // The MXF demuxer marks every packet key; the parser's pict_type is
        // AV_PICTURE_TYPE_NONE, so demux.c's key fallback keeps the flag.
        assert!(
            want_keys.iter().all(|k| *k),
            "{}: live ffprobe key flags {:?}",
            fx.name,
            want_keys
        );
        println!(
            "{}: live ffprobe 9.1 match ({} packets)",
            fx.name,
            want.len()
        );
    }
}

// ===========================================================================
// Known-answer unit tests
// ===========================================================================

#[test]
fn descriptor_and_codec_id() {
    let d = DnxucParser::descriptor();
    assert_eq!(d.name, "dnxuc");
    assert!(d.handles(AV_CODEC_ID_DNXUC));
    assert!(!d.handles(rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD));
    let p = DnxucParser::new();
    assert_eq!(p.codec_id(), AV_CODEC_ID_DNXUC);
    assert_eq!(p.parse_context().pc.index, 0);
    assert_eq!(p.parse_context().pc.state64, 0);
    assert_eq!(p.parse_context().remaining, 0);
}

#[test]
fn constants() {
    assert_eq!(PACK_TAG, 0x7061_636B);
    assert_eq!(PACK_TAG, u32::from_be_bytes(*b"pack"));
    assert_eq!(MIN_FRAME_SIZE, 8);
    assert_eq!(picture_type::NONE, 0);
}

/// `state64` holds the last 8 input bytes in MSB order: the 4-byte LE size
/// followed by the ASCII `pack` magic.
#[test]
fn state64_msb_order() {
    let mut s = rustmpeg_codec_core::parser::AVCodecParserContext::new(DnxucParser::descriptor());
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_DNXUC;
    let mut ipc = DNxUcParseContext::new();
    let f = unhex(ONE_HEX);
    let (next, frame) = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &f[..8]);
    assert_eq!(next, 0);
    assert_eq!(frame, Some(Vec::new()));
    assert_eq!(ipc.pc.state64, 0x0D00_0000_7061_636B);
    assert_eq!(ipc.remaining, 13);
    assert_eq!(ipc.pc.index, 0);
}

/// A `pack` magic split across calls is still found: the frame start lies in
/// the previous buffer (`next < 0`), so `remaining = size - (7 - i)`.
#[test]
fn state64_carry_across_calls() {
    let mut s = rustmpeg_codec_core::parser::AVCodecParserContext::new(DnxucParser::descriptor());
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_DNXUC;
    let mut ipc = DNxUcParseContext::new();
    let f = unhex(ONE_HEX);
    let (index, pkt) = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &f[..7]);
    assert_eq!(index, 7);
    assert!(pkt.is_none());
    assert_eq!(ipc.pc.index, 7);
    let (index, pkt) = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &f[7..8]);
    assert_eq!(index, -7);
    assert_eq!(pkt, Some(Vec::new()));
    assert_eq!(ipc.remaining, 6);
    assert_eq!(ipc.pc.index, 0);
}

/// `PARSER_FLAG_COMPLETE_FRAMES` passes every input chunk through verbatim.
#[test]
fn complete_frames_flag() {
    let mut reg = ParserRegistry::new();
    reg.register(DnxucParser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXUC).unwrap();
    s.flags |= rustmpeg_codec_core::parser::PARSER_FLAG_COMPLETE_FRAMES;
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_DNXUC;
    let a = [0x01, 0x02, 0x03];
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &a, 0, 0, 0).unwrap();
    assert_eq!(index, 3);
    assert_eq!(pkt.unwrap().data(), &a[..]);
    assert_eq!(s.pict_type, picture_type::NONE);
}

/// `pict_type` is reset to `AV_PICTURE_TYPE_NONE` on every call.
#[test]
fn pict_type_reset_every_call() {
    let mut reg = ParserRegistry::new();
    reg.register(DnxucParser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXUC).unwrap();
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_DNXUC;
    s.pict_type = picture_type::I;
    let f = unhex(ONE_HEX);
    let _ = av_parser_parse2(&mut s, &mut avctx, &f, 0, 0, 0).unwrap();
    assert_eq!(s.pict_type, picture_type::NONE);
}

/// The MXF writer produces a file the real ffprobe 9.1 accepts (smoke test
/// for the live oracle machinery; skipped without ffprobe).
#[test]
fn mxf_writer_smoke() {
    let data = unhex(TWO_HEX);
    let mxf = make_mxf(&data);
    assert!(mxf.len() > 5632);
    assert_eq!(&mxf[..16], &unhex(MXF_HEADER_HEX)[..16]);
    if system_oracle("ffprobe").is_none() {
        eprintln!("dnxuc oracle: no ffprobe on PATH, skipping MXF smoke");
        return;
    }
    let pk = live_ffprobe(&data, "smoke").expect("ffprobe run");
    assert_eq!(pk.iter().map(|p| p.0).collect::<Vec<_>>(), vec![12usize, 14]);
}
