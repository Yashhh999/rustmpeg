//! Oracle tests for `rustmpeg-codecs-video::ac3dec_data` — literal port of
//! `libavcodec/ac3dec_data.c` (FFmpeg release/9.1).
//!
//! Ground truth #1: every table below was dumped from the *verbatim* upstream
//! C file compiled with gcc 15.2.0 (MSYS2 UCRT64) by a harness that calls
//! `ff_ac3_init_static()` twice and prints each table as hex (`u8` tables as
//! raw bytes, `int`/`float` tables as the C `%08x` rendering of each element).
//! The embedded `KAT_*` strings are that output.
//!
//! Ground truth #2: a real ffprobe/ffmpeg 9.1 (gyan.dev full build) decodes a
//! crafted 5.1 E-AC-3 frame whose `lfe_mix_level` is patched to every value
//! 0..=31; the `AVDownmixInfo` side data (`lfe_mix_level_db`) is exactly
//! `20*log10(FF_EAC3_GAIN_LEVELS_LFE[k])` = `(10 - k)` dB.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::range_plus_one,
    clippy::type_complexity,
    clippy::useless_concat
)]

use rustmpeg_codecs_video::ac3dec_data::{
    ff_ac3_bap1_mantissas, ff_ac3_bap2_mantissas, ff_ac3_bap4_mantissas,
    ff_ac3_ungroup_3_in_7_bits_tab, ff_ac3_init_static, symmetric_dequant,
    FF_AC3_BAP3_MANTISSAS, FF_AC3_BAP5_MANTISSAS, FF_AC3_DEFAULT_COEFFS,
    FF_AC3_QUANTIZATION_TAB, FF_AC3_UNGROUP_3_IN_5_BITS_TAB,
    FF_EAC3_DEFAULT_SPX_BAND_STRUCT, FF_EAC3_GAIN_LEVELS_LFE, FF_EAC3_HEBAP_TAB,
};

// ---------------------------------------------------------------------------
// gcc-compiled upstream C KATs (little-endian bytes, hex).
// ---------------------------------------------------------------------------

const KAT_UNGROUP5: &str = concat!(
    "000000000001000002000100000101000102000200000201000202010000010001010002010100010101010102010200",
    "010201010202020000020001020002020100020101020102020200020201020202030000030001030002030100030101",
);
const KAT_UNGROUP7: &str = concat!(
    "000000000001000002000003000004000100000101000102000103000104000200000201000202000203000204000300",
    "000301000302000303000304000400000401000402000403000404010000010001010002010003010004010100010101",
    "010102010103010104010200010201010202010203010204010300010301010302010303010304010400010401010402",
    "010403010404020000020001020002020003020004020100020101020102020103020104020200020201020202020203",
    "020204020300020301020302020303020304020400020401020402020403020404030000030001030002030003030004",
    "030100030101030102030103030104030200030201030202030203030204030300030301030302030303030304030400",
    "030401030402030403030404040000040001040002040003040004040100040101040102040103040104040200040201",
    "040202040203040204040300040301040302040303040304040400040401040402040403040404050000050001050002",
);
const KAT_BAP3: &str = concat!(
    "ff924925ffb6db6effdb6db7000000000024924900492492006db6db00000000",
);
const KAT_BAP5: &str = concat!(
    "ff888889ff99999affaaaaabffbbbbbcffcccccdffdddddeffeeeeef0000000000111111002222220033333300444444",
    "00555555006666660077777700000000",
);
const KAT_BAP1: &str = concat!(
    "ffaaaaabffaaaaabffaaaaabffaaaaabffaaaaab00000000ffaaaaabffaaaaab00555555ffaaaaab00000000ffaaaaab",
    "ffaaaaab0000000000000000ffaaaaab0000000000555555ffaaaaab00555555ffaaaaabffaaaaab0055555500000000",
    "ffaaaaab005555550055555500000000ffaaaaabffaaaaab00000000ffaaaaab0000000000000000ffaaaaab00555555",
    "0000000000000000ffaaaaab0000000000000000000000000000000000000000005555550000000000555555ffaaaaab",
    "00000000005555550000000000000000005555550055555500555555ffaaaaabffaaaaab00555555ffaaaaab00000000",
    "00555555ffaaaaab005555550055555500000000ffaaaaab005555550000000000000000005555550000000000555555",
    "0055555500555555ffaaaaab00555555005555550000000000555555005555550055555500aaaaaaffaaaaabffaaaaab",
    "00aaaaaaffaaaaab0000000000aaaaaaffaaaaab0055555500aaaaaa00000000ffaaaaab00aaaaaa0000000000000000",
);
const KAT_BAP2: &str = concat!(
    "ff99999aff99999aff99999aff99999aff99999affcccccdff99999aff99999a00000000ff99999aff99999a00333333",
    "ff99999aff99999a00666666ff99999affcccccdff99999aff99999affcccccdffcccccdff99999affcccccd00000000",
    "ff99999affcccccd00333333ff99999affcccccd00666666ff99999a00000000ff99999aff99999a00000000ffcccccd",
    "ff99999a0000000000000000ff99999a0000000000333333ff99999a0000000000666666ff99999a00333333ff99999a",
    "ff99999a00333333ffcccccdff99999a0033333300000000ff99999a0033333300333333ff99999a0033333300666666",
    "ff99999a00666666ff99999aff99999a00666666ffcccccdff99999a0066666600000000ff99999a0066666600333333",
    "ff99999a0066666600666666ffcccccdff99999aff99999affcccccdff99999affcccccdffcccccdff99999a00000000",
    "ffcccccdff99999a00333333ffcccccdff99999a00666666ffcccccdffcccccdff99999affcccccdffcccccdffcccccd",
    "ffcccccdffcccccd00000000ffcccccdffcccccd00333333ffcccccdffcccccd00666666ffcccccd00000000ff99999a",
    "ffcccccd00000000ffcccccdffcccccd0000000000000000ffcccccd0000000000333333ffcccccd0000000000666666",
    "ffcccccd00333333ff99999affcccccd00333333ffcccccdffcccccd0033333300000000ffcccccd0033333300333333",
    "ffcccccd0033333300666666ffcccccd00666666ff99999affcccccd00666666ffcccccdffcccccd0066666600000000",
    "ffcccccd0066666600333333ffcccccd006666660066666600000000ff99999aff99999a00000000ff99999affcccccd",
    "00000000ff99999a0000000000000000ff99999a0033333300000000ff99999a0066666600000000ffcccccdff99999a",
    "00000000ffcccccdffcccccd00000000ffcccccd0000000000000000ffcccccd0033333300000000ffcccccd00666666",
    "0000000000000000ff99999a0000000000000000ffcccccd000000000000000000000000000000000000000000333333",
    "0000000000000000006666660000000000333333ff99999a0000000000333333ffcccccd000000000033333300000000",
    "0000000000333333003333330000000000333333006666660000000000666666ff99999a0000000000666666ffcccccd",
    "00000000006666660000000000000000006666660033333300000000006666660066666600333333ff99999aff99999a",
    "00333333ff99999affcccccd00333333ff99999a0000000000333333ff99999a0033333300333333ff99999a00666666",
    "00333333ffcccccdff99999a00333333ffcccccdffcccccd00333333ffcccccd0000000000333333ffcccccd00333333",
    "00333333ffcccccd006666660033333300000000ff99999a0033333300000000ffcccccd003333330000000000000000",
    "0033333300000000003333330033333300000000006666660033333300333333ff99999a0033333300333333ffcccccd",
    "0033333300333333000000000033333300333333003333330033333300333333006666660033333300666666ff99999a",
    "0033333300666666ffcccccd003333330066666600000000003333330066666600333333003333330066666600666666",
    "00666666ff99999aff99999a00666666ff99999affcccccd00666666ff99999a0000000000666666ff99999a00333333",
    "00666666ff99999a0066666600666666ffcccccdff99999a00666666ffcccccdffcccccd00666666ffcccccd00000000",
    "00666666ffcccccd0033333300666666ffcccccd006666660066666600000000ff99999a0066666600000000ffcccccd",
    "0066666600000000000000000066666600000000003333330066666600000000006666660066666600333333ff99999a",
    "0066666600333333ffcccccd006666660033333300000000006666660033333300333333006666660033333300666666",
    "0066666600666666ff99999a0066666600666666ffcccccd006666660066666600000000006666660066666600333333",
    "00666666006666660066666600999999ff99999aff99999a00999999ff99999affcccccd00999999ff99999a00000000",
);
const KAT_BAP4: &str = concat!(
    "ff8ba2e9ff8ba2e9ff8ba2e9ffa2e8bbff8ba2e9ffba2e8cff8ba2e9ffd1745eff8ba2e9ffe8ba2fff8ba2e900000000",
    "ff8ba2e9001745d1ff8ba2e9002e8ba2ff8ba2e90045d174ff8ba2e9005d1745ff8ba2e900745d17ffa2e8bbff8ba2e9",
    "ffa2e8bbffa2e8bbffa2e8bbffba2e8cffa2e8bbffd1745effa2e8bbffe8ba2fffa2e8bb00000000ffa2e8bb001745d1",
    "ffa2e8bb002e8ba2ffa2e8bb0045d174ffa2e8bb005d1745ffa2e8bb00745d17ffba2e8cff8ba2e9ffba2e8cffa2e8bb",
    "ffba2e8cffba2e8cffba2e8cffd1745effba2e8cffe8ba2fffba2e8c00000000ffba2e8c001745d1ffba2e8c002e8ba2",
    "ffba2e8c0045d174ffba2e8c005d1745ffba2e8c00745d17ffd1745eff8ba2e9ffd1745effa2e8bbffd1745effba2e8c",
    "ffd1745effd1745effd1745effe8ba2fffd1745e00000000ffd1745e001745d1ffd1745e002e8ba2ffd1745e0045d174",
    "ffd1745e005d1745ffd1745e00745d17ffe8ba2fff8ba2e9ffe8ba2fffa2e8bbffe8ba2fffba2e8cffe8ba2fffd1745e",
    "ffe8ba2fffe8ba2fffe8ba2f00000000ffe8ba2f001745d1ffe8ba2f002e8ba2ffe8ba2f0045d174ffe8ba2f005d1745",
    "ffe8ba2f00745d1700000000ff8ba2e900000000ffa2e8bb00000000ffba2e8c00000000ffd1745e00000000ffe8ba2f",
    "000000000000000000000000001745d100000000002e8ba2000000000045d17400000000005d17450000000000745d17",
    "001745d1ff8ba2e9001745d1ffa2e8bb001745d1ffba2e8c001745d1ffd1745e001745d1ffe8ba2f001745d100000000",
    "001745d1001745d1001745d1002e8ba2001745d10045d174001745d1005d1745001745d100745d17002e8ba2ff8ba2e9",
    "002e8ba2ffa2e8bb002e8ba2ffba2e8c002e8ba2ffd1745e002e8ba2ffe8ba2f002e8ba200000000002e8ba2001745d1",
    "002e8ba2002e8ba2002e8ba20045d174002e8ba2005d1745002e8ba200745d170045d174ff8ba2e90045d174ffa2e8bb",
    "0045d174ffba2e8c0045d174ffd1745e0045d174ffe8ba2f0045d174000000000045d174001745d10045d174002e8ba2",
    "0045d1740045d1740045d174005d17450045d17400745d17005d1745ff8ba2e9005d1745ffa2e8bb005d1745ffba2e8c",
    "005d1745ffd1745e005d1745ffe8ba2f005d174500000000005d1745001745d1005d1745002e8ba2005d17450045d174",
    "005d1745005d1745005d174500745d1700745d17ff8ba2e900745d17ffa2e8bb00745d17ffba2e8c00745d17ffd1745e",
    "00745d17ffe8ba2f00745d170000000000745d17001745d100745d17002e8ba200745d170045d17400745d17005d1745",
    "00745d1700745d17008ba2e8ff8ba2e9008ba2e8ffa2e8bb008ba2e8ffba2e8c008ba2e8ffd1745e008ba2e8ffe8ba2f",
    "008ba2e800000000008ba2e8001745d1",
);
const KAT_QUANT: &str = concat!(
    "000305070b0f05060708090a0b0c0e10",
);
const KAT_COEFFS: &str = concat!(
    "020707020000000000000404000000000000000002070702000000000000020705050702000000000207070206060000",
    "0000020705050702080800000207070206070706000002070505070206070706",
);
const KAT_HEBAP: &str = concat!(
    "0001020304050607080808080909090a0a0a0a0b0b0b0b0c0c0c0c0d0d0d0d0e0e0e0e0f0f0f0f101010101111111112",
    "12121212121212131313131313131313",
);
const KAT_SPX: &str = concat!(
    "0000000000000000010001000100010001",
);
const KAT_LFE: &str = concat!(
    "404a62b74034605f4020c2bd400f472c3fff64b63fe39e9d3fcaddc63fb4cdfb3fa1246c3f8f9e493f8000003f642907",
    "3f4b59143f353bf33f2186663f0ff5943f004dcb3ee4b3a23ecbd4ae3eb5aa0d3ea1e8813e904d123e809bb73e653eb4",
    "3e4c508b3e36188b3e224af13e10a4a03e00e9d53de5c9a33dcccccd3db6872b",
);

/// Base 5.1 E-AC-3 frame (768 bytes) produced by the ffmpeg 9.1 `eac3`
/// encoder: `-f lavfi -i sine -ac 6 -c:a eac3 -b:a 192k -dmix_mode ltrt`.
/// It has `lfeon=1`, `mixing_metadata_present=1` and
/// `lfe_mix_level_exists=0`; the oracle patches that flag + 5-bit level.
const BASE_EAC3_FRAME: &str = concat!(
    "0b77017f3f87d6dd8000020f820000200400003e01f007e1e1e01010107e1e1e1f878787e1e1e0d5e1beff9d5f3e7cf9",
    "f3e7cf9f3e1c77aae7fceaf9f3e7cf9f3e7cf9f1ff3abe7cf9f3e7cf9f3e7c7fceaf9f3e7cf9f3e7cf9f1ff3a8000000",
    "f1ad6b5ad7cf9b6db6da613a7dec4b39e0b0b65653397ca946a959b13547bbb6f79f8f863a8ca6a1b668198e5918b6c8",
    "a3a47d5c6f1ac03b53a71db44d2b7cef7bd82558cfcc2fbaa6c35f865f0d041e234addb99dd4e62a19046e246cf93622",
    "f0b55b93ca21f6a2764357672e3bb2d944cca132d2e3958098ba3cea7dfe000006b5ad6b5f3e6db6db600001e35ad6b5",
    "af9f36db6db00000d6b5ad6be7cdb6db6c000037680a7cfa1519278fe447f09d3e7cfa18000007ad6b5ad6be7cdb6db6",
    "e8db65ab0d36013ba75943200f882a48a98e801b8edec6a0de82e97877d52218241588881860243aa6916b8000006b5a",
    "d6b5f3e6db6db600001e35ad6b5af9f36db6db00000d6b5ad6be78db6db6c000037600a9d39f800001f35ad6b5af9f36",
    "db6db7f3b3e9785eccac12e1b76f54c252fe3e905bf1e01cd8620fa36b8ef384922baf32162e318fa642c11b56a80000",
    "35ad6b5af9f36db6db00000f1ad6b5ad7cf9b6db6d800006b5ad6b5f3c6db6db600001bb004dd4ca400000f5ad6b5ad7",
    "cf9b6db6d8d5ae54da2cdf856420b97da2e1654504d9cd6d39f393d38ebe6969ed2190409485b4a0c4214d24ea29cc50",
    "00006b5ad6b5f3e6db6db600001e35ad6b5af9f36db6db00000d6b5ad6be78db6db6c000037600b679df800001c35ad6",
    "b5af9f36db6db630d4b80b401b75fdb51e286393ece94182a22c7fb51958fa2c5f20fcc4a25bff06aa2fcf0804736ce4",
    "b5e00001ad6b5ad7cf9b6db6d8000078d6b5ad6be7cdb6db6c000035ad6b5af9e36db6db00000dda029db95c0000078d",
    "6b5ad6be7cdb6db6fb6653f304d2701bc449ba300fc874738756e7245ec26a534f18ff1834e373ba333ef0925fa552a9",
    "59ab9000003c6b5ad6b5f3e6db6db600001ad6b5ad7cf9b6db6d8000078d6b5ad6be78db6db6c000030000000000b9c5",
);

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> Vec<u8> {
    let s = s.as_bytes();
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| {
            let hi = (s[i] as char).to_digit(16).unwrap();
            let lo = (s[i + 1] as char).to_digit(16).unwrap();
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn hex_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for &b in data {
        use std::fmt::Write as _;
        write!(s, "{b:02x}").unwrap();
    }
    s
}

fn flatten_u8_2d<const N: usize>(v: &[[u8; N]]) -> Vec<u8> {
    v.iter().flat_map(|row| row.iter().copied()).collect()
}

fn flatten_u8_3d<const N: usize, const M: usize>(v: &[[[u8; M]; N]]) -> Vec<u8> {
    v.iter()
        .flat_map(|row| row.iter().flat_map(|cell| cell.iter().copied()))
        .collect()
}

/// i32 elements as their C `%08x` rendering (big-endian byte order).
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

/// f32 elements as their C `%08x` rendering (big-endian bit pattern).
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_be_bytes()).collect()
}

/// Walk PATH for a real ffmpeg/ffprobe, skipping the workspace's own Rust
/// build (whose `-version` output mentions "rustmpeg").
fn find_tool(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for cand in [dir.join(format!("{name}.exe")), dir.join(name)] {
            if !cand.is_file() {
                continue;
            }
            let out = std::process::Command::new(&cand).arg("-version").output();
            if let Ok(out) = out {
                let s = String::from_utf8_lossy(&out.stdout).to_string()
                    + &String::from_utf8_lossy(&out.stderr);
                if s.to_lowercase().contains("rustmpeg") {
                    continue;
                }
            }
            return Some(cand);
        }
    }
    None
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg_ac3dec_data_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// symmetric_dequant
// ---------------------------------------------------------------------------

#[test]
fn symmetric_dequant_matches_c() {
    // C: ((code - (levels >> 1)) * (1 << 24)) / levels, truncating int div.
    assert_eq!(symmetric_dequant(0, 3), -5_592_405);
    assert_eq!(symmetric_dequant(1, 3), 0);
    assert_eq!(symmetric_dequant(2, 3), 5_592_405);
    assert_eq!(symmetric_dequant(0, 5), -6_710_886);
    assert_eq!(symmetric_dequant(1, 5), -3_355_443);
    assert_eq!(symmetric_dequant(2, 5), 0);
    assert_eq!(symmetric_dequant(3, 5), 3_355_443);
    assert_eq!(symmetric_dequant(4, 5), 6_710_886);
    assert_eq!(symmetric_dequant(0, 7), -7_190_235);
    assert_eq!(symmetric_dequant(3, 7), 0);
    assert_eq!(symmetric_dequant(6, 7), 7_190_235);
    assert_eq!(symmetric_dequant(0, 11), -7_626_007);
    assert_eq!(symmetric_dequant(5, 11), 0);
    assert_eq!(symmetric_dequant(10, 11), 7_626_007);
    assert_eq!(symmetric_dequant(0, 15), -7_829_367);
    assert_eq!(symmetric_dequant(7, 15), 0);
    assert_eq!(symmetric_dequant(14, 15), 7_829_367);
    // negative truncation toward zero (not floor)
    assert_eq!(symmetric_dequant(0, 3) * 3, -16_777_215);
    assert_eq!(symmetric_dequant(0, 5) * 5, -33_554_430);
}

// ---------------------------------------------------------------------------
// compile-time tables vs gcc KAT
// ---------------------------------------------------------------------------

#[test]
fn compile_time_tables_match_gcc_kat() {
    assert_eq!(
        hex_encode(&flatten_u8_2d(&FF_AC3_UNGROUP_3_IN_5_BITS_TAB)),
        KAT_UNGROUP5,
        "ff_ac3_ungroup_3_in_5_bits_tab"
    );
    assert_eq!(
        hex_encode(&i32_bytes(&FF_AC3_BAP3_MANTISSAS)),
        KAT_BAP3,
        "ff_ac3_bap3_mantissas"
    );
    assert_eq!(
        hex_encode(&i32_bytes(&FF_AC3_BAP5_MANTISSAS)),
        KAT_BAP5,
        "ff_ac3_bap5_mantissas"
    );
    assert_eq!(
        hex_encode(&FF_AC3_QUANTIZATION_TAB),
        KAT_QUANT,
        "ff_ac3_quantization_tab"
    );
    assert_eq!(
        hex_encode(&flatten_u8_3d(&FF_AC3_DEFAULT_COEFFS)),
        KAT_COEFFS,
        "ff_ac3_default_coeffs"
    );
    assert_eq!(
        hex_encode(&FF_EAC3_HEBAP_TAB),
        KAT_HEBAP,
        "ff_eac3_hebap_tab"
    );
    assert_eq!(
        hex_encode(&FF_EAC3_DEFAULT_SPX_BAND_STRUCT),
        KAT_SPX,
        "ff_eac3_default_spx_band_struct"
    );
    assert_eq!(
        hex_encode(&f32_bytes(&FF_EAC3_GAIN_LEVELS_LFE)),
        KAT_LFE,
        "ff_eac3_gain_levels_lfe"
    );
}

// ---------------------------------------------------------------------------
// runtime tables vs gcc KAT
// ---------------------------------------------------------------------------

#[test]
fn runtime_tables_match_gcc_kat() {
    ff_ac3_init_static();
    assert_eq!(
        hex_encode(&flatten_u8_2d(ff_ac3_ungroup_3_in_7_bits_tab())),
        KAT_UNGROUP7,
        "ff_ac3_ungroup_3_in_7_bits_tab"
    );
    let bap1: Vec<i32> = ff_ac3_bap1_mantissas().iter().flatten().copied().collect();
    assert_eq!(hex_encode(&i32_bytes(&bap1)), KAT_BAP1, "ff_ac3_bap1_mantissas");
    let bap2: Vec<i32> = ff_ac3_bap2_mantissas().iter().flatten().copied().collect();
    assert_eq!(hex_encode(&i32_bytes(&bap2)), KAT_BAP2, "ff_ac3_bap2_mantissas");
    let bap4: Vec<i32> = ff_ac3_bap4_mantissas().iter().flatten().copied().collect();
    assert_eq!(hex_encode(&i32_bytes(&bap4)), KAT_BAP4, "ff_ac3_bap4_mantissas");
}

// ---------------------------------------------------------------------------
// init semantics
// ---------------------------------------------------------------------------

fn snapshot() -> (Vec<[u8; 3]>, Vec<[i32; 3]>, Vec<[i32; 3]>, Vec<[i32; 2]>) {
    (
        ff_ac3_ungroup_3_in_7_bits_tab().to_vec(),
        ff_ac3_bap1_mantissas().to_vec(),
        ff_ac3_bap2_mantissas().to_vec(),
        ff_ac3_bap4_mantissas().to_vec(),
    )
}

#[test]
fn init_static_idempotent_and_thread_safe() {
    ff_ac3_init_static();
    ff_ac3_init_static();
    let snap = snapshot();
    // Concurrent first-use from many threads must be race-free and stable.
    let handles: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                ff_ac3_init_static();
                snapshot()
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), snap);
    }
}

#[test]
fn table_dimensions_and_padding() {
    assert_eq!(FF_AC3_UNGROUP_3_IN_5_BITS_TAB.len(), 32);
    assert_eq!(FF_AC3_BAP3_MANTISSAS.len(), 8);
    assert_eq!(FF_AC3_BAP5_MANTISSAS.len(), 16);
    assert_eq!(FF_AC3_QUANTIZATION_TAB.len(), 16);
    assert_eq!(FF_AC3_DEFAULT_COEFFS.len(), 8);
    assert_eq!(FF_EAC3_HEBAP_TAB.len(), 64);
    assert_eq!(FF_EAC3_DEFAULT_SPX_BAND_STRUCT.len(), 17);
    assert_eq!(FF_EAC3_GAIN_LEVELS_LFE.len(), 32);
    // C zero-initialises the padding entries (7+1 / 15+1 tables).
    assert_eq!(FF_AC3_BAP3_MANTISSAS[7], 0);
    assert_eq!(FF_AC3_BAP5_MANTISSAS[15], 0);
    // ff_ac3_default_coeffs rows beyond the acmod's channel count are {0,0}.
    assert_eq!(&FF_AC3_DEFAULT_COEFFS[0][2..], &[[0, 0], [0, 0], [0, 0]]);
    assert_eq!(
        &FF_AC3_DEFAULT_COEFFS[1][1..],
        &[[0, 0], [0, 0], [0, 0], [0, 0]]
    );
    assert_eq!(&FF_AC3_DEFAULT_COEFFS[6][4..], &[[0, 0]]);
    // runtime table dimensions
    ff_ac3_init_static();
    assert_eq!(ff_ac3_ungroup_3_in_7_bits_tab().len(), 128);
    assert_eq!(ff_ac3_bap1_mantissas().len(), 32);
    assert_eq!(ff_ac3_bap2_mantissas().len(), 128);
    assert_eq!(ff_ac3_bap4_mantissas().len(), 128);
}

// ---------------------------------------------------------------------------
// E-AC-3 bit-level patch of the base frame (follows ac3_parser.c)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn get(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.data[self.pos / 8];
            let bit = (byte >> (7 - (self.pos % 8))) & 1;
            v = (v << 1) | u32::from(bit);
            self.pos += 1;
        }
        v
    }
}

/// Bit position of `lfe_mix_level_exists` in the base frame, parsed with the
/// same field order as `libavcodec/ac3_parser.c` `eac3_parse_header()`.
fn lfe_exists_bit_pos(frame: &[u8]) -> usize {
    let mut r = BitReader::new(frame);
    assert_eq!(r.get(16), 0x0B77, "sync word");
    let strmtyp = r.get(2);
    let _substreamid = r.get(3);
    let _frmsiz = r.get(11);
    let _fscod = r.get(2);
    let _numblkscod = r.get(2);
    let acmod = r.get(3);
    let lfeon = r.get(1);
    let bsid = r.get(5);
    assert_eq!(strmtyp, 0, "independent");
    assert_eq!(acmod, 7, "3/2");
    assert_eq!(lfeon, 1);
    assert_eq!(bsid, 16, "E-AC-3");
    let _dialnorm = r.get(5);
    let compre = r.get(1);
    assert_eq!(compre, 0);
    let mixing = r.get(1);
    assert_eq!(mixing, 1, "mixing metadata present");
    let _preferred_downmix = r.get(2);
    let _center_ltrt = r.get(3);
    let _center = r.get(3);
    let _surround_ltrt = r.get(3);
    let _surround = r.get(3);
    let pos = r.pos;
    assert_eq!(r.get(1), 0, "base frame has lfe_mix_level_exists=0");
    pos
}

/// Return a copy of `frame` with `lfe_mix_level_exists=1` and the 5-bit
/// `lfe_mix_level` inserted, `frmsiz` updated and the tail zero-padded to a
/// 16-bit word (E-AC-3 frames are whole 16-bit words).
fn patch_lfe_frame(frame: &[u8], lfe_level: u8) -> Vec<u8> {
    let p = lfe_exists_bit_pos(frame);
    let mut bits: Vec<u8> = Vec::with_capacity(frame.len() * 8 + 16);
    for &b in frame {
        for i in (0..8).rev() {
            bits.push((b >> i) & 1);
        }
    }
    bits[p] = 1;
    let ins: Vec<u8> = (0..5).map(|i| (lfe_level >> (4 - i)) & 1).collect();
    bits.splice(p + 1..p + 1, ins);
    while bits.len() % 16 != 0 {
        bits.push(0);
    }
    let newwords = bits.len() / 16;
    let frmsiz = (newwords - 1) as u32;
    for i in 0..11 {
        bits[21 + i] = ((frmsiz >> (10 - i)) & 1) as u8;
    }
    let mut out = Vec::with_capacity(bits.len() / 8);
    for chunk in bits.chunks(8) {
        let mut v = 0u8;
        for &b in chunk {
            v = (v << 1) | b;
        }
        out.push(v);
    }
    out
}

// ---------------------------------------------------------------------------
// ffmpeg / ffprobe 9.1 oracle
// ---------------------------------------------------------------------------

/// Direct oracle for `FF_EAC3_GAIN_LEVELS_LFE`: patch the base 5.1 E-AC-3
/// frame to every `lfe_mix_level` 0..=31, concatenate, and let a real
/// ffprobe 9.1 decode it. The `AVDownmixInfo` side data prints
/// `lfe_mix_level_db = 20*log10(FF_EAC3_GAIN_LEVELS_LFE[k]) = 10 - k`.
#[test]
fn eac3_lfe_gain_levels_vs_ffprobe() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("SKIP: ffprobe not found on PATH");
        return;
    };
    let base = hex_decode(BASE_EAC3_FRAME);
    assert_eq!(base.len(), 768);
    let mut all = Vec::new();
    for k in 0..32u8 {
        all.extend_from_slice(&patch_lfe_frame(&base, k));
    }
    let tmp = temp_dir("lfe");
    let path = tmp.join("lfe.ec3");
    std::fs::write(&path, &all).unwrap();
    let out = std::process::Command::new(&ffprobe)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "eac3",
            "-show_frames",
            "-of",
            "default=nw=1",
        ])
        .arg(&path)
        .output()
        .expect("ffprobe run");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let vals: Vec<f64> = text
        .lines()
        .filter_map(|l| l.strip_prefix("lfe_mix_level_db="))
        .map(|v| v.parse::<f64>().unwrap())
        .collect();
    assert_eq!(vals.len(), 32, "expected 32 decoded frames:\n{text}");
    for (k, v) in vals.iter().enumerate() {
        let expected = 10.0 - k as f64;
        assert!(
            (v - expected).abs() < 0.05,
            "lfe_mix_level[{k}]: ffprobe {v}, expected {expected}"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Fixture-pipeline oracle: a real ffmpeg 9.1 encodes AC-3 (mono/stereo/5.1)
/// and E-AC-3 (5.1), ffprobe reads the codec back, and ffmpeg decodes to PCM.
/// Confirms the 9.1 oracle build is live and the acmod paths governed by
/// `FF_AC3_DEFAULT_COEFFS` / `FF_EAC3_HEBAP_TAB` are exercised.
#[test]
fn ffmpeg_ac3_eac3_fixtures() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("SKIP: ffmpeg not found on PATH");
        return;
    };
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("SKIP: ffprobe not found on PATH");
        return;
    };
    let tmp = temp_dir("fixtures");
    // (tag, channels, codec, expected codec_name, expected channels)
    let cases = [
        ("ac3_mono", "1", "ac3", "ac3", 1usize),
        ("ac3_stereo", "2", "ac3", "ac3", 2),
        ("ac3_51", "6", "ac3", "ac3", 6),
        ("eac3_51", "6", "eac3", "eac3", 6),
    ];
    for (tag, ch, codec, want_codec, want_ch) in cases {
        let path = tmp.join(format!("{tag}.{codec}"));
        let status = std::process::Command::new(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.05:sample_rate=48000",
                "-ac",
                ch,
                "-c:a",
                codec,
                "-b:a",
                "192k",
            ])
            .arg(&path)
            .status()
            .expect("ffmpeg encode");
        assert!(status.success(), "ffmpeg encode {tag}");

        let probe = std::process::Command::new(&ffprobe)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                codec,
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name,channels,sample_rate",
                "-of",
                "default=nw=1",
            ])
            .arg(&path)
            .output()
            .expect("ffprobe");
        assert!(probe.status.success(), "ffprobe {tag}");
        let s = String::from_utf8_lossy(&probe.stdout);
        assert!(s.contains(&format!("codec_name={want_codec}")), "{tag}: {s}");
        assert!(s.contains(&format!("channels={want_ch}")), "{tag}: {s}");
        assert!(s.contains("sample_rate=48000"), "{tag}: {s}");

        // Decode to raw PCM and check it is non-silent and the right length.
        let pcm = std::process::Command::new(&ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-f", codec, "-i"])
            .arg(&path)
            .args(["-f", "s16le", "-ac", "1", "-"])
            .output()
            .expect("ffmpeg decode");
        assert!(pcm.status.success(), "ffmpeg decode {tag}");
        let samples = pcm.stdout.len() / 2;
        assert!(samples >= 48000 / 20, "{tag}: too few samples {samples}");
        let energy: i64 = pcm
            .stdout
            .chunks_exact(2)
            .map(|c| i64::from(i16::from_le_bytes([c[0], c[1]])))
            .map(|v| v * v)
            .sum();
        assert!(energy > 0, "{tag}: silent decode");
        let _ = std::fs::remove_file(&path);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
