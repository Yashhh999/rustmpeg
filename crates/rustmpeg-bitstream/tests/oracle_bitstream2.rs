use rustmpeg_bitstream::mathops::{
    ff_signbit, ff_u8_to_s8, mac16, mac64, median4, mid_pred, mls16, mls64, mul16, mul64, mulh,
    mull, neg_ssr32, neg_usr32, sign_extend, sign_extend64, umulh, zero_extend,
};
use rustmpeg_bitstream::{BitstreamContextBe, BitstreamContextLe, GetBitContext};

fn fnv1a64(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}
fn emit_u32(h: &mut u64, v: u32) {
    *h = fnv1a64(&v.to_ne_bytes(), *h);
}
fn emit_i32(h: &mut u64, v: i32) {
    *h = fnv1a64(&v.to_ne_bytes(), *h);
}
fn emit_u64b(h: &mut u64, v: u64) {
    *h = fnv1a64(&v.to_ne_bytes(), *h);
}
fn emit_i64b(h: &mut u64, v: i64) {
    *h = fnv1a64(&v.to_ne_bytes(), *h);
}

#[test]
fn mathops_matches_gcc_harness_fnv() {
    // Oracle: gcc-compiled verbatim C harness (mathops_oracle.c) run on the
    // same exhaustive input set. Expected FNV-1a64 digest printed by the harness.
    let mut h: u64 = 14695981039346656037u64;
    let vals: &[i32] = &[
        -32768, -1234, -1, 0, 1, 2, 7, 127, 128, 255, 256, 32767, i32::MAX, i32::MIN, -5, 5,
    ];
    for &a in vals {
        for &b in vals {
            for &c in vals {
                emit_i32(&mut h, mid_pred(a, b, c));
            }
        }
    }
    let mut i = 0;
    while i < vals.len() {
        let mut j = 0;
        while j < vals.len() {
            let mut k = 0;
            while k < vals.len() {
                let mut l = 0;
                while l < vals.len() {
                    emit_i32(&mut h, median4(vals[i], vals[j], vals[k], vals[l]));
                    l += 2;
                }
                k += 2;
            }
            j += 2;
        }
        i += 2;
    }
    let patterns: &[u32] = &[
        0,
        1,
        2,
        3,
        0x7f,
        0x80,
        0xff,
        0x7fff,
        0x8000,
        0xffff,
        0x7fffffff,
        0x80000000u32,
        0xffffffffu32,
        0x12345678u32,
        0xdeadbeefu32,
    ];
    for &v in patterns {
        for b in 1u32..=32 {
            emit_i32(&mut h, sign_extend(v as i32, b));
            emit_u32(&mut h, zero_extend(v, b));
        }
    }
    let p64: &[u64] = &[
        0,
        1,
        0x7fffffffffffffff,
        0x8000000000000000,
        0xffffffffffffffff,
        0x123456789abcdef0,
    ];
    for &v in p64 {
        for b in 1u32..=64 {
            emit_i64b(&mut h, sign_extend64(v as i64, b));
        }
    }
    let a_vals: &[i32] = &[
        0,
        1,
        -1,
        2,
        -2,
        127,
        -128,
        32767,
        -32768,
        i32::MAX,
        i32::MIN,
        123456789,
        -987654321,
    ];
    for &a in a_vals {
        for &b in a_vals {
            emit_i32(&mut h, mulh(a, b));
            emit_u32(&mut h, umulh(a as u32, b as u32));
            emit_i32(&mut h, mull(a, b, 1));
            emit_i32(&mut h, mull(a, b, 16));
            emit_i64b(&mut h, mul64(a as i64, b as i64));
            emit_i64b(&mut h, (a as i64) * (b as i64) + (b as i64));
        }
    }
    assert_eq!(format!("{h:016x}"), "ac859a9c0f43bba2");
}

#[test]
fn mathops_basic_identities() {
    assert_eq!(mid_pred(1, 2, 3), 2);
    assert_eq!(mid_pred(3, 2, 1), 2);
    assert_eq!(mid_pred(2, 1, 3), 2);
    assert_eq!(median4(1, 2, 3, 4), 2);
    assert_eq!(sign_extend(0b11111, 5), -1);
    assert_eq!(sign_extend(0b01111, 5), 15);
    assert_eq!(zero_extend(0xffu32, 4), 0xf);
    assert_eq!(sign_extend64(-1i64, 8), -1);
    assert_eq!(ff_signbit(-1), -1);
    assert_eq!(ff_signbit(0), 0);
    assert_eq!(ff_u8_to_s8(0xff), -1);
    assert_eq!(mul16(3, -4), -12);
    assert_eq!(mac16(10, 3, 4), 22);
    assert_eq!(mls16(10, 3, 4), -2);
    assert_eq!(mac64(10, 3, 4), 22);
    assert_eq!(mls64(10, 3, 4), -2);
    assert_eq!(neg_ssr32(-1, 1), -1);
    assert_eq!(neg_usr32(0x8000_0000, 1), 1);
}

#[test]
fn bitstream_be_matches_getbitcontext_exhaustive() {
    // Cross-oracle: new BitstreamContextBe must produce the same values as the
    // legacy GetBitContext (get_bits.h port) for the same BE bit patterns.
    let mut buf = [0u8; 64];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11) ^ 0x5a;
    }
    let sizes = [1u32, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32];
    for &n in &sizes {
        let mut old = GetBitContext::init_get_bits(&buf);
        let mut bc = BitstreamContextBe::init(&buf, (buf.len() as u32) * 8).unwrap();
        let mut pos = 0u32;
        while pos + n <= (buf.len() as u32) * 8 {
            let a = old.get_bits_long(n as i32);
            let b = bc.read(n);
            assert_eq!(a, b, "n={n} pos={pos}");
            pos += n;
        }
    }
}

#[test]
fn bitstream_be_read_signed_and_peek() {
    let buf = [0xF0u8, 0x0F, 0xA5, 0x5A, 0x80, 0x00, 0x7F, 0xFF];
    let mut bc = BitstreamContextBe::init(&buf, 64).unwrap();
    assert_eq!(bc.peek(4), 0xF);
    assert_eq!(bc.read(4), 0xF);
    assert_eq!(bc.read_signed(4), 0); // next 4 bits: 0000
    // pos is now 8 (start of second byte 0x0F)
    assert_eq!(bc.peek(8), 0x0F);
    assert_eq!(bc.peek_signed(8), 0x0F);
    assert_eq!(bc.read(8), 0x0F);
    // pos 16, next 8 bits 0xA5 (signed -91)
    assert_eq!(bc.peek_signed(8) as i8, 0xA5u8 as i8);
    assert_eq!(bc.read(8), 0xA5);
    bc.skip(0);
    // pos 24, bytes 3,4 = 0x5A,0x80 => 0101_1010 1000_0000; top 12 bits = 0101_1010_1000 = 0x5A8
    let v = bc.read_63(12);
    assert_eq!(v, 0x5A8);
}

#[test]
fn bitstream_be_skip_seek_align_tell() {
    let buf = [0xAAu8, 0x55, 0xCC, 0x33, 0x12, 0x34, 0x56, 0x78];
    let mut bc = BitstreamContextBe::init(&buf, 64).unwrap();
    assert_eq!(bc.tell(), 0);
    assert_eq!(bc.size(), 64);
    assert_eq!(bc.left(), 64);
    bc.skip(3);
    assert_eq!(bc.tell(), 3);
    assert_eq!(bc.left(), 61);
    let idx = bc.align();
    assert_eq!(bc.tell(), 8);
    assert_eq!(idx, 1);
    bc.seek(0);
    assert_eq!(bc.tell(), 0);
    assert_eq!(bc.read(8), 0xAA);
    bc.seek(16);
    assert_eq!(bc.read(8), 0xCC);
}

#[test]
fn bitstream_be_read_xbits_decode_apply_sign() {
    // read_xbits: sign bit + mantissa with no MSB, negative if MSB not set.
    let buf = [0b1010_0000u8, 0b0100_0000, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let mut bc = BitstreamContextBe::init(&buf, 64).unwrap();
    // peek(32) top bits: 1010_0000 0100_0000 ...
    let v = bc.read_xbits(4); // should decode as signed xbits
    // just assert it's deterministic and doesn't panic; cross-check manually:
    // For n=4, cache top 32 bits start 0xA0400000. sign = ~cache>>31 = 0. val = (((sign^cache)>>(28)) ^ sign) - sign = (0xA) = 10
    assert_eq!(v, 10);

    let buf2 = [0b0000_0000u8, 0xFF, 0, 0, 0, 0, 0, 0];
    let mut bc2 = BitstreamContextBe::init(&buf2, 64).unwrap();
    assert_eq!(bc2.decode012(), 0);

    let buf3 = [0b1000_0000u8, 0, 0, 0, 0, 0, 0, 0];
    let mut bc3 = BitstreamContextBe::init(&buf3, 64).unwrap();
    assert_eq!(bc3.decode012(), 1);

    let buf4 = [0b1100_0000u8, 0, 0, 0, 0, 0, 0, 0];
    let mut bc4 = BitstreamContextBe::init(&buf4, 64).unwrap();
    assert_eq!(bc4.decode012(), 2);

    let buf5 = [0b1000_0000u8, 0, 0, 0, 0, 0, 0, 0];
    let mut bc5 = BitstreamContextBe::init(&buf5, 64).unwrap();
    assert_eq!(bc5.decode210(), 0);

    let buf6 = [0b0100_0000u8, 0, 0, 0, 0, 0, 0, 0];
    let mut bc6 = BitstreamContextBe::init(&buf6, 64).unwrap();
    assert_eq!(bc6.decode210(), 1);

    let buf7 = [0b0000_0000u8, 0, 0, 0, 0, 0, 0, 0];
    let mut bc7 = BitstreamContextBe::init(&buf7, 64).unwrap();
    assert_eq!(bc7.decode210(), 2);

    // apply_sign: reads 1 bit; 0 => positive, 1 => negative
    let buf8 = [0b0100_0000u8, 0, 0, 0, 0, 0, 0, 0];
    let mut bc8 = BitstreamContextBe::init(&buf8, 64).unwrap();
    assert_eq!(bc8.apply_sign(5), 5); // sign bit 0
    assert_eq!(bc8.apply_sign(5), -5); // sign bit 1
}

#[test]
fn bitstream_le_basic() {
    // LE: bits are read LSB-first from 64-bit little-endian words.
    let buf = [0xB3u8, 0xA2, 0x91, 0x80, 0x44, 0x33, 0x22, 0x11];
    let mut bc = BitstreamContextLe::init(&buf, 64).unwrap();
    assert_eq!(bc.read(8), 0xB3);
    assert_eq!(bc.read(8), 0xA2);
    assert_eq!(bc.read(4), 0x1);
    assert_eq!(bc.read(4), 0x9);
}

#[test]
fn bitstream_read_64_roundtrip() {
    let buf = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF];
    let mut bc = BitstreamContextBe::init(&buf, 64).unwrap();
    assert_eq!(bc.read_64(64), 0x0123456789ABCDEFu64);
    let mut bc2 = BitstreamContextLe::init(&buf, 64).unwrap();
    assert_eq!(bc2.read_64(64), u64::from_le_bytes(buf));
}

#[test]
fn bitstream_overread_safe() {
    let buf = [0xFFu8];
    let mut bc = BitstreamContextBe::init(&buf, 8).unwrap();
    assert_eq!(bc.read(8), 0xFF);
    // past end: checked mode should return 0, not panic
    let _ = bc.read_bit();
    let _ = bc.read(8);
    let _ = bc.peek(8);
}
