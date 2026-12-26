//! Oracle tests for `bytestream` (GetByteContext/PutByteContext) and
//! `unary` (get_unary/get_unary_0_33/get_unary_0_9).
//!
//! The expected FNV-1a 64 transcript was produced by a gcc-compiled,
//! verbatim-logic C harness (`libavcodec/bytestream.h` + `unary.h`
//! semantics) exercising the same operation sequence. The Rust test
//! mirrors that sequence exactly.

use rustmpeg_bitstream::bytestream::{GetByteContext, PutByteContext};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::unary::{get_unary, get_unary_0_33, get_unary_0_9};

struct Fnv(u64);
impl Fnv {
    fn new() -> Self { Self(14695981039346656037u64) }
    fn u64(&mut self, v: u64) {
        for i in 0..8 {
            self.0 ^= ((v >> (i * 8)) & 0xff) as u64;
            self.0 = self.0.wrapping_mul(1099511628211u64);
        }
    }
    fn i64(&mut self, v: i64) { self.u64(v as u64); }
    fn finish(&self) -> u64 { self.0 }
}

#[test]
fn bytestream_and_unary_fnv_oracle() {
    let mut h = Fnv::new();

    // bytestream put/get round trip
    let mut buf = [0xAAu8; 256];
    let mut p = PutByteContext::init(&mut buf[..64]);
    p.put_be32(0x11223344u32);
    p.put_le32(0x55667788u32);
    p.put_be16(0xAABBu32);
    p.put_le16(0xCCDDu32);
    p.put_byte(0xEEu32);
    p.put_be24(0x010203u32);
    p.put_le24(0x040506u32);
    p.put_be64(0x1122334455667788u64);
    p.put_le64(0x99AABBCCDDEEFF00u64);
    h.i64(p.tell() as i64);
    h.i64(p.bytes_left() as i64);
    h.u64(p.get_eof() as u64);

    let mut g = GetByteContext::init(&buf[..64]);
    h.u64(g.get_be32() as u64);
    h.u64(g.get_le32() as u64);
    h.u64(g.get_be16() as u64);
    h.u64(g.get_le16() as u64);
    h.u64(g.get_byte() as u64);
    h.u64(g.get_be24() as u64);
    h.u64(g.get_le24() as u64);
    h.u64(g.get_be64());
    h.u64(g.get_le64());
    h.i64(g.tell() as i64);
    h.i64(g.bytes_left() as i64);

    // peek does not advance
    let mut g = GetByteContext::init(&buf[..64]);
    h.u64(g.peek_be32() as u64);
    h.i64(g.tell() as i64);
    h.u64(g.get_be32() as u64);

    // overread returns 0 and clamps
    let small = [0x12u8, 0x34u8];
    let mut g = GetByteContext::init(&small);
    h.u64(g.get_be32() as u64);
    h.i64(g.tell() as i64);
    h.i64(g.bytes_left() as i64);
    h.u64(g.get_be16() as u64);
    h.i64(g.tell() as i64);

    // seek/skip
    let mut g = GetByteContext::init(&buf[..64]);
    g.skip(4);
    h.i64(g.tell() as i64);
    g.skip(1000);
    h.i64(g.tell() as i64);
    g.seek(0, 0); // SEEK_SET
    h.i64(g.tell() as i64);
    g.seek(10, 1); // SEEK_CUR
    h.i64(g.tell() as i64);
    g.seek(-2, 2); // SEEK_END
    h.i64(g.tell() as i64);
    g.seek(-999, 0);
    h.i64(g.tell() as i64);
    g.seek(999, 0);
    h.i64(g.tell() as i64);

    // put overflow sets eof
    let mut out = [0u8; 4];
    let mut p = PutByteContext::init(&mut out);
    p.put_be32(0xDEADBEEFu32);
    h.u64(p.get_eof() as u64);
    p.put_byte(1);
    h.u64(p.get_eof() as u64);
    h.i64(p.tell() as i64);
    h.u64(out[0] as u64); h.u64(out[1] as u64); h.u64(out[2] as u64); h.u64(out[3] as u64);

    // get/put buffer
    let src = [1u8,2,3,4,5,6,7,8];
    let mut dst = [0u8; 8];
    let mut g = GetByteContext::init(&src);
    h.u64(g.get_buffer(&mut dst[..3]) as u64);
    h.u64(dst[0] as u64); h.u64(dst[2] as u64); h.i64(g.tell() as i64);
    h.u64(g.get_buffer(&mut dst) as u64);
    h.i64(g.tell() as i64);

    let mut pbuf = [0u8; 4];
    let mut p = PutByteContext::init(&mut pbuf);
    h.u64(p.put_buffer(&src[..3]) as u64);
    h.u64(p.put_buffer(&src[..3]) as u64);
    h.u64(p.get_eof() as u64);
    h.u64(pbuf[0] as u64); h.u64(pbuf[3] as u64);

    // unary
    let ubuf = [0xB0u8, 0x20, 0x00, 0x00]; // 1011 0000 0010 0000 ...
    let mut gb = GetBitContext::init_get_bits(&ubuf[..4]);
    // consume 32 bits worth
    h.i64(get_unary(&mut gb, 0, 8) as i64); // reads '1' -> 0
    h.i64(get_unary(&mut gb, 0, 8) as i64); // reads '0','1' -> 1
    h.i64(get_unary(&mut gb, 0, 8) as i64);

    let mut gb = GetBitContext::init_get_bits(&ubuf[..4]);
    for _ in 0..6 { h.i64(get_unary(&mut gb, 0, 33) as i64); }

    // unary_0_9 and _0_33 over all-zeros (overread / boundary)
    let zbuf = [0u8; 8];
    let mut gb = GetBitContext::init_get_bits(&zbuf[..1]); // 8 bits
    h.i64(get_unary_0_9(&mut gb) as i64);
    h.i64(gb.bits_left() as i64);

    let mut gb = GetBitContext::init_get_bits(&zbuf[..1]);
    h.i64(get_unary_0_33(&mut gb) as i64);

    // unary on alternating
    let abuf = [0xAAu8, 0xAA, 0xAA, 0xAA]; // 10101010...
    let mut gb = GetBitContext::init_get_bits(&abuf[..4]);
    for _ in 0..8 { h.i64(get_unary(&mut gb, 0, 33) as i64); }

    assert_eq!(h.finish(), 0x2c0911e757617262u64, "FNV transcript mismatch vs gcc-compiled verbatim C harness");
}

#[test]
fn bytestream_basic_roundtrip() {
    let mut buf = [0u8; 32];
    let mut p = PutByteContext::init(&mut buf);
    p.put_be32(0xDEADBEEF);
    p.put_le16(0x1234);
    p.put_byte(0x7F);
    assert_eq!(p.tell(), 7);
    assert!(!p.eof());

    let mut g = GetByteContext::init(&buf);
    assert_eq!(g.get_be32(), 0xDEADBEEF);
    assert_eq!(g.get_le16(), 0x1234);
    assert_eq!(g.get_byte(), 0x7F);
    assert_eq!(g.tell(), 7);
}

#[test]
fn bytestream_overread_zero_fill() {
    let data = [0xFFu8, 0x01];
    let mut g = GetByteContext::init(&data);
    assert_eq!(g.get_be32(), 0); // overread
    assert_eq!(g.tell(), 2);
    assert_eq!(g.bytes_left(), 0);
}

#[test]
fn unary_basic() {
    // bits: 1 0 1 0 0 1 0 0  0...
    // unary(stop=0): count leading 1-bits until a 0 is seen.
    let buf = [0b1010_0100u8, 0b0000_0000u8];
    let mut gb = GetBitContext::init_get_bits(&buf);
    assert_eq!(get_unary(&mut gb, 0, 8), 1); // "10"
    assert_eq!(get_unary(&mut gb, 0, 8), 1); // "10"
    assert_eq!(get_unary(&mut gb, 0, 8), 0); // "0"
    assert_eq!(get_unary(&mut gb, 0, 8), 1); // "10"
    // remaining are zeros
    assert_eq!(get_unary(&mut gb, 0, 8), 0);
}
