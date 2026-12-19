//! `libavformat/asfcrypt.c` (release/9.1) port: ASF DRM payload decryption.
//!
//! The C code implements the `MultiSwap` cipher around RC4 and a single DES
//! block. The DES and RC4 primitives come from `rustmpeg-util`
//! (`libavutil/des.c`, `libavutil/rc4.c`); this module is the literal port of
//! the surrounding key schedule and data transform.
//!
//! API mapping vs the C header:
//! * `ff_asfcrypt_dec(const uint8_t key[20], uint8_t *data, int len)` →
//!   [`ff_asfcrypt_dec`] with the key as `&[u8; 20]` and `len = data.len()`
//!   (the C caller passes the exact fragment slice).
//! * `AV_RL32`/`AV_RL64`/`AV_RN64`/`AV_WL64` map to
//!   [`rustmpeg_util::intreadwrite`]; `av_le2ne64` is a local helper.
//!
//! Traps:
//! * `rc4buff` is a `uint64_t[8]` in C: the RC4 keystream is written into it
//!   as bytes and elements 6/7 are then read back in *native* endianness.
//!   The port keeps a byte array and reads those elements with `AV_RN64`.
//! * the DES call is in-place on the native representation of `packetkey`
//!   (`av_des_crypt` itself reads big-endian blocks), so the port converts
//!   with `to_ne_bytes`/`from_ne_bytes` around
//!   [`rustmpeg_util::des::av_des_crypt_inplace`].
//! * for `len < 16` the function is a plain byte-wise XOR with the key and
//!   never touches RC4/DES.

use rustmpeg_util::des::{av_des_alloc, av_des_crypt_inplace, av_des_init};
use rustmpeg_util::intreadwrite::{av_rl32, av_rl64, av_rn64, av_wl64};
use rustmpeg_util::rc4::{av_rc4_alloc, av_rc4_crypt, av_rc4_crypt_inplace, av_rc4_init};

/// `key[20]`: the decryption key length the C demuxer requires
/// (`s->keylen == 20`).
pub const ASF_CRYPT_KEY_LEN: usize = 20;

/// `inverse()`: multiplicative inverse modulo 2^32 (the argument must be
/// odd).
fn inverse(v: u32) -> u32 {
    // v ^ 3 gives the inverse (mod 16); fixpoint iteration doubles the
    // number of correct low bits each step.
    let mut inv = v.wrapping_mul(v).wrapping_mul(v);
    inv = inv.wrapping_mul(2u32.wrapping_sub(v.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(v.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(v.wrapping_mul(inv)));
    inv
}

/// `multiswap_init()`: read the keys from the RC4 keystream buffer and force
/// them odd.
fn multiswap_init(keybuf: &[u8], keys: &mut [u32; 12]) {
    for (i, k) in keys.iter_mut().enumerate() {
        *k = av_rl32(&keybuf[i << 2..]) | 1;
    }
}

/// `multiswap_invert_keys()`: turn encryption keys into decryption keys and
/// the other way round (indices 5 and 11 are not inverted).
fn multiswap_invert_keys(keys: &mut [u32; 12]) {
    for k in &mut keys[..5] {
        *k = inverse(*k);
    }
    for k in &mut keys[6..11] {
        *k = inverse(*k);
    }
}

/// `multiswap_step()`.
fn multiswap_step(keys: &[u32], v: u32) -> u32 {
    let mut v = v.wrapping_mul(keys[0]);
    for &k in &keys[1..5] {
        // C: v = (v >> 16) | (v << 16);
        v = v.rotate_left(16);
        v = v.wrapping_mul(k);
    }
    v.wrapping_add(keys[5])
}

/// `multiswap_inv_step()`.
fn multiswap_inv_step(keys: &[u32], v: u32) -> u32 {
    let mut v = v.wrapping_sub(keys[5]);
    for &k in keys[1..5].iter().rev() {
        v = v.wrapping_mul(k);
        // C: v = (v >> 16) | (v << 16);
        v = v.rotate_left(16);
    }
    v.wrapping_mul(keys[0])
}

/// `multiswap_enc()`: keys 0-4 and 6-10 must be the encryption keys.
fn multiswap_enc(keys: &[u32; 12], key: u64, data: u64) -> u64 {
    let mut a = data as u32;
    let mut b = (data >> 32) as u32;
    a = a.wrapping_add(key as u32);
    let mut tmp = multiswap_step(&keys[0..6], a);
    b = b.wrapping_add(tmp);
    let mut c = ((key >> 32) as u32).wrapping_add(tmp);
    tmp = multiswap_step(&keys[6..12], b);
    c = c.wrapping_add(tmp);
    (u64::from(c) << 32) | u64::from(tmp)
}

/// `multiswap_dec()`: keys 0-4 and 6-10 must be inverted from encryption.
fn multiswap_dec(keys: &[u32; 12], key: u64, data: u64) -> u64 {
    let mut c = (data >> 32) as u32;
    let mut tmp = data as u32;
    c = c.wrapping_sub(tmp);
    let mut b = multiswap_inv_step(&keys[6..12], tmp);
    tmp = c.wrapping_sub((key >> 32) as u32);
    b = b.wrapping_sub(tmp);
    let mut a = multiswap_inv_step(&keys[0..6], tmp);
    a = a.wrapping_sub(key as u32);
    (u64::from(b) << 32) | u64::from(a)
}

/// `av_le2ne64()`: little-endian to native-endian (identity on little-endian
/// hosts, byte swap on big-endian ones) - exactly `libavutil/bswap.h`.
#[inline]
fn av_le2ne64(x: u64) -> u64 {
    if cfg!(target_endian = "little") {
        x
    } else {
        x.swap_bytes()
    }
}

/// `ff_asfcrypt_dec()`: decrypt `data` in place with the 20-byte ASF DRM key
/// (`libavformat/asfcrypt.c`).
///
/// This is the C function with `len = data.len()`; pass exactly the fragment
/// slice the demuxer read.
pub fn ff_asfcrypt_dec(key: &[u8; 20], data: &mut [u8]) {
    let len = data.len();
    let num_qwords = len >> 3;

    if len < 16 {
        for i in 0..len {
            data[i] ^= key[i];
        }
        return;
    }

    // av_des_alloc()/av_rc4_alloc() cannot fail in Rust.
    let mut rc4 = av_rc4_alloc();
    // uint64_t rc4buff[8] = { 0 } - kept as bytes; elements are read with
    // AV_RN64 below.
    let mut rc4buff = [0u8; 64];

    av_rc4_init(&mut rc4, key, 12 * 8, true);
    // C: av_rc4_crypt(rc4, (uint8_t *)rc4buff, NULL, sizeof(rc4buff), NULL, 1)
    // - src == NULL emits the raw keystream.
    av_rc4_crypt(&mut rc4, &mut rc4buff, None, 64, None, true);

    let mut ms_keys = [0u32; 12];
    multiswap_init(&rc4buff, &mut ms_keys);

    // packetkey = AV_RN64(&qwords[num_qwords * 8 - 8]);
    let mut packetkey = av_rn64(&data[num_qwords * 8 - 8..]);
    packetkey ^= av_rn64(&rc4buff[7 * 8..]);

    let mut des = av_des_alloc();
    av_des_init(&mut des, &key[12..], 64, 1);
    // av_des_crypt(des, &packetkey, &packetkey, 1, NULL, 1) - in-place on the
    // native byte representation.
    let mut packetkey_bytes = packetkey.to_ne_bytes();
    av_des_crypt_inplace(&des, &mut packetkey_bytes, 1, None, true);
    packetkey = u64::from_ne_bytes(packetkey_bytes);
    packetkey ^= av_rn64(&rc4buff[6 * 8..]);

    av_rc4_init(&mut rc4, &packetkey.to_ne_bytes(), 64, true);
    av_rc4_crypt_inplace(&mut rc4, data, len);

    let mut ms_state = 0u64;
    for i in 0..num_qwords - 1 {
        ms_state = multiswap_enc(&ms_keys, ms_state, av_rl64(&data[i * 8..]));
    }
    multiswap_invert_keys(&mut ms_keys);
    // C: packetkey = (packetkey << 32) | (packetkey >> 32);
    packetkey = packetkey.rotate_left(32);
    packetkey = av_le2ne64(packetkey);
    packetkey = multiswap_dec(&ms_keys, ms_state, packetkey);
    av_wl64(&mut data[(num_qwords - 1) * 8..], packetkey);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_is_modular_inverse() {
        for v in [1u32, 3, 5, 7, 0x1234_5679, 0xffff_ffff] {
            assert_eq!(v.wrapping_mul(inverse(v)), 1, "v = {v:#x}");
        }
    }

    #[test]
    fn multiswap_enc_dec_roundtrip() {
        let mut keybuf = [0u8; 48];
        for (i, b) in keybuf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut keys = [0u32; 12];
        multiswap_init(&keybuf, &mut keys);
        for (data, key) in [
            (0u64, 0u64),
            (1, 2),
            (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
            (u64::MAX, u64::MAX),
            (0xdead_beef_cafe_babe, 0x1234_5678_9abc_def0),
        ] {
            let enc = multiswap_enc(&keys, key, data);
            let mut inv = keys;
            multiswap_invert_keys(&mut inv);
            assert_eq!(multiswap_dec(&inv, key, enc), data, "data = {data:#x}");
        }
    }

    #[test]
    fn short_input_is_plain_xor() {
        let key = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13,
        ];
        let mut data = [0x00, 0x11, 0x22, 0x33, 0x44];
        ff_asfcrypt_dec(&key, &mut data);
        assert_eq!(data, [0x00, 0x10, 0x20, 0x30, 0x40]);
        // empty input is a no-op
        let mut empty: [u8; 0] = [];
        ff_asfcrypt_dec(&key, &mut empty);
    }

    #[test]
    fn known_oracle_vector() {
        // Generated by the C oracle harness (asfcrypt.c + des.c + rc4.c).
        let key: [u8; 20] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13,
        ];
        let mut data: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        ff_asfcrypt_dec(&key, &mut data);
        assert_eq!(
            data,
            [
                0x65, 0x25, 0x1c, 0x3d, 0xf2, 0x3d, 0xeb, 0x28, 0x34, 0x8b, 0x40, 0xfe, 0xd2, 0xb9,
                0x7c, 0xab,
            ]
        );
    }
}
