//! `libavformat/rtmpdh.c` + `libavformat/rtmpdh.h` -- RTMP Diffie-Hellman
//! utilities (FFmpeg release/9.1).
//!
//! Ported literally:
//! - the `P1024` / `Q1024` constants and `MAX_BYTES`
//! - the static big-number helper layer (`bn_new`, `bn_free`, `bn_set_word`,
//!   `bn_cmp`, `bn_copy`, `bn_sub_word`, `bn_cmp_1`, `bn_num_bytes`,
//!   `bn_bn2bin`, `bn_bin2bn`, `bn_hex2bn`, `bn_random`, `bn_modexp`) as the
//!   [`BigNum`] type and private helpers
//! - the static helpers `dh_generate_key()`, `dh_compute_key()` and
//!   `dh_is_valid_public_key()`
//! - [`FF_DH`], [`ff_dh_init`], [`ff_dh_free`], [`ff_dh_generate_public_key`],
//!   [`ff_dh_write_public_key`] and [`ff_dh_compute_shared_secret_key`]
//!
//! # Rust model
//!
//! * The C `FFBigNum` pointer type (GMP `mpz_ptr`, gcrypt `gcry_mpi_t`,
//!   OpenSSL `BIGNUM *` or mbedtls `mbedtls_mpi *`) is [`BigNum`], a
//!   little-endian `u32` limb big unsigned integer. `FF_DH`'s pointer fields
//!   are `Option<BigNum>`; `None` is the C `NULL` (`FF_DH` starts zeroed).
//! * `bn_modexp()` is implemented with Montgomery multiplication for odd
//!   moduli (the fixed prime `P1024` is odd) and generic square-and-multiply
//!   otherwise; the mathematical result is identical to GMP
//!   `mpz_powm()` / OpenSSL `BN_mod_exp()`.
//! * `bn_random()` follows the GMP backend literally: it loops
//!   `bits = num_bits; bits > 0; bits -= 32` doing `bn <<= 32;
//!   bn += av_get_random_seed();` and then `bn &= (1 << num_bits) - 1`.
//!   [`ff_dh_generate_public_key_with_random`] is the replay hook with a
//!   caller-supplied seed callback; [`ff_dh_generate_public_key`] uses
//!   [`rustmpeg_util::random_seed::av_get_random_seed`].
//! * `ff_dh_free()` takes `&mut Option<FF_DH>` and sets it to `None`,
//!   matching the `av_*_free(&mut Option<T>)` convention in this workspace.
//!
//! # Documented skips
//!
//! * Allocation failures (`AVERROR(ENOMEM)` from `bn_new`, `dh_new`,
//!   `bn_hex2bn`) are not representable with Rust `Vec`/`Option`; the checks
//!   that would observe them always succeed.
//! * The OpenSSL/gcrypt/mbedtls backend branches of `bn_*` are replaced by
//!   the single Rust [`BigNum`] implementation. The observable differences
//!   between those backends (random source, and whether `bn_bn2bin` zero-pads
//!   the output buffer) are resolved in favour of the GMP/mbedtls semantics:
//!   the secret key buffer is zero-filled before the big-endian value is
//!   written right-aligned.
//! * Network/protocol servers (the RTMP/RTMPE protocol) are out of scope;
//!   only the pure-CPU Diffie-Hellman helper layer of `rtmpdh.c` is ported.
//!
//! # Traps
//!
//! * `ff_dh_generate_public_key()` appears to retry in a `while (!ret)` loop,
//!   but `ret` is overwritten with `AVERROR(EINVAL)` by
//!   `dh_is_valid_public_key()` on failure, so the loop executes at most
//!   once and returns `AVERROR(EINVAL)` on an invalid public key (it does
//!   not retry). For `P1024` with `g = 2`, `2^Q mod P == 1`, so all
//!   generated public keys are valid in practice.
//! * `dh_is_valid_public_key()`'s comment says `bn = p - 2`, but the code
//!   copies `p` and calls `bn_sub_word(bn, 1)` -- it rejects `y == 1` and
//!   `y == p - 1` (accepted range is `[2, p - 2]`), and then requires
//!   `y^Q mod P == 1`.
//! * `dh_generate_key()` derives `num_bytes = bn_num_bytes(p) - 1` (127 for
//!   `P1024`) and randomizes `8 * num_bytes` = 1016 bits, not the full
//!   1024-bit prime size.
//! * `ff_dh_write_public_key()` returns `AVERROR(EINVAL)` when the public key
//!   is zero/absent (`bn_num_bytes == 0`) or does not fit the buffer.
//! * `ff_dh_compute_shared_secret_key()` returns the requested
//!   `secret_key_len` (the slice length) on success, not the number of
//!   significant secret bytes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::ffi::c_long;
use std::fmt::Write as _;

use rustmpeg_util::error::averror;
use rustmpeg_util::random_seed::av_get_random_seed;

use crate::errno::{EINVAL, ENOMEM};

/// `P1024`: the 1024-bit safe prime used by the RTMPE handshake.
pub const P1024: &str = concat!(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1",
    "29024E088A67CC74020BBEA63B139B22514A08798E3404DD",
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245",
    "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED",
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE65381",
    "FFFFFFFFFFFFFFFF"
);

/// `Q1024`: `(P1024 - 1) / 2`, the Sophie-Germain prime subgroup order.
pub const Q1024: &str = concat!(
    "7FFFFFFFFFFFFFFFE487ED5110B4611A62633145C06E0E68",
    "948127044533E63A0105DF531D89CD9128A5043CC71A026E",
    "F7CA8CD9E69D218D98158536F92F8A1BA7F09AB6B6A8E122",
    "F242DABB312F3F637A262174D31BF6B585FFAE5B7A035BF6",
    "F71C35FDAD44CFD2D74F9208BE258FF324943328F67329C0",
    "FFFFFFFFFFFFFFFF"
);

/// `MAX_BYTES` (`rtmpdh.c`).
pub const MAX_BYTES: usize = 18000;

/// Arbitrary-precision unsigned big number (the C `FFBigNum` backend type).
///
/// Limbs are little-endian base 2^32 with no trailing zero limbs; the value
/// zero is the empty limb vector.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BigNum {
    limbs: Vec<u32>,
}

impl BigNum {
    /// The value zero.
    #[must_use]
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    /// Construct a big number from a `u64`.
    #[must_use]
    pub fn from_u64(value: u64) -> Self {
        let mut limbs = Vec::new();
        if value != 0 {
            limbs.push(value as u32);
            let high = (value >> 32) as u32;
            if high != 0 {
                limbs.push(high);
            }
        }
        Self { limbs }
    }

    /// Construct a big number from big-endian bytes (`bn_bin2bn`).
    ///
    /// An empty slice produces zero.
    #[must_use]
    pub fn from_bytes_be(bytes: &[u8]) -> Self {
        let mut limbs = Vec::with_capacity(bytes.len().div_ceil(4));
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(4);
            let mut limb = 0u32;
            for &b in &bytes[start..end] {
                limb = (limb << 8) | u32::from(b);
            }
            limbs.push(limb);
            end = start;
        }
        let mut n = Self { limbs };
        n.normalize();
        n
    }

    /// Construct a big number from a hexadecimal string (`bn_hex2bn`).
    ///
    /// Returns `None` for an empty string or a non-hexadecimal character
    /// (matching the `0` success flag of `mpz_set_str` / `BN_hex2bn`).
    /// Leading zeroes are accepted.
    #[must_use]
    pub fn from_hex(hex: &str) -> Option<Self> {
        if hex.is_empty() {
            return None;
        }
        let bytes = hex.as_bytes();
        let mut limbs = Vec::with_capacity(bytes.len().div_ceil(8));
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(8);
            let mut limb = 0u32;
            for &c in &bytes[start..end] {
                let digit = match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    b'A'..=b'F' => c - b'A' + 10,
                    _ => return None,
                };
                limb = (limb << 4) | u32::from(digit);
            }
            limbs.push(limb);
            end = start;
        }
        let mut n = Self { limbs };
        n.normalize();
        Some(n)
    }

    #[inline]
    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// Number of significant bits (0 for zero).
    #[must_use]
    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    /// `bn_num_bytes()`: `(bit_len + 7) / 8` (0 for zero).
    #[must_use]
    pub fn num_bytes(&self) -> usize {
        let bits = self.bit_len();
        if bits == 0 {
            0
        } else {
            bits.div_ceil(8)
        }
    }

    #[inline]
    fn bit(&self, index: usize) -> bool {
        let limb = index / 32;
        let bit = index % 32;
        self.limbs
            .get(limb)
            .is_some_and(|v| ((v >> bit) & 1) != 0)
    }

    /// `bn_cmp()`: returns `-1`, `0` or `1` with the C comparator sign.
    #[must_use]
    pub fn cmp_big(&self, other: &Self) -> i32 {
        if self.limbs.len() != other.limbs.len() {
            return if self.limbs.len() < other.limbs.len() {
                -1
            } else {
                1
            };
        }
        for i in (0..self.limbs.len()).rev() {
            if self.limbs[i] != other.limbs[i] {
                return if self.limbs[i] < other.limbs[i] {
                    -1
                } else {
                    1
                };
            }
        }
        0
    }

    /// Minimal big-endian byte representation (`bn_bn2bin` without padding).
    ///
    /// Zero produces an empty vector.
    #[must_use]
    pub fn to_bytes_be(&self) -> Vec<u8> {
        if self.is_zero() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.num_bytes());
        let top = *self.limbs.last().unwrap_or(&0);
        let top_bytes = top.to_be_bytes();
        let skip = top_bytes.iter().position(|&b| b != 0).unwrap_or(3);
        out.extend_from_slice(&top_bytes[skip..]);
        for i in (0..self.limbs.len() - 1).rev() {
            out.extend_from_slice(&self.limbs[i].to_be_bytes());
        }
        out
    }

    /// Uppercase hexadecimal representation (`"0"` for zero).
    #[must_use]
    pub fn to_hex(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut s = String::with_capacity(self.limbs.len() * 8);
        for (i, &limb) in self.limbs.iter().enumerate().rev() {
            if i == self.limbs.len() - 1 {
                let _ = write!(&mut s, "{limb:X}");
            } else {
                let _ = write!(&mut s, "{limb:08X}");
            }
        }
        s
    }

    /// `bn_set_word(bn, w)` / `bn_add_word`: add a 32-bit word.
    fn add_word(&mut self, word: u32) {
        let mut carry = u64::from(word);
        let mut i = 0usize;
        while carry != 0 {
            if i == self.limbs.len() {
                self.limbs.push(0);
            }
            let sum = u64::from(self.limbs[i]) + carry;
            self.limbs[i] = sum as u32;
            carry = sum >> 32;
            i += 1;
        }
    }

    /// `bn_sub_word(bn, w)`: subtract a 32-bit word in place.
    ///
    /// The C callers only subtract from values larger than `w` (e.g.
    /// `p - 1`); an underflow is not representable as a negative GMP value
    /// and simply wraps modulo `2^(32 * limbs)`.
    fn sub_word(&mut self, word: u32) {
        let mut borrow = word;
        let mut i = 0usize;
        while borrow != 0 && i < self.limbs.len() {
            let (value, overflow) = self.limbs[i].overflowing_sub(borrow);
            self.limbs[i] = value;
            borrow = u32::from(overflow);
            i += 1;
        }
        self.normalize();
    }

    /// Subtract `other` in place (caller guarantees `self >= other`, or
    /// expects subtraction modulo `2^(32 * max(limbs))`).
    ///
    /// The limb vector is padded to the longer operand first: Montgomery
    /// reduction relies on the modular wrap-around when `t[n] == 1` and the
    /// lower n limbs are numerically smaller than the modulus.
    fn sub_assign(&mut self, other: &Self) {
        if self.limbs.len() < other.limbs.len() {
            self.limbs.resize(other.limbs.len(), 0);
        }
        let mut borrow = 0u64;
        for i in 0..self.limbs.len() {
            let rhs = u64::from(other.limbs.get(i).copied().unwrap_or(0)) + borrow;
            let lhs = u64::from(self.limbs[i]);
            if lhs >= rhs {
                self.limbs[i] = (lhs - rhs) as u32;
                borrow = 0;
            } else {
                self.limbs[i] = ((1u64 << 32) + lhs - rhs) as u32;
                borrow = 1;
            }
        }
        self.normalize();
    }

    /// Shift left by one bit.
    fn shl1(&mut self) {
        let mut carry = 0u32;
        for limb in &mut self.limbs {
            let next_carry = *limb >> 31;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    /// Shift left by one 32-bit limb (multiply by 2^32).
    fn shl32_assign(&mut self) {
        if !self.limbs.is_empty() {
            self.limbs.insert(0, 0);
        }
    }

    /// Shift left by `limbs` limbs (multiply by `2^(32 * limbs)`).
    fn shl_limbs(&self, count: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let mut limbs = vec![0u32; count];
        limbs.extend_from_slice(&self.limbs);
        Self { limbs }
    }

    /// Keep only the low `num_bits` bits (`mpz_fdiv_r_2exp(bn, bn, num_bits)`).
    fn mask_bits(&mut self, num_bits: usize) {
        let full = num_bits / 32;
        let rem = num_bits % 32;
        let total = if rem > 0 { full + 1 } else { full };
        if self.limbs.len() > total {
            self.limbs.truncate(total);
        }
        if rem > 0 && self.limbs.len() == total {
            let mask = (1u32 << rem) - 1;
            let last = self.limbs.len() - 1;
            self.limbs[last] &= mask;
        }
        self.normalize();
    }

    /// Schoolbook multiplication.
    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut res = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &ai) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &bj) in other.limbs.iter().enumerate() {
                let idx = i + j;
                let sum = u64::from(res[idx]) + u64::from(ai) * u64::from(bj) + carry;
                res[idx] = sum as u32;
                carry = sum >> 32;
            }
            let mut idx = i + other.limbs.len();
            while carry != 0 {
                if idx == res.len() {
                    res.push(0);
                }
                let sum = u64::from(res[idx]) + carry;
                res[idx] = sum as u32;
                carry = sum >> 32;
                idx += 1;
            }
        }
        let mut n = Self { limbs: res };
        n.normalize();
        n
    }

    /// Remainder modulo `modulus` via binary long division.
    fn mod_rem(&self, modulus: &Self) -> Self {
        if modulus.is_zero() {
            return Self::zero();
        }
        if self.cmp_big(modulus) < 0 {
            return self.clone();
        }
        let mut r = Self::zero();
        let bits = self.bit_len();
        for i in (0..bits).rev() {
            r.shl1();
            if self.bit(i) {
                r.add_word(1);
            }
            if r.cmp_big(modulus) >= 0 {
                r.sub_assign(modulus);
            }
        }
        r
    }
}

/// `-m0^{-1} mod 2^32` for the Montgomery reduction.
fn mont_n0inv(m0: u32) -> u32 {
    let mut inv: u32 = 1;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(m0.wrapping_mul(inv)));
    }
    inv.wrapping_neg()
}

/// Montgomery multiplication `a * b * R^{-1} mod m` (`R = 2^(32 * n)`).
fn mont_mul(a: &BigNum, b: &BigNum, m: &BigNum, n0inv: u32) -> BigNum {
    let n = m.limbs.len();
    let mut t = vec![0u32; n + 2];

    for i in 0..n {
        let bi = u64::from(b.limbs.get(i).copied().unwrap_or(0));
        let mut carry = 0u64;
        for j in 0..n {
            let aj = u64::from(a.limbs.get(j).copied().unwrap_or(0));
            let sum = u64::from(t[j]) + aj * bi + carry;
            t[j] = sum as u32;
            carry = sum >> 32;
        }
        let sum = u64::from(t[n]) + carry;
        t[n] = sum as u32;
        t[n + 1] = (sum >> 32) as u32;

        let mprime = t[0].wrapping_mul(n0inv);
        let mut carry2 =
            (u64::from(t[0]) + u64::from(mprime) * u64::from(m.limbs[0])) >> 32;
        for j in 1..n {
            let sum = u64::from(t[j])
                + u64::from(mprime) * u64::from(m.limbs[j])
                + carry2;
            t[j - 1] = sum as u32;
            carry2 = sum >> 32;
        }
        let sum = u64::from(t[n]) + carry2;
        t[n - 1] = sum as u32;
        t[n] = t[n + 1] + (sum >> 32) as u32;
        t[n + 1] = 0;
    }

    let t_n = t[n];
    let mut result = BigNum {
        limbs: t[..n].to_vec(),
    };
    result.normalize();
    if t_n != 0 || result.cmp_big(m) >= 0 {
        result.sub_assign(m);
    }
    result
}

/// `bn_modexp(bn, y, q, p)`: `y^q mod p`.
fn bn_modexp(y: &BigNum, exp: &BigNum, p: &BigNum) -> BigNum {
    if p.is_zero() {
        return BigNum::zero();
    }
    let one = BigNum::from_u64(1);
    if exp.is_zero() {
        // 1 mod p
        return one.mod_rem(p);
    }

    if (p.limbs[0] & 1) == 1 {
        let n = p.limbs.len();
        let n0inv = mont_n0inv(p.limbs[0]);
        let one_m = one.shl_limbs(n).mod_rem(p);
        let base_m = y.shl_limbs(n).mod_rem(p);
        let mut acc = one_m;
        let bits = exp.bit_len();
        for i in (0..bits).rev() {
            acc = mont_mul(&acc, &acc, p, n0inv);
            if exp.bit(i) {
                acc = mont_mul(&acc, &base_m, p, n0inv);
            }
        }
        return mont_mul(&acc, &one, p, n0inv);
    }

    let mut result = one.mod_rem(p);
    let base = y.mod_rem(p);
    let bits = exp.bit_len();
    for i in (0..bits).rev() {
        result = result.mul(&result).mod_rem(p);
        if exp.bit(i) {
            result = result.mul(&base).mod_rem(p);
        }
    }
    result
}

/// `FF_DH` (`libavformat/rtmpdh.h`).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FF_DH {
    /// `FFBigNum p`.
    pub p: Option<BigNum>,
    /// `FFBigNum g`.
    pub g: Option<BigNum>,
    /// `FFBigNum pub_key`.
    pub pub_key: Option<BigNum>,
    /// `FFBigNum priv_key`.
    pub priv_key: Option<BigNum>,
    /// `long length`.
    pub length: c_long,
}

/// `bn_random(bn, num_bits)` with the GMP backend's `av_get_random_seed()`
/// loop.
fn bn_random(bn: &mut BigNum, num_bits: usize, random: &mut dyn FnMut() -> u32) {
    bn.limbs.clear();
    let mut bits = num_bits as i64;
    while bits > 0 {
        // mpz_mul_2exp(bn, bn, 32);
        bn.shl32_assign();
        // mpz_add_ui(bn, bn, av_get_random_seed());
        let seed = random();
        bn.add_word(seed);
        bits -= 32;
    }
    // mpz_fdiv_r_2exp(bn, bn, num_bits);
    bn.mask_bits(num_bits);
}

/// `dh_generate_key(FF_DH *dh)`.
fn dh_generate_key(dh: &mut FF_DH, random: &mut dyn FnMut() -> u32) -> bool {
    let Some(p) = dh.p.clone() else {
        return false;
    };

    // int num_bytes = bn_num_bytes(dh->p) - 1;
    let num_bytes = p.num_bytes() as i64 - 1;
    if num_bytes <= 0 || num_bytes > MAX_BYTES as i64 {
        return false;
    }

    let mut priv_key = BigNum::zero();
    // bn_random(dh->priv_key, 8 * num_bytes);
    bn_random(&mut priv_key, (8 * num_bytes) as usize, random);
    dh.priv_key = Some(priv_key);

    let Some(g) = dh.g.clone() else {
        return false;
    };
    let Some(priv_ref) = dh.priv_key.as_ref() else {
        return false;
    };
    // bn_modexp(dh->pub_key, dh->g, dh->priv_key, dh->p);
    let pub_key = bn_modexp(&g, priv_ref, &p);
    dh.pub_key = Some(pub_key);

    true
}

/// `dh_compute_key(FF_DH *dh, FFBigNum pub_key_bn,
/// uint32_t secret_key_len, uint8_t *secret_key)`.
fn dh_compute_key(dh: &FF_DH, pub_key_bn: &BigNum, secret_key: &mut [u8]) -> i32 {
    let (Some(p), Some(priv_key)) = (dh.p.as_ref(), dh.priv_key.as_ref()) else {
        return averror(EINVAL);
    };

    let k = bn_modexp(pub_key_bn, priv_key, p);

    // bn_bn2bin(k, secret_key, secret_key_len): GMP/mbedtls zero-fill the
    // buffer and write the big-endian value right-aligned when it fits.
    secret_key.fill(0);
    let bytes = k.to_bytes_be();
    if bytes.len() <= secret_key.len() {
        let offset = secret_key.len() - bytes.len();
        secret_key[offset..].copy_from_slice(&bytes);
    }

    // Return the length of the shared secret key like DH_compute_key.
    secret_key.len() as i32
}

/// `dh_is_valid_public_key(FFBigNum y, FFBigNum p, FFBigNum q)`.
fn dh_is_valid_public_key(y: &BigNum, p: &BigNum, q: &BigNum) -> i32 {
    let one = BigNum::from_u64(1);

    // y must lie in [2, p - 1] (the code rejects y == 1 and y == p - 1).
    if y.cmp_big(&one) == 0 {
        return averror(EINVAL);
    }

    // bn = p; bn_sub_word(bn, 1);
    let mut bn = p.clone();
    bn.sub_word(1);
    if y.cmp_big(&bn) == 0 {
        return averror(EINVAL);
    }

    // y^q mod p must equal 1
    let bn = bn_modexp(y, q, p);
    if bn.cmp_big(&one) != 0 {
        return averror(EINVAL);
    }

    0
}

/// `ff_dh_init(int key_len)`: allocate a Diffie-Hellman context with
/// `p = P1024`, `g = 2` and `length = key_len`.
///
/// Returns `None` where C returns `NULL` (the allocation-failure paths are
/// not reachable in Rust).
#[must_use]
pub fn ff_dh_init(key_len: i32) -> Option<FF_DH> {
    let p = BigNum::from_hex(P1024)?;
    let g = BigNum::from_u64(2);

    Some(FF_DH {
        p: Some(p),
        g: Some(g),
        pub_key: None,
        priv_key: None,
        length: key_len as c_long,
    })
}

/// `ff_dh_free(FF_DH *dh)`: release the context and set it to `None`.
pub fn ff_dh_free(dh: &mut Option<FF_DH>) {
    *dh = None;
}

/// `ff_dh_generate_public_key(FF_DH *dh)`: generate a random private key and
/// the matching public key `g^priv mod p`, then validate it.
///
/// Returns `0` on success or a negative `AVERROR` (`AVERROR(EINVAL)` when
/// generation or validation fails).
pub fn ff_dh_generate_public_key(dh: &mut FF_DH) -> i32 {
    let mut random = || av_get_random_seed();
    ff_dh_generate_public_key_with_random(dh, &mut random)
}

/// Deterministic replay hook for [`ff_dh_generate_public_key`]: identical to
/// the GMP backend, but `random` supplies the 32-bit words returned by
/// `av_get_random_seed()` in `bn_random()`.
pub fn ff_dh_generate_public_key_with_random(
    dh: &mut FF_DH,
    random: &mut dyn FnMut() -> u32,
) -> i32 {
    let mut ret = 0i32;

    // while (!ret) { ... if (!ret) break; }
    while ret == 0 {
        // if (!dh_generate_key(dh)) return AVERROR(EINVAL);
        if !dh_generate_key(dh, random) {
            return averror(EINVAL);
        }

        // bn_hex2bn(q1, Q1024, ret);
        let Some(q1) = BigNum::from_hex(Q1024) else {
            return averror(ENOMEM);
        };

        // ret = dh_is_valid_public_key(dh->pub_key, dh->p, q1);
        let (Some(pub_key), Some(p)) = (dh.pub_key.as_ref(), dh.p.as_ref()) else {
            return averror(EINVAL);
        };
        ret = dh_is_valid_public_key(pub_key, p, &q1);

        // if (!ret) break;
        if ret == 0 {
            break;
        }
    }

    ret
}

/// `ff_dh_write_public_key(FF_DH *dh, uint8_t *pub_key, int pub_key_len)`:
/// write the big-endian public key right-aligned into `pub_key`, zero-filling
/// the leading bytes.
///
/// Returns `0` on success or `AVERROR(EINVAL)` when the public key is absent,
/// zero, or larger than the supplied buffer.
pub fn ff_dh_write_public_key(dh: &FF_DH, pub_key: &mut [u8]) -> i32 {
    let Some(pk) = dh.pub_key.as_ref() else {
        return averror(EINVAL);
    };

    // len = bn_num_bytes(dh->pub_key);
    let len = pk.num_bytes();
    // if (len <= 0 || len > pub_key_len) return AVERROR(EINVAL);
    if len == 0 || len > pub_key.len() {
        return averror(EINVAL);
    }

    // memset(pub_key, 0, pub_key_len);
    pub_key.fill(0);
    let bytes = pk.to_bytes_be();
    let offset = pub_key.len() - len;
    pub_key[offset..offset + len].copy_from_slice(&bytes);

    0
}

/// `ff_dh_compute_shared_secret_key(FF_DH *dh, const uint8_t *pub_key,
/// int pub_key_len, uint8_t *secret_key, int secret_key_len)`.
///
/// Validates the peer public key (`y^Q mod P == 1`) and computes the shared
/// secret `pub_key^priv_key mod P` into `secret_key`. Returns the requested
/// secret length (the `secret_key` slice length) on success or a negative
/// `AVERROR` (`AVERROR(EINVAL)` for an invalid public key).
pub fn ff_dh_compute_shared_secret_key(
    dh: &FF_DH,
    pub_key: &[u8],
    secret_key: &mut [u8],
) -> i32 {
    // bn_bin2bn(pub_key_bn, pub_key, pub_key_len);
    let pub_key_bn = BigNum::from_bytes_be(pub_key);

    // bn_hex2bn(q1, Q1024, ret);
    let Some(q1) = BigNum::from_hex(Q1024) else {
        return averror(ENOMEM);
    };

    let Some(p) = dh.p.as_ref() else {
        return averror(EINVAL);
    };

    // when the public key is valid compute the shared secret key
    let ret = dh_is_valid_public_key(&pub_key_bn, p, &q1);
    if ret < 0 {
        return ret;
    }

    let ret = dh_compute_key(dh, &pub_key_bn, secret_key);
    if ret < 0 {
        return averror(EINVAL);
    }

    ret
}
