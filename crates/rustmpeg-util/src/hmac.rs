//! `libavutil/hmac.c` + `hmac.h` (release/9.1) port: keyed-hash message
//! authentication over the MD5/SHA-1/SHA-2 hashes of [`crate::hashes`].
//!
//! [`AVHMAC`] mirrors the C context: the block/digest lengths, the 128-byte
//! key scratch and its length, plus the hash state. The C `void *hash` with
//! `init`/`update`/`final` function pointers becomes the [`HmacHash`] enum,
//! whose variants are exactly the upstream per-algorithm init wrappers
//! (`md5_init`, `sha160_init`, `sha224_init`, `sha256_init`,
//! `sha512384_init`, `sha512512_init`).
//!
//! The C key handling is preserved: a key longer than the block size is
//! hashed first (and only `hashlen` bytes are kept), then the inner/outer
//! pads are built from `keylen` bytes of `key` XOR `0x36`/`0x5C` and `0x36`/
//! `0x5C` fill. [`av_hmac_final`] returns `AVERROR(EINVAL)` when the output
//! slice is shorter than the digest and otherwise writes the digest into it.

use crate::error::averror;
use crate::hashes::{
    av_md5_final, av_md5_init, av_md5_update, av_sha512_final, av_sha512_init, av_sha512_update,
    av_sha_final, av_sha_init, av_sha_update, AvMd5, AvSha, AvSha512,
};

/// `MAX_HASHLEN` (`hmac.c`): size of the largest digest, for caller buffers.
pub const MAX_HASHLEN: usize = 64;
/// `MAX_BLOCKLEN` (`hmac.c`).
const MAX_BLOCKLEN: usize = 128;

/// `enum AVHMACType` (`hmac.h`).
#[allow(non_camel_case_types)] // the C names are the API
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AVHMACType {
    AV_HMAC_MD5 = 0,
    AV_HMAC_SHA1 = 1,
    AV_HMAC_SHA224 = 2,
    AV_HMAC_SHA256 = 3,
    AV_HMAC_SHA384 = 4,
    AV_HMAC_SHA512 = 5,
}

/// The hash context held by [`AVHMAC`] (C: `void *hash` plus the selected
/// init/update/final function pointers).
#[derive(Debug, Clone)]
enum HmacHash {
    Md5(AvMd5),
    Sha160(AvSha),
    Sha224(AvSha),
    Sha256(AvSha),
    Sha384(AvSha512),
    Sha512(AvSha512),
}

impl HmacHash {
    fn init(&mut self) {
        match self {
            HmacHash::Md5(c) => av_md5_init(c),
            HmacHash::Sha160(c) => {
                av_sha_init(c, 160);
            }
            HmacHash::Sha224(c) => {
                av_sha_init(c, 224);
            }
            HmacHash::Sha256(c) => {
                av_sha_init(c, 256);
            }
            HmacHash::Sha384(c) => {
                av_sha512_init(c, 384);
            }
            HmacHash::Sha512(c) => {
                av_sha512_init(c, 512);
            }
        }
    }

    fn update(&mut self, src: &[u8]) {
        match self {
            HmacHash::Md5(c) => av_md5_update(c, src),
            HmacHash::Sha160(c) | HmacHash::Sha224(c) | HmacHash::Sha256(c) => {
                av_sha_update(c, src)
            }
            HmacHash::Sha384(c) | HmacHash::Sha512(c) => av_sha512_update(c, src),
        }
    }

    fn finalize(&mut self, dst: &mut [u8]) {
        match self {
            HmacHash::Md5(c) => av_md5_final(c, dst),
            HmacHash::Sha160(c) | HmacHash::Sha224(c) | HmacHash::Sha256(c) => av_sha_final(c, dst),
            HmacHash::Sha384(c) | HmacHash::Sha512(c) => av_sha512_final(c, dst),
        }
    }
}

/// `AVHMAC` (`hmac.c`): the hash state, block/digest sizes and the
/// (possibly hashed) key.
#[derive(Debug, Clone)]
pub struct AVHMAC {
    hash: HmacHash,
    /// `int blocklen`.
    pub blocklen: i32,
    /// `int hashlen`.
    pub hashlen: i32,
    /// `uint8_t key[MAX_BLOCKLEN]`.
    key: [u8; MAX_BLOCKLEN],
    /// `int keylen`.
    keylen: i32,
}

/// `av_hmac_alloc()`: allocate a context for `type`, or `None` (C `NULL`)
/// for an unknown type.
#[must_use]
pub fn av_hmac_alloc(type_: AVHMACType) -> Option<AVHMAC> {
    let (blocklen, hashlen, hash) = match type_ {
        AVHMACType::AV_HMAC_MD5 => (64, 16, HmacHash::Md5(AvMd5::zeroed())),
        AVHMACType::AV_HMAC_SHA1 => (64, 20, HmacHash::Sha160(AvSha::zeroed())),
        AVHMACType::AV_HMAC_SHA224 => (64, 28, HmacHash::Sha224(AvSha::zeroed())),
        AVHMACType::AV_HMAC_SHA256 => (64, 32, HmacHash::Sha256(AvSha::zeroed())),
        AVHMACType::AV_HMAC_SHA384 => (128, 48, HmacHash::Sha384(AvSha512::zeroed())),
        AVHMACType::AV_HMAC_SHA512 => (128, 64, HmacHash::Sha512(AvSha512::zeroed())),
    };
    Some(AVHMAC {
        hash,
        blocklen,
        hashlen,
        key: [0; MAX_BLOCKLEN],
        keylen: 0,
    })
}

/// `av_hmac_free()`: drop the context (C frees it and clears the pointer).
pub fn av_hmac_free(c: &mut Option<AVHMAC>) {
    *c = None;
}

/// `av_hmac_init()`: absorb the key into the inner pad state.
pub fn av_hmac_init(c: &mut AVHMAC, key: &[u8]) {
    let mut block = [0u8; MAX_BLOCKLEN];
    if key.len() > c.blocklen as usize {
        c.hash.init();
        c.hash.update(key);
        let hashlen = c.hashlen as usize;
        let mut hashed_key = [0u8; MAX_BLOCKLEN];
        c.hash.finalize(&mut hashed_key[..hashlen]);
        c.key[..hashlen].copy_from_slice(&hashed_key[..hashlen]);
        c.keylen = c.hashlen;
    } else {
        c.key[..key.len()].copy_from_slice(key);
        c.keylen = key.len() as i32;
    }
    c.hash.init();
    for i in 0..c.keylen as usize {
        block[i] = c.key[i] ^ 0x36;
    }
    for i in c.keylen as usize..c.blocklen as usize {
        block[i] = 0x36;
    }
    let blocklen = c.blocklen as usize;
    c.hash.update(&block[..blocklen]);
}

/// `av_hmac_update()`: feed message data.
pub fn av_hmac_update(c: &mut AVHMAC, data: &[u8]) {
    c.hash.update(data);
}

/// `av_hmac_final()`: finish the digest into `out`. Returns `hashlen`, or
/// `AVERROR(EINVAL)` when `out` is shorter than the digest.
pub fn av_hmac_final(c: &mut AVHMAC, out: &mut [u8]) -> i32 {
    let mut block = [0u8; MAX_BLOCKLEN];
    if out.len() < c.hashlen as usize {
        return averror(22);
    }
    let hashlen = c.hashlen as usize;
    c.hash.finalize(out);
    c.hash.init();
    for i in 0..c.keylen as usize {
        block[i] = c.key[i] ^ 0x5C;
    }
    for i in c.keylen as usize..c.blocklen as usize {
        block[i] = 0x5C;
    }
    let blocklen = c.blocklen as usize;
    c.hash.update(&block[..blocklen]);
    c.hash.update(&out[..hashlen]);
    c.hash.finalize(out);
    c.hashlen
}

/// `av_hmac_calc()`: one-shot init/update/final.
pub fn av_hmac_calc(c: &mut AVHMAC, data: &[u8], key: &[u8], out: &mut [u8]) -> i32 {
    av_hmac_init(c, key);
    av_hmac_update(c, data);
    av_hmac_final(c, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(d: &[u8]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn rfc2202_md5_and_sha1() {
        // RFC 2202 test case 1 (the key is hashlen bytes long).
        let data = b"Hi There";
        let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_MD5).unwrap();
        let mut out = [0u8; MAX_HASHLEN];
        let n = av_hmac_calc(&mut h, data, &[0x0bu8; 16], &mut out);
        assert_eq!(n, 16);
        assert_eq!(hex(&out[..n as usize]), "9294727a3638bb1c13f48ef8158bfc9d");

        let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_SHA1).unwrap();
        let n = av_hmac_calc(&mut h, data, &[0x0bu8; 20], &mut out);
        assert_eq!(n, 20);
        assert_eq!(
            hex(&out[..n as usize]),
            "b617318655057264e28bc0b6fb378c8ef146be00"
        );
    }

    #[test]
    fn rfc4231_sha256_and_sha512() {
        // RFC 4231 test case 2: key "Jefe", data "what do ya want for nothing?".
        let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_SHA256).unwrap();
        let mut out = [0u8; MAX_HASHLEN];
        let n = av_hmac_calc(&mut h, b"what do ya want for nothing?", b"Jefe", &mut out);
        assert_eq!(n, 32);
        assert_eq!(
            hex(&out[..n as usize]),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_SHA512).unwrap();
        let n = av_hmac_calc(&mut h, b"what do ya want for nothing?", b"Jefe", &mut out);
        assert_eq!(n, 64);
        assert_eq!(
            hex(&out[..n as usize]),
            "164b7a7bfcf819e2e395fbe73b56e0a387bd64222e831fd610270cd7ea250554\
             9758bf75c05a994a6d034f65f8f0e6fdcaeab1a34d4a6b4b636e070a38bce737"
        );
    }

    #[test]
    fn long_key_is_hashed_and_short_output_rejected() {
        let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_SHA384).unwrap();
        let key = [0xaau8; 131];
        let mut out = [0u8; MAX_HASHLEN];
        assert_eq!(av_hmac_calc(&mut h, b"data", &key, &mut out), 48);

        av_hmac_init(&mut h, &key);
        av_hmac_update(&mut h, b"data");
        let mut short = [0u8; 47];
        assert_eq!(av_hmac_final(&mut h, &mut short), averror(22));
    }
}
