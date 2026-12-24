//! `libavformat/srtp.c` + `libavformat/srtp.h` -- SRTP encryption/decryption
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `struct SRTPContext` as [`SRTPContext`]
//! - `ff_srtp_free` as [`ff_srtp_free`]
//! - `ff_srtp_set_crypto` as [`ff_srtp_set_crypto`]
//! - `ff_srtp_decrypt` as [`ff_srtp_decrypt`]
//! - `ff_srtp_encrypt` as [`ff_srtp_encrypt`]
//! - the static helpers `encrypt_counter`, `derive_key` and `create_iv`
//!
//! # Rust model
//!
//! * `AVAES *aes` and `AVHMAC *hmac` are `Option<AVAES>` / `Option<AVHMAC>`;
//!   `None` is the C `NULL`.
//! * `uint8_t *buf` / `const uint8_t *in` + `int lenptr` are slices; the
//!   caller must provide the C buffer size (the C code trusts `*lenptr` and
//!   `outlen`). `outlen` is kept as an explicit parameter like C.
//! * `av_base64_decode(buf, params, sizeof(buf))` uses the local
//!   [`rustmpeg_util::hashes::av_base64_decode`], whose 30-byte output buffer
//!   is modelled by `[0u8; 30]`.
//! * AES and HMAC use [`rustmpeg_util::aes`] and [`rustmpeg_util::hmac`].
//!
//! # Documented skips
//!
//! * The two `av_log(NULL, AV_LOG_WARNING, ...)` messages in
//!   `ff_srtp_set_crypto` ("SRTP Crypto suite %s not supported\n" and
//!   "Incorrect amount of SRTP params\n") and the "HMAC mismatch\n" warning in
//!   `ff_srtp_decrypt` are not emitted (no log callback is threaded through
//!   this crate).
//! * Allocation failure (`AVERROR(ENOMEM)`) in `ff_srtp_set_crypto` cannot
//!   happen with Rust `Option`s; the check `if (!s->aes || !s->hmac)` is kept
//!   but is always false.
//! * Calling `ff_srtp_decrypt`/`ff_srtp_encrypt` on a context with no crypto
//!   set (C would dereference `NULL`) returns `AVERROR(EINVAL)` here.
//! * Network/protocol servers (the `srtp` protocol and `rtpdec`/`rtpproto`
//!   socket I/O) are out of scope; only the pure-CPU SRTP crypto helpers of
//!   `srtp.c` are ported.
//!
//! # Traps
//!
//! * `ff_srtp_free` only clears `aes` and `hmac`; it does NOT reset
//!   `rtp_hmac_size`, `rtcp_hmac_size`, the derived keys or the sequence /
//!   ROC state.
//! * `ff_srtp_set_crypto` updates the HMAC sizes BEFORE validating the base64
//!   params, so an invalid params string leaves the context freed but with the
//!   new suite's HMAC sizes and the old key material.
//! * `ff_srtp_decrypt` updates `*lenptr` to `len - hmac_size` (and, for RTCP,
//!   minus 4) BEFORE validating the RTP header length; on short packets the
//!   length is modified even though `AVERROR_INVALIDDATA` is returned.
//! * For RTP, `*lenptr` after a successful decrypt still includes the RTP
//!   header (plus CSRC and extension header); the header is not stripped.
//! * For RTCP with the encryption flag (`0x80000000`) clear, the function
//!   returns 0 after updating `*lenptr` (to `len - hmac_size - 4`) and does
//!   not decrypt.
//! * `ff_srtp_encrypt` returns `0` (not an error) when `len + padding >
//!   outlen`.
//! * The sequence-number (ROC) logic uses the uninitialised `seq_largest` /
//!   `roc` values from the first packet; the port initialises them to 0
//!   because the C variables are only read after being assigned in the same
//!   branch.
//! * In `ff_srtp_encrypt`, the ROC is bumped when `seq < s->seq_largest`
//!   (strictly less), and `seq_largest` starts at 0.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_util::aes::{AVAES, av_aes_alloc, av_aes_crypt, av_aes_init};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::hashes::av_base64_decode;
use rustmpeg_util::hmac::{AVHMAC, AVHMACType, av_hmac_alloc, av_hmac_final};

use crate::errno::EINVAL;
use crate::rtp::rtp_pt_is_rtcp;

/// `SRTPContext` (`srtp.h`).
#[derive(Debug, Clone, Default)]
pub struct SRTPContext {
    /// `struct AVAES *aes`.
    pub aes: Option<AVAES>,
    /// `struct AVHMAC *hmac`.
    pub hmac: Option<AVHMAC>,
    /// `int rtp_hmac_size`.
    pub rtp_hmac_size: i32,
    /// `int rtcp_hmac_size`.
    pub rtcp_hmac_size: i32,
    /// `uint8_t master_key[16]`.
    pub master_key: [u8; 16],
    /// `uint8_t master_salt[14]`.
    pub master_salt: [u8; 14],
    /// `uint8_t rtp_key[16]`.
    pub rtp_key: [u8; 16],
    /// `uint8_t rtcp_key[16]`.
    pub rtcp_key: [u8; 16],
    /// `uint8_t rtp_salt[14]`.
    pub rtp_salt: [u8; 14],
    /// `uint8_t rtcp_salt[14]`.
    pub rtcp_salt: [u8; 14],
    /// `uint8_t rtp_auth[20]`.
    pub rtp_auth: [u8; 20],
    /// `uint8_t rtcp_auth[20]`.
    pub rtcp_auth: [u8; 20],
    /// `int seq_largest`.
    pub seq_largest: i32,
    /// `int seq_initialized`.
    pub seq_initialized: i32,
    /// `uint32_t roc`.
    pub roc: u32,
    /// `uint32_t rtcp_index`.
    pub rtcp_index: u32,
}

/// `AV_RB32()` on a byte slice at `off`.
fn rb32(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// `AV_RB16()` on a byte slice at `off`.
fn rb16(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([buf[off], buf[off + 1]])
}

/// `AV_WB32()` on a byte slice at `off`.
fn wb32(buf: &mut [u8], off: usize, value: u32) {
    buf[off..off + 4].copy_from_slice(&value.to_be_bytes());
}

/// `ff_srtp_free(struct SRTPContext *s)` (`srtp.c`).
///
/// Frees the AES and HMAC contexts and nulls them. Like C, it does not reset
/// the HMAC sizes, keys, sequence state or RTCP index.
pub fn ff_srtp_free(s: &mut SRTPContext) {
    // av_freep(&s->aes);
    s.aes = None;
    // if (s->hmac) av_hmac_free(s->hmac);
    if s.hmac.is_some() {
        rustmpeg_util::hmac::av_hmac_free(&mut s.hmac);
    }
    // s->hmac = NULL;
    s.hmac = None;
}

/// `encrypt_counter(struct AVAES *aes, uint8_t *iv, uint8_t *outbuf,
/// int outlen)` (`srtp.c`, static): XOR the AES counter-mode keystream into
/// `outbuf`.
fn encrypt_counter(aes: &mut AVAES, iv: &mut [u8; 16], outbuf: &mut [u8]) {
    let mut outpos = 0usize;
    let mut i: u32 = 0;
    while outpos < outbuf.len() {
        let mut keystream = [0u8; 16];
        // AV_WB16(&iv[14], i);
        let index16 = (i & 0xffff) as u16;
        iv[14..16].copy_from_slice(&index16.to_be_bytes());
        // av_aes_crypt(aes, keystream, iv, 1, NULL, 0);
        let src = *iv;
        av_aes_crypt(aes, &mut keystream, &src, 1, None, false);
        let mut j = 0usize;
        while j < 16 && outpos < outbuf.len() {
            outbuf[outpos] ^= keystream[j];
            j += 1;
            outpos += 1;
        }
        i = i.wrapping_add(1);
    }
}

/// `derive_key(struct AVAES *aes, const uint8_t *salt, int label,
/// uint8_t *out, int outlen)` (`srtp.c`, static).
fn derive_key(aes: &mut AVAES, salt: &[u8; 14], label: i32, out: &mut [u8]) {
    let mut input = [0u8; 16];
    // memcpy(input, salt, 14);
    input[..14].copy_from_slice(salt);
    // Key derivation rate assumed to be zero
    // input[14 - 7] ^= label;
    input[14 - 7] ^= label as u8;
    out.fill(0);
    encrypt_counter(aes, &mut input, out);
}

/// `create_iv(uint8_t *iv, const uint8_t *salt, uint64_t index,
/// uint32_t ssrc)` (`srtp.c`, static).
fn create_iv(iv: &mut [u8; 16], salt: &[u8; 14], index: u64, ssrc: u32) {
    iv.fill(0);
    // AV_WB32(&iv[4], ssrc);
    wb32(iv, 4, ssrc);
    // AV_WB64(indexbuf, index);
    let indexbuf = index.to_be_bytes();
    // for (i = 0; i < 8; i++) // index << 16
    //     iv[6 + i] ^= indexbuf[i];
    for i in 0..8 {
        iv[6 + i] ^= indexbuf[i];
    }
    // for (i = 0; i < 14; i++)
    //     iv[i] ^= salt[i];
    for i in 0..14 {
        iv[i] ^= salt[i];
    }
}

/// `ff_srtp_set_crypto(struct SRTPContext *s, const char *suite,
/// const char *params)` (`srtp.c`).
///
/// Returns `0` on success or a negative `AVERROR` code (`-EINVAL` for an
/// unsupported suite or malformed base64 key/salt).
pub fn ff_srtp_set_crypto(s: &mut SRTPContext, suite: &str, params: &str) -> i32 {
    let mut buf = [0u8; 30];

    ff_srtp_free(s);

    // RFC 4568
    if suite == "AES_CM_128_HMAC_SHA1_80" || suite == "SRTP_AES128_CM_HMAC_SHA1_80" {
        s.rtp_hmac_size = 10;
        s.rtcp_hmac_size = 10;
    } else if suite == "AES_CM_128_HMAC_SHA1_32" {
        s.rtp_hmac_size = 4;
        s.rtcp_hmac_size = 4;
    } else if suite == "SRTP_AES128_CM_HMAC_SHA1_32" {
        // RFC 5764 section 4.1.2
        s.rtp_hmac_size = 4;
        s.rtcp_hmac_size = 10;
    } else {
        // av_log(NULL, AV_LOG_WARNING, "SRTP Crypto suite %s not supported\n", suite);
        return -EINVAL;
    }
    if av_base64_decode(&mut buf, params.as_bytes()) != buf.len() as i32 {
        // av_log(NULL, AV_LOG_WARNING, "Incorrect amount of SRTP params\n");
        return -EINVAL;
    }
    // MKI and lifetime not handled yet
    s.aes = Some(av_aes_alloc());
    s.hmac = av_hmac_alloc(AVHMACType::AV_HMAC_SHA1);
    if s.aes.is_none() || s.hmac.is_none() {
        return -crate::errno::ENOMEM;
    }
    s.master_key.copy_from_slice(&buf[..16]);
    s.master_salt.copy_from_slice(&buf[16..30]);

    // RFC 3711
    let _ = av_aes_init(s.aes.as_mut().unwrap(), &s.master_key, 128, 0);

    let salt = s.master_salt;
    derive_key(s.aes.as_mut().unwrap(), &salt, 0x00, &mut s.rtp_key);
    derive_key(s.aes.as_mut().unwrap(), &salt, 0x02, &mut s.rtp_salt);
    derive_key(s.aes.as_mut().unwrap(), &salt, 0x01, &mut s.rtp_auth);

    derive_key(s.aes.as_mut().unwrap(), &salt, 0x03, &mut s.rtcp_key);
    derive_key(s.aes.as_mut().unwrap(), &salt, 0x05, &mut s.rtcp_salt);
    derive_key(s.aes.as_mut().unwrap(), &salt, 0x04, &mut s.rtcp_auth);
    0
}

/// `ff_srtp_decrypt(struct SRTPContext *s, uint8_t *buf, int *lenptr)`
/// (`srtp.c`).
///
/// Verifies the HMAC, removes the authentication tag, decrypts the payload in
/// place and updates `*lenptr` exactly like C (see the module traps for the
/// exact length semantics).
pub fn ff_srtp_decrypt(s: &mut SRTPContext, buf: &mut [u8], lenptr: &mut i32) -> i32 {
    let mut iv = [0u8; 16];
    let mut hmac = [0u8; 20];
    let mut len = *lenptr;
    let mut seq_largest: i32 = 0;
    let mut roc: u32 = 0;
    let mut index: u64 = 0;

    // TODO: Missing replay protection

    if len < 2 {
        return AVERROR_INVALIDDATA;
    }

    let rtcp = rtp_pt_is_rtcp(i32::from(buf[1]));
    let hmac_size = if rtcp {
        s.rtcp_hmac_size
    } else {
        s.rtp_hmac_size
    };

    if len < hmac_size {
        return AVERROR_INVALIDDATA;
    }

    let Some(hmac_ctx) = s.hmac.as_mut() else {
        return -EINVAL;
    };

    // Authentication HMAC
    // av_hmac_init(s->hmac, rtcp ? s->rtcp_auth : s->rtp_auth, sizeof(s->rtp_auth));
    let auth_key: [u8; 20] = if rtcp { s.rtcp_auth } else { s.rtp_auth };
    rustmpeg_util::hmac::av_hmac_init(hmac_ctx, &auth_key);
    // If MKI is used, this should exclude the MKI as well
    // av_hmac_update(s->hmac, buf, len - hmac_size);
    rustmpeg_util::hmac::av_hmac_update(hmac_ctx, &buf[..(len - hmac_size) as usize]);

    if !rtcp {
        // int seq = AV_RB16(buf + 2);
        let seq = i32::from(rb16(buf, 2));
        // uint32_t v;
        let mut v: u32;
        // uint8_t rocbuf[4];

        // RFC 3711 section 3.3.1, appendix A
        // seq_largest = s->seq_initialized ? s->seq_largest : seq;
        seq_largest = if s.seq_initialized != 0 {
            s.seq_largest
        } else {
            seq
        };
        // v = roc = s->roc;
        roc = s.roc;
        v = roc;
        if seq_largest < 32768 {
            if seq - seq_largest > 32768 {
                v = roc.wrapping_sub(1);
            }
        } else if seq_largest - 32768 > seq {
            v = roc.wrapping_add(1);
        }
        if v == roc {
            seq_largest = seq_largest.max(seq);
        } else if v == roc.wrapping_add(1) {
            seq_largest = seq;
            roc = v;
        }
        // index = seq + (((uint64_t)v) << 16);
        index = seq as u64 + ((u64::from(v)) << 16);

        // AV_WB32(rocbuf, roc);
        // av_hmac_update(s->hmac, rocbuf, 4);
        let rocbuf = roc.to_be_bytes();
        rustmpeg_util::hmac::av_hmac_update(hmac_ctx, &rocbuf);
    }

    // av_hmac_final(s->hmac, hmac, sizeof(hmac));
    let _ = av_hmac_final(hmac_ctx, &mut hmac);
    // if (memcmp(hmac, buf + len - hmac_size, hmac_size)) {
    //     av_log(NULL, AV_LOG_WARNING, "HMAC mismatch\n");
    //     return AVERROR_INVALIDDATA;
    // }
    let tail_start = (len - hmac_size) as usize;
    let hsize = hmac_size.max(0) as usize;
    if hmac[..hsize] != buf[tail_start..tail_start + hsize] {
        return AVERROR_INVALIDDATA;
    }

    len -= hmac_size;
    *lenptr = len;

    if len < 12 {
        return AVERROR_INVALIDDATA;
    }

    let mut off = 0usize;
    if rtcp {
        // uint32_t srtcp_index = AV_RB32(buf + len - 4);
        let srtcp_index = rb32(buf, (len - 4) as usize);
        len -= 4;
        *lenptr = len;

        // ssrc = AV_RB32(buf + 4);
        let ssrc = rb32(buf, 4);
        // index = srtcp_index & 0x7fffffff;
        index = u64::from(srtcp_index & 0x7fff_ffff);

        // buf += 8;
        off += 8;
        // len -= 8;
        len -= 8;
        if srtcp_index & 0x8000_0000 == 0 {
            return 0;
        }

        create_iv(
            &mut iv,
            &s.rtcp_salt,
            index,
            ssrc,
        );
    } else {
        // int ext, csrc;
        // s->seq_initialized = 1;
        // s->seq_largest     = seq_largest;
        // s->roc             = roc;
        s.seq_initialized = 1;
        s.seq_largest = seq_largest;
        s.roc = roc;

        let csrc = i32::from(buf[0] & 0x0f);
        let ext = i32::from(buf[0] & 0x10);
        // ssrc = AV_RB32(buf + 8);
        let ssrc = rb32(buf, 8);

        // buf += 12;
        // len -= 12;
        off += 12;
        len -= 12;

        // buf += 4 * csrc;
        // len -= 4 * csrc;
        off += (4 * csrc) as usize;
        len -= 4 * csrc;
        if len < 0 {
            return AVERROR_INVALIDDATA;
        }

        if ext != 0 {
            if len < 4 {
                return AVERROR_INVALIDDATA;
            }
            // ext = (AV_RB16(buf + 2) + 1) * 4;
            let ext_len = (i32::from(rb16(buf, off + 2)) + 1) * 4;
            if len < ext_len {
                return AVERROR_INVALIDDATA;
            }
            len -= ext_len;
            off += ext_len as usize;
        }

        create_iv(&mut iv, &s.rtp_salt, index, ssrc);
    }

    // av_aes_init(s->aes, rtcp ? s->rtcp_key : s->rtp_key, 128, 0);
    let Some(aes) = s.aes.as_mut() else {
        return -EINVAL;
    };
    let key: [u8; 16] = if rtcp { s.rtcp_key } else { s.rtp_key };
    let _ = av_aes_init(aes, &key, 128, 0);
    // encrypt_counter(s->aes, iv, buf, len);
    encrypt_counter(aes, &mut iv, &mut buf[off..off + len as usize]);

    0
}

/// `ff_srtp_encrypt(struct SRTPContext *s, const uint8_t *in, int len,
/// uint8_t *out, int outlen)` (`srtp.c`).
///
/// Copies the input to `out`, encrypts the payload, appends the RTCP index
/// (when RTCP) and HMAC, and returns the total output length (or `0` when the
/// output buffer is too small, like C).
pub fn ff_srtp_encrypt(
    s: &mut SRTPContext,
    input: &[u8],
    len: i32,
    out: &mut [u8],
    outlen: i32,
) -> i32 {
    let mut iv = [0u8; 16];
    let mut hmac = [0u8; 20];
    let index: u64;
    let ssrc: u32;

    if len < 8 {
        return AVERROR_INVALIDDATA;
    }

    let rtcp = rtp_pt_is_rtcp(i32::from(input[1]));
    let hmac_size = if rtcp {
        s.rtcp_hmac_size
    } else {
        s.rtp_hmac_size
    };
    let mut padding = hmac_size;
    if rtcp {
        padding += 4; // For the RTCP index
    }

    if len + padding > outlen {
        return 0;
    }

    // memcpy(out, in, len);
    out[..len as usize].copy_from_slice(&input[..len as usize]);
    let mut off = 0usize;
    let mut len = len;

    if rtcp {
        // ssrc = AV_RB32(buf + 4);
        ssrc = rb32(out, 4);
        // index = s->rtcp_index++;
        index = u64::from(s.rtcp_index);
        s.rtcp_index = s.rtcp_index.wrapping_add(1);

        // buf += 8;
        // len -= 8;
        off += 8;
        len -= 8;
    } else {
        // int ext, csrc;
        // int seq = AV_RB16(buf + 2);
        let seq = i32::from(rb16(out, 2));

        if len < 12 {
            return AVERROR_INVALIDDATA;
        }

        // ssrc = AV_RB32(buf + 8);
        ssrc = rb32(out, 8);

        if seq < s.seq_largest {
            s.roc = s.roc.wrapping_add(1);
        }
        s.seq_largest = seq;
        // index = seq + (((uint64_t)s->roc) << 16);
        index = seq as u64 + (u64::from(s.roc) << 16);

        let csrc = i32::from(out[0] & 0x0f);
        let ext = i32::from(out[0] & 0x10);

        // buf += 12;
        // len -= 12;
        off += 12;
        len -= 12;

        // buf += 4 * csrc;
        // len -= 4 * csrc;
        off += (4 * csrc) as usize;
        len -= 4 * csrc;
        if len < 0 {
            return AVERROR_INVALIDDATA;
        }

        if ext != 0 {
            if len < 4 {
                return AVERROR_INVALIDDATA;
            }
            // ext = (AV_RB16(buf + 2) + 1) * 4;
            let ext_len = (i32::from(rb16(out, off + 2)) + 1) * 4;
            if len < ext_len {
                return AVERROR_INVALIDDATA;
            }
            len -= ext_len;
            off += ext_len as usize;
        }
    }

    // create_iv(iv, rtcp ? s->rtcp_salt : s->rtp_salt, index, ssrc);
    let salt: [u8; 14] = if rtcp { s.rtcp_salt } else { s.rtp_salt };
    create_iv(&mut iv, &salt, index, ssrc);

    // av_aes_init(s->aes, rtcp ? s->rtcp_key : s->rtp_key, 128, 0);
    let Some(aes) = s.aes.as_mut() else {
        return -EINVAL;
    };
    let key: [u8; 16] = if rtcp { s.rtcp_key } else { s.rtp_key };
    let _ = av_aes_init(aes, &key, 128, 0);
    // encrypt_counter(s->aes, iv, buf, len);
    encrypt_counter(aes, &mut iv, &mut out[off..off + len as usize]);

    if rtcp {
        // AV_WB32(buf + len, 0x80000000 | index);
        wb32(
            out,
            off + len as usize,
            0x8000_0000 | (index as u32),
        );
        len += 4;
    }

    let Some(hmac_ctx) = s.hmac.as_mut() else {
        return -EINVAL;
    };

    // av_hmac_init(s->hmac, rtcp ? s->rtcp_auth : s->rtp_auth, sizeof(s->rtp_auth));
    let auth_key: [u8; 20] = if rtcp { s.rtcp_auth } else { s.rtp_auth };
    rustmpeg_util::hmac::av_hmac_init(hmac_ctx, &auth_key);
    // av_hmac_update(s->hmac, out, buf + len - out);
    rustmpeg_util::hmac::av_hmac_update(hmac_ctx, &out[..off + len as usize]);
    if !rtcp {
        // uint8_t rocbuf[4];
        // AV_WB32(rocbuf, s->roc);
        // av_hmac_update(s->hmac, rocbuf, 4);
        let rocbuf = s.roc.to_be_bytes();
        rustmpeg_util::hmac::av_hmac_update(hmac_ctx, &rocbuf);
    }
    // av_hmac_final(s->hmac, hmac, sizeof(hmac));
    let _ = av_hmac_final(hmac_ctx, &mut hmac);

    // memcpy(buf + len, hmac, hmac_size);
    // len += hmac_size;
    let hstart = off + len as usize;
    let hsize = hmac_size.max(0) as usize;
    out[hstart..hstart + hsize].copy_from_slice(&hmac[..hsize]);
    len += hmac_size;
    // return buf + len - out;
    off as i32 + len
}
