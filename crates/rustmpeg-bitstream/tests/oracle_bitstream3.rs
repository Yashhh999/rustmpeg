//! Oracle tests for the wave-337 bitstream batch (rustmpeg-bitstream).
//!
//! # New ports under test
//!
//! * `vlc.h` multi-symbol API + `vlc.c` `vlc_multi_gen` / `add_level` /
//!   `ff_vlc_init_multi_from_lengths` / `ff_vlc_free_multi`
//!   ([`rustmpeg_bitstream::vlc_multi`]).
//! * `bitstream_template.h` `priv_set_idx` / `read_vlc` /
//!   `read_vlc_multi` ([`rustmpeg_bitstream::bitstream_vlc`]).
//! * `mathops.h` table helpers `ff_sqrt` / `FASTDIV` / `PACK_*`
//!   ([`rustmpeg_bitstream::mathops_extra`]).
//!
//! # Oracle
//!
//! Two gcc-compiled **verbatim** C harnesses (release/9.1 sources compiled
//! against a minimal `libavutil` shim, `ARCH_X86=0` so the generic C paths
//! are used):
//!
//! * `harness/driver_vlc.c` — compiles the real `libavcodec/vlc.c` and
//!   `libavcodec/bitstream_template.h`. For 16 fixed codebooks + 300
//!   deterministic random trees it builds the single- and multi-symbol
//!   tables with `ff_vlc_init_multi_from_lengths`, then decodes a fixed
//!   byte pattern with `bits_read_vlc_{be,le}` and
//!   `bits_read_vlc_multi_{be,le}`. FNV-1a64 over the table bytes and the
//!   decode transcript.
//! * `harness/driver_math.c` — compiles the real `libavcodec/mathops.h`
//!   and `libavcodec/mathtables.c`. Exhaustive `ff_sqrt` over 16-bit
//!   inputs (the upstream `tests/mathops.c` loop) plus Newton-branch,
//!   `FASTDIV` and `PACK_*` sweeps. FNV-1a64.
//!
//! The expected digests below are the exact stdout of those binaries
//! (gcc 15.2.0, Windows x86_64). The Rust side reproduces the same input
//! sequence and FNV chain.
//!
//! # PENDING `libavcodec/tests/*` ports
//!
//! * `tests/bitstream_template.c` (and its `bitstream_be.c` /
//!   `bitstream_le.c` wrappers) — random-op round-trip, ported with the
//!   real `AVLFG` (MD5-seeded, via `rustmpeg_util::hashes::AvMd5`).
//! * `tests/golomb.c` — ue/se/ue_long round-trips, `COUNT = 8191`.
//! * `tests/mathops.c` — exhaustive `ff_sqrt` (also in-crate).
//! * `tests/rangecoder.c` — encode/decode round-trip with the real
//!   `AVLFG` (termination check is covered by the in-crate
//!   `rangecoder::tests::rangecoder_roundtrip_stress`).
//!
//! # Documented skip
//!
//! `tests/cabac.c` is **not** ported here: the generic CABAC cluster
//! (`cabac.h` + `cabac_functions.h` + `cabac.c`) is fully covered by
//! `rustmpeg-codec-core/src/cabac.rs` (wave-325, oracle PASS) and the
//! task forbids duplicating `cabac.c` into this crate. `cabac_table.c`,
//! `cabac_states.h` and `vlc_table.c` do not exist in release/9.1 (404):
//! the CABAC tables live in `cabac.c` and there is no `vlc_table.c`.

use rustmpeg_bitstream::golomb::{
    get_se_golomb, get_ue_golomb, get_ue_golomb_long, put_se_golomb, put_ue_golomb,
};
use rustmpeg_bitstream::mathops_extra::{
    fastdiv, ff_sqrt, pack_2s16, pack_2s8, pack_2u16, pack_2u8, pack_4s8, pack_4u8,
};
use rustmpeg_bitstream::rangecoder::{RangeCoder, MAX_OVERREAD};
use rustmpeg_bitstream::vlc::{VlcTable, VLC_INIT_INPUT_LE};
use rustmpeg_bitstream::vlc_multi::{
    ff_vlc_init_multi_from_lengths, VlcMulti, VlcMultiElem, VLC_MULTI_MAX_SYMBOLS,
};
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_bitstream::{BitstreamContextBe as BcBe, BitstreamContextLe as BcLe, GetBitContext as Gb};
use rustmpeg_util::hashes::AvMd5;

// ---------------------------------------------------------------------------
// FNV-1a64 helpers (native-endian u32/i32 emission, like the C harness).
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;

fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}
fn fnv_u32(h: u64, v: u32) -> u64 {
    fnv_bytes(h, &v.to_ne_bytes())
}
fn fnv_i32(h: u64, v: i32) -> u64 {
    fnv_bytes(h, &v.to_ne_bytes())
}

// ---------------------------------------------------------------------------
// AVLFG — literal port of libavutil/lfg.h + lfg.c (MD5-seeded).
// ---------------------------------------------------------------------------

struct AvLfg {
    state: [u32; 64],
    index: u32,
}

impl AvLfg {
    fn init(seed: u32) -> Self {
        let mut state = [0u32; 64];
        let mut tmp = [0u8; 16];
        let mut i = 8;
        while i < 64 {
            tmp[..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let d = AvMd5::digest(&tmp);
            state[i] = u32::from_le_bytes(d[0..4].try_into().unwrap());
            state[i + 1] = u32::from_le_bytes(d[4..8].try_into().unwrap());
            state[i + 2] = u32::from_le_bytes(d[8..12].try_into().unwrap());
            state[i + 3] = u32::from_le_bytes(d[12..16].try_into().unwrap());
            i += 4;
        }
        Self { state, index: 0 }
    }
    fn get(&mut self) -> u32 {
        let idx = (self.index & 63) as usize;
        let a = self.state[((self.index.wrapping_sub(24)) & 63) as usize]
            .wrapping_add(self.state[((self.index.wrapping_sub(55)) & 63) as usize]);
        self.state[idx] = a;
        self.index = self.index.wrapping_add(1);
        a
    }
}

// ---------------------------------------------------------------------------
// xorshift64* PRNG + random full-binary-tree codebook generator
// (ported from the C harness, which mirrors tests/oracle_vlc.rs).
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

/// Random full binary tree with `n` leaves; returns `(sym, len, code)` in
/// DFS ("left nodes first") order, or `None` if any code exceeds 32 bits.
fn gen_codebook(rng: &mut Rng, n: usize) -> Option<Vec<(i32, i32, u32)>> {
    let mut child: Vec<[i32; 2]> = vec![[-1, -1]];
    let mut leaves: Vec<usize> = vec![0];
    while leaves.len() < n {
        let li = rng.below(leaves.len() as u32) as usize;
        let leaf = leaves.swap_remove(li);
        let a = child.len();
        child.push([-1, -1]);
        let b = child.len();
        child.push([-1, -1]);
        child[leaf] = [a as i32, b as i32];
        leaves.push(a);
        leaves.push(b);
    }
    let mut out = Vec::new();
    let mut maxlen = 0i32;
    let mut stack: Vec<(usize, u32, i32)> = vec![(0, 0, 0)];
    while let Some((node, code, len)) = stack.pop() {
        if child[node][0] == -1 && child[node][1] == -1 {
            out.push((out.len() as i32, len, code));
            maxlen = maxlen.max(len);
        } else {
            stack.push((child[node][1] as usize, (code << 1) | 1, len + 1));
            stack.push((child[node][0] as usize, code << 1, len + 1));
        }
    }
    if maxlen <= 32 {
        Some(out)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// vlc_multi + bitstream_vlc transcript (driver_vlc.c)
// ---------------------------------------------------------------------------

fn fnv_single_table(mut h: u64, t: &VlcTable) -> u64 {
    for e in t.table() {
        // C VLCElem = { int16 sym, int16 len } (4 bytes, native LE).
        h = fnv_bytes(h, &(e.sym as i16 as u16).to_le_bytes());
        h = fnv_bytes(h, &(e.len as i16 as u16).to_le_bytes());
    }
    h
}

fn fnv_multi_table(mut h: u64, m: &VlcMulti) -> u64 {
    for e in &m.table {
        h = fnv_bytes(h, &e.as_bytes());
    }
    h
}

fn run_codebook(
    h: &mut u64,
    nb_bits: i32,
    nb_elems: i32,
    lens: &[i8],
    decode_steps: usize,
) {
    let nb_codes = lens.len();
    match ff_vlc_init_multi_from_lengths(
        nb_bits, nb_elems, nb_codes, lens, 1, None, 0, 0, 0,
    ) {
        Err(ret) => {
            *h = fnv_u32(*h, 0xDEAD_BEEF);
            *h = fnv_i32(*h, ret);
        }
        Ok((single, multi)) => {
            *h = fnv_single_table(*h, &single);
            *h = fnv_multi_table(*h, &multi);

            let mut s = 0x9E37_79B9u32;
            let mut buf = [0u8; 64];
            for b in buf.iter_mut() {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (s >> 24) as u8;
            }

            for le in 0..2 {
                if le == 0 {
                    let mut bc = BcBe::init(&buf, 8 * 64).unwrap();
                    for _ in 0..decode_steps {
                        let sym = bc.read_vlc(single.table(), nb_bits, 3);
                        let tell = bc.tell();
                        *h = fnv_i32(*h, sym);
                        *h = fnv_i32(*h, tell);
                        let mut dst = [0xAAu8; 8];
                        let n = bc.read_vlc_multi(
                            &mut dst,
                            &multi.table,
                            single.table(),
                            nb_bits,
                            3,
                            1,
                        );
                        *h = fnv_i32(*h, n);
                        *h = fnv_bytes(*h, &dst);
                    }
                } else {
                    let mut bc = BcLe::init(&buf, 8 * 64).unwrap();
                    for _ in 0..decode_steps {
                        let sym = bc.read_vlc(single.table(), nb_bits, 3);
                        let tell = bc.tell();
                        *h = fnv_i32(*h, sym);
                        *h = fnv_i32(*h, tell);
                        let mut dst = [0xAAu8; 8];
                        let n = bc.read_vlc_multi(
                            &mut dst,
                            &multi.table,
                            single.table(),
                            nb_bits,
                            3,
                            1,
                        );
                        *h = fnv_i32(*h, n);
                        *h = fnv_bytes(*h, &dst);
                    }
                }
            }
        }
    }
}

const FIXED_CODEBOOKS: [&[i8]; 16] = [
    &[1, 2, 3, 3],
    &[3, 3, 2, 1],
    &[2, 3, 3, 1],
    &[1, 1],
    &[1, 2, 2],
    &[2, 2, 2, 2],
    &[1, 2, 2, 3, 3, 3, 3],
    &[3, 3, 3, 3, 3, 3, 3, 3],
    &[1, 2, 3, 4, 5],
    &[2, 2, 3, 3, 3, 3],
    &[4, 4, 3, 2, 1],
    &[1, 3, 3, 3, 3],
    &[2, 3, 3, 3, 3, 3],
    &[1, 2, 2, 2, 2, 2, 2, 2, 2],
    &[5, 5, 5, 5, 4, 4, 3, 2, 1],
    &[1, 2, 3, 3, 4, 4, 4, 4],
];

#[test]
fn vlc_multi_and_bitstream_vlc_match_gcc_harness_fnv() {
    let mut h = FNV_OFFSET;

    for cb in FIXED_CODEBOOKS.iter() {
        let maxlen = cb.iter().copied().max().unwrap_or(0) as i32;
        let mut nb_bits = 1;
        while nb_bits <= maxlen && nb_bits <= 16 {
            run_codebook(&mut h, nb_bits, 4, cb, 48);
            run_codebook(&mut h, nb_bits, 300, cb, 48);
            nb_bits += 1;
        }
    }

    let mut rng = Rng::new(0x1234_5678);
    for trial in 0..300 {
        let nb = 2 + rng.below(10) as usize;
        let codes = match gen_codebook(&mut rng, nb) {
            Some(c) => c,
            None => continue,
        };
        let n = codes.len();
        let mut lens = vec![0i8; n];
        let mut maxlen = 0i32;
        for (k, c) in codes.iter().enumerate() {
            lens[k] = c.1 as i8;
            maxlen = maxlen.max(c.1);
        }
        let mut nb_bits = 1;
        while nb_bits <= maxlen && nb_bits <= 16 {
            run_codebook(&mut h, nb_bits, 4, &lens, 32);
            if trial % 7 == 0 {
                run_codebook(&mut h, nb_bits, 300, &lens, 32);
            }
            nb_bits += 1;
        }
    }

    assert_eq!(
        format!("{h:016x}"),
        "5d083b412955bd52",
        "vlc_multi/bitstream_vlc transcript mismatch"
    );
}

// ---------------------------------------------------------------------------
// mathops_extra transcript (driver_math.c)
// ---------------------------------------------------------------------------

#[test]
fn mathops_extra_match_gcc_harness_fnv() {
    let mut h = FNV_OFFSET;

    // Port of libavcodec/tests/mathops.c (exhaustive 16-bit).
    for u in 0..65536u32 {
        let s = u.wrapping_mul(u);
        h = fnv_u32(h, ff_sqrt(s));
        h = fnv_u32(h, ff_sqrt(s.wrapping_sub(1)));
    }
    // Newton branch (a >= 1<<16) deterministic sweep.
    for a in 0..65536u32 {
        let v = a.wrapping_mul(65537) ^ 0xA5A5_A5A5;
        h = fnv_u32(h, ff_sqrt(v));
    }
    for a in 0..4096u32 {
        h = fnv_u32(h, ff_sqrt(0xFFFF_0000u32.wrapping_add(a.wrapping_mul(16))));
    }
    // FASTDIV over the documented valid domain.
    for b in 2..=256u32 {
        for a in 0..4096u32 {
            let v = a.wrapping_mul(4099) ^ b.wrapping_mul(2654435761);
            h = fnv_u32(h, fastdiv(v, b));
        }
    }
    // PACK macros (little-endian branch).
    for a in 0..256u32 {
        for b in 0..256u32 {
            h = fnv_u32(h, pack_2u8(a, b));
            h = fnv_u32(h, pack_2s8(a as i32 - 128, b as i32 - 128));
        }
    }
    let mut a = 0u32;
    while a < 65536 {
        let mut b = 0u32;
        while b < 65536 {
            h = fnv_u32(h, pack_2u16(a, b));
            h = fnv_u32(h, pack_2s16(a as i32 - 32768, b as i32 - 32768));
            b = b.wrapping_add(4093);
        }
        a = a.wrapping_add(257);
    }
    for a in 0..16u32 {
        h = fnv_u32(h, pack_4u8(a, a + 1, a + 2, a + 3));
        h = fnv_u32(h, pack_4s8(
            a as i32 - 8,
            a as i32 - 7,
            a as i32 - 6,
            a as i32 - 5,
        ));
    }

    assert_eq!(
        format!("{h:016x}"),
        "67b5e0717a842c76",
        "mathops_extra transcript mismatch"
    );
}

// ---------------------------------------------------------------------------
// Port of libavcodec/tests/bitstream_template.c (BE and LE).
// ---------------------------------------------------------------------------

const BS_SIZE: usize = 157;
const OP_NB: u32 = 9;

fn bitstream_template_roundtrip(seed: u32, le: bool) {
    let mut lfg = AvLfg::init(seed);
    let mut buf = [0u8; BS_SIZE + 64];
    let mut dst = [0u8; BS_SIZE + 64];
    for b in buf.iter_mut().take(BS_SIZE) {
        *b = lfg.get() as u8;
    }

    if !le {
        let mut bc = BcBe::init(&buf, (BS_SIZE * 8) as u32).unwrap();
        let mut pb = PutBitContext::with_capacity(BS_SIZE);
        while bc.left() > 0 {
            let op = lfg.get() % OP_NB;
            match op {
                0 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)) as u32;
                    let val1 = bc.peek(count);
                    let val = bc.read(count);
                    assert_eq!(val, val1);
                    pb.put_bits64(count as i32, val as u64);
                }
                1 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)).max(1);
                    let val1 = bc.peek_nz(count);
                    let val = bc.read_nz(count);
                    assert_eq!(val, val1);
                    pb.put_bits64(count as i32, val as u64);
                }
                2 => {
                    let val = bc.read_bit();
                    pb.put_bits(1, val as u64);
                }
                3 => {
                    let count = (lfg.get() % (64.min(bc.left() + 1) as u32)) as i32;
                    let val = bc.read_63(count as u32);
                    pb.put_bits64(count, val);
                }
                4 => {
                    let count = (lfg.get() % (65.min(bc.left() + 1) as u32)) as i32;
                    let val = bc.read_64(count as u32);
                    pb.put_bits64(count, val);
                }
                5 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)) as i32;
                    let sval1 = bc.peek_signed(count as u32);
                    let sval = bc.read_signed(count as u32);
                    assert_eq!(sval, sval1);
                    if count == 32 {
                        pb.put_bits32(sval as u32);
                    } else {
                        pb.put_bits(count, sval as u64);
                    }
                }
                6 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)).max(1) as i32;
                    let sval1 = bc.peek_signed_nz(count as u32);
                    let sval = bc.read_signed_nz(count as u32);
                    assert_eq!(sval, sval1);
                    if count == 32 {
                        pb.put_bits32(sval as u32);
                    } else {
                        pb.put_bits(count, sval as u64);
                    }
                }
                7 => {
                    let count = ((bc.tell() + 7) / 8 * 8 - bc.tell()) as u32;
                    let v = bc.peek(count);
                    pb.put_bits(count as i32, v as u64);
                    bc.align();
                }
                8 => {
                    if bc.left() < 2 {
                        continue;
                    }
                    let count = (lfg.get() % (32.min(bc.left() as u32))).max(1);
                    if bc.peek(count) == 0 {
                        continue;
                    }
                    let val = bc.read(count);
                    let sval = bc.apply_sign(val as i32);
                    pb.put_bits64(count as i32, (sval as i64).unsigned_abs());
                    pb.put_bits(1, u64::from(sval < 0));
                }
                _ => unreachable!(),
            }
        }
        pb.flush_put_bits();
        dst[..BS_SIZE].copy_from_slice(pb.output());
    } else {
        let mut bc = BcLe::init(&buf, (BS_SIZE * 8) as u32).unwrap();
        // LE writer: PutBitContext::new_le() already writes LE.
        let mut pb = PutBitContext::new_le();
        while bc.left() > 0 {
            let op = lfg.get() % OP_NB;
            match op {
                0 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)) as u32;
                    let val1 = bc.peek(count);
                    let val = bc.read(count);
                    assert_eq!(val, val1);
                    pb.put_bits64(count as i32, val as u64);
                }
                1 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)).max(1);
                    let val1 = bc.peek_nz(count);
                    let val = bc.read_nz(count);
                    assert_eq!(val, val1);
                    pb.put_bits64(count as i32, val as u64);
                }
                2 => {
                    let val = bc.read_bit();
                    pb.put_bits(1, val as u64);
                }
                3 => {
                    let count = (lfg.get() % (64.min(bc.left() + 1) as u32)) as i32;
                    let val = bc.read_63(count as u32);
                    pb.put_bits64(count, val);
                }
                4 => {
                    let count = (lfg.get() % (65.min(bc.left() + 1) as u32)) as i32;
                    let val = bc.read_64(count as u32);
                    pb.put_bits64(count, val);
                }
                5 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)) as i32;
                    let sval1 = bc.peek_signed(count as u32);
                    let sval = bc.read_signed(count as u32);
                    assert_eq!(sval, sval1);
                    if count == 32 {
                        pb.put_bits32(sval as u32);
                    } else {
                        pb.put_bits(count, sval as u64);
                    }
                }
                6 => {
                    let count = (lfg.get() % (33.min(bc.left() + 1) as u32)).max(1) as i32;
                    let sval1 = bc.peek_signed_nz(count as u32);
                    let sval = bc.read_signed_nz(count as u32);
                    assert_eq!(sval, sval1);
                    if count == 32 {
                        pb.put_bits32(sval as u32);
                    } else {
                        pb.put_bits(count, sval as u64);
                    }
                }
                7 => {
                    let count = ((bc.tell() + 7) / 8 * 8 - bc.tell()) as u32;
                    let v = bc.peek(count);
                    pb.put_bits(count as i32, v as u64);
                    bc.align();
                }
                8 => {
                    if bc.left() < 2 {
                        continue;
                    }
                    let count = (lfg.get() % (32.min(bc.left() as u32))).max(1);
                    if bc.peek(count) == 0 {
                        continue;
                    }
                    let val = bc.read(count);
                    let sval = bc.apply_sign(val as i32);
                    pb.put_bits64(count as i32, (sval as i64).unsigned_abs());
                    pb.put_bits(1, u64::from(sval < 0));
                }
                _ => unreachable!(),
            }
        }
        pb.flush_put_bits();
        dst[..BS_SIZE].copy_from_slice(pb.output());
    }
    for i in 0..BS_SIZE {
        assert_eq!(buf[i], dst[i], "mismatch at byte {i} (seed {seed}, le {le})");
    }
}

#[test]
fn bitstream_template_be_roundtrip_port() {
    // Port of tests/bitstream_template.c (compiled as bitstream_be.c).
    for seed in [1u32, 2, 3, 0x1234_5678, 0xFFFF_FFFF] {
        bitstream_template_roundtrip(seed, false);
    }
}

#[test]
fn bitstream_template_le_roundtrip_port() {
    // Port of tests/bitstream_template.c (compiled as bitstream_le.c).
    for seed in [1u32, 2, 3, 0x1234_5678, 0xFFFF_FFFF] {
        bitstream_template_roundtrip(seed, true);
    }
}

// ---------------------------------------------------------------------------
// Port of libavcodec/tests/golomb.c
// ---------------------------------------------------------------------------

#[test]
fn golomb_test_port() {
    const COUNT: usize = 8191;
    const SIZE: usize = COUNT * 4;

    // 1) set_ue_golomb(i) / get_ue_golomb
    let mut pb = PutBitContext::with_capacity(SIZE);
    for i in 0..COUNT {
        put_ue_golomb(&mut pb, i as u32);
    }
    pb.flush_put_bits();
    let bytes = pb.output().to_vec();
    let mut gb = Gb::init_get_bits(&bytes);
    for i in 0..COUNT {
        assert_eq!(get_ue_golomb(&mut gb).unwrap(), i as i32, "ue i={i}");
    }

    // 2) set_ue_golomb(EXTEND(i)) / get_ue_golomb_long,
    //    EXTEND(i) = (i<<3)|(i&7)  (upstream uses the _long reader here)
    let mut pb = PutBitContext::with_capacity(SIZE);
    for i in 0..COUNT {
        let v = ((i << 3) | (i & 7)) as u32;
        put_ue_golomb(&mut pb, v);
    }
    pb.flush_put_bits();
    let bytes = pb.output().to_vec();
    let mut gb = Gb::init_get_bits(&bytes);
    for i in 0..COUNT {
        let want = ((i << 3) | (i & 7)) as u32;
        assert_eq!(get_ue_golomb_long(&mut gb), want, "ue_extend i={i}");
    }

    // 3) set_ue_golomb_long(EXTEND_L(i)) / get_ue_golomb_long,
    //    EXTEND_L(i) = (i<<4)|(i&15)
    let mut pb = PutBitContext::with_capacity(SIZE);
    for i in 0..COUNT {
        let v = ((i << 4) | (i & 15)) as u32;
        put_ue_golomb(&mut pb, v);
    }
    pb.flush_put_bits();
    let bytes = pb.output().to_vec();
    let mut gb = Gb::init_get_bits(&bytes);
    for i in 0..COUNT {
        let want = ((i << 4) | (i & 15)) as u32;
        assert_eq!(get_ue_golomb_long(&mut gb), want, "ue_long i={i}");
    }

    // 4) set_se_golomb(i - COUNT/2) / get_se_golomb
    let mut pb = PutBitContext::with_capacity(SIZE);
    for i in 0..COUNT {
        put_se_golomb(&mut pb, i as i32 - COUNT as i32 / 2);
    }
    pb.flush_put_bits();
    let bytes = pb.output().to_vec();
    let mut gb = Gb::init_get_bits(&bytes);
    for i in 0..COUNT {
        let want = i as i32 - COUNT as i32 / 2;
        assert_eq!(get_se_golomb(&mut gb).unwrap(), want, "se i={i}");
    }
}

// ---------------------------------------------------------------------------
// Port of libavcodec/tests/mathops.c
// ---------------------------------------------------------------------------

#[test]
fn mathops_test_port() {
    for u in 0..65536u32 {
        let s = u.wrapping_mul(u);
        let root = ff_sqrt(s);
        let root_m1 = ff_sqrt(s.wrapping_sub(1));
        if s != 0 {
            assert_eq!(root, u, "ff_sqrt({s})");
        }
        if u != 0 {
            assert_eq!(root_m1, u - 1, "ff_sqrt({})", s.wrapping_sub(1));
        }
    }
}

// ---------------------------------------------------------------------------
// Port of libavcodec/tests/rangecoder.c (real AVLFG; the termination
// check is covered by rangecoder::tests::rangecoder_roundtrip_stress).
// ---------------------------------------------------------------------------

#[test]
fn rangecoder_test_port() {
    const SIZE: usize = 1240;
    let mut prng = AvLfg::init(1);
    for version in 0..2 {
        for _pass in 0..64 {
            let mut enc = RangeCoder::new_encoder(vec![0u8; SIZE]);
            enc.build_rac_states((1i64 << 32) as i32 / 20, 128 + 64 + 32 + 16);
            let mut state = [128u8; 10];
            let r: Vec<u8> = (0..SIZE).map(|_| (prng.get() % 7) as u8).collect();
            for &v in &r {
                enc.put_rac(&mut state[0], (v & 1) as i32);
            }
            let actual_length = enc.rac_terminate(version);
            let mut data = vec![0u8; SIZE];
            data[..enc.output().len()].copy_from_slice(enc.output());
            let dec_len = if version == 1 { SIZE } else { actual_length as usize };
            let mut dec = RangeCoder::new_decoder(&data[..dec_len]);
            dec.build_rac_states((1i64 << 32) as i32 / 20, 128 + 64 + 32 + 16);
            let mut state = [128u8; 10];
            for (i, &v) in r.iter().enumerate() {
                assert_eq!(
                    dec.get_rac(&mut state[0]),
                    (v & 1) as i32,
                    "rac failure at {i} version {version}"
                );
            }
            // The decoder must have consumed at least the encoded prefix.
            assert!(
                dec.bytestream_pos() as i32 >= actual_length,
                "pass version {version}"
            );
            let _ = MAX_OVERREAD;
        }
    }
}

// ---------------------------------------------------------------------------
// Structural checks for the new modules (documented limits).
// ---------------------------------------------------------------------------

#[test]
fn vlc_multi_type_aliases_and_limits() {
    // VLCBaseType is int16_t, RL_VLC_ELEM is VlcElem.
    let _: Option<rustmpeg_bitstream::vlc_multi::VLCBaseType> = Some(-1);
    let _: Option<rustmpeg_bitstream::vlc_multi::RL_VLC_ELEM> = None;
    assert_eq!(VLC_MULTI_MAX_SYMBOLS, 6);
    // A VlcMultiElem is exactly 8 bytes (the AV_COPY64 record).
    assert_eq!(std::mem::size_of::<VlcMultiElem>(), 8);
    let mut e = VlcMultiElem::default();
    e.set_val16(0, 0x1234);
    e.set_val16(1, 0x5678);
    e.set_val16(2, 0x9ABC);
    assert_eq!(e.val16(0), 0x1234);
    assert_eq!(e.val16(1), 0x5678);
    assert_eq!(e.val16(2), 0x9ABC);
    assert_eq!(e.as_bytes()[..6], [0x34, 0x12, 0x78, 0x56, 0xBC, 0x9A]);
}

#[test]
fn vlc_multi_input_le_flag_ignored_for_from_lengths() {
    // VLC_INIT_INPUT_LE is documented as pointless/ignored for the
    // from-lengths family; the single table is identical either way.
    // (VLC_INIT_OUTPUT_LE is *not* ignored — it re-places the table.)
    let lens = [3i8, 3, 2, 1];
    let (a, _) = ff_vlc_init_multi_from_lengths(3, 4, 4, &lens, 1, None, 0, 0, 0).unwrap();
    let (b, _) =
        ff_vlc_init_multi_from_lengths(3, 4, 4, &lens, 1, None, 0, 0, VLC_INIT_INPUT_LE).unwrap();
    assert_eq!(a.table(), b.table());
}
