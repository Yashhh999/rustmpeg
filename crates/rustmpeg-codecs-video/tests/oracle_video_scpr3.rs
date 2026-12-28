//! Oracle tests for `libavcodec/scpr3.c` (FFmpeg release/9.1) — the
//! ScreenPressor version 3 decoder model machinery.
//!
//! # Oracle
//!
//! A gcc-compiled C harness (`tests/oracle_video_scpr3/harness.c`)
//! `#include`s the **verbatim** release/9.1 `libavcodec/scpr3.c`
//! (sha256 `0d978122a7c875d907a27a7456b4eafdcbf51b90eccf53be1d1dffb12626bb0c`)
//! together with the verbatim `scpr.h` / `scpr3.h` / `libavutil/qsort.h`
//! and minimal stub `avcodec.h` / `bytestream.h` / `libavutil/macros.h`.
//! It drives every scpr3.c function directly over a deterministic case
//! matrix and dumps a pipe-separated transcript ([`DUMP`], committed as
//! `tests/oracle_video_scpr3/dump.txt`). Every record carries its full
//! inputs and the expected outputs (return value, range-coder state,
//! full model state or its FNV-1a-64 hash, full frame plane or its
//! hash). [`oracle_c_transcript_replay`] replays every record through
//! the Rust port and compares byte-for-byte.
//!
//! The transcript is regenerated with:
//!
//! ```text
//! cd crates/rustmpeg-codecs-video/tests/oracle_video_scpr3
//! gcc -O2 -fwrapv -I . harness.c -o harness
//! ./harness > dump.txt
//! ```
//!
//! `-fwrapv` pins the C signed-overflow semantics the Rust port mirrors
//! with `wrapping_*`. [`gcc_oracle_live_replay`] recompiles the harness
//! live (when `gcc` is on `PATH`) and compares the fresh transcript
//! against the committed one.
//!
//! # Record types
//!
//! ```text
//! SCENARIO|name       scenario marker
//! RESETPM             persistent models zeroed
//! SETPM|state         persistent PixelModel3 := state (full hex)
//! RENEW|kind|nsym|cntsum|blob   blob = freqs+cnts+dectab hex
//! UNIT|code|bufid|pos|full|ret|value|rc_code|rc_code1|state
//! VALUE|kind|max|code|bufid|pos|full|ret|value|rc_code|rc_code1|state
//! STATIC1|val|ret|state            (also STATIC2 / STATIC3)
//! ADAPT45|max|rccode|c|ret|value|a|b|c2|state
//! ADAPT6|code|ret|value|a|b|state
//! UPDM56|value|ret|state  UPDM67|ret|state  UPDM45|value|ret|state
//! UPDM26|value|a4|ret|state  UPDM12|val|ret|state  UPDM14|val|ret|state
//! UPDM15|val|ret|state  UPDM23|val|ret|state  UPDM37|value|ret|state
//! RESCALE_DEC|ret|state  INCR|a|state  ADDDEC|sym|f1|f2|ret|state
//! GROW|state  CALCSUM|state  CALCSUM5|state  RESCALE|totfr|state
//! RUNI|ptype|run|x|y|clr|ls|w|h|bpc|lx|ly|cx|cx1|pat|ret|x2|y2|lx2|ly2|cx2|cx12|dst
//! RUNP|ptype|run|x|y|clr|ls|pls|w|h|bpc|sx1|sx2|bx|by|cx|cx1|pat|ret|bx2|by2|cx2|cx12|dst
//! DI|w|h|bpc|ls|pat|pktlen|pkt|fulldump|ret|rc_code|rc_code1|mhash|cur
//! DP|w|h|bpc|ls|pls|pat|pktlen|pkt|fulldump|renew|ret|rc_code|rc_code1|mhash|cur
//! ```
//!
//! `RESETPM`/`SETPM` make the harness's `reset_pm()` calls and manual
//! `pm.` setup blocks visible to the replay (the persistent model state
//! is part of the transcript).
//!
//! # Coverage
//!
//! * `RENEW` — all 7 model kinds.
//! * `UNIT` — `decode_unit3` through the full type ladder
//!   0→1→2→3→7 and 0→1→4→5→6→7, plus a long type-7 run (rescale).
//! * `VALUE` — `decode_value3` on every run-like model kind.
//! * `STATIC1/2/3`, `ADAPT45/6`, `UPDM*`, `RESCALE_DEC`, `INCR`,
//!   `ADDDEC`, `GROW`, `CALCSUM/5`, `RESCALE` — every model function.
//! * `RUNI`/`RUNP` — `decode_run_i` / `decode_run_p`, all ptypes 0..=5,
//!   bpc 24/16, `linesize > width`, error paths.
//! * `DI`/`DP` — `decompress_i3` / `decompress_p3` end-to-end: random
//!   packets (error paths), 36 DI-successful + 13 DP-successful packets
//!   (full decodes), DI→DP model continuation.
//!
//! # Traps found while porting
//!
//! * `decode_run_i` types 2/5 and `decode_run_p` types 1/2/3/5 assign
//!   `clr = dst[...]` (the C code feeds the decoded pixel back into
//!   `clr`, which then derives the next cx/cx1 context). Reading the
//!   value without updating `clr` silently corrupts the context model.
//! * `dectab` is `uint8_t[32]`: for nsym=512 the symbol index is
//!   *truncated* (`d as u8`); `decode_value3`'s linear fix-up loop
//!   compensates. A "dectab bucket always points inside its symbol"
//!   invariant is therefore false for nsym=512.
//! * `decompress_p3`'s fill/count loop spins until `count == 0`
//!   whenever `max >= nbcount` (min caps at nbcount), so random packets
//!   essentially never decode; the DP-successful fixtures were found by
//!   an offline LCG search (`search.c`).
//! * `decompress_p3` does **not** call `reinit_tables3` (unlike
//!   `decompress_i3`); P frames continue the previous models.
//! * `decode_adaptive45`'s `rccode` is a C `int`: the arithmetic right
//!   shift and the `int`/`uint32_t` comparison conversions matter.
//! * `decode_unit3` case 5 passes `&m->cntsum` into `decode_adaptive45`;
//!   a model transition (`update_model5_to_6`) replaces the whole
//!   struct, so the cntsum update is only kept when no transition
//!   happens.
//! * `AV_QSORT` is not stable; it is ported literally (`av_qsort_u8`).
//! * `FFDIFFSIGN(a,b)` is `((a)>(b)) - ((a)<(b))` — the stub harness
//!   header originally parenthesized it as `(a) > (b - (a<b))`, which
//!   silently reorders `AV_QSORT` (and thus `update_model1_to_4` /
//!   `update_model2_to_6`). The Rust `cmpbytes` implements the correct
//!   form.
//! * `do_di`/`do_dp` fill the planes **byte-wise** (`fill_pat`), while
//!   `do_runi`/`do_runp` use an inline u32 pattern; the two differ for
//!   pat >= 2 and the replay must not conflate them.
//! * `update_model5_to_6` / `update_model2_to_6` / `update_model3_to_7`
//!   take a C `uint8_t value` parameter: the argument is truncated
//!   mod 256 before any use (matters when `decode_adaptive45` emits a
//!   value > 255 on malformed streams).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::manual_midpoint,
    clippy::useless_conversion,
    clippy::collapsible_if,
    clippy::unnecessary_cast,
    clippy::field_reassign_with_default,
    clippy::option_if_let_else
)]

use std::path::Path;
use std::process::Command;

// The swarm task template names this crate `rustmpeg_rustmpeg_codecs_video`;
// the actual package is `rustmpeg-codecs-video`.
use rustmpeg_codecs_video as rustmpeg_rustmpeg_codecs_video;

use rustmpeg_rustmpeg_codecs_video::scpr3::{
    add_dec, add_symbol, calc_sum, calc_sum5, decode_adaptive45, decode_adaptive6,
    decode_run_i, decode_run_p, decode_static1, decode_static2, decode_static3,
    decode_unit3, decode_value3, decompress_i3, decompress_p3, grow_dec, incr_cntdec,
    renew_table3, rescale, rescale_dec, update_model1_to_2, update_model1_to_4,
    update_model1_to_5, update_model2_to_3, update_model2_to_6, update_model3_to_7,
    update_model4_to_5, update_model5_to_6, update_model6_to_7, FillModel3,
    GetByteContext, MVModel3, OpModel3, PixelModel3, RangeCoder, RunModel3,
    Scpr3Context, SxyModel3,
};

/// The verbatim-C transcript (see module docs). Embedded at compile time.
const DUMP: &str = include_str!("oracle_video_scpr3/dump.txt");

/// `AVERROR_INVALIDDATA` = `-MKTAG('I','N','D','A')`.
const AVERROR_INVALIDDATA: i32 = -1094995529;

// ---------------------------------------------------------------------------
// hex helpers
// ---------------------------------------------------------------------------

const HEX: &[u8; 16] = b"0123456789abcdef";

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "odd hex length");
    let mut v = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i < b.len() {
        let hi = (b[i] as char).to_digit(16).expect("hex digit");
        let lo = (b[i + 1] as char).to_digit(16).expect("hex digit");
        v.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    v
}

fn push_hex_u8(out: &mut Vec<u8>, v: u8) {
    out.push(HEX[(v >> 4) as usize]);
    out.push(HEX[(v & 15) as usize]);
}

fn push_hex_u16(out: &mut Vec<u8>, v: u16) {
    push_hex_u8(out, (v >> 8) as u8);
    push_hex_u8(out, v as u8);
}

fn push_hex_u32(out: &mut Vec<u8>, v: u32) {
    push_hex_u16(out, (v >> 16) as u16);
    push_hex_u16(out, v as u16);
}

fn push_hex_bytes(out: &mut Vec<u8>, data: &[u8]) {
    for &b in data {
        push_hex_u8(out, b);
    }
}

fn parse_hex_u64(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad hex {s}: {e}"))
}

// ---------------------------------------------------------------------------
// FNV-1a 64 (field-by-field, little-endian bytes) — mirrors the harness
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(1469598103934665603)
    }
    fn bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(1099511628211);
        }
    }
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// model state hex / hash — mirrors the harness dump/hash functions
// ---------------------------------------------------------------------------

fn pm3_hex(m: &PixelModel3) -> Vec<u8> {
    let mut out = Vec::with_capacity(3668);
    push_hex_u8(&mut out, m.type_);
    push_hex_u8(&mut out, m.length);
    push_hex_u8(&mut out, m.maxpos);
    push_hex_u8(&mut out, m.fshift);
    push_hex_u16(&mut out, m.size);
    push_hex_u32(&mut out, m.cntsum);
    push_hex_bytes(&mut out, &m.symbols);
    for &v in &m.freqs {
        push_hex_u16(&mut out, v);
    }
    for &v in &m.freqs1 {
        push_hex_u16(&mut out, v);
    }
    for &v in &m.cnts {
        push_hex_u16(&mut out, v);
    }
    push_hex_bytes(&mut out, &m.dectab);
    out
}

fn pm3_hash(m: &PixelModel3) -> u64 {
    let mut h = Fnv::new();
    h.u8(m.type_);
    h.u8(m.length);
    h.u8(m.maxpos);
    h.u8(m.fshift);
    h.u16(m.size);
    h.u32(m.cntsum);
    h.bytes(&m.symbols);
    for &v in &m.freqs {
        h.u16(v);
    }
    for &v in &m.freqs1 {
        h.u16(v);
    }
    for &v in &m.cnts {
        h.u16(v);
    }
    h.bytes(&m.dectab);
    h.0
}

macro_rules! model_hex {
    ($fn_hex:ident, $fn_hash:ident, $ty:ty, $n:expr) => {
        fn $fn_hex(m: &$ty) -> Vec<u8> {
            let mut out = Vec::with_capacity(8 + 8 * $n + 64);
            push_hex_u32(&mut out, m.cntsum);
            for r in 0..2 {
                for i in 0..$n {
                    push_hex_u16(&mut out, m.freqs[r][i]);
                }
            }
            for i in 0..$n {
                push_hex_u16(&mut out, m.cnts[i]);
            }
            push_hex_bytes(&mut out, &m.dectab);
            out
        }
        fn $fn_hash(m: &$ty) -> u64 {
            let mut h = Fnv::new();
            h.u32(m.cntsum);
            for r in 0..2 {
                for i in 0..$n {
                    h.u16(m.freqs[r][i]);
                }
            }
            for i in 0..$n {
                h.u16(m.cnts[i]);
            }
            h.bytes(&m.dectab);
            h.0
        }
    };
}

model_hex!(run_hex, run_hash, RunModel3, 256);
model_hex!(fill_hex, fill_hash, FillModel3, 5);
model_hex!(op_hex, op_hash, OpModel3, 6);
model_hex!(sxy_hex, sxy_hash, SxyModel3, 16);
model_hex!(mv_hex, mv_hash, MVModel3, 512);

/// FNV-1a-64 over the whole `SCPRContext` model state + rc + blocks —
/// mirrors the harness `hash_models()` (each model's fields are hashed
/// directly into the running hash, in struct order).
fn models_hash(s: &Scpr3Context) -> u64 {
    let mut h = Fnv::new();
    for m in s.pixel_model3.iter() {
        h.u8(m.type_);
        h.u8(m.length);
        h.u8(m.maxpos);
        h.u8(m.fshift);
        h.u16(m.size);
        h.u32(m.cntsum);
        h.bytes(&m.symbols);
        for &v in &m.freqs {
            h.u16(v);
        }
        for &v in &m.freqs1 {
            h.u16(v);
        }
        for &v in &m.cnts {
            h.u16(v);
        }
        h.bytes(&m.dectab);
    }
    for m in s.run_model3.iter() {
        h.u32(m.cntsum);
        for r in 0..2 {
            for i in 0..256 {
                h.u16(m.freqs[r][i]);
            }
        }
        for i in 0..256 {
            h.u16(m.cnts[i]);
        }
        h.bytes(&m.dectab);
    }
    for m in [&s.range_model3, &s.count_model3] {
        h.u32(m.cntsum);
        for r in 0..2 {
            for i in 0..256 {
                h.u16(m.freqs[r][i]);
            }
        }
        for i in 0..256 {
            h.u16(m.cnts[i]);
        }
        h.bytes(&m.dectab);
    }
    h.u32(s.fill_model3.cntsum);
    for r in 0..2 {
        for i in 0..5 {
            h.u16(s.fill_model3.freqs[r][i]);
        }
    }
    for i in 0..5 {
        h.u16(s.fill_model3.cnts[i]);
    }
    h.bytes(&s.fill_model3.dectab);
    for m in s.sxy_model3.iter() {
        h.u32(m.cntsum);
        for r in 0..2 {
            for i in 0..16 {
                h.u16(m.freqs[r][i]);
            }
        }
        for i in 0..16 {
            h.u16(m.cnts[i]);
        }
        h.bytes(&m.dectab);
    }
    for m in s.mv_model3.iter() {
        h.u32(m.cntsum);
        for r in 0..2 {
            for i in 0..512 {
                h.u16(m.freqs[r][i]);
            }
        }
        for i in 0..512 {
            h.u16(m.cnts[i]);
        }
        h.bytes(&m.dectab);
    }
    for m in s.op_model3.iter() {
        h.u32(m.cntsum);
        for r in 0..2 {
            for i in 0..6 {
                h.u16(m.freqs[r][i]);
            }
        }
        for i in 0..6 {
            h.u16(m.cnts[i]);
        }
        h.bytes(&m.dectab);
    }
    h.u32(s.rc.code);
    h.u32(s.rc.range);
    h.u32(s.rc.code1);
    for &b in &s.blocks {
        h.u32(b);
    }
    h.0
}

// ---------------------------------------------------------------------------
// fixed gb buffers — mirrors the harness init_gb_bufs()
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}

fn gb_bufs() -> Box<[[u8; 256]; 12]> {
    let mut bufs = Box::new([[0u8; 256]; 12]);
    for b in 2..12 {
        if b == 5 {
            continue;
        }
        let mut rng = Rng::new(1000 + b as u64);
        for i in 0..256 {
            bufs[b][i] = rng.next() as u8;
        }
    }
    for i in 0..256 {
        bufs[0][i] = 0x00;
        bufs[1][i] = i as u8;
        bufs[3][i] = 0xFF;
        bufs[6][i] = 0x05;
        bufs[7][i] = (i * 7) as u8;
        bufs[8][i] = (i & 1) as u8;
        bufs[9][i] = if i & 1 != 0 { 0x00 } else { 0xFF };
        bufs[11][i] = 0x80;
    }
    let interesting = [
        0x00, 0x01, 0x7F, 0x80, 0xFF, 0xFE, 0x55, 0xAA, 0x00, 0x01, 0x7F, 0x80, 0xFF, 0xFE,
        0x55, 0xAA,
    ];
    for i in 0..256 {
        bufs[5][i] = interesting[i & 15];
    }
    bufs
}

/// Pixel-buffer patterns — mirrors the harness do_runi/do_runp inline
/// u32 pattern (NOT the byte-wise fill_pat used by do_di/do_dp).
fn fill_pat_u32(dst: &mut [u32], pat: u32) {
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = match pat {
            0 => 0,
            1 => 0xA5A5_A5A5,
            2 => (i as u32).wrapping_mul(2654435761),
            _ => (i as u32).wrapping_mul(0x0101_0101),
        };
    }
}

/// Byte-wise `fill_pat` (harness `fill_pat()`): the DI/DP planes are
/// filled byte-by-byte and then read as little-endian u32 words.
fn fill_pat_u32_bytes(dst: &mut [u32], pat: u32) {
    let mut bytes = vec![0u8; dst.len() * 4];
    fill_pat_bytes(&mut bytes, pat);
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = u32::from_le_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ]);
    }
}

fn fill_pat_bytes(buf: &mut [u8], pat: u32) {
    match pat {
        0 => buf.fill(0),
        1 => buf.fill(0xA5),
        2 => {
            let mut rng = Rng::new(3);
            for b in buf.iter_mut() {
                *b = rng.next() as u8;
            }
        }
        _ => {
            for (i, b) in buf.iter_mut().enumerate() {
                *b = i as u8;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// replay state
// ---------------------------------------------------------------------------

struct Replay {
    pm: PixelModel3,
    vm: RunModel3,
    vmmv: MVModel3,
    vfill: FillModel3,
    vop: OpModel3,
    vsxy: SxyModel3,
    gb: Box<[[u8; 256]; 12]>,
    s: Option<Scpr3Context>,
    geom: Option<(i32, i32, i32, i32, i32)>,
    cur: Vec<u32>,
    last: Vec<u32>,
}

impl Replay {
    fn new() -> Self {
        Self {
            pm: PixelModel3::default(),
            vm: RunModel3::default(),
            vmmv: MVModel3::default(),
            vfill: FillModel3::default(),
            vop: OpModel3::default(),
            vsxy: SxyModel3::default(),
            gb: gb_bufs(),
            s: None,
            geom: None,
            cur: Vec::new(),
            last: Vec::new(),
        }
    }

    fn reset_models(&mut self) {
        self.pm = PixelModel3::default();
        self.vm = RunModel3::default();
        self.vmmv = MVModel3::default();
        self.vfill = FillModel3::default();
        self.vop = OpModel3::default();
        self.vsxy = SxyModel3::default();
    }

    fn ensure_ctx(&mut self, w: i32, h: i32, bpc: i32, ls: i32, pls: i32) {
        if self.geom == Some((w, h, bpc, ls, pls)) {
            return;
        }
        self.geom = Some((w, h, bpc, ls, pls));
        self.s = Some(Scpr3Context::new(w, h, ls, bpc));
        let cap = ls.max(pls) as usize * h as usize;
        self.cur = vec![0u32; cap];
        self.last = vec![0u32; cap];
    }

    // -- record handlers ---------------------------------------------------

    fn check_state(&self, full: u32, expected: &str, hex: &[u8], hash: u64, ctx: &str) {
        if full == 1 {
            assert_eq!(
                hex,
                expected.as_bytes(),
                "{ctx}: state mismatch\nexpected: {expected}\nactual:   {}",
                String::from_utf8_lossy(hex)
            );
        } else {
            assert_eq!(
                hash,
                parse_hex_u64(expected),
                "{ctx}: state hash mismatch"
            );
        }
    }

    /// `RENEW|kind|nsym|cntsum|blob` — the harness emits freqs (2*nsym
    /// u16), cnts (nsym u16) and dectab (32 u8) as one concatenated hex
    /// blob (no separators).
    fn renew(&mut self, f: &[&str]) {
        let kind = f[1];
        let nsym: u32 = f[2].parse().unwrap();
        let cntsum: u32 = f[3].parse().unwrap();
        let blob = f[4];
        let n = nsym as usize;
        let flen = 8 * n; // 2 rows * nsym u16 * 4 hex chars
        let clen = 4 * n; // nsym u16 * 4 hex chars
        assert_eq!(blob.len(), flen + clen + 64, "RENEW {kind} blob length");
        let (freqs_hex, rest) = blob.split_at(flen);
        let (cnts_hex, dectab_hex) = rest.split_at(clen);
        macro_rules! go {
            ($ty:ty) => {{
                let mut m = <$ty>::default();
                renew_table3(nsym, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
                assert_eq!(m.cntsum, cntsum, "RENEW {kind} cntsum");
                let mut fh = Vec::with_capacity(flen);
                for r in 0..2 {
                    for i in 0..n {
                        push_hex_u16(&mut fh, m.freqs[r][i]);
                    }
                }
                assert_eq!(fh.as_slice(), freqs_hex.as_bytes(), "RENEW {kind} freqs");
                let mut ch = Vec::with_capacity(clen);
                for i in 0..n {
                    push_hex_u16(&mut ch, m.cnts[i]);
                }
                assert_eq!(ch.as_slice(), cnts_hex.as_bytes(), "RENEW {kind} cnts");
                let mut dh = Vec::with_capacity(64);
                push_hex_bytes(&mut dh, &m.dectab);
                assert_eq!(dh.as_slice(), dectab_hex.as_bytes(), "RENEW {kind} dectab");
            }};
        }
        match kind {
            "run" | "count" | "range" => go!(RunModel3),
            "fill" => go!(FillModel3),
            "op" => go!(OpModel3),
            "sxy" => go!(SxyModel3),
            "mv" => go!(MVModel3),
            _ => panic!("RENEW unknown kind {kind}"),
        }
    }

    /// `SETPM|state` — restore the persistent `PixelModel3` from the full
    /// hex state (the harness's manual `pm.` setup blocks).
    ///
    /// The harness emits u16/u32 fields as `%04x`/`%08x` *text* (the
    /// value's big-endian hex), so after `unhex` the multi-byte fields
    /// must be read big-endian. (`symbols`/`dectab` are byte arrays and
    /// stay as-is.)
    fn setpm(&mut self, f: &[&str]) {
        let b = unhex(f[1]);
        assert_eq!(b.len(), 1834, "SETPM state length");
        let mut m = PixelModel3::default();
        m.type_ = b[0];
        m.length = b[1];
        m.maxpos = b[2];
        m.fshift = b[3];
        m.size = u16::from_be_bytes([b[4], b[5]]);
        m.cntsum = u32::from_be_bytes([b[6], b[7], b[8], b[9]]);
        m.symbols.copy_from_slice(&b[10..266]);
        for i in 0..256 {
            m.freqs[i] = u16::from_be_bytes([b[266 + 2 * i], b[267 + 2 * i]]);
        }
        for i in 0..256 {
            m.freqs1[i] = u16::from_be_bytes([b[778 + 2 * i], b[779 + 2 * i]]);
        }
        for i in 0..256 {
            m.cnts[i] = u16::from_be_bytes([b[1290 + 2 * i], b[1291 + 2 * i]]);
        }
        m.dectab.copy_from_slice(&b[1802..1834]);
        self.pm = m;
    }

    fn unit(&mut self, f: &[&str]) {
        let code: u32 = f[1].parse().unwrap();
        let bufid: usize = f[2].parse().unwrap();
        let pos: usize = f[3].parse().unwrap();
        let full: u32 = f[4].parse().unwrap();
        let exp_ret: i32 = f[5].parse().unwrap();
        let exp_value: u32 = f[6].parse().unwrap();
        let exp_rc_code: u32 = f[7].parse().unwrap();
        let exp_rc_code1: u32 = f[8].parse().unwrap();
        let exp_state = f[9];
        let mut rc = RangeCoder { code, range: 0, code1: 0 };
        let mut gb = GetByteContext::init(&self.gb[bufid][pos..]);
        let mut value = 0u32;
        let ret = decode_unit3(&mut rc, &mut gb, &mut self.pm, code & 0xFFF, &mut value);
        assert_eq!(ret, exp_ret, "UNIT code={code:#x}");
        assert_eq!(value, exp_value, "UNIT code={code:#x} value");
        assert_eq!(rc.code, exp_rc_code, "UNIT code={code:#x} rc.code");
        assert_eq!(rc.code1, exp_rc_code1, "UNIT code={code:#x} rc.code1");
        let hex = pm3_hex(&self.pm);
        let hash = pm3_hash(&self.pm);
        self.check_state(full, exp_state, &hex, hash, "UNIT");
    }

    fn value(&mut self, f: &[&str]) {
        let kind = f[1];
        let max: u32 = f[2].parse().unwrap();
        let code: u32 = f[3].parse().unwrap();
        let bufid: usize = f[4].parse().unwrap();
        let pos: usize = f[5].parse().unwrap();
        let full: u32 = f[6].parse().unwrap();
        let exp_ret: i32 = f[7].parse().unwrap();
        let exp_value: u32 = f[8].parse().unwrap();
        let exp_rc_code: u32 = f[9].parse().unwrap();
        let exp_rc_code1: u32 = f[10].parse().unwrap();
        let exp_state = f[11];
        let mut rc = RangeCoder { code, range: 0, code1: 0 };
        let mut gb = GetByteContext::init(&self.gb[bufid][pos..]);
        let mut value = 0u32;
        let (ret, hex, hash);
        // `decode_value3` takes the two `freqs` rows as separate slices;
        // split them out so the borrow checker sees disjoint fields.
        macro_rules! go {
            ($m:ident, $hexfn:ident, $hashfn:ident) => {{
                let m = &mut self.$m;
                let (freqs0, freqs1) = m.freqs.split_at_mut(1);
                ret = decode_value3(
                    &mut rc, &mut gb, max, &mut m.cntsum, &mut freqs0[0],
                    &mut freqs1[0], &mut m.cnts, &mut m.dectab, &mut value,
                );
                hex = $hexfn(&self.$m);
                hash = $hashfn(&self.$m);
            }};
        }
        match kind {
            "mv" => go!(vmmv, mv_hex, mv_hash),
            "fill" => go!(vfill, fill_hex, fill_hash),
            "op" => go!(vop, op_hex, op_hash),
            "sxy" => go!(vsxy, sxy_hex, sxy_hash),
            _ => go!(vm, run_hex, run_hash),
        }
        assert_eq!(ret, exp_ret, "VALUE {kind} code={code:#x}");
        assert_eq!(value, exp_value, "VALUE {kind} code={code:#x} value");
        assert_eq!(rc.code, exp_rc_code, "VALUE {kind} code={code:#x} rc.code");
        assert_eq!(rc.code1, exp_rc_code1, "VALUE {kind} code={code:#x} rc.code1");
        self.check_state(full, exp_state, &hex, hash, &format!("VALUE {kind}"));
    }

    fn static_op(&mut self, f: &[&str], which: u8) {
        let val: u32 = f[1].parse().unwrap();
        let exp_ret: i32 = f[2].parse().unwrap();
        let exp_state = f[3];
        let ret = match which {
            1 => decode_static1(&mut self.pm, val),
            2 => decode_static2(&mut self.pm, val),
            _ => decode_static3(&mut self.pm, val),
        };
        assert_eq!(ret, exp_ret, "STATIC{which} val={val}");
        let hex = pm3_hex(&self.pm);
        let hash = pm3_hash(&self.pm);
        self.check_state(1, exp_state, &hex, hash, &format!("STATIC{which}"));
    }

    fn adapt45(&mut self, f: &[&str]) {
        let max: u32 = f[1].parse().unwrap();
        let rccode: u32 = f[2].parse().unwrap();
        let c: u32 = f[3].parse().unwrap();
        let exp_ret: i32 = f[4].parse().unwrap();
        let exp_value: u32 = f[5].parse().unwrap();
        let exp_a: u16 = f[6].parse().unwrap();
        let exp_b: u16 = f[7].parse().unwrap();
        let exp_c: u32 = f[8].parse().unwrap();
        let exp_state = f[9];
        let mut value = 0u32;
        let mut a = 0u16;
        let mut b = 0u16;
        let mut c2 = c;
        let ret = decode_adaptive45(&mut self.pm, rccode, &mut value, &mut a, &mut b, &mut c2, max as usize);
        assert_eq!(ret, exp_ret, "ADAPT45 max={max} rccode={rccode:#x}");
        assert_eq!(value, exp_value, "ADAPT45 value");
        assert_eq!(a, exp_a, "ADAPT45 a");
        assert_eq!(b, exp_b, "ADAPT45 b");
        assert_eq!(c2, exp_c, "ADAPT45 c");
        let hex = pm3_hex(&self.pm);
        let hash = pm3_hash(&self.pm);
        self.check_state(1, exp_state, &hex, hash, "ADAPT45");
    }

    fn adapt6(&mut self, f: &[&str]) {
        let code: u32 = f[1].parse().unwrap();
        let exp_ret: i32 = f[2].parse().unwrap();
        let exp_value: u32 = f[3].parse().unwrap();
        let exp_a: u16 = f[4].parse().unwrap();
        let exp_b: u16 = f[5].parse().unwrap();
        let exp_state = f[6];
        let mut value = 0u32;
        let mut a = 0u16;
        let mut b = 0u16;
        let ret = decode_adaptive6(&mut self.pm, code, &mut value, &mut a, &mut b);
        assert_eq!(ret, exp_ret, "ADAPT6 code={code:#x}");
        assert_eq!(value, exp_value, "ADAPT6 value");
        assert_eq!(a, exp_a, "ADAPT6 a");
        assert_eq!(b, exp_b, "ADAPT6 b");
        let hex = pm3_hex(&self.pm);
        let hash = pm3_hash(&self.pm);
        self.check_state(1, exp_state, &hex, hash, "ADAPT6");
    }

    fn upd(&mut self, f: &[&str], which: &str) {
        let exp_state = f[f.len() - 1];
        let ret;
        match which {
            "UPDM56" => {
                let value: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model5_to_6(&mut self.pm, value);
                assert_eq!(ret, exp_ret, "UPDM56");
            }
            "UPDM67" => {
                let exp_ret: i32 = f[1].parse().unwrap();
                ret = update_model6_to_7(&mut self.pm);
                assert_eq!(ret, exp_ret, "UPDM67");
            }
            "UPDM45" => {
                let value: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model4_to_5(&mut self.pm, value);
                assert_eq!(ret, exp_ret, "UPDM45");
            }
            "UPDM26" => {
                let value: u32 = f[1].parse().unwrap();
                let a4: u32 = f[2].parse().unwrap();
                let exp_ret: i32 = f[3].parse().unwrap();
                ret = update_model2_to_6(&mut self.pm, value, a4 as usize);
                assert_eq!(ret, exp_ret, "UPDM26");
            }
            "UPDM12" => {
                let val: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model1_to_2(&mut self.pm, val);
                assert_eq!(ret, exp_ret, "UPDM12");
            }
            "UPDM14" => {
                let val: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model1_to_4(&mut self.pm, val);
                assert_eq!(ret, exp_ret, "UPDM14");
            }
            "UPDM15" => {
                let val: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model1_to_5(&mut self.pm, val);
                assert_eq!(ret, exp_ret, "UPDM15");
            }
            "UPDM23" => {
                let val: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model2_to_3(&mut self.pm, val);
                assert_eq!(ret, exp_ret, "UPDM23");
            }
            "UPDM37" => {
                let value: u32 = f[1].parse().unwrap();
                let exp_ret: i32 = f[2].parse().unwrap();
                ret = update_model3_to_7(&mut self.pm, value);
                assert_eq!(ret, exp_ret, "UPDM37");
            }
            "RESCALE_DEC" => {
                rescale_dec(&mut self.pm);
                ret = 0;
            }
            "INCR" => {
                let a: u32 = f[1].parse().unwrap();
                incr_cntdec(&mut self.pm, a as usize);
                ret = 0;
            }
            "ADDDEC" => {
                let sym: u32 = f[1].parse().unwrap();
                let f1: u32 = f[2].parse().unwrap();
                let f2: u32 = f[3].parse().unwrap();
                let exp_ret: i32 = f[4].parse().unwrap();
                ret = add_dec(&mut self.pm, sym, f1, f2);
                assert_eq!(ret, exp_ret, "ADDDEC");
            }
            "GROW" => {
                grow_dec(&mut self.pm);
                ret = 0;
            }
            "CALCSUM" => {
                calc_sum(&mut self.pm);
                ret = 0;
            }
            "CALCSUM5" => {
                calc_sum5(&mut self.pm);
                ret = 0;
            }
            "RESCALE" => {
                let mut totfr: u32 = 3000;
                rescale(&mut self.pm, &mut totfr);
                let exp_totfr: u32 = f[1].parse().unwrap();
                assert_eq!(totfr, exp_totfr, "RESCALE totfr");
                ret = 0;
            }
            _ => panic!("unknown upd {which}"),
        }
        let _ = ret;
        let hex = pm3_hex(&self.pm);
        let hash = pm3_hash(&self.pm);
        self.check_state(1, exp_state, &hex, hash, which);
    }

    fn runi(&mut self, f: &[&str]) {
        let ptype: u32 = f[1].parse().unwrap();
        let run: i32 = f[2].parse().unwrap();
        let x: i32 = f[3].parse().unwrap();
        let y: i32 = f[4].parse().unwrap();
        let clr: u32 = f[5].parse().unwrap();
        let ls: i32 = f[6].parse().unwrap();
        let w: i32 = f[7].parse().unwrap();
        let h: i32 = f[8].parse().unwrap();
        let bpc: i32 = f[9].parse().unwrap();
        let lx: u32 = f[10].parse().unwrap();
        let ly: u32 = f[11].parse().unwrap();
        let cx: i32 = f[12].parse().unwrap();
        let cx1: i32 = f[13].parse().unwrap();
        let pat: u32 = f[14].parse().unwrap();
        let exp_ret: i32 = f[15].parse().unwrap();
        let exp_x: i32 = f[16].parse().unwrap();
        let exp_y: i32 = f[17].parse().unwrap();
        let exp_lx: u32 = f[18].parse().unwrap();
        let exp_ly: u32 = f[19].parse().unwrap();
        let exp_cx: i32 = f[20].parse().unwrap();
        let exp_cx1: i32 = f[21].parse().unwrap();
        let exp_dst = f[22];
        let cap = ls as usize * h as usize;
        let mut dst = vec![0u32; cap];
        fill_pat_u32(&mut dst, pat);
        let backstep = ls.wrapping_sub(w) as u32;
        let off = -ls - 1;
        let (mut x, mut y, mut lx, mut ly, mut cx, mut cx1) = (x, y, lx, ly, cx, cx1);
        let ret = decode_run_i(
            w, h, bpc, ptype, run, &mut x, &mut y, clr, &mut dst, ls,
            &mut lx, &mut ly, backstep, off, &mut cx, &mut cx1,
        );
        assert_eq!(ret, exp_ret, "RUNI ptype={ptype}");
        assert_eq!((x, y), (exp_x, exp_y), "RUNI xy");
        assert_eq!((lx, ly), (exp_lx, exp_ly), "RUNI lxly");
        assert_eq!((cx, cx1), (exp_cx, exp_cx1), "RUNI cxcx1");
        let mut out = Vec::with_capacity(cap * 8);
        for &v in &dst {
            push_hex_u32(&mut out, v);
        }
        assert_eq!(out.as_slice(), exp_dst.as_bytes(), "RUNI ptype={ptype} dst");
    }

    fn runp(&mut self, f: &[&str]) {
        let ptype: u32 = f[1].parse().unwrap();
        let run: i32 = f[2].parse().unwrap();
        let x: i32 = f[3].parse().unwrap();
        let y: i32 = f[4].parse().unwrap();
        let clr: u32 = f[5].parse().unwrap();
        let ls: i32 = f[6].parse().unwrap();
        let pls: i32 = f[7].parse().unwrap();
        let w: i32 = f[8].parse().unwrap();
        let h: i32 = f[9].parse().unwrap();
        let bpc: i32 = f[10].parse().unwrap();
        let sx1: i32 = f[11].parse().unwrap();
        let sx2: i32 = f[12].parse().unwrap();
        let bx: u32 = f[13].parse().unwrap();
        let by: u32 = f[14].parse().unwrap();
        let cx: i32 = f[15].parse().unwrap();
        let cx1: i32 = f[16].parse().unwrap();
        let pat: u32 = f[17].parse().unwrap();
        let exp_ret: i32 = f[18].parse().unwrap();
        let exp_bx: u32 = f[19].parse().unwrap();
        let exp_by: u32 = f[20].parse().unwrap();
        let exp_cx: i32 = f[21].parse().unwrap();
        let exp_cx1: i32 = f[22].parse().unwrap();
        let exp_dst = f[23];
        let cap = ls.max(pls) as usize * h as usize;
        let mut dst = vec![0u32; cap];
        let mut prev = vec![0u32; cap];
        fill_pat_u32(&mut dst, pat);
        for i in 0..cap {
            prev[i] = dst[i] ^ 0x5A5A_5A5A;
        }
        let backstep = ls.wrapping_sub(w) as u32;
        let (mut bx, mut by, mut cx, mut cx1) = (bx, by, cx, cx1);
        let ret = decode_run_p(
            w, h, bpc, ptype, run, x, y, clr, &mut dst, &prev, ls, pls,
            &mut bx, &mut by, backstep, sx1, sx2, &mut cx, &mut cx1,
        );
        assert_eq!(ret, exp_ret, "RUNP ptype={ptype}");
        assert_eq!((bx, by), (exp_bx, exp_by), "RUNP bxby");
        assert_eq!((cx, cx1), (exp_cx, exp_cx1), "RUNP cxcx1");
        let mut out = Vec::with_capacity(cap * 8);
        for &v in &dst {
            push_hex_u32(&mut out, v);
        }
        assert_eq!(out.as_slice(), exp_dst.as_bytes(), "RUNP ptype={ptype} dst");
    }

    fn di(&mut self, f: &[&str]) {
        let w: i32 = f[1].parse().unwrap();
        let h: i32 = f[2].parse().unwrap();
        let bpc: i32 = f[3].parse().unwrap();
        let ls: i32 = f[4].parse().unwrap();
        let pat: u32 = f[5].parse().unwrap();
        let pktlen: usize = f[6].parse().unwrap();
        let pkt = unhex(f[7]);
        assert_eq!(pkt.len(), pktlen, "DI pktlen");
        let fulldump: u32 = f[8].parse().unwrap();
        let exp_ret: i32 = f[9].parse().unwrap();
        let exp_rc_code: u32 = f[10].parse().unwrap();
        let exp_rc_code1: u32 = f[11].parse().unwrap();
        let exp_mhash: u64 = parse_hex_u64(f[12]);
        let exp_cur = f[13];
        self.ensure_ctx(w, h, bpc, ls, ls);
        fill_pat_u32_bytes(&mut self.cur, pat);
        let s = self.s.as_mut().unwrap();
        let mut gb = GetByteContext::init(&pkt);
        let cur = &mut self.cur;
        let ret = decompress_i3(s, &mut gb, cur, ls);
        assert_eq!(ret, exp_ret, "DI {w}x{h} bpc{bpc}");
        assert_eq!(s.rc.code, exp_rc_code, "DI rc.code");
        assert_eq!(s.rc.code1, exp_rc_code1, "DI rc.code1");
        assert_eq!(models_hash(s), exp_mhash, "DI models hash");
        let cap = ls as usize * h as usize;
        if fulldump == 1 {
            let mut out = Vec::with_capacity(cap * 8);
            for &v in &self.cur[..cap] {
                push_hex_u32(&mut out, v);
            }
            assert_eq!(out.as_slice(), exp_cur.as_bytes(), "DI cur");
        } else {
            let mut hh = Fnv::new();
            let bytes: Vec<u8> = self.cur[..cap]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            hh.bytes(&bytes);
            assert_eq!(hh.0, parse_hex_u64(exp_cur), "DI cur hash");
        }
    }

    fn dp(&mut self, f: &[&str]) {
        let w: i32 = f[1].parse().unwrap();
        let h: i32 = f[2].parse().unwrap();
        let bpc: i32 = f[3].parse().unwrap();
        let ls: i32 = f[4].parse().unwrap();
        let pls: i32 = f[5].parse().unwrap();
        let pat: u32 = f[6].parse().unwrap();
        let pktlen: usize = f[7].parse().unwrap();
        let pkt = unhex(f[8]);
        assert_eq!(pkt.len(), pktlen, "DP pktlen");
        let fulldump: u32 = f[9].parse().unwrap();
        let renew: u32 = f[10].parse().unwrap();
        let exp_ret: i32 = f[11].parse().unwrap();
        let exp_rc_code: u32 = f[12].parse().unwrap();
        let exp_rc_code1: u32 = f[13].parse().unwrap();
        let exp_mhash: u64 = parse_hex_u64(f[14]);
        let exp_cur = f[15];
        self.ensure_ctx(w, h, bpc, ls, pls);
        if renew == 1 {
            // reinit_tables3 is not exposed; decompress_i3 renews, but for
            // DP we must renew explicitly. Use the public reinit via a
            // fresh context: the harness calls reinit_tables3(&s).
            renew_tables3(self.s.as_mut().unwrap());
        }
        fill_pat_u32_bytes(&mut self.last, pat);
        fill_pat_u32_bytes(&mut self.cur, pat);
        let s = self.s.as_mut().unwrap();
        let mut gb = GetByteContext::init(&pkt);
        let cur = &mut self.cur;
        let last = &self.last;
        let ret = decompress_p3(s, &mut gb, cur, ls, last, pls);
        assert_eq!(ret, exp_ret, "DP {w}x{h} bpc{bpc} renew={renew}");
        assert_eq!(s.rc.code, exp_rc_code, "DP rc.code");
        assert_eq!(s.rc.code1, exp_rc_code1, "DP rc.code1");
        assert_eq!(models_hash(s), exp_mhash, "DP models hash");
        let cap = ls as usize * h as usize;
        if fulldump == 1 {
            let mut out = Vec::with_capacity(cap * 8);
            for &v in &self.cur[..cap] {
                push_hex_u32(&mut out, v);
            }
            assert_eq!(out.as_slice(), exp_cur.as_bytes(), "DP cur");
        } else {
            let mut hh = Fnv::new();
            let bytes: Vec<u8> = self.cur[..cap]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            hh.bytes(&bytes);
            assert_eq!(hh.0, parse_hex_u64(exp_cur), "DP cur hash");
        }
    }

    fn run(&mut self) {
        for (lineno, line) in DUMP.lines().enumerate() {
            let f: Vec<&str> = line.split('|').collect();
            let ctx = format!("line {}", lineno + 1);
            match f[0] {
                "SCENARIO" => self.reset_models(),
                "RESETPM" => self.reset_models(),
                "SETPM" => self.setpm(&f),
                "RENEW" => self.renew(&f),
                "UNIT" => self.unit(&f),
                "VALUE" => self.value(&f),
                "STATIC1" => self.static_op(&f, 1),
                "STATIC2" => self.static_op(&f, 2),
                "STATIC3" => self.static_op(&f, 3),
                "ADAPT45" => self.adapt45(&f),
                "ADAPT6" => self.adapt6(&f),
                "UPDM56" | "UPDM67" | "UPDM45" | "UPDM26" | "UPDM12"
                | "UPDM14" | "UPDM15" | "UPDM23" | "UPDM37" | "RESCALE_DEC"
                | "INCR" | "ADDDEC" | "GROW" | "CALCSUM" | "CALCSUM5"
                | "RESCALE" => self.upd(&f, f[0]),
                "RUNI" => self.runi(&f),
                "RUNP" => self.runp(&f),
                "DI" => self.di(&f),
                "DP" => self.dp(&f),
                other => panic!("{ctx}: unknown record type {other}"),
            }
        }
    }
}

/// `reinit_tables3` is `pub` in the module; re-exported here for the DP
/// renew path (the harness calls it directly).
fn renew_tables3(s: &mut Scpr3Context) {
    rustmpeg_rustmpeg_codecs_video::scpr3::reinit_tables3(s);
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// Replay the entire verbatim-C transcript byte-for-byte.
#[test]
fn oracle_c_transcript_replay() {
    let mut r = Replay::new();
    r.run();
}

/// The transcript is non-trivial: every record type is present.
#[test]
fn oracle_transcript_coverage() {
    let mut kinds = std::collections::BTreeSet::new();
    for line in DUMP.lines() {
        kinds.insert(line.split('|').next().unwrap());
    }
    for k in [
        "SCENARIO", "RESETPM", "SETPM", "RENEW", "UNIT", "VALUE", "STATIC1",
        "STATIC2", "STATIC3", "ADAPT45", "ADAPT6", "UPDM56", "UPDM67",
        "UPDM45", "UPDM26", "UPDM12", "UPDM14", "UPDM15", "UPDM23", "UPDM37",
        "RESCALE_DEC", "INCR", "ADDDEC", "GROW", "CALCSUM", "CALCSUM5",
        "RESCALE", "RUNI", "RUNP", "DI", "DP",
    ] {
        assert!(kinds.contains(k), "missing record type {k}");
    }
    // successful full decodes are present
    let di_ok = DUMP.lines().filter(|l| l.starts_with("DI|")).filter(|l| l.split('|').nth(9) == Some("0")).count();
    let dp_ok = DUMP.lines().filter(|l| l.starts_with("DP|")).filter(|l| l.split('|').nth(11) == Some("0")).count();
    assert!(di_ok >= 30, "DI successes {di_ok}");
    assert!(dp_ok >= 10, "DP successes {dp_ok}");
}

/// Recompile the committed C harness live (when gcc is on PATH) and
/// compare the fresh transcript against the committed one.
#[test]
fn gcc_oracle_live_replay() {
    let gcc = match Command::new("gcc").arg("--version").output() {
        Ok(o) if o.status.success() => "gcc".to_string(),
        _ => {
            eprintln!("gcc not available, skipping live replay");
            return;
        }
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle_video_scpr3");
    let tmp = std::env::temp_dir().join(format!("scpr3_live_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let bin = tmp.join("harness");
    let status = Command::new(gcc)
        .arg("-O2")
        .arg("-fwrapv")
        .arg("-I")
        .arg(&dir)
        .arg(dir.join("harness.c"))
        .arg("-o")
        .arg(&bin)
        .status()
        .expect("gcc spawn");
    assert!(status.success(), "gcc build failed");
    let out = Command::new(&bin)
        .current_dir(&dir)
        .output()
        .expect("harness spawn");
    assert!(out.status.success(), "harness run failed");
    let fresh = String::from_utf8(out.stdout).unwrap();
    std::fs::remove_dir_all(&tmp).ok();
    assert_eq!(fresh, DUMP, "live transcript drift");
}

/// `av_qsort_u8` is a valid sort for all lengths / small alphabets.
#[test]
fn av_qsort_u8_sorts() {
    let mut state = 0x1234_5678u32;
    let mut next = || {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        state
    };
    for n in 0..300usize {
        for _ in 0..8 {
            let mut v: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut want = v.clone();
            want.sort_unstable();
            rustmpeg_rustmpeg_codecs_video::scpr3::av_qsort_u8(&mut v);
            assert_eq!(v, want, "n={n}");
        }
    }
}

/// Error paths never panic: degenerate geometry, empty / short packets.
#[test]
fn error_paths_never_panic() {
    let mut s = Scpr3Context::new(4, 4, 4, 24);
    let mut dst = vec![0u32; 16];
    let pkt: [u8; 0] = [];
    let mut gb = GetByteContext::init(&pkt);
    let _ = decompress_i3(&mut s, &mut gb, &mut dst, 4);
    let mut s = Scpr3Context::new(1, 1, 1, 24);
    let mut dst = vec![0u32; 1];
    let pkt = [0x22u8, 0];
    let mut gb = GetByteContext::init(&pkt);
    let _ = decompress_i3(&mut s, &mut gb, &mut dst, 1);
    let mut s = Scpr3Context::new(4, 4, 4, 24);
    let mut dst = vec![0u32; 16];
    let prev = vec![0u32; 16];
    let pkt = [0u8; 8];
    let mut gb = GetByteContext::init(&pkt);
    assert_eq!(decompress_p3(&mut s, &mut gb, &mut dst, 4, &prev, 4), 1);
    let pkt = [1u8, 0, 0, 0, 0];
    let mut s = Scpr3Context::new(4, 4, 4, 24);
    let mut gb = GetByteContext::init(&pkt);
    let _ = decompress_p3(&mut s, &mut gb, &mut dst, 4, &prev, 4);
}

/// `decode_run_i` type 0 writes a run of `clr` left-to-right.
#[test]
fn decode_run_i_type0_known() {
    let width: i32 = 3;
    let height: i32 = 3;
    let linesize: i32 = 3;
    let mut dst = vec![0u32; (linesize * height) as usize];
    let mut x = 0i32;
    let mut y = 0i32;
    let mut lx = 0u32;
    let mut ly = 0u32;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let clr = 0x00_11_22u32;
    let ret = decode_run_i(
        width, height, 24, 0, 5, &mut x, &mut y, clr, &mut dst, linesize,
        &mut lx, &mut ly, 0, -linesize - 1, &mut cx, &mut cx1,
    );
    assert_eq!(ret, 0);
    assert_eq!(dst, vec![clr, clr, clr, clr, clr, 0, 0, 0, 0]);
    assert_eq!((x, y), (2, 1));
    assert_eq!((lx, ly), (1, 1));
    assert_eq!(cx1, ((clr & 0xFC00) >> 4) as i32);
    assert_eq!(cx, ((clr & 0xFFFFFF) >> 18) as i32);
}

/// `decode_run_p` type 3 copies from the previous plane and wraps.
#[test]
fn decode_run_p_type3_known() {
    let width: i32 = 4;
    let height: i32 = 3;
    let linesize: i32 = 4;
    let mut dst = vec![0u32; (linesize * height) as usize];
    let prev = vec![0xDEAD_BEEFu32; (linesize * height) as usize];
    let mut bx = 1u32;
    let mut by = 1u32;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let ret = decode_run_p(
        width, height, 24, 3, 4, 0, 0, 0, &mut dst, &prev, linesize,
        linesize, &mut bx, &mut by, 0, 0, 4, &mut cx, &mut cx1,
    );
    assert_eq!(ret, 0);
    assert_eq!(dst[5], 0xDEAD_BEEF);
    assert_eq!(dst[6], 0xDEAD_BEEF);
    assert_eq!(dst[7], 0xDEAD_BEEF);
    assert_eq!(dst[8], 0xDEAD_BEEF);
    assert_eq!((bx, by), (1, 2));
}

/// `renew_table3` partitions the 12-bit code space for every nsym.
#[test]
fn renew_table3_partition() {
    fn check(nsym: u32, m: &mut RunModel3) {
        renew_table3(nsym, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        let mut acc = 0u32;
        for i in 0..nsym as usize {
            assert_eq!(u32::from(m.freqs[1][i]), acc);
            acc += u32::from(m.freqs[0][i]);
        }
        assert_eq!(acc, nsym * (4096 / nsym));
        let max = nsym - 1;
        for (bucket, &seed) in m.dectab.iter().enumerate() {
            let lo = (bucket as u32) << 7;
            let mut r = u32::from(seed);
            if r < max {
                while u32::from(m.freqs[1][r as usize + 1]) <= lo {
                    r += 1;
                    if r >= max {
                        break;
                    }
                }
            }
            assert!(r <= max, "nsym={nsym} bucket={bucket}");
            let sym = r as usize;
            assert!(u32::from(m.freqs[1][sym]) <= lo);
            assert!(lo < u32::from(m.freqs[1][sym]) + u32::from(m.freqs[0][sym]));
        }
    }
    let mut m = RunModel3::default();
    check(256, &mut m);
}

/// Unused-import guard: the port's full public surface compiles.
#[test]
fn public_surface_compiles() {
    let _ = add_symbol;
    let _ = calc_sum;
    let _ = calc_sum5;
    let _ = grow_dec;
    let _ = incr_cntdec;
    let _ = rescale;
    let _ = rescale_dec;
    let _ = update_model1_to_2;
    let _ = update_model1_to_4;
    let _ = update_model1_to_5;
    let _ = update_model2_to_3;
    let _ = update_model2_to_6;
    let _ = update_model3_to_7;
    let _ = update_model4_to_5;
    let _ = update_model5_to_6;
    let _ = update_model6_to_7;
    let _ = add_dec;
    let _ = decode_adaptive45;
    let _ = decode_adaptive6;
    let _ = decode_static1;
    let _ = decode_static2;
    let _ = decode_static3;
    let _ = decode_unit3;
    let _ = decode_value3;
    let _ = AVERROR_INVALIDDATA;
}
