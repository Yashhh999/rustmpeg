//! Oracle batch 19 for the `libavutil/tx` subsystem (`tx.c`,
//! `tx_template.c` instantiated as `tx_float.c`, `tx_double.c` and
//! `tx_int32.c`, release/9.1).
//!
//! Oracle source: a C harness linked against the real release/9.1
//! `libavutil.a` (pure C build, `HAVE_X86ASM 0`, MSYS2 ucrt64 gcc). For every
//! `(AVTXType, length, direction, flags, scale)` case it records
//! * the codelet chain chosen by `av_tx_init` (parsed from the
//!   `AV_LOG_TRACE` "Transform tree" dump), and
//! * the FNV-1a hash of the zero-initialized output buffer after
//!   `av_tx_fn`, plus the init error code when initialization fails.
//!
//! The inputs are the deterministic LCG sequences used by the harness, so
//! the expected hashes pin the exact floating-point/int32 arithmetic of the
//! selected codelets. The fixture is `fixtures/tx_golden.txt`.
//!
//! Limits: the oracle was built on Windows x86-64 (SSE2 scalar C codelets;
//! `av_force_cpu_flags(0)`), so the hashes depend on the platform libm for
//! the twiddle tables. Error returns are stored symbolically (`ENOSYS`,
//! `EINVAL`, `ENOMEM`) because the Windows oracle's errno values differ from
//! the POSIX ones used by this workspace (e.g. `ENOSYS` is 40 there, 38
//! here). Only out-of-place calls are replayed (`dst != src`); in-place
//! aliasing is exercised separately through `run_inplace`, which copies the
//! input first.

use rustmpeg_util::tx::{
    av_tx_init_any, TxHandleAny, AV_TX_NB,
};

const GOLDEN: &str = include_str!("fixtures/tx_golden.txt");

const MAXS: usize = 8192;

fn fnv_bytes(it: impl Iterator<Item = u8>) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for b in it {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn hash_f32(v: &[f32], n: usize) -> u64 {
    fnv_bytes(v[..n].iter().flat_map(|x| x.to_ne_bytes()))
}
fn hash_f64(v: &[f64], n: usize) -> u64 {
    fnv_bytes(v[..n].iter().flat_map(|x| x.to_ne_bytes()))
}
fn hash_i32(v: &[i32], n: usize) -> u64 {
    fnv_bytes(v[..n].iter().flat_map(|x| x.to_ne_bytes()))
}

fn fill_f(p: &mut [f32], n: usize, mut seed: u32) {
    for v in p.iter_mut().take(n) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((seed >> 8) as i32) as f32 / 8388608.0 - 1.0;
    }
}
fn fill_d(p: &mut [f64], n: usize, mut seed: u32) {
    for v in p.iter_mut().take(n) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = f64::from(((seed >> 8) as i32)) / 8388608.0 - 1.0;
    }
}
fn fill_i(p: &mut [i32], n: usize, mut seed: u32) {
    for v in p.iter_mut().take(n) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((seed >> 4) as i32).wrapping_sub(0x08000000);
    }
}

fn errno_by_name(n: &str) -> i32 {
    match n {
        "ENOSYS" => -38,
        "EINVAL" => -22,
        "ENOMEM" => -12,
        _ => n.parse().unwrap(),
    }
}

struct Case {
    type_id: i32,
    len: i32,
    inv: bool,
    flags: u64,
    scale: f64,
    names: String,
    in_n: usize,
    out_n: usize,
    out_hash: Option<u64>,
    err: Option<String>,
}

fn parse(line: &str) -> Option<Case> {
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() < 6 {
        return None;
    }
    let mut c = Case {
        type_id: toks[0][1..].parse().ok()?,
        len: toks[1][1..].parse().ok()?,
        inv: toks[2] == "inv1",
        flags: toks[3][1..].parse().ok()?,
        scale: toks[4][1..].parse().ok()?,
        names: toks[5][2..].to_string(),
        in_n: 0,
        out_n: 0,
        out_hash: None,
        err: None,
    };
    for t in &toks[6..] {
        if let Some(v) = t.strip_prefix("in") {
            c.in_n = v.parse().ok()?;
        } else if let Some(v) = t.strip_prefix("out") {
            c.out_n = v.parse().ok()?;
        } else if let Some(v) = t.strip_prefix("OH") {
            c.out_hash = Some(u64::from_str_radix(v, 16).ok()?);
        } else if let Some(v) = t.strip_prefix("ERR=") {
            c.err = Some(v.to_string());
        }
    }
    Some(c)
}

fn expected_names(c: &Case) -> Vec<String> {
    if c.names == "-" {
        Vec::new()
    } else {
        c.names.split('>').map(str::to_string).collect()
    }
}

#[test]
fn tx_matches_release_9_1_c_oracle() {
    let mut n = 0usize;
    let mut bad: Vec<String> = Vec::new();

    for line in GOLDEN.lines() {
        let Some(c) = parse(line) else { continue };
        n += 1;
        let case = format!(
            "T{} L{} inv{} F{} S{:.3}",
            c.type_id, c.len, c.inv as i32, c.flags, c.scale
        );
        match av_tx_init_any(c.type_id, c.inv, c.len, Some(c.scale), c.flags) {
            Err(e) => match &c.err {
                Some(name) => {
                    if e != errno_by_name(name) {
                        bad.push(format!("{case}: expected ERR {name}, got {e}"));
                    }
                }
                None => bad.push(format!("{case}: unexpected init error {e}")),
            },
            Ok(mut h) => {
                if let Some(name) = &c.err {
                    bad.push(format!("{case}: expected ERR {name}, init succeeded"));
                    continue;
                }
                if h.debug_names() != expected_names(&c) {
                    bad.push(format!(
                        "{case}: codelet chain {:?} != {:?}",
                        h.debug_names(),
                        expected_names(&c)
                    ));
                }
                let stride = if matches!(c.type_id, 2 | 3 | 7 | 10 | 13 | 16) { 8 } else { 4 };
                let got = match &mut h {
                    TxHandleAny::Float(h) => {
                        let mut src = vec![0f32; MAXS];
                        fill_f(&mut src, c.in_n, 0x1234u32.wrapping_add(c.len as u32));
                        let mut dst = vec![0f32; MAXS];
                        h.run(&mut dst, &src, stride);
                        hash_f32(&dst, c.out_n)
                    }
                    TxHandleAny::Double(h) => {
                        let mut src = vec![0f64; MAXS];
                        fill_d(&mut src, c.in_n, 0x1234u32.wrapping_add(c.len as u32));
                        let mut dst = vec![0f64; MAXS];
                        h.run(&mut dst, &src, stride);
                        hash_f64(&dst, c.out_n)
                    }
                    TxHandleAny::Int32(h) => {
                        let mut src = vec![0i32; MAXS];
                        fill_i(&mut src, c.in_n, 0x1234u32.wrapping_add(c.len as u32));
                        let mut dst = vec![0i32; MAXS];
                        h.run(&mut dst, &src, stride);
                        hash_i32(&dst, c.out_n)
                    }
                };
                if Some(got) != c.out_hash {
                    bad.push(format!(
                        "{case}: output hash {got:016x} != {:016x}",
                        c.out_hash.unwrap_or(0)
                    ));
                }
            }
        }
    }

    assert!(n > 3500, "golden table did not parse: {n}");
    assert!(
        bad.is_empty(),
        "{} of {n} cases differ from the C oracle:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn tx_type_ids_are_contiguous() {
    assert_eq!(AV_TX_NB, 18);
}
