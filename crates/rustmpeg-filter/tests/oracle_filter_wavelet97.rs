//! Oracle differential for `rustmpeg_filter::wavelet97`
//! (`libavfilter/wavelet97.c` + `wavelet97.h`, FFmpeg `master`; the
//! `release/9.1` tree at `08fe207` carries the identical kernels inline in
//! `libavfilter/vf_owdenoise.c` — see the module docs).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/wavelet97_oracle.txt` is the deterministic
//! transcript of `tests/oracle_filter_wavelet97/harness.c`, which compiles
//! the **verbatim** upstream `wavelet97.c` (sha256
//! `b6bbea92fe493e5b1f6f546414ff6292e5d62a2d13c86ee7eba8a347a37fee2d`)
//! with
//!
//! ```text
//! gcc -O2 -fwrapv -ffp-contract=off -I/home/vscode/ffmpeg9 -I. \
//!     -o harness harness.c libavfilter/wavelet97.c -lm
//! ```
//!
//! against the configured FFmpeg 9.1 source tree (`/home/vscode/ffmpeg9`,
//! which provides the identical `avpriv_mirror()` from
//! `libavutil/internal.h` and `M_SQRT2` from `libavutil/mathematics.h`).
//! The harness was also built at `-O0` and `-O3` (byte-identical output, so
//! no UB / no FP contraction) and under
//! `-fsanitize=address,undefined -fno-sanitize-recover=all` (clean).
//!
//! # Coverage
//!
//! 476 cases across all six entry points:
//!
//! * `ff_wavelet97_decompose_lines` / `ff_wavelet97_compose_lines` (kinds
//!   0/1): both stride orientations (`xlinesize=1`/`ylinesize=L` and the
//!   transpose), dilation `step` 1/2/4/8, widths 1..17 (incl. the `w == 1`
//!   degenerate mirror), sub-line ranges (`[0,h)`, `[1,h-1)`, `[0,1)`,
//!   `[h-1,h)`, the empty `[3,3)`), both coefficient tables, and all six
//!   input patterns.
//! * `ff_wavelet97_decompose_decimated_lines` /
//!   `ff_wavelet97_compose_decimated_lines` (kinds 2/3): `xstride`/`ystride`
//!   1/2/16, `len` 1..17, sub-line ranges, both coefficient tables.
//! * `ff_wavelet97_decompose` / `ff_wavelet97_compose` (kinds 4/5): full 2D
//!   band analysis/synthesis, `linesize` 16/17/32, `step` 1/2/4, `w`/`h`
//!   2..16, both coefficient tables.
//!
//! Input patterns (xorshift32): small ints, large ints, full-mantissa
//! uniforms in `[-1,1)` (these hit the single-precision `float + float`
//! rounding path), `ldexp`-scaled values, alternating `+/-1`, and a ramp.
//! Every destination plane is pre-filled with a distinctive sentinel
//! (`0x4B000000`) and dumped both before and after the call, so the replay
//! checks not only the written values bit-for-bit but also that no other
//! element was touched.
//!
//! # Fixture format
//!
//! ```text
//! VER wavelet97
//! COEFF <10 u64 hex>          ff_wavelet97_coeff bits, row-major
//! CUSTOM <10 u64 hex>         custom exactly-representable coeff bits
//! CASE <idx>
//! kind <0..5>
//! coeff <0=ff_wavelet97_coeff 1=custom>
//! xlinesize <i> ylinesize <i> step <i> w <i> line0 <i> line1 <i>
//! xstride <i> ystride <i> len <i>
//! linesize <i> h <i>
//! nin <k> ndst <m>
//! in0 <nbytes> <hex> ...      read-only source planes
//! pre0 <nbytes> <hex> ...     dst/temp planes before the call
//! out0 <nbytes> <hex> ...     dst/temp planes after the call
//! END
//! ```
//!
//! Buffer mapping: kind 0 `in=[src]`, `dst=[dst_l,dst_h]`; kind 1
//! `in=[src_l,src_h]`, `dst=[dst]`; kinds 2/3 `in=[src]`, `dst=[dst]`;
//! kind 4 `in=[src]`, `dst=[dst0..3,temp0..1]`; kind 5 `in=[src0..3]`,
//! `dst=[temp0,temp1,dst]`. All buffers are raw little-endian `f32` bytes.
//!
//! # Traps
//!
//! * The C `src[a] + src[b]` (both `float`) is a **single-precision** add
//!   widened to `double` only afterwards; the Rust port must do
//!   `(src[a] + src[b]) as f64`, not `(src[a] as f64) + (src[b] as f64)`.
//! * `ff_wavelet97_coeff[1][4]` and `icoeff[0][4]` are the implicit C `0.0`
//!   (4-tap rows); `0.0 * s` is `-0.0` for negative `s`, so the sign of a
//!   zero accumulator depends on them. The replay compares raw bits, which
//!   catches `+0.0`/`-0.0` mismatches.
//! * In `compose_decimated` the tap row is `(x + i) & 1`, not `x & 1`.
//! * The 2D vertical passes swap `w`/`h` and use `xlinesize = linesize`,
//!   `ylinesize = 1`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::unreadable_literal,
    clippy::too_many_arguments,
    clippy::doc_markdown
)]

const ORACLE: &str = include_str!("fixtures/wavelet97_oracle.txt");

// ------------------------------------------------------------------ hex IO

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "buffer nbytes not a multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u64_hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad hex {s:?}: {e}"))
}

// ------------------------------------------------------------------ fixture

#[derive(Debug)]
struct Case {
    idx: usize,
    kind: u32,
    coeff: u32,
    xlinesize: i32,
    ylinesize: i32,
    step: i32,
    w: i32,
    line0: i32,
    line1: i32,
    xstride: i32,
    ystride: i32,
    len: i32,
    linesize: i32,
    h: i32,
    nin: usize,
    ndst: usize,
    ins: Vec<Vec<f32>>,
    pres: Vec<Vec<f32>>,
    outs: Vec<Vec<f32>>,
}

impl Case {
    fn new(idx: usize) -> Self {
        Self {
            idx,
            kind: 0,
            coeff: 0,
            xlinesize: 0,
            ylinesize: 0,
            step: 0,
            w: 0,
            line0: 0,
            line1: 0,
            xstride: 0,
            ystride: 0,
            len: 0,
            linesize: 0,
            h: 0,
            nin: 0,
            ndst: 0,
            ins: Vec::new(),
            pres: Vec::new(),
            outs: Vec::new(),
        }
    }
}

fn parse_bits_line(line: &str, tag: &str) -> [u64; 10] {
    let rest = line.strip_prefix(tag).unwrap_or_else(|| panic!("bad {tag} line {line:?}"));
    let toks: Vec<&str> = rest.split_whitespace().collect();
    assert_eq!(toks.len(), 10, "{tag} line must have 10 tokens");
    let mut out = [0u64; 10];
    for (i, t) in toks.iter().enumerate() {
        out[i] = u64_hex(t);
    }
    out
}

fn bits_to_coeff(bits: &[u64; 10]) -> [[f64; 5]; 2] {
    let mut c = [[0.0f64; 5]; 2];
    for r in 0..2 {
        for col in 0..5 {
            c[r][col] = f64::from_bits(bits[r * 5 + col]);
        }
    }
    c
}

fn parse_fixture(text: &str) -> ([u64; 10], [u64; 10], Vec<Case>) {
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.first(), Some(&"VER wavelet97"), "fixture header");
    let coeff = parse_bits_line(lines[1], "COEFF ");
    let custom = parse_bits_line(lines[2], "CUSTOM ");

    let mut cases: Vec<Case> = Vec::new();
    let mut i = 3;
    while i < lines.len() {
        let line = lines[i];
        if line.is_empty() {
            i += 1;
            continue;
        }
        let rest = line.strip_prefix("CASE ").unwrap_or_else(|| panic!("expected CASE, got {line:?}"));
        let idx: usize = rest.parse().unwrap_or_else(|_| panic!("bad case idx {rest:?}"));
        i += 1;
        let mut c = Case::new(idx);
        loop {
            let line = lines[i];
            i += 1;
            if line == "END" {
                break;
            }
            let (tag, rest) = line.split_once(' ').unwrap_or_else(|| panic!("bad line {line:?}"));
            match tag {
                "kind" => c.kind = rest.parse().unwrap(),
                "coeff" => c.coeff = rest.parse().unwrap(),
                "xlinesize" => c.xlinesize = rest.parse().unwrap(),
                "ylinesize" => c.ylinesize = rest.parse().unwrap(),
                "step" => c.step = rest.parse().unwrap(),
                "w" => c.w = rest.parse().unwrap(),
                "line0" => c.line0 = rest.parse().unwrap(),
                "line1" => c.line1 = rest.parse().unwrap(),
                "xstride" => c.xstride = rest.parse().unwrap(),
                "ystride" => c.ystride = rest.parse().unwrap(),
                "len" => c.len = rest.parse().unwrap(),
                "linesize" => c.linesize = rest.parse().unwrap(),
                "h" => c.h = rest.parse().unwrap(),
                "nin" => {
                    let mut it = rest.split_whitespace();
                    c.nin = it.next().unwrap().parse().unwrap();
                    assert_eq!(it.next(), Some("ndst"), "nin line format");
                    c.ndst = it.next().unwrap().parse().unwrap();
                    assert!(it.next().is_none(), "nin line trailing tokens");
                }
                t if t.starts_with("in") => {
                    let want = c.ins.len();
                    assert_eq!(t, format!("in{want}"), "in buffer order");
                    let (nb, hex) = rest.split_once(' ').unwrap();
                    let nb: usize = nb.parse().unwrap();
                    let bytes = unhex(hex);
                    assert_eq!(bytes.len(), nb, "in{want} nbytes");
                    c.ins.push(bytes_to_f32(&bytes));
                }
                t if t.starts_with("pre") => {
                    let want = c.pres.len();
                    assert_eq!(t, format!("pre{want}"), "pre buffer order");
                    let (nb, hex) = rest.split_once(' ').unwrap();
                    let nb: usize = nb.parse().unwrap();
                    let bytes = unhex(hex);
                    assert_eq!(bytes.len(), nb, "pre{want} nbytes");
                    c.pres.push(bytes_to_f32(&bytes));
                }
                t if t.starts_with("out") => {
                    let want = c.outs.len();
                    assert_eq!(t, format!("out{want}"), "out buffer order");
                    let (nb, hex) = rest.split_once(' ').unwrap();
                    let nb: usize = nb.parse().unwrap();
                    let bytes = unhex(hex);
                    assert_eq!(bytes.len(), nb, "out{want} nbytes");
                    c.outs.push(bytes_to_f32(&bytes));
                }
                other => panic!("unknown tag {other:?} in {line:?}"),
            }
        }
        assert_eq!(c.ins.len(), c.nin, "case {}: nin", c.idx);
        assert_eq!(c.pres.len(), c.ndst, "case {}: ndst (pre)", c.idx);
        assert_eq!(c.outs.len(), c.ndst, "case {}: ndst (out)", c.idx);
        cases.push(c);
    }
    (coeff, custom, cases)
}

// ------------------------------------------------------------------ replay

fn assert_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (gb, wb) = (g.to_bits(), w.to_bits());
        assert!(gb == wb, "{ctx}: elem {i}: got {gb:08x} want {wb:08x}");
    }
}

fn replay(c: &Case, custom: &[[f64; 5]; 2]) -> Result<(), String> {
    let coeff: &[[f64; 5]; 2] = if c.coeff == 0 {
        &rustmpeg_filter::wavelet97::FF_WAVELET97_COEFF
    } else {
        custom
    };
    let ctx = format!("case {} (kind {}, coeff {})", c.idx, c.kind, c.coeff);
    let mut dst: Vec<Vec<f32>> = c.pres.clone();
    match c.kind {
        0 => {
            let mut it = dst.iter_mut();
            let dst_l: &mut [f32] = it.next().unwrap();
            let dst_h: &mut [f32] = it.next().unwrap();
            rustmpeg_filter::wavelet97::ff_wavelet97_decompose_lines(
                dst_l, dst_h, &c.ins[0], coeff, c.xlinesize, c.ylinesize, c.step, c.w, c.line0,
                c.line1,
            );
        }
        1 => {
            let mut it = dst.iter_mut();
            let dst: &mut [f32] = it.next().unwrap();
            rustmpeg_filter::wavelet97::ff_wavelet97_compose_lines(
                dst, &c.ins[0], &c.ins[1], c.xlinesize, c.ylinesize, c.step, c.w, c.line0, c.line1,
            );
        }
        2 => {
            let dst: &mut [f32] = dst.first_mut().unwrap();
            rustmpeg_filter::wavelet97::ff_wavelet97_decompose_decimated_lines(
                dst, &c.ins[0], coeff, c.xstride, c.ystride, c.len, c.line0, c.line1,
            );
        }
        3 => {
            let dst: &mut [f32] = dst.first_mut().unwrap();
            rustmpeg_filter::wavelet97::ff_wavelet97_compose_decimated_lines(
                dst, &c.ins[0], c.xstride, c.ystride, c.len, c.line0, c.line1,
            );
        }
        4 => {
            let mut it = dst.iter_mut();
            let d0: &mut [f32] = it.next().unwrap();
            let d1: &mut [f32] = it.next().unwrap();
            let d2: &mut [f32] = it.next().unwrap();
            let d3: &mut [f32] = it.next().unwrap();
            let t0: &mut [f32] = it.next().unwrap();
            let t1: &mut [f32] = it.next().unwrap();
            rustmpeg_filter::wavelet97::ff_wavelet97_decompose(
                [d0, d1, d2, d3],
                &c.ins[0],
                [t0, t1],
                coeff,
                c.linesize,
                c.step,
                c.w,
                c.h,
            );
        }
        5 => {
            let mut it = dst.iter_mut();
            let t0: &mut [f32] = it.next().unwrap();
            let t1: &mut [f32] = it.next().unwrap();
            let dst: &mut [f32] = it.next().unwrap();
            rustmpeg_filter::wavelet97::ff_wavelet97_compose(
                dst,
                [&c.ins[0], &c.ins[1], &c.ins[2], &c.ins[3]],
                [t0, t1],
                c.linesize,
                c.step,
                c.w,
                c.h,
            );
        }
        k => return Err(format!("{ctx}: unknown kind {k}")),
    }
    for (i, (g, w)) in dst.iter().zip(c.outs.iter()).enumerate() {
        assert_bits_eq(g, w, &format!("{ctx} buf {i}"));
    }
    Ok(())
}

// ------------------------------------------------------------------ tests

#[test]
fn fixture_is_complete() {
    let (_coeff, _custom, cases) = parse_fixture(ORACLE);
    assert_eq!(cases.len(), 476, "expected 476 oracle cases");
    let mut kinds = [0usize; 6];
    let mut coeff0 = false;
    let mut coeff1 = false;
    let mut steps = [false; 9];
    let mut widths = [false; 18];
    let mut has_empty_range = false;
    let mut has_sub_range = false;
    for c in &cases {
        kinds[c.kind as usize] += 1;
        coeff0 |= c.coeff == 0;
        coeff1 |= c.coeff == 1;
        if (0..=8).contains(&c.step) {
            steps[c.step as usize] = true;
        }
        if (0..=17).contains(&c.w) {
            widths[c.w as usize] = true;
        }
        // line0/line1 are only meaningful for the line kernels (kinds 0..=3);
        // the 2D kernels (4/5) carry line0 == line1 == 0 as unused fields.
        if c.kind <= 3 {
            has_empty_range |= c.line0 == c.line1;
            has_sub_range |= c.line0 > 0 || c.line1 < 16;
        }
    }
    assert!(kinds.iter().all(|&n| n > 0), "all six kinds must be covered: {kinds:?}");
    assert!(coeff0 && coeff1, "both coefficient tables must be covered");
    assert!(steps[1] && steps[2] && steps[4], "step 1/2/4 must be covered");
    assert!(widths[1] && widths[2] && widths[3] && widths[5] && widths[8] && widths[9] && widths[16] && widths[17],
        "widths 1/2/3/5/8/9/16/17 must be covered");
    assert!(has_empty_range, "an empty line range must be covered");
    assert!(has_sub_range, "a sub-line range must be covered");
}

#[test]
fn oracle_all_cases() {
    let (_coeff, custom_bits, cases) = parse_fixture(ORACLE);
    let custom = bits_to_coeff(&custom_bits);
    let mut failures = Vec::new();
    for c in &cases {
        if let Err(e) = replay(c, &custom) {
            failures.push(e);
        }
    }
    assert!(
        failures.is_empty(),
        "{} / {} oracle cases failed:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn coeff_table_matches_c() {
    let (coeff_bits, _custom, _cases) = parse_fixture(ORACLE);
    let mut got = [0u64; 10];
    for r in 0..2 {
        for c in 0..5 {
            got[r * 5 + c] = rustmpeg_filter::wavelet97::FF_WAVELET97_COEFF[r][c].to_bits();
        }
    }
    assert_eq!(
        got, coeff_bits,
        "FF_WAVELET97_COEFF must match the C ff_wavelet97_coeff bit-for-bit"
    );
}

// ------------------------------------------------------- Rust-only round trips

fn fill_plane(buf: &mut [f32], seed: usize) {
    for (i, v) in buf.iter_mut().enumerate() {
        *v = (((i * 37 + seed * 101) % 2001) as f32) - 1000.0;
    }
}

/// `compose(decompose(x)) == x` up to `f32` rounding for valid params
/// (`linesize >= w`, non-overlapping lines). The 9/7 filters are biorthogonal.
#[test]
fn roundtrip_2d() {
    for &(w, h, ls, step) in &[
        (8i32, 8i32, 8i32, 1i32),
        (16, 16, 17, 1),
        (9, 5, 16, 4),
        (17, 17, 32, 2),
        (8, 8, 9, 2),
        (2, 2, 4, 1),
    ] {
        let n = (ls as usize) * (h as usize);
        let mut src = vec![0.0f32; n];
        fill_plane(&mut src, 0);
        let mut d0 = vec![0.0f32; n];
        let mut d1 = vec![0.0f32; n];
        let mut d2 = vec![0.0f32; n];
        let mut d3 = vec![0.0f32; n];
        let mut t0 = vec![0.0f32; n];
        let mut t1 = vec![0.0f32; n];
        rustmpeg_filter::wavelet97::ff_wavelet97_decompose(
            [&mut d0, &mut d1, &mut d2, &mut d3],
            &src,
            [&mut t0, &mut t1],
            &rustmpeg_filter::wavelet97::FF_WAVELET97_COEFF,
            ls,
            step,
            w,
            h,
        );
        let mut out = vec![0.0f32; n];
        let bands = [&d0[..], &d1[..], &d2[..], &d3[..]];
        rustmpeg_filter::wavelet97::ff_wavelet97_compose(
            &mut out,
            bands,
            [&mut t0, &mut t1],
            ls,
            step,
            w,
            h,
        );
        let mut maxerr = 0.0f32;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * ls as usize + x;
                maxerr = maxerr.max((out[idx] - src[idx]).abs());
            }
        }
        assert!(
            maxerr < 0.01,
            "2D w={w} h={h} ls={ls} step={step}: maxerr={maxerr}"
        );
    }
}

#[test]
fn roundtrip_lines() {
    for &(xl, yl, step, w, l0, l1) in &[
        (1i32, 16i32, 1i32, 8i32, 0i32, 16i32),
        (16, 1, 2, 9, 1, 15),
        (1, 8, 4, 5, 0, 8),
        (1, 32, 8, 17, 0, 8),
    ] {
        let n = 4096usize;
        let mut src = vec![0.0f32; n];
        fill_plane(&mut src, 1);
        let mut dl = vec![0.0f32; n];
        let mut dh = vec![0.0f32; n];
        let mut out = vec![0.0f32; n];
        rustmpeg_filter::wavelet97::ff_wavelet97_decompose_lines(
            &mut dl,
            &mut dh,
            &src,
            &rustmpeg_filter::wavelet97::FF_WAVELET97_COEFF,
            xl,
            yl,
            step,
            w,
            l0,
            l1,
        );
        rustmpeg_filter::wavelet97::ff_wavelet97_compose_lines(
            &mut out,
            &dl,
            &dh,
            xl,
            yl,
            step,
            w,
            l0,
            l1,
        );
        let mut maxerr = 0.0f32;
        for y in l0..l1 {
            for x in 0..step {
                let off = (y * yl + x * xl) as usize;
                let wsub = (w - x + step - 1) / step;
                for k in 0..wsub {
                    let idx = off + (k * step * xl) as usize;
                    maxerr = maxerr.max((out[idx] - src[idx]).abs());
                }
            }
        }
        assert!(
            maxerr < 0.01,
            "lines xl={xl} yl={yl} step={step} w={w} [{l0},{l1}): maxerr={maxerr}"
        );
    }
}

#[test]
fn roundtrip_decimated() {
    for &(xs, ys, len, l0, l1) in &[
        (1i32, 16i32, 8i32, 0i32, 16i32),
        (16, 1, 9, 1, 15),
        (1, 1, 8, 0, 1),
    ] {
        let n = 4096usize;
        let mut src = vec![0.0f32; n];
        fill_plane(&mut src, 2);
        let mut d = vec![0.0f32; n];
        let mut out = vec![0.0f32; n];
        rustmpeg_filter::wavelet97::ff_wavelet97_decompose_decimated_lines(
            &mut d,
            &src,
            &rustmpeg_filter::wavelet97::FF_WAVELET97_COEFF,
            xs,
            ys,
            len,
            l0,
            l1,
        );
        rustmpeg_filter::wavelet97::ff_wavelet97_compose_decimated_lines(
            &mut out,
            &d,
            xs,
            ys,
            len,
            l0,
            l1,
        );
        let mut maxerr = 0.0f32;
        for y in l0..l1 {
            let off = (y * ys) as usize;
            for k in 0..len {
                let idx = off + (k * xs) as usize;
                maxerr = maxerr.max((out[idx] - src[idx]).abs());
            }
        }
        assert!(
            maxerr < 0.01,
            "dec xs={xs} ys={ys} len={len} [{l0},{l1}): maxerr={maxerr}"
        );
    }
}
