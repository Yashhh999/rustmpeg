//! Oracle differential for [`rustmpeg_filter::drawutils`] — the
//! `libavfilter/drawutils.c` helpers (FFmpeg `release/9.1`).
//!
//! The fixtures were produced by compiling the *verbatim* upstream
//! `drawutils.c` (see `tests/oracle_filter_drawutils/harness.c`) with
//!
//! ```text
//! gcc -O2 -fwrapv -ffp-contract=off -DHAVE_BIGENDIAN=0 \
//!     -I/home/vscode/ffmpeg9-inst/include \
//!     -I/home/vscode/ffmpeg9-inst/include/libavfilter -I. \
//!     -o /tmp/opencode/drawutils/harness harness.c drawutils.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavfilter -lavutil -lm -lz -latomic -pthread
//! ```
//!
//! against the FFmpeg 9.1 static libavutil/libavfilter, then dumping
//! deterministic inputs and outputs.  The hex blob is the harness'
//! stdout; each case is three lines (`CASE <kind> <name>`, `IN <hex>`,
//! `OUT <hex>`).  This test decodes the blob, reconstructs the inputs,
//! runs the Rust port and compares the raw result bytes — bit-exact.
//!
//! Kinds and wire formats (all integers/f64 native little-endian; a
//! "draw spec" is `i32 format, i32 csp, i32 range, i32 alpha, u32 flags`):
//!
//! * `rgbamap`/`ayuvmap`   in: i32 fmt                out: i32 ret, u8 map[4]
//! * `rgbamap_abort`/`ayuvmap_abort`  in: i32 fmt    out: empty (C aborts
//!   via `av_assert0`; the Rust port must panic)
//! * `init`/`initlink`     in: draw spec              out: i32 ret, then if
//!   ret >= 0: i32 format, u32 nb_planes, i32 pixelstep[4], u8 hsub[4],
//!   u8 vsub[4], u8 hsub_max, u8 vsub_max, i32 range, u32 flags, i32 csp,
//!   i32 alpha, f64 rgb2yuv[9]
//! * `color`               in: draw spec, u8 rgba[4]  out: i32 ret, then if
//!   ret >= 0: u8 color[68] (rgba[4] + comp[4][16])
//! * `copyrect`            in: draw spec, i32 dst_x,dst_y,src_x,src_y,w,h,
//!   i32 src_ls[4], i32 dst_ls[4], u32 nb_planes, per plane
//!   { u32 src_len, src bytes, u32 dst_len, dst bytes }
//!                       out: i32 ret, per plane { u32 dst_len, dst bytes }
//! * `fillrect`            in: draw spec, u8 rgba[4], i32 dst_x,dst_y,w,h,
//!   i32 dst_ls[4], u32 nb_planes, per plane { u32 dst_len, dst bytes }
//!                       out: i32 ret, per plane { u32 dst_len, dst bytes }
//! * `blendrect`           in: draw spec, u8 rgba[4], i32 dst_w,dst_h,x0,y0,w,h,
//!   i32 dst_ls[4], u32 nb_planes, per plane { u32 dst_len, dst bytes }
//!                       out: i32 ret, per plane { u32 dst_len, dst bytes }
//! * `blendmask`           in: draw spec, u8 rgba[4], i32 dst_w,dst_h,
//!   mask_w,mask_h,l2depth, u32 endianness, i32 x0,y0, i32 dst_ls[4],
//!   u32 nb_planes, u32 mask_len, mask bytes, per plane { u32 dst_len,
//!   dst bytes }, i32 mask_ls
//!                       out: i32 ret, per plane { u32 dst_len, dst bytes }
//! * `roundsub`            in: draw spec, i32 sub_dir,round_dir,value
//!                       out: i32 ret, i32 result
//! * `supported`           in: u32 flags              out: u32 count,
//!   i32 fmts[count]
//!
//! The `*_abort` cases exist because upstream `fill_map` calls
//! `av_assert0` (process abort) for formats whose component map violates
//! its invariants (e.g. `yuyv422`, `gray`, `rgb565le`).  The Rust port
//! maps `av_assert0` to `panic!` (crate convention), so those cases
//! assert that the port panics.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unnested_or_patterns
)]

use rustmpeg_filter::drawutils::{
    ff_blend_mask, ff_blend_rectangle, ff_copy_rectangle2, ff_draw_color, ff_draw_init,
    ff_draw_init2, ff_draw_init_from_link, ff_draw_round_to_sub, ff_draw_supported_pixel_formats,
    ff_fill_ayuv_map, ff_fill_rgba_map, ff_fill_rectangle, FFDrawContext, FFDrawColor,
};

const FIXTURE: &str = include_str!("fixtures/oracle_filter_drawutils.hex");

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

// --------------------------------------------------------------- fixture IO

struct Case {
    kind: String,
    name: String,
    input: Vec<u8>,
    output: Vec<u8>,
}

fn parse_fixture() -> Vec<Case> {
    let text = String::from_utf8(unhex(FIXTURE)).expect("fixture decodes as UTF-8");
    let mut cases = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let mut it = line.split(' ');
        assert_eq!(it.next(), Some("CASE"), "bad case line {line:?}");
        let kind = it.next().expect("case kind").to_string();
        let name = it.next().expect("case name").to_string();
        assert!(it.next().is_none(), "trailing case data in {line:?}");
        let in_line = lines.next().expect("IN line");
        let out_line = lines.next().expect("OUT line");
        assert!(in_line.starts_with("IN "), "bad IN line {in_line:?}");
        assert!(out_line.starts_with("OUT "), "bad OUT line {out_line:?}");
        cases.push(Case {
            kind,
            name,
            input: unhex(&in_line[3..]),
            output: unhex(&out_line[4..]),
        });
    }
    cases
}

// ------------------------------------------------------------- byte reader

struct Rd<'a> {
    b: &'a [u8],
    off: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, off: 0 }
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.off..self.off + n];
        self.off += n;
        s
    }

    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().expect("4 bytes"))
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().expect("4 bytes"))
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().expect("8 bytes"))
    }

    fn done(&self) -> bool {
        self.off == self.b.len()
    }
}

/// A draw spec as read from the fixture.
struct DrawSpec {
    format: i32,
    csp: i32,
    range: i32,
    alpha: i32,
    flags: u32,
}

impl DrawSpec {
    fn read(rd: &mut Rd) -> Self {
        Self {
            format: rd.i32(),
            csp: rd.i32(),
            range: rd.i32(),
            alpha: rd.i32(),
            flags: rd.u32(),
        }
    }

    fn init(&self) -> Result<FFDrawContext, i32> {
        ff_draw_init2(self.format, self.csp, self.range, self.alpha, self.flags)
    }
}

/// `catch_unwind` with a silenced panic hook (the abort cases expect a
/// panic; its message is not interesting).
fn catches_panic<F: FnOnce()>(f: F) -> bool {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    r.is_err()
}

/// Read `nb` planes of `{ u32 len, bytes }` from the reader.
fn read_planes(rd: &mut Rd, nb: usize) -> Vec<Vec<u8>> {
    let mut planes = Vec::with_capacity(nb);
    for _ in 0..nb {
        let len = rd.u32() as usize;
        planes.push(rd.take(len).to_vec());
    }
    planes
}

/// Compare the Rust-produced planes against the OUT wire format
/// (`nb * { u32 len, bytes }`).
fn check_planes_out(rd: &mut Rd, planes: &[Vec<u8>], name: &str) {
    for (i, p) in planes.iter().enumerate() {
        let len = rd.u32() as usize;
        let want = rd.take(len);
        assert_eq!(p.len(), len, "{name}: plane {i} len");
        assert_eq!(p.as_slice(), want, "{name}: plane {i} bytes");
    }
    assert!(rd.done(), "{name}: trailing OUT bytes");
}

/// Dump an `FFDrawColor` the way the harness does: rgba[4] + comp[4][16].
fn color_bytes(c: &FFDrawColor) -> Vec<u8> {
    let mut out = Vec::with_capacity(68);
    out.extend_from_slice(&c.rgba);
    for comp in &c.comp {
        out.extend_from_slice(&comp.bytes);
    }
    out
}

/// Build the mutable plane-slice array the Rust API takes.
fn mut_planes(planes: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    planes.iter_mut().map(|p| p.as_mut_slice()).collect()
}

// ------------------------------------------------------------------ cases

fn case_maps(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let fmt = rd_in.i32();
    assert!(rd_in.done(), "{}: trailing IN", c.name);
    if c.kind.ends_with("_abort") {
        assert!(rd_out.done(), "{}: abort OUT must be empty", c.name);
        let panics = if c.kind.starts_with("rgbamap") {
            catches_panic(|| {
                let mut m = [0u8; 4];
                ff_fill_rgba_map(&mut m, fmt);
            })
        } else {
            catches_panic(|| {
                let mut m = [0u8; 4];
                ff_fill_ayuv_map(&mut m, fmt);
            })
        };
        assert!(panics, "{}: expected panic (av_assert0 abort)", c.name);
        return;
    }
    let ret = rd_out.i32();
    // the harness always emits ret + map[4] (the map stays at its
    // {0xAA,0xBB,0xCC,0xDD} sentinel when the C call returns early)
    let want_map: [u8; 4] = rd_out.take(4).try_into().expect("4 map bytes");
    let mut map = [0u8; 4];
    let got = if c.kind.starts_with("rgbamap") {
        ff_fill_rgba_map(&mut map, fmt)
    } else {
        ff_fill_ayuv_map(&mut map, fmt)
    };
    assert_eq!(got, ret, "{}: ret", c.name);
    if ret >= 0 {
        assert_eq!(map, want_map, "{}: map", c.name);
    }
    assert!(rd_out.done(), "{}: trailing OUT", c.name);
}

fn case_init(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    assert!(rd_in.done(), "{}: trailing IN", c.name);
    let ret = rd_out.i32();
    let got = if c.kind == "initlink" {
        ff_draw_init_from_link(spec.format, spec.csp, spec.range, spec.alpha, spec.flags)
    } else {
        spec.init()
    };
    match (&got, ret) {
        (Ok(d), r) if r >= 0 => {
            assert_eq!(d.format, rd_out.i32(), "{}: format", c.name);
            assert_eq!(d.nb_planes, rd_out.u32(), "{}: nb_planes", c.name);
            for i in 0..4 {
                assert_eq!(d.pixelstep[i], rd_out.i32(), "{}: pixelstep[{i}]", c.name);
            }
            for i in 0..4 {
                assert_eq!(d.hsub[i], rd_out.u8(), "{}: hsub[{i}]", c.name);
            }
            for i in 0..4 {
                assert_eq!(d.vsub[i], rd_out.u8(), "{}: vsub[{i}]", c.name);
            }
            assert_eq!(d.hsub_max, rd_out.u8(), "{}: hsub_max", c.name);
            assert_eq!(d.vsub_max, rd_out.u8(), "{}: vsub_max", c.name);
            assert_eq!(d.range, rd_out.i32(), "{}: range", c.name);
            assert_eq!(d.flags, rd_out.u32(), "{}: flags", c.name);
            assert_eq!(d.csp, rd_out.i32(), "{}: csp", c.name);
            assert_eq!(d.alpha, rd_out.i32(), "{}: alpha", c.name);
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(
                        d.rgb2yuv[i][j].to_bits(),
                        rd_out.f64().to_bits(),
                        "{}: rgb2yuv[{i}][{j}]",
                        c.name
                    );
                }
            }
        }
        (Err(e), r) => assert_eq!(*e, r, "{}: ret", c.name),
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
    assert!(rd_out.done(), "{}: trailing OUT", c.name);
}

fn case_color(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    let mut rgba = [0u8; 4];
    rgba.copy_from_slice(rd_in.take(4));
    assert!(rd_in.done(), "{}: trailing IN", c.name);
    let ret = rd_out.i32();
    let got = spec.init();
    match (&got, ret) {
        (Ok(d), r) if r >= 0 => {
            let mut color = FFDrawColor::default();
            ff_draw_color(d, &mut color, &rgba);
            let want = rd_out.take(68);
            assert_eq!(color_bytes(&color), want, "{}: color", c.name);
        }
        (Err(e), r) => assert_eq!(*e, r, "{}: ret", c.name),
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
    assert!(rd_out.done(), "{}: trailing OUT", c.name);
}

fn case_copyrect(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    let dst_x = rd_in.i32();
    let dst_y = rd_in.i32();
    let src_x = rd_in.i32();
    let src_y = rd_in.i32();
    let w = rd_in.i32();
    let h = rd_in.i32();
    let mut src_ls = [0i32; 4];
    let mut dst_ls = [0i32; 4];
    for i in 0..4 {
        src_ls[i] = rd_in.i32();
    }
    for i in 0..4 {
        dst_ls[i] = rd_in.i32();
    }
    let nb = rd_in.u32() as usize;
    let mut src = Vec::with_capacity(nb);
    let mut dst = Vec::with_capacity(nb);
    for _ in 0..nb {
        let slen = rd_in.u32() as usize;
        src.push(rd_in.take(slen).to_vec());
        let dlen = rd_in.u32() as usize;
        dst.push(rd_in.take(dlen).to_vec());
    }
    assert!(rd_in.done(), "{}: trailing IN", c.name);

    let ret = rd_out.i32();
    let draw = spec.init();
    match (&draw, ret) {
        (Ok(d), r) if r >= 0 => {
            let sp: Vec<&[u8]> = src.iter().map(|p| p.as_slice()).collect();
            let mut dp = mut_planes(&mut dst);
            ff_copy_rectangle2(
                d, &mut dp, &dst_ls, &sp, &src_ls, dst_x, dst_y, src_x, src_y, w, h,
            );
            check_planes_out(rd_out, &dst, &c.name);
        }
        (Err(e), r) => {
            assert_eq!(*e, r, "{}: ret", c.name);
            assert!(rd_out.done(), "{}: trailing OUT", c.name);
        }
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
}

fn case_fillrect(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    let mut rgba = [0u8; 4];
    rgba.copy_from_slice(rd_in.take(4));
    let dst_x = rd_in.i32();
    let dst_y = rd_in.i32();
    let w = rd_in.i32();
    let h = rd_in.i32();
    let mut dst_ls = [0i32; 4];
    for i in 0..4 {
        dst_ls[i] = rd_in.i32();
    }
    let nb = rd_in.u32() as usize;
    let mut dst = read_planes(rd_in, nb);
    assert!(rd_in.done(), "{}: trailing IN", c.name);

    let ret = rd_out.i32();
    let draw = spec.init();
    match (&draw, ret) {
        (Ok(d), r) if r >= 0 => {
            let mut color = FFDrawColor::default();
            ff_draw_color(d, &mut color, &rgba);
            let mut dp = mut_planes(&mut dst);
            ff_fill_rectangle(d, &color, &mut dp, &dst_ls, dst_x, dst_y, w, h);
            check_planes_out(rd_out, &dst, &c.name);
        }
        (Err(e), r) => {
            assert_eq!(*e, r, "{}: ret", c.name);
            assert!(rd_out.done(), "{}: trailing OUT", c.name);
        }
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
}

fn case_blendrect(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    let mut rgba = [0u8; 4];
    rgba.copy_from_slice(rd_in.take(4));
    let dst_w = rd_in.i32();
    let dst_h = rd_in.i32();
    let x0 = rd_in.i32();
    let y0 = rd_in.i32();
    let w = rd_in.i32();
    let h = rd_in.i32();
    let mut dst_ls = [0i32; 4];
    for i in 0..4 {
        dst_ls[i] = rd_in.i32();
    }
    let nb = rd_in.u32() as usize;
    let mut dst = read_planes(rd_in, nb);
    assert!(rd_in.done(), "{}: trailing IN", c.name);

    let ret = rd_out.i32();
    let draw = spec.init();
    match (&draw, ret) {
        (Ok(d), r) if r >= 0 => {
            let mut color = FFDrawColor::default();
            ff_draw_color(d, &mut color, &rgba);
            let mut dp = mut_planes(&mut dst);
            ff_blend_rectangle(d, &color, &mut dp, &dst_ls, dst_w, dst_h, x0, y0, w, h);
            check_planes_out(rd_out, &dst, &c.name);
        }
        (Err(e), r) => {
            assert_eq!(*e, r, "{}: ret", c.name);
            assert!(rd_out.done(), "{}: trailing OUT", c.name);
        }
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
}

fn case_blendmask(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    let mut rgba = [0u8; 4];
    rgba.copy_from_slice(rd_in.take(4));
    let dst_w = rd_in.i32();
    let dst_h = rd_in.i32();
    let mask_w = rd_in.i32();
    let mask_h = rd_in.i32();
    let l2depth = rd_in.i32();
    let endianness = rd_in.u32();
    let x0 = rd_in.i32();
    let y0 = rd_in.i32();
    let mut dst_ls = [0i32; 4];
    for i in 0..4 {
        dst_ls[i] = rd_in.i32();
    }
    let nb = rd_in.u32() as usize;
    let mlen = rd_in.u32() as usize;
    let mask = rd_in.take(mlen).to_vec();
    let mut dst = read_planes(rd_in, nb);
    let mask_ls = rd_in.i32();
    assert!(rd_in.done(), "{}: trailing IN", c.name);

    let ret = rd_out.i32();
    let draw = spec.init();
    match (&draw, ret) {
        (Ok(d), r) if r >= 0 => {
            let mut color = FFDrawColor::default();
            ff_draw_color(d, &mut color, &rgba);
            let mut dp = mut_planes(&mut dst);
            ff_blend_mask(
                d, &color, &mut dp, &dst_ls, dst_w, dst_h, &mask, mask_ls,
                mask_w, mask_h, l2depth, endianness, x0, y0,
            );
            check_planes_out(rd_out, &dst, &c.name);
        }
        (Err(e), r) => {
            assert_eq!(*e, r, "{}: ret", c.name);
            assert!(rd_out.done(), "{}: trailing OUT", c.name);
        }
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
}

fn case_roundsub(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let spec = DrawSpec::read(rd_in);
    let sub_dir = rd_in.i32();
    let round_dir = rd_in.i32();
    let value = rd_in.i32();
    assert!(rd_in.done(), "{}: trailing IN", c.name);
    let ret = rd_out.i32();
    let draw = spec.init();
    match (&draw, ret) {
        (Ok(d), r) if r >= 0 => {
            let got = ff_draw_round_to_sub(d, sub_dir, round_dir, value);
            assert_eq!(got, rd_out.i32(), "{}: result", c.name);
        }
        (Err(e), r) => assert_eq!(*e, r, "{}: ret", c.name),
        (Ok(_), r) => panic!("{}: Rust Ok but C ret {r}", c.name),
    }
    assert!(rd_out.done(), "{}: trailing OUT", c.name);
}

fn case_supported(c: &Case, rd_in: &mut Rd, rd_out: &mut Rd) {
    let flags = rd_in.u32();
    assert!(rd_in.done(), "{}: trailing IN", c.name);
    let count = rd_out.u32() as usize;
    let want: Vec<i32> = (0..count).map(|_| rd_out.i32()).collect();
    assert!(rd_out.done(), "{}: trailing OUT", c.name);
    let got = ff_draw_supported_pixel_formats(flags);
    assert_eq!(got, want, "{}: formats", c.name);
}

// ------------------------------------------------------------------ driver

#[test]
fn oracle() {
    let cases = parse_fixture();
    assert!(!cases.is_empty(), "empty fixture");
    for c in &cases {
        let mut rd_in = Rd::new(&c.input);
        let mut rd_out = Rd::new(&c.output);
        match c.kind.as_str() {
            "rgbamap" | "rgbamap_abort" | "ayuvmap" | "ayuvmap_abort" => {
                case_maps(c, &mut rd_in, &mut rd_out)
            }
            "init" | "initlink" => case_init(c, &mut rd_in, &mut rd_out),
            "color" => case_color(c, &mut rd_in, &mut rd_out),
            "copyrect" => case_copyrect(c, &mut rd_in, &mut rd_out),
            "fillrect" => case_fillrect(c, &mut rd_in, &mut rd_out),
            "blendrect" => case_blendrect(c, &mut rd_in, &mut rd_out),
            "blendmask" => case_blendmask(c, &mut rd_in, &mut rd_out),
            "roundsub" => case_roundsub(c, &mut rd_in, &mut rd_out),
            "supported" => case_supported(c, &mut rd_in, &mut rd_out),
            other => panic!("unknown case kind {other:?}"),
        }
    }
}

/// `ff_draw_init` (the legacy wrapper) must agree with `ff_draw_init2`
/// on the default spec — spot-checked against the fixture's init cases.
#[test]
fn init_wrapper_agrees() {
    for c in parse_fixture() {
        if c.kind != "init" {
            continue;
        }
        let mut rd = Rd::new(&c.input);
        let spec = DrawSpec::read(&mut rd);
        if spec.csp != 2 || spec.range != 0 || spec.alpha != 0 || spec.flags != 0 {
            continue;
        }
        let a = ff_draw_init(spec.format, 0);
        let b = spec.init();
        match (a, b) {
            (Ok(x), Ok(y)) => {
                assert_eq!(x.format, y.format);
                assert_eq!(x.nb_planes, y.nb_planes);
                assert_eq!(x.pixelstep, y.pixelstep);
                assert_eq!(x.hsub, y.hsub);
                assert_eq!(x.vsub, y.vsub);
                assert_eq!(x.range, y.range);
                assert_eq!(x.csp, y.csp);
                assert_eq!(x.alpha, y.alpha);
                for i in 0..3 {
                    for j in 0..3 {
                        assert_eq!(x.rgb2yuv[i][j].to_bits(), y.rgb2yuv[i][j].to_bits());
                    }
                }
            }
            (Err(x), Err(y)) => assert_eq!(x, y),
            _ => panic!("{}: init/init2 disagree", c.name),
        }
    }
}
