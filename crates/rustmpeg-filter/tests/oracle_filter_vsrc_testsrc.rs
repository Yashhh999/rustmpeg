//! Oracle differential for `rustmpeg_filter::vsrc_testsrc`
//! (libavfilter/vsrc_testsrc.c, FFmpeg release/9.1).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/vsrc_testsrc_oracle.txt` is the verbatim
//! transcript of the C harness `tests/oracle_filter_vsrc_testsrc/harness.c`,
//! which `#include`s the **verbatim** upstream `vsrc_testsrc.c` (committed
//! next to it, sha256
//! `ad82946e5281e3bac4bef5c0f769021416b2a49b368176c6d6db282f85071d2f`)
//! and links the release/9.1 static `libavfilter` / `libavutil`
//! (`--disable-asm --enable-static`, `/home/vscode/ffmpeg9-inst`):
//!
//! ```text
//! gcc -O2 -fwrapv -ffp-contract=off \
//!     -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
//!     -include libavutil/internal.h \
//!     -o /tmp/opencode/vsrc_testsrc/harness harness.c \
//!     -L/home/vscode/ffmpeg9-inst/lib \
//!     -lavfilter -lavformat -lavcodec -lswresample -lswscale -lavutil \
//!     -lm -latomic -lz -lbz2 -lcurl -llzma -pthread
//! /tmp/opencode/vsrc_testsrc/harness > ../fixtures/vsrc_testsrc_oracle.txt
//! ```
//!
//! Re-running the harness and diffing against the fixture re-verifies it
//! byte-for-byte.  The transcript is deterministic: every case uses fixed
//! integer / floating-point inputs; the only stateful generators are the
//! testsrc2 checker LCG and the zoneplate LUT (pure integer / libm).
//!
//! # Coverage
//!
//! 126 cases covering every source filter in the file:
//!
//! * `testsrc` — 8 sizes / frame numbers / `decimals` / time bases
//!   (including NTSC 1001/30000 and the `time >= INT_MAX` early return).
//! * `testsrc2` — 7 cases (alpha 0/128/200/255, pts 0..1000, RGBA/BGRA/
//!   RGB24/GBRP/RGB0/YUV420P).
//! * `color` — 14 pixel formats (packed/planar, 8/10/16-bit).
//! * `haldclutsrc` — level 2/3 across packed/planar 8/10/16-bit.
//! * `nullsrc`, `allyuv` (4096x4096 hash), `allrgb` (4096x4096 hash).
//! * `rgbtestsrc` — 24 formats + complement (the sub-byte RGB444/555/565
//!   and X2RGB10LE/X2BGR10LE formats are excluded: upstream
//!   `ff_fill_rgba_map()` aborts on them — `map[GREEN] == map[BLUE]` — a
//!   latent bug unreachable through normal graph negotiation; the Rust
//!   `ff_fill_rgba_map` panics identically).
//! * `yuvtestsrc` — all 29 pixel formats.
//! * `pal75bars` / `pal100bars` / `smptebars` / `smptehdbars` — all six
//!   planar YUV subsamplings.
//! * `colorspectrum` — types 0/1/2 at two sizes.
//! * `colorchart` — both presets at three patch sizes.
//! * `zoneplate` — all six depths, precision 4/10/16, and non-zero
//!   phase/offset parameters.
//!
//! # Fixture format
//!
//! Line-oriented; every plane is dumped as `linesize * height` bytes (the
//! C harness allocates each plane with the unaligned
//! `av_image_fill_linesizes` stride and zero-fills it, so unwritten
//! padding rows are deterministic):
//!
//! ```text
//! VER 9.1
//! CASE <kind> <name> <fmt> <w> <h> <nb_frame> <pts> <tb_num> <tb_den>
//!      <nb_decimals> <alpha> <depth> <complement> <level> <type> <pw> <ph>
//!      <lut_precision> <xo> <yo> <to> <k0> <kx> <ky> <kt> <kxt> <kyt>
//!      <kxy> <kx2> <ky2> <kt2> <kU> <kV> <hash_only>
//! P <plane> <linesize> <nbytes> <hex>     small frame: full plane dump
//! H <plane> <linesize> <nbytes> <hash>    large frame: FNV-1a 64-bit
//! ENDCASE
//! END
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::unreadable_literal,
    clippy::too_many_arguments
)]

use rustmpeg_filter::vsrc_testsrc::{
    color_fill_picture, colorchart_fill_picture, colorspectrum_fill_picture,
    haldclutsrc_fill_picture, nullsrc_fill_picture, pal75bars_fill_picture,
    pal100bars_fill_picture, rgbtest_fill_picture, rgbtest_fill_picture_complement,
    smptebars_fill_picture, smptehdbars_fill_picture, test2_fill_picture,
    test_fill_picture, TestSourceContext, Frame, yuvtest_fill_picture, allyuv_fill_picture,
    allrgb_fill_picture, zoneplate_fill_picture,
};

const ORACLE: &str = include_str!("fixtures/vsrc_testsrc_oracle.txt");

#[derive(Debug)]
enum PlaneData {
    Hex(String),
    Hash(u64),
}

#[derive(Debug)]
struct Plane {
    index: usize,
    linesize: i32,
    nbytes: usize,
    data: PlaneData,
}

#[derive(Debug)]
#[allow(non_snake_case)] // kU / kV are the upstream field names
struct Case {
    kind: String,
    name: String,
    fmt: i32,
    w: i32,
    h: i32,
    nb_frame: u32,
    pts: i64,
    tb_num: i32,
    tb_den: i32,
    nb_decimals: i32,
    alpha: i32,
    depth: i32,
    complement: i32,
    level: i32,
    type_: i32,
    pw: i32,
    ph: i32,
    lut_precision: i32,
    xo: i32,
    yo: i32,
    to: i32,
    k0: i32,
    kx: i32,
    ky: i32,
    kt: i32,
    kxt: i32,
    kyt: i32,
    kxy: i32,
    kx2: i32,
    ky2: i32,
    kt2: i32,
    kU: i32,
    kV: i32,
    planes: Vec<Plane>,
}

fn parse_i32(s: &str) -> i32 {
    s.parse().unwrap_or_else(|e| panic!("bad i32 {s:?}: {e}"))
}

fn parse_u32(s: &str) -> u32 {
    s.parse().unwrap_or_else(|e| panic!("bad u32 {s:?}: {e}"))
}

fn parse_i64(s: &str) -> i64 {
    s.parse().unwrap_or_else(|e| panic!("bad i64 {s:?}: {e}"))
}

fn parse_fixture(text: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("VER 9.1"));
    while let Some(line) = lines.next() {
        if line == "END" {
            break;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f[0], "CASE", "expected CASE, got {line:?}");
        assert_eq!(f.len(), 35, "CASE line has {} fields: {line:?}", f.len());
        let mut c = Case {
            kind: f[1].to_string(),
            name: f[2].to_string(),
            fmt: parse_i32(f[3]),
            w: parse_i32(f[4]),
            h: parse_i32(f[5]),
            nb_frame: parse_u32(f[6]),
            pts: parse_i64(f[7]),
            tb_num: parse_i32(f[8]),
            tb_den: parse_i32(f[9]),
            nb_decimals: parse_i32(f[10]),
            alpha: parse_i32(f[11]),
            depth: parse_i32(f[12]),
            complement: parse_i32(f[13]),
            level: parse_i32(f[14]),
            type_: parse_i32(f[15]),
            pw: parse_i32(f[16]),
            ph: parse_i32(f[17]),
            lut_precision: parse_i32(f[18]),
            xo: parse_i32(f[19]),
            yo: parse_i32(f[20]),
            to: parse_i32(f[21]),
            k0: parse_i32(f[22]),
            kx: parse_i32(f[23]),
            ky: parse_i32(f[24]),
            kt: parse_i32(f[25]),
            kxt: parse_i32(f[26]),
            kyt: parse_i32(f[27]),
            kxy: parse_i32(f[28]),
            kx2: parse_i32(f[29]),
            ky2: parse_i32(f[30]),
            kt2: parse_i32(f[31]),
            kU: parse_i32(f[32]),
            kV: parse_i32(f[33]),
            planes: Vec::new(),
        };
        loop {
            let pline = lines.next().expect("EOF inside CASE");
            if pline == "ENDCASE" {
                break;
            }
            let p: Vec<&str> = pline.split_whitespace().collect();
            let index = parse_i32(p[1]) as usize;
            let linesize = parse_i32(p[2]);
            let nbytes = parse_i32(p[3]) as usize;
            let data = match p[0] {
                "P" => {
                    assert_eq!(p[4].len(), nbytes * 2, "hex length mismatch");
                    PlaneData::Hex(p[4].to_string())
                }
                "H" => PlaneData::Hash(
                    u64::from_str_radix(p[4], 16).unwrap_or_else(|e| panic!("bad hash {p:?}: {e}")),
                ),
                other => panic!("bad plane line {other:?}"),
            };
            c.planes.push(Plane {
                index,
                linesize,
                nbytes,
                data,
            });
        }
        cases.push(c);
    }
    cases
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

fn run_case(c: &Case) {
    let mut test = TestSourceContext::new();
    test.w = c.w;
    test.h = c.h;
    test.nb_frame = c.nb_frame;
    test.pts = c.pts;
    test.time_base = rustmpeg_util::rational::AVRational::new(c.tb_num, c.tb_den);
    test.frame_rate = rustmpeg_util::rational::AVRational::new(c.tb_den, c.tb_num);
    test.nb_decimals = c.nb_decimals;
    test.alpha = c.alpha;
    test.depth = c.depth;
    test.complement = c.complement;
    test.level = c.level;
    test.type_ = c.type_;
    test.pw = c.pw;
    test.ph = c.ph;
    test.lut_precision = c.lut_precision;
    test.xo = c.xo;
    test.yo = c.yo;
    test.to = c.to;
    test.k0 = c.k0;
    test.kx = c.kx;
    test.ky = c.ky;
    test.kt = c.kt;
    test.kxt = c.kxt;
    test.kyt = c.kyt;
    test.kxy = c.kxy;
    test.kx2 = c.kx2;
    test.ky2 = c.ky2;
    test.kt2 = c.kt2;
    test.kU = c.kU;
    test.kV = c.kV;

    // Per-filter config_props (the C harness calls these before allocating
    // the frame; some of them rewrite w/h).
    let cfg = |r: Result<(), i32>| {
        r.unwrap_or_else(|e| panic!("{}: config_props failed {}", c.name, e))
    };
    match c.kind.as_str() {
        "testsrc2" => cfg(test.test2_config_props(c.fmt)),
        "color" => cfg(test.color_config_props(c.fmt)),
        "haldclutsrc" => test.haldclutsrc_config_props(),
        "rgbtestsrc" | "rgbtestsrc_complement" => cfg(test.rgbtest_config_props(c.fmt)),
        // The C harness ignores yuvtest_config_props()'s return value
        // (XV30LE/V30XLE make upstream ff_fill_ayuv_map() return ENOSYS
        // because of their mixed 10-bit/2-bit component depths; the fill
        // then runs with the partially-written map).  Mirror that.
        "yuvtestsrc" => {
            let _ = test.yuvtest_config_props(c.fmt);
        }
        "allrgb" => cfg(test.allrgb_config_props(c.fmt)),
        "colorchart" => {
            test.colorchart_init();
            cfg(test.colorchart_config_props(c.fmt));
        }
        "zoneplate" => cfg(test.zoneplate_config_props(c.fmt)),
        _ => {}
    }

    let mut frame = Frame::alloc(c.fmt, test.w, test.h)
        .unwrap_or_else(|e| panic!("{}: Frame::alloc failed {}", c.name, e));

    match c.kind.as_str() {
        "testsrc" => test_fill_picture(&mut test, &mut frame),
        "testsrc2" => test2_fill_picture(&mut test, &mut frame),
        "color" => color_fill_picture(&mut test, &mut frame),
        "haldclutsrc" => haldclutsrc_fill_picture(&mut test, &mut frame),
        "nullsrc" => nullsrc_fill_picture(&mut test, &mut frame),
        "rgbtestsrc" => rgbtest_fill_picture(&mut test, &mut frame),
        "rgbtestsrc_complement" => rgbtest_fill_picture_complement(&mut test, &mut frame),
        "yuvtestsrc" => yuvtest_fill_picture(&mut test, &mut frame),
        "pal75bars" => pal75bars_fill_picture(&mut test, &mut frame),
        "pal100bars" => pal100bars_fill_picture(&mut test, &mut frame),
        "smptebars" => smptebars_fill_picture(&mut test, &mut frame),
        "smptehdbars" => smptehdbars_fill_picture(&mut test, &mut frame),
        "allyuv" => allyuv_fill_picture(&mut test, &mut frame),
        "allrgb" => allrgb_fill_picture(&mut test, &mut frame),
        "colorspectrum" => colorspectrum_fill_picture(&mut test, &mut frame),
        "colorchart" => colorchart_fill_picture(&mut test, &mut frame),
        "zoneplate" => zoneplate_fill_picture(&mut test, &mut frame),
        other => panic!("unknown kind {other:?}"),
    }

    for p in &c.planes {
        assert_eq!(
            frame.linesize[p.index], p.linesize,
            "{}: plane {} linesize",
            c.name, p.index
        );
        let buf = &frame.data[p.index];
        assert_eq!(
            buf.len(), p.nbytes,
            "{}: plane {} nbytes",
            c.name, p.index
        );
        match &p.data {
            PlaneData::Hex(expected) => {
                let got = hex(buf);
                assert_eq!(
                    got, *expected,
                    "{}: plane {} hex mismatch",
                    c.name, p.index
                );
            }
            PlaneData::Hash(expected) => {
                let got = fnv1a(buf);
                assert_eq!(
                    got, *expected,
                    "{}: plane {} hash mismatch",
                    c.name, p.index
                );
            }
        }
    }
}

#[test]
fn oracle_vsrc_testsrc() {
    let cases = parse_fixture(ORACLE);
    assert_eq!(cases.len(), 126, "case count");
    for c in &cases {
        run_case(c);
    }
}
