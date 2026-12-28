//! Differential oracle tests for the DV video encoder ported from
//! `libavcodec/dvenc.c` (FFmpeg release/9.1, commit 08fe207) to
//! [`rustmpeg_formats_raw::dvenc`].
//!
//! # Oracle
//!
//! The fixtures under `tests/dvenc/` were captured at dev time from the
//! *unmodified* release/9.1 static libraries
//! (`/home/vscode/ffmpeg9-inst/lib/libavcodec.a`, `libavutil.a`, built
//! `--disable-asm --disable-doc --enable-static --disable-shared
//! --disable-debug`, `ARCH=c`) through the public libavcodec API by
//! `tests/dvenc/dv_oracle.c`:
//!
//! ```text
//! gcc -O2 -fwrapv -o dv_oracle dv_oracle.c \
//!     -I$PREFIX/include -L$PREFIX/lib \
//!     -lavcodec -lswresample -lavutil -lz -llzma -lm -pthread
//! ./dv_oracle tests/dvenc
//! ```
//!
//! For every case the harness opens the real `dvvideo` encoder, feeds
//! deterministic YUV frames (a 32x32-tile mix of gradient / checkerboard /
//! hash noise / flat, plus black, white and pure-gradient variants) and
//! writes the raw packet bytes to `<case>_f<N>.dv`. `cases.txt` records the
//! exact `AVCodecContext` configuration, the frame content selector, the
//! `avcodec_open2` return code and the packet sizes.
//!
//! This test replays every case through the Rust port with the same frames
//! and compares every encoded byte. It never invokes C or ffmpeg.
//!
//! # Coverage
//!
//! * All ten `dv_profiles`: NTSC 4:1:1, PAL 4:2:0, PAL 4:1:1, DVCPRO50
//!   NTSC/PAL 4:2:2, 1080i60, 1080i50, 720p60, 720p50 and the
//!   IEC 61883-5 PAL 4:2:0 profile (`video_stype == 0x1`).
//! * Multi-frame 720p (the `chan_offset = 2 * (height == 720 &&
//!   frame_num & 1)` half-frame displacement) and multi-frame SD.
//! * `quant_deadzone` 0 / 7 / 1024, `sample_aspect_ratio` 16:9,
//!   `AV_FRAME_FLAG_TOP_FIELD_FIRST`, all four reachable `ildct_cmp`
//!   functions (`FF_CMP_VSAD`/`VSSE`/`SATD`/`ZERO`) and the
//!   `FF_DCT_FASTINT` / `FF_DCT_FAAN` FDCTs.
//! * Error paths: unknown profile (720x481), non-top-left chroma location
//!   with `strict_std_compliance == FF_COMPLIANCE_STRICT`, and an
//!   unusable `ildct_cmp` (`FF_CMP_SAD` leaves `ildct_cmp[5] == NULL`).
//!
//! # Upstream traps covered
//!
//! * `dv_guess_dct_mode` is only active with `AV_CODEC_FLAG_INTERLACED_DCT`;
//!   the 1080i `mb_y < 134` gate and the `mb_y == 134` y_stride override.
//! * The 4:1:1 chroma scratch interleave for `mb_x >= 704/8` (two fields
//!   packed into a 16-byte-stride scratch buffer).
//! * `dv_guess_qnos`'s in-place `next[]` chain surgery, the
//!   `a == 2 || vs_total_ac_bits < size[0]` coefficient-dropping loop and
//!   the `area_q`/`quant_shifts`/`quant_offset` re-quantization.
//! * `dv_guess_qnos_hd`'s `size_cache` (a 0 entry means "not computed"),
//!   the coarser/finer qlevel walks and `DV100_QLEVEL_INC == 4`.
//! * `dv_encode_ac`'s three-pass spill (per-cell, per-MB, whole-segment)
//!   and the `partial_bit_count`/`partial_bit_buffer` hand-off.
//! * The `put_bits` pool: each cell is flushed and its tail filled with
//!   `0xff`, exactly like the C writer.
//! * `dv_revise_cnos` rewriting the class number in the already-written
//!   DIF headers for HD.
//! * `av_dv_codec_profile2`'s `av_div_q(time_base, frame_rate).num == 1`
//!   framerate disambiguation (720p50 vs 720p60).
//!
//! # Documented limits
//!
//! * `bits_per_raw_sample == 9/10` selects the 10-bit islow FDCT upstream;
//!   the port documents (and the fixtures avoid) that path.
//! * `av_log` output is not modelled; error codes are.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::unnecessary_cast,
    clippy::too_many_lines,
    clippy::manual_div_ceil,
    clippy::expect_fun_call,
    clippy::needless_range_loop,
    clippy::useless_vec
)]

use std::path::PathBuf;

use rustmpeg_formats_raw::dvenc::{
    AVERROR_EINVAL, AV_CODEC_FLAG_INTERLACED_DCT, AVCHROMA_LOC_TOPLEFT, DV_VLC_MAP,
    DV_VLC_MAP_LEV_SIZE, DV_VLC_MAP_RUN_SIZE, DvEncContext, DvEncParams, DvFrame, DvVlcPair,
    DvWorkChunk, EncBlockInfo, FdctKind, PutBitContext,
    FF_CMP_SAD, FF_CMP_SATD, FF_CMP_VSAD, FF_CMP_VSSE, FF_CMP_ZERO, FF_COMPLIANCE_NORMAL,
    FF_COMPLIANCE_STRICT, FF_DCT_AUTO, FF_DCT_FAAN, FF_DCT_FASTINT, IldctCmp, MB_AREA_START,
    VS_TOTAL_AC_BITS, VS_TOTAL_AC_BITS_HD, av_dv_codec_profile, av_dv_codec_profile2,
    dv_calculate_mb_xy, dv_rl2vlc, dv_work_pool_size, fdct248_islow, fdct_faan, fdct_ifast,
    fdct_islow, ff_dv_init_dynamic_tables,
    put_bits, put_bits_left, put_bits_ptr, put_bytes_left, put_sbits, flush_put_bits,
    init_put_bits, dv_profile_is_hd, dv_profile_is_1080i50, dv_profile_is_1080i60,
    dv_profile_is_720p50, DV_PROFILES, FF_DV_QUANT_OFFSET, FF_DV_QUANT_SHIFTS,
    FF_DV_VLC_LEN, FF_DV_VLC_LEVEL, FF_DV_VLC_RUN, FF_DV_ZIGZAG248_DIRECT, FF_ZIGZAG_DIRECT,
    DV_WEIGHT_88, DV_WEIGHT_248, DV_WEIGHT_1080, DV_WEIGHT_720, DV100_QLEVELS,
    DV100_QSTEP_INV, BLOCK_SIZES_DV100, BLOCK_SIZES_DV2550, DV_AUDIO_SHUFFLE525,
    DV_AUDIO_SHUFFLE625,
};
use rustmpeg_util::AVRational;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P};

/// `tests/dvenc/` (fixtures captured by `dv_oracle.c`).
fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/dvenc")
}

fn load_bytes(path: &PathBuf) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Deterministic frame generation (mirrors `dv_pix` in dv_oracle.c)
// ---------------------------------------------------------------------------

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn dv_pix(plane: usize, x: usize, y: usize, frame: usize, pattern: u8) -> u8 {
    let h = hash32(
        (x as u32)
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add((y as u32).wrapping_mul(0x85eb_ca77))
            .wrapping_add((plane as u32).wrapping_mul(0xc2b2_ae3d))
            .wrapping_add((frame as u32).wrapping_mul(0x27d4_eb2f)),
    );
    match pattern {
        1 => 0,
        2 => 255,
        3 => ((x * 3 + y * 5 + frame * 7) & 0xff) as u8,
        _ => match ((x / 32 + y / 32) % 4) as u8 {
            0 => ((x * 3 + y * 5 + frame * 7) & 0xff) as u8,
            1 => {
                if ((x / 8 + y / 8) & 1) != 0 {
                    0xff
                } else {
                    0x00
                }
            }
            2 => h as u8,
            _ => 128,
        },
    }
}

fn ffalign(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn chroma_width(pix_fmt: i32, width: usize) -> usize {
    match pix_fmt {
        f if f == AV_PIX_FMT_YUV420P || f == AV_PIX_FMT_YUV422P => (width + 1) / 2,
        f if f == AV_PIX_FMT_YUV411P => (width + 3) / 4,
        _ => unreachable!("unsupported pix_fmt {pix_fmt}"),
    }
}

/// Allocate and fill the three planes exactly like `av_frame_get_buffer` +
/// `fill_plane` in the C harness: `FFALIGN(height, 32)` padded rows,
/// `FFALIGN(width, 32)` strides, chroma derived from the aligned width.
struct TestFrame {
    planes: [Vec<u8>; 3],
    linesize: [usize; 3],
}

impl TestFrame {
    fn new(width: usize, height: usize, pix_fmt: i32, frame: usize, pattern: u8) -> Self {
        let aw = ffalign(width, 32);
        let padded = ffalign(height, 32);
        let cw = chroma_width(pix_fmt, aw);
        let linesize = [aw, ffalign(cw, 32), ffalign(cw, 32)];
        let ch = if pix_fmt == AV_PIX_FMT_YUV420P {
            padded / 2
        } else {
            padded
        };
        let heights = [padded, ch, ch];
        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            // 16 extra zero rows: the SATD ildct_cmp ignores `h` and reads
            // up to ~8 rows past the block, which in C lands in the
            // av_frame_get_buffer padding (provably decision-neutral).
            let mut v = vec![0u8; linesize[p] * (heights[p] + 16)];
            for y in 0..heights[p] {
                for x in 0..linesize[p] {
                    v[y * linesize[p] + x] = dv_pix(p, x, y, frame, pattern);
                }
            }
            planes[p] = v;
        }
        Self { planes, linesize }
    }

    fn view(&self, flags: i32) -> DvFrame<'_> {
        DvFrame {
            data: [&self.planes[0], &self.planes[1], &self.planes[2]],
            linesize: self.linesize,
            flags,
        }
    }
}

// ---------------------------------------------------------------------------
// cases.txt replay
// ---------------------------------------------------------------------------

struct Case {
    name: String,
    width: i32,
    height: i32,
    pix_fmt: i32,
    tb_num: i32,
    tb_den: i32,
    flags: i32,
    strict: i32,
    sar_num: i32,
    sar_den: i32,
    qdz: i32,
    ildct: i32,
    dct: i32,
    chroma: i32,
    bps: i32,
    nframes: usize,
    frame_flags: i32,
    pattern: u8,
    open_ret: i32,
    sizes: Vec<usize>,
}

fn parse_cases() -> Vec<Case> {
    let text = std::fs::read_to_string(fixture_dir().join("cases.txt"))
        .unwrap_or_else(|e| panic!("cases.txt: {e}"));
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || !line.starts_with("CASE ") {
            continue;
        }
        let mut it = line.split_whitespace();
        assert_eq!(it.next(), Some("CASE"));
        let name = it.next().unwrap().to_string();
        let mut nums = it.map(|v| v.parse::<i64>().unwrap());
        let width = nums.next().unwrap() as i32;
        let height = nums.next().unwrap() as i32;
        let pix_fmt = nums.next().unwrap() as i32;
        let tb_num = nums.next().unwrap() as i32;
        let tb_den = nums.next().unwrap() as i32;
        let flags = nums.next().unwrap() as i32;
        let strict = nums.next().unwrap() as i32;
        let sar_num = nums.next().unwrap() as i32;
        let sar_den = nums.next().unwrap() as i32;
        let qdz = nums.next().unwrap() as i32;
        let ildct = nums.next().unwrap() as i32;
        let dct = nums.next().unwrap() as i32;
        let chroma = nums.next().unwrap() as i32;
        let bps = nums.next().unwrap() as i32;
        let nframes = nums.next().unwrap() as usize;
        let frame_flags = nums.next().unwrap() as i32;
        let pattern = nums.next().unwrap() as u8;
        let open_ret = nums.next().unwrap() as i32;
        let nwritten = nums.next().unwrap() as usize;
        let sizes: Vec<usize> = (0..nwritten).map(|_| nums.next().unwrap() as usize).collect();
        assert_eq!(sizes.len(), nwritten);
        out.push(Case {
            name,
            width,
            height,
            pix_fmt,
            tb_num,
            tb_den,
            flags,
            strict,
            sar_num,
            sar_den,
            qdz,
            ildct,
            dct,
            chroma,
            bps,
            nframes,
            frame_flags,
            pattern,
            open_ret,
            sizes,
        });
    }
    out
}

fn params(c: &Case) -> DvEncParams {
    DvEncParams {
        width: c.width,
        height: c.height,
        pix_fmt: c.pix_fmt,
        time_base: AVRational {
            num: c.tb_num,
            den: c.tb_den,
        },
        flags: c.flags,
        strict_std_compliance: c.strict,
        chroma_sample_location: c.chroma,
        sample_aspect_ratio: AVRational {
            num: c.sar_num,
            den: c.sar_den,
        },
        quant_deadzone: c.qdz,
        ildct_cmp: c.ildct,
        dct_algo: c.dct,
        bits_per_raw_sample: c.bps,
    }
}

/// Replay one case: open the encoder, encode every frame and compare
/// byte for byte with the captured oracle packet.
fn replay_case(c: &Case) {
    let ctx = DvEncContext::new(&params(c));
    if c.open_ret < 0 {
        let err = ctx.expect_err(&format!("{}: expected open failure", c.name));
        assert_eq!(err, c.open_ret, "{}: open error code", c.name);
        return;
    }
    let mut ctx = ctx.expect(&format!("{}: open must succeed", c.name));
    assert_eq!(
        ctx.frame_size(),
        c.sizes[0],
        "{}: frame_size must match the oracle packet size",
        c.name
    );
    assert_eq!(ctx.work_chunks.len(), dv_work_pool_size(ctx.sys));
    for f in 0..c.nframes {
        let tf = TestFrame::new(
            c.width as usize,
            c.height as usize,
            c.pix_fmt,
            f,
            c.pattern,
        );
        let frame = tf.view(c.frame_flags);
        let got = ctx.encode(&frame).expect(&format!("{}: encode frame {f}", c.name));
        let path = fixture_dir().join(format!("{}_f{f}.dv", c.name));
        let want = load_bytes(&path);
        assert_eq!(got.len(), c.sizes[f], "{} frame {f}: size", c.name);
        assert_eq!(got.len(), want.len(), "{} frame {f}: fixture size", c.name);
        if got != want {
            let first = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len());
            let ga = got.get(first).copied().unwrap_or(0);
            let wa = want.get(first).copied().unwrap_or(0);
            panic!(
                "{name} frame {f}: byte mismatch at offset {first} (0x{ga:02x} != 0x{wa:02x}); got {gl} bytes, want {wl} bytes",
                name = c.name,
                gl = got.len(),
                wl = want.len()
            );
        }
    }
}

#[test]
fn oracle_replay_all_cases() {
    let cases = parse_cases();
    assert!(cases.len() >= 25, "expected the full fixture set, got {}", cases.len());
    // The cases are independent (read-only fixtures, per-case encoder
    // state); run them on one scoped thread each so the debug-profile
    // replay does not serialize on the slowest 1080i frames.
    std::thread::scope(|scope| {
        for c in &cases {
            scope.spawn(|| replay_case(c));
        }
    });
}

// ---------------------------------------------------------------------------
// Profile selection
// ---------------------------------------------------------------------------

#[test]
fn profiles_table() {
    assert_eq!(DV_PROFILES.len(), 10);
    // (dsf, video_stype, frame_size, difseg_size, n_difchan, height, width, pix_fmt, bpm)
    let expected = [
        (0, 0x00, 120000, 10, 1, 480, 720, AV_PIX_FMT_YUV411P, 6),
        (1, 0x00, 144000, 12, 1, 576, 720, AV_PIX_FMT_YUV420P, 6),
        (1, 0x00, 144000, 12, 1, 576, 720, AV_PIX_FMT_YUV411P, 6),
        (0, 0x04, 240000, 10, 2, 480, 720, AV_PIX_FMT_YUV422P, 6),
        (1, 0x04, 288000, 12, 2, 576, 720, AV_PIX_FMT_YUV422P, 6),
        (0, 0x14, 480000, 10, 4, 1080, 1280, AV_PIX_FMT_YUV422P, 8),
        (1, 0x14, 576000, 12, 4, 1080, 1440, AV_PIX_FMT_YUV422P, 8),
        (0, 0x18, 240000, 10, 2, 720, 960, AV_PIX_FMT_YUV422P, 8),
        (1, 0x18, 288000, 12, 2, 720, 960, AV_PIX_FMT_YUV422P, 8),
        (1, 0x01, 144000, 12, 1, 576, 720, AV_PIX_FMT_YUV420P, 6),
    ];
    for (p, e) in DV_PROFILES.iter().zip(expected) {
        assert_eq!(p.dsf, e.0);
        assert_eq!(p.video_stype, e.1);
        assert_eq!(p.frame_size, e.2);
        assert_eq!(p.difseg_size, e.3);
        assert_eq!(p.n_difchan, e.4);
        assert_eq!(p.height, e.5);
        assert_eq!(p.width, e.6);
        assert_eq!(p.pix_fmt, e.7);
        assert_eq!(p.bpm, e.8);
        assert_eq!(dv_work_pool_size(p), (p.n_difchan * p.difseg_size * 27
            - if dv_profile_is_1080i50(p) { 3 * 27 } else { 0 }
            - if dv_profile_is_720p50(p) { 4 * 27 } else { 0 }) as usize);
    }
    assert!(dv_profile_is_hd(&DV_PROFILES[5]));
    assert!(dv_profile_is_1080i60(&DV_PROFILES[5]));
    assert!(dv_profile_is_1080i50(&DV_PROFILES[6]));
    assert!(dv_profile_is_720p50(&DV_PROFILES[8]));
    assert!(!dv_profile_is_hd(&DV_PROFILES[0]));
}

#[test]
fn profile_selection() {
    let q = |n: i32, d: i32| AVRational { num: n, den: d };
    // NTSC 411
    assert_eq!(
        av_dv_codec_profile2(720, 480, AV_PIX_FMT_YUV411P, q(1001, 30000)).unwrap().dsf,
        0
    );
    // PAL 420 vs PAL 411: pix_fmt decides
    assert_eq!(
        av_dv_codec_profile2(720, 576, AV_PIX_FMT_YUV420P, q(1, 25)).unwrap().pix_fmt,
        AV_PIX_FMT_YUV420P
    );
    assert_eq!(
        av_dv_codec_profile2(720, 576, AV_PIX_FMT_YUV411P, q(1, 25)).unwrap().pix_fmt,
        AV_PIX_FMT_YUV411P
    );
    // 720p60 vs 720p50: framerate decides
    assert_eq!(
        av_dv_codec_profile2(960, 720, AV_PIX_FMT_YUV422P, q(1001, 60000)).unwrap().dsf,
        0
    );
    assert_eq!(
        av_dv_codec_profile2(960, 720, AV_PIX_FMT_YUV422P, q(1, 50)).unwrap().dsf,
        1
    );
    // 25 fps matches the 720p50 profile (av_div_q(tb, fr).num == 1)
    assert_eq!(
        av_dv_codec_profile2(960, 720, AV_PIX_FMT_YUV422P, q(1, 25)).unwrap().dsf,
        1
    );
    // Unknown framerate falls back to the first matching profile (720p60)
    assert_eq!(
        av_dv_codec_profile2(960, 720, AV_PIX_FMT_YUV422P, q(1, 30)).unwrap().dsf,
        0
    );
    // Invalid framerate (0/0) also falls back
    assert_eq!(
        av_dv_codec_profile2(960, 720, AV_PIX_FMT_YUV422P, q(0, 0)).unwrap().dsf,
        0
    );
    // av_dv_codec_profile is profile2 with a 0/0 framerate
    assert_eq!(
        av_dv_codec_profile(1280, 1080, AV_PIX_FMT_YUV422P).unwrap().frame_size,
        480000
    );
    // No profile
    assert!(av_dv_codec_profile2(720, 481, AV_PIX_FMT_YUV411P, q(1001, 30000)).is_none());
    assert!(av_dv_codec_profile2(0, 0, 0, q(0, 0)).is_none());
}

// ---------------------------------------------------------------------------
// VLC map / tables
// ---------------------------------------------------------------------------

#[test]
fn vlc_tables() {
    assert_eq!(FF_DV_VLC_LEN.len(), 409);
    assert_eq!(FF_DV_VLC_RUN.len(), 409);
    assert_eq!(FF_DV_VLC_LEVEL.len(), 409);
    assert_eq!(FF_DV_QUANT_SHIFTS.len(), 22);
    assert_eq!(FF_DV_QUANT_OFFSET, [6, 3, 0, 1]);
    assert_eq!(MB_AREA_START, [1, 6, 21, 43, 64]);
    assert_eq!(VS_TOTAL_AC_BITS, (100 * 4 + 68 * 2) * 5);
    assert_eq!(VS_TOTAL_AC_BITS_HD, (68 * 6 + 52 * 2) * 5);
    // Canonical DV VLC codes (captured from the C table build): the code
    // is stored with the sign bit as the LSB, so size == len + 1.
    assert_eq!(dv_rl2vlc(0, 1, 0), (0, 3));
    assert_eq!(dv_rl2vlc(0, 1, 1), (1, 3));
    assert_eq!(dv_rl2vlc(0, 2, 0), (4, 4));
    assert_eq!(dv_rl2vlc(0, 3, 0), (16, 5));
    assert_eq!(dv_rl2vlc(0, 4, 0), (18, 5));
    assert_eq!(dv_rl2vlc(1, 1, 0), (14, 5));
    // EOB (run >= 64 path is not in the map; the encoder uses vlc=6, size=4)
    assert_eq!(DV_VLC_MAP.len(), DV_VLC_MAP_RUN_SIZE);
    assert_eq!(DV_VLC_MAP[0].len(), DV_VLC_MAP_LEV_SIZE);
    // Negative levels are mirrored at index (-level) & 0x1ff with the sign bit set.
    let p = DV_VLC_MAP[0][1];
    let n = DV_VLC_MAP[0][0x1ff];
    assert_eq!(n.vlc, p.vlc | 1);
    assert_eq!(n.size, p.size);
    // Every map entry that is used by the encoder must be non-empty for
    // level 1..=255 and run 0..=63.
    for run in 0..DV_VLC_MAP_RUN_SIZE {
        for level in 1..=255 {
            assert_ne!(DV_VLC_MAP[run][level].size, 0, "run {run} level {level}");
        }
    }
    // The zigzag scans are permutations of 0..64.
    let mut z = FF_ZIGZAG_DIRECT;
    z.sort_unstable();
    assert_eq!(z, std::array::from_fn::<u8, 64, _>(|i| i as u8));
    let mut z = FF_DV_ZIGZAG248_DIRECT;
    z.sort_unstable();
    assert_eq!(z, std::array::from_fn::<u8, 64, _>(|i| i as u8));
}

#[test]
fn weight_tables() {
    assert_eq!(DV_WEIGHT_88.len(), 64);
    assert_eq!(DV_WEIGHT_248.len(), 64);
    assert_eq!(DV_WEIGHT_1080.len(), 2);
    assert_eq!(DV_WEIGHT_720.len(), 2);
    assert_eq!(DV_WEIGHT_88[0], 131072);
    assert_eq!(DV_WEIGHT_88[1], 257107);
    assert_eq!(DV_WEIGHT_248[1], 262144);
    assert_eq!(DV_WEIGHT_1080[0][0], 8192);
    assert_eq!(DV_WEIGHT_1080[1][0], 8192);
    assert_eq!(DV_WEIGHT_720[0][0], 8192);
    assert_eq!(DV_WEIGHT_720[1][0], 8192);
    assert_eq!(DV100_QLEVELS.len(), 31);
    assert_eq!(DV100_QLEVELS[0], 4); // MAKE_QLEVEL(1,0)
    assert_eq!(DV100_QLEVELS[9], 21); // MAKE_QLEVEL(5,1)
    assert_eq!(DV100_QLEVELS[30], 63); // MAKE_QLEVEL(15,3)
    assert_eq!(DV100_QSTEP_INV.len(), 16);
    assert_eq!(DV100_QSTEP_INV[0], 65536);
    assert_eq!(DV100_QSTEP_INV[1], 65536);
    assert_eq!(DV100_QSTEP_INV[2], 32768);
    assert_eq!(BLOCK_SIZES_DV2550, [112, 112, 112, 112, 80, 80, 0, 0]);
    assert_eq!(BLOCK_SIZES_DV100, [80, 80, 80, 80, 80, 80, 64, 64]);
    assert_eq!(DV_AUDIO_SHUFFLE525.len(), 10);
    assert_eq!(DV_AUDIO_SHUFFLE625.len(), 12);
    assert_eq!(DV_AUDIO_SHUFFLE525[0], [0, 30, 60, 20, 50, 80, 10, 40, 70]);
    assert_eq!(DV_AUDIO_SHUFFLE625[11], [31, 67, 103, 21, 57, 93, 11, 47, 83]);
}

// ---------------------------------------------------------------------------
// FDCTs
// ---------------------------------------------------------------------------

/// One 8x8 block of samples.
fn block_from(v: &[u8; 64]) -> [i16; 64] {
    std::array::from_fn(|i| v[i] as i16)
}

/// Deterministic sample block (0..255) used by the FDCT tests.
fn sample_block(seed: u32) -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut x = seed.wrapping_mul(0x9e37_79b1) | 1;
    for e in v.iter_mut() {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        *e = (x & 0xff) as u8;
    }
    v
}

#[test]
fn fdct_known_vectors() {
    // Expected outputs captured from the C build (see dv_oracle.c's
    // sibling fdct_oracle run); each row is one 64-coefficient block.
    const EXPECTED_ISLOW: &str = include_str!("dvenc/fdct_islow.hex");
    const EXPECTED_248: &str = include_str!("dvenc/fdct248_islow.hex");
    const EXPECTED_IFAST: &str = include_str!("dvenc/fdct_ifast.hex");
    const EXPECTED_FAAN: &str = include_str!("dvenc/fdct_faan.hex");

    let mut blocks = Vec::new();
    for seed in 0..8u32 {
        blocks.push(block_from(&sample_block(seed)));
    }
    // Add a constant block, a single-pixel block and a checkerboard.
    blocks.push([128i16; 64]);
    let mut b = [0i16; 64];
    b[0] = 255;
    blocks.push(b);
    let mut b = [0i16; 64];
    for i in 0..64 {
        b[i] = if (i / 8 + i % 8) % 2 == 0 { 255 } else { 0 };
    }
    blocks.push(b);

    let check = |name: &str, text: &str, f: &dyn Fn(&mut [i16; 64])| {
        let mut nums = text
            .split_whitespace()
            .map(|v| v.parse::<i32>().unwrap());
        for (bi, blk) in blocks.iter().enumerate() {
            let mut d = *blk;
            f(&mut d);
            for i in 0..64 {
                let want = nums.next().unwrap_or_else(|| panic!("{name}: short fixture"));
                assert_eq!(
                    i32::from(d[i]),
                    want,
                    "{name} block {bi} coeff {i}"
                );
            }
        }
    };
    check("islow", EXPECTED_ISLOW, &fdct_islow);
    check("248", EXPECTED_248, &fdct248_islow);
    check("ifast", EXPECTED_IFAST, &fdct_ifast);
    check("faan", EXPECTED_FAAN, &fdct_faan);
}

// ---------------------------------------------------------------------------
// put_bits
// ---------------------------------------------------------------------------

#[test]
fn put_bits_roundtrip() {
    let mut buf = vec![0u8; 64];
    let mut pb = PutBitContext::default();
    init_put_bits(&mut pb, 0, 64);
    put_bits(&mut pb, &mut buf, 3, 0b101);
    put_bits(&mut pb, &mut buf, 5, 0b00101);
    put_sbits(&mut pb, &mut buf, 9, -1);
    put_bits(&mut pb, &mut buf, 1, 1);
    put_bits(&mut pb, &mut buf, 2, 2);
    // (buf_end - buf_ptr) * 8 - BUF_BITS + bit_left == 64*8 - 64 + 44
    assert_eq!(put_bits_left(&pb), 64 * 8 - 64 + 44);
    flush_put_bits(&mut pb, &mut buf);
    assert_eq!(put_bits_ptr(&pb), 3);
    assert_eq!(put_bytes_left(&pb, false), 61);
    assert_eq!(&buf[..3], &[0b1010_0101, 0b1111_1111, 0b1110_0000]);
    // The remaining bytes are untouched.
    assert_eq!(&buf[3..], &[0u8; 61]);
}

// ---------------------------------------------------------------------------
// dv_calculate_mb_xy / work chunks
// ---------------------------------------------------------------------------

#[test]
fn work_chunks() {
    for p in DV_PROFILES.iter() {
        let chunks = ff_dv_init_dynamic_tables(p);
        assert_eq!(chunks.len(), dv_work_pool_size(p));
        // buf_offset is strictly increasing and points inside the frame.
        let mut prev = 0;
        for c in &chunks {
            assert!(usize::from(c.buf_offset) * 80 + 80 <= p.frame_size as usize);
            assert!(usize::from(c.buf_offset) >= prev);
            prev = usize::from(c.buf_offset);
        }
        // mb_coordinates encode (x, y) in the low / high bytes.
        for c in &chunks {
            for m in 0..5 {
                let x = c.mb_coordinates[m] & 0xff;
                let y = c.mb_coordinates[m] >> 8;
                assert!(usize::from(x) * 8 <= p.width as usize);
                assert!(usize::from(y) * 8 <= p.height as usize + 8);
            }
        }
    }
}

#[test]
fn calculate_mb_xy_720p_displacement() {
    // 720p: when the DIF header's field bits are clear, mb_y is displaced.
    let p = &DV_PROFILES[7]; // 720p60
    let mut buf = vec![0u8; p.frame_size as usize];
    let chunk = DvWorkChunk {
        buf_offset: 0,
        mb_coordinates: [0x0000, 0x0000, 0x0000, 0x0000, 0x0000],
    };
    // buf[1] & 0x0C == 0 -> displaced
    let (x, y) = dv_calculate_mb_xy(p, &buf, &chunk, 0);
    assert_eq!((x, y), (0, 72));
    // mb_y > 17 -> subtract 18
    let chunk = DvWorkChunk {
        buf_offset: 0,
        mb_coordinates: [0x1400, 0, 0, 0, 0],
    };
    let (x, y) = dv_calculate_mb_xy(p, &buf, &chunk, 0);
    assert_eq!((x, y), (0, 2));
    // buf[1] & 0x0C != 0 -> no displacement
    buf[1] = 0x0C;
    let (x, y) = dv_calculate_mb_xy(p, &buf, &chunk, 0);
    assert_eq!((x, y), (0, 20));
}

// ---------------------------------------------------------------------------
// ildct_cmp
// ---------------------------------------------------------------------------

#[test]
fn ildct_cmp_functions() {
    let data: Vec<u8> = (0..256u32).map(|i| (i.wrapping_mul(37) & 0xff) as u8).collect();
    // Zero is always 0.
    assert_eq!(IldctCmp::Zero.eval(&data, 0, 16, 8), 0);
    // VSAD/VSSE/Hadamard are deterministic and non-negative.
    for cmp in [IldctCmp::Vsad, IldctCmp::Vsse, IldctCmp::Hadamard] {
        let v = cmp.eval(&data, 0, 16, 8);
        assert!(v >= 0, "{cmp:?}");
        let v4 = cmp.eval(&data, 0, 32, 4);
        assert!(v4 >= 0, "{cmp:?}");
    }
    // vsad_intra8 on a constant block is 0.
    let flat = vec![77u8; 256];
    assert_eq!(IldctCmp::Vsad.eval(&flat, 0, 16, 8), 0);
    assert_eq!(IldctCmp::Vsse.eval(&flat, 0, 16, 8), 0);
    // from_type mirrors ff_set_cmp + the ildct_cmp[5] NULL check.
    assert_eq!(IldctCmp::from_type(FF_CMP_ZERO), Some(IldctCmp::Zero));
    assert_eq!(IldctCmp::from_type(FF_CMP_VSAD), Some(IldctCmp::Vsad));
    assert_eq!(IldctCmp::from_type(FF_CMP_VSSE), Some(IldctCmp::Vsse));
    assert_eq!(IldctCmp::from_type(FF_CMP_SATD), Some(IldctCmp::Hadamard));
    assert_eq!(IldctCmp::from_type(FF_CMP_SAD), None);
    assert_eq!(IldctCmp::from_type(0x100 | FF_CMP_VSAD), Some(IldctCmp::Vsad));
    assert_eq!(IldctCmp::from_type(16), None);
}

// ---------------------------------------------------------------------------
// Error paths / init
// ---------------------------------------------------------------------------

#[test]
fn init_errors() {
    let mut p = DvEncParams {
        width: 720,
        height: 480,
        pix_fmt: AV_PIX_FMT_YUV411P,
        ..DvEncParams::default()
    };
    // Default params: chroma location UNSPECIFIED, strict NORMAL -> warning only.
    assert!(DvEncContext::new(&p).is_ok());
    // strict > NORMAL + non-TOPLEFT chroma -> EINVAL
    p.strict_std_compliance = FF_COMPLIANCE_STRICT;
    assert_eq!(DvEncContext::new(&p).unwrap_err(), AVERROR_EINVAL);
    // TOPLEFT chroma is accepted even when strict
    p.chroma_sample_location = AVCHROMA_LOC_TOPLEFT;
    assert!(DvEncContext::new(&p).is_ok());
    // Unknown profile
    p.width = 720;
    p.height = 481;
    p.strict_std_compliance = FF_COMPLIANCE_NORMAL;
    assert_eq!(DvEncContext::new(&p).unwrap_err(), AVERROR_EINVAL);
    // INTERLACED_DCT with an unusable cmp
    p.height = 480;
    p.flags = AV_CODEC_FLAG_INTERLACED_DCT;
    p.ildct_cmp = FF_CMP_SAD;
    assert_eq!(DvEncContext::new(&p).unwrap_err(), AVERROR_EINVAL);
    // ... and with each usable cmp
    for (cmp, kind) in [
        (FF_CMP_ZERO, 0),
        (FF_CMP_VSAD, 1),
        (FF_CMP_VSSE, 2),
        (FF_CMP_SATD, 3),
    ] {
        p.ildct_cmp = cmp;
        let ctx = DvEncContext::new(&p).expect("ildct cmp");
        assert_eq!(ctx.params.ildct_cmp, cmp);
        let _ = kind;
    }
    // dct_algo selection
    for (algo, kind) in [
        (FF_DCT_AUTO, FdctKind::Islow),
        (FF_DCT_FASTINT, FdctKind::Ifast),
        (FF_DCT_FAAN, FdctKind::Faan),
    ] {
        p.flags = 0;
        p.dct_algo = algo;
        let ctx = DvEncContext::new(&p).expect("dct algo");
        assert_eq!(ctx.fdct, kind);
    }
}

// ---------------------------------------------------------------------------
// EncBlockInfo default
// ---------------------------------------------------------------------------

#[test]
fn enc_block_info_default() {
    let b = EncBlockInfo::default();
    assert_eq!(b.area_q, [0; 4]);
    assert_eq!(b.bit_size, [0; 4]);
    assert_eq!(b.prev, [0; 5]);
    assert_eq!(b.mb, [0; 64]);
    assert_eq!(b.next, [0; 64]);
    assert_eq!(b.sign, [0; 64]);
    assert_eq!(b.save, [0; 64]);
    assert_eq!(b.partial_bit_count, 0);
    assert_eq!(b.partial_bit_buffer, 0);
}

// ---------------------------------------------------------------------------
// DvVlcPair is Copy + the map is a plain const table
// ---------------------------------------------------------------------------

#[test]
fn vlc_pair_copy() {
    let a: DvVlcPair = DV_VLC_MAP[3][7];
    let b = a;
    assert_eq!(a, b);
    assert!(DV_VLC_MAP[3][7].size <= 32);
}
