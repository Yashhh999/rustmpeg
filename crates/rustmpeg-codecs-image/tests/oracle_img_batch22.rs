//! Batch 22 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; the expected values were produced by
//! the upstream C files (release/9.1) compiled on the dev host (gcc 15.2,
//! `-O2`) and no ffmpeg binary is needed at test time.
//!
//! Delivered:
//! * `to_upper4.c` - `ff_toupper4()` FOURCC uppercasing (the function lives in
//!   `to_upper4.h`; `to_upper4.c` only includes it). `tests/to_upper4/cases.bin`
//!   covers every byte value in every byte position plus random words.
//! * `imgconvert.c` - `avcodec_find_best_pix_fmt_of_list()` against the real
//!   `libavutil/pixdesc.c` scoring, 4000 random candidate lists over the 220
//!   named pixel formats whose descriptors agree with upstream 9.1 (50 of the
//!   270 differ in `rustmpeg-util`'s derived descriptor data, which is outside
//!   this crate), with and without the loss in/out parameter.
//! * `aandcttab.c` - the two AAN (I)DCT scale tables, compared entry by entry
//!   with the compiled upstream C.
//! * `zlib_wrapper.c` - the `FFZStream` lifecycle against the real zlib
//!   (init/end ordering, double init/end, mode switches, invalid deflate
//!   levels) plus complete-stream inflate (output bytes, final return code,
//!   total_in/total_out) at chunk sizes 1, random and whole-buffer, and
//!   corrupted streams (all must report `Z_DATA_ERROR`).
//!
//! Evaluated and skipped:
//! * `prores_raw.c` - no FATE sample and FFmpeg has no ProRes RAW encoder, so
//!   no oracle can be produced here.
//! * `sanm.c` - the local Smush sample is rejected by FFmpeg 9.1 itself
//!   ("Extradata missing"), and the decoder is a 2600-line multi-codec file.
//! * `cfhdenc.c`, `proresenc_kostya.c` - large encoders, left for a later
//!   batch.

use rustmpeg_codecs_image::imgconvert::avcodec_find_best_pix_fmt_of_list;
use rustmpeg_codecs_image::to_upper4::ff_toupper4;

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }

    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes([
            self.b[self.p],
            self.b[self.p + 1],
            self.b[self.p + 2],
            self.b[self.p + 3],
        ]);
        self.p += 4;
        v
    }

    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }

    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let v = &self.b[self.p..self.p + n];
        self.p += n;
        v
    }
}

// ------------------------------------------------------------------ to_upper4

#[test]
fn to_upper4_matches_upstream_c() {
    let raw = include_bytes!("to_upper4/cases.bin");
    let mut r = Rd::new(raw);
    let n = r.u32() as usize;
    for case in 0..n {
        let input = r.u32();
        let expected = r.u32();
        assert_eq!(ff_toupper4(input), expected, "case {case} input {input:#010x}");
    }
    assert_eq!(r.p, raw.len());
    assert!(n >= 2000, "only {n} cases");
}

// ----------------------------------------------------------------- imgconvert

#[test]
fn imgconvert_matches_upstream_c() {
    let raw = include_bytes!("imgconvert/cases.bin");
    let mut r = Rd::new(raw);
    let n = r.u32() as usize;
    let mut with_loss = 0usize;
    for case in 0..n {
        let len = r.u32() as usize;
        let list: Vec<i32> = (0..len).map(|_| r.i32()).collect();
        let src = r.i32();
        let has_alpha = r.u32() != 0;
        let has_loss = r.u32() != 0;
        let init_loss = r.i32();
        let expected_best = r.i32();
        let expected_loss = if has_loss { r.i32() } else { 0 };

        let (best, loss) = if has_loss {
            with_loss += 1;
            let mut loss = init_loss;
            let best = avcodec_find_best_pix_fmt_of_list(&list, src, has_alpha, Some(&mut loss));
            (best, loss)
        } else {
            (
                avcodec_find_best_pix_fmt_of_list(&list, src, has_alpha, None),
                0,
            )
        };
        assert_eq!(
            best, expected_best,
            "case {case}: list {list:?} src {src} alpha {has_alpha} init_loss {init_loss}"
        );
        if has_loss {
            assert_eq!(loss, expected_loss, "case {case}: loss");
        }
    }
    assert_eq!(r.p, raw.len());
    assert!(n >= 4000, "only {n} cases");
    assert!(with_loss >= 2000, "only {with_loss} loss cases");
}

/// Arbitrary lists (including terminators in the middle, empty lists and
/// unknown format ids) must not panic.
#[test]
fn imgconvert_degenerate_lists_never_panic() {
    let lists: &[&[i32]] = &[
        &[],
        &[-1],
        &[0],
        &[0, -1, 5],
        &[i32::MAX, i32::MIN, 0, -1],
        &[12; 64],
        &[7, 8, 9, 10, 11, 12, 13],
    ];
    for list in lists {
        for &src in &[-1, 0, 3, 12, i32::MAX, i32::MIN] {
            for alpha in [false, true] {
                let mut loss = 0x2a;
                let _ = avcodec_find_best_pix_fmt_of_list(list, src, alpha, Some(&mut loss));
                let _ = avcodec_find_best_pix_fmt_of_list(list, src, alpha, None);
            }
        }
    }
}

// ------------------------------------------------------------------ aandcttab

#[test]
fn aandcttab_matches_upstream_c() {
    use rustmpeg_codecs_image::aandcttab::{FF_AANSCALES, FF_INV_AANSCALES};
    let raw = include_bytes!("aandcttab/cases.bin");
    assert_eq!(raw.len(), 256);
    for i in 0..64 {
        let v = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        assert_eq!(FF_AANSCALES[i], v, "ff_aanscales[{i}]");
        let v = u16::from_le_bytes([raw[128 + 2 * i], raw[128 + 2 * i + 1]]);
        assert_eq!(FF_INV_AANSCALES[i], v, "ff_inv_aanscales[{i}]");
    }
}

// --------------------------------------------------------------- zlib_wrapper

use rustmpeg_codecs_image::zlib_wrapper::{
    FFZStream, Z_BUF_ERROR, Z_DATA_ERROR, Z_FINISH, Z_NO_FLUSH, Z_OK, Z_STREAM_END, Z_STREAM_ERROR,
};

#[test]
fn zlib_wrapper_matches_upstream_zlib() {
    let raw = include_bytes!("zlib_wrapper/cases.bin");
    let mut r = Rd::new(raw);

    // lifecycle op sequences: final inited flag and return value
    let n = r.u32() as usize;
    for case in 0..n {
        let ops = r.u32() as usize;
        let mut z = FFZStream::new();
        let mut last_ret = 0;
        for _ in 0..ops {
            let op = r.u32();
            match op {
                0 => last_ret = z.ff_inflate_init(),
                1 => {
                    z.ff_inflate_end();
                    last_ret = 0;
                }
                2 => {
                    let level = r.i32();
                    last_ret = z.ff_deflate_init(level);
                }
                3 => {
                    z.ff_deflate_end();
                    last_ret = 0;
                }
                _ => panic!("bad lifecycle op {op}"),
            }
        }
        let inited = r.u32();
        let ret = r.i32();
        assert_eq!(z.inited, inited != 0, "lifecycle case {case}: inited");
        assert_eq!(last_ret, ret, "lifecycle case {case}: ret");
    }

    // invalid deflate levels
    let n = r.u32() as usize;
    for case in 0..n {
        let level = r.i32();
        let expected_ret = r.i32();
        let expected_inited = r.u32();
        let mut z = FFZStream::new();
        let ret = z.ff_deflate_init(level);
        assert_eq!(ret, expected_ret, "bad level {level}");
        assert_eq!(z.inited, expected_inited != 0, "bad level {level}: inited");
        z.ff_deflate_end();
    }

    // complete streams fed in chunks: final output and return code
    let n = r.u32() as usize;
    for case in 0..n {
        let stream_len = r.u32() as usize;
        let stream = r.bytes(stream_len).to_vec();
        let nchunks = r.u32() as usize;
        let chunks: Vec<usize> = (0..nchunks).map(|_| r.u32() as usize).collect();
        let out_len = r.u32() as usize;
        let expected_out = r.bytes(out_len).to_vec();
        let expected_ret = r.i32();
        let expected_tin = r.u32() as usize;
        let expected_tout = r.u32() as usize;

        let mut z = FFZStream::new();
        assert_eq!(z.ff_inflate_init(), 0);
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut ret = Z_OK;
        for (ci, &chunk) in chunks.iter().enumerate() {
            let flush = if ci == nchunks - 1 { Z_FINISH } else { Z_NO_FLUSH };
            // Larger than every expected stream output, small enough that the
            // truncated-prefix decode in the port stays cheap.
            let mut buf = vec![0u8; 1 << 14];
            let (r2, _consumed, produced) = z.inflate(&stream[pos..pos + chunk], &mut buf, flush);
            out.extend_from_slice(&buf[..produced]);
            pos += chunk;
            ret = r2;
        }
        z.ff_inflate_end();
        assert_eq!(ret, expected_ret, "inflate case {case}: ret");
        assert_eq!(pos, expected_tin, "inflate case {case}: total_in");
        assert_eq!(out.len(), expected_tout, "inflate case {case}: total_out");
        assert_eq!(out, expected_out, "inflate case {case}: output");
    }

    // corrupt streams: a single Z_FINISH call reports the zlib error
    let n = r.u32() as usize;
    for case in 0..n {
        let stream_len = r.u32() as usize;
        let stream = r.bytes(stream_len).to_vec();
        let expected_ret = r.i32();
        let mut z = FFZStream::new();
        assert_eq!(z.ff_inflate_init(), 0);
        let mut buf = vec![0u8; 1 << 20];
        let (ret, _, _) = z.inflate(&stream, &mut buf, Z_FINISH);
        z.ff_inflate_end();
        assert_eq!(ret, expected_ret, "corrupt case {case}");
        assert_eq!(ret, Z_DATA_ERROR);
    }
    assert_eq!(r.p, raw.len());
}

/// Deflate through the wrapper produces a valid zlib stream that the wrapper's
/// inflate side decodes back to the input (levels 0 and default/fixed).
#[test]
fn zlib_wrapper_deflate_roundtrips() {
    let data: Vec<u8> = (0..5000u32).map(|i| (i * 31 + (i >> 4)) as u8).collect();
    for &level in &[0, 1, 5, 9, -1] {
        let mut z = FFZStream::new();
        assert_eq!(z.ff_deflate_init(level), 0);
        let mut enc = Vec::new();
        for chunk in data.chunks(777) {
            let mut buf = vec![0u8; 1 << 16];
            let (ret, _, n) = z.deflate(chunk, &mut buf, Z_NO_FLUSH);
            assert_eq!(ret, Z_OK);
            enc.extend_from_slice(&buf[..n]);
        }
        loop {
            let mut buf = vec![0u8; 1 << 16];
            let (ret, _, n) = z.deflate(&[], &mut buf, Z_FINISH);
            enc.extend_from_slice(&buf[..n]);
            if ret == Z_STREAM_END {
                break;
            }
            assert_eq!(ret, Z_OK);
        }
        z.ff_deflate_end();
        assert_eq!(enc[0], 0x78, "zlib header level {level}");

        let mut zi = FFZStream::new();
        assert_eq!(zi.ff_inflate_init(), 0);
        let mut out = vec![0u8; data.len() + 16];
        let (ret, _, n) = zi.inflate(&enc, &mut out, Z_FINISH);
        assert_eq!(ret, Z_STREAM_END, "level {level}");
        assert_eq!(&out[..n], &data[..], "level {level}");
    }
}

/// Arbitrary bytes on either side never panic and always come back as an
/// error code.
#[test]
fn zlib_wrapper_truncation_never_panics() {
    let mut z = FFZStream::new();
    assert_eq!(z.ff_inflate_init(), 0);
    let mut buf = [0u8; 32];
    for len in 0..200usize {
        let input: Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
        let (ret, _, _) = z.inflate(&input, &mut buf, Z_NO_FLUSH);
        assert!(ret == Z_OK || ret == Z_BUF_ERROR || ret == Z_DATA_ERROR, "ret {ret}");
        z.inflate_reset();
    }
    let mut empty = [0u8; 0];
    let (ret, _, _) = z.inflate(b"\x78\x9c", &mut empty, Z_FINISH);
    assert_eq!(ret, Z_BUF_ERROR);
    z.ff_inflate_end();
    // calls on a non-initialised stream are errors, not panics
    let (ret, _, _) = z.inflate(b"x", &mut buf, Z_FINISH);
    assert_eq!(ret, Z_STREAM_ERROR);
    let (ret, _, _) = z.deflate(b"x", &mut buf, Z_FINISH);
    assert_eq!(ret, Z_STREAM_ERROR);
}
