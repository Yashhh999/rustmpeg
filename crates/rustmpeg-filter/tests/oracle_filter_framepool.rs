//! Oracle differential for `libavfilter/framepool.c` (FFmpeg release/9.1).
//!
//! Upstream `libavfilter/framepool.c` is a one-line `#include
//! "libavutil/framepool.c"`, so the oracle is the verbatim
//! `libavutil/framepool.c` + `framepool.h` of release/9.1.
//!
//! # Oracle
//!
//! The expected transcript below is the exact stdout of a C harness that
//! `#include`s the verbatim release/9.1 `libavutil/framepool.c` (through the
//! public internal header) and links against the static `libavutil.a` of the
//! release/9.1 build tree at `/home/vscode/ffmpeg9` (`--disable-asm
//! --enable-static`, `CONFIG_MEMORY_POISONING 0`, `av_malloc` ALIGN 16).
//! Every line is therefore upstream behavior, not a Rust re-derivation:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavutil -DHAVE_AV_CONFIG_H ... \
//!     harness.c $FF9/libavutil/libavutil.a -lm -lpthread -latomic -lz
//! ./harness > transcript.txt
//! ```
//!
//! The harness drives `ff_frame_pool_video_reinit` /
//! `ff_frame_pool_audio_reinit` / `ff_frame_pool_get` / `ff_frame_pool_uninit`
//! over deterministic configurations: yuv420p/rgb24/gray8/nv12/yuva420p/
//! yuv420p10le/monow/monob/pal8 video, fltp/s16/u8p/s64p/flt/dblp audio,
//! alignments 1/3/16/32/64/128/256, buffer reuse and distinctness, reinit
//! no-op vs recreate, palette contents, zero-fill, error paths, uninit with
//! outstanding frames, get on a zeroed pool and video<->audio type switches.
//! The Rust port is replayed scenario-by-scenario and the full transcript
//! must match byte-for-byte.
//!
//! # Address-dependence policy
//!
//! Two observables depend on the actual heap addresses and are therefore not
//! portable across allocators:
//!
//! * `data[i] - buf[i]->data` for pool `align > 16`: the reference build's
//!   `av_malloc` returns 16-byte-aligned bases, so `FFALIGN(base, align)`
//!   depends on `base mod align`. The harness prints the sentinel `?` there
//!   (the Rust replay prints the same sentinel). For `align <= 16` the offset
//!   is always 0 and is compared. A separate Rust-only test pins the
//!   `FFALIGN(data, align)` arithmetic against the documented 64-byte base
//!   model of `rustmpeg_util::frame::AVBUFFER_BASE_ALIGN`.
//! * pool-pointer inequality across a recreate (`diff_ptr` / `ans_ptr`):
//!   whether the allocator reuses the freed pool address is glibc-specific.
//!   Only the portable no-op-reinit pointer *equality* (`same_ptr`) is
//!   compared.
//!
//! `AVERROR(EINVAL)` is `-22` (POSIX errno negated, see
//! `rustmpeg_util::error::averror`).

use std::fmt::Write as _;

use rustmpeg_filter::framepool::{
    ff_frame_pool_audio_reinit, ff_frame_pool_get, ff_frame_pool_uninit,
    ff_frame_pool_video_reinit, FFFramePool,
};
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::log::{av_log_set_level, AV_LOG_QUIET};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_MONOBLACK, AV_PIX_FMT_MONOWHITE, AV_PIX_FMT_NV12,
    AV_PIX_FMT_NONE, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUVA420P,
};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NONE,
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8P,
};

/// `AV_PIX_FMT_CUDA` (pixfmt.h) — not exported by `rustmpeg_util::pixfmt`.
const AV_PIX_FMT_CUDA: i32 = 117;

/// Exact stdout of the C harness (`harness.c`) linked against release/9.1
/// libavutil.
const FRAMEPOOL_EXPECTED: &str = include_str!("fixtures/oracle_filter_framepool.txt");

// ---------------------------------------------------------------------------
// Transcript helpers (mirror the C harness's dump_* functions).
// ---------------------------------------------------------------------------

fn dump_video_cfg(tag: &str, pool: &FFFramePool, out: &mut String) {
    let _ = write!(
        out,
        "{tag} cfg type={} w={} h={} fmt={} align={} ls={},{},{},{} pools={}{}{}{}\n",
        pool.type_,
        pool.width,
        pool.height,
        pool.format,
        pool.align,
        pool.linesize[0],
        pool.linesize[1],
        pool.linesize[2],
        pool.linesize[3],
        i32::from(pool.pools[0].is_some()),
        i32::from(pool.pools[1].is_some()),
        i32::from(pool.pools[2].is_some()),
        i32::from(pool.pools[3].is_some()),
    );
}

fn dump_audio_cfg(tag: &str, pool: &FFFramePool, out: &mut String) {
    let _ = write!(
        out,
        "{tag} cfg type={} planes={} ch={} ns={} fmt={} align={} ls0={} pools0={}\n",
        pool.type_,
        pool.planes,
        pool.channels,
        pool.nb_samples,
        pool.format,
        pool.align,
        pool.linesize[0],
        i32::from(pool.pools[0].is_some()),
    );
}

/// `off=%s` column: `-1` for an absent plane, the numeric offset when the
/// harness requested offsets, else the address-dependence sentinel `?`.
fn off_str(have: bool, offsets: bool, off: usize) -> String {
    if !have {
        "-1".to_string()
    } else if offsets {
        off.to_string()
    } else {
        "?".to_string()
    }
}

/// Count non-zero bytes over every plane the frame owns (video: buf[0..3],
/// audio: buf[0..7] + extended_buf).
fn dump_zero(tag: &str, f: &AVFrame, nplanes: usize, out: &mut String) {
    let mut nz: i64 = 0;
    let mut allzero = true;
    for i in 0..nplanes {
        let (buf, off) = if i < 8 {
            match (&f.buf[i], f.data_offset[i]) {
                (Some(b), o) => (b, o),
                (None, _) => break,
            }
        } else {
            match (
                f.extended_buf.get(i - 8),
                f.extended_data_offset.get(i - 8).copied(),
            ) {
                (Some(b), Some(o)) => (b, o),
                _ => break,
            }
        };
        let off = off.min(buf.len());
        for &byte in &buf.as_slice()[off..] {
            if byte != 0 {
                allzero = false;
                nz += 1;
            }
        }
    }
    let _ = writeln!(out, "{tag} allzero={} nz={nz}", i32::from(allzero));
}

fn dump_video_frame(tag: &str, pool: &FFFramePool, offsets: bool, out: &mut String) {
    let f = ff_frame_pool_get(pool);
    let _ = writeln!(out, "{tag} frame={}", i32::from(f.is_some()));
    let Some(f) = f else { return };
    // C: frame->extended_data == frame->data is unconditional for video.
    let _ = writeln!(out, "{tag} w={} h={} fmt={} ext=1", f.width, f.height, f.format);
    for i in 0..4 {
        let have = f.buf[i].is_some();
        let size = f.buf[i].as_ref().map_or(0, |b| b.len());
        let off = off_str(have, offsets, f.data_offset[i]);
        let _ = writeln!(
            out,
            "{tag} plane{i} ls={} have={} size={size} off={off}",
            f.linesize[i],
            i32::from(have)
        );
    }
    dump_zero(tag, &f, 4, out);
    if f.format == AV_PIX_FMT_PAL8 {
        if let Some(b) = &f.buf[1] {
            let off = f.data_offset[1];
            let d = &b.as_slice()[off..];
            let word = |o: usize| u32::from_ne_bytes(d[o..o + 4].try_into().unwrap());
            let _ = writeln!(
                out,
                "{tag} pal0={:08x} pal1={:08x} pal2={:08x} pal255={:08x}",
                word(0),
                word(4),
                word(8),
                word(255 * 4)
            );
        }
    }
}

fn dump_audio_frame(tag: &str, pool: &FFFramePool, nplanes: usize, offsets: bool, out: &mut String) {
    let f = ff_frame_pool_get(pool);
    let _ = writeln!(out, "{tag} frame={}", i32::from(f.is_some()));
    let Some(f) = f else { return };
    // C: frame->extended_data == frame->data iff planes <= AV_NUM_DATA_POINTERS
    // (otherwise extended_data is a separate av_calloc allocation).
    let ext = i32::from(f.extended_buf.is_empty());
    let _ = writeln!(
        out,
        "{tag} ns={} ch={} fmt={} ls0={} ext={ext} nbext={}",
        f.nb_samples,
        f.ch_layout.nb_channels,
        f.format,
        f.linesize[0],
        f.extended_buf.len()
    );
    for i in 0..8 {
        let have = f.buf[i].is_some();
        let size = f.buf[i].as_ref().map_or(0, |b| b.len());
        let off = off_str(have, offsets, f.data_offset[i]);
        let _ = writeln!(
            out,
            "{tag} plane{i} have={} size={size} off={off}",
            i32::from(have)
        );
    }
    for i in 0..f.extended_buf.len() {
        let size = f.extended_buf[i].len();
        let off = off_str(true, offsets, f.extended_data_offset[i]);
        let _ = writeln!(out, "{tag} ext{i} have=1 size={size} off={off}");
    }
    // C checks extended_data[i] == data[i] for i < 8; the Rust AVFrame model
    // has a single data_offset array, so that invariant is structural. Check
    // the extended arrays are consistent instead (always true here).
    let extdata = i32::from(f.extended_data_offset.len() == f.extended_buf.len());
    let _ = writeln!(out, "{tag} extdata={extdata}");
    dump_zero(tag, &f, nplanes, out);
}

// ---------------------------------------------------------------------------
// Replay of the C harness's main().
// ---------------------------------------------------------------------------

fn framepool_harness() -> String {
    // The error paths log through av_log (stderr); keep the test output clean.
    av_log_set_level(AV_LOG_QUIET);

    let mut out = String::new();
    let mut pool = FFFramePool::default();

    /* ---------------- video: yuv420p 64x48 align 16 ---------------- */
    out.push_str(&format!(
        "vinit={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    dump_video_cfg("yuv420p", &pool, &mut out);
    dump_video_frame("yuv420p", &pool, true, &mut out);

    // reuse: free a frame, the next get returns the same buffer
    {
        let a = ff_frame_pool_get(&pool).expect("frame a");
        let p0 = a.buf[0].as_ref().expect("a plane0").data_ptr();
        drop(a);
        let b = ff_frame_pool_get(&pool).expect("frame b");
        out.push_str(&format!(
            "reuse0={}\n",
            i32::from(b.buf[0].as_ref().expect("b plane0").data_ptr() == p0)
        ));
        let c = ff_frame_pool_get(&pool).expect("frame c");
        out.push_str(&format!(
            "distinct={}\n",
            i32::from(
                b.buf[0].as_ref().expect("b plane0").data_ptr()
                    != c.buf[0].as_ref().expect("c plane0").data_ptr()
            )
        ));
        drop(b);
        drop(c);
    }

    // reinit with the same FFALIGNed geometry: no-op, raw w/h updated
    out.push_str(&format!(
        "reinit_same={}\n",
        ff_frame_pool_video_reinit(&mut pool, 63, 47, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "after_same w={} h={} align={}\n",
        pool.width, pool.height, pool.align
    ));
    dump_video_frame("after_same", &pool, true, &mut out);

    // reinit with the same aligned height but different raw height
    out.push_str(&format!(
        "reinit_h={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 33, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!("after_h w={} h={}\n", pool.width, pool.height));

    // pool pointer stability across a no-op reinit
    let save = pool
        .pools[0]
        .as_ref()
        .map(|p| std::ptr::from_ref(p) as usize);
    out.push_str(&format!(
        "reinit_noop={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    let now = pool
        .pools[0]
        .as_ref()
        .map(|p| std::ptr::from_ref(p) as usize);
    out.push_str(&format!("same_ptr={}\n", i32::from(save == now)));
    out.push_str(&format!(
        "reinit_fmt={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_RGB24, 16)
    ));
    dump_video_cfg("rgb24", &pool, &mut out);
    dump_video_frame("rgb24", &pool, true, &mut out);

    /* ---------------- video: other formats ---------------- */
    out.push_str(&format!(
        "gray8={}\n",
        ff_frame_pool_video_reinit(&mut pool, 33, 17, AV_PIX_FMT_GRAY8, 16)
    ));
    dump_video_cfg("gray8", &pool, &mut out);
    dump_video_frame("gray8", &pool, true, &mut out);

    out.push_str(&format!(
        "nv12={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_NV12, 16)
    ));
    dump_video_cfg("nv12", &pool, &mut out);
    dump_video_frame("nv12", &pool, true, &mut out);

    out.push_str(&format!(
        "yuva420p={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUVA420P, 16)
    ));
    dump_video_cfg("yuva420p", &pool, &mut out);
    dump_video_frame("yuva420p", &pool, true, &mut out);

    out.push_str(&format!(
        "yuv420p10le={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P10LE, 16)
    ));
    dump_video_cfg("yuv420p10le", &pool, &mut out);
    dump_video_frame("yuv420p10le", &pool, true, &mut out);

    out.push_str(&format!(
        "monow={}\n",
        ff_frame_pool_video_reinit(&mut pool, 65, 17, AV_PIX_FMT_MONOWHITE, 16)
    ));
    dump_video_cfg("monow", &pool, &mut out);
    dump_video_frame("monow", &pool, true, &mut out);

    out.push_str(&format!(
        "monob={}\n",
        ff_frame_pool_video_reinit(&mut pool, 65, 17, AV_PIX_FMT_MONOBLACK, 16)
    ));
    dump_video_cfg("monob", &pool, &mut out);
    dump_video_frame("monob", &pool, true, &mut out);

    /* ---------------- video: alignment ---------------- */
    out.push_str(&format!(
        "align1={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 1)
    ));
    dump_video_cfg("align1", &pool, &mut out);
    dump_video_frame("align1", &pool, true, &mut out);

    out.push_str(&format!(
        "align32={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 32)
    ));
    dump_video_cfg("align32", &pool, &mut out);
    dump_video_frame("align32", &pool, false, &mut out);

    out.push_str(&format!(
        "align64={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 64)
    ));
    dump_video_cfg("align64", &pool, &mut out);
    dump_video_frame("align64", &pool, false, &mut out);

    out.push_str(&format!(
        "align128={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 128)
    ));
    dump_video_cfg("align128", &pool, &mut out);
    dump_video_frame("align128", &pool, false, &mut out);

    out.push_str(&format!(
        "align256={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 256)
    ));
    dump_video_cfg("align256", &pool, &mut out);
    dump_video_frame("align256", &pool, false, &mut out);

    // non-power-of-two alignment: FFALIGN bit arithmetic, offsets sentineled
    out.push_str(&format!(
        "align3={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 3)
    ));
    dump_video_cfg("align3", &pool, &mut out);
    dump_video_frame("align3", &pool, false, &mut out);

    /* ---------------- video: palette ---------------- */
    out.push_str(&format!(
        "pinit={}\n",
        ff_frame_pool_video_reinit(&mut pool, 32, 32, AV_PIX_FMT_PAL8, 16)
    ));
    dump_video_cfg("pal8", &pool, &mut out);
    dump_video_frame("pal8", &pool, true, &mut out);

    // palette with a large alignment: the palette is written at the aligned
    // data[1] offset, contents are address-independent
    out.push_str(&format!(
        "pinit128={}\n",
        ff_frame_pool_video_reinit(&mut pool, 32, 32, AV_PIX_FMT_PAL8, 128)
    ));
    dump_video_cfg("pal8_128", &pool, &mut out);
    dump_video_frame("pal8_128", &pool, false, &mut out);

    /* ---------------- video: error paths ---------------- */
    out.push_str(&format!(
        "bad_w0={}\n",
        ff_frame_pool_video_reinit(&mut pool, 0, 10, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_h0={}\n",
        ff_frame_pool_video_reinit(&mut pool, 10, 0, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_wneg={}\n",
        ff_frame_pool_video_reinit(&mut pool, -1, 10, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_hneg={}\n",
        ff_frame_pool_video_reinit(&mut pool, 10, -1, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_big={}\n",
        ff_frame_pool_video_reinit(&mut pool, 100000, 100000, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_max={}\n",
        ff_frame_pool_video_reinit(&mut pool, 2147483647, 1, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_16k={}\n",
        ff_frame_pool_video_reinit(&mut pool, 16384, 16384, AV_PIX_FMT_YUV420P, 16)
    ));
    out.push_str(&format!(
        "bad_fmt_none={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_NONE, 16)
    ));
    out.push_str(&format!(
        "bad_fmt={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, 99999, 16)
    ));
    out.push_str(&format!(
        "bad_hwaccel={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_CUDA, 16)
    ));
    // pool is now zeroed by the failed init
    dump_video_cfg("after_bad", &pool, &mut out);
    // a valid reinit after the failure works
    out.push_str(&format!(
        "after_bad_ok={}\n",
        ff_frame_pool_video_reinit(&mut pool, 16, 16, AV_PIX_FMT_GRAY8, 16)
    ));
    dump_video_cfg("after_bad_ok", &pool, &mut out);
    // 16000x16000 passes the size check (pool structs only, no frame get)
    out.push_str(&format!(
        "big_ok={}\n",
        ff_frame_pool_video_reinit(&mut pool, 16000, 16000, AV_PIX_FMT_YUV420P, 16)
    ));
    dump_video_cfg("big_ok", &pool, &mut out);
    ff_frame_pool_uninit(&mut pool);

    /* ---------------- video: uninit semantics ---------------- */
    out.push_str(&format!(
        "u1={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    let fa = ff_frame_pool_get(&pool).expect("outstanding video frame");
    out.push_str("outstanding=1\n");
    ff_frame_pool_uninit(&mut pool);
    // the frame outlives the pool: its buffer is still valid
    let b0 = fa.buf[0].as_ref().expect("outstanding plane0");
    let out_byte = b0.as_slice()[fa.data_offset[0]];
    out.push_str(&format!(
        "out_size={} out_byte={out_byte} out_w={} out_h={}\n",
        b0.len(),
        fa.width,
        fa.height
    ));
    drop(fa);
    dump_video_cfg("after_uninit", &pool, &mut out);
    // get on a zeroed pool: type 0 == VIDEO, format 0, no pools
    dump_video_frame("zero_pool", &pool, true, &mut out);

    /* ---------------- audio ---------------- */
    out.push_str(&format!(
        "ainit={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 10, 64, AV_SAMPLE_FMT_FLTP, 16)
    ));
    dump_audio_cfg("afltp10", &pool, &mut out);
    dump_audio_frame("afltp10", &pool, 10, true, &mut out);

    out.push_str(&format!(
        "ainit2={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16, 16)
    ));
    dump_audio_cfg("as16", &pool, &mut out);
    dump_audio_frame("as16", &pool, 1, true, &mut out);

    out.push_str(&format!(
        "ainit3={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 1, 100, AV_SAMPLE_FMT_U8P, 16)
    ));
    dump_audio_cfg("au8p", &pool, &mut out);
    dump_audio_frame("au8p", &pool, 1, true, &mut out);

    out.push_str(&format!(
        "ainit4={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 8, 32, AV_SAMPLE_FMT_S64P, 16)
    ));
    dump_audio_cfg("as64p8", &pool, &mut out);
    dump_audio_frame("as64p8", &pool, 8, true, &mut out);

    out.push_str(&format!(
        "ainit5={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 9, 32, AV_SAMPLE_FMT_S64P, 16)
    ));
    dump_audio_cfg("as64p9", &pool, &mut out);
    dump_audio_frame("as64p9", &pool, 9, true, &mut out);

    out.push_str(&format!(
        "ainit6={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 6, 32, AV_SAMPLE_FMT_FLT, 16)
    ));
    dump_audio_cfg("aflt6", &pool, &mut out);
    dump_audio_frame("aflt6", &pool, 1, true, &mut out);

    out.push_str(&format!(
        "ainit7={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 3, 7, AV_SAMPLE_FMT_DBLP, 16)
    ));
    dump_audio_cfg("adblp3", &pool, &mut out);
    dump_audio_frame("adblp3", &pool, 3, true, &mut out);

    /* audio alignment */
    out.push_str(&format!(
        "aalign1={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16P, 1)
    ));
    dump_audio_cfg("aalign1", &pool, &mut out);
    dump_audio_frame("aalign1", &pool, 2, true, &mut out);

    out.push_str(&format!(
        "aalign32={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16P, 32)
    ));
    dump_audio_cfg("aalign32", &pool, &mut out);
    dump_audio_frame("aalign32", &pool, 2, false, &mut out);

    out.push_str(&format!(
        "aalign128={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16P, 128)
    ));
    dump_audio_cfg("aalign128", &pool, &mut out);
    dump_audio_frame("aalign128", &pool, 2, false, &mut out);

    /* audio reinit: same config is a no-op; same linesize but different
     * nb_samples is NOT (exact-match rule) */
    out.push_str(&format!(
        "areinit_same={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16P, 128)
    ));
    out.push_str(&format!(
        "areinit_ns={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 101, AV_SAMPLE_FMT_S16P, 128)
    ));
    dump_audio_cfg("ans101", &pool, &mut out);

    /* audio error paths */
    out.push_str(&format!(
        "abad_fmt={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_NONE, 16)
    ));
    out.push_str(&format!(
        "abad_ch0={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 0, 100, AV_SAMPLE_FMT_S16, 16)
    ));
    out.push_str(&format!(
        "abad_ns0={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 0, AV_SAMPLE_FMT_S16, 16)
    ));
    out.push_str(&format!(
        "abad_chneg={}\n",
        ff_frame_pool_audio_reinit(&mut pool, -1, 100, AV_SAMPLE_FMT_S16, 16)
    ));
    out.push_str(&format!(
        "abad_nsneg={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, -1, AV_SAMPLE_FMT_S16, 16)
    ));
    dump_audio_cfg("after_abad", &pool, &mut out);

    /* audio frame outliving the pool */
    out.push_str(&format!(
        "au1={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 4, 16, AV_SAMPLE_FMT_S16P, 16)
    ));
    let fa = ff_frame_pool_get(&pool).expect("outstanding audio frame");
    out.push_str("aoutstanding=1\n");
    ff_frame_pool_uninit(&mut pool);
    let b0 = fa.buf[0].as_ref().expect("outstanding audio plane0");
    let out_byte = b0.as_slice()[fa.data_offset[0]];
    out.push_str(&format!(
        "aout_ns={} aout_ch={} aout_ls={} aout_byte={out_byte}\n",
        fa.nb_samples,
        fa.ch_layout.nb_channels,
        fa.linesize[0]
    ));
    drop(fa);

    /* video <-> audio type switches */
    out.push_str(&format!(
        "to_video={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    dump_video_cfg("to_video", &pool, &mut out);
    out.push_str(&format!(
        "to_audio={}\n",
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16, 16)
    ));
    dump_audio_cfg("to_audio", &pool, &mut out);
    out.push_str(&format!(
        "to_video2={}\n",
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 16)
    ));
    dump_video_cfg("to_video2", &pool, &mut out);
    ff_frame_pool_uninit(&mut pool);

    out.push_str("end\n");
    out
}

#[test]
fn framepool_matches_c_harness() {
    assert_eq!(framepool_harness(), FRAMEPOOL_EXPECTED);
}

/// The C model assumes `av_malloc` returns a [`rustmpeg_util::frame::AVBUFFER_BASE_ALIGN`]
/// (64)-byte-aligned base. For pool `align > 16` the reference build's actual
/// 16-byte base makes the C offset heap-address dependent (sentineled in the
/// transcript); this test pins the `FFALIGN(data, align) - base` arithmetic
/// of the Rust model, including the exact non-power-of-two `FFALIGN` bit
/// formula.
#[test]
fn framepool_alignment_offsets_follow_the_64byte_base_model() {
    let mut pool = FFFramePool::default();

    // align 128: FFALIGN(64, 128) - 64 = 64.
    assert_eq!(
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 128),
        0
    );
    assert_eq!(pool.linesize, [128, 128, 128, 0]);
    let f = ff_frame_pool_get(&pool).expect("frame");
    assert_eq!(f.data_offset, [64, 64, 64, 0, 0, 0, 0, 0]);
    assert_eq!(f.buf[0].as_ref().expect("plane0").len(), 128 * 128 + 128);
    drop(f);
    ff_frame_pool_uninit(&mut pool);

    // align 32 / 64: the 64-byte base is already aligned -> offset 0.
    for align in [32, 64] {
        assert_eq!(
            ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, align),
            0
        );
        let f = ff_frame_pool_get(&pool).expect("frame");
        assert_eq!(f.data_offset[0], 0, "align {align}");
        drop(f);
        ff_frame_pool_uninit(&mut pool);
    }

    // align 256: FFALIGN(64, 256) - 64 = 192.
    assert_eq!(
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 256),
        0
    );
    let f = ff_frame_pool_get(&pool).expect("frame");
    assert_eq!(f.data_offset[0], 192);
    drop(f);
    ff_frame_pool_uninit(&mut pool);

    // align 3 (non-power-of-two): exact C FFALIGN(64, 3) = 64 -> offset 0
    // (a division-based ceil would give 2).
    assert_eq!(
        ff_frame_pool_video_reinit(&mut pool, 64, 48, AV_PIX_FMT_YUV420P, 3),
        0
    );
    let f = ff_frame_pool_get(&pool).expect("frame");
    assert_eq!(f.data_offset[0], 0);
    drop(f);
    ff_frame_pool_uninit(&mut pool);

    // audio: align 128 -> offset 64; align 1 -> offset 0.
    assert_eq!(
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16P, 128),
        0
    );
    let f = ff_frame_pool_get(&pool).expect("audio frame");
    assert_eq!(f.data_offset[0], 64);
    drop(f);
    ff_frame_pool_uninit(&mut pool);
    assert_eq!(
        ff_frame_pool_audio_reinit(&mut pool, 2, 100, AV_SAMPLE_FMT_S16P, 1),
        0
    );
    let f = ff_frame_pool_get(&pool).expect("audio frame");
    assert_eq!(f.data_offset[0], 0);
    drop(f);
    ff_frame_pool_uninit(&mut pool);
}
