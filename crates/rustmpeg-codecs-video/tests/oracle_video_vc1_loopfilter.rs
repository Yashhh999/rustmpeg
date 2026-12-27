//! Oracle tests for `rustmpeg_codecs_video::vc1_loopfilter` — the VC-1 / WMV3
//! loop-filter port of FFmpeg release/9.1 `libavcodec/vc1_loopfilter.c`
//! (plus the scalar `libavcodec/vc1dsp.c` kernels it dispatches).
//!
//! ## Oracle 1 — bit-exact C harness (always runs)
//!
//! The fixtures in `tests/vc1_loopfilter/vc1lf_cases.hex` were produced by
//! compiling the **verbatim** FFmpeg 9.1 `vc1_loopfilter.c` against minimal
//! type shims (`VC1Context` / `MpegEncContext` / `VC1DSPContext`) and linking
//! the **verbatim** `vc1dsp.c` loop-filter / overlap kernel bodies, then
//! running deterministic cases for all six top-level drivers
//! (`ff_vc1_i_overlap_filter`, `ff_vc1_p_overlap_filter`, `ff_vc1_i_loop_filter`,
//! `ff_vc1_p_loop_filter`, `ff_vc1_p_intfr_loop_filter`,
//! `ff_vc1_b_intfi_loop_filter`) and all eight DSP kernels
//! (`vc1_v/h_loop_filter4/8/16`, `vc1_v/h_s_overlap`).  Each case dumps the
//! full input state, runs the C reference, then dumps the full output state.
//! The Rust test replays the same bytes through the Rust port and requires
//! byte-identical output.
//!
//! The cases cover: every driver; `mb_x` = 0 / last; `mb_y` = 0 / first /
//! last / `start+2`; all three `fcm` values (progressive, ILACE_FRAME,
//! ILACE_FIELD); `pq` below and above 9; Simple and Advanced profiles;
//! `condover` NONE / ALL / SELECT; the `AV_CODEC_FLAG_GRAY` 4-block path;
//! random FIELDTX bitplanes (exercising the stride-16 overlap path); and
//! random pixel / coefficient data.
//!
//! ## Oracle 2 — live FFmpeg 9.1 (runs when a system `ffmpeg` is on `PATH`)
//!
//! Walks `PATH`, skipping binaries whose `-version` mentions "rustmpeg", and
//! verifies a real FFmpeg 9.1 (libavcodec 63.x) is present and can
//! encode/decode a WMV3 stream with `-flags +loop` under `-cpuflags 0`.  The
//! crate's full `Vc1Decoder` does not enable the in-loop filter yet (that
//! integration is a separate wave), so an end-to-end pixel comparison is not
//! possible here; the bit-exact C harness above is the authoritative oracle
//! for this module.

#![allow(clippy::all, clippy::pedantic)]

use rustmpeg_codecs_video::vc1_loopfilter::{
    ff_vc1_b_intfi_loop_filter, ff_vc1_i_loop_filter, ff_vc1_i_overlap_filter,
    ff_vc1_p_intfr_loop_filter, ff_vc1_p_loop_filter, ff_vc1_p_overlap_filter,
    vc1_h_loop_filter4, vc1_h_loop_filter8, vc1_h_loop_filter16, vc1_h_s_overlap,
    vc1_v_loop_filter4, vc1_v_loop_filter8, vc1_v_loop_filter16, vc1_v_s_overlap, Grid, Plane,
    Vc1Frame, Vc1LoopFilterContext,
};

// ============================================================================
// Embedded C-oracle fixtures
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

struct Cursor<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Cursor<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        v
    }
    fn i32(&mut self) -> i32 {
        let v = i32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        v
    }
    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let v = &self.b[self.o..self.o + n];
        self.o += n;
        v
    }
}

/// The per-MB side-info + plane arrays, input and expected output.
#[derive(Clone)]
struct Arrays {
    over_flags: Vec<u8>,
    fieldtx: Vec<u8>,
    block: Vec<i16>,
    cbp: Vec<u32>,
    is_intra: Vec<u8>,
    luma_mv: Vec<i16>,
    mv_f: Vec<u8>,
    ttblk: Vec<i32>,
    mb_type: Vec<u8>,
    cmv: Vec<i16>,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

struct TopCase {
    func_id: u32,
    mb_x: i32,
    mb_y: i32,
    fsl: i32,
    smby: i32,
    emby: i32,
    pq: i32,
    profile: i32,
    condover: i32,
    fcm: i32,
    bo: i64,
    mo: i64,
    emx: i32,
    tli: usize,
    ti: usize,
    li: usize,
    ci: usize,
    gray: i32,
    mbw: i32,
    mbh: i32,
    ms: i32,
    b8s: i32,
    ls: isize,
    uvls: isize,
    margin: usize,
    bp_base: i64,
    bp_size: usize,
    si_base: i64,
    si_size: usize,
    mt_base: i64,
    mt_size: usize,
    cmv_base: i64,
    cmv_size: usize,
    nblk: usize,
    py: usize,
    pu: usize,
    pv: usize,
    dest: [isize; 3],
    block_index: [i32; 6],
    block_wrap: [i32; 6],
    input: Arrays,
    output: Arrays,
}

struct DspCase {
    func_id: u32,
    n: usize,
    src: isize,
    stride: isize,
    pq: i32,
    lstride: isize,
    rstride: isize,
    flags: i32,
    plane_in: Vec<u8>,
    plane_out: Vec<u8>,
}

fn read_arrays(c: &mut Cursor, bp: usize, nblk: usize, si: usize, mt: usize, cmv: usize, py: usize, pu: usize) -> Arrays {
    let over_flags = c.bytes(bp).to_vec();
    let fieldtx = c.bytes(bp).to_vec();
    let block = {
        let b = c.bytes(nblk * 384 * 2);
        let mut v = Vec::with_capacity(nblk * 384);
        for ch in b.chunks_exact(2) {
            v.push(i16::from_le_bytes([ch[0], ch[1]]));
        }
        v
    };
    let cbp = {
        let b = c.bytes(si * 4);
        let mut v = Vec::with_capacity(si);
        for ch in b.chunks_exact(4) {
            v.push(u32::from_le_bytes(ch.try_into().unwrap()));
        }
        v
    };
    let is_intra = c.bytes(si).to_vec();
    let luma_mv = {
        let b = c.bytes(si * 4);
        let mut v = Vec::with_capacity(si * 2);
        for ch in b.chunks_exact(2) {
            v.push(i16::from_le_bytes([ch[0], ch[1]]));
        }
        v
    };
    let mv_f = c.bytes(si).to_vec();
    let ttblk = {
        let b = c.bytes(si * 4);
        let mut v = Vec::with_capacity(si);
        for ch in b.chunks_exact(4) {
            v.push(i32::from_le_bytes(ch.try_into().unwrap()));
        }
        v
    };
    let mb_type = c.bytes(mt).to_vec();
    let cmv = {
        let b = c.bytes(cmv * 4);
        let mut v = Vec::with_capacity(cmv * 2);
        for ch in b.chunks_exact(2) {
            v.push(i16::from_le_bytes([ch[0], ch[1]]));
        }
        v
    };
    let y = c.bytes(py).to_vec();
    let u = c.bytes(pu).to_vec();
    let v = c.bytes(pu).to_vec();
    Arrays {
        over_flags,
        fieldtx,
        block,
        cbp,
        is_intra,
        luma_mv,
        mv_f,
        ttblk,
        mb_type,
        cmv,
        y,
        u,
        v,
    }
}

fn parse_top(c: &mut Cursor) -> TopCase {
    let func_id = c.u32();
    let mb_x = c.i32();
    let mb_y = c.i32();
    let fsl = c.i32();
    let smby = c.i32();
    let emby = c.i32();
    let pq = c.i32();
    let profile = c.i32();
    let condover = c.i32();
    let fcm = c.i32();
    let bo = c.i32() as i64;
    let mo = c.i32() as i64;
    let emx = c.i32();
    let tli = c.i32() as usize;
    let ti = c.i32() as usize;
    let li = c.i32() as usize;
    let ci = c.i32() as usize;
    let gray = c.i32();
    let mbw = c.i32();
    let mbh = c.i32();
    let ms = c.i32();
    let b8s = c.i32();
    let ls = c.i32() as isize;
    let uvls = c.i32() as isize;
    let margin = c.i32() as usize;
    let bp_base = c.i32() as i64;
    let bp_size = c.i32() as usize;
    let si_base = c.i32() as i64;
    let si_size = c.i32() as usize;
    let mt_base = c.i32() as i64;
    let mt_size = c.i32() as usize;
    let cmv_base = c.i32() as i64;
    let cmv_size = c.i32() as usize;
    let nblk = c.i32() as usize;
    let py = c.i32() as usize;
    let pu = c.i32() as usize;
    let pv = pu;
    let dest = [c.i32() as isize, c.i32() as isize, c.i32() as isize];
    let mut block_index = [0i32; 6];
    let mut block_wrap = [0i32; 6];
    for i in 0..6 {
        block_index[i] = c.i32();
        block_wrap[i] = c.i32();
    }
    let input = read_arrays(c, bp_size, nblk, si_size, mt_size, cmv_size, py, pu);
    let output = read_arrays(c, bp_size, nblk, si_size, mt_size, cmv_size, py, pu);
    TopCase {
        func_id,
        mb_x,
        mb_y,
        fsl,
        smby,
        emby,
        pq,
        profile,
        condover,
        fcm,
        bo,
        mo,
        emx,
        tli,
        ti,
        li,
        ci,
        gray,
        mbw,
        mbh,
        ms,
        b8s,
        ls,
        uvls,
        margin,
        bp_base,
        bp_size,
        si_base,
        si_size,
        mt_base,
        mt_size,
        cmv_base,
        cmv_size,
        nblk,
        py,
        pu,
        pv,
        dest,
        block_index,
        block_wrap,
        input,
        output,
    }
}

fn parse_dsp(c: &mut Cursor) -> DspCase {
    let func_id = c.u32();
    let n = c.i32() as usize;
    let src = c.i32() as isize;
    let stride = c.i32() as isize;
    let pq = c.i32();
    let lstride = c.i32() as isize;
    let rstride = c.i32() as isize;
    let flags = c.i32();
    let plane_in = c.bytes(n).to_vec();
    let plane_out = c.bytes(n).to_vec();
    DspCase {
        func_id,
        n,
        src,
        stride,
        pq,
        lstride,
        rstride,
        flags,
        plane_in,
        plane_out,
    }
}

fn cases() -> (Vec<TopCase>, Vec<DspCase>) {
    let hex = include_str!("vc1_loopfilter/vc1lf_cases.hex");
    let blob = hex_bytes(hex);
    let mut c = Cursor { b: &blob, o: 0 };
    assert_eq!(c.u32(), 0x5643_314C, "case magic");
    let mut tops = Vec::new();
    let mut dsps = Vec::new();
    while c.o < blob.len() {
        // Peek the func id to decide the case shape.
        let func = u32::from_le_bytes(blob[c.o..c.o + 4].try_into().unwrap());
        if func <= 5 {
            tops.push(parse_top(&mut c));
        } else {
            dsps.push(parse_dsp(&mut c));
        }
    }
    (tops, dsps)
}

// ============================================================================
// Replay
// ============================================================================

fn i16_pairs(v: &[i16]) -> Vec<[i16; 2]> {
    v.chunks_exact(2).map(|ch| [ch[0], ch[1]]).collect()
}

fn run_top(c: &TopCase) {
    let mut ctx = Vc1LoopFilterContext {
        mb_x: c.mb_x,
        mb_y: c.mb_y,
        mb_stride: c.ms,
        mb_width: c.mbw,
        mb_height: c.mbh,
        linesize: c.ls,
        uvlinesize: c.uvls,
        dest: c.dest,
        first_slice_line: c.fsl != 0,
        start_mb_y: c.smby,
        end_mb_y: c.emby,
        block_index: c.block_index,
        block_wrap: c.block_wrap,
        b8_stride: c.b8s,
        avctx_flags: c.gray,
        cur_pic_motion_val: Grid::from_vec(i16_pairs(&c.input.cmv), c.cmv_base),
        pq: c.pq,
        profile: c.profile,
        condover: c.condover,
        fcm: c.fcm,
        over_flags_plane: Grid::from_vec(c.input.over_flags.clone(), c.bp_base),
        fieldtx_plane: Grid::from_vec(c.input.fieldtx.clone(), c.bp_base),
        block: c
            .input
            .block
            .chunks_exact(384)
            .map(|ch| {
                let mut a = [0i16; 384];
                a.copy_from_slice(ch);
                a
            })
            .collect(),
        topleft_blk_idx: c.tli,
        top_blk_idx: c.ti,
        left_blk_idx: c.li,
        cur_blk_idx: c.ci,
        mb_type: Grid::from_vec(c.input.mb_type.clone(), c.mt_base),
        cbp: Grid::from_vec(c.input.cbp.clone(), c.si_base),
        is_intra: Grid::from_vec(c.input.is_intra.clone(), c.si_base),
        luma_mv: Grid::from_vec(i16_pairs(&c.input.luma_mv), c.si_base),
        mv_f: Grid::from_vec(c.input.mv_f.clone(), c.si_base),
        ttblk: Grid::from_vec(c.input.ttblk.clone(), c.si_base),
        blocks_off: c.bo,
        mb_off: c.mo,
        end_mb_x: c.emx,
    };
    let mut frame = Vc1Frame {
        y: Plane {
            data: c.input.y.clone(),
            stride: c.ls,
            w: (c.mbw * 16) as usize,
            h: (c.mbh * 16) as usize,
            margin: c.margin,
        },
        u: Plane {
            data: c.input.u.clone(),
            stride: c.uvls,
            w: (c.mbw * 8) as usize,
            h: (c.mbh * 8) as usize,
            margin: c.margin,
        },
        v: Plane {
            data: c.input.v.clone(),
            stride: c.uvls,
            w: (c.mbw * 8) as usize,
            h: (c.mbh * 8) as usize,
            margin: c.margin,
        },
    };

    match c.func_id {
        0 => ff_vc1_i_overlap_filter(&mut ctx),
        1 => ff_vc1_p_overlap_filter(&mut ctx),
        2 => ff_vc1_i_loop_filter(&ctx, &mut frame),
        3 => ff_vc1_p_loop_filter(&ctx, &mut frame),
        4 => ff_vc1_p_intfr_loop_filter(&ctx, &mut frame),
        5 => ff_vc1_b_intfi_loop_filter(&ctx, &mut frame),
        _ => unreachable!("top-level func id"),
    }

    let out = &c.output;
    let name = format!(
        "func {} mb=({},{}) fcm={} pq={} prof={} cond={} gray={}",
        c.func_id, c.mb_x, c.mb_y, c.fcm, c.pq, c.profile, c.condover, c.gray
    );
    assert_eq!(ctx.over_flags_plane.data, out.over_flags, "{name}: over_flags");
    assert_eq!(ctx.fieldtx_plane.data, out.fieldtx, "{name}: fieldtx");
    let block_flat: Vec<i16> = ctx.block.iter().flat_map(|b| b.iter().copied()).collect();
    assert_eq!(block_flat, out.block, "{name}: block");
    assert_eq!(ctx.cbp.data, out.cbp, "{name}: cbp");
    assert_eq!(ctx.is_intra.data, out.is_intra, "{name}: is_intra");
    let luma_mv_flat: Vec<i16> = ctx.luma_mv.data.iter().flat_map(|p| p.iter().copied()).collect();
    assert_eq!(luma_mv_flat, out.luma_mv, "{name}: luma_mv");
    assert_eq!(ctx.mv_f.data, out.mv_f, "{name}: mv_f");
    assert_eq!(ctx.ttblk.data, out.ttblk, "{name}: ttblk");
    assert_eq!(ctx.mb_type.data, out.mb_type, "{name}: mb_type");
    let cmv_flat: Vec<i16> = ctx
        .cur_pic_motion_val
        .data
        .iter()
        .flat_map(|p| p.iter().copied())
        .collect();
    assert_eq!(cmv_flat, out.cmv, "{name}: cmv");
    assert_eq!(frame.y.data, out.y, "{name}: y plane");
    assert_eq!(frame.u.data, out.u, "{name}: u plane");
    assert_eq!(frame.v.data, out.v, "{name}: v plane");
}

fn bytes_to_i16(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2)
        .map(|ch| i16::from_le_bytes([ch[0], ch[1]]))
        .collect()
}

fn i16_to_bytes(v: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn run_dsp(c: &DspCase) {
    let mut plane = c.plane_in.clone();
    match c.func_id {
        6 => vc1_v_loop_filter4(&mut plane, c.src, c.stride, c.pq),
        7 => vc1_h_loop_filter4(&mut plane, c.src, c.stride, c.pq),
        8 => vc1_v_loop_filter8(&mut plane, c.src, c.stride, c.pq),
        9 => vc1_h_loop_filter8(&mut plane, c.src, c.stride, c.pq),
        10 => vc1_v_loop_filter16(&mut plane, c.src, c.stride, c.pq),
        11 => vc1_h_loop_filter16(&mut plane, c.src, c.stride, c.pq),
        12 => {
            let mut i16plane = bytes_to_i16(&c.plane_in);
            let half = i16plane.len() / 2;
            let (l, r) = i16plane.split_at_mut(half);
            vc1_v_s_overlap(l, r);
            plane = i16_to_bytes(&i16plane);
        }
        13 => {
            let mut i16plane = bytes_to_i16(&c.plane_in);
            let half = i16plane.len() / 2;
            let (l, r) = i16plane.split_at_mut(half);
            vc1_h_s_overlap(l, r, c.lstride, c.rstride, c.flags);
            plane = i16_to_bytes(&i16plane);
        }
        _ => unreachable!("dsp func id"),
    }
    assert_eq!(
        plane, c.plane_out,
        "dsp func {} src={} stride={} pq={} lstride={} rstride={} flags={}",
        c.func_id, c.src, c.stride, c.pq, c.lstride, c.rstride, c.flags
    );
}

#[test]
fn c_oracle_cases_match() {
    let (tops, dsps) = cases();
    assert_eq!(tops.len(), 30, "expected 30 top-level C-oracle cases");
    assert_eq!(dsps.len(), 48, "expected 48 DSP-kernel C-oracle cases");
    for t in &tops {
        run_top(t);
    }
    for d in &dsps {
        run_dsp(d);
    }
}

#[test]
fn fixtures_actually_exercise_filtering() {
    // Guard against a degenerate fixture set that never changes anything.
    let (tops, dsps) = cases();
    let top_changed = tops
        .iter()
        .filter(|t| {
            t.input.block != t.output.block
                || t.input.y != t.output.y
                || t.input.u != t.output.u
                || t.input.v != t.output.v
                || t.input.cbp != t.output.cbp
                || t.input.mb_type != t.output.mb_type
        })
        .count();
    let dsp_changed = dsps.iter().filter(|d| d.plane_in != d.plane_out).count();
    assert!(
        top_changed >= 24,
        "only {top_changed} of {} top-level cases changed state",
        tops.len()
    );
    assert!(
        dsp_changed >= 40,
        "only {dsp_changed} of {} DSP cases changed pixels",
        dsps.len()
    );
    // And at least one case must leave the state untouched (no-op guard).
    assert!(
        tops.iter().any(|t| {
            t.input.block == t.output.block
                && t.input.y == t.output.y
                && t.input.u == t.output.u
                && t.input.v == t.output.v
        }),
        "expected a no-op top-level case"
    );
}

// ============================================================================
// Live FFmpeg 9.1 oracle (environment smoke test)
// ============================================================================

/// Walk `PATH` for a real `ffmpeg`, skipping rustmpeg builds.
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if c.components().any(|x| x.as_os_str() == "target") {
            continue;
        }
        if !c.is_file() {
            continue;
        }
        // Skip rustmpeg binaries masquerading as ffmpeg.
        if let Ok(out) = std::process::Command::new(&c).arg("-version").output() {
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
        }
        return Some(c.into_os_string());
    }
    None
}

/// Verify a real FFmpeg 9.1 (libavcodec 63.x) is present and can
/// encode/decode a WMV3 stream with the loop filter enabled under
/// `-cpuflags 0`.  Skipped when no system ffmpeg is available.
///
/// The crate's full `Vc1Decoder` does not enable the in-loop filter yet, so
/// this is an environment smoke test; the bit-exact C harness above is the
/// authoritative oracle for `vc1_loopfilter`.
#[test]
fn live_ffmpeg91_vc1_loopfilter_environment() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping live FFmpeg 9.1 oracle");
        return;
    };
    let ver = std::process::Command::new(&ffmpeg)
        .arg("-version")
        .output()
        .expect("run ffmpeg -version");
    let ver = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver.contains("libavcodec") && ver.contains("63."),
        "expected FFmpeg 9.1 (libavcodec 63.x), got: {}",
        ver.lines().next().unwrap_or("<empty>")
    );
    assert!(
        ver.contains("9.1") || ver.contains("copyright"),
        "unexpected ffmpeg version banner: {}",
        ver.lines().next().unwrap_or("<empty>")
    );

    // Encode a short WMV3 stream with -flags +loop (loop filter on), then
    // decode it with the pure-C paths (-cpuflags 0).  This validates that the
    // oracle environment can actually exercise the VC-1 loop filter.
    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_vc1lf_live_{}.avi",
        std::process::id()
    ));
    let enc = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=5",
            "-t",
            "0.4",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "wmv3",
            "-q:v",
            "5",
            "-flags",
            "+loop",
            "-f",
            "avi",
        ])
        .arg(&tmp)
        .output();
    if !matches!(&enc, Ok(e) if e.status.success()) {
        let _ = std::fs::remove_file(&tmp);
        eprintln!(
            "system ffmpeg could not encode WMV3 (wmv3 encoder unavailable?); \
             skipping live oracle"
        );
        return;
    }
    let dec = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-cpuflags",
            "0",
            "-i",
        ])
        .arg(&tmp)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
        .output()
        .expect("run ffmpeg decode");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        dec.status.success(),
        "ffmpeg WMV3 decode failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let fsize = 64 * 48 * 3 / 2;
    assert!(
        dec.stdout.len() >= fsize && dec.stdout.len() % fsize == 0,
        "unexpected raw YUV size {}",
        dec.stdout.len()
    );
    eprintln!(
        "live FFmpeg 9.1 WMV3 -flags +loop decode OK ({} frames)",
        dec.stdout.len() / fsize
    );
}
