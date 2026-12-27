//! Oracle tests for `libavcodec/h264_refs.c` (FFmpeg release/9.1).
//!
//! The C oracle is the *real upstream C code*: `h264_refs.c` compiled with
//! gcc 15.2.0 (MSYS2 ucrt64, `-O2 -fwrapv`) against faithful stub headers
//! (`avcodec.h`, `h264dec.h`, `h264_parse.h`, `h264_ps.h`, `h2645_parse.h`,
//! `golomb.h`, `get_bits.h`, `mpegutils.h`, `libavutil/*`) that reproduce the
//! exact struct layouts and the checked-bitstream / Exp-Golomb semantics.
//! Its deterministic transcript (stdout) and `av_log` messages (stderr) are
//! embedded below as hex fixtures.
//!
//! The Rust driver reproduces the same scenarios with the ported types and
//! must produce byte-identical output (CRLF line endings, same order).
//!
//! # Pointer canonicalization
//!
//! The C `print_short_term` / `print_long_term` / `find_short` debug paths
//! print raw pointers (`%p`). The C oracle's `av_log` stub canonicalizes
//! every `%p` to the literal token `PTR`; the Rust log callback canonicalizes
//! every `0x<hex>` token the same way, so the fixtures are address-free.
//!
//! # Live CLI oracle
//!
//! When a system `ffmpeg` / `ffprobe` is on `PATH` (candidates whose
//! `-version` mentions "rustmpeg" are skipped, `ORACLE_FFMPEG` /
//! `ORACLE_FFPROBE` override), a decode of an embedded I/P/B H.264 stream
//! cross-checks the reference-management surface (`has_b_frames`, `refs`,
//! frame types / display order). The byte-exact `h264_refs` logic itself is
//! validated by the compiled-C fixtures above.

// Literal C-style index loops / casts, mirroring the oracle harness.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_arguments)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codecs_video::h264_refs::{
    add_sorted, build_def_list, find_short, ff_h264_build_ref_list,
    ff_h264_decode_ref_pic_list_reordering, ff_h264_decode_ref_pic_marking,
    ff_h264_execute_ref_pic_marking, ff_h264_remove_all_refs,
    generate_sliding_window_mmcos, mismatches_ref, pic_num_extract, ref_from_h264pic,
    remove_long, remove_short, split_field_copy, unreference_pic, H2645Nal, H264Context,
    H264Picture, H264Ref, H264SliceContext, Mmco, Pps, Sps, AV_PICTURE_TYPE_B,
    AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, H264_MAX_MMCO_COUNT, H264_NAL_IDR_SLICE,
    MMCO_END, MMCO_LONG, MMCO_LONG2UNUSED, MMCO_RESET, MMCO_SET_MAX_LONG,
    MMCO_SHORT2LONG, MMCO_SHORT2UNUSED, PICT_BOTTOM_FIELD, PICT_FRAME, PICT_TOP_FIELD,
};
use rustmpeg_util::frame::{picture_type, AVBuffer, AVFrame};
use rustmpeg_util::log::{
    av_log_get_level, av_log_set_callback, av_log_set_level, AVLogCallback, AV_LOG_DEBUG,
};
use rustmpeg_util::opt::OptObject;

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

/// stdout of the C oracle harness (CRLF).
const C_ORACLE_STDOUT_HEX: &str = include_str!("h264_refs_oracle_stdout.hex");
/// stderr (av_log messages) of the C oracle harness (CRLF).
const C_ORACLE_STDERR_HEX: &str = include_str!("h264_refs_oracle_stderr.hex");

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Empty bit reader (C `memset(sl, 0, ...)` contexts that never read bits).
fn empty_gb() -> GetBitContext<'static> {
    static EMPTY: [u8; 0] = [];
    GetBitContext::init_get_bits(&EMPTY)
}

// ---------------------------------------------------------------------------
// av_log capture (global callback -> global buffer; tests serialize on LOG_LOCK)
// ---------------------------------------------------------------------------

static LOG_BUF: Mutex<String> = Mutex::new(String::new());
static LOG_LOCK: Mutex<()> = Mutex::new(());

/// Replace every `0x<hex>` token (Rust `{:p}` formatting) with `PTR`,
/// mirroring the C oracle's `%p` canonicalization.
fn canonicalize_pointers(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'0' && i + 1 < b.len() && b[i + 1] == b'x' {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            if j > i + 2 {
                out.push_str("PTR");
                i = j;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

fn log_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    if level > av_log_get_level() {
        return;
    }
    LOG_BUF
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_str(&canonicalize_pointers(msg));
}

fn capture_logs() {
    *LOG_BUF.lock().unwrap_or_else(|e| e.into_inner()) = String::new();
    av_log_set_callback(Some(log_callback as AVLogCallback));
    av_log_set_level(AV_LOG_DEBUG);
}

fn take_logs() -> String {
    let s = std::mem::take(&mut *LOG_BUF.lock().unwrap_or_else(|e| e.into_inner()));
    // C stderr is text mode: \n -> \r\n.
    s.replace('\n', "\r\n")
}

// ---------------------------------------------------------------------------
// transcript builder
// ---------------------------------------------------------------------------

struct Out {
    s: String,
}

impl Out {
    fn new() -> Self {
        Self { s: String::new() }
    }
    fn p(&mut self, line: String) {
        self.s.push_str(&line);
        self.s.push_str("\r\n");
    }
}

// ---------------------------------------------------------------------------
// deterministic frame / picture model
// ---------------------------------------------------------------------------

fn frame_setup(p: &mut H264Picture) {
    *p = H264Picture::default();
    let mut f = AVFrame::new();
    f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 4096]));
    f.buf[1] = Some(AVBuffer::from_bytes(&[0u8; 4096]));
    f.buf[2] = Some(AVBuffer::from_bytes(&[0u8; 4096]));
    f.linesize[0] = 64;
    f.linesize[1] = 32;
    f.linesize[2] = 32;
    f.width = 16;
    f.height = 16;
    f.format = 0;
    f.pict_type = picture_type::I;
    p.f = f;
}

fn mk_pic(
    h: &mut H264Context,
    slot: usize,
    frame_num: i32,
    poc: i32,
    reference: i32,
    long_ref: i32,
    pic_id: i32,
) {
    frame_setup(&mut h.pool[slot]);
    h.pool[slot].frame_num = frame_num;
    h.pool[slot].poc = poc;
    h.pool[slot].field_poc = [poc, poc + 1];
    h.pool[slot].reference = reference;
    h.pool[slot].long_ref = long_ref;
    h.pool[slot].pic_id = pic_id;
}

fn ctx_init(h: &mut H264Context) {
    *h = H264Context::new();
    h.ps.sps = Some(Sps {
        log2_max_frame_num: 8,
        ref_frame_count: 16,
    });
    h.ps.pps_list[0] = Some(Pps {
        ref_count: [1, 1],
        cabac: false,
    });
}

fn sl_init<'a>(
    gb: GetBitContext<'a>,
    slice_type_nos: i32,
    picture_structure: i32,
    list_count: usize,
    rc0: u32,
    rc1: u32,
    curr_pic_num: i32,
    max_pic_num: i32,
) -> H264SliceContext<'a> {
    let mut sl = H264SliceContext::new(gb);
    sl.slice_type_nos = slice_type_nos;
    sl.picture_structure = picture_structure;
    sl.list_count = list_count as u32;
    sl.ref_count[0] = rc0;
    sl.ref_count[1] = rc1;
    sl.curr_pic_num = curr_pic_num;
    sl.max_pic_num = max_pic_num;
    sl
}

// ---------------------------------------------------------------------------
// dumps
// ---------------------------------------------------------------------------

fn dump_pic(out: &mut Out, tag: &str, h: &H264Context, p: &H264Picture) {
    let v = p as *const H264Picture as usize;
    let base = h.pool.as_ptr() as usize;
    let idx = if v >= base && v < base + h.pool.len() * std::mem::size_of::<H264Picture>() {
        (v - base) / std::mem::size_of::<H264Picture>()
    } else {
        usize::MAX
    };
    out.p(format!(
        "{} idx={} fn={} poc={} fp={},{} ref={} long={} pic_id={} gap={} gray={} reset={}",
        tag,
        idx as i64,
        p.frame_num,
        p.poc,
        p.field_poc[0],
        p.field_poc[1],
        p.reference,
        p.long_ref,
        p.pic_id,
        p.invalid_gap,
        p.gray,
        p.mmco_reset
    ));
}

fn dump_ref(out: &mut Out, tag: &str, h: &H264Context, r: &H264Ref) {
    // data offsets relative to the parent's plane pointers: 0 for a frame
    // ref, +linesize for a bottom-field ref (deterministic across builds).
    let (mut o0, mut o1, mut o2) = (-1i64, -1i64, -1i64);
    if let Some(parent) = r.parent {
        let pf = &h.pool[parent].f;
        let pd = |i: usize| -> usize {
            pf.buf[i]
                .as_ref()
                .map(|b| b.data_ptr() as usize + pf.data_offset[i])
                .unwrap_or(0)
        };
        o0 = r.data[0] as i64 - pd(0) as i64;
        o1 = r.data[1] as i64 - pd(1) as i64;
        o2 = r.data[2] as i64 - pd(2) as i64;
    }
    out.p(format!(
        "{} parent={} poc={} pic_id={} ref={} o0={} o1={} o2={} ls0={} ls1={} ls2={}",
        tag,
        r.parent.map(|p| p as i64).unwrap_or(-1),
        r.poc,
        r.pic_id,
        r.reference,
        o0,
        o1,
        o2,
        r.linesize[0],
        r.linesize[1],
        r.linesize[2]
    ));
}

fn dump_st(out: &mut Out, tag: &str, h: &H264Context) {
    out.p(format!(
        "{} short_count={} long_count={}",
        tag, h.short_ref_count, h.long_ref_count
    ));
    for i in 0..h.short_ref_count.max(0) as usize {
        let p = h.short_ref[i].expect("short_ref");
        dump_pic(out, &format!("{} ST[{}]", tag, i), h, &h.pool[p]);
    }
    for i in 0..32 {
        if let Some(p) = h.long_ref[i] {
            dump_pic(out, &format!("{} LT[{}]", tag, i), h, &h.pool[p]);
        }
    }
}

fn dump_last_pocs(out: &mut Out, tag: &str, h: &H264Context) {
    let mut s = format!("{} last_pocs=", tag);
    for i in 0..16 {
        s.push_str(&format!("{},", h.last_pocs[i]));
    }
    out.p(s);
}

fn dump_build(out: &mut Out, name: &str, h: &H264Context, sl: &H264SliceContext, ret: i32) {
    out.p(format!("{} ret={}", name, ret));
    for l in 0..2 {
        for i in 0..48 {
            dump_ref(out, &format!("{} L{}[{}]", name, l, i), h, &sl.ref_list[l][i]);
        }
        dump_ref(out, &format!("{} default[{}]", name, l), h, &h.default_ref[l]);
    }
    dump_st(out, name, h);
}

fn dump_exec(out: &mut Out, name: &str, h: &H264Context, ret: i32) {
    out.p(format!(
        "{} ret={} poc_frame_num={} mmco_reset={} frame_recovered={}",
        name, ret, h.poc.frame_num, h.mmco_reset, h.frame_recovered
    ));
    dump_st(out, name, h);
    dump_last_pocs(out, name, h);
    let cur = h.cur_pic_ptr.expect("cur_pic_ptr");
    dump_pic(out, name, h, &h.pool[cur]);
}

// ---------------------------------------------------------------------------
// bit writer (for building slice-header bitstreams)
// ---------------------------------------------------------------------------

struct BitWriter {
    buf: [u8; 1024],
    bitpos: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: [0u8; 1024],
            bitpos: 0,
        }
    }
    fn bit(&mut self, b: u32) {
        if b != 0 {
            self.buf[self.bitpos >> 3] |= 0x80 >> (self.bitpos & 7);
        }
        self.bitpos += 1;
    }
    fn ue(&mut self, v: u32) {
        let code = v.wrapping_add(1);
        let mut n = 0u32;
        while n < 31 && (code >> (n + 1)) != 0 {
            n += 1;
        }
        for _ in 0..n {
            self.bit(0);
        }
        for i in (0..=n).rev() {
            self.bit((code >> i) & 1);
        }
    }
    fn bytes(&self) -> &[u8] {
        &self.buf[..self.bitpos.div_ceil(8)]
    }
}

// ---------------------------------------------------------------------------
// scenario: ff_h264_decode_ref_pic_list_reordering
// ---------------------------------------------------------------------------

fn run_reordering(
    out: &mut Out,
    name: &str,
    list_count: usize,
    slice_type_nos: i32,
    picture_structure: i32,
    ref_count: [u32; 2],
    w: &BitWriter,
) {
    let gb = GetBitContext::init_get_bits(w.bytes());
    let mut sl = sl_init(
        gb,
        slice_type_nos,
        picture_structure,
        list_count,
        ref_count[0],
        ref_count[1],
        0,
        0,
    );
    let ret = ff_h264_decode_ref_pic_list_reordering(&mut sl, None);
    out.p(format!(
        "{} ret={} nb0={} nb1={} pos={}",
        name,
        ret,
        sl.nb_ref_modifications[0],
        sl.nb_ref_modifications[1],
        sl.gb.get_bits_count()
    ));
    for l in 0..2 {
        for i in 0..sl.nb_ref_modifications[l].max(0) as usize {
            out.p(format!(
                "{} mod l{} i{} op={} val={}",
                name,
                l,
                i,
                sl.ref_modifications[l][i].op,
                sl.ref_modifications[l][i].val
            ));
        }
    }
}

fn scenario_reordering(out: &mut Out) {
    out.p("== reordering ==".to_string());
    {
        let w = BitWriter::new();
        run_reordering(out, "R0 list0", 0, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(0);
        run_reordering(out, "R1 flag0", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(3);
        run_reordering(out, "R2 end", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        w.ue(0);
        w.ue(1);
        w.ue(1);
        w.ue(2);
        w.ue(2);
        w.ue(3);
        run_reordering(out, "R3 ops", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.ue(0);
        run_reordering(out, "R4 overflow", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [1, 1], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(4);
        run_reordering(out, "R5 illegal", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        w.ue(5);
        w.ue(3);
        w.bit(1);
        w.ue(1);
        w.ue(6);
        w.ue(3);
        run_reordering(out, "R6 two-list", 2, AV_PICTURE_TYPE_B, PICT_FRAME, [2, 2], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        w.ue(100);
        w.ue(3);
        run_reordering(out, "R7 longval", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        w.ue(0);
        run_reordering(out, "R8 noend", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        w.ue(0);
        w.ue(1);
        w.ue(0x7fff_ffff);
        w.ue(3);
        run_reordering(out, "R9 hugeval", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(2);
        w.ue(31);
        w.ue(3);
        run_reordering(out, "R10 longidx", 1, AV_PICTURE_TYPE_P, PICT_FRAME, [3, 3], &w);
    }
}

// ---------------------------------------------------------------------------
// scenario: ff_h264_decode_ref_pic_marking
// ---------------------------------------------------------------------------

fn run_marking(
    out: &mut Out,
    name: &str,
    nal_type: u8,
    picture_structure: i32,
    curr_pic_num: i32,
    max_pic_num: i32,
    w: &BitWriter,
) {
    let mut gb = GetBitContext::init_get_bits(w.bytes());
    let mut sl = H264SliceContext::new(empty_gb());
    sl.picture_structure = picture_structure;
    sl.curr_pic_num = curr_pic_num;
    sl.max_pic_num = max_pic_num;
    let nal = H2645Nal { typ: nal_type };
    let ret = ff_h264_decode_ref_pic_marking(&mut sl, &mut gb, &nal, None);
    out.p(format!(
        "{} ret={} nb={} explicit={} pos={}",
        name,
        ret,
        sl.nb_mmco,
        sl.explicit_ref_marking,
        gb.get_bits_count()
    ));
    for i in 0..sl.nb_mmco.max(0) as usize {
        out.p(format!(
            "{} mmco[{}] op={} short={} long={}",
            name, i, sl.mmco[i].opcode, sl.mmco[i].short_pic_num, sl.mmco[i].long_arg
        ));
    }
}

fn scenario_marking(out: &mut Out) {
    out.p("== marking ==".to_string());
    {
        let mut w = BitWriter::new();
        w.bit(0);
        w.bit(0);
        run_marking(out, "M0 idr no", H264_NAL_IDR_SLICE, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.bit(1);
        run_marking(out, "M1 idr yes", H264_NAL_IDR_SLICE, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(0);
        run_marking(out, "M2 nonidr no", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(0);
        run_marking(out, "M3 end", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_SHORT2UNUSED);
        w.ue(0);
        w.ue(MMCO_SHORT2LONG);
        w.ue(1);
        w.ue(2);
        w.ue(MMCO_LONG2UNUSED);
        w.ue(3);
        w.ue(MMCO_LONG);
        w.ue(4);
        w.ue(MMCO_SET_MAX_LONG);
        w.ue(5);
        w.ue(MMCO_END);
        run_marking(out, "M4 all", 1, PICT_FRAME, 10, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_SHORT2UNUSED);
        w.ue(3);
        w.ue(MMCO_END);
        run_marking(out, "M5 wrap", 1, PICT_FRAME, 2, 8, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_SHORT2UNUSED);
        w.ue(0x7fff_ffff);
        w.ue(MMCO_END);
        run_marking(out, "M6 wrap2", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_LONG2UNUSED);
        w.ue(32);
        w.ue(MMCO_END);
        run_marking(out, "M7 long32", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_SET_MAX_LONG);
        w.ue(16);
        w.ue(MMCO_END);
        run_marking(out, "M8 max16", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_LONG2UNUSED);
        w.ue(16);
        w.ue(MMCO_END);
        run_marking(out, "M9 long16 frame", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_LONG2UNUSED);
        w.ue(16);
        w.ue(MMCO_END);
        run_marking(out, "M10 long16 field", 1, PICT_TOP_FIELD, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_LONG);
        w.ue(17);
        w.ue(MMCO_END);
        run_marking(out, "M11 long17", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(7);
        run_marking(out, "M12 op7", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        for _ in 0..H264_MAX_MMCO_COUNT + 2 {
            w.ue(MMCO_END);
        }
        run_marking(out, "M13 overflow", 1, PICT_FRAME, 0, 16, &w);
    }
    {
        let mut w = BitWriter::new();
        w.bit(1);
        w.ue(MMCO_SHORT2LONG);
        w.ue(0);
        w.ue(0);
        w.ue(MMCO_END);
        run_marking(out, "M14 field", 1, PICT_BOTTOM_FIELD, 5, 8, &w);
    }
}

// ---------------------------------------------------------------------------
// scenario: ff_h264_build_ref_list
// ---------------------------------------------------------------------------

fn scenario_build_ref_list(out: &mut Out) {
    out.p("== build_ref_list ==".to_string());

    // B0: P frame, three short refs, no reordering.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            3,
            1,
            3,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B0", &h, &sl, ret);
    }

    // B1: P frame with long refs (is_long pic_id = long index).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 3, 3, 6, PICT_FRAME, 1, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref_count = 2;
        h.long_ref[0] = Some(0);
        h.long_ref[3] = Some(3);
        h.long_ref_count = 2;
        h.cur_pic_ptr = Some(4);
        frame_setup(&mut h.pool[4]);
        h.pool[4].frame_num = 4;
        h.pool[4].poc = 8;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            4,
            1,
            4,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B1", &h, &sl, ret);
    }

    // B2: P field picture: split_field_copy interleaves top/bottom.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.picture_structure = PICT_TOP_FIELD;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        h.pool[3].field_poc = [5, 7];
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_TOP_FIELD,
            1,
            6,
            1,
            3,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B2", &h, &sl, ret);
    }

    // B3: B frame L0/L1 sorting by POC.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 3, 3, 6, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(3);
        h.short_ref[1] = Some(2);
        h.short_ref[2] = Some(1);
        h.short_ref[3] = Some(0);
        h.short_ref_count = 4;
        h.cur_pic_ptr = Some(4);
        frame_setup(&mut h.pool[4]);
        h.pool[4].frame_num = 4;
        h.pool[4].poc = 3;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_B,
            PICT_FRAME,
            2,
            4,
            4,
            4,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B3", &h, &sl, ret);
    }

    // B4: B frame, L0 == L1 parents -> FFSWAP of list1[0]/[1].
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        // both pictures share buf[0] (identity comparison).
        let shared = h.pool[0].f.buf[0].clone();
        h.pool[0].f.buf[0] = shared.clone();
        h.pool[1].f.buf[0] = shared;
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 1;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_B,
            PICT_FRAME,
            2,
            2,
            2,
            2,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B4", &h, &sl, ret);
    }

    // B5: P frame reordering op0 shifts an existing entry.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            3,
            1,
            3,
            8,
        );
        sl.nb_ref_modifications[0] = 1;
        sl.ref_modifications[0][0] = rustmpeg_codecs_video::h264_refs::RefModification {
            op: 0,
            val: 1,
        };
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B5", &h, &sl, ret);
    }

    // B6: P frame reordering op0 missing reference (no EXPLODE).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            3,
            1,
            3,
            8,
        );
        sl.nb_ref_modifications[0] = 1;
        sl.ref_modifications[0][0] = rustmpeg_codecs_video::h264_refs::RefModification {
            op: 0,
            val: 5,
        };
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B6", &h, &sl, ret);
    }

    // B7: P frame reordering op2 long ref + op1.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref_count = 2;
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            3,
            1,
            3,
            8,
        );
        sl.nb_ref_modifications[0] = 2;
        sl.ref_modifications[0][0] = rustmpeg_codecs_video::h264_refs::RefModification {
            op: 2,
            val: 0,
        };
        sl.ref_modifications[0][1] = rustmpeg_codecs_video::h264_refs::RefModification {
            op: 1,
            val: 0,
        };
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B7", &h, &sl, ret);
    }

    // B8: mismatched reference (width) without EXPLODE.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.pool[1].f.width = 32;
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            2,
            1,
            2,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B8", &h, &sl, ret);
    }

    // B9: mismatched reference with EXPLODE.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.avctx.set_option_int("err_detect", 8);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.pool[1].f.height = 32;
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            2,
            1,
            2,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B9", &h, &sl, ret);
    }

    // B10: missing reference picture at the end -> default_ref fallback.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.last_pocs[0] = 100;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            3,
            1,
            2,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B10", &h, &sl, ret);
        dump_last_pocs(out, "B10", &h);
    }

    // B11: missing reference picture, default_ref invalid -> -1.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 1;
        h.pool[1].poc = 2;
        // force default_ref[0] invalid: ref_list[0][0] is a field ref
        h.pool[0].reference = PICT_TOP_FIELD;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            2,
            1,
            1,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B11", &h, &sl, ret);
    }

    // B12: noref_gray replacement.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.noref_gray = 1;
        h.non_gray = 1;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.pool[0].gray = 1;
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            3,
            1,
            3,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B12", &h, &sl, ret);
    }

    // B13: MBAFF frame -> h264_fill_mbaff_ref_list.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.mb_aff_frame = 1;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            2,
            1,
            2,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B13", &h, &sl, ret);
    }

    // B14: B frame with long refs and reordering.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 3, 3, 6, PICT_FRAME, 1, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref_count = 2;
        h.long_ref[0] = Some(0);
        h.long_ref[3] = Some(3);
        h.long_ref_count = 2;
        h.cur_pic_ptr = Some(4);
        frame_setup(&mut h.pool[4]);
        h.pool[4].frame_num = 4;
        h.pool[4].poc = 3;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_B,
            PICT_FRAME,
            2,
            4,
            4,
            4,
            8,
        );
        sl.nb_ref_modifications[0] = 1;
        sl.ref_modifications[0][0] = rustmpeg_codecs_video::h264_refs::RefModification {
            op: 2,
            val: 3,
        };
        sl.nb_ref_modifications[1] = 1;
        sl.ref_modifications[1][0] = rustmpeg_codecs_video::h264_refs::RefModification {
            op: 0,
            val: 0,
        };
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B14", &h, &sl, ret);
    }

    // B15: debug logging (print_short_term / print_long_term).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.avctx.set_option_int("debug", 0x800);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        let mut sl = sl_init(
            empty_gb(),
            AV_PICTURE_TYPE_P,
            PICT_FRAME,
            1,
            2,
            1,
            2,
            8,
        );
        let ret = ff_h264_build_ref_list(&mut h, &mut sl);
        dump_build(out, "B15", &h, &sl, ret);
    }
}

// ---------------------------------------------------------------------------
// scenario: ff_h264_execute_ref_pic_marking
// ---------------------------------------------------------------------------

fn scenario_execute_marking(out: &mut Out) {
    out.p("== execute_ref_pic_marking ==".to_string());

    // E0: sliding window, frame picture.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 2,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E0", &h, ret);
    }

    // E1: sliding window, field picture (two mmcos).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.picture_structure = PICT_TOP_FIELD;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 2,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E1", &h, ret);
    }

    // E2: sliding window suppressed when cur_pic_ptr already referenced.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.picture_structure = PICT_TOP_FIELD;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.pool[2].reference = PICT_TOP_FIELD;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 4,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E2", &h, ret);
    }

    // E3: explicit MMCO_SHORT2UNUSED.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_SHORT2UNUSED,
            short_pic_num: 1,
            long_arg: 0,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E3", &h, ret);
    }

    // E4: explicit MMCO_SHORT2LONG.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_SHORT2LONG,
            short_pic_num: 1,
            long_arg: 2,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E4", &h, ret);
    }

    // E5: MMCO_LONG2UNUSED.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 1, 0);
        h.long_ref[0] = Some(0);
        h.long_ref[1] = Some(1);
        h.long_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_LONG2UNUSED,
            short_pic_num: 0,
            long_arg: 1,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E5", &h, ret);
    }

    // E6: MMCO_LONG assigns current picture (was short_ref[0]).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_LONG,
            short_pic_num: 0,
            long_arg: 3,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E6", &h, ret);
    }

    // E7: MMCO_LONG when cur_pic_ptr already long at another index.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(0);
        frame_setup(&mut h.pool[0]);
        h.pool[0].frame_num = 2;
        h.pool[0].poc = 4;
        h.pool[0].long_ref = 1;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_LONG,
            short_pic_num: 0,
            long_arg: 3,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E7", &h, ret);
    }

    // E8: MMCO_SET_MAX_LONG.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 1, 0);
        h.long_ref[0] = Some(0);
        h.long_ref[1] = Some(1);
        h.long_ref[2] = Some(2);
        h.long_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_SET_MAX_LONG,
            short_pic_num: 0,
            long_arg: 1,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E8", &h, ret);
    }

    // E9: MMCO_RESET.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 1, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.long_ref[0] = Some(1);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.last_pocs[0] = 100;
        h.last_pocs[1] = 200;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_RESET,
            short_pic_num: 0,
            long_arg: 0,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E9", &h, ret);
    }

    // E10: current_ref_assigned == 0, short_ref[0] == cur.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.picture_structure = PICT_TOP_FIELD;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(0);
        frame_setup(&mut h.pool[0]);
        h.pool[0].frame_num = 2;
        h.pool[0].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 0;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E10", &h, ret);
    }

    // E11: current_ref_assigned == 0, cur is long -> error.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(0);
        frame_setup(&mut h.pool[0]);
        h.pool[0].frame_num = 2;
        h.pool[0].poc = 4;
        h.pool[0].long_ref = 1;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 0;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E11", &h, ret);
    }

    // E12: current_ref_assigned == 0, insert cur at short_ref[0].
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 0;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E12", &h, ret);
    }

    // E13: too many references (long-only overflow).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 1, 0);
        h.long_ref[0] = Some(0);
        h.long_ref[1] = Some(1);
        h.long_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 1,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E13", &h, ret);
    }

    // E14: too many references (short overflow).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 1,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E14", &h, ret);
    }

    // E15: invalid_gap removal.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.pool[1].invalid_gap = 1;
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 10;
        h.pool[2].poc = 20;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 1,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E15", &h, ret);
    }

    // E16: SPS unset.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.ps.sps = None;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        out.p(format!("E16 ret={}", ret));
    }

    // E17: EXPLODE returns the error.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.avctx.set_option_int("err_detect", 8);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 2;
        h.pool[1].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_SHORT2UNUSED,
            short_pic_num: 99,
            long_arg: 0,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E17", &h, ret);
    }

    // E18: recovery heuristic, I picture, no B frames.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 2;
        h.pool[1].poc = 4;
        h.pool[1].f.pict_type = AV_PICTURE_TYPE_I;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E18", &h, ret);
    }

    // E19: recovery heuristic, has_recovery_point set, P picture.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.has_recovery_point = 1;
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 2;
        h.pool[1].poc = 4;
        h.pool[1].f.pict_type = AV_PICTURE_TYPE_P;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E19", &h, ret);
    }

    // E20: MMCO_SHORT2UNUSED missing picture (short_ref_count > 0).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 2;
        h.pool[1].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_SHORT2UNUSED,
            short_pic_num: 99,
            long_arg: 0,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E20", &h, ret);
    }

    // E21: MMCO_SHORT2LONG missing picture but long_ref matches frame_num.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 99, 0, PICT_FRAME, 1, 0);
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 2;
        h.pool[1].poc = 4;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_SHORT2LONG,
            short_pic_num: 99,
            long_arg: 0,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E21", &h, ret);
    }

    // E22: MMCO_LONG when cur_pic_ptr is short_ref[0] (remove_short_at_index 0).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(1);
        frame_setup(&mut h.pool[1]);
        h.pool[1].frame_num = 1;
        h.pool[1].poc = 2;
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_LONG,
            short_pic_num: 0,
            long_arg: 0,
        };
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E22", &h, ret);
    }

    // E23: debug logging.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.avctx.set_option_int("debug", 0x800);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E23", &h, ret);
    }

    // E24: sliding window with long refs counted.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.long_ref[0] = Some(0);
        h.long_ref_count = 1;
        h.short_ref[0] = Some(1);
        h.short_ref_count = 1;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.pool[2].frame_num = 2;
        h.pool[2].poc = 4;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 2,
        });
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E24", &h, ret);
    }

    // E25: MMCO_RESET via the run_exec helper (field picture).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.explicit_ref_marking = 1;
        h.nb_mmco = 1;
        h.mmco[0] = Mmco {
            opcode: MMCO_RESET,
            short_pic_num: 0,
            long_arg: 0,
        };
        h.picture_structure = PICT_BOTTOM_FIELD;
        h.first_field = 0;
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 16,
        });
        h.long_ref_count = 0;
        h.short_ref_count = 0;
        h.has_b_frames = 0;
        h.has_recovery_point = 0;
        h.avctx.set_option_int("has_b_frames", 0);
        h.avctx.set_option_int("err_detect", 0);
        h.avctx.set_option_int("debug", 0);
        h.cur_pic_ptr = Some(0);
        frame_setup(&mut h.pool[0]);
        h.pool[0].frame_num = 10;
        h.pool[0].poc = 20;
        h.pool[0].f.pict_type = AV_PICTURE_TYPE_I;
        let ret = ff_h264_execute_ref_pic_marking(&mut h);
        dump_exec(out, "E25", &h, ret);
    }
}

// ---------------------------------------------------------------------------
// scenario: ff_h264_remove_all_refs
// ---------------------------------------------------------------------------

fn scenario_remove_all_refs(out: &mut Out) {
    out.p("== remove_all_refs ==".to_string());

    // R0: short + long + delayed picture.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 1, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref[1] = Some(2);
        h.short_ref_count = 2;
        h.long_ref[0] = Some(1);
        h.long_ref_count = 1;
        h.delayed_pic[0] = Some(2);
        h.cur_pic_ptr = Some(3);
        frame_setup(&mut h.pool[3]);
        h.pool[3].frame_num = 3;
        h.pool[3].poc = 6;
        // last_pic_for_ec empty -> gets a copy of short_ref[0]
        frame_setup(&mut h.last_pic_for_ec);
        ff_h264_remove_all_refs(&mut h);
        dump_st(out, "R0", &h);
        dump_pic(out, "R0 last_pic_for_ec", &h, &h.last_pic_for_ec);
        dump_ref(out, "R0 default[0]", &h, &h.default_ref[0]);
        dump_ref(out, "R0 default[1]", &h, &h.default_ref[1]);
    }

    // R1: empty.
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        ff_h264_remove_all_refs(&mut h);
        dump_st(out, "R1", &h);
    }

    // R2: last_pic_for_ec already set (no copy).
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        frame_setup(&mut h.last_pic_for_ec);
        h.last_pic_for_ec.frame_num = 99;
        ff_h264_remove_all_refs(&mut h);
        dump_st(out, "R2", &h);
        dump_pic(out, "R2 last_pic_for_ec", &h, &h.last_pic_for_ec);
    }
}

// ---------------------------------------------------------------------------
// scenario: static helpers
// ---------------------------------------------------------------------------

fn scenario_helpers(out: &mut Out) {
    out.p("== helpers ==".to_string());

    // pic_num_extract
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        h.picture_structure = PICT_FRAME;
        let mut structure = -1;
        out.p(format!(
            "H0 frame pn={}",
            pic_num_extract(&h, 5, &mut structure)
        ));
        out.p(format!("H0 frame structure={}", structure));
        h.picture_structure = PICT_TOP_FIELD;
        let mut structure = -1;
        out.p(format!(
            "H1 field even pn={}",
            pic_num_extract(&h, 6, &mut structure)
        ));
        out.p(format!("H1 field even structure={}", structure));
        let mut structure = -1;
        out.p(format!(
            "H2 field odd pn={}",
            pic_num_extract(&h, 7, &mut structure)
        ));
        out.p(format!("H2 field odd structure={}", structure));
    }

    // add_sorted
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 10, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 6, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 3, 3, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(0);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(2);
        h.short_ref[3] = Some(3);
        h.short_ref_count = 4;
        let mut sorted = [None; 32];
        for dir in 0..2 {
            let len = add_sorted(&mut sorted, &h, 4, 5, dir);
            let mut s = format!("H3 add_sorted dir={} len={}:", dir, len);
            for i in 0..len {
                s.push_str(&format!(" {}", sorted[i].unwrap()));
            }
            out.p(s);
        }
        let len = add_sorted(&mut sorted, &h, 4, 2, 1);
        let mut s = format!("H4 add_sorted limit2 dir1 len={}:", len);
        for i in 0..len {
            s.push_str(&format!(" {}", sorted[i].unwrap()));
        }
        out.p(s);
        let len = add_sorted(&mut sorted, &h, 4, 10, 0);
        let mut s = format!("H5 add_sorted limit10 dir0 len={}:", len);
        for i in 0..len {
            s.push_str(&format!(" {}", sorted[i].unwrap()));
        }
        out.p(s);
    }

    // build_def_list / split_field_copy / pic_as_field
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        let mut in_ = [None; 32];
        in_[..3].copy_from_slice(&h.short_ref[..3]);
        let mut def = [H264Ref::default(); 48];
        for e in def.iter_mut() {
            *e = H264Ref {
                data: [0xAA; 3],
                linesize: [0xAA; 3],
                reference: 0xAA,
                poc: 0xAA,
                pic_id: 0xAA,
                parent: Some(0xAA),
            };
        }
        let len = build_def_list(&mut def, &mut h.pool, &in_, 3, false, PICT_FRAME);
        out.p(format!("H6 build_def_list frame len={}", len));
        for i in 0..len {
            dump_ref(out, "H6 def", &h, &def[i]);
        }
        let mut def = [H264Ref::default(); 48];
        for e in def.iter_mut() {
            *e = H264Ref {
                data: [0xAA; 3],
                linesize: [0xAA; 3],
                reference: 0xAA,
                poc: 0xAA,
                pic_id: 0xAA,
                parent: Some(0xAA),
            };
        }
        let len = build_def_list(&mut def, &mut h.pool, &in_, 3, false, PICT_TOP_FIELD);
        out.p(format!("H7 build_def_list field len={}", len));
        for i in 0..len {
            dump_ref(out, "H7 def", &h, &def[i]);
        }
        let mut def = [H264Ref::default(); 48];
        for e in def.iter_mut() {
            *e = H264Ref {
                data: [0xAA; 3],
                linesize: [0xAA; 3],
                reference: 0xAA,
                poc: 0xAA,
                pic_id: 0xAA,
                parent: Some(0xAA),
            };
        }
        let len = build_def_list(&mut def, &mut h.pool, &in_, 3, true, PICT_FRAME);
        out.p(format!("H8 build_def_list long len={}", len));
        for i in 0..len {
            dump_ref(out, "H8 def", &h, &def[i]);
        }
    }

    // split_field_copy parity mismatch
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_TOP_FIELD, 0, 0);
        let mut def = H264Ref {
            data: [0xAA; 3],
            linesize: [0xAA; 3],
            reference: 0xAA,
            poc: 0xAA,
            pic_id: 0xAA,
            parent: Some(0xAA),
        };
        let match_ = split_field_copy(&mut def, &mut h.pool, 0, PICT_BOTTOM_FIELD, 0);
        out.p(format!(
            "H9 split mismatch match={} def.parent_null={}",
            match_,
            def.parent.is_none() as i32
        ));
        let match_ = split_field_copy(&mut def, &mut h.pool, 0, PICT_TOP_FIELD, 0);
        out.p(format!("H10 split match match={}", match_));
        dump_ref(out, "H10 def", &h, &def);
    }

    // ref_from_h264pic
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 7);
        let mut def = H264Ref {
            data: [0xAA; 3],
            linesize: [0xAA; 3],
            reference: 0xAA,
            poc: 0xAA,
            pic_id: 0xAA,
            parent: Some(0xAA),
        };
        ref_from_h264pic(&mut def, &h.pool, 0);
        dump_ref(out, "H11 ref", &h, &def);
    }

    // mismatches_ref
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.cur_pic_ptr = Some(1);
        out.p(format!(
            "H12 mismatch same={}",
            mismatches_ref(&h, 0) as i32
        ));
        h.pool[0].f.width = 32;
        out.p(format!(
            "H13 mismatch width={}",
            mismatches_ref(&h, 0) as i32
        ));
        h.pool[0].f.width = 16;
        h.pool[0].f.format = 1;
        out.p(format!(
            "H14 mismatch format={}",
            mismatches_ref(&h, 0) as i32
        ));
    }

    // unreference_pic / find_short / remove_short / remove_long
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.delayed_pic[0] = Some(0);
        let unref_ = unreference_pic(&mut h, 0, PICT_TOP_FIELD);
        out.p(format!(
            "H15 unref partial={} ref={}",
            unref_ as i32, h.pool[0].reference
        ));
        let unref_ = unreference_pic(&mut h, 0, 0);
        out.p(format!(
            "H16 unref delayed={} ref={}",
            unref_ as i32, h.pool[0].reference
        ));
        let found = find_short(&h, 1);
        out.p(format!(
            "H17 find_short found={} idx={}",
            found.is_some() as i32,
            found.map(|(_, i)| i as i64).unwrap_or(-1)
        ));
        let found = find_short(&h, 99);
        out.p(format!("H18 find_short missing={}", found.is_some() as i32));
        let pic = remove_short(&mut h, 1, 0);
        out.p(format!(
            "H19 remove_short found={} count={}",
            pic.is_some() as i32,
            h.short_ref_count
        ));
        dump_st(out, "H19", &h);
        let pic = remove_short(&mut h, 99, 0);
        out.p(format!("H20 remove_short missing={}", pic.is_some() as i32));
        mk_pic(&mut h, 2, 2, 4, PICT_FRAME, 1, 0);
        h.long_ref[3] = Some(2);
        h.long_ref_count = 1;
        let pic = remove_long(&mut h, 3, 0);
        out.p(format!(
            "H21 remove_long found={} count={}",
            pic.is_some() as i32,
            h.long_ref_count
        ));
        let pic = remove_long(&mut h, 3, 0);
        out.p(format!("H22 remove_long missing={}", pic.is_some() as i32));
    }

    // generate_sliding_window_mmcos
    {
        let mut h = H264Context::new();
        ctx_init(&mut h);
        mk_pic(&mut h, 0, 0, 0, PICT_FRAME, 0, 0);
        mk_pic(&mut h, 1, 1, 2, PICT_FRAME, 0, 0);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        frame_setup(&mut h.pool[2]);
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 2,
        });
        generate_sliding_window_mmcos(&mut h);
        out.p(format!(
            "H23 sliding nb={} op={} short={}",
            h.nb_mmco, h.mmco[0].opcode, h.mmco[0].short_pic_num
        ));
        h.picture_structure = PICT_TOP_FIELD;
        generate_sliding_window_mmcos(&mut h);
        out.p(format!(
            "H24 sliding field nb={} op0={} short0={} op1={} short1={}",
            h.nb_mmco, h.mmco[0].opcode, h.mmco[0].short_pic_num, h.mmco[1].opcode,
            h.mmco[1].short_pic_num
        ));
        h.pool[2].reference = PICT_TOP_FIELD;
        generate_sliding_window_mmcos(&mut h);
        out.p(format!("H25 sliding suppressed nb={}", h.nb_mmco));
        h.short_ref_count = 0;
        generate_sliding_window_mmcos(&mut h);
        out.p(format!("H26 sliding empty nb={}", h.nb_mmco));
    }
}

// ---------------------------------------------------------------------------
// live ffmpeg / ffprobe oracle
// ---------------------------------------------------------------------------

/// Walk `PATH` for `ffmpeg` / `ffprobe`, skipping any binary whose
/// `-version` mentions "rustmpeg". `ORACLE_FFMPEG` / `ORACLE_FFPROBE`
/// override the search.
fn find_tool(name: &str, env_override: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env_override) {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let exts = ["", ".exe", ".bat", ".cmd"];
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        for ext in exts {
            let p = dir.join(format!("{}{}", name, ext));
            if p.is_file() {
                let out = Command::new(&p)
                    .arg("-version")
                    .output()
                    .ok();
                if let Some(out) = out {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let text2 = String::from_utf8_lossy(&out.stderr);
                    if !text.contains("rustmpeg") && !text2.contains("rustmpeg") {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

/// 16x16, 3 frames (coded I, P, B; display I, B, P), H.264, libx264, QP 2,
/// `-g 3 -bf 1 -refs 2` (gyan 9.1 full build). Used only for the live
/// ffprobe cross-check.
const TINY_IPB_H264: &str = include_str!("h264_refs_tiny_ipb.hex");

fn live_ffprobe_check() {
    let Some(ffprobe) = find_tool("ffprobe", "ORACLE_FFPROBE") else {
        eprintln!("oracle_video_h264_refs: ffprobe not found on PATH, skipping live check");
        return;
    };
    let Some(ffmpeg) = find_tool("ffmpeg", "ORACLE_FFMPEG") else {
        eprintln!("oracle_video_h264_refs: ffmpeg not found on PATH, skipping live check");
        return;
    };
    let data = hex_bytes(TINY_IPB_H264);
    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_h264_refs_oracle_{}.h264",
        std::process::id()
    ));
    std::fs::write(&tmp, &data).expect("write temp h264");

    // ffprobe: stream reference structure.
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,has_b_frames",
            "-of",
            "default=nw=1",
        ])
        .arg(&tmp)
        .output()
        .expect("ffprobe run");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "ffprobe failed: {}", text);
    assert!(text.contains("codec_name=h264"), "ffprobe: {text}");
    assert!(text.contains("has_b_frames=1"), "ffprobe: {text}");

    // ffprobe: display order is I, B, P (the DPB reorders the coded I, P, B).
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=key_frame,pict_type",
            "-of",
            "csv=p=0",
        ])
        .arg(&tmp)
        .output()
        .expect("ffprobe frames run");
    let frames = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "ffprobe frames failed: {frames}");
    let types: Vec<&str> = frames
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.rsplit(',').next().unwrap_or(""))
        .collect();
    assert_eq!(types, ["I", "B", "P"], "ffprobe frame order: {frames}");

    // ffmpeg: full decode must succeed.
    let out = Command::new(&ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(&tmp)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg run");
    assert!(
        out.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let _ = std::fs::remove_file(&tmp);
}

// ---------------------------------------------------------------------------
// test
// ---------------------------------------------------------------------------

#[test]
fn oracle_h264_refs() {
    let _guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_logs();

    let mut out = Out::new();
    out.p("=== h264_refs oracle begin ===".to_string());
    scenario_reordering(&mut out);
    scenario_marking(&mut out);
    scenario_build_ref_list(&mut out);
    scenario_execute_marking(&mut out);
    scenario_remove_all_refs(&mut out);
    scenario_helpers(&mut out);
    out.p("=== h264_refs oracle end ===".to_string());

    let logs = take_logs();

    let want_stdout = hex_bytes(C_ORACLE_STDOUT_HEX);
    let want_stderr = hex_bytes(C_ORACLE_STDERR_HEX);

    let got_stdout = out.s.into_bytes();
    let got_stderr = logs.into_bytes();

    if got_stdout != want_stdout {
        // Locate the first differing byte for debugging.
        let n = got_stdout.len().min(want_stdout.len());
        let mut pos = n;
        for i in 0..n {
            if got_stdout[i] != want_stdout[i] {
                pos = i;
                break;
            }
        }
        let lo = pos.saturating_sub(80);
        let hi = (pos + 80).min(n);
        let got = String::from_utf8_lossy(&got_stdout[lo..hi]).to_string();
        let want = String::from_utf8_lossy(&want_stdout[lo..hi]).to_string();
        panic!(
            "stdout mismatch at byte {} ({} vs {} bytes):\n  got:  {:?}\n  want: {:?}",
            pos,
            got_stdout.len(),
            want_stdout.len(),
            got,
            want
        );
    }
    if got_stderr != want_stderr {
        let got = String::from_utf8_lossy(&got_stderr);
        let want = String::from_utf8_lossy(&want_stderr);
        panic!(
            "stderr mismatch:\n  got:  {:?}\n  want: {:?}",
            got, want
        );
    }
}

#[test]
fn live_ffmpeg_oracle() {
    live_ffprobe_check();
}
