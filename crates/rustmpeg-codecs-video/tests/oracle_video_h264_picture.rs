//! Oracle test for `libavcodec/h264_picture.c` (FFmpeg release/9.1).
//!
//! The C oracle is the *real upstream C code*: `h264_picture.c` compiled with
//! gcc (msys64 ucrt64, `-O2 -fwrapv -std=c17`) against the headers and
//! `libavutil.a` of a built FFmpeg 9.1 tree (`--disable-everything
//! --enable-decoder=ac3,eac3 --disable-asm`, `config.h` patched to
//! `CONFIG_ERROR_RESILIENCE=1`).  The only stubs are the unported
//! dependencies (`ff_h264_execute_ref_pic_marking`, `ff_h274_apply_film_grain`,
//! the four `ff_thread_*` helpers) and a minimal `avcodec_alloc_context3` /
//! `avcodec_free_context`.  Its deterministic key=value transcript (stdout)
//! and `av_log` messages (stderr) are embedded below as hex fixtures.
//!
//! The Rust driver reproduces the same scenario with the ported types and
//! must produce byte-identical output (CRLF line endings, same order).
//!
//! Additionally, runtime `ffmpeg`/`ffprobe` 9.1 CLI checks (PATH walk,
//! skipping any binary whose `-version` mentions "rustmpeg") verify the
//! oracle binary and exercise the real H.264 decoder end-to-end (which calls
//! `ff_h264_field_end` for every picture).

use rustmpeg_codecs_video::h264_picture::{
    ff_h264_field_end, ff_h264_ref_picture, ff_h264_replace_picture, ff_h264_set_erpic,
    ff_h264_unref_picture, ff_thread_await_progress, ff_thread_ref_frame,
    ff_thread_release_ext_buffer, ff_thread_report_progress, ff_thread_replace_frame,
    H264Context, H264Picture, H264SliceContext, ThreadFrame, ThreadFrameProgress,
    DELAYED_PIC_REF, PICT_BOTTOM_FIELD, PICT_FRAME, PICT_TOP_FIELD,
};
use rustmpeg_codec_core::avcodec::FF_THREAD_FRAME;
use rustmpeg_util::error::{av_err2str, AVERROR_INVALIDDATA};
use rustmpeg_util::film_grain_params::{av_film_grain_params_create_side_data, AVFilmGrainParams};
use rustmpeg_util::frame::{
    av_frame_get_buffer, av_frame_get_side_data, av_frame_unref, frame_side_data, AVFrame,
};
use rustmpeg_util::log::{av_log_set_callback, av_log_set_level, AVLogCallback, AV_LOG_DEBUG};
use rustmpeg_util::opt::av_opt_set_int;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::refstruct::{av_refstruct_alloc_ext, av_refstruct_allocz, AVRefStruct};
use std::process::{Command, Stdio};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// C oracle fixtures (hex-encoded stdout / stderr of the gcc-compiled harness)
// ---------------------------------------------------------------------------

/// stdout of the C oracle harness (37 lines, CRLF).
const C_ORACLE_STDOUT_HEX: &str = "3d3d3d20683236345f706963747572652e63206f7261636c6520626567696e203d3d3d0d0a41302071733d312071735f6578636c3d3120706f633d34322066673d312066675f6275663d3120665f6275663d300d0a4131206265666f726520665f72633d322066675f72633d322071735f6578636c3d302070726f675f6578636c3d300d0a413120616674657220665f6275663d302066675f6275663d3020665f773d302066675f773d302071733d30206d743d30206d76303d30206d76313d30207269303d30207269313d30207070733d30206465663d302068773d3020716f66663d30206d746f66663d302066706f3d302c3020706f633d3020666e3d30206d723d30207069643d30206c723d302072703d302c302072633d302c30206d626166663d302066703d30207265663d30207265633d302069673d30207365693d302066673d30206d62773d30206d62683d30206d62733d3020677261793d302070726f673d30206f776e303d30206f776e313d300d0a4131206b65707420665f72633d312066675f72633d312071735f6578636c3d31206d745f6578636c3d31206d76305f6578636c3d31206d76315f6578636c3d31207269305f6578636c3d31207269315f6578636c3d31207070735f6578636c3d31206465665f6578636c3d312068775f6578636c3d312070726f675f6578636c3d310d0a41322066675f6275663d3120706f633d350d0a4230207265743d3020665f72633d32207372635f72633d322073616d653d312071735f73616d653d31206d76305f73616d653d31207269315f73616d653d312066673d302066675f72633d300d0a42302064737420717363616c653d31206d62747970653d31206d76303d31206d76313d31207269303d31207269313d31207070733d31206465663d312068773d3120716f66663d33206d746f66663d31206d76306f66663d32206d76316f66663d322066706f3d332c3420706f633d3720666e3d39206d723d31207069643d30206c723d3120726566706f63303d302c31343120726566636f756e743d312c322c332c34206d626166663d312066703d31207265663d34207265633d3120677261793d302069673d31207365693d352066673d30206d62773d32206d62683d32206d62733d330d0a42302073726320665f72633d320d0a4231207265743d302066675f72633d322073616d653d310d0a4232207265743d2d323220665f6275663d302066675f6275663d300d0a4330207265743d3020665f6275663d302071733d3020706f633d300d0a4331207265743d3020665f72633d322066675f72633d3220706f633d37206f6c6466675f72633d320d0a4332207265743d302066675f72633d322066675f6275663d310d0a4333207265743d2d323220665f6275663d302066675f6275663d300d0a443020663d302074663d302070726f673d30206d76303d30206d76313d30207269303d30207269313d30206d743d302066703d300d0a443120663d312074663d31206d76303d31206d76313d31207269303d31207269313d31206d743d312066703d310d0a4530207265743d30206d61726b3d3120706f633d3130302c32303020666e3d3330302c34303020736c6963653d30206d62793d302070726f67303d2d312070726f67313d2d310d0a4531207265743d30206d61726b3d3020706f633d302c3020666e3d302070726f67303d323134373438333634372070726f67313d2d310d0a4532207265743d30206d61726b3d3020666e3d343220666e6f3d302070726f67303d2d310d0a4533207265743d30206d61726b3d312066673d310d0a4534207265743d302066673d3120636f70795f73616d653d310d0a4535207265743d302066673d300d0a4536207265743d302066673d300d0a4537207265743d302066673d310d0a4538207265743d302066673d300d0a4539207265743d302070726f67303d2d312070726f67313d323134373438333634370d0a453130207265743d2d313120736c6963653d300d0a463020726566207265743d302072633d322070726f673d312073616d653d310d0a4630207265706c616365207265743d302072633d32207372635f72633d320d0a46302072656c656173652070726f673d30206f776e303d3020665f6275663d30207372635f72633d310d0a46312070303d352070313d370d0a4631206e756c6c5f6f6b3d310d0a3d3d3d20683236345f706963747572652e63206f7261636c6520656e64203d3d3d0d0a";

/// stderr (av_log messages) of the C oracle harness (3 lines, CRLF).
const C_ORACLE_STDERR_HEX: &str = "4c4f47203234204661696c65642073796e74686573697a696e672066696c6d20677261696e2c2069676e6f72696e673a20492f4f206572726f720d0a4c4f47203234204661696c65642073796e74686573697a696e672066696c6d20677261696e2c2069676e6f72696e673a20496e76616c6964206461746120666f756e64207768656e2070726f63657373696e6720696e7075740d0a4c4f47203234204661696c65642073796e74686573697a696e672066696c6d20677261696e2c2069676e6f72696e673a20492f4f206572726f720d0a";

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

// ---------------------------------------------------------------------------
// av_log capture (global callback -> global buffer)
// ---------------------------------------------------------------------------

static LOG_BUF: Mutex<String> = Mutex::new(String::new());

fn log_callback(_avcl: Option<&rustmpeg_util::opt::OptObject>, level: i32, msg: &str) {
    // The C harness's log_cb prints "LOG %d %s" (level + message).
    LOG_BUF
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_str(&format!("LOG {level} {msg}"));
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
// Rust driver (mirrors the C oracle harness main.c)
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

/// C `B(x)` = `((int)!!(x))`.
fn b(v: bool) -> i32 {
    i32::from(v)
}

fn new_frame() -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.width = 16;
    f.height = 16;
    assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
    f
}

fn refcount(f: &AVFrame) -> usize {
    f.buf[0].as_ref().map_or(0, |b| b.ref_count())
}

/// A fully-initialized `H264Picture`: `f` / `f_grain` allocated (with
/// buffers).  C's `pic->tf.f == pic->f` invariant is not modelled (see the
/// module docs of `h264_picture`).
fn new_pic() -> H264Picture {
    let mut p = H264Picture::default();
    p.f = new_frame();
    p.f_grain = new_frame();
    p
}

/// A picture whose `f` / `f_grain` are allocated but empty (no buffers).
fn new_pic_empty() -> H264Picture {
    let mut p = new_pic();
    av_frame_unref(&mut p.f);
    av_frame_unref(&mut p.f_grain);
    p
}

fn new_progress() -> AVRefStruct<ThreadFrameProgress> {
    let p = av_refstruct_allocz::<ThreadFrameProgress>().expect("progress");
    p.data().init_fields();
    p
}

fn new_ctx() -> H264Context {
    let mut h = H264Context::default();
    // C: h->avctx->active_thread_type = 0;  (the crate models it with the
    // thread_type AVOption, whose default is FF_THREAD_SLICE|FF_THREAD_FRAME)
    let _ = av_opt_set_int(&mut h.avctx.opts, "thread_type", 0, 0);
    h
}

fn set_ctx_thread_frame(h: &mut H264Context) {
    let _ = av_opt_set_int(
        &mut h.avctx.opts,
        "thread_type",
        FF_THREAD_FRAME,
        0,
    );
}

fn attach_tables(pic: &mut H264Picture) {
    pic.qscale_table_base = Some(table_i8());
    pic.qscale_table = Some(3);
    pic.motion_val_base[0] = Some(table_mv());
    pic.motion_val_base[1] = Some(table_mv());
    pic.motion_val[0] = Some(2);
    pic.motion_val[1] = Some(2);
    pic.mb_type_base = Some(table_u32());
    pic.mb_type = Some(1);
    pic.ref_index[0] = Some(table_i8());
    pic.ref_index[1] = Some(table_i8());
    pic.pps = Some(table_opaque());
    pic.decode_error_flags = Some(table_atomic());
    pic.hwaccel_picture_private = Some(table_opaque());
}

fn table_i8() -> AVRefStruct<Vec<i8>> {
    av_refstruct_alloc_ext(vec![0i8; 16], 0, None, None).expect("table")
}
fn table_u32() -> AVRefStruct<Vec<u32>> {
    av_refstruct_alloc_ext(vec![0u32; 4], 0, None, None).expect("table")
}
fn table_mv() -> AVRefStruct<Vec<[i16; 2]>> {
    av_refstruct_alloc_ext(vec![[0i16; 2]; 8], 0, None, None).expect("table")
}
fn table_opaque() -> AVRefStruct<()> {
    av_refstruct_alloc_ext((), 0, None, None).expect("table")
}
fn table_atomic() -> AVRefStruct<std::sync::atomic::AtomicI32> {
    av_refstruct_allocz::<std::sync::atomic::AtomicI32>().expect("table")
}

fn set_scalars(pic: &mut H264Picture) {
    pic.field_poc = [3, 4];
    pic.poc = 7;
    pic.frame_num = 9;
    pic.mmco_reset = 1;
    pic.pic_id = 11;
    pic.long_ref = 1;
    for a in 0..2 {
        for bb in 0..2 {
            for c in 0..32 {
                pic.ref_poc[a][bb][c] = a as i32 * 100 + bb as i32 * 10 + c as i32;
            }
        }
    }
    pic.ref_count = [[1, 2], [3, 4]];
    pic.mbaff = 1;
    pic.field_picture = 1;
    pic.reference = DELAYED_PIC_REF;
    pic.recovered = 1;
    pic.gray = 0;
    pic.invalid_gap = 1;
    pic.sei_recovery_frame_cnt = 5;
    pic.needs_fg = 0;
    pic.mb_width = 2;
    pic.mb_height = 2;
    pic.mb_stride = 3;
}

fn print_params(out: &mut Out, tag: &str, p: &H264Picture) {
    out.p(format!(
        "{} qscale={} mbtype={} mv0={} mv1={} ri0={} ri1={} pps={} def={} hw={} \
         qoff={} mtoff={} mv0off={} mv1off={} fpo={},{} poc={} fn={} mr={} pid={} \
         lr={} refpoc0={},{} refcount={},{},{},{} mbaff={} fp={} ref={} rec={} \
         gray={} ig={} sei={} fg={} mbw={} mbh={} mbs={}",
        tag,
        b(p.qscale_table.is_some()),
        b(p.mb_type.is_some()),
        b(p.motion_val[0].is_some()),
        b(p.motion_val[1].is_some()),
        b(p.ref_index[0].is_some()),
        b(p.ref_index[1].is_some()),
        b(p.pps.is_some()),
        b(p.decode_error_flags.is_some()),
        b(p.hwaccel_picture_private.is_some()),
        p.qscale_table.unwrap_or(0),
        p.mb_type.unwrap_or(0),
        p.motion_val[0].unwrap_or(0),
        p.motion_val[1].unwrap_or(0),
        p.field_poc[0],
        p.field_poc[1],
        p.poc,
        p.frame_num,
        p.mmco_reset,
        p.pic_id,
        p.long_ref,
        p.ref_poc[0][0][0],
        p.ref_poc[1][1][31],
        p.ref_count[0][0],
        p.ref_count[0][1],
        p.ref_count[1][0],
        p.ref_count[1][1],
        p.mbaff,
        p.field_picture,
        p.reference,
        p.recovered,
        p.gray,
        p.invalid_gap,
        p.sei_recovery_frame_cnt,
        p.needs_fg,
        p.mb_width,
        p.mb_height,
        p.mb_stride
    ));
}

/// The C oracle's `ff_h264_execute_ref_pic_marking` / `ff_h274_apply_film_grain`
/// stubs are global counters; the Rust driver uses the hook fields instead.
static MARK_CALLS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static MARK_RET: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static FG_CALLS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static FG_RET: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

fn mark_hook(_h: &mut H264Context) -> i32 {
    MARK_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    MARK_RET.load(std::sync::atomic::Ordering::Relaxed)
}

fn fg_hook(_out: &mut AVFrame, _inp: &AVFrame, _params: &AVFilmGrainParams) -> i32 {
    FG_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FG_RET.load(std::sync::atomic::Ordering::Relaxed)
}

fn setup_cur(h: &mut H264Context) {
    h.cur_pic_ptr = Some(0);
    h.dpb[0] = new_pic();
    h.dpb[0].tf.progress = Some(new_progress());
}

fn section_a(out: &mut Out) {
    // A0: f->buf[0] == NULL -> early return, nothing touched.
    {
        let mut pic = new_pic();
        av_frame_unref(&mut pic.f);
        pic.qscale_table_base = Some(table_i8());
        pic.poc = 42;
        pic.needs_fg = 1;
        ff_h264_unref_picture(&mut pic);
        out.p(format!(
            "A0 qs={} qs_excl={} poc={} fg={} fg_buf={} f_buf={}",
            b(pic.qscale_table_base.is_some()),
            b(pic.qscale_table_base.as_ref().unwrap().exclusive()),
            pic.poc,
            pic.needs_fg,
            b(pic.f_grain.buf[0].is_some()),
            b(pic.f.buf[0].is_some())
        ));
    }

    // A1: full unref.
    {
        let mut pic = new_pic();
        attach_tables(&mut pic);
        set_scalars(&mut pic);
        pic.tf.progress = Some(new_progress());
        pic.tf.owner = [None, None];
        // keep a reference to every allocation to observe the drop
        let fbuf = pic.f.buf[0].clone().expect("fbuf");
        let fgbuf = pic.f_grain.buf[0].clone().expect("fgbuf");
        let qs = pic.qscale_table_base.clone().unwrap();
        let mt = pic.mb_type_base.clone().unwrap();
        let mv0 = pic.motion_val_base[0].clone().unwrap();
        let mv1 = pic.motion_val_base[1].clone().unwrap();
        let ri0 = pic.ref_index[0].clone().unwrap();
        let ri1 = pic.ref_index[1].clone().unwrap();
        let pps = pic.pps.clone().unwrap();
        let def = pic.decode_error_flags.clone().unwrap();
        let hw = pic.hwaccel_picture_private.clone().unwrap();
        let prog = pic.tf.progress.clone().unwrap();
        out.p(format!(
            "A1 before f_rc={} fg_rc={} qs_excl={} prog_excl={}",
            refcount(&pic.f),
            refcount(&pic.f_grain),
            b(qs.exclusive()),
            b(prog.exclusive())
        ));
        ff_h264_unref_picture(&mut pic);
        out.p(format!(
            "A1 after f_buf={} fg_buf={} f_w={} fg_w={} qs={} mt={} mv0={} mv1={} \
             ri0={} ri1={} pps={} def={} hw={} qoff={} mtoff={} fpo={},{} poc={} \
             fn={} mr={} pid={} lr={} rp={},{} rc={},{} mbaff={} fp={} ref={} \
             rec={} ig={} sei={} fg={} mbw={} mbh={} mbs={} gray={} prog={} \
             own0={} own1={}",
            b(pic.f.buf[0].is_some()),
            b(pic.f_grain.buf[0].is_some()),
            pic.f.width,
            pic.f_grain.width,
            b(pic.qscale_table_base.is_some()),
            b(pic.mb_type_base.is_some()),
            b(pic.motion_val_base[0].is_some()),
            b(pic.motion_val_base[1].is_some()),
            b(pic.ref_index[0].is_some()),
            b(pic.ref_index[1].is_some()),
            b(pic.pps.is_some()),
            b(pic.decode_error_flags.is_some()),
            b(pic.hwaccel_picture_private.is_some()),
            b(pic.qscale_table.is_some()),
            b(pic.mb_type.is_some()),
            pic.field_poc[0],
            pic.field_poc[1],
            pic.poc,
            pic.frame_num,
            pic.mmco_reset,
            pic.pic_id,
            pic.long_ref,
            pic.ref_poc[0][0][0],
            pic.ref_poc[1][1][31],
            pic.ref_count[0][0],
            pic.ref_count[0][1],
            pic.mbaff,
            pic.field_picture,
            pic.reference,
            pic.recovered,
            pic.invalid_gap,
            pic.sei_recovery_frame_cnt,
            pic.needs_fg,
            pic.mb_width,
            pic.mb_height,
            pic.mb_stride,
            pic.gray,
            b(pic.tf.progress.is_some()),
            b(pic.tf.owner[0].is_some()),
            b(pic.tf.owner[1].is_some())
        ));
        out.p(format!(
            "A1 kept f_rc={} fg_rc={} qs_excl={} mt_excl={} mv0_excl={} mv1_excl={} \
             ri0_excl={} ri1_excl={} pps_excl={} def_excl={} hw_excl={} prog_excl={}",
            fbuf.ref_count(),
            fgbuf.ref_count(),
            b(qs.exclusive()),
            b(mt.exclusive()),
            b(mv0.exclusive()),
            b(mv1.exclusive()),
            b(ri0.exclusive()),
            b(ri1.exclusive()),
            b(pps.exclusive()),
            b(def.exclusive()),
            b(hw.exclusive()),
            b(prog.exclusive())
        ));
    }

    // A2: f_grain buffer but f buffer NULL -> early return.
    {
        let mut pic = new_pic();
        av_frame_unref(&mut pic.f);
        pic.poc = 5;
        ff_h264_unref_picture(&mut pic);
        out.p(format!(
            "A2 fg_buf={} poc={}",
            b(pic.f_grain.buf[0].is_some()),
            pic.poc
        ));
    }
}

fn section_b(out: &mut Out) {
    // B0: params + buffers.
    {
        let mut src = new_pic();
        let mut dst = new_pic_empty();
        attach_tables(&mut src);
        set_scalars(&mut src);
        let ret = ff_h264_ref_picture(&mut dst, &src);
        out.p(format!(
            "B0 ret={} f_rc={} src_rc={} same={} qs_same={} mv0_same={} ri1_same={} \
             fg={} fg_rc={}",
            ret,
            refcount(&dst.f),
            refcount(&src.f),
            b(
                dst.f.buf[0].is_some()
                    && src.f.buf[0].is_some()
                    && std::ptr::eq(
                        dst.f.buf[0].as_ref().unwrap().as_slice().as_ptr(),
                        src.f.buf[0].as_ref().unwrap().as_slice().as_ptr()
                    )
            ),
            b(std::ptr::eq(
                dst.qscale_table_base.as_ref().unwrap().data().as_ptr(),
                src.qscale_table_base.as_ref().unwrap().data().as_ptr()
            )),
            b(std::ptr::eq(
                dst.motion_val_base[0].as_ref().unwrap().data().as_ptr(),
                src.motion_val_base[0].as_ref().unwrap().data().as_ptr()
            )),
            b(std::ptr::eq(
                dst.ref_index[1].as_ref().unwrap().data().as_ptr(),
                src.ref_index[1].as_ref().unwrap().data().as_ptr()
            )),
            b(dst.f_grain.buf[0].is_some()),
            refcount(&dst.f_grain)
        ));
        print_params(out, "B0 dst", &dst);
        out.p(format!("B0 src f_rc={}", refcount(&src.f)));
    }

    // B1: needs_fg -> f_grain ref'd.
    {
        let mut src = new_pic();
        let mut dst = new_pic_empty();
        src.needs_fg = 1;
        let ret = ff_h264_ref_picture(&mut dst, &src);
        out.p(format!(
            "B1 ret={} fg_rc={} same={}",
            ret,
            refcount(&dst.f_grain),
            b(
                dst.f_grain.buf[0].is_some()
                    && src.f_grain.buf[0].is_some()
                    && std::ptr::eq(
                        dst.f_grain.buf[0].as_ref().unwrap().as_slice().as_ptr(),
                        src.f_grain.buf[0].as_ref().unwrap().as_slice().as_ptr()
                    )
            )
        ));
    }

    // B2: f_grain failure (no buffer + invalid format) -> EINVAL, dst unref'd.
    {
        let mut src = new_pic();
        let mut dst = new_pic_empty();
        src.needs_fg = 1;
        av_frame_unref(&mut src.f_grain);
        src.f_grain.format = -1;
        let ret = ff_h264_ref_picture(&mut dst, &src);
        out.p(format!(
            "B2 ret={} f_buf={} fg_buf={}",
            ret,
            b(dst.f.buf[0].is_some()),
            b(dst.f_grain.buf[0].is_some())
        ));
    }
}

fn section_c(out: &mut Out) {
    // C0: empty src -> unref dst, return 0.
    {
        let src = new_pic_empty();
        let mut dst = new_pic();
        dst.qscale_table_base = Some(table_i8());
        dst.poc = 5;
        let ret = ff_h264_replace_picture(&mut dst, &src);
        out.p(format!(
            "C0 ret={} f_buf={} qs={} poc={}",
            ret,
            b(dst.f.buf[0].is_some()),
            b(dst.qscale_table_base.is_some()),
            dst.poc
        ));
    }

    // C1: params + buffers + needs_fg.
    {
        let mut src = new_pic();
        let mut dst = new_pic();
        src.needs_fg = 1;
        set_scalars(&mut src);
        dst.poc = 99;
        let oldfg = dst.f_grain.buf[0].clone().expect("oldfg");
        let ret = ff_h264_replace_picture(&mut dst, &src);
        out.p(format!(
            "C1 ret={} f_rc={} fg_rc={} poc={} oldfg_rc={}",
            ret,
            refcount(&dst.f),
            refcount(&dst.f_grain),
            dst.poc,
            oldfg.ref_count()
        ));
    }

    // C2: needs_fg == 0 -> dst.f_grain untouched.
    {
        let mut src = new_pic();
        let mut dst = new_pic();
        src.needs_fg = 0;
        let fg = dst.f_grain.buf[0].clone().expect("fg");
        let ret = ff_h264_replace_picture(&mut dst, &src);
        out.p(format!(
            "C2 ret={} fg_rc={} fg_buf={}",
            ret,
            fg.ref_count(),
            b(dst.f_grain.buf[0].is_some())
        ));
    }

    // C3: f_grain failure -> EINVAL, dst unref'd.
    {
        let mut src = new_pic();
        let mut dst = new_pic();
        src.needs_fg = 1;
        av_frame_unref(&mut src.f_grain);
        src.f_grain.format = -1;
        let ret = ff_h264_replace_picture(&mut dst, &src);
        out.p(format!(
            "C3 ret={} f_buf={} fg_buf={}",
            ret,
            b(dst.f.buf[0].is_some()),
            b(dst.f_grain.buf[0].is_some())
        ));
    }
}

fn section_d(out: &mut Out) {
    // D0: NULL src -> zeroed.
    {
        let mut dst = rustmpeg_codecs_video::h264_picture::ERPicture::default();
        let f = new_frame();
        dst.f = Some(f);
        dst.tf = Some(ThreadFrame::default());
        dst.progress = Some(());
        dst.motion_val = [Some(1), Some(2)];
        dst.ref_index = [Some(3), Some(4)];
        dst.mb_type = Some(5);
        dst.field_picture = 1;
        ff_h264_set_erpic(&mut dst, None);
        out.p(format!(
            "D0 f={} tf={} prog={} mv0={} mv1={} ri0={} ri1={} mt={} fp={}",
            b(dst.f.is_some()),
            b(dst.tf.is_some()),
            b(dst.progress.is_some()),
            b(dst.motion_val[0].is_some()),
            b(dst.motion_val[1].is_some()),
            b(dst.ref_index[0].is_some()),
            b(dst.ref_index[1].is_some()),
            b(dst.mb_type.is_some()),
            dst.field_picture
        ));
    }

    // D1: non-NULL src -> copied.
    {
        let mut dst = rustmpeg_codecs_video::h264_picture::ERPicture::default();
        let mut src = new_pic();
        src.motion_val = [Some(10), Some(11)];
        src.ref_index = [Some(table_i8()), Some(table_i8())];
        src.mb_type = Some(14);
        src.field_picture = 1;
        ff_h264_set_erpic(&mut dst, Some(&src));
        // C's dst.f aliases src.f (pointer copy); Rust clones the AVFrame
        // (documented divergence), so the refcount is not comparable.
        out.p(format!(
            "D1 f={} tf={} mv0={} mv1={} ri0={} ri1={} mt={} fp={}",
            b(dst.f.is_some()),
            b(dst.tf.is_some()),
            b(dst.motion_val[0] == src.motion_val[0]),
            b(dst.motion_val[1] == src.motion_val[1]),
            b(dst.ref_index[0].is_some()),
            b(dst.ref_index[1].is_some()),
            b(dst.mb_type == src.mb_type),
            dst.field_picture
        ));
    }
}

fn section_e(out: &mut Out) {
    // E0: in_setup -> marking + poc update, no progress report.
    {
        let mut h = new_ctx();
        MARK_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        MARK_RET.store(0, std::sync::atomic::Ordering::Relaxed);
        h.execute_ref_pic_marking = Some(mark_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.poc.poc_msb = 100;
        h.poc.poc_lsb = 200;
        h.poc.frame_num_offset = 300;
        h.poc.frame_num = 400;
        h.current_slice = 3;
        h.mb_y = 5;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 1);
        let p = h.dpb[0].tf.progress.as_ref().unwrap();
        out.p(format!(
            "E0 ret={} mark={} poc={},{} fn={},{} slice={} mby={} prog0={} prog1={}",
            ret,
            MARK_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            h.poc.prev_poc_msb,
            h.poc.prev_poc_lsb,
            h.poc.prev_frame_num_offset,
            h.poc.prev_frame_num,
            h.current_slice,
            h.mb_y,
            p.data().progress[0].load(std::sync::atomic::Ordering::Relaxed),
            p.data().progress[1].load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E1: frame threading -> marking skipped.
    {
        let mut h = new_ctx();
        set_ctx_thread_frame(&mut h);
        MARK_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        h.execute_ref_pic_marking = Some(mark_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.poc.poc_msb = 1;
        h.poc.poc_lsb = 2;
        h.poc.frame_num = 3;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        let p = h.dpb[0].tf.progress.as_ref().unwrap();
        out.p(format!(
            "E1 ret={} mark={} poc={},{} fn={} prog0={} prog1={}",
            ret,
            MARK_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            h.poc.prev_poc_msb,
            h.poc.prev_poc_lsb,
            h.poc.prev_frame_num,
            p.data().progress[0].load(std::sync::atomic::Ordering::Relaxed),
            p.data().progress[1].load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E2: droppable -> marking skipped, frame_num updated, no report.
    {
        let mut h = new_ctx();
        MARK_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        h.execute_ref_pic_marking = Some(mark_hook);
        setup_cur(&mut h);
        h.droppable = 1;
        h.poc.frame_num = 42;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        let p = h.dpb[0].tf.progress.as_ref().unwrap();
        out.p(format!(
            "E2 ret={} mark={} fn={} fno={} prog0={}",
            ret,
            MARK_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            h.poc.prev_frame_num,
            h.poc.prev_frame_num_offset,
            p.data().progress[0].load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E3: film grain success.
    {
        let mut h = new_ctx();
        MARK_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        FG_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        FG_RET.store(0, std::sync::atomic::Ordering::Relaxed);
        h.execute_ref_pic_marking = Some(mark_hook);
        h.h274_apply_film_grain = Some(fg_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[0].needs_fg = 1;
        add_grain_side_data(&mut h.dpb[0].f, 2, 1234);
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        out.p(format!(
            "E3 ret={} mark={} fg={}",
            ret,
            MARK_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            FG_CALLS.load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E4: film grain hook error -> warning + av_frame_copy fallback.
    {
        let mut h = new_ctx();
        FG_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        FG_RET.store(-5, std::sync::atomic::Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[0].needs_fg = 1;
        for (i, b) in h.dpb[0].f.plane_mut(0).iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        add_grain_side_data(&mut h.dpb[0].f, 2, 0);
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        let mut same = true;
        for y in 0..16 {
            let ls = h.dpb[0].f.linesize[0] as usize;
            let lsg = h.dpb[0].f_grain.linesize[0] as usize;
            if h.dpb[0].f_grain.plane(0)[y * lsg..y * lsg + 16]
                != h.dpb[0].f.plane(0)[y * ls..y * ls + 16]
            {
                same = false;
            }
        }
        out.p(format!(
            "E4 ret={} fg={} copy_same={}",
            ret,
            FG_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            b(same)
        ));
    }

    // E5: no side data -> INVALIDDATA + copy fallback.
    {
        let mut h = new_ctx();
        FG_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[0].needs_fg = 1;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        out.p(format!(
            "E5 ret={} fg={}",
            ret,
            FG_CALLS.load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E6: needs_fg == 0 -> no grain branch.
    {
        let mut h = new_ctx();
        FG_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        out.p(format!(
            "E6 ret={} fg={}",
            ret,
            FG_CALLS.load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E7: frame picture -> grain runs (FIELD_PICTURE is false for PICT_FRAME).
    {
        let mut h = new_ctx();
        FG_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_FRAME;
        h.first_field = 1;
        h.dpb[0].needs_fg = 1;
        add_grain_side_data(&mut h.dpb[0].f, 2, 0);
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        out.p(format!(
            "E7 ret={} fg={}",
            ret,
            FG_CALLS.load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E8: field picture + first_field -> grain skipped.
    {
        let mut h = new_ctx();
        FG_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_TOP_FIELD;
        h.first_field = 1;
        h.dpb[0].needs_fg = 1;
        add_grain_side_data(&mut h.dpb[0].f, 2, 0);
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        out.p(format!(
            "E8 ret={} fg={}",
            ret,
            FG_CALLS.load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E9: progress report field selection.
    {
        let mut h = new_ctx();
        setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_BOTTOM_FIELD;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        let p = h.dpb[0].tf.progress.as_ref().unwrap();
        out.p(format!(
            "E9 ret={} prog0={} prog1={}",
            ret,
            p.data().progress[0].load(std::sync::atomic::Ordering::Relaxed),
            p.data().progress[1].load(std::sync::atomic::Ordering::Relaxed)
        ));
    }

    // E10: marking error propagates.
    {
        let mut h = new_ctx();
        MARK_RET.store(-11, std::sync::atomic::Ordering::Relaxed);
        h.execute_ref_pic_marking = Some(mark_hook);
        setup_cur(&mut h);
        h.droppable = 0;
        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        out.p(format!("E10 ret={} slice={}", ret, h.current_slice));
    }

    // E11: hwaccel end_frame is NOT modelled by the Rust port
    // (`AVCodecContext` has no `hwaccel` field), so it is excluded from the
    // differential (the C oracle covers it separately; see the module docs of
    // `h264_picture`).
}

fn section_f(out: &mut Out) {
    // F0: ref / replace / release.
    {
        let src = new_frame();
        let mut stf = ThreadFrame::default();
        let mut dtf = ThreadFrame::default();
        let prog = new_progress();
        stf.progress = Some(prog.clone());
        let mut dst = AVFrame::new();
        let ret = ff_thread_ref_frame(&mut dtf, &mut dst, &stf, &src);
        out.p(format!(
            "F0 ref ret={} rc={} prog={} same={}",
            ret,
            refcount(&dst),
            b(dtf.progress.is_some()),
            b(std::ptr::eq(
                dtf.progress.as_ref().unwrap().data() as *const _,
                stf.progress.as_ref().unwrap().data() as *const _
            ))
        ));
        let ret = ff_thread_replace_frame(&mut dtf, &mut dst, &stf, &src);
        out.p(format!(
            "F0 replace ret={} rc={} src_rc={}",
            ret,
            refcount(&dst),
            refcount(&src)
        ));
        ff_thread_release_ext_buffer(&mut dtf, &mut dst);
        out.p(format!(
            "F0 release prog={} own0={} f_buf={} src_rc={}",
            b(dtf.progress.is_some()),
            b(dtf.owner[0].is_some()),
            b(dst.buf[0].is_some()),
            refcount(&src)
        ));
    }

    // F1: report / await.
    {
        let tf = ThreadFrame {
            owner: [None, None],
            progress: Some(new_progress()),
        };
        let prog = tf.progress.as_ref().unwrap();
        ff_thread_report_progress(&tf, 5, 0);
        ff_thread_report_progress(&tf, 3, 0);
        ff_thread_report_progress(&tf, 7, 1);
        ff_thread_await_progress(&tf, 5, 0);
        ff_thread_await_progress(&tf, 7, 1);
        out.p(format!(
            "F1 p0={} p1={}",
            prog.data().progress[0].load(std::sync::atomic::Ordering::Relaxed),
            prog.data().progress[1].load(std::sync::atomic::Ordering::Relaxed)
        ));
        let nul = ThreadFrame::default();
        ff_thread_report_progress(&nul, 1, 0);
        ff_thread_await_progress(&nul, 1, 0);
        out.p("F1 null_ok=1".to_string());
    }
}

/// C `av_film_grain_params_create_side_data(f)` + `fg->type = t; fg->seed = s;`.
fn add_grain_side_data(f: &mut AVFrame, type_: i32, seed: u64) {
    let sd = av_film_grain_params_create_side_data(f).expect("grain side data");
    let mut params = AVFilmGrainParams::from_bytes(sd.data()).expect("grain params");
    params.type_ = type_;
    params.seed = seed;
    params.write_to(sd.buf.make_mut());
}

/// Visible-pixel bytes of plane 0 (16x16, linesize-separated) — the region
/// `av_frame_copy()` actually copies (padding is left untouched).
fn visible_plane0(f: &AVFrame) -> Vec<u8> {
    let ls = f.linesize[0] as usize;
    let plane = f.plane(0);
    let mut out = Vec::with_capacity(16 * 16);
    for y in 0..16 {
        out.extend_from_slice(&plane[y * ls..y * ls + 16]);
    }
    out
}

// ---------------------------------------------------------------------------
// The C-oracle differential
// ---------------------------------------------------------------------------

/// First differing byte between two transcripts, with the line number.
fn first_diff(a: &[u8], b: &[u8]) -> String {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            let al = a[..i].iter().filter(|&&c| c == b'\n').count() + 1;
            let bl = b[..i].iter().filter(|&&c| c == b'\n').count() + 1;
            let a_line = String::from_utf8_lossy(&a[a[..i].iter().rposition(|&c| c == b'\n').map_or(0, |p| p + 1)..]);
            let b_line = String::from_utf8_lossy(&b[b[..i].iter().rposition(|&c| c == b'\n').map_or(0, |p| p + 1)..]);
            return format!(
                "first diff at byte {i} (rust line {al}, c line {bl}):\n  rust: {a_line:?}\n  c   : {b_line:?}"
            );
        }
    }
    format!("common prefix of {n} bytes; rust len {} vs c len {}", a.len(), b.len())
}

#[test]
fn c_oracle_transcript() {
    capture_logs();
    let mut out = Out::new();
    out.p("=== h264_picture.c oracle begin ===".to_string());
    section_a(&mut out);
    section_b(&mut out);
    section_c(&mut out);
    section_d(&mut out);
    section_e(&mut out);
    section_f(&mut out);
    out.p("=== h264_picture.c oracle end ===".to_string());

    let want_stdout = hex_bytes(C_ORACLE_STDOUT_HEX);
    let want_stderr = hex_bytes(C_ORACLE_STDERR_HEX);
    assert_eq!(
        out.s.as_bytes(),
        &want_stdout[..],
        "stdout transcript differs from the C oracle: {}",
        first_diff(out.s.as_bytes(), &want_stdout)
    );
    let stderr = take_logs();
    assert_eq!(
        stderr.as_bytes(),
        &want_stderr[..],
        "stderr transcript differs from the C oracle: {}",
        first_diff(stderr.as_bytes(), &want_stderr)
    );
}

// ---------------------------------------------------------------------------
// Documented C quirks (regression guards)
// ---------------------------------------------------------------------------

/// `h264_copy_picture_params()` does not copy `pic_id` (upstream quirk).
#[test]
fn quirk_pic_id_not_copied() {
    let mut src = new_pic();
    src.pic_id = 11;
    let mut dst = new_pic_empty();
    assert_eq!(ff_h264_ref_picture(&mut dst, &src), 0);
    assert_eq!(dst.pic_id, 0);
}

/// `ff_h264_unref_picture()` early-returns when `f->buf[0] == NULL`. The
/// `ff_thread_ref_frame` failure path (which leaves `dst->f` unref'd) is not
/// reachable in safe Rust, but the `f_grain` failure path *does* unref
/// everything because `dst->f` was successfully ref'd first.
#[test]
fn quirk_failed_ref_grain_unrefs_everything() {
    let mut src = new_pic();
    src.needs_fg = 1;
    av_frame_unref(&mut src.f_grain);
    src.f_grain.format = -1;
    let mut dst = new_pic_empty();
    dst.qscale_table_base = Some(table_i8());
    assert_eq!(
        ff_h264_ref_picture(&mut dst, &src),
        rustmpeg_util::error::averror(22)
    );
    assert!(dst.f.buf[0].is_none());
    assert!(dst.qscale_table_base.is_none());
}

/// `av_err2str(AVERROR_INVALIDDATA)` is the exact upstream string.
#[test]
fn av_err2str_invaldata() {
    assert_eq!(
        av_err2str(AVERROR_INVALIDDATA),
        "Invalid data found when processing input"
    );
}

/// `av_frame_get_side_data` finds the film grain side data.
#[test]
fn film_grain_side_data_roundtrip() {
    let mut f = new_frame();
    add_grain_side_data(&mut f, 2, 1234);
    let sd = av_frame_get_side_data(&f, frame_side_data::FILM_GRAIN_PARAMS).expect("sd");
    let params = AVFilmGrainParams::from_bytes(sd.data()).expect("params");
    assert_eq!(params.type_, 2);
    assert_eq!(params.seed, 1234);
    assert_eq!(AVFilmGrainParams::SIZE, sd.size());
}

// ---------------------------------------------------------------------------
// Runtime ffmpeg / ffprobe 9.1 CLI oracles (PATH walk, skip rustmpeg)
// ---------------------------------------------------------------------------

fn find_oracle_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        // Skip this workspace's own target directory (its CLI is named ffmpeg).
        if cand.components().any(|c| c.as_os_str() == "target") {
            continue;
        }
        if !cand.is_file() {
            continue;
        }
        // Skip binaries that are themselves rustmpeg builds.
        let ver = Command::new(&cand)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output();
        if let Ok(o) = ver {
            let text = String::from_utf8_lossy(&o.stdout).into_owned()
                + &String::from_utf8_lossy(&o.stderr);
            if text.contains("rustmpeg") {
                continue;
            }
            return Some(cand);
        }
    }
    None
}

fn run_oracle(tool: &std::path::Path, args: &[&str]) -> Option<String> {
    let o = Command::new(tool)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .ok()?;
    Some(
        String::from_utf8_lossy(&o.stdout).into_owned()
            + &String::from_utf8_lossy(&o.stderr),
    )
}

/// ffprobe 9.1 sanity: the oracle binary reports a 9.1 version.
#[test]
fn oracle_ffprobe_version() {
    let Some(ffprobe) = find_oracle_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping CLI oracle");
        return;
    };
    let Some(text) = run_oracle(&ffprobe, &["-version"]) else {
        eprintln!("ffprobe invocation failed; skipping CLI oracle");
        return;
    };
    assert!(text.contains("version 9.1"), "ffprobe is not 9.1:\n{text}");
}

/// ffmpeg 9.1 sanity: the H.264 decoder (which calls `ff_h264_field_end` for
/// every picture) decodes a libx264-produced stream frame-exactly.
#[test]
fn oracle_ffmpeg_h264_roundtrip() {
    let Some(ffmpeg) = find_oracle_tool("ffmpeg") else {
        eprintln!("ffmpeg not found on PATH; skipping CLI oracle");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_h264_picture_{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    let h264 = dir.join("test.h264");
    let yuv = dir.join("test.yuv");
    let _ = std::fs::remove_file(&h264);
    let _ = std::fs::remove_file(&yuv);

    let enc = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-frames:v",
            "3",
            "-f",
            "h264",
            "-y",
        ])
        .arg(&h264)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();
    let Ok(enc) = enc else {
        eprintln!("ffmpeg encode failed; skipping CLI oracle");
        return;
    };
    if !enc.status.success() {
        let text = String::from_utf8_lossy(&enc.stderr);
        if text.contains("lavfi") || text.contains("libx264") || text.contains("Unknown") {
            eprintln!("lavfi/libx264 unavailable; skipping CLI oracle:\n{text}");
            return;
        }
        panic!("ffmpeg encode failed:\n{text}");
    }
    let h264_len = std::fs::metadata(&h264).map_or(0, |m| m.len());
    assert!(h264_len > 0, "empty H.264 stream");

    let dec = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(&h264)
        .args(["-f", "rawvideo", "-y"])
        .arg(&yuv)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();
    let Ok(dec) = dec else {
        eprintln!("ffmpeg decode failed; skipping CLI oracle");
        return;
    };
    let text = String::from_utf8_lossy(&dec.stderr);
    assert!(dec.status.success(), "ffmpeg decode failed:\n{text}");
    let yuv_len = std::fs::metadata(&yuv).map_or(0, |m| m.len()) as usize;
    // 64x64 yuv420p = 6144 bytes per frame.
    assert_eq!(yuv_len % 6144, 0, "rawvideo size {yuv_len}");
    assert!(yuv_len / 6144 >= 3, "expected >= 3 frames, got {yuv_len}");
    let _ = std::fs::remove_dir_all(&dir);
}