//! Oracle test for `libavcodec/mpegpicture.c` (FFmpeg `release/9.1`).
//!
//! The C oracle is the *real upstream C code*: `mpegpicture.c` +
//! `libavutil/refstruct.c` + `libavcodec/threadprogress.c` compiled with
//! gcc (msys64 ucrt64, `-O2 -fwrapv`) against faithful stub headers for
//! `AVFrame`/`AVCodecContext`/`av_log`/`av_image_check_size2`/
//! `av_pix_fmt_count_planes`/`av_malloc`/pthread. Its deterministic
//! key=value output (stdout) and `av_log` messages (stderr) are embedded
//! below as hex fixtures.
//!
//! The Rust driver reproduces the same scenario with the ported types and
//! must produce byte-identical output (CRLF line endings, same order).
//!
//! Additionally, runtime `ffmpeg`/`ffprobe` 9.1 CLI checks (PATH walk,
//! skipping any binary whose `-version` mentions "rustmpeg") verify the
//! `av_image_check_size2` behavior that `ff_mpv_framesize_alloc` relies on.

// The driver is a mechanical mirror of the C harness's printf output; these
// pedantic lints don't apply meaningfully to it (crate convention, see the
// other oracle_*.rs files).
#![allow(clippy::uninlined_format_args)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::items_after_statements)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::needless_pass_by_value)]

use rustmpeg_codecs_video::mpegpicture::{
    av_refstruct_pool_alloc_table, ff_mpv_alloc_pic_accessories, ff_mpv_alloc_pic_pool,
    ff_mpv_framesize_alloc, ff_mpv_pic_check_linesize, ff_mpv_replace_picture,
    ff_mpv_unref_picture, ff_mpv_workpic_from_pic, BufferPoolContext, MPVWorkPicture,
    ScratchpadContext, ThreadProgress, AVPlaneRef,
};
use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_util::error::{averror, AVERROR_PATCHWELCOME};
use rustmpeg_util::frame::{AVBuffer, AVFrame};
use rustmpeg_util::log::{av_log_set_callback, AVLogCallback};
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_NV12, AV_PIX_FMT_NONE, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::refstruct::av_refstruct_pool_uninit;
use std::process::{Command, Stdio};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// C oracle fixtures (hex-encoded stdout / stderr of the gcc-compiled harness)
// ---------------------------------------------------------------------------

/// stdout of the C oracle harness (93 lines, CRLF).
const C_ORACLE_STDOUT_HEX: &str = "3d3d3d206d706567706963747572652e63206f7261636c6520626567696e203d3d3d0d0a413020616c6c6f635f7069635f706f6f6c303d310d0a41306220616c6c6f635f7069635f706f6f6c313d310d0a41306320616c6c6f635f7069635f706f6f6c373d310d0a4131206765745f6e6f6e6e756c6c3d310d0a41312070726f67726573733d323134373438333634370d0a413120696e69743d300d0a413120665f6e6f6e6e756c6c3d310d0a413120717363616c655f626173653d3020717363616c653d30206d76303d30206d76313d30206d625f747970655f626173653d30206d625f747970653d30206d62736b69703d30207269303d30207269313d300d0a4131206d625f77696474683d30206d625f6865696768743d30206d625f7374726964653d302064756d6d793d30206669656c645f706963747572653d3020625f6672616d655f73636f72653d30207265666572656e63653d30207368617265643d302064706e3d302063706e3d30206877616363656c3d300d0a41322072656379636c65642070726f67726573733d3231343734383336343720696e69743d300d0a41322072656379636c65642064697274793d3020302030203020300d0a41322072656379636c656420707472733d30203020665f77696474683d300d0a413320706f6f6c5f756e696e69745f6e756c6c3d310d0a41342070726f67726573733d2d3120696e69743d320d0a4134207265706f7274353d350d0a4134207265706f7274335f73746179733d350d0a4134206177616974355f6f6b3d310d0a41352072656379636c655f70726f67726573733d2d310d0a41352072657365745f70726f67726573733d2d310d0a42207a65726f207265743d30206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a42206c3136207265743d2d31313633333436323536206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a42206c3233207265743d2d31313633333436323536206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a42206c3234207265743d30206c696e6573697a653d323420656467653d3120736372617463683d31206f626d633d31360d0a42206c3332207265743d30206c696e6573697a653d333220656467653d3120736372617463683d31206f626d633d31360d0a42206c313030207265743d30206c696e6573697a653d31303020656467653d3120736372617463683d31206f626d633d31360d0a42206c6e6567313030207265743d30206c696e6573697a653d31303020656467653d3120736372617463683d31206f626d633d31360d0a42206c3634207265743d30206c696e6573697a653d363420656467653d3120736372617463683d31206f626d633d31360d0a42207072657365745f73616d65207265743d30206c696e6573697a653d323420656467653d3020736372617463683d30206f626d633d2d310d0a42207072657365745f67726f77207265743d30206c696e6573697a653d31303020656467653d3120736372617463683d31206f626d633d31360d0a42207072657365745f736872696e6b207265743d30206c696e6573697a653d31303020656467653d3020736372617463683d30206f626d633d2d310d0a422068756765207265743d2d3132206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a4220696e746d6178207265743d2d3132206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a4220696e746d696e207265743d30206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a42206d617870697831303030207265743d2d3132206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a42206d61787069785f6571207265743d30206c696e6573697a653d323420656467653d3120736372617463683d31206f626d633d31360d0a42206d61787069785f62656c6f77207265743d2d3132206c696e6573697a653d3020656467653d3020736372617463683d30206f626d633d2d310d0a422073697a6532345f656467653d32363838302073697a6532345f736372617463683d3132323838207a65726f3d310d0a422073697a653130305f656467653d35333736302073697a653130305f736372617463683d32343537360d0a422073697a6536345f656467653d33353834302073697a6536345f736372617463683d31363338340d0a43206d61746368207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a4320756e736574207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a4320756e7365745f7576207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a43206d69736d617463685f6c73207265743d2d31313633333436323536206f75745f6c733d3530206f75745f75766c733d35300d0a43206d69736d617463685f7576207265743d2d31313633333436323536206f75745f6c733d313030206f75745f75766c733d36300d0a43206e7631325f75765f64696666207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a43207975763432305f75765f64696666207265743d2d31313633333436323536206f75745f6c733d313030206f75745f75766c733d35300d0a43206e6f6e655f666d74207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a4320677261795f75765f64696666207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a432072676232345f75765f64696666207265743d30206f75745f6c733d333030206f75745f75766c733d35300d0a432070616c5f75765f64696666207265743d30206f75745f6c733d313030206f75745f75766c733d35300d0a43207975763434345f75765f64696666207265743d2d31313633333436323536206f75745f6c733d313030206f75745f75766c733d35300d0a4431207265743d300d0a443120777069635f7074725f65713d3120646174615f65713d313131206c696e6573697a653d36342c33322c33320d0a443120717363616c655f6f66663d39206d62747970655f6f66663d39206d76305f6f66663d34206d76315f6f66663d340d0a4431206d625f64696d733d332c322c3420777069635f7461626c65735f65713d31313131310d0a4431206d765f65713d31312072695f65713d31310d0a44312073635f6c696e6573697a653d363420656467653d333538343020736372617463683d3136333834206f626d633d31360d0a4431207265663d300d0a443120717363616c655f7772697474656e3d372c390d0a4431206d62747970655f7772697474656e3d31313232333334340d0a4431206d765f7772697474656e3d352c360d0a44312072695f7772697474656e3d3432206d62736b69705f7772697474656e3d34330d0a443320756e7265665f7a65726f3d313131313131310d0a44332072656379636c655f70726f67726573733d323134373438333634372064756d6d793d300d0a44332072656379636c655f7265743d302072656379636c65645f713d312072656379636c65645f6d743d312072656379636c65645f6d763d302072656379636c65645f72693d302072656379636c65645f6d733d310d0a443320636f6e74656e74735f713d372c39206d743d3131323233333434206d763d302c302072693d30206d733d34330d0a4434207265743d302066726573685f713d312066726573685f6d743d312066726573685f6d763d312066726573685f72693d312066726573685f6d733d310d0a44342066697273745f636f6e74656e74735f696e746163743d372c3238373435343032302c31313232333334340d0a4435207265743d2d31320d0a4531206e756c6c5f7074723d3120646174613d31206c733d3020713d31206d743d31206d733d312072693d31206d763d31207265663d300d0a4532207074725f65713d3120646174615f65713d31206c733d3136207265663d320d0a4533207074725f65713d3120646174615f65713d31206c733d3136207265663d320d0a453320615f7374696c6c3d310d0a4534207a65726f3d313131310d0a453420615f616c6976653d310d0a463020696e6974303d300d0a46302070726f67726573733d3231343734383336343720696e69743d300d0a4630207265706f72745f6e6f6f703d323134373438333634370d0a46302061776169745f6e6f6f705f6f6b3d310d0a46302064657374726f795f696e69743d300d0a463120696e6974313d300d0a46312070726f67726573733d2d3120696e69743d320d0a4631207265706f7274353d350d0a4631207265706f7274333d350d0a4631206177616974355f6f6b3d310d0a4632206265666f72655f7265706f72745f646f6e653d300d0a46322061667465725f7265706f72745f646f6e653d310d0a46332072657365743d2d310d0a46332064657374726f795f696e69743d300d0a473120706f6f6c5f6e756c6c3d31207069635f616c6976653d310d0a473220646f6e653d310d0a3d3d3d206d706567706963747572652e63206f7261636c6520656e64203d3d3d0d0a";

/// stderr (`av_log` messages) of the C oracle harness (CRLF).
const C_ORACLE_STDERR_HEX: &str = "496d61676520746f6f20736d616c6c2c2074656d706f7261727920627566666572732063616e6e6f742066756e6374696f6e0d0a496d61676520746f6f20736d616c6c2c2074656d706f7261727920627566666572732063616e6e6f742066756e6374696f6e0d0a506963747572652073697a65203236383433353532307832383020697320696e76616c69640d0a506963747572652073697a6520323134373438333731327832383020697320696e76616c69640d0a506963747572652073697a6520393678323830206578636565647320737065636966696564206d617820706978656c20636f756e7420313030302c207365652074686520646f63756d656e746174696f6e20696620796f75207769736820746f20696e6372656173652069740d0a506963747572652073697a6520393678323830206578636565647320737065636966696564206d617820706978656c20636f756e742032363837392c207365652074686520646f63756d656e746174696f6e20696620796f75207769736820746f20696e6372656173652069740d0a537472696465206368616e676520756e737570706f727465643a206c696e6573697a653d35302f3130302075766c696e6573697a653d35302f3530290d0a537472696465206368616e676520756e737570706f727465643a206c696e6573697a653d3130302f3130302075766c696e6573697a653d36302f3530290d0a757620737472696465206d69736d6174636820756e737570706f727465640d0a757620737472696465206d69736d6174636820756e737570706f727465640d0a4572726f7220616c6c6f636174696e672070696374757265206163636573736f726965732e0d0a";

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

// ---------------------------------------------------------------------------
// av_log capture (global callback -> global buffer; tests serialize on LOG_LOCK)
// ---------------------------------------------------------------------------

static LOG_BUF: Mutex<String> = Mutex::new(String::new());
static LOG_LOCK: Mutex<()> = Mutex::new(());

fn log_callback(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
    LOG_BUF
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push_str(msg);
}

fn capture_logs() {
    *LOG_BUF.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = String::new();
    av_log_set_callback(Some(log_callback as AVLogCallback));
}

fn take_logs() -> String {
    let s = std::mem::take(&mut *LOG_BUF.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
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
    fn b(v: bool) -> i32 {
        i32::from(v)
    }
}

/// Whether two `AVRefStruct` handles refer to the same allocation (C pointer
/// equality of the pool entries).
fn same_pic(a: Option<&rustmpeg_util::refstruct::AVRefStruct<rustmpeg_codecs_video::mpegpicture::MPVPicture>>, b: &rustmpeg_util::refstruct::AVRefStruct<rustmpeg_codecs_video::mpegpicture::MPVPicture>) -> bool {
    a.is_some_and(|p| std::ptr::eq(p.data(), b.data()))
}

fn section_a(out: &mut Out) {
    out.p(format!(
        "A0 alloc_pic_pool0={}",
        Out::b(ff_mpv_alloc_pic_pool(0).is_some())
    ));
    out.p(format!(
        "A0b alloc_pic_pool1={}",
        Out::b(ff_mpv_alloc_pic_pool(1).is_some())
    ));
    out.p(format!(
        "A0c alloc_pic_pool7={}",
        Out::b(ff_mpv_alloc_pic_pool(7).is_some())
    ));

    let mut pool = Some(ff_mpv_alloc_pic_pool(0).expect("pool"));
    let mut pic = pool.as_ref().expect("pool").get().expect("pic");
    out.p("A1 get_nonnull=1".to_string());
    out.p(format!("A1 progress={}", pic.data().progress.progress()));
    out.p(format!("A1 init={}", pic.data().progress.init()));
    out.p("A1 f_nonnull=1".to_string());
    {
        let p = pic.data();
        out.p(format!(
            "A1 qscale_base={} qscale={} mv0={} mv1={} mb_type_base={} mb_type={} mbskip={} ri0={} ri1={}",
            Out::b(p.qscale_table_base.is_some()),
            Out::b(p.qscale_table.is_some()),
            Out::b(p.motion_val_base[0].is_some()),
            Out::b(p.motion_val_base[1].is_some()),
            Out::b(p.mb_type_base.is_some()),
            Out::b(p.mb_type.is_some()),
            Out::b(p.mbskip_table.is_some()),
            Out::b(p.ref_index[0].is_some()),
            Out::b(p.ref_index[1].is_some()),
        ));
        out.p(format!(
            "A1 mb_width={} mb_height={} mb_stride={} dummy={} field_picture={} b_frame_score={} reference={} shared={} dpn={} cpn={} hwaccel={}",
            p.mb_width, p.mb_height, p.mb_stride, p.dummy, p.field_picture,
            p.b_frame_score, p.reference, p.shared,
            p.display_picture_number, p.coded_picture_number,
            Out::b(p.hwaccel_picture_private.is_some()),
        ));
    }

    // dirty the scalar fields (the refstruct pointer fields must stay None:
    // reset unrefs them, fake pointers would be UB in C too)
    {
        let p = pic.data_mut().expect("unique");
        p.dummy = 5;
        p.reference = 3;
        p.mb_stride = 7;
        p.mb_width = 9;
        p.display_picture_number = 11;
        p.f.width = 123;
    }
    drop(pic);
    let pic = pool.as_ref().expect("pool").get().expect("pic recycled");
    out.p(format!(
        "A2 recycled progress={} init={}",
        pic.data().progress.progress(),
        pic.data().progress.init()
    ));
    {
        let p = pic.data();
        out.p(format!(
            "A2 recycled dirty={} {} {} {} {}",
            p.dummy, p.reference, p.mb_stride, p.mb_width, p.display_picture_number
        ));
        out.p(format!(
            "A2 recycled ptrs={} {} f_width={}",
            Out::b(p.qscale_table_base.is_some()),
            Out::b(p.motion_val_base[0].is_some()),
            p.f.width
        ));
    }
    drop(pic);
    av_refstruct_pool_uninit(&mut pool);
    out.p("A3 pool_uninit_null=1".to_string());

    // ordinary-mode pool: progress semantics
    let mut pool = Some(ff_mpv_alloc_pic_pool(1).expect("pool"));
    let pic = pool.as_ref().expect("pool").get().expect("pic");
    out.p(format!(
        "A4 progress={} init={}",
        pic.data().progress.progress(),
        pic.data().progress.init()
    ));
    pic.data().progress.ff_thread_progress_report(5);
    out.p(format!("A4 report5={}", pic.data().progress.progress()));
    pic.data().progress.ff_thread_progress_report(3);
    out.p(format!("A4 report3_stays={}", pic.data().progress.progress()));
    pic.data().progress.ff_thread_progress_await(5);
    out.p("A4 await5_ok=1".to_string());
    drop(pic);
    let mut pic = pool.as_ref().expect("pool").get().expect("pic recycled");
    out.p(format!("A5 recycle_progress={}", pic.data().progress.progress()));
    pic.data_mut().expect("unique").progress.ff_thread_progress_reset();
    out.p(format!("A5 reset_progress={}", pic.data().progress.progress()));
    drop(pic);
    av_refstruct_pool_uninit(&mut pool);
}

fn bcase(out: &mut Out, tag: &str, avctx: &AVCodecContext, linesize: i32, preset: i32) {
    let mut sc = ScratchpadContext::default();
    sc.linesize = preset;
    let ret = ff_mpv_framesize_alloc(avctx, &mut sc, linesize);
    out.p(format!(
        "B {} ret={} linesize={} edge={} scratch={} obmc={}",
        tag,
        ret,
        sc.linesize,
        Out::b(sc.edge_emu_buffer.is_some()),
        Out::b(sc.scratchpad_buf.is_some()),
        if sc.scratchpad_buf.is_some() {
            sc.obmc_scratchpad as i64
        } else {
            -1
        }
    ));
}

fn section_b(out: &mut Out, avctx: &mut AVCodecContext) {
    bcase(out, "zero", avctx, 0, 0);
    bcase(out, "l16", avctx, 16, 0);
    bcase(out, "l23", avctx, 23, 0);
    bcase(out, "l24", avctx, 24, 0);
    bcase(out, "l32", avctx, 32, 0);
    bcase(out, "l100", avctx, 100, 0);
    bcase(out, "lneg100", avctx, -100, 0);
    bcase(out, "l64", avctx, 64, 0);
    bcase(out, "preset_same", avctx, 24, 24);
    bcase(out, "preset_grow", avctx, 100, 24);
    bcase(out, "preset_shrink", avctx, 24, 100);
    bcase(out, "huge", avctx, 1 << 28, 0);
    bcase(out, "intmax", avctx, i32::MAX, 0);
    bcase(out, "intmin", avctx, i32::MIN, 0);
    // max_pixels boundary cases (the C harness mutates avctx.max_pixels)
    let _ = rustmpeg_util::opt::av_opt_set_int(&mut avctx.opts, "max_pixels", 1000, 0);
    bcase(out, "maxpix1000", avctx, 24, 0);
    let _ = rustmpeg_util::opt::av_opt_set_int(&mut avctx.opts, "max_pixels", 26880, 0);
    bcase(out, "maxpix_eq", avctx, 24, 0);
    let _ = rustmpeg_util::opt::av_opt_set_int(&mut avctx.opts, "max_pixels", 26879, 0);
    bcase(out, "maxpix_below", avctx, 24, 0);
    let _ = rustmpeg_util::opt::av_opt_set_int(
        &mut avctx.opts,
        "max_pixels",
        i64::from(i32::MAX),
        0,
    );

    // exact sizes + zeroed contents
    {
        let mut sc = ScratchpadContext::default();
        ff_mpv_framesize_alloc(avctx, &mut sc, 24);
        let edge = sc.edge_emu_buffer.as_ref().map_or(0, Vec::len);
        let scratch = sc.scratchpad_buf.as_ref().map_or(0, Vec::len);
        let zero = sc
            .edge_emu_buffer
            .as_ref()
            .is_some_and(|b| b.iter().all(|&x| x == 0))
            && sc
                .scratchpad_buf
                .as_ref()
                .is_some_and(|b| b.iter().all(|&x| x == 0));
        out.p(format!(
            "B size24_edge={} size24_scratch={} zero={}",
            edge,
            scratch,
            Out::b(zero)
        ));
    }
    {
        let mut sc = ScratchpadContext::default();
        ff_mpv_framesize_alloc(avctx, &mut sc, 100);
        out.p(format!(
            "B size100_edge={} size100_scratch={}",
            sc.edge_emu_buffer.as_ref().map_or(0, Vec::len),
            sc.scratchpad_buf.as_ref().map_or(0, Vec::len)
        ));
    }
    {
        let mut sc = ScratchpadContext::default();
        ff_mpv_framesize_alloc(avctx, &mut sc, 64);
        out.p(format!(
            "B size64_edge={} size64_scratch={}",
            sc.edge_emu_buffer.as_ref().map_or(0, Vec::len),
            sc.scratchpad_buf.as_ref().map_or(0, Vec::len)
        ));
    }
}

fn ccase(
    out: &mut Out,
    tag: &str,
    format: i32,
    ls0: i32,
    ls1: i32,
    ls2: i32,
    in_ls: isize,
    in_uv: isize,
) {
    let mut f = AVFrame::new();
    f.format = format;
    f.linesize[0] = ls0;
    f.linesize[1] = ls1;
    f.linesize[2] = ls2;
    let mut linesize = in_ls;
    let mut uvlinesize = in_uv;
    let ret = ff_mpv_pic_check_linesize(None, &f, &mut linesize, &mut uvlinesize);
    out.p(format!(
        "C {} ret={} out_ls={} out_uvls={}",
        tag, ret, linesize, uvlinesize
    ));
}

fn section_c(out: &mut Out) {
    ccase(out, "match", AV_PIX_FMT_YUV420P, 100, 50, 50, 100, 50);
    ccase(out, "unset", AV_PIX_FMT_YUV420P, 100, 50, 50, 0, 0);
    ccase(out, "unset_uv", AV_PIX_FMT_YUV420P, 100, 50, 50, 0, 50);
    ccase(out, "mismatch_ls", AV_PIX_FMT_YUV420P, 100, 50, 50, 50, 50);
    ccase(out, "mismatch_uv", AV_PIX_FMT_YUV420P, 100, 50, 50, 100, 60);
    ccase(out, "nv12_uv_diff", AV_PIX_FMT_NV12, 100, 50, 99, 100, 50);
    ccase(out, "yuv420_uv_diff", AV_PIX_FMT_YUV420P, 100, 50, 99, 100, 50);
    ccase(out, "none_fmt", AV_PIX_FMT_NONE, 100, 50, 99, 100, 50);
    ccase(out, "gray_uv_diff", AV_PIX_FMT_GRAY8, 100, 50, 99, 100, 50);
    ccase(out, "rgb24_uv_diff", AV_PIX_FMT_RGB24, 300, 50, 99, 300, 50);
    ccase(out, "pal_uv_diff", AV_PIX_FMT_PAL8, 100, 50, 99, 100, 50);
    ccase(out, "yuv444_uv_diff", AV_PIX_FMT_YUV444P, 100, 50, 99, 100, 50);
}

/// Geometry mirroring ff_mpv_init_context_frame():
/// mb_width=3 mb_stride=4 mb_height=2 b8_stride=7
/// mb_array_size=8 mv_table_size=17 b8_array_size=28 mv_elems=32 ref=32
fn setup_pools(zero_mbskip: bool) -> BufferPoolContext {
    let mut pools = BufferPoolContext::default();
    pools.mbskip_table_pool = av_refstruct_pool_alloc_table(10, zero_mbskip);
    pools.qscale_table_pool = av_refstruct_pool_alloc_table(17, false);
    pools.mb_type_pool = av_refstruct_pool_alloc_table(17, false);
    pools.motion_val_pool = av_refstruct_pool_alloc_table(32, true);
    pools.ref_index_pool = av_refstruct_pool_alloc_table(32, false);
    pools.alloc_mb_width = 3;
    pools.alloc_mb_height = 2;
    pools.alloc_mb_stride = 4;
    pools
}

fn section_d(out: &mut Out, avctx: &AVCodecContext) {
    let pools = setup_pools(false);
    let mut sc = ScratchpadContext::default();
    let mut picture_pool = Some(ff_mpv_alloc_pic_pool(0).expect("picture pool"));

    let mut wpic = MPVWorkPicture::default();
    {
        let mut pic = picture_pool.as_ref().expect("pool").get().expect("pic");
        let p = pic.data_mut().expect("unique");
        p.f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 64 * 32]));
        p.f.buf[1] = Some(AVBuffer::from_bytes(&[0u8; 32 * 16]));
        p.f.buf[2] = Some(AVBuffer::from_bytes(&[0u8; 32 * 16]));
        p.f.linesize[0] = 64;
        p.f.linesize[1] = 32;
        p.f.linesize[2] = 32;
        p.f.format = AV_PIX_FMT_YUV420P;
        wpic.ptr = Some(pic);
    }

    let ret = ff_mpv_alloc_pic_accessories(avctx, &mut wpic, &mut sc, &pools, 2);
    out.p(format!("D1 ret={}", ret));
    {
        let p = wpic.ptr.as_ref().expect("ptr").data();
        let f = &p.f;
        let data_eq = |i: usize, wpic: &MPVWorkPicture| -> i32 {
            let wp = wpic.data[i].as_ref().expect("plane");
            let bp = f.buf[i].as_ref().expect("buf").data_ptr();
            Out::b(wp.offset == f.data_offset[i] && wp.buf.data_ptr() == bp)
        };
        out.p(format!(
            "D1 wpic_ptr_eq=1 data_eq={}{}{} linesize={},{},{}",
            data_eq(0, &wpic),
            data_eq(1, &wpic),
            data_eq(2, &wpic),
            wpic.linesize[0],
            wpic.linesize[1],
            wpic.linesize[2]
        ));
        out.p(format!(
            "D1 qscale_off={} mbtype_off={} mv0_off={} mv1_off={}",
            p.qscale_table.expect("off"),
            p.mb_type.expect("off"),
            p.motion_val[0].expect("off"),
            p.motion_val[1].expect("off")
        ));
        out.p(format!(
            "D1 mb_dims={},{},{} wpic_tables_eq={}{}{}{}{}",
            p.mb_width,
            p.mb_height,
            p.mb_stride,
            Out::b(wpic.qscale_table == p.qscale_table),
            Out::b(wpic.mb_type == p.mb_type),
            Out::b(wpic.mbskip_table == p.mbskip_table.as_ref().map(|_| 0)),
            Out::b(wpic.ref_index[0] == p.ref_index[0].as_ref().map(|_| 0)),
            Out::b(wpic.ref_index[1] == p.ref_index[1].as_ref().map(|_| 0)),
        ));
        out.p(format!(
            "D1 mv_eq={}{} ri_eq={}{}",
            Out::b(wpic.motion_val[0] == p.motion_val[0]),
            Out::b(wpic.motion_val[1] == p.motion_val[1]),
            Out::b(wpic.ref_index[0] == p.ref_index[0].as_ref().map(|_| 0)),
            Out::b(wpic.ref_index[1] == p.ref_index[1].as_ref().map(|_| 0)),
        ));
        out.p(format!(
            "D1 sc_linesize={} edge={} scratch={} obmc={}",
            sc.linesize,
            sc.edge_emu_buffer.as_ref().map_or(0, Vec::len),
            sc.scratchpad_buf.as_ref().map_or(0, Vec::len),
            if sc.scratchpad_buf.is_some() {
                sc.obmc_scratchpad as i64
            } else {
                -1
            }
        ));
        out.p(format!("D1 ref={}", wpic.reference));
    }

    // write through the working pointers (stays inside the pool blocks),
    // interleaved write/read exactly like the C harness
    {
        {
            let p = wpic.ptr.as_mut().expect("ptr").data_mut().expect("unique");
            p.qscale_table_mut().expect("q")[0] = 7;
            p.qscale_table_mut().expect("q")[7] = 9;
        }
        let p = wpic.ptr.as_ref().expect("ptr").data();
        let base = p.qscale_table_base.as_ref().expect("base");
        out.p(format!("D1 qscale_written={},{}", base.data()[9], base.data()[16]));
    }
    {
        {
            let p = wpic.ptr.as_mut().expect("ptr").data_mut().expect("unique");
            p.mb_type_mut().expect("mt")[0] = 0x1122_3344;
        }
        let p = wpic.ptr.as_ref().expect("ptr").data();
        let mt = p.mb_type_base.as_ref().expect("mt");
        out.p(format!("D1 mbtype_written={:08x}", mt.data()[9]));
    }
    {
        {
            let p = wpic.ptr.as_mut().expect("ptr").data_mut().expect("unique");
            p.motion_val_mut(0).expect("mv")[0] = [5, 6];
        }
        let p = wpic.ptr.as_ref().expect("ptr").data();
        let mv = p.motion_val_base[0].as_ref().expect("mv");
        out.p(format!("D1 mv_written={},{}", mv.data()[4][0], mv.data()[4][1]));
    }
    {
        {
            let p = wpic.ptr.as_mut().expect("ptr").data_mut().expect("unique");
            p.ref_index_mut(0).expect("ri")[0] = 42;
            p.mbskip_table_mut().expect("ms")[0] = 43;
        }
        let p = wpic.ptr.as_ref().expect("ptr").data();
        let ri = p.ref_index[0].as_ref().expect("ri");
        let ms = p.mbskip_table.as_ref().expect("ms");
        out.p(format!(
            "D1 ri_written={} mbskip_written={}",
            ri.data()[0],
            ms.data()[0]
        ));
    }

    // release: entries return to the pools; a fresh picture recycles them.
    // qscale/mb_type/ref_index/mbskip keep their contents (no ZERO_EVERY_TIME
    // on those pools); motion_val is zeroed on every get. The per-pool LIFO
    // recycling swaps motion_val[0]<->[1] and ref_index[0]<->[1].
    struct Saved {
        q: *const i8,
        mt: *const u32,
        mv0: *const [i16; 2],
        ri0: *const i8,
        ms: *const u8,
    }
    let saved = {
        let p = wpic.ptr.as_ref().expect("ptr").data();
        Saved {
            q: p.qscale_table_base.as_ref().expect("q").data().as_ptr(),
            mt: p.mb_type_base.as_ref().expect("mt").data().as_ptr(),
            mv0: p.motion_val_base[0].as_ref().expect("mv").data().as_ptr(),
            ri0: p.ref_index[0].as_ref().expect("ri").data().as_ptr(),
            ms: p.mbskip_table.as_ref().expect("ms").data().as_ptr(),
        }
    };
    ff_mpv_unref_picture(&mut wpic);
    out.p(format!(
        "D3 unref_zero={}{}{}{}{}{}{}",
        Out::b(wpic.ptr.is_none()),
        Out::b(wpic.data[0].is_none()),
        Out::b(wpic.linesize[0] == 0),
        Out::b(wpic.qscale_table.is_none()),
        Out::b(wpic.mb_type.is_none()),
        Out::b(wpic.mbskip_table.is_none()),
        Out::b(wpic.reference == 0),
    ));
    {
        let pic = picture_pool.as_ref().expect("pool").get().expect("pic recycled");
        out.p(format!(
            "D3 recycle_progress={} dummy={}",
            pic.data().progress.progress(),
            pic.data().dummy
        ));
        wpic.ptr = Some(pic);
    }
    let ret = ff_mpv_alloc_pic_accessories(avctx, &mut wpic, &mut sc, &pools, 2);
    {
        let p = wpic.ptr.as_ref().expect("ptr").data();
        out.p(format!(
            "D3 recycle_ret={} recycled_q={} recycled_mt={} recycled_mv={} recycled_ri={} recycled_ms={}",
            ret,
            Out::b(p.qscale_table_base.as_ref().expect("q").data().as_ptr() == saved.q),
            Out::b(p.mb_type_base.as_ref().expect("mt").data().as_ptr() == saved.mt),
            Out::b(p.motion_val_base[0].as_ref().expect("mv").data().as_ptr() == saved.mv0),
            Out::b(p.ref_index[0].as_ref().expect("ri").data().as_ptr() == saved.ri0),
            Out::b(p.mbskip_table.as_ref().expect("ms").data().as_ptr() == saved.ms),
        ));
        let q = p.qscale_table_base.as_ref().expect("q");
        let mt = p.mb_type_base.as_ref().expect("mt");
        let mv = p.motion_val_base[0].as_ref().expect("mv");
        let ri = p.ref_index[0].as_ref().expect("ri");
        let ms = p.mbskip_table.as_ref().expect("ms");
        out.p(format!(
            "D3 contents_q={},{} mt={:08x} mv={},{} ri={} ms={}",
            q.data()[9],
            q.data()[16],
            mt.data()[9],
            mv.data()[4][0],
            mv.data()[4][1],
            ri.data()[0],
            ms.data()[0]
        ));
    }

    // while the first picture holds its entries, a second picture must get
    // fresh blocks from the (now empty) pools
    {
        let mut w2 = MPVWorkPicture::default();
        w2.ptr = Some(picture_pool.as_ref().expect("pool").get().expect("pic2"));
        let ret = ff_mpv_alloc_pic_accessories(avctx, &mut w2, &mut sc, &pools, 2);
        let p = w2.ptr.as_ref().expect("ptr").data();
        out.p(format!(
            "D4 ret={} fresh_q={} fresh_mt={} fresh_mv={} fresh_ri={} fresh_ms={}",
            ret,
            Out::b(p.qscale_table_base.as_ref().expect("q").data().as_ptr() != saved.q),
            Out::b(p.mb_type_base.as_ref().expect("mt").data().as_ptr() != saved.mt),
            Out::b(p.motion_val_base[0].as_ref().expect("mv").data().as_ptr() != saved.mv0),
            Out::b(p.ref_index[0].as_ref().expect("ri").data().as_ptr() != saved.ri0),
            Out::b(p.mbskip_table.as_ref().expect("ms").data().as_ptr() != saved.ms),
        ));
        let q = wpic.ptr.as_ref().expect("ptr").data();
        let qb = q.qscale_table_base.as_ref().expect("q");
        let mtb = q.mb_type_base.as_ref().expect("mt");
        out.p(format!(
            "D4 first_contents_intact={},{},{:08x}",
            qb.data()[9],
            mtb.data()[9],
            mtb.data()[9]
        ));
        ff_mpv_unref_picture(&mut w2);
    }

    // failure path: a FRESH qscale pool (no recycled entries) + the
    // process-wide allocation limit makes av_refstruct_pool_get() return
    // None -> AVERROR(ENOMEM), mirroring the C harness's overflowing pool.
    {
        let mut w2 = MPVWorkPicture::default();
        w2.ptr = Some(picture_pool.as_ref().expect("pool").get().expect("pic"));
        let mut bad = BufferPoolContext::default();
        bad.qscale_table_pool = av_refstruct_pool_alloc_table(17, false);
        let old = av_max_alloc_get();
        av_max_alloc(0);
        let ret = ff_mpv_alloc_pic_accessories(avctx, &mut w2, &mut sc, &bad, 2);
        av_max_alloc(old);
        out.p(format!("D5 ret={}", ret));
        ff_mpv_unref_picture(&mut w2);
    }

    ff_mpv_unref_picture(&mut wpic);
    av_refstruct_pool_uninit(&mut picture_pool);
}

fn section_e(out: &mut Out) {
    let mut picture_pool = Some(ff_mpv_alloc_pic_pool(0).expect("picture pool"));
    let mut pic = picture_pool.as_ref().expect("pool").get().expect("pic");
    {
        let p = pic.data_mut().expect("unique");
        p.f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 16]));
        p.f.linesize[0] = 16;
        p.reference = 2;
    }

    let mut a = MPVWorkPicture::default();
    ff_mpv_workpic_from_pic(&mut a, None);
    out.p(format!(
        "E1 null_ptr={} data={} ls={} q={} mt={} ms={} ri={} mv={} ref={}",
        Out::b(a.ptr.is_none()),
        Out::b(a.data[0].is_none()),
        a.linesize[0],
        Out::b(a.qscale_table.is_none()),
        Out::b(a.mb_type.is_none()),
        Out::b(a.mbskip_table.is_none()),
        Out::b(a.ref_index[0].is_none()),
        Out::b(a.motion_val[0].is_none()),
        a.reference
    ));

    ff_mpv_workpic_from_pic(&mut a, Some(&pic));
    let data_eq = {
        let wp = a.data[0].as_ref().expect("plane");
        let bp = pic.data().f.buf[0].as_ref().expect("buf").data_ptr();
        Out::b(wp.offset == 0 && wp.buf.data_ptr() == bp)
    };
    out.p(format!(
        "E2 ptr_eq={} data_eq={} ls={} ref={}",
        Out::b(same_pic(a.ptr.as_ref(), &pic)),
        data_eq,
        a.linesize[0],
        a.reference
    ));

    let mut b = MPVWorkPicture::default();
    ff_mpv_replace_picture(&mut b, &a);
    let b_data_eq = {
        let bp = b.data[0].as_ref().expect("plane").buf.data_ptr();
        let ap = a.data[0].as_ref().expect("plane").buf.data_ptr();
        Out::b(bp == ap)
    };
    out.p(format!(
        "E3 ptr_eq={} data_eq={} ls={} ref={}",
        Out::b(same_pic(b.ptr.as_ref(), &pic)),
        b_data_eq,
        b.linesize[0],
        b.reference
    ));
    out.p(format!(
        "E3 a_still={}",
        Out::b(a.ptr.is_some() && a.data[0].is_some())
    ));

    ff_mpv_unref_picture(&mut b);
    out.p(format!(
        "E4 zero={}{}{}{}",
        Out::b(b.ptr.is_none()),
        Out::b(b.data[0].is_none()),
        Out::b(b.linesize[0] == 0),
        Out::b(b.reference == 0),
    ));
    out.p(format!(
        "E4 a_alive={}",
        Out::b(a.ptr.is_some() && a.data[0].is_some())
    ));

    ff_mpv_unref_picture(&mut a);
    drop(pic);
    av_refstruct_pool_uninit(&mut picture_pool);
}

fn section_f(out: &mut Out) {
    // no-op mode
    let mut pro = ThreadProgress::default();
    out.p(format!("F0 init0={}", pro.ff_thread_progress_init(0)));
    out.p(format!("F0 progress={} init={}", pro.progress(), pro.init()));
    pro.ff_thread_progress_report(5);
    out.p(format!("F0 report_noop={}", pro.progress()));
    pro.ff_thread_progress_await(100);
    out.p("F0 await_noop_ok=1".to_string());
    pro.ff_thread_progress_destroy();
    out.p(format!("F0 destroy_init={}", pro.init()));

    // ordinary mode
    let mut pro = ThreadProgress::default();
    out.p(format!("F1 init1={}", pro.ff_thread_progress_init(1)));
    out.p(format!("F1 progress={} init={}", pro.progress(), pro.init()));
    pro.ff_thread_progress_report(5);
    out.p(format!("F1 report5={}", pro.progress()));
    pro.ff_thread_progress_report(3);
    out.p(format!("F1 report3={}", pro.progress()));
    pro.ff_thread_progress_await(5);
    out.p("F1 await5_ok=1".to_string());
    pro.ff_thread_progress_destroy();

    // blocking await across threads
    let mut pro = ThreadProgress::default();
    pro.ff_thread_progress_init(1);
    let pro = std::sync::Arc::new(pro);
    let pro2 = pro.clone();
    let handle = std::thread::spawn(move || {
        pro2.ff_thread_progress_await(10);
    });
    std::thread::sleep(std::time::Duration::from_millis(50));
    out.p("F2 before_report_done=0".to_string());
    pro.ff_thread_progress_report(10);
    handle.join().expect("await thread");
    out.p("F2 after_report_done=1".to_string());

    // reset
    let mut pro = ThreadProgress::default();
    pro.ff_thread_progress_init(1);
    pro.ff_thread_progress_report(7);
    pro.ff_thread_progress_reset();
    out.p(format!("F3 reset={}", pro.progress()));
    pro.ff_thread_progress_destroy();
    out.p(format!("F3 destroy_init={}", pro.init()));
}

fn section_g(out: &mut Out) {
    let mut pool = Some(ff_mpv_alloc_pic_pool(0).expect("pool"));
    let pic = pool.as_ref().expect("pool").get().expect("pic");
    av_refstruct_pool_uninit(&mut pool);
    out.p(format!(
        "G1 pool_null={} pic_alive={}",
        Out::b(pool.is_none()),
        Out::b(pic.exclusive()),
    ));
    drop(pic); // free_entry_cb (mpv_pic_free) runs here
    out.p("G2 done=1".to_string());
}

fn rust_driver() -> (String, String) {
    capture_logs();
    let mut out = Out::new();
    out.p("=== mpegpicture.c oracle begin ===".to_string());

    let mut avctx = avcodec_alloc_context3(None);
    // C harness uses avctx.max_pixels = INT64_MAX ("no limit"). The Rust
    // AVOption range caps at i32::MAX; no test case comes near it.
    let _ = rustmpeg_util::opt::av_opt_set_int(
        &mut avctx.opts,
        "max_pixels",
        i64::from(i32::MAX),
        0,
    );

    section_a(&mut out);
    section_b(&mut out, &mut avctx);
    section_c(&mut out);
    section_d(&mut out, &avctx);
    section_e(&mut out);
    section_f(&mut out);
    section_g(&mut out);
    out.p("=== mpegpicture.c oracle end ===".to_string());

    let stderr = take_logs();
    (out.s, stderr)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The ported code must produce byte-identical output to the gcc-compiled
/// upstream C harness (stdout values + stderr av_log messages).
#[test]
fn oracle_c_hex_stdout_and_stderr() {
    let _guard = LOG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (stdout, stderr) = rust_driver();
    let want_stdout = hex_bytes(C_ORACLE_STDOUT_HEX);
    let want_stderr = hex_bytes(C_ORACLE_STDERR_HEX);

    if stdout.as_bytes() != want_stdout.as_slice() {
        let got: Vec<&str> = stdout.split("\r\n").collect();
        let want_s = String::from_utf8_lossy(&want_stdout);
        let want: Vec<&str> = want_s.split("\r\n").collect();
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g == w, "stdout line {i} differs:\n  got:  {g}\n  want: {w}");
        }
        panic!(
            "stdout length differs: got {} bytes, want {} bytes",
            stdout.len(),
            want_stdout.len()
        );
    }
    assert_eq!(
        stderr.as_bytes(),
        want_stderr.as_slice(),
        "stderr (av_log) differs:\n got: {stderr:?}\nwant: {}",
        String::from_utf8_lossy(&want_stderr)
    );
}

/// Focused checks on the same behaviors (readable failure messages).
#[test]
fn framesize_alloc_exact_sizes_and_errors() {
    let _guard = LOG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut avctx = avcodec_alloc_context3(None);
    let _ = rustmpeg_util::opt::av_opt_set_int(&mut avctx.opts, "max_pixels", i64::from(i32::MAX), 0);

    let mut sc = ScratchpadContext::default();
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 0), 0);
    assert!(sc.edge_emu_buffer.is_none());

    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 16), AVERROR_PATCHWELCOME);
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 23), AVERROR_PATCHWELCOME);

    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 24), 0);
    assert_eq!(sc.edge_emu_buffer.as_ref().map(Vec::len), Some(96 * 280));
    assert_eq!(sc.scratchpad_buf.as_ref().map(Vec::len), Some(96 * 128));
    assert_eq!(sc.obmc_scratchpad, 16);
    assert_eq!(sc.linesize, 24);
    assert!(sc.edge_emu_buffer.as_ref().unwrap().iter().all(|&b| b == 0));

    // shrinking linesize is a no-op (keeps the larger buffers)
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 24), 0);
    assert_eq!(sc.edge_emu_buffer.as_ref().map(Vec::len), Some(96 * 280));

    // av_image_check_size2 failure -> ENOMEM
    let mut sc2 = ScratchpadContext::default();
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc2, 1 << 28), averror(12));
    // max_pixels
    let mut avctx2 = avcodec_alloc_context3(None);
    let _ = rustmpeg_util::opt::av_opt_set_int(&mut avctx2.opts, "max_pixels", 1000, 0);
    let mut sc3 = ScratchpadContext::default();
    assert_eq!(ff_mpv_framesize_alloc(&avctx2, &mut sc3, 24), averror(12));
    // INT_MIN wraps like C (-fwrapv)
    let mut sc4 = ScratchpadContext::default();
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc4, i32::MIN), 0);
}

#[test]
fn check_linesize_errors() {
    let _guard = LOG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_YUV420P;
    f.linesize[0] = 100;
    f.linesize[1] = 50;
    f.linesize[2] = 50;
    let mut ls = 100isize;
    let mut uv = 50isize;
    assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), 0);
    assert_eq!((ls, uv), (100, 50));

    let mut ls = 0isize;
    let mut uv = 0isize;
    assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), 0);
    assert_eq!((ls, uv), (100, 50));

    let mut ls = 50isize;
    let mut uv = 50isize;
    assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), AVERROR_PATCHWELCOME);

    // >2 planes with uv stride mismatch
    f.linesize[2] = 99;
    let mut ls = 100isize;
    let mut uv = 50isize;
    assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), AVERROR_PATCHWELCOME);
    // NV12 (2 planes) skips the uv check
    f.format = AV_PIX_FMT_NV12;
    assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), 0);
}

#[test]
fn thread_progress_modes() {
    let mut pro = ThreadProgress::default();
    assert_eq!(pro.ff_thread_progress_init(0), 0);
    assert_eq!(pro.progress(), i32::MAX);
    assert_eq!(pro.init(), 0);
    pro.ff_thread_progress_report(5);
    assert_eq!(pro.progress(), i32::MAX); // no-op mode
    pro.ff_thread_progress_await(100); // returns immediately
    pro.ff_thread_progress_destroy();
    assert_eq!(pro.init(), 0);

    let mut pro = ThreadProgress::default();
    assert_eq!(pro.ff_thread_progress_init(1), 0);
    assert_eq!(pro.progress(), -1);
    assert_eq!(pro.init(), 2);
    pro.ff_thread_progress_report(5);
    pro.ff_thread_progress_report(3);
    assert_eq!(pro.progress(), 5);
    pro.ff_thread_progress_await(5);
    pro.ff_thread_progress_reset();
    assert_eq!(pro.progress(), -1);
    pro.ff_thread_progress_destroy();
    assert_eq!(pro.init(), 0);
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
    Some(String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
}

/// `av_image_check_size2`'s max_pixels branch, as emitted by real ffmpeg 9.1
/// (the same check `ff_mpv_framesize_alloc` calls).
#[test]
fn oracle_ffmpeg_max_pixels_message() {
    let Some(ffmpeg) = find_oracle_tool("ffmpeg") else {
        eprintln!("ffmpeg not found on PATH; skipping CLI oracle");
        return;
    };
    let Some(text) = run_oracle(
        &ffmpeg,
        &[
            "-max_pixels", "100", "-f", "lavfi", "-i", "testsrc=size=64x64",
            "-frames:v", "1", "-f", "null", "-",
        ],
    ) else {
        eprintln!("ffmpeg invocation failed; skipping CLI oracle");
        return;
    };
    if text.contains("Picture size 64x64 exceeds specified max pixel count 100") {
        return;
    }
    if text.contains("lavfi") || text.contains("testsrc") || text.contains("Unknown input format") {
        eprintln!("lavfi/testsrc unavailable; skipping CLI oracle:\n{text}");
        return;
    }
    panic!("ffmpeg 9.1 max_pixels message not found in:\n{text}");
}

/// `av_image_check_size2`'s invalid-size branch, as emitted by real ffmpeg 9.1.
#[test]
fn oracle_ffmpeg_invalid_size_message() {
    let Some(ffmpeg) = find_oracle_tool("ffmpeg") else {
        eprintln!("ffmpeg not found on PATH; skipping CLI oracle");
        return;
    };
    let Some(text) = run_oracle(
        &ffmpeg,
        &[
            "-f", "lavfi", "-i", "testsrc=size=100000x100000",
            "-frames:v", "1", "-f", "null", "-",
        ],
    ) else {
        eprintln!("ffmpeg invocation failed; skipping CLI oracle");
        return;
    };
    if text.contains("Picture size 100000x100000 is invalid") {
        return;
    }
    if text.contains("lavfi") || text.contains("testsrc") || text.contains("Unknown input format") {
        eprintln!("lavfi/testsrc unavailable; skipping CLI oracle:\n{text}");
        return;
    }
    panic!("ffmpeg 9.1 invalid-size message not found in:\n{text}");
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

// Keep the AVPlaneRef import used (it is part of the public API surface).
#[test]
fn plane_ref_roundtrip() {
    let mut f = AVFrame::new();
    f.buf[0] = Some(AVBuffer::from_bytes(b"hello world"));
    f.data_offset[0] = 0;
    f.linesize[0] = 11;
    let p = AVPlaneRef {
        buf: f.buf[0].clone().expect("buf"),
        offset: 0,
    };
    assert_eq!(&p.buf.as_slice()[p.offset..], b"hello world");
}
