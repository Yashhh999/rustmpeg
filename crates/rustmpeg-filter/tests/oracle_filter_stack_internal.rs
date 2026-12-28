//! Oracle differential for `libavfilter/stack_internal.c` +
//! `stack_internal.h` (FFmpeg release/9.1, commit 08fe207) — the shared
//! core of the `hstack` / `vstack` / `xstack` filter family.
//!
//! # Oracle
//!
//! The golden transcript under `tests/fixtures/oracle_filter_stack_internal.txt`
//! was produced by a gcc `-O2 -fwrapv` C harness that `#include`s the
//! **verbatim** upstream `libavfilter/stack_internal.c` /
//! `stack_internal.h` (kept next to the harness as `stack_internal.c` /
//! `stack_internal.h`) exactly like `vf_stack_vaapi.c` does, with stand-in
//! hardware contexts (`DummyHWContext` / `DummyStackContext`) and the
//! `DEFINE_*_OPTIONS(vaapi)` / `DEFINE_STACK_FILTER(..., vaapi, ...)`
//! instantiations, linked against the FFmpeg 9.1 static build
//! (`/home/vscode/ffmpeg9`, `--disable-asm --enable-static --disable-shared
//! --disable-debug`).  The harness drives `stack_init` /
//! `config_comm_output` / `stack_activate` / `stack_uninit` over
//! hand-built `AVFilterContext` / `FilterLinkInternal` objects (the same
//! allocations the filter core uses) and dumps a line-oriented transcript:
//! option-table metadata, return codes, private state, regions, output
//! link fields, `FFFrameSync` state, `av_log` output (captured through
//! `av_log_set_callback`, trailing newline stripped) and the post-uninit
//! state.
//!
//! This test replays the identical 52 scenarios against
//! `rustmpeg_filter::stack_internal` and compares the transcript
//! byte-for-byte.
//!
//! The harness sources live next to this test in
//! `tests/oracle_filter_stack_internal/` (`harness.c`, the verbatim
//! `stack_internal.c` / `stack_internal.h`, and `build.sh`).  Regenerate
//! the fixture with:
//!
//! ```text
//! # from the configured FFmpeg 9.1 build tree (default /home/vscode/ffmpeg9):
//! ./tests/oracle_filter_stack_internal/build.sh
//! ```
//!
//! which runs:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
//!     -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
//!     -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
//!     -DHAVE_AV_CONFIG_H -std=c17 \
//!     harness.c -Wl,--start-group $FF9/libavfilter/libavfilter.a \
//!     $FF9/libavutil/libavutil.a $FF9/libswresample/libswresample.a \
//!     $FF9/libavcodec/libavcodec.a $FF9/libavformat/libavformat.a \
//!     $FF9/libavdevice/libavdevice.a $FF9/libswscale/libswscale.a \
//!     -Wl,--end-group -lm -lbz2 -lcurl -llzma -lz -latomic -pthread \
//!     -o harness
//! ./harness > ../fixtures/oracle_filter_stack_internal.txt
//! ```
//!
//! # Documented divergences (mirrored by the harness)
//!
//! * Option `offset` values are not printed: the C `offsetof` values are
//!   relative to the hardware-context-embedded `StackHWContext` and cannot
//!   match a Rust struct that omits the leading `HWContext` embed.
//! * The C `av_parse_color` failure path logs (`Cannot find color ...`,
//!   `Invalid 0xRRGGBB ...`) and the rustmpeg-util port does not log; the
//!   failing-fillcolor scenario is therefore excluded from the byte-exact
//!   transcript and covered by the Rust-only `fillcolor_failure_side_effect`
//!   test (the `fillcolor[3] = 255` side effect is replicated).
//! * The nondeterministic `random` / `bikeshed` fill colors
//!   (`av_get_random_seed`) are never exercised.
//! * The C harness needed stand-in source/sink contexts for the bare test
//!   links (`link_set_out_status` dereferences `link->src` / `link->dst`);
//!   the Rust link-status helpers are `Option`-safe, so the Rust links
//!   leave `src` / `dst` unset — observationally identical.

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_filter::avfilter::{
    ff_inlink_set_status, ff_outlink_get_status, AVFilter, AVFilterContext, AVFilterLink,
    FilterContextRef, FilterLinkRef,
};
use rustmpeg_filter::framesync::FFFrameSync;
use rustmpeg_filter::stack_internal::{
    hstack_options, stack_activate, stack_base_context, stack_init, stack_set_private,
    stack_uninit, vstack_options, xstack_options, StackNames, STACK_NAMES_VAAPI,
    config_comm_output,
};
use rustmpeg_util::error::AVERROR_EOF;
use rustmpeg_util::log::{av_log_set_callback, AVLogCallback};
use rustmpeg_util::opt::{AVOption, AVOptionType, OptDefaultValue, OptObject};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::rational::AVRational;

const ORACLE: &str = include_str!("fixtures/oracle_filter_stack_internal.txt");

// ------------------------------------------------------------- transcript

thread_local! {
    static OUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn push_line(s: &str) {
    OUT.with(|o| {
        let mut b = o.borrow_mut();
        b.push_str(s);
        b.push('\n');
    });
}

fn log_cb(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    let m = msg.strip_suffix('\n').unwrap_or(msg);
    push_line(&format!("LOG {level} {m}"));
}

/// The includer-side `process_frame` static (C: vf_stack_vaapi.c's callback
/// referenced by `init_framesync`).  Never invoked by these scenarios.
fn process_frame(_fs: &mut FFFrameSync) -> i32 {
    0
}

// --------------------------------------------------------------- scenarios

#[derive(Clone, Copy, Default)]
struct ScenInput {
    w: i32,
    h: i32,
    tb_num: i32,
    tb_den: i32,
    fr_num: i32,
    fr_den: i32,
    sar_num: i32,
    sar_den: i32,
}

const fn inp(
    w: i32,
    h: i32,
    tb_num: i32,
    tb_den: i32,
    fr_num: i32,
    fr_den: i32,
    sar_num: i32,
    sar_den: i32,
) -> ScenInput {
    ScenInput {
        w,
        h,
        tb_num,
        tb_den,
        fr_num,
        fr_den,
        sar_num,
        sar_den,
    }
}

struct Scenario {
    tag: &'static str,
    filter_name: &'static str,
    nb_inputs: i32,
    shortest: i32,
    tile_width: i32,
    tile_height: i32,
    grid_cols: i32,
    grid_rows: i32,
    layout: Option<&'static str>,
    fill: Option<&'static str>,
    ninputs: usize,
    do_activate: bool,
    inputs: [ScenInput; 8],
}

macro_rules! scen {
    ($tag:expr, $ff:expr, $nb:expr, $short:expr, $tw:expr, $th:expr, $gc:expr, $gr:expr,
     $lay:expr, $fill:expr, $n:expr, $act:expr, $($in:expr),* $(,)?) => {
        Scenario {
            tag: $tag,
            filter_name: $ff,
            nb_inputs: $nb,
            shortest: $short,
            tile_width: $tw,
            tile_height: $th,
            grid_cols: $gc,
            grid_rows: $gr,
            layout: $lay,
            fill: $fill,
            ninputs: $n,
            do_activate: $act,
            inputs: {
                let mut v = [ScenInput::default(); 8];
                let mut i = 0;
                $( v[i] = $in; i += 1; )*
                v
            },
        }
    };
}

fn scenarios() -> Vec<Scenario> {
    vec![
        // ---------------- hstack ----------------
        scen!("h_basic", "hstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("h_tile", "hstack_vaapi", 2, 0, 0, 240, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("h_odd", "hstack_vaapi", 2, 0, 0, 100, 0, 0, None, None, 2, true,
            inp(3, 2, 1, 25, 25, 1, 1, 1), inp(7, 5, 1, 25, 25, 1, 1, 1)),
        scen!("h_three", "hstack_vaapi", 3, 0, 0, 50, 0, 0, None, None, 3, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1),
            inp(300, 100, 1, 25, 25, 1, 1, 1)),
        scen!("h_vfr", "hstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 30, 1, 1, 1)),
        scen!("h_shortest", "hstack_vaapi", 2, 1, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("h_mixed_tb", "hstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 30, 25, 1, 1, 1)),
        scen!("h_tb_zero", "hstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, false,
            inp(640, 480, 0, 0, 25, 1, 1, 1), inp(320, 480, 0, 0, 25, 1, 1, 1)),
        scen!("h_sar", "hstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 4, 3), inp(320, 480, 1, 25, 25, 1, 16, 9)),
        // ---------------- vstack ----------------
        scen!("v_basic", "vstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(640, 320, 1, 25, 25, 1, 1, 1)),
        scen!("v_tile", "vstack_vaapi", 2, 0, 320, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(640, 320, 1, 25, 25, 1, 1, 1)),
        scen!("v_odd", "vstack_vaapi", 2, 0, 100, 0, 0, 0, None, None, 2, true,
            inp(3, 2, 1, 25, 25, 1, 1, 1), inp(7, 5, 1, 25, 25, 1, 1, 1)),
        scen!("v_vfr", "vstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(640, 320, 1, 25, 30, 1, 1, 1)),
        scen!("v_shortest", "vstack_vaapi", 2, 1, 0, 0, 0, 0, None, None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(640, 320, 1, 25, 25, 1, 1, 1)),
        // ---------------- xstack grid ----------------
        scen!("x_grid", "xstack_vaapi", 4, 0, 0, 0, 2, 2, None, None, 4, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1),
            inp(100, 200, 1, 25, 25, 1, 1, 1), inp(200, 200, 1, 25, 25, 1, 1, 1)),
        scen!("x_grid_tile", "xstack_vaapi", 4, 0, 320, 240, 2, 2, None, None, 4, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1),
            inp(100, 200, 1, 25, 25, 1, 1, 1), inp(200, 200, 1, 25, 25, 1, 1, 1)),
        scen!("x_grid_1x2", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, None, 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_grid_vfr", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, None, 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 30, 1, 1, 1)),
        scen!("x_grid_shortest", "xstack_vaapi", 2, 1, 0, 0, 2, 1, None, None, 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        // ---------------- xstack layout ----------------
        scen!("x_layout_basic", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0|w0_0"), None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_offset", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0|w0+10_h0+20"), None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_href", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0|0_h0"), None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_three", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|w0_0|0_h0"), None, 3, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1),
            inp(300, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_size", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0_320x240|w0_0"), None, 2, true,
            inp(640, 480, 1, 25, 25, 1, 1, 1), inp(320, 480, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_fwdref", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|w0+h2_0|0_0"), None, 3, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1),
            inp(50, 50, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_wspace", "xstack_vaapi", 6, 0, 0, 0, 0, 0, Some("0_0|w 5_0|0_0|0_0|0_0|0_0"), None, 6, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_wplus", "xstack_vaapi", 6, 0, 0, 0, 0, 0, Some("0_0|w+5_0|0_0|0_0|0_0|0_0"), None, 6, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_wtrail", "xstack_vaapi", 6, 0, 0, 0, 0, 0, Some("0_0|w5x_0|0_0|0_0|0_0|0_0"), None, 6, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_neg", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|-1_0|0_0"), None, 3, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_self", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("w0_0|0_0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_range", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("w2_0|0_0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_badtok", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("abc_0|0_0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_short", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_empty", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some(""), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_missing", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_badsize", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0_abc|0_0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_doublepipe", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0||0_0"), None, 2, true,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_leadingpipe", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("|0_0|0_0"), None, 2, true,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_trailingus", "xstack_vaapi", 2, 0, 0, 0, 0, 0, Some("0_0_|0_0"), None, 2, true,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_ovf_pos", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|w4294967296_0|0_0"), None, 3, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_ovf_neg", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|w-99999999999999999999_0|0_0"), None, 3, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_ovf_intmin", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|w2147483648_0|0_0"), None, 3, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_layout_ovf_h", "xstack_vaapi", 3, 0, 0, 0, 0, 0, Some("0_0|0_h4294967297_0"), None, 3, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1)),
        // ---------------- xstack init / fillcolor ----------------
        scen!("x_init_both", "xstack_vaapi", 2, 0, 0, 0, 1, 1, Some("0_0"), None, 2, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_neither", "xstack_vaapi", 3, 0, 0, 0, 0, 0, None, None, 3, false,
            inp(10, 10, 1, 25, 25, 1, 1, 1), inp(10, 10, 1, 25, 25, 1, 1, 1),
            inp(10, 10, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_auto", "xstack_vaapi", 2, 0, 0, 0, 0, 0, None, None, 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_fill_none", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, Some("none"), 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_fill_red", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, Some("red"), 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_fill_hex", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, Some("#ff000080"), 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_fill_hex0", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, Some("0x00ff0080"), 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_fill_alpha", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, Some("red@0.5"), 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
        scen!("x_init_fill_alpha_hex", "xstack_vaapi", 2, 0, 0, 0, 2, 1, None, Some("blue@0x80"), 2, true,
            inp(100, 100, 1, 25, 25, 1, 1, 1), inp(200, 100, 1, 25, 25, 1, 1, 1)),
    ]
}

// ---------------------------------------------------------- option dump

fn opt_type_name(t: AVOptionType) -> &'static str {
    match t {
        AVOptionType::INT => "INT",
        AVOptionType::BOOL => "BOOL",
        AVOptionType::STRING => "STRING",
        AVOptionType::IMAGE_SIZE => "IMAGE_SIZE",
        _ => "OTHER",
    }
}

fn dump_options(name: &str, opts: &[AVOption]) {
    push_line(&format!("opts {name} n={}", opts.len()));
    for (i, o) in opts.iter().enumerate() {
        let def = match &o.default_val {
            OptDefaultValue::Str(s) => s.clone().unwrap_or_else(|| "(null)".to_string()),
            OptDefaultValue::Int(v) => v.to_string(),
            _ => "?".to_string(),
        };
        push_line(&format!(
            "opt[{i}] name={} help={} type={} def={} min={} max={} flags=0x{:x} unit={}",
            o.name,
            o.help,
            opt_type_name(o.type_),
            def,
            o.min as i64,
            o.max as i64,
            o.flags,
            o.unit.as_deref().unwrap_or("-"),
        ));
    }
}

// ------------------------------------------------------------- runner

fn run_scenario(sc: &Scenario) {
    push_line(&format!("== {} ==", sc.tag));

    let ctx: FilterContextRef = Rc::new(RefCell::new(AVFilterContext::default()));
    {
        let mut c = ctx.borrow_mut();
        c.filter = AVFilter::new(sc.filter_name);
        c.nb_outputs = 1;
    }
    let sctx = stack_base_context();
    {
        let mut s = sctx.borrow_mut();
        s.nb_inputs = sc.nb_inputs;
        s.shortest = sc.shortest;
        s.tile_width = sc.tile_width;
        s.tile_height = sc.tile_height;
        s.nb_grid_columns = sc.grid_cols;
        s.nb_grid_rows = sc.grid_rows;
        s.layout = sc.layout.map(str::to_string);
        s.fillcolor_str = Some(sc.fill.unwrap_or("none").to_string());
    }
    stack_set_private(&ctx, sctx.clone());

    let ret = stack_init(&ctx, &STACK_NAMES_VAAPI);
    {
        let s = sctx.borrow();
        push_line(&format!(
            "init ret={} mode={} nb_inputs={} fillcolor_enable={} fillcolor={},{},{},{}",
            ret, s.mode, s.nb_inputs, s.fillcolor_enable, s.fillcolor[0], s.fillcolor[1],
            s.fillcolor[2], s.fillcolor[3],
        ));
        let pads_nb = ctx.borrow().nb_inputs;
        let mut pads_line = format!("pads nb={pads_nb}");
        for i in 0..pads_nb as usize {
            let name = ctx.borrow().input_pads[i].name.clone().unwrap_or_default();
            pads_line.push_str(&format!(" pad{i}={name}"));
        }
        push_line(&pads_line);
        push_line(&format!(
            "regions_null={} grid={},{}",
            s.regions.is_empty() as i32,
            s.nb_grid_columns,
            s.nb_grid_rows,
        ));
    }

    if ret < 0 {
        return;
    }

    assert_eq!(sc.ninputs, ctx.borrow().nb_inputs as usize);
    let mut input_links: Vec<FilterLinkRef> = Vec::new();
    for i in 0..sc.ninputs {
        let link: FilterLinkRef = Rc::new(RefCell::new(AVFilterLink::default()));
        {
            let mut l = link.borrow_mut();
            l.w = sc.inputs[i].w;
            l.h = sc.inputs[i].h;
            l.time_base = AVRational::new(sc.inputs[i].tb_num, sc.inputs[i].tb_den);
            l.sample_aspect_ratio =
                AVRational::new(sc.inputs[i].sar_num, sc.inputs[i].sar_den);
            l.format = AV_PIX_FMT_YUV420P;
            l.frame_rate = AVRational::new(sc.inputs[i].fr_num, sc.inputs[i].fr_den);
        }
        ctx.borrow_mut().inputs[i] = Some(link.clone());
        input_links.push(link);
    }

    let outlink: FilterLinkRef = Rc::new(RefCell::new(AVFilterLink::default()));
    outlink.borrow_mut().src = Some(Rc::downgrade(&ctx));
    outlink.borrow_mut().format = AV_PIX_FMT_YUV420P;
    ctx.borrow_mut().outputs.push(Some(outlink.clone()));

    let ret = config_comm_output(&outlink, process_frame);
    push_line(&format!("config ret={ret}"));
    if ret < 0 {
        stack_uninit(&ctx);
        let s = sctx.borrow();
        push_line(&format!(
            "uninit regions_null={} fsin_null={} fs_nb_in={}",
            s.regions.is_empty() as i32,
            s.fs.in_.is_empty() as i32,
            s.fs.nb_in,
        ));
        return;
    }
    {
        let s = sctx.borrow();
        for i in 0..s.nb_inputs as usize {
            let r = s.regions[i];
            push_line(&format!(
                "region{i}={},{},{},{}",
                r.x, r.y, r.width, r.height,
            ));
        }
    }
    {
        let ol = outlink.borrow();
        push_line(&format!(
            "out w={} h={} fr={}/{} sar={}/{} tb={}/{}",
            ol.w,
            ol.h,
            ol.frame_rate.num,
            ol.frame_rate.den,
            ol.sample_aspect_ratio.num,
            ol.sample_aspect_ratio.den,
            ol.time_base.num,
            ol.time_base.den,
        ));
    }
    {
        let s = sctx.borrow();
        let fs = &s.fs;
        push_line(&format!(
            "fs nb_in={} tb={}/{} sync_level={} eof={} frame_ready={} opaque={} on_event={}",
            fs.nb_in,
            fs.time_base.num,
            fs.time_base.den,
            fs.sync_level,
            fs.eof,
            fs.frame_ready,
            fs.opaque.is_some() as i32,
            fs.on_event.is_some() as i32,
        ));
        for (i, inp) in fs.in_.iter().enumerate() {
            push_line(&format!(
                "fsin{i} before={} after={} sync={} tb={}/{} state={} have_next={}",
                inp.before,
                inp.after,
                inp.sync,
                inp.time_base.num,
                inp.time_base.den,
                inp.state,
                inp.have_next,
            ));
        }
    }

    if sc.do_activate {
        for link in &input_links {
            ff_inlink_set_status(link, AVERROR_EOF);
        }
        let ret = stack_activate(&ctx);
        let s = sctx.borrow();
        push_line(&format!(
            "activate ret={} eof={} out_status={}",
            ret,
            s.fs.eof,
            ff_outlink_get_status(&outlink),
        ));
    }

    stack_uninit(&ctx);
    let s = sctx.borrow();
    push_line(&format!(
        "uninit regions_null={} fsin_null={} fs_nb_in={}",
        s.regions.is_empty() as i32,
        s.fs.in_.is_empty() as i32,
        s.fs.nb_in,
    ));
}

// --------------------------------------------------------------- runner

#[test]
fn oracle_filter_stack_internal() {
    av_log_set_callback(Some(log_cb as AVLogCallback));
    dump_options("hstack_vaapi", &hstack_options());
    dump_options("vstack_vaapi", &vstack_options());
    dump_options("xstack_vaapi", &xstack_options());
    for sc in scenarios() {
        run_scenario(&sc);
    }
    push_line("DONE");
    let out = OUT.with(|o| o.borrow().clone());
    assert_eq!(out, ORACLE);
}

// ------------------------------------------- Rust-only supplementary tests

/// The C `av_parse_color` writes `rgba[3] = 255` into the caller's buffer
/// before any failure return; the rustmpeg-util port does not write on
/// error, so `stack_init` replicates the side effect.  The C failure path
/// also logs (`Cannot find color ...`), which the rustmpeg-util port does
/// not — hence this is a Rust-only test, excluded from the byte-exact
/// transcript.
#[test]
fn fillcolor_failure_side_effect() {
    let ctx: FilterContextRef = Rc::new(RefCell::new(AVFilterContext::default()));
    ctx.borrow_mut().filter = AVFilter::new("xstack_vaapi");
    let sctx = stack_base_context();
    {
        let mut s = sctx.borrow_mut();
        s.nb_inputs = 2;
        s.fillcolor_str = Some("notacolor".to_string());
    }
    stack_set_private(&ctx, sctx.clone());
    let ret = stack_init(&ctx, &STACK_NAMES_VAAPI);
    assert_eq!(ret, 0);
    let s = sctx.borrow();
    assert_eq!(s.fillcolor_enable, 0);
    assert_eq!(s.fillcolor, [0, 0, 0, 255]);
    assert_eq!(s.regions.len(), 2);
}

/// `fs.opaque` is the private-object self-pointer (C: `sctx->fs.opaque =
/// sctx`); it must downcast back to the same `Rc<RefCell<StackBaseContext>>`.
#[test]
fn opaque_roundtrip() {
    let ctx: FilterContextRef = Rc::new(RefCell::new(AVFilterContext::default()));
    ctx.borrow_mut().filter = AVFilter::new("hstack_vaapi");
    ctx.borrow_mut().nb_outputs = 1;
    let sctx = stack_base_context();
    {
        let mut s = sctx.borrow_mut();
        s.nb_inputs = 2;
        s.fillcolor_str = Some("none".to_string());
    }
    stack_set_private(&ctx, sctx.clone());
    assert_eq!(stack_init(&ctx, &STACK_NAMES_VAAPI), 0);

    let mut links = Vec::new();
    for i in 0..2 {
        let link: FilterLinkRef = Rc::new(RefCell::new(AVFilterLink::default()));
        link.borrow_mut().w = 16 << i;
        link.borrow_mut().h = 16;
        link.borrow_mut().time_base = AVRational::new(1, 25);
        ctx.borrow_mut().inputs[i] = Some(link.clone());
        links.push(link);
    }
    let outlink: FilterLinkRef = Rc::new(RefCell::new(AVFilterLink::default()));
    outlink.borrow_mut().src = Some(Rc::downgrade(&ctx));
    ctx.borrow_mut().outputs.push(Some(outlink));
    assert_eq!(
        config_comm_output(&ctx.borrow().outputs[0].clone().unwrap(), process_frame),
        0
    );

    {
        let s = sctx.borrow();
        let opaque = s.fs.opaque.as_ref().expect("fs.opaque");
        let down = opaque
            .downcast_ref::<Rc<RefCell<rustmpeg_filter::stack_internal::StackBaseContext>>>()
            .expect("opaque type");
        assert!(Rc::ptr_eq(down, &sctx));
    }
    stack_uninit(&ctx);
    // stack_uninit clears the strong self-reference (C: raw pointer dangles).
    let priv_obj = {
        let ctx2 = ctx.borrow();
        ctx2.priv_
            .as_ref()
            .and_then(|p| {
                p.downcast_ref::<Rc<RefCell<rustmpeg_filter::stack_internal::StackBaseContext>>>()
                    .cloned()
            })
            .unwrap()
    };
    assert!(priv_obj.borrow().fs.opaque.is_none());
    let _ = links;
}

/// The per-API names are a parameter (C: the includer's macros); the QSV
/// instantiation must dispatch exactly like the VA-API one.
#[test]
fn qsv_names_dispatch() {
    let names = StackNames {
        hstack: "hstack_qsv",
        vstack: "vstack_qsv",
        xstack: "xstack_qsv",
    };
    for (filter_name, want_mode) in [
        ("hstack_qsv", 0),
        ("vstack_qsv", 1),
        ("xstack_qsv", 2),
    ] {
        let ctx: FilterContextRef = Rc::new(RefCell::new(AVFilterContext::default()));
        ctx.borrow_mut().filter = AVFilter::new(filter_name);
        let sctx = stack_base_context();
        {
            let mut s = sctx.borrow_mut();
            s.nb_inputs = 2;
            s.fillcolor_str = Some("none".to_string());
        }
        stack_set_private(&ctx, sctx.clone());
        assert_eq!(stack_init(&ctx, &names), 0, "filter {filter_name}");
        assert_eq!(sctx.borrow().mode, want_mode);
        stack_uninit(&ctx);
    }
}
