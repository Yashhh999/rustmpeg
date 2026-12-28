//! Oracle differential for `libavfilter/formats.c` (FFmpeg release/9.1).
//!
//! The golden transcript under `tests/fixtures/oracle_filter_formats.txt`
//! was produced by a gcc `-O2 -fwrapv` C harness that `#include`s the
//! verbatim upstream `libavfilter/formats.c` (commit 08fe207, kept next to
//! the harness as `formats.c`) against the FFmpeg 9.1 static build
//! (`/home/vscode/ffmpeg9`, `--disable-asm --enable-static`).  The harness
//! (see `tests/oracle_filter_formats/harness.c`) drives every function of
//! formats.c — the static merge/can_merge/print functions, the
//! mergers_video/mergers_audio/negotiate_video/negotiate_audio tables, the
//! list constructors, the reference-counting web, the ff_set_common_*
//! query_formats helpers, ff_default_query_formats and the list validity
//! checks — with deterministic inputs and dumps a line-oriented transcript.
//!
//! This test replays the identical scenario against
//! `rustmpeg_filter::formats` and compares the transcript byte-for-byte.
//!
//! Documented divergences (mirrored by the harness):
//! * The C `AVFilterFormats ***refs` pointer web is modelled with
//!   `Rc<RefCell<Option<Rc<RefCell<..>>>>>` slots; the transcript only
//!   observes list contents, counts and refcounts, which are identical.
//! * `av_log` output is captured through `av_log_set_callback()` and printed
//!   as `LOG <level> <message>` lines (trailing newline stripped).
//! * No pointer values are ever printed (ASLR).

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_filter::formats::{
    av_alpha_mode_name, av_chroma_location_name, av_color_range_name, av_color_space_name,
    av_get_pix_fmt_name, can_merge_channel_layouts, can_merge_generic, can_merge_pix_fmts,
    can_merge_sample_fmts, can_merge_samplerates, ff_add_channel_layout, ff_add_format,
    ff_all_alpha_modes, ff_all_channel_counts, ff_all_channel_layouts, ff_all_chroma_locations,
    ff_all_color_ranges, ff_all_color_spaces, ff_all_formats, ff_all_samplerates,
    ff_channel_layouts_changeref, ff_channel_layouts_ref, ff_channel_layouts_unref,
    ff_default_query_formats, ff_formats_check_alpha_modes, ff_formats_check_channel_layouts,
    ff_formats_check_chroma_locations, ff_formats_check_color_ranges, ff_formats_check_color_spaces,
    ff_formats_check_pixel_formats, ff_formats_check_sample_formats, ff_formats_check_sample_rates,
    ff_formats_changeref, ff_formats_pixdesc_filter, ff_formats_ref, ff_formats_unref,
    ff_filter_get_negotiation, ff_make_channel_layout_list, ff_make_format_list,
    ff_make_formats_list_singleton, ff_make_pixel_format_list, ff_make_sample_format_list,
    ff_planar_sample_fmts, ff_pixfmt_is_in, ff_set_common_all_alpha_modes,
    ff_set_common_all_alpha_modes2, ff_set_common_all_channel_counts,
    ff_set_common_all_channel_counts2, ff_set_common_all_chroma_locations,
    ff_set_common_all_chroma_locations2, ff_set_common_all_color_ranges,
    ff_set_common_all_color_ranges2, ff_set_common_all_color_spaces,
    ff_set_common_all_color_spaces2, ff_set_common_all_samplerates,
    ff_set_common_all_samplerates2, ff_set_common_alpha_modes_from_list,
    ff_set_common_alpha_modes_from_list2, ff_set_common_channel_layouts,
    ff_set_common_channel_layouts2, ff_set_common_channel_layouts_from_list,
    ff_set_common_channel_layouts_from_list2, ff_set_common_chroma_locations_from_list,
    ff_set_common_chroma_locations_from_list2, ff_set_common_color_ranges_from_list,
    ff_set_common_color_ranges_from_list2, ff_set_common_color_spaces_from_list,
    ff_set_common_color_spaces_from_list2, ff_set_common_formats, ff_set_common_formats2,
    ff_set_common_formats_from_list, ff_set_common_formats_from_list2,
    ff_set_common_samplerates, ff_set_common_samplerates2, ff_set_common_samplerates_from_list,
    ff_set_common_samplerates_from_list2, ff_set_pixel_formats_from_list,
    ff_set_pixel_formats_from_list2, ff_set_sample_formats_from_list,
    ff_set_sample_formats_from_list2, merge_channel_layouts, merge_generic, merge_pix_fmts,
    merge_sample_fmts, merge_samplerates, print_alpha_mode_name, print_channel_layout_desc,
    print_chroma_location_name, print_color_range_name, print_color_space_name,
    print_get_pix_fmt_name, print_get_sample_fmt_name, print_sample_rate, AVFilterChannelLayouts,
    AVFilterContext, AVFilterFormats, AVFilterFormatsConfig, AVFilterLink, AVFilterNegotiation,
    ChannelLayoutsListRef, ChannelLayoutsSlot, FFFilter, FFFilterFormats, FormatsListRef, FormatsSlot,
    MergerList, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_NONE,
    AV_SAMPLE_FMT_NONE, AVCOL_RANGE_JPEG, AVCOL_RANGE_MPEG, AVCOL_RANGE_NB, AVCOL_SPC_BT709,
    AVCOL_SPC_FCC, AVCOL_SPC_NB, AVCOL_SPC_RESERVED, AVCOL_SPC_UNSPECIFIED, AVALPHA_MODE_NB,
    AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_STRAIGHT, AVCHROMA_LOC_CENTER, AVCHROMA_LOC_LEFT,
    AVCHROMA_LOC_NB, FF_FILTER_FORMATS_PASSTHROUGH, FF_FILTER_FORMATS_PIXFMT_LIST,
    FF_FILTER_FORMATS_QUERY_FUNC, FF_FILTER_FORMATS_SAMPLEFMTS_LIST,
    FF_FILTER_FORMATS_SINGLE_PIXFMT, FF_FILTER_FORMATS_SINGLE_SAMPLEFMT,
};
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::frame::{AVChannelCustom, AVChannelLayout, AV_CHANNEL_ORDER_CUSTOM,
                           AV_CHANNEL_ORDER_UNSPEC};
use rustmpeg_util::log::{av_log_set_callback, AVLogCallback};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8, AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUVA420P,
};
use rustmpeg_util::samplefmt::{AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P};

/// `AV_PIX_FMT_VAAPI` (44) — not exported by rustmpeg-util.
const AV_PIX_FMT_VAAPI: i32 = 44;
/// `AV_PIX_FMT_FLAG_RGB` / `AV_PIX_FMT_NB` from rustmpeg-util.
const AV_PIX_FMT_FLAG_RGB: u64 = 1 << 5;
const AV_PIX_FMT_NB: i32 = 270;

const ORACLE: &str = include_str!("fixtures/oracle_filter_formats.txt");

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

// --------------------------------------------------------------- helpers

fn dump_fmts(tag: &str, f: Option<&FormatsListRef>) {
    let Some(f) = f else {
        push_line(&format!("{tag} (null)"));
        return;
    };
    let fb = f.borrow();
    let mut s = format!("{} nb={} refcount={}:", tag, fb.nb_formats, fb.refcount);
    for i in 0..fb.nb_formats as usize {
        s.push_str(&format!(" {}", fb.formats[i]));
    }
    push_line(&s);
}

fn dump_cl(tag: &str, f: Option<&ChannelLayoutsListRef>) {
    let Some(f) = f else {
        push_line(&format!("{tag} (null)"));
        return;
    };
    let fb = f.borrow();
    let mut s = format!(
        "{} nb={} all={} counts={} refcount={}:",
        tag, fb.nb_channel_layouts, fb.all_layouts, fb.all_counts, fb.refcount
    );
    for i in 0..fb.nb_channel_layouts.max(0) as usize {
        let mut bp = AVBPrint::default();
        let _ = fb.channel_layouts[i].describe_bprint(&mut bp);
        s.push_str(&format!(" [{}]", bp.to_string_lossy()));
    }
    push_line(&s);
}

fn dump_cfg(tag: &str, cfg: &AVFilterFormatsConfig) {
    {
        let slot = cfg.formats.borrow();
        match slot.as_ref() {
            Some(list) => dump_fmts(&format!("{tag} formats=f"), Some(list)),
            None => push_line(&format!("{tag} formats=f (null)")),
        }
    }
    {
        let slot = cfg.samplerates.borrow();
        match slot.as_ref() {
            Some(list) => dump_fmts(&format!("{tag} samplerates=s"), Some(list)),
            None => push_line(&format!("{tag} samplerates=s (null)")),
        }
    }
    {
        let slot = cfg.channel_layouts.borrow();
        match slot.as_ref() {
            Some(list) => dump_cl(&format!("{tag} channel_layouts=c"), Some(list)),
            None => push_line(&format!("{tag} channel_layouts=c (null)")),
        }
    }
    {
        let slot = cfg.color_spaces.borrow();
        match slot.as_ref() {
            Some(list) => dump_fmts(&format!("{tag} color_spaces=cs"), Some(list)),
            None => push_line(&format!("{tag} color_spaces=cs (null)")),
        }
    }
    {
        let slot = cfg.color_ranges.borrow();
        match slot.as_ref() {
            Some(list) => dump_fmts(&format!("{tag} color_ranges=cr"), Some(list)),
            None => push_line(&format!("{tag} color_ranges=cr (null)")),
        }
    }
    {
        let slot = cfg.alpha_modes.borrow();
        match slot.as_ref() {
            Some(list) => dump_fmts(&format!("{tag} alpha_modes=am"), Some(list)),
            None => push_line(&format!("{tag} alpha_modes=am (null)")),
        }
    }
    {
        let slot = cfg.chroma_locations.borrow();
        match slot.as_ref() {
            Some(list) => dump_fmts(&format!("{tag} chroma_locations=cl"), Some(list)),
            None => push_line(&format!("{tag} chroma_locations=cl (null)")),
        }
    }
}

fn print_list_via<F: FnOnce(&mut AVBPrint)>(tag: &str, f: F) {
    let mut bp = AVBPrint::default();
    f(&mut bp);
    let mut ret: Option<String> = None;
    bp.av_bprint_finalize_string(Some(&mut ret));
    push_line(&format!("{tag} [{}]", ret.unwrap_or_default()));
}

fn make_native(mask: u64) -> AVChannelLayout {
    AVChannelLayout::from_mask(mask).unwrap_or_default()
}

fn make_custom(nb: i32, ids: &[i32]) -> AVChannelLayout {
    AVChannelLayout {
        order: AV_CHANNEL_ORDER_CUSTOM,
        nb_channels: nb,
        mask: 0,
        map: ids
            .iter()
            .map(|&id| AVChannelCustom {
                id,
                name: String::new(),
            })
            .collect(),
    }
}

const AV_CH_LAYOUT_MONO: u64 = 4;
const AV_CH_LAYOUT_STEREO: u64 = 3;
/// `AV_CH_LAYOUT_5POINT1` = 5POINT0 (side) | LFE = 0x60f.
const AV_CH_LAYOUT_5POINT1: u64 = 0x60f;
const AV_CHAN_FRONT_LEFT: i32 = 0;
const AV_CHAN_FRONT_RIGHT: i32 = 1;
const AV_CHAN_FRONT_CENTER: i32 = 2;

struct TestCtx {
    ctx: AVFilterContext,
    in0: Rc<RefCell<AVFilterLink>>,
    in1: Rc<RefCell<AVFilterLink>>,
    out0: Rc<RefCell<AVFilterLink>>,
    out1: Rc<RefCell<AVFilterLink>>,
}

fn testctx_init(nb_in: usize, nb_out: usize, in_type: i32, out_type: i32) -> TestCtx {
    let in0 = Rc::new(RefCell::new(AVFilterLink {
        type_: in_type,
        ..Default::default()
    }));
    let in1 = Rc::new(RefCell::new(AVFilterLink {
        type_: in_type,
        ..Default::default()
    }));
    let out0 = Rc::new(RefCell::new(AVFilterLink {
        type_: out_type,
        ..Default::default()
    }));
    let out1 = Rc::new(RefCell::new(AVFilterLink {
        type_: out_type,
        ..Default::default()
    }));
    let mut ctx = AVFilterContext::default();
    ctx.inputs = vec![
        if nb_in > 0 { Some(in0.clone()) } else { None },
        if nb_in > 1 { Some(in1.clone()) } else { None },
    ];
    ctx.outputs = vec![
        if nb_out > 0 { Some(out0.clone()) } else { None },
        if nb_out > 1 { Some(out1.clone()) } else { None },
    ];
    ctx.nb_inputs = nb_in as u32;
    ctx.nb_outputs = nb_out as u32;
    TestCtx {
        ctx,
        in0,
        in1,
        out0,
        out1,
    }
}

fn new_fmts_slot() -> FormatsSlot {
    FormatsSlot::default()
}
fn new_cl_slot() -> ChannelLayoutsSlot {
    ChannelLayoutsSlot::default()
}

// ------------------------------------------------------------ section 1

const PIX_NAMES: [i32; 6] = [
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_RGB24,
    AV_PIX_FMT_VAAPI,
    AV_PIX_FMT_NONE,
    AV_PIX_FMT_NB,
    -5,
];
const SMP_NAMES: [i32; 4] = [0, 6, 13, -1];

fn section_names() {
    push_line("== names ==");
    for &p in &PIX_NAMES {
        push_line(&format!(
            "pix_name {p} {}",
            av_get_pix_fmt_name(p).unwrap_or("(null)")
        ));
    }
    for &s in &SMP_NAMES {
        push_line(&format!(
            "smp_name {s} {}",
            rustmpeg_util::samplefmt::av_get_sample_fmt_name(s).unwrap_or("(null)")
        ));
    }
    for i in -1..=AVCOL_SPC_NB {
        push_line(&format!(
            "csp_name {i} {}",
            av_color_space_name(i).unwrap_or("(null)")
        ));
    }
    for i in -1..=AVCOL_RANGE_NB {
        push_line(&format!(
            "range_name {i} {}",
            av_color_range_name(i).unwrap_or("(null)")
        ));
    }
    for i in -1..=AVCHROMA_LOC_NB {
        push_line(&format!(
            "chroma_name {i} {}",
            av_chroma_location_name(i).unwrap_or("(null)")
        ));
    }
    for i in -1..=AVALPHA_MODE_NB {
        push_line(&format!(
            "alpha_name {i} {}",
            av_alpha_mode_name(i).unwrap_or("(null)")
        ));
    }
}

// ------------------------------------------------------------ section 2

fn section_make() {
    const EMPTY: &[i32] = &[-1];
    const ONE: &[i32] = &[AV_PIX_FMT_YUV420P, -1];
    const MANY: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_RGB24, -1];
    const SMP: &[i32] = &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_FLTP, -1];
    const PIX: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12, AV_PIX_FMT_NONE];

    push_line("== make ==");
    dump_fmts("empty", ff_make_format_list(EMPTY).as_ref());
    dump_fmts("one", ff_make_format_list(ONE).as_ref());
    dump_fmts("many", ff_make_format_list(MANY).as_ref());
    dump_fmts("smp", ff_make_sample_format_list(SMP).as_ref());
    dump_fmts("pix", ff_make_pixel_format_list(PIX).as_ref());
    dump_fmts(
        "singleton",
        ff_make_formats_list_singleton(AV_PIX_FMT_YUV444P).as_ref(),
    );

    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let mono = make_native(AV_CH_LAYOUT_MONO);
    let custom2 = make_custom(2, &[AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT]);
    let cls = vec![stereo.clone(), mono, custom2, AVChannelLayout::default()];
    let cl = ff_make_channel_layout_list(&cls).unwrap();
    dump_cl("cl", Some(&cl));

    let mut f: Option<Rc<RefCell<AVFilterFormats>>> = None;
    ff_add_format(&mut f, AV_PIX_FMT_YUV420P as i64);
    ff_add_format(&mut f, AV_PIX_FMT_YUV444P as i64);
    ff_add_format(&mut f, 0x1122334455667788);
    dump_fmts("add", f.as_ref());

    let mut cl2: Option<Rc<RefCell<AVFilterChannelLayouts>>> = None;
    ff_add_channel_layout(&mut cl2, &stereo);
    let cl51 = make_native(AV_CH_LAYOUT_5POINT1);
    ff_add_channel_layout(&mut cl2, &cl51);
    dump_cl("cladd", cl2.as_ref());

    dump_fmts("all_video", ff_all_formats(AVMEDIA_TYPE_VIDEO).as_ref());
    dump_fmts("all_audio", ff_all_formats(AVMEDIA_TYPE_AUDIO).as_ref());
    dump_fmts("all_unknown", ff_all_formats(AVMEDIA_TYPE_UNKNOWN).as_ref());
    dump_fmts("all_data", ff_all_formats(AVMEDIA_TYPE_DATA).as_ref());

    dump_fmts("pixdesc_00", ff_formats_pixdesc_filter(0, 0).as_ref());
    dump_fmts(
        "pixdesc_planar",
        ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_PLANAR as u32, 0).as_ref(),
    );
    dump_fmts(
        "pixdesc_rejplanar",
        ff_formats_pixdesc_filter(0, AV_PIX_FMT_FLAG_PLANAR as u32).as_ref(),
    );
    dump_fmts(
        "pixdesc_alpha",
        ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_ALPHA as u32, 0).as_ref(),
    );
    dump_fmts(
        "pixdesc_hwaccel",
        ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_HWACCEL as u32, 0).as_ref(),
    );
    dump_fmts(
        "pixdesc_rgb",
        ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_RGB as u32, 0).as_ref(),
    );

    dump_fmts("planar", ff_planar_sample_fmts().as_ref());
    dump_fmts("all_rates", ff_all_samplerates().as_ref());
    dump_cl("all_cl", ff_all_channel_layouts().as_ref());
    dump_cl("all_counts", ff_all_channel_counts().as_ref());
    dump_fmts("all_csp", ff_all_color_spaces().as_ref());
    dump_fmts("all_range", ff_all_color_ranges().as_ref());
    dump_fmts("all_alpha", ff_all_alpha_modes().as_ref());
    dump_fmts("all_chroma", ff_all_chroma_locations().as_ref());

    push_line(&format!(
        "is_in {} {} {}",
        ff_pixfmt_is_in(AV_PIX_FMT_YUV420P, MANY),
        ff_pixfmt_is_in(AV_PIX_FMT_GRAY8, MANY),
        ff_pixfmt_is_in(AV_PIX_FMT_NONE, MANY)
    ));
}

// ------------------------------------------------------------ section 3

fn section_refs() {
    const MANY: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
    push_line("== refs ==");
    let f = ff_make_format_list(MANY).unwrap();
    let r1 = new_fmts_slot();
    let r2 = new_fmts_slot();
    let r3 = new_fmts_slot();
    push_line(&format!("ref1={}", ff_formats_ref(&f, &r1)));
    dump_fmts("after_ref1", Some(&f));
    push_line(&format!(
        "r1==f {}",
        r1.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));
    push_line(&format!("ref2={}", ff_formats_ref(&f, &r2)));
    push_line(&format!("ref3={}", ff_formats_ref(&f, &r3)));
    dump_fmts("after_ref3", Some(&f));

    ff_formats_unref(&r2);
    dump_fmts("after_unref_r2", Some(&f));
    push_line(&format!("r2 null {}", r2.borrow().is_none() as i32));
    ff_formats_unref(&r1);
    dump_fmts("after_unref_r1", Some(&f));
    ff_formats_unref(&r3);
    push_line(&format!("r3 null {}", r3.borrow().is_none() as i32));

    // unref a NULL slot is a no-op
    ff_formats_unref(&r1);
    push_line(&format!("r1 null {}", r1.borrow().is_none() as i32));

    // changeref (fresh list)
    let f = ff_make_format_list(MANY).unwrap();
    ff_formats_ref(&f, &r1);
    ff_formats_ref(&f, &r2);
    ff_formats_changeref(&r1, &r3);
    push_line(&format!(
        "changeref r1 null {} r3==f {}",
        r1.borrow().is_none() as i32,
        r3.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));
    dump_fmts("after_changeref", Some(&f));
    ff_formats_unref(&r2);
    ff_formats_unref(&r3);

    // channel layouts refs
    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let cls = vec![stereo, AVChannelLayout::default()];
    let cl = ff_make_channel_layout_list(&cls).unwrap();
    let c1 = new_cl_slot();
    let c2 = new_cl_slot();
    push_line(&format!("clref1={}", ff_channel_layouts_ref(&cl, &c1)));
    push_line(&format!("clref2={}", ff_channel_layouts_ref(&cl, &c2)));
    dump_cl("cl_after_refs", Some(&cl));
    {
        let c3 = new_cl_slot();
        ff_channel_layouts_changeref(&c1, &c3);
        push_line(&format!(
            "cl changeref c1 null {} c3==cl {}",
            c1.borrow().is_none() as i32,
            c3.borrow().as_ref().map(|x| Rc::ptr_eq(x, &cl)).unwrap_or(false) as i32
        ));
        dump_cl("cl_after_changeref", Some(&cl));
        ff_channel_layouts_unref(&c3);
    }
    // note: changeref on a NULL slot is UB in C (derefs *oldref), not tested
    ff_channel_layouts_unref(&c2);
    ff_channel_layouts_unref(&c1);
}

// ------------------------------------------------------------ section 4

fn merge_case(
    tag: &str,
    a_fmts: &[i32],
    b_fmts: &[i32],
    media_type: i32,
    check: bool,
) {
    let a = ff_make_format_list(a_fmts).unwrap();
    let b = ff_make_format_list(b_fmts).unwrap();
    let ra = new_fmts_slot();
    let rb = new_fmts_slot();
    ff_formats_ref(&a, &ra);
    ff_formats_ref(&b, &rb);
    let ret = if media_type == AVMEDIA_TYPE_VIDEO {
        if check {
            can_merge_pix_fmts(&a, &b)
        } else {
            merge_pix_fmts(&a, &b)
        }
    } else if media_type == AVMEDIA_TYPE_AUDIO {
        if check {
            can_merge_sample_fmts(&a, &b)
        } else {
            merge_sample_fmts(&a, &b)
        }
    } else if check {
        can_merge_generic(&a, &b)
    } else {
        merge_generic(&a, &b)
    };
    push_line(&format!("{tag} ret={ret}"));
    if !check && ret == 1 {
        let survivor = ra.borrow().clone().unwrap();
        dump_fmts("  survivor", Some(&survivor));
        push_line(&format!(
            "  ra==a {} ra==b {}",
            Rc::ptr_eq(&survivor, &a) as i32,
            Rc::ptr_eq(&survivor, &b) as i32
        ));
    }
    if ra.borrow().is_some() {
        ff_formats_unref(&ra);
    }
    if rb.borrow().is_some() {
        ff_formats_unref(&rb);
    }
}

fn section_merge_formats() {
    const YUV: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
    const RGB: &[i32] = &[AV_PIX_FMT_RGB24, AV_PIX_FMT_BGR24, -1];
    const YUV_RGB: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_RGB24, -1];
    const YUVA: &[i32] = &[AV_PIX_FMT_YUVA420P, -1];
    const YUV_GRAY: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_GRAY8, -1];
    const RGB_GRAY: &[i32] = &[AV_PIX_FMT_RGB24, AV_PIX_FMT_GRAY8, -1];
    const SAME: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
    const EMPTY: &[i32] = &[-1];
    const SMP_A: &[i32] = &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, -1];
    const SMP_B: &[i32] = &[AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_FLTP, -1];
    const CSP_A: &[i32] = &[AVCOL_SPC_BT709, AVCOL_SPC_UNSPECIFIED, -1];
    const CSP_B: &[i32] = &[AVCOL_SPC_BT709, AVCOL_SPC_FCC, -1];

    push_line("== merge formats ==");
    merge_case("pix_intersect", YUV, YUV_RGB, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_disjoint", YUV, RGB, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_same", YUV, SAME, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_subset", YUV, YUV_RGB, AVMEDIA_TYPE_VIDEO, true);
    merge_case("pix_empty_a", EMPTY, YUV, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_empty_b", YUV, EMPTY, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_empty_both", EMPTY, EMPTY, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_alpha_loss", YUVA, YUV_GRAY, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_alpha_keep", YUVA, YUVA, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_chroma_loss", YUV_GRAY, RGB_GRAY, AVMEDIA_TYPE_VIDEO, false);
    merge_case("pix_chroma_keep", YUV, RGB, AVMEDIA_TYPE_VIDEO, true);
    merge_case("smp_intersect", SMP_A, SMP_B, AVMEDIA_TYPE_AUDIO, false);
    merge_case("smp_disjoint", SMP_A, RGB, AVMEDIA_TYPE_AUDIO, false);
    merge_case("smp_empty_a", EMPTY, SMP_A, AVMEDIA_TYPE_AUDIO, false);
    merge_case("smp_empty_b", SMP_A, EMPTY, AVMEDIA_TYPE_AUDIO, false);
    merge_case("smp_empty_both", EMPTY, EMPTY, AVMEDIA_TYPE_AUDIO, false);
    merge_case("gen_intersect", CSP_A, CSP_B, AVMEDIA_TYPE_UNKNOWN, false);
    merge_case("gen_disjoint", YUV, RGB, AVMEDIA_TYPE_UNKNOWN, false);
    merge_case("gen_empty_a", EMPTY, CSP_A, AVMEDIA_TYPE_UNKNOWN, false);
    merge_case("gen_empty_b", CSP_A, EMPTY, AVMEDIA_TYPE_UNKNOWN, false);
}

// ------------------------------------------------------------ section 5

fn section_merge_rates() {
    const R1: &[i32] = &[44100, 48000, -1];
    const R2: &[i32] = &[48000, 96000, -1];
    const R3: &[i32] = &[44100, 48000, -1];
    const EMPTY: &[i32] = &[-1];
    push_line("== merge rates ==");

    let a = ff_make_format_list(R1).unwrap();
    let b = ff_make_format_list(R2).unwrap();
    let ra = new_fmts_slot();
    let rb = new_fmts_slot();
    ff_formats_ref(&a, &ra);
    ff_formats_ref(&b, &rb);
    push_line(&format!("rates_can ret={}", can_merge_samplerates(&a, &b)));
    push_line(&format!("rates_merge ret={}", merge_samplerates(&a, &b)));
    {
        let survivor = ra.borrow().clone().unwrap();
        dump_fmts("  survivor", Some(&survivor));
        push_line(&format!(
            "  ra==a {} ra==b {}",
            Rc::ptr_eq(&survivor, &a) as i32,
            Rc::ptr_eq(&survivor, &b) as i32
        ));
    }
    ff_formats_unref(&ra);
    ff_formats_unref(&rb);

    let a = ff_make_format_list(R1).unwrap();
    let b = ff_make_format_list(R3).unwrap();
    let ra = new_fmts_slot();
    let rb = new_fmts_slot();
    ff_formats_ref(&a, &ra);
    ff_formats_ref(&b, &rb);
    push_line(&format!("rates_same ret={}", merge_samplerates(&a, &b)));
    {
        let survivor = ra.borrow().clone().unwrap();
        dump_fmts("  survivor", Some(&survivor));
    }
    ff_formats_unref(&ra);
    ff_formats_unref(&rb);

    let a = ff_make_format_list(EMPTY).unwrap();
    let b = ff_make_format_list(R1).unwrap();
    let ra = new_fmts_slot();
    let rb = new_fmts_slot();
    ff_formats_ref(&a, &ra);
    ff_formats_ref(&b, &rb);
    push_line(&format!("rates_empty_can ret={}", can_merge_samplerates(&a, &b)));
    push_line(&format!("rates_empty_merge ret={}", merge_samplerates(&a, &b)));
    {
        let survivor = ra.borrow().clone().unwrap();
        dump_fmts("  survivor", Some(&survivor));
        push_line(&format!(
            "  ra==a {} ra==b {}",
            Rc::ptr_eq(&survivor, &a) as i32,
            Rc::ptr_eq(&survivor, &b) as i32
        ));
    }
    ff_formats_unref(&ra);
    ff_formats_unref(&rb);

    let a = ff_make_format_list(R1).unwrap();
    let b = ff_make_format_list(EMPTY).unwrap();
    let ra = new_fmts_slot();
    let rb = new_fmts_slot();
    ff_formats_ref(&a, &ra);
    ff_formats_ref(&b, &rb);
    push_line(&format!("rates_empty_b ret={}", merge_samplerates(&a, &b)));
    {
        let survivor = ra.borrow().clone().unwrap();
        dump_fmts("  survivor", Some(&survivor));
        push_line(&format!(
            "  ra==a {} ra==b {}",
            Rc::ptr_eq(&survivor, &a) as i32,
            Rc::ptr_eq(&survivor, &b) as i32
        ));
    }
    ff_formats_unref(&ra);
    ff_formats_unref(&rb);

    let a = ff_make_format_list(EMPTY).unwrap();
    let b = ff_make_format_list(EMPTY).unwrap();
    let ra = new_fmts_slot();
    let rb = new_fmts_slot();
    ff_formats_ref(&a, &ra);
    ff_formats_ref(&b, &rb);
    push_line(&format!("rates_empty_both ret={}", merge_samplerates(&a, &b)));
    {
        let survivor = ra.borrow().clone().unwrap();
        dump_fmts("  survivor", Some(&survivor));
        push_line(&format!(
            "  ra==a {} ra==b {}",
            Rc::ptr_eq(&survivor, &a) as i32,
            Rc::ptr_eq(&survivor, &b) as i32
        ));
    }
    ff_formats_unref(&ra);
    ff_formats_unref(&rb);
}

// ------------------------------------------------------------ section 6

fn cl_merge_case(tag: &str, a: &Rc<RefCell<AVFilterChannelLayouts>>, b: &Rc<RefCell<AVFilterChannelLayouts>>, check: bool) {
    let ra = new_cl_slot();
    let rb = new_cl_slot();
    ff_channel_layouts_ref(a, &ra);
    ff_channel_layouts_ref(b, &rb);
    let ret = if check {
        can_merge_channel_layouts(a, b)
    } else {
        merge_channel_layouts(a, b)
    };
    push_line(&format!("{tag} ret={ret}"));
    if !check && ret == 1 {
        let survivor = ra.borrow().clone().unwrap();
        dump_cl("  survivor", Some(&survivor));
        push_line(&format!(
            "  ra==a {} ra==b {}",
            Rc::ptr_eq(&survivor, a) as i32,
            Rc::ptr_eq(&survivor, b) as i32
        ));
    }
    if ra.borrow().is_some() {
        ff_channel_layouts_unref(&ra);
    }
    if rb.borrow().is_some() {
        ff_channel_layouts_unref(&rb);
    }
}

fn section_merge_cl() {
    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let mono = make_native(AV_CH_LAYOUT_MONO);
    let surround = make_native(0x7); // AV_CH_LAYOUT_SURROUND (FL+FR+FC)
    let cl51 = make_native(AV_CH_LAYOUT_5POINT1);
    let custom2 = make_custom(2, &[AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT]);
    let custom3 = make_custom(
        3,
        &[AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT, AV_CHAN_FRONT_CENTER],
    );
    let generic2 = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 2,
        ..Default::default()
    };
    let generic6 = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 6,
        ..Default::default()
    };

    push_line("== merge channel layouts ==");

    // known-known intersection
    let a = ff_make_channel_layout_list(&[stereo.clone(), mono.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[stereo.clone(), surround.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_known_known", &a, &b, false);

    // known-known disjoint
    let a = ff_make_channel_layout_list(&[mono.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[surround.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_known_disjoint", &a, &b, false);

    // known vs generic count
    let a = ff_make_channel_layout_list(&[stereo.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[generic2.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_known_generic", &a, &b, false);

    // generic count vs known
    let a = ff_make_channel_layout_list(&[generic2.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[stereo.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_generic_known", &a, &b, false);

    // generic vs generic
    let a = ff_make_channel_layout_list(&[generic2.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[generic2.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_generic_generic", &a, &b, false);

    // all_layouts vs concrete
    let a = ff_all_channel_layouts().unwrap();
    let b = ff_make_channel_layout_list(&[stereo.clone(), mono.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_all_vs_concrete", &a, &b, false);

    // all_counts vs concrete
    let a = ff_all_channel_counts().unwrap();
    let b = ff_make_channel_layout_list(&[stereo.clone(), mono.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_counts_vs_concrete", &a, &b, false);

    // all_layouts vs concrete with unknown layouts (compaction)
    let a = ff_all_channel_layouts().unwrap();
    let b = ff_make_channel_layout_list(&[generic2.clone(), stereo.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_all_vs_mixed", &a, &b, false);

    // all_layouts vs all-known (check-mode quirk: falls through to MERGE_REF)
    let a = ff_all_channel_layouts().unwrap();
    let b = ff_make_channel_layout_list(&[stereo.clone(), mono.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_all_vs_allknown_can", &a, &b, true);

    // all_layouts vs all-known (merge)
    let a = ff_all_channel_layouts().unwrap();
    let b = ff_make_channel_layout_list(&[stereo.clone(), mono.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_all_vs_allknown", &a, &b, false);

    // custom layouts
    let a = ff_make_channel_layout_list(&[custom2.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[custom2.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_custom_same", &a, &b, false);

    let a = ff_make_channel_layout_list(&[custom2.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[custom3.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_custom_diff", &a, &b, false);

    // 5.1 vs generic 6
    let a = ff_make_channel_layout_list(&[cl51.clone(), AVChannelLayout::default()]).unwrap();
    let b = ff_make_channel_layout_list(&[generic6.clone(), AVChannelLayout::default()]).unwrap();
    cl_merge_case("cl_51_generic6", &a, &b, false);

    // self merge
    let a = ff_make_channel_layout_list(&[stereo.clone(), AVChannelLayout::default()]).unwrap();
    let b = a.clone();
    push_line(&format!("cl_self ret={}", merge_channel_layouts(&a, &b)));
    dump_cl("  a", Some(&a));
}

// ------------------------------------------------------------ section 7

fn section_print() {
    const PIX: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, AV_PIX_FMT_NONE];
    const SMP: &[i32] = &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_NONE];
    const CSP: &[i32] = &[AVCOL_SPC_BT709, AVCOL_SPC_UNSPECIFIED, -1];
    const RNG: &[i32] = &[AVCOL_RANGE_MPEG, AVCOL_RANGE_JPEG, -1];
    const AM: &[i32] = &[AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_STRAIGHT, -1];
    const CL: &[i32] = &[AVCHROMA_LOC_LEFT, AVCHROMA_LOC_CENTER, -1];
    const RATES: &[i32] = &[44100, 48000, 96000, -1];

    push_line("== print ==");
    let f = ff_make_pixel_format_list(PIX).unwrap();
    print_list_via("print_pix", |bp| print_get_pix_fmt_name(bp, &f.borrow()));
    let f = ff_make_sample_format_list(SMP).unwrap();
    print_list_via("print_smp", |bp| print_get_sample_fmt_name(bp, &f.borrow()));
    let f = ff_make_format_list(CSP).unwrap();
    print_list_via("print_csp", |bp| print_color_space_name(bp, &f.borrow()));
    let f = ff_make_format_list(RNG).unwrap();
    print_list_via("print_rng", |bp| print_color_range_name(bp, &f.borrow()));
    let f = ff_make_format_list(AM).unwrap();
    print_list_via("print_am", |bp| print_alpha_mode_name(bp, &f.borrow()));
    let f = ff_make_format_list(CL).unwrap();
    print_list_via("print_cl", |bp| print_chroma_location_name(bp, &f.borrow()));
    let f = ff_make_format_list(RATES).unwrap();
    print_list_via("print_rates", |bp| print_sample_rate(bp, &f.borrow()));

    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let cl51 = make_native(AV_CH_LAYOUT_5POINT1);
    let cll = ff_make_channel_layout_list(&[stereo, cl51, AVChannelLayout::default()]).unwrap();
    print_list_via("print_cl_desc", |bp| {
        print_channel_layout_desc(bp, &cll.borrow())
    });
}

// ------------------------------------------------------------ section 8

fn dump_negotiation(tag: &str, neg: &AVFilterNegotiation) {
    push_line(&format!("{tag} neg nb={}", neg.nb_mergers));
    for (i, m) in neg.mergers.iter().enumerate() {
        push_line(&format!(
            "{tag} merger {i} name={} offset={} conv={} conv_off={}",
            m.name,
            m.offset,
            m.conversion_filter.unwrap_or("(null)"),
            m.conversion_opts_offset
        ));
    }
}

fn section_negotiation() {
    push_line("== negotiation ==");
    let mut link = AVFilterLink::default();
    link.type_ = AVMEDIA_TYPE_VIDEO;
    let neg = ff_filter_get_negotiation(&link).unwrap();
    dump_negotiation("video", neg);
    link.type_ = AVMEDIA_TYPE_AUDIO;
    let neg = ff_filter_get_negotiation(&link).unwrap();
    dump_negotiation("audio", neg);
    link.type_ = AVMEDIA_TYPE_DATA;
    push_line(&format!(
        "data neg null={}",
        ff_filter_get_negotiation(&link).is_none() as i32
    ));

    // drive the video table's function pointers
    link.type_ = AVMEDIA_TYPE_VIDEO;
    let neg = ff_filter_get_negotiation(&link).unwrap();
    {
        const A: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
        const B: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, -1];
        let fa = ff_make_format_list(A).unwrap();
        let fb = ff_make_format_list(B).unwrap();
        let ra = new_fmts_slot();
        let rb = new_fmts_slot();
        ff_formats_ref(&fa, &ra);
        ff_formats_ref(&fb, &rb);
        let ma = MergerList::Formats(fa.clone());
        let mb = MergerList::Formats(fb.clone());
        push_line(&format!(
            "tbl_can_merge_pix ret={}",
            (neg.mergers[0].can_merge)(&ma, &mb)
        ));
        push_line(&format!(
            "tbl_merge_pix ret={}",
            (neg.mergers[0].merge)(&ma, &mb)
        ));
        {
            let survivor = ra.borrow().clone().unwrap();
            dump_fmts("  survivor", Some(&survivor));
            push_line(&format!(
                "  ra==fa {} ra==fb {}",
                Rc::ptr_eq(&survivor, &fa) as i32,
                Rc::ptr_eq(&survivor, &fb) as i32
            ));
        }
        print_list_via("tbl_print_pix", |bp| {
            let list = ra.borrow().clone().unwrap();
            (neg.mergers[0].print_list)(bp, &MergerList::Formats(list));
        });
        ff_formats_unref(&ra);
        ff_formats_unref(&rb);
        // generic entry (Color spaces)
        {
            const C: &[i32] = &[AVCOL_SPC_BT709, -1];
            const D: &[i32] = &[AVCOL_SPC_BT709, AVCOL_SPC_FCC, -1];
            let fc = ff_make_format_list(C).unwrap();
            let fd = ff_make_format_list(D).unwrap();
            let rc = new_fmts_slot();
            let rd = new_fmts_slot();
            ff_formats_ref(&fc, &rc);
            ff_formats_ref(&fd, &rd);
            let mc = MergerList::Formats(fc.clone());
            let md = MergerList::Formats(fd.clone());
            push_line(&format!(
                "tbl_can_merge_csp ret={}",
                (neg.mergers[1].can_merge)(&mc, &md)
            ));
            push_line(&format!(
                "tbl_merge_csp ret={}",
                (neg.mergers[1].merge)(&mc, &md)
            ));
            {
                let survivor = rc.borrow().clone().unwrap();
                dump_fmts("  survivor", Some(&survivor));
            }
            ff_formats_unref(&rc);
            ff_formats_unref(&rd);
        }
    }
    // drive the audio table's function pointers
    link.type_ = AVMEDIA_TYPE_AUDIO;
    let neg = ff_filter_get_negotiation(&link).unwrap();
    {
        const R1: &[i32] = &[44100, 48000, -1];
        const R2: &[i32] = &[48000, 96000, -1];
        let fa = ff_make_format_list(R1).unwrap();
        let fb = ff_make_format_list(R2).unwrap();
        let ra = new_fmts_slot();
        let rb = new_fmts_slot();
        ff_formats_ref(&fa, &ra);
        ff_formats_ref(&fb, &rb);
        let ma = MergerList::Formats(fa.clone());
        let mb = MergerList::Formats(fb.clone());
        push_line(&format!(
            "tbl_can_merge_rates ret={}",
            (neg.mergers[1].can_merge)(&ma, &mb)
        ));
        push_line(&format!(
            "tbl_merge_rates ret={}",
            (neg.mergers[1].merge)(&ma, &mb)
        ));
        {
            let survivor = ra.borrow().clone().unwrap();
            dump_fmts("  survivor", Some(&survivor));
        }
        ff_formats_unref(&ra);
        ff_formats_unref(&rb);
        {
            let stereo = make_native(AV_CH_LAYOUT_STEREO);
            let ca = ff_make_channel_layout_list(&[stereo.clone(), AVChannelLayout::default()]).unwrap();
            let cb = ff_make_channel_layout_list(&[stereo.clone(), AVChannelLayout::default()]).unwrap();
            let rc = new_cl_slot();
            let rd = new_cl_slot();
            ff_channel_layouts_ref(&ca, &rc);
            ff_channel_layouts_ref(&cb, &rd);
            let mc = MergerList::ChannelLayouts(ca.clone());
            let md = MergerList::ChannelLayouts(cb.clone());
            push_line(&format!(
                "tbl_can_merge_cl ret={}",
                (neg.mergers[0].can_merge)(&mc, &md)
            ));
            push_line(&format!(
                "tbl_merge_cl ret={}",
                (neg.mergers[0].merge)(&mc, &md)
            ));
            {
                let survivor = rc.borrow().clone().unwrap();
                dump_cl("  survivor", Some(&survivor));
            }
            ff_channel_layouts_unref(&rc);
            ff_channel_layouts_unref(&rd);
        }
        {
            const S1: &[i32] = &[AV_SAMPLE_FMT_S16, -1];
            const S2: &[i32] = &[AV_SAMPLE_FMT_S16P, -1];
            let fa = ff_make_format_list(S1).unwrap();
            let fb = ff_make_format_list(S2).unwrap();
            let ra = new_fmts_slot();
            let rb = new_fmts_slot();
            ff_formats_ref(&fa, &ra);
            ff_formats_ref(&fb, &rb);
            let ma = MergerList::Formats(fa.clone());
            let mb = MergerList::Formats(fb.clone());
            push_line(&format!(
                "tbl_can_merge_smp ret={}",
                (neg.mergers[2].can_merge)(&ma, &mb)
            ));
            push_line(&format!(
                "tbl_merge_smp ret={}",
                (neg.mergers[2].merge)(&ma, &mb)
            ));
            {
                let survivor = ra.borrow().clone().unwrap();
                dump_fmts("  survivor", Some(&survivor));
            }
            ff_formats_unref(&ra);
            ff_formats_unref(&rb);
        }
    }
}

// ------------------------------------------------------------ section 9

fn section_set_common() {
    const PIX: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
    const SMP: &[i32] = &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, -1];
    const RATES: &[i32] = &[44100, 48000, -1];
    const CSP: &[i32] = &[AVCOL_SPC_BT709, -1];

    push_line("== set_common ==");

    // ff_set_common_formats: video context, 1 in + 1 out
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let f = ff_make_format_list(PIX).unwrap();
    push_line(&format!("sc_formats ret={}", ff_set_common_formats(&t.ctx, f.clone())));
    {
        let lb = t.in0.borrow();
        dump_cfg("in0", &lb.outcfg);
    }
    {
        let lb = t.out0.borrow();
        dump_cfg("out0", &lb.incfg);
    }
    push_line(&format!(
        "in0.outcfg.fmts==f {} out0.incfg.fmts==f {}",
        t.in0.borrow().outcfg.formats.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32,
        t.out0.borrow().incfg.formats.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));

    // second call: slots already set -> list freed (refcount 0)
    let f = ff_make_format_list(PIX).unwrap();
    push_line(&format!("sc_formats_again ret={}", ff_set_common_formats(&t.ctx, f)));

    // media type filtering: audio list on video context
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let f = ff_make_format_list(SMP).unwrap();
    push_line(&format!("sc_smp_on_video ret={}", ff_set_common_formats(&t.ctx, f)));
    push_line(&format!(
        "in0.outcfg.fmts null {}",
        t.in0.borrow().outcfg.formats.borrow().is_none() as i32
    ));

    // ff_set_common_samplerates: audio context
    let t = testctx_init(2, 2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let f = ff_make_format_list(RATES).unwrap();
    push_line(&format!("sc_rates ret={}", ff_set_common_samplerates(&t.ctx, f.clone())));
    push_line(&format!(
        "in0 rates==f {} in1 rates==f {} out0 rates==f {} out1 rates==f {}",
        t.in0.borrow().outcfg.samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32,
        t.in1.borrow().outcfg.samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32,
        t.out0.borrow().incfg.samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32,
        t.out1.borrow().incfg.samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));

    // NULL input link is skipped
    let mut t = testctx_init(2, 0, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    t.ctx.inputs[0] = None;
    let f = ff_make_format_list(RATES).unwrap();
    push_line(&format!("sc_rates_null_in ret={}", ff_set_common_samplerates(&t.ctx, f.clone())));
    push_line(&format!(
        "in1 rates==f {}",
        t.in1.borrow().outcfg.samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));

    // ff_set_common_channel_layouts
    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let cls = vec![stereo, AVChannelLayout::default()];
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cl = ff_make_channel_layout_list(&cls).unwrap();
    push_line(&format!("sc_cl ret={}", ff_set_common_channel_layouts(&t.ctx, cl.clone())));
    push_line(&format!(
        "in0 cl==cl {} out0 cl==cl {}",
        t.in0.borrow().outcfg.channel_layouts.borrow().as_ref().map(|x| Rc::ptr_eq(x, &cl)).unwrap_or(false) as i32,
        t.out0.borrow().incfg.channel_layouts.borrow().as_ref().map(|x| Rc::ptr_eq(x, &cl)).unwrap_or(false) as i32
    ));

    // ff_set_common_channel_layouts on video link: skipped
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cl = ff_make_channel_layout_list(&cls).unwrap();
    push_line(&format!("sc_cl_on_video ret={}", ff_set_common_channel_layouts(&t.ctx, cl)));
    push_line(&format!(
        "in0 cl null {}",
        t.in0.borrow().outcfg.channel_layouts.borrow().is_none() as i32
    ));

    // from_list / all_* variants
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_formats_from_list ret={}", ff_set_common_formats_from_list(&t.ctx, PIX)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.formats.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 fmts", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_pix_from_list ret={}", ff_set_pixel_formats_from_list(&t.ctx, PIX)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    push_line(&format!("sc_smp_from_list ret={}", ff_set_sample_formats_from_list(&t.ctx, SMP)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    push_line(&format!("sc_rates_from_list ret={}", ff_set_common_samplerates_from_list(&t.ctx, RATES)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    push_line(&format!("sc_all_rates ret={}", ff_set_common_all_samplerates(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.samplerates.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 rates", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    push_line(&format!("sc_cl_from_list ret={}", ff_set_common_channel_layouts_from_list(&t.ctx, &cls)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    push_line(&format!("sc_all_counts ret={}", ff_set_common_all_channel_counts(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.channel_layouts.borrow();
        if let Some(list) = slot.as_ref() {
            dump_cl("in0 cls", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_all_csp ret={}", ff_set_common_all_color_spaces(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.color_spaces.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 csp", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_all_range ret={}", ff_set_common_all_color_ranges(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.color_ranges.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 range", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_all_alpha ret={}", ff_set_common_all_alpha_modes(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.alpha_modes.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 alpha", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_all_chroma ret={}", ff_set_common_all_chroma_locations(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.chroma_locations.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 chroma", Some(list));
        }
    }
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_csp_from_list ret={}", ff_set_common_color_spaces_from_list(&t.ctx, CSP)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_range_from_list ret={}", ff_set_common_color_ranges_from_list(&t.ctx, CSP)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_alpha_from_list ret={}", ff_set_common_alpha_modes_from_list(&t.ctx, CSP)));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    push_line(&format!("sc_chroma_from_list ret={}", ff_set_common_chroma_locations_from_list(&t.ctx, CSP)));

    // no links at all: list is freed
    let t = testctx_init(0, 0, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let f = ff_make_format_list(PIX).unwrap();
    push_line(&format!("sc_no_links ret={}", ff_set_common_formats(&t.ctx, f)));
}

// ----------------------------------------------------------- section 10

fn section_set_common2() {
    const PIX: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
    const RATES: &[i32] = &[44100, 48000, -1];
    const CSP: &[i32] = &[AVCOL_SPC_BT709, -1];

    push_line("== set_common2 ==");
    let t = testctx_init(2, 2, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let mut cfg_in = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    let mut cfg_out = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    let f = ff_make_format_list(PIX).unwrap();
    push_line(&format!(
        "sc2_formats ret={}",
        ff_set_common_formats2(&t.ctx, &cfg_in, &cfg_out, f.clone())
    ));
    dump_cfg("cfg_in0", &cfg_in[0]);
    dump_cfg("cfg_out1", &cfg_out[1]);
    push_line(&format!(
        "cfg_in0.fmts==f {} cfg_out1.fmts==f {}",
        cfg_in[0].formats.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32,
        cfg_out[1].formats.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));

    // pre-set slot is skipped
    cfg_in = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    cfg_out = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    // sentinel: a non-NULL slot. We use a real (empty) list as the sentinel.
    let sentinel = ff_make_format_list(&[-1]).unwrap();
    *cfg_in[0].formats.borrow_mut() = Some(sentinel.clone());
    let f = ff_make_format_list(PIX).unwrap();
    push_line(&format!(
        "sc2_preset ret={}",
        ff_set_common_formats2(&t.ctx, &cfg_in, &cfg_out, f.clone())
    ));
    push_line(&format!(
        "cfg_in0 preset kept {} cfg_in1 set {}",
        cfg_in[0].formats.borrow().as_ref().map(|x| Rc::ptr_eq(x, &sentinel)).unwrap_or(false) as i32,
        cfg_in[1].formats.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));

    let t = testctx_init(2, 2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cfg_in = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    let f = ff_make_format_list(RATES).unwrap();
    push_line(&format!(
        "sc2_rates ret={}",
        ff_set_common_samplerates2(&t.ctx, &cfg_in, &cfg_out, f.clone())
    ));
    push_line(&format!(
        "cfg_in0.sr==f {} cfg_out0.sr==f {}",
        cfg_in[0].samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32,
        cfg_out[0].samplerates.borrow().as_ref().map(|x| Rc::ptr_eq(x, &f)).unwrap_or(false) as i32
    ));

    let t = testctx_init(2, 2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cfg_in = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default(), AVFilterFormatsConfig::default()];
    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let cls = vec![stereo, AVChannelLayout::default()];
    let cl = ff_make_channel_layout_list(&cls).unwrap();
    push_line(&format!(
        "sc2_cl ret={}",
        ff_set_common_channel_layouts2(&t.ctx, &cfg_in, &cfg_out, cl.clone())
    ));
    push_line(&format!(
        "cfg_in0.cl==cl {} cfg_out1.cl==cl {}",
        cfg_in[0].channel_layouts.borrow().as_ref().map(|x| Rc::ptr_eq(x, &cl)).unwrap_or(false) as i32,
        cfg_out[1].channel_layouts.borrow().as_ref().map(|x| Rc::ptr_eq(x, &cl)).unwrap_or(false) as i32
    ));

    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_all_rates ret={}",
        ff_set_common_all_samplerates2(&t.ctx, &cfg_in, &cfg_out)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_all_csp ret={}",
        ff_set_common_all_color_spaces2(&t.ctx, &cfg_in, &cfg_out)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_all_range ret={}",
        ff_set_common_all_color_ranges2(&t.ctx, &cfg_in, &cfg_out)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_all_alpha ret={}",
        ff_set_common_all_alpha_modes2(&t.ctx, &cfg_in, &cfg_out)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_all_chroma ret={}",
        ff_set_common_all_chroma_locations2(&t.ctx, &cfg_in, &cfg_out)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_all_counts ret={}",
        ff_set_common_all_channel_counts2(&t.ctx, &cfg_in, &cfg_out)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_formats_from_list ret={}",
        ff_set_common_formats_from_list2(&t.ctx, &cfg_in, &cfg_out, PIX)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_smp_from_list ret={}",
        ff_set_sample_formats_from_list2(&t.ctx, &cfg_in, &cfg_out, PIX)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_pix_from_list ret={}",
        ff_set_pixel_formats_from_list2(&t.ctx, &cfg_in, &cfg_out, PIX)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_rates_from_list ret={}",
        ff_set_common_samplerates_from_list2(&t.ctx, &cfg_in, &cfg_out, RATES)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_cl_from_list ret={}",
        ff_set_common_channel_layouts_from_list2(&t.ctx, &cfg_in, &cfg_out, &cls)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_csp_from_list ret={}",
        ff_set_common_color_spaces_from_list2(&t.ctx, &cfg_in, &cfg_out, CSP)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_range_from_list ret={}",
        ff_set_common_color_ranges_from_list2(&t.ctx, &cfg_in, &cfg_out, CSP)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_alpha_from_list ret={}",
        ff_set_common_alpha_modes_from_list2(&t.ctx, &cfg_in, &cfg_out, CSP)
    ));
    let t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let cfg_in = vec![AVFilterFormatsConfig::default()];
    let cfg_out = vec![AVFilterFormatsConfig::default()];
    push_line(&format!(
        "sc2_chroma_from_list ret={}",
        ff_set_common_chroma_locations_from_list2(&t.ctx, &cfg_in, &cfg_out, CSP)
    ));
}

// ----------------------------------------------------------- section 11

const DQ_PIX: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, AV_PIX_FMT_NONE];
const DQ_SMP: &[i32] = &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_NONE];

fn section_default_query() {
    push_line("== default_query_formats ==");

    // SINGLE_PIXFMT on a video context
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_SINGLE_PIXFMT,
        formats: FFFilterFormats {
            pix_fmt: AV_PIX_FMT_YUV444P,
            ..Default::default()
        },
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_single_pix ret={}", ff_default_query_formats(&t.ctx)));
    {
        let lb = t.in0.borrow();
        dump_cfg("in0", &lb.outcfg);
    }
    push_line(&format!(
        "in0 fmts nb={}",
        t.in0.borrow().outcfg.formats.borrow().as_ref().map(|x| x.borrow().nb_formats).unwrap_or(999)
    ));

    // SINGLE_SAMPLEFMT on an audio context
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_SINGLE_SAMPLEFMT,
        formats: FFFilterFormats {
            sample_fmt: rustmpeg_util::samplefmt::AV_SAMPLE_FMT_FLTP,
            ..Default::default()
        },
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_single_smp ret={}", ff_default_query_formats(&t.ctx)));
    {
        let lb = t.in0.borrow();
        dump_cfg("in0", &lb.outcfg);
    }

    // PIXFMT_LIST
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_PIXFMT_LIST,
        formats: FFFilterFormats {
            pixels_list: Some(DQ_PIX),
            ..Default::default()
        },
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_pixlist ret={}", ff_default_query_formats(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.formats.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 fmts", Some(list));
        }
    }

    // SAMPLEFMTS_LIST
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_SAMPLEFMTS_LIST,
        formats: FFFilterFormats {
            samples_list: Some(DQ_SMP),
            ..Default::default()
        },
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_smplist ret={}", ff_default_query_formats(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.formats.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 fmts", Some(list));
        }
    }

    // PASSTHROUGH with video input
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_PASSTHROUGH,
        ..Default::default()
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_passthrough_video ret={}", ff_default_query_formats(&t.ctx)));
    push_line(&format!(
        "in0 fmts nb={} (all pix fmts)",
        t.in0.borrow().outcfg.formats.borrow().as_ref().map(|x| x.borrow().nb_formats).unwrap_or(999)
    ));

    // PASSTHROUGH with audio input
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_PASSTHROUGH,
        ..Default::default()
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_passthrough_audio ret={}", ff_default_query_formats(&t.ctx)));
    {
        let lb = t.in0.borrow();
        let slot = lb.outcfg.formats.borrow();
        if let Some(list) = slot.as_ref() {
            dump_fmts("in0 fmts", Some(list));
        }
    }

    // QUERY_FUNC / QUERY_FUNC2 / unknown state fall through to passthrough
    let mut t = testctx_init(1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_QUERY_FUNC,
        ..Default::default()
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_query_func ret={}", ff_default_query_formats(&t.ctx)));
    push_line(&format!(
        "in0 fmts nb={}",
        t.in0.borrow().outcfg.formats.borrow().as_ref().map(|x| x.borrow().nb_formats).unwrap_or(999)
    ));

    // no inputs: uses outputs[0]->type; no outputs: defaults to VIDEO
    let mut t = testctx_init(0, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_PASSTHROUGH,
        ..Default::default()
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_no_inputs ret={}", ff_default_query_formats(&t.ctx)));
    push_line(&format!(
        "out0 fmts nb={}",
        t.out0.borrow().incfg.formats.borrow().as_ref().map(|x| x.borrow().nb_formats).unwrap_or(999)
    ));

    let mut t = testctx_init(0, 0, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_PASSTHROUGH,
        ..Default::default()
    };
    t.ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_no_links ret={}", ff_default_query_formats(&t.ctx)));

    // direct context construction (no TestCtx)
    let mut ctx = AVFilterContext::default();
    let link = Rc::new(RefCell::new(AVFilterLink {
        type_: AVMEDIA_TYPE_VIDEO,
        ..Default::default()
    }));
    ctx.inputs = vec![Some(link.clone())];
    ctx.nb_inputs = 1;
    let ff = FFFilter {
        formats_state: FF_FILTER_FORMATS_SINGLE_PIXFMT,
        formats: FFFilterFormats {
            pix_fmt: AV_PIX_FMT_YUV420P,
            ..Default::default()
        },
    };
    ctx.filter = Some(Rc::new(ff));
    push_line(&format!("dq_direct ret={}", ff_default_query_formats(&ctx)));
    {
        let lb = link.borrow();
        dump_cfg("link", &lb.outcfg);
    }
}

// ----------------------------------------------------------- section 12

fn section_checks() {
    const GOOD: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1];
    const DUP: &[i32] = &[AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, -1];
    const EMPTY: &[i32] = &[-1];
    const CSP_RESERVED: &[i32] = &[AVCOL_SPC_RESERVED, -1];
    const CSP_GOOD: &[i32] = &[AVCOL_SPC_BT709, AVCOL_SPC_FCC, -1];

    push_line("== checks ==");
    push_line(&format!("check_pix_null={}", ff_formats_check_pixel_formats(None)));
    let f = ff_make_format_list(GOOD).unwrap();
    push_line(&format!("check_pix_good={}", ff_formats_check_pixel_formats(Some(&f))));
    let f = ff_make_format_list(DUP).unwrap();
    push_line(&format!("check_pix_dup={}", ff_formats_check_pixel_formats(Some(&f))));
    let f = ff_make_format_list(EMPTY).unwrap();
    push_line(&format!("check_pix_empty={}", ff_formats_check_pixel_formats(Some(&f))));

    push_line(&format!("check_smp_null={}", ff_formats_check_sample_formats(None)));
    let f = ff_make_format_list(GOOD).unwrap();
    push_line(&format!("check_smp_good={}", ff_formats_check_sample_formats(Some(&f))));

    push_line(&format!("check_rates_null={}", ff_formats_check_sample_rates(None)));
    let f = ff_make_format_list(EMPTY).unwrap();
    push_line(&format!("check_rates_empty={}", ff_formats_check_sample_rates(Some(&f))));
    let f = ff_make_format_list(DUP).unwrap();
    push_line(&format!("check_rates_dup={}", ff_formats_check_sample_rates(Some(&f))));

    push_line(&format!("check_csp_null={}", ff_formats_check_color_spaces(None)));
    let f = ff_make_format_list(CSP_GOOD).unwrap();
    push_line(&format!("check_csp_good={}", ff_formats_check_color_spaces(Some(&f))));
    let f = ff_make_format_list(CSP_RESERVED).unwrap();
    push_line(&format!("check_csp_reserved={}", ff_formats_check_color_spaces(Some(&f))));

    push_line(&format!("check_range_null={}", ff_formats_check_color_ranges(None)));
    let f = ff_make_format_list(GOOD).unwrap();
    push_line(&format!("check_range_good={}", ff_formats_check_color_ranges(Some(&f))));
    push_line(&format!("check_alpha_null={}", ff_formats_check_alpha_modes(None)));
    push_line(&format!("check_chroma_null={}", ff_formats_check_chroma_locations(None)));

    push_line(&format!("check_cl_null={}", ff_formats_check_channel_layouts(None)));
    let cl = ff_all_channel_layouts().unwrap();
    push_line(&format!("check_cl_all={}", ff_formats_check_channel_layouts(Some(&cl))));
    let cl = ff_all_channel_counts().unwrap();
    push_line(&format!("check_cl_counts={}", ff_formats_check_channel_layouts(Some(&cl))));
    let stereo = make_native(AV_CH_LAYOUT_STEREO);
    let cl = ff_make_channel_layout_list(&[stereo.clone(), AVChannelLayout::default()]).unwrap();
    push_line(&format!("check_cl_good={}", ff_formats_check_channel_layouts(Some(&cl))));
    let cl = ff_make_channel_layout_list(&[stereo.clone(), stereo.clone(), AVChannelLayout::default()]).unwrap();
    push_line(&format!("check_cl_dup={}", ff_formats_check_channel_layouts(Some(&cl))));
    // inconsistent generic list: all_layouts=0, all_counts=1
    let cl = ff_all_channel_counts().unwrap();
    cl.borrow_mut().all_layouts = 0;
    push_line(&format!("check_cl_inconsistent={}", ff_formats_check_channel_layouts(Some(&cl))));
    // empty concrete list
    let cl = ff_make_channel_layout_list(&[AVChannelLayout::default()]).unwrap();
    push_line(&format!("check_cl_empty={}", ff_formats_check_channel_layouts(Some(&cl))));
    // known + compatible generic count -> redundant
    let generic2 = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: 2,
        ..Default::default()
    };
    let cl = ff_make_channel_layout_list(&[stereo.clone(), generic2, AVChannelLayout::default()]).unwrap();
    push_line(&format!("check_cl_redundant={}", ff_formats_check_channel_layouts(Some(&cl))));
}

// --------------------------------------------------------------- runner

#[test]
fn oracle_filter_formats() {
    av_log_set_callback(Some(log_cb as AVLogCallback));
    section_names();
    section_make();
    section_refs();
    section_merge_formats();
    section_merge_rates();
    section_merge_cl();
    section_print();
    section_negotiation();
    section_set_common();
    section_set_common2();
    section_default_query();
    section_checks();
    push_line("DONE");
    let out = OUT.with(|o| o.borrow().clone());
    assert_eq!(out, ORACLE);
}
