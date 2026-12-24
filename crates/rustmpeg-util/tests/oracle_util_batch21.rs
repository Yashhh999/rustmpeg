//! Oracle batch 21 for the documented shared-model gaps of `rustmpeg-util`
//! (release/9.1):
//!
//! * **AVDictionary vs. the `Vec<(String, String)>` metadata model**:
//!   [`rustmpeg_util::metadata`] bridges `AVDictionary` and the port-wide
//!   metadata vector with the exact `av_dict_set`/`av_dict_get` semantics used
//!   by FFmpeg's own helpers.
//! * **AVChannelLayout order**: [`rustmpeg_util::codec_par::AVCodecParameters`]
//!   stores the full order-aware `AVChannelLayout` instead of a mask+count
//!   pair.
//! * **coded side data on AVCodecParameters**:
//!   [`rustmpeg_util::codec_par::AVPacketSideData`] plus the literal
//!   `libavcodec/packet.c` side-data array helpers and the
//!   `libavcodec/codec_par.c` reset/copy functions.
//!
//! # Oracle sources
//!
//! * `libavutil/tests/dict.c` replayed line by line and compared with
//!   `tests/ref/fate/dict` (embedded as `fixtures/dict_fate.ref`).
//! * `libavutil/tests/channel_layout.c` replayed line by line and compared
//!   with `tests/ref/fate/channel_layout` (embedded as
//!   `fixtures/channel_layout_fate.ref`), including the `av_channel_layout_retype`
//!   order-transition dump.
//! * `ffmpeg -layouts` (system FFmpeg 9.1) for the standard channel layout
//!   table and individual channel names/descriptions.
//! * `ffmpeg -f ffmetadata` (system FFmpeg 9.1) for the metadata dictionary
//!   order after a case-insensitive overwrite (`a=1, b=2, A=3` -> `b=2, A=3`).
//! * `ffprobe -show_streams` (system FFmpeg 9.1) on a rotated MPEG-4 file for
//!   the coded `AV_PKT_DATA_DISPLAYMATRIX` side data of a stream. The exact
//!   `[SIDE_DATA]` block is embedded from the 9.1-full_build-www.gyan.dev
//!   binary and re-derived live when a system ffmpeg/ffprobe is on `PATH`.
//!
//! # Limits
//!
//! The C and ffprobe observations are generated on Windows x86-64; the tests
//! skip the live CLI comparison when no system ffmpeg is found.

use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::codec_par::{
    av_packet_side_data_add, av_packet_side_data_free, av_packet_side_data_get,
    av_packet_side_data_name, av_packet_side_data_new, av_packet_side_data_remove,
    avcodec_parameters_alloc, avcodec_parameters_copy, avcodec_parameters_free,
    codec_parameters_copy_side_data, codec_parameters_reset, AVPacketSideData,
    AVCodecParameters, AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_STRAIGHT,
    AVALPHA_MODE_UNSPECIFIED, AV_FIELD_UNKNOWN, AV_LEVEL_UNKNOWN, AV_PROFILE_UNKNOWN,
};
use rustmpeg_util::display::{av_display_rotation_get, av_display_rotation_set};
use rustmpeg_util::frame::{
    av_channel_description, av_channel_description_bprint, av_channel_from_string, av_channel_name,
    av_channel_name_bprint, AVChannelLayout, AV_CHAN_AMBISONIC_BASE, AV_CHAN_AMBISONIC_END,
    AV_CHANNEL_ORDER_CUSTOM, AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC,
};
use rustmpeg_util::metadata::{
    av_dict_from_metadata, av_dict_from_metadata_with_flags, av_dict_metadata_get,
    av_dict_to_metadata,
};
use rustmpeg_util::opt::{
    av_dict_copy, av_dict_count, av_dict_free, av_dict_get, av_dict_get_string, av_dict_iterate,
    av_dict_parse_string, av_dict_set, av_dict_set_int, AVDictionary, AVDictionaryEntry,
    AV_DICT_APPEND, AV_DICT_DEDUP, AV_DICT_DONT_OVERWRITE, AV_DICT_DONT_STRDUP_KEY,
    AV_DICT_DONT_STRDUP_VAL, AV_DICT_IGNORE_SUFFIX, AV_DICT_MATCH_CASE, AV_DICT_MULTIKEY,
};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const AVERROR_ENOSYS: i32 = -38;

// ===========================================================================
// Helpers
// ===========================================================================

/// Compare two text blocks and report the first differing line.
fn assert_text_eq(got: &str, want: &str, label: &str) {
    let got_norm = got.replace("\r\n", "\n");
    let want_norm = want.replace("\r\n", "\n");
    if got_norm == want_norm {
        return;
    }
    let gl: Vec<&str> = got_norm.lines().collect();
    let wl: Vec<&str> = want_norm.lines().collect();
    for i in 0..gl.len().max(wl.len()) {
        if gl.get(i) != wl.get(i) {
            panic!(
                "{label}: first differing line {}:\n got: {:?}\nwant: {:?}",
                i + 1,
                gl.get(i),
                wl.get(i)
            );
        }
    }
    panic!("{label}: line counts differ");
}

/// `tests/ref/fate/dict` (FFmpeg release/9.1).
const DICT_FATE: &str = include_str!("fixtures/dict_fate.ref");

/// `tests/ref/fate/channel_layout` (FFmpeg release/9.1).
const CHANNEL_LAYOUT_FATE: &str = include_str!("fixtures/channel_layout_fate.ref");

// ===========================================================================
// Upstream libavutil/tests/dict.c
// ===========================================================================

/// The upstream test's `dict_iterate()`: it asserts (by not printing a
/// warning) that `av_dict_get(m, "", prev, AV_DICT_IGNORE_SUFFIX)` is the
/// same entry as `av_dict_iterate(m, prev)`.
fn dict_iterate_checked<'a>(
    m: Option<&'a AVDictionary>,
    prev: Option<&AVDictionaryEntry>,
) -> Option<&'a AVDictionaryEntry> {
    let it = av_dict_iterate(m, prev);
    let get = av_dict_get(m, "", prev, AV_DICT_IGNORE_SUFFIX);
    let same = match (it, get) {
        (None, None) => true,
        (Some(a), Some(b)) => std::ptr::eq(a, b),
        _ => false,
    };
    assert!(same, "av_dict_iterate() and av_dict_get(IGNORE_SUFFIX) disagree");
    it
}

fn dict_value(entry: Option<&AVDictionaryEntry>) -> &str {
    match entry {
        Some(e) => e.value.as_deref().unwrap_or("(null)"),
        None => "N/A",
    }
}

fn print_dict(m: Option<&AVDictionary>) -> String {
    let mut out = String::new();
    let mut prev: Option<&AVDictionaryEntry> = None;
    let mut sep = "";
    while let Some(t) = dict_iterate_checked(m, prev) {
        prev = Some(t);
        let _ = write!(out, "{sep}{} {}", t.key, dict_value(Some(t)));
        sep = "   ";
    }
    out.push('\n');
    out
}

/// Upstream `test_separators()`: round-trip the dictionary through
/// `av_dict_get_string(dict, &buffer, val, pair)` and
/// `av_dict_parse_string(&dict, buffer, vals, pairs, 0)`.
fn test_separators(m: &AVDictionary, pair: char, val: char) -> String {
    let mut out = String::new();
    let mut dict: Option<AVDictionary> = None;
    let pairs = pair.to_string();
    let vals = val.to_string();

    av_dict_copy(&mut dict, Some(m), 0);
    out.push_str(&print_dict(dict.as_ref()));
    let buffer = av_dict_get_string(dict.as_ref(), val, pair).unwrap();
    let _ = writeln!(out, "{buffer}");
    av_dict_free(&mut dict);
    let ret = av_dict_parse_string(&mut dict, Some(&buffer), &vals, &pairs, 0);
    let _ = writeln!(out, "ret {ret}");
    out.push_str(&print_dict(dict.as_ref()));
    av_dict_free(&mut dict);
    out
}

fn run_upstream_dict_test() -> String {
    let mut out = String::new();
    let mut dict: Option<AVDictionary> = None;

    out.push_str("Testing av_dict_get_string() and av_dict_parse_string()\n");
    let buffer = av_dict_get_string(dict.as_ref(), '=', ',').unwrap();
    let _ = writeln!(out, "{buffer}");
    av_dict_set(&mut dict, Some("aaa"), Some("aaa"), 0);
    av_dict_set(&mut dict, Some("b,b"), Some("bbb"), 0);
    av_dict_set(&mut dict, Some("c=c"), Some("ccc"), 0);
    av_dict_set(&mut dict, Some("ddd"), Some("d,d"), 0);
    av_dict_set(&mut dict, Some("eee"), Some("e=e"), 0);
    av_dict_set(&mut dict, Some("f,f"), Some("f=f"), 0);
    av_dict_set(&mut dict, Some("g=g"), Some("g,g"), 0);
    out.push_str(&test_separators(dict.as_ref().unwrap(), ',', '='));
    av_dict_free(&mut dict);

    av_dict_set(&mut dict, Some("aaa"), Some("aaa"), 0);
    av_dict_set(&mut dict, Some("bbb"), Some("bbb"), 0);
    av_dict_set(&mut dict, Some("ccc"), Some("ccc"), 0);
    av_dict_set(&mut dict, Some("\\,=\'\""), Some("\\,=\'\""), 0);
    for (p, v) in [
        ('"', '='),
        ('\'', '='),
        (',', '"'),
        (',', '\''),
        ('\'', '"'),
        ('"', '\''),
    ] {
        out.push_str(&test_separators(dict.as_ref().unwrap(), p, v));
    }
    av_dict_free(&mut dict);

    out.push_str("\nTesting av_dict_set()\n");
    av_dict_set(&mut dict, Some("a"), Some("a"), 0);
    av_dict_set(&mut dict, Some("b"), Some("b"), AV_DICT_DONT_STRDUP_VAL);
    av_dict_set(&mut dict, Some("c"), Some("c"), AV_DICT_DONT_STRDUP_KEY);
    av_dict_set(
        &mut dict,
        Some("d"),
        Some("d"),
        AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL,
    );
    av_dict_set(&mut dict, Some("e"), Some("e"), AV_DICT_DONT_OVERWRITE);
    av_dict_set(&mut dict, Some("e"), Some("f"), AV_DICT_DONT_OVERWRITE);
    av_dict_set(&mut dict, Some("f"), Some("f"), 0);
    av_dict_set(&mut dict, Some("f"), None, 0);
    av_dict_set(&mut dict, Some("ff"), Some("f"), 0);
    av_dict_set(&mut dict, Some("ff"), Some("f"), AV_DICT_APPEND);
    let mut e: Option<&AVDictionaryEntry> = None;
    while let Some(t) = dict_iterate_checked(dict.as_ref(), e) {
        e = Some(t);
        let _ = writeln!(out, "{} {}", t.key, dict_value(Some(t)));
    }
    av_dict_free(&mut dict);

    if av_dict_set(&mut dict, None, Some("a"), 0) >= 0
        || av_dict_set(&mut dict, None, Some("b"), 0) >= 0
        || av_dict_set(&mut dict, None, None, AV_DICT_DONT_STRDUP_KEY) >= 0
        || av_dict_set(&mut dict, None, Some("b"), AV_DICT_DONT_STRDUP_VAL) >= 0
        || av_dict_count(dict.as_ref()) != 0
    {
        out.push_str("av_dict_set does not correctly handle NULL key\n");
    }
    let mut e: Option<&AVDictionaryEntry> = None;
    while let Some(t) = dict_iterate_checked(dict.as_ref(), e) {
        e = Some(t);
        let _ = writeln!(out, "'{}' '{}'", t.key, dict_value(Some(t)));
    }
    av_dict_free(&mut dict);

    out.push_str("\nTesting av_dict_set_int()\n");
    av_dict_set_int(&mut dict, Some("1"), 1, AV_DICT_DONT_STRDUP_VAL);
    av_dict_set_int(&mut dict, Some("2"), 2, AV_DICT_DONT_STRDUP_KEY);
    av_dict_set_int(
        &mut dict,
        Some("3"),
        3,
        AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL,
    );
    av_dict_set_int(&mut dict, Some("4"), 4, 0);
    av_dict_set_int(&mut dict, Some("5"), 5, AV_DICT_DONT_OVERWRITE);
    av_dict_set_int(&mut dict, Some("5"), 6, AV_DICT_DONT_OVERWRITE);
    av_dict_set_int(&mut dict, Some("12"), 1, 0);
    av_dict_set_int(&mut dict, Some("12"), 2, AV_DICT_APPEND);
    let mut e: Option<&AVDictionaryEntry> = None;
    while let Some(t) = dict_iterate_checked(dict.as_ref(), e) {
        e = Some(t);
        let _ = writeln!(out, "{} {}", t.key, dict_value(Some(t)));
    }
    av_dict_free(&mut dict);

    out.push_str("\nTesting av_dict_set() with existing AVDictionaryEntry.key as key\n");
    assert!(av_dict_set(&mut dict, Some("key"), Some("old"), 0) >= 0);
    assert!(av_dict_set(&mut dict, Some("key"), Some("new val OK"), 0) >= 0);
    let e = av_dict_get(dict.as_ref(), "key", None, 0).unwrap();
    let _ = writeln!(out, "{}", dict_value(Some(e)));
    // C passes e->key/e->value which point into the dictionary; copy them first
    // to satisfy Rust's aliasing rules (same values).
    let (k, v) = (e.key.clone(), e.value.clone());
    assert!(av_dict_set(&mut dict, Some(&k), v.as_deref(), 0) >= 0);
    let e = av_dict_get(dict.as_ref(), "key", None, 0).unwrap();
    let _ = writeln!(out, "{}", dict_value(Some(e)));
    av_dict_free(&mut dict);

    out
}

#[test]
fn upstream_tests_dict_matches_fate_ref() {
    let got = run_upstream_dict_test();
    assert_text_eq(&got, DICT_FATE, "tests/ref/fate/dict");
}

// ===========================================================================
// Upstream libavutil/tests/channel_layout.c
// ===========================================================================

fn bprint_str(bp: &AVBPrint) -> String {
    bp.to_string_lossy()
}

/// The C `CMP_BPRINT_AND_NONBPRINT` macro for `av_channel_name`.
fn cmp_channel_name(bp: &mut AVBPrint, channel: i32) -> String {
    bp.av_bprint_clear();
    av_channel_name_bprint(bp, channel);
    let s = bprint_str(bp);
    let mut out = String::new();
    if s.len() as u32 != bp.len() {
        let _ = writeln!(out, "strlen mismatch");
    }
    let size = av_channel_name(None, channel);
    if size <= 0 {
        return format!("{out}av_channel_name returned {size}");
    }
    if bp.len() != (size - 1) as u32 {
        let _ = writeln!(
            out,
            "Return value {size} of av_channel_name inconsistent with length {} obtained from corresponding bprint version",
            bp.len()
        );
    }
    let mut buf = vec![0u8; size as usize];
    let size2 = av_channel_name(Some(&mut buf), channel);
    if size2 <= 0 || bp.len() != (size2 - 1) as u32 {
        let _ = writeln!(
            out,
            "Return value {size2} of av_channel_name inconsistent with length {} obtained in first pass.",
            bp.len()
        );
        return out;
    }
    let bufstr = String::from_utf8_lossy(&buf[..(size2 as usize - 1)]).into_owned();
    if bufstr != s {
        let _ = writeln!(
            out,
            "Ordinary and _bprint versions of av_channel_name disagree: '{bufstr}' vs. '{s}'"
        );
    }
    out
}

/// The C `CMP_BPRINT_AND_NONBPRINT` macro for `av_channel_description`.
fn cmp_channel_description(bp: &mut AVBPrint, channel: i32) -> String {
    bp.av_bprint_clear();
    av_channel_description_bprint(bp, channel);
    let s = bprint_str(bp);
    let mut out = String::new();
    if s.len() as u32 != bp.len() {
        let _ = writeln!(out, "strlen mismatch");
    }
    let size = av_channel_description(None, channel);
    if size <= 0 {
        return format!("{out}av_channel_description returned {size}");
    }
    if bp.len() != (size - 1) as u32 {
        let _ = writeln!(
            out,
            "Return value {size} of av_channel_description inconsistent with length {} obtained from corresponding bprint version",
            bp.len()
        );
    }
    let mut buf = vec![0u8; size as usize];
    let size2 = av_channel_description(Some(&mut buf), channel);
    if size2 <= 0 || bp.len() != (size2 - 1) as u32 {
        let _ = writeln!(
            out,
            "Return value {size2} of av_channel_description inconsistent with length {} obtained in first pass.",
            bp.len()
        );
        return out;
    }
    let bufstr = String::from_utf8_lossy(&buf[..(size2 as usize - 1)]).into_owned();
    if bufstr != s {
        let _ = writeln!(
            out,
            "Ordinary and _bprint versions of av_channel_description disagree: '{bufstr}' vs. '{s}'"
        );
    }
    out
}

/// The C `CMP_BPRINT_AND_NONBPRINT` macro for `av_channel_layout_describe`.
fn cmp_describe(bp: &mut AVBPrint, layout: &AVChannelLayout) -> String {
    bp.av_bprint_clear();
    let ret = layout.describe_bprint(bp);
    let s = bprint_str(bp);
    let mut out = String::new();
    if ret < 0 {
        let _ = writeln!(out, "av_channel_layout_describe_bprint returned {ret}");
        return out;
    }
    if s.len() as u32 != bp.len() {
        let _ = writeln!(out, "strlen mismatch");
    }
    let size = layout.describe_into(None);
    if size <= 0 {
        return format!("{out}av_channel_layout_describe returned {size}");
    }
    if bp.len() != (size - 1) as u32 {
        let _ = writeln!(
            out,
            "Return value {size} of av_channel_layout_describe inconsistent with length {} obtained from corresponding bprint version",
            bp.len()
        );
    }
    let mut buf = vec![0u8; size as usize];
    let size2 = layout.describe_into(Some(&mut buf));
    if size2 <= 0 || bp.len() != (size2 - 1) as u32 {
        let _ = writeln!(
            out,
            "Return value {size2} of av_channel_layout_describe inconsistent with length {} obtained in first pass.",
            bp.len()
        );
        return out;
    }
    let bufstr = String::from_utf8_lossy(&buf[..(size2 as usize - 1)]).into_owned();
    if bufstr != s {
        let _ = writeln!(
            out,
            "Ordinary and _bprint versions of av_channel_layout_describe disagree: '{bufstr}' vs. '{s}'"
        );
    }
    out
}

fn channel_layout_from_mask(bp: &mut AVBPrint, mask: u64) -> String {
    bp.av_bprint_clear();
    let layout = match AVChannelLayout::from_mask(mask) {
        Ok(l) if l.check() => l,
        _ => {
            bp.av_bprintf(format_args!("fail"));
            return bprint_str(bp);
        }
    };
    let mut out = cmp_describe(bp, &layout);
    out.push_str(&bprint_str(bp));
    out
}

fn channel_layout_from_string(bp: &mut AVBPrint, s: &str) -> String {
    bp.av_bprint_clear();
    let layout = match AVChannelLayout::from_string(s) {
        Ok(l) if l.check() => l,
        _ => {
            bp.av_bprintf(format_args!("fail"));
            return bprint_str(bp);
        }
    };
    let mut out = cmp_describe(bp, &layout);
    out.push_str(&bprint_str(bp));
    out
}

const ORDER_NAMES: [&str; 4] = ["UNSPEC", "NATIVE", "CUSTOM", "AMBI"];

fn describe_type(layout: &AVChannelLayout) -> String {
    if layout.order >= 0 && (layout.order as usize) < ORDER_NAMES.len() {
        format!("{:<6} ({})", ORDER_NAMES[layout.order as usize], layout.describe())
    } else {
        "???".to_string()
    }
}

fn channel_layout_retype(layout: &mut AVChannelLayout, spec: &str) -> String {
    layout.uninit();
    let mut out = String::new();
    match AVChannelLayout::from_string(spec) {
        Ok(l) if l.check() => {
            *layout = l;
            out.push_str(&describe_type(layout));
            // FF_CHANNEL_ORDER_NB == 4
            for i in 0..4 {
                let mut copy = layout.clone();
                out.push_str("\n ");
                let ret = copy.retype(i, 0);
                if ret < 0 && (copy.order != layout.order || copy.compare(layout) != 0) {
                    out.push_str("failed to keep existing layout on failure");
                }
                if ret >= 0 && copy.order != i {
                    out.push_str("returned success but did not change order");
                }
                if ret == AVERROR_ENOSYS {
                    let _ = write!(out, " != {}", ORDER_NAMES[i as usize]);
                } else if ret < 0 {
                    out.push_str("FAIL");
                } else {
                    let _ = write!(out, " {} ", if ret != 0 { "~~" } else { "==" });
                    out.push_str(&describe_type(&copy));
                }
                copy.uninit();
            }
        }
        _ => out.push_str("fail"),
    }
    out
}

fn run_upstream_channel_layout_test() -> String {
    let mut out = String::new();
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(64, rustmpeg_util::bprint::AV_BPRINT_SIZE_AUTOMATIC);

    out.push_str("Testing av_channel_layout_standard\n");
    let mut iter = 0usize;
    while let Some(playout) = AVChannelLayout::standard(&mut iter) {
        let s = playout.describe();
        let mut b = String::new();
        for i in 0..63 {
            let idx = playout.index_from_channel(i);
            if idx >= 0 {
                if idx != 0 {
                    b.push('+');
                }
                let mut bpt = AVBPrint::default();
                av_channel_name_bprint(&mut bpt, i);
                b.push_str(&bprint_str(&bpt));
            }
        }
        let _ = writeln!(out, "{s:<14} {b}");
    }

    out.push_str("\nTesting av_channel_name\n");
    for (label, ch) in [
        ("AV_CHAN_FRONT_LEFT", 0),
        ("AV_CHAN_FRONT_RIGHT", 1),
        ("63", 63),
        ("AV_CHAN_AMBISONIC_BASE", AV_CHAN_AMBISONIC_BASE),
        ("AV_CHAN_AMBISONIC_END", AV_CHAN_AMBISONIC_END),
    ] {
        let _ = cmp_channel_name(&mut bp, ch);
        let _ = writeln!(out, "With {:<32} {:>14}", format!("{label}:"), bprint_str(&bp));
    }
    out.push_str("Testing av_channel_description\n");
    for (label, ch) in [
        ("AV_CHAN_FRONT_LEFT", 0),
        ("AV_CHAN_FRONT_RIGHT", 1),
        ("63", 63),
        ("AV_CHAN_AMBISONIC_BASE", AV_CHAN_AMBISONIC_BASE),
        ("AV_CHAN_AMBISONIC_END", AV_CHAN_AMBISONIC_END),
    ] {
        let _ = cmp_channel_description(&mut bp, ch);
        let _ = writeln!(out, "With {:<23} {:>23}", format!("{label}:"), bprint_str(&bp));
    }

    out.push_str("\nTesting av_channel_from_string\n");
    for s in [
        "FL", "FR", "USR63", "AMBI0", "AMBI1023", "AMBI1024", "Dummy", "FL@Foo", "Foo@FL",
        "@FL",
    ] {
        let v = av_channel_from_string(s);
        let _ = writeln!(out, "With {:<38} {:>8}", format!("\"{s}\":"), v);
    }

    out.push_str("\n==Native layouts==\n");
    out.push_str("\nTesting av_channel_layout_from_string\n");
    let native_specs = [
        "0x3f",
        "63",
        "6c",
        "6C",
        "6 channels",
        "6 channels (FL+FR+FC+LFE+BL+BR)",
        "FL+FR+FC+LFE+BL+BR",
        "5.1",
        "FL+FR+USR63",
        "FL+FR+FC+LFE+SL+SR",
        "5.1(side)",
    ];
    for s in native_specs {
        let r = channel_layout_from_string(&mut bp, s);
        let pad = if s.len() > 32 { 0 } else { 32 - s.len() };
        let _ = writeln!(out, "With \"{s}\":{} {:>32}", " ".repeat(pad), r);
    }
    out.push_str("\nTesting av_channel_layout_from_mask\n");
    // Release/9.1: AV_CH_LAYOUT_5POINT1 == AV_CH_LAYOUT_5POINT0 (side) | LFE
    // == 0x60f (AV_CH_LAYOUT_5POINT1_BACK is 0x3f).
    let r = channel_layout_from_mask(&mut bp, 0x60f);
    let _ = writeln!(out, "With AV_CH_LAYOUT_5POINT1: {r:>25}");
    let mut layout = AVChannelLayout::from_mask(0x60f).unwrap();
    let r = bprint_str(&bp);

    out.push_str("\nTesting av_channel_layout_channel_from_index\n");
    for x in 0..=6 {
        let mut ret = layout.channel_from_index(x as u32);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {x:>2}: {ret:>8}");
    }

    out.push_str("\nTesting av_channel_layout_index_from_channel\n");
    for (label, x) in [
        ("AV_CHAN_FRONT_LEFT", 0),
        ("AV_CHAN_FRONT_RIGHT", 1),
        ("AV_CHAN_FRONT_CENTER", 2),
        ("AV_CHAN_LOW_FREQUENCY", 3),
        ("AV_CHAN_SIDE_LEFT", 9),
        ("AV_CHAN_SIDE_RIGHT", 10),
        ("AV_CHAN_BACK_CENTER", 8),
    ] {
        let mut ret = layout.index_from_channel(x);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<23} {ret:>3}", format!("{label}:"));
    }

    out.push_str("\nTesting av_channel_layout_channel_from_string\n");
    for s in ["FL", "FR", "FC", "LFE", "SL", "SR", "BC", "@", "@Foo", "FL@Foo"] {
        let mut ret = layout.channel_from_string(s);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<21} {ret:>3}", format!("\"{s}\":"));
    }

    out.push_str("\nTesting av_channel_layout_index_from_string\n");
    for s in ["FL", "FR", "FC", "LFE", "SL", "SR", "BC"] {
        let mut ret = layout.index_from_string(s);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<20} {ret:>3}", format!("\"{s}\":"));
    }

    out.push_str("\nTesting av_channel_layout_subset\n");
    for (label, m) in [
        ("AV_CH_LAYOUT_STEREO:", 0x3u64),
        ("AV_CH_LAYOUT_2POINT1:", 0xBu64),
        ("AV_CH_LAYOUT_4POINT1:", 0x10Fu64),
    ] {
        let mask = layout.subset(m);
        let _ = writeln!(out, "On \"{r}\" layout with {label:<22} 0x{mask:x}");
    }

    out.push_str("\n==Custom layouts==\n");
    out.push_str("\nTesting av_channel_layout_from_string\n");
    let custom_specs = [
        "FL+FR+FC+BL+BR+LFE",
        "2 channels (FR+FL)",
        "2 channels (AMBI1023+FL)",
        "3 channels (FR+FL)",
        "-3 channels (FR+FL)",
        "0 channels ()",
        "2 channels (FL+FR",
        "ambisonic 1+FR+FL",
        "ambisonic 2+FC@Foo",
        "FL@Foo+FR@Bar",
        "FL+stereo",
        "stereo+stereo",
        "stereo@Boo",
        "",
        "@",
        "@Dummy",
        "@FL",
        "Dummy",
        "Dummy@FL",
        "FR+Dummy",
        "FR+Dummy@FL",
        "UNK+UNSD",
        "NONE",
        "FR+@FL",
        "FL+@",
        "FR+FL@Foo+USR63@Foo",
    ];
    for s in custom_specs {
        let res = channel_layout_from_string(&mut bp, s);
        let pad = if s.len() > 32 { 0 } else { 32 - s.len() };
        let _ = writeln!(out, "With \"{s}\":{} {:>32}", " ".repeat(pad), res);
    }
    let r = bprint_str(&bp);
    layout = AVChannelLayout::from_string("FR+FL@Foo+USR63@Foo").unwrap();
    let layout2 = layout.clone();
    if layout.compare(&layout2) != 0 {
        let _ = writeln!(
            out,
            "Channel layout and its copy compare unequal; ret: {}",
            layout.compare(&layout2)
        );
    }

    out.push_str("\nTesting av_channel_layout_index_from_string\n");
    for s in [
        "FR", "FL", "USR63", "Foo", "@Foo", "FR@Foo", "FL@Foo", "USR63@Foo", "BC",
    ] {
        let mut ret = layout.index_from_string(s);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<20} {ret:>3}", format!("\"{s}\":"));
    }

    out.push_str("\nTesting av_channel_layout_channel_from_string\n");
    for s in [
        "FR", "FL", "USR63", "Foo", "@Foo", "FR@Foo", "FL@Foo", "USR63@Foo", "BC",
    ] {
        let mut ret = layout.channel_from_string(s);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<21} {ret:>3}", format!("\"{s}\":"));
    }

    out.push_str("\nTesting av_channel_layout_index_from_channel\n");
    for (label, x) in [
        ("AV_CHAN_FRONT_RIGHT", 1),
        ("AV_CHAN_FRONT_LEFT", 0),
        ("63", 63),
        ("AV_CHAN_BACK_CENTER", 8),
    ] {
        let mut ret = layout.index_from_channel(x);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<23} {ret:>3}", format!("{label}:"));
    }

    out.push_str("\nTesting av_channel_layout_channel_from_index\n");
    for x in 0..=3 {
        let mut ret = layout.channel_from_index(x as u32);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {x:>2}: {ret:>8}");
    }

    out.push_str("\nTesting av_channel_layout_subset\n");
    for (label, m) in [
        ("AV_CH_LAYOUT_STEREO:", 0x3u64),
        ("AV_CH_LAYOUT_QUAD:", 0x33u64),
    ] {
        let mask = layout.subset(m);
        let _ = writeln!(out, "On \"{r}\" layout with {label:<22} 0x{mask:x}");
    }

    out.push_str("\n==Ambisonic layouts==\n");
    out.push_str("\nTesting av_channel_layout_from_string\n");
    for s in ["ambisonic 1", "ambisonic 2+stereo"] {
        let res = channel_layout_from_string(&mut bp, s);
        let pad = if s.len() > 32 { 0 } else { 32 - s.len() };
        let _ = writeln!(out, "With \"{s}\":{} {:>32}", " ".repeat(pad), res);
    }
    let r = bprint_str(&bp);
    layout = AVChannelLayout::from_string("ambisonic 2+stereo").unwrap();

    out.push_str("\nTesting av_channel_layout_index_from_channel\n");
    for (label, x) in [
        ("AV_CHAN_AMBISONIC_BASE", AV_CHAN_AMBISONIC_BASE),
        ("AV_CHAN_FRONT_LEFT", 0),
        ("AV_CHAN_FRONT_RIGHT", 1),
        ("AV_CHAN_BACK_CENTER", 8),
    ] {
        let mut ret = layout.index_from_channel(x);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {:<23} {ret:>3}", format!("{label}:"));
    }

    out.push_str("\nTesting av_channel_layout_channel_from_index\n");
    for x in [0, 9, 10, 11] {
        let mut ret = layout.channel_from_index(x as u32);
        if ret < 0 {
            ret = -1;
        }
        let _ = writeln!(out, "On \"{r}\" layout with {x:>2}: {ret:>8}");
    }

    out.push_str("\nTesting av_channel_layout_subset\n");
    for (label, m) in [
        ("AV_CH_LAYOUT_STEREO:", 0x3u64),
        ("AV_CH_LAYOUT_QUAD:", 0x33u64),
    ] {
        let mask = layout.subset(m);
        let _ = writeln!(out, "On \"{r}\" layout with {label:<22} 0x{mask:x}");
    }

    out.push_str("\nTesting av_channel_layout_retype\n");
    for spec in ["FL@Boo", "stereo", "FR+FL", "ambisonic 2+stereo", "2C"] {
        let res = channel_layout_retype(&mut layout, spec);
        let _ = writeln!(out, "With \"{spec}\": {res}");
    }

    out
}

#[test]
fn upstream_tests_channel_layout_matches_fate_ref() {
    let got = run_upstream_channel_layout_test();
    assert_text_eq(&got, CHANNEL_LAYOUT_FATE, "tests/ref/fate/channel_layout");
}

// ===========================================================================
// AVDictionary <-> Vec<(String, String)> metadata bridge
// ===========================================================================

fn meta(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

#[test]
fn metadata_bridge_matches_dict_semantics() {
    // Empty metadata: C metadata_to_dict() produces NULL, dict_to_metadata()
    // yields an empty vector.
    assert_eq!(av_dict_from_metadata(&[]), None);
    assert_eq!(av_dict_to_metadata(None), Vec::<(String, String)>::new());

    // Known answer from `ffmpeg ... -metadata a=1 -metadata b=2 -metadata A=3
    // -f ffmetadata` (system ffmpeg 9.1): the case-insensitive overwrite of
    // "a" moves the entry to the end (swap-remove then append):
    //   ;FFMETADATA1
    //   b=2
    //   A=3
    //   encoder=Lavf63.16.100
    let m = meta(&[("a", "1"), ("b", "2"), ("A", "3")]);
    let dict = av_dict_from_metadata(&m).expect("non-empty metadata");
    let entries: Vec<(&str, Option<&str>)> = dict
        .entries()
        .iter()
        .map(|e| (e.key.as_str(), e.value.as_deref()))
        .collect();
    assert_eq!(entries, vec![("b", Some("2")), ("A", Some("3"))]);
    assert_eq!(dict.to_metadata(), meta(&[("b", "2"), ("A", "3")]));
    assert_eq!(
        av_dict_get_string(Some(&dict), '=', '\n').unwrap(),
        "b=2\nA=3"
    );

    // av_dict_get / av_dict_metadata_get: ASCII case-insensitive, first entry
    // wins.
    assert_eq!(dict.get_value("B"), Some("2"));
    assert_eq!(dict.get_value("a"), Some("3"));
    assert_eq!(dict.get_value("missing"), None);
    let dup = meta(&[("Title", "A"), ("title", "B")]);
    assert_eq!(av_dict_metadata_get(&dup, "TITLE"), Some("A"));
    assert_eq!(av_dict_metadata_get(&dup, "comment"), None);

    // Overwriting in the middle keeps the new spelling and moves the entry to
    // the end.
    let m2 = meta(&[("title", "First"), ("comment", "C"), ("Title", "Second")]);
    let d2 = av_dict_from_metadata(&m2).unwrap();
    assert_eq!(
        d2.to_metadata(),
        meta(&[("comment", "C"), ("Title", "Second")])
    );

    // MULTIKEY | DEDUP (the flags used by ff_metadata_conv): equal key+value
    // pairs collapse, equal keys with different values survive.
    let m3 = meta(&[("k", "1"), ("k", "1"), ("k", "2")]);
    let d3 = av_dict_from_metadata_with_flags(&m3, AV_DICT_MULTIKEY | AV_DICT_DEDUP).unwrap();
    assert_eq!(d3.count(), 2);
    assert_eq!(d3.to_metadata(), meta(&[("k", "1"), ("k", "2")]));

    // Known answer from the upstream tests/dict.c escaping block.
    let m4 = meta(&[("b,b", "bbb"), ("c=c", "ccc")]);
    let d4 = av_dict_from_metadata(&m4).unwrap();
    let s = av_dict_get_string(Some(&d4), '=', ',').unwrap();
    assert_eq!(s, "b\\,b=bbb,c\\=c=ccc");
    let mut parsed = None;
    assert_eq!(av_dict_parse_string(&mut parsed, Some(&s), "=", ",", 0), 0);
    assert_eq!(av_dict_to_metadata(parsed.as_ref()), m4);

    // AV_DICT_MATCH_CASE / IGNORE_SUFFIX are forwarded through the flags
    // variant.
    let m5 = meta(&[("Key", "1"), ("key", "2")]);
    let d5 = av_dict_from_metadata_with_flags(&m5, AV_DICT_MATCH_CASE).unwrap();
    assert_eq!(d5.count(), 2);
    // get_value() / get() use av_dict_get(..., flags = 0): case-insensitive.
    assert_eq!(d5.get_value("Key"), Some("1"));
    assert_eq!(d5.get_value("key"), Some("1"));
    assert_eq!(
        av_dict_get(Some(&d5), "key", None, AV_DICT_MATCH_CASE).and_then(|e| e.value.as_deref()),
        Some("2")
    );
}

// ===========================================================================
// System ffmpeg/ffprobe discovery (skips when absent)
// ===========================================================================

fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool. Cargo prepends the workspace `target/debug`
/// to `PATH`, so candidates whose `-version` mentions "rustmpeg" are skipped.
fn system_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

#[test]
fn ffmetadata_cli_matches_metadata_bridge() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_b21_meta_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out_path = dir.join("meta.txt");
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            "0.1",
            "-metadata",
            "a=1",
            "-metadata",
            "b=2",
            "-metadata",
            "A=3",
            "-f",
            "ffmetadata",
        ])
        .arg(&out_path)
        .arg("-y")
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg ffmetadata conversion failed");
    let text = std::fs::read_to_string(&out_path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // Byte-exact prefix from the 9.1 binary: header, then b=2, A=3 (the
    // case-insensitive overwrite of "a" moves it to the end).
    assert!(
        text.starts_with(";FFMETADATA1\nb=2\nA=3\n"),
        "unexpected ffmetadata output: {text:?}"
    );

    // Our bridge gives the same body (excluding the muxer-added encoder tag).
    let m = meta(&[("a", "1"), ("b", "2"), ("A", "3")]);
    let dict = av_dict_from_metadata(&m).unwrap();
    let body = av_dict_get_string(Some(&dict), '=', '\n').unwrap();
    let cli_body: String = text
        .lines()
        .skip(1)
        .take_while(|l| !l.starts_with("encoder="))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(body, cli_body);
}

// ===========================================================================
// AVChannelLayout order + `ffmpeg -layouts` observable
// ===========================================================================

fn channel_name_str(id: i32) -> String {
    let mut bp = AVBPrint::default();
    av_channel_name_bprint(&mut bp, id);
    bprint_str(&bp)
}

fn channel_description_str(id: i32) -> String {
    let mut bp = AVBPrint::default();
    av_channel_description_bprint(&mut bp, id);
    bprint_str(&bp)
}

/// Standard layout decomposition exactly as printed by the upstream
/// `av_channel_layout_standard()` loop (name plus channels in index order).
fn standard_layouts() -> Vec<(String, String)> {
    let mut iter = 0usize;
    std::iter::from_fn(|| AVChannelLayout::standard(&mut iter))
        .map(|l| {
            let mut b = String::new();
            for i in 0..63 {
                let idx = l.index_from_channel(i);
                if idx >= 0 {
                    if idx != 0 {
                        b.push('+');
                    }
                    b.push_str(&channel_name_str(i));
                }
            }
            (l.describe(), b)
        })
        .collect()
}

#[test]
fn ffmpeg_layouts_cli_matches_av_channel_layout() {
    // Pure known-answer checks (also cover the 9.1 AV_CH_LAYOUT_5POINT1
    // value: 0x60f, i.e. 5.1(side), not the old 0x3f).
    let cl = AVChannelLayout::from_mask(0x60f).unwrap();
    assert_eq!(cl.order, AV_CHANNEL_ORDER_NATIVE);
    assert_eq!(cl.nb_channels, 6);
    assert_eq!(cl.describe(), "5.1(side)");
    let back = AVChannelLayout::from_mask(0x3f).unwrap();
    assert_eq!(back.describe(), "5.1");

    let custom = AVChannelLayout::from_string("FR+FL@Foo+USR63@Foo").unwrap();
    assert_eq!(custom.order, AV_CHANNEL_ORDER_CUSTOM);
    assert_eq!(custom.nb_channels, 3);
    assert_eq!(
        custom.describe(),
        "3 channels (FR+FL@Foo+USR63@Foo)"
    );
    let ambi = AVChannelLayout::from_string("ambisonic 2+stereo").unwrap();
    assert_eq!(ambi.describe(), "ambisonic 2+stereo");

    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-layouts"])
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg -layouts failed");
    let text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");

    let mut channels: Vec<(String, String)> = Vec::new();
    let mut layouts: Vec<(String, String)> = Vec::new();
    let mut section = 0;
    for line in text.lines() {
        if line == "Individual channels:" {
            section = 1;
            continue;
        }
        if line == "Standard channel layouts:" {
            section = 2;
            continue;
        }
        if line.is_empty() || line.starts_with("NAME") {
            continue;
        }
        if section == 1 || section == 2 {
            let (name, rest) = line.split_at(14);
            let name = name.trim_end().to_string();
            let rest = rest.trim_start().to_string();
            if section == 1 {
                channels.push((name, rest));
            } else {
                layouts.push((name, rest));
            }
        }
    }

    // Individual channels: every known AVChannel id in 0..63 (the ones whose
    // name is not the "USR<id>" fallback).
    let expected_channels: Vec<(String, String)> = (0..63)
        .map(|id| (channel_name_str(id), channel_description_str(id)))
        .filter(|(name, _)| !name.starts_with("USR"))
        .collect();
    assert_eq!(channels, expected_channels);

    assert_eq!(layouts, standard_layouts());
    // The static expected table itself matches the FATE ref's standard block.
    let fate_standard: Vec<String> = CHANNEL_LAYOUT_FATE
        .lines()
        .skip_while(|l| *l != "Testing av_channel_layout_standard")
        .skip(1)
        .take_while(|l| !l.is_empty())
        .map(|l| format!("{:<14} {}", &l[..14].trim_end(), l[15..].trim_start()))
        .collect();
    let ours: Vec<String> = layouts
        .iter()
        .map(|(n, d)| format!("{n:<14} {d}"))
        .collect();
    assert_eq!(ours, fate_standard);
}

// ===========================================================================
// AVPacketSideData / coded side data on AVCodecParameters
// ===========================================================================

/// Upstream `av_packet_side_data_name()` table for `AV_PKT_DATA_PALETTE` (0)
/// through `AV_PKT_DATA_GAIN_MAP_PARAMS` (43) from libavcodec/packet.c.
const SIDE_DATA_NAMES: [&str; 44] = [
    "Palette",
    "New Extradata",
    "Param Change",
    "H263 MB Info",
    "Replay Gain",
    "Display Matrix",
    "Stereo 3D",
    "Audio Service Type",
    "Quality stats",
    "Fallback track",
    "CPB properties",
    "Skip Samples",
    "JP Dual Mono",
    "Strings Metadata",
    "Subtitle Position",
    "Matroska BlockAdditional",
    "WebVTT ID",
    "WebVTT Settings",
    "Metadata Update",
    "MPEGTS Stream ID",
    "Mastering display metadata",
    "Spherical Mapping",
    "Content light level metadata",
    "A53 Closed Captions",
    "Encryption initialization data",
    "Encryption info",
    "Active Format Description data",
    "Producer Reference Time",
    "ICC Profile",
    "DOVI configuration record",
    "SMPTE ST 12-1:2014 timecode",
    "HDR10+ Dynamic Metadata (SMPTE 2094-40)",
    "IAMF Mix Gain Parameter Data",
    "IAMF Demixing Info Parameter Data",
    "IAMF Recon Gain Info Parameter Data",
    "Ambient viewing environment",
    "Frame Cropping",
    "LCEVC NAL data",
    "3D Reference Displays Info",
    "RTCP Sender Report",
    "EXIF metadata",
    "HDR Dynamic Metadata (SMPTE 2094-50)",
    "HEVC enhancement-layer decoder configuration",
    "Gain Map Parameters",
];

#[test]
fn packet_side_data_names_match_packet_c() {
    assert_eq!(SIDE_DATA_NAMES.len(), rustmpeg_util::codec_par::AV_PKT_DATA_NB as usize);
    for (i, name) in SIDE_DATA_NAMES.iter().enumerate() {
        assert_eq!(av_packet_side_data_name(i as i32), Some(*name), "type {i}");
    }
    for bad in [-1, 44, 45, 100, i32::MIN, i32::MAX] {
        assert_eq!(av_packet_side_data_name(bad), None, "type {bad}");
    }
}

#[test]
fn packet_side_data_array_helpers_match_packet_c() {
    use rustmpeg_util::codec_par::{
        AV_PKT_DATA_DISPLAYMATRIX, AV_PKT_DATA_MPEGTS_STREAM_ID, AV_PKT_DATA_STEREO3D,
    };

    let mut sd: Vec<AVPacketSideData> = Vec::new();
    assert!(av_packet_side_data_get(&sd, AV_PKT_DATA_STEREO3D).is_none());

    // av_packet_side_data_add(): append a new type.
    let e = av_packet_side_data_add(&mut sd, AV_PKT_DATA_STEREO3D, vec![1, 2, 3], 0).unwrap();
    assert_eq!(e.type_, AV_PKT_DATA_STEREO3D);
    assert_eq!(e.size(), 3);

    // av_packet_side_data_new(): zero-filled entry.
    let e = av_packet_side_data_new(&mut sd, AV_PKT_DATA_DISPLAYMATRIX, 4, 0).unwrap();
    assert_eq!(e.type_, AV_PKT_DATA_DISPLAYMATRIX);
    assert_eq!(e.data, vec![0, 0, 0, 0]);

    // av_packet_side_data_add() on an existing type replaces the first entry in
    // place.
    let e = av_packet_side_data_add(&mut sd, AV_PKT_DATA_STEREO3D, vec![9], 0).unwrap();
    assert_eq!(e.data, vec![9]);
    assert_eq!(sd.len(), 2);
    assert_eq!(sd[0].type_, AV_PKT_DATA_STEREO3D);
    assert_eq!(sd[0].data, vec![9]);
    assert_eq!(sd[1].type_, AV_PKT_DATA_DISPLAYMATRIX);

    assert_eq!(
        av_packet_side_data_get(&sd, AV_PKT_DATA_STEREO3D).unwrap().data,
        vec![9]
    );
    assert!(av_packet_side_data_get(&sd, AV_PKT_DATA_MPEGTS_STREAM_ID).is_none());

    // The standalone array helper has no AV_PKT_DATA_NB cap (that cap lives in
    // packet-level av_packet_add_side_data()).
    let mut all = Vec::new();
    for t in 0..rustmpeg_util::codec_par::AV_PKT_DATA_NB {
        assert!(av_packet_side_data_add(&mut all, t, vec![t as u8], 0).is_some());
    }
    assert_eq!(all.len(), 44);
    assert!(av_packet_side_data_add(&mut all, 100, vec![], 0).is_some());
    assert_eq!(all.len(), 45);

    // av_packet_side_data_remove(): removes the *last* entry of the type and
    // moves the last array element into its slot.
    let mut rem = vec![
        AVPacketSideData::new(1, vec![10]),
        AVPacketSideData::new(2, vec![20]),
        AVPacketSideData::new(1, vec![11]),
        AVPacketSideData::new(3, vec![30]),
    ];
    av_packet_side_data_remove(&mut rem, 1);
    assert_eq!(
        rem,
        vec![
            AVPacketSideData::new(1, vec![10]),
            AVPacketSideData::new(2, vec![20]),
            AVPacketSideData::new(3, vec![30]),
        ]
    );
    // Removing the last element's type just truncates.
    let mut rem2 = vec![
        AVPacketSideData::new(5, vec![1]),
        AVPacketSideData::new(6, vec![2]),
    ];
    av_packet_side_data_remove(&mut rem2, 6);
    assert_eq!(rem2, vec![AVPacketSideData::new(5, vec![1])]);
    // Removing an absent type is a no-op.
    av_packet_side_data_remove(&mut rem2, 99);
    assert_eq!(rem2.len(), 1);

    // av_packet_side_data_free(): empties the array and resets the count.
    av_packet_side_data_free(&mut rem);
    assert!(rem.is_empty());

    // codec_parameters_copy_side_data(): None leaves dst untouched, Some clones
    // deeply, ourselves included.
    let src = vec![
        AVPacketSideData::new(5, vec![1, 2, 3]),
        AVPacketSideData::new(11, vec![4]),
    ];
    let mut dst = vec![AVPacketSideData::new(99, vec![7])];
    assert_eq!(codec_parameters_copy_side_data(&mut dst, None), 0);
    assert_eq!(dst, vec![AVPacketSideData::new(99, vec![7])]);
    assert_eq!(codec_parameters_copy_side_data(&mut dst, Some(&src)), 0);
    assert_eq!(dst, src);
    dst[0].data[0] = 0xff;
    assert_eq!(src[0].data, vec![1, 2, 3]);
    assert_eq!(codec_parameters_copy_side_data(&mut dst, Some(&[])), 0);
    assert!(dst.is_empty());
}

#[test]
fn codec_parameters_defaults_match_codec_par_c() {
    let par = avcodec_parameters_alloc();
    assert_eq!(par.codec_type, -1); // AVMEDIA_TYPE_UNKNOWN
    assert_eq!(par.codec_id, 0); // AV_CODEC_ID_NONE
    assert_eq!(par.codec_tag, 0);
    assert!(par.extradata.is_empty());
    assert!(par.coded_side_data.is_empty());
    assert_eq!(par.format, -1);
    assert_eq!(par.bit_rate, 0);
    assert_eq!(par.bits_per_coded_sample, 0);
    assert_eq!(par.bits_per_raw_sample, 0);
    assert_eq!(par.profile, AV_PROFILE_UNKNOWN);
    assert_eq!(par.level, AV_LEVEL_UNKNOWN);
    assert_eq!(par.width, 0);
    assert_eq!(par.height, 0);
    assert_eq!(par.sample_aspect_ratio, rustmpeg_util::AVRational::new(0, 1));
    assert_eq!(par.framerate, rustmpeg_util::AVRational::new(0, 1));
    assert_eq!(par.field_order, AV_FIELD_UNKNOWN);
    assert_eq!(par.color_range, 0);
    assert_eq!(par.color_primaries, 2);
    assert_eq!(par.color_trc, 2);
    assert_eq!(par.color_space, 2);
    assert_eq!(par.chroma_location, 0);
    assert_eq!(par.video_delay, 0);
    assert_eq!(par.ch_layout, AVChannelLayout::default());
    assert_eq!(par.ch_layout.order, AV_CHANNEL_ORDER_UNSPEC);
    assert_eq!(par.sample_rate, 0);
    assert_eq!(par.block_align, 0);
    assert_eq!(par.frame_size, 0);
    assert_eq!(par.initial_padding, 0);
    assert_eq!(par.trailing_padding, 0);
    assert_eq!(par.seek_preroll, 0);
    assert_eq!(par.alpha_mode, AVALPHA_MODE_UNSPECIFIED);
    // Default::default() is the allocated state.
    assert_eq!(AVCodecParameters::default(), par);
}

#[test]
fn codec_parameters_copy_preserves_coded_side_data_and_layout_order() {
    let mut src = avcodec_parameters_alloc();
    src.codec_type = 1; // AVMEDIA_TYPE_VIDEO
    src.codec_id = 12; // AV_CODEC_ID_MPEG4
    src.codec_tag = u32::from_le_bytes(*b"mp4v");
    src.extradata = vec![0x00, 0x00, 0x01, 0xb0];
    src.format = 0;
    src.width = 64;
    src.height = 48;
    src.bit_rate = 28300;
    src.profile = 77;
    src.level = 10;
    src.alpha_mode = AVALPHA_MODE_PREMULTIPLIED;
    src.coded_side_data = vec![
        AVPacketSideData::new(
            rustmpeg_util::codec_par::AV_PKT_DATA_DISPLAYMATRIX,
            displaymatrix_bytes(),
        ),
        AVPacketSideData::new(
            rustmpeg_util::codec_par::AV_PKT_DATA_3D_REFERENCE_DISPLAYS,
            vec![1, 2, 3],
        ),
    ];
    // Full AVChannelLayout with CUSTOM order and channel names: the order, the
    // custom map and the names must all survive the copy.
    src.ch_layout = AVChannelLayout::from_string("FL@Foo+FR@Bar").unwrap();
    assert_eq!(src.ch_layout.order, AV_CHANNEL_ORDER_CUSTOM);
    assert_eq!(src.ch_layout.describe(), "2 channels (FL@Foo+FR@Bar)");

    let mut dst = AVCodecParameters::default();
    dst.extradata = vec![9, 9];
    dst.coded_side_data = vec![AVPacketSideData::new(0, vec![7])];
    dst.ch_layout = AVChannelLayout::from_mask(0x4).unwrap();
    dst.alpha_mode = AVALPHA_MODE_STRAIGHT;

    assert_eq!(avcodec_parameters_copy(&mut dst, &src), 0);
    assert_eq!(dst, src);
    assert_eq!(dst.alpha_mode, AVALPHA_MODE_PREMULTIPLIED);
    assert_eq!(dst.coded_side_data.len(), 2);
    assert_eq!(dst.coded_side_data[0].type_, 5);
    assert_eq!(dst.coded_side_data[0].data, displaymatrix_bytes());
    assert_eq!(dst.ch_layout.order, AV_CHANNEL_ORDER_CUSTOM);
    assert_eq!(dst.ch_layout.map.len(), 2);
    assert_eq!(dst.ch_layout.map[0].name, "Foo");
    assert_eq!(dst.ch_layout.map[1].name, "Bar");
    assert_eq!(dst.ch_layout.describe(), "2 channels (FL@Foo+FR@Bar)");

    // Deep copies: mutating dst's side data, extradata or layout does not
    // affect src.
    dst.coded_side_data[0].data[0] = 0xff;
    dst.extradata[0] = 0xff;
    dst.ch_layout.map[0].name = "Changed".into();
    assert_eq!(src.coded_side_data[0].data[0], 0);
    assert_eq!(src.extradata[0], 0);
    assert_eq!(src.ch_layout.map[0].name, "Foo");

    // Copying a parameter set without extradata leaves an empty Vec.
    let mut src2 = avcodec_parameters_alloc();
    src2.codec_type = 1;
    let mut dst2 = dst.clone();
    assert_eq!(avcodec_parameters_copy(&mut dst2, &src2), 0);
    assert!(dst2.extradata.is_empty());
    assert!(dst2.coded_side_data.is_empty());
    assert_eq!(dst2.ch_layout, AVChannelLayout::default());

    // codec_parameters_reset() restores the allocated state and clears the
    // owned members.
    codec_parameters_reset(&mut dst);
    assert_eq!(dst, avcodec_parameters_alloc());
    assert!(dst.coded_side_data.is_empty());
    assert!(dst.extradata.is_empty());
    assert_eq!(dst.ch_layout, AVChannelLayout::default());

    // avcodec_parameters_free() resets then clears the pointer.
    let mut slot = Some(src);
    avcodec_parameters_free(&mut slot);
    assert!(slot.is_none());
    let mut empty: Option<AVCodecParameters> = None;
    avcodec_parameters_free(&mut empty);
    assert!(empty.is_none());
}

// ===========================================================================
// Coded displaymatrix side data vs. ffprobe CLI observable
// ===========================================================================

/// The display matrix ffprobe 9.1 prints for a 90-degree rotated stream
/// (rows `a b u / c d v / x y w`, 16.16 fixed point with `w` 2.30).
const FFMPEG_DISPLAYMATRIX: [i32; 9] = [0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30];

fn displaymatrix_bytes() -> Vec<u8> {
    FFMPEG_DISPLAYMATRIX
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// The `[SIDE_DATA]` block `ffprobe -show_streams` prints for the rotated
/// MPEG-4 file, captured from FFmpeg 9.1-full_build-www.gyan.dev.
const FFPROBE_SIDE_DATA_BLOCK: &str = "[SIDE_DATA]
side_data_type=Display Matrix
displaymatrix=
00000000:            0      -65536           0
00000001:        65536           0           0
00000002:            0           0  1073741824

rotation=90
[/SIDE_DATA]";

/// Parse a `ffprobe -show_streams` output's `[SIDE_DATA]` block into the 9
/// matrix values and the rotation string.
fn parse_side_data_block(text: &str) -> Option<([i32; 9], String)> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().position(|l| *l == "[SIDE_DATA]")?;
    let end = lines.iter().position(|l| *l == "[/SIDE_DATA]")?;
    let mut matrix = [0i32; 9];
    let mut n = 0usize;
    let mut rotation = String::new();
    for line in &lines[start..=end] {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("rotation=") {
            rotation = rest.to_string();
        } else if let Some((offset, values)) = trimmed.split_once(':') {
            if offset.chars().all(|c| c.is_ascii_hexdigit()) {
                for tok in values.split_whitespace() {
                    if n < 9 {
                        matrix[n] = tok.parse::<i32>().unwrap();
                    }
                    n += 1;
                }
            }
        }
    }
    if n != 9 || rotation.is_empty() {
        return None;
    }
    Some((matrix, rotation))
}

#[test]
fn displaymatrix_coded_side_data_matches_ffprobe() {
    // The static known-answer block parses to the matrix ffmpeg 9.1 exports.
    let (matrix, rotation) = parse_side_data_block(FFPROBE_SIDE_DATA_BLOCK).unwrap();
    assert_eq!(matrix, FFMPEG_DISPLAYMATRIX);
    assert_eq!(rotation, "90");
    assert_eq!(av_display_rotation_get(&matrix), 90.0);

    // Our setter with the opposite sign produces exactly the matrix ffmpeg
    // stores for rotation=90.
    let mut set_matrix = [0i32; 9];
    av_display_rotation_set(&mut set_matrix, -90.0);
    assert_eq!(set_matrix, FFMPEG_DISPLAYMATRIX);

    // Carry it as coded side data on AVCodecParameters through a copy.
    let mut par = avcodec_parameters_alloc();
    par.coded_side_data.push(AVPacketSideData::new(
        5, // AV_PKT_DATA_DISPLAYMATRIX
        displaymatrix_bytes(),
    ));
    let mut copy = avcodec_parameters_alloc();
    assert_eq!(avcodec_parameters_copy(&mut copy, &par), 0);
    assert_eq!(
        av_packet_side_data_name(copy.coded_side_data[0].type_),
        Some("Display Matrix")
    );
    let copied: [i32; 9] = copy.coded_side_data[0]
        .data
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert_eq!(copied, FFMPEG_DISPLAYMATRIX);
    assert_eq!(av_display_rotation_get(&copied), 90.0);

    // Live observable: generate a 90-degree rotated MP4 and compare ffprobe.
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = system_bin("ffprobe") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_b21_dm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let plain = dir.join("plain.mp4");
    let rot = dir.join("rot.mp4");

    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=5:duration=0.4",
            "-c:v",
            "mpeg4",
        ])
        .arg(&plain)
        .arg("-y")
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg encode failed");
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-display_rotation",
            "90",
            "-i",
        ])
        .arg(&plain)
        .args(["-c", "copy"])
        .arg(&rot)
        .arg("-y")
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg remux failed");
    let out = Command::new(&ffprobe)
        .args(["-hide_banner", "-v", "error", "-show_streams"])
        .arg(&rot)
        .output()
        .unwrap();
    assert!(out.status.success(), "ffprobe failed");
    let probe_text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let _ = std::fs::remove_dir_all(&dir);

    let (live_matrix, live_rotation) =
        parse_side_data_block(&probe_text).expect("no [SIDE_DATA] block in ffprobe output");
    assert_eq!(live_matrix, FFMPEG_DISPLAYMATRIX);
    assert_eq!(live_rotation, "90");
    assert_eq!(av_display_rotation_get(&live_matrix), 90.0);
    // And the live block is byte-identical to the embedded 9.1 capture.
    let block_start = probe_text.find("[SIDE_DATA]").unwrap();
    let block_end = probe_text.find("[/SIDE_DATA]").unwrap() + "[/SIDE_DATA]".len();
    assert_text_eq(
        &probe_text[block_start..block_end],
        FFPROBE_SIDE_DATA_BLOCK,
        "ffprobe [SIDE_DATA]",
    );
}
