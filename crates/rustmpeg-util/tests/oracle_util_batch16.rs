//! Oracle batch 16 for `libavutil/reverse.c`, `side_data.c`, `stereo3d.c` and
//! `tdrdi.c` (release/9.1).
//!
//! Oracle sources: the upstream unit tests replayed against the real
//! release/9.1 libavutil (prebuilt `libavutil.a` from a scratch FFmpeg tree,
//! MSYS2 ucrt64 gcc), with every printed line captured byte for byte:
//! * `side_data`: `libavutil/tests/side_data.c` verbatim, plus
//!   `libavutil/tests/side_data_array.c` (its `frame.c` include replaced by
//!   `frame.h` + `avassert.h`; the tested logic is unchanged);
//! * `stereo3d`: `libavutil/tests/stereo3d.c` verbatim;
//! * `tdrdi`: `libavutil/tests/tdrdi.c` verbatim;
//! * `reverse`: no upstream test exists; a C harness linked against
//!   release/9.1 libavutil reports the table checksum (`sum=32640 xor=0`),
//!   and the port additionally checks `ff_reverse[x] == x.reverse_bits()`
//!   and involution.
//!
//! No ffmpeg CLI option routes these helpers through the command line, so
//! the compiled upstream code is the oracle.

use std::fmt::Write as _;
use std::sync::Mutex;

use rustmpeg_util::display::av_display_rotation_set;
use rustmpeg_util::downmix_info::{AVDownmixInfo, downmix_type};
use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{AVBuffer, AVFrameSideData, av_frame_alloc, frame_side_data};
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get};
use rustmpeg_util::opt::{av_dict_get, av_dict_set};
use rustmpeg_util::reverse::ff_reverse;
use rustmpeg_util::side_data::{
    AV_FRAME_SIDE_DATA_FLAG_NEW_REF, AV_FRAME_SIDE_DATA_FLAG_REPLACE,
    AV_FRAME_SIDE_DATA_FLAG_UNIQUE, AV_SIDE_DATA_PROP_GLOBAL, EEXIST, av_frame_side_data_add,
    av_frame_side_data_clone, av_frame_side_data_desc, av_frame_side_data_free,
    av_frame_side_data_get, av_frame_side_data_name, av_frame_side_data_new,
    av_frame_side_data_remove, av_frame_side_data_remove_by_props,
};
use rustmpeg_util::spherical::av_spherical_alloc;
use rustmpeg_util::stereo3d::{
    AVStereo3D, av_stereo3d_alloc, av_stereo3d_alloc_size, av_stereo3d_create_side_data,
    av_stereo3d_from_name, av_stereo3d_primary_eye_from_name, av_stereo3d_primary_eye_name,
    av_stereo3d_type_name, av_stereo3d_view_from_name, av_stereo3d_view_name, primary_eye,
    stereo3d_type, stereo3d_view,
};
use rustmpeg_util::tdrdi::{
    AV3DReferenceDisplay, AV3DReferenceDisplaysInfo, av_set_tdrdi_display, av_tdrdi_alloc,
    av_tdrdi_get_display, av_tdrdi_header,
};

/// `av_max_alloc` is process-global (like upstream); every test in this file
/// takes the lock so OOM injection cannot leak into a concurrent test.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets `av_max_alloc` and restores the previous value on drop.
struct MaxAllocGuard {
    old: usize,
}

impl MaxAllocGuard {
    fn set(limit: usize) -> Self {
        let old = av_max_alloc_get();
        av_max_alloc(limit);
        Self { old }
    }
}

impl Drop for MaxAllocGuard {
    fn drop(&mut self) {
        av_max_alloc(self.old);
    }
}

fn yesno(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn okfail(b: bool) -> &'static str {
    if b { "OK" } else { "FAIL" }
}

// =========================================================================
// libavutil/reverse.c
// =========================================================================

#[test]
fn reverse_table() {
    let _guard = lock();

    // C harness against release/9.1 libavutil: sum=32640 xor=0.
    let mut sum = 0u32;
    let mut xr = 0u8;
    for (i, &v) in ff_reverse.iter().enumerate() {
        assert_eq!(v, (i as u8).reverse_bits(), "ff_reverse[{i}]");
        assert_eq!(ff_reverse[v as usize], i as u8, "involution at {i}");
        sum += u32::from(v);
        xr ^= v;
    }
    assert_eq!((sum, xr), (32640, 0));
    assert_eq!(ff_reverse[0], 0x00);
    assert_eq!(ff_reverse[255], 0xFF);
    assert_eq!(ff_reverse[0b1011_0001], 0b1000_1101);
}

// =========================================================================
// libavutil/stereo3d.c
// =========================================================================

/// Exact stdout of `libavutil/tests/stereo3d.c` built from release/9.1.
const STEREO3D_EXPECTED: &str = r##"Testing av_stereo3d_alloc_size()
alloc_size: OK, size>0: yes
alloc: OK

Testing av_stereo3d_create_side_data()
create_side_data: OK

Testing av_stereo3d_type_name()
type 0: 2D
type 1: side by side
type 2: top and bottom
type 3: frame alternate
type 4: checkerboard
type 5: side by side (quincunx subsampling)
type 6: interleaved lines
type 7: interleaved columns
type 8: unspecified
out of range: unknown

Testing av_stereo3d_from_name()
2D: 0
side by side: 1
top and bottom: 2
frame alternate: 3
checkerboard: 4
side by side (quincunx subsampling): 5
interleaved lines: 6
interleaved columns: 7
unspecified: 8
nonexistent: -1

Testing type name round-trip
type roundtrip 0 (2D): OK
type roundtrip 1 (side by side): OK
type roundtrip 2 (top and bottom): OK
type roundtrip 3 (frame alternate): OK
type roundtrip 4 (checkerboard): OK
type roundtrip 5 (side by side (quincunx subsampling)): OK
type roundtrip 6 (interleaved lines): OK
type roundtrip 7 (interleaved columns): OK
type roundtrip 8 (unspecified): OK

Testing av_stereo3d_view_name()
view 0: packed
view 1: left
view 2: right
view 3: unspecified
out of range: unknown

Testing view name round-trip
view roundtrip 0 (packed): OK
view roundtrip 1 (left): OK
view roundtrip 2 (right): OK
view roundtrip 3 (unspecified): OK

Testing av_stereo3d_view_from_name()
packed: 0
left: 1
right: 2
unspecified: 3
nonexistent: -1

Testing av_stereo3d_primary_eye_name()
eye 0: none
eye 1: left
eye 2: right
out of range: unknown

Testing av_stereo3d_primary_eye_from_name()
none: 0
left: 1
right: 2
nonexistent: -1
"##;

/// 1:1 replay of `libavutil/tests/stereo3d.c`.
fn stereo3d_upstream_output() -> String {
    let mut out = String::new();

    writeln!(out, "Testing av_stereo3d_alloc_size()").unwrap();
    let mut size = 0usize;
    let s3d = av_stereo3d_alloc_size(Some(&mut size));
    writeln!(
        out,
        "alloc_size: {}, size>0: {}",
        okfail(s3d.is_some()),
        yesno(size > 0)
    )
    .unwrap();
    let _ = s3d;

    let s3d = av_stereo3d_alloc();
    writeln!(out, "alloc: {}", okfail(s3d.is_some())).unwrap();
    let _ = s3d;

    writeln!(out, "\nTesting av_stereo3d_create_side_data()").unwrap();
    let mut frame = av_frame_alloc();
    let s3d = av_stereo3d_create_side_data(&mut frame);
    writeln!(out, "create_side_data: {}", okfail(s3d.is_some())).unwrap();
    let _ = s3d;
    let _ = frame;

    writeln!(out, "\nTesting av_stereo3d_type_name()").unwrap();
    for i in 0..=stereo3d_type::AV_STEREO3D_UNSPEC {
        writeln!(out, "type {}: {}", i, av_stereo3d_type_name(i as u32)).unwrap();
    }
    writeln!(out, "out of range: {}", av_stereo3d_type_name(100)).unwrap();

    writeln!(out, "\nTesting av_stereo3d_from_name()").unwrap();
    const TYPE_NAMES: [&str; 9] = [
        "2D",
        "side by side",
        "top and bottom",
        "frame alternate",
        "checkerboard",
        "side by side (quincunx subsampling)",
        "interleaved lines",
        "interleaved columns",
        "unspecified",
    ];
    for name in TYPE_NAMES {
        writeln!(out, "{}: {}", name, av_stereo3d_from_name(name)).unwrap();
    }
    writeln!(out, "nonexistent: {}", av_stereo3d_from_name("nonexistent")).unwrap();

    writeln!(out, "\nTesting type name round-trip").unwrap();
    for i in 0..=stereo3d_type::AV_STEREO3D_UNSPEC {
        let name = av_stereo3d_type_name(i as u32);
        let rt = av_stereo3d_from_name(name);
        writeln!(out, "type roundtrip {} ({}): {}", i, name, okfail(rt == i)).unwrap();
    }

    writeln!(out, "\nTesting av_stereo3d_view_name()").unwrap();
    for i in 0..=stereo3d_view::AV_STEREO3D_VIEW_UNSPEC {
        writeln!(out, "view {}: {}", i, av_stereo3d_view_name(i as u32)).unwrap();
    }
    writeln!(out, "out of range: {}", av_stereo3d_view_name(100)).unwrap();

    writeln!(out, "\nTesting view name round-trip").unwrap();
    for i in 0..=stereo3d_view::AV_STEREO3D_VIEW_UNSPEC {
        let name = av_stereo3d_view_name(i as u32);
        let rt = av_stereo3d_view_from_name(name);
        writeln!(out, "view roundtrip {} ({}): {}", i, name, okfail(rt == i)).unwrap();
    }

    writeln!(out, "\nTesting av_stereo3d_view_from_name()").unwrap();
    for name in ["packed", "left", "right", "unspecified"] {
        writeln!(out, "{}: {}", name, av_stereo3d_view_from_name(name)).unwrap();
    }
    writeln!(
        out,
        "nonexistent: {}",
        av_stereo3d_view_from_name("nonexistent")
    )
    .unwrap();

    writeln!(out, "\nTesting av_stereo3d_primary_eye_name()").unwrap();
    for i in 0..=primary_eye::AV_PRIMARY_EYE_RIGHT {
        writeln!(out, "eye {}: {}", i, av_stereo3d_primary_eye_name(i as u32)).unwrap();
    }
    writeln!(out, "out of range: {}", av_stereo3d_primary_eye_name(100)).unwrap();

    writeln!(out, "\nTesting av_stereo3d_primary_eye_from_name()").unwrap();
    for name in ["none", "left", "right"] {
        writeln!(out, "{}: {}", name, av_stereo3d_primary_eye_from_name(name)).unwrap();
    }
    writeln!(
        out,
        "nonexistent: {}",
        av_stereo3d_primary_eye_from_name("nonexistent")
    )
    .unwrap();

    out
}

#[test]
fn stereo3d_matches_upstream_test() {
    let _guard = lock();
    assert_eq!(stereo3d_upstream_output(), STEREO3D_EXPECTED);
}

#[test]
fn stereo3d_layout_and_defaults() {
    let _guard = lock();
    // C harness: sizeof(AVStereo3D)=36, offsets 0/4/8/12/16/20/28.
    assert_eq!(AVStereo3D::SIZE, 36);
    assert_eq!(std::mem::offset_of!(AVStereo3D, type_), 0);
    assert_eq!(std::mem::offset_of!(AVStereo3D, flags), 4);
    assert_eq!(std::mem::offset_of!(AVStereo3D, view), 8);
    assert_eq!(std::mem::offset_of!(AVStereo3D, primary_eye), 12);
    assert_eq!(std::mem::offset_of!(AVStereo3D, baseline), 16);
    assert_eq!(
        std::mem::offset_of!(AVStereo3D, horizontal_disparity_adjustment),
        20
    );
    assert_eq!(
        std::mem::offset_of!(AVStereo3D, horizontal_field_of_view),
        28
    );

    let s3d = av_stereo3d_alloc().expect("alloc");
    assert_eq!(s3d.horizontal_disparity_adjustment.num, 0);
    assert_eq!(s3d.horizontal_disparity_adjustment.den, 1);
    assert_eq!(s3d.horizontal_field_of_view.num, 0);
    assert_eq!(s3d.horizontal_field_of_view.den, 1);
    assert_eq!(s3d.type_, 0);
    assert_eq!(s3d.flags, 0);
    assert_eq!(s3d.view, 0);
    assert_eq!(s3d.primary_eye, 0);
    assert_eq!(s3d.baseline, 0);

    // Byte layout round-trip.
    let s3d = AVStereo3D {
        type_: stereo3d_type::AV_STEREO3D_SIDEBYSIDE,
        view: stereo3d_view::AV_STEREO3D_VIEW_PACKED,
        primary_eye: primary_eye::AV_PRIMARY_EYE_LEFT,
        baseline: 65000,
        ..AVStereo3D::default()
    };
    let bytes = s3d.to_bytes();
    assert_eq!(bytes.len(), 36);
    assert_eq!(AVStereo3D::from_bytes(&bytes), Some(s3d));
    assert_eq!(AVStereo3D::from_bytes(&bytes[..35]), None);

    // OOM through av_max_alloc: size is set to 0 and NULL is returned.
    let mut size = usize::MAX;
    {
        let _oom = MaxAllocGuard::set(1);
        assert_eq!(av_stereo3d_alloc_size(Some(&mut size)), None);
        assert_eq!(size, 0);
    }
}

// =========================================================================
// libavutil/tdrdi.c
// =========================================================================

/// Exact stdout of `libavutil/tests/tdrdi.c` built from release/9.1.
const TDRDI_EXPECTED: &str = r##"Testing av_tdrdi_alloc()
alloc 1: size>0=yes, num_ref_displays=1
display 0: width_exp=3 width_man=100 left=0 right=1

Testing multiple displays
alloc 3: num_ref_displays=3
display 0: width_exp=1
display 1: width_exp=2
display 2: width_exp=3

alloc (no size): OK

Testing OOM paths
alloc OOM: OK
"##;

/// 1:1 replay of `libavutil/tests/tdrdi.c`.
fn tdrdi_upstream_output() -> String {
    let mut out = String::new();

    writeln!(out, "Testing av_tdrdi_alloc()").unwrap();
    let mut size = 0usize;
    let mut tdrdi = av_tdrdi_alloc(1, Some(&mut size));
    if let Some(buf) = tdrdi.as_mut() {
        let data = buf.as_mut_slice();
        let header = av_tdrdi_header(data).expect("header");
        writeln!(
            out,
            "alloc 1: size>0={}, num_ref_displays={}",
            yesno(size > 0),
            header.num_ref_displays
        )
        .unwrap();

        // C checks the returned pointer equals base + entries_offset. The
        // context layout puts the display array right after the header.
        if header.entries_offset != std::mem::size_of::<AV3DReferenceDisplaysInfo>() {
            writeln!(out, "display 0: pointer inconsistent with entries_offset").unwrap();
        }

        let mut display = av_tdrdi_get_display(data, 0).expect("display 0");
        display.exponent_ref_display_width = 3;
        display.mantissa_ref_display_width = 100;
        display.left_view_id = 0;
        display.right_view_id = 1;
        assert!(av_set_tdrdi_display(data, 0, &display));
        let display = av_tdrdi_get_display(data, 0).expect("display 0");
        writeln!(
            out,
            "display 0: width_exp={} width_man={} left={} right={}",
            display.exponent_ref_display_width,
            display.mantissa_ref_display_width,
            display.left_view_id,
            display.right_view_id
        )
        .unwrap();
    }
    drop(tdrdi);

    writeln!(out, "\nTesting multiple displays").unwrap();
    let mut tdrdi = av_tdrdi_alloc(3, Some(&mut size));
    if let Some(buf) = tdrdi.as_mut() {
        let data = buf.as_mut_slice();
        let header = av_tdrdi_header(data).expect("header");
        writeln!(out, "alloc 3: num_ref_displays={}", header.num_ref_displays).unwrap();
        for i in 0..3u32 {
            let mut display = av_tdrdi_get_display(data, i).expect("display");
            display.exponent_ref_display_width = i as u8 + 1;
            assert!(av_set_tdrdi_display(data, i, &display));
        }
        for i in 0..3u32 {
            let display = av_tdrdi_get_display(data, i).expect("display");
            // Stride consistency: entry i sits at entries_offset + i*entry_size.
            if display.exponent_ref_display_width != i as u8 + 1 {
                writeln!(out, "display {}: pointer inconsistent", i).unwrap();
            }
            writeln!(
                out,
                "display {}: width_exp={}",
                i, display.exponent_ref_display_width
            )
            .unwrap();
        }
    }
    drop(tdrdi);

    let tdrdi = av_tdrdi_alloc(1, None);
    writeln!(out, "\nalloc (no size): {}", okfail(tdrdi.is_some())).unwrap();
    drop(tdrdi);

    writeln!(out, "\nTesting OOM paths").unwrap();
    {
        let _oom = MaxAllocGuard::set(1);
        let tdrdi = av_tdrdi_alloc(1, Some(&mut size));
        writeln!(out, "alloc OOM: {}", okfail(tdrdi.is_none())).unwrap();
    }

    out
}

#[test]
fn tdrdi_matches_upstream_test() {
    let _guard = lock();
    assert_eq!(tdrdi_upstream_output(), TDRDI_EXPECTED);
}

#[test]
fn tdrdi_layout() {
    let _guard = lock();
    // C harness: info sizeof=24, display sizeof=12, entries_offset=24.
    assert_eq!(AV3DReferenceDisplaysInfo::SIZE, 24);
    assert_eq!(AV3DReferenceDisplay::SIZE, 12);
    assert_eq!(
        std::mem::offset_of!(AV3DReferenceDisplaysInfo, entries_offset),
        8
    );
    assert_eq!(
        std::mem::offset_of!(AV3DReferenceDisplaysInfo, entry_size),
        16
    );
    assert_eq!(
        std::mem::offset_of!(AV3DReferenceDisplay, num_sample_shift),
        10
    );

    let mut size = 0usize;
    let buf = av_tdrdi_alloc(3, Some(&mut size)).expect("alloc");
    assert_eq!(size, 24 + 3 * 12);
    assert_eq!(buf.len(), size);
    let header = av_tdrdi_header(buf.as_slice()).expect("header");
    assert_eq!(header.entries_offset, 24);
    assert_eq!(header.entry_size, 12);
    assert_eq!(header.num_ref_displays, 3);
    assert_eq!(header.prec_ref_display_width, 0);
    assert_eq!(header.ref_viewing_distance_flag, 0);
    assert_eq!(header.prec_ref_viewing_dist, 0);
    // Every display starts zeroed.
    for i in 0..3 {
        assert_eq!(
            av_tdrdi_get_display(buf.as_slice(), i),
            Some(AV3DReferenceDisplay::default())
        );
    }
    // Out-of-range index: C asserts, the port returns None.
    assert_eq!(av_tdrdi_get_display(buf.as_slice(), 3), None);
}

// =========================================================================
// libavutil/side_data.c
// =========================================================================

/// `AVMotionVector` (motion_vector.h), declared locally: only its size is
/// used by the side_data test, and motion_vector.c is not part of this batch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AVMotionVector {
    source: i32,
    w: u8,
    h: u8,
    src_x: i16,
    src_y: i16,
    dst_x: i16,
    dst_y: i16,
    flags: u64,
    motion_x: i32,
    motion_y: i32,
    motion_scale: u16,
}

fn set_marker(sd: &mut AVFrameSideData, marker: i32) {
    let ret = av_dict_set(
        &mut sd.metadata,
        Some("marker"),
        Some(&marker.to_string()),
        0,
    );
    assert_eq!(ret, 0);
}

fn entry_marker(sd: &AVFrameSideData) -> String {
    av_dict_get(sd.metadata.as_ref(), "marker", None, 0)
        .map(|e| e.value.clone().unwrap_or_default())
        .unwrap_or_else(|| "none".to_string())
}

fn new_entry(set: &mut Vec<AVFrameSideData>, type_: i32, payload: &[u8], size: usize, marker: i32) {
    let sd = av_frame_side_data_new(set, type_, size, 0).expect("side data");
    assert_eq!(sd.size(), size);
    assert_eq!(payload.len(), size);
    sd.buf.make_mut().copy_from_slice(payload);
    set_marker(sd, marker);
}

fn payload_buffer(payload: &[u8]) -> AVBuffer {
    AVBuffer::from_bytes(payload)
}

fn print_set(out: &mut String, label: &str, set: &[AVFrameSideData]) {
    writeln!(out, "{}: n={}", label, set.len()).unwrap();
    for (i, sd) in set.iter().enumerate() {
        writeln!(
            out,
            "  [{}] {} marker={}",
            i,
            av_frame_side_data_name(sd.type_).expect("name"),
            entry_marker(sd)
        )
        .unwrap();
    }
}

fn print_lookup(out: &mut String, label: &str, set: &[AVFrameSideData], types: &[i32]) {
    writeln!(out, "{}: n={}", label, set.len()).unwrap();
    for &type_ in types {
        let sd = av_frame_side_data_get(set, type_);
        let name = av_frame_side_data_name(type_).expect("name");
        match sd {
            Some(sd) => writeln!(out, "    {}: marker={}", name, entry_marker(sd)).unwrap(),
            None => writeln!(out, "    {}: absent", name).unwrap(),
        }
    }
}

/// Exact stdout of `libavutil/tests/side_data.c` built from release/9.1.
const SIDE_DATA_EXPECTED: &str = r##"Testing av_frame_side_data_desc() / av_frame_side_data_name()
  type=2 name_match=yes props=0x1
  type=17 name_match=yes props=0x8
  type=13 name_match=yes props=0x5
  type=4 name_match=yes props=0x10
  type=20 name_match=yes props=0x2
  invalid type desc=null name=null

Initial set: n=5
  [0] Stereo 3D marker=100
  [1] Metadata relevant to a downmix procedure marker=200
  [2] H.26[45] User Data Unregistered SEI message marker=1
  [3] H.26[45] User Data Unregistered SEI message marker=2
  [4] Spherical Mapping marker=300

Testing av_frame_side_data_get()
  stereo3d: found marker=100 payload_match=yes
  mastering (absent): null

Testing av_frame_side_data_remove()
  after remove SEI_UNREGISTERED: n=3
    Stereo 3D: marker=100
    Metadata relevant to a downmix procedure: marker=200
    H.26[45] User Data Unregistered SEI message: absent
    Spherical Mapping: marker=300
    3x3 displaymatrix: absent
    Motion vectors: absent

Testing av_frame_side_data_remove_by_props()
  after remove_by_props(GLOBAL): n=1
    Stereo 3D: absent
    Metadata relevant to a downmix procedure: marker=200
    H.26[45] User Data Unregistered SEI message: absent
    Spherical Mapping: absent
    3x3 displaymatrix: absent
    Motion vectors: absent

Testing av_frame_side_data_clone()
  clone into empty: ret=0 nb=1 marker=200
  clone duplicate no REPLACE: ret==AVERROR(EEXIST)=yes
  clone REPLACE: ret=0 nb=1
  clone NULL sd: ret==AVERROR(EINVAL)=yes

Testing av_frame_side_data_add()
  add (move): added=yes pbuf_nulled=yes
  add (NEW_REF): added=yes caller_ref_kept=yes nb_mvs=2
  add (REPLACE existing): added=yes marker=1234 payload_match=yes

Testing av_frame_side_data_clone() UNIQUE
  clone UNIQUE: ret=0 before=3 after=3

Final dst: n=3
    Stereo 3D: absent
    Metadata relevant to a downmix procedure: marker=200
    H.26[45] User Data Unregistered SEI message: absent
    Spherical Mapping: absent
    3x3 displaymatrix: marker=1234
    Motion vectors: marker=42

free: set_nb=0 dst_nb=0
"##;

/// 1:1 replay of `libavutil/tests/side_data.c`.
fn side_data_upstream_output() -> String {
    let mut out = String::new();

    // desc / name accessors.
    writeln!(
        out,
        "Testing av_frame_side_data_desc() / av_frame_side_data_name()"
    )
    .unwrap();
    let known = [
        frame_side_data::STEREO3D,         // PROP_GLOBAL
        frame_side_data::DYNAMIC_HDR_PLUS, // PROP_COLOR_DEPENDENT
        frame_side_data::SPHERICAL,        // PROP_GLOBAL|SIZE_DEPENDENT
        frame_side_data::DOWNMIX_INFO,     // PROP_CHANNEL_DEPENDENT
        frame_side_data::SEI_UNREGISTERED, // PROP_MULTI
    ];
    for &type_ in &known {
        let d = av_frame_side_data_desc(type_);
        let n = av_frame_side_data_name(type_);
        writeln!(
            out,
            "  type={} name_match={} props=0x{:x}",
            type_,
            yesno(matches!((d, n), (Some(d), Some(n)) if d.name == n)),
            d.map_or(0, |d| d.props)
        )
        .unwrap();
    }

    // Invalid / unmapped types must return NULL (sd_props gap).
    {
        let bad = -1i32;
        writeln!(
            out,
            "  invalid type desc={} name={}",
            if av_frame_side_data_desc(bad).is_some() {
                "non-null"
            } else {
                "null"
            },
            if av_frame_side_data_name(bad).is_some() {
                "non-null"
            } else {
                "null"
            }
        )
        .unwrap();
    }

    // Payloads.
    let mut stereo3d_size = 0usize;
    let mut stereo3d = av_stereo3d_alloc_size(Some(&mut stereo3d_size)).expect("stereo3d");
    let mut spherical_size = 0usize;
    let mut spherical = av_spherical_alloc(Some(&mut spherical_size)).expect("spherical");
    let mut udu: [u8; 16 + 8] = [
        0x9a, 0x21, 0xf3, 0x4d, 0x6b, 0x1c, 0x47, 0x8e, 0xa5, 0x30, 0xc2, 0x7f, 0x11, 0x8d, 0x46,
        0x02, b'p', b'a', b'y', b'l', b'o', b'a', b'd', b'1',
    ];
    let mut displaymatrix = [0i32; 9];
    let mvs = [
        AVMotionVector {
            source: -1,
            w: 16,
            h: 16,
            src_x: 32,
            src_y: 48,
            dst_x: 40,
            dst_y: 48,
            motion_x: -8,
            motion_y: 0,
            motion_scale: 1,
            ..Default::default()
        },
        AVMotionVector {
            source: 1,
            w: 8,
            h: 8,
            src_x: 64,
            src_y: 64,
            dst_x: 64,
            dst_y: 72,
            motion_x: 0,
            motion_y: -8,
            motion_scale: 1,
            ..Default::default()
        },
    ];
    let downmix = AVDownmixInfo {
        preferred_downmix_type: downmix_type::LTRT,
        center_mix_level: 0.5,
        center_mix_level_ltrt: 0.625,
        surround_mix_level: 0.25,
        surround_mix_level_ltrt: 0.375,
        lfe_mix_level: 0.125,
    };

    stereo3d.type_ = stereo3d_type::AV_STEREO3D_SIDEBYSIDE;
    stereo3d.view = stereo3d_view::AV_STEREO3D_VIEW_PACKED;
    stereo3d.primary_eye = primary_eye::AV_PRIMARY_EYE_LEFT;
    stereo3d.baseline = 65000;

    spherical.projection = rustmpeg_util::spherical::spherical_projection::EQUIRECTANGULAR;
    spherical.yaw = 90 << 16;

    av_display_rotation_set(&mut displaymatrix, 90.0);

    // Populate a set with several types, one of them MULTI.
    let mut set: Vec<AVFrameSideData> = Vec::new();
    let stereo3d_bytes = stereo3d.to_bytes();
    new_entry(
        &mut set,
        frame_side_data::STEREO3D,
        &stereo3d_bytes,
        stereo3d_size,
        100,
    );
    let downmix_bytes = downmix.to_bytes();
    new_entry(
        &mut set,
        frame_side_data::DOWNMIX_INFO,
        &downmix_bytes,
        AVDownmixInfo::SIZE,
        200,
    );
    new_entry(
        &mut set,
        frame_side_data::SEI_UNREGISTERED,
        &udu,
        udu.len(),
        1,
    );
    udu[udu.len() - 1] = b'2';
    new_entry(
        &mut set,
        frame_side_data::SEI_UNREGISTERED,
        &udu,
        udu.len(),
        2,
    );
    let spherical_bytes = spherical.to_bytes();
    new_entry(
        &mut set,
        frame_side_data::SPHERICAL,
        &spherical_bytes,
        spherical_size,
        300,
    );
    print_set(&mut out, "\nInitial set", &set);

    let probed = [
        frame_side_data::STEREO3D,
        frame_side_data::DOWNMIX_INFO,
        frame_side_data::SEI_UNREGISTERED,
        frame_side_data::SPHERICAL,
        frame_side_data::DISPLAYMATRIX,
        frame_side_data::MOTION_VECTORS,
    ];

    // get / get_c: present and missing types.
    writeln!(out, "\nTesting av_frame_side_data_get()").unwrap();
    {
        let got = av_frame_side_data_get(&set, frame_side_data::STEREO3D);
        writeln!(
            out,
            "  stereo3d: {} marker={} payload_match={}",
            if got.is_some() { "found" } else { "missing" },
            got.map_or_else(|| "none".to_string(), entry_marker),
            yesno(got.is_some_and(|g| {
                g.size() == stereo3d_size && g.data() == stereo3d_bytes.as_slice()
            }))
        )
        .unwrap();
        let got = av_frame_side_data_get(&set, frame_side_data::MASTERING_DISPLAY_METADATA);
        writeln!(
            out,
            "  mastering (absent): {}",
            if got.is_some() { "FAIL" } else { "null" }
        )
        .unwrap();
    }

    // remove by type clears all matching entries (including duplicates).
    writeln!(out, "\nTesting av_frame_side_data_remove()").unwrap();
    av_frame_side_data_remove(&mut set, frame_side_data::SEI_UNREGISTERED);
    print_lookup(&mut out, "  after remove SEI_UNREGISTERED", &set, &probed);

    // remove_by_props: PROP_GLOBAL drops STEREO3D and SPHERICAL.
    writeln!(out, "\nTesting av_frame_side_data_remove_by_props()").unwrap();
    av_frame_side_data_remove_by_props(&mut set, AV_SIDE_DATA_PROP_GLOBAL);
    print_lookup(&mut out, "  after remove_by_props(GLOBAL)", &set, &probed);

    // Clone: copy remaining entry into a second set.
    writeln!(out, "\nTesting av_frame_side_data_clone()").unwrap();
    let mut dst: Vec<AVFrameSideData> = Vec::new();
    if !set.is_empty() {
        let ret = av_frame_side_data_clone(&mut dst, Some(&set[0]), 0);
        writeln!(
            out,
            "  clone into empty: ret={} nb={} marker={}",
            ret,
            dst.len(),
            dst.first().map_or_else(|| "none".to_string(), entry_marker)
        )
        .unwrap();

        // Same type again without REPLACE must fail with EEXIST.
        let ret = av_frame_side_data_clone(&mut dst, Some(&set[0]), 0);
        writeln!(
            out,
            "  clone duplicate no REPLACE: ret==AVERROR(EEXIST)={}",
            yesno(ret == averror(EEXIST))
        )
        .unwrap();

        // With REPLACE, clone replaces the existing entry in place.
        let ret =
            av_frame_side_data_clone(&mut dst, Some(&set[0]), AV_FRAME_SIDE_DATA_FLAG_REPLACE);
        writeln!(out, "  clone REPLACE: ret={} nb={}", ret, dst.len()).unwrap();

        // Invalid args.
        let ret = av_frame_side_data_clone(&mut dst, None, 0);
        writeln!(
            out,
            "  clone NULL sd: ret==AVERROR(EINVAL)={}",
            yesno(ret == averror(rustmpeg_util::mem::EINVAL))
        )
        .unwrap();
    }

    // add: buffer ownership transfer and NEW_REF.
    writeln!(out, "\nTesting av_frame_side_data_add()").unwrap();
    {
        // The display matrix payload is int32[9]; build its byte image.
        let mut dm_bytes = vec![0u8; std::mem::size_of_val(&displaymatrix)];
        for (i, v) in displaymatrix.iter().enumerate() {
            dm_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let mut buf = Some(payload_buffer(&dm_bytes));

        let sd_added = av_frame_side_data_add(
            &mut dst,
            frame_side_data::DISPLAYMATRIX,
            &mut buf,
            AV_FRAME_SIDE_DATA_FLAG_UNIQUE,
        );
        writeln!(
            out,
            "  add (move): added={} pbuf_nulled={}",
            yesno(sd_added.is_some()),
            yesno(buf.is_none())
        )
        .unwrap();
        if let Some(sd_added) = sd_added {
            set_marker(sd_added, 999);
        }

        // NEW_REF: the caller retains its reference.
        let mvs_raw = vec![0u8; std::mem::size_of_val(&mvs)];
        let mut keep = Some(payload_buffer(&mvs_raw));
        let sd_added = av_frame_side_data_add(
            &mut dst,
            frame_side_data::MOTION_VECTORS,
            &mut keep,
            AV_FRAME_SIDE_DATA_FLAG_NEW_REF,
        );
        writeln!(
            out,
            "  add (NEW_REF): added={} caller_ref_kept={} nb_mvs={}",
            yesno(sd_added.is_some()),
            yesno(keep.is_some()),
            sd_added.as_ref().map_or(-1, |sd| {
                (sd.size() / std::mem::size_of::<AVMotionVector>()) as i32
            })
        )
        .unwrap();
        if let Some(sd_added) = sd_added {
            set_marker(sd_added, 42);
        }
        drop(keep);

        // REPLACE on existing entry: same type, payload swaps in place.
        let mut replacement = [0i32; 9];
        av_display_rotation_set(&mut replacement, 180.0);
        let mut repl_bytes = vec![0u8; std::mem::size_of_val(&replacement)];
        for (i, v) in replacement.iter().enumerate() {
            repl_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let mut repl = Some(payload_buffer(&repl_bytes));
        let sd_added = av_frame_side_data_add(
            &mut dst,
            frame_side_data::DISPLAYMATRIX,
            &mut repl,
            AV_FRAME_SIDE_DATA_FLAG_REPLACE,
        );
        if let Some(sd_added) = sd_added {
            set_marker(sd_added, 1234);
        }
        {
            let after = av_frame_side_data_get(&dst, frame_side_data::DISPLAYMATRIX);
            writeln!(
                out,
                "  add (REPLACE existing): added={} marker={} payload_match={}",
                if after.is_some() { "yes" } else { "no" },
                after.map_or_else(|| "none".to_string(), entry_marker),
                yesno(after.is_some_and(
                    |a| a.size() == repl_bytes.len() && a.data() == repl_bytes.as_slice()
                ))
            )
            .unwrap();
        }
    }

    // clone with UNIQUE: existing same-type entry is removed first.
    writeln!(out, "\nTesting av_frame_side_data_clone() UNIQUE").unwrap();
    if !set.is_empty() {
        let before = dst.len();
        let ret = av_frame_side_data_clone(&mut dst, Some(&set[0]), AV_FRAME_SIDE_DATA_FLAG_UNIQUE);
        writeln!(
            out,
            "  clone UNIQUE: ret={} before={} after={}",
            ret,
            before,
            dst.len()
        )
        .unwrap();
    }

    print_lookup(&mut out, "\nFinal dst", &dst, &probed);

    av_frame_side_data_free(&mut dst);
    av_frame_side_data_free(&mut set);
    writeln!(out, "\nfree: set_nb={} dst_nb={}", set.len(), dst.len()).unwrap();

    let _ = stereo3d;
    let _ = spherical;
    out
}

#[test]
fn side_data_matches_upstream_test() {
    let _guard = lock();
    assert_eq!(side_data_upstream_output(), SIDE_DATA_EXPECTED);
}

/// Exact dump of `sd_props[]` for every type from -1 through
/// `AV_FRAME_DATA_GAIN_MAP_PARAMS + 1`, from a C harness linked against
/// release/9.1 libavutil (`type|name|props|av_frame_side_data_name`).
const SIDE_DATA_DESC_EXPECTED: &str = r##"-1|(null)|0x0|(null)
0|AVPanScan|0x4|AVPanScan
1|ATSC A53 Part 4 Closed Captions|0x0|ATSC A53 Part 4 Closed Captions
2|Stereo 3D|0x1|Stereo 3D
3|AVMatrixEncoding|0x10|AVMatrixEncoding
4|Metadata relevant to a downmix procedure|0x10|Metadata relevant to a downmix procedure
5|AVReplayGain|0x1|AVReplayGain
6|3x3 displaymatrix|0x1|3x3 displaymatrix
7|Active format description|0x0|Active format description
8|Motion vectors|0x4|Motion vectors
9|Skip samples|0x0|Skip samples
10|Audio service type|0x1|Audio service type
11|Mastering display metadata|0x9|Mastering display metadata
12|GOP timecode|0x0|GOP timecode
13|Spherical Mapping|0x5|Spherical Mapping
14|Content light level metadata|0x9|Content light level metadata
15|ICC profile|0x9|ICC profile
16|SMPTE 12-1 timecode|0x0|SMPTE 12-1 timecode
17|HDR Dynamic Metadata SMPTE2094-40 (HDR10+)|0x8|HDR Dynamic Metadata SMPTE2094-40 (HDR10+)
18|Regions Of Interest|0x4|Regions Of Interest
19|Video encoding parameters|0x0|Video encoding parameters
20|H.26[45] User Data Unregistered SEI message|0x2|H.26[45] User Data Unregistered SEI message
21|Film grain parameters|0x0|Film grain parameters
22|Bounding boxes for object detection and classification|0x4|Bounding boxes for object detection and classification
23|Dolby Vision RPU Data|0x8|Dolby Vision RPU Data
24|Dolby Vision Metadata|0x8|Dolby Vision Metadata
25|HDR Dynamic Metadata CUVA 005.1 2021 (Vivid)|0x8|HDR Dynamic Metadata CUVA 005.1 2021 (Vivid)
26|Ambient viewing environment|0x1|Ambient viewing environment
27|Encoding video hint|0x4|Encoding video hint
28|LCEVC NAL data|0x4|LCEVC NAL data
29|View ID|0x0|View ID
30|3D Reference Displays Information|0x1|3D Reference Displays Information
31|EXIF metadata|0x1|EXIF metadata
32|HDR Dynamic Metadata SMPTE2094-50|0x8|HDR Dynamic Metadata SMPTE2094-50
33|IAMF Mix Gain Parameter Data|0x0|IAMF Mix Gain Parameter Data
34|IAMF Demixing Info Parameter Data|0x10|IAMF Demixing Info Parameter Data
35|IAMF Recon Gain Info Parameter Data|0x0|IAMF Recon Gain Info Parameter Data
36|RAW camera color parameters|0x9|RAW camera color parameters
37|Downmix Matrix|0x10|Downmix Matrix
38|Gain map parameters|0x9|Gain map parameters
39|(null)|0x0|(null)
"##;

#[test]
fn side_data_descriptor_table_matches_oracle() {
    let _guard = lock();
    let mut out = String::new();
    for t in -1..=frame_side_data::GAIN_MAP_PARAMS + 1 {
        match av_frame_side_data_desc(t) {
            Some(d) => writeln!(
                out,
                "{}|{}|0x{:x}|{}",
                t,
                d.name,
                d.props,
                av_frame_side_data_name(t).unwrap_or("(null)")
            )
            .unwrap(),
            None => writeln!(
                out,
                "{}|(null)|0x0|{}",
                t,
                av_frame_side_data_name(t).unwrap_or("(null)")
            )
            .unwrap(),
        }
    }
    assert_eq!(out, SIDE_DATA_DESC_EXPECTED);
}

/// Exact stdout of `libavutil/tests/side_data_array.c` built from release/9.1.
const SIDE_DATA_ARRAY_EXPECTED: &str = r##"Initial addition results with duplicates:
sd 0 (size 4), Content light level metadata
sd 1 (size 4), H.26[45] User Data Unregistered SEI message: 1
sd 2 (size 4), H.26[45] User Data Unregistered SEI message: 2
sd 3 (size 4), H.26[45] User Data Unregistered SEI message: 3
sd 4 (size 4), Spherical Mapping
sd 5 (size 4), H.26[45] User Data Unregistered SEI message: 4
sd 6 (size 4), H.26[45] User Data Unregistered SEI message: 5
sd 7 (size 4), H.26[45] User Data Unregistered SEI message: 6

Final state after a single 'no-duplicates' addition:
sd 0 (size 4), Content light level metadata
sd 1 (size 4), Spherical Mapping
sd 2 (size 4), H.26[45] User Data Unregistered SEI message: 1337
"##;

fn print_entries(out: &mut String, set: &[AVFrameSideData]) {
    for (i, entry) in set.iter().enumerate() {
        write!(
            out,
            "sd {} (size {}), {}",
            i,
            entry.size(),
            av_frame_side_data_name(entry.type_).expect("name")
        )
        .unwrap();
        if entry.type_ != frame_side_data::SEI_UNREGISTERED {
            out.push('\n');
            continue;
        }
        let value = i32::from_ne_bytes(entry.data()[..4].try_into().expect("4 bytes"));
        writeln!(out, ": {}", value).unwrap();
    }
}

/// 1:1 replay of `libavutil/tests/side_data_array.c`.
fn side_data_array_upstream_output() -> String {
    let mut out = String::new();
    let mut set: Vec<AVFrameSideData> = Vec::new();

    assert!(
        av_frame_side_data_new(
            &mut set,
            frame_side_data::CONTENT_LIGHT_LEVEL,
            std::mem::size_of::<i64>(),
            0
        )
        .is_some()
    );
    assert!(
        av_frame_side_data_new(
            &mut set,
            frame_side_data::CONTENT_LIGHT_LEVEL,
            std::mem::size_of::<i32>(),
            AV_FRAME_SIDE_DATA_FLAG_REPLACE
        )
        .is_some()
    );

    // test entries in the middle
    for value in 1..4i32 {
        let sd = av_frame_side_data_new(
            &mut set,
            frame_side_data::SEI_UNREGISTERED,
            std::mem::size_of::<i32>(),
            0,
        )
        .expect("side data");
        sd.buf.make_mut().copy_from_slice(&value.to_ne_bytes());
    }

    assert!(
        av_frame_side_data_new(
            &mut set,
            frame_side_data::SPHERICAL,
            std::mem::size_of::<i64>(),
            0
        )
        .is_some()
    );
    assert!(
        av_frame_side_data_new(
            &mut set,
            frame_side_data::SPHERICAL,
            std::mem::size_of::<i32>(),
            AV_FRAME_SIDE_DATA_FLAG_REPLACE
        )
        .is_some()
    );

    // test entries at the end
    for value in 1..4i32 {
        let sd = av_frame_side_data_new(
            &mut set,
            frame_side_data::SEI_UNREGISTERED,
            std::mem::size_of::<i32>(),
            0,
        )
        .expect("side data");
        sd.buf
            .make_mut()
            .copy_from_slice(&(value + 3).to_ne_bytes());
    }

    out.push_str("Initial addition results with duplicates:\n");
    print_entries(&mut out, &set);

    {
        let sd = av_frame_side_data_new(
            &mut set,
            frame_side_data::SEI_UNREGISTERED,
            std::mem::size_of::<i32>(),
            AV_FRAME_SIDE_DATA_FLAG_UNIQUE,
        )
        .expect("side data");
        sd.buf.make_mut().copy_from_slice(&1337i32.to_ne_bytes());
    }

    out.push_str("\nFinal state after a single 'no-duplicates' addition:\n");
    print_entries(&mut out, &set);

    av_frame_side_data_free(&mut set);
    out
}

#[test]
fn side_data_array_matches_upstream_test() {
    let _guard = lock();
    assert_eq!(side_data_array_upstream_output(), SIDE_DATA_ARRAY_EXPECTED);
}
