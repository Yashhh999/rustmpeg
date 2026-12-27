//! Oracle tests for [`rustmpeg_util::hwcontext_amf`] — the AMD AMF
//! hardware device backend (`libavutil/hwcontext_amf.c` +
//! `hwcontext_amf.h` + `hwcontext_amf_internal.h`, FFmpeg release/9.1 @
//! `6f15ff604593a812df10eb506960fe870557fc76`).
//!
//! # Layers
//!
//! 1. **Hex fixtures** — the byte-exact little-endian encodings of every
//!    constant table the translation unit emits: the `format_map[]`
//!    (13 `(AVPixelFormat, AMF_SURFACE_FORMAT)` pairs), `supported_formats[]`
//!    (11), `supported_transfer_formats[]` (8, terminator included), the
//!    AMF SDK v1.5.3 enum values (`AMF_RESULT` 0..=45, `AMF_MEMORY_TYPE`
//!    0..=12, `AMF_SURFACE_FORMAT` 0..=26, `AMF_DX_VERSION`,
//!    `AMF_MEMORY_CPU_ACCESS`, the colour profiles, the trace levels), the
//!    three interface IDs, `AMF_FULL_VERSION` / the 1.4.35 workaround
//!    version, the zeroed `AMFHDRMetadata`, the backend name `"AMF"` and
//!    the `pix_fmts` initializer.
//! 2. **C differential** — the UNMODIFIED upstream `hwcontext_amf.c`
//!    compiled with gcc against stub headers (see the fixture provenance
//!    below) and driven through its public API: 502 scenarios (F1 format
//!    map over the whole `AVPixelFormat` range, F2 reverse map, F3 colour
//!    profile over space × range, H1 mastering-display conversion over 8
//!    rational tables incl. the f64 edge cases, H2 content-light, H3
//!    extract, H4 attach + raw side-data readback).  The Rust port
//!    reproduces the same report and the two are compared line-by-line.
//! 3. **Behavioral checks** — a mock AMF runtime (factory / trace /
//!    context / surface / plane traits) drives every ported callback:
//!    device create/init/uninit/derive, the memory-type probe, the frames
//!    lifecycle (constraints, init, get_buffer, transfer formats), the
//!    software<->hardware transfers and the map/unmap/write-back path.
//! 4. **Real FFmpeg 9.1 CLI oracle** — walks `PATH` for `ffmpeg`
//!    (skipping binaries whose `-version` mentions "rustmpeg") and checks
//!    `-pix_fmts` (`..H.. amf`), `-hwaccels` (amf listed) and the live
//!    `-init_hw_device amf=…` failure, which reproduces the port's exact
//!    `DLL amfrt64.dll failed to open` log line and `AVERROR_UNKNOWN`
//!    (-1313558101) on this host (no AMF runtime installed).
//!
//! # C differential provenance
//!
//! The fixture below is the stdout of:
//!
//!   gcc -I stubs -O2 -Wall -Wextra -Wno-unused-parameter harness.c -o harness.exe
//!   ./harness.exe
//!
//! (MSYS2 ucrt64 gcc 15.2.0) where `harness.c` `#include`s the unmodified
//! release/9.1 `libavutil/hwcontext_amf.c` and the stub headers mirror the
//! upstream values: `config.h` (CONFIG_VULKAN/D3D11VA/D3D12VA/DXVA2 = 0 —
//! the pure functions under test do not depend on them; the Rust port pins
//! the Windows oracle build with all three enabled via the hex fixtures),
//! `common.h` (MKTAG/FFERRTAG/AVERROR + the crate's Linux errno values
//! ENOSYS 38 / ENODATA 61), `mem.h`, `buffer.h`, `pixfmt.h` (the exact
//! enum values + AVColorRange/AVColorSpace), `pixdesc.h`, `imgutils.h`,
//! `hwcontext.h`, `hwcontext_amf.h`, `hwcontext_internal.h`,
//! `hwcontext_amf_internal.h`, `thread.h`, `avassert.h`, `log.h`,
//! `dict.h`, `frame.h`, `rational.h`, `mastering_display_metadata.h`, and
//! the AMF SDK v1.5.3 headers (`AMF/core/{Platform,Result,Data,Interface,
//! Plane,Surface,Context,Factory,Trace,Debug,Version,PropertyStorage,
//! Variant}.h`, `AMF/components/ColorSpace.h`, `compat/w32dlfcn.h`).
//! The harness stubs `av_log`, the frame side-data helpers, the buffer
//! pool, `av_image_copy2`, `av_hwdevice_get_type_name`,
//! `ff_hwframe_map_create`, `av_frame_copy_props`, `av_buffer_unref` and
//! the dlfcn API.

use std::any::Any;
use std::ffi::c_void;
use std::process::Command;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::frame::{
    av_frame_get_side_data, av_frame_new_side_data, frame_side_data, AVBuffer, AVFrame,
};
use rustmpeg_util::hwcontext_amf::{
    amf_device_create, amf_device_derive, amf_device_init, amf_device_uninit,
    amf_frames_ctx_adopt_pool, amf_frames_get_constraints, amf_frames_init, amf_get_buffer,
    amf_map_frame, amf_mapping_write_back, amf_pool_alloc, amf_transfer_data_from,
    amf_transfer_data_to, amf_transfer_get_formats, amf_unlock_default, amf_writer_alloc,
    av_amf_attach_hdr_metadata, av_amf_display_mastering_meta_to_hdrmeta,
    av_amf_extract_hdr_metadata, av_amf_get_color_profile, av_amf_get_memory_type,
    av_amf_light_metadata_to_hdrmeta, av_amf_to_av_format, av_av_to_amf_format,
    av_hwdevice_get_type_name, AMF_FAIL, AMF_MEMORY_DX11,
    AMF_MEMORY_DX12, AMF_MEMORY_DX9, AMF_MEMORY_HOST, AMF_MEMORY_UNKNOWN, AMF_MEMORY_VULKAN,
    AMF_NO_INTERFACE, AMF_NOT_SUPPORTED, AMF_OK, AMF_SURFACE_BGRA, AMF_SURFACE_NV12,
    AMF_SURFACE_RGBA, AMF_SURFACE_UNKNOWN, AMF_SURFACE_YUV420P, AMF_TRACE_DEBUG, AMF_TRACE_ERROR,
    AMF_TRACE_INFO, AMF_TRACE_TRACE, AMF_TRACE_WARNING, AV_HWDEVICE_TYPE_AMF,
    AV_HWDEVICE_TYPE_D3D11VA, AV_HWDEVICE_TYPE_D3D12VA, AV_HWDEVICE_TYPE_DXVA2,
    AV_HWDEVICE_TYPE_VULKAN, AV_HWFRAME_MAP_READ, AV_HWFRAME_MAP_WRITE,
    AV_HWFRAME_TRANSFER_DIRECTION_FROM, AVAMFDeviceContext,
    AMFHDRMetadata, AMFGuid, AmfChildDevice, AmfChildDeviceBox,
    AmfContext, AmfContext1, AmfContext2, AmfDeviceManager9, AmfD3D9Device, AmfFactory,
    AmfInterface, AmfInterfaceRef, AmfLibraryLoad, AmfLock, AmfLong, AmfMappedPlane,
    AmfMemoryCpuAccess, AmfMemoryType, AmfPlane, AmfResult, AmfSurface, AmfSurface1,
    AmfSurfaceFormat, AmfTrace, AmfTraceWriter, AVHWDeviceContext, AVHWDeviceType,
    AVHWFramesConstraints, AVHWFramesContext, AV_PIX_FMT_AMF_SURFACE,
    AV_PIX_FMT_BGRA, CONFIG_D3D11VA, CONFIG_D3D12VA, CONFIG_DXVA2, FORMAT_MAP, IID_AMFContext1,
    IID_AMFContext2, IID_AMFSurface1, SUPPORTED_FORMATS, SUPPORTED_TRANSFER_FORMATS,
    ff_hwcontext_type_amf, set_amf_loader, set_amf_unloader, Hresult, AVERROR_ENODEV,
    AVERROR_ENOSYS, AVERROR_EXTERNAL, AMF_FALSE, AMF_FULL_VERSION, AMF_FULL_VERSION_1_4_35,
    AMF_TRUE, AVERROR_ENOMEM, AVERROR_EINVAL, AmfBool,
};
use rustmpeg_util::mastering_display_metadata::{AVContentLightMetadata, AVMasteringDisplayMetadata};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixfmt::{
    av_pix_fmt_from_name, AV_PIX_FMT_BGR24, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_NONE,
};
use rustmpeg_util::rational::AVRational;

// ======================================================================
// Hex fixtures (C memory images, little-endian host)
// ======================================================================

/// `format_map[]`: 13 `(enum AVPixelFormat av_format, enum
/// AMF_SURFACE_FORMAT amf_format)` pairs, i32 LE.
const FX_FORMAT_MAP: &str = "ffffffff000000001700000001000000790000000300000077000000050000001c0000000300000019000000040000001a000000050000000800000006000000000000000700000001000000090000009e0000000a000000c30000000d000000cf0000000b000000";
/// `supported_formats[]` (11 entries, the three CONFIG_* D3D entries compiled in).
const FX_SUPPORTED_FORMATS: &str = "17000000000000001c0000001a000000790000009e000000c3000000cf000000ab000000e300000033000000";
/// `supported_transfer_formats[]` (8 entries, AV_PIX_FMT_NONE terminator included).
const FX_SUPPORTED_TRANSFER: &str = "17000000000000001c0000001a0000009e000000c3000000cf000000ffffffff";
/// `AMF_RESULT` 0..=45, i32 LE.
const FX_AMF_RESULT: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d0000000e0000000f000000100000001100000012000000130000001400000015000000160000001700000018000000190000001a0000001b0000001c0000001d0000001e0000001f000000200000002100000022000000230000002400000025000000260000002700000028000000290000002a0000002b0000002c0000002d000000";
/// `AMF_MEMORY_TYPE` 0..=12, i32 LE.
const FX_MEMORY_TYPE: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c000000";
/// `AMF_SURFACE_FORMAT` 0..=26, i32 LE.
const FX_SURFACE_FORMAT: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d0000000e0000000f000000100000001100000012000000130000001400000015000000160000001700000018000000190000001a000000";
/// `AMF_DX_VERSION` {90, 91, 110, 111, 120}, i32 LE.
const FX_DX_VERSION: &str = "5a0000005b0000006e0000006f00000078000000";
/// `AMF_MEMORY_CPU_ACCESS` {DEFAULT, NONE, READ, WRITE, LOCAL, PINNED}, u32 LE.
const FX_CPU_ACCESS: &str = "000000800000000001000000020000000400000008000000";
/// colour profiles {-1, 0, 1, 2, 3, 3, 7, 8, 9}, i32 LE.
const FX_COLOR_PROFILE: &str = "ffffffff0000000001000000020000000300000003000000070000000800000009000000";
/// trace levels {0, 1, 2, 3, 4, 5, 100}, i32 LE.
const FX_TRACE: &str = "00000000010000000200000003000000040000000500000064000000";
/// `IID_AMFContext1` (16 bytes LE).
const FX_IID_CONTEXT1: &str = "68f8e9d92062c644a22f7cd6dac68646";
/// `IID_AMFContext2` (16 bytes LE).
const FX_IID_CONTEXT2: &str = "d341627246bd904e996893e07ea2984d";
/// `IID_AMFSurface1` (16 bytes LE).
const FX_IID_SURFACE1: &str = "3edb36d245695841ad294a8a386bfc61";
/// `av_mallocz(sizeof(AMFHDRMetadata))` — 28 zero bytes.
const FX_HDRMETA_ZERO: &str = "00000000000000000000000000000000000000000000000000000000";
/// `AMF_FULL_VERSION` = 0x0001000500030000, u64 LE.
const FX_FULL_VERSION: &str = "0000030005000100";
/// `AMF_MAKE_FULL_VERSION(1, 4, 35, 0)` = 0x0001000400230000, u64 LE.
const FX_FULL_VERSION_1_4_35: &str = "0000230004000100";
/// The backend name `"AMF"` including the C NUL terminator.
const FX_NAME_AMF: &str = "414d4600";
/// The `pix_fmts` initializer `{ AV_PIX_FMT_AMF_SURFACE, AV_PIX_FMT_NONE }`, i32 LE.
const FX_PIXFMTS: &str = "f9000000ffffffff";

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length: {s}");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

fn i32_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ======================================================================
// C differential oracle (gcc-compiled unmodified upstream source)
// ======================================================================

const C_ORACLE: &str = r#"
F1|fmt=-1|amf=0
F1|fmt=0|amf=7
F1|fmt=1|amf=9
F1|fmt=2|amf=0
F1|fmt=3|amf=0
F1|fmt=4|amf=0
F1|fmt=5|amf=0
F1|fmt=6|amf=0
F1|fmt=7|amf=0
F1|fmt=8|amf=6
F1|fmt=9|amf=0
F1|fmt=10|amf=0
F1|fmt=11|amf=0
F1|fmt=12|amf=0
F1|fmt=13|amf=0
F1|fmt=14|amf=0
F1|fmt=15|amf=0
F1|fmt=16|amf=0
F1|fmt=17|amf=0
F1|fmt=18|amf=0
F1|fmt=19|amf=0
F1|fmt=20|amf=0
F1|fmt=21|amf=0
F1|fmt=22|amf=0
F1|fmt=23|amf=1
F1|fmt=24|amf=0
F1|fmt=25|amf=4
F1|fmt=26|amf=5
F1|fmt=27|amf=0
F1|fmt=28|amf=3
F1|fmt=29|amf=0
F1|fmt=30|amf=0
F1|fmt=31|amf=0
F1|fmt=32|amf=0
F1|fmt=33|amf=0
F1|fmt=34|amf=0
F1|fmt=35|amf=0
F1|fmt=36|amf=0
F1|fmt=37|amf=0
F1|fmt=38|amf=0
F1|fmt=39|amf=0
F1|fmt=40|amf=0
F1|fmt=41|amf=0
F1|fmt=42|amf=0
F1|fmt=43|amf=0
F1|fmt=44|amf=0
F1|fmt=45|amf=0
F1|fmt=46|amf=0
F1|fmt=47|amf=0
F1|fmt=48|amf=0
F1|fmt=49|amf=0
F1|fmt=50|amf=0
F1|fmt=51|amf=0
F1|fmt=52|amf=0
F1|fmt=53|amf=0
F1|fmt=54|amf=0
F1|fmt=55|amf=0
F1|fmt=56|amf=0
F1|fmt=57|amf=0
F1|fmt=58|amf=0
F1|fmt=59|amf=0
F1|fmt=60|amf=0
F1|fmt=61|amf=0
F1|fmt=62|amf=0
F1|fmt=63|amf=0
F1|fmt=64|amf=0
F1|fmt=65|amf=0
F1|fmt=66|amf=0
F1|fmt=67|amf=0
F1|fmt=68|amf=0
F1|fmt=69|amf=0
F1|fmt=70|amf=0
F1|fmt=71|amf=0
F1|fmt=72|amf=0
F1|fmt=73|amf=0
F1|fmt=74|amf=0
F1|fmt=75|amf=0
F1|fmt=76|amf=0
F1|fmt=77|amf=0
F1|fmt=78|amf=0
F1|fmt=79|amf=0
F1|fmt=80|amf=0
F1|fmt=81|amf=0
F1|fmt=82|amf=0
F1|fmt=83|amf=0
F1|fmt=84|amf=0
F1|fmt=85|amf=0
F1|fmt=86|amf=0
F1|fmt=87|amf=0
F1|fmt=88|amf=0
F1|fmt=89|amf=0
F1|fmt=90|amf=0
F1|fmt=91|amf=0
F1|fmt=92|amf=0
F1|fmt=93|amf=0
F1|fmt=94|amf=0
F1|fmt=95|amf=0
F1|fmt=96|amf=0
F1|fmt=97|amf=0
F1|fmt=98|amf=0
F1|fmt=99|amf=0
F1|fmt=100|amf=0
F1|fmt=101|amf=0
F1|fmt=102|amf=0
F1|fmt=103|amf=0
F1|fmt=104|amf=0
F1|fmt=105|amf=0
F1|fmt=106|amf=0
F1|fmt=107|amf=0
F1|fmt=108|amf=0
F1|fmt=109|amf=0
F1|fmt=110|amf=0
F1|fmt=111|amf=0
F1|fmt=112|amf=0
F1|fmt=113|amf=0
F1|fmt=114|amf=0
F1|fmt=115|amf=0
F1|fmt=116|amf=0
F1|fmt=117|amf=0
F1|fmt=118|amf=0
F1|fmt=119|amf=5
F1|fmt=120|amf=0
F1|fmt=121|amf=3
F1|fmt=122|amf=0
F1|fmt=123|amf=0
F1|fmt=124|amf=0
F1|fmt=125|amf=0
F1|fmt=126|amf=0
F1|fmt=127|amf=0
F1|fmt=128|amf=0
F1|fmt=129|amf=0
F1|fmt=130|amf=0
F1|fmt=131|amf=0
F1|fmt=132|amf=0
F1|fmt=133|amf=0
F1|fmt=134|amf=0
F1|fmt=135|amf=0
F1|fmt=136|amf=0
F1|fmt=137|amf=0
F1|fmt=138|amf=0
F1|fmt=139|amf=0
F1|fmt=140|amf=0
F1|fmt=141|amf=0
F1|fmt=142|amf=0
F1|fmt=143|amf=0
F1|fmt=144|amf=0
F1|fmt=145|amf=0
F1|fmt=146|amf=0
F1|fmt=147|amf=0
F1|fmt=148|amf=0
F1|fmt=149|amf=0
F1|fmt=150|amf=0
F1|fmt=151|amf=0
F1|fmt=152|amf=0
F1|fmt=153|amf=0
F1|fmt=154|amf=0
F1|fmt=155|amf=0
F1|fmt=156|amf=0
F1|fmt=157|amf=0
F1|fmt=158|amf=10
F1|fmt=159|amf=0
F1|fmt=160|amf=0
F1|fmt=161|amf=0
F1|fmt=162|amf=0
F1|fmt=163|amf=0
F1|fmt=164|amf=0
F1|fmt=165|amf=0
F1|fmt=166|amf=0
F1|fmt=167|amf=0
F1|fmt=168|amf=0
F1|fmt=169|amf=0
F1|fmt=170|amf=0
F1|fmt=171|amf=0
F1|fmt=172|amf=0
F1|fmt=173|amf=0
F1|fmt=174|amf=0
F1|fmt=175|amf=0
F1|fmt=176|amf=0
F1|fmt=177|amf=0
F1|fmt=178|amf=0
F1|fmt=179|amf=0
F1|fmt=180|amf=0
F1|fmt=181|amf=0
F1|fmt=182|amf=0
F1|fmt=183|amf=0
F1|fmt=184|amf=0
F1|fmt=185|amf=0
F1|fmt=186|amf=0
F1|fmt=187|amf=0
F1|fmt=188|amf=0
F1|fmt=189|amf=0
F1|fmt=190|amf=0
F1|fmt=191|amf=0
F1|fmt=192|amf=0
F1|fmt=193|amf=0
F1|fmt=194|amf=0
F1|fmt=195|amf=13
F1|fmt=196|amf=0
F1|fmt=197|amf=0
F1|fmt=198|amf=0
F1|fmt=199|amf=0
F1|fmt=200|amf=0
F1|fmt=201|amf=0
F1|fmt=202|amf=0
F1|fmt=203|amf=0
F1|fmt=204|amf=0
F1|fmt=205|amf=0
F1|fmt=206|amf=0
F1|fmt=207|amf=11
F1|fmt=208|amf=0
F1|fmt=209|amf=0
F1|fmt=210|amf=0
F1|fmt=211|amf=0
F1|fmt=212|amf=0
F1|fmt=213|amf=0
F1|fmt=214|amf=0
F1|fmt=215|amf=0
F1|fmt=216|amf=0
F1|fmt=217|amf=0
F1|fmt=218|amf=0
F1|fmt=219|amf=0
F1|fmt=220|amf=0
F1|fmt=221|amf=0
F1|fmt=222|amf=0
F1|fmt=223|amf=0
F1|fmt=224|amf=0
F1|fmt=225|amf=0
F1|fmt=226|amf=0
F1|fmt=227|amf=0
F1|fmt=228|amf=0
F1|fmt=229|amf=0
F1|fmt=230|amf=0
F1|fmt=231|amf=0
F1|fmt=232|amf=0
F1|fmt=233|amf=0
F1|fmt=234|amf=0
F1|fmt=235|amf=0
F1|fmt=236|amf=0
F1|fmt=237|amf=0
F1|fmt=238|amf=0
F1|fmt=239|amf=0
F1|fmt=240|amf=0
F1|fmt=241|amf=0
F1|fmt=242|amf=0
F1|fmt=243|amf=0
F1|fmt=244|amf=0
F1|fmt=245|amf=0
F1|fmt=246|amf=0
F1|fmt=247|amf=0
F1|fmt=248|amf=0
F1|fmt=249|amf=0
F1|fmt=250|amf=0
F1|fmt=251|amf=0
F1|fmt=252|amf=0
F1|fmt=253|amf=0
F1|fmt=254|amf=0
F1|fmt=255|amf=0
F1|fmt=256|amf=0
F1|fmt=257|amf=0
F1|fmt=258|amf=0
F1|fmt=259|amf=0
F1|fmt=260|amf=0
F1|fmt=261|amf=0
F1|fmt=262|amf=0
F1|fmt=263|amf=0
F1|fmt=264|amf=0
F1|fmt=265|amf=0
F1|fmt=266|amf=0
F1|fmt=267|amf=0
F1|fmt=268|amf=0
F1|fmt=269|amf=0
F1|fmt=270|amf=0
F1|fmt=271|amf=0
F1|fmt=272|amf=0
F1|fmt=273|amf=0
F1|fmt=274|amf=0
F1|fmt=275|amf=0
F1|fmt=276|amf=0
F1|fmt=277|amf=0
F1|fmt=278|amf=0
F1|fmt=279|amf=0
F1|fmt=280|amf=0
F1|fmt=281|amf=0
F1|fmt=282|amf=0
F1|fmt=283|amf=0
F1|fmt=284|amf=0
F1|fmt=285|amf=0
F1|fmt=286|amf=0
F1|fmt=287|amf=0
F1|fmt=288|amf=0
F1|fmt=289|amf=0
F1|fmt=290|amf=0
F1|fmt=291|amf=0
F1|fmt=292|amf=0
F1|fmt=293|amf=0
F1|fmt=294|amf=0
F1|fmt=295|amf=0
F1|fmt=296|amf=0
F1|fmt=297|amf=0
F1|fmt=298|amf=0
F1|fmt=299|amf=0
F1|fmt=300|amf=0
F2|fmt=-1|av=-1
F2|fmt=0|av=-1
F2|fmt=1|av=23
F2|fmt=2|av=-1
F2|fmt=3|av=121
F2|fmt=4|av=25
F2|fmt=5|av=119
F2|fmt=6|av=8
F2|fmt=7|av=0
F2|fmt=8|av=-1
F2|fmt=9|av=1
F2|fmt=10|av=158
F2|fmt=11|av=207
F2|fmt=12|av=-1
F2|fmt=13|av=195
F2|fmt=14|av=-1
F2|fmt=15|av=-1
F2|fmt=16|av=-1
F2|fmt=17|av=-1
F2|fmt=18|av=-1
F2|fmt=19|av=-1
F2|fmt=20|av=-1
F2|fmt=21|av=-1
F2|fmt=22|av=-1
F2|fmt=23|av=-1
F2|fmt=24|av=-1
F2|fmt=25|av=-1
F2|fmt=26|av=-1
F2|fmt=27|av=-1
F2|fmt=28|av=-1
F2|fmt=29|av=-1
F2|fmt=30|av=-1
F3|space=-1|range=-1|profile=-1
F3|space=-1|range=0|profile=-1
F3|space=-1|range=1|profile=-1
F3|space=-1|range=2|profile=-1
F3|space=-1|range=3|profile=-1
F3|space=-1|range=4|profile=-1
F3|space=0|range=-1|profile=-1
F3|space=0|range=0|profile=-1
F3|space=0|range=1|profile=-1
F3|space=0|range=2|profile=-1
F3|space=0|range=3|profile=-1
F3|space=0|range=4|profile=-1
F3|space=1|range=-1|profile=1
F3|space=1|range=0|profile=1
F3|space=1|range=1|profile=1
F3|space=1|range=2|profile=7
F3|space=1|range=3|profile=1
F3|space=1|range=4|profile=1
F3|space=2|range=-1|profile=-1
F3|space=2|range=0|profile=-1
F3|space=2|range=1|profile=-1
F3|space=2|range=2|profile=-1
F3|space=2|range=3|profile=-1
F3|space=2|range=4|profile=-1
F3|space=3|range=-1|profile=-1
F3|space=3|range=0|profile=-1
F3|space=3|range=1|profile=-1
F3|space=3|range=2|profile=-1
F3|space=3|range=3|profile=-1
F3|space=3|range=4|profile=-1
F3|space=4|range=-1|profile=-1
F3|space=4|range=0|profile=-1
F3|space=4|range=1|profile=-1
F3|space=4|range=2|profile=-1
F3|space=4|range=3|profile=-1
F3|space=4|range=4|profile=-1
F3|space=5|range=-1|profile=-1
F3|space=5|range=0|profile=-1
F3|space=5|range=1|profile=-1
F3|space=5|range=2|profile=-1
F3|space=5|range=3|profile=-1
F3|space=5|range=4|profile=-1
F3|space=6|range=-1|profile=0
F3|space=6|range=0|profile=0
F3|space=6|range=1|profile=0
F3|space=6|range=2|profile=3
F3|space=6|range=3|profile=0
F3|space=6|range=4|profile=0
F3|space=7|range=-1|profile=-1
F3|space=7|range=0|profile=-1
F3|space=7|range=1|profile=-1
F3|space=7|range=2|profile=-1
F3|space=7|range=3|profile=-1
F3|space=7|range=4|profile=-1
F3|space=8|range=-1|profile=-1
F3|space=8|range=0|profile=-1
F3|space=8|range=1|profile=-1
F3|space=8|range=2|profile=-1
F3|space=8|range=3|profile=-1
F3|space=8|range=4|profile=-1
F3|space=9|range=-1|profile=2
F3|space=9|range=0|profile=2
F3|space=9|range=1|profile=2
F3|space=9|range=2|profile=8
F3|space=9|range=3|profile=2
F3|space=9|range=4|profile=2
F3|space=10|range=-1|profile=2
F3|space=10|range=0|profile=2
F3|space=10|range=1|profile=2
F3|space=10|range=2|profile=8
F3|space=10|range=3|profile=2
F3|space=10|range=4|profile=2
F3|space=11|range=-1|profile=-1
F3|space=11|range=0|profile=-1
F3|space=11|range=1|profile=-1
F3|space=11|range=2|profile=-1
F3|space=11|range=3|profile=-1
F3|space=11|range=4|profile=-1
F3|space=12|range=-1|profile=-1
F3|space=12|range=0|profile=-1
F3|space=12|range=1|profile=-1
F3|space=12|range=2|profile=-1
F3|space=12|range=3|profile=-1
F3|space=12|range=4|profile=-1
F3|space=13|range=-1|profile=-1
F3|space=13|range=0|profile=-1
F3|space=13|range=1|profile=-1
F3|space=13|range=2|profile=-1
F3|space=13|range=3|profile=-1
F3|space=13|range=4|profile=-1
F3|space=14|range=-1|profile=-1
F3|space=14|range=0|profile=-1
F3|space=14|range=1|profile=-1
F3|space=14|range=2|profile=-1
F3|space=14|range=3|profile=-1
F3|space=14|range=4|profile=-1
F3|space=15|range=-1|profile=-1
F3|space=15|range=0|profile=-1
F3|space=15|range=1|profile=-1
F3|space=15|range=2|profile=-1
F3|space=15|range=3|profile=-1
F3|space=15|range=4|profile=-1
F3|space=16|range=-1|profile=-1
F3|space=16|range=0|profile=-1
F3|space=16|range=1|profile=-1
F3|space=16|range=2|profile=-1
F3|space=16|range=3|profile=-1
F3|space=16|range=4|profile=-1
F3|space=17|range=-1|profile=-1
F3|space=17|range=0|profile=-1
F3|space=17|range=1|profile=-1
F3|space=17|range=2|profile=-1
F3|space=17|range=3|profile=-1
F3|space=17|range=4|profile=-1
F3|space=18|range=-1|profile=-1
F3|space=18|range=0|profile=-1
F3|space=18|range=1|profile=-1
F3|space=18|range=2|profile=-1
F3|space=18|range=3|profile=-1
F3|space=18|range=4|profile=-1
F3|space=19|range=-1|profile=-1
F3|space=19|range=0|profile=-1
F3|space=19|range=1|profile=-1
F3|space=19|range=2|profile=-1
F3|space=19|range=3|profile=-1
F3|space=19|range=4|profile=-1
F3|space=20|range=-1|profile=-1
F3|space=20|range=0|profile=-1
F3|space=20|range=1|profile=-1
F3|space=20|range=2|profile=-1
F3|space=20|range=3|profile=-1
F3|space=20|range=4|profile=-1
H1|case=0|ret=0|max=10000000|min=1|r=13250,33750|g=7500,3750|b=7500,3750|w=15634,16450
H1|case=1|ret=0|max=0|min=0|r=0,0|g=0,0|b=0,0|w=0,0
H1|case=2|ret=0|max=0|min=0|r=0,0|g=0,34464|b=0,0|w=0,0
H1|case=3|ret=0|max=4294947296|min=4294947296|r=15536,32203|g=28036,25536|b=23870,22679|w=21786,21092
H1|case=4|ret=0|max=110000|min=100000|r=34464,18928|g=3392,50000|b=37856,22320|w=6784,50000
H1|case=5|ret=0|max=3567587328|min=10000|r=25000,16666|g=12500,10000|b=8333,7142|w=6250,5555
H1|case=6|ret=0|max=5000000|min=5|r=0,0|g=0,0|b=0,0|w=0,0
H1|case=7|ret=0|max=0|min=0|r=25000,16666|g=12500,10000|b=8333,7142|w=6250,5555
H1|null_meta|ret=-22
H1|null_hdrmeta|ret=-22
H2|case=0|ret=0|cll=0|fall=0
H2|case=1|ret=0|cll=1|fall=1
H2|case=2|ret=0|cll=1000|fall=400
H2|case=3|ret=0|cll=65535|fall=65535
H2|case=4|ret=0|cll=0|fall=1
H2|case=5|ret=0|cll=9029|fall=43981
H2|case=6|ret=0|cll=65535|fall=65535
H2|case=7|ret=0|cll=0|fall=0
H2|null_light|ret=-22
H2|null_hdrmeta|ret=-22
H3|case=0|ret=-61
H3|null_frame|ret=-22
H3|null_hdrmeta|ret=-22
H3|case=1|ret=0|max=10000000|min=1|r=13250,33750|g=7500,3750|b=7500,3750|w=15634,16450
H3|case=2|ret=0|cll=1000|fall=400
H3|case=3|ret=0|max=10000000|min=1|cll=1000|fall=400
H4|case=0|ret=0|ret2=0|max=10000000|min=10000000|cll=1000|fall=400|r=13250,33750|g=7500,3750|b=7500,3750|w=15634,16450
H4|case=0|raw|has_p=1|has_l=1|max_lum=10000000/10000|min_lum=10000000/10000|r0=13250/50000
H4|case=1|ret=0|ret2=0|max=0|min=0|cll=0|fall=0|r=0,0|g=0,0|b=0,0|w=0,0
H4|case=1|raw|has_p=1|has_l=1|max_lum=0/10000|min_lum=0/10000|r0=0/50000
H4|case=2|ret=0|ret2=0|max=100|min=100|cll=0|fall=0|r=1,2|g=3,4|b=5,6|w=6,8
H4|case=2|raw|has_p=1|has_l=1|max_lum=100/10000|min_lum=100/10000|r0=1/50000
H4|case=3|ret=0|ret2=0|max=4294967295|min=4294967295|cll=65535|fall=65535|r=50000,50000|g=50000,50000|b=50000,50000|w=50000,50000
H4|case=3|raw|has_p=1|has_l=1|max_lum=-1/10000|min_lum=-1/10000|r0=65535/50000
H4|null_frame|ret=-22
H4|null_hdrmeta|ret=-22
"#;

/// The Rust reproduction of the C harness report (see the module docs for
/// the scenario layout).
fn c_oracle_report() -> String {
    let mut out = String::new();

    // F1: av_av_to_amf_format over the whole AVPixelFormat range.
    for fmt in -1..=300 {
        out.push_str(&format!(
            "F1|fmt={}|amf={}\n",
            fmt,
            av_av_to_amf_format(fmt)
        ));
    }
    // F2: av_amf_to_av_format over the whole AMF_SURFACE_FORMAT range.
    for fmt in -1..=30 {
        out.push_str(&format!(
            "F2|fmt={}|av={}\n",
            fmt,
            av_amf_to_av_format(fmt)
        ));
    }
    // F3: av_amf_get_color_profile over colour space x range.
    for space in -1..=20 {
        for range in -1..=4 {
            out.push_str(&format!(
                "F3|space={}|range={}|profile={}\n",
                space,
                range,
                av_amf_get_color_profile(range, space)
            ));
        }
    }

    // H1: av_amf_display_mastering_meta_to_hdrmeta over 8 rational tables
    // (flat 22-int rows: p[3][2][2], wp[2][2], min_l[2], max_l[2], has_p, has_l).
    let cases: [[i32; 22]; 8] = [
        [13250, 50000, 33750, 50000, 7500, 50000, 3750, 50000, 7500, 50000, 3750, 50000,
         15635, 50000, 16450, 50000, 1, 10000, 1000, 1, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, -1, 0, 2, 1, 3, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1],
        [-1, 1, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -1, 1, -2, 1, 1, 1],
        [2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 1, 8, 1, 9, 1, 10, 1, 11, 1, 1, 1],
        [1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 1, 8, 1, 9, 1, 1, 100000000, 1, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 5, 10000, 500, 1, 0, 1],
        [1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 1, 8, 1, 9, 0, 1, 0, 1, 1, 0],
    ];
    for (i, c) in cases.iter().enumerate() {
        let mut meta = AVMasteringDisplayMetadata::default();
        for p in 0..3 {
            for cc in 0..2 {
                meta.display_primaries[p][cc] =
                    AVRational::make_q(c[(p * 2 + cc) * 2], c[(p * 2 + cc) * 2 + 1]);
            }
        }
        for cc in 0..2 {
            meta.white_point[cc] = AVRational::make_q(c[12 + cc * 2], c[12 + cc * 2 + 1]);
        }
        meta.min_luminance = AVRational::make_q(c[16], c[17]);
        meta.max_luminance = AVRational::make_q(c[18], c[19]);
        meta.has_primaries = c[20];
        meta.has_luminance = c[21];
        let mut hdrmeta = AMFHDRMetadata::default();
        let ret = av_amf_display_mastering_meta_to_hdrmeta(Some(&meta), Some(&mut hdrmeta));
        out.push_str(&format!(
            "H1|case={}|ret={}|max={}|min={}|r={},{}|g={},{}|b={},{}|w={},{}\n",
            i,
            ret,
            hdrmeta.max_mastering_luminance,
            hdrmeta.min_mastering_luminance,
            hdrmeta.red_primary[0],
            hdrmeta.red_primary[1],
            hdrmeta.green_primary[0],
            hdrmeta.green_primary[1],
            hdrmeta.blue_primary[0],
            hdrmeta.blue_primary[1],
            hdrmeta.white_point[0],
            hdrmeta.white_point[1]
        ));
    }
    let mut hdrmeta = AMFHDRMetadata::default();
    out.push_str(&format!(
        "H1|null_meta|ret={}\n",
        av_amf_display_mastering_meta_to_hdrmeta(None, Some(&mut hdrmeta))
    ));
    let meta = AVMasteringDisplayMetadata::default();
    out.push_str(&format!(
        "H1|null_hdrmeta|ret={}\n",
        av_amf_display_mastering_meta_to_hdrmeta(Some(&meta), None)
    ));

    // H2: av_amf_light_metadata_to_hdrmeta over (MaxCLL, MaxFALL).
    let light_cases: [(u32, u32); 8] = [
        (0, 0),
        (1, 1),
        (1000, 400),
        (65535, 65535),
        (65536, 65537),
        (0x12345, 0x1ABCD),
        (0xFFFFFFFF, 0xFFFFFFFF),
        (0x10000, 0x20000),
    ];
    for (i, (cll, fall)) in light_cases.iter().enumerate() {
        let light = AVContentLightMetadata {
            max_cll: *cll,
            max_fall: *fall,
        };
        let mut hdrmeta = AMFHDRMetadata::default();
        let ret = av_amf_light_metadata_to_hdrmeta(Some(&light), Some(&mut hdrmeta));
        out.push_str(&format!(
            "H2|case={}|ret={}|cll={}|fall={}\n",
            i, ret, hdrmeta.max_content_light_level, hdrmeta.max_frame_average_light_level
        ));
    }
    let light = AVContentLightMetadata::default();
    let mut hdrmeta = AMFHDRMetadata::default();
    out.push_str(&format!(
        "H2|null_light|ret={}\n",
        av_amf_light_metadata_to_hdrmeta(None, Some(&mut hdrmeta))
    ));
    out.push_str(&format!(
        "H2|null_hdrmeta|ret={}\n",
        av_amf_light_metadata_to_hdrmeta(Some(&light), None)
    ));

    // H3: av_amf_extract_hdr_metadata over frames with side data.
    let frame = AVFrame::new();
    let mut hdrmeta = AMFHDRMetadata::default();
    out.push_str(&format!(
        "H3|case=0|ret={}\n",
        av_amf_extract_hdr_metadata(Some(&frame), Some(&mut hdrmeta))
    ));
    out.push_str(&format!(
        "H3|null_frame|ret={}\n",
        av_amf_extract_hdr_metadata(None, Some(&mut hdrmeta))
    ));
    out.push_str(&format!(
        "H3|null_hdrmeta|ret={}\n",
        av_amf_extract_hdr_metadata(Some(&frame), None)
    ));

    // H3 case 1: mastering only.
    let mut frame = AVFrame::new();
    {
        let sd = av_frame_new_side_data(
            &mut frame,
            frame_side_data::MASTERING_DISPLAY_METADATA,
            AVMasteringDisplayMetadata::SIZE,
        )
        .expect("side data");
        let mut meta = AVMasteringDisplayMetadata::default();
        meta.display_primaries[0][0] = AVRational::make_q(13250, 50000);
        meta.display_primaries[0][1] = AVRational::make_q(33750, 50000);
        meta.display_primaries[1][0] = AVRational::make_q(7500, 50000);
        meta.display_primaries[1][1] = AVRational::make_q(3750, 50000);
        meta.display_primaries[2][0] = AVRational::make_q(7500, 50000);
        meta.display_primaries[2][1] = AVRational::make_q(3750, 50000);
        meta.white_point[0] = AVRational::make_q(15635, 50000);
        meta.white_point[1] = AVRational::make_q(16450, 50000);
        meta.min_luminance = AVRational::make_q(1, 10000);
        meta.max_luminance = AVRational::make_q(1000, 1);
        meta.has_primaries = 1;
        meta.has_luminance = 1;
        meta.write_to(sd.buf.make_mut());
    }
    let mut hdrmeta = AMFHDRMetadata::default();
    let ret = av_amf_extract_hdr_metadata(Some(&frame), Some(&mut hdrmeta));
    out.push_str(&format!(
        "H3|case=1|ret={}|max={}|min={}|r={},{}|g={},{}|b={},{}|w={},{}\n",
        ret,
        hdrmeta.max_mastering_luminance,
        hdrmeta.min_mastering_luminance,
        hdrmeta.red_primary[0],
        hdrmeta.red_primary[1],
        hdrmeta.green_primary[0],
        hdrmeta.green_primary[1],
        hdrmeta.blue_primary[0],
        hdrmeta.blue_primary[1],
        hdrmeta.white_point[0],
        hdrmeta.white_point[1]
    ));

    // H3 case 2: content light only.
    let mut frame = AVFrame::new();
    {
        let sd = av_frame_new_side_data(
            &mut frame,
            frame_side_data::CONTENT_LIGHT_LEVEL,
            AVContentLightMetadata::SIZE,
        )
        .expect("side data");
        let light = AVContentLightMetadata {
            max_cll: 1000,
            max_fall: 400,
        };
        light.write_to(sd.buf.make_mut());
    }
    let mut hdrmeta = AMFHDRMetadata::default();
    let ret = av_amf_extract_hdr_metadata(Some(&frame), Some(&mut hdrmeta));
    out.push_str(&format!(
        "H3|case=2|ret={}|cll={}|fall={}\n",
        ret, hdrmeta.max_content_light_level, hdrmeta.max_frame_average_light_level
    ));

    // H3 case 3: both.
    let mut frame = AVFrame::new();
    {
        let sd = av_frame_new_side_data(
            &mut frame,
            frame_side_data::MASTERING_DISPLAY_METADATA,
            AVMasteringDisplayMetadata::SIZE,
        )
        .expect("side data");
        let mut meta = AVMasteringDisplayMetadata::default();
        meta.max_luminance = AVRational::make_q(1000, 1);
        meta.min_luminance = AVRational::make_q(1, 10000);
        meta.has_luminance = 1;
        meta.write_to(sd.buf.make_mut());
        let sd = av_frame_new_side_data(
            &mut frame,
            frame_side_data::CONTENT_LIGHT_LEVEL,
            AVContentLightMetadata::SIZE,
        )
        .expect("side data");
        let light = AVContentLightMetadata {
            max_cll: 1000,
            max_fall: 400,
        };
        light.write_to(sd.buf.make_mut());
    }
    let mut hdrmeta = AMFHDRMetadata::default();
    let ret = av_amf_extract_hdr_metadata(Some(&frame), Some(&mut hdrmeta));
    out.push_str(&format!(
        "H3|case=3|ret={}|max={}|min={}|cll={}|fall={}\n",
        ret,
        hdrmeta.max_mastering_luminance,
        hdrmeta.min_mastering_luminance,
        hdrmeta.max_content_light_level,
        hdrmeta.max_frame_average_light_level
    ));

    // H4: av_amf_attach_hdr_metadata over 4 AMFHDRMetadata tables.
    let attach_cases: [AMFHDRMetadata; 4] = [
        AMFHDRMetadata {
            red_primary: [13250, 33750],
            green_primary: [7500, 3750],
            blue_primary: [7500, 3750],
            white_point: [15635, 16450],
            max_mastering_luminance: 10000000,
            min_mastering_luminance: 1,
            max_content_light_level: 1000,
            max_frame_average_light_level: 400,
        },
        AMFHDRMetadata::default(),
        AMFHDRMetadata {
            red_primary: [1, 2],
            green_primary: [3, 4],
            blue_primary: [5, 6],
            white_point: [7, 8],
            max_mastering_luminance: 100,
            min_mastering_luminance: 200,
            max_content_light_level: 0,
            max_frame_average_light_level: 0,
        },
        AMFHDRMetadata {
            red_primary: [65535, 65535],
            green_primary: [65535, 65535],
            blue_primary: [65535, 65535],
            white_point: [65535, 65535],
            max_mastering_luminance: 0xFFFFFFFF,
            min_mastering_luminance: 0xFFFFFFFF,
            max_content_light_level: 65535,
            max_frame_average_light_level: 65535,
        },
    ];
    for (i, hdrmeta_in) in attach_cases.iter().enumerate() {
        let mut frame = AVFrame::new();
        let ret = av_amf_attach_hdr_metadata(Some(&mut frame), Some(hdrmeta_in));
        let mut out_meta = AMFHDRMetadata::default();
        let ret2 = av_amf_extract_hdr_metadata(Some(&frame), Some(&mut out_meta));
        out.push_str(&format!(
            "H4|case={}|ret={}|ret2={}|max={}|min={}|cll={}|fall={}|r={},{}|g={},{}|b={},{}|w={},{}\n",
            i,
            ret,
            ret2,
            out_meta.max_mastering_luminance,
            out_meta.min_mastering_luminance,
            out_meta.max_content_light_level,
            out_meta.max_frame_average_light_level,
            out_meta.red_primary[0],
            out_meta.red_primary[1],
            out_meta.green_primary[0],
            out_meta.green_primary[1],
            out_meta.blue_primary[0],
            out_meta.blue_primary[1],
            out_meta.white_point[0],
            out_meta.white_point[1]
        ));
        // the raw side-data rationals (no f64 round trip)
        if let Some(sd) = av_frame_get_side_data(&frame, frame_side_data::MASTERING_DISPLAY_METADATA) {
            if let Some(meta) = AVMasteringDisplayMetadata::from_bytes(sd.data()) {
                out.push_str(&format!(
                    "H4|case={}|raw|has_p={}|has_l={}|max_lum={}/{}|min_lum={}/{}|r0={}/{}\n",
                    i,
                    meta.has_primaries,
                    meta.has_luminance,
                    meta.max_luminance.num,
                    meta.max_luminance.den,
                    meta.min_luminance.num,
                    meta.min_luminance.den,
                    meta.display_primaries[0][0].num,
                    meta.display_primaries[0][0].den
                ));
            }
        }
    }
    let mut frame = AVFrame::new();
    out.push_str(&format!(
        "H4|null_frame|ret={}\n",
        av_amf_attach_hdr_metadata(None, Some(&attach_cases[0]))
    ));
    out.push_str(&format!(
        "H4|null_hdrmeta|ret={}\n",
        av_amf_attach_hdr_metadata(Some(&mut frame), None)
    ));

    out
}

#[test]
fn c_harness_differential() {
    let report = c_oracle_report();
    let rust_lines: Vec<&str> = report.lines().collect();
    let c_lines: Vec<&str> = C_ORACLE.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(
        rust_lines.len(),
        c_lines.len(),
        "scenario count: rust {} vs C {}",
        rust_lines.len(),
        c_lines.len()
    );
    for (i, (r, c)) in rust_lines.iter().zip(c_lines.iter()).enumerate() {
        assert_eq!(r, c, "C differential mismatch at scenario {i}");
    }
}

// ======================================================================
// Hex fixtures vs. the ported constants
// ======================================================================

#[test]
fn format_map_matches_c_memory_image() {
    let mut bytes = Vec::new();
    for entry in FORMAT_MAP {
        bytes.extend_from_slice(&entry.av_format.to_le_bytes());
        bytes.extend_from_slice(&entry.amf_format.to_le_bytes());
    }
    assert_eq!(bytes, decode_hex(FX_FORMAT_MAP));
    assert_eq!(FORMAT_MAP.len(), 13);
}

#[test]
fn supported_formats_tables_match_c_memory_image() {
    assert_eq!(i32_le_bytes(SUPPORTED_FORMATS), decode_hex(FX_SUPPORTED_FORMATS));
    assert_eq!(
        i32_le_bytes(SUPPORTED_TRANSFER_FORMATS),
        decode_hex(FX_SUPPORTED_TRANSFER)
    );
    assert_eq!(SUPPORTED_FORMATS.len(), 11);
    assert_eq!(SUPPORTED_TRANSFER_FORMATS.len(), 8);
    assert_eq!(SUPPORTED_TRANSFER_FORMATS[7], AV_PIX_FMT_NONE);
    assert!(CONFIG_D3D11VA && CONFIG_D3D12VA && CONFIG_DXVA2);
}

#[test]
fn amf_enums_match_c_memory_image() {
    // AMF_RESULT 0..=45 (the port's constants are the sequential enum).
    let result_values: Vec<i32> = (0..=45).collect();
    assert_eq!(i32_le_bytes(&result_values), decode_hex(FX_AMF_RESULT));
    // AMF_MEMORY_TYPE 0..=12
    let mem_values: Vec<i32> = vec![
        AMF_MEMORY_UNKNOWN,
        AMF_MEMORY_HOST,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        AMF_MEMORY_VULKAN,
        AMF_MEMORY_DX12,
        12,
    ];
    assert_eq!(i32_le_bytes(&mem_values), decode_hex(FX_MEMORY_TYPE));
    // AMF_SURFACE_FORMAT 0..=26
    let surf_values: Vec<i32> = vec![
        AMF_SURFACE_UNKNOWN,
        AMF_SURFACE_NV12,
        2,
        AMF_SURFACE_BGRA,
        4,
        AMF_SURFACE_RGBA,
        6,
        AMF_SURFACE_YUV420P,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
    ];
    assert_eq!(i32_le_bytes(&surf_values), decode_hex(FX_SURFACE_FORMAT));
}

#[test]
fn dx_version_and_cpu_access_match_c_memory_image() {
    let dx: Vec<i32> = vec![90, 91, 110, 111, 120];
    assert_eq!(i32_le_bytes(&dx), decode_hex(FX_DX_VERSION));
    let cpu: Vec<u32> = vec![0x8000_0000, 0, 1, 2, 4, 8];
    let mut bytes = Vec::new();
    for &v in &cpu {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes, decode_hex(FX_CPU_ACCESS));
}

#[test]
fn color_profile_and_trace_match_c_memory_image() {
    let profiles: Vec<i32> = vec![-1, 0, 1, 2, 3, 3, 7, 8, 9];
    assert_eq!(i32_le_bytes(&profiles), decode_hex(FX_COLOR_PROFILE));
    let trace: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 100];
    assert_eq!(i32_le_bytes(&trace), decode_hex(FX_TRACE));
}

#[test]
fn iids_match_c_memory_image() {
    for (g, fx) in [
        (IID_AMFContext1, FX_IID_CONTEXT1),
        (IID_AMFContext2, FX_IID_CONTEXT2),
        (IID_AMFSurface1, FX_IID_SURFACE1),
    ] {
        let mut b = Vec::new();
        b.extend_from_slice(&g.data1.to_le_bytes());
        b.extend_from_slice(&g.data2.to_le_bytes());
        b.extend_from_slice(&g.data3.to_le_bytes());
        b.extend_from_slice(&[
            g.data41, g.data42, g.data43, g.data44, g.data45, g.data46, g.data47, g.data48,
        ]);
        assert_eq!(b, decode_hex(fx));
    }
}

#[test]
fn hdr_metadata_and_versions_match_c_memory_image() {
    // The zeroed C image (av_mallocz(sizeof(AMFHDRMetadata))).
    let zero = AMFHDRMetadata::default();
    let mut bytes = Vec::new();
    for &v in zero.red_primary.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in zero.green_primary.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in zero.blue_primary.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in zero.white_point.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.extend_from_slice(&zero.max_mastering_luminance.to_le_bytes());
    bytes.extend_from_slice(&zero.min_mastering_luminance.to_le_bytes());
    bytes.extend_from_slice(&zero.max_content_light_level.to_le_bytes());
    bytes.extend_from_slice(&zero.max_frame_average_light_level.to_le_bytes());
    assert_eq!(bytes, decode_hex(FX_HDRMETA_ZERO));
    assert_eq!(AMFHDRMetadata::SIZE, 28);
    let mut b = Vec::new();
    b.extend_from_slice(&AMF_FULL_VERSION.to_le_bytes());
    assert_eq!(b, decode_hex(FX_FULL_VERSION));
    let mut b = Vec::new();
    b.extend_from_slice(&AMF_FULL_VERSION_1_4_35.to_le_bytes());
    assert_eq!(b, decode_hex(FX_FULL_VERSION_1_4_35));
}

#[test]
fn backend_name_and_pixfmts_match_c_memory_image() {
    let t = &ff_hwcontext_type_amf;
    assert_eq!(t.name, "AMF");
    let mut bytes = t.name.as_bytes().to_vec();
    bytes.push(0);
    assert_eq!(bytes, decode_hex(FX_NAME_AMF));
    let mut bytes = Vec::new();
    for &fmt in t.pix_fmts {
        bytes.extend_from_slice(&fmt.to_le_bytes());
    }
    assert_eq!(bytes, decode_hex(FX_PIXFMTS));
    assert_eq!(t.pix_fmts, &[AV_PIX_FMT_AMF_SURFACE, AV_PIX_FMT_NONE]);
}

// ======================================================================
// Mock AMF runtime
// ======================================================================

/// Call recorder shared by the mocks.
#[derive(Debug, Default)]
struct CallLog {
    calls: Mutex<Vec<String>>,
}

impl CallLog {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
        }
    }
    fn push(&self, s: String) {
        self.calls.lock().expect("call log").push(s);
    }
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.calls.lock().expect("call log"))
    }
}

/// `AMFPlane` mock: a shared byte buffer + a horizontal pitch.
#[derive(Debug)]
struct MockPlane {
    data: Arc<Mutex<Vec<u8>>>,
    h_pitch: i32,
}

impl AmfInterface for MockPlane {}

impl AmfPlane for MockPlane {
    fn get_native(&self) -> AmfMappedPlane {
        self.data.clone()
    }
    fn get_h_pitch(&self) -> i32 {
        self.h_pitch
    }
}

/// `AMFSurface` + `AMFSurface1` mock.  The result fields are atomics so the
/// tests can flip them after construction; the self `Weak` lets
/// `QueryInterface` return the same object.
#[derive(Debug)]
struct MockSurface {
    log: Arc<CallLog>,
    format: AmfSurfaceFormat,
    planes: Vec<Arc<MockPlane>>,
    self_ref: Mutex<Option<std::sync::Weak<MockSurface>>>,
    convert_res: AtomicI32,
    query_surface1_res: AtomicI32,
    map_res: AtomicI32,
    unmap_res: AtomicI32,
    release_count: Arc<AtomicUsize>,
}

impl MockSurface {
    fn new_arc(
        log: Arc<CallLog>,
        format: AmfSurfaceFormat,
        planes: Vec<Arc<MockPlane>>,
    ) -> Arc<Self> {
        let surface = Arc::new(MockSurface {
            log,
            format,
            planes,
            self_ref: Mutex::new(None),
            convert_res: AtomicI32::new(AMF_OK),
            query_surface1_res: AtomicI32::new(AMF_OK),
            map_res: AtomicI32::new(AMF_OK),
            unmap_res: AtomicI32::new(AMF_OK),
            release_count: Arc::new(AtomicUsize::new(0)),
        });
        *surface.self_ref.lock().expect("self_ref") = Some(Arc::downgrade(&surface));
        surface
    }
}

impl Clone for MockSurface {
    fn clone(&self) -> Self {
        Self {
            log: self.log.clone(),
            format: self.format,
            planes: self.planes.clone(),
            self_ref: Mutex::new(None),
            convert_res: AtomicI32::new(self.convert_res.load(Ordering::SeqCst)),
            query_surface1_res: AtomicI32::new(self.query_surface1_res.load(Ordering::SeqCst)),
            map_res: AtomicI32::new(self.map_res.load(Ordering::SeqCst)),
            unmap_res: AtomicI32::new(self.unmap_res.load(Ordering::SeqCst)),
            release_count: self.release_count.clone(),
        }
    }
}

impl AmfInterface for MockSurface {
    fn release(&self) -> AmfLong {
        self.release_count.fetch_add(1, Ordering::SeqCst);
        1
    }
}

impl AmfSurface for MockSurface {
    fn get_format(&self) -> AmfSurfaceFormat {
        self.format
    }
    fn get_planes_count(&self) -> usize {
        self.planes.len()
    }
    fn get_plane_at(&self, index: usize) -> Option<Arc<dyn AmfPlane>> {
        self.planes.get(index).map(|p| p.clone() as Arc<dyn AmfPlane>)
    }
    fn convert(&self, memory_type: AmfMemoryType) -> AmfResult {
        self.log.push(format!("surface.Convert({memory_type})"));
        self.convert_res.load(Ordering::SeqCst)
    }
    fn query_interface(&self, iid: &AMFGuid, out: &mut Option<AmfInterfaceRef>) -> AmfResult {
        if *iid == IID_AMFSurface1 {
            self.log.push("surface.QueryInterface(Surface1)".into());
            let res = self.query_surface1_res.load(Ordering::SeqCst);
            if res == AMF_OK {
                let self_arc = self
                    .self_ref
                    .lock()
                    .expect("self_ref")
                    .as_ref()
                    .and_then(|w| w.upgrade());
                if let Some(self_arc) = self_arc {
                    *out = Some(AmfInterfaceRef::Surface1(self_arc));
                }
            }
            res
        } else {
            AMF_NO_INTERFACE
        }
    }
}

impl AmfSurface1 for MockSurface {
    fn map(
        &self,
        flags: AmfMemoryCpuAccess,
        plane_count: usize,
        row_pitches: &mut [usize],
        pp_data: &mut [Option<AmfMappedPlane>],
    ) -> AmfResult {
        self.log.push(format!("surface1.Map(flags={flags:#x}, planes={plane_count})"));
        if self.map_res.load(Ordering::SeqCst) == AMF_OK {
            for i in 0..plane_count.min(self.planes.len()) {
                row_pitches[i] = self.planes[i].h_pitch as usize;
                pp_data[i] = Some(self.planes[i].data.clone());
            }
        }
        self.map_res.load(Ordering::SeqCst)
    }
    fn unmap(&self) -> AmfResult {
        self.log.push("surface1.Unmap".into());
        self.unmap_res.load(Ordering::SeqCst)
    }
}

/// `AMFFactory` mock.
struct MockFactory {
    log: Arc<CallLog>,
    trace: Option<Arc<dyn AmfTrace>>,
    context: Option<Arc<dyn AmfContext>>,
    get_trace_res: AmfResult,
    create_context_res: AmfResult,
}

impl std::fmt::Debug for MockFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockFactory")
            .field("get_trace_res", &self.get_trace_res)
            .field("create_context_res", &self.create_context_res)
            .finish_non_exhaustive()
    }
}

impl AmfFactory for MockFactory {
    fn create_context(&self, context: &mut Option<Arc<dyn AmfContext>>) -> AmfResult {
        self.log.push("factory.CreateContext".into());
        if self.create_context_res == AMF_OK {
            *context = self.context.clone();
        }
        self.create_context_res
    }
    fn get_trace(&self, trace: &mut Option<Arc<dyn AmfTrace>>) -> AmfResult {
        self.log.push("factory.GetTrace".into());
        if self.get_trace_res == AMF_OK {
            *trace = self.trace.clone();
        }
        self.get_trace_res
    }
}

/// `AMFTrace` mock.
#[derive(Debug, Default)]
struct MockTrace {
    log: Arc<CallLog>,
    global_level: Mutex<i32>,
    writer_levels: Mutex<Vec<(String, i32)>>,
    enabled: Mutex<Vec<(String, AmfBool)>>,
    registered: Mutex<Vec<String>>,
    unregistered: Mutex<Vec<String>>,
}

impl AmfTrace for MockTrace {
    fn enable_writer(&self, writer_id: &str, enable: AmfBool) -> AmfBool {
        self.log
            .push(format!("trace.EnableWriter({writer_id}, {enable})"));
        self.enabled
            .lock()
            .expect("trace")
            .push((writer_id.to_string(), enable));
        AMF_TRUE
    }
    fn set_global_level(&self, level: i32) -> i32 {
        self.log.push(format!("trace.SetGlobalLevel({level})"));
        *self.global_level.lock().expect("trace") = level;
        level
    }
    fn register_writer(
        &self,
        writer_id: &str,
        writer: Option<Arc<dyn AmfTraceWriter>>,
        enable: AmfBool,
    ) {
        self.log
            .push(format!("trace.RegisterWriter({writer_id}, {enable})"));
        self.registered
            .lock()
            .expect("trace")
            .push(writer_id.to_string());
        let _ = writer;
    }
    fn set_writer_level(&self, writer_id: &str, level: i32) -> i32 {
        self.log
            .push(format!("trace.SetWriterLevel({writer_id}, {level})"));
        self.writer_levels
            .lock()
            .expect("trace")
            .push((writer_id.to_string(), level));
        level
    }
    fn unregister_writer(&self, writer_id: &str) {
        self.log.push(format!("trace.UnregisterWriter({writer_id})"));
        self.unregistered
            .lock()
            .expect("trace")
            .push(writer_id.to_string());
    }
}

/// The mock context's configurable behaviour (interior-mutable so the
/// tests can flip individual results after construction).  The device
/// "pointers" are stored as `usize` addresses (0 = NULL) so the config is
/// `Send + Sync` (the raw `*mut c_void` is not).
#[derive(Debug, Clone, Copy)]
struct MockContextConfig {
    init_dx11_res: AmfResult,
    init_dx12_res: AmfResult,
    init_dx9_res: AmfResult,
    init_vulkan_res: AmfResult,
    query_context1_res: AmfResult,
    query_context2_res: AmfResult,
    alloc_surface_res: AmfResult,
    dx12_device: usize,
    dx11_device: usize,
    dx9_device: usize,
    vulkan_device: usize,
}

impl Default for MockContextConfig {
    fn default() -> Self {
        Self {
            init_dx11_res: AMF_OK,
            init_dx12_res: AMF_OK,
            init_dx9_res: AMF_OK,
            init_vulkan_res: AMF_OK,
            query_context1_res: AMF_OK,
            query_context2_res: AMF_OK,
            alloc_surface_res: AMF_OK,
            dx12_device: 0,
            dx11_device: 0,
            dx9_device: 0,
            vulkan_device: 0,
        }
    }
}

/// `AMFContext` + `AMFContext1` + `AMFContext2` mock.  The self Arc is
/// stored as a `Weak` so `QueryInterface` can return the same object.
struct MockContext {
    log: Arc<CallLog>,
    self_ref: Mutex<Option<std::sync::Weak<MockContext>>>,
    config: Mutex<MockContextConfig>,
    alloc_surface: Mutex<Option<Arc<MockSurface>>>,
    properties: Mutex<Vec<(String, i64)>>,
    terminate_count: Arc<AtomicUsize>,
    release_count: Arc<AtomicUsize>,
}

impl std::fmt::Debug for MockContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockContext")
            .field("config", &self.config.lock().expect("config"))
            .field("terminate_count", &self.terminate_count)
            .field("release_count", &self.release_count)
            .finish_non_exhaustive()
    }
}

impl MockContext {
    fn new(log: Arc<CallLog>) -> Arc<Self> {
        let ctx = Arc::new(MockContext {
            log,
            self_ref: Mutex::new(None),
            config: Mutex::new(MockContextConfig::default()),
            alloc_surface: Mutex::new(None),
            properties: Mutex::new(Vec::new()),
            terminate_count: Arc::new(AtomicUsize::new(0)),
            release_count: Arc::new(AtomicUsize::new(0)),
        });
        *ctx.self_ref.lock().expect("self_ref") = Some(Arc::downgrade(&ctx));
        ctx
    }

    fn self_arc(&self) -> Option<Arc<MockContext>> {
        self.self_ref
            .lock()
            .expect("self_ref")
            .as_ref()
            .and_then(|w| w.upgrade())
    }
}

impl AmfInterface for MockContext {
    fn release(&self) -> AmfLong {
        self.release_count.fetch_add(1, Ordering::SeqCst);
        1
    }
}

impl AmfContext for MockContext {
    fn terminate(&self) -> AmfResult {
        self.log.push("context.Terminate".into());
        self.terminate_count.fetch_add(1, Ordering::SeqCst);
        AMF_OK
    }
    fn init_dx9(&self, device: *mut c_void) -> AmfResult {
        self.log.push(format!("context.InitDX9({device:p})"));
        self.config.lock().expect("config").init_dx9_res
    }
    fn get_dx9_device(&self, dx_version: i32) -> *mut c_void {
        self.log.push(format!("context.GetDX9Device({dx_version})"));
        self.config.lock().expect("config").dx9_device as *mut c_void
    }
    fn init_dx11(&self, device: *mut c_void, dx_version: i32) -> AmfResult {
        self.log.push(format!("context.InitDX11({device:p}, {dx_version})"));
        self.config.lock().expect("config").init_dx11_res
    }
    fn get_dx11_device(&self, dx_version: i32) -> *mut c_void {
        self.log.push(format!("context.GetDX11Device({dx_version})"));
        self.config.lock().expect("config").dx11_device as *mut c_void
    }
    fn query_interface(&self, iid: &AMFGuid, out: &mut Option<AmfInterfaceRef>) -> AmfResult {
        let self_arc = self.self_arc();
        let (res, which) = if *iid == IID_AMFContext1 {
            (
                self.config.lock().expect("config").query_context1_res,
                "Context1",
            )
        } else if *iid == IID_AMFContext2 {
            (
                self.config.lock().expect("config").query_context2_res,
                "Context2",
            )
        } else {
            return AMF_NO_INTERFACE;
        };
        self.log
            .push(format!("context.QueryInterface({which})"));
        if res == AMF_OK {
            if let Some(self_arc) = self_arc {
                *out = Some(if which == "Context1" {
                    AmfInterfaceRef::Context1(self_arc)
                } else {
                    AmfInterfaceRef::Context2(self_arc)
                });
            }
        }
        res
    }
    fn alloc_surface(
        &self,
        memory_type: AmfMemoryType,
        format: AmfSurfaceFormat,
        width: i32,
        height: i32,
        surface: &mut Option<Arc<dyn AmfSurface>>,
    ) -> AmfResult {
        self.log.push(format!(
            "context.AllocSurface({memory_type}, {format}, {width}, {height})"
        ));
        let res = self.config.lock().expect("config").alloc_surface_res;
        if res == AMF_OK {
            *surface = self
                .alloc_surface
                .lock()
                .expect("alloc_surface")
                .clone()
                .map(|s| s as Arc<dyn AmfSurface>);
        }
        res
    }
    fn set_property_int64(&self, name: &str, value: i64) -> AmfResult {
        self.log.push(format!("context.SetProperty({name}, {value})"));
        self.properties
            .lock()
            .expect("props")
            .push((name.to_string(), value));
        AMF_OK
    }
}

impl AmfContext1 for MockContext {
    fn init_vulkan(&self, device: *mut c_void) -> AmfResult {
        self.log.push(format!("context1.InitVulkan({device:p})"));
        self.config.lock().expect("config").init_vulkan_res
    }
    fn get_vulkan_device(&self) -> *mut c_void {
        self.log.push("context1.GetVulkanDevice".into());
        self.config.lock().expect("config").vulkan_device as *mut c_void
    }
}

impl AmfContext2 for MockContext {
    fn init_dx12(&self, device: *mut c_void, dx_version: i32) -> AmfResult {
        self.log.push(format!("context2.InitDX12({device:p}, {dx_version})"));
        self.config.lock().expect("config").init_dx12_res
    }
    fn get_dx12_device(&self, dx_version: i32) -> *mut c_void {
        self.log.push(format!("context2.GetDX12Device({dx_version})"));
        self.config.lock().expect("config").dx12_device as *mut c_void
    }
}

/// Serializes the tests that install process-wide loader hooks.
static LOADER_LOCK: Mutex<()> = Mutex::new(());

// A log-capturing `av_log` callback (the C harness's av_log stub).
//
// Thread-local: the tests run in parallel and `av_log_set_callback` is
// process-global, so per-thread storage isolates each test's log lines.
thread_local! {
    static LOGS: std::cell::RefCell<Vec<(i32, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn capture_log(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    LOGS.with(|logs| logs.borrow_mut().push((level, msg.to_owned())));
}

fn install_log_capture() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        rustmpeg_util::log::av_log_set_callback(Some(capture_log));
    });
}

fn take_logs() -> Vec<(i32, String)> {
    LOGS.with(|logs| std::mem::take(&mut *logs.borrow_mut()))
}

fn reset_loader() {
    set_amf_loader(None);
    set_amf_unloader(None);
}

thread_local! {
    static FACTORY: std::cell::RefCell<Option<Arc<dyn AmfFactory>>> =
        const { std::cell::RefCell::new(None) };
    static VERSION: std::cell::RefCell<u64> = const { std::cell::RefCell::new(0) };
}

extern "C" fn loader_init(_version: u64, factory: &mut Option<Arc<dyn AmfFactory>>) -> AmfResult {
    *factory = FACTORY.with(|f| f.borrow().clone());
    AMF_OK
}
extern "C" fn loader_version(version: &mut u64) -> AmfResult {
    *version = VERSION.with(|v| *v.borrow());
    AMF_OK
}

/// A complete mock device context (factory + trace + context).
struct MockDevice {
    factory: Arc<MockFactory>,
    trace: Arc<MockTrace>,
    context: Arc<MockContext>,
    log: Arc<CallLog>,
}

impl MockDevice {
    fn new() -> Self {
        let log = Arc::new(CallLog::new());
        let context = MockContext::new(log.clone());
        let trace = Arc::new(MockTrace {
            log: log.clone(),
            ..Default::default()
        });
        let trace_dyn: Arc<dyn AmfTrace> = trace.clone();
        let factory = Arc::new(MockFactory {
            log: log.clone(),
            trace: Some(trace_dyn),
            context: Some(context.clone() as Arc<dyn AmfContext>),
            get_trace_res: AMF_OK,
            create_context_res: AMF_OK,
        });
        Self {
            factory,
            trace,
            context,
            log,
        }
    }

    /// Installs the loader that returns this device's factory.
    fn install_loader(&self, version: u64) {
        FACTORY.with(|f| *f.borrow_mut() = Some(self.factory.clone() as Arc<dyn AmfFactory>));
        VERSION.with(|v| *v.borrow_mut() = version);
        set_amf_loader(Some(|| AmfLibraryLoad {
            library: Some(Box::new(0u8) as Box<dyn Any + Send + Sync>),
            init_fun: Some(loader_init),
            version_fun: Some(loader_version),
        }));
    }
}

/// A loader whose dlsym(AMFInit) fails.
fn loader_sym_fail() -> AmfLibraryLoad {
    AmfLibraryLoad {
        library: Some(Box::new(0u8) as Box<dyn Any + Send + Sync>),
        init_fun: None,
        version_fun: None,
    }
}

/// A loader whose version_fun fails.
fn loader_version_fail() -> AmfLibraryLoad {
    extern "C" fn version_fun(_version: &mut u64) -> AmfResult {
        AMF_FAIL
    }
    extern "C" fn init_fun(_version: u64, _factory: &mut Option<Arc<dyn AmfFactory>>) -> AmfResult {
        AMF_OK
    }
    AmfLibraryLoad {
        library: Some(Box::new(0u8) as Box<dyn Any + Send + Sync>),
        init_fun: Some(init_fun),
        version_fun: Some(version_fun),
    }
}

/// A loader whose init_fun fails.
fn loader_init_fail() -> AmfLibraryLoad {
    extern "C" fn version_fun(version: &mut u64) -> AmfResult {
        *version = AMF_FULL_VERSION;
        AMF_OK
    }
    extern "C" fn init_fun(_version: u64, _factory: &mut Option<Arc<dyn AmfFactory>>) -> AmfResult {
        AMF_FAIL
    }
    AmfLibraryLoad {
        library: Some(Box::new(0u8) as Box<dyn Any + Send + Sync>),
        init_fun: Some(init_fun),
        version_fun: Some(version_fun),
    }
}

// ======================================================================
// Behavioral tests — device lifecycle
// ======================================================================

#[test]
fn device_create_default_loader_fails_like_ffmpeg() {
    // The live ffmpeg 9.1 oracle on this host (no amfrt64.dll) prints
    // "DLL amfrt64.dll failed to open" and returns AVERROR_UNKNOWN.
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_loader();
    take_logs();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let ret = amf_device_create(&mut dev, None, None, 0);
    assert_eq!(ret, AVERROR_UNKNOWN);
    let logs = take_logs();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].0, rustmpeg_util::log::AV_LOG_ERROR);
    assert_eq!(logs[0].1, "DLL amfrt64.dll failed to open\n");
    // The library handle stays NULL (C: amf_ctx->library = dlopen(...) = NULL).
    assert!(dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap()
        .library
        .is_none());
}

#[test]
fn device_create_success_full_flow() {
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let ret = amf_device_create(&mut dev, None, None, 0);
    assert_eq!(ret, 0);
    let amf = dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap();
    assert!(amf.library.is_some());
    assert!(amf.factory.is_some());
    assert!(amf.context.is_some());
    assert_eq!(amf.version, AMF_FULL_VERSION as i64);
    // The trace writer was allocated and registered.
    assert!(amf.trace_writer.is_some());
    // The property was assigned (result discarded, C returns 0).
    assert_eq!(
        device.context.properties.lock().unwrap().as_slice(),
        &[("DeviceSurfaceCacheSize".to_string(), 50)]
    );
    // The log level mapping: default av_log level (AV_LOG_INFO=32) -> AMF_TRACE_WARNING.
    let trace = device.trace.clone();
    assert_eq!(*trace.global_level.lock().unwrap(), AMF_TRACE_WARNING);
    // The console writer is disabled, the ffmpeg writer enabled at the same level.
    let enabled = trace.enabled.lock().unwrap();
    assert!(enabled.contains(&("Console".to_string(), AMF_FALSE)));
    assert!(enabled.contains(&("ffmpeg_amf".to_string(), AMF_TRUE)));
    assert!(enabled.contains(&("DebugOutput".to_string(), AMF_TRUE)));
    let levels = trace.writer_levels.lock().unwrap();
    assert!(levels.contains(&("ffmpeg_amf".to_string(), AMF_TRACE_WARNING)));
    assert!(levels.contains(&("DebugOutput".to_string(), AMF_TRACE_WARNING)));
    let registered = trace.registered.lock().unwrap();
    assert_eq!(registered.as_slice(), &["ffmpeg_amf".to_string()]);
    // The call order.
    let calls = device.log.take();
    assert_eq!(calls[0], "factory.GetTrace");
    assert_eq!(calls[1], "trace.EnableWriter(Console, 0)");
    assert_eq!(calls[2], "trace.SetGlobalLevel(1)");
    assert_eq!(calls[3], "trace.RegisterWriter(ffmpeg_amf, 1)");
    assert_eq!(calls[4], "trace.SetWriterLevel(ffmpeg_amf, 1)");
    assert_eq!(calls[5], "trace.EnableWriter(ffmpeg_amf, 1)");
    assert_eq!(calls[6], "trace.SetWriterLevel(DebugOutput, 1)");
    assert_eq!(calls[7], "trace.EnableWriter(DebugOutput, 1)");
    assert_eq!(calls[8], "factory.CreateContext");
    assert_eq!(calls[9], "context.SetProperty(DeviceSurfaceCacheSize, 50)");
    reset_loader();
}

#[test]
fn device_create_trace_level_mapping() {
    // av_log_get_level() -> AMF level: QUIET disables, PANIC/FATAL/ERROR ->
    // ERROR, WARNING/INFO -> WARNING, VERBOSE -> INFO, DEBUG -> DEBUG,
    // TRACE -> TRACE; the 1.4.35 workaround forces WARNING.
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases: &[(i32, i32, AmfBool)] = &[
        (rustmpeg_util::log::AV_LOG_QUIET, AMF_TRACE_ERROR, AMF_FALSE),
        (rustmpeg_util::log::AV_LOG_PANIC, AMF_TRACE_ERROR, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_FATAL, AMF_TRACE_ERROR, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_ERROR, AMF_TRACE_ERROR, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_WARNING, AMF_TRACE_WARNING, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_INFO, AMF_TRACE_WARNING, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_VERBOSE, AMF_TRACE_INFO, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_DEBUG, AMF_TRACE_DEBUG, AMF_TRUE),
        (rustmpeg_util::log::AV_LOG_TRACE, AMF_TRACE_TRACE, AMF_TRUE),
        (-12345, AMF_TRACE_TRACE, AMF_TRUE), // default branch keeps TRACE
    ];
    for (level_ff, level_amf, enable) in cases {
        reset_loader();
        take_logs();
        rustmpeg_util::log::av_log_set_level(*level_ff);
        let device = MockDevice::new();
        device.install_loader(AMF_FULL_VERSION);
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
        assert_eq!(amf_device_create(&mut dev, None, None, 0), 0);
        assert_eq!(
            *device.trace.global_level.lock().unwrap(),
            *level_amf,
            "level_ff={level_ff}"
        );
        let enabled = device.trace.enabled.lock().unwrap();
        assert!(
            enabled.contains(&("ffmpeg_amf".to_string(), *enable)),
            "level_ff={level_ff}"
        );
        // The 1.4.35 workaround forces WARNING.
        reset_loader();
        let device = MockDevice::new();
        device.install_loader(AMF_FULL_VERSION_1_4_35);
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
        assert_eq!(amf_device_create(&mut dev, None, None, 0), 0);
        assert_eq!(*device.trace.global_level.lock().unwrap(), AMF_TRACE_WARNING);
    }
    rustmpeg_util::log::av_log_set_level(rustmpeg_util::log::AV_LOG_INFO);
    reset_loader();
}

#[test]
fn device_create_failure_paths() {
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // dlopen fails: AVERROR_UNKNOWN, "DLL amfrt64.dll failed to open".
    reset_loader();
    take_logs();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    assert_eq!(amf_device_create(&mut dev, None, None, 0), AVERROR_UNKNOWN);
    assert_eq!(take_logs()[0].1, "DLL amfrt64.dll failed to open\n");

    // dlsym(AMFInit) fails.
    reset_loader();
    take_logs();
    set_amf_loader(Some(loader_sym_fail));
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    assert_eq!(amf_device_create(&mut dev, None, None, 0), AVERROR_UNKNOWN);
    assert_eq!(
        take_logs()[0].1,
        "DLL amfrt64.dll failed to find function AMFInit\n"
    );

    // version_fun fails.
    reset_loader();
    take_logs();
    set_amf_loader(Some(loader_version_fail));
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    assert_eq!(amf_device_create(&mut dev, None, None, 0), AVERROR_UNKNOWN);
    assert_eq!(
        take_logs()[0].1,
        format!("AMFQueryVersion failed with error {}\n", AMF_FAIL)
    );

    // init_fun fails.
    reset_loader();
    take_logs();
    set_amf_loader(Some(loader_init_fail));
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    assert_eq!(amf_device_create(&mut dev, None, None, 0), AVERROR_UNKNOWN);
    assert_eq!(
        take_logs()[0].1,
        format!("AMFInit failed with error {}\n", AMF_FAIL)
    );

    // GetTrace fails: the trace setup is skipped, CreateContext still runs.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    let factory = Arc::new(MockFactory {
        log: device.log.clone(),
        trace: None,
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        get_trace_res: AMF_FAIL,
        create_context_res: AMF_OK,
    });
    FACTORY.with(|f| *f.borrow_mut() = Some(factory));
    VERSION.with(|v| *v.borrow_mut() = AMF_FULL_VERSION);
    set_amf_loader(Some(|| AmfLibraryLoad {
        library: Some(Box::new(0u8) as Box<dyn Any + Send + Sync>),
        init_fun: Some(loader_init),
        version_fun: Some(loader_version),
    }));
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    assert_eq!(amf_device_create(&mut dev, None, None, 0), 0);
    let amf = dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap();
    assert!(amf.trace_writer.is_none());
    assert!(amf.context.is_some());

    // CreateContext fails: the error is logged, device_uninit runs, ret returned.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    let factory = Arc::new(MockFactory {
        log: device.log.clone(),
        trace: Some(device.trace.clone() as Arc<dyn AmfTrace>),
        context: None,
        get_trace_res: AMF_OK,
        create_context_res: AMF_FAIL,
    });
    FACTORY.with(|f| *f.borrow_mut() = Some(factory));
    VERSION.with(|v| *v.borrow_mut() = AMF_FULL_VERSION);
    set_amf_loader(Some(|| AmfLibraryLoad {
        library: Some(Box::new(0u8) as Box<dyn Any + Send + Sync>),
        init_fun: Some(loader_init),
        version_fun: Some(loader_version),
    }));
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    assert_eq!(amf_device_create(&mut dev, None, None, 0), AMF_FAIL);
    let logs = take_logs();
    assert_eq!(
        logs[0].1,
        format!("CreateContext() failed with error {}.\n", AMF_FAIL)
    );
    // device_uninit ran: the trace unregistered, the writer freed, the
    // library "dlclosed", the version reset.
    let amf = dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap();
    assert_eq!(amf.version, 0);
    assert!(amf.trace_writer.is_none());
    assert!(amf.library.is_none());
    assert!(device
        .trace
        .unregistered
        .lock()
        .unwrap()
        .contains(&"ffmpeg_amf".to_string()));
    reset_loader();
}

#[test]
fn device_init_paths() {
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Fresh context: the default lock is installed, then InitDX11 succeeds.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), 0);
    let amf = dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap();
    assert!(amf.lock.is_some());
    assert!(amf.unlock.is_some());
    assert!(amf.lock_ctx.is_some());
    let logs = take_logs();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].0, rustmpeg_util::log::AV_LOG_VERBOSE);
    assert_eq!(logs[0].1, "Successfully initialized AMF via D3D11.\n");
    let calls = device.log.take();
    // amf_device_init first probes the memory type (all devices NULL), then
    // InitDX11 succeeds.
    assert_eq!(
        calls.last().map(|s| s.as_str()),
        Some("context.InitDX11(0x0, 111)")
    );
    assert!(calls.iter().any(|c| c == "context.QueryInterface(Context2)"));
    assert!(calls.iter().any(|c| c == "context1.GetVulkanDevice"));

    // DX11 fails, DX12 succeeds.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .init_dx11_res = AMF_FAIL;
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), 0);
    let logs = take_logs();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].1, "Successfully initialized AMF via D3D12.\n");
    let calls = device.log.take();
    // The memory-type probe runs first (all devices NULL), then the
    // InitDX11 -> QueryInterface(Context2) -> InitDX12 chain.
    assert_eq!(
        calls.last().map(|s| s.as_str()),
        Some("context2.InitDX12(0x0, 120)")
    );
    assert!(calls.iter().any(|c| c == "context.InitDX11(0x0, 111)"));
    assert!(calls.iter().any(|c| c == "context.QueryInterface(Context2)"));

    // DX11 fails, QueryInterface(Context2) fails (logs the "trying older"
    // line), DX9 succeeds.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    {
        let mut cfg = device.context.config.lock().unwrap();
        cfg.init_dx11_res = AMF_FAIL;
        cfg.query_context2_res = AMF_FAIL;
    }
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), 0);
    let logs = take_logs();
    assert_eq!(logs.len(), 2);
    assert_eq!(logs[0].0, rustmpeg_util::log::AV_LOG_VERBOSE);
    assert_eq!(
        logs[0].1,
        format!(
            "QueryInterface(AMFContext2) failed with error {}, trying older D3D APIs...\n",
            AMF_FAIL
        )
    );
    assert_eq!(logs[1].1, "Successfully initialized AMF via D3D9.\n");

    // All D3D fail: the warning, then Vulkan succeeds.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    {
        let mut cfg = device.context.config.lock().unwrap();
        cfg.init_dx11_res = AMF_FAIL;
        cfg.init_dx9_res = AMF_FAIL;
        cfg.query_context2_res = AMF_FAIL;
    }
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), 0);
    let logs = take_logs();
    // 3 logs: the QueryInterface(AMFContext2) failure (VERBOSE), the
    // "trying Vulkan" warning, the Vulkan success.
    assert_eq!(logs.len(), 3);
    assert_eq!(logs[0].0, rustmpeg_util::log::AV_LOG_VERBOSE);
    assert_eq!(
        logs[0].1,
        format!(
            "QueryInterface(AMFContext2) failed with error {}, trying older D3D APIs...\n",
            AMF_FAIL
        )
    );
    assert_eq!(logs[1].0, rustmpeg_util::log::AV_LOG_WARNING);
    assert_eq!(
        logs[1].1,
        "AMF failed to initialize with any of supported versions of DirectX, trying Vulkan instead...\n"
    );
    assert_eq!(logs[2].1, "Successfully initialized AMF via Vulkan.\n");

    // QueryInterface(Context1) fails: AVERROR_UNKNOWN.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    {
        let mut cfg = device.context.config.lock().unwrap();
        cfg.init_dx11_res = AMF_FAIL;
        cfg.init_dx9_res = AMF_FAIL;
        cfg.query_context2_res = AMF_FAIL;
        cfg.query_context1_res = AMF_FAIL;
    }
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), AVERROR_UNKNOWN);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        format!("QueryInterface(AMFContext1) failed with error {}\n", AMF_FAIL)
    );

    // Vulkan not supported: AVERROR_ENOSYS.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    {
        let mut cfg = device.context.config.lock().unwrap();
        cfg.init_dx11_res = AMF_FAIL;
        cfg.init_dx9_res = AMF_FAIL;
        cfg.query_context2_res = AMF_FAIL;
        cfg.init_vulkan_res = AMF_NOT_SUPPORTED;
    }
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), AVERROR_ENOSYS);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        "AMF via Vulkan is not supported on the given device.\n"
    );

    // Vulkan other error: AVERROR_ENOSYS.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    {
        let mut cfg = device.context.config.lock().unwrap();
        cfg.init_dx11_res = AMF_FAIL;
        cfg.init_dx9_res = AMF_FAIL;
        cfg.query_context2_res = AMF_FAIL;
        cfg.init_vulkan_res = AMF_FAIL;
    }
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), AVERROR_ENOSYS);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        format!("Failed to initialize AMF via Vulkan, error {}\n", AMF_FAIL)
    );

    // Already initialized (memory type != UNKNOWN): skips with 0.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .dx11_device = &mut 0u8 as *mut u8 as usize;
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    assert_eq!(amf_device_init(&mut dev), 0);
    let logs = take_logs();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].1, "AMF is already initialized, skipping init.\n");
    // The lock was still installed before the memory-type probe.
    let amf = dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap();
    assert!(amf.lock.is_some());
    reset_loader();
}

#[test]
fn device_uninit_flow() {
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
        amf.factory = Some(device.factory.clone() as Arc<dyn AmfFactory>);
        amf.library = Some(Box::new(0u8) as Box<dyn Any + Send + Sync>);
        amf.trace_writer = amf_writer_alloc(None);
        amf.version = AMF_FULL_VERSION as i64;
        amf.lock = Some(rustmpeg_util::hwcontext_amf::amf_lock_default);
        amf.unlock = Some(amf_unlock_default);
        amf.lock_ctx = Some(Box::new(AmfLock::new()));
    }
    amf_device_uninit(&mut dev);
    let amf = dev
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<AVAMFDeviceContext>()
        .unwrap();
    // context terminated + released, then cleared.
    assert_eq!(device.context.terminate_count.load(Ordering::SeqCst), 1);
    assert_eq!(device.context.release_count.load(Ordering::SeqCst), 1);
    assert!(amf.context.is_none());
    // trace unregistered, writer freed, library "dlclosed", version reset.
    assert!(device
        .trace
        .unregistered
        .lock()
        .unwrap()
        .contains(&"ffmpeg_amf".to_string()));
    assert!(amf.trace_writer.is_none());
    assert!(amf.library.is_none());
    assert_eq!(amf.version, 0);
    // The upstream lock_ctx == amf_lock_default quirk: the lock is NOT
    // destroyed/cleared (the comparison is never true).
    assert!(amf.lock.is_some());
    assert!(amf.unlock.is_some());
    assert!(amf.lock_ctx.is_some());
    // The factory reference is kept (C does not clear it).
    assert!(amf.factory.is_some());

    // Uninit with no factory: res stays AMF_NOT_INITIALIZED, no unregister.
    reset_loader();
    let device = MockDevice::new();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    {
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
    }
    amf_device_uninit(&mut dev);
    assert_eq!(device.context.terminate_count.load(Ordering::SeqCst), 1);
    assert!(device.trace.unregistered.lock().unwrap().is_empty());
    reset_loader();
}

#[test]
fn memory_type_probe() {
    let device = MockDevice::new();
    let amf = AVAMFDeviceContext {
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        ..Default::default()
    };
    // All devices NULL -> UNKNOWN.
    assert_eq!(av_amf_get_memory_type(Some(&amf)), AMF_MEMORY_UNKNOWN);
    // NULL context -> UNKNOWN (C checks after the deref; the port checks first).
    assert_eq!(av_amf_get_memory_type(None), AMF_MEMORY_UNKNOWN);

    // DX12 device set -> DX12.
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .dx12_device = &mut 0u8 as *mut u8 as usize;
    let amf = AVAMFDeviceContext {
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        ..Default::default()
    };
    assert_eq!(av_amf_get_memory_type(Some(&amf)), AMF_MEMORY_DX12);

    // DX11 device set -> DX11.
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .dx11_device = &mut 0u8 as *mut u8 as usize;
    let amf = AVAMFDeviceContext {
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        ..Default::default()
    };
    assert_eq!(av_amf_get_memory_type(Some(&amf)), AMF_MEMORY_DX11);

    // DX9 device set -> DX9.
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .dx9_device = &mut 0u8 as *mut u8 as usize;
    let amf = AVAMFDeviceContext {
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        ..Default::default()
    };
    assert_eq!(av_amf_get_memory_type(Some(&amf)), AMF_MEMORY_DX9);

    // Vulkan device set -> VULKAN.
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .vulkan_device = &mut 0u8 as *mut u8 as usize;
    let amf = AVAMFDeviceContext {
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        ..Default::default()
    };
    assert_eq!(av_amf_get_memory_type(Some(&amf)), AMF_MEMORY_VULKAN);

    // Context1 query fails -> UNKNOWN.
    let device = MockDevice::new();
    device
        .context
        .config
        .lock()
        .unwrap()
        .query_context1_res = AMF_FAIL;
    let amf = AVAMFDeviceContext {
        context: Some(device.context.clone() as Arc<dyn AmfContext>),
        ..Default::default()
    };
    assert_eq!(av_amf_get_memory_type(Some(&amf)), AMF_MEMORY_UNKNOWN);
}

// ======================================================================
// Behavioral tests — derive
// ======================================================================

/// A mock child device (DXVA2 / D3D11VA / D3D12VA).  The device "pointers"
/// are `usize` addresses (0 = NULL) so the struct is `Send + Sync`.
struct MockChildDevice {
    type_: AVHWDeviceType,
    devmgr: Option<Arc<dyn AmfDeviceManager9>>,
    d3d11_device: usize,
    d3d11_bind_flags: Option<Arc<AtomicU32>>,
    d3d12_device: usize,
}

impl std::fmt::Debug for MockChildDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockChildDevice")
            .field("type", &self.type_)
            .finish_non_exhaustive()
    }
}

impl AmfChildDevice for MockChildDevice {
    fn type_(&self) -> AVHWDeviceType {
        self.type_
    }
    fn dxva2_devmgr(&self) -> Option<Arc<dyn AmfDeviceManager9>> {
        self.devmgr.clone()
    }
    fn d3d11_device(&self) -> *mut c_void {
        self.d3d11_device as *mut c_void
    }
    fn d3d11_bind_flags(&self) -> Option<Arc<AtomicU32>> {
        self.d3d11_bind_flags.clone()
    }
    fn d3d12_device(&self) -> *mut c_void {
        self.d3d12_device as *mut c_void
    }
}

/// `IDirect3DDeviceManager9` mock.
struct MockDeviceManager9 {
    log: Arc<CallLog>,
    open_res: Hresult,
    lock_res: Hresult,
    device: Option<Arc<dyn AmfD3D9Device>>,
}

impl std::fmt::Debug for MockDeviceManager9 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockDeviceManager9")
            .field("open_res", &self.open_res)
            .field("lock_res", &self.lock_res)
            .finish_non_exhaustive()
    }
}

impl AmfDeviceManager9 for MockDeviceManager9 {
    fn open_device_handle(&self, handle: &mut usize) -> Hresult {
        self.log.push("devmgr.OpenDeviceHandle".into());
        if self.open_res >= 0 {
            *handle = 0x1234;
        }
        self.open_res
    }
    fn lock_device(
        &self,
        handle: usize,
        device: &mut Option<Arc<dyn AmfD3D9Device>>,
        reset: bool,
    ) -> Hresult {
        self.log.push(format!("devmgr.LockDevice({handle}, {reset})"));
        if self.lock_res >= 0 {
            *device = self.device.clone();
        }
        self.lock_res
    }
    fn unlock_device(&self, handle: usize, discard: bool) {
        self.log.push(format!("devmgr.UnlockDevice({handle}, {discard})"));
    }
    fn close_device_handle(&self, handle: usize) {
        self.log.push(format!("devmgr.CloseDeviceHandle({handle})"));
    }
}

/// `IDirect3DDevice9` mock.
struct MockD3D9Device {
    release_count: Arc<AtomicUsize>,
}

impl std::fmt::Debug for MockD3D9Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockD3D9Device")
            .field("release_count", &self.release_count)
            .finish_non_exhaustive()
    }
}

impl AmfD3D9Device for MockD3D9Device {
    fn release(&self) -> u32 {
        self.release_count.fetch_add(1, Ordering::SeqCst);
        1
    }
}

fn child_ctx(type_: AVHWDeviceType, child: MockChildDevice) -> AVHWDeviceContext {
    let mut child_ctx = AVHWDeviceContext::new(type_);
    child_ctx.hwctx = Some(Box::new(AmfChildDeviceBox(Box::new(child))));
    child_ctx
}

#[test]
fn device_derive_paths() {
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Unsupported child type: AVERROR_ENOSYS + the log line.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_VULKAN,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_VULKAN,
            devmgr: None,
            d3d11_device: 0,
            d3d11_bind_flags: None,
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, AVERROR_ENOSYS);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        "AMF initialisation from a vulkan device is not supported.\n"
    );

    // DXVA2: the device manager open/lock/unlock/close + InitDX9.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    let log = Arc::new(CallLog::new());
    let d3d9_device = Arc::new(MockD3D9Device {
        release_count: Arc::new(AtomicUsize::new(0)),
    });
    let d3d9_device_dyn: Arc<dyn AmfD3D9Device> = d3d9_device.clone();
    let devmgr: Arc<dyn AmfDeviceManager9> = Arc::new(MockDeviceManager9 {
        log: log.clone(),
        open_res: 0,
        lock_res: 0,
        device: Some(d3d9_device_dyn),
    });
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_DXVA2,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_DXVA2,
            devmgr: Some(devmgr),
            d3d11_device: 0,
            d3d11_bind_flags: None,
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, 0);
    let logs = take_logs();
    assert_eq!(logs.last().unwrap().1, "AMF via DXVA2.\n");
    let calls = log.take();
    assert_eq!(
        calls.as_slice(),
        &[
            "devmgr.OpenDeviceHandle".to_string(),
            "devmgr.LockDevice(4660, false)".to_string(),
            "devmgr.UnlockDevice(4660, false)".to_string(),
            "devmgr.CloseDeviceHandle(4660)".to_string(),
        ]
    );
    // InitDX9 was called with the device pointer, and the device released.
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c.starts_with("context.InitDX9(")));
    assert_eq!(d3d9_device.release_count.load(Ordering::SeqCst), 1);

    // DXVA2: OpenDeviceHandle fails -> AVERROR_EXTERNAL.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    let log = Arc::new(CallLog::new());
    let devmgr: Arc<dyn AmfDeviceManager9> = Arc::new(MockDeviceManager9 {
        log,
        open_res: -1,
        lock_res: 0,
        device: None,
    });
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_DXVA2,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_DXVA2,
            devmgr: Some(devmgr),
            d3d11_device: 0,
            d3d11_bind_flags: None,
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, AVERROR_EXTERNAL);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        "Failed to open device handle for Direct3D9 device: ffffffff.\n"
    );

    // D3D11VA: InitDX11 + BindFlags |= D3D11_BIND_SHADER_RESOURCE.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    let bind_flags = Arc::new(AtomicU32::new(0));
    let d3d11_device = &mut 0u8 as *mut u8 as usize;
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_D3D11VA,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_D3D11VA,
            devmgr: None,
            d3d11_device,
            d3d11_bind_flags: Some(bind_flags.clone()),
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, 0);
    let logs = take_logs();
    assert_eq!(logs.last().unwrap().1, "AMF via D3D11.\n");
    assert_eq!(bind_flags.load(Ordering::SeqCst), 0x8);
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c.starts_with("context.InitDX11(")));

    // D3D11VA: InitDX11 not supported -> AVERROR_ENODEV.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    device
        .context
        .config
        .lock()
        .unwrap()
        .init_dx11_res = AMF_NOT_SUPPORTED;
    let bind_flags = Arc::new(AtomicU32::new(0));
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_D3D11VA,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_D3D11VA,
            devmgr: None,
            d3d11_device: 0,
            d3d11_bind_flags: Some(bind_flags.clone()),
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, AVERROR_ENODEV);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        "AMF via D3D11 is not supported on the given device.\n"
    );
    // BindFlags untouched on the error path.
    assert_eq!(bind_flags.load(Ordering::SeqCst), 0);

    // D3D12VA: QueryInterface(Context2) + InitDX12.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    let d3d12_device = &mut 0u8 as *mut u8 as usize;
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_D3D12VA,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_D3D12VA,
            devmgr: None,
            d3d11_device: 0,
            d3d11_bind_flags: None,
            d3d12_device,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, 0);
    let logs = take_logs();
    assert_eq!(logs.last().unwrap().1, "AMF via D3D12.\n");
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c == "context.QueryInterface(Context2)"));
    assert!(calls.iter().any(|c| c.starts_with("context2.InitDX12(")));

    // D3D12VA: QueryInterface(Context2) fails -> AVERROR_UNKNOWN.
    reset_loader();
    take_logs();
    let device = MockDevice::new();
    device.install_loader(AMF_FULL_VERSION);
    device
        .context
        .config
        .lock()
        .unwrap()
        .query_context2_res = AMF_FAIL;
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_D3D12VA,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_D3D12VA,
            devmgr: None,
            d3d11_device: 0,
            d3d11_bind_flags: None,
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, AVERROR_UNKNOWN);
    let logs = take_logs();
    assert_eq!(
        logs.last().unwrap().1,
        format!("CreateContext2() failed with error {}\n", AMF_FAIL)
    );

    // The device_create failure propagates before the switch.
    reset_loader();
    take_logs();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut child = child_ctx(
        AV_HWDEVICE_TYPE_DXVA2,
        MockChildDevice {
            type_: AV_HWDEVICE_TYPE_DXVA2,
            devmgr: None,
            d3d11_device: 0,
            d3d11_bind_flags: None,
            d3d12_device: 0,
        },
    );
    let ret = amf_device_derive(&mut dev, &mut child, None, 0);
    assert_eq!(ret, AVERROR_UNKNOWN);
    reset_loader();
}

// ======================================================================
// Behavioral tests — frames lifecycle
// ======================================================================

#[test]
fn frames_get_constraints_and_init() {
    install_log_capture();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let mut constraints = AVHWFramesConstraints::default();
    assert_eq!(
        amf_frames_get_constraints(&mut dev, None, &mut constraints),
        0
    );
    let sw = constraints.valid_sw_formats.unwrap();
    let mut want = SUPPORTED_FORMATS.to_vec();
    want.push(AV_PIX_FMT_NONE);
    assert_eq!(sw, want);
    assert_eq!(
        constraints.valid_hw_formats.unwrap(),
        vec![AV_PIX_FMT_AMF_SURFACE, AV_PIX_FMT_NONE]
    );

    // frames_init: unsupported sw_format -> ENOSYS + the log line.
    take_logs();
    let mut ctx = AVHWFramesContext::default();
    ctx.sw_format = AV_PIX_FMT_BGR24;
    assert_eq!(
        amf_frames_init(&mut ctx),
        AVERROR_ENOSYS
    );
    let logs = take_logs();
    assert_eq!(logs[0].1, "Pixel format 'bgr24' is not supported\n");
    assert!(ctx.pool_internal.is_none());

    // frames_init: supported sw_format -> the pool is created (C does not
    // check the result), returns 0.
    let mut ctx = AVHWFramesContext::default();
    ctx.sw_format = AVFMT_NV12;
    assert_eq!(amf_frames_init(&mut ctx), 0);
    assert!(ctx.pool_internal.is_some());
    // The core glue adopts pool_internal as the public pool.
    amf_frames_ctx_adopt_pool(&mut ctx);
    assert!(ctx.pool.is_some());
    // A second adopt is a no-op (pool already set).
    let pool = ctx.pool.clone();
    amf_frames_ctx_adopt_pool(&mut ctx);
    assert!(Arc::ptr_eq(&pool.unwrap(), ctx.pool.as_ref().unwrap()));

    // get_buffer: the pool buffer is empty, format = AMF_SURFACE.
    let mut frame = AVFrame::new();
    assert_eq!(amf_get_buffer(&mut ctx, &mut frame), 0);
    assert_eq!(frame.format, AV_PIX_FMT_AMF_SURFACE);
    assert_eq!(frame.width, 0);
    assert_eq!(frame.height, 0);
    assert!(frame.buf[0].is_some());
    assert!(frame.buf[0].as_ref().unwrap().as_slice().is_empty());

    // get_buffer without a pool -> ENOMEM.
    let mut ctx2 = AVHWFramesContext::default();
    let mut frame2 = AVFrame::new();
    assert_eq!(amf_get_buffer(&mut ctx2, &mut frame2), AVERROR_ENOMEM);

    // transfer_get_formats: the full table (terminator included).
    let mut formats = None;
    assert_eq!(
        amf_transfer_get_formats(
            &mut ctx,
            AV_HWFRAME_TRANSFER_DIRECTION_FROM,
            &mut formats
        ),
        0
    );
    assert_eq!(formats.unwrap(), SUPPORTED_TRANSFER_FORMATS.to_vec());
}

const AVFMT_NV12: i32 = 23;

#[test]
fn pool_alloc_creates_readonly_empty_buffer() {
    let mut opaque: Option<Box<dyn Any + Send + Sync>> = Some(Box::new(0u8));
    let buf = amf_pool_alloc(opaque.as_deref_mut(), 0).expect("pool buffer");
    assert!(buf.data().is_empty());
    assert!(!buf.is_writable()); // AV_BUFFER_FLAG_READONLY
    // The dummy free callback is a no-op.
    drop(buf);
    drop(opaque);
}

// ======================================================================
// Behavioral tests — transfers
// ======================================================================

/// A software frame with one plane of `w * h` bytes.
fn sw_frame(format: i32, w: i32, h: i32, fill: u8) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.format = format;
    frame.width = w;
    frame.height = h;
    let size = (w * h) as usize;
    let mut buf = AVBuffer::new(size);
    buf.as_mut_slice().fill(fill);
    frame.buf[0] = Some(buf);
    frame.data_offset[0] = 0;
    frame.linesize[0] = w;
    frame
}

/// A frames context wired to a mock device + surface.
fn frames_ctx(device: &MockDevice, sw_format: i32) -> AVHWFramesContext {
    let mut ctx = AVHWFramesContext::default();
    ctx.sw_format = sw_format;
    ctx.width = 4;
    ctx.height = 4;
    ctx.device_ctx = Some(Arc::new({
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
        let amf = dev
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<AVAMFDeviceContext>()
            .unwrap();
        amf.context = Some(device.context.clone() as Arc<dyn AmfContext>);
        dev
    }));
    ctx
}

/// A mock surface with the given plane buffers (all `h_pitch = w`).
fn mock_surface(
    log: Arc<CallLog>,
    format: AmfSurfaceFormat,
    planes: Vec<Vec<u8>>,
    pitches: Vec<i32>,
) -> Arc<MockSurface> {
    let planes: Vec<Arc<MockPlane>> = planes
        .into_iter()
        .zip(pitches)
        .map(|(data, pitch)| {
            Arc::new(MockPlane {
                data: Arc::new(Mutex::new(data)),
                h_pitch: pitch,
            })
        })
        .collect();
    MockSurface::new_arc(log, format, planes)
}

#[test]
fn transfer_data_to_alloc_surface_and_copy() {
    install_log_capture();
    let device = MockDevice::new();
    // The surface AllocSurface returns: 4x4 NV12 (Y plane 4x4, UV plane 2x2).
    let surface = mock_surface(
        device.log.clone(),
        AMF_SURFACE_NV12,
        vec![vec![0u8; 16], vec![0u8; 4]],
        vec![4, 4],
    );
    *device.context.alloc_surface.lock().unwrap() = Some(surface.clone());
    let mut ctx = frames_ctx(&device, AVFMT_NV12);
    // A software NV12 source (src->format must equal ctx->sw_format):
    // Y = 0x11, UV = 0x22.
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    let mut y = AVBuffer::new(16);
    y.as_mut_slice().fill(0x11);
    let mut uv = AVBuffer::new(4);
    uv.as_mut_slice().fill(0x22);
    src.buf[0] = Some(y);
    src.buf[1] = Some(uv);
    src.data_offset[0] = 0;
    src.data_offset[1] = 0;
    src.linesize[0] = 4;
    src.linesize[1] = 4;
    // The destination frame carries the frames-context id (the C
    // hw_frames_ctx->data != ctx check) and the allocated dimensions
    // (av_hwframe_transfer_data sets them before the callback; the C
    // FFMIN(dst->width, src->width) needs both).
    let mut dst = AVFrame::new();
    dst.width = 4;
    dst.height = 4;
    dst.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    let ret = amf_transfer_data_to(&mut ctx, &mut dst, &src);
    assert_eq!(ret, 0);
    // The surface was allocated and stored in dst.opaque.
    let owner = dst
        .opaque
        .get::<rustmpeg_util::hwcontext_amf::AmfSurfaceOwner>()
        .expect("surface owner");
    assert_eq!(owner.0.get_format(), AMF_SURFACE_NV12);
    // The plane data was copied: Y = 0x11, UV = 0x22.
    let planes = surface.planes.clone();
    assert_eq!(*planes[0].data.lock().unwrap(), vec![0x11u8; 16]);
    assert_eq!(*planes[1].data.lock().unwrap(), vec![0x22u8; 4]);
    // The AllocSurface call was made with the AMF memory type / format.
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c == "context.AllocSurface(1, 1, 4, 4)"));
    // The surface is released when the frame is dropped.
    let releases = surface.release_count.clone();
    drop(dst);
    assert_eq!(releases.load(Ordering::SeqCst), 1);
}

#[test]
fn transfer_data_to_existing_surface_and_errors() {
    install_log_capture();
    let device = MockDevice::new();
    let surface = mock_surface(
        device.log.clone(),
        AMF_SURFACE_NV12,
        vec![vec![0u8; 16], vec![0u8; 4]],
        vec![4, 4],
    );
    let mut ctx = frames_ctx(&device, AVFMT_NV12);
    let src = nv12_frame(0x55);
    // A destination that already carries a surface (C: data[0] != NULL).
    let mut dst = AVFrame::new();
    dst.width = 4;
    dst.height = 4;
    dst.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    dst.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    let ret = amf_transfer_data_to(&mut ctx, &mut dst, &src);
    assert_eq!(ret, 0);
    // No AllocSurface call (the existing surface is reused).
    let calls = device.log.take();
    assert!(!calls.iter().any(|c| c.starts_with("context.AllocSurface")));
    assert_eq!(*surface.planes[0].data.lock().unwrap(), vec![0x55u8; 16]);

    // hw_frames_ctx mismatch -> EINVAL.
    let mut dst2 = AVFrame::new();
    dst2.width = 4;
    dst2.height = 4;
    dst2.hw_frames_ctx = Some(AVBuffer::from_bytes(&0xFFFF_FFFFu64.to_le_bytes()));
    assert_eq!(
        amf_transfer_data_to(&mut ctx, &mut dst2, &src),
        AVERROR_EINVAL
    );
    // src format mismatch -> EINVAL.
    let src2 = sw_frame(AV_PIX_FMT_BGRA, 4, 4, 0x55);
    let mut dst3 = AVFrame::new();
    dst3.width = 4;
    dst3.height = 4;
    dst3.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    assert_eq!(
        amf_transfer_data_to(&mut ctx, &mut dst3, &src2),
        AVERROR_EINVAL
    );
    // AllocSurface failure -> ENOMEM + the log line.
    take_logs();
    device
        .context
        .config
        .lock()
        .unwrap()
        .alloc_surface_res = AMF_FAIL;
    let mut dst4 = AVFrame::new();
    dst4.width = 4;
    dst4.height = 4;
    dst4.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    assert_eq!(
        amf_transfer_data_to(&mut ctx, &mut dst4, &src),
        AVERROR_ENOMEM
    );
    let logs = take_logs();
    assert_eq!(logs[0].1, format!("AllocSurface() failed  with error {}\n", AMF_FAIL));
    device
        .context
        .config
        .lock()
        .unwrap()
        .alloc_surface_res = AMF_OK;
}

/// A 4x4 NV12 software frame (Y plane 16 bytes, UV plane 4 bytes, both
/// `fill`).
fn nv12_frame(fill: u8) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.format = AVFMT_NV12;
    frame.width = 4;
    frame.height = 4;
    let mut y = AVBuffer::new(16);
    y.as_mut_slice().fill(fill);
    let mut uv = AVBuffer::new(4);
    uv.as_mut_slice().fill(fill);
    frame.buf[0] = Some(y);
    frame.buf[1] = Some(uv);
    frame.data_offset[0] = 0;
    frame.data_offset[1] = 0;
    frame.linesize[0] = 4;
    frame.linesize[1] = 4;
    frame
}

#[test]
fn transfer_data_from_convert_and_copy() {
    install_log_capture();
    let device = MockDevice::new();
    let surface = mock_surface(
        device.log.clone(),
        AMF_SURFACE_NV12,
        vec![vec![0xAAu8; 16], vec![0xBBu8; 4]],
        vec![4, 4],
    );
    let mut ctx = frames_ctx(&device, AVFMT_NV12);
    // The source AMF frame carries the surface and the allocated dimensions.
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    // The destination software frame (single allocation: Y at offset 0,
    // UV at offset 16, like av_frame_get_buffer's NV12 layout).
    let mut dst = AVFrame::new();
    dst.format = AVFMT_NV12;
    dst.width = 4;
    dst.height = 4;
    let buf = AVBuffer::new(20);
    dst.buf[0] = Some(buf);
    dst.data_offset[0] = 0;
    dst.data_offset[1] = 16;
    dst.linesize[0] = 4;
    dst.linesize[1] = 4;
    let ret = amf_transfer_data_from(&mut ctx, &mut dst, &src);
    assert_eq!(ret, 0);
    // Convert(AMF_MEMORY_HOST) was called.
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c == "surface.Convert(1)"));
    // The plane data was copied out (Y = 0xAA, UV = 0xBB).
    assert_eq!(&dst.plane(0)[..16], &vec![0xAAu8; 16][..]);
    assert_eq!(&dst.plane(1)[..4], &vec![0xBBu8; 4][..]);

    // hw_frames_ctx mismatch -> EINVAL.
    let mut src2 = AVFrame::new();
    src2.hw_frames_ctx = Some(AVBuffer::from_bytes(&0xFFFF_FFFFu64.to_le_bytes()));
    let mut dst2 = AVFrame::new();
    dst2.format = AVFMT_NV12;
    assert_eq!(
        amf_transfer_data_from(&mut ctx, &mut dst2, &src2),
        AVERROR_EINVAL
    );
    // dst format mismatch -> EINVAL.
    let mut src3 = AVFrame::new();
    src3.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src3.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    let mut dst3 = AVFrame::new();
    dst3.format = AV_PIX_FMT_BGRA;
    assert_eq!(
        amf_transfer_data_from(&mut ctx, &mut dst3, &src3),
        AVERROR_EINVAL
    );
    // Convert failure -> AVERROR_UNKNOWN + the log quirk (logs
    // AVERROR_UNKNOWN, not the AMF result).
    take_logs();
    surface.convert_res.store(AMF_FAIL, Ordering::SeqCst);
    let mut src4 = AVFrame::new();
    src4.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src4.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    let mut dst4 = AVFrame::new();
    dst4.format = AVFMT_NV12;
    assert_eq!(
        amf_transfer_data_from(&mut ctx, &mut dst4, &src4),
        AVERROR_UNKNOWN
    );
    let logs = take_logs();
    assert_eq!(
        logs[0].1,
        format!(
            "Convert(amf::AMF_MEMORY_HOST) failed with error {}\n",
            AVERROR_UNKNOWN
        )
    );
    surface.convert_res.store(AMF_OK, Ordering::SeqCst);
    // A source without a surface -> EINVAL (C NULL-deref UB; the port
    // returns EINVAL).
    let mut src5 = AVFrame::new();
    src5.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    let mut dst5 = AVFrame::new();
    dst5.format = AVFMT_NV12;
    assert_eq!(
        amf_transfer_data_from(&mut ctx, &mut dst5, &src5),
        AVERROR_EINVAL
    );
}

// ======================================================================
// Behavioral tests — map / unmap / write-back
// ======================================================================

#[test]
fn map_frame_read_unmap_and_write_back() {
    install_log_capture();
    let device = MockDevice::new();
    let surface = mock_surface(
        device.log.clone(),
        AMF_SURFACE_NV12,
        vec![vec![0x11u8; 16], vec![0x22u8; 4]],
        vec![4, 4],
    );
    let mut ctx = frames_ctx(&device, AVFMT_NV12);
    // The source AMF frame carries the surface.
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    // READ map.
    let mut dst = AVFrame::new();
    let ret = amf_map_frame(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(ret, 0);
    // The format was translated from the surface.
    assert_eq!(dst.format, AVFMT_NV12);
    assert_eq!(dst.width, 4);
    assert_eq!(dst.height, 4);
    // The snapshot image holds both planes concatenated.
    let image = dst.buf[0].as_ref().unwrap().as_slice().to_vec();
    assert_eq!(image.len(), 20);
    assert_eq!(&image[..16], &vec![0x11u8; 16][..]);
    assert_eq!(&image[16..], &vec![0x22u8; 4][..]);
    assert_eq!(dst.data_offset[0], 0);
    assert_eq!(dst.data_offset[1], 16);
    assert_eq!(dst.linesize[0], 4);
    assert_eq!(dst.linesize[1], 4);
    // The hw_frames_ctx was unref'd (the mapped frame is no longer a hw frame).
    assert!(dst.hw_frames_ctx.is_none());
    // The Map call had the READ flag.
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c == "surface1.Map(flags=0x1, planes=2)"));
    // The descriptor holds the surface1 reference; dropping the frame
    // runs Unmap + Release.
    let releases = surface.release_count.clone();
    drop(dst);
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c == "surface1.Unmap"));
    assert_eq!(releases.load(Ordering::SeqCst), 1);

    // WRITE map + write-back: modifying the snapshot and calling
    // amf_mapping_write_back propagates to the live surface planes.
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    let mut dst = AVFrame::new();
    let ret = amf_map_frame(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_WRITE);
    assert_eq!(ret, 0);
    let calls = device.log.take();
    assert!(calls.iter().any(|c| c == "surface1.Map(flags=0x2, planes=2)"));
    // Modify the snapshot.
    {
        let image = dst.buf[0].as_mut().unwrap().as_mut_slice();
        image[0] = 0x99;
        image[16] = 0x88;
    }
    assert_eq!(amf_mapping_write_back(&dst), 0);
    assert_eq!(surface.planes[0].data.lock().unwrap()[0], 0x99);
    assert_eq!(surface.planes[1].data.lock().unwrap()[0], 0x88);
    // A read-only mapping's write-back is a no-op.
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface.clone() as Arc<dyn AmfSurface>),
    );
    let mut dst = AVFrame::new();
    assert_eq!(amf_map_frame(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    assert_eq!(amf_mapping_write_back(&dst), 0);
    drop(dst);

    // Error paths.
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    // No surface -> EINVAL + "Source surface is null".
    take_logs();
    let mut dst = AVFrame::new();
    assert_eq!(amf_map_frame(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_EINVAL);
    assert_eq!(take_logs()[0].1, "Source surface is null");
    // QueryInterface(Surface1) failure -> AVERROR_UNKNOWN.
    let surface2 = mock_surface(
        device.log.clone(),
        AMF_SURFACE_NV12,
        vec![vec![0u8; 16], vec![0u8; 4]],
        vec![4, 4],
    );
    surface2.query_surface1_res.store(AMF_FAIL, Ordering::SeqCst);
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface2.clone() as Arc<dyn AmfSurface>),
    );
    take_logs();
    let mut dst = AVFrame::new();
    assert_eq!(amf_map_frame(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_UNKNOWN);
    assert_eq!(
        take_logs()[0].1,
        format!("QueryInterface(AMFSurface1) failed with error {}\n", AMF_FAIL)
    );
    // Map failure -> AVERROR_UNKNOWN + the surface1 reference released.
    let surface3 = mock_surface(
        device.log.clone(),
        AMF_SURFACE_NV12,
        vec![vec![0u8; 16], vec![0u8; 4]],
        vec![4, 4],
    );
    surface3.map_res.store(AMF_FAIL, Ordering::SeqCst);
    let mut src = AVFrame::new();
    src.format = AVFMT_NV12;
    src.width = 4;
    src.height = 4;
    // The empty pool buffer (amf_get_buffer's buf[0]); the crate's
    // av_frame_ref allocates when buf[0] is None, so the AMF source frame
    // must carry it (the C av_frame_ref just refs the buffers).
    src.buf[0] = Some(AVBuffer::new(0));
    src.hw_frames_ctx = Some(AVBuffer::from_bytes(&ctx.id.to_le_bytes()));
    src.opaque = rustmpeg_util::frame::AVOpaque::new(
        rustmpeg_util::hwcontext_amf::AmfSurfaceOwner(surface3.clone() as Arc<dyn AmfSurface>),
    );
    take_logs();
    let mut dst = AVFrame::new();
    assert_eq!(amf_map_frame(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_UNKNOWN);
    assert_eq!(
        take_logs()[0].1,
        format!("AMFSurface1->Map() failed with error {}\n", AMF_FAIL)
    );
    // The failed surface1 reference was released (the source surface
    // itself is still alive: only the QueryInterface reference).
    assert_eq!(surface3.release_count.load(Ordering::SeqCst), 1);
}

// ======================================================================
// Real FFmpeg 9.1 CLI oracle
// ======================================================================

/// Locate a system FFmpeg oracle binary on `PATH`.
///
/// The workspace's own `target/debug/ffmpeg.exe` (the Rust port) can appear
/// on the test process' `PATH`, so every candidate is probed with `-version`
/// and skipped when its output mentions "rustmpeg". `ORACLE_FFMPEG`
/// overrides the search. Returns `None` when no oracle is installed (the
/// oracle tests then skip).
fn find_oracle(exe: &str, env: &str, version_tag: &str) -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os(env) {
        let p = std::path::PathBuf::from(p);
        return if p.is_file() { Some(p) } else { None };
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&out.stderr));
            if text.contains(version_tag) && !text.to_lowercase().contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

fn oracle_ffmpeg() -> Option<std::path::PathBuf> {
    static ORACLE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            find_oracle(
                if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" },
                "ORACLE_FFMPEG",
                "ffmpeg version",
            )
        })
        .clone()
}

/// `ffmpeg -pix_fmts` must list the AMF hardware format:
/// `..H.. amf 0 0 0` (name + AV_PIX_FMT_FLAG_HWACCEL, opaque surface).
#[test]
fn oracle_pix_fmts_lists_amf_hwaccel() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_amf: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .expect("spawn oracle");
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.split_whitespace().any(|w| w == "amf"))
        .unwrap_or_else(|| panic!("-pix_fmts has no amf line:\n{text}"));
    let mut it = line.split_whitespace();
    let flags = it.next().unwrap();
    let name = it.next().unwrap();
    let nb_components = it.next().unwrap();
    let bpp = it.next().unwrap();
    let depths = it.next().unwrap();
    assert_eq!(name, "amf", "-pix_fmts line: {line}");
    assert_eq!(flags, "..H..", "-pix_fmts line: {line}");
    assert_eq!(nb_components, "0", "-pix_fmts line: {line}");
    assert_eq!(bpp, "0", "-pix_fmts line: {line}");
    assert_eq!(depths, "0", "-pix_fmts line: {line}");
    // The port's constant matches the CLI's enum id (249).
    assert_eq!(AV_PIX_FMT_AMF_SURFACE, 249);
    assert_eq!(
        ff_hwcontext_type_amf.pix_fmts,
        &[249, AV_PIX_FMT_NONE]
    );
    // Cross-check the pixel-format name table.
    assert_eq!(av_pix_fmt_from_name("amf"), Some(249));
    assert_eq!(
        rustmpeg_util::pixfmt::av_pix_fmt_flags(249) & AV_PIX_FMT_FLAG_HWACCEL,
        AV_PIX_FMT_FLAG_HWACCEL
    );
}

/// `ffmpeg -hwaccels` lists the compiled-in backends; the Gyan 9.1 full
/// build (--enable-amf) lists amf after d3d12va.
#[test]
fn oracle_hwaccels_lists_amf() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_amf: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-hwaccels"])
        .output()
        .expect("spawn oracle ffmpeg");
    let text = String::from_utf8_lossy(&out.stdout);
    let listed: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("Hardware acceleration"))
        .collect();
    assert!(
        listed.contains(&"amf"),
        "amf missing from -hwaccels:\n{text}"
    );
    // Every listed name is a known AVHWDeviceType name, in ascending enum
    // order (av_hwdevice_iterate_types returns the smallest type > prev).
    let known: &[(&str, i32)] = &[
        ("vdpau", 1),
        ("cuda", 2),
        ("vaapi", 3),
        ("dxva2", 4),
        ("qsv", 5),
        ("videotoolbox", 6),
        ("d3d11va", 7),
        ("drm", 8),
        ("opencl", 9),
        ("mediacodec", 10),
        ("vulkan", 11),
        ("d3d12va", 12),
        ("amf", 13),
        ("ohcodec", 14),
    ];
    let mut prev = 0;
    for name in &listed {
        let &(_, id) = known
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("unknown hwaccel name {name:?} in -hwaccels:\n{text}"));
        assert!(id > prev, "-hwaccels not in ascending enum order:\n{text}");
        prev = id;
    }
}

/// The live `-init_hw_device amf=…` failure on a host without the AMF
/// runtime reproduces the port's `amf_load_library` dlopen-failure path
/// exactly: the `[AMF @ ...] DLL amfrt64.dll failed to open` log line and
/// `Device creation failed: -1313558101.` (AVERROR_UNKNOWN).
#[test]
fn oracle_init_hw_device_amf_dll_open_failure() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_amf: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-init_hw_device", "amf=test"])
        .output()
        .expect("spawn oracle ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    // The AMF backend's log line (the port's av_log message is identical).
    assert!(
        stderr.contains("DLL amfrt64.dll failed to open"),
        "expected the AMF DLL open failure log:\n{stderr}"
    );
    // AVERROR_UNKNOWN = -0x4E4B4E55 = -1313558101.
    assert!(
        stderr.contains("Device creation failed: -1313558101."),
        "expected AVERROR_UNKNOWN device creation failure:\n{stderr}"
    );
    // The port's own path produces the same message and error code.
    install_log_capture();
    let _guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_loader();
    take_logs();
    let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
    let ret = amf_device_create(&mut dev, Some("test"), None, 0);
    assert_eq!(ret, AVERROR_UNKNOWN);
    let logs = take_logs();
    assert_eq!(logs[0].1, "DLL amfrt64.dll failed to open\n");
    assert_eq!(AVERROR_UNKNOWN, -1313558101);
    reset_loader();
}

/// The port's `av_hwdevice_get_type_name` table matches the CLI's
/// `-hwaccels` names and the enum discriminants.
#[test]
fn hwdevice_type_names_and_discriminants() {
    let cases: &[(AVHWDeviceType, i32, &str)] = &[
        (AVHWDeviceType::None, 0, "none"),
        (AVHWDeviceType::Vdpau, 1, "vdpau"),
        (AVHWDeviceType::Cuda, 2, "cuda"),
        (AVHWDeviceType::Vaapi, 3, "vaapi"),
        (AVHWDeviceType::Dxva2, 4, "dxva2"),
        (AVHWDeviceType::Qsv, 5, "qsv"),
        (AVHWDeviceType::Videotoolbox, 6, "videotoolbox"),
        (AVHWDeviceType::D3d11va, 7, "d3d11va"),
        (AVHWDeviceType::Drm, 8, "drm"),
        (AVHWDeviceType::Opencl, 9, "opencl"),
        (AVHWDeviceType::Mediacodec, 10, "mediacodec"),
        (AVHWDeviceType::Vulkan, 11, "vulkan"),
        (AVHWDeviceType::D3d12va, 12, "d3d12va"),
        (AVHWDeviceType::Amf, 13, "amf"),
        (AVHWDeviceType::Ohcodec, 14, "ohcodec"),
    ];
    for &(v, n, name) in cases {
        assert_eq!(v as i32, n, "{v:?}");
        assert_eq!(av_hwdevice_get_type_name(n), Some(name), "{n}");
    }
    assert_eq!(av_hwdevice_get_type_name(-1), None);
    assert_eq!(av_hwdevice_get_type_name(15), None);
}
